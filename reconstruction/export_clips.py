"""Build the released clip files from the reference stage.

  python reconstruction/export_clips.py --reference <reference> --out <folder>
  python reconstruction/export_clips.py --reference <reference> --out <folder> \
      --check obsref-forecast-data.tar

<reference> holds episodes/*.h5 and timestamps.npz. Writes <folder>/data/clips,
data/clips_prefix and data/passive. With --check, every array and attribute is compared
with the released archive and data/passive/cases.json; the script fails on any difference.
"""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(__file__).with_name('clips.yaml')
COORDINATE_SCALE = 10.0
PASSIVE_DESCRIPTION = (
    'Forecast cases of the passive SM-P3 study (Sec. IV-E). Frame indices refer to '
    'p3_passive.h5; input_ids select its point columns. Each case: cutoff frame, exclusive '
    'forecast end (13 s after the cutoff), the start of the common 3 s reference window, and '
    'the start frame of every observation window (3-37 s before the cutoff).'
)


def farthest_points(points, count, initial=()):
    """Deterministic farthest-point selection, starting from the given points."""
    selected = list(dict.fromkeys(int(i) for i in initial))[:count]
    if not selected:
        selected = [0]
    distance = np.full(len(points), np.inf)
    for i in selected:
        distance = np.minimum(distance, np.sum((points - points[i]) ** 2, axis=1))
    distance[selected] = -np.inf
    while len(selected) < min(count, len(points)):
        i = int(np.argmax(distance))
        selected.append(i)
        distance = np.minimum(distance, np.sum((points - points[i]) ** 2, axis=1))
        distance[selected] = -np.inf
    return np.asarray(selected, dtype=np.int64)


def prefix_points(rest, valid, fit_end, grasp):
    """2000 points visible in frame 0 and in 90% of the prefix; grasped points (at most 300) first."""
    eligible = np.flatnonzero(valid[0] & (valid[: fit_end + 1].mean(0) >= 0.9))
    grasp = np.intersect1d(eligible, grasp)
    if len(grasp) > 300:
        grasp = grasp[farthest_points(rest[grasp], 300)]
    initial = np.searchsorted(eligible, grasp)
    return np.sort(eligible[farthest_points(rest[eligible], 2000, initial)])


def clip_times(tag, entry, frames, timestamps):
    if entry.get('times') == 'video':
        return timestamps[tag], 'sorted presentation timestamps'
    return np.arange(frames) / 30.0, 'fixed extraction cadence'


def export_clip(tag, entry, reference, timestamps, pilot):
    episode = reference / 'episodes' / entry['episode']
    grasp_source = reference / 'episodes' / entry.get('grasp_episode', entry['episode'])
    with h5py.File(grasp_source, 'r') as f:
        grasp = f['boundary/grasp_ids'][:]

    with h5py.File(episode, 'r') as f:
        rest = f['static/tissue_points'][:]
        xyz = f['tracked/tissue_xyz'][:]
        valid = f['tracked/valid'][:].astype(bool)
        inv_mass = f['static/inv_mass'][:]
        rgb = f['static/tissue_rgb'][:]
        tool, tool_R = f['tool/t'][:], f['tool/R'][:]
        stable = f['subsamples/n2000_stable/indices'][:].astype(np.int64)

    frames = len(valid)
    fit_end = frames // 2
    times, time_source = clip_times(tag, entry, frames, timestamps)
    calibrated = entry['dataset'] == 'StereoMIS'
    subsets = {'stable': stable}
    if pilot:
        subsets['prefix'] = prefix_points(rest, valid, fit_end, grasp)

    for subset, ids in subsets.items():
        arrays = dict(
            rest=rest[ids],
            real=xyz[:, ids],
            valid=valid[:, ids],
            inv_mass=inv_mass[ids],
            rgb=rgb[ids],
            source_ids=ids,
            tool=tool,
            tool_R=tool_R,
            grasp_ids=np.flatnonzero(np.isin(ids, grasp)),
        )
        attributes = dict(
            tag=tag,
            surgery=entry['surgery'],
            dataset=entry['dataset'],
            calibrated=np.bool_(calibrated),
            unit='mm' if calibrated else 'nominal',
            world_to_report=1000.0 / COORDINATE_SCALE,
            coordinate_scale=COORDINATE_SCALE,
            fps=(len(times) - 1) / times[-1],
            fit_end=np.int64(fit_end),
            n_fit=np.int64(fit_end + 1),
            source=entry['episode'],
            subset=subset,
            point_selection_uses_future_visibility=np.bool_(subset == 'stable'),
            time_source=time_source,
            **entry.get('attributes', {}),
        )
        yield subset, arrays, times, attributes


def write_clip(path, arrays, times, attributes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as f:
        f.attrs.update(attributes)
        for key, value in arrays.items():
            f.create_dataset(key, data=value, compression='gzip', compression_opts=1)
        f.create_dataset('times', data=times)


def continuity(jumps, times, config):
    """Longest span without a tracking jump or timestamp gap (earlier span on ties)."""
    half = config['local_half_window_frames']
    local = np.array(
        [
            np.median(jumps[max(0, i - half) : min(len(jumps), i + half + 1)])
            for i in range(len(jumps))
        ]
    )
    bad = (jumps > config['median_jump_mm_threshold']) & (
        jumps > config['median_jump_local_factor'] * np.maximum(local, 1e-9)
    )
    bad |= np.diff(times) > config['timestamp_gap_seconds']
    boundaries = np.r_[0, np.flatnonzero(bad) + 1, len(times)]
    spans = list(zip(boundaries[:-1], boundaries[1:]))
    start, end = max(spans, key=lambda pair: times[pair[1] - 1] - times[pair[0]])
    return int(start), int(end)


def well_visible(valid, candidates, limit=None):
    eligible = np.asarray(candidates)[valid[:, candidates].mean(0) >= 0.95]
    if limit and len(eligible) > limit:
        eligible = eligible[np.linspace(0, len(eligible) - 1, limit, dtype=int)]
    return eligible


def passive_cases(times, valid, subset, config):
    """Cutoffs, observation windows and point sets of the passive study."""
    n = valid.shape[1]
    lo, hi = config['span']
    eligible = subset[valid[lo:hi, subset].mean(0) >= 0.95]
    cases = []
    for number, offset in enumerate(config['cutoff_offsets_from_span_end_seconds'], 1):
        cutoff = int(np.searchsorted(times, times[hi - 1] - offset, side='right') - 1)
        if cutoff < lo:
            continue
        short = int(
            np.searchsorted(times, times[cutoff] - min(config['training_seconds']), side='left')
        )
        if short < lo or short >= cutoff:
            continue
        end = min(
            hi, int(np.searchsorted(times, times[cutoff] + config['forecast_seconds'], side='right'))
        )
        for selection in ('primary', 'prefix'):
            if selection == 'primary':
                ids = well_visible(valid[short : cutoff + 1], eligible)
            else:
                ids = well_visible(valid[short : cutoff + 1], np.arange(n), 2000)
            windows = []
            for duration in config['training_seconds']:
                start_time = times[cutoff] - duration
                if start_time >= times[lo] - 1e-8:
                    start = int(np.searchsorted(times, start_time, side='left'))
                    windows.append(dict(seconds=duration, start_frame=start))
            cases.append(
                dict(
                    id=f'cutoff{number}_{selection}',
                    cutoff_number=number,
                    selection=selection,
                    cutoff=cutoff,
                    end_exclusive=end,
                    reference_start=short,
                    windows=windows,
                    source_ids=ids,
                )
            )
    return cases


def export_passive(config, reference, timestamps, out):
    episode = reference / 'episodes' / config['episode']
    times = timestamps['p3_passive']
    with h5py.File(episode, 'r') as f:
        xyz = f['tracked/tissue_xyz']
        frames = xyz.shape[0]
        valid = f['tracked/valid'][:].astype(bool)
        subset = np.sort(f['subsamples/n2000/indices'][:])

        sample = np.empty((frames, len(subset), 3), dtype=np.float32)
        for start in range(0, frames, 120):
            sample[start : start + 120] = xyz[start : start + 120][:, subset]
        pair = valid[1:, subset] & valid[:-1, subset]
        step = np.linalg.norm(np.diff(sample, axis=0), axis=-1) * 100.0
        jumps = np.nanmedian(np.where(pair, step, np.nan), axis=1)
        config = dict(config, span=continuity(jumps, times, config['continuity']))

        cases = passive_cases(times, valid, subset, config)
        union = np.unique(np.concatenate([case['source_ids'] for case in cases]))
        real = np.empty((frames, len(union), 3), dtype=np.float32)
        for start in range(0, frames, 120):
            real[start : start + 120] = xyz[start : start + 120][:, union]

    path = out / 'data/passive/p3_passive.h5'
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as h:
        h.create_dataset('real', data=real, compression='gzip', chunks=(60, 500, 3))
        for name, value in dict(valid=valid[:, union], times=times, source_ids=union).items():
            h.create_dataset(name, data=value, compression='gzip')
        h.attrs.update(
            source=config['episode'],
            source_sha256=config['source_sha256'],
            recording_sha256=str(timestamps['p3_passive_recording_sha256']),
            world_to_report=100.0,
            unit='mm',
            protocol_sha256=config['protocol_sha256'],
        )

    for case in cases:
        case['input_ids'] = np.searchsorted(union, case.pop('source_ids')).tolist()
    record = dict(
        description=PASSIVE_DESCRIPTION,
        training_seconds=config['training_seconds'],
        cases=cases,
    )
    (out / 'data/passive/cases.json').write_text(json.dumps(record, indent=1) + '\n')


def differences(ours, released):
    """Every array, dtype, shape and attribute that differs between two HDF5 files."""
    found = []
    if sorted(ours) != sorted(released):
        found.append(f'datasets {sorted(ours)} vs {sorted(released)}')
    for key in set(ours) & set(released):
        a, b = ours[key][()], released[key][()]
        if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
            found.append(f'dataset {key}')
    a, b = dict(ours.attrs), dict(released.attrs)
    if sorted(a) != sorted(b):
        found.append(f'attribute names {sorted(set(a) ^ set(b))}')
    for key in set(a) & set(b):
        if type(a[key]) is not type(b[key]) or a[key] != b[key]:
            found.append(f'attribute {key}: {a[key]!r} vs {b[key]!r}')
    return found


def check(out, archive, tags=None):
    failures = 0
    with tarfile.open(archive) as tar:
        names = sorted(m.name for m in tar.getmembers() if m.name.startswith('data/'))
        for name in names:
            if name == 'data/figures/frames.h5':
                continue
            if tags and Path(name).stem not in tags and not (name.startswith('data/passive') and 'passive' in tags):
                continue
            ours = out / name
            if not ours.exists():
                print('MISSING', name)
                failures += 1
                continue
            with h5py.File(ours, 'r') as a, h5py.File(tar.extractfile(name), 'r') as b:
                found = differences(a, b)
            print('ok     ' if not found else 'DIFFERS', name, *found)
            failures += bool(found)
    if not tags or 'passive' in tags:
        ours = json.loads((out / 'data/passive/cases.json').read_text())
        released = json.loads((ROOT / 'data/passive/cases.json').read_text())
        same = ours == released
        print('ok     ' if same else 'DIFFERS', 'data/passive/cases.json')
        failures += not same
    if failures:
        raise SystemExit(f'{failures} files differ from the release')
    print('All exported files equal the release.')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--check', type=Path, help='released obsref-forecast-data.tar')
    parser.add_argument('--tags', nargs='+', help='only these clips ("passive" for the passive recording)')
    args = parser.parse_args()

    config = yaml.safe_load(CONFIG.read_text())
    timestamps = dict(np.load(args.reference / 'timestamps.npz'))
    for tag, entry in config['clips'].items():
        if args.tags and tag not in args.tags:
            continue
        pilot = tag in config['pilots']
        for subset, arrays, times, attributes in export_clip(
            tag, entry, args.reference, timestamps, pilot
        ):
            folder = 'clips' if subset == 'stable' else 'clips_prefix'
            write_clip(args.out / 'data' / folder / f'{tag}.h5', arrays, times, attributes)
        print(tag, flush=True)
    if not args.tags or 'passive' in args.tags:
        export_passive(config['passive'], args.reference, timestamps, args.out)
        print('passive', flush=True)

    if args.check:
        check(args.out, args.check, args.tags)


if __name__ == '__main__':
    main()
