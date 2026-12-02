"""Fit the surface model to each clip's observed prefix (Sec. III-B3). Needs a CUDA GPU.

  python scripts/fit.py --run main --tags p2_6_grasp_a   # one clip, about 2.5 min
  python scripts/fit.py --run main                        # the 12 clips
  python scripts/fit.py                                   # all 27 fits, about 14 h

Runs: main (12 clips); on the 3 pilots: joint (joint residual ablation), prefix
(prefix-selected surfaces), seed1/seed2 (perturbed initializations) and nested
(physics fitted on the first 70% of the prefix).

Fits go to checkpoints/<run>/<tag>/ unless --out is given; existing fits are kept.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obsref.data import CHECKPOINTS, load_clip, tags # noqa: E402
from obsref.forecast import referenced # noqa: E402
from obsref.identification import identify # noqa: E402
from obsref.io import write_json # noqa: E402
from obsref.metrics import point_errors # noqa: E402
from obsref.residual import TRAINING_FRACTION # noqa: E402

RUNS = {
    'main': dict(pilots=False, objective='offset'),
    'joint': dict(pilots=True, objective='joint'),
    'prefix': dict(pilots=True, objective='offset', surface='prefix'),
    'seed1': dict(pilots=True, objective='offset', seed=1, jitter=0.15),
    'seed2': dict(pilots=True, objective='offset', seed=2, jitter=0.15),
    'nested': dict(pilots=True, objective='offset', nested=True),
}
ARRAYS = [
    'default_raw',
    'identified_raw',
    'identified_periodic',
    'harmonic_coefficients',
    'harmonic_basis',
    'anchor',
    'rigidity',
    'radius',
    'node_ids',
]


def clip_data(tag, spec):
    data = load_clip(tag, spec.get('surface', 'whole_clip'))
    if not spec.get('nested'):
        return data
    # tissue up to the inner cutoff, the jaw path up to the original cutoff
    outer = int(data['fit_end'])
    inner = max(2, int(TRAINING_FRACTION * (outer + 1)) - 1)
    return dict(
        data,
        fit_end=inner,
        real=data['real'][: inner + 1],
        valid=data['valid'][: inner + 1],
        tool=data['tool'][: outer + 1],
        tool_R=data['tool_R'][: outer + 1],
    )


def write_result(path, result):
    with h5py.File(path, 'w') as f:
        f.attrs.update(
            fit_end=result['fit_end'],
            objective=result['objective'],
            seed=result['seed'],
            grip=result['grip'],
        )
        if 'frequency_cycles_per_frame' in result:
            f.attrs['frequency_cycles_per_frame'] = result['frequency_cycles_per_frame']
        for name in ARRAYS:
            if name in result:
                f.create_dataset(name, data=result[name], compression='gzip', compression_opts=1)


def held_out_errors(data, result):
    real, valid, end = data['real'], data['valid'], result['fit_end']
    factor = float(data['world_to_report'])
    errors = {}
    for name in ['default_raw', 'identified_raw']:
        raw = result[name]
        errors[name] = point_errors(raw, real, valid, end)[0] * factor
        incremental = referenced(raw, real, valid, end)
        errors[name.replace('raw', 'incremental')] = (
            point_errors(incremental, real, valid, end)[0] * factor
        )
    return errors


def save(folder, run, tag, spec, data, model, result):
    folder.mkdir(parents=True, exist_ok=True)
    write_result(folder / 'result.h5', result)
    torch.save(model.state_dict(), folder / 'model.pt')
    write_json(folder / 'history.json', result['history'])
    write_json(
        folder / 'config.json',
        dict(
            run=run,
            tag=tag,
            **spec,
            fit_end=result['fit_end'],
            epochs=90,
            warmup=30,
            lr=0.03,
            gradient_clip=0.5,
            iterations=20,
            torch_version=torch.__version__,
            device=torch.cuda.get_device_name(),
        ),
    )

    summary = dict(
        training_seconds=result['training_seconds'],
        peak_allocated_bytes=result['peak_allocated_bytes'],
        grip=result['grip'],
    )
    if len(data['real']) == len(result['identified_raw']):
        summary.update(held_out_errors(data, result))
    write_json(folder / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--run', choices=list(RUNS), nargs='+', default=list(RUNS))
    parser.add_argument('--tags', nargs='+', help='restrict to these clips')
    parser.add_argument('--out', type=Path, default=CHECKPOINTS)
    parser.add_argument('--no-compile', action='store_true', help='skip torch.compile (slower)')
    args = parser.parse_args()

    for run in args.run:
        spec = dict(RUNS[run])
        pilots = spec.pop('pilots')
        for tag in tags(pilots_only=pilots):
            if args.tags and tag not in args.tags:
                continue
            folder = args.out / run / tag
            if (folder / 'result.h5').exists():
                print(f'[{run}] {tag}: exists, skipping ({folder})')
                continue

            print(f'[{run}] {tag}', flush=True)
            data = clip_data(tag, spec)
            model, result = identify(
                data,
                objective=spec['objective'],
                seed=spec.get('seed', 0),
                jitter=spec.get('jitter', 0.0),
                compile_iteration=not args.no_compile,
                log=lambda line: print(line, flush=True),
            )
            summary = save(folder, run, tag, spec, data, model, result)
            print(f'  done in {summary["training_seconds"] / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
