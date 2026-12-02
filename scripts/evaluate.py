"""Score the fitted physics against the baselines (Sec. V-B, V-C, Fig. 4).

  python scripts/evaluate.py              # every run in checkpoints/
  python scripts/evaluate.py --run main   # the 12 main fits only

Writes outputs/evaluation/<run>/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obsref.data import CHECKPOINTS, ROOT, load_clip, tags # noqa: E402
from obsref.forecast import baselines, referenced # noqa: E402
from obsref.io import write_json # noqa: E402
from obsref.metrics import cluster_bootstrap, point_errors # noqa: E402

RUNS = ['main', 'joint', 'seed1', 'seed2', 'prefix']
OUT = ROOT / 'outputs/evaluation'
BASELINES = ['persistence', 'velocity', 'tool_ridge', 'default_incremental', 'identified_raw']


def load_fit(run, tag, end):
    fitted = {}
    with h5py.File(CHECKPOINTS / run / tag / 'result.h5', 'r') as f:
        if int(f.attrs['fit_end']) != end:
            raise ValueError(f'{run}/{tag}: fit cutoff differs from the clip')
        for key in ['default_raw', 'identified_raw', 'identified_periodic']:
            if key in f:
                fitted[key] = f[key][:].astype(np.float64)
    return fitted


def tool_activity(tool, end):
    """Future jaw motion relative to the jaw motion in the prefix."""
    tool = tool.astype(float)
    past = np.linalg.norm(tool[: end + 1] - tool[0], axis=-1).mean()
    future = np.linalg.norm(tool[end + 1 :] - tool[end], axis=-1).mean()
    return float(future / max(past, 1e-12))


def evaluate_clip(run, tag, series):
    surface = 'prefix' if run == 'prefix' else 'whole_clip'
    data = load_clip(tag, surface)
    real, valid, end = data['real'].astype(np.float64), data['valid'], int(data['fit_end'])
    predictions, selection = baselines(data)
    predictions.update(load_fit(run, tag, end))
    for model in ['default', 'identified']:
        predictions[f'{model}_incremental'] = referenced(
            predictions[f'{model}_raw'], real, valid, end
        )

    factor = float(data['world_to_report'])
    times = data.get('times', np.arange(len(real)) / float(data['fps']))
    row = dict(
        tag=tag,
        surgery=data['surgery'],
        dataset=data['dataset'],
        unit=data['unit'],
        fit_end=end,
        n_fit=end + 1,
        T=len(real),
        fit_seconds=float(times[end] - times[0]),
        horizon_seconds=float(times[-1] - times[end]),
    )
    for name, prediction in predictions.items():
        mean, per_frame, counts = point_errors(prediction, real, valid, end)
        row[name] = mean * factor
        series[f'{tag}__{name}'] = per_frame * factor
        series[f'{tag}__counts'] = counts

    row['tool_activity'] = tool_activity(data['tool'], end)
    row['identified_over_persistence'] = row['identified_incremental'] / row['persistence']
    row['identified_over_default'] = row['identified_incremental'] / row['default_incremental']
    return row, selection


def evaluate(run):
    rows, series, selections = [], {}, {}
    for tag in tags():
        if not (CHECKPOINTS / run / tag / 'result.h5').exists():
            continue
        row, selections[tag] = evaluate_clip(run, tag, series)
        rows.append(row)
        print(
            f'  {tag:16s} referenced physics / persistence '
            f'{row["identified_over_persistence"]:.3f}',
            flush=True,
        )

    summary = {}
    for baseline in BASELINES:
        summary[f'identified_incremental/{baseline}'] = cluster_bootstrap(
            rows, 'identified_incremental', baseline
        )
    for model in ['velocity', 'tool_ridge', 'default_incremental']:
        summary[f'{model}/persistence'] = cluster_bootstrap(rows, model, 'persistence')

    out = OUT / run
    write_json(out / 'rows.json', rows)
    write_json(out / 'summary.json', summary)
    write_json(out / 'baseline_selection.json', selections)
    np.savez_compressed(out / 'per_frame.npz', **series)
    return summary


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--run', choices=RUNS, nargs='+', default=RUNS)
    for run in parser.parse_args().run:
        print(f'[{run}]', flush=True)
        s = evaluate(run)['identified_incremental/persistence']
        interval = '' if s['ci95'] is None else f" (95% CI {s['ci95'][0]:.3f}-{s['ci95'][1]:.3f})"
        print(
            f'  median ratio to persistence {s["median_ratio"]:.3f}{interval}, '
            f'{s["wins"]}/{s["n"]} clips improve'
        )


if __name__ == '__main__':
    main()
