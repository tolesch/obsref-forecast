"""Projected 2-D evaluation of the same forecasts (Fig. 4, Sec. V-B, V-D).

  python scripts/image_space.py   # after scripts/residual.py

The 3-D forecasts are projected into the 640 x 512 image and scored against the
projected tracks with the same cutoffs and masks. As a check, constant velocity
and tool ridge are also fitted directly to the 2-D tracks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obsref.camera import IMAGE_SIZE, image_error, project # noqa: E402
from obsref.data import CHECKPOINTS, ROOT, label, load_clip, tags # noqa: E402
from obsref.forecast import baselines, last_observation, referenced # noqa: E402
from obsref.io import read_json, write_json # noqa: E402
from obsref.metrics import cluster_bootstrap, point_errors # noqa: E402
from obsref.residual import prediction # noqa: E402

OUT = ROOT / 'outputs/image_space'
RESIDUAL = ROOT / 'outputs/residual'
COMPARISONS = [
    'persistence',
    'tool_ridge',
    'velocity',
    'default_incremental',
    'identified_raw',
    'native_2d_velocity',
    'native_2d_tool_ridge',
]


def forecasts(data):
    real, valid, end = data['real'].astype(float), data['valid'], int(data['fit_end'])
    predictions, _ = baselines(data)
    with h5py.File(CHECKPOINTS / 'main' / data['tag'] / 'result.h5', 'r') as f:
        raw = f['identified_raw'][:].astype(float)
        default = f['default_raw'][:].astype(float)
    predictions.update(
        identified_raw=raw,
        default_raw=default,
        identified_incremental=referenced(raw, real, valid, end),
        default_incremental=referenced(default, real, valid, end),
    )
    return predictions


def scoring_mask(real, valid, end):
    _, ids = last_observation(real, valid, end)
    mask = valid & (ids >= 0)[None]
    mask[: end + 1] = False
    return mask


def outside_image(uv, mask):
    outside = (
        (uv[..., 0] < 0)
        | (uv[..., 0] >= IMAGE_SIZE[0])
        | (uv[..., 1] < 0)
        | (uv[..., 1] >= IMAGE_SIZE[1])
    )
    return int((mask & outside).sum())


def error_components(prediction, real, mask, scale):
    error = (prediction[mask] - real[mask]) * scale
    mse = (error**2).mean(0)
    return dict(
        rmse_xyz=np.sqrt(mse).tolist(), depth_fraction_of_squared_error=float(mse[2] / mse.sum())
    )


def clip_row(tag, data, predictions):
    real, valid, end = data['real'].astype(float), data['valid'], int(data['fit_end'])
    scale = float(data['world_to_report'])
    mask = scoring_mask(real, valid, end)
    uv = project(real)

    row = dict(
        tag=tag,
        label=label(tag),
        surgery=str(data['surgery']),
        n_valid_samples=int(mask.sum()),
        errors_2d={},
        errors_3d={},
        components={},
        reference_outside_image_samples=outside_image(uv, mask),
    )
    for method, forecast in predictions.items():
        row['errors_3d'][method] = point_errors(forecast, real, valid, end)[0] * scale
        row['errors_2d'][method] = image_error(forecast, uv, mask)[0]
        row['components'][method] = error_components(forecast, real, mask, scale)

    native, _ = baselines(dict(data, real=uv))
    for method in ['velocity', 'tool_ridge']:
        row['errors_2d'][f'native_2d_{method}'] = point_errors(native[method], uv, valid, end)[0]

    row['ratio_2d'] = row['errors_2d']['identified_incremental'] / row['errors_2d']['persistence']
    row['ratio_3d'] = row['errors_3d']['identified_incremental'] / row['errors_3d']['persistence']
    return row, uv, mask


def pilot_row(tag, data, physics, uv, mask, persistence_2d, choices, coefficients):
    real, valid, end = data['real'].astype(float), data['valid'], int(data['fit_end'])
    with h5py.File(CHECKPOINTS / 'main' / tag / 'result.h5', 'r') as f:
        raw = f['identified_raw'][:].astype(float)
    with h5py.File(CHECKPOINTS / 'joint' / tag / 'result.h5', 'r') as f:
        phi = f['harmonic_basis'][:].astype(float)
        joint_hybrid = f['identified_periodic'][:].astype(float)

    forecasts_2d = {'physics': physics, 'joint_hybrid': joint_hybrid}
    variants = [
        ('sequential_matched_ls', choices['joint_frequency'], 1.0),
        (
            'sequential_validated',
            choices['frequency'],
            choices['conditional_selection']['selected']['weight'],
        ),
        (
            'nested_sequential',
            choices['frequency'],
            choices['nested_selection']['selected']['weight'],
        ),
    ]
    for method, frequency, weight in variants:
        beta = coefficients[f'{tag}__{method}']
        forecasts_2d[method] = prediction(
            raw, real[: end + 1], valid[: end + 1], phi, beta, frequency, weight
        )
    errors = {method: image_error(p, uv, mask)[0] for method, p in forecasts_2d.items()}
    return dict(tag=tag, label=label(tag), persistence_2d=persistence_2d, errors_2d=errors)


def main():
    if not (RESIDUAL / 'rows.json').exists():
        raise SystemExit('Run scripts/residual.py first.')
    residual_rows = {r['tag']: r for r in read_json(RESIDUAL / 'rows.json')}
    coefficients = np.load(RESIDUAL / 'coefficients.npz')

    rows, pilot_rows = [], []
    for tag in tags():
        data = load_clip(tag)
        predictions = forecasts(data)
        row, uv, mask = clip_row(tag, data, predictions)
        rows.append(row)
        if tag in residual_rows:
            pilot_rows.append(
                pilot_row(
                    tag,
                    data,
                    predictions['identified_incremental'],
                    uv,
                    mask,
                    row['errors_2d']['persistence'],
                    residual_rows[tag]['choices'],
                    coefficients,
                )
            )
        print(
            f'  {tag:16s} pixel ratio to persistence {row["ratio_2d"]:.3f}  '
            f'(3-D {row["ratio_3d"]:.3f})',
            flush=True,
        )

    errors = [dict(surgery=r['surgery'], **r['errors_2d']) for r in rows]
    summary = {}
    for baseline in COMPARISONS:
        eligible = [
            r for r in errors if r['identified_incremental'] is not None and r[baseline] is not None
        ]
        summary[f'identified_incremental/{baseline}'] = cluster_bootstrap(
            eligible, 'identified_incremental', baseline
        )

    write_json(OUT / 'rows.json', rows)
    write_json(OUT / 'pilots.json', pilot_rows)
    write_json(OUT / 'summary.json', summary)
    s = summary['identified_incremental/persistence']
    print(
        f'  median pixel ratio to persistence {s["median_ratio"]:.3f} '
        f'(95% CI {s["ci95"][0]:.3f}-{s["ci95"][1]:.3f}), {s["wins"]}/{s["n"]} clips improve'
    )


if __name__ == '__main__':
    main()
