"""Periodic residual variants on the three pilot clips (Table I, Sec. V-D).

  python scripts/residual.py

The residual is fitted to what the fixed physics leaves unexplained in the
observed prefix; future tissue positions are used only for scoring. All
variants use the spatial modes saved with each joint fit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obsref.data import CHECKPOINTS, ROOT, label, load_clip, tags # noqa: E402
from obsref.forecast import last_observation, referenced # noqa: E402
from obsref.io import write_json # noqa: E402
from obsref.metrics import point_errors # noqa: E402
from obsref.residual import (
    adam_coefficients,
    frequency_from_prefix,
    least_squares, # noqa: E402
    normal_system,
    prediction,
    select,
)

OUT = ROOT / 'outputs/residual'
TABLE = [
    ('Persistence', 'persistence'),
    ('Physics only (ours)', 'physics'),
    ('Joint hybrid', 'joint_hybrid'),
    ('Sequential, unrestricted', 'sequential_matched_ls'),
    ('Physics + periodic (ours)', 'sequential_validated'),
    ('Sequential, nested', 'nested_sequential'),
]


def read_result(run, tag, *keys):
    with h5py.File(CHECKPOINTS / run / tag / 'result.h5', 'r') as f:
        return {key: f[key][:].astype(float) if key in f else float(f.attrs[key]) for key in keys}


def fit_pilot(tag):
    """Coefficients of every variant, from the observed prefix only."""
    data = load_clip(tag)
    end = int(data['fit_end'])
    real, valid = data['real'][: end + 1].astype(float), data['valid'][: end + 1]
    raw = read_result('main', tag, 'identified_raw')['identified_raw'][: end + 1]
    joint = read_result('joint', tag, 'harmonic_basis', 'frequency_cycles_per_frame')
    phi, joint_frequency = joint['harmonic_basis'], joint['frequency_cycles_per_frame']
    inner_raw = read_result('nested', tag, 'identified_raw')['identified_raw']

    matched = normal_system(real, valid, raw, phi, joint_frequency)
    frequency, frequency_info = frequency_from_prefix(real, valid, raw, phi)
    reestimated = normal_system(real, valid, raw, phi, frequency)
    validated = select(real, valid, raw, phi)
    nested = select(real, valid, inner_raw, phi)

    variants = {
        'sequential_matched_adam': (adam_coefficients(matched), joint_frequency, 1.0),
        'sequential_matched_ls': (least_squares(matched, 0.0), joint_frequency, 1.0),
        'sequential_reestimated_ls': (least_squares(reestimated, 0.0), frequency, 1.0),
        'sequential_validated': (
            least_squares(reestimated, validated['selected']['ridge']),
            frequency,
            validated['selected']['weight'],
        ),
        'nested_sequential': (
            least_squares(reestimated, nested['selected']['ridge']),
            frequency,
            nested['selected']['weight'],
        ),
    }
    choices = dict(
        fit_end=end,
        frequency=frequency,
        frequency_info=frequency_info,
        joint_frequency=joint_frequency,
        joint_model_cycles=end * joint_frequency,
        conditional_selection=validated,
        nested_selection=nested,
    )
    return variants, choices


def score_pilot(tag, variants):
    data = load_clip(tag)
    real, valid, end = data['real'].astype(float), data['valid'], int(data['fit_end'])
    scale, times = float(data['world_to_report']), data['times']
    raw = read_result('main', tag, 'identified_raw')['identified_raw']
    joint = read_result('joint', tag, 'harmonic_basis', 'identified_periodic', 'identified_raw')

    observed, _ = last_observation(real, valid, end)
    predictions = dict(
        persistence=np.broadcast_to(observed[None], real.shape),
        physics=referenced(raw, real, valid, end),
        joint_physics=referenced(joint['identified_raw'], real, valid, end),
        joint_hybrid=joint['identified_periodic'],
    )
    for name, (beta, frequency, weight) in variants.items():
        predictions[name] = prediction(
            raw, real[: end + 1], valid[: end + 1], joint['harmonic_basis'], beta, frequency, weight
        )

    scores, series = {}, {f'{tag}__times': times - times[end]}
    for name, forecast in predictions.items():
        mean, per_frame, counts = point_errors(forecast, real, valid, end)
        scores[name] = mean * scale
        series[f'{tag}__{name}'] = per_frame * scale
        series[f'{tag}__counts'] = counts
    return scores, series


def print_table(rows):
    order = ['p2_6_grasp_a', 'p3_manip_long', 'openh_ep000747']
    by_tag = {r['tag']: r for r in rows}
    print('Table I: held-out 3-D error / persistence error')
    print(f'  {"Variant":28s}' + ''.join(f'{label(t):>9s}' for t in order))
    for name, key in TABLE:
        ratios = [by_tag[t]['ratios_to_persistence'][key] for t in order]
        print(f'  {name:28s}' + ''.join(f'{r:9.3f}' for r in ratios))
    cycles = [
        f'{label(t)} {by_tag[t]["choices"]["joint_model_cycles"]:.2f}'
        for t in ['p2_6_grasp_a', 'openh_ep000747', 'p3_manip_long']
    ]
    print('Fitted cycles in the observed prefix (joint fit, Sec. V-D): ' + ', '.join(cycles))


def main():
    rows, series, coefficients = [], {}, {}
    for tag in tags(pilots_only=True):
        variants, choices = fit_pilot(tag)
        scores, curves = score_pilot(tag, variants)
        series.update(curves)
        coefficients.update({f'{tag}__{name}': v[0] for name, v in variants.items()})
        rows.append(
            dict(
                tag=tag,
                label=label(tag),
                scores=scores,
                choices=choices,
                ratios_to_persistence={k: v / scores['persistence'] for k, v in scores.items()},
                ratios_to_physics={k: v / scores['physics'] for k, v in scores.items()},
            )
        )
    write_json(OUT / 'rows.json', rows)
    np.savez_compressed(OUT / 'per_frame.npz', **series)
    np.savez_compressed(OUT / 'coefficients.npz', **coefficients)
    print_table(rows)


if __name__ == '__main__':
    main()
