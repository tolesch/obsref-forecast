"""Recompute the numbers reported in the paper and compare with results/paper_numbers.json.

  python scripts/check_results.py   # after evaluate.py, residual.py, image_space.py, passive.py

Values are compared at the precision printed in the paper. Fit times and memory
come from checkpoints/main/*/summary.json and describe your hardware after refitting.
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obsref.data import CHECKPOINTS, RESULTS, ROOT, label, tags # noqa: E402
from obsref.io import read_json # noqa: E402

OUT = ROOT / 'outputs'
PILOTS = ['p2_6_grasp_a', 'p3_manip_long', 'openh_ep000747']
STEREO = ['p2_6_grasp_a', 'p3_manip_long']
TABLE = [
    ('Persistence', 'persistence'),
    ('Physics only (ours)', 'physics'),
    ('Joint hybrid', 'joint_hybrid'),
    ('Sequential, unrestricted', 'sequential_matched_ls'),
    ('Physics + periodic (ours)', 'sequential_validated'),
    ('Sequential, nested', 'nested_sequential'),
]
FIG4 = [
    ('persistence', 'Persistence'),
    ('tool_ridge', 'Tool ridge'),
    ('default_incremental', 'Unfitted, referenced'),
    ('identified_raw', 'Fitted, raw'),
]


def by_tag(path):
    return {r['tag']: r for r in read_json(OUT / path)}


def interval(name, result):
    return {
        f'{name}, median': result['median_ratio'],
        f'{name}, 95% low': result['ci95'][0],
        f'{name}, 95% high': result['ci95'][1],
        f'{name}, clips improved': result['wins'],
    }


def count(condition, items=PILOTS):
    return sum(condition(item) for item in items)


def corpus():
    spatial = read_json(OUT / 'evaluation/main/summary.json')
    image = read_json(OUT / 'image_space/summary.json')
    main = by_tag('evaluation/main/rows.json')
    oh = by_tag('image_space/rows.json')['openh_ep000747']

    values = {}
    values |= interval('3-D ours / persistence', spatial['identified_incremental/persistence'])
    values |= interval('3-D ours / tool ridge', spatial['identified_incremental/tool_ridge'])
    values |= interval('2-D ours / persistence', image['identified_incremental/persistence'])
    values |= interval(
        '2-D ours / 2-D-fitted ridge', image['identified_incremental/native_2d_tool_ridge']
    )
    for tag in STEREO:
        values[f'{label(tag)} ours / persistence'] = main[tag]['identified_over_persistence']
    values['SM-P2 and SM-P3 beat tool ridge'] = count(
        lambda t: main[t]['identified_incremental'] < main[t]['tool_ridge'], STEREO
    )

    values['OH-747 3-D error, ours'] = oh['errors_3d']['identified_incremental']
    values['OH-747 3-D error, persistence'] = oh['errors_3d']['persistence']
    values['OH-747 2-D error (px), ours'] = oh['errors_2d']['identified_incremental']
    values['OH-747 2-D error (px), persistence'] = oh['errors_2d']['persistence']
    added = np.square(oh['components']['identified_incremental']['rmse_xyz']) - np.square(
        oh['components']['persistence']['rmse_xyz']
    )
    values['OH-747 depth share of added squared error (%)'] = 100 * added[2] / added.sum()
    return values


def structure():
    with h5py.File(CHECKPOINTS / 'main/p3_manip_long/result.h5', 'r') as f:
        return {'SM-P3 fitted grip adherence': float(f.attrs['grip'])}


def table_one():
    residual = by_tag('residual/rows.json')
    return {
        f'{label(t)} {name}': residual[t]['ratios_to_persistence'][key]
        for name, key in TABLE
        for t in PILOTS
    }


def initialization_and_surface():
    values = {}
    for tag in PILOTS:
        ratios = [
            by_tag(f'evaluation/{run}/rows.json')[tag]['identified_over_persistence']
            for run in ['main', 'seed1', 'seed2']
        ]
        values[f'{label(tag)} ratio over 3 initializations, min'] = min(ratios)
        values[f'{label(tag)} ratio over 3 initializations, max'] = max(ratios)
    prefix = by_tag('evaluation/prefix/rows.json')
    for tag in PILOTS:
        values[f'{label(tag)} prefix-selected surface'] = prefix[tag]['identified_over_persistence']
    return values


def periodic():
    residual = by_tag('residual/rows.json')
    s = {t: residual[t]['scores'] for t in PILOTS}
    image = {t: by_tag('image_space/pilots.json')[t]['errors_2d'] for t in PILOTS}

    values = {
        'pilots where physics + periodic beats physics': count(
            lambda t: s[t]['sequential_validated'] < s[t]['physics']
        ),
        'pilots where nested beats physics': count(
            lambda t: s[t]['nested_sequential'] < s[t]['physics']
        ),
        'pilots where joint hybrid is worse than its physics': count(
            lambda t: s[t]['joint_hybrid'] > s[t]['joint_physics']
        ),
        'pilots where unrestricted sequential is worse than physics': count(
            lambda t: s[t]['sequential_matched_ls'] > s[t]['physics']
        ),
        'pilots where both selected variants beat joint hybrid': count(
            lambda t: max(s[t]['sequential_validated'], s[t]['nested_sequential'])
            < s[t]['joint_hybrid']
        ),
        '2-D: pilots where physics + periodic beats physics': count(
            lambda t: image[t]['sequential_validated'] < image[t]['physics']
        ),
        '2-D: pilots where joint hybrid and nested are both worse than physics': count(
            lambda t: min(image[t]['joint_hybrid'], image[t]['nested_sequential'])
            > image[t]['physics']
        ),
    }

    passive = read_json(OUT / 'passive/rows.json')
    aggregates = {
        (a['selection'], a['train_seconds']): a
        for a in read_json(OUT / 'passive/summary.json')['aggregates']
    }
    final = [
        r['ratio'] for r in passive if r['selection'] == 'primary' and r['train_seconds'] == 37
    ]
    values |= {
        'passive median ratio, 3 s observed': aggregates['primary', 3]['median_ratio'],
        'passive median ratio, 37 s observed': aggregates['primary', 37]['median_ratio'],
        'passive ratio at 37 s, min': min(final),
        'passive ratio at 37 s, max': max(final),
        'passive starts improved at 37 s': sum(r < 1 for r in final),
        'passive linear median ratio, 37 s': aggregates['primary', 37]['median_linear_ratio'],
        'passive prefix-selected median ratio, 37 s': aggregates['prefix', 37]['median_ratio'],
    }
    for tag in ['p2_6_grasp_a', 'openh_ep000747', 'p3_manip_long']:
        values[f'{label(tag)} fitted cycles in prefix'] = residual[tag]['choices'][
            'joint_model_cycles'
        ]
    values['pilot frequency estimates at a band boundary'] = count(
        lambda t: residual[t]['choices']['frequency_info']['boundary']
    )
    return values


def compute_cost():
    fits = [read_json(CHECKPOINTS / 'main' / tag / 'summary.json') for tag in tags()]
    minutes = [f['training_seconds'] / 60 for f in fits]
    return {
        'fit time, min (minutes)': min(minutes),
        'fit time, max (minutes)': max(minutes),
        'fit time, median (minutes)': statistics.median(minutes),
        'peak GPU memory (GiB)': max(f['peak_allocated_bytes'] for f in fits) / 2**30,
    }


def formatted(value, expected):
    if isinstance(expected, str):
        decimals = len(expected.split('.')[1])
        return f'{value:.{decimals}f}'
    return round(value) if isinstance(value, float) else int(value)


def print_figure_four():
    spatial = read_json(OUT / 'evaluation/main/summary.json')
    image = read_json(OUT / 'image_space/summary.json')
    print('\nFig. 4 (median ratio, 95% interval; below 1 favors ours)')
    for key, name in FIG4:
        a, b = spatial['identified_incremental/' + key], image['identified_incremental/' + key]
        print(
            f'  {name:22s} 3-D {a["median_ratio"]:.3f} ({a["ci95"][0]:.3f}-{a["ci95"][1]:.3f})   '
            f'2-D {b["median_ratio"]:.3f} ({b["ci95"][0]:.3f}-{b["ci95"][1]:.3f})'
        )


def main():
    paper = read_json(RESULTS / 'paper_numbers.json')
    values = {
        'V-B': corpus(),
        'Fig. 3': structure(),
        'Table I': table_one(),
        'V-C': initialization_and_surface(),
        'V-D': periodic(),
        'V-E': compute_cost(),
    }

    failures = 0
    for section, expected in paper.items():
        if section.startswith('_'):
            continue
        print(f'\n{section}')
        for name, target in expected.items():
            got = formatted(values[section][name], target)
            ok = got == target
            failures += not ok
            print(f'  {"ok  " if ok else "DIFF"} {name:68s} {got!s:>8}   paper {target}')
    print_figure_four()

    if failures:
        print(f'\n{failures} numbers differ from the paper.')
    else:
        print('\nAll numbers match the paper.')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
