"""Passive periodic-motion case study (Sec. V-D, Fig. 6).

  python scripts/passive.py

One passive SM-P3 recording, three forecast starts, observation windows of
3-37 s and a fixed 13 s forecast. Harmonic regression is compared with the same
model without harmonics and with persistence.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obsref.data import DATA, ROOT # noqa: E402
from obsref.io import read_json, write_json # noqa: E402
from obsref.passive import (
    fit_case_prefix,
    modal_coefficients,
    reconstruct,
    score, # noqa: E402
    temporal_fit,
)

OUT = ROOT / 'outputs/passive'


def load_case(recording, all_times, case):
    start = min(w['start_frame'] for w in case['windows'])
    end = case['end_exclusive']
    ids = np.array(case['input_ids'])
    real = recording['real'][start:end][:, ids].astype(float)
    valid = recording['valid'][start:end][:, ids].astype(bool)
    return start, real, valid, all_times[start:end]


def evaluate_case(case, start, real, valid, times, rows, series):
    cutoff = case['cutoff'] - start
    reference, phi, _, coefficients, observed = fit_case_prefix(
        real, valid, cutoff, case['reference_start'] - start
    )
    future, mask, future_times = real[cutoff + 1 :], valid[cutoff + 1 :], times[cutoff + 1 :]

    def scored(forecast):
        return score(forecast, future, mask, observed)

    persistence, persistence_curve, counts = scored(np.broadcast_to(observed, future.shape))
    # spatial oracle: the true future in the same modes (a reference, uses future data)
    oracle_coefficients = modal_coefficients(future, mask, reference, phi)
    oracle_motion = np.einsum('nk,tkd->tnd', phi, oracle_coefficients, optimize=True)
    oracle, oracle_curve, _ = scored(reference + oracle_motion)

    for window in case['windows']:
        first = window['start_frame'] - start
        fit_coefficients, fit_times = coefficients[first : cutoff + 1], times[first : cutoff + 1]
        harmonic_model = temporal_fit(fit_coefficients, fit_times, times[cutoff])
        linear_model = temporal_fit(fit_coefficients, fit_times, times[cutoff], harmonic=False)
        harmonic, harmonic_curve, _ = scored(
            reconstruct(harmonic_model, future_times, reference, phi)
        )
        linear, linear_curve, _ = scored(reconstruct(linear_model, future_times, reference, phi))

        rows.append(
            dict(
                case=case['id'],
                selection=case['selection'],
                cutoff_number=case['cutoff_number'],
                cutoff_seconds=float(times[cutoff]),
                train_seconds=window['seconds'],
                points=len(case['input_ids']),
                persistence_mm=persistence,
                harmonic_mm=harmonic,
                linear_mm=linear,
                oracle_mm=oracle,
                ratio=harmonic / persistence,
                linear_ratio=linear / persistence,
                frequency_hz=harmonic_model['frequency_hz'],
                at_band_edge=harmonic_model['at_band_edge'],
            )
        )
        key = f'{case["id"]}__{int(window["seconds"])}'
        curves = dict(
            times=future_times - times[cutoff],
            persistence=persistence_curve,
            harmonic=harmonic_curve,
            linear=linear_curve,
            oracle=oracle_curve,
            counts=counts,
        )
        series.update({f'{key}__{name}': value for name, value in curves.items()})


def aggregate(rows, selection, duration):
    selected = [r for r in rows if r['selection'] == selection and r['train_seconds'] == duration]
    ratios = [r['ratio'] for r in selected]
    return dict(
        selection=selection,
        train_seconds=duration,
        n_cutoffs=len(selected),
        median_ratio=float(np.median(ratios)),
        min_ratio=min(ratios),
        max_ratio=max(ratios),
        harmonic_wins=sum(r < 1 for r in ratios),
        median_linear_ratio=float(np.median([r['linear_ratio'] for r in selected])),
    )


def main():
    config = read_json(DATA / 'passive/cases.json')
    rows, series = [], {}
    with h5py.File(DATA / 'passive/p3_passive.h5', 'r') as recording:
        all_times = recording['times'][:]
        for case in config['cases']:
            start, real, valid, times = load_case(recording, all_times, case)
            evaluate_case(case, start, real, valid, times, rows, series)

    aggregates = [
        aggregate(rows, selection, duration)
        for selection in ('primary', 'prefix')
        for duration in config['training_seconds']
    ]
    write_json(OUT / 'rows.json', rows)
    write_json(OUT / 'summary.json', dict(aggregates=aggregates))
    np.savez_compressed(OUT / 'per_frame.npz', **series)

    print('Harmonic / persistence error, median over the 3 starts (primary points)')
    for a in aggregates:
        if a['selection'] == 'primary':
            print(
                f"  {a['train_seconds']:4.0f} s observed: {a['median_ratio']:.3f} "
                f"(range {a['min_ratio']:.3f}-{a['max_ratio']:.3f}, {a['harmonic_wins']}/3 improve; "
                f"linear {a['median_linear_ratio']:.3f})"
            )
    prefix = next(
        a for a in aggregates if a['selection'] == 'prefix' and a['train_seconds'] == 37.0
    )
    print(f"  prefix-selected points, 37 s: {prefix['median_ratio']:.3f}")


if __name__ == '__main__':
    main()
