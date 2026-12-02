"""Add a lifetime-gated fitting subsample to an episode: /subsamples/n2000_stable.

Motivation (measured, 2026-08-30): the standard n2000 subsample has no lifetime
criterion, so short-lived and late-born tracks sit inside the solver geometry and the
evaluation set. Pre-birth points are even HELD frozen at their birth position inside the
rollout. This selects only points valid in at least --min_life of the frames, then
farthest-point-samples them, with the lassoed grasp force-included first (same recipe as
the lasso tool's subsample rewrite). Point ids are FULL-CLOUD ids, so nothing else
changes: annotations, other subsamples, and the tracked arrays are untouched.

Run in `neurop`:
  python reconstruction/pipeline/make_stable_subsample.py --h5 <episode.h5>
"""
import argparse
import os

import h5py
import numpy as np


def fps(P, k, seed_pts=None):
    """Greedy farthest-point sample of k rows from P, optionally continuing from seeds."""
    n = P.shape[0]
    picked = []
    if seed_pts is not None and len(seed_pts):
        d = np.linalg.norm(P - seed_pts[0], axis=1)
        for s in seed_pts[1:]:
            d = np.minimum(d, np.linalg.norm(P - s, axis=1))
    else:
        picked.append(0)
        d = np.linalg.norm(P - P[0], axis=1)
    while len(picked) < k:
        j = int(np.argmax(d))
        picked.append(j)
        d = np.minimum(d, np.linalg.norm(P - P[j], axis=1))
    return np.array(picked[:k], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h5', required=True, nargs='+')
    ap.add_argument('--name', default='n2000_stable')
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--min_life', type=float, default=0.9,
                    help='min fraction of frames a point must be valid')
    ap.add_argument('--grasp_cap', type=int, default=300)
    a = ap.parse_args()
    for p in a.h5:
        p = os.path.expanduser(p)
        with h5py.File(p, 'r') as f:
            X0 = f['tracked/tissue_xyz'][0]
            life = (f['tracked/valid'][:] > 0).mean(0)
            g = (f['boundary/grasp_ids'][:].astype(np.int64)
                 if 'boundary' in f and 'grasp_ids' in f['boundary'] else
                 np.zeros(0, np.int64))
        N = X0.shape[0]
        elig = np.flatnonzero(life >= a.min_life)
        # grasp: FPS-thin to the cap, force-included even if below the lifetime gate
        if g.size:
            gsel = g[fps(X0[g], min(a.grasp_cap, g.size))] if g.size > 3 else g
        else:
            gsel = g
        pool = np.setdiff1d(elig, gsel)
        need = a.n - gsel.size
        rest = pool[fps(X0[pool], min(need, pool.size), seed_pts=X0[gsel])]
        idx = np.sort(np.unique(np.concatenate([gsel, rest])))
        with h5py.File(p, 'r+') as f:
            key = f'subsamples/{a.name}'
            if key in f:
                del f[key]
            grp = f.create_group(key)
            grp.create_dataset('indices', data=idx)
            grp.attrs['min_life'] = a.min_life
            grp.attrs['recipe'] = 'make_stable_subsample.py (lifetime-gated FPS, grasp forced)'
        gl = life[g] if g.size else np.array([1.0])
        print(f'{os.path.basename(p)}: {idx.size} ids  '
              f'(eligible {elig.size}/{N} at life>={a.min_life:.0%}; '
              f'grasp {gsel.size} forced, its median life {np.median(gl):.0%}; '
              f'subsample median life {np.median(life[idx]):.0%} '
              f'vs n2000 candidate pool {np.median(life):.0%})')


if __name__ == '__main__':
    main()
