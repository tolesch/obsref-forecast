"""Re-derive /tool/t as the TRACKED JAW: the tool_cloud points that stay nearest the
lassoed grasp centroid over the whole clip.

Why: derive_tooltip_grasp.py estimates the grasp point per frame from segmentation +
depth with an organ-enclosure test; on P3_manip_long it locked onto the SHAFT for half
the clip (see outputs/inverse_boundary/paper_batch/p3_manip_long/tooltip_check.png),
corrupting the grasp drive of every fit on that episode. This script instead uses data
that already exists and is trustworthy:

  - /boundary/grasp_ids (lasso_grasp_web.py) marks the grasped tissue, tracked per frame;
  - /tool_cloud/xyz are the tool's own AllTracker tracks (same tracker as the tissue).

The jaw is selected ONCE as the --k tool-cloud points with the smallest MEDIAN distance
to the tracked grasp centroid across frames (validity fraction >= --min_valid). Because
the selection is per-POINT over the whole clip, shaft points and other instruments drop
out (their median distance is large even if they pass close in some frames).
/tool/t[t] = mean of the selected points valid at t (gaps linearly interpolated).

The previous trajectory is preserved as /tool/t_enclosure (first run only), and the
provenance is recorded in /tool attrs. Requires a lassoed episode (grasp_ids present).

Run in `neurop`:
  python reconstruction/pipeline/rederive_tool_from_grasp.py \
      --h5 work/episodes/reference_episode_P3_manip_long_fsat_raw8975-9963.h5
"""
import argparse
import os
import shutil

import h5py
import numpy as np


def _kabsch(P, Q):
    """Best rotation mapping centered P -> centered Q (both (k,3))."""
    H = P.T @ Q
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def _smooth_rotations(Rs, win):
    """Moving-average smoothing in quaternion space (sign-aligned, renormalized)."""
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(Rs).as_quat() # (T,4)
    for t in range(1, len(q)): # hemisphere alignment
        if np.dot(q[t], q[t - 1]) < 0:
            q[t] = -q[t]
    ker = np.ones(win) / win
    qs = np.stack([np.convolve(q[:, c], ker, mode='same') for c in range(4)], 1)
    qs /= np.linalg.norm(qs, axis=1, keepdims=True)
    return Rotation.from_quat(qs).as_matrix()


def derive_from_marks(h5_path, smooth=5, dry=False, marks=None):
    """/tool/t from the HAND-MARKED jaw lines (lasso 'j' mode): per frame, the mean of
    every marked cluster's median position — the jaw center as the annotator defined it.
    Current /tool/t is preserved once as /tool/t_prox. Light moving-average smoothing."""
    with h5py.File(h5_path, 'r') as f:
        if not marks and ('boundary' not in f or 'jaw_lines' not in f['boundary']):
            return None, 'no /boundary/jaw_lines (mark with lasso_grasp_web.py j-mode)'
        lines = []
        if not marks:
            jg = f['boundary/jaw_lines']
            lines = [(jg[f'line{i}_a'][:], jg[f'line{i}_b'][:])
                     for i in range(int(jg.attrs.get('n_lines', 0)))]
        tx = f['tool_cloud/xyz'][:]
        tv = (f['tool_cloud/valid'][:] > 0) if 'valid' in f['tool_cloud'] else \
            np.ones(tx.shape[:2], bool)
        if marks: # jaw marks with their own point tracks (make_jaw_marks.py)
            with h5py.File(marks, 'r') as m:
                mg = m['boundary/jaw_lines']
                lines = [(mg[f'line{i}_a'][:], mg[f'line{i}_b'][:])
                         for i in range(int(mg.attrs.get('n_lines', 0)))]
                tx = m['jaw_points/xyz'][:]
                tv = m['jaw_points/valid'][:] > 0
        t_old = f['tool/t'][:]
        g = f['boundary/grasp_ids'][:] if 'grasp_ids' in f['boundary'] else None
        X = f['tracked/tissue_xyz'][:] if g is not None else None
    T = tx.shape[0]
    t_new = np.full((T, 3), np.nan)
    for t in range(T):
        cs = []
        for a, b in lines:
            for side in (a, b):
                side = side[side < tx.shape[1]]
                q = tx[t][side][tv[t][side]]
                q = q[np.isfinite(q).all(1)]
                if q.shape[0]:
                    cs.append(np.median(q, axis=0))
        if cs:
            t_new[t] = np.mean(cs, axis=0)
    ok = np.isfinite(t_new).all(1)
    if ok.sum() < 2:
        return None, 'marked clusters valid on <2 frames'
    for c in range(3):
        t_new[~ok, c] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), t_new[ok, c])
    if smooth and smooth > 1:
        ker = np.ones(smooth) / smooth
        pad = smooth // 2
        for c in range(3):
            xp = np.pad(t_new[:, c], pad, mode='edge')
            t_new[:, c] = np.convolve(xp, ker, mode='valid')[:T]
    stats = dict(n_lines=len(lines), interp_frames=int((~ok).sum()),
                 d_change_mean=float(np.linalg.norm(t_new - t_old, axis=1).mean()))
    if g is not None:
        gc = X[:, g, :].mean(1)
        stats['d_grasp_mean'] = float(np.linalg.norm(t_new - gc, axis=1).mean())
    if not dry:
        with h5py.File(h5_path, 'r+') as f:
            if 't_prox' not in f['tool']: # keep the proximity version once
                f['tool'].create_dataset('t_prox', data=t_old)
            del f['tool/t']
            f['tool'].create_dataset('t', data=t_new.astype(np.float32))
            f['tool'].attrs['t_source'] = f'derive_from_marks smooth={smooth}'
    return stats, None


def rederive(h5_path, k=20, min_valid=0.6, dry=False, rot=False, rot_smooth=5,
             out=None):
    with h5py.File(h5_path, 'r') as f:
        if 'boundary' not in f or 'grasp_ids' not in f['boundary']:
            return None, 'no /boundary/grasp_ids (lasso first)'
        if 'tool_cloud' not in f or 'xyz' not in f['tool_cloud']:
            return None, 'no /tool_cloud'
        g = f['boundary/grasp_ids'][:]
        X = f['tracked/tissue_xyz'][:]
        tx = f['tool_cloud/xyz'][:] # (T, M, 3)
        tv = (f['tool_cloud/valid'][:] > 0) if 'valid' in f['tool_cloud'] else \
            np.ones(tx.shape[:2], bool)
        t_old = f['tool/t'][:]
    T, M = tx.shape[:2]
    gc = X[:, g, :].mean(1) # (T, 3) tracked grasp centroid

    d = np.linalg.norm(tx - gc[:, None, :], axis=2) # (T, M)
    d = np.where(tv, d, np.nan)
    frac = tv.mean(0)
    med = np.nanmedian(d, axis=0)
    med[frac < min_valid] = np.inf
    if not np.isfinite(med).any():
        return None, f'no tool point with validity >= {min_valid}'
    jaw = np.argsort(med)[:min(k, int(np.isfinite(med).sum()))]

    sel = tx[:, jaw, :] # (T, k, 3)
    selv = tv[:, jaw]
    with np.errstate(invalid='ignore'):
        t_new = np.nansum(np.where(selv[..., None], sel, np.nan), axis=1) / \
            np.maximum(selv.sum(1), 1)[:, None]
    bad = selv.sum(1) == 0
    if bad.any(): # interpolate frames with no valid jaw pt
        ok = np.flatnonzero(~bad)
        for c in range(3):
            t_new[bad, c] = np.interp(np.flatnonzero(bad), ok, t_new[ok, c])

    d_old = np.linalg.norm(t_old - gc, axis=1)
    d_new = np.linalg.norm(t_new - gc, axis=1)
    stats = dict(jaw_pts=int(jaw.size), interp_frames=int(bad.sum()),
                 d_old_mean=float(d_old.mean()), d_old_max=float(d_old.max()),
                 d_new_mean=float(d_new.mean()), d_new_max=float(d_new.max()))

    R_new = None
    if rot:
        # 6-DoF: per-frame Kabsch of the jaw cluster vs frame 0 -> a real /tool/R.
        # The drive in fit_twin_e2e (grasp_targets = t + R @ offset) then transmits the
        # measured jaw rotation (levering/twisting) instead of pure translation.
        ref_ok = selv[0]
        R_new = np.tile(np.eye(3), (T, 1, 1))
        for t in range(1, T):
            ok = ref_ok & selv[t]
            if ok.sum() < 3:
                R_new[t] = R_new[t - 1]
                continue
            P = sel[0, ok] - sel[0, ok].mean(0)
            Q = sel[t, ok] - sel[t, ok].mean(0)
            R_new[t] = _kabsch(P, Q)
        if rot_smooth and rot_smooth > 1:
            R_new = _smooth_rotations(R_new, int(rot_smooth))
        ang = np.degrees(np.arccos(np.clip((np.trace(R_new, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        stats.update(rot_med_deg=float(np.median(ang)), rot_max_deg=float(ang.max()))

    if not dry:
        dst = h5_path
        if out: # separate-episode variant
            dst = os.path.expanduser(out)
            shutil.copy2(h5_path, dst)
        with h5py.File(dst, 'r+') as f:
            if 't_enclosure' not in f['tool']: # keep the original once
                f['tool'].create_dataset('t_enclosure', data=t_old)
            del f['tool/t']
            f['tool'].create_dataset('t', data=t_new.astype(np.float32))
            src_tag = f'rederive_tool_from_grasp k={k} min_valid={min_valid}'
            if R_new is not None:
                del f['tool/R']
                f['tool'].create_dataset('R', data=R_new.astype(np.float32))
                src_tag += f' rot=kabsch smooth={rot_smooth}'
            f['tool'].attrs['t_source'] = src_tag
    return stats, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h5', required=True, nargs='+')
    ap.add_argument('--k', type=int, default=20, help='jaw points to average')
    ap.add_argument('--min_valid', type=float, default=0.6,
                    help='min validity fraction for a tool point to be eligible')
    ap.add_argument('--dry', action='store_true', help='report distances, write nothing')
    ap.add_argument('--rot', action='store_true',
                    help='also write /tool/R: per-frame Kabsch rotation of the jaw cluster '
                         '(6-DoF drive instead of translation-only)')
    ap.add_argument('--rot_smooth', type=int, default=5,
                    help='quaternion moving-average window for /tool/R (frames; <=1 = off)')
    ap.add_argument('--out', default=None,
                    help='write a COPY of the episode to this path instead of editing in '
                         'place (single --h5 only) — for separate experiment variants')
    ap.add_argument('--from_marks', action='store_true',
                    help='derive /tool/t from the hand-marked jaw lines (lasso j-mode) '
                         'instead of the grasp-proximity cluster')
    ap.add_argument('--marks', default=None,
                    help='--from_marks: read the jaw lines and their point tracks from this file '
                         '(make_jaw_marks.py) instead of the episode tool cloud')
    ap.add_argument('--smooth', type=int, default=5,
                    help='--from_marks: moving-average window (frames) on the trajectory')
    args = ap.parse_args()
    if args.out and len(args.h5) != 1:
        raise SystemExit('--out needs exactly one --h5')
    for p in args.h5:
        p = os.path.expanduser(p)
        name = os.path.basename(p)
        if args.from_marks:
            stats, err = derive_from_marks(p, args.smooth, args.dry, args.marks)
            if err:
                print(f'{name}: SKIP — {err}')
            else:
                print(f'{name}: {stats["n_lines"]} lines interp={stats["interp_frames"]}fr  '
                      f'moved {stats["d_change_mean"]:.3f} from prox'
                      + (f'  |tool-grasp| mean {stats["d_grasp_mean"]:.3f}'
                         if 'd_grasp_mean' in stats else '')
                      + ('  [dry]' if args.dry else ''))
            continue
        stats, err = rederive(p, args.k, args.min_valid, args.dry,
                              rot=args.rot, rot_smooth=args.rot_smooth, out=args.out)
        if err:
            print(f'{name}: SKIP — {err}')
        else:
            rp = (f'  rot med {stats["rot_med_deg"]:.1f} max {stats["rot_max_deg"]:.1f} deg'
                  if 'rot_med_deg' in stats else '')
            print(f'{name}: jaw={stats["jaw_pts"]}pts interp={stats["interp_frames"]}fr  '
                  f'|tool-grasp| mean {stats["d_old_mean"]:.3f}->{stats["d_new_mean"]:.3f}  '
                  f'max {stats["d_old_max"]:.3f}->{stats["d_new_max"]:.3f}' + rp
                  + ('  [dry]' if args.dry else '')
                  + (f'  -> {os.path.basename(args.out)}' if args.out else ''))


if __name__ == '__main__':
    main()
