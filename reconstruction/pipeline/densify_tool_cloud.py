"""Densify /tool_cloud from the cached AllTracker tracks — no rebuild, tissue untouched.

Why: recon EXCLUDES tool pixels when adding points, so an episode's /tool_cloud is only
the tissue-born tracks that ride the instrument by accident (remove_tool_frac) — sparse
(P2_6: 798, UCSD: 119) and unevenly placed, which makes jaw-line marking
(lasso_grasp_web.py 'j' mode) unreliable. AllTracker itself tracks EVERY pixel of its
query grid, and the work dir caches those tracks plus the (gauge-applied) per-frame
depth — so a dense, deliberate tool point set can be extracted CPU-only:

  for each cached keyframe query K: take grid tracks whose position AT K lies on the
  episode's tool labels (/video/labels 3..9), visible, depth-valid; subsample on the
  grid; back-project every episode frame with the SAME constants/scale as the recon.

Writes xyz/valid/rgb over /tool_cloud (original preserved once as /tool_cloud_sparse).
Existing /boundary/jaw_lines clusters are TRANSFERRED to the dense set by 3-D
nearest-neighbour at the first frame their old centroid is valid.

--frame_offset maps episode frames to work-dir frames for TRIMMED episodes
(trim_episode.py): episode frame t = work frame t + offset. E.g. P2_6 grip120-200 ->
--frame_offset 120.

Run in `neurop` (close viewers holding the H5, or HDF5_USE_FILE_LOCKING=FALSE):
  python reconstruction/pipeline/densify_tool_cloud.py \
      --h5 work/episodes/reference_episode_OPENH_ep002637_VDAT_raw974-1290.h5
"""
import argparse
import glob
import os
import re

import cv2
import h5py
import numpy as np

FX = FY = 577.5528
CX, CY = 326.3471, 250.3300
from paths import INTERMEDIATE as WORK_ROOT


def bilinear(img, x, y):
    H, W = img.shape[:2]
    x0 = np.clip(np.floor(x).astype(int), 0, W - 1); x1 = np.clip(x0 + 1, 0, W - 1)
    y0 = np.clip(np.floor(y).astype(int), 0, H - 1); y1 = np.clip(y0 + 1, 0, H - 1)
    wx = x - x0; wy = y - y0
    if img.ndim == 3:
        wx = wx[:, None]; wy = wy[:, None]
    return (img[y0, x0] * (1 - wx) * (1 - wy) + img[y0, x1] * wx * (1 - wy)
            + img[y1, x0] * (1 - wx) * wy + img[y1, x1] * wx * wy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h5', required=True)
    ap.add_argument('--work', default=None, help='work dir (default: WORK_ROOT/<clip>)')
    ap.add_argument('--frame_offset', type=int, default=0,
                    help='episode frame t = work frame t + offset (trimmed episodes)')
    ap.add_argument('--grid_step', type=int, default=2,
                    help='keep every Nth grid track in x and y (track-space px)')
    ap.add_argument('--target', type=int, default=4000, help='cap on total tool points')
    ap.add_argument('--min_vis', type=float, default=0.8)
    ap.add_argument('--depth_min', type=float, default=0.03)
    ap.add_argument('--depth_max', type=float, default=0.30)
    ap.add_argument('--per_frame_gate', type=int, default=1,
                    help='1 = a kept point is VALID only at frames where it projects '
                         'into a tool mask (off-tool excursions vanish instead of '
                         'floating over bare tissue); 0 = legacy tracker-only validity')
    ap.add_argument('--min_on_tool', type=float, default=0.6,
                    help='drop a tool point unless its projection lands inside a tool '
                         'mask in at least this fraction of the frames where it is valid '
                         '(0 = off). Removes tracks that slid off the instrument.')
    ap.add_argument('--despike', type=float, default=0.002,
                    help='hide a sample deviating more than this (m) from its rolling '
                         'depth median (tool_despike recipe); 0 = off')
    ap.add_argument('--despike_win', type=int, default=9)
    a = ap.parse_args()

    h5p = os.path.expanduser(a.h5)
    with h5py.File(h5p, 'r') as f:
        labels = f['/video/labels'][:] # (T, H, W) episode-time
        T_ep = labels.shape[0]
        scale = float(f.attrs.get('scale', 10.0))
        n_old = f['/tool_cloud/xyz'].shape[1] if 'tool_cloud' in f else 0
    stem = os.path.basename(h5p)[:-3]
    clip = re.split(r'_(?:fsat|VDAT|MONO)', stem.replace('reference_episode_', ''))[0]
    work = os.path.expanduser(a.work) if a.work else os.path.join(WORK_ROOT, clip)
    dsub = 'fs_depth_vdat' if ('_VDAT' in stem or '_MONO' in stem) else 'fs_depth'
    depth_files = sorted(glob.glob(f'{work}/{dsub}/*.npy'))
    if len(depth_files) < a.frame_offset + T_ep:
        raise SystemExit(f'{clip}: {len(depth_files)} depth frames in {work}/{dsub} < '
                         f'offset {a.frame_offset} + T {T_ep} — wrong work dir or offset?')
    Hd, Wd = np.load(depth_files[0]).shape
    if (labels.shape[1], labels.shape[2]) != (Hd, Wd):
        print(f'[densify] WARNING: labels {labels.shape[1:]}, depth {(Hd, Wd)} — '
              f'label lookups will be scaled')
    kfs = sorted(int(m.group(1)) for p in glob.glob(f'{work}/tracks/tracks_q*.npz')
                 if (m := re.search(r'tracks_q(\d+)\.npz', p)))
    if not kfs:
        raise SystemExit(f'no cached tracks in {work}/tracks')

    # --- select dense tool tracks at each keyframe -------------------------------------
    blocks = [] # (K, idx (n,), tracks (Tw,Nk,2), vis)
    n_total = 0
    for K in kfs:
        t_ep_K = K - a.frame_offset # keyframe in episode time
        if not (0 <= t_ep_K < T_ep):
            continue
        z = np.load(f'{work}/tracks/tracks_q{K}.npz')
        tracks, vis = z['tracks'], z.get('visibilities')
        if tracks.shape[0] < a.frame_offset + T_ep: # stale file from an older window
            print(f'[densify] keyframe {K}: SKIP — tracks cover {tracks.shape[0]} frames '
                  f'< {a.frame_offset + T_ep} (stale cache from an older build)')
            continue
        g0 = tracks[K]
        Wt = int(round(g0[:, 0].max())) + 1
        Ht = int(round(g0[:, 1].max())) + 1
        sx, sy = Wd / Wt, Hd / Ht
        xi = np.clip(g0[:, 0].astype(int), 0, Wt - 1)
        yi = np.clip(g0[:, 1].astype(int), 0, Ht - 1)
        lab = labels[t_ep_K]
        lx = np.clip((g0[:, 0] * sx * lab.shape[1] / Wd).astype(int), 0, lab.shape[1] - 1)
        ly = np.clip((g0[:, 1] * sy * lab.shape[0] / Hd).astype(int), 0, lab.shape[0] - 1)
        on_tool = (lab[ly, lx] >= 3) & (lab[ly, lx] < 10)
        elig = on_tool & (xi % a.grid_step == 0) & (yi % a.grid_step == 0)
        if vis is not None:
            elig &= vis[K] >= a.min_vis
        d = np.load(depth_files[K])
        zK = bilinear(d[..., None], g0[:, 0] * sx, g0[:, 1] * sy)[:, 0]
        elig &= (zK >= a.depth_min) & (zK <= a.depth_max)
        idx = np.where(elig)[0]
        if idx.size:
            blocks.append(dict(K=K, idx=idx, tracks=tracks, vis=vis, sx=sx, sy=sy))
            n_total += idx.size
        print(f'[densify] keyframe {K}: {idx.size} tool tracks')
    if n_total == 0:
        raise SystemExit('no tool tracks found — check /video/labels and the work dir')
    if n_total > a.target: # thin blocks proportionally
        keep = a.target / n_total
        for b in blocks:
            rng = np.random.default_rng(0)
            b['idx'] = rng.choice(b['idx'], max(2, int(len(b['idx']) * keep)), replace=False)
        n_total = sum(len(b['idx']) for b in blocks)

    # --- back-project every episode frame ---------------------------------------------
    M = n_total
    xyz = np.full((T_ep, M, 3), np.nan, np.float32)
    val = np.zeros((T_ep, M), bool)
    zraw = np.full((T_ep, M), np.nan, np.float32)
    for t in range(T_ep):
        d = np.load(depth_files[t + a.frame_offset])
        o = 0
        for b in blocks:
            pos = b['tracks'][t + a.frame_offset, b['idx']]
            ud, vd = pos[:, 0] * b['sx'], pos[:, 1] * b['sy']
            z = bilinear(d[..., None], ud, vd)[:, 0]
            ok = (z >= a.depth_min) & (z <= a.depth_max)
            ok &= (ud >= 0) & (ud < Wd) & (vd >= 0) & (vd < Hd)
            if b['vis'] is not None:
                ok &= b['vis'][t + a.frame_offset, b['idx']] >= a.min_vis
            n = len(b['idx'])
            xyz[t, o:o + n, 0] = (ud - CX) / FX * z
            xyz[t, o:o + n, 1] = (vd - CY) / FY * z
            xyz[t, o:o + n, 2] = z
            val[t, o:o + n] = ok
            zraw[t, o:o + n] = z
            o += n
    # --- FALSE-POSITIVE filter -------------------------------------------------------
    # A track is seeded because its pixel was inside a tool mask at ONE keyframe. Nothing
    # so far checks that it STAYS on the instrument, so a track that slides onto tissue
    # keeps being served as a tool point (visible as blue blobs on bare tissue in the
    # viewer). Require the projected pixel to fall inside a tool label on a majority of
    # the frames where the point is valid.
    if a.min_on_tool > 0:
        on = np.zeros((T_ep, M), bool)
        for t in range(T_ep):
            L = labels[t]
            q = xyz[t] / scale
            z = q[:, 2]
            ok = np.isfinite(z) & (z > 1e-6)
            u = np.zeros(M, int); v = np.zeros(M, int)
            u[ok] = np.clip((q[ok, 0] / z[ok] * FX + CX) * L.shape[1] / Wd, 0,
                            L.shape[1] - 1).astype(int)
            v[ok] = np.clip((q[ok, 1] / z[ok] * FY + CY) * L.shape[0] / Hd, 0,
                            L.shape[0] - 1).astype(int)
            lab_at = L[v, u]
            on[t] = ok & (lab_at >= 3) & (lab_at < 10)
        seen = val.sum(0)
        frac = np.divide((on & val).sum(0), np.maximum(seen, 1), dtype=float)
        keep = (seen > 0) & (frac >= a.min_on_tool)
        print(f'[densify] on-tool filter: keeping {int(keep.sum())}/{M} points '
              f'(>= {a.min_on_tool:.0%} of their valid frames inside a tool mask)')
        xyz, val, zraw = xyz[:, keep], val[:, keep], zraw[:, keep]
        _keep_mask = keep
        M = int(keep.sum())
        # Per-frame gate: even a surviving track can wander off the instrument for a
        # stretch; only count it valid at frames where it actually projects into a
        # tool mask, so those excursions disappear from the cloud frame-by-frame.
        if a.per_frame_gate:
            before = int(val.sum())
            val = val & on[:, keep]
            print(f'[densify] per-frame mask gate: valid point-frames '
                  f'{before} -> {int(val.sum())}')

    if a.despike > 0: # rolling-median depth gate
        w = a.despike_win
        for i in range(M):
            zi = zraw[:, i]
            med = np.array([np.nanmedian(zi[max(0, t - w // 2):t + w // 2 + 1])
                            for t in range(T_ep)])
            bad = np.abs(zi - med) > a.despike
            val[bad, i] = False
    xyz *= scale
    # rgb from the first keyframe block's episode frame
    with h5py.File(h5p, 'r') as f:
        im0 = cv2.imdecode(np.asarray(f['/video/frames'][blocks[0]['K'] - a.frame_offset],
                                      np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    rgb = np.zeros((n_total, 3), np.float32)
    o = 0
    for b in blocks:
        pos = b['tracks'][b['K'], b['idx']]
        rgb[o:o + len(b['idx'])] = bilinear(
            im0.astype(np.float32), pos[:, 0] * b['sx'], pos[:, 1] * b['sy']) / 255.0
        o += len(b['idx'])
    if 'keep' in dir():
        rgb = rgb[_keep_mask]

    # --- write + transfer jaw annotation ------------------------------------------------
    with h5py.File(h5p, 'r+') as f:
        old_xyz = f['/tool_cloud/xyz'][:] if 'tool_cloud' in f else None
        old_val = (f['/tool_cloud/valid'][:] > 0) if ('tool_cloud' in f and
                                                      'valid' in f['tool_cloud']) else None
        if 'tool_cloud' in f and 'tool_cloud_sparse' not in f:
            f.move('tool_cloud', 'tool_cloud_sparse') # keep the original once
        elif 'tool_cloud' in f:
            del f['tool_cloud']
        g = f.create_group('tool_cloud')
        g.create_dataset('xyz', data=xyz, compression='gzip')
        g.create_dataset('valid', data=val.astype(np.uint8), compression='gzip')
        g.create_dataset('rgb', data=rgb)
        g.attrs['source'] = (f'densify_tool_cloud.py grid_step={a.grid_step} '
                             f'min_vis={a.min_vis} offset={a.frame_offset}')
        # jaw-line clusters referenced the OLD indices -> transfer by 3-D NN
        if 'boundary' in f and 'jaw_lines' in f['boundary'] and old_xyz is not None:
            from scipy.spatial import cKDTree
            jg = f['boundary/jaw_lines']
            n_lines = int(jg.attrs.get('n_lines', 0))
            moved = []
            for i in range(n_lines):
                new_sides = []
                for side_nm in (f'line{i}_a', f'line{i}_b'):
                    old_ids = jg[side_nm][:]
                    cen = None
                    for t in range(T_ep):
                        p = old_xyz[t][old_ids]
                        if old_val is not None:
                            p = p[old_val[t][old_ids]]
                        p = p[np.isfinite(p).all(1)]
                        if p.shape[0]:
                            cen = np.median(p, axis=0); t_ref = t; break
                    if cen is None:
                        new_sides = None; break
                    ok_t = val[t_ref] & np.isfinite(xyz[t_ref]).all(1)
                    tree = cKDTree(xyz[t_ref][ok_t])
                    _, nn = tree.query(cen, k=min(4, int(ok_t.sum())))
                    new_sides.append(np.where(ok_t)[0][np.atleast_1d(nn)].astype(np.int64))
                if new_sides is None:
                    print(f'[densify] jaw line {i}: no valid frame — DROPPED, re-mark it')
                    continue
                moved.append(new_sides)
            for i in range(n_lines): # rewrite compactly
                for nm in (f'line{i}_a', f'line{i}_b'):
                    del jg[nm]
            jg.attrs['n_lines'] = len(moved)
            for i, (sa, sb) in enumerate(moved):
                jg.create_dataset(f'line{i}_a', data=sa)
                jg.create_dataset(f'line{i}_b', data=sb)
            print(f'[densify] transferred {len(moved)}/{n_lines} jaw lines to the dense set')
    print(f'[densify] {os.path.basename(h5p)}: tool_cloud {n_old} -> {M} points '
          f'({len(blocks)} keyframe blocks)')


if __name__ == '__main__':
    main()
