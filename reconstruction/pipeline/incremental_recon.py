"""FoundationStereo + AllTracker reconstruction WITH incremental accumulation —
the gaussian-free analogue of online_endo_track's `add_from_pcd`.

Two add schedules:
  --every_frame OFF (default): coverage-based add only at the given --keyframes.
  --every_frame ON           : the add test runs at EVERY frame. Each new point is
     tracked forward by its nearest preceding keyframe query (so we reuse the few
     AllTracker passes instead of one-per-frame).

Guards (matter most for the every-frame schedule, which otherwise admits noise —
disocclusion lives at depth discontinuities where stereo is least reliable, and
this pipeline has no pruning of its own unlike add_from_pcd):
  --min_vis V   : require AllTracker visibility >= V at birth.
  --depth_min/max: require FoundationStereo depth in [min,max] m at birth.
  --hysteresis K: a pixel must be uncovered K consecutive frames before adding
                  (kills tracking-jitter flicker at coverage boundaries).
  --prune_r/--prune_minnb: radius outlier removal on the final cloud.
  --dedup_vox   : voxel size (m) for merge-duplicates on the final cloud.

Output npz: xyz (T,N,3) [NaN before birth], rgb (N,3), birth (N,), in metres.
"""
import argparse
import glob
import os

import cv2
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

FX = FY = 577.5528
CX, CY = 326.3471, 250.3300


def bilinear(img, x, y):
    H, W = img.shape[:2]
    x0 = np.clip(np.floor(x).astype(int), 0, W - 1); x1 = np.clip(x0 + 1, 0, W - 1)
    y0 = np.clip(np.floor(y).astype(int), 0, H - 1); y1 = np.clip(y0 + 1, 0, H - 1)
    wx = x - x0; wy = y - y0
    if img.ndim == 3:
        wx = wx[:, None]; wy = wy[:, None]
    return (img[y0, x0] * (1 - wx) * (1 - wy) + img[y0, x1] * wx * (1 - wy)
            + img[y1, x0] * (1 - wx) * wy + img[y1, x1] * wx * wy)


def load_inputs(args):
    seq = os.path.expanduser(args.seq_dir)
    lefts = sorted(glob.glob(os.path.join(seq, 'video_frames', '*l.png')))
    depth_files = sorted(glob.glob(os.path.join(os.path.expanduser(args.fs_depth_dir), '*.npy')))
    T = len(depth_files); lefts = lefts[:T]
    Hd, Wd = np.load(depth_files[0]).shape
    td = os.path.expanduser(args.tracks_dir)
    tr0 = np.load(os.path.join(td, f'tracks_q{args.keyframes[0]}.npz'))
    # track-space size = the AllTracker query GRID extent (its resized image), NOT the
    # max over all frames (tracked points drift past the image and would shrink the scale).
    g0 = tr0['tracks'][args.keyframes[0]]
    Wt = int(round(g0[:, 0].max())) + 1
    Ht = int(round(g0[:, 1].max())) + 1
    sx, sy = Wd / Wt, Hd / Ht
    tool = []
    if args.mask_style == 'none': # FULL-frame recon: no masking; tool removed downstream
        tool = [np.zeros((Ht, Wt), bool) for _ in lefts]
    else:
        for lp in lefts:
            if args.mask_style == 'sam': # SAM labels: {raw}.png, tool/occluder = label >= N
                mp = os.path.join(seq, args.masks_subdir, os.path.basename(lp).replace('l.png', '.png'))
                m = cv2.imread(mp, 0)
                region = None if m is None else (m >= args.mask_tool_ge)
            else: # legacy GT masks: {raw}l.png, tool = mask == 0
                m = cv2.imread(lp.replace('video_frames', args.masks_subdir), 0)
                region = None if m is None else (m == 0)
            if region is None: # no mask for this frame -> no exclusion here
                tool.append(np.zeros((Ht, Wt), bool))
            else:
                tool.append(cv2.resize(region.astype(np.uint8), (Wt, Ht), cv2.INTER_NEAREST).astype(bool))
    K = {k: np.load(os.path.join(td, f'tracks_q{k}.npz')) for k in args.keyframes}
    return dict(lefts=lefts, depth_files=depth_files, T=T, Hd=Hd, Wd=Wd, Ht=Ht, Wt=Wt,
                sx=sx, sy=sy, tool=tool, K=K)


def cov_mask(positions, Ht, Wt, radius):
    m = np.zeros((Ht, Wt), bool)
    xi = np.clip(positions[:, 0].astype(int), 0, Wt - 1); yi = np.clip(positions[:, 1].astype(int), 0, Ht - 1)
    m[yi, xi] = True
    return binary_dilation(m, iterations=radius)


def build(args, D):
    T, Ht, Wt, sx, sy = D['T'], D['Ht'], D['Wt'], D['sx'], D['sy']
    kfs = args.keyframes
    nearest = [max([k for k in kfs if k <= t], default=kfs[0]) for t in range(T)]
    add_frames = list(range(T)) if args.every_frame else kfs

    trajs, births, rgbs = [], [], [] # traj: (T,2) track-space
    tvis = [] # per-traj visibility series (None = always)
    streak = {} # per (queryK, grid-i) uncovered streak
    for t in add_frames:
        Kt = nearest[t]
        tr = D['K'][Kt]; tracks = tr['tracks']; visb = tr.get('visibilities')
        posK = tracks[t] # (Nk,2) candidate positions at t
        Nk = posK.shape[0]
        # coverage from accumulated points at frame t — VISIBLE ones only. AllTracker
        # keeps predicting positions for occluded / out-of-view tracks, and counting those
        # ghosts as coverage blocked re-seeding exactly where holes open (measured on
        # OPENH_ep000358: adding keyframes grew N by ZERO until this gate was fixed).
        if trajs and args.legacy_seeding:
            # seeding of the early builds (see --legacy_seeding): every accumulated point covers
            cov = cov_mask(np.stack([tj[t] for tj in trajs]), Ht, Wt, args.cov_radius)
        elif trajs:
            _pos = np.stack([tj[t] for tj in trajs])
            _v = np.array([1.0 if v is None else float(v[t]) for v in tvis])
            _ok = _v >= args.min_vis
            # The visibility flag alone cannot identify ghosts: AllTracker reports ~0.99
            # even for occluded/out-of-view predictions. A covering point must also still
            # LOOK like what it tracks: compare the image at its current predicted
            # position against its birth colour. A ghost predicting into newly revealed
            # tissue fails this and stops blocking the seed.
            if args.cov_appearance > 0 and rgbs:
                _rgb_t = cv2.cvtColor(cv2.imread(D['lefts'][t]), cv2.COLOR_BGR2RGB)
                _cur = bilinear(_rgb_t, _pos[:, 0] * sx, _pos[:, 1] * sy) / 255.0
                _dc = np.abs(_cur - np.stack(rgbs)).mean(1)
                _ok &= _dc <= args.cov_appearance
            cov = (cov_mask(_pos[_ok], Ht, Wt, args.cov_radius)
                   if _ok.any() else np.zeros((Ht, Wt), bool))
        else:
            cov = np.zeros((Ht, Wt), bool)
        xi = np.clip(posK[:, 0].astype(int), 0, Wt - 1); yi = np.clip(posK[:, 1].astype(int), 0, Ht - 1)
        elig = (~cov[yi, xi]) & (~D['tool'][t][yi, xi])
        if args.min_vis > 0 and visb is not None:
            elig &= visb[t] >= args.min_vis
        # depth gating
        d = np.load(D['depth_files'][t])
        z = bilinear(d[..., None], posK[:, 0] * sx, posK[:, 1] * sy)[:, 0]
        elig &= (z >= args.depth_min) & (z <= args.depth_max)
        # FLYING-PIXEL rejection: at an occlusion boundary (tool silhouette against tissue) the
        # stereo matcher interpolates between the near and far surface, producing points that
        # float in the gap and jitter as the edge moves. Such a pixel sits in a neighbourhood
        # spanning a large depth range, whereas real tissue is locally smooth — so reject any
        # candidate whose local window spans more than --edge_reject metres.
        if args.edge_reject > 0:
            k = np.ones((args.edge_win, args.edge_win), np.uint8)
            dmax = cv2.dilate(d, k)
            dmin = -cv2.dilate(-d, k)
            edge = (dmax - dmin) > args.edge_reject
            xd = np.clip((posK[:, 0] * sx).astype(int), 0, edge.shape[1] - 1)
            yd = np.clip((posK[:, 1] * sy).astype(int), 0, edge.shape[0] - 1)
            elig &= ~edge[yd, xd]
        # DARK-REGION rejection: on near-black, textureless areas (deep recesses) the stereo
        # matcher has nothing to match and hallucinates the disparity of the SURROUNDING tissue,
        # placing genuinely-far tissue near the camera (measured on UCSD frame 6550: SIFT +5.1 px
        # vs FS +36.9 in the recess — FS agrees with SIFT to ~0.3 px on textured tissue). Depth
        # there is unmeasurable by any matcher, so do not create points there.
        if args.min_brightness > 0:
            grayK = cv2.imread(D['lefts'][t], cv2.IMREAD_GRAYSCALE)
            luma = bilinear(grayK[..., None].astype(np.float32),
                            posK[:, 0] * sx, posK[:, 1] * sy)[:, 0]
            elig &= luma >= args.min_brightness
        # hysteresis (per query grid index, reset when block changes)
        if t != add_frames[0]:
            # seeding report: WHY candidates were rejected at this add-frame
            _n_cov = int((cov[yi, xi]).sum())
            _n_tool = int((D['tool'][t][yi, xi]).sum())
            print(f'[inc]   add-frame {t}: {Nk} candidates | blocked by coverage {_n_cov} '
                  f'| tool {_n_tool} | eligible after all gates {int(elig.sum())}')
        s = streak.setdefault(Kt, np.zeros(Nk, int))
        s[elig] += 1; s[~elig] = 0
        # hysteresis needs CONSECUTIVE eligible visits, which only exist in every_frame
        # mode: with keyframe-only seeding each add-frame owns a fresh streak counter that
        # can never exceed 1, so hysteresis>1 silently made later seeding impossible.
        hyst = args.hysteresis if (args.every_frame and t != add_frames[0]) else 1
        if args.legacy_seeding:
            hyst = 1 if t == add_frames[0] else args.hysteresis
        add = elig & (s >= hyst)
        add_i = np.where(add)[0][::args.stride]
        if len(add_i):
            rgbK = cv2.cvtColor(cv2.imread(D['lefts'][t]), cv2.COLOR_BGR2RGB)
            col = bilinear(rgbK, posK[add_i, 0] * sx, posK[add_i, 1] * sy) / 255.0
            for j, i in enumerate(add_i):
                trajs.append(tracks[:, i, :]); births.append(t); rgbs.append(col[j])
                tvis.append(None if visb is None else visb[:, i].copy())
        s[add] = 0
    return np.stack(trajs), np.array(births), np.stack(rgbs).astype(np.float32)


def to_xyz(trajs, births, D):
    T = D['T']; N = len(trajs); sx, sy = D['sx'], D['sy']
    xyz = np.full((T, N, 3), np.nan, np.float32)
    for t in range(T):
        d = np.load(D['depth_files'][t]); live = births <= t
        ud = trajs[live, t, 0] * sx; vd = trajs[live, t, 1] * sy
        z = bilinear(d[..., None], ud, vd)[:, 0]
        idx = np.where(live)[0]
        xyz[t, idx, 0] = (ud - CX) / FX * z
        xyz[t, idx, 1] = (vd - CY) / FY * z
        xyz[t, idx, 2] = z
    return xyz


def prune(xyz, rgb, births, vox, r, minnb):
    ref = xyz[-1]; ok = np.isfinite(ref[:, 2]); keep = ok.copy()
    if vox > 0: # voxel dedup: one point per cell
        q = np.round(ref[ok] / vox).astype(np.int64)
        _, first = np.unique(q, axis=0, return_index=True)
        m = np.zeros(ok.sum(), bool); m[first] = True
        keep[np.where(ok)[0][~m]] = False
    if r > 0: # radius outlier removal
        idx = np.where(keep)[0]; tree = cKDTree(xyz[-1][idx])
        nb = tree.query_ball_point(xyz[-1][idx], r, return_length=True)
        keep[idx[nb < minnb]] = False
    return xyz[:, keep], rgb[keep], births[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq_dir', required=True)
    ap.add_argument('--masks_subdir', default='sam_labels', help='tool-mask subdir under seq_dir (sam_labels/gt_masks)')
    ap.add_argument('--mask_style', default='none', choices=['none', 'sam', 'gt'],
                    help="none: reconstruct the FULL frame (tool removed later as a post-processing step); "
                         "sam: exclude label>=mask_tool_ge at point birth; gt: legacy StereoMIS masks (tool==0)")
    ap.add_argument('--mask_tool_ge', type=int, default=3, help='sam style: label >= this = tool/occluder')
    ap.add_argument('--fs_depth_dir', required=True)
    ap.add_argument('--tracks_dir', required=True)
    ap.add_argument('--edge_reject', type=float, default=0.01,
                    help='reject a birth candidate whose local depth window spans more than this '
                         '(metres) — kills stereo FLYING PIXELS at the tool/tissue occlusion '
                         'boundary, which otherwise float between the two surfaces and jitter. '
                         '0 = off.')
    ap.add_argument('--edge_win', type=int, default=5,
                    help='window size (px) for the --edge_reject depth-range test')
    ap.add_argument('--min_brightness', type=float, default=0,
                    help='reject birth candidates darker than this grey level (0-255; 0 = off). '
                         'Near-black textureless regions get HALLUCINATED foreground depth from '
                         'the stereo matcher — see the dark-region comment in accumulate().')
    ap.add_argument('--keyframes', type=int, nargs='+', default=[0, 10, 20, 30, 40, 50, 60, 70, 80, 90])
    ap.add_argument('--every_frame', action='store_true')
    ap.add_argument('--legacy_seeding', action='store_true',
                    help='seeding of the early builds (before the August 2026 fixes): occluded '
                         'predictions also cover, and hysteresis applies after the first keyframe, '
                         'which blocks most later seeding')
    ap.add_argument('--cov_appearance', type=float, default=0.25,
                    help='an existing point only COVERS (blocks re-seeding) if its current '
                         'image appearance is within this mean-RGB distance of its birth '
                         'colour; 0 = legacy behaviour (ghost predictions block forever)')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--cov_radius', type=int, default=2)
    # guards
    ap.add_argument('--min_vis', type=float, default=0.0)
    ap.add_argument('--depth_min', type=float, default=0.0)
    ap.add_argument('--depth_max', type=float, default=1e9)
    ap.add_argument('--hysteresis', type=int, default=1)
    ap.add_argument('--dedup_vox', type=float, default=0.0)
    ap.add_argument('--prune_r', type=float, default=0.0)
    ap.add_argument('--prune_minnb', type=int, default=4)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    D = load_inputs(args)
    print(f"[inc] T={D['T']} depth {D['Wd']}x{D['Hd']} tracks ~{D['Wt']}x{D['Ht']} "
          f"mode={'every-frame' if args.every_frame else 'keyframe'}")
    trajs, births, rgb = build(args, D)
    xyz = to_xyz(trajs, births, D)
    n0 = xyz.shape[1]
    if args.dedup_vox > 0 or args.prune_r > 0:
        xyz, rgb, births = prune(xyz, rgb, births, args.dedup_vox, args.prune_r, args.prune_minnb)
        print(f'[inc] prune/dedup: {n0} -> {xyz.shape[1]} points')
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    np.savez_compressed(args.out, xyz=xyz, rgb=rgb, birth=births)
    counts = [int((births <= t).sum()) for t in range(D['T'])]
    print(f'[inc] N grows {counts[0]} -> {counts[-1]} over {D["T"]} frames; wrote {args.out}')


if __name__ == '__main__':
    main()
