"""Derive the tool GRASP point as the centroid of grasper 3D points that are
SURROUNDED by gallbladder points (within a radius), and write it into /tool/t.

Improves on derive_tooltip_gallbladder.py (endotrack) in two ways:
  1. Uses the pipeline's FoundationStereo depth (already saved per frame, metres),
     not a fresh RAFT pass -> more accurate on the specular tool, no recompute.
  2. Back-projects tool pixels EXACTLY like the reconstruction (camera frame,
     (u-CX)/FX*z, then *scale) with NO pose transform, so tool points live in the
     same frame as /tracked/tissue_xyz (the RAFT script applied camera poses and
     so sat in a slightly different frame).

Per frame:
  - tool pixels = /video/labels == 3  (640x640->512x640, same grid as the depth);
  - back-project with FS depth -> tool 3D points in the episode (scaled-camera) frame;
  - gb 3D points = /tracked/tissue_xyz[t] where /static/seg_rgb == gb_color;
  - a tool point is "surrounded" if it has >= min_nb gb points within --radius AND
    those neighbours occupy >= min_oct of the 8 sign-octants around it (enclosed in 3D);
  - grasp[t] = median of the surrounded tool points (robust to mask/depth outliers).
  Frames with no surrounded point carry the previous grasp (or fall back to the
  tool point with the most gb neighbours).

For a passive episode the tool is parked: --freeze writes the median grasp over all
frames as a single static /tool/t. Use --per_frame to keep the trajectory instead.

Run in `neurop`:
  python reconstruction/pipeline/derive_tooltip_grasp.py \
      --h5 work/episodes/reference_episode_P3_passive_long_fsat_raw1-1199.h5 \
      --fs_depth_dir /tmp/fsat_P3_passive_long/fs_depth --freeze --write_tool_t
"""
import argparse
import glob
import os

import h5py
import numpy as np
from scipy.spatial import cKDTree

FX = FY = 577.5528
CX, CY = 326.3471, 250.3300


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h5', required=True)
    ap.add_argument('--fs_depth_dir', required=True, help='dir of NNNNNN.npy FoundationStereo depths (metres).')
    ap.add_argument('--labelmaps', default=None,
                    help='npz with key `labels` (T,H,W) for tool pixels; default reads /video/labels from the h5.')
    ap.add_argument('--gb_color', type=int, nargs=3, default=[105, 38, 209])
    ap.add_argument('--tool_label', type=int, default=3, help='class id of the tool in the label maps.')
    ap.add_argument('--scale', type=float, default=10.0, help='match the episode world (recon_to_episode --scale).')
    ap.add_argument('--radius', type=float, default=0.06, help='gb-neighbour radius in WORLD (scaled) units.')
    ap.add_argument('--min_nb', type=int, default=8, help='min gb points within radius to count as enclosed.')
    ap.add_argument('--min_oct', type=int, default=5, help='min distinct sign-octants of gb neighbours (1..8).')
    ap.add_argument('--tool_only', action='store_true',
                    help='no organ labels (SAM tool-only seg): grasp = tool 3-D point(s) nearest the '
                         'tracked tissue cloud (the tool-tissue contact), instead of the organ-enclosure test. '
                         'MULTI-INSTANCE: every label >= tool_label (3,4,5,...) is a separate tool; each gets a '
                         'contact-gated grasp in /tool/grasps (T,K,3) + /tool/grasp_valid; the most-in-contact '
                         'instance drives /tool/t (backward-compatible with single-grasp consumers).')
    ap.add_argument('--stride', type=int, default=2, help='subsample tool pixels for speed.')
    ap.add_argument('--depth_min', type=float, default=0.03)
    ap.add_argument('--depth_max', type=float, default=0.30)
    ap.add_argument('--write_tool_t', action='store_true')
    ap.add_argument('--freeze', action='store_true', help='write a single static (median) grasp; else per-frame.')
    ap.add_argument('--per_frame', action='store_true', help='force per-frame trajectory even with --freeze off.')
    ap.add_argument('--out', default=None, help='npz dump of grasp trajectory (default <h5>_grasp.npz).')
    args = ap.parse_args()

    with h5py.File(os.path.expanduser(args.h5), 'r') as h:
        xyz = h['/tracked/tissue_xyz'][:] # (T,N,3) scaled-camera frame
        # /static/seg_rgb comes from the LIFT step, which needs camera poses (groundtruth.txt) —
        # sources without them (Open-H) skip lift; the gb-enclosure mode needs seg, --tool_only
        # does not.
        seg = h['/static/seg_rgb'][:] if 'seg_rgb' in h['/static'] else None
        labels = None if args.labelmaps else h['/video/labels'][:] # (T,Hd,Wd) class ids
    if args.labelmaps:
        labels = np.load(os.path.expanduser(args.labelmaps))['labels'] # tool pixels before /video embed
    gb_mask = None
    if not args.tool_only:
        assert seg is not None, 'gb-enclosure mode needs /static/seg_rgb (run lift first) — or use --tool_only'
        gb_mask = np.all(seg == np.array(args.gb_color), 1)
        assert gb_mask.any(), f'no gb points (color {args.gb_color}) in /static/seg_rgb'
    Td = labels.shape[0]
    Hd, Wd = labels.shape[1], labels.shape[2]
    depth_files = sorted(glob.glob(os.path.join(os.path.expanduser(args.fs_depth_dir), '*.npy')))
    T = min(Td, xyz.shape[0], len(depth_files))
    _mode = 'tool-only (nearest tissue)' if args.tool_only else \
        f'enclosed by {args.gb_color} ({int(gb_mask.sum())} pts)'
    print(f'[grasp] T={T}  depth {Wd}x{Hd}  mode={_mode}  radius={args.radius}')

    s = args.stride

    # tool instances: tool_only supports MULTIPLE tools (labels >= tool_label, e.g. 3,4,5 from the
    # SAM annotator); the legacy gb-enclosure path stays single-instance.
    OCCLUDER = 10 # labels >= 10 are non-tool OCCLUDERS (occlusion only) — NOT grasp candidates
    if args.tool_only:
        inst_labels = sorted(int(v) for v in np.unique(labels) if args.tool_label <= v < OCCLUDER)
        if not inst_labels:
            inst_labels = [args.tool_label]
    else:
        inst_labels = [args.tool_label]
    K = len(inst_labels)
    grasps = np.full((T, K, 3), np.nan, np.float32) # per-instance grasp point
    gvalid = np.zeros((T, K), bool) # per-instance in-contact gate
    nqual = np.zeros(T, int) # #in-contact instances per frame (diagnostic)
    print(f'[grasp] {K} tool instance(s): labels {inst_labels}')

    def backproject(t, d, L):
        """3-D points (scaled camera frame) of frame-t pixels labelled L, depth-gated."""
        ys, xs = np.where(labels[t][::s, ::s] == L)
        ys, xs = ys * s, xs * s
        if len(xs) == 0:
            return np.zeros((0, 3), np.float32)
        z = d[ys, xs]
        ok = (z > args.depth_min) & (z < args.depth_max)
        ys, xs, z = ys[ok], xs[ok], z[ok]
        if len(xs) == 0:
            return np.zeros((0, 3), np.float32)
        return np.stack([(xs - CX) / FX * z, (ys - CY) / FY * z, z], 1) * args.scale

    for t in range(T):
        d = np.load(depth_files[t])
        if d.shape != (Hd, Wd): # nearest-resize depth onto the label grid
            yi = (np.arange(Hd) * d.shape[0] / Hd).astype(int)
            xi = (np.arange(Wd) * d.shape[1] / Wd).astype(int)
            d = d[np.ix_(yi, xi)]

        if args.tool_only:
            # per instance: grasp = tool point(s) nearest tissue; in-contact if within --radius
            tissue = xyz[t][np.isfinite(xyz[t]).all(1)]
            if len(tissue) == 0:
                continue
            tree = cKDTree(tissue)
            for ki, L in enumerate(inst_labels):
                tool = backproject(t, d, L)
                if len(tool) == 0:
                    continue
                dist, _ = tree.query(tool, k=1) # nearest-tissue distance per tool point
                near = dist < args.radius
                gvalid[t, ki] = bool(near.any())
                grasps[t, ki] = np.median(tool[near], 0) if near.any() else tool[int(dist.argmin())]
            nqual[t] = int(gvalid[t].sum())
            if t % 100 == 0:
                print(f'  frame {t}: in-contact instances={nqual[t]}/{K}')
            continue

        # legacy: single tool enclosed by an organ (gb_mask); writes instance 0
        tool = backproject(t, d, args.tool_label)
        if len(tool) == 0:
            continue
        gb = xyz[t][gb_mask]
        gb = gb[np.isfinite(gb).all(1)]
        if len(gb) < args.min_nb:
            continue
        tree = cKDTree(gb)
        nbrs = tree.query_ball_point(tool, args.radius)
        sel = []
        for i, nb in enumerate(nbrs):
            if len(nb) < args.min_nb:
                continue
            off = gb[nb] - tool[i] # gb directions around this tool point
            oct_id = ((off[:, 0] > 0).astype(int) << 2) | ((off[:, 1] > 0).astype(int) << 1) | (off[:, 2] > 0).astype(int)
            if len(np.unique(oct_id)) >= args.min_oct:
                sel.append(i)
        nqual[t] = len(sel)
        if sel:
            grasps[t, 0] = np.median(tool[sel], 0)
            gvalid[t, 0] = True
        elif len(nbrs): # fallback: tool point with most gb neighbours
            cnt = np.array([len(nb) for nb in nbrs])
            if cnt.max() > 0:
                grasps[t, 0] = tool[int(cnt.argmax())]
        if t % 100 == 0:
            print(f'  frame {t}: surrounded={nqual[t]:4d}  grasp={np.round(grasps[t, 0], 4)}')

    # per-instance gap-fill: carry the nearest good frame (only over frames where the instance appears)
    for ki in range(K):
        good = np.isfinite(grasps[:, ki]).all(1)
        if not good.any():
            continue # instance never seen — leave NaN, valid stays False
        idx = np.where(good)[0]
        for t in range(T):
            if not good[t]:
                grasps[t, ki] = grasps[idx[np.argmin(np.abs(idx - t))], ki]

    # primary instance = the one in contact on the most frames -> drives /tool/t (backward-compatible)
    contact_frames = gvalid.sum(0)
    primary = int(contact_frames.argmax()) if K > 1 else 0
    grasp = grasps[:, primary].copy()
    if not np.isfinite(grasp).all(1).any():
        raise SystemExit('[grasp] no frame produced a grasp point — loosen --radius / --min_nb / --min_oct')
    static = np.nanmedian(grasp, 0)
    print(f'[grasp] frames with >=1 in-contact instance: {int((nqual > 0).sum())}/{T}')
    print(f'[grasp] per-instance in-contact frames: {dict(zip(inst_labels, contact_frames.tolist()))}; '
          f'primary = label {inst_labels[primary]}')
    print(f'[grasp] primary per-frame std {np.round(np.nanstd(grasp, 0), 4)}   static {np.round(static, 4)}')

    out = args.out or os.path.splitext(os.path.expanduser(args.h5))[0] + '_grasp.npz'
    np.savez_compressed(out, grasp=grasp, static=static, nqual=nqual,
                        grasps=grasps, grasp_valid=gvalid, grasp_labels=np.array(inst_labels))
    print(f'[grasp] wrote {out}')

    if args.write_tool_t:
        freeze = args.freeze and not args.per_frame
        with h5py.File(os.path.expanduser(args.h5), 'a') as h:
            tt = h['/tool/t']
            n = min(tt.shape[0], T)
            tt[:n] = static[None] if freeze else grasp[:n] # primary instance -> /tool/t (broadcast if frozen)
            grp = h['/tool'] # + per-instance grasps for multi-tool consumers
            for nm, arr in [('grasps', grasps), ('grasp_valid', gvalid),
                            ('grasp_labels', np.array(inst_labels, np.int32))]:
                if nm in grp:
                    del grp[nm]
                grp.create_dataset(nm, data=arr)
        print(f"[grasp] wrote {'static (median)' if freeze else 'per-frame'} primary grasp -> {args.h5} /tool/t; "
              f"+ /tool/grasps (T,{K},3) /tool/grasp_valid /tool/grasp_labels")


if __name__ == '__main__':
    main()
