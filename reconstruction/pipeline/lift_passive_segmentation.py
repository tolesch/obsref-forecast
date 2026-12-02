"""Lift per-frame SAM2 label maps onto the tracked point cloud of a passive
episode H5, by projecting each point's tracked position into every frame and
majority-voting its label.

Writes into the H5:
  /static/seg_rgb   (N,3) uint8  per-point colour (for the viewer's seg mode)
  attr seg_legend   json [[name,[r,g,b]],...]
and a sidecar npz {labels (N,), names, colors} next to the H5.

The cloud xyz and the camera poses share online_endo_track's world frame
(camera-0 relative, scaled by `scale`), and the rectified intrinsics match the
label maps' 640x512 — so projection is consistent.

Usage:
  python reconstruction/pipeline/lift_passive_segmentation.py \
    --h5 work/episodes/reference_episode_P3_passive_10s.h5 \
    --seq_dir work/clips/P3_passive_full \
    --labelmaps data/seg/P3_passive_10s_labelmaps.npz
"""
import argparse
import json
import os

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

# label id -> (name, RGB) ; ids match sam2_segment_passive.py (0 other,1 gb,2 liver,3 tool)
LEGEND = [
    ('other', [0, 0, 0]),
    ('gallbladder', [105, 38, 209]),
    ('liver', [224, 3, 117]),
    ('tool', [0, 255, 0]),
]


def load_poses(gt_path, n, scale):
    """Replicate online_endo_track datasets.load_poses: c2w, camera-0 relative, *scale."""
    rows = []
    with open(gt_path) as f:
        for ln in f:
            ln = ln.strip()
            if ln and not ln.startswith('#'):
                rows.append([float(v) for v in ln.replace(',', ' ').split()])
    rows = rows[:n]
    trans = np.array([r[1:4] for r in rows])
    quat = np.array([r[4:8] for r in rows])
    P = np.tile(np.eye(4), (len(rows), 1, 1))
    P[:, :3, :3] = Rotation.from_quat(quat).as_matrix()
    P[:, :3, 3] = trans
    P = np.linalg.inv(P[0])[None] @ P
    P[:, :3, 3] *= scale
    return P # (n,4,4) c2w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h5', required=True)
    ap.add_argument('--seq_dir', required=True, help='Has groundtruth.txt (camera poses).')
    ap.add_argument('--labelmaps', required=True, help='npz with labels (T,H,W).')
    ap.add_argument('--scale', type=float, default=10.0)
    ap.add_argument('--fx', type=float, default=577.5528)
    ap.add_argument('--fy', type=float, default=577.5528)
    ap.add_argument('--cx', type=float, default=326.3471)
    ap.add_argument('--cy', type=float, default=250.3300)
    ap.add_argument('--out_npz', default=None)
    args = ap.parse_args()

    lm = np.load(os.path.expanduser(args.labelmaps))['labels'] # (T,H,W) uint8
    T, H, W = lm.shape
    with h5py.File(os.path.expanduser(args.h5), 'r') as h:
        xyz = h['/tracked/tissue_xyz'][:] # (Tf,N,3)
    Tf, N, _ = xyz.shape
    T = min(T, Tf)
    print(f'[lift] frames={T} points={N} maps={W}x{H}')

    poses = load_poses(os.path.join(os.path.expanduser(args.seq_dir), 'groundtruth.txt'), T, args.scale)
    K = np.array([[args.fx, 0, args.cx], [0, args.fy, args.cy], [0, 0, 1]])

    nclass = len(LEGEND)
    votes = np.zeros((N, nclass), np.int32)
    for t in range(T):
        w2c = np.linalg.inv(poses[t])
        pc = xyz[t] @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        ok = z > 1e-6
        px = np.full(N, -1, int); py = np.full(N, -1, int)
        px[ok] = np.round(args.fx * pc[ok, 0] / z[ok] + args.cx).astype(int)
        py[ok] = np.round(args.fy * pc[ok, 1] / z[ok] + args.cy).astype(int)
        inb = ok & (px >= 0) & (px < W) & (py >= 0) & (py < H)
        lab = np.zeros(N, int)
        lab[inb] = lm[t, py[inb], px[inb]]
        # labelmaps keep raw SAM values (0 bg, 1 gb, 2 liver, 3-9 tool instances, 10+ occluder);
        # collapse every tool/occluder instance onto the single 'tool' class so the vote index
        # stays within LEGEND (4 classes). Anatomy classes 1/2 (deeplab) pass through unchanged.
        np.minimum(lab, nclass - 1, out=lab)
        np.add.at(votes, (np.arange(N), lab), 1)

    labels = votes.argmax(1).astype(np.uint8)
    colors = np.array([c for _, c in LEGEND], np.uint8)
    seg_rgb = colors[labels]
    counts = {LEGEND[k][0]: int((labels == k).sum()) for k in range(nclass)}
    print(f'[lift] per-point label counts: {counts}')

    # sidecar npz first (never blocked) so the computation is never lost
    out_npz = args.out_npz or os.path.splitext(os.path.expanduser(args.h5))[0] + '_seglabels.npz'
    np.savez_compressed(out_npz, labels=labels, seg_rgb=seg_rgb,
                        names=np.array([n for n, _ in LEGEND]), colors=colors)
    print(f'[lift] wrote {out_npz}')

    try:
        with h5py.File(os.path.expanduser(args.h5), 'a') as h:
            if '/static/seg_rgb' in h:
                del h['/static/seg_rgb']
            h['/static'].create_dataset('seg_rgb', data=seg_rgb,
                                        compression='gzip', compression_opts=4)
            h.attrs['seg_legend'] = json.dumps(LEGEND)
        print(f'[lift] wrote /static/seg_rgb + seg_legend into {args.h5}')
    except (OSError, BlockingIOError) as e:
        print(f'[lift] could not write H5 (likely open in the viewer): {e}\n'
              f'[lift] labels are safe in {out_npz}; close the viewer and re-run to embed seg_rgb.')


if __name__ == '__main__':
    main()
