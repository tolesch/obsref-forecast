"""Build a labelmaps npz (T,H,W uint8; 0=bg 1=gallbladder 2=liver 3=tool) from the
precomputed DeepLabv3+ per-frame segmentation (`StereoMIS_0_0_1_deeplab_seg/<seq>/labels/`),
for the fs_alltracker episode pipeline. A drift-free, per-frame alternative to the SAM2
step (`sam2_segment_passive.py`): the deeplab labels are computed independently per frame
on the same rectified left-camera space (640x512, StereoRectifier), so they register with
the episode frames (gallbladder IoU vs SAM2 ~0.84) and use the same class ids.

Maps episode frame i -> raw video frame (start + i*step) -> labels/{raw:06d}.png. Output
npz matches the SAM2 labelmaps format (keys `labels`, `names`) so all downstream consumers
(recon_to_episode tool occlusion, lift_passive_segmentation, embed_video) work unchanged.

Run (via build_episode.py with seg.source: deeplab), or standalone:
  python reconstruction/pipeline/deeplab_to_labelmaps.py \
      --labels_dir <deeplab label folder> \
      --start 1 --num 600 --step 2 --out data/seg/P3_passive_long_labelmaps.npz
"""
import argparse
import os

import cv2
import numpy as np

NAMES = np.array(['other', 'gallbladder', 'liver', 'tool'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels_dir', required=True, help='deeplab <seq>/labels dir (raw-frame-named PNGs)')
    ap.add_argument('--start', type=int, required=True, help='raw frame index of episode frame 0')
    ap.add_argument('--num', type=int, required=True, help='number of episode frames')
    ap.add_argument('--step', type=int, required=True, help='raw-frame stride per episode frame')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    d = os.path.expanduser(a.labels_dir)

    labs, missing = [], []
    for i in range(a.num):
        raw = a.start + i * a.step
        p = os.path.join(d, f'{raw:06d}.png')
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE) if os.path.exists(p) else None
        if img is None:
            missing.append(raw)
            labs.append(labs[-1] if labs else None) # carry-forward; fixed below if leading
        else:
            labs.append(img)
    if labs[0] is None: # no leading frame -> fill zeros at the ref shape
        ref = next((l for l in labs if l is not None), None)
        if ref is None:
            raise SystemExit(f'[deeplab-lm] no label PNGs found under {d} for the requested range')
        labs = [l if l is not None else np.zeros_like(ref) for l in labs]
    L = np.stack(labs).astype(np.uint8)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, labels=L, names=NAMES)
    sh = {NAMES[k]: round(float((L == k).mean()), 3) for k in range(4)}
    print(f'[deeplab-lm] {a.num} frames, raw {a.start}..{a.start + (a.num - 1) * a.step} (step {a.step}); '
          f'shape {L.shape}; {len(missing)} missing; px-share {sh}')
    print(f'[deeplab-lm] wrote {a.out}')


if __name__ == '__main__':
    main()
