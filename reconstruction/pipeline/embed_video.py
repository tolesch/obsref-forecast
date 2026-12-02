"""Embed the rectified video frames + segmentation label maps INTO an episode h5,
so the viewer needs only --ep_dir (no --frames_dir/--labelmaps).

Writes:
  /video/frames  (T,) vlen uint8  — JPEG-encoded left frames (compact)
  /video/labels  (T,H,W) uint8    — segmentation label maps (optional)

Usage:
  python reconstruction/pipeline/embed_video.py --h5 <episode.h5> \
      --frames_dir <seq>/video_frames --labelmaps data/seg/<name>_labelmaps.npz
"""
import argparse
import glob
import os

import cv2
import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h5', required=True)
    ap.add_argument('--frames_dir', required=True)
    ap.add_argument('--labelmaps', default=None)
    ap.add_argument('--quality', type=int, default=85)
    args = ap.parse_args()

    frames = sorted(glob.glob(os.path.join(os.path.expanduser(args.frames_dir), '*l.png')))
    labels = np.load(os.path.expanduser(args.labelmaps))['labels'] if args.labelmaps else None
    T = len(frames)
    assert T, f'no frames in {args.frames_dir}'

    with h5py.File(os.path.expanduser(args.h5), 'a') as h:
        T = min(T, h['/tracked/tissue_xyz'].shape[0])
        frames = frames[:T]
        if '/video' in h:
            del h['/video']
        g = h.create_group('video')
        ds = g.create_dataset('frames', (T,), dtype=h5py.vlen_dtype(np.uint8))
        for i, f in enumerate(frames):
            ok, buf = cv2.imencode('.jpg', cv2.imread(f), [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            ds[i] = np.frombuffer(buf, np.uint8)
        nbytes = sum(len(ds[i]) for i in range(T))
        if labels is not None:
            g.create_dataset('labels', data=labels[:T], compression='gzip', compression_opts=4)
        print(f'[embed] /video/frames {T} JPEGs ({nbytes/1e6:.1f} MB)'
              + (f' + /video/labels {labels[:T].shape}' if labels is not None else ''))


if __name__ == '__main__':
    main()
