"""Fill the un-segmented frames of a step-1 clip from their already-segmented neighbours.

After converting a clip from step 2 (odd frames) to step 1 (every frame), the even frames
have no sam_labels. Since consecutive frames are 1/30 s apart, the tool barely moves — so
each un-segmented frame can be filled from the SAM masks of the nearest segmented frames
instead of re-running the annotator. NO SAM / GPU: it just copies the existing PNGs. Modes:
  union (default): mask = tool labels of the PREVIOUS segmented frame, with any gaps filled
                   from the NEXT segmented frame -> covers the tool at both bracketing
                   positions. Safest for occlusion / tool-removal; preserves per-instance
                   labels (prev priority).
  copy:           mask = the single NEAREST segmented frame (exact labels, tool ~half a
                   frame off). Best when the tool is essentially static (passive clips).

COVERAGE GUARD: a clip is only filled if its segmented frames are DENSE — i.e. every gap is
small. If the farthest un-segmented frame is more than --max_gap frames from a segmented
neighbour, the clip is only PARTIALLY segmented and filling would EXTRAPOLATE (as happened to
P2_7): it is SKIPPED (segment it properly first, or pass --force to fill anyway). A fully
odd-segmented clip has max gap 1 (each even frame is 1 away), so it always passes.

Usage:
  python reconstruction/pipeline/fill_even_masks.py --clip P3_passive_full          # one clip
  python reconstruction/pipeline/fill_even_masks.py --all                           # every clip
  python reconstruction/pipeline/fill_even_masks.py --all --mode copy               # nearest-frame copy
  python reconstruction/pipeline/fill_even_masks.py --clip X --max_gap 4            # allow bigger gaps
"""
import argparse
import bisect
import glob
import os
import re

import cv2
import numpy as np

from paths import CLIPS as CLIPS_ROOT
TOOL = 3


def fill_clip(clip_dir, mode='union', max_gap=2, force=False):
    fd, sd = os.path.join(clip_dir, 'video_frames'), os.path.join(clip_dir, 'sam_labels')
    all_raws = sorted(int(re.search(r'(\d+)l\.png$', os.path.basename(p)).group(1))
                      for p in glob.glob(os.path.join(fd, '*l.png')))
    seg = sorted(int(re.search(r'(\d+)\.png$', os.path.basename(p)).group(1))
                 for p in glob.glob(os.path.join(sd, '*.png')))
    if not all_raws or not seg:
        return dict(status='empty', filled=0, nseg=len(seg), ntot=len(all_raws), gap=0)
    segset = set(seg)
    todo = [r for r in all_raws if r not in segset]
    if not todo:
        return dict(status='complete', filled=0, nseg=len(seg), ntot=len(all_raws), gap=0)

    # coverage guard: farthest an un-segmented frame sits from a segmented neighbour
    def nearest_dist(r):
        i = bisect.bisect_left(seg, r)
        ds = [seg[i] - r] if i < len(seg) else []
        if i > 0:
            ds.append(r - seg[i - 1])
        return min(ds)

    max_dist = max(nearest_dist(r) for r in todo)
    if max_dist > max_gap and not force:
        return dict(status='skipped', filled=0, nseg=len(seg), ntot=len(all_raws), gap=max_dist)

    cache = {}

    def m(r):
        if r not in cache:
            cache[r] = cv2.imread(os.path.join(sd, f'{r:06d}.png'), 0)
        return cache[r]

    filled = 0
    for r in todo:
        i = bisect.bisect_left(seg, r)
        prev = seg[i - 1] if i > 0 else None
        nxt = seg[i] if i < len(seg) else None
        if mode == 'copy':
            use = prev if (nxt is None or (prev is not None and r - prev <= nxt - r)) else nxt
            out = m(use)
        else: # union: prev labels, gaps from next
            pm, nm = (m(prev) if prev is not None else None), (m(nxt) if nxt is not None else None)
            if pm is None:
                out = nm
            elif nm is None:
                out = pm
            else:
                out = np.where(pm >= TOOL, pm, np.where(nm >= TOOL, nm, 0)).astype(np.uint8)
        if out is None:
            continue
        cv2.imwrite(os.path.join(sd, f'{r:06d}.png'), out)
        filled += 1
    return dict(status='filled', filled=filled, nseg=len(seg), ntot=len(all_raws), gap=max_dist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clips_root', default=CLIPS_ROOT)
    ap.add_argument('--clip', default=None, help='one clip name; omit with --all for every clip')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--mode', default='union', choices=['union', 'copy'])
    ap.add_argument('--max_gap', type=int, default=2,
                    help='skip a clip if any un-segmented frame is > this many frames from a segmented '
                         'neighbour (partial segmentation -> would extrapolate). Full odd coverage = gap 1.')
    ap.add_argument('--force', action='store_true', help='fill even when the coverage guard would skip')
    args = ap.parse_args()
    root = os.path.expanduser(args.clips_root)
    clips = ([args.clip] if args.clip else
             [os.path.basename(d) for d in sorted(glob.glob(os.path.join(root, '*'))) if os.path.isdir(d)])
    for nm in clips:
        d = os.path.join(root, nm)
        if not os.path.isdir(os.path.join(d, 'sam_labels')):
            continue
        r = fill_clip(d, args.mode, args.max_gap, args.force)
        s = r['status']
        if s == 'empty':
            msg = 'no masks to propagate from — segment first'
        elif s == 'complete':
            msg = f'already complete ({r["nseg"]}/{r["ntot"]})'
        elif s == 'skipped':
            msg = (f'SKIPPED — partial segmentation (max gap {r["gap"]} > {args.max_gap} frames); '
                   f'segment it properly, or pass --force')
        else:
            msg = f'filled {r["filled"]} -> {r["nseg"] + r["filled"]}/{r["ntot"]} (max gap {r["gap"]})'
        print(f'{nm:28s} {msg}')


if __name__ == '__main__':
    main()
