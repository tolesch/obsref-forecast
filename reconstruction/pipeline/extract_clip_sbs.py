"""Config-driven extractor for SIDE-BY-SIDE stereo video (e.g. UCSD recording da Vinci exports) —
the non-StereoMIS counterpart of extract_clip.py. Writes the SAME clip-folder layout, so the
whole downstream chain (sam3 annotator, build_episode.py) consumes it unchanged:

    work/clips/<name>/
      video_frames/{raw:06d}l.png , {raw:06d}r.png    cropped stereo pair (640x512)
      groundtruth.txt                                 identity poses (no kinematics available)
      meta.json                                       provenance + hand metadata
      preview_rectified.png                           first pair, epipolar sanity check

Differences from the StereoMIS extractor:
  - the source is one frame with L|R side by side (split at window.split_col), not stacked;
  - there is NO calibration: the rig is assumed already rectified (verified for UCSD: vertical
    disparity is a near-constant ~-1.2 px over 9.3k matches; see reconstruction/pipeline/UCSD_SURGERY.md), and a
    constant vertical shift window.dy_shift is applied to the right image to cancel the residual;
  - the content area (letterbox + UI band excluded) is given by window.content_top/content_h and
    centre-cropped vertically to window.out_h (use 512 to match the pipeline's native size);
  - groundtruth.txt is identity per frame — camera stillness must be checked from the images
    (reconstruction/pipeline/check_depth_physiology.py + median-flow drift, as for P2_6).

Decoding is sequential from frame 0 (never cv2 seek).

Usage:
    python reconstruction/pipeline/extract_clip_sbs.py --config reconstruction/pipeline/configs/ucsd_passive_a.yaml
"""
import argparse
import datetime
import json
import os

import cv2
import numpy as np
from omegaconf import OmegaConf
from tqdm import tqdm

from paths import CLIPS as CLIPS_ROOT, raw_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out_root', default=CLIPS_ROOT)
    args = ap.parse_args()

    c = OmegaConf.load(args.config)
    w = c.window
    name = c.name
    video = str(raw_path(w.video))
    start, num, step = int(w.start), int(w.num), int(w.step)
    split = int(w.get('split_col', 640))
    top, ch = int(w.content_top), int(w.content_h)
    out_h = int(w.get('out_h', 512))
    dy = float(w.get('dy_shift', 0.0))
    dx = float(w.get('dx_shift', 0.0)) # VERGENCE correction: a converged (display-
    # rectified) rig puts zero disparity at the convergence plane, so beyond-plane tissue has
    # NEGATIVE disparity and fx*B/d inverts/diverges. Shifting the R content LEFT by |dx| adds
    # +|dx| to every disparity, turning the pair into an equivalent parallel rig (convergence is
    # exactly a principal-point offset once rectified). Set dx negative (content left) so the
    # most-negative tissue disparity becomes comfortably positive; absolute depth then depends on
    # the nominal fx*B and this offset — anchor later (shaft diameter) if metric mm matter.
    y0 = (ch - out_h) // 2 # centre crop within the content band
    out_dir = os.path.join(os.path.expanduser(args.out_root), name)
    fdir = os.path.join(out_dir, 'video_frames')
    os.makedirs(fdir, exist_ok=True)

    M = np.float32([[1, 0, dx], [0, 1, -dy]]) # R content: +dx horizontally, -dy vertically
    selected = [start + k * step for k in range(num)]
    want = set(selected)
    last = selected[-1]

    cap = cv2.VideoCapture(video)
    pos = 0
    pbar = tqdm(total=last + 1, desc='decode->extract')
    n = 0
    while pos <= last:
        ok, fr = cap.read()
        if not ok:
            print(f'[warn] decode failed at frame {pos}')
            break
        if pos in want:
            L = fr[top:top + ch, :split]
            R = fr[top:top + ch, split:2 * split]
            if dy or dx:
                R = cv2.warpAffine(R, M, (split, ch), flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
            L, R = L[y0:y0 + out_h], R[y0:y0 + out_h]
            cv2.imwrite(os.path.join(fdir, f'{pos:06d}l.png'), L)
            cv2.imwrite(os.path.join(fdir, f'{pos:06d}r.png'), R)
            n += 1
        pos += 1
        pbar.update(1)
    pbar.close()
    cap.release()

    # identity poses, one row per kept frame (raw tx ty tz qx qy qz qw)
    with open(os.path.join(out_dir, 'groundtruth.txt'), 'w') as f:
        f.write('\n'.join(f'{i} 0 0 0 0 0 0 1' for i in selected) + '\n')

    l0 = cv2.imread(os.path.join(fdir, f'{selected[0]:06d}l.png'))
    r0 = cv2.imread(os.path.join(fdir, f'{selected[0]:06d}r.png'))
    prev = np.concatenate([l0, r0], axis=1)
    for y in range(0, out_h, 40):
        cv2.line(prev, (0, y), (prev.shape[1], y), (0, 255, 0), 1)
    cv2.imwrite(os.path.join(out_dir, 'preview_rectified.png'), prev)

    mp = os.path.join(out_dir, 'meta.json')
    prevm = {}
    if os.path.exists(mp):
        try:
            prevm = json.load(open(mp))
        except Exception:
            prevm = {}
    meta = dict(
        name=name, surgery=str(w.get('surgery', 'UCSD')),
        organ=prevm.get('organ', str(w.get('organ', ''))),
        n_grasp_tools=prevm.get('n_grasp_tools', None),
        n_manip_tools=prevm.get('n_manip_tools', None),
        raw_dir=video,
        raw_start=selected[0], raw_end=selected[-1], step=step,
        n_frames=n, width=split, height=out_h,
        created=datetime.datetime.now().isoformat(timespec='seconds'),
        rectified_intrinsics=dict(
            fx=float(c.depth.fx) if 'depth' in c else None,
            fy=float(c.depth.fx) if 'depth' in c else None,
            cx=split / 2, cy=out_h / 2,
            stereo_baseline_m=float(c.depth.baseline_m) if 'depth' in c else None,
            note='NOMINAL: no calibration exists for this source. fx from MASt3R pointmap '
                 'inversion (+-20%); baseline is a plausible guess; cx,cy assumed centred. '
                 'Absolute scale unanchored — pin via instrument shaft diameter when needed. '
                 'See reconstruction/pipeline/UCSD_SURGERY.md.'),
        layout=dict(
            video_frames='{raw:06d}l.png + {raw:06d}r.png  (side-by-side split, content crop)',
            groundtruth='raw 0 0 0 0 0 0 1  (IDENTITY - no camera kinematics for this source)',
            sam_labels='{raw:06d}.png  (written later by sam3_track_web.py)'),
        note=prevm.get('note', str(w.get('note', ''))),
    )
    json.dump(meta, open(mp, 'w'), indent=2)
    print(f'[extract-sbs] {name}: {n} pairs {split}x{out_h} -> {out_dir}')


if __name__ == '__main__':
    main()
