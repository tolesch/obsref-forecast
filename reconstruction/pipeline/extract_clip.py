"""Config-driven per-clip extractor — cut + stereo-rectify a raw StereoMIS window into a
self-contained per-clip folder under work/clips/<name>/.

Endotrack-free: a pure cv2/numpy port of online_endo_track's prepare_raw_sequence.py, run in
the `neurop` env. Replaces build_episode.py's old `window` step (which shelled into endotrack).

Reads the clip's build config `window` block and writes:
    work/clips/<name>/
      video_frames/{raw:06d}l.png , {raw:06d}r.png   rectified stereo pair, REAL raw-frame names
      gt_masks/{raw:06d}l.png                          rectified GT tool mask (from the raw dataset)
      groundtruth.txt                                  camera poses, one row per kept frame, in order
      meta.json                                        provenance (surgery, raw range, step, source)
      preview_rectified.png                            first pair, epipolar sanity check
    (the SAM3 annotator later writes sam_labels/{raw:06d}.png into the same folder)

Frame selection: raw i = start + k*step, k in [0, num) — EVERY frame in the window is kept.
(GT masks exist on ODD raw frames only, so gt_masks/ is sparse when step=1; that is fine —
the pipeline uses the SAM masks in sam_labels/, and gt_masks/ is only a fallback.)

Decoding is SEQUENTIAL from frame 0, never cv2 seek: cap.set(CAP_PROP_POS_FRAMES) is NOT
frame-accurate on the P2 IFBS videos (lands on the wrong frame and get() misreports it),
which silently extracted the wrong scene. Slower, but correct.

Usage:
    python reconstruction/pipeline/extract_clip.py \
        --config reconstruction/pipeline/configs/p3_manip_long.yaml
"""
import argparse
import configparser
import datetime
import json
import os

import cv2
import numpy as np
from omegaconf import OmegaConf
from tqdm import tqdm

from paths import CLIPS as CLIPS_ROOT, raw_path


def load_calib(ini_path):
    c = configparser.ConfigParser()
    c.read(ini_path)

    def K(s):
        return np.array([[float(c[s]['fc_x']), 0, float(c[s]['cc_x'])],
                         [0, float(c[s]['fc_y']), float(c[s]['cc_y'])],
                         [0, 0, 1]], dtype=np.float64)

    def dist(s):
        return np.array([float(c[s][f'kc_{i}']) for i in range(5)], dtype=np.float64)

    Kl, Kr = K('StereoLeft'), K('StereoRight')
    dl, dr = dist('StereoLeft'), dist('StereoRight')
    R = np.array([float(c['StereoRight'][f'R_{i}']) for i in range(9)]).reshape(3, 3)
    T = np.array([float(c['StereoRight'][f'T_{i}']) for i in range(3)], dtype=np.float64)
    res = (int(c['StereoLeft']['res_x']), int(c['StereoLeft']['res_y']))
    return Kl, dl, Kr, dr, R, T, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, help='per-clip build yaml (reads the window block)')
    ap.add_argument('--out_root', default=CLIPS_ROOT, help='parent dir for the per-clip folder')
    args = ap.parse_args()

    c = OmegaConf.load(args.config)
    w = c.window
    name = c.name
    raw_dir = str(raw_path(w.raw_dir))
    start, num, step = int(w.start), int(w.num), int(w.step)
    W, H = int(w.get('width', 640)), int(w.get('height', 512))
    alpha = float(w.get('alpha', 0.0))
    swap_lr = bool(w.get('swap_lr', False))
    out_dir = os.path.join(os.path.expanduser(args.out_root), name)
    surgery = os.path.basename(raw_dir.rstrip('/'))

    # --- calibration + rectification (identical recipe to prepare_raw_sequence) ---
    Kl, dl, Kr, dr, R, T, raw_res = load_calib(os.path.join(raw_dir, 'StereoCalibration.ini'))
    baseline_mm = float(np.linalg.norm(T))
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        Kl, dl, Kr, dr, raw_res, R, T,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha, newImageSize=(W, H))
    fx, fy, cx, cy = float(P1[0, 0]), float(P1[1, 1]), float(P1[0, 2]), float(P1[1, 2])
    stereo_baseline = fx * baseline_mm
    print(f'[extract] {name} | seq {surgery} | rectified {W}x{H} '
          f'fx={fx:.3f} cx={cx:.3f} cy={cy:.3f} baseline={baseline_mm:.3f}mm')
    mapLx, mapLy = cv2.initUndistortRectifyMap(Kl, dl, R1, P1, (W, H), cv2.CV_32FC1)
    mapRx, mapRy = cv2.initUndistortRectifyMap(Kr, dr, R2, P2, (W, H), cv2.CV_32FC1)

    # --- poses ---
    with open(os.path.join(raw_dir, 'groundtruth.txt')) as f:
        gt_lines = [ln for ln in f.read().splitlines() if ln.strip() and not ln.startswith('#')]

    # --- selected raw frames --- (GT masks are OPTIONAL now: recon is full-frame + SAM removal, so
    # we no longer skip maskless frames — this enables step 1 / every-frame extraction. GT masks are
    # still written where they exist, purely as reference.)
    mask_dir = os.path.join(raw_dir, 'masks')
    selected = []
    for k in range(num):
        i = start + k * step
        if i >= len(gt_lines):
            print(f'[warn] frame {i} beyond groundtruth ({len(gt_lines)} rows); stopping at {len(selected)}')
            break
        selected.append(i)
    if not selected:
        raise SystemExit('No selectable frames (check start / groundtruth range).')
    n_masks = sum(os.path.isfile(os.path.join(mask_dir, f'{i:06d}l.png')) for i in selected)
    print(f'[extract] {len(selected)} frames: raw {selected[0]}..{selected[-1]} step {step}')

    fdir = os.path.join(out_dir, 'video_frames')
    mdir = os.path.join(out_dir, 'gt_masks')
    os.makedirs(fdir, exist_ok=True)
    os.makedirs(mdir, exist_ok=True)

    # --- decode sequentially from frame 0 (frame-ACCURATE) ---
    # cap.set(CAP_PROP_POS_FRAMES, n) is NOT frame-accurate for some StereoMIS videos
    # (the P2 IFBS_ENDOSCOPE parts seek to the wrong frame and get() still reports success),
    # so seeking would silently mislabel every frame. Decoding from 0 is always correct; the
    # pre-roll to `start` is discarded. (P3/P1 seek fine, but decoding from 0 is safe for all.)
    cap = cv2.VideoCapture(os.path.join(raw_dir, w.get('video_file', 'video.mp4')))
    half = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) // 2
    want = set(selected)
    order = {i: k for k, i in enumerate(selected)} # raw -> position (for pose ordering)
    gt_out = [None] * len(selected)
    pos, last = int(w.get('first_frame', 0)), selected[-1]
    pbar = tqdm(total=last + 1, desc='decode->extract')
    while pos <= last:
        ok, frame = cap.read()
        if not ok:
            print(f'[warn] decode failed at frame {pos}')
            break
        if pos in want:
            top, bot = frame[:half], frame[half:half * 2]
            left_raw, right_raw = (bot, top) if swap_lr else (top, bot)
            left = cv2.remap(left_raw, mapLx, mapLy, cv2.INTER_LINEAR)
            right = cv2.remap(right_raw, mapRx, mapRy, cv2.INTER_LINEAR)
            # REAL-raw naming (fixes the old 0-based vs real-raw split)
            cv2.imwrite(os.path.join(fdir, f'{pos:06d}l.png'), left)
            cv2.imwrite(os.path.join(fdir, f'{pos:06d}r.png'), right)
            mraw = os.path.join(mask_dir, f'{pos:06d}l.png') # GT masks exist on odd frames only; optional now
            if os.path.exists(mraw):
                m = cv2.remap(cv2.imread(mraw, cv2.IMREAD_GRAYSCALE), mapLx, mapLy, cv2.INTER_NEAREST)
                cv2.imwrite(os.path.join(mdir, f'{pos:06d}l.png'), (m > 0).astype(np.uint8) * 255)
            toks = gt_lines[pos].replace(',', ' ').replace('\t', ' ').split()
            gt_out[order[pos]] = ' '.join([str(pos)] + toks[1:]) # index token = real raw (unused by load_poses)
        pos += 1
        pbar.update(1)
    pbar.close()
    cap.release()

    with open(os.path.join(out_dir, 'groundtruth.txt'), 'w') as f:
        f.write('\n'.join(g for g in gt_out if g is not None) + '\n')

    # first rectified pair preview (green lines should cross the same anatomy in L|R)
    l0 = cv2.imread(os.path.join(fdir, f'{selected[0]:06d}l.png'))
    r0 = cv2.imread(os.path.join(fdir, f'{selected[0]:06d}r.png'))
    prev = np.concatenate([l0, r0], axis=1)
    for y in range(0, H, 40):
        cv2.line(prev, (0, y), (prev.shape[1], y), (0, 255, 0), 1)
    cv2.imwrite(os.path.join(out_dir, 'preview_rectified.png'), prev)

    # HAND-annotated fields (edit these by hand): read any existing values first so re-extraction
    # never clobbers them. Defaults are guesses to fill in / correct.
    mp = os.path.join(out_dir, 'meta.json')
    prev = {}
    if os.path.exists(mp):
        try:
            prev = json.load(open(mp))
        except Exception:
            prev = {}
    organ = prev.get('organ', 'liver' if 'liver' in name else 'gallbladder' if name.startswith('P3') else '')
    n_grasp_tools = prev.get('n_grasp_tools', None) # set by hand
    n_manip_tools = prev.get('n_manip_tools', 0 if 'passive' in name else None) # passive=0; manip: set by hand

    meta = dict(
        name=name, surgery=surgery,
        organ=organ, # HAND: anatomical structure in view (e.g. gallbladder, liver)
        n_grasp_tools=n_grasp_tools, # HAND: # tools GRASPING/contacting tissue (static or moving)
        n_manip_tools=n_manip_tools, # HAND: # tools actively MANIPULATING tissue (subset of grasping; 0=passive)
        raw_dir=raw_dir,
        raw_start=int(selected[0]), raw_end=int(selected[-1]), step=step,
        n_frames=len(selected), width=W, height=H,
        created=datetime.datetime.now().isoformat(timespec='seconds'),
        rectified_intrinsics=dict(fx=fx, fy=fy, cx=cx, cy=cy, stereo_baseline=stereo_baseline),
        layout=dict(
            video_frames='{raw:06d}l.png + {raw:06d}r.png  (rectified stereo pair)',
            gt_masks='{raw:06d}l.png  (rectified GT tool mask, 0/255)',
            groundtruth='raw tx ty tz qx qy qz qw  (one row per frame, in order)',
            sam_labels='{raw:06d}.png tool=3  (written later by sam3_track_web.py)'),
    )
    json.dump(meta, open(mp, 'w'), indent=2)

    print(f'[extract] -> {out_dir}')
    print(f'[extract]   video_frames/ ({len(selected)} pairs) · gt_masks/ · groundtruth.txt · meta.json')
    print(f'[extract]   next: segment the tool with sam3_track_web.py --clip {name}, then build_episode --config ...')


if __name__ == '__main__':
    main()
