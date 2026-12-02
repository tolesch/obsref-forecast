"""Instrument label PNGs from the trained segmenter — replaces the manual SAM 3 pass.

Writes `<clip>/sam_labels/{raw:06d}.png` in the SAM3-annotator convention (instance ids 3..N,
0 background), so the whole existing chain — build_episode --only seg, recon_to_episode tool
removal, lift, derive_tooltip_grasp — runs unchanged on clips that were never hand-annotated
(the Open-H keepers: 40 clips, which is exactly the volume that made hand annotation the
bottleneck).

Instances: the segmenter is binary, so connected components are matched frame-to-frame by IoU
(greedy, best-first) to keep each instrument's id stable over time; a track survives occlusion
gaps up to --gap frames, and retired ids are recycled so ids stay small. Components touching a
crossing instrument merge for those frames — the id follows the larger overlap and re-splits
after; good enough for tool REMOVAL and tip derivation, not for identity-critical analysis.

The corner UI badges and synthetic-colour overlay are removed by tool_seg_infer.mask() before
components are formed (they cost 4-6 phantom components per frame when left in).

Run (env `sam`):
  python reconstruction/pipeline/tool_seg_labelmaps.py --clip OPENH_ep000076
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

from tool_seg_infer import mask as tool_mask # noqa: E402

from paths import CLIPS # noqa: E402


def components(m, min_frac):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    out = []
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] >= min_frac * m.size:
            out.append(lab == k)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip', required=True)
    ap.add_argument('--min_frac', type=float, default=0.003,
                    help='min component area as a fraction of the frame')
    ap.add_argument('--gap', type=int, default=30,
                    help='frames a track survives unseen (occlusion) before its id retires')
    ap.add_argument('--iou_match', type=float, default=0.10)
    ap.add_argument('--preview_every', type=int, default=300)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()

    seq = f'{CLIPS}/{a.clip}'
    frames = sorted(glob.glob(f'{seq}/video_frames/*l.png'))
    assert frames, f'no frames in {seq}/video_frames'
    ldir = f'{seq}/sam_labels'
    os.makedirs(ldir, exist_ok=True)

    tracks = {} # id -> dict(mask=bool array, last=frame index)
    previews = []
    n_written = 0
    for t, fp in enumerate(frames):
        raw = int(os.path.basename(fp)[:-5])
        dst = f'{ldir}/{raw:06d}.png'
        if not a.force and os.path.exists(dst):
            continue
        im = cv2.imread(fp)
        comps = components(tool_mask(im).astype(bool), a.min_frac)

        # greedy best-IoU matching against live tracks
        used_tracks, assigned = set(), {}
        cand = []
        for ci, c in enumerate(comps):
            for tid, tr in tracks.items():
                if t - tr['last'] > a.gap or tid in used_tracks:
                    continue
                inter = (c & tr['mask']).sum()
                if inter == 0:
                    continue
                iou = inter / (c | tr['mask']).sum()
                if iou >= a.iou_match:
                    cand.append((iou, ci, tid))
        for iou, ci, tid in sorted(cand, reverse=True):
            if ci in assigned or tid in used_tracks:
                continue
            assigned[ci] = tid
            used_tracks.add(tid)
        for ci, c in enumerate(comps):
            if ci not in assigned:
                # new instrument: lowest free id in 3..9 — ids >= 10 mean OCCLUDER to the
                # annotator convention and derive_tooltip_grasp drops them from the tool set,
                # so segmenter flicker must never push instrument ids into double digits
                free = [tid for tid in range(3, 10)
                        if tid not in tracks or t - tracks[tid]['last'] > a.gap
                        if tid not in used_tracks]
                if free:
                    assigned[ci] = free[0]
                else:
                    # no free slot: attach to the best-overlapping live track even below the
                    # match threshold (flicker fragment), else to the stalest track
                    best, biou = None, -1.0
                    for tid, tr in tracks.items():
                        if tid in used_tracks:
                            continue
                        iou = (c & tr['mask']).sum() / max((c | tr['mask']).sum(), 1)
                        if iou > biou:
                            best, biou = tid, iou
                    assigned[ci] = best if best is not None else \
                        min(tracks, key=lambda k: tracks[k]['last'])
                used_tracks.add(assigned[ci])
            tracks[assigned[ci]] = dict(mask=comps[ci], last=t)

        lab = np.zeros(im.shape[:2], np.uint8)
        for ci, c in enumerate(comps):
            lab[c] = assigned[ci]
        cv2.imwrite(dst, lab)
        n_written += 1
        if a.preview_every and t % a.preview_every == 0:
            vis = im.copy()
            for ci, c in enumerate(comps):
                col = np.array([(40, 230, 40), (60, 60, 240), (240, 180, 40),
                                (40, 210, 240), (240, 90, 220)][(assigned[ci] - 3) % 5])
                vis[c] = (0.5 * vis[c] + 0.5 * col).astype(np.uint8)
                ys, xs = np.where(c)
                cv2.putText(vis, str(assigned[ci]), (int(xs.mean()), int(ys.mean())),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            previews.append(vis)
        if t % 200 == 0:
            print(f'  {t}/{len(frames)} ({len(comps)} comp)', flush=True)

    if previews:
        cv2.imwrite(f'{seq}/toolseg_preview.png', np.concatenate(previews[:6], axis=1))
    print(f'[labelmaps] {a.clip}: wrote {n_written} label pngs -> {ldir} '
          f'(preview {seq}/toolseg_preview.png)')


if __name__ == '__main__':
    main()
