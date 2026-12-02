"""Config-driven FS + AllTracker episode builder.

Reads a YAML (reconstruction/pipeline/configs/*.yaml) and runs the whole chain end-to-end,
dispatching each step into its own conda env. Endotrack-free — frames are extracted BEFORE this by
reconstruction/pipeline/extract_clip.py and the tool is segmented by reconstruction/pipeline/sam3_track_web.py, both
writing into work/clips/<name>/. The three-command flow:

    python reconstruction/pipeline/extract_clip.py --config <cfg>.yaml                 # -> work/clips/<name>/
    conda run -n sam3 python reconstruction/pipeline/sam3_track_web.py --clip <name>   # -> sam_labels/
    python reconstruction/pipeline/build_episode.py --config <cfg>.yaml

Steps (env): FS depth(foundation_stereo) -> AllTracker keyframes(tapip) ->
reconstruct(neurop) -> seg labelmaps(neurop) -> episode(neurop) -> seg lift(neurop) ->
tool tip(neurop) -> embed(neurop). Reads the extracted clip's video_frames/ + gt_masks/
+ sam_labels/; touches zero endotrack code.

Flags: --dry_run prints commands; --skip_existing reuses artifacts already on disk;
--only a,b,c runs just those steps (depth,tracks,recon,seg,episode,lift,tooltip,embed).
Run from the repository root (this script lives in reconstruction/pipeline/).
"""
import argparse
import glob
import os
import subprocess
import sys

import cv2
from omegaconf import OmegaConf

from paths import (ALLTRACKER as AT, CLIPS as CLIPS_ROOT, ENV_ALLTRACKER, ENV_FOUNDATION_STEREO,
                   ENV_MAIN, EPISODES, FOUNDATION_STEREO as FS,
                   FOUNDATION_STEREO_CHECKPOINT as FS_CKPT, INTERMEDIATE as WORK_ROOT, RECON,
                   REPO as NX, SEG)
# Per-clip build intermediates (FoundationStereo depth, AllTracker tracks, mp4). DURABLE — these
# are raw model outputs worth keeping/inspecting, so they must not sit in /tmp.

DRY = False


def run(env, cwd, args, nonfatal=False):
    cmd = ['conda', 'run', '--no-capture-output', '-n', env, 'python'] + [str(a) for a in args]
    print(f'\n[{env}] (cd {os.path.basename(cwd)}) {" ".join(cmd[5:])}', flush=True)
    if DRY:
        return
    rc = subprocess.run(cmd, cwd=cwd, check=not nonfatal)
    if nonfatal and rc.returncode != 0:
        print(f'[warn] step failed (rc={rc.returncode}) — continuing (non-fatal)', flush=True)


def flat_pts(pairs):
    return [f'{int(x)},{int(y)}' for x, y in pairs]


def main():
    global DRY
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--dry_run', action='store_true')
    ap.add_argument('--skip_existing', action='store_true')
    ap.add_argument('--only', default=None, help='Comma list: depth,tracks,recon,seg,episode,lift,tooltip,embed')
    ap.add_argument('--grasp_exempt_h5', default=None,
                    help='file with the hand-selected /boundary/grasp_ids (obsref-raw/annotations/'
                         'boundary/<episode>.h5); default: a previous build of this episode')
    ap.add_argument('--deeplab_dir', default=None,
                    help='override the tool-mask labels dir (default <clip>/sam_labels, from the SAM3 annotator)')
    ap.add_argument('--work_root', default=os.environ.get('FSAT_WORK_ROOT', WORK_ROOT),
                    help='where the per-clip depth/tracks/mp4 intermediates live. DURABLE by default '
                         f'({WORK_ROOT}/<name>) — they are the raw FoundationStereo depth and AllTracker '
                         'tracks, worth keeping for inspection; $FSAT_WORK_ROOT overrides.')
    args = ap.parse_args()
    DRY = args.dry_run
    c = OmegaConf.load(args.config)
    name = c.name
    only = set(args.only.split(',')) if args.only else None
    do = lambda s: (only is None or s in only)

    seq = os.path.join(CLIPS_ROOT, name) # extracted clip folder (video_frames/, gt_masks/, sam_labels/, groundtruth.txt)
    # Durable work dir (was /tmp/fsat_<name>, which got cleaned and lost the raw depth/tracks).
    # A pre-existing legacy /tmp dir is still honoured so --skip_existing keeps working for
    # clips built before the move.
    work = os.path.join(os.path.expanduser(args.work_root), name)
    legacy = f'/tmp/fsat_{name}'
    if not os.path.isdir(work) and glob.glob(f'{legacy}/fs_depth/*.npy'):
        print(f'[work] using legacy intermediates in {legacy} '
              f'(move them to {work} to make them durable)')
        work = legacy
    fs_depth = f'{work}/fs_depth'
    tracks = f'{work}/tracks'
    mp4 = f'{work}/{name}.mp4'
    recon = os.path.join(RECON, f'{name}.npz')
    labelmaps = os.path.join(SEG, f'{name}_labelmaps.npz')
    # record the raw P3 frame range used, in the episode filename: ..._rawSTART-END.h5
    _last_raw = c.window.start + (c.window.num - 1) * c.window.step
    _h5root, _h5ext = os.path.splitext(os.path.join(EPISODES, os.path.basename(c.episode.out)))
    h5 = f'{_h5root}_raw{c.window.start}-{_last_raw}{_h5ext}'
    os.makedirs(tracks, exist_ok=True)
    for folder in (RECON, SEG, EPISODES):
        os.makedirs(folder, exist_ok=True)

    # 1. frames — extracted beforehand by reconstruction/pipeline/extract_clip.py (endotrack-free).
    if not glob.glob(f'{seq}/video_frames/*l.png'):
        raise SystemExit(
            f'no extracted frames in {seq}/video_frames.\n'
            f'  run first:  python reconstruction/pipeline/extract_clip.py --config {args.config}')

    # mp4 for AllTracker (built here in neurop)
    if do('tracks') and not (args.skip_existing and os.path.exists(mp4)) and not DRY:
        os.makedirs(work, exist_ok=True)
        lefts = sorted(glob.glob(f'{seq}/video_frames/*l.png'))[:c.window.num]
        h, w = cv2.imread(lefts[0]).shape[:2]
        vw = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*'mp4v'), 30, (w, h))
        for f in lefts:
            vw.write(cv2.imread(f))
        vw.release()
        print(f'[mp4] {len(lefts)} frames -> {mp4}')

    # 2. FoundationStereo depth
    if do('depth') and not (args.skip_existing and len(glob.glob(f'{fs_depth}/*.npy')) >= c.window.num):
        dcmd = ['scripts/batch_depth.py', '--seq_dir', seq,
            '--num', c.window.num, '--ckpt_dir', FS_CKPT, '--out_dir', fs_depth]
        # optional per-clip intrinsics (non-StereoMIS sources, e.g. UCSD side-by-side): a `depth:`
        # config block overrides batch_depth's StereoMIS defaults (fx 577.5528, baseline 4.2749 mm)
        if 'depth' in c:
            dcmd += ['--fx', c.depth.fx, '--baseline_m', c.depth.baseline_m]
        if args.skip_existing:
            dcmd += ['--skip_existing'] # per-frame skip: an END-extended window reuses its cache
        run(ENV_FOUNDATION_STEREO, FS, dcmd)

    # 3. AllTracker — one query per keyframe
    if do('tracks'):
        for K in c.alltracker.keyframes:
            out = f'{tracks}/tracks_q{K}.npz'
            if args.skip_existing and os.path.exists(out):
                continue
            run(ENV_ALLTRACKER, AT, ['demo.py', '--mp4_path', mp4, '--image_size', c.alltracker.image_size,
                '--query_frame', K, '--max_frames', c.window.num, # demo.py default caps at 400
                '--no_vis']) # save tracks only; the GPU point-render OOMs on long videos
            if not DRY:
                src = f'{AT}/outputs/tracks/tracks_{name}.npz'
                os.replace(src, out)

    # 4. reconstruct — FULL frame (no masking); the tool is removed later as a post-processing step
    #    in recon_to_episode using the SAM masks (higher quality than the StereoMIS GT masks).
    r = c.recon
    if do('recon'):
        a = ['reconstruction/pipeline/incremental_recon.py', '--seq_dir', seq,
             '--mask_style', 'none', '--fs_depth_dir', fs_depth,
             '--tracks_dir', tracks, '--keyframes', *list(c.alltracker.keyframes),
             '--stride', r.stride, '--cov_radius', r.cov_radius, '--min_vis', r.min_vis,
             '--depth_min', r.depth_min, '--depth_max', r.depth_max, '--hysteresis', r.hysteresis,
             '--prune_r', r.prune_r, '--prune_minnb', r.prune_minnb, '--out', recon,
             # reject stereo flying pixels at the tool/tissue occlusion boundary
             '--edge_reject', r.get('edge_reject', 0.01), '--edge_win', r.get('edge_win', 5),
             '--min_brightness', r.get('min_brightness', 0)]
        if r.every_frame:
            a.append('--every_frame')
        if r.get('legacy_seeding', False):
            a.append('--legacy_seeding')
        run(ENV_MAIN, NX, a)

    # 5. segmentation -> labelmaps npz (packages the per-frame tool masks; runs BEFORE the
    #    episode so occlusion can use the tool mask). Masks come from the SAM3 tool annotator
    #    (reconstruction/pipeline/sam3_track_web.py -> <seq>/sam_labels/{raw:06d}.png, tool=3);
    #    deeplab_to_labelmaps maps episode frame i -> raw = start + i*step -> {raw}.png.
    seg = 'seg' in c
    labels_dir = args.deeplab_dir or os.path.join(seq, 'sam_labels')
    # a clip explicitly REVIEWED with no masks (sam_labels/.reviewed present, no PNGs — from the
    # annotator's "reviewed·no masks" button) is TOOL-FREE: build a tissue-only passive episode
    # (no occlusion, no tool-tip) instead of erroring on the empty labels dir.
    tool_free = (os.path.exists(os.path.join(labels_dir, '.reviewed'))
                 and not glob.glob(os.path.join(labels_dir, '*.png')))
    if tool_free:
        print(f'[seg] {name}: reviewed / no masks -> tool-free episode (no occlusion, no tool-tip)')
        seg = False
    if do('seg') and seg:
        if not glob.glob(os.path.join(labels_dir, '*.png')) and not DRY:
            raise SystemExit(
                f'no tool masks in {labels_dir}.\n'
                f'  segment first:  conda run -n sam3 python reconstruction/pipeline/sam3_track_web.py --clip {name}\n'
                f'  or, if this clip has NO tool in view, mark it "reviewed·no masks" in the annotator '
                f'(writes {labels_dir}/.reviewed) to build a tool-free episode.')
        run(ENV_MAIN, NX, ['reconstruction/pipeline/deeplab_to_labelmaps.py',
            '--labels_dir', labels_dir, '--start', c.window.start,
            '--num', c.window.num, '--step', c.window.step, '--out', labelmaps])

    # 6. episode h5 — POST-PROCESSING: removes the tool from the full cloud + marks occlusion,
    #    using the SAM labelmaps (label>=3). remove_tool_frac tunes how "persistently in the tool"
    #    a point must be to be dropped (config episode.remove_tool_frac, default 0.95). NB 0.95 is
    #    permissive on purpose (it keeps briefly-occluded tissue), so points that sit in the tool
    #    mask most of the time SURVIVE in /tracked — invalid on those frames, but present. Metrics
    #    are fine (they mask by /tracked/valid); anything that correlates raw TRAJECTORIES is not.
    #    See derive_grasp_from_motion.py --grasp_region.
    e = c.episode
    jaw = 'on' if (e.jaw is True or str(e.jaw).lower() in ('on', 'true')) else 'off'
    if do('episode'):
        ecmd = ['reconstruction/pipeline/recon_to_episode.py', '--recon_npz', recon, '--out', h5,
            '--scale', e.scale, '--num_points', e.num_points, '--jaw', jaw, '--num_frames', c.window.num,
            '--max_disp', e.max_disp, '--max_jump', e.max_jump, '--smooth', e.get('smooth', 1)]
        if seg:
            ecmd += ['--tool_labelmaps', labelmaps, '--remove_tool_frac', e.get('remove_tool_frac', 0.95),
                     # motion-gated tool rim (see PREPROCESSING.md "tool-tissue gap") — the
                     # DEFAULT everywhere since 2026-08-21; set episode.band_despike: 0 for the
                     # legacy blanket band
                     '--band_despike', e.get('band_despike', 0.002)]
            # hand-painted grasp region (SAM3 annotator, "＋ grasp"): keeps the tool-silhouette rim
            # VALID where the jaws hold tissue, so the grasp has points to act on.
            if args.grasp_exempt_h5: # the hand-selected grasp points
                ecmd += ['--grasp_exempt_h5', args.grasp_exempt_h5]
            elif os.path.exists(h5): # a previous build's grasp points, if any
                ecmd += ['--grasp_exempt_h5', h5]
            _gd = os.path.join(seq, 'grasp_labels')
            if glob.glob(os.path.join(_gd, '*.png')):
                ecmd += ['--grasp_labels', _gd,
                         '--grasp_start', c.window.start, '--grasp_step', c.window.step]
        run(ENV_MAIN, NX, ecmd)

    if do('lift') and seg:
        run(ENV_MAIN, NX, ['reconstruction/pipeline/lift_passive_segmentation.py', '--h5', h5,
            '--seq_dir', seq, '--labelmaps', labelmaps])

    # 7. tool tip — grasp point = centroid of tool 3D points (FoundationStereo depth,
    #    camera frame ×scale, matching the cloud) SURROUNDED by gallbladder points.
    tt = c.get('tooltip', {})
    if do('tooltip') and tt.get('enabled') and not tool_free: # no tool -> no grasp point
        tcmd = ['reconstruction/pipeline/derive_tooltip_grasp.py', '--h5', h5,
            '--fs_depth_dir', fs_depth, '--scale', e.scale, '--write_tool_t',
            '--radius', tt.get('radius', 0.06), '--min_nb', tt.get('min_nb', 8),
            '--min_oct', tt.get('min_oct', 5)]
        if tt.get('tool_only', True): # SAM3 tool-only seg (no organ labels):
            tcmd.append('--tool_only') # grasp = tool 3-D point nearest the tracked tissue
        elif tt.get('gb_color') is not None: # legacy: structure that ENCLOSES the grasp
            tcmd += ['--gb_color', *[int(v) for v in tt.gb_color]] # e.g. liver [224,3,117]
        if seg:
            tcmd += ['--labelmaps', labelmaps] # tool pixels before /video embed
        if tt.get('freeze', True):
            tcmd.append('--freeze') # passive episode: single static grasp
        run(ENV_MAIN, NX, tcmd, nonfatal=True) # gallbladder may be out of frame (e.g. liver view)

    # 8. embed video frames + label maps INTO the h5 (so the viewer needs only --ep_dir)
    if do('embed'):
        emb = ['reconstruction/pipeline/embed_video.py', '--h5', h5, '--frames_dir', f'{seq}/video_frames']
        if seg: # tool-free (reviewed/no-masks) clips have no labelmaps
            emb += ['--labelmaps', labelmaps]
        run(ENV_MAIN, NX, emb)

    print(f'\n[done] episode -> {h5}')


if __name__ == '__main__':
    main()
