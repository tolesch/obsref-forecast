"""Build a MONO-depth episode from an existing clip — the monocular counterpart of
build_episode.py's depth stage.

Everything except the depth source is identical to the stereo build: same clip frames, the SAME
AllTracker tracks (they only ever used the left video), the same recon parameters from the clip's
config, the same episode/lift/tooltip/embed steps. Only FoundationStereo-on-the-stereo-pair is
replaced by a monocular video-depth model run on the LEFT EYE ONLY. That makes the resulting
episode a controlled A/B against its stereo twin (see outputs/mono_bench/ for the P3_manip_long
comparison: lateral motion corr +0.99/+0.96, z +0.37, tool-tip 2.5x over-scaled).

Output is named `..._VDAT_raw<START>-<END>.h5` (VDA + AllTracker — the mono sibling of the
`_fsat_` = FoundationStereo + AllTracker naming), which the viewer recognises and labels as a
mono build. (Episodes built before 2026-08-21 were named `_MONOVDA_fsat_`; all were renamed.)

GAUGE: a monocular model predicts depth only up to an unknown global scale+shift. This script
fits ONE global affine (in inverse depth, on frame 0) against the clip's stereo depth when it is
available — for a genuinely mono source you would instead anchor on the instrument shaft
diameter; either way it is a SINGLE global gauge, not per-frame, so it cannot manufacture or
destroy motion.

Steps (skips what already exists):
  1. mono depth  : left frames -> mp4 -> Video-Depth-Anything (env `vda`) -> per-frame .npy
  2. recon       : incremental_recon.py with the config's recon block
  3. episode     : recon_to_episode.py (tool split, flyaway filter, smoothing)
  4. lift        : /static/seg_rgb
  5. tooltip     : /tool/t + per-instance grasps
  6. embed       : /video/frames + /video/labels   <-- needed for the viewer's video panel

Usage:
  python reconstruction/pipeline/build_mono_episode.py --config reconstruction/pipeline/configs/ucsd_passive_a.yaml
  python reconstruction/pipeline/build_mono_episode.py --config ... --only depth,recon,episode
"""
import argparse
import glob
import os
import subprocess
import sys

import numpy as np
from omegaconf import OmegaConf

from paths import (CLIPS, ENV_MAIN, ENV_VDA, EPISODES, INTERMEDIATE as WORK, RECON,
                   REPO as NX, SEG, VIDEO_DEPTH_ANYTHING as VDA)


def run(env, cwd, cmd):
    full = ['conda', 'run', '--no-capture-output', '-n', env, 'python', '-u'] + [str(c) for c in cmd]
    print(f'[{env}] (cd {os.path.basename(cwd)}) ' + ' '.join(str(c) for c in cmd[:4]) + ' ...', flush=True)
    r = subprocess.run(full, cwd=cwd)
    if r.returncode != 0:
        raise SystemExit(f'step failed (rc={r.returncode})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, help='the clip build yaml (stereo config; reused)')
    ap.add_argument('--tag', default='VDAT', help='episode-name marker + depth subdir suffix')
    ap.add_argument('--encoder', default='vitl')
    ap.add_argument('--only', default=None, help='subset of depth,recon,episode,lift,tooltip,embed')
    ap.add_argument('--gauge', default='auto', choices=['auto', 'stereo', 'free'],
                    help='auto: use the stereo depth if its fit is valid, else stereo-free; '
                         'stereo: demand the stereo fit; free: never use stereo (required when '
                         'the stereo depth is unsound, e.g. UCSD — see UCSD_SURGERY.md)')
    ap.add_argument('--near_m', type=float, default=0.06, help='stereo-free gauge: nearest depth')
    ap.add_argument('--far_m', type=float, default=0.18, help='stereo-free gauge: farthest depth')
    ap.add_argument('--grasp_exempt_h5', default=None,
                    help='file with the hand-selected /boundary/grasp_ids (obsref-raw/annotations/'
                         'boundary/<episode>.h5); default: a previous build of this episode')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()

    c = OmegaConf.load(a.config)
    name = c.name
    steps = set((a.only or 'depth,recon,episode,lift,tooltip,embed').split(','))
    seq = f'{CLIPS}/{name}'
    work = f'{WORK}/{name}'
    dsub = f'{work}/fs_depth_{a.tag.lower()}'
    num, start, step = int(c.window.num), int(c.window.start), int(c.window.step)
    last_raw = start + (num - 1) * step
    stem = os.path.splitext(os.path.join(EPISODES, os.path.basename(c.episode.out)))[0]
    # ..._fsat.h5 -> ..._VDAT_raw<start>-<end>.h5 (tag REPLACES fsat: this build is not
    # FoundationStereo, and the name should not claim it)
    h5 = stem.replace('_fsat', f'_{a.tag}') + f'_raw{start}-{last_raw}.h5'
    recon_npz = f'{RECON}/{name}_{a.tag}.npz'
    labelmaps = f'{SEG}/{name}_labelmaps.npz'
    for folder in (RECON, EPISODES):
        os.makedirs(folder, exist_ok=True)
    print(f'[mono] {name}: {num} frames raw {start}-{last_raw}\n[mono] -> {h5}')

    # ---- 1. mono depth --------------------------------------------------------------------
    if 'depth' in steps and (a.force or len(glob.glob(f'{dsub}/*.npy')) < num):
        os.makedirs(work, exist_ok=True)
        mp4 = f'{work}/{name}_left.mp4'
        if a.force or not os.path.exists(mp4):
            import cv2
            fs = sorted(glob.glob(f'{seq}/video_frames/*l.png'))[:num]
            h, w = cv2.imread(fs[0]).shape[:2]
            vw = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*'mp4v'), 30, (w, h))
            for f in fs:
                vw.write(cv2.imread(f))
            vw.release()
            print(f'[mono] packed {len(fs)} left frames -> {mp4}')
        outdir = f'{work}/vda_{a.tag.lower()}'
        npz = f'{outdir}/{name}_left_depths.npz'
        if a.force or not os.path.exists(npz):
            run(ENV_VDA, VDA, ['run.py', '--input_video', mp4, '--output_dir', outdir,
                             '--encoder', a.encoder, '--save_npz'])
        D = np.load(npz)
        D = D[list(D.files)[0]]
        os.makedirs(dsub, exist_ok=True)
        # ---- single global gauge (scale+shift in inverse depth) ---------------------------
        # Preferred: fit against the clip's stereo depth. But that is only valid if the stereo
        # depth is itself sound — on UCSD it is NOT (its relief is INVERTED: the annotated tool
        # reads FARTHER than tissue, see reconstruction/pipeline/UCSD_SURGERY.md), and fitting to it produced a
        # NEGATIVE scale, i.e. it would have propagated the inversion into the mono build.
        # So: validate the fit (positive scale) and sanity-check the ordering; otherwise fall
        # back to a stereo-free gauge that preserves the model's own (correct) ordering and maps
        # it onto a plausible endoscopic depth range. Scale is nominal either way — anchor on the
        # instrument shaft when absolute mm are needed.
        ga = gb = None
        ref = sorted(glob.glob(f'{work}/fs_depth/*.npy'))
        if a.gauge in ('auto', 'stereo') and ref:
            r0 = np.load(ref[0])
            m = (r0 > 0.05) & (r0 < 0.30)
            x = D[0].astype(np.float64)[m]
            A = np.stack([x, np.ones_like(x)], 1)
            fa, fb = np.linalg.lstsq(A, (1.0 / np.clip(r0, 1e-6, None))[m], rcond=None)[0]
            if fa > 0:
                ga, gb = float(fa), float(fb)
                print(f'[mono] gauge from stereo frame 0: a={ga:.4g} b={gb:.4g}')
            else:
                print(f'[mono] stereo gauge REJECTED (a={fa:.4g} < 0 -> the stereo depth '
                      f'disagrees with the mono prior on near/far ordering)')
                if a.gauge == 'stereo':
                    raise SystemExit('--gauge stereo demanded but the fit is degenerate')
        if ga is None: # stereo-free: percentile mapping
            v = D[0].astype(np.float64)
            lo, hi = np.percentile(v, 2), np.percentile(v, 98) # far, near (VDA = inverse depth)
            ga = (1.0 / a.near_m - 1.0 / a.far_m) / max(hi - lo, 1e-9)
            gb = 1.0 / a.far_m - ga * lo
            print(f'[mono] stereo-free gauge: VDA p2..p98 -> {a.far_m:.3f}..{a.near_m:.3f} m '
                  f'(a={ga:.4g} b={gb:.4g}); NOMINAL scale')
        for t in range(min(len(D), num)):
            np.save(f'{dsub}/{t:06d}.npy',
                    (1.0 / np.clip(ga * D[t].astype(np.float64) + gb, 1e-6, None)).astype(np.float32))
        print(f'[mono] wrote {min(len(D), num)} metric depth maps -> {dsub}')

    # ---- 2. recon -------------------------------------------------------------------------
    r = c.recon
    if 'recon' in steps and (a.force or not os.path.exists(recon_npz)):
        cmd = ['reconstruction/pipeline/incremental_recon.py',
               '--seq_dir', seq, '--mask_style', 'none', '--fs_depth_dir', dsub,
               '--tracks_dir', f'{work}/tracks', '--keyframes'] + list(c.alltracker.keyframes) + [
               '--stride', r.stride, '--cov_radius', r.cov_radius, '--min_vis', r.min_vis,
               '--depth_min', r.depth_min, '--depth_max', r.depth_max,
               '--hysteresis', r.hysteresis, '--prune_r', r.prune_r, '--prune_minnb', r.prune_minnb,
               '--edge_reject', r.get('edge_reject', 0.01), '--edge_win', r.get('edge_win', 5),
               '--min_brightness', r.get('min_brightness', 0), '--out', recon_npz]
        if r.get('legacy_seeding', False):
            cmd.append('--legacy_seeding')
        run(ENV_MAIN, NX, cmd)

    # ---- 3. episode -----------------------------------------------------------------------
    e = c.episode
    jaw = 'on' if (e.jaw is True or str(e.jaw).lower() in ('on', 'true')) else 'off'
    if 'episode' in steps and (a.force or not os.path.exists(h5)):
        cmd = ['reconstruction/pipeline/recon_to_episode.py',
               '--recon_npz', recon_npz, '--out', h5, '--scale', e.scale,
               '--num_points', e.num_points, '--jaw', jaw, '--num_frames', num,
               '--max_disp', e.max_disp, '--max_jump', e.max_jump, '--smooth', e.get('smooth', 1)]
        if os.path.exists(labelmaps):
            cmd += ['--tool_labelmaps', labelmaps,
                    '--remove_tool_frac', e.get('remove_tool_frac', 0.95),
                    '--band_despike', e.get('band_despike', 0.002)]
            # a previous build of THIS episode with lassoed /boundary/grasp_ids: lift the
            # --tool_dilate validity rim around the grasped tissue every frame, so the points
            # the jaws hold survive (valid ONLY when the recon npz is unchanged — the ids
            # index its point array)
            if a.grasp_exempt_h5:
                cmd += ['--grasp_exempt_h5', a.grasp_exempt_h5]
            elif os.path.exists(h5):
                cmd += ['--grasp_exempt_h5', h5]
            gd = f'{seq}/grasp_labels'
            if glob.glob(f'{gd}/*.png'):
                cmd += ['--grasp_labels', gd, '--grasp_start', start, '--grasp_step', step]
        run(ENV_MAIN, NX, cmd)

    has_seg = os.path.exists(labelmaps)
    if 'lift' in steps and has_seg:
        run(ENV_MAIN, NX, ['reconstruction/pipeline/lift_passive_segmentation.py', '--h5', h5,
                           '--seq_dir', seq, '--labelmaps', labelmaps])
    if 'tooltip' in steps and has_seg and c.tooltip.get('enabled', True):
        cmd = ['reconstruction/pipeline/derive_tooltip_grasp.py', '--h5', h5, '--fs_depth_dir', dsub,
               '--scale', e.scale, '--write_tool_t', '--radius', c.tooltip.radius,
               '--min_nb', c.tooltip.min_nb, '--min_oct', c.tooltip.min_oct, '--tool_only',
               '--labelmaps', labelmaps]
        if c.tooltip.get('freeze', False):
            cmd += ['--freeze']
        run(ENV_MAIN, NX, cmd)
    if 'embed' in steps:
        cmd = ['reconstruction/pipeline/embed_video.py', '--h5', h5, '--frames_dir', f'{seq}/video_frames']
        if has_seg:
            cmd += ['--labelmaps', labelmaps]
        run(ENV_MAIN, NX, cmd)

    print(f'[mono] done -> {h5}')


if __name__ == '__main__':
    main()
