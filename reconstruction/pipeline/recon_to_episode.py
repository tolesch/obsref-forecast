"""Convert a FS+AllTracker reconstruction npz into a obsref
reference_episode.h5 (same schema as build_reference_episode_h5.py).

The reconstruction already gives a TRACKED dynamic cloud, so the mapping is direct:
  xyz (T,N,3) m  ->  /tracked/tissue_xyz   (scaled by --scale to the solver world)
  rgb (N,3)      ->  /static/tissue_rgb
  birth (N,)     ->  /tracked/valid = (birth <= t);  pre-birth positions are HELD at
                     the birth position so the array is NaN-free (solver-safe) while
                     `valid` records true activity.
  stable point id (array index) -> /static/gauss_ids = arange(N)

Tool is a dummy (identity R, zero t); --jaw {off,on} sets grasp. For a real tool tip
trajectory, run derive_tooltip_gallbladder.py afterwards to overwrite /tool/t.

Usage (neurop):
  python reconstruction/pipeline/recon_to_episode.py \
      --recon_npz reconstruction/pipeline/out/p3_manip_incremental.npz \
      --out work/episodes/reference_episode_P3_manip_fsat.h5 --jaw on
"""
import argparse
import glob
import os
import time

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--recon_npz', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--scale', type=float, default=10.0, help='Match online_endo_track world (x10).')
    ap.add_argument('--ref_frame', type=int, default=0, help='Rest frame for /static.')
    ap.add_argument('--jaw', choices=['off', 'on'], default='off')
    ap.add_argument('--num_points', type=int, default=0, help='Downsample to this many (0 = keep all).')
    ap.add_argument('--num_frames', type=int, default=0, help='Truncate to first N frames (0 = keep all).')
    ap.add_argument('--subsample', default='n2000:2000', help="name:k named subsample.")
    ap.add_argument('--max_jump', type=float, default=0.01,
                    help='flag a frame where a point moves more than this (m/frame). 0.01 = 0.3 m/s, '
                         'still ~16x the 99th-percentile tissue speed, but low enough to catch tracks '
                         'that slip onto the tool and jitter. The old 0.1 (3 m/s) never fired. 0=off.')
    ap.add_argument('--max_disp', type=float, default=0.06, help='Drop tracks drifting > this (m total); 0=off.')
    ap.add_argument('--smooth', type=int, default=1, help='Moving-average /tracked over N frames (1=off).')
    ap.add_argument('--seq_dir', default=None, help='Seq dir (masks/) for tool-occlusion -> /tracked/valid.')
    ap.add_argument('--tool_labelmaps', default=None,
                    help='npz labels (T,H,W); label>=3 = SAM tool/occluder, for post-hoc removal + occlusion.')
    ap.add_argument('--fly_mode', default='mask', choices=['mask', 'truncate', 'drop'],
                    help="what to do with a diverged track. 'mask' (default): only the offending "
                         "frames are marked invalid, so a track that re-locks after the tool sweeps "
                         "over it comes back — the cloud keeps its size instead of bleeding points. "
                         "'truncate': invalid from the first violation onward (permanent, so swept "
                         "regions accumulate holes). 'drop': delete the whole track from every "
                         "frame (the old retroactive behaviour).")
    ap.add_argument('--tool_despike', type=float, default=0.002,
                    help='hide a /tool_cloud sample whose depth deviates more than this (m) from the '
                         "point's own rolling median — kills the 'flying' tool points caused by "
                         'intermittent stereo failure on the thin, specular tool. 0 = off.')
    ap.add_argument('--grasp_labels', default=None,
                    help='dir of hand-painted grasp masks (<clip>/grasp_labels). Inside them the '
                         '--tool_dilate rim is NOT invalidated, so the tissue the jaws hold keeps '
                         'its points. PROPAGATE the region in the annotator so it exists per frame.')
    ap.add_argument('--grasp_exempt_h5', default=None,
                    help='episode holding /boundary/grasp_ids. Those points are projected EVERY frame '
                         'and the --tool_dilate rim is lifted around them, so the tissue right at the '
                         'jaws keeps its points as the tool moves. Unlike --grasp_labels (a painted '
                         'region, valid only on annotated frames) this follows the tissue by itself.')
    ap.add_argument('--grasp_exempt_r', type=int, default=12,
                    help='px radius around each projected grasp point where the rim is lifted')
    ap.add_argument('--grasp_start', type=int, default=0,
                    help='raw frame number of episode frame 0 (to map grasp mask filenames)')
    ap.add_argument('--grasp_step', type=int, default=1)
    ap.add_argument('--tool_dilate', type=int, default=5,
                    help='grow the tool mask by this many px when deciding tissue validity. A tissue '
                         'point on the tool silhouette has a MIXED stereo depth (near tool blended '
                         'with far tissue) and jitters between the two — such samples are 10x '
                         'over-represented among fast-moving ones. The strict mask is still used to '
                         'decide what IS the tool. 0 = off.')
    ap.add_argument('--tool_iso_r', type=float, default=0.002,
                    help='radius (m) for the /tool_cloud isolation filter: a tool sample with fewer '
                         'than --tool_iso_nb tool neighbours within it is hidden for that frame '
                         '(silhouette pixels whose depth fell onto the tissue). 0 = off.')
    ap.add_argument('--tool_iso_nb', type=int, default=4,
                    help='minimum tool neighbours within --tool_iso_r to keep a sample')
    ap.add_argument('--band_despike', type=float, default=0.0,
                    help='motion-gate the --tool_dilate rim instead of blanket-hiding it: keep a '
                         'rim sample whose depth is within this (m) of its own rolling median '
                         '(tool_despike recipe). 0 = legacy blanket behaviour. Rationale: on mono '
                         'VDA depth the median rim sample is as calm as ordinary tissue.')
    ap.add_argument('--despike_win', type=int, default=9,
                    help='rolling-median window (frames) for --tool_despike')
    ap.add_argument('--jump_pad', type=int, default=2,
                    help='also invalidate this many frames either side of a jump (the tracker is '
                         'unreliable around the discontinuity, not only on it).')
    ap.add_argument('--remove_tool_frac', type=float, default=0.95,
                    help='post-processing: a point is the TOOL (not tissue) if it lands inside the tool mask for '
                         '>= this fraction of its alive frames. Must be near 1.0: a real tool point is in the mask '
                         'ALWAYS, whereas tissue is covered only intermittently (e.g. whenever the grasper opens '
                         'over it). At 0.5 a quarter of the removed points were tissue that is plainly visible at '
                         'frame 0, which punched a second, jaw-shaped hole into the cloud. 0 = keep all (occlude only).')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    z = np.load(os.path.expanduser(args.recon_npz))
    xyz = z['xyz'].astype(np.float32) * args.scale # (T,N,3)  (scale also applied to jumps below)
    rgb = z['rgb'].astype(np.float32) # (N,3) in [0,1]
    birth = z['birth'].astype(np.int64) if 'birth' in z.files else np.zeros(xyz.shape[1], np.int64)
    if args.num_frames and args.num_frames < xyz.shape[0]:
        xyz = xyz[:args.num_frames]
        birth = np.clip(birth, None, args.num_frames - 1)
        print(f'[ep] truncated recon to first {args.num_frames} frames')
    T, N, _ = xyz.shape

    # Diverged AllTracker tracks: a sudden flyaway (>max_jump m/frame) or a slow drifter that
    # wanders too far from its start (>max_disp m total).
    #
    # `truncate` (default): a track is TRUNCATED at its first violation — the frames before it
    # are perfectly good observations and are kept. Whole-track deletion (`drop`, the old
    # behaviour) is retroactive: a point that tracks fine for 700 frames and then breaks used to
    # vanish from ALL frames, including frame 0. Because breakage is concentrated where the tool
    # sweeps over tissue (~3-4x enriched), that silently punched tool-shaped holes into the cloud
    # at every position the tool visited, and biased the evaluation set away from the grasp —
    # exactly the region the physics is judged on.
    nz = np.nan_to_num(xyz)
    bad = np.zeros((T, N), bool)
    tt0 = np.arange(T)[:, None]
    born = tt0 >= birth[None, :] # a track only exists from its birth frame
    if args.max_jump > 0:
        jb = np.zeros((T, N), bool)
        jb[1:] = np.linalg.norm(np.diff(nz, axis=0), axis=2) > args.max_jump * args.scale
        # only count a jump when BOTH frames are after birth — otherwise the step from the
        # unset pre-birth position into the first real one reads as an infinite jump and would
        # discard every point added at a later keyframe.
        bad |= jb & born & np.vstack([np.zeros((1, N), bool), born[:-1]])
    if args.max_disp > 0:
        base = nz[birth, np.arange(N)] # displacement from the BIRTH position
        bad |= (np.linalg.norm(nz - base[None, :, :], axis=2) > args.max_disp * args.scale) & born
    # first offending frame per track (T = never offends); the track is unreliable from there on
    if args.jump_pad > 0: # the tracker is unreliable AROUND a jump, not just on it
        acc = bad.copy()
        for s in range(1, args.jump_pad + 1):
            acc[s:] |= bad[:-s]
            acc[:-s] |= bad[s:]
        bad = acc

    first_bad = np.where(bad.any(0), bad.argmax(0), T).astype(np.int64)
    tt = np.arange(T)[:, None]
    born_m = tt >= birth[None, :]
    if args.fly_mode == 'drop': # legacy: delete the whole track, retroactively
        fly = first_bad < T
        okf = born_m
    elif args.fly_mode == 'truncate': # invalid from the first violation to the end
        fly = first_bad <= birth
        okf = born_m & (tt < first_bad[None, :])
    else: # 'mask' (default): only the offending frames are
        fly = np.zeros(N, bool) # invalid — a track that re-locks after the tool
        okf = born_m & ~bad # passes over it comes BACK, instead of being lost
        fly = okf.sum(0) < 2 # nothing usable at all
    if fly.any():
        xyz, rgb, birth, okf = xyz[:, ~fly], rgb[~fly], birth[~fly], okf[:, ~fly]
        N = int((~fly).sum())
    print(f'[ep] flyaway filter ({args.fly_mode}): dropped {int(fly.sum())} tracks; '
          f'{int((~okf).sum())} (frame,point) samples marked invalid '
          f'(jump>{args.max_jump} or disp>{args.max_disp} m)')

    # valid = born & finite & not flagged. Positions on invalid frames are replaced by the last
    # good value (leading ones by the first), so the arrays stay finite and smooth — they are
    # masked out by `valid` anyway, and this keeps garbage out of the temporal smoothing below.
    valid = np.isfinite(xyz[..., 2]) & okf
    idx = np.where(valid, np.arange(T, dtype=np.int32)[:, None], -1)
    np.maximum.accumulate(idx, axis=0, out=idx) # last good frame so far
    first_good = np.where(valid.any(0), valid.argmax(0), 0)
    idx = np.where(idx < 0, first_good[None, :], idx) # before any good -> first good
    xyz = xyz[idx, np.arange(N)[None, :]]
    xyz = np.nan_to_num(xyz, nan=0.0)

    # temporal smoothing: low-pass each trajectory to kill high-frequency depth
    # flicker at organ-boundary depth edges (the in-between jitter). Real slow
    # manipulation motion passes through; only the per-frame wobble is removed.
    if args.smooth > 1:
        k = args.smooth
        pad = np.pad(xyz, ((k // 2, k // 2), (0, 0), (0, 0)), mode='edge')
        xyz = np.stack([pad[i:i + k].mean(0) for i in range(T)]).astype(np.float32)
        print(f'[ep] temporal smoothing: {k}-frame moving average on /tracked')

    # ---- tool masking (POST-PROCESSING): the cloud was reconstructed on the FULL frame, so it still
    # contains tool points. Project every point per frame into the SAM tool mask (label>=3):
    #   - a point INSIDE the tool for >= --remove_tool_frac of its alive frames IS the tool  -> DROP it;
    #   - a surviving tissue point that lands in the tool on some frames is occluded there   -> valid=False.
    # (Mask is the SAM labelmaps --tool_labelmaps, label>=3 = all tools 3-9 + occluders 10+; else GT seq/masks.)
    tool_xyz = tool_rgb = tool_valid = None # populated below when a tool mask is available
    if args.tool_labelmaps or args.seq_dir:
        import cv2
        # optional hand-painted grasp region: keeps the silhouette rim VALID where the tool holds
        # tissue (see below). One mask per frame — PROPAGATE it in the annotator so it follows the
        # tool; frames without one behave exactly as before.
        # grasp points from a previous pass -> per-frame rim exemption that follows the tissue
        gids = None
        _ke = np.ones((2 * args.grasp_exempt_r + 1,) * 2, np.uint8)
        if args.grasp_exempt_h5 and os.path.exists(os.path.expanduser(args.grasp_exempt_h5)):
            with h5py.File(os.path.expanduser(args.grasp_exempt_h5), 'r') as _g:
                if 'boundary/grasp_ids' in _g:
                    gids = _g['boundary/grasp_ids'][:].astype(np.int64)
                    gids = gids[gids < xyz.shape[1]]
                    print(f'[ep] rim exemption around {len(gids)} grasp points (r={args.grasp_exempt_r}px), '
                          f'applied every frame')
        grasp2d = None
        if args.grasp_labels:
            import glob as _g
            import re as _re
            gd = os.path.expanduser(args.grasp_labels)
            gfs = sorted(_g.glob(os.path.join(gd, '*.png')))
            if gfs:
                grasp2d = [None] * xyz.shape[0]
                for fp in gfs:
                    raw = int(_re.search(r'(\d+)\.png$', os.path.basename(fp)).group(1))
                    ti_ = (raw - args.grasp_start) // max(args.grasp_step, 1)
                    if not (0 <= ti_ < len(grasp2d)):
                        continue
                    gm = cv2.imread(fp, 0)
                    if gm is None:
                        continue
                    if gm.shape != (512, 640):
                        gm = cv2.resize(gm, (640, 512), interpolation=cv2.INTER_NEAREST)
                    grasp2d[ti_] = gm > 0
                print(f'[ep] grasp region: {sum(x is not None for x in grasp2d)} frame(s) from {gd} '
                      f'— the tool rim stays VALID there')
        FX = FY = 577.5528; CX = 326.3471; CY = 250.33
        tool_lm = np.load(os.path.expanduser(args.tool_labelmaps))['labels'] if args.tool_labelmaps else None
        masks = sorted(glob.glob(os.path.join(os.path.expanduser(args.seq_dir), 'masks', '*l.png')))[:T] if args.seq_dir else [None] * T
        in_tool = np.zeros((T, N), bool) # strict mask -> decides what IS the tool
        in_band = np.zeros((T, N), bool) # mask grown by --tool_dilate -> decides validity
        _k = None if args.tool_dilate <= 0 else np.ones((2 * args.tool_dilate + 1,) * 2, np.uint8)
        for ti in range(T):
            if tool_lm is not None and ti < len(tool_lm):
                tool2d = cv2.resize((tool_lm[ti] >= 3).astype(np.uint8), (640, 512), interpolation=cv2.INTER_NEAREST) == 1
            elif masks[ti] is not None:
                m = cv2.imread(masks[ti], 0)
                tool2d = cv2.resize((m == 0).astype(np.uint8), (640, 512), interpolation=cv2.INTER_NEAREST) == 1
            else:
                continue
            P = xyz[ti]; zc = np.where(P[:, 2] != 0, P[:, 2], 1.0)
            u = np.clip((FX * P[:, 0] / zc + CX).astype(int), 0, 639)
            v = np.clip((FY * P[:, 1] / zc + CY).astype(int), 0, 511)
            in_tool[ti] = tool2d[v, u]
            # A tissue point sitting ON the tool silhouette gets a MIXED depth — the stereo
            # matcher blends the near tool with the far tissue — so it jitters between the two
            # surfaces. Measured: samples moving >0.02/frame are 10x over-represented in this
            # band. Treat the band as occluded rather than trusting it.
            #
            # EXCEPT inside a hand-painted GRASP region: the rim there is exactly the tissue the
            # jaws hold, i.e. the points that drive the whole rollout. Losing them leaves the
            # grasp with nothing to act on, which is far worse than their extra noise. Inside the
            # grasp region only the STRICT mask occludes (tissue genuinely behind the tool is
            # still hidden — it was never observed).
            if _k is None:
                in_band[ti] = tool2d[v, u]
            else:
                grown = cv2.dilate(tool2d.astype(np.uint8), _k).astype(bool)
                exempt = None
                if grasp2d is not None and ti < len(grasp2d) and grasp2d[ti] is not None:
                    exempt = grasp2d[ti]
                if gids is not None: # rim lifted around the grasp, EVERY frame
                    gm = np.zeros((512, 640), np.uint8)
                    gm[np.clip(v[gids], 0, 511), np.clip(u[gids], 0, 639)] = 1
                    gm = cv2.dilate(gm, _ke).astype(bool)
                    exempt = gm if exempt is None else (exempt | gm)
                if exempt is not None:
                    grown = (grown & ~exempt) | tool2d
                in_band[ti] = grown[v, u]
        alive = valid # born & finite
        frac = (in_tool & alive).sum(0) / alive.sum(0).clip(1)
        keep = frac < args.remove_tool_frac
        ndrop = int((~keep).sum())
        # The tool points are SPLIT OFF, not thrown away: they go to /tool_cloud/ so the viewer
        # can show/hide them, while /tracked/ (what the solver & fitters read) stays tool-free.
        tool_xyz = xyz[:, ~keep].copy()
        tool_rgb = rgb[~keep].copy()
        # show a tool point only on frames where it is alive AND actually inside the tool mask
        # (otherwise a tracker that drifts after the tool leaves would paint a ghost tool).
        tool_valid = (valid[:, ~keep] & in_tool[:, ~keep]).copy()
        # DESPIKE the tool cloud. The tool is thin and specular, so stereo intermittently returns
        # a wrong depth for a pixel that is otherwise tracked fine — the point shoots toward or
        # away from the camera for a few frames and reads as "flying". Real tool motion is smooth
        # in time, so compare each point's depth against its own rolling median and hide only the
        # frames that disagree (the point returns as soon as the depth is sane again).
        if args.tool_despike > 0 and tool_xyz.shape[1]:
            from scipy.ndimage import median_filter
            zt = tool_xyz[..., 2]
            zmed = median_filter(zt, size=(args.despike_win, 1), mode='nearest')
            spike = np.abs(zt - zmed) > args.tool_despike * args.scale
            n_sp = int((spike & tool_valid).sum())
            tool_valid &= ~spike
            print(f'[ep] tool despike: hid {n_sp} (frame,point) samples whose depth deviates '
                  f'>{args.tool_despike} m from their rolling median')
        # Per-frame ISOLATION filter. The tools are compact solids, so a tool sample with almost
        # no tool neighbours is spurious — typically a silhouette pixel whose mask says "tool"
        # but whose stereo depth landed on the tissue behind. These are the points that read as
        # "flying" in the viewer. Hidden per frame, so a point returns once it is sane again.
        if args.tool_iso_r > 0 and tool_xyz.shape[1]:
            from scipy.spatial import cKDTree
            n_iso = 0
            for t in range(T):
                sel = np.where(tool_valid[t])[0]
                if len(sel) < args.tool_iso_nb + 1:
                    continue
                P = tool_xyz[t, sel]
                nb = cKDTree(P).query_ball_point(P, args.tool_iso_r * args.scale,
                                                 return_length=True) - 1
                lone = sel[nb < args.tool_iso_nb]
                tool_valid[t, lone] = False
                n_iso += len(lone)
            print(f'[ep] tool isolation filter: hid {n_iso} (frame,point) samples with '
                  f'<{args.tool_iso_nb} neighbours within {args.tool_iso_r} m')
        xyz, rgb, birth, valid, in_tool = xyz[:, keep], rgb[keep], birth[keep], valid[:, keep], in_tool[:, keep]
        in_band = in_band[:, keep]
        N = int(keep.sum())
        in_band &= valid # only frames the point is actually observed on count as occluded
        # MOTION-GATED rim (--band_despike > 0): the blanket rim-invalidations date from stereo,
        # where silhouette pixels jitter between the two surfaces. Measured on mono VDA
        # (OPENH_ep002637): the MEDIAN rim sample moves like ordinary tissue (0.34 vs 0.32 mm
        # per frame) and only ~7 % are jittery (4.5x over-representation, not stereo's 10x) — a
        # blanket band hides ~14 good observations per bad one. So keep a rim sample whose depth
        # agrees with its own rolling median (the tool_despike recipe) and hide only the frames
        # where it actually spikes. Strictly-occluded samples (inside the tool mask) stay hidden
        # regardless — they are unobserved, not noisy.
        if args.band_despike > 0:
            rim = in_band & ~in_tool
            if rim.any():
                from scipy.ndimage import median_filter
                zz = xyz[..., 2]
                zmed = median_filter(zz, size=(args.despike_win, 1), mode='nearest')
                calm = np.abs(zz - zmed) <= args.band_despike * args.scale
                n_res = int((rim & calm).sum())
                in_band &= ~(rim & calm)
                print(f'[ep] band motion gate: kept {n_res} calm rim (frame,point) samples '
                      f'({n_res / max(rim.sum(), 1) * 100:.0f}% of the rim), hid the rest')
        valid[in_band] = False # occlude tissue behind the tool AND in its unreliable rim
        print(f'[ep] tool post-processing ({"SAM" if tool_lm is not None else "GT"}): split off {ndrop} persistent '
              f'tool points (>= {args.remove_tool_frac} in-tool) -> /tool_cloud; '
              f'{int(in_tool.sum())} occlusion (frame,point) entries')

    # optional downsample (keep points alive at ref_frame)
    rng = np.random.default_rng(args.seed)
    alive0 = np.where(valid[args.ref_frame])[0]
    if args.num_points and args.num_points < len(alive0):
        ds = np.sort(rng.choice(alive0, args.num_points, replace=False))
    else:
        ds = np.arange(N, dtype=np.int64)
    xyz = xyz[:, ds]; rgb = rgb[ds]; valid = valid[:, ds]; birth = birth[ds]
    N = len(ds)

    tissue_points = xyz[args.ref_frame]
    inv_mass = np.ones(N, np.float32)
    gauss_ids = np.arange(N, dtype=np.int64)

    R = np.tile(np.eye(3, dtype=np.float32), (T, 1, 1))
    t = np.zeros((T, 3), np.float32)
    jaw = np.zeros(T, np.float32) if args.jaw == 'on' else np.ones(T, np.float32)

    name, k = args.subsample.split(':'); k = min(int(k), N)
    sub = np.sort(rng.choice(N, k, replace=False)).astype(np.int64)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    # Write to a temp file and rename: h5py's 'w' TRUNCATES before it discovers the file is
    # locked (e.g. a viewer has it open), which previously left a 0-byte episode behind.
    _final = os.path.expanduser(args.out)
    _tmp = _final + '.tmp'
    with h5py.File(_tmp, 'w') as h:
        h.attrs.update(dict(num_frames=T, num_points=N, start_frame=args.ref_frame, seed=args.seed,
                            scale=args.scale, jaw_mode=('always_on' if args.jaw == 'on' else 'always_off'),
                            source_recon=os.path.abspath(args.recon_npz),
                            builder='reconstruction/pipeline/recon_to_episode.py',
                            created_at=time.strftime('%Y-%m-%d %H:%M:%S')))
        gz = dict(compression='gzip', compression_opts=4)
        gs = h.create_group('static')
        gs.create_dataset('tissue_points', data=tissue_points, **gz)
        gs.create_dataset('tissue_rgb', data=rgb, **gz)
        gs.create_dataset('inv_mass', data=inv_mass, **gz)
        gs.create_dataset('gauss_ids', data=gauss_ids, **gz)
        gs.create_dataset('downsample_indices', data=ds.astype(np.int64), **gz)
        # Frame each point was FIRST reconstructed. Points with birth>0 did not exist at the
        # reference frame: their stored position there is a held (fabricated) value, so a solver
        # that simulates from frame 0 must EXCLUDE them — masking the loss is not enough, since
        # they would still take part in the kNN patches / shape-matching / Laplacian graph and
        # bias their neighbours. Filter with `birth == 0` (or `birth <= fit_start`).
        gs.create_dataset('birth', data=birth.astype(np.int32), **gz)
        gt = h.create_group('tool'); gt.create_dataset('R', data=R); gt.create_dataset('t', data=t); gt.create_dataset('jaw', data=jaw)
        gtr = h.create_group('tracked')
        gtr.create_dataset('tissue_xyz', data=xyz, **gz)
        gtr.create_dataset('valid', data=valid, **gz)
        if tool_xyz is not None and tool_xyz.shape[1]:
            # the tool's own tracked points — for VISUALISATION only (the viewer's "tool pts"
            # toggle). Deliberately outside /tracked/ so no solver/fitter picks them up as tissue.
            gtc = h.create_group('tool_cloud')
            gtc.create_dataset('xyz', data=tool_xyz, **gz)
            gtc.create_dataset('valid', data=tool_valid, **gz)
            gtc.create_dataset('rgb', data=tool_rgb, **gz)
        h.create_group('subsamples').create_group(name).create_dataset('indices', data=sub)

    os.replace(_tmp, _final) # atomic: the old episode survives if anything above fails
    print(f'[ep] {os.path.basename(args.out)}: {T} frames, {N} pts (scale x{args.scale}, jaw {args.jaw}), '
          f'born@0={int((birth==0).sum())} accumulated={int((birth>0).sum())}')


if __name__ == '__main__':
    main()
