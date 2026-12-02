# Reconstruction pipeline: source video → episode

The scripts that turned the source videos into the episodes of `obsref-reference.zip`. They are
the scripts that were run, copied with only their paths, imports and internal names changed
(`paths.py` holds every location), plus a few switches that select the behaviour of the original
builds (see [Reproducing the original builds](#reproducing-the-original-builds)). Expect
research code: several conda environments, three external code bases, a GPU, and manual
annotation steps whose results are provided.

## Setup

| what | version | used for |
|---|---|---|
| [FoundationStereo](https://github.com/NVlabs/FoundationStereo) | commit `6e88068`, checkpoint `23-51-11/model_best_bp2.pth` | stereo depth (StereoMIS); copy `external/batch_depth.py` to its `scripts/` |
| [AllTracker](https://github.com/aharley/alltracker) | commit `c1ed462` + `git apply external/alltracker.patch`, weights `alltracker.pth` (downloaded on first run) | 2-D tracks |
| [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything) | commit `4f5ae23`, `video_depth_anything_vitl.pth` | monocular depth (Open-H, UCSD) |
| [SAM 3](https://github.com/facebookresearch/sam3) | commit `46957e4`, `sam3.pt` | only to redo the instrument masks |

The AllTracker patch adds `--max_frames` and `--no_vis` and writes the tracks to
`outputs/tracks/`. Put the repositories under `external/` in the repository root, or point to
them with `FOUNDATION_STEREO`, `ALLTRACKER`, `VIDEO_DEPTH_ANYTHING`, `SAM3_CHECKPOINT`.

The steps run in four conda environments, called by the scripts through `conda run`: the
pipeline's own (numpy, scipy, h5py, opencv, omegaconf, tqdm; name `obsref-pipeline`) and the
ones the three external projects ask for (`foundation_stereo`, `alltracker`,
`video_depth_anything`). Other names can be set with `OBSREF_ENV_MAIN`,
`OBSREF_ENV_FOUNDATION_STEREO`, `OBSREF_ENV_ALLTRACKER`, `OBSREF_ENV_VDA`.

```bash
unzip obsref-raw.zip # source videos and annotations -> obsref-raw/ (OBSREF_RAW)
export OBSREF_WORK=work # clips/, intermediate/, recon/, seg/, episodes/
```

## Try it: SM-P3 from the raw video

`../example/` holds the raw input of the SM-P3 clip: an excerpt of the StereoMIS P3 video cut
without re-encoding, its calibration and camera poses, and the clip's annotations.

```bash
bash reconstruction/example/run_example.sh
```

extracts the frames, runs FoundationStereo and AllTracker, reconstructs the tracked surface,
builds the episode, applies the hand annotations, derives the jaw trajectory and the fitting
subsample, and exports the released clip files `data/clips/p3_manip_long.h5` and
`data/clips_prefix/p3_manip_long.h5`. It ends by comparing every array and attribute with
`obsref-forecast-data.tar`; it passes bit for bit.

## Building the episodes

Per clip, in this order. `<cfg>` is `reconstruction/pipeline/configs/<config>.yaml`; `<tag>` is
the folder under `obsref-raw/annotations/`, `<name>` the config's `name`, `<episode>` the
episode file name.

**1. Frames.**

| clip | config | command |
|---|---|---|
| StereoMIS (SM-P2, SM-P3, passive) | `p2_6_grasp_a`, `p2_6_combined`, `p3_manip_long`, `p3_passive_full` | `extract_clip.py --config <cfg>` |
| Open-H | `openh_ep<N>` | `extract_clip_openh.py --episodes <N> [<N+1>] --f0 <start> --f1 <start + 2 num>` (`start`, `num` from the config; OH-1642 and OH-2858b span two episodes: `1642 1643`, `2858 2859`) |
| UCSD | `ucsd_grasp_a` | `extract_clip_sbs.py --config <cfg>` |

**2. Instrument masks.** `restore_annotations.py --tag <tag> --clip <name>` restores the
checked masks and painted grasp regions. (Originally: `sam3_track_web.py` for StereoMIS and
UCSD, `tool_seg_labelmaps.py` with a segmenter trained by `train_tool_seg.py` for Open-H.)

**3. Depth, tracks, episode.**

| clip | commands |
|---|---|
| StereoMIS | `build_episode.py --config <cfg> [--grasp_exempt_h5 <exemption>]` |
| Open-H | `build_episode.py --config <cfg> --only tracks,seg`, then `build_mono_episode.py --config <cfg> --gauge free [--grasp_exempt_h5 <exemption>]` |
| UCSD | as Open-H (left eye only), then `trim_episode.py --h5 <episode> --f0 204 --f1 342` |

`--grasp_exempt_h5` keeps the tracked tissue next to the jaws valid. It takes the grasp set
that was selected before the final build (`obsref-raw/annotations/exemption/<episode>` where
known); without it, a previous build of the same episode is used if one exists.

**4. Grasp set, jaw trajectory, fitting subsample.**

```bash
python reconstruction/pipeline/apply_annotations.py --episode <episode> --only grasp_ids \
    --annotations obsref-raw/annotations/boundary/<episode>
python reconstruction/pipeline/rederive_tool_from_grasp.py --h5 <episode> --from_marks --smooth 5 \
    --marks obsref-raw/annotations/jaw_marks/<episode>
python reconstruction/pipeline/make_stable_subsample.py --h5 <episode>
```

The grasp set and the jaw lines were drawn by hand with `lasso_grasp_web.py`. The jaw lines
pick points of the dense tool cloud (`densify_tool_cloud.py --grid_step 1`); `jaw_marks` keeps
those points' tracks, so the jaw trajectory does not depend on rebuilding the tool cloud. The
grasp ids are ids of the reconstruction and apply directly when it is reproduced; otherwise
move them by 3-D correspondence with `transfer_annotations.py --old <reference episode>`.

**SM-P2** is cut from its untrimmed episode and driven by the jaw marked on `p2_6_combined`:

```bash
python reconstruction/pipeline/resample_episode_time.py --in <raw9021-9315 episode> \
    --out <grip120-200 episode> --offset 120 --num 80
python reconstruction/pipeline/window_tool.py --source <P2_6_combined episode> \
    --target <grip120-200 episode> --start 1742
```

Its grasp set is the one of the untrimmed episode (`../clips.yaml`, `grasp_episode`).

**5. Clips.** `../export_clips.py` builds the released clips from the episodes.

## Reproducing the original builds

On the build machine (RTX 4070 SUPER), frame extraction, FoundationStereo and AllTracker were
deterministic: a rebuild gave bit-identical frames, depth maps and tracks. The scripts changed
while the episodes were being built, so a few settings select the behaviour each build had:

- `recon.legacy_seeding` (configs): the point seeding before the August 2026 changes to
  `incremental_recon.py`.
- `episode.band_despike`: `0` hides the whole instrument rim, as in builds before 2026-08-21.
- `--grasp_exempt_h5`: the grasp set at build time.

Verified against the original files:

| clip | frames | depth, tracks | reconstruction | episode | clip files |
|---|---|---|---|---|---|
| SM-P3 | identical | identical | identical (`legacy_seeding`) | identical (exemption: the earlier grasp set) | identical, from the raw video (`run_example.sh`) |
| SM-P2 | identical | identical | identical (`legacy_seeding`) | identical with the masks as built (`band_despike: 0`, no exemption) | – |
| OH-712, OH-1639, OH-1642, OH-2181, OH-2858a | – | – | identical (`legacy_seeding`) | – | – |
| OH-358, OH-747, OH-2637 | – | – | differs: built with intermediate versions of the seeding code | – | – |

Not checked: OH-2858b, UCSD, P2_6_combined and the passive recording.

Known differences to the original state:

- SM-P2's masks were re-annotated after its build; the masks it was built with exist only as
  `obsref-raw/annotations/labelmaps/P2_6_grasp_a_labelmaps.npz`. Copy that file to
  `work/seg/` and leave out the `seg` step (`--only depth,tracks,recon,episode,lift,tooltip,embed`).
- The densify version that made the original dense tool clouds was not kept; the current one
  selects a different set of tool points. Only the jaw trajectory depends on it, through
  `jaw_marks`.

## Notes

- Intrinsics: the reconstruction uses the rectified StereoMIS P3 intrinsics for every clip
  (`incremental_recon.py`, `derive_tooltip_grasp.py`). For P2 (fx ≈ 568 vs 577.6) this is a
  ~2 % scale bias; for the monocular clips the scale is nominal anyway.
- `seg.source` in the configs is not read; masks always come from `sam_labels/`.
- New windows: StereoMIS windows start on an odd frame (the dataset's masks exist on odd frames
  only); AllTracker keyframes must stay at least two frames from the end.
