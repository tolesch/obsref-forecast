# Data

This file documents where every clip in `obsref-forecast-data.tar` comes from, whether its source
is publicly available, and how the released tracks were made. The archive contains **derived data
only**: reconstructed 3-D tissue tracks, validity masks, annotated grasp sets and jaw trajectories,
plus six video frames for Figs. 1 and 5. The source videos, the manual annotations and the
reconstructed episodes are packed separately, and the code that built the tracks is in
[reconstruction/](reconstruction/README.md) (see [Reconstruction](#reconstruction)).

## Source datasets

| Source | Clips | Public | License | Where |
|---|---|---|---|---|
| Open-H-Embodiment, CMR Versius cholecystectomy (LeRobot v2.1, 1920 × 1080, 60 fps, monocular) | 9 (OH-*) | yes | CC BY 4.0 (dataset card) | Hugging Face [`nvidia/PhysicalAI-Robotics-Open-H-Embodiment`](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment), subfolder `Surgical/cmr_surgical/cholecystectomy` |
| StereoMIS v0.0.1 (da Vinci Xi stereo, in-vivo porcine) | SM-P2, SM-P3, passive recording | yes | CC BY-NC-SA 4.0 | Zenodo [record 8154924](https://zenodo.org/records/8154924) |
| Robotic cholecystectomy recording (side-by-side stereo, 30 fps, no calibration) | UCSD | yes (released in `obsref-raw.zip`) | TODO | deidentified recording collected under a UCSD Human Research Protections Program protocol (IRB #070449), annotated at the University of Tennessee |

Please cite the source datasets when using the derived data:

- Open-H-Embodiment Consortium et al. *Open-H-Embodiment: A Large-Scale Dataset for Enabling
  Foundation Models in Medical Robotics.* arXiv:2604.21017, 2026.
- Hayoz et al. *Learning How to Robustly Estimate Camera Pose in Endoscopic Videos.* Int. J.
  Comput. Assist. Radiol. Surg., 2023.

StereoMIS is licensed CC BY-NC-SA 4.0, so the tracks derived from it are non-commercial and must
be shared under the same license.

## Clips

| Label | Tag | Source | Public | Source episode / sequence | Source frames | Clip frames | Cutoff `fit_end` | Observed / forecast (s) | Surgery cluster | Depth | Units |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OH-358 | `openh_ep000358` | Open-H | yes | episode 358 | 2134–3224 | 546 | 273 | 9.10 / 9.07 | `50683d70` | VDA | nominal |
| OH-712 | `openh_ep000712` | Open-H | yes | episode 712 | 794–1280 | 244 | 122 | 4.07 / 4.03 | `d18f63e4` | VDA | nominal |
| OH-747 | `openh_ep000747` | Open-H | yes | episode 747 | 1496–2446 | 476 | 238 | 7.93 / 7.90 | `e01b26f6` | VDA | nominal |
| OH-1639 | `openh_ep001639` | Open-H | yes | episode 1639 | 1842–2094 | 127 | 63 | 2.10 / 2.10 | `6b6deb84` | VDA | nominal |
| OH-1642 | `openh_ep001642` | Open-H | yes | episodes 1642 → 1643 | 3574–3994 | 211 | 105 | 3.50 / 3.50 | `6b6deb84` | VDA | nominal |
| OH-2181 | `openh_ep002181` | Open-H | yes | episode 2181 | 2804–3116 | 157 | 78 | 2.60 / 2.60 | `49d13bd4` | VDA | nominal |
| OH-2637 | `openh_ep002637` | Open-H | yes | episode 2637 | 974–1290 | 159 | 79 | 2.63 / 2.63 | `f5676962` | VDA | nominal |
| OH-2858a | `openh_ep002858a` | Open-H | yes | episode 2858 | 140–570 | 216 | 108 | 3.60 / 3.57 | `744a0280` | VDA | nominal |
| OH-2858b | `openh_ep002858b` | Open-H | yes | episodes 2858 → 2859 | 3056–6834 | 1890 | 945 | 31.50 / 31.47 | `744a0280` | VDA | nominal |
| SM-P2 | `p2_6_grasp_a` | StereoMIS | yes | sequence `P2_6` | 9141–9220 | 80 | 40 | 0.75 / 0.72 | `StereoMIS_P2` | FoundationStereo | mm |
| SM-P3 | `p3_manip_long` | StereoMIS | yes | sequence `P3` | 8975–9963 | 989 | 494 | 8.23 / 8.23 | `StereoMIS_P3` | FoundationStereo | mm |
| UCSD | `ucsd_grasp_a` | UCSD recording | yes | segment 1 | 6754–6892 | 139 | 69 | 2.30 / 2.30 | `UCSD` | VDA (left eye) | nominal |
| passive | `p3_passive.h5` | StereoMIS | yes | sequence `P3` | 1–5999 | 5999 | (see `cases.json`) | 99.97 s total | – | FoundationStereo | mm |

The surgery cluster is the unit of the bootstrap: 7 Open-H surgeries, StereoMIS P2 and P3, and
the UCSD recording give 10 clusters. For Open-H it is the first eight hex digits of the surgery
UUID in the episode's `tasks` field in `meta/episodes.jsonl`.

### Frame indices

- **Open-H.** Source frames are indices into the episode's endoscope video
  (`videos/chunk-XXX/observation.images.endoscope/episode_NNNNNN.mp4`, 60 fps). Every second
  frame is used (30 fps) and converted to 640 × 512. Each episode is a 60 s (3600-frame) slice of a
  longer surgery. OH-1642 and OH-2858b run past frame 3600 into the next slice of the same surgery
  (episode 1643 and 2859, which follow directly; the surgery offsets in `tasks` differ by 3600),
  so their source frames above 3599 are in that next episode.
- **StereoMIS.** Source frames are raw frame numbers of the sequence video (`P2_6/IFBS_ENDOSCOPE-part0006.mp4`,
  `P3/video.mp4`). Every frame is used. Times come from the recording timestamps (P3: 60 fps;
  P2: variable, about 54 fps). P2 videos must be decoded sequentially from frame 0, because
  seeking in these files is not frame-accurate.
- **UCSD.** Source frames are indices into the first segment of the recording
  (`Robotic Cholecystectomy - Unedited-00.00.00.000-00.05.13.115-seg1.mp4`, 30 fps). Every frame is
  used.

The cutoff is the middle of each clip, `fit_end = T // 2`: frames `0..fit_end` are observed and
the rest is forecast.

## Reconstruction

The tracks were reconstructed offline with the scripts in
[reconstruction/pipeline/](reconstruction/pipeline/README.md). Per clip:

1. **Frames.** The source window is cut out as above. StereoMIS pairs are rectified with the
   sequence's `StereoCalibration.ini`.
2. **Depth.** FoundationStereo on the rectified pairs for StereoMIS. Video Depth Anything for the
   monocular Open-H clips, with one global scale and shift per clip (nominal depth, not metric).
   **The UCSD clip also uses Video Depth Anything on the left eye**: stereo depth from this
   uncalibrated recording had inverted relief (the instrument appeared farther than the tissue).
   *The paper (arXiv v1, Sec. IV-A) states FoundationStereo for this clip; that is incorrect.*
3. **Tracks.** AllTracker long-range 2-D tracks on the left image, lifted to 3-D with the depth.
   Validity marks the frames in which a point's track is usable.
4. **Instrument masks.** Manually checked SAM 3 annotations (StereoMIS, UCSD) or a trained tool
   segmenter (Open-H); points on instruments are excluded.
5. **Grasp set.** The grasped tissue points are selected by hand and propagated through time by
   their track identities.
6. **Jaw trajectory.** Manually marked, tracked instrument points give the jaw translation u(t);
   the rotation is set to identity.
7. **Surface points.** 2000 tracked points per clip form the surface (`rest`, `real`, `valid`).
   For the primary surfaces (`data/clips/`) the points were chosen using their visibility over the
   **whole clip**, including the forecast part (attribute `point_selection_uses_future_visibility`).
   The prefix-selected surfaces in `data/clips_prefix/` (pilot clips only) use the observed prefix
   alone; Sec. V-C of the paper compares the two.

The last step, from the reconstructed episodes to the released clips, is
`reconstruction/export_clips.py`; it reproduces every released array and attribute bit for bit
(see [reconstruction/README.md](reconstruction/README.md)).

## Passive recording

`data/passive/p3_passive.h5` holds 5999 frames (99.97 s) of all 7456 tracked points of StereoMIS
P3, raw frames 1–5999, a segment without tissue manipulation. `data/passive/cases.json` fixes the three
forecast starts, the observation windows (3–37 s), the 13 s forecast, the reference windows and
the point set of each case. The attribute `recording_sha256` is the SHA-256 of `P3/video.mp4`.

## Source file fingerprints

The Open-H Hugging Face revision used was not recorded; the local copy was made in August 2026.
SHA-256 of the source files allows checking a download against the one used:

```
d5f2ae47e3fde0439fea681449c9e74301f9306b7cd3cd35ce753f4940a8d72e  Open-H .../episode_000358.mp4
1e10fdd18aa72cee6152d9aca759263fe1e16e76156176e7b57ebb7171ad03a0  Open-H .../episode_000712.mp4
aad00ed318844bd4e6a46096e83b749837cf69899422f75783ce2d700d31719d  Open-H .../episode_000747.mp4
0b42484674c379c3ea034834ce52779fff92ac3c4018351b1448164b3d3bca6c  Open-H .../episode_001639.mp4
b74d75495e16098b943af56cd79db6ded7fcdae0abc9508a4eda30a029307bc2  Open-H .../episode_001642.mp4
e073b023ec47857474e0184b12fec9018a58d64ec0b0c1ed60d85a78b625c113  Open-H .../episode_001643.mp4
6fd42faed0129df11039c006010bed12090f8d624db2e991b7a47a6cae832b15  Open-H .../episode_002181.mp4
9f89b41617008ac58dd803e2255ff96755ea0d244b421a3e6232da86e4eb245a  Open-H .../episode_002637.mp4
7dcf52dc459b12ec2b049aeb5d2e15a8f8236e5d64135973d24443f49e83229a  Open-H .../episode_002858.mp4
748e77062f786357b8efa0e096830ef30ff7d813b0fd15bc887205a44d8f9252  Open-H .../episode_002859.mp4
18015f2b871199f32ca28aff5f0221b68f598411f7462810b86ce35b90127812  Open-H meta/info.json
affe64272353281ece3e5a4fe2640b7169c296622075c98b665f578a843f413a  Open-H meta/episodes.jsonl
405b488cdc9b6a8b5d88b2a3249f8dc38c8b2558f3d87cb752f974732af1ac6c  StereoMIS_0_0_1/P2_6/IFBS_ENDOSCOPE-part0006.mp4
e1f55625da73a7d7119220bfa165cce5d1a7a0c8fc1d04910b4c6bad2ef33ad1  StereoMIS_0_0_1/P3/video.mp4
584c05cbf0d9be2598d8a4160e21d3b91648ea9e0d2b8ca9a07b615bb978cb14  UCSD recording, segment 1
```

Open-H video paths are under `Surgical/cmr_surgical/cholecystectomy/videos/chunk-00X/observation.images.endoscope/`.
