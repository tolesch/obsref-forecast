# Example: raw StereoMIS input of SM-P3

The raw input of the SM-P3 clip in the layout of `obsref-raw.zip`. `run_example.sh` rebuilds
the clip from it and checks the result against the release, bit for bit:

```bash
bash reconstruction/example/run_example.sh # setup: ../pipeline/README.md
```

| file | content |
|---|---|
| `stereomis/P3/video_raw8750-9963.mp4` | raw frames 8750–9963 of the StereoMIS P3 video (stacked stereo pair, 1280 × 2048, HEVC, 60 fps), cut at a keyframe without re-encoding and with the original timestamps: every decoded frame and every frame time equals the original. The clip uses frames 8975–9963. |
| `stereomis/P3/StereoCalibration.ini`, `groundtruth.txt` | the sequence's calibration and camera poses, unchanged |
| `annotations/p3_manip_long/sam_labels/`, `grasp_labels/` | checked instrument masks per frame and the painted grasp region |
| `annotations/exemption/` | the grasp set the episode build kept valid next to the jaws (the selection before the last re-lasso) |
| `annotations/boundary/` | the final hand-selected grasp set and jaw lines |
| `annotations/jaw_marks/` | the jaw lines with the 3-D tracks of their marked points, from which the jaw trajectory is derived |
| `p3_manip_long.yaml` | the clip's build configuration, reading the excerpt (`first_frame: 8750`) |

The video, calibration and poses are from StereoMIS v0.0.1 (Hayoz et al., *Learning How to
Robustly Estimate Camera Pose in Endoscopic Videos*, IJCARS 2023;
[Zenodo 8154924](https://zenodo.org/records/8154924)), licensed CC BY-NC-SA 4.0 (`stereomis/License`).
The excerpt and the annotations are shared under the same license.
