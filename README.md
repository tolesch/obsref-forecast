# Observation-Referenced Tissue Deformation Forecasting

Code for the paper

> **Observation-Referenced Tissue Deformation Forecasting with Tool-Driven and Residual Dynamics**<br>
> Tom Olesch, Nan Xiao, Xiongye Xiao, Jonathan C. DeLong, Fei Liu<br>
> arXiv:2610.14191, 2026 · [paper](https://arxiv.org/abs/2610.14191)

![Method overview](figures/teaser.png)

A scene-specific, differentiable, mesh-free position-based dynamics model is fitted to an observed
tool–tissue window. Instead of forecasting absolute simulated positions, each tissue point is anchored
to its last valid observation and moved only by the deformation the simulator predicts for the known
future jaw trajectory. An optional periodic residual adds graph-spectral spatial modes with harmonic
temporal dynamics.

This repository contains the method, the fitted models and the evaluation. It reproduces every
table, number and figure of the paper.

## Setup

```bash
conda create -n obsref python=3.11 && conda activate obsref
pip install -r requirements.txt
```

Fitting needs a CUDA GPU (the paper used an RTX 4070 SUPER, 12 GB). Everything else runs on the CPU.
Fig. 2 is TikZ and needs `pdflatex`; the other figures need only Python.

### Data and fitted models

Download `obsref-forecast-data.tar` (1.4 GB) from **TODO: link**, move it into the repository
root (the folder that contains this README) and extract it there:

```bash
cd obsref-forecast # the repository root
mv /path/to/obsref-forecast-data.tar .
sha256sum obsref-forecast-data.tar # 2433068f14d4b1714f094f171d9a1ac122d1ddf409beeb0c407a0dac31d4e4f5
tar -xf obsref-forecast-data.tar
sha256sum -c MANIFEST.sha256 # every file should report OK
```

The archive is ignored by git and can be deleted after extraction. Then continue with
[Reproducing the paper](#reproducing-the-paper).

Extracting adds

| path | content |
|---|---|
| `data/clips/<tag>.h5` | the 12 grasp clips: reconstructed tissue tracks, validity, reference surface, annotated grasp set, jaw trajectory, timestamps, cutoff |
| `data/clips_prefix/<tag>.h5` | prefix-selected surfaces of the 3 pilot clips (Sec. V-C) |
| `data/passive/p3_passive.h5` | the 99.97 s passive SM-P3 recording (Sec. IV-E) |
| `data/figures/frames.h5` | the video frames shown in Figs. 1 and 5 |
| `checkpoints/<run>/<tag>/` | fitted models: `model.pt` (state dict), `result.h5` (rollouts and fitted fields), training history, timing |

`configs/clips.yaml` lists the clips and their names in the paper. `data/passive/cases.json` (in git)
fixes the passive forecast starts, observation windows and point sets.

## Reproducing the paper

```bash
bash scripts/reproduce.sh # about 2 minutes on a CPU
```

runs the analysis with the released fits and ends with `scripts/check_results.py`, which recomputes
every reported number and compares it with [results/paper_numbers.json](results/paper_numbers.json)
at the printed precision. Individual steps:

| script | paper | output |
|---|---|---|
| `scripts/evaluate.py` | Sec. V-B, V-C, Fig. 4 (3-D) | `outputs/evaluation/<run>/` |
| `scripts/residual.py` | Table I, Sec. V-D | `outputs/residual/` |
| `scripts/image_space.py` | Fig. 4 (2-D), Sec. V-B, V-D | `outputs/image_space/` |
| `scripts/passive.py` | Sec. V-D, Fig. 6 | `outputs/passive/` |
| `scripts/make_figures.py` | Figs. 1–6 | `outputs/figures/` |
| `scripts/numerical_checks.py` | Sec. V-A, V-E (GPU) | printed |
| `scripts/fit.py` | Sec. III-B3 (GPU) | `checkpoints/<run>/<tag>/` |

With the released fits and the pinned package versions, all outputs equal the paper's values exactly,
and Figs. 1 and 3–6 are byte-identical to the published PDFs.

### Refitting

```bash
python scripts/fit.py --run main --tags p2_6_grasp_a --out refits # one clip, about 2.5 min
python scripts/fit.py --out refits # all 27 fits, about 14 h
OBSREF_CHECKPOINTS=refits bash scripts/reproduce.sh
```

`fit.py` keeps existing fits. Runs: `main` (12 clips), and on the three pilots `seed1`, `seed2`
(perturbed initializations), `prefix` (prefix-selected surfaces), `joint` (joint physics and residual
ablation) and `nested` (physics fitted on the first 70% of the prefix only). GPU float32 reductions
are not deterministic, so refits agree with the released fits to about five significant digits
(for SM-P2, a held-out error of 3.79648 vs. 3.79647 mm), not bit for bit. Fit times and memory are
reported from each fit's `summary.json`, so `check_results.py` shows your hardware's values in V-E.
Peak memory includes `torch.compile` autotuning when the compile cache is cold (SM-P2: 0.54 GiB on the
first fit, 0.30 GiB afterwards). The `config.json`, `history.json` and `summary.json` files of the
released fits are the records written by the original runs.

## Results

Median within-clip error ratio of our observation-referenced physics to each baseline over the 12 clips
(below 1 favors ours), with 95% surgery-clustered bootstrap intervals:

| baseline | 3-D | projected 2-D |
|---|---|---|
| persistence | 0.912 (0.787–1.070) | 0.871 (0.609–1.000) |
| tool ridge | 0.955 (0.911–1.048) | 0.942 (0.860–0.987) |
| unfitted physics, referenced | 0.958 (0.916–1.007) | 0.855 (0.745–0.988) |
| fitted physics, absolute | 0.598 (0.462–0.643) | 0.585 (0.279–0.653) |

Periodic extensions on the three pilot clips (Table I; held-out 3-D error / persistence error):

| variant | SM-P2 | SM-P3 | OH-747 |
|---|---|---|---|
| Persistence | 1.000 | 1.000 | 1.000 |
| Physics only (ours) | 0.718 | 0.677 | 1.251 |
| Joint hybrid | 0.893 | 0.828 | 1.296 |
| Sequential, unrestricted | 1.333 | 0.725 | 1.338 |
| Physics + periodic (ours) | 0.731 | 0.668 | 1.189 |
| Sequential, nested | 0.729 | 0.716 | 1.205 |

## Code

```
obsref/
  xpbd.py             patch deformation gradient, stable Neo-Hookean constraints, Jacobi projection (Sec. III-B1)
  shape_matching.py   farthest-point scaffold and regional shape matching (Sec. III-B2)
  model.py            the scene model: parameters, one projection iteration, checkpointed rollout
  identification.py   fitting on the observed prefix (Sec. III-B3)
  forecast.py         observation referencing (Eq. 5/7) and the baselines (Sec. IV-B)
  residual.py         Laplacian modes and the periodic residual (Sec. III-C, IV-D)
  passive.py          the passive periodic-motion model (Sec. IV-E)
  metrics.py          held-out point error and the surgery-clustered bootstrap (Sec. IV-C)
  camera.py           projection for the image-space evaluation
scripts/              the steps above
tests/                unit tests and checks against the released fits (pytest)
tools/                building the data archive (maintainers only)
reconstruction/       source video -> episode -> clip: pipeline, raw SM-P3 example, export (bit-exact)
figures/              TikZ source of Fig. 2 and the palette
```

Coordinates are stored in units of 0.1 m; errors are reported in millimetres (calibrated stereo) or
nominal units (monocular and uncalibrated clips) via each clip's `world_to_report` factor.

## Data sources

Tissue tracks were reconstructed from Open-H-Embodiment (9 clips, OH-*), StereoMIS (SM-P2, SM-P3, and
the passive recording), and a deidentified recording collected under a UCSD Human Research Protections
Program protocol (IRB #070449), annotated at the University of Tennessee (clip `UCSD`). The released
files contain derived tracks and, for Figs. 1 and 5, six video frames from SM-P3 and OH-747. Please
also cite and follow the terms of the source datasets.

[DATA.md](DATA.md) lists the exact source episodes and frames of every clip, which sources are
public, their licenses, and how the tracks were reconstructed. [reconstruction/](reconstruction/README.md)
rebuilds the released clips bit for bit from the reconstructed episodes, and holds the
reconstruction pipeline with a raw StereoMIS excerpt from which SM-P3 is rebuilt bit for bit.

TODO: license for code and data.

## Citation

```bibtex
@article{olesch2026observation,
  title   = {Observation-Referenced Tissue Deformation Forecasting with Tool-Driven and Residual Dynamics},
  author  = {Olesch, Tom and Xiao, Nan and Xiao, Xiongye and DeLong, Jonathan C. and Liu, Fei},
  journal = {arXiv preprint arXiv:2610.14191},
  year    = {2026}
}
```
