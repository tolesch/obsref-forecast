# Reconstruction stages

The released clips come from two earlier stages, each packed as one zip file:

| stage | file | content |
|---|---|---|
| raw | `obsref-raw.zip` (2.9 GB) | source videos, calibration and metadata of every clip; the manual annotations (instrument masks, grasp regions, grasp sets, jaw lines) |
| reference | `obsref-reference.zip` (7.1 GB) | the reconstructed episodes (tissue tracks, tool trajectory, annotations) and the StereoMIS frame times |
| release | `obsref-forecast-data.tar` | the clips, passive recording and fitted models used by `scripts/` |

**From the reference stage on, everything is reproduced bit for bit.** `export_clips.py`
builds every clip, prefix clip and the passive recording from the episodes, and `--check`
compares every array and attribute with the released archive:

```bash
unzip obsref-reference.zip
python reconstruction/export_clips.py --reference obsref-reference --out exported \
    --check obsref-forecast-data.tar # ends with "All exported files equal the release."
```

Point sets, grasp sets and cutoffs are fixed rules on the episode (see `clips.yaml`):
the episode's `n2000_stable` subsample, its annotated grasp set (for SM-P2 the one of the untrimmed
episode the clip was cut from), and `fit_end = T // 2`. The prefix clips and the passive cases
follow the selection rules of Sec. V-C and IV-E.

**From raw to reference, the pipeline in [pipeline/](pipeline/README.md) reproduces the builds;
for SM-P3 the whole chain, source video to released clip, is verified bit for bit**
(`bash reconstruction/example/run_example.sh`, on the raw excerpt in [example/](example/README.md)).
Which other clips and stages are verified is listed in the pipeline README. Frame times are
recomputed exactly from the videos:

```bash
unzip obsref-raw.zip
python reconstruction/timestamps.py --stereomis obsref-raw/stereomis --out timestamps.npz
```

The episodes themselves come from stereo or monocular depth, AllTracker tracking and the manual
annotations. Depth and tracking were deterministic on the build machine; on other GPUs or
library versions they may not be, so the reference stage is the record. Its episodes are the
files the paper's inputs were frozen from, with local paths and internal clip names removed from
string attributes; every dataset is unchanged, and `ORIGINAL_SHA256` lists the hashes of the
original files.

StereoMIS-derived files are CC BY-NC-SA 4.0. `pack_stages.py` builds both zip files (maintainers only).
