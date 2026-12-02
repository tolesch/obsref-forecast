#!/usr/bin/env bash
# Rebuild the SM-P3 clip from the raw example and compare it with the release, bit for bit.
#
#   bash reconstruction/example/run_example.sh
#
# Run in the pipeline's conda environment, with the external code bases set up as in
# reconstruction/pipeline/README.md and obsref-forecast-data.tar in the repository root.
set -euo pipefail
cd "$(dirname "$0")/../.."

export OBSREF_RAW=reconstruction/example
export OBSREF_WORK=${OBSREF_WORK:-work/example}
P=reconstruction/pipeline
A=$OBSREF_RAW/annotations
CONFIG=$OBSREF_RAW/p3_manip_long.yaml
NAME=reference_episode_P3_manip_long_fsat_raw8975-9963.h5
EPISODE=$OBSREF_WORK/episodes/$NAME

# frames and instrument masks
python $P/extract_clip.py --config $CONFIG
python $P/restore_annotations.py --tag p3_manip_long --clip P3_manip_long

# depth, tracks, reconstruction, episode; the grasped tissue next to the jaws stays valid
rm -f $EPISODE
python $P/build_episode.py --config $CONFIG --grasp_exempt_h5 $A/exemption/$NAME

# hand-selected grasp set, jaw trajectory from the marked jaw lines, fitting subsample
python $P/apply_annotations.py --episode $EPISODE --annotations $A/boundary/$NAME --only grasp_ids
python $P/rederive_tool_from_grasp.py --h5 $EPISODE --from_marks --smooth 5 --marks $A/jaw_marks/$NAME
python $P/make_stable_subsample.py --h5 $EPISODE

# frame times and the released clip files
python reconstruction/timestamps.py --clip p3_manip_long --start 225 --frames 989 \
    --video $OBSREF_RAW/stereomis/P3/video_raw8750-9963.mp4 --out $OBSREF_WORK/timestamps.npz
python reconstruction/export_clips.py --reference $OBSREF_WORK --out $OBSREF_WORK/export \
    --tags p3_manip_long --check obsref-forecast-data.tar
