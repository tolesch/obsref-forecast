"""Where the pipeline reads and writes. Every location can be set by an environment variable."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _path(variable, default):
    return Path(os.path.expanduser(os.environ.get(variable, str(default)))).absolute()


RAW = _path('OBSREF_RAW', REPO / 'obsref-raw') # unzipped obsref-raw.zip
WORK = _path('OBSREF_WORK', REPO / 'work')
CLIPS = WORK / 'clips' # extracted frames, poses and masks per clip
INTERMEDIATE = WORK / 'intermediate' # depth maps and AllTracker tracks per clip
RECON = WORK / 'recon'
SEG = WORK / 'seg'
EPISODES = WORK / 'episodes'

EXTERNAL = _path('OBSREF_EXTERNAL', REPO / 'external')
FOUNDATION_STEREO = _path('FOUNDATION_STEREO', EXTERNAL / 'FoundationStereo')
FOUNDATION_STEREO_CHECKPOINT = _path(
    'FOUNDATION_STEREO_CHECKPOINT',
    FOUNDATION_STEREO / 'pretrained_models/pretrained_models/23-51-11/model_best_bp2.pth',
)
ALLTRACKER = _path('ALLTRACKER', EXTERNAL / 'alltracker')
VIDEO_DEPTH_ANYTHING = _path('VIDEO_DEPTH_ANYTHING', EXTERNAL / 'Video-Depth-Anything')
SAM3_CHECKPOINT = _path('SAM3_CHECKPOINT', EXTERNAL / 'sam3/checkpoints/sam3.pt')
TOOL_SEG_CHECKPOINT = _path('TOOL_SEG_CHECKPOINT', WORK / 'tool_seg/tool_seg.pt')

# Conda environments of the steps that call other code bases.
ENV_MAIN = os.environ.get('OBSREF_ENV_MAIN', 'obsref-pipeline')
ENV_FOUNDATION_STEREO = os.environ.get('OBSREF_ENV_FOUNDATION_STEREO', 'foundation_stereo')
ENV_ALLTRACKER = os.environ.get('OBSREF_ENV_ALLTRACKER', 'alltracker')
ENV_VDA = os.environ.get('OBSREF_ENV_VDA', 'video_depth_anything')


def raw_path(path):
    """Relative source paths in the configs are taken from RAW."""
    path = Path(os.path.expanduser(str(path)))
    return path if path.is_absolute() else RAW / path
