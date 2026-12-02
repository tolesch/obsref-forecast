"""Clip files and the clip registry.

A clip file data/clips/<tag>.h5 holds

  real (T,N,3), valid (T,N)   tracked tissue positions (units of 0.1 m) and validity
  rest (N,3), inv_mass (N,)   reference surface
  grasp_ids (G,)              annotated grasp set
  tool (T,3), tool_R (T,3,3)  jaw translation and rotation
  times (T,)                  time stamps in seconds

and the attributes fit_end, world_to_report, unit, surgery and dataset.
"""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
CHECKPOINTS = Path(os.environ.get('OBSREF_CHECKPOINTS', ROOT / 'checkpoints'))
RESULTS = ROOT / 'results'


def clips():
    return yaml.safe_load((ROOT / 'configs/clips.yaml').read_text())['clips']


def tags(pilots_only=False):
    return [c['tag'] for c in clips() if c.get('pilot') or not pilots_only]


def label(tag):
    return next(c['label'] for c in clips() if c['tag'] == tag)


def clip_path(tag, surface='whole_clip'):
    folder = 'clips' if surface == 'whole_clip' else 'clips_prefix'
    return DATA / folder / f'{tag}.h5'


def load_clip(tag, surface='whole_clip'):
    with h5py.File(clip_path(tag, surface), 'r') as f:
        data = {key: f[key][:] for key in f if isinstance(f[key], h5py.Dataset)}
        data.update(dict(f.attrs))
    data['valid'] = data['valid'].astype(bool)
    data['tag'] = tag
    return data
