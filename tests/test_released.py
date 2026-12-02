"""Checks against the released data and fits; skipped when they are not downloaded."""

import h5py
import numpy as np
import pytest
import torch

from obsref.data import CHECKPOINTS, clip_path, load_clip
from obsref.forecast import baselines, referenced
from obsref.metrics import point_errors
from obsref.model import SceneModel

TAG = 'p2_6_grasp_a'
needs_data = pytest.mark.skipif(
    not (clip_path(TAG).exists() and (CHECKPOINTS / 'main' / TAG).exists()),
    reason='data or checkpoints not downloaded (see README)',
)


@needs_data
def test_sm_p2_ratio_matches_the_paper():
    data = load_clip(TAG)
    real, valid, end = data['real'].astype(float), data['valid'], int(data['fit_end'])
    with h5py.File(CHECKPOINTS / 'main' / TAG / 'result.h5', 'r') as f:
        raw = f['identified_raw'][:].astype(float)
    ours = point_errors(referenced(raw, real, valid, end), real, valid, end)[0]
    persistence = point_errors(baselines(data)[0]['persistence'], real, valid, end)[0]
    assert f'{ours / persistence:.3f}' == '0.718'


@needs_data
def test_released_parameters_load_into_the_model():
    data = load_clip(TAG)
    model = SceneModel(data, device='cpu')
    model.load_state_dict(
        torch.load(CHECKPOINTS / 'main' / TAG / 'model.pt', map_location='cpu', weights_only=True)
    )
    with h5py.File(CHECKPOINTS / 'main' / TAG / 'result.h5', 'r') as f:
        assert np.allclose(model.attachment().detach().numpy(), f['anchor'][:], atol=1e-7)
        assert np.allclose(model.rigidity().detach().numpy(), f['rigidity'][:], atol=1e-7)
        assert np.isclose(float(model.grip()), f.attrs['grip'], atol=1e-7)


@needs_data
@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
def test_released_fit_replays():
    data = load_clip(TAG)
    model = SceneModel(data)
    model.load_state_dict(
        torch.load(CHECKPOINTS / 'main' / TAG / 'model.pt', map_location='cuda', weights_only=True)
    )
    with torch.no_grad():
        replay = model.rollout(20).cpu().numpy()
    with h5py.File(CHECKPOINTS / 'main' / TAG / 'result.h5', 'r') as f:
        assert np.abs(replay - f['identified_raw'][:21]).max() < 1e-4
