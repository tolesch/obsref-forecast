"""Maintainer tool: copy the few video frames the figures need out of the full episodes.

  python tools/extract_figure_frames.py --episodes <folder with the reference_episode_*.h5 files>

Writes data/figures/frames.h5 with the embedded (encoded) video frames, byte for
byte, and the SM-P3 instrument mask used to blank the attachment map in Fig. 1.
Only needed to rebuild the data bundle; users download frames.h5.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obsref.data import DATA, load_clip # noqa: E402

EPISODES = {
    'p3_manip_long': 'reference_episode_P3_manip_long_fsat_raw8975-9963.h5',
    'openh_ep000747': 'reference_episode_OPENH_ep000747_VDAT_raw1496-2446.h5',
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--episodes', type=Path, required=True)
    args = parser.parse_args()
    out = DATA / 'figures/frames.h5'
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, 'w') as f:
        for tag, name in EPISODES.items():
            data = load_clip(tag)
            end, last = int(data['fit_end']), len(data['real']) - 1
            frames = sorted({0, end // 2, end, last}) if tag == 'p3_manip_long' else [end, last]
            group = f.create_group(tag)
            with h5py.File(args.episodes / name, 'r') as episode:
                ids = data['source_ids'].astype(int)
                assert len(episode['video/frames']) == len(data['real'])
                for frame in frames: # the clip's tracks are the episode's tracks at these frames
                    np.testing.assert_array_equal(
                        data['real'][frame], episode['tracked/tissue_xyz'][frame][ids]
                    )
                    payload = episode['video/frames'][frame].tobytes()
                    group.create_dataset(
                        f'frame_{frame:04d}', data=np.frombuffer(payload, np.uint8)
                    )
                if tag == 'p3_manip_long':
                    group.create_dataset(
                        'tool_mask', data=episode['video/labels'][end // 2] >= 3, compression='gzip'
                    )
                    group['tool_mask'].attrs['frame'] = end // 2
    print('wrote', out)


if __name__ == '__main__':
    main()
