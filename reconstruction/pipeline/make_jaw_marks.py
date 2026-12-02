"""Store the hand-marked jaw lines of an episode together with the tracks of their points.

  python reconstruction/pipeline/make_jaw_marks.py --episode <annotated episode.h5> --out <marks.h5>

The jaw lines (lasso_grasp_web.py) are ids into the episode's dense tool cloud. The tool cloud
itself is not needed to derive the jaw trajectory, only the marked points, so this file keeps
their 3-D tracks (/jaw_points/xyz, valid) and the lines re-indexed into them.
rederive_tool_from_grasp.py --from_marks --marks <marks.h5> then gives the same /tool/t on
any rebuild of the episode.
"""

import argparse

import h5py
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    with h5py.File(args.episode, 'r') as f:
        lines = f['boundary/jaw_lines']
        names = sorted(lines)
        ids = np.unique(np.concatenate([lines[name][:] for name in names]))
        xyz = f['tool_cloud/xyz'][:, ids]
        valid = f['tool_cloud/valid'][:, ids]
        with h5py.File(args.out, 'w') as out:
            group = out.create_group('boundary/jaw_lines')
            for key, value in lines.attrs.items():
                group.attrs[key] = value
            for name in names:
                group.create_dataset(name, data=np.searchsorted(ids, lines[name][:]))
            points = out.create_group('jaw_points')
            points.create_dataset('xyz', data=xyz, compression='gzip')
            points.create_dataset('valid', data=valid, compression='gzip')
            points.create_dataset('tool_cloud_ids', data=ids)
    print(f'{len(names)} jaw line sides, {len(ids)} points -> {args.out}')


if __name__ == '__main__':
    main()
