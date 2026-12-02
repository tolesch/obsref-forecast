"""Copy a window of the tool trajectory from a longer episode of the same recording.

  python reconstruction/pipeline/window_tool.py \
      --source work/episodes/reference_episode_P2_6_combined_fsat_raw7399-9315.h5 \
      --target work/episodes/reference_episode_P2_6_grasp_a_fsat_grip120-200.h5 --start 1742

SM-P2 is driven by the jaw marked on the longer P2_6_combined episode (raw 7399-9315): frames
1742-1821 of it are raw 9141-9220, the frames of the SM-P2 clip. /tool/t and /tool/R are
replaced; the previous trajectory is kept as /tool/t_prox.
"""

import argparse

import h5py


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--start', type=int, required=True, help='source frame of target frame 0')
    args = parser.parse_args()

    with h5py.File(args.source, 'r') as source, h5py.File(args.target, 'r+') as target:
        frames = target['tool/t'].shape[0]
        window = slice(args.start, args.start + frames)
        if 't_prox' not in target['tool']:
            target['tool'].copy(target['tool/t'], 't_prox')
        for key in ('t', 'R'):
            target[f'tool/{key}'][...] = source[f'tool/{key}'][window]
        target['tool'].attrs['t_source'] = source['tool'].attrs.get('t_source', '')
        print(f'tool frames {window.start}..{window.stop - 1} of the source -> {frames} frames')


if __name__ == '__main__':
    main()
