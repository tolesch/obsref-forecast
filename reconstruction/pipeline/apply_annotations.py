"""Write the hand-selected grasp set and jaw lines into a rebuilt episode.

  python reconstruction/pipeline/apply_annotations.py --episode <episode.h5> \
      --annotations obsref-raw/annotations/boundary/<episode>.h5

Replaces /boundary with the group stored in the annotation file (grasp_ids: tissue point ids,
jaw_lines: tool-cloud point ids, as drawn with lasso_grasp_web.py). The ids are valid only for an
episode whose reconstruction equals the original one, which the pipeline reproduces when run
with the configs' settings. For a reconstruction that differs, use transfer_annotations.py.
"""

import argparse

import h5py


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', required=True)
    parser.add_argument('--annotations', required=True)
    parser.add_argument('--only', choices=['grasp_ids', 'jaw_lines'], help='copy one entry only')
    args = parser.parse_args()

    with h5py.File(args.annotations, 'r') as source, h5py.File(args.episode, 'r+') as target:
        boundary = target.require_group('boundary')
        for key, value in source['boundary'].attrs.items():
            boundary.attrs[key] = value
        for name in source['boundary']:
            if args.only and name != args.only:
                continue
            if name in boundary:
                del boundary[name]
            source.copy(source['boundary'][name], boundary, name=name)
            print(f'/boundary/{name} <- {args.annotations}')


if __name__ == '__main__':
    main()
