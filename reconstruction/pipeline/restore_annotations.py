"""Copy the manual annotations of a clip from obsref-raw into its clip folder.

  python reconstruction/pipeline/restore_annotations.py --tag p2_6_grasp_a --clip P2_6_grasp_a

Restores sam_labels/ (instrument masks) and grasp_labels/ (painted grasp regions), the two
annotations the build reads from the clip folder. Run it after extraction and before
build_episode.py. Grasp sets and jaw lines are carried over afterwards with
transfer_annotations.py from the reference episode.
"""

import argparse
import shutil

from paths import CLIPS, RAW


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', required=True, help='folder under obsref-raw/annotations/')
    parser.add_argument('--clip', required=True, help='clip name (the config\'s name)')
    args = parser.parse_args()

    source = RAW / 'annotations' / args.tag
    target = CLIPS / args.clip
    if not (target / 'video_frames').is_dir():
        raise SystemExit(f'{target} has no extracted frames; run the extraction first')
    for kind in ('sam_labels', 'grasp_labels'):
        if (source / kind).is_dir():
            shutil.copytree(source / kind, target / kind, dirs_exist_ok=True)
            count = len(list((source / kind).iterdir()))
            print(f'{kind}: {count} files -> {target / kind}')


if __name__ == '__main__':
    main()
