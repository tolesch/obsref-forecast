"""Frame times of the StereoMIS clips from the source videos (needs ffprobe).

  python reconstruction/timestamps.py --stereomis <raw>/stereomis --out <reference>/timestamps.npz
  python reconstruction/timestamps.py --clip p2_6_grasp_a --video <video> --start 141 --frames 80 \
      --out timestamps.npz          # one clip from any video, e.g. the example excerpt

Grasp clips use the sorted packet timestamps of the video, the passive recording the
decoded frame timestamps. Times are relative to the clip's first frame.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import yaml

CONFIG = Path(__file__).with_name('clips.yaml')


def ffprobe(path, entries):
    command = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', entries]
    return json.loads(subprocess.check_output([*command, '-of', 'json', str(path)]))


def packet_times(path):
    info = ffprobe(path, 'packet=pts_time:stream=nb_frames')
    times = np.sort([float(p['pts_time']) for p in info['packets']])
    if len(times) != int(info['streams'][0]['nb_frames']) or not (np.diff(times) > 0).all():
        raise ValueError(f'{path}: packet timestamps do not match the frame count')
    return times


def decoded_times(path):
    info = ffprobe(path, 'frame=best_effort_timestamp_time')
    times = np.array([float(f['best_effort_timestamp_time']) for f in info['frames']])
    if not (np.diff(times) > 0).all():
        raise ValueError(f'{path}: decoded timestamps are not increasing')
    return times


def window(times, start, frames):
    selected = times[start : start + frames]
    if len(selected) != frames:
        raise ValueError('The video does not contain the clip frames')
    return selected - selected[0]


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stereomis', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--clip', help='one grasp clip: its tag')
    parser.add_argument('--video', type=Path, help='with --clip: the video holding its frames')
    parser.add_argument('--start', type=int, help='with --clip: index of its first frame in --video')
    parser.add_argument('--frames', type=int, help='with --clip: number of frames')
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text())

    if args.clip:
        times = window(packet_times(args.video), args.start, args.frames)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.out, **{args.clip: times})
        print('wrote', args.out)
        return
    if args.stereomis is None:
        parser.error('--stereomis is required unless --clip is given')

    result = {}
    for tag, source in config['video_times'].items():
        print(tag, flush=True)
        times = packet_times(args.stereomis / source['video'])
        result[tag] = window(times, source['start'], source['frames'])

    passive = config['passive']
    video = args.stereomis / passive['video']
    print('passive (decodes the whole video)', flush=True)
    result['p3_passive'] = window(decoded_times(video), passive['start'], passive['frames'])
    result['p3_passive_recording_sha256'] = np.array(sha256(video))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **result)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
