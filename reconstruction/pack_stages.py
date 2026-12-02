"""Maintainer tool: pack the raw sources and the reference stage as two zip files.

  python reconstruction/pack_stages.py --datasets ~/Datasets --clips ~/Datasets/StereoMIS_clips \
      --episodes <neural-xpbd>/data/surgery_real --timestamps <reference>/timestamps.npz --out .

obsref-raw.zip        source videos, calibration and metadata of every clip, plus the manual
                      annotations (instrument masks, grasp regions, grasp sets and jaw lines)
obsref-reference.zip  the reconstructed episodes and frame times; export_clips.py builds the
                      released clips from them bit for bit

Both are stored without compression (videos and HDF5 files are already compressed) and carry
a MANIFEST.sha256. The internal pipeline names the UCSD clip UTK and records absolute paths in
string attributes; episodes are copied with those attributes cleaned (UTK -> UCSD, paths ->
file names), every dataset and every other attribute checked unchanged, and the SHA-256 of
each original written to ORIGINAL_SHA256.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import h5py
import numpy as np

OPEN_H = 'Open-H-Embodiment/Surgical/cmr_surgical/cholecystectomy'
OPEN_H_EPISODES = {
    358: 0, 712: 0, 747: 0, 1639: 1, 1642: 1, 1643: 1, 2181: 2, 2637: 2, 2858: 2, 2859: 2,
}
STEREOMIS = {
    'P2_6': ['IFBS_ENDOSCOPE-part0006.mp4', 'StereoCalibration.ini', 'groundtruth.txt'],
    'P3': ['video.mp4', 'StereoCalibration.ini', 'groundtruth.txt'],
}
UCSD_VIDEO = 'UTK_Surgery/Segments/Robotic Cholecystectomy - Unedited-00.00.00.000-00.05.13.115-seg1.mp4'

# Annotation folders of the internal clip folders, by release name.
ANNOTATED_CLIPS = {
    **{f'openh_ep{n}': f'OPENH_ep{n}' for n in
       ['000358', '000712', '000747', '001639', '001642', '002181', '002637', '002858a', '002858b']},
    'p2_6_grasp_a': 'P2_6_grasp_a',
    'p2_6_combined': 'P2_6_combined',
    'p3_manip_long': 'P3_manip_long',
    'ucsd_grasp_a': 'UTK_grasp_a',
    'p3_passive_full': 'P3_passive_full',
}

EPISODES = [
    'reference_episode_OPENH_ep000358_VDAT_raw2134-3224.h5',
    'reference_episode_OPENH_ep000712_VDAT_raw794-1280.h5',
    'reference_episode_OPENH_ep000747_VDAT_raw1496-2446.h5',
    'reference_episode_OPENH_ep001639_VDAT_raw1842-2094.h5',
    'reference_episode_OPENH_ep001642_VDAT_raw3574-3994.h5',
    'reference_episode_OPENH_ep002181_VDAT_raw2804-3116.h5',
    'reference_episode_OPENH_ep002637_VDAT_raw974-1290.h5',
    'reference_episode_OPENH_ep002858a_VDAT_raw140-570.h5',
    'reference_episode_OPENH_ep002858b_VDAT_raw3056-6834.h5',
    'reference_episode_P2_6_grasp_a_fsat_grip120-200.h5',
    'reference_episode_P2_6_grasp_a_fsat_raw9021-9315.h5',
    'reference_episode_P3_manip_long_fsat_raw8975-9963.h5',
    'reference_episode_UTK_grasp_a_VDAT_raw6754-6892.h5',
    'reference_episode_P3_passive_full_fsat_raw1-5999.h5',
]
# Episodes whose grasp sets and jaw lines were annotated by hand. The _prekf files hold the
# originals transferred to the rebuilt OH-358 and OH-747; P2_6_combined holds the jaw lines
# of SM-P2.
ANNOTATED_EPISODES = [e for e in EPISODES if 'passive' not in e] + [
    'reference_episode_OPENH_ep000358_VDAT_raw2134-3224_prekf.h5',
    'reference_episode_OPENH_ep000747_VDAT_raw1496-2446_prekf.h5',
    'reference_episode_P2_6_combined_fsat_raw7399-9315.h5',
]

# Grasp sets the final build of an episode was exempted with (recon_to_episode --grasp_exempt_h5):
# the selection stored in the earlier version of the episode.
EXEMPTIONS = {
    'reference_episode_P3_manip_long_fsat_raw8975-9963.h5':
        'reference_episode_P3_manip_long_fsat_raw8975-9963_presegfix.h5',
}
# Label maps as used by a build whose masks were re-annotated afterwards.
LABELMAPS = ['P2_6_grasp_a_labelmaps.npz']

RAW_README = """obsref-raw: source data of the clips of arXiv:2610.14191

open-h/      Open-H-Embodiment, CMR cholecystectomy (CC BY 4.0): the ten endoscope videos and meta/
stereomis/   StereoMIS v0.0.1 (CC BY-NC-SA 4.0): P2_6 and P3 videos, calibration, camera poses
ucsd/        UCSD robotic cholecystectomy, segment 1
annotations/ manual inputs of the reconstruction:
  <clip>/sam_labels/    instrument masks per frame (SAM 3 annotator; trained segmenter for Open-H)
  <clip>/grasp_labels/  painted grasp regions
  boundary/<episode>.h5 hand-selected grasp sets and jaw lines (/boundary of the episode)
  jaw_marks/<episode>.h5 the jaw lines with the 3-D tracks of their marked tool points
  exemption/<episode>.h5 the grasp set an episode build kept valid next to the jaws
  labelmaps/             instrument label maps as used by a build, where the masks changed later

Frame ranges, licenses and the reconstruction steps: DATA.md of the repository.
"""

REFERENCE_README = """obsref-reference: reference stage of arXiv:2610.14191

episodes/       reconstructed tissue tracks, tool trajectories and annotations per clip
timestamps.npz  StereoMIS frame times from the source videos (reconstruction/timestamps.py)
ORIGINAL_SHA256 SHA-256 of the episode files the paper's inputs were frozen from. The files here
                differ from them only in string attributes (local paths reduced to file
                names, internal clip names); every dataset is unchanged.

From here every released clip is reproduced bit for bit:
  python reconstruction/export_clips.py --reference obsref-reference --out <folder> \\
      --check obsref-forecast-data.tar
"""


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


class Archive:
    def __init__(self, path, root):
        self.zip = zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED, allowZip64=True)
        self.root = root
        self.manifest = []

    def add_file(self, source, name):
        self.zip.write(source, f'{self.root}/{name}')
        self.manifest.append((sha256_file(source), name))

    def add_bytes(self, data, name):
        self.zip.writestr(f'{self.root}/{name}', data)
        self.manifest.append((sha256_bytes(data), name))

    def close(self, readme):
        self.add_bytes(readme.encode(), 'README.txt')
        lines = ''.join(f'{digest}  {name}\n' for digest, name in sorted(self.manifest, key=lambda x: x[1]))
        self.zip.writestr(f'{self.root}/MANIFEST.sha256', lines)
        self.zip.close()


def jaw_marks_file(episode):
    """The jaw lines of an episode with their points' tracks (make_jaw_marks.py), or None."""
    with h5py.File(episode, 'r') as f:
        if 'boundary/jaw_lines' not in f:
            return None
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'marks.h5'
        script = Path(__file__).with_name('pipeline') / 'make_jaw_marks.py'
        subprocess.run([sys.executable, str(script), '--episode', str(episode), '--out', str(path)],
                       check=True, stdout=subprocess.DEVNULL)
        clean_attributes(path)
        return path.read_bytes()


def release_name(name):
    return name.replace('UTK_', 'UCSD_').replace('utk_', 'ucsd_')


def clean_text(text):
    """Absolute paths become file names; internal UTK names become UCSD."""
    text = re.sub(r'/home/[^\s,;)\'"]+', lambda m: Path(m.group(0)).name, text)
    return release_name(text)


def clean_attributes(path):
    """Rewrite the string attributes of an HDF5 file in place; returns the changed ones."""
    changed = []
    with h5py.File(path, 'r+') as f:
        objects = [f]
        f.visititems(lambda name, obj: objects.append(obj))
        for obj in objects:
            for key, value in list(obj.attrs.items()):
                if isinstance(value, bytes):
                    value = value.decode()
                if isinstance(value, str) and clean_text(value) != value:
                    obj.attrs[key] = clean_text(value)
                    changed.append(f'{obj.name}@{key}')
    return changed


def identical(a, b):
    """Bitwise equality, also for variable-length (object) arrays."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype == object:
        return all(identical(u, v) for u, v in zip(a.ravel(), b.ravel()))
    return a.tobytes() == b.tobytes()


def same_content(original, cleaned, changed):
    """Every dataset and every unchanged attribute of the two files is identical."""
    with h5py.File(original, 'r') as a, h5py.File(cleaned, 'r') as b:
        names = []
        a.visititems(lambda name, obj: names.append(name))
        for name in [''] + names:
            x, y = (a[name], b[name]) if name else (a, b)
            for key in x.attrs:
                if f'{x.name}@{key}' not in changed:
                    u, v = x.attrs[key], y.attrs[key]
                    if type(u) is not type(v) or not identical(u, v):
                        return False
            if isinstance(x, h5py.Dataset):
                if x.dtype != y.dtype or x.shape != y.shape:
                    return False
                step = 120 if x.ndim else None
                for start in range(0, x.shape[0] if x.ndim else 1, step or 1):
                    part = slice(start, start + step) if step else ()
                    if not identical(x[part], y[part]):
                        return False
    return True


def cleaned_copy(source, folder):
    target = Path(folder) / release_name(source.name)
    shutil.copyfile(source, target)
    changed = clean_attributes(target)
    if not same_content(source, target, changed):
        raise ValueError(f'{source.name}: cleaning changed more than string attributes')
    print(source.name, 'cleaned:', ', '.join(changed) or 'nothing', flush=True)
    return target


def boundary_file(episode, only=None):
    """The /boundary group of an episode as a small HDF5 file, attributes cleaned."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'boundary.h5'
        with h5py.File(episode, 'r') as src, h5py.File(path, 'w') as dst:
            if only:
                dst.create_group('boundary').create_dataset(only, data=src['boundary'][only][:])
            else:
                src.copy(src['boundary'], dst, name='boundary')
        clean_attributes(path)
        return path.read_bytes()


def pack_raw(args):
    archive = Archive(args.out / 'obsref-raw.zip', 'obsref-raw')
    open_h = args.datasets / OPEN_H
    for name in ['info.json', 'episodes.jsonl', 'tasks.jsonl', 'modality.json']:
        archive.add_file(open_h / 'meta' / name, f'open-h/meta/{name}')
    for episode, chunk in OPEN_H_EPISODES.items():
        relative = f'videos/chunk-{chunk:03d}/observation.images.endoscope/episode_{episode:06d}.mp4'
        archive.add_file(open_h / relative, f'open-h/{relative}')
    stereomis = args.datasets / 'StereoMIS_0_0_1'
    archive.add_file(stereomis / 'License', 'stereomis/License')
    for sequence, names in STEREOMIS.items():
        for name in names:
            archive.add_file(stereomis / sequence / name, f'stereomis/{sequence}/{name}')
    video = args.datasets / UCSD_VIDEO
    archive.add_file(video, f'ucsd/{video.name}')

    for tag, folder in ANNOTATED_CLIPS.items():
        for kind in ['sam_labels', 'grasp_labels']:
            for path in sorted((args.clips / folder / kind).glob('*')):
                archive.add_file(path, f'annotations/{tag}/{kind}/{path.name}')
    for name in ANNOTATED_EPISODES:
        data = boundary_file(args.episodes / name)
        archive.add_bytes(data, f'annotations/boundary/{release_name(name)}')
    for name in ANNOTATED_EPISODES:
        if '_prekf' in name:
            continue
        data = jaw_marks_file(args.episodes / name)
        if data is not None:
            archive.add_bytes(data, f'annotations/jaw_marks/{release_name(name)}')
    for name, source in EXEMPTIONS.items():
        data = boundary_file(args.episodes / source, only='grasp_ids')
        archive.add_bytes(data, f'annotations/exemption/{release_name(name)}')
    for name in LABELMAPS:
        archive.add_file(args.labelmaps / name, f'annotations/labelmaps/{release_name(name)}')
    archive.close(RAW_README)


def pack_reference(args):
    archive = Archive(args.out / 'obsref-reference.zip', 'obsref-reference')
    originals = []
    for name in EPISODES:
        source = args.episodes / name
        originals.append(f'{sha256_file(source)}  episodes/{release_name(name)}\n')
        with tempfile.TemporaryDirectory(dir=args.staging) as folder:
            archive.add_file(cleaned_copy(source, folder), f'episodes/{release_name(name)}')
    archive.add_bytes(''.join(originals).encode(), 'ORIGINAL_SHA256')
    archive.add_file(args.timestamps, 'timestamps.npz')
    archive.close(REFERENCE_README)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--datasets', type=Path, required=True)
    parser.add_argument('--clips', type=Path, required=True)
    parser.add_argument('--episodes', type=Path, required=True)
    parser.add_argument('--timestamps', type=Path, required=True)
    parser.add_argument('--labelmaps', type=Path, help='folder of the build label maps (neural-xpbd data/seg)')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--staging', type=Path, help='folder for cleaned episode copies')
    parser.add_argument('--only', choices=['raw', 'reference'])
    args = parser.parse_args()
    if args.only != 'reference':
        pack_raw(args)
    if args.only != 'raw':
        pack_reference(args)


if __name__ == '__main__':
    main()
