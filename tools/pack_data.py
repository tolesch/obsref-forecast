"""Maintainer tool: build the data and checkpoint archive that users download.

  python tools/pack_data.py --out <folder>

Copies data/ and checkpoints/ into <folder>/obsref-forecast-data/, keeping only
what the code reads: no unused legacy arrays, and source episodes recorded by
file name only. Writes MANIFEST.sha256 inside the archive and the archive itself
as <folder>/obsref-forecast-data.tar. The numbers are unchanged; check with
scripts/reproduce.sh after extracting into a fresh clone.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
from pathlib import Path

import h5py

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obsref.data import CHECKPOINTS, DATA # noqa: E402

DROP = ('legacy_',)


def copy_h5(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(source, 'r') as src, h5py.File(target, 'w') as dst:
        for key, value in src.attrs.items():
            dst.attrs[key] = Path(str(value)).name if key == 'source' else value
        for key in src:
            if not key.startswith(DROP):
                src.copy(src[key], dst, name=key)


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    stage = args.out / 'obsref-forecast-data'
    if stage.exists():
        shutil.rmtree(stage)
    files = sorted(
        [
            *DATA.glob('clips/*.h5'),
            *DATA.glob('clips_prefix/*.h5'),
            DATA / 'passive/p3_passive.h5',
            DATA / 'figures/frames.h5',
        ]
    )
    for path in files:
        copy_h5(path, stage / 'data' / path.relative_to(DATA))
    for path in sorted(CHECKPOINTS.glob('*/*/*')):
        target = stage / 'checkpoints' / path.relative_to(CHECKPOINTS)
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == '.h5':
            copy_h5(path, target)
        else:
            shutil.copyfile(path, target)
    for path in stage.rglob('*.h5'): # nothing private may remain in attributes
        with h5py.File(path, 'r') as f:
            assert not any('/home/' in str(v) for v in f.attrs.values()), path
    entries = sorted(p for p in stage.rglob('*') if p.is_file())
    (stage / 'MANIFEST.sha256').write_text(
        ''.join(f'{sha256(p)}  {p.relative_to(stage)}\n' for p in entries)
    )
    archive = args.out / 'obsref-forecast-data.tar'
    with tarfile.open(archive, 'w') as tar:
        for path in [stage / 'MANIFEST.sha256', *entries]:
            tar.add(path, arcname=str(path.relative_to(stage)))
    print(f'{len(entries)} files, {archive.stat().st_size / 2**30:.2f} GiB -> {archive}')
    print(f'sha256 {sha256(archive)}')


if __name__ == '__main__':
    main()
