"""Cut an episode H5 to a frame range — for usable windows found AFTER the build.

Slices every time-indexed dataset (shape[0] == T) to [f0, f1] inclusive, copies everything
else, and REBASES the rest state: /static/tissue_points becomes the tracked cloud at the new
first frame, so `static == tracked[0]` keeps holding (fitters initialise from it). /static/birth
is shifted and clamped. The output name re-encodes the raw range, so the viewer/catalogue treat
it as its own episode; the source file is left untouched.

Typical use: the grasp only starts N frames in, or camera motion invalidates the tail
(UCSD_grasp_a mono: usable 204..342 of 0..499 — regrasp settles at raw 6754, endoscope moves
from raw 6892).

  python reconstruction/pipeline/trim_episode.py --h5 <episode.h5> --f0 204 --f1 342
"""
import argparse
import os
import re

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h5', required=True)
    ap.add_argument('--f0', type=int, required=True, help='first kept episode frame (inclusive)')
    ap.add_argument('--f1', type=int, required=True, help='last kept episode frame (inclusive)')
    ap.add_argument('--out', default=None, help='default: rename the raw range in the filename')
    a = ap.parse_args()

    src = os.path.expanduser(a.h5)
    with h5py.File(src, 'r') as h:
        T = h['/tracked/tissue_xyz'].shape[0]
    assert 0 <= a.f0 <= a.f1 < T, f'range [{a.f0},{a.f1}] outside 0..{T - 1}'

    out = a.out
    if out is None:
        m = re.search(r'raw(\d+)-(\d+)', os.path.basename(src))
        assert m, 'filename has no rawA-B range — pass --out'
        r0, r1 = int(m.group(1)), int(m.group(2))
        step = (r1 - r0) // (T - 1) if T > 1 else 1
        out = src.replace(f'raw{r0}-{r1}', f'raw{r0 + a.f0 * step}-{r0 + a.f1 * step}')
    assert os.path.abspath(out) != os.path.abspath(src)

    sl = slice(a.f0, a.f1 + 1)
    Tn = a.f1 - a.f0 + 1
    with h5py.File(src, 'r') as hi, h5py.File(out, 'w') as ho:
        ho.attrs.update(dict(hi.attrs))
        if 'num_frames' in ho.attrs:
            ho.attrs['num_frames'] = Tn
        ho.attrs['trimmed_from'] = os.path.basename(src)
        ho.attrs['trim_range'] = [a.f0, a.f1]

        def visit(name, obj):
            if isinstance(obj, h5py.Group):
                g = ho.require_group(name)
                g.attrs.update(dict(obj.attrs))
                return
            data = obj[:]
            if data.shape and data.shape[0] == T:
                data = data[sl]
            ho.create_dataset(name, data=data)
            ho[name].attrs.update(dict(obj.attrs))

        hi.visititems(visit)

        # rebase the rest state onto the new first frame
        new_rest = hi['/tracked/tissue_xyz'][a.f0]
        ho['/static/tissue_points'][...] = new_rest
        if 'birth' in ho['/static']:
            b = ho['/static/birth'][:]
            ho['/static/birth'][...] = np.clip(b - a.f0, 0, Tn - 1)

    with h5py.File(out) as h:
        x = h['/tracked/tissue_xyz']
        ok = np.allclose(h['/static/tissue_points'][:], x[0])
        print(f'[trim] {os.path.basename(out)}: T={x.shape[0]} N={x.shape[1]} '
              f'static==tracked[0]: {ok}')
    print(f'[trim] wrote {out} (source untouched)')


if __name__ == '__main__':
    main()
