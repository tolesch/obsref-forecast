"""Temporally resample an episode (stride / offset / length) into a new episode H5.

Purpose: compare two ACQUISITION pipelines on the same scene. `reference_episode.h5` (gaussian
splatting) and `..._P3_manip_long_fsat_...h5` (FoundationStereo + AllTracker) are the same
manipulation, but the former is 125 frames and the latter 989. Correlating their motion signatures
puts the reference at fsat frames 0..750 sampled every 6th (r = +0.99), so resampling the fsat clip
the same way makes the two runs the SAME TASK — after which any difference in the fit is down to the
front end, not to clip length or horizon.

Every dataset whose first axis is the frame axis is sliced; /static and other groups are copied.

Usage:
  python reconstruction/pipeline/resample_episode_time.py \
      --in  work/episodes/reference_episode_P3_manip_long_fsat_raw8975-9963.h5 \
      --out work/episodes/reference_episode_P3_manip_long_fsat_ref125.h5 \
      --stride 6 --num 125
"""
import argparse
import os

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--num', type=int, default=0, help='number of output frames (0 = as many as fit)')
    a = ap.parse_args()

    src = os.path.expanduser(a.src)
    with h5py.File(src, 'r') as f:
        T = int(f.attrs.get('num_frames', f['/tracked/tissue_xyz'].shape[0]))
        sel = np.arange(a.offset, T, a.stride)
        if a.num:
            sel = sel[:a.num]
        if len(sel) == 0:
            raise SystemExit('empty selection')
        print(f'[resample] {os.path.basename(src)}: T={T} -> {len(sel)} frames '
              f'(offset {a.offset}, stride {a.stride}; raw span {sel[0]}..{sel[-1]})')

        tmp = os.path.expanduser(a.out) + '.tmp'
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or '.', exist_ok=True)
        with h5py.File(tmp, 'w') as g:
            for k, v in f.attrs.items():
                g.attrs[k] = v
            g.attrs['num_frames'] = len(sel)
            g.attrs['resampled_from'] = os.path.abspath(src)
            g.attrs['resample'] = f'offset={a.offset} stride={a.stride} num={len(sel)}'
            if 'fit_window' in f.attrs:
                g.attrs['fit_window'] = int(int(f.attrs['fit_window']) // max(a.stride, 1))

            def visit(name, obj):
                if isinstance(obj, h5py.Group):
                    g.require_group(name)
                    for k, v in obj.attrs.items():
                        g[name].attrs[k] = v
                    return
                d = obj
                # a dataset is time-indexed iff its first axis matches the frame count
                if d.shape and d.shape[0] == T:
                    data = d[:][sel]
                else:
                    data = d[:]
                kw = {}
                if data.nbytes > 1 << 20 and d.dtype != object:
                    kw = dict(compression='gzip', compression_opts=4)
                g.create_dataset(name, data=data, **kw)
                for k, v in d.attrs.items():
                    g[name].attrs[k] = v
            f.visititems(visit)
        os.replace(tmp, os.path.expanduser(a.out))
    print(f'[resample] wrote {a.out}')


if __name__ == '__main__':
    main()
