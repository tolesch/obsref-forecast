"""Transfer hand annotations from an OLD episode build to a NEW build of the same clip.

A rebuild renumbers every point, which orphans /boundary/grasp_ids (tissue ids) and
/boundary/jaw_lines (tool-track ids). Both clouds live in the same camera frame of the
same video, so the annotations transfer by 3-D nearest-neighbour at a reference frame:

  grasp : old grasp positions at the first frame where they are valid -> NN into the new
          tissue cloud at the same frame (radius-guarded, deduplicated);
  jaw   : each marked cluster's centroid at its first valid frame in the OLD tool cloud
          -> k nearest NEW tool-cloud points at that frame (run densify_tool_cloud on the
          new build FIRST so it has a dense tool cloud).

Verify visually afterwards (lasso tool / viewer) — transfer is geometric, not semantic.

Run in `neurop`:
  python reconstruction/pipeline/transfer_annotations.py --old <backup.h5> --new <rebuilt.h5>
"""
import argparse
import os

import h5py
import numpy as np
from scipy.spatial import cKDTree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old', required=True)
    ap.add_argument('--new', required=True)
    ap.add_argument('--radius_frac', type=float, default=0.02,
                    help='max NN distance for the grasp transfer, as fraction of the '
                         'cloud diagonal')
    ap.add_argument('--jaw_k', type=int, default=4)
    ap.add_argument('--frame_offset', type=int, default=0,
                    help='new_frame = old_frame + offset — for transferring into a LONGER '
                         'window that contains the old clip at an offset (e.g. P2_6_grasp_a '
                         '-> P2_6_combined: offset 1622)')
    a = ap.parse_args()

    with h5py.File(os.path.expanduser(a.old), 'r') as f:
        Xo = f['tracked/tissue_xyz']
        Vo = f['tracked/valid'][:] > 0
        g = (f['boundary/grasp_ids'][:].astype(np.int64)
             if 'boundary' in f and 'grasp_ids' in f['boundary'] else None)
        jaw = None
        if 'boundary' in f and 'jaw_lines' in f['boundary']:
            jg = f['boundary/jaw_lines']
            jaw = [(jg[f'line{i}_a'][:], jg[f'line{i}_b'][:])
                   for i in range(int(jg.attrs.get('n_lines', 0)))]
        To = Xo.shape[0]
        # reference frame for the grasp: first frame where most grasp points are valid
        if g is not None:
            fr = next((t for t in range(To) if Vo[t][g].mean() > 0.8), 0)
            g_pos = np.asarray(Xo[fr])[g]
            g_val = Vo[fr][g]
        oldtool = None
        if 'tool_cloud' in f:
            oldtool = (f['tool_cloud/xyz'][:], (f['tool_cloud/valid'][:] > 0))

    with h5py.File(os.path.expanduser(a.new), 'r+') as f:
        Tn_new = f['tracked/tissue_xyz'].shape[0]
        fr_n = min(fr + a.frame_offset, Tn_new - 1) if g is not None else 0
        Xn0 = np.asarray(f['tracked/tissue_xyz'][fr_n])
        Vn = f['tracked/valid'][:] > 0
        diag = float(np.linalg.norm(np.nanmax(Xn0, 0) - np.nanmin(Xn0, 0)))
        # ---- grasp ------------------------------------------------------------------
        if g is not None:
            ok_n = Vn[fr_n]
            tree = cKDTree(Xn0[ok_n])
            src = g_pos[g_val]
            d, nn = tree.query(src)
            keep = d <= a.radius_frac * diag
            new_ids = np.unique(np.flatnonzero(ok_n)[nn[keep]]).astype(np.int64)
            bg = f.require_group('boundary')
            if 'grasp_ids' in bg:
                del bg['grasp_ids']
            bg.create_dataset('grasp_ids', data=new_ids)
            bg.attrs['grasp_source'] = f'transfer_annotations.py from {os.path.basename(a.old)}'
            print(f'grasp: {g.size} old -> {new_ids.size} new ids '
                  f'(ref frame {fr}, median NN {np.median(d[keep]) / diag * 100:.2f}% diag, '
                  f'{int((~keep).sum())} dropped beyond radius)')
        # ---- jaw lines --------------------------------------------------------------
        if jaw and oldtool is not None and 'tool_cloud' in f:
            oxyz, oval = oldtool
            nxyz = f['tool_cloud/xyz'][:]
            nval = f['tool_cloud/valid'][:] > 0
            Tn = min(oxyz.shape[0], nxyz.shape[0])
            moved = []
            for i, (sa, sb) in enumerate(jaw):
                sides_new = []
                for side in (sa, sb):
                    side = side[side < oxyz.shape[1]]
                    cen, t_ref = None, 0
                    for t in range(Tn):
                        p = oxyz[t][side][oval[t][side]]
                        p = p[np.isfinite(p).all(1)]
                        if p.shape[0] >= 2:
                            cen, t_ref = np.median(p, 0), t
                            break
                    if cen is None:
                        sides_new = None
                        break
                    t_new = min(t_ref + a.frame_offset, nxyz.shape[0] - 1)
                    okt = nval[t_new] & np.isfinite(nxyz[t_new]).all(1)
                    tr = cKDTree(nxyz[t_new][okt])
                    _, nn = tr.query(cen, k=min(a.jaw_k, int(okt.sum())))
                    sides_new.append(np.flatnonzero(okt)[np.atleast_1d(nn)].astype(np.int64))
                if sides_new is None:
                    print(f'jaw line {i}: DROPPED (no valid frame in the old build)')
                    continue
                moved.append(sides_new)
            bg = f.require_group('boundary')
            for oldg in ('jaw_lines', 'jaw_line'):
                if oldg in bg:
                    del bg[oldg]
            jg = bg.create_group('jaw_lines')
            jg.attrs['n_lines'] = len(moved)
            jg.attrs['source'] = f'transfer_annotations.py from {os.path.basename(a.old)}'
            for i, (na, nb) in enumerate(moved):
                jg.create_dataset(f'line{i}_a', data=na)
                jg.create_dataset(f'line{i}_b', data=nb)
            print(f'jaw: transferred {len(moved)}/{len(jaw)} lines')


if __name__ == '__main__':
    main()
