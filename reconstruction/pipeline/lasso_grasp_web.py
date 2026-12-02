"""Lasso the grasped tissue ONCE — point correspondence carries it through the episode.

The grasp set is a set of tracked POINTS, not pixels: every point has a stable id for the whole
episode, so marking the region on one well-chosen frame (grip established) fixes it for all
frames. This replaces per-frame painting and SAM propagation for the grasp region entirely —
SAM segments OBJECTS, and "the annulus of tissue attached to the jaws" is not an object, so it
always snapped to either the instrument or the whole fold.

Flow: pick the frame with the slider -> click a polygon around the held tissue -> Enter closes
it -> enclosed points that are VALID on that frame join the selection (remove mode subtracts).
Scrub to any other frame to VERIFY: the selected points ride the tissue via correspondence — if
they stay glued to the fold through the pull, the set is right. SAVE writes
/boundary/grasp_ids (+ optional /subsamples/<name> rewrite so the grasp survives thinning,
same recipe as derive_grasp_from_motion --update_subsample).

The selection is drawn server-side into the frame JPEG, so the client is an <img> plus a
polygon overlay. Close other processes holding the H5 before SAVE (no SWMR).

Run (env `neurop`):
  python reconstruction/pipeline/lasso_grasp_web.py                 # CATALOGUE of every fsat episode:
                                                              # star + grasp status per card,
                                                              # click one to lasso it, <- back
  python reconstruction/pipeline/lasso_grasp_web.py --h5 <file.h5>  # single episode directly
"""
import argparse
import io
import json
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import cv2
import h5py

from paths import CLIPS, EPISODES
import numpy as np

# nominal StereoMIS intrinsics for 640x512 — the SAME constants the recon back-projected with
# (incremental_recon.py), so reprojection is exact by construction
FX = FY = 577.5528
CX, CY = 326.3471, 250.3300

CAT_PAGE = """<!doctype html><meta charset=utf-8><title>grasp catalogue</title><style>
body{margin:0;background:#111;color:#eee;font:14px system-ui}
#hd{padding:10px 16px;background:#1b1b1b;font-weight:600}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px;padding:12px 16px}
.card{background:#1d1f1e;border:1px solid #333;border-radius:8px;overflow:hidden;cursor:pointer;
 position:relative}
.card:hover{border-color:#37c49b}
.card img{width:100%;display:block;aspect-ratio:5/4;object-fit:cover}
.card .b{padding:8px 10px}
.card .n{font:600 13px ui-monospace,monospace;word-break:break-all}
.card .m{color:#93a49c;font-size:12px;margin-top:3px}
.chip{display:inline-block;padding:2px 8px;border-radius:6px;font:700 11px ui-monospace,monospace;
 margin-top:5px}
.done{background:#0f2e27;color:#37c49b}.todo{background:#3a2a10;color:#e3a52a}
.star{position:absolute;top:6px;right:8px;font-size:18px;color:#ffc82e;text-shadow:0 0 4px #000}
#load{position:fixed;inset:0;background:#000a;display:none;align-items:center;justify-content:center;
 font-size:18px;color:#37c49b}
</style>
<div id=hd>Grasp labelling — click an episode to lasso. ✓ = /boundary/grasp_ids present.</div>
<div id=grid>__CARDS__</div>
<div id=load>loading episode… (~10 s)</div>
<script>
function open_ep(i){document.getElementById('load').style.display='flex';
 fetch('/open',{method:'POST',body:JSON.stringify({idx:i})}).then(r=>r.json())
 .then(d=>{if(d.error){alert(d.error);load.style.display='none';}else location.href='/lasso';});}
</script>"""

PAGE = """<!doctype html><meta charset=utf-8><title>lasso grasp</title><style>
body{margin:0;background:#111;color:#eee;font:13px system-ui}
#bar{padding:8px 12px;background:#1b1b1b;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
#bar kbd{background:#333;border-radius:3px;padding:1px 5px}
#wrap{position:relative;max-width:1280px;margin:8px auto}
#im{width:100%;display:block;border-radius:4px}
#ov{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
#mode.add{color:#6c6}#mode.rem{color:#c66}#mode.jaw{color:#6cf}
input[type=range]{width:340px;accent-color:#37c49b}
button{background:#2b2b2b;color:#eee;border:1px solid #444;border-radius:4px;padding:3px 10px}
</style>
<div id=bar>
 <a href="/" style="color:#37c49b;text-decoration:none;font-weight:700">&#10554; catalogue</a>
 <span style="font:600 12px ui-monospace,monospace;color:#93a49c">__NAME__</span>
 <span>frame <input type=range id=fr min=0 max=__TMAX__ value=__T0__><span id=tc></span></span>
 <span>pts <input type=range id=al min=0 max=100 value=45 style="width:90px"><span id=alv>45%</span></span>
 <span id=mode class=add>ADD</span><span id=nsel></span>
 <span><kbd>click</kbd> vertex · <kbd>enter</kbd>/<kbd>dblclick</kbd> close · <kbd>esc</kbd> cancel ·
 <kbd>a</kbd>/<kbd>r</kbd> add/remove · <kbd>j</kbd> jaw lines (2 clicks each; e.g. 2 edge + 2 cross) ·
 <kbd>u</kbd> undo · <kbd>x</kbd> clear ·
 <kbd>&larr;</kbd><kbd>&rarr;</kbd> scrub · <kbd>s</kbd> save</span>
 <button id=savebtn>SAVE</button><span id=msg style="color:#7a7"></span>
</div>
<div id=wrap><img id=im><svg id=ov></svg></div>
<script>
let t=__T0__,mode='add',poly=[],jawpts=[];
const W=__CW__,H=__CH__;
function url(){return '/frame?t='+t+'&a='+al.value+'&r='+Math.random().toString(36).slice(2,7);}
function refresh(){im.src=url();tc.textContent=t;fr.value=t;}
function drawpoly(){
 let s='';if(poly.length){s='<polyline points="'+poly.map(p=>px(p)).join(' ')+
  '" fill="none" stroke="#ffd24c" stroke-width="2"/>';
 s+=poly.map(p=>{const[cx,cy]=px(p).split(',');
  return '<circle cx="'+cx+'" cy="'+cy+'" r="3" fill="#ffd24c"/>'}).join('');}
 s+=jawpts.map(p=>{const[cx,cy]=px(p).split(',');
  return '<circle cx="'+cx+'" cy="'+cy+'" r="6" fill="none" stroke="#6cf" stroke-width="2"/>'}).join('');
 ov.innerHTML=s;}
function px(p){const r=im.getBoundingClientRect();
 return (p[0]*r.width/W)+','+(p[1]*r.height/H);}
function imgxy(e){const r=im.getBoundingClientRect();
 return [ (e.clientX-r.left)*W/r.width, (e.clientY-r.top)*H/r.height ];}
im.addEventListener('click',e=>{
 if(mode=='jaw'){jawpts.push(imgxy(e));drawpoly();
  if(jawpts.length==2){fetch('/jawmark',{method:'POST',
    body:JSON.stringify({t:t,p0:jawpts[0],p1:jawpts[1]})}).then(r=>r.json())
   .then(d=>{msg.textContent=d.error?('ERROR: '+d.error):
     ('jaw line '+d.jaw+' \u2713 \u2014 add more (2 clicks each) or s to save');
    jawpts=[];drawpoly();refresh();});}
  return;}
 poly.push(imgxy(e));drawpoly();});
im.addEventListener('dblclick',e=>{e.preventDefault();close_poly();});
function close_poly(){if(poly.length<3){poly=[];drawpoly();return;}
 fetch('/lasso',{method:'POST',body:JSON.stringify({t:t,poly:poly,mode:mode})})
  .then(r=>r.json()).then(d=>{nsel.textContent=d.selected+' pts';poly=[];drawpoly();refresh();});}
function post(u){fetch(u,{method:'POST',body:JSON.stringify({mode:mode})}).then(r=>r.json())
 .then(d=>{nsel.textContent=d.selected+' pts'+(d.jaw?(' \u00b7 '+d.jaw+' jaw lines'):'');refresh();});}
savebtn.onclick=()=>save();
function save(){fetch('/save',{method:'POST'}).then(r=>r.json())
 .then(d=>{msg.textContent=d.error?('ERROR: '+d.error):('saved '+d.saved+' ids \\u2713');});}
fr.addEventListener('input',()=>{t=+fr.value;refresh();});
al.addEventListener('input',()=>{alv.textContent=al.value+'%';refresh();});
addEventListener('keydown',e=>{const k=e.key;
 if(k=='Enter')close_poly();
 else if(k=='Escape'){poly=[];jawpts=[];drawpoly();}
 else if(k=='ArrowRight'){t=Math.min(t+ (e.shiftKey?10:1),__TMAX__);refresh();}
 else if(k=='ArrowLeft'){t=Math.max(t-(e.shiftKey?10:1),0);refresh();}
 else if(k=='a'){mode='add';document.getElementById('mode').textContent='ADD';
  document.getElementById('mode').className='add';}
 else if(k=='r'){mode='remove';document.getElementById('mode').textContent='REMOVE';
  document.getElementById('mode').className='rem';}
 else if(k=='j'){mode='jaw';jawpts=[];document.getElementById('mode').textContent='JAW';
  document.getElementById('mode').className='jaw';}
 else if(k=='u')post('/undo');
 else if(k=='x')post('/clear');
 else if(k=='s')save();});
refresh();
</script>"""


class App:
    def __init__(self, h5_path, subsample, min_life=0.8):
        self.h5_path = h5_path
        self.subsample = subsample
        self.min_life = float(min_life) # jaw marks snap only to tracks alive this often
        self.margin = 0 # clickable padding around the video frame
        with h5py.File(h5_path, 'r') as h:
            self.xyz = h['/tracked/tissue_xyz'][:] # (T,N,3) scaled camera frame
            self.valid = h['/tracked/valid'][:]
            self.jpegs = h['/video/frames'][:] # (T,) vlen jpeg bytes
            has_tc = 'tool_cloud' in h and 'xyz' in h['tool_cloud']
            self.tool_xyz = h['/tool_cloud/xyz'][:] if has_tc else None
            self.tool_valid = (h['/tool_cloud/valid'][:] > 0) if (has_tc and 'valid' in h['tool_cloud']) else None
            self.jaw_lines = [] # [(a_ids, b_ids), ...] tool-track ids
            if 'boundary' in h:
                bnd = h['boundary']
                if 'jaw_lines' in bnd:
                    jg = bnd['jaw_lines']
                    for i in range(int(jg.attrs.get('n_lines', 0))):
                        self.jaw_lines.append((jg[f'line{i}_a'][:].astype(np.int64),
                                               jg[f'line{i}_b'][:].astype(np.int64)))
                elif 'jaw_line' in bnd: # legacy single line
                    jl = bnd['jaw_line']
                    self.jaw_lines.append((jl['end_a_ids'][:].astype(np.int64),
                                           jl['end_b_ids'][:].astype(np.int64)))
        self.T, self.N = self.xyz.shape[:2]
        self.sel = np.zeros(self.N, bool)
        with h5py.File(h5_path, 'r') as h: # preload the SAVED grasp so reopening
            if 'boundary' in h and 'grasp_ids' in h['boundary']: # an episode shows it
                _g = h['boundary/grasp_ids'][:]
                self.sel[_g[_g < self.N]] = True
        self.hist = []
        print(f'[lasso] {os.path.basename(h5_path)}: T={self.T} N={self.N}')

    def project(self, t):
        p = self.xyz[t]
        z = np.clip(p[:, 2], 1e-6, None)
        return FX * p[:, 0] / z + CX, FY * p[:, 1] / z + CY

    def project_tool(self, t):
        p = self.tool_xyz[t]
        z = np.clip(p[:, 2], 1e-6, None)
        return FX * p[:, 0] / z + CX, FY * p[:, 1] / z + CY

    def jaw_ends(self, t):
        """List of (2,3) world segments of the marked jaw lines at frame t (mean of
        each side's valid tracked tool points); lines with a dead side are skipped."""
        if not self.jaw_lines or self.tool_xyz is None:
            return []
        segs = []
        for a_ids, b_ids in self.jaw_lines:
            ends = []
            for side in (a_ids, b_ids):
                pts = self.tool_xyz[t][side]
                if self.tool_valid is not None:
                    pts = pts[self.tool_valid[t][side]]
                pts = pts[np.isfinite(pts).all(1)] if pts.size else pts
                if pts.shape[0] >= 2:
                    med = np.median(pts, axis=0) # drop members that ran away
                    d = np.linalg.norm(pts - med, axis=1)
                    mad = np.median(d)
                    keep = d <= max(3.0 * mad, 1e-6)
                    if keep.sum() >= 2:
                        pts = pts[keep]
                    ends.append(np.median(pts, axis=0))
                elif pts.shape[0] == 1:
                    ends.append(pts[0])
            if len(ends) == 2:
                segs.append(np.array(ends))
        return segs

    def render(self, t, alpha=0.45):
        frame = cv2.imdecode(np.frombuffer(self.jpegs[t], np.uint8), cv2.IMREAD_COLOR)
        # The instrument often leaves the field of view, and AllTracker keeps predicting
        # positions outside the image (measured: 3-4% of them). Pad the canvas so those
        # points can be seen AND clicked; margin pixels are dark grey, not black, so the
        # border of the real frame stays obvious.
        m = self.margin
        if m:
            im = np.full((frame.shape[0] + 2 * m, frame.shape[1] + 2 * m, 3), 28, np.uint8)
            im[m:m + frame.shape[0], m:m + frame.shape[1]] = frame
            cv2.rectangle(im, (m - 1, m - 1),
                          (m + frame.shape[1], m + frame.shape[0]), (70, 70, 70), 1)
        else:
            im = frame
        H0, W0 = 512, 640
        u, v = self.project(t)
        u, v = u + m, v + m
        ok = self.valid[t] & (u >= 0) & (u < im.shape[1] - 1) & (v >= 0) & (v < im.shape[0] - 1)
        ui, vi = u[ok].astype(int), v[ok].astype(int)
        at = 0.85 * alpha # tissue a notch fainter than tool
        im[vi, ui] = ((1 - at) * im[vi, ui] + at * np.array([180, 140, 60])).astype(np.uint8)
        # tool tracks: faint steel-blue tint — shows where a jaw click can snap
        if self.tool_xyz is not None:
            ut, vt = self.project_tool(t)
            ut, vt = ut + m, vt + m
            okt = (self.tool_valid[t] if self.tool_valid is not None
                   else np.ones(ut.shape[0], bool))
            okt = okt & np.isfinite(ut) & np.isfinite(vt)
            okt = okt & (ut >= 0) & (ut < im.shape[1] - 1) & (vt >= 0) & (vt < im.shape[0] - 1)
            uti, vti = ut[okt].astype(int), vt[okt].astype(int)
            for dx in (0, 1): # 2x2 footprint — single tinted pixels
                for dy in (0, 1): # vanish under JPEG compression
                    ui2 = np.clip(uti + dx, 0, im.shape[1] - 1)
                    vi2 = np.clip(vti + dy, 0, im.shape[0] - 1)
                    im[vi2, ui2] = ((1 - alpha) * im[vi2, ui2]
                                    + alpha * np.array([255, 170, 70])).astype(np.uint8)
        s = ok & self.sel
        us, vs = u[s].astype(int), v[s].astype(int)
        for dx in (0, 1):
            for dy in (0, 1):
                im[np.clip(vs + dy, 0, im.shape[0] - 1),
                   np.clip(us + dx, 0, im.shape[1] - 1)] = (60, 255, 90)
        # marked jaw lines: cluster members (magenta) + line — so a mis-snapped
        # cluster is visible immediately
        if self.jaw_lines and self.tool_xyz is not None:
            for a_ids, b_ids in self.jaw_lines:
                for side in (a_ids, b_ids):
                    sv = side[self.tool_valid[t][side]] if self.tool_valid is not None else side
                    q = self.tool_xyz[t][sv]
                    q = q[np.isfinite(q).all(1)] if q.size else q
                    for pt in q:
                        cv2.circle(im, (int(round(FX * pt[0] / max(pt[2], 1e-6) + CX)) + m,
                                        int(round(FY * pt[1] / max(pt[2], 1e-6) + CY)) + m),
                                   2, (255, 0, 255), -1)
        for je in self.jaw_ends(t):
            uv = [(int(round(FX * q[0] / max(q[2], 1e-6) + CX)) + m,
                   int(round(FY * q[1] / max(q[2], 1e-6) + CY)) + m) for q in je]
            cv2.line(im, uv[0], uv[1], (0, 200, 255), 1)
            for q in uv:
                cv2.circle(im, q, 3, (0, 200, 255), 1)
        # selected-but-invalid this frame: mark faintly at last projection so drops are visible
        return cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()

    def lasso(self, t, poly, mode):
        self.hist.append(self.sel.copy())
        u, v = self.project(t)
        pts = np.stack([u, v], 1).astype(np.float32)
        cnt = np.array(poly, np.float32) - self.margin
        inside = np.array([cv2.pointPolygonTest(cnt, (float(x), float(y)), False) >= 0
                           for x, y in pts])
        cand = inside & self.valid[t]
        if mode == 'add':
            self.sel |= cand
        else:
            self.sel &= ~cand
        return int(self.sel.sum())

    def jawmark(self, t, p0, p1):
        """Snap the two clicked jaw ends to the nearest tracked TOOL points; the line
        then moves with those tracks for the whole episode (same trick as the grasp)."""
        if self.tool_xyz is None:
            return {'error': 'episode has no /tool_cloud (no tracked tool points)'}
        m = self.margin
        p0 = [p0[0] - m, p0[1] - m] # padded canvas -> image coordinates
        p1 = [p1[0] - m, p1[1] - m]
        u, v = self.project_tool(t)
        ok = self.tool_valid[t] if self.tool_valid is not None else np.ones(u.shape[0], bool)
        ok = ok & np.isfinite(u) & np.isfinite(v)
        # A jaw mark is only useful if its tracks exist on the frames we will USE it on.
        # Where the grasper is partly out of view (only the tip visible) the tracks on the
        # hidden part are born late; snapping to them makes the line fly around on exactly
        # the frames the fit window covers. So restrict candidates to long-lived tracks.
        if self.tool_valid is not None:
            life = self.tool_valid.mean(0)
            keep = life >= self.min_life
            if (ok & keep).sum() >= 4:
                ok = ok & keep
            else:
                print(f'[lasso] warning: <4 long-lived tool tracks near this click '
                      f'(min_life={self.min_life}); falling back to all valid tracks')
        sides = []
        for (px_, py_) in (p0, p1):
            d = np.hypot(u - px_, v - py_)
            d[~ok] = np.inf
            near = np.argsort(d)[:8]
            near = near[d[near] < 12] # tight: stay ON the clicked spot
            if near.size >= 3: # reject depth outliers (mask-edge
                z = self.tool_xyz[t][near][:, 2] # bleed into the background)
                zm = np.median(z)
                mad = np.median(np.abs(z - zm))
                near = near[np.abs(z - zm) <= max(0.03, 4.0 * mad)]
            if near.size < 2:
                return {'error': 'too few tracked tool points within 12 px of that click — '
                                 'click closer to visible tracks or scrub to a clearer frame'}
            sides.append(near.astype(np.int64))
        self.jaw_lines.append((sides[0], sides[1]))
        ends_uv = []
        for side in sides:
            q = self.tool_xyz[t][side]
            q = q[np.isfinite(q).all(1)]
            m = np.median(q, axis=0)
            ends_uv.append([round(float(FX * m[0] / max(m[2], 1e-6) + CX), 1),
                            round(float(FY * m[1] / max(m[2], 1e-6) + CY), 1)])
        print(f'[lasso] jaw line {len(self.jaw_lines)} @fr{t}: '
              f'click ({p0[0]:.0f},{p0[1]:.0f})->snap ({ends_uv[0][0]:.0f},{ends_uv[0][1]:.0f}), '
              f'click ({p1[0]:.0f},{p1[1]:.0f})->snap ({ends_uv[1][0]:.0f},{ends_uv[1][1]:.0f})')
        return {'jaw': len(self.jaw_lines), 'ends_uv': ends_uv}

    def save(self):
        ids = np.where(self.sel)[0].astype(np.int64)
        if ids.size == 0 and not self.jaw_lines:
            return {'error': 'nothing to save (no selection, no jaw lines)'}
        try:
            with h5py.File(self.h5_path, 'a') as h:
                g = h.require_group('boundary')
                if self.jaw_lines:
                    for old in ('jaw_lines', 'jaw_line'):
                        if old in g:
                            del g[old]
                    jg = g.create_group('jaw_lines')
                    jg.attrs['n_lines'] = len(self.jaw_lines)
                    jg.attrs['source'] = 'lasso_grasp_web.py multi-line jaw mark'
                    for i, (aa, bb) in enumerate(self.jaw_lines):
                        jg.create_dataset(f'line{i}_a', data=np.asarray(aa, np.int64))
                        jg.create_dataset(f'line{i}_b', data=np.asarray(bb, np.int64))
                if ids.size == 0:
                    print('[lasso] wrote jaw line only')
                    return {'saved': 0, 'jaw': True}
                if 'grasp_ids' in g:
                    del g['grasp_ids']
                g.create_dataset('grasp_ids', data=ids)
                g.attrs['grasp_source'] = 'lasso_grasp_web.py (one-frame lasso, correspondence)'
                if self.subsample and f'subsamples/{self.subsample}' in h:
                    key = f'subsamples/{self.subsample}'
                    old = h[f'{key}/indices'][:].astype(np.int64)
                    k2 = int(min(300, ids.size)) # FPS-thin the grasp into the subsample
                    P = self.xyz[0][ids]
                    pick = [0]
                    d2 = np.linalg.norm(P - P[0], axis=1)
                    for _ in range(1, k2):
                        j = int(np.argmax(d2))
                        pick.append(j)
                        d2 = np.minimum(d2, np.linalg.norm(P - P[j], axis=1))
                    gsel = ids[np.array(pick)]
                    rest = np.setdiff1d(old, gsel)
                    need = max(len(old) - len(gsel), 0)
                    rng = np.random.default_rng(0)
                    if len(rest) > need:
                        rest = np.sort(rng.choice(rest, need, replace=False))
                    new = np.sort(np.unique(np.concatenate([gsel, rest])))
                    del h[f'{key}/indices']
                    h[key].create_dataset('indices', data=new.astype(np.int64))
                    print(f'[lasso] /{key}: {len(gsel)} grasp points forced in')
        except (OSError, BlockingIOError) as ex:
            return {'error': f'{type(ex).__name__}: close other viewers of this H5 and retry'}
        print(f'[lasso] wrote {ids.size} ids -> /boundary/grasp_ids')
        return {'saved': int(ids.size)}


def scan_catalogue(pattern):
    """Cheap per-episode status for the overview: shape, grasp state, star, pick, thumb."""
    import base64
    import glob as _glob
    import re as _re
    picks = set()
    pp = f'{EPISODES}/.episode_picks.json'
    if os.path.exists(pp):
        try:
            picks = set(json.load(open(pp)))
        except Exception:
            picks = set()
    rows = []
    for p in sorted(_glob.glob(pattern)):
        try:
            with h5py.File(p, 'r') as h:
                if 'video' not in h or 'frames' not in h['video']:
                    continue
                T, N = h['/tracked/tissue_xyz'].shape[:2]
                ng = int(h['/boundary/grasp_ids'].shape[0]) \
                    if 'boundary' in h and 'grasp_ids' in h['boundary'] else 0
                nj = 0
                if 'boundary' in h:
                    if 'jaw_lines' in h['boundary']:
                        nj = int(h['boundary/jaw_lines'].attrs.get('n_lines', 0))
                    elif 'jaw_line' in h['boundary']:
                        nj = 1
                jm = h['/video/frames'][T // 2]
        except OSError:
            continue # mid-write or locked: skip this scan
        im = cv2.imdecode(np.frombuffer(jm, np.uint8), cv2.IMREAD_COLOR)
        th = cv2.resize(im, (260, 208))
        thumb = base64.b64encode(cv2.imencode('.jpg', th, [cv2.IMWRITE_JPEG_QUALITY, 70])[1]).decode()
        stem = os.path.basename(p)[:-3]
        clip = _re.split(r'_(?:fsat|VDAT|MONO)',
                         stem.replace('reference_episode_', ''))[0]
        starred = False
        mp = f'{CLIPS}/{clip}/meta.json'
        if os.path.exists(mp):
            try:
                starred = bool(json.load(open(mp)).get('starred', False))
            except Exception:
                pass
        rows.append(dict(path=p, stem=stem, T=T, N=N, n_grasp=ng, n_jaw=nj, starred=starred,
                         picked=stem in picks, thumb=thumb))
    rows.sort(key=lambda r: (not r['starred'], not r['picked'], r['n_grasp'] > 0, r['stem']))
    return rows


def catalogue_html(rows):
    cards = []
    for i, r in enumerate(rows):
        chip = (f'<span class="chip done">&#10003; {r["n_grasp"]} grasp pts</span>'
                if r['n_grasp'] else '<span class="chip todo">no grasp yet</span>')
        chip += (f' <span class="chip done">jaw &#10003; {r["n_jaw"]} line'
                 f'{"s" if r["n_jaw"] != 1 else ""}</span>'
                 if r.get('n_jaw') else ' <span class="chip todo">no jaw</span>')
        if r.get('picked'):
            chip += ' <span class="chip done" style="background:#123c5a;color:#6db3e8">use</span>'
        star = '<span class=star>&#9733;</span>' if r['starred'] else ''
        cards.append(
            f'<div class=card onclick="open_ep({i})">{star}'
            f'<img src="data:image/jpeg;base64,{r["thumb"]}">'
            f'<div class=b><div class=n>{r["stem"]}</div>'
            f'<div class=m>{r["T"]} fr &middot; {r["N"] / 1000:.0f}k pts</div>{chip}</div></div>')
    return CAT_PAGE.replace('__CARDS__', ''.join(cards))


class Handler(SimpleHTTPRequestHandler):
    app: App = None
    rows = None # catalogue mode when set
    pattern = None
    subsample = None
    min_life = 0.8
    margin = 120

    def _html(self, page):
        body = page.encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith('/frame'):
            if Handler.app is None:
                self.send_error(409, 'no episode open')
                return
            from urllib.parse import parse_qs, urlparse
            q = parse_qs(urlparse(self.path).query)
            t = int(q.get('t', ['0'])[0])
            t = max(0, min(self.app.T - 1, t))
            alpha = min(1.0, max(0.0, float(q.get('a', ['45'])[0]) / 100.0))
            body = self.app.render(t, alpha)
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith('/lasso') and Handler.app is not None:
            name = os.path.basename(self.app.h5_path)[:-3]
            self._html(PAGE.replace('__TMAX__', str(self.app.T - 1))
                       .replace('__T0__', str(self.app.T // 2)).replace('__NAME__', name)
                       .replace('__CW__', str(640 + 2 * self.app.margin))
                       .replace('__CH__', str(512 + 2 * self.app.margin)))
            return
        if Handler.rows is not None: # catalogue mode: rescan so grasp badges stay current
            Handler.rows = scan_catalogue(Handler.pattern)
            self._html(catalogue_html(Handler.rows))
            return
        # single-episode mode: the lasso page IS the root
        name = os.path.basename(self.app.h5_path)[:-3]
        self._html(PAGE.replace('__TMAX__', str(self.app.T - 1))
                   .replace('__T0__', str(self.app.T // 2)).replace('__NAME__', name)
                   .replace('__CW__', str(640 + 2 * self.app.margin))
                   .replace('__CH__', str(512 + 2 * self.app.margin)))

    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0))
        data = json.loads(self.rfile.read(n) or b'{}')
        if self.path == '/open':
            try:
                row = Handler.rows[int(data['idx'])]
                Handler.app = App(row['path'], Handler.subsample, Handler.min_life)
                Handler.app.margin = Handler.margin # replaces the previous one
                out = {'ok': row['stem']}
            except Exception as ex:
                out = {'error': f'{type(ex).__name__}: {ex}'}
            body = json.dumps(out).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if Handler.app is None:
            self.send_error(409, 'no episode open')
            return
        if self.path == '/lasso':
            out = {'selected': self.app.lasso(int(data['t']), data['poly'], data.get('mode', 'add'))}
        elif self.path == '/undo':
            if data.get('mode') == 'jaw':
                if self.app.jaw_lines:
                    self.app.jaw_lines.pop()
            elif self.app.hist:
                self.app.sel = self.app.hist.pop()
            out = {'selected': int(self.app.sel.sum()), 'jaw': len(self.app.jaw_lines)}
        elif self.path == '/clear':
            if data.get('mode') == 'jaw':
                self.app.jaw_lines = []
            else:
                self.app.hist.append(self.app.sel.copy())
                self.app.sel[:] = False
            out = {'selected': int(self.app.sel.sum()), 'jaw': len(self.app.jaw_lines)}
        elif self.path == '/jawmark':
            out = self.app.jawmark(int(data['t']), data['p0'], data['p1'])
        elif self.path == '/save':
            out = self.app.save()
        else:
            self.send_error(404)
            return
        body = json.dumps(out).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h5', default=None,
                    help='open ONE episode directly; omit for the catalogue of --pattern')
    ap.add_argument('--pattern', default=f'{EPISODES}/reference_episode_*_raw[0-9]*.h5',
                    help='matches _fsat_rawA-B and _VDAT_rawA-B but not the *_raw.h5 sidecars')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--host', default='localhost')
    ap.add_argument('--margin', type=int, default=120,
                    help='clickable padding (px) drawn around the video frame, so jaw '
                         'lines and lassos can be placed where the instrument has left '
                         'the field of view (AllTracker still predicts positions there)')
    ap.add_argument('--min_life', type=float, default=0.8,
                    help='jaw marks snap only to tool tracks valid in at least this '
                         'fraction of frames (keeps the line off parts of the grasper '
                         'that are hidden for part of the clip)')
    ap.add_argument('--subsample', default='n2000',
                    help='rewrite this /subsamples entry so the grasp survives thinning '
                         '("" to skip)')
    a = ap.parse_args()
    Handler.subsample = a.subsample or None
    Handler.min_life = a.min_life
    Handler.margin = a.margin
    if a.h5:
        Handler.app = App(os.path.expanduser(a.h5), Handler.subsample, a.min_life)
        Handler.app.margin = a.margin
    else:
        Handler.pattern = a.pattern
        Handler.rows = scan_catalogue(a.pattern)
        print(f'[lasso] catalogue: {len(Handler.rows)} episode(s) '
              f'({sum(1 for r in Handler.rows if not r["n_grasp"])} without grasp)')

    class Srv(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True
    srv = Srv((a.host, a.port), partial(Handler, directory='.'))
    print(f'[lasso] http://{a.host}:{a.port}/   (lasso -> enter -> scrub to verify -> s to save)')
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
