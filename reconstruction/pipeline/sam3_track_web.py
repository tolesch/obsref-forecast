"""Browser-based SAM 3 VIDEO tool tracker (Trame), with a clip catalogue.

Launch with no clip and you land on a CATALOGUE of every extracted clip under
work/clips/ (thumbnail + surgery/type/frame-count + a badge showing
whether it already has saved tool masks). Click a card to open it; the annotator then:
type the instrument name (default "tool") -> SAM 3 DETECTS every matching tool ->
PROPAGATE tracks them across the whole clip via memory -> scrub to any drift frame,
pick an instance chip, click to correct -> PROPAGATE again -> SAVE. "⟵ catalogue"
returns to the grid to pick another. Tools-only.

MULTIPLE tools: one concept detection seeds ALL matching instances at once; each is
kept as a SEPARATE instance with its own label. The instance chips select which one your
corrective clicks refine. Buttons: LOCK converts every detected instance into a user
tracker object (seeds a click at each) so they ALL survive propagation — SAM 3's detector
otherwise drops the weaker tools (new_det_thresh 0.7 / NMS); "＋ tool" adds a fresh
instance so a click can seed one DETECT missed or that appears later; "✕ instance" drops
a spurious one. Typical flow: DETECT -> LOCK -> PROPAGATE -> correct on drift -> SAVE.

LABELS — tools vs occluders:
  0        tissue/background (kept, tracked)
  3,4,5..  TOOLS      -> excluded from tracking (occlusion) AND drive the grasp/tool-tip
  10,11..  OCCLUDERS  -> excluded from tracking ONLY; NOT grasp candidates
For a non-tool object (white rubber, gauze, a clip): "＋ occluder" -> CLICK it to seed ->
PROPAGATE. It's masked out of the tissue trajectory without being mistaken for the grasping
instrument. (Seeding is the CLICK; ＋occluder only sets the type — a click is still required.)
Downstream occlusion takes "label >= 3" (tools + occluders); the tool-tip takes "3..9".

REVIEWED: if a clip has nothing to segment (no tool/occluder in view), click "reviewed·no
masks" — it writes a marker so the catalogue shows "reviewed — no masks" (distinct from a
"not segmented" clip you haven't looked at yet). Re-opening a segmented clip loads its
saved masks as a read-only outline overlay (toggle with the checkbox).

Uses SAM 3's NON-MULTIPLEX single-object video predictor (build_sam3_video_predictor,
base facebook/sam3 checkpoint). The multiplex (16-object) model OOMs on 12 GB; the
single-object model fits at ~6 GB (see memory: sam3-vram-12gb). SAM 3 is concept-first:
a text prompt DETECTS the object, then clicks REFINE it (a bare click cannot seed a
track), so DETECT before clicking. For a tool that no prompt detects, use the SAM 2
tracker instead (reconstruction/pipeline/sam2_track_web.py). The model loads once at
startup; selecting a clip only starts a fresh SAM 3 session on its frames.

Frames come from the extracted clips' rectified left frames
(work/clips/<clip>/video_frames/{raw:06d}l.png, from
reconstruction/pipeline/extract_clip.py); the raw frame number is parsed from each filename so
tool masks save as <clip>/sam_labels/{raw:06d}.png (tool instances = labels 3, 4, ...;
background 0). After saving, build the episode (which packages sam_labels -> occlusion + /tool/t):
  python reconstruction/pipeline/build_episode.py --config .../<clip>.yaml

Long clips are PAGED into windows of --win frames (default 600) so each SAM 3 session fits
in GPU memory — a 12 GB card OOMs on ~1500 frames at once (~13 MB/frame + a ~6 GB model).
Segment + SAVE each window, then "win ⟹" to the next; masks save by real-raw frame number
so the windows compose into one complete sam_labels/. Lower --win if you still OOM.

Run in the `sam3` env:
  python reconstruction/pipeline/sam3_track_web.py                 # catalogue of all clips
  python reconstruction/pipeline/sam3_track_web.py --clip P3_manip_long   # jump straight in
  python reconstruction/pipeline/sam3_track_web.py --win 300       # smaller windows if OOM
"""
import argparse
import base64
import glob
import json
import os
import re
import shutil

import cv2
import numpy as np

# reduce CUDA fragmentation OOM on long clips (matters on a 12 GB card); harmless elsewhere.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

from paths import CLIPS as CLIPS_ROOT, SAM3_CHECKPOINT

SAM3_CKPT = str(SAM3_CHECKPOINT)
TOOL = 3 # tool labels 3,4,5,...  (occlusion + drive the grasp/tool-tip)
OCCLUDER = 10 # occluder labels 10,11,12,...  (non-tool: occlusion ONLY, excluded from the grasp)
GRASP = 20 # grasp labels 20,21,...  the TISSUE the tool is holding. Saved to a SEPARATE
           # file (<clip>/grasp_labels/) because in sam_labels label>=3 means "occlude
           # this", and grasped tissue is exactly what we want to keep and drive with.
REVIEWED = '.reviewed' # marker file in sam_labels/ => clip was reviewed, intentionally has no masks
TOOL_BGR = (0, 255, 0)
# per-tool-instance colours: (BGR for the cv2 overlay, hex for the UI chip)
INSTANCE_COLORS = [
    ((40, 230, 40), '#28e628'), # green
    ((60, 60, 240), '#f03c3c'), # red
    ((240, 180, 40), '#28b4f0'), # blue
    ((40, 210, 240), '#f0d228'), # yellow
    ((240, 90, 220), '#dc5af0'), # magenta
    ((230, 230, 40), '#28e6e6'), # cyan
]
# per-occluder-instance colours (whites/greys/tan — visually distinct from the tool palette)
GRASP_COLORS = [
    ((255, 200, 0), '#00c8ff'), # cyan
    ((200, 255, 0), '#00ffc8'), # aqua
]

OCCLUDER_COLORS = [
    ((235, 235, 235), '#ebebeb'), # white
    ((160, 160, 160), '#a0a0a0'), # grey
    ((120, 170, 210), '#d2aa78'), # tan
    ((170, 120, 170), '#aa78aa'), # mauve
]


def clip_seg_summary(clip_dir, n_frames):
    """(status_text, chip_colour) for the catalogue from a clip's sam_labels/."""
    sd = os.path.join(clip_dir, 'sam_labels')
    pngs = sorted(glob.glob(os.path.join(sd, '*.png')))
    if pngs:
        labels = set()
        for p in pngs[::max(1, len(pngs) // 30)]: # sample ~30 frames for the label set (speed)
            im = cv2.imread(p, 0)
            if im is not None:
                labels |= {int(v) for v in np.unique(im)}
        tools = sorted(l for l in labels if TOOL <= l < OCCLUDER)
        occs = sorted(l for l in labels if l >= OCCLUDER)
        parts = []
        if tools:
            parts.append('tool ' + ','.join(str(l - TOOL + 1) for l in tools))
        if occs:
            parts.append('occ ' + ','.join(str(l - OCCLUDER + 1) for l in occs))
        text = f'{len(pngs)}/{n_frames} · ' + (' · '.join(parts) if parts else 'empty')
        return text, ('green' if len(pngs) >= n_frames else 'amber')
    if os.path.exists(os.path.join(sd, REVIEWED)):
        return 'reviewed — no masks', 'grey'
    return 'not segmented', 'blue-grey'


def scan_static(root, max_frames=0):
    """One-time per-clip catalogue metadata (name, surgery, type, frames, thumbnail)."""
    entries = {}
    for d in sorted(glob.glob(os.path.join(root, '*'))):
        fd = os.path.join(d, 'video_frames')
        lefts = sorted(glob.glob(os.path.join(fd, '*l.png')))
        if max_frames:
            lefts = lefts[:max_frames]
        if not lefts:
            continue
        nm = os.path.basename(d)
        meta = {}
        mp = os.path.join(d, 'meta.json')
        if os.path.exists(mp):
            try:
                meta = json.load(open(mp))
            except Exception:
                meta = {}
        raws = [int(re.search(r'(\d+)l\.png$', os.path.basename(p)).group(1)) for p in lefts]
        img = cv2.imread(lefts[0])
        tw = 260
        th = cv2.resize(img, (tw, max(1, int(tw * img.shape[0] / img.shape[1]))))
        ok, buf = cv2.imencode('.jpg', cv2.convertScaleAbs(th, alpha=1.4, beta=12))
        thumb = 'data:image/jpeg;base64,' + base64.b64encode(buf).decode()
        entries[nm] = dict(
            name=nm, surgery=meta.get('surgery', nm.split('_')[0]),
            kind='manip' if 'manip' in nm else 'passive',
            n_frames=len(lefts), raw_range=f'{raws[0]}–{raws[-1]}', thumb=thumb)
    return entries


def clip_cards(static, root):
    """Merge static metadata with the live segmentation summary + hand-annotations (re-read each view)."""
    cards = []
    for nm, s in static.items():
        text, color = clip_seg_summary(os.path.join(root, nm), s['n_frames'])
        m = {}
        mp = os.path.join(root, nm, 'meta.json')
        if os.path.exists(mp):
            try:
                m = json.load(open(mp))
            except Exception:
                m = {}
        ng = m.get('n_grasp_tools', None)
        nt = m.get('n_manip_tools', None)
        cards.append({**s, 'seg_label': text, 'seg_color': color,
                      'organ': m.get('organ', '') or '',
                      'starred': bool(m.get('starred', False)),
                      'n_grasp_tools': '' if ng is None else str(ng),
                      'n_manip_tools': '' if nt is None else str(nt)})
    # starred clips first — they are the ones to work on next
    cards.sort(key=lambda c: (not c['starred'], c['name']))
    return cards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clips_root', default=CLIPS_ROOT, help='folder of extracted clips for the catalogue')
    ap.add_argument('--clip', default=None,
                    help="open this clip directly (name under clips_root); omit for the catalogue")
    ap.add_argument('--frames_dir', default=None,
                    help="(alternative to --clip) open an ad-hoc video_frames dir; masks -> sibling sam_labels/")
    ap.add_argument('--out_dir', default=None, help="override the mask output dir (single-clip modes)")
    ap.add_argument('--prompt', default='tool', help="default text prompt for the tool")
    ap.add_argument('--max_frames', type=int, default=0, help="cap total frames used (0 = all)")
    ap.add_argument('--win', type=int, default=400,
                    help="frames per SAM 3 session; longer clips are PAGED into windows so each fits "
                         "in GPU memory (~13 MB/frame on top of the ~6 GB model). Raise if you have more "
                         "VRAM, lower if you OOM. (600 OOMed on the 12 GB 4070 with the Open-H clips "
                         "once several instances + a grasp object were tracked; 400 holds.)")
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--open_browser', action='store_true',
                    help='auto-open a browser (OFF by default — over SSH it opens via XQuartz; '
                         'just open the URL in your own browser instead)')
    ap.add_argument('--no_browser', action='store_true', help=argparse.SUPPRESS) # back-compat no-op
    args = ap.parse_args()
    root = os.path.expanduser(args.clips_root)
    WIN = max(1, args.win) # frames per session (paging bound for long clips)

    print('[track] loading SAM 3 (non-multiplex)...')
    import torch
    from sam3.model_builder import build_sam3_video_predictor
    predictor = build_sam3_video_predictor(checkpoint_path=SAM3_CKPT, gpus_to_use=[0])

    static = scan_static(root, args.max_frames)
    print(f'[track] catalogue: {len(static)} clips under {root}')

    from trame.app import get_server
    from trame.ui.vuetify3 import SinglePageLayout
    from trame.widgets import vuetify3, html
    server = get_server(client_type='vue3')
    st = server.state

    # ---- mutable per-clip state (populated by load_clip) ----
    C = dict(name=None, out_dir=None, lefts=[], raws=[], H=0, W=0, N=0, frames_bgr=[], sid=None, work=None,
             all_lefts=[], n_total=0, win_start=0)
    S = dict(idx=0, neg=False, bright=1.4,
             obj_ids=[], # tracked SAM 3 object ids, in creation order
             kind={}, # obj_id -> 'tool' | 'occ' | 'grasp'
             label_of={}, # obj_id -> class label (tools 3,4,.. ; occluders 10,11,..)
             active=None, # obj_id currently receiving corrective clicks
             clicks={}, # (obj_id, frame_idx) -> [(x, y, lbl), ...]
             existing={}, # frame_idx -> label image (H,W) already on disk (read-only reference)
             masks={}) # frame_idx -> {obj_id: bool (H, W)}

    def req(**kw):
        return predictor.handle_request(request=dict(session_id=C['sid'], **kw))['outputs']

    BASE = {'tool': TOOL, 'occ': OCCLUDER, 'grasp': GRASP}
    PAL = {'tool': INSTANCE_COLORS, 'occ': OCCLUDER_COLORS, 'grasp': GRASP_COLORS}

    def kind_of(oid):
        return S['kind'].get(oid, 'tool')

    def relabel():
        """Assign labels by type/order: tools -> 3,4,5.. ; occluders -> 10,11.. ; grasps -> 20,21.."""
        n = {'tool': 0, 'occ': 0, 'grasp': 0}
        for o in S['obj_ids']:
            k = kind_of(o)
            S['label_of'][o] = BASE[k] + n[k]
            n[k] += 1

    def inst_index(oid):
        """(kind, 0-based index within its type) for colouring/naming."""
        k = kind_of(oid)
        idx = [o for o in S['obj_ids'] if kind_of(o) == k].index(oid)
        return k, idx

    def bgr_of(oid):
        k, idx = inst_index(oid)
        return PAL[k][idx % len(PAL[k])][0]

    def masks_all(outputs, keep=None):
        """{obj_id: bool (H, W)} for every returned object (optionally filtered to `keep`)."""
        oids = [int(o) for o in outputs.get('out_obj_ids', [])]
        masks = outputs.get('out_binary_masks')
        res = {}
        if masks is None:
            return res
        for k, o in enumerate(oids):
            if keep is not None and o not in keep:
                continue
            m = masks[k]
            m = np.asarray(m.detach().cpu() if hasattr(m, 'detach') else m).squeeze() > 0
            if m.shape != (C['H'], C['W']):
                m = cv2.resize(m.astype(np.uint8), (C['W'], C['H']), interpolation=cv2.INTER_NEAREST).astype(bool)
            res[o] = m
        return res

    def refresh_instances():
        insts = []
        for o in S['obj_ids']:
            occ, idx = inst_index(o)
            pal = OCCLUDER_COLORS if occ else INSTANCE_COLORS
            insts.append(dict(id=int(o), label=int(S['label_of'][o]),
                              name=f'{"occ" if occ else "tool"} {idx + 1}',
                              color=pal[idx % len(pal)][1], active=(o == S['active'])))
        st.instances = insts
        st.flush()

    def load_clip(name, fd=None, out_dir=None):
        """Resolve `name`'s frames + output dir, then load its FIRST window into a SAM 3 session."""
        clip_dir = os.path.join(root, name)
        fd = fd or os.path.join(clip_dir, 'video_frames')
        out_dir = out_dir or os.path.join(clip_dir, 'sam_labels')
        os.makedirs(out_dir, exist_ok=True)
        all_lefts = sorted(glob.glob(os.path.join(fd, '*l.png')))
        if args.max_frames:
            all_lefts = all_lefts[:args.max_frames]
        if not all_lefts:
            st.status = f'no *l.png frames in {fd}'
            st.flush()
            return
        C.update(name=name, out_dir=out_dir, all_lefts=all_lefts, n_total=len(all_lefts), win_start=0)
        load_window()

    def load_window():
        """Load the current window (C['win_start'] .. +WIN) into a fresh SAM 3 session. Long clips
        are paged so each session fits in GPU memory (a 12 GB card can't hold ~1500 frames at once).
        Masks save by real-raw frame number, so windows compose into one complete sam_labels/."""
        if C['sid'] is not None:
            try:
                predictor.handle_request(request=dict(type='close_session', session_id=C['sid']))
            except Exception as e:
                print('[warn] close_session:', e)
        if C['work'] and os.path.isdir(C['work']):
            shutil.rmtree(C['work'], ignore_errors=True)
        name, ws = C['name'], C['win_start']
        lefts = C['all_lefts'][ws:ws + WIN]
        raws = [int(re.search(r'(\d+)l\.png$', os.path.basename(p)).group(1)) for p in lefts]
        H, W = cv2.imread(lefts[0]).shape[:2]
        nwin = (C['n_total'] + WIN - 1) // WIN
        wi = ws // WIN
        work = os.path.join('/tmp', f'sam3track_{name}')
        if os.path.isdir(work):
            shutil.rmtree(work)
        os.makedirs(work)
        print(f'[track] {name} window {wi + 1}/{nwin}: frames {ws}..{ws + len(lefts) - 1} '
              f'(raw {raws[0]}..{raws[-1]}) {W}x{H} -> {C["out_dir"]}')
        st.status = f'loading {name} window {wi + 1}/{nwin} ({len(lefts)} frames)...'
        st.flush()
        frames_bgr = []
        for i, p in enumerate(lefts):
            img = cv2.imread(p)
            frames_bgr.append(img)
            cv2.imwrite(os.path.join(work, f'{i}.jpg'), img)
        sid = predictor.handle_request(request=dict(
            type='start_session', resource_path=work,
            offload_video_to_cpu=True, offload_state_to_cpu=True))['session_id']
        C.update(lefts=lefts, raws=raws, H=H, W=W, N=len(lefts), frames_bgr=frames_bgr, sid=sid, work=work)
        S.update(idx=0, neg=False, active=None, obj_ids=[], kind={}, label_of={})
        S['clicks'].clear()
        S['masks'].clear()
        S['existing'] = {} # already-saved labels -> read-only reference overlay
        _gdir = os.path.join(os.path.dirname(C['out_dir']), 'grasp_labels')
        for i, raw in enumerate(raws):
            merged = None
            # tool/occluder masks and any GRASP region live in separate files; show both, so
            # RELOAD can re-seed either as editable instances.
            for src in (os.path.join(C['out_dir'], f'{raw:06d}.png'),
                        os.path.join(_gdir, f'{raw:06d}.png')):
                if not os.path.exists(src):
                    continue
                lab = cv2.imread(src, 0)
                if lab is None:
                    continue
                if lab.shape != (H, W):
                    lab = cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST)
                if not (lab >= TOOL).any():
                    continue
                merged = lab if merged is None else np.where(lab >= TOOL, lab, merged)
            if merged is not None:
                S['existing'][i] = merged
        st.has_existing = bool(S['existing'])
        st.instances = []
        st.frame_max = len(lefts) - 1
        st.frame = 0
        st.clip_name = name
        st.multi_win = nwin > 1
        st.win_info = (f'window {wi + 1}/{nwin} · raw {raws[0]}–{raws[-1]}' if nwin > 1
                       else f'raw {raws[0]}–{raws[-1]}')
        st.prompt = args.prompt
        st.saved = ''
        st.status = ('type the instrument name, then DETECT'
                     + ('  ·  paged clip: segment + SAVE this window, then win ⟹' if nwin > 1 else ''))
        st.view = 'annotate'
        render()

    def next_window():
        if C['win_start'] + WIN < C['n_total']:
            C['win_start'] += WIN
            load_window()

    def prev_window():
        if C['win_start'] > 0:
            C['win_start'] = max(0, C['win_start'] - WIN)
            load_window()

    def select_clip(name):
        load_clip(name)

    def back_to_catalogue():
        st.clips = clip_cards(static, root) # refresh the segmented badges
        st.view = 'catalogue'
        st.flush()

    def _as_int(v):
        s = str(v).strip()
        try:
            return int(s) if s not in ('', 'None', 'null') else None
        except ValueError:
            return None

    def save_meta(name, organ, grasp, manip):
        # write the hand-annotations (organ, grasp/manip tool counts) from a catalogue card into
        # meta.json — CREATED if absent (clips from extractors that never wrote one, e.g. the
        # Open-H extractor pre-2026-08-20; the old silent early-return here ate annotations).
        mp = os.path.join(root, name, 'meta.json')
        m = {}
        if os.path.exists(mp):
            try:
                m = json.load(open(mp))
            except Exception:
                m = {}
        m['organ'] = (organ or '').strip()
        m['n_grasp_tools'] = _as_int(grasp)
        m['n_manip_tools'] = _as_int(manip)
        json.dump(m, open(mp, 'w'), indent=2)
        st.meta_status = (f'saved {name}: organ={m["organ"] or "(blank)"} · '
                          f'grasping {m["n_grasp_tools"]} · manipulating {m["n_manip_tools"]}')
        st.flush()
        print('[meta]', st.meta_status)

    def toggle_star(name):
        """Star/unstar a clip — persisted in the clip's meta.json (`starred`), so the episode
        viewer (and anything else that knows the clip) sees the same priority marks."""
        mp = os.path.join(root, name, 'meta.json')
        m = {}
        if os.path.exists(mp):
            try:
                m = json.load(open(mp))
            except Exception:
                m = {}
        m['starred'] = not bool(m.get('starred', False))
        json.dump(m, open(mp, 'w'), indent=2)
        st.clips = clip_cards(static, root)
        st.meta_status = f'{"★ starred" if m["starred"] else "☆ unstarred"} {name}'
        st.flush()
        print('[meta]', st.meta_status)

    def set_meta_field(name, field, value):
        """Auto-save one hand-annotation field the moment it is edited.

        The ✓-only flow lost data two ways: save_meta used to no-op when meta.json was missing,
        and any catalogue refresh (a star toggle, ⟵ catalogue) re-rendered the cards from
        server state, wiping typed-but-unsaved values. Persisting per keystroke removes the
        window in which an edit exists only in the browser."""
        mp = os.path.join(root, name, 'meta.json')
        m = {}
        if os.path.exists(mp):
            try:
                m = json.load(open(mp))
            except Exception:
                m = {}
        m[field] = (value or '').strip() if field == 'organ' else _as_int(value)
        json.dump(m, open(mp, 'w'), indent=2)
        st.meta_status = f'saved {name}.{field} = {m[field]!r}'
        st.flush()

    # ---- annotate view (multi-instance) ----
    def render():
        if not C['frames_bgr']:
            return
        i = S['idx']
        view = cv2.convertScaleAbs(C['frames_bgr'][i], alpha=S['bright'], beta=12)
        if st.show_existing and i in S['existing'] and not S['masks'].get(i):
            # already-saved labels as a read-only reference (thin outlines), when nothing live here
            lab = S['existing'][i]
            for v in [x for x in np.unique(lab) if x >= TOOL]:
                col = (200, 200, 200) if v >= OCCLUDER else (0, 200, 255)
                cnts, _ = cv2.findContours((lab == v).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(view, cnts, -1, col, 1)
        per = S['masks'].get(i, {})
        for o in S['obj_ids']: # overlay each instance in its own colour
            m = per.get(o)
            if m is not None and m.any():
                view[m] = (0.45 * view[m] + 0.55 * np.array(bgr_of(o))).astype(np.uint8)
        for x, y, l in S['clicks'].get((S['active'], i), []): # corrective clicks for the active one
            col = bgr_of(S['active']) if S['active'] is not None else TOOL_BGR
            cv2.circle(view, (x, y), 5, col if l else (0, 0, 0), -1)
            cv2.circle(view, (x, y), 5, (255, 255, 255), 1)
        ok, buf = cv2.imencode('.jpg', view)
        st.frame_src = 'data:image/jpeg;base64,' + base64.b64encode(buf).decode()
        st.info = f"frame {C['raws'][i]}   ({i + 1}/{C['N']})"
        st.mode = 'NEGATIVE (exclude)' if S['neg'] else 'POSITIVE (include)'
        if S['active'] in S['obj_ids']:
            occ, idx = inst_index(S['active'])
            st.active_label = f'{"occ" if occ else "tool"} {idx + 1}'
        else:
            st.active_label = '—'
        st.n_masked = sum(1 for per in S['masks'].values()
                          if any(v is not None and v.any() for v in per.values()))
        st.flush()

    def detect():
        # concept detection seeds ALL matching instances at once; keep every one.
        predictor.handle_request(request=dict(type='reset_session', session_id=C['sid']))
        S['clicks'].clear()
        S['masks'].clear()
        S['obj_ids'] = []
        S['kind'] = {}
        S['label_of'] = {}
        S['active'] = None
        i = S['idx']
        out = req(type='add_prompt', frame_index=i, text=st.prompt)
        oids = [int(o) for o in out.get('out_obj_ids', [])]
        if not oids:
            st.status = f'"{st.prompt}" detected nothing on frame {C["raws"][i]} — try another word or frame'
            refresh_instances()
            render()
            return
        allm = masks_all(out, keep=set(oids))
        def cx(o): # order instances left->right for stable labels
            m = allm.get(o)
            cols = np.where(m.any(0))[0] if (m is not None and m.any()) else np.array([1e9])
            return float(cols.mean())
        oids.sort(key=cx)
        S['obj_ids'] = oids
        relabel()
        S['masks'][i] = {o: allm[o] for o in oids if o in allm}
        S['active'] = oids[0]
        st.status = (f'detected {len(oids)} instance(s). PROPAGATE, or pick a chip + click to refine. '
                     f'Mark a non-tool one (rubber/gauze) as OCCLUDER so it is excluded from the grasp.')
        refresh_instances()
        render()

    def add_click(i):
        if S['active'] is None:
            st.status = 'DETECT the tool(s) first (SAM 3 needs a text detection before clicks)'
            st.flush()
            return
        pts = S['clicks'].get((S['active'], i), [])
        if not pts:
            return
        out = req(type='add_prompt', frame_index=i, obj_id=S['active'],
                  points=torch.tensor([[x / C['W'], y / C['H']] for x, y, _ in pts], dtype=torch.float32),
                  point_labels=torch.tensor([l for *_, l in pts], dtype=torch.int32))
        S['masks'].setdefault(i, {}).update(masks_all(out, keep=set(S['obj_ids'])))

    def propagate():
        if not S['obj_ids']:
            st.status = 'nothing to propagate — DETECT, or ＋tool then CLICK the object to seed it'
            st.flush()
            return
        # an instance only has a SAM 3 prompt once it's been DETECTed or CLICKED — ＋tool /
        # OCCLUDER alone don't seed a mask. Guard so we give guidance instead of SAM 3's crash.
        seeded = any(v is not None and v.any() for per in S['masks'].values() for v in per.values())
        if not seeded:
            st.status = ('no instance is seeded yet — CLICK on the object (rubber part / tool) to seed its '
                         'mask, or DETECT, THEN PROPAGATE. (OCCLUDER only re-labels; it does not draw a mask.)')
            st.flush()
            return
        # frame where an object was actually seeded — pass it as start_frame_index so a POINTS-ONLY
        # object (＋tool/＋occluder + click, no text DETECT) doesn't trip SAM 3's VG "no prompts"
        # guard (it only fires when there's no visual-grounding output AND no start frame given).
        seed_frame = min((fi for fi, per in S['masks'].items()
                          if any(v is not None and v.any() for v in per.values())), default=S['idx'])
        st.status = 'propagating across all frames...'
        st.flush()
        keep = set(S['obj_ids'])
        try:
            for resp in predictor.handle_stream_request(request=dict(
                    type='propagate_in_video', session_id=C['sid'], start_frame_index=seed_frame)):
                S['masks'][resp['frame_index']] = masks_all(resp['outputs'], keep=keep)
        except Exception as e:
            print('[warn] propagate:', e)
            st.status = f'propagate failed ({e}). Seed an instance with a CLICK (or DETECT) before PROPAGATE.'
            st.flush()
            return
        st.status = 'propagated'
        render()

    def set_active(oid):
        oid = int(oid)
        if oid in S['obj_ids']:
            S['active'] = oid
            refresh_instances()
            render()

    def remove_instance(oid):
        oid = int(oid)
        if oid not in S['obj_ids']:
            return
        try:
            predictor.handle_request(request=dict(type='remove_object', session_id=C['sid'], obj_id=oid))
        except Exception as e:
            print('[warn] remove_object:', e)
        S['obj_ids'].remove(oid)
        S['label_of'].pop(oid, None)
        S['kind'].pop(oid, None)
        for per in S['masks'].values():
            per.pop(oid, None)
        for key in [k for k in S['clicks'] if k[0] == oid]:
            del S['clicks'][key]
        relabel() # keep tool 3,4.. / occluder 10,11.. contiguous
        S['active'] = S['obj_ids'][0] if S['obj_ids'] else None
        st.status = f'removed an instance; {len(S["obj_ids"])} left'
        refresh_instances()
        render()

    def remove_active():
        if S['active'] is not None:
            remove_instance(S['active'])

    def mark_reviewed():
        # record that the clip was reviewed and intentionally has no masks (distinct from "not segmented").
        os.makedirs(C['out_dir'], exist_ok=True)
        open(os.path.join(C['out_dir'], REVIEWED), 'w').close()
        st.saved = f'marked reviewed (no masks) -> {C["out_dir"]}'
        st.flush()
        print('[track]', st.saved)

    def lock_instances():
        # Convert every detected instance into a user-driven TRACKER object by seeding a
        # positive click at each mask's deepest interior point. Auto-detections below
        # new_det_thresh (0.7) or lost to NMS get dropped during propagation; user-seeded
        # tracker objects are not, so they all survive. Run this right after DETECT.
        if not S['obj_ids']:
            st.status = 'DETECT first — nothing to lock'
            st.flush()
            return
        i = S['idx']
        per = S['masks'].get(i, {})
        locked = 0
        for oid in list(S['obj_ids']):
            m = per.get(oid)
            if m is None or not m.any():
                continue
            dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3) # deepest interior pt (robust vs centroid)
            py, px = np.unravel_index(int(dt.argmax()), dt.shape)
            S['clicks'].setdefault((oid, i), []).append((int(px), int(py), 1))
            out = req(type='add_prompt', frame_index=i, obj_id=oid,
                      points=torch.tensor([[px / C['W'], py / C['H']]], dtype=torch.float32),
                      point_labels=torch.tensor([1], dtype=torch.int32))
            S['masks'].setdefault(i, {}).update(masks_all(out, keep=set(S['obj_ids'])))
            locked += 1
        st.status = f'locked {locked} instance(s) as tracked objects — PROPAGATE now (all will survive)'
        render()

    def add_instance(kind):
        # Allocate a fresh instance; the next click seeds a NEW tracked object — a tool DETECT
        # missed / one that appears later, or a non-tool OCCLUDER (rubber, gauze). High base id
        # avoids colliding with the detector's own object ids.
        new_id = max(S['obj_ids'] + [1000]) + 1
        S['obj_ids'].append(new_id)
        S['kind'][new_id] = kind
        relabel()
        S['active'] = new_id
        _n = {'tool': 'tool', 'occ': 'OCCLUDER', 'grasp': 'GRASP region (tissue held by the tool)'}[kind]
        _hint = (' — one frame is enough, the points are tracked' if kind == 'grasp' else '')
        st.status = (f'new {_n} (label {S["label_of"][new_id]}) — now CLICK on it to seed its mask, '
                     f'then PROPAGATE{_hint}')
        refresh_instances()
        render()

    def add_new_tool():
        add_instance('tool')

    def add_new_occluder():
        add_instance('occ')

    def add_new_grasp():
        add_instance('grasp')

    def sample_interior(m, k=3):
        """Up to k spread interior points of mask m (for re-seeding it as a tracker object)."""
        dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
        ys, xs = np.where(m)
        if len(xs) == 0:
            return []
        order = np.argsort(-dt[ys, xs]) # deepest-interior first
        picks = [(int(xs[order[0]]), int(ys[order[0]]))]
        minsep2 = (0.12 * max(m.shape)) ** 2
        for oi in order[1:]:
            cx, cy = int(xs[oi]), int(ys[oi])
            if all((cx - px) ** 2 + (cy - py) ** 2 > minsep2 for px, py in picks):
                picks.append((cx, cy))
            if len(picks) >= k:
                break
        return picks

    def reload_for_edit():
        # Re-seed the saved masks on THIS frame as live tracker objects (SAM 3 has no mask-prompt,
        # so we seed from interior points), making them editable. Re-tracking regenerates the masks
        # from here, so scrub to a clean frame first. Preserves each instance's tool/occluder type.
        i = S['idx']
        lab = S['existing'].get(i)
        if lab is None:
            st.status = 'no saved masks on THIS frame — scrub to a frame that has them, then RELOAD'
            st.flush()
            return
        predictor.handle_request(request=dict(type='reset_session', session_id=C['sid']))
        S['clicks'].clear()
        S['masks'].clear()
        S['obj_ids'] = []
        S['kind'] = {}
        S['label_of'] = {}
        S['active'] = None
        present = sorted(int(v) for v in np.unique(lab) if v >= TOOL)
        for j, v in enumerate(present):
            pts = sample_interior(lab == v, k=3)
            if not pts:
                continue
            oid = 2000 + j
            S['obj_ids'].append(oid)
            S['kind'][oid] = 'grasp' if v >= GRASP else ('occ' if v >= OCCLUDER else 'tool')
            for px, py in pts:
                S['clicks'].setdefault((oid, i), []).append((px, py, 1))
            out = req(type='add_prompt', frame_index=i, obj_id=oid,
                      points=torch.tensor([[px / C['W'], py / C['H']] for px, py in pts], dtype=torch.float32),
                      point_labels=torch.tensor([1] * len(pts), dtype=torch.int32))
            S['masks'].setdefault(i, {}).update(masks_all(out, keep={oid}))
        relabel()
        S['active'] = S['obj_ids'][0] if S['obj_ids'] else None
        st.status = (f'reloaded {len(S["obj_ids"])} instance(s) as editable (re-seeded from this frame) — '
                     f'refine, then PROPAGATE + SAVE. NB: re-tracking regenerates the masks from here.')
        refresh_instances()
        render()

    def on_click(ox, oy, cw, ch):
        if S['active'] is None:
            st.status = 'DETECT first, then pick an instance to refine'
            st.flush()
            return
        i = S['idx']
        px = int(np.clip(ox * C['W'] / max(cw, 1), 0, C['W'] - 1))
        py = int(np.clip(oy * C['H'] / max(ch, 1), 0, C['H'] - 1))
        S['clicks'].setdefault((S['active'], i), []).append((px, py, 0 if S['neg'] else 1))
        add_click(i)
        render()

    def toggle_neg():
        S['neg'] = not S['neg']
        render()

    def undo():
        key = (S['active'], S['idx'])
        if S['clicks'].get(key):
            S['clicks'][key].pop()
            add_click(S['idx'])
            render()

    def nav(d):
        S['idx'] = int(np.clip(S['idx'] + int(d), 0, C['N'] - 1))
        st.frame = S['idx']
        render()

    def save():
        """Tool/occluder instances -> sam_labels/ ; GRASP instances -> grasp_labels/.

        They must not share a file: sam_labels is consumed as "label>=3 means occlude this", so a
        grasp region written there would delete the very tissue it marks."""
        gdir = os.path.join(os.path.dirname(C['out_dir']), 'grasp_labels')
        groups = [(('tool', 'occ'), C['out_dir']), (('grasp',), gdir)]
        n = 0
        for i, per in S['masks'].items():
            painted = {o: per[o] for o in S['obj_ids'] if per.get(o) is not None and per[o].any()}
            if not painted:
                continue
            raw = C['raws'][i]
            for kinds, outdir in groups:
                mine = {S['label_of'][o] for o in S['obj_ids'] if kind_of(o) in kinds}
                if not mine:
                    continue # no instance of this type this session
                os.makedirs(outdir, exist_ok=True)
                p = os.path.join(outdir, f'{raw:06d}.png')
                lab = cv2.imread(p, 0) if os.path.exists(p) else None
                if lab is None:
                    lab = np.zeros((C['H'], C['W']), np.uint8)
                elif lab.shape != (C['H'], C['W']):
                    lab = cv2.resize(lab, (C['W'], C['H']), interpolation=cv2.INTER_NEAREST)
                for v in mine: # MERGE: clear only the labels THIS session
                    lab[lab == v] = 0 # manages; untouched existing labels stay
                for o in S['obj_ids']: # later instances win overlaps
                    if o in painted and kind_of(o) in kinds:
                        lab[painted[o]] = S['label_of'][o]
                cv2.imwrite(p, lab)
            n += 1
        labels = sorted(set(S['label_of'].values()))
        ng = sum(1 for o in S['obj_ids'] if kind_of(o) == 'grasp')
        extra = f' · {ng} grasp region(s) -> {gdir}' if ng else ''
        st.saved = f'saved {n} frames · labels {labels} (merged onto existing) -> {C["out_dir"]}{extra}'
        st.flush()
        print('[track]', st.saved)

    @st.change('frame')
    def _on_frame(frame, **k):
        if st.view != 'annotate':
            return
        S['idx'] = int(frame)
        render()

    @st.change('bright')
    def _on_bright(bright, **k):
        S['bright'] = float(bright)
        render()

    CLICK = '[$event.offsetX, $event.offsetY, $event.target.clientWidth, $event.target.clientHeight]'
    st.view = 'catalogue'
    st.clips = clip_cards(static, root)
    st.frame_src = ''
    st.info = ''
    st.mode = 'POSITIVE (include)'
    st.frame = 0
    st.frame_max = 0
    st.bright = 1.4
    st.prompt = args.prompt
    st.clip_name = ''
    st.status = 'pick a clip'
    st.saved = ''
    st.n_masked = 0
    st.instances = []
    st.active_label = '—'
    st.win_info = ''
    st.multi_win = False
    st.has_existing = False
    st.show_existing = True
    st.meta_status = ''

    @st.change('show_existing')
    def _on_show_existing(show_existing, **k):
        render()

    ANNO = "view === 'annotate'"
    CATA = "view === 'catalogue'"
    with SinglePageLayout(server) as layout:
        layout.title.set_text('SAM 3 tool tracker')
        with layout.toolbar:
            vuetify3.VBtn('⟵ catalogue', v_show=ANNO, click=back_to_catalogue,
                          size='small', variant='text', classes='mx-1')
            html.Span('{{ clip_name }}', v_show=ANNO, style='font-weight:700; margin:0 8px')
            vuetify3.VBtn('⟸ win', v_show=f'{ANNO} && multi_win', click=prev_window,
                          size='small', variant='text')
            html.Span('{{ win_info }}', v_show=f'{ANNO} && multi_win', style='margin:0 4px; color:#e80')
            vuetify3.VBtn('win ⟹', v_show=f'{ANNO} && multi_win', click=next_window,
                          size='small', variant='text')
            vuetify3.VTextField(v_model=('prompt', args.prompt), v_show=ANNO, label='tool prompt',
                                density='compact', hide_details=True, style='max-width:200px', classes='mx-1')
            vuetify3.VBtn('DETECT', v_show=ANNO, click=detect, color='deep-purple', size='small',
                          variant='flat', classes='mx-1')
            vuetify3.VBtn('RELOAD saved', v_show=f'{ANNO} && has_existing', click=reload_for_edit,
                          size='small', variant='outlined', classes='mx-1',
                          title='re-seed the saved masks on this frame as editable instances')
            vuetify3.VBtn('LOCK', v_show=ANNO, click=lock_instances, color='orange', size='small',
                          variant='flat', classes='mx-1')
            vuetify3.VBtn('POS / NEG', v_show=ANNO, click=toggle_neg, size='small', variant='outlined', classes='mx-1')
            vuetify3.VBtn('undo', v_show=ANNO, click=undo, size='small', variant='text')
            vuetify3.VBtn('✕ instance', v_show=ANNO, click=remove_active, size='small', variant='text', color='red')
            vuetify3.VBtn('＋ tool', v_show=ANNO, click=add_new_tool, size='small', variant='text', color='green')
            vuetify3.VBtn('＋ occluder', v_show=ANNO, click=add_new_occluder, size='small', variant='text',
                          color='blue-grey', title='new non-tool occluder instance — then CLICK to seed it')
            vuetify3.VBtn('＋ grasp', v_show=ANNO, click=add_new_grasp, size='small', variant='text',
                          color='cyan',
                          title='mark the TISSUE the tool is holding — then CLICK to seed it. Saved to '
                                'grasp_labels/ (separate from the tool masks). ONE frame is enough: the '
                                'points are tracked, so the ids follow the whole clip.')
            vuetify3.VSpacer()
            vuetify3.VBtn('◀', v_show=ANNO, click=(nav, '[-1]'), size='small', variant='text')
            vuetify3.VBtn('▶', v_show=ANNO, click=(nav, '[1]'), size='small', variant='text')
            vuetify3.VBtn('PROPAGATE', v_show=ANNO, click=propagate, color='teal', size='small',
                          variant='flat', classes='mx-2')
            vuetify3.VBtn('SAVE', v_show=ANNO, click=save, color='primary', size='small', variant='flat', classes='mx-1')
            vuetify3.VBtn('reviewed·no masks', v_show=ANNO, click=mark_reviewed, size='small',
                          variant='text', title='record that this clip has nothing to segment')
        with layout.content:
            # ---- CATALOGUE ----
            with vuetify3.VContainer(fluid=True, v_show=CATA):
                html.Div('Click a thumbnail/title to open a clip. Badge = saved masks — '
                         '"N/M · tool 1,2 · occ 1" (green complete / amber partial), '
                         '"reviewed — no masks" (grey), or "not segmented". Edit organ / # grasping / '
                         '# manipulating tools per card and hit ✓ (a tool only HOLDING tissue counts as '
                         'grasping, not manipulating).  <span style="color:#2a2">{{ meta_status }}</span>',
                         style='font-weight:600; margin:4px 0 12px')
                with vuetify3.VRow(dense=True):
                    with vuetify3.VCol(v_for='c in clips', key='c.name', cols=12, sm=6, md=4, lg=3):
                        with vuetify3.VCard(hover=True, height='100%', classes='d-flex flex-column',
                                            style='position:relative'):
                            vuetify3.VBtn('{{ c.starred ? "★" : "☆" }}',
                                          click=(toggle_star, '[c.name]'),
                                          size='small', variant='text', density='compact',
                                          color=("c.starred ? 'amber' : 'grey'",),
                                          style='position:absolute; top:2px; right:2px; z-index:2; '
                                                'font-size:20px; background:#0008; border-radius:50%',
                                          title='star = work on this one first (saved to meta.json, '
                                                'shown in the episode viewer too)')
                            vuetify3.VImg(src=('c.thumb',), height=150, cover=True,
                                          click=(select_clip, '[c.name]'), style='cursor:pointer')
                            vuetify3.VCardTitle('{{ c.name }}', classes='text-body-1 pb-0',
                                                style='word-break:break-all; cursor:pointer',
                                                click=(select_clip, '[c.name]'))
                            vuetify3.VCardSubtitle('{{ c.surgery }} · {{ c.kind }} · {{ c.n_frames }} fr · raw {{ c.raw_range }}')
                            with vuetify3.VCardText(classes='pt-1'):
                                vuetify3.VChip('{{ c.seg_label }}', color=('c.seg_color',),
                                               size='small', variant='flat')
                                # hand-annotations — editable inline, save to meta.json
                                with vuetify3.VRow(dense=True, classes='mt-2'):
                                    with vuetify3.VCol(cols=12):
                                        vuetify3.VTextField(v_model=('c.organ',), label='organ',
                                                            density='compact', variant='underlined', hide_details=True,
                                                            change=(set_meta_field, "[c.name, 'organ', c.organ]"))
                                with vuetify3.VRow(dense=True, align='center'):
                                    with vuetify3.VCol(cols=5):
                                        vuetify3.VTextField(v_model=('c.n_grasp_tools',), label='# grasping', type='number',
                                                            density='compact', variant='underlined', hide_details=True,
                                                            change=(set_meta_field, "[c.name, 'n_grasp_tools', c.n_grasp_tools]"),
                                                            title='# tools GRASPING/contacting tissue (static or moving)')
                                    with vuetify3.VCol(cols=5):
                                        vuetify3.VTextField(v_model=('c.n_manip_tools',), label='# manipulating', type='number',
                                                            density='compact', variant='underlined', hide_details=True,
                                                            change=(set_meta_field, "[c.name, 'n_manip_tools', c.n_manip_tools]"),
                                                            title='# tools actively MANIPULATING/deforming tissue (0 = passive; a tool only holding tissue does NOT count)')
                                    with vuetify3.VCol(cols=2):
                                        vuetify3.VBtn('✓', size='x-small', variant='tonal', color='primary',
                                                      title='save organ + grasping/manipulating counts to meta.json',
                                                      click=(save_meta, '[c.name, c.organ, c.n_grasp_tools, c.n_manip_tools]'))
            # ---- ANNOTATE ----
            with vuetify3.VContainer(fluid=True, v_show=ANNO):
                html.Div('SAM 3  |  Mode: {{ mode }}  |  active: {{ active_label }}  |  {{ info }}  |  masked: {{ n_masked }}'
                         '  <b style="color:#63c">{{ status }}</b>  <span style="color:#2a2">{{ saved }}</span>',
                         style='font-weight:600; margin-bottom:6px')
                # per-instance chips: click to select which instance corrective clicks refine
                with vuetify3.VChipGroup(v_show='instances.length > 0'):
                    with vuetify3.VChip(v_for='t in instances', key='t.id', color=('t.color',),
                                        variant=("t.active ? 'elevated' : 'outlined'",),
                                        click=(set_active, '[t.id]'), size='small', classes='ma-1'):
                        html.Span('{{ t.name }} · label {{ t.label }}')
                vuetify3.VCheckbox(v_model=('show_existing', True), v_show='has_existing',
                                   label='show already-saved masks (outlines)', density='compact',
                                   hide_details=True, style='max-width:340px')
                vuetify3.VSlider(v_model=('frame', 0), min=0, max=('frame_max',), step=1, label='frame',
                                 density='compact', thumb_label=True, hide_details=True, style='max-width:900px')
                vuetify3.VSlider(v_model=('bright', 1.4), min=0.6, max=3.0, step=0.1, label='brightness',
                                 density='compact', hide_details=True, style='max-width:320px')
                html.Img(src=('frame_src',), click=(on_click, CLICK),
                         style='width:min(100%, 1100px); image-rendering:auto; cursor:crosshair; border:1px solid #444')

    # jump straight into a clip if asked; else stay on the catalogue
    if args.clip:
        load_clip(args.clip)
    elif args.frames_dir:
        fd = os.path.expanduser(args.frames_dir)
        nm = os.path.basename(os.path.dirname(fd))
        od = os.path.expanduser(args.out_dir) if args.out_dir else os.path.join(os.path.dirname(fd), 'sam_labels')
        load_clip(nm, fd=fd, out_dir=od)

    print(f'[track] http://localhost:{args.port}   (clips root: {root})')
    print('[track] catalogue -> click a clip -> type tool name -> DETECT -> PROPAGATE '
          '-> correct on drift -> PROPAGATE -> SAVE -> ⟵ catalogue for the next')
    server.start(port=args.port, open_browser=args.open_browser)


if __name__ == '__main__':
    main()
