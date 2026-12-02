"""Shared inference for the trained instrument segmenter (`outputs/tool_seg/tool_seg.pt`).

One place for the three things every caller needs, so they cannot drift apart:
  * `load()`      — the checkpoint (DeepLabv3-ResNet50, binary, val tool-IoU 0.963)
  * `mask()`      — instrument mask for a BGR frame, at the frame's own resolution
  * `drop_ui_badges()` — remove the Versius/Storz overlay icons

The badges matter more than they look. The segmenter fires on the round UI icons in the image
corners in essentially every frame, which (a) draws misleading green blobs on triage overlays
and (b) added 4-6 phantom components per frame to the instrument counts, in every episode
equally — one of the reasons component counting could not separate single- from multi-tool
clips. They are rejected geometrically rather than by fixed coordinates so the filter survives
a different overlay layout: near a corner, roughly round, solidly filled, and small. Real
instruments are elongated and reach into the scene.
"""
import os

import cv2
import numpy as np

from paths import TOOL_SEG_CHECKPOINT

CKPT = str(TOOL_SEG_CHECKPOINT)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
_NET = {}


def load(dev='cuda'):
    import torch
    from torchvision.models.segmentation import deeplabv3_resnet50
    if dev not in _NET:
        ck = torch.load(CKPT, map_location='cpu')
        n = deeplabv3_resnet50(weights=None, num_classes=2)
        n.load_state_dict(ck['model'])
        _NET[dev] = (n.to(dev).eval(), ck)
    return _NET[dev]


def is_badge(st, k, shape):
    """True if connected component k looks like a corner UI icon rather than an instrument.

    Geometry only — kept because it is cheap and needs no source frame, but it catches the
    isolated round icons ONLY. Adjacent badges merge with the white cable graphic into one
    395x360 blob at 0.41 fill, which no shape test can call a badge; `ui_colour_frac` handles
    those. Prefer `drop_ui_badges(m, bgr)`.
    """
    H, W = shape
    x, y = st[k, cv2.CC_STAT_LEFT], st[k, cv2.CC_STAT_TOP]
    bw, bh = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
    area = st[k, cv2.CC_STAT_AREA]
    cx, cy = x + bw / 2, y + bh / 2
    corner = (min(cx, W - cx) < 0.16 * W) and (min(cy, H - cy) < 0.16 * H)
    roundish = (0.6 < bw / max(bh, 1) < 1.7) and (area / max(bw * bh, 1) > 0.55)
    return corner and roundish and (area < 0.02 * H * W)


def ui_colour_frac(bgr, sel):
    """Fraction of the selected pixels painted in a colour the endoscope never produces.

    The CMR status icons are flat synthetic green/blue/yellow — and each one draws a little bent
    INSTRUMENT glyph, which is why the segmenter fires on them so confidently. Real endoscopic
    content is red/brown tissue or grey/dark steel, so saturated green-through-blue hues are a
    clean giveaway that no shape test can match.
    """
    if not sel.any():
        return 0.0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0][sel], hsv[..., 1][sel], hsv[..., 2][sel]
    synth = (s > 110) & (v > 110) & (h > 25) & (h < 135) # yellow-green-cyan-blue
    return float(synth.mean())


def drop_ui_badges(m, bgr=None, min_frac=0.0005):
    """Remove UI overlay from a binary instrument mask. Returns a new mask.

    Works PIXEL-wise before component-wise: a badge sitting against a real instrument merges
    into one component, so dropping whole components could erase the instrument. Erase the
    synthetic-coloured pixels first (dilated a little, to take the icon's ring and antialiased
    edge with them), and only then drop what is left that still looks like an isolated icon.
    """
    out = m.copy()
    if bgr is not None:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        synth = ((s > 110) & (v > 110) & (h > 25) & (h < 135)).astype(np.uint8)
        synth = cv2.dilate(synth, np.ones((9, 9), np.uint8))
        out[synth > 0] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), 8)
    for k in range(1, n):
        # isolated round icons the colour test misses, plus the speckle left behind by it
        if is_badge(st, k, out.shape) or st[k, cv2.CC_STAT_AREA] < min_frac * out.size:
            out[lab == k] = 0
    return out


def mask(bgr, dev='cuda', hw=384, close=7, badges=False):
    """Instrument mask for a BGR frame, resized back to the frame's resolution.

    `badges=False` (the default) removes the UI icons — callers that want the raw network
    output, e.g. to inspect what it fires on, pass True.
    """
    import torch
    net, _ = load(dev)
    x = cv2.resize(bgr, (hw, hw))
    t = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.
    t = torch.from_numpy((t - MEAN) / STD).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad(), torch.amp.autocast('cuda', enabled=(dev == 'cuda')):
        m = (net(t)['out'].argmax(1)[0].cpu().numpy() == 1).astype(np.uint8)
    if close:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    m = cv2.resize(m, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    return m if badges else drop_ui_badges(m, bgr)


def static_overlay(frames, masks=None, persist=0.9, var_thresh=3.0, dilate=5):
    """Mask of burnt-in overlay found from a set of frames of the SAME clip.

    Colour catches the status icons but not the white "KARL STORZ" watermark, and no shape test
    catches either reliably. What all overlay shares is that it is COMPOSITED: drawn identically
    into every frame, so its pixels have ~zero temporal variance. A parked instrument is static
    too but still shows specular and lighting variation, so the variance test separates them —
    persistence alone would wrongly erase an instrument that never moves.

    Needs >= 3 frames; returns an all-false mask otherwise.
    """
    if len(frames) < 3:
        return np.zeros(frames[0].shape[:2], bool) if frames else None
    stack = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.float32)
    frozen = stack.std(0) < var_thresh
    if masks is not None:
        frozen &= (np.stack(masks).mean(0) > persist)
    frozen = cv2.dilate(frozen.astype(np.uint8), np.ones((dilate, dilate), np.uint8)) > 0
    return frozen


def ui_pixels(bgr, dilate=9):
    """Mask of the synthetic-coloured UI chrome (status icons and their rings)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((s > 110) & (v > 110) & (h > 25) & (h < 135)).astype(np.uint8)
    return cv2.dilate(m, np.ones((dilate, dilate), np.uint8)) if dilate else m


def tint(bgr, m, colour=(80, 255, 80), alpha=0.45, dim_ui=True):
    """Tint the masked pixels (returns a copy); keeps texture readable.

    `dim_ui` also darkens and desaturates the CMR status icons. Several are natively bright
    green, so on a green-tinted overlay they read as segmented instruments even once they have
    been removed from the mask — pushing them back visually is the only way to make the overlay
    unambiguous. It touches display pixels only; masks and counts are unaffected.
    """
    out = bgr.copy()
    if dim_ui:
        u = ui_pixels(bgr).astype(bool)
        grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        out[u] = (0.45 * grey[u][:, None]).astype(np.uint8)
    b = m.astype(bool)
    out[b] = ((1 - alpha) * out[b] + alpha * np.array(colour)).astype(np.uint8)
    return out
