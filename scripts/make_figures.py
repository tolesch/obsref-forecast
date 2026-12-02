"""Render the paper figures from the fitted models and the analysis outputs.

  python scripts/make_figures.py           # after scripts/reproduce.sh's analysis steps
  python scripts/make_figures.py --only 4 6

Writes outputs/figures/<name>.pdf and .png for Figs. 1-6. Fig. 2 is TikZ
(figures/training_workflow.tikz) and needs pdflatex.
"""

from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt # noqa: E402
import numpy as np # noqa: E402
import torch # noqa: E402
from matplotlib import patheffects # noqa: E402
from matplotlib.collections import LineCollection # noqa: E402
from matplotlib.lines import Line2D # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter # noqa: E402
from mpl_toolkits.mplot3d import proj3d # noqa: E402
from PIL import Image # noqa: E402
from scipy.spatial import Delaunay, cKDTree # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obsref.camera import project # noqa: E402
from obsref.data import CHECKPOINTS, DATA, ROOT, load_clip # noqa: E402
from obsref.forecast import last_observation, referenced # noqa: E402
from obsref.io import read_json # noqa: E402
from obsref.residual import waves # noqa: E402

OUT = ROOT / 'outputs/figures'
OUTPUTS = ROOT / 'outputs'
FRAMES = DATA / 'figures/frames.h5'

PHYSICS, PHYSICS_IMAGE = '#0072B2', '#00D5FF'
PERIODIC = '#7C35A2'
PERSISTENCE = '#6B7280'
LINEAR = '#D89000'
OBSERVED, OBSERVED_IMAGE = '#253444', '#FFFFFF'
TOOL, TOOL_IMAGE = '#C49300', '#F4D35E'
OUTLINE = '#102635'
GRID = '#E5E7EB'
BASE_STYLE = {
    'font.family': 'DejaVu Sans',
    'font.size': 8,
    'axes.titlesize': 8,
    'axes.labelsize': 8,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 8,
    'pdf.fonttype': 42,
    'grid.color': GRID,
}
SMALL_FONT = {'font.size': 7.3, 'axes.labelsize': 7.3}
NO_DATES = {'CreationDate': None, 'ModDate': None}
IMAGE_SIZE = (640, 512)


def outline(width=1.25, color=OUTLINE):
    return [patheffects.Stroke(linewidth=width, foreground=color), patheffects.Normal()]


def save(fig, name, png_dpi, tight=False):
    OUT.mkdir(parents=True, exist_ok=True)
    options = dict(bbox_inches='tight') if tight else {}
    fig.savefig(OUT / f'{name}.pdf', dpi=300, metadata=NO_DATES, **options)
    fig.savefig(OUT / f'{name}.png', dpi=png_dpi, **options)
    plt.close(fig)


def camera_axes(ax, roi=None, frame=False):
    lo, hi = np.array([[0.0, 0.0], [640.0, 512.0]]) if roi is None else roi
    ax.set(xlim=(lo[0], hi[0]), ylim=(hi[1], lo[1]), aspect='equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(frame and roi is not None)
        spine.set_color('#545a60')
        spine.set_linewidth(0.7)


def inside_image(xy):
    return (xy[:, 0] >= 0) & (xy[:, 0] < 640) & (xy[:, 1] >= 0) & (xy[:, 1] < 512)


def grid_ids(points, valid, spacing):
    """One point per image-grid cell."""
    ids = np.flatnonzero(valid)
    xy = project(points[ids])
    keep = inside_image(xy)
    ids, xy = ids[keep], xy[keep]
    targets = np.array(
        [
            (x, y)
            for y in np.arange(spacing / 2, 512, spacing)
            for x in np.arange(spacing / 2, 640, spacing)
        ]
    )
    return np.unique(ids[cKDTree(xy).query(targets)[1]])


def video_frame(tag, frame):
    with h5py.File(FRAMES, 'r') as f:
        payload = f[f'{tag}/frame_{frame:04d}'][:].tobytes()
    return np.asarray(Image.open(io.BytesIO(payload)).convert('RGB'))


def fitted(tag, run='main'):
    with h5py.File(CHECKPOINTS / run / tag / 'result.h5', 'r') as f:
        return {key: f[key][:] for key in f} | dict(f.attrs)


def grasp_roi(origin, observed, grasp_ids, half):
    grasp = np.asarray(grasp_ids)
    grasp = grasp[observed[grasp]]
    center = np.median(project(origin[grasp]), axis=0)
    center = np.clip(center, half, np.array(IMAGE_SIZE) - half)
    return np.array([center - half, center + half]), grasp


# ---------------------------------------------------------------- Fig. 1: overview


class Canvas:
    """Figure drawn in inches from the lower left corner."""

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.fig = plt.figure(figsize=(width, height))

    def point(self, x, y):
        return x / self.width, y / self.height

    def box(self, x, y, w, h, color, fill='white'):
        self.fig.add_artist(
            FancyBboxPatch(
                self.point(x, y),
                w / self.width,
                h / self.height,
                boxstyle=f'round,pad=0,rounding_size={.035 / self.width}',
                transform=self.fig.transFigure,
                facecolor=fill,
                edgecolor=color,
                linewidth=0.85,
                zorder=-1,
            )
        )

    def text(self, x, y, label, size=8, color=OBSERVED, weight='normal', **kwargs):
        return self.fig.text(
            *self.point(x, y),
            label,
            ha='center',
            va='center',
            fontsize=size,
            color=color,
            weight=weight,
            **kwargs,
        )

    def line(self, xs, ys, **style):
        xs = [x / self.width for x in xs]
        ys = [y / self.height for y in ys]
        self.fig.add_artist(plt.Line2D(xs, ys, transform=self.fig.transFigure, **style))

    def arrow(self, route, color, dashed=False):
        style = (0, (3, 2)) if dashed else '-'
        if len(route) > 2:
            points = np.array([self.point(*p) for p in route[:-1]])
            self.fig.add_artist(
                plt.Line2D(
                    *points.T,
                    transform=self.fig.transFigure,
                    color=color,
                    lw=1.1,
                    ls=style,
                    zorder=1,
                )
            )
        self.fig.add_artist(
            FancyArrowPatch(
                self.point(*route[-2]),
                self.point(*route[-1]),
                transform=self.fig.transFigure,
                arrowstyle='-|>',
                mutation_scale=9,
                linewidth=1.1,
                color=color,
                linestyle=style,
                shrinkA=0,
                shrinkB=0,
                zorder=2,
            )
        )

    def axes(self, x, y, w, h):
        return self.fig.add_axes(
            [x / self.width, y / self.height, w / self.width, h / self.height], zorder=0
        )

    def colorbar(self, x, y, w, h, low, high, cmap):
        bar = self.axes(x, y, w, h)
        bar.imshow(
            np.linspace(low, high, 256)[None],
            cmap=cmap,
            vmin=low,
            vmax=high,
            aspect='auto',
            extent=(low, high, 0, 1),
        )
        bar.set_axis_off()


def overview_scene(tag='p3_manip_long'):
    data = load_clip(tag)
    end = int(data['fit_end'])
    origin, last = last_observation(data['real'], data['valid'], end)
    physics = referenced(fitted(tag)['identified_raw'], data['real'], data['valid'], end)
    roi, grasp = grasp_roi(origin, last >= 0, data['grasp_ids'], np.array([160.0, 128.0]))
    times = data['times'] - data['times'][end]
    return dict(
        tag=tag,
        data=data,
        end=end,
        origin=origin,
        physics=physics,
        grasp=grasp,
        ids=grid_ids(origin, last >= 0, 28),
        roi=roi,
        times=times,
        last_frame=len(times) - 1,
    )


def interpolate_on_image(positions, values, tool_mask):
    """Piecewise-linear field on short image triangles that do not touch the instrument."""
    xy = project(positions)
    triangulation = Delaunay(xy)
    triangles = triangulation.simplices
    spacing = float(np.median(cKDTree(positions).query(positions, k=2)[0][:, 1]))

    accepted = np.ones(len(triangles), dtype=bool)
    for a, b in [(0, 1), (1, 2), (2, 0)]:
        image_edge = np.linalg.norm(xy[triangles[:, a]] - xy[triangles[:, b]], axis=1)
        world_edge = np.linalg.norm(positions[triangles[:, a]] - positions[triangles[:, b]], axis=1)
        accepted &= image_edge <= 40.0
        accepted &= world_edge <= 3 * spacing

    yy, xx = np.indices(tool_mask.shape)
    pixels = np.stack([xx.ravel(), yy.ravel()], axis=1)
    owners = triangulation.find_simplex(pixels)
    inside = owners >= 0
    accepted[np.unique(owners[inside & tool_mask.ravel()])] = False
    support = inside & accepted[np.maximum(owners, 0)] & ~tool_mask.ravel()

    transforms = triangulation.transform[owners[support]]
    first_two = np.einsum('nij,nj->ni', transforms[:, :2], pixels[support] - transforms[:, 2])
    barycentric = np.column_stack([first_two, 1.0 - first_two.sum(axis=1)])
    field = np.full(tool_mask.size, np.nan)
    field[support] = np.einsum('ni,ni->n', values[triangles[owners[support]]], barycentric)
    return field.reshape(tool_mask.shape)


def attachment_map(scene):
    data, frame, tag = scene['data'], scene['end'] // 2, scene['tag']
    weights = fitted(tag)['anchor'].astype(float)
    with h5py.File(FRAMES, 'r') as f:
        tool_mask = f[f'{tag}/tool_mask'][:]
        assert f[f'{tag}/tool_mask'].attrs['frame'] == frame

    ids = np.flatnonzero(data['valid'][frame])
    uv = project(data['real'][frame, ids])
    ids = ids[np.all((uv >= 0) & (uv <= [639, 511]), axis=1)]
    pixel = np.rint(project(data['real'][frame, ids])).astype(int)
    ids = ids[~tool_mask[pixel[:, 1], pixel[:, 0]]]

    grasp = np.asarray(data['grasp_ids'])
    grasp = grasp[data['valid'][frame, grasp]]
    field = interpolate_on_image(data['real'][frame, ids], weights[ids], tool_mask)
    return dict(
        frame=frame,
        field=field,
        color_range=[0.0, float(np.ceil(weights.max() * 10) / 10)],
        grasp_position=np.median(data['real'][frame, grasp], axis=0),
    )


def residual_example(scene):
    """The first nonconstant mode and its fitted x waveform over the observed prefix."""
    data, end, tag = scene['data'], scene['end'], scene['tag']
    mode = 2
    phi = fitted(tag, 'joint')['harmonic_basis'].astype(float)
    choice = next(r for r in read_json(OUTPUTS / 'residual/rows.json') if r['tag'] == tag)[
        'choices'
    ]
    selection = choice['conditional_selection']
    with np.load(OUTPUTS / 'residual/coefficients.npz') as coefficients:
        beta = coefficients[f'{tag}__sequential_validated']
    curve = selection['selected']['weight'] * (
        waves(end + 1, choice['frequency']) @ beta[mode, :, 0]
    )
    return dict(
        points=data['rest'],
        weights=phi[:, mode] / np.max(np.abs(phi[:, mode])),
        curve=curve,
        times=data['times'][: end + 1] - data['times'][0],
        split=int(selection['split']),
    )


def draw_stages(canvas):
    canvas.box(0.04, 2.33, 3.71, 0.22, PERSISTENCE, '#F5F6F8')
    canvas.text(0.04 + 3.71 / 2, 2.44, 'OBSERVED WINDOW', weight='bold')
    canvas.box(4.04, 2.33, 3.02, 0.22, '#e7e9eb', '#e7e9eb')
    canvas.text(4.04 + 3.02 / 2, 2.44, 'FUTURE · PARAMETERS FIXED', weight='bold')
    canvas.line([3.9] * 2, [0.065, 2.57], color=OBSERVED, lw=0.75, ls=(0, (3, 3)), zorder=-1)
    canvas.box(0.04, 1.09, 1.64, 1.20, PERSISTENCE, '#F5F6F8')
    canvas.box(2.18, 1.09, 1.56, 1.20, PHYSICS, '#f7fafb')
    canvas.box(5.62, 0.69, 1.44, 1.60, PHYSICS, '#F7FAFD')
    canvas.text(0.86, 2.215, '1  Observe motion', size=8.5, weight='bold')
    canvas.text(2.96, 2.215, '2  Fit tissue response', size=8.5, weight='bold')
    canvas.text(6.34, 2.215, '3  Forecast tissue', size=8.5, weight='bold')


def draw_tracks(canvas, scene):
    data = scene['data']
    ax = canvas.axes(0.095, 1.265, 1.53, 0.88)
    ax.imshow(video_frame(scene['tag'], 0))

    stop = int(np.argmin(abs(data['times'] - data['times'][0] - 2.0)))
    selected = grid_ids(data['real'][0], data['valid'][0], 52)
    uv = project(data['real'][: stop + 1])
    colors = plt.colormaps['turbo'](np.clip(uv[0, selected, 0] / 640, 0, 1))
    for point, color in zip(selected, colors):
        valid = data['valid'][: stop + 1, point]
        segments = np.stack([uv[:-1, point], uv[1:, point]], axis=1)[valid[:-1] & valid[1:]]
        ax.add_collection(LineCollection(segments, colors=[color], linewidths=0.7))
        if valid[-1]:
            ax.scatter(*uv[-1, point], s=4, color=color, edgecolors='white', lw=0.2)

    grasp0 = scene['grasp'][data['valid'][0, scene['grasp']]]
    ax.scatter(
        *project(data['real'][0, grasp0]).T,
        s=12,
        facecolors='none',
        edgecolors=TOOL_IMAGE,
        lw=0.65,
        path_effects=outline(1.6),
    )
    lo, hi = scene['roi']
    ax.add_patch(
        Rectangle(
            lo,
            *(hi - lo),
            fill=False,
            edgecolor='white',
            lw=0.55,
            ls='--',
            path_effects=outline(1.2, OBSERVED),
        )
    )
    camera_axes(ax)
    canvas.text(0.86, 1.174, 'Surgical video + tracked tissue', size=7.2)


def draw_attachment(canvas, scene):
    ax = canvas.axes(2.23, 1.365, 1.46, 0.78)
    fit = attachment_map(scene)
    low, high = fit['color_range']
    ax.imshow(video_frame(scene['tag'], fit['frame']))
    ax.imshow(
        np.ma.masked_invalid(fit['field']),
        cmap='viridis',
        vmin=low,
        vmax=high,
        alpha=0.70,
        interpolation='nearest',
        zorder=2,
    )
    ax.scatter(
        *project(fit['grasp_position']),
        s=24,
        facecolors='none',
        edgecolors=TOOL_IMAGE,
        lw=1.0,
        zorder=3,
        path_effects=outline(1.6),
    )
    camera_axes(ax, scene['roi'])

    canvas.text(2.78, 1.29, 'Fitted attachment', size=6.8, color=PHYSICS)
    canvas.line(
        [3.37], [1.29], ls='', marker='o', markerfacecolor='none', markeredgecolor=TOOL, ms=3.3
    )
    canvas.text(3.59, 1.29, 'Grasp', size=6.4, color=TOOL)
    canvas.colorbar(2.65, 1.145, 0.59, 0.04, low, high, 'viridis')
    canvas.text(2.43, 1.165, 'Weak', size=6.4)
    canvas.text(3.51, 1.165, 'Strong', size=6.4)
    canvas.arrow([(1.68, 1.64), (2.18, 1.64)], PHYSICS)
    canvas.text(1.93, 1.87, '3-D\ntracks +\njaw path', size=6.9)


def draw_forecast_flow(canvas):
    canvas.box(4.06, 1.94, 1.14, 0.35, '#8c959e', '#f6f7f8')
    canvas.text(4.63, 2.115, 'Recorded future\njaw path')
    canvas.box(4.06, 1.48, 1.14, 0.31, PHYSICS, '#EDF5FA')
    canvas.text(4.63, 1.635, 'Simulated\ndisplacement', color=PHYSICS, weight='bold')
    canvas.arrow([(3.74, 1.635), (4.06, 1.635)], PHYSICS)
    canvas.arrow([(4.63, 1.94), (4.63, 1.79)], OBSERVED)
    canvas.arrow([(0.86, 1.09), (0.86, 0.065), (5.40, 0.065), (5.40, 1.555)], OBSERVED)
    canvas.text(
        2.72,
        0.065,
        'Last valid observation',
        size=8.5,
        bbox=dict(facecolor='white', edgecolor='none', pad=2.0),
    )
    canvas.arrow([(5.20, 1.635), (5.32, 1.635)], PHYSICS)
    canvas.fig.add_artist(
        Ellipse(
            canvas.point(5.40, 1.635),
            0.158 / canvas.width,
            0.158 / canvas.height,
            transform=canvas.fig.transFigure,
            facecolor='white',
            edgecolor=OBSERVED,
            linewidth=0.9,
            zorder=3,
        )
    )
    canvas.text(5.40, 1.635, '+', size=11, weight='bold', zorder=4)
    canvas.arrow([(5.48, 1.635), (5.62, 1.635)], PHYSICS)


def draw_residual(canvas, scene):
    canvas.box(1.08, 0.16, 2.66, 0.86, PERIODIC, '#fbf7fd')
    canvas.text(2.41, 0.95, 'Optional periodic residual', size=7.8, color=PERIODIC, weight='bold')
    example = residual_example(scene)

    ax = canvas.axes(1.15, 0.39, 1.07, 0.49)
    xy = project(example['points'])
    ax.scatter(
        *xy.T, c=example['weights'], cmap='RdBu_r', vmin=-1, vmax=1, s=2, lw=0, rasterized=True
    )
    cloud = xy[(xy[:, 0] >= 0) & (xy[:, 0] <= 640) & (xy[:, 1] >= 0) & (xy[:, 1] <= 512)]
    padding = 0.04 * np.ptp(cloud, axis=0)
    camera_axes(
        ax,
        np.array(
            [
                np.maximum(cloud.min(0) - padding, [0, 0]),
                np.minimum(cloud.max(0) + padding, [640, 512]),
            ]
        ),
    )
    ax.set_facecolor('#fbf7fd')
    canvas.text(1.685, 0.335, 'Relative mode weight', size=6.8, color=PERIODIC)
    canvas.colorbar(1.33, 0.25, 0.71, 0.028, -1, 1, 'RdBu_r')
    for x, label in [(1.33, '−1'), (1.685, '0'), (2.04, '+1')]:
        canvas.text(x, 0.201, label, size=5.5)
    canvas.text(2.36, 0.63, '×', size=11, color=PERIODIC)

    ax = canvas.axes(2.52, 0.40, 1.12, 0.47)
    times = example['times']
    ax.axvspan(times[example['split']], times[-1], color=PERIODIC, alpha=0.07)
    ax.plot(times, example['curve'], color=PERIODIC, lw=1.15)
    ax.axhline(0, color='.65', lw=0.4)
    ax.set(xlim=(times[0], times[-1]), xticks=[], yticks=[])
    for side in ['top', 'right', 'left']:
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('.65')
    ax.spines['bottom'].set_linewidth(0.5)
    ax.set_facecolor('#fbf7fd')
    canvas.text(3.08, 0.335, 'Fitted waveform', size=7, color=PERIODIC)
    canvas.text(3.08, 0.205, 'Observed time', size=5.5)
    canvas.arrow([(2.96, 1.09), (2.96, 1.02)], PERIODIC, dashed=True)
    canvas.arrow([(3.74, 0.65), (5.15, 0.65), (5.15, 1.40), (5.345, 1.579)], PERIODIC, dashed=True)
    canvas.text(
        4.44,
        0.65,
        'predict correction',
        size=7.2,
        color=PERIODIC,
        bbox=dict(facecolor='white', edgecolor='none', pad=1.5),
    )


def forecast_ids(scene):
    """A 4 x 4 grid of observed points inside the crop."""
    lo, hi = scene['roi']
    ids = scene['ids']
    xy = project(scene['origin'][ids])
    ids = ids[np.all((xy >= lo) & (xy <= hi), axis=1)]
    fractions = np.linspace(0.2, 0.8, 4)
    targets = np.array([lo + np.array([x, y]) * (hi - lo) for y in fractions for x in fractions])
    return np.unique(ids[cKDTree(project(scene['origin'][ids])).query(targets)[1]])


def draw_forecast(canvas, scene):
    data, end, frame = scene['data'], scene['end'], scene['last_frame']
    ax = canvas.axes(5.675, 1.095, 1.33, 1.02)
    ax.imshow(video_frame(scene['tag'], end))

    ids = forecast_ids(scene)
    start, stop = project(scene['origin'][ids]), project(scene['physics'][frame, ids])
    for a, b in zip(start, stop):
        arrow = ax.annotate(
            '',
            xy=b,
            xytext=a,
            zorder=2,
            arrowprops=dict(
                arrowstyle='-|>',
                color=PHYSICS_IMAGE,
                lw=0.85,
                mutation_scale=4.2,
                shrinkA=0.6,
                shrinkB=0.7,
            ),
        )
        arrow.arrow_patch.set_path_effects(outline(1.65))
    ax.scatter(
        *start.T,
        s=11,
        facecolors='none',
        edgecolors=OBSERVED_IMAGE,
        lw=0.8,
        zorder=3,
        path_effects=outline(1.7),
    )
    ax.scatter(*stop.T, s=8, c=PHYSICS_IMAGE, edgecolors=OUTLINE, lw=0.35, zorder=4)

    jaw_start = np.median(scene['origin'][scene['grasp']], axis=0).astype(float)
    jaw_motion = data['tool'][frame].astype(float) - data['tool'][end].astype(float)
    jaw = project(np.stack([jaw_start, jaw_start + jaw_motion]))
    arrow = ax.annotate(
        '',
        xy=jaw[1],
        xytext=jaw[0],
        zorder=6,
        arrowprops=dict(
            arrowstyle='-|>', lw=1.1, color=TOOL_IMAGE, mutation_scale=6, shrinkA=0, shrinkB=0
        ),
    )
    arrow.arrow_patch.set_path_effects(outline(2.0))
    ax.scatter(
        *jaw[0], s=7, c=TOOL_IMAGE, edgecolors='white', lw=0.4, zorder=7, path_effects=outline(1.6)
    )
    ax.annotate(
        'Jaw motion',
        xy=jaw.mean(0),
        xytext=(0.97, 0.97),
        textcoords='axes fraction',
        ha='right',
        va='top',
        fontsize=6.2,
        color=OBSERVED,
        bbox=dict(facecolor='white', edgecolor='none', alpha=0.9, pad=1),
        arrowprops=dict(arrowstyle='-', color='#737b83', lw=0.5, linestyle=':', shrinkB=2),
        zorder=8,
    )
    camera_axes(ax, scene['roi'])

    canvas.text(6.34, 1.013, f'+{scene["times"][frame]:.2f} s after cutoff', size=7.4)
    canvas.text(6.34, 0.90, 'Physics-only example', size=7.0, color=PHYSICS)
    canvas.line(
        [5.85],
        [0.786],
        ls='',
        marker='o',
        markerfacecolor='none',
        markeredgecolor=OBSERVED_IMAGE,
        markeredgewidth=0.8,
        ms=3,
        path_effects=outline(1.7),
    )
    canvas.text(6.08, 0.786, 'Start', size=7.0)
    canvas.line(
        [6.36],
        [0.786],
        ls='',
        marker='o',
        markerfacecolor=PHYSICS_IMAGE,
        markeredgecolor=OUTLINE,
        markeredgewidth=0.35,
        ms=3,
    )
    canvas.text(6.70, 0.786, 'forecast', size=7.0)


def overview():
    scene = overview_scene()
    canvas = Canvas(7.1, 2.58)
    draw_stages(canvas)
    draw_tracks(canvas, scene)
    draw_attachment(canvas, scene)
    draw_forecast_flow(canvas)
    draw_residual(canvas, scene)
    draw_forecast(canvas, scene)
    save(canvas.fig, 'cover_teaser', png_dpi=240)


# ---------------------------------------------------------------- Fig. 2: workflow

STANDALONE = r"""\documentclass[border=0pt]{standalone}
\usepackage{amsmath,amssymb,graphicx,tikz}
\usetikzlibrary{arrows.meta,positioning,fit}
\renewcommand{\sfdefault}{phv}
\pdfinfoomitdate=1\pdftrailerid{}\pdfsuppressptexinfo=15
\begin{document}
\input{figures/training_workflow.tikz}
\end{document}
"""


def workflow():
    if shutil.which('pdflatex') is None:
        print('  pdflatex not found; skipping Fig. 2 (source: figures/training_workflow.tikz)')
        return
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        shutil.copytree(ROOT / 'figures', folder / 'figures')
        (folder / 'workflow.tex').write_text(STANDALONE)
        subprocess.run(
            ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'workflow.tex'],
            cwd=folder,
            check=True,
            capture_output=True,
        )
        OUT.mkdir(parents=True, exist_ok=True)
        shutil.copy(folder / 'workflow.pdf', OUT / 'training_workflow.pdf')
        if shutil.which('pdftoppm'):
            subprocess.run(
                ['pdftoppm', '-r', '200', '-singlefile', '-png', 'workflow.pdf', 'workflow'],
                cwd=folder,
                check=True,
            )
            shutil.copy(folder / 'workflow.png', OUT / 'training_workflow.png')


# ---------------------------------------------------------------- Fig. 3: model structure


def view3d(ax, xyz):
    """Top-down view, zoomed as far as possible without clipping any point."""
    lo, hi = xyz.min(0), xyz.max(0)
    mid, span = (lo + hi) / 2, max(hi - lo) * 1.12
    for setter, k in [(ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)]:
        setter(mid[k] - span / 2, mid[k] + span / 2)
    ax.view_init(elev=65, azim=-90)
    ax.set_axis_off()
    for zoom in [2.2, 2.0, 1.8, 1.6, 1.4, 1.2, 1.0]:
        ax.set_box_aspect((1, 1, 1), zoom=zoom)
        ax.figure.canvas.draw()
        u, v, _ = proj3d.proj_transform(*xyz.T, ax.get_proj())
        uv = ax.transAxes.inverted().transform(ax.transData.transform(np.column_stack([u, v])))
        if np.all((uv >= 0.06) & (uv <= 0.94)):
            return
    raise ValueError('structure view would clip geometry')


def point_rigidity(state, fit, n):
    """Membership-weighted rigidity per point, as in the solver."""
    members, regions = state['mem'].numpy(), state['reg'].numpy()
    distance = state['dist'].numpy().astype(float)
    radius, rigidity = fit['radius'].astype(float), fit['rigidity'].astype(float)
    weights = np.exp(-np.square(distance) / (2 * np.square(radius[regions])))
    totals = np.bincount(members, weights=weights, minlength=n)
    weighted = np.bincount(members, weights=weights * rigidity[regions], minlength=n)
    return weighted * np.divide(1.0, totals, out=np.zeros_like(totals), where=totals > 1e-8)


def draw_regions(ax, xyz, nodes, memberships, center):
    ax.scatter(*xyz.T, s=3, c='#bac8ce', alpha=0.3, depthshade=False, rasterized=True, zorder=0)
    view3d(ax, xyz)
    ax.scatter(
        *xyz[nodes].T,
        s=11,
        c=OBSERVED,
        edgecolors='white',
        linewidths=0.3,
        depthshade=False,
        zorder=3,
    )
    for region, color in zip(memberships[center, :3], [PHYSICS, LINEAR, PERIODIC]):
        ids = np.flatnonzero((memberships == region).any(1))
        ax.scatter(*xyz[ids].T, s=9, c=color, alpha=0.6, depthshade=False, zorder=2)
        ax.scatter(
            *xyz[nodes[region]],
            s=48,
            c=color,
            edgecolors='black',
            lw=0.6,
            depthshade=False,
            zorder=4,
        )
    for node in nodes[memberships[center]]:
        ax.plot(*xyz[[center, node]].T, c=OBSERVED, lw=0.7, alpha=0.7, zorder=3)
    ax.scatter(*xyz[center], marker='*', s=65, c='black', depthshade=False, zorder=5)


def draw_patch(ax, xyz, neighbours, center):
    ax.scatter(
        *xyz[neighbours[center]].T, s=42, c=OBSERVED, edgecolors='white', lw=0.5, depthshade=False
    )
    ax.scatter(*xyz[center], s=75, c='black', marker='*', depthshade=False)
    for node in neighbours[center]:
        ax.plot(*xyz[[center, node]].T, c=OBSERVED, lw=1)
    view3d(ax, xyz[np.r_[center, neighbours[center]]])


def draw_field(fig, ax, xyz, values, low, high, ticks, height):
    cloud = ax.scatter(
        *xyz.T,
        s=8,
        c=values,
        cmap='viridis',
        vmin=low,
        vmax=high,
        lw=0,
        depthshade=False,
        rasterized=True,
    )
    view3d(ax, xyz)
    box = ax.get_position()
    cax = fig.add_axes(
        [box.x0 + 0.10 * box.width, 0.36 / height, 0.80 * box.width, 0.12775 / height]
    )
    colorbar = fig.colorbar(
        cloud, cax=cax, orientation='horizontal', ticks=np.linspace(low, high, ticks)
    )
    colorbar.ax.tick_params(labelsize=10, length=2, pad=2)
    colorbar.outline.set_linewidth(0.4)


def label_below(fig, ax, y, text, **style):
    box = ax.get_position()
    fig.text(box.x0 + box.width / 2, y, text, ha='center', **style)


def model_structure(tag='p3_manip_long'):
    data, fit = load_clip(tag), fitted(tag)
    state = torch.load(
        CHECKPOINTS / 'main' / tag / 'model.pt', map_location='cpu', weights_only=True
    )
    rest, nodes = data['rest'], fit['node_ids']
    rigidity = point_rigidity(state, fit, len(rest))
    anchor = fit['anchor'].astype(float)
    anchor_max = float(np.ceil(anchor.max() * 10) / 10)

    xyz = (rest - rest.mean(0)) * float(data['world_to_report']) * np.array([1, -1, -1])
    neighbours = cKDTree(rest).query(rest, k=13)[1][:, 1:]
    memberships = cKDTree(rest[nodes]).query(rest, k=8)[1]
    center = int(np.argmin(np.linalg.norm(rest - np.median(rest, axis=0), axis=1)))

    height, viewport = 2.75, 3.65 * (0.83 - 0.22)
    fig = plt.figure(figsize=(11.5, height))
    axes = [fig.add_subplot(1, 4, i + 1, projection='3d', computed_zorder=False) for i in range(4)]
    fig.subplots_adjust(
        left=0.005, right=0.995, bottom=0.38 / height, top=(0.38 + viewport) / height, wspace=0.06
    )
    draw_regions(axes[0], xyz, nodes, memberships, center)
    draw_patch(axes[1], xyz, neighbours, center)
    draw_field(fig, axes[2], xyz, anchor, 0.0, anchor_max, 4, height)
    draw_field(fig, axes[3], xyz, rigidity, 0.0, 0.5, 3, height)
    for ax in [axes[0], axes[2], axes[3]]:
        ax.scatter(
            *xyz[data['grasp_ids']].T,
            s=19,
            facecolors='none',
            edgecolors=TOOL,
            lw=0.8,
            depthshade=False,
            zorder=6,
        )

    titles = [
        '(a) Regions and nodes',
        '(b) Local elastic patch',
        '(c) Fitted attachment',
        '(d) Fitted rigidity',
    ]
    for ax, title in zip(axes, titles):
        label_below(fig, ax, 2.48 / height, title, va='bottom', fontsize=12)
    label_below(fig, axes[0], 0.335 / height, '96 nodes / 8 memberships per point', fontsize=9.5)
    label_below(fig, axes[1], 0.335 / height, 'Center + 12 neighbors (zoomed)', fontsize=9.5)
    grip = float(0.05 + 0.95 * state['raw_grip'].sigmoid())
    fig.text(
        0.5,
        0.02 / height,
        f'Gold outline: annotated grasp   |   Fitted grip adherence: {grip:.3f}',
        ha='center',
        fontsize=10,
    )
    save(fig, 'simulation_structure_sm_p3', png_dpi=190, tight=True)


# ---------------------------------------------------------------- Fig. 4: 3-D and 2-D ratios


def comparison():
    spatial = read_json(OUTPUTS / 'evaluation/main/summary.json')
    image = read_json(OUTPUTS / 'image_space/summary.json')
    comparisons = [
        ('persistence', 'Persistence'),
        ('tool_ridge', 'Tool ridge'),
        ('default_incremental', 'Unfitted, referenced'),
        ('identified_raw', 'Fitted, raw'),
    ]
    metrics = [(spatial, -0.16, 'o', '-', PHYSICS), (image, 0.16, 's', '--', 'white')]

    with plt.rc_context(SMALL_FONT):
        fig, ax = plt.subplots(figsize=(3.45, 1.90))
        fig.subplots_adjust(left=0.385, right=0.985, top=0.78, bottom=0.245)
        for i, (key, _) in enumerate(comparisons):
            for summary, offset, marker, style, face in metrics:
                result = summary['identified_incremental/' + key]
                y = i + offset
                ax.plot(result['ci95'], [y, y], color=PHYSICS, lw=1.25, ls=style)
                ax.scatter(
                    result['median_ratio'],
                    y,
                    facecolor=face,
                    edgecolor=PHYSICS,
                    marker=marker,
                    s=17,
                    zorder=3,
                    linewidth=0.85 if face == 'white' else None,
                )
                ax.text(
                    1.17,
                    y,
                    f'{result["median_ratio"]:.3f}',
                    color=PHYSICS,
                    ha='right',
                    va='center',
                    fontsize=6.4,
                )

        ax.axvline(1, color='.45', lw=0.7, ls='--')
        ax.set(
            yticks=range(4),
            yticklabels=[name for _, name in comparisons],
            xlim=(0.23, 1.19),
            ylim=(3.48, -0.48),
            xticks=[0.4, 0.6, 0.8, 1.0],
        )
        ax.tick_params(axis='both', length=2, pad=2, labelsize=7.1)
        for spine in ['top', 'right', 'left']:
            ax.spines[spine].set_visible(False)
        ax.spines['bottom'].set_color('.5')
        ax.set_xlabel('Error ratio (below 1 favors ours)', labelpad=3)
        fig.text(
            0.02,
            0.975,
            'Our referenced physics / baseline error',
            va='top',
            weight='bold',
            fontsize=8.2,
            color=OBSERVED,
        )
        handles = [
            Line2D([], [], marker='o', color=PHYSICS, lw=1.2, ms=3.5, label='3-D'),
            Line2D(
                [],
                [],
                marker='s',
                color=PHYSICS,
                mfc='white',
                ls='--',
                lw=1.2,
                ms=3.5,
                label='Projected 2-D',
            ),
        ]
        fig.legend(
            handles=handles,
            loc='upper left',
            bbox_to_anchor=(0.02, 0.925),
            frameon=False,
            ncol=2,
            fontsize=7,
            handlelength=1.6,
            columnspacing=1.6,
            borderaxespad=0,
        )

        OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / 'comparison_summary_image_space.pdf', metadata=NO_DATES)
        fig.savefig(OUT / 'comparison_summary_image_space.png', dpi=200)
        plt.close(fig)


# ---------------------------------------------------------------- Fig. 5: forecasts on video


def final_frame_scores(prediction, real, mask, factor):
    error_3d = np.linalg.norm(prediction[mask] - real[mask], axis=1).mean() * factor
    error_2d = np.linalg.norm(project(prediction[mask]) - project(real[mask]), axis=1).mean()
    return float(error_3d), float(error_2d)


def qualitative_case(tag):
    data = load_clip(tag)
    real, valid, end = data['real'].astype(float), data['valid'], int(data['fit_end'])
    t = len(real) - 1
    raw = fitted(tag)['identified_raw']
    origin, last = last_observation(real, valid, end)
    physics = referenced(raw.astype(float), real, valid, end)[t]
    mask = valid[t] & (last >= 0)
    factor = float(data['world_to_report'])
    scores = {
        'persistence': final_frame_scores(origin, real[t], mask, factor),
        'physics': final_frame_scores(physics, real[t], mask, factor),
    }

    # overlays use the stored float32 positions
    origin32, _ = last_observation(data['real'], valid, end)
    physics32 = referenced(raw, data['real'], valid, end)[t]
    shown = grid_ids(origin, last >= 0, 16)
    shown = shown[mask[shown]]
    roi, _ = grasp_roi(origin, last >= 0, data['grasp_ids'], 80)
    overlays = {
        name: project(points[shown].astype(float))
        for name, points in [
            ('observed', data['real'][t]),
            ('persistence', origin32),
            ('physics', physics32),
        ]
    }
    return dict(
        scores=scores,
        unit=str(data['unit']),
        lead=float(data['times'][t] - data['times'][end]),
        roi=roi,
        videos=dict(before=video_frame(tag, end), after=video_frame(tag, t)),
        uv=overlays,
    )


def error_overlay(ax, observed, predicted, persistence):
    color = PERSISTENCE if persistence else PHYSICS_IMAGE
    lines = LineCollection(
        np.stack([observed, predicted], axis=1), colors=color, linewidths=0.40, alpha=0.85, zorder=2
    )
    lines.set_path_effects(outline(0.85, '#FFFFFF' if persistence else OUTLINE))
    ax.add_collection(lines)
    ax.scatter(
        *observed.T,
        s=11,
        facecolors='none',
        edgecolors=OBSERVED_IMAGE,
        linewidths=0.7,
        zorder=4,
        path_effects=outline(1.4),
    )
    ax.scatter(
        *predicted.T,
        s=6,
        marker='s' if persistence else 'o',
        facecolors=color,
        edgecolors='white' if persistence else OUTLINE,
        linewidths=0.35,
        zorder=5,
    )


def draw_headers(fig, grid):
    titles = [
        'Last observed video frame',
        'Recorded later frame',
        'Persistence vs. observed',
        'Our physics vs. observed',
    ]
    for col, title in enumerate(titles):
        box = grid[0, col].get_position(fig)
        fig.text(
            (box.x0 + box.x1) / 2, 0.893, title, ha='center', va='top', fontsize=10.3, weight='bold'
        )
    before, after_left, after_right = (grid[0, c].get_position(fig) for c in (0, 1, 3))
    for lo, hi, title in [
        (before.x0, before.x1, 'Before: forecast cutoff'),
        (after_left.x0, after_right.x1, 'After: recorded motion and forecasts'),
    ]:
        fig.text((lo + hi) / 2, 0.975, title, ha='center', va='top', fontsize=10.5, color='#41464d')
        fig.add_artist(
            Line2D([lo, hi], [0.929, 0.929], transform=fig.transFigure, color='#91989e', lw=0.8)
        )
    divider = (before.x1 + after_left.x0) / 2
    fig.add_artist(
        Line2D(
            [divider, divider],
            [0.070, 0.915],
            transform=fig.transFigure,
            color='#aab1b6',
            lw=0.65,
            ls=(0, (3, 4)),
        )
    )


def draw_case(fig, grid, row, case):
    for col, method in enumerate([None, None, 'persistence', 'physics']):
        ax = fig.add_subplot(grid[row, col])
        ax.imshow(case['videos']['before' if col == 0 else 'after'], alpha=1.0)
        if method is None:
            camera_axes(ax)
            lo, hi = case['roi']
            ax.add_patch(Rectangle(lo, *(hi - lo), fill=False, edgecolor='white', linewidth=1.8))
            ax.add_patch(
                Rectangle(
                    lo, *(hi - lo), fill=False, edgecolor='#323b44', linewidth=0.7, linestyle='--'
                )
            )
        else:
            error_overlay(ax, case['uv']['observed'], case['uv'][method], method == 'persistence')
            camera_axes(ax, case['roi'], frame=True)
        ax.set_anchor('N')

        if col == 0:
            detail = 't = 0 s'
        elif col == 1:
            detail = f't = +{case["lead"]:.2f} s'
        else:
            error_3d, error_2d = case['scores'][method]
            detail = f'3-D: {error_3d:.2f} {case["unit"]}\nProjected 2-D: {error_2d:.2f} px'
        box = grid[row, col].get_position(fig)
        fig.text(
            (box.x0 + box.x1) / 2,
            box.y1 + 0.014,
            detail,
            fontsize=9.4,
            va='bottom',
            ha='center',
            linespacing=1.2,
        )

    box = grid[row, 0].get_position(fig)
    fig.text(
        0.012,
        (box.y0 + box.y1) / 2,
        ['(a) SM-P3', '(b) OH-747'][row],
        rotation=90,
        fontsize=10.5,
        weight='bold',
        ha='center',
        va='center',
    )


def qualitative():
    cases = [qualitative_case(tag) for tag in ['p3_manip_long', 'openh_ep000747']]
    with plt.rc_context(SMALL_FONT):
        fig = plt.figure(figsize=(10.8, 4.95))
        grid = fig.add_gridspec(
            2,
            4,
            left=0.035,
            right=0.995,
            bottom=0.070,
            top=0.780,
            width_ratios=[1.25, 1.25, 1, 1],
            wspace=0.09,
            hspace=0.40,
        )
        draw_headers(fig, grid)
        for row, case in enumerate(cases):
            draw_case(fig, grid, row, case)
        handles = [
            Line2D(
                [],
                [],
                marker='o',
                ls='',
                mfc='none',
                mec=OBSERVED_IMAGE,
                ms=5,
                label='Observed tracks',
                path_effects=outline(1.4),
            ),
            Line2D(
                [], [], marker='s', ls='', color=PERSISTENCE, mec='white', ms=4, label='Persistence'
            ),
            Line2D(
                [],
                [],
                marker='o',
                ls='',
                color=PHYSICS_IMAGE,
                mec=OUTLINE,
                mew=0.4,
                ms=4,
                label='Ours: physics only',
            ),
            Line2D([], [], color='#72787d', lw=0.8, label='Line: error at the later time'),
        ]
        fig.legend(
            handles=handles,
            loc='lower center',
            bbox_to_anchor=(0.5, 0.005),
            ncol=4,
            frameon=False,
            fontsize=9,
            columnspacing=1.5,
        )
        save(fig, 'qualitative_forecasts_camera_image_space', png_dpi=190, tight=True)


# ---------------------------------------------------------------- Fig. 6: passive motion


def draw_history_panel(ax, primary, aggregates):
    starts = sorted({r['cutoff_number'] for r in primary})
    for number in starts:
        group = sorted(
            [r for r in primary if r['cutoff_number'] == number], key=lambda r: r['train_seconds']
        )
        ax.plot(
            [r['train_seconds'] for r in group],
            [r['ratio'] for r in group],
            color=PERIODIC,
            alpha=0.3,
            lw=0.8,
            marker='.',
            ms=3,
            label='Individual starts' if number == starts[0] else '_nolegend_',
        )

    medians = [
        ('primary', 'median_ratio', PERIODIC, '-', 'Periodic median'),
        ('prefix', 'median_ratio', PERIODIC, '--', 'Prefix-selected median'),
        ('primary', 'median_linear_ratio', LINEAR, '-', 'Linear median'),
    ]
    for selection, key, color, style, name in medians:
        group = sorted(
            [r for r in aggregates if r['selection'] == selection], key=lambda r: r['train_seconds']
        )
        ax.plot(
            [r['train_seconds'] for r in group],
            [r[key] for r in group],
            ls=style,
            c=color,
            lw=1.5,
            label=name,
        )
    ax.axhline(1, c=PERSISTENCE, ls=':', lw=1, label='Persistence')

    ax.set(
        yscale='log', xlabel='Observed history at each start (s)', ylabel='Error / persistence ↓'
    )
    ax.set_title(f'(a) One SM-P3 recording, {len(starts)} starts', fontsize=9)
    ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
    ax.set_xticks([3, 10, 17, 27, 37])
    ax.legend(fontsize=6, loc='upper right', ncol=2, framealpha=0.9)


def draw_error_panel(ax, final):
    key = f'{final["case"]}__{int(final["train_seconds"])}'
    curves = [
        ('persistence', PERSISTENCE, ':', 'Persistence'),
        ('harmonic', PERIODIC, '-', 'Periodic-only'),
        ('linear', LINEAR, '--', 'Linear'),
    ]
    high = 0
    with np.load(OUTPUTS / 'passive/per_frame.npz') as series:
        for name, color, style, title in curves:
            curve = series[f'{key}__{name}']
            high = max(high, float(curve.max()))
            ax.plot(series[f'{key}__times'], curve, c=color, ls=style, lw=1.2, label=title)
    ax.set(
        xlabel='Time after forecast start (s)',
        ylabel='Mean 3-D error (mm) ↓',
        ylim=(0, high * 1.27),
    )
    ax.set_title(
        f'(b) Start {final["cutoff_number"]} only / {final["train_seconds"]:g} s history\n'
        f'Mean periodic / persistence = {final["ratio"]:.2f}',
        fontsize=9,
    )
    ax.legend(fontsize=6.4, ncol=3, loc='upper left', framealpha=0.9)


def passive():
    rows = read_json(OUTPUTS / 'passive/rows.json')
    aggregates = read_json(OUTPUTS / 'passive/summary.json')['aggregates']
    primary = [r for r in rows if r['selection'] == 'primary']
    final = max(primary, key=lambda r: (r['cutoff_number'], r['train_seconds']))

    fig, axes = plt.subplots(2, 1, figsize=(3.6, 3.7), layout='constrained')
    draw_history_panel(axes[0], primary, aggregates)
    draw_error_panel(axes[1], final)
    for ax in axes:
        ax.grid(axis='y', alpha=0.15)
    save(fig, 'passive_respiration_labeled', png_dpi=190, tight=True)


FIGURES = {1: overview, 2: workflow, 3: model_structure, 4: comparison, 5: qualitative, 6: passive}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--only', type=int, nargs='+', choices=list(FIGURES), default=list(FIGURES))
    args = parser.parse_args()
    plt.rcParams.update(BASE_STYLE)
    for number in args.only:
        print(f'Fig. {number}: {FIGURES[number].__name__}', flush=True)
        FIGURES[number]()
    print('wrote', OUT)


if __name__ == '__main__':
    main()
