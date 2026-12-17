"""Figure style shared by every script: SciencePlots `science` without LaTeX, one palette, PNG at 300 dpi.

Importing this module selects the Agg backend and applies the style.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scienceplots  # noqa: E402, F401  registers the "science" style sheets
from cycler import cycler  # noqa: E402
from matplotlib.collections import PathCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402

from autocall.results import figure_path  # noqa: E402

# Paul Tol's muted scheme (the "muted" cycle of SciencePlots), reordered so the first two series are indigo and rose.
INDIGO, ROSE, GREEN, SAND, CYAN, WINE, TEAL, OLIVE = "#332288", "#CC6677", "#117733", "#DDCC77", "#88CCEE", "#882255", "#44AA99", "#999933"
PALETTE = (INDIGO, ROSE, GREEN, SAND, CYAN, WINE, TEAL, OLIVE)
INK = "#222222"  # reference curves and annotations
GREY = "#8c8c8c"  # secondary curves, bands, zero lines
# Heat maps take their ramps from the same palette: white to indigo for one sign, indigo to wine through white around zero.
CMAP = "autocall_indigo"
CMAP_DIV = "autocall_indigo_wine"
for _name, _colours in ((CMAP, ("#ffffff", INDIGO)), (CMAP_DIV, (INDIGO, "#ffffff", WINE))):
    matplotlib.colormaps.register(LinearSegmentedColormap.from_list(_name, _colours), force=True)

PATCH = {"facecolor": "white", "edgecolor": "none", "pad": 0.8}  # behind a note that would sit on a grid line or a curve

# Widths of a one-column and of a full-width figure, in inches (the science style is drawn for 3.5 in).
ONE_COL = (3.5, 2.625)
TWO_COL = (7.0, 2.8)


def use_style() -> None:
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {
            "axes.prop_cycle": cycler(color=PALETTE),
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#b5b5b5",
            "grid.linewidth": 0.3,
            "grid.alpha": 0.6,
            "lines.markersize": 3.0,
            "errorbar.capsize": 1.5,
            "axes.titlesize": "medium",
            "savefig.dpi": 300,
        }
    )


def save(fig, name: str) -> Path:
    """Write the figure to results/figures/<name> and close it."""
    path = figure_path(name)
    fig.savefig(path)
    plt.close(fig)
    return path


def label_lines(ax, at: dict | None = None, labels: dict | None = None, *, gap: float = 9.0, pad: float = 3.0, **text_kw) -> list:
    """Write each line's label on the figure, in the line's colour, instead of a legend box.

    A line named in `at` gets its label on the curve at that x, over a white patch. The others get theirs
    at their right end; end labels closer than `gap` points are spread around their mean height, inside the
    axes, and a label that would straddle the right spine starts just outside it. `labels` maps a line's
    label to the text to print; lines whose label starts with "_" are skipped. When the curves end on top
    of each other and no `at` is given, a legend reads better than this.
    """
    at, labels = at or {}, labels or {}
    fig = ax.figure
    fig.canvas.draw()
    texts, ends = [], []
    for line in ax.get_lines():
        name = line.get_label()
        if not name or name.startswith("_"):
            continue
        x, y = line.get_xdata(orig=False), line.get_ydata(orig=False)
        ok = [i for i in range(len(x)) if y[i] == y[i]]  # NaN never equals itself
        if not ok:
            continue
        text = labels.get(name, name)
        if name in at:
            i = min(ok, key=lambda k: abs(x[k] - at[name]))
            texts.append(ax.text(x[i], y[i], text, color=line.get_color(), ha="center", va="center", bbox={**PATCH, "alpha": 0.9}, **text_kw))
        else:
            i = max(ok, key=lambda k: x[k])
            ends.append([list(ax.transData.transform((x[i], y[i]))), line.get_color(), text])
    if ends:
        ends.sort(key=lambda e: e[0][1])
        wanted = sum(e[0][1] for e in ends) / len(ends)
        step = gap * fig.dpi / 72.0
        for prev, cur in zip(ends, ends[1:]):
            cur[0][1] = max(cur[0][1], prev[0][1] + step)
        shift = wanted - sum(e[0][1] for e in ends) / len(ends)
        low, high = ax.bbox.y0, ax.bbox.y1
        shift = min(max(shift, low - ends[0][0][1]), high - ends[-1][0][1])
        renderer, right = fig.canvas.get_renderer(), ax.bbox.x1
        for (px, py), colour, text in ends:
            to_data = ax.transData.inverted().transform
            note = ax.annotate(text, xy=to_data((px, py + shift)), xytext=(pad, 0), textcoords="offset points", color=colour, va="center", ha="left", annotation_clip=False, **text_kw)
            box = note.get_window_extent(renderer)
            if box.x0 < right < box.x1:
                note.xy = to_data((right, py + shift))
            texts.append(note)
    return texts


def ink_on(colour) -> str:
    """INK or white, whichever contrasts more with the background `colour` (WCAG relative luminance)."""

    def luminance(c) -> float:
        v = np.array(to_rgb(c))
        v = np.where(v <= 0.03928, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
        return float(v @ [0.2126, 0.7152, 0.0722])

    back = luminance(colour)
    return "white" if 1.05 / (back + 0.05) > (back + 0.05) / (luminance(INK) + 0.05) else INK


# Text placement: a label goes to the first candidate spot where it covers no drawn point and no other text, so that
# a figure still reads when the data move. A candidate is (x, y, ha, va, transform).
def _offset(ax, dx: float, dy: float, base):
    return base + ScaledTranslation(dx / 72, dy / 72, ax.figure.dpi_scale_trans)


def _drawn_points(ax) -> np.ndarray:
    """Display coordinates of what is drawn on `ax`: line vertices resampled every 2 pixels, and scatter points."""
    pts = [np.empty((0, 2))]
    for line in ax.get_lines():
        xy = line.get_transform().transform(line.get_xydata())
        xy = xy[np.isfinite(xy).all(axis=1)]
        if len(xy) > 1:
            s = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
            u = np.linspace(0, s[-1], max(int(s[-1] / 2), 2))
            xy = np.column_stack([np.interp(u, s, xy[:, 0]), np.interp(u, s, xy[:, 1])])
        pts.append(xy)
    for c in ax.collections:
        if isinstance(c, PathCollection):
            pts.append(c.get_offset_transform().transform(np.asarray(c.get_offsets(), dtype=float)))
    return np.vstack(pts)


def place_text(ax, text: str, candidates: list, **kw):
    """Write `text` at the first candidate whose box, padded by 2 points, stays inside the axes and touches no drawn
    point and no other text; when none is free, at the one that covers the fewest points."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pts = _drawn_points(ax)
    taken = [t.get_window_extent(renderer) for t in ax.texts]
    pad = 2 * fig.dpi / 72
    best, best_hits = None, np.inf
    for x, y, ha, va, transform in candidates:
        t = ax.text(x, y, text, ha=ha, va=va, transform=transform, **kw)
        b = t.get_window_extent(renderer).padded(pad)
        t.remove()
        if not (ax.bbox.x0 <= b.x0 and b.x1 <= ax.bbox.x1 and ax.bbox.y0 <= b.y0 and b.y1 <= ax.bbox.y1) or any(b.overlaps(o) for o in taken):
            continue
        hits = int(((pts[:, 0] >= b.x0) & (pts[:, 0] <= b.x1) & (pts[:, 1] >= b.y0) & (pts[:, 1] <= b.y1)).sum())
        if hits < best_hits:
            best, best_hits = (x, y, ha, va, transform), hits
            if hits == 0:
                break
    x, y, ha, va, transform = best or candidates[0]
    return ax.text(x, y, text, ha=ha, va=va, transform=transform, **kw)


def cloud_candidates(ax, x, y, n: int = 60, gaps: tuple = (3.0, 9.0, 18.0)) -> list:
    """Spots beside the points (x, y), nearest first, from the cloud's median outwards: right, left, above, below."""
    x, y = np.asarray(ax.convert_xunits(x), dtype=float), np.asarray(y, dtype=float)
    xy = ax.transData.transform(np.column_stack([x, y]))
    order = np.argsort(np.hypot(*(xy - np.median(xy, axis=0)).T))
    out = []
    for g in gaps:
        for i in order[np.linspace(0, len(order) - 1, min(n, len(order))).astype(int)]:
            for dx, dy, ha, va in ((g, 0, "left", "center"), (-g, 0, "right", "center"), (0, g, "center", "bottom"), (0, -g, "center", "top")):
                out.append((x[i], y[i], ha, va, _offset(ax, dx, dy, ax.transData)))
    return out


def band_candidates(ax, lo, hi, gap: float = 2.0) -> list:
    """Spots for the label of the vertical band [lo, hi]: inside it at the top or the bottom, then beside it down the axes."""
    lo, hi = float(ax.convert_xunits(lo)), float(ax.convert_xunits(hi))
    t = ax.get_xaxis_transform()
    out = [((lo + hi) / 2, 0.97, "center", "top", t), ((lo + hi) / 2, 0.03, "center", "bottom", t)]
    for f in np.linspace(0.95, 0.05, 10):
        out += [(lo, f, "right", "center", _offset(ax, -gap, 0, t)), (hi, f, "left", "center", _offset(ax, gap, 0, t))]
    return out


def label_widest_band(ax, bands: list, text: str, color) -> None:
    if bands:
        lo, hi = max(bands, key=lambda b: b[1] - b[0])
        place_text(ax, text, band_candidates(ax, lo, hi), fontsize=6.5, color=color, linespacing=1.0)


use_style()
