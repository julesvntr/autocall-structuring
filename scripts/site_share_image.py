"""Share image of the site: the 1200 x 630 PNG shown when the page link is posted (og:image).

It takes five already formatted strings (`ShareValues`: quoted coupon, the two barriers, maturity in years, valuation date)
and draws them with fixed English words. No index level, no employer or bank name, no other number.

  - The strings are plain text: U+E000 and U+E001 (site_guards.py) have no glyph in DejaVu Sans, so a field holding either is refused.
  - Drawn in pixels with matplotlib's Agg canvas and the DejaVu Sans that ships with matplotlib. Mathtext is off, a `$` is drawn as itself.
  - `metadata={"Software": None}` drops the only tag matplotlib writes, so the same values give the same bytes.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, fields

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.text import Text

from site_guards import MARK_CLOSE, MARK_OPEN

WIDTH, HEIGHT, DPI = 1200, 630, 100
FONT = "DejaVu Sans"

# Light-mode tokens of site/static/site.css: --bg, --ink, --muted, --line, --accent.
BG, INK, MUTED, LINE, ACCENT = "#FFFFFF", "#222222", "#666666", "#DEDEDE", "#332288"

MARGIN = 80
# Left edge of the terms under the rule: coupon barrier, protection barrier, maturity.
TERM_X = (MARGIN, 440, 800)


@dataclass(frozen=True)
class ShareValues:
    """Output of render_docs.format_value for each field (`pct:2`, `pct:0`, `pct:0`, `int`, `date:long`)."""

    coupon_quoted: str
    coupon_barrier: str
    protection_barrier: str
    maturity_years: str
    valuation_date: str


def _text(ax, x: float, y: float, s: str, px: float, color: str, bold: bool = False, ha: str = "left") -> Text:
    """`s` with its baseline at pixel row `y` and its `ha` edge ("left" or "right") at `x`, `px` pixels high (the em)."""
    return ax.text(
        x, y, s, fontsize=px * 72 / DPI, fontfamily=FONT, fontweight="bold" if bold else "normal", color=color, ha=ha, va="baseline", parse_math=False
    )


def _value_with_unit(ax, renderer, x: float, y: float, value: str, unit: str, value_px: float, unit_px: float) -> None:
    """`value` in bold ink, then `unit` in muted text on the same baseline, one gap after the value."""
    right = _text(ax, x, y, value, value_px, INK, bold=True).get_window_extent(renderer).x1
    _text(ax, right + 0.3 * unit_px, y, unit, unit_px, MUTED)


def draw_share_image(values: ShareValues) -> bytes:
    """The PNG (1200 x 630) of `values`. Raises ValueError, naming the field, when one holds a mark of site_guards."""
    for f in fields(values):
        if {MARK_OPEN, MARK_CLOSE} & set(getattr(values, f.name)):
            raise ValueError(f"share image field {f.name} holds a mark of the build: the image takes plain formatted text")

    # Drawn under matplotlib's own defaults: a style loaded elsewhere in the process would pad the image and change its bytes.
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        fig = Figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=BG)
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_xlim(0, WIDTH)
        ax.set_ylim(HEIGHT, 0)
        ax.set_axis_off()
        renderer = canvas.get_renderer()

        ax.add_patch(Rectangle((MARGIN, 71), 22, 3, facecolor=ACCENT, linewidth=0))
        _text(ax, MARGIN + 36, 80, "Structured products research · Jules Ventre", 20, MUTED)
        _text(ax, MARGIN, 168, "A Euro Stoxx 50 autocall", 54, INK, bold=True)

        _text(ax, MARGIN, 232, "Conditional coupon, model quote", 22, MUTED)
        _value_with_unit(ax, renderer, MARGIN, 390, values.coupon_quoted, "p.a.", 160, 32)

        ax.hlines(440, MARGIN, WIDTH - MARGIN, colors=LINE, linewidth=2 * 72 / DPI)
        terms = (
            ("Coupon barrier", values.coupon_barrier, "of initial level"),
            ("Protection barrier", values.protection_barrier, "of initial level"),
            ("Maturity", values.maturity_years, "year" if values.maturity_years == "1" else "years"),
        )
        for x, (label, value, unit) in zip(TERM_X, terms, strict=True):
            _text(ax, x, 486, label, 20, MUTED)
            _value_with_unit(ax, renderer, x, 540, value, unit, 46, 20)

        _text(ax, MARGIN, 596, f"Data as of {values.valuation_date}", 20, MUTED)
        _text(ax, WIDTH - MARGIN, 596, "Hypothetical note · model output, not an offer", 20, MUTED, ha="right")

        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=DPI, facecolor=BG, metadata={"Software": None})
    return buffer.getvalue()
