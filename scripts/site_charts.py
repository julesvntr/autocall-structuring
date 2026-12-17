"""Charts of the site: static SVG drawn in Python at build time from the allowlisted metrics, no JavaScript and no matplotlib.

Each entry of `CHARTS` takes the metrics (an `AllowlistedMetrics` in the build) and a `Fmt`, and returns one `<svg>` element.

  - Every number a chart prints goes through `fmt(value, formatter, arg, label)`, `label` being the metrics path `<section>:<path>`
    the value was read from. An axis graduation is formatted under the label of its series with the list written `[*]` and
    `#axis` appended (`pricing:flat_bs.coupon_vs_flat_vol[*].coupon.value#axis`).
  - Fixed text (names of outcomes, buckets, components) is escaped with html.escape. Tooltips are a `<title>` per mark.
  - Domains come from `nice_domain` and graduations from `ticks`. Every label is kept inside the viewBox; the svg has a viewBox and
    no width or height, so the page sizes it.
  - Colours are CSS variables of the page (`var(--accent)`, `var(--ref)`...) so the dark mode applies. Text and line styles are the
    classes of the page stylesheet: `chart`, `ax`, `lb`, `lbm`, `vl`, `sem`, `grid`, `base`, `hit`, `lbls`, `chart-scroll`.
    No `style` attribute, no `<style>`.
  - Readable at 360 px: panel charts sit in a `chart-scroll` container that scrolls sideways on a phone; the ladder is narrow
    enough to be read without scrolling.

A chart raises ChartError, naming the chart and the path, on data it cannot draw (empty list, degenerate domain, non-finite value).
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import accumulate, pairwise

from render_docs import Metrics, parse_path, resolve
from site_guards import unmark

Fmt = Callable[[object, str, str | None, str], str]


class ChartError(Exception):
    """The data cannot be drawn: an empty list, a non-finite or non-numeric value, a degenerate domain."""


# Primitives
TICK_MANTISSAS = ("1", "2", "2.5", "5")
TICK_DECIMALS = 12
# Relative tolerance of the tick arithmetic: (hi - lo) / n and lo / step carry float noise of order 1e-16.
TICK_EPS = 1e-9


class Scale:
    """Linear map of `domain` onto `range_`; a range may run downwards, as a y axis does."""

    def __init__(self, domain: tuple[float, float], range_: tuple[float, float]):
        (self.d0, self.d1), (self.r0, self.r1) = domain, range_
        if not (math.isfinite(self.d0) and math.isfinite(self.d1)) or self.d0 == self.d1:
            raise ChartError(f"scale domain {domain} is empty or not finite")

    def __call__(self, x: float) -> float:
        return self.r0 + (x - self.d0) / (self.d1 - self.d0) * (self.r1 - self.r0)


def nice_domain(values: Sequence[float], pad: float = 0.08) -> tuple[float, float]:
    """The range of `values` widened by `pad` times its span (times the value if all are equal, times 1 if all are zero)."""
    if not values:
        raise ChartError("no value to draw")
    if not all(math.isfinite(v) for v in values):
        raise ChartError(f"non-finite value among {list(values)}")
    lo, hi = min(values), max(values)
    span = hi - lo or abs(hi) or 1.0
    return lo - pad * span, hi + pad * span


def _tick_step(lo: float, hi: float, n: int) -> float:
    """The smallest of {1, 2, 2.5, 5} x 10^k that is at least (hi - lo) / n."""
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo or n < 1:
        raise ChartError(f"no graduation on [{lo}, {hi}] in {n} steps")
    raw = (hi - lo) / n
    k = math.floor(math.log10(raw))
    # float("2.5e-1") is the double nearest to the decimal step, which m * 10**k would miss by a rounding
    return min(s for e in (k, k + 1) for m in TICK_MANTISSAS if (s := float(f"{m}e{e}")) >= raw * (1 - TICK_EPS))


def ticks(lo: float, hi: float, n: int = 4) -> list[float]:
    """The multiples of the step of `_tick_step` that lie in [lo, hi], rounded to 12 decimals."""
    step = _tick_step(lo, hi, n)
    first, last = math.ceil(lo / step - TICK_EPS), math.floor(hi / step + TICK_EPS)
    return [round(i * step, TICK_DECIMALS) + 0.0 for i in range(first, last + 1)]  # + 0.0 turns -0.0 into 0.0


# Iterations and tolerance of `_spread`: a few labels part in a few rounds.
SPREAD_ROUNDS, SPREAD_EPS = 200, 1e-3


def _spread(centres: Sequence[float], widths: Sequence[float], length: float, gap: float) -> list[float]:
    """Centres of labels in order along [0, length], moved apart so that neighbours keep `gap`. Labels that already clear each
    other do not move; stops after SPREAD_ROUNDS when they cannot all fit."""
    out = list(centres)
    for _ in range(SPREAD_ROUNDS):
        for i in range(len(out) - 1):
            short = (widths[i] + widths[i + 1]) / 2 + gap - (out[i + 1] - out[i])
            if short > 0:
                out[i], out[i + 1] = out[i] - short / 2, out[i + 1] + short / 2
        out = [min(max(c, w / 2), length - w / 2) for c, w in zip(out, widths, strict=True)]
        if all(out[i + 1] - out[i] >= (widths[i] + widths[i + 1]) / 2 + gap - SPREAD_EPS for i in range(len(out) - 1)):
            break
    return out


def svg(width: int, height: int, title: str, body: str) -> str:
    """The root of a chart: viewBox only, `title` (plain text, escaped here) as first child for the accessible name, then `body`."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" class="chart" viewBox="0 0 {width} {height}" role="img">'
        f"<title>{html.escape(title)}</title>\n{body}\n</svg>"
    )


def scroll_container(chart: str, title: str) -> str:
    """`chart` inside `<div class="chart-scroll">`, which scrolls sideways on a phone; focusable (tabindex 0) and named by `title`."""
    return f'<div class="chart-scroll" tabindex="0" role="group" aria-label="{html.escape(title)}">{chart}</div>'


def _decimals(x: float, scale: float, most: int = 6) -> int:
    """Fewest decimals, up to `most`, that print x * scale exactly: 0.05 at scale 100 -> 0, 0.025 -> 1."""
    y = abs(x * scale)
    return next((d for d in range(most + 1) if abs(round(y, d) - y) < TICK_EPS * max(1.0, y)), most)


def _n(x: float) -> str:
    """A coordinate with at most two decimals and no trailing zero."""
    text = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _attrs(attrs: dict[str, object]) -> str:
    """Attributes as markup: `cls` is `class`, an underscore in a name a hyphen (stroke_width), a None value is left out."""
    out = []
    for name, value in attrs.items():
        if value is None:
            continue
        name = "class" if name == "cls" else name.replace("_", "-")
        text = _n(value) if isinstance(value, float) else html.escape(str(value))
        out.append(f' {name}="{text}"')
    return "".join(out)


def _esc(text: str) -> str:
    return html.escape(text)


# Font size of each text class, to keep a label inside the viewBox; average glyph width in ems.
TEXT_SIZE = {"ax": 11.0, "lb": 12.0, "lbm": 11.5, "vl": 12.5, "sem": 11.0}
GLYPH_EM = 0.6
# Room above and below the baseline of a label, in ems: Inter's ascender and descender (hhea 1984 and 494 of 2048) rounded
# up, the box the browser gives the text.
ASCENT_EM, DESCENT_EM = 1.0, 0.25
TAG = re.compile(r"<[^>]*>")


def _text_width(content: str, size: float) -> float:
    """Estimated width of `content` (escaped and marked markup, `<tspan>` included) at font size `size`."""
    return len(html.unescape(unmark(TAG.sub("", content)))) * GLYPH_EM * size


def _tspan(content: str, cls: str) -> str:
    """`content` (escaped and marked markup) as a run of class `cls` inside a label, after a space."""
    return f' <tspan class="{cls}">{content}</tspan>'


class _Canvas:
    """The marks of one chart in drawing order, inside a viewBox of `width` x `height`."""

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.parts: list[str] = []

    def add(self, tag: str, title: str | None = None, **attrs: object) -> None:
        """A mark; `title` (escaped and marked markup) becomes its tooltip."""
        a = _attrs(attrs)
        self.parts.append(f"<{tag}{a}><title>{title}</title></{tag}>" if title else f"<{tag}{a}/>")

    def text(self, x: float, y: float, content: str, cls: str | None, anchor: str = "start", size: float = 0.0, **attrs: object) -> None:
        """`content` (escaped and marked markup) at (x, y), moved inside the viewBox: its width is estimated from its length.
        A class sets the font size (TEXT_SIZE); without one, `size` is written as the font size, and must be positive."""
        if cls:
            size = TEXT_SIZE[cls]
        elif size > 0:
            attrs["font_size"] = size
        else:
            raise ValueError("a chart label needs a class or a positive size")
        width = _text_width(content, size)
        left = {"start": 0.0, "middle": width / 2, "end": width}[anchor]
        right = self.width - {"start": width, "middle": width / 2, "end": 0.0}[anchor]
        x = min(max(left, min(x, right)), self.width)
        y = min(max(y, ASCENT_EM * size), self.height - DESCENT_EM * size)
        a = _attrs({"x": x, "y": y, "cls": cls, "text_anchor": None if anchor == "start" else anchor, **attrs})
        self.parts.append(f"<text{a}>{content}</text>")

    def render(self, title: str, scroll: bool = False) -> str:
        """The svg; with `scroll`, inside the scroll container of a panel chart (see `scroll_container`)."""
        out = svg(self.width, self.height, title, "\n".join(self.parts))
        return scroll_container(out, title) if scroll else out


class _Reader:
    """The values of one metrics section for one chart: `num` for geometry, `text` through `fmt` under `<section>:<path>`."""

    def __init__(self, chart: str, metrics: Metrics, fmt: Fmt, section: str):
        self.chart, self.fmt, self.section = chart, fmt, section
        self.doc = metrics.section(section)

    def value(self, path: str) -> object:
        return resolve(self.doc, parse_path(path)[0])

    def num(self, path: str) -> float:
        v = self.value(path)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ChartError(f"{self.chart}: {self.section}:{path} is not a finite number")
        return float(v)

    def length(self, path: str) -> int:
        v = self.value(path)
        if not isinstance(v, list) or not v:
            raise ChartError(f"{self.chart}: {self.section}:{path} is not a non-empty list")
        return len(v)

    def text(self, path: str, formatter: str, arg: str | None = None) -> str:
        return self.fmt(self.value(path), formatter, arg, f"{self.section}:{path}")


# Colours: CSS variables of the page (light and dark).
ACCENT, ON_ACCENT = "var(--accent)", "var(--on-accent)"
REF, INK, INK_2, FAINT, SURFACE, LINE = "var(--ref)", "var(--ink)", "var(--ink-2)", "var(--faint)", "var(--surface)", "var(--line)"


def _hatch(pattern_id: str) -> str:
    """Diagonal hatching for a capital loss, as a pattern of one chart; the id must be unique in the page."""
    return (
        f'<defs><pattern id="{pattern_id}" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'<rect width="1.5" height="5" fill="{INK}"/></pattern></defs>'
    )


# Scale of the value printed by each formatter of a graduation, to count the decimals its step needs.
AXIS_SCALE = {"pct": 100.0, "num": 1.0}


def _graduations(dom: tuple[float, float], n: int, fmt: Fmt, series: str, formatter: str = "pct", sign: str = "") -> list[tuple[float, str]]:
    """The graduations of `dom` with their labels, as many decimals as the step needs (`sign` "+" prints the sign), formatted
    under the label of the `series` they divide suffixed `#axis`: a graduation is computed, not the value of a key."""
    decimals = sign + str(_decimals(_tick_step(*dom, n), AXIS_SCALE[formatter]))
    return [(v, fmt(v, formatter, decimals, f"{series}#axis")) for v in ticks(*dom, n)]


def _ring(c: _Canvas, cx: float, cy: float, r: float, colour: str, title: str | None = None) -> None:
    """A dot on a surface-coloured ring, with an optional tooltip."""
    c.add("circle", title, cx=cx, cy=cy, r=r, fill=colour, stroke=SURFACE, stroke_width=2.0)


# Solved coupon against a flat volatility
CURVE = "flat_bs.coupon_vs_flat_vol"
ATM = "flat_bs.variants.5y_atm_forward_vol"
IMPLIED = "flat_bs.implied_flat_vol_of_note"
GAP = "flat_bs.skew_effect.coupon_difference_bp"
FLAT_W, FLAT_H = 520, 256
FLAT_MARGIN = (44, 12, 22, 40)  # left, right, top, bottom
FLAT_TICKS = 5


def flat_vol(metrics: Metrics, fmt: Fmt) -> str:
    """Flat Black-Scholes coupon against flat vol, with the local-vol coupon as a level."""
    p = _Reader("flat-vol", metrics, fmt, "pricing")
    n = p.length(CURVE)
    pts = [(p.num(f"{CURVE}[{i}].flat_sigma"), p.num(f"{CURVE}[{i}].coupon.value")) for i in range(n)]
    lv, atm_vol, atm_cpn, imp_vol = p.num("coupon_solved"), p.num(f"{ATM}.flat_sigma"), p.num(f"{ATM}.coupon_solved.value"), p.num(f"{IMPLIED}.flat_sigma")
    left, right, top, bottom = FLAT_MARGIN
    c = _Canvas(FLAT_W, FLAT_H)
    x_dom = nice_domain([s for s, _ in pts] + [atm_vol, imp_vol])
    y_dom = nice_domain([v for _, v in pts] + [lv, atm_cpn])
    x, y = Scale(x_dom, (left, FLAT_W - right)), Scale(y_dom, (FLAT_H - bottom, top))

    for v, label in _graduations(y_dom, FLAT_TICKS, fmt, f"pricing:{CURVE}[*].coupon.value"):
        c.add("line", x1=float(left), x2=float(FLAT_W - right), y1=y(v), y2=y(v), cls="grid")
        c.text(left - 8, y(v) + 4, label, "ax", "end")
    c.add("line", x1=float(left), x2=float(FLAT_W - right), y1=float(FLAT_H - bottom), y2=float(FLAT_H - bottom), cls="base")
    for v, label in _graduations(x_dom, FLAT_TICKS, fmt, f"pricing:{CURVE}[*].flat_sigma"):
        c.text(x(v), FLAT_H - bottom + 17, label, "ax", "middle")
    c.text(FLAT_W - right, FLAT_H - 4, _esc("flat volatility"), "ax", "end")
    c.text(0, 10, _esc("coupon p.a."), "ax")

    c.add("line", x1=float(left), x2=float(FLAT_W - right), y1=y(lv), y2=y(lv), stroke=ACCENT, stroke_width=1.5)
    c.text(FLAT_W - right, y(lv) + 17, _esc("Local vol ") + p.text("coupon_solved", "pct", "3"), "vl", "end")
    d = "".join(f"{'L' if i else 'M'}{_n(x(s))},{_n(y(v))}" for i, (s, v) in enumerate(pts))
    c.add("path", d=d, fill="none", stroke=REF, stroke_width=2.0, stroke_linejoin="round", stroke_linecap="round")
    k = max(n - 2, 0)
    c.text((x(pts[k][0]) + x(pts[-1][0])) / 2, y(pts[k][1]) - 10, _esc("Flat Black-Scholes"), "lbm", "end")
    bx, y0, y1 = x(atm_vol), y(atm_cpn), y(lv)
    gap_title = _esc("Local vol minus flat Black-Scholes: ") + p.text(f"{GAP}.value", "num", "+0") + _esc(" bp (SE ") + p.text(f"{GAP}.stderr", "num", "1") + _esc(" bp)")
    c.add("line", gap_title, x1=bx, x2=bx, y1=y0, y2=y1, stroke=INK_2, stroke_width=1.0)
    c.add("line", x1=bx - 4, x2=bx + 4, y1=y1, y2=y1, stroke=INK_2, stroke_width=1.0)
    c.text(bx - 9, (y0 + y1) / 2 + 4, p.text(f"{GAP}.value", "num", "+0") + _esc(" bp"), "vl", "end")
    atm_title = _esc("Flat Black-Scholes at the ATM-forward vol: coupon ") + p.text(f"{ATM}.coupon_solved.value", "pct", "2") + _esc(" (SE ") + p.text(f"{ATM}.coupon_solved.stderr", "bp", "1") + _esc(" bp)")
    c.add("circle", atm_title, cx=bx, cy=y0, r=5.0, fill=REF, stroke=SURFACE, stroke_width=2.0)
    c.text(bx + 10, y0 + 18, p.text(f"{ATM}.coupon_solved.value", "pct", "2"), "vl")
    c.text(bx + 10, y0 + 33, _esc("ATM-forward vol ") + p.text(f"{ATM}.flat_sigma", "pct", "2"), "lbm")
    ix = x(imp_vol)
    imp_title = (
        _esc("Implied flat vol of the note: ") + p.text(f"{IMPLIED}.flat_sigma", "pct", "2") + _esc(" (SE ") + p.text(f"{IMPLIED}.stderr", "vp", "2")
        + _esc(" vol points); local vol coupon ") + p.text("coupon_solved", "pct", "3") + _esc(" (SE ") + p.text("coupon_solved_stderr", "bp", "2") + _esc(" bp)")
    )
    c.add("circle", imp_title, cx=ix, cy=y1, r=6.0, fill=ACCENT, stroke=SURFACE, stroke_width=2.0)
    c.text(ix - 10, y1 - 24, p.text(f"{IMPLIED}.flat_sigma", "pct", "2"), "vl", "end")
    c.text(ix - 10, y1 - 10, _esc("implied flat vol of the note"), "lbm", "end")
    for i, (s, v) in enumerate(pts):
        title = (
            _esc("Flat vol ") + p.text(f"{CURVE}[{i}].flat_sigma", "pct", str(_decimals(s, 100.0, 2))) + _esc(": solved coupon ")
            + p.text(f"{CURVE}[{i}].coupon.value", "pct", "2") + _esc(" (SE ") + p.text(f"{CURVE}[{i}].coupon.stderr", "bp", "1") + _esc(" bp)")
        )
        c.add("circle", title, cx=x(s), cy=y(v), r=4.0, fill=REF, stroke=SURFACE, stroke_width=2.0, opacity=0.0, cls="hit")
    return c.render("Solved coupon against a flat volatility", scroll=True)


# Attribution of the coupon difference
ATTRIBUTION = "flat_bs.skew_effect.attribution_of_the_coupon_difference"
BRIDGE_STEPS = (("Put, as borne by the client", "put_as_borne"), ("Redemption timing", "redemption_timing"), ("Coupon annuity", "annuity"))
BRIDGE_W, BRIDGE_ROW = 520, 50
BRIDGE_LABEL_W, BRIDGE_VALUE_W = 250, 64
# Opacity of a component bar that adds to the coupon and of one that takes from it.
BRIDGE_UP, BRIDGE_DOWN = 0.82, 0.42
BP = 1e4  # basis points in one unit of coupon


def bridge(metrics: Metrics, fmt: Fmt) -> str:
    """From the flat Black-Scholes coupon at the ATM-forward vol to the local-vol coupon: the two coupons as dots, the three
    components of their difference (in coupon basis points) as bars chained between them."""
    p = _Reader("bridge", metrics, fmt, "pricing")
    start, end = p.num(f"{ATM}.coupon_solved.value"), p.num("coupon_solved")
    steps = [(name, f"{ATTRIBUTION}.{key}.coupon_bp", f"{ATTRIBUTION}.{key}.stderr_bp") for name, key in BRIDGE_STEPS]
    levels = list(accumulate((p.num(path) / BP for _, path, _ in steps), initial=start))
    rows = [
        ("Flat Black-Scholes", p.text(f"{ATM}.coupon_solved.value", "pct", "2"), p.text(f"{ATM}.coupon_solved.stderr", "bp", "1")),
        *((name, p.text(path, "num", "+0") + _esc(" bp"), p.text(se_path, "num", "1")) for name, path, se_path in steps),
        ("Local volatility", p.text("coupon_solved", "pct", "3"), p.text("coupon_solved_stderr", "bp", "2")),
    ]
    width, height = BRIDGE_W, len(rows) * BRIDGE_ROW + 8
    a0 = min(BRIDGE_LABEL_W, width * 0.45) + 18
    x = Scale(nice_domain([*levels, end]), (a0, width - BRIDGE_VALUE_W - 8))
    c = _Canvas(width, height)
    for v in (start, end):
        c.add("line", x1=x(v), x2=x(v), y1=4.0, y2=height - 4.0, cls="grid")
    for i, (name, value, se_value) in enumerate(rows):
        yc = i * BRIDGE_ROW + 4 + BRIDGE_ROW / 2
        se = _esc("SE ") + se_value + _esc(" bp")
        title = _esc(f"{name}: ") + value + _esc(" (") + se + _esc(")")
        c.text(0, yc + 4, _esc(name), "lb")
        if i == 0:
            _ring(c, x(start), yc, 5.0, REF, title)
        elif i == len(rows) - 1:
            _ring(c, x(end), yc, 6.0, ACCENT, title)
        else:
            x0, x1 = sorted((x(levels[i - 1]), x(levels[i])))
            opacity = BRIDGE_UP if levels[i] >= levels[i - 1] else BRIDGE_DOWN
            c.add("rect", title, x=x0, y=yc - 7, width=max(2.0, x1 - x0), height=14.0, rx=3.0, fill=INK_2, opacity=opacity)
        if i:  # dashed connector from the level the previous row ends at
            c.add("line", x1=x(levels[i - 1]), x2=x(levels[i - 1]), y1=yc - BRIDGE_ROW + 9, y2=yc - 8, stroke=FAINT, stroke_width=1.0, stroke_dasharray="2 2")
        c.text(width, yc + 1, value, "vl", "end")
        c.text(width, yc + 15, se, "sem", "end")
    return c.render("From the flat Black-Scholes coupon to the local-vol coupon", scroll=True)


# Payoff ladder in % of the initial level
LADDER_LEVELS = (("protection", "spec.protection_barrier"), ("coupon", "spec.coupon_barrier"), ("autocall", "spec.autocall_trigger"))
# A narrow viewBox so that the labels stay between about 10 px on a phone and 14 px on a computer; the stylesheet caps the width at 400 px.
LADDER_W, LADDER_H = 330, 46
LADDER_VALUE_Y, LADDER_NAME_Y = 27, 42  # baselines: the boxes of the two lines do not meet
LADDER_GAP = 6.0  # least room between the labels of two barriers
# Room above the autocall trigger, as a share of the ruler from 0 % to the trigger.
LADDER_PAD = 0.2
LADDER_ZONES = (  # below protection, protection to coupon barrier, coupon barrier to trigger, from the trigger
    {"fill": "url(#hatch-ladder)", "opacity": 0.55},
    {"fill": LINE},
    {"fill": ACCENT, "fill_opacity": 0.35},
    {"fill": ACCENT},
)


def ladder(metrics: Metrics, fmt: Fmt) -> str:
    """The index level in % of the initial level as a ruler from 0 %: loss, par, coupon and call zones, the three barriers named.

    0 % is the floor of an index level by definition; the ruler runs past the trigger by LADDER_PAD of its length. Each
    barrier's level and name stand under it, moved apart by `_spread` where two barriers are too close for their labels."""
    p = _Reader("ladder", metrics, fmt, "pricing")
    levels = [p.num(path) for _, path in LADDER_LEVELS]
    values = [0.0, *levels]
    lo, hi = min(values), nice_domain(values, LADDER_PAD)[1]
    x = Scale((lo, hi), (0.0, float(LADDER_W)))
    c = _Canvas(LADDER_W, LADDER_H)
    c.parts.append(_hatch("hatch-ladder"))
    for (a, b), zone in zip(pairwise([lo, *levels, hi]), LADDER_ZONES, strict=True):
        x0, x1 = sorted((x(a), x(b)))
        c.add("rect", x=x0 + 1, y=2.0, width=max(x1 - x0 - 2, 0.0), height=10.0, rx=2.0, **zone)
    labels = [(p.text(path, "pct", "0"), _esc(name)) for name, path in LADDER_LEVELS]
    widths = [max(_text_width(value, TEXT_SIZE["lb"]), _text_width(name, TEXT_SIZE["lbm"])) for value, name in labels]
    centres = _spread([x(level) for level in levels], widths, LADDER_W, LADDER_GAP)
    for (value, name), cx in zip(labels, centres, strict=True):
        c.text(cx, LADDER_VALUE_Y, value, "lb", "middle")
        c.text(cx, LADDER_NAME_Y, name, "lbm", "middle")
    return c.render("Payoff ladder, index level in percent of the initial level")


# How the note ends: the ending bar of the local-vol model
OBS = "decomposition.end_probability_by_observation"
MATURITY = "decomposition.maturity"
ENDING_W, ENDING_H = 960, 96
PIECE_TOP, PIECE_H, PIECE_GAP, PIECE_RADIUS = 27.0, 44.0, 2.0, 6.0
# Shade of a call: the first is the full colour, the second 0.55 of it, then each 0.72 of the previous one (floor 0.2); par at
# maturity is lighter still. At 0.55 the value printed in ink on the second piece keeps a contrast above 4.5 against the accent
# at that shade over the card, light and dark; at 0.72 the fourth call stays apart from par. The key squares of site.css repeat
# these shades.
SECOND_SHADE, CALL_SHADE, CALL_SHADE_FLOOR, PAR_SHADE, LOSS_OPACITY = 0.55, 0.72, 0.2, 0.16, 0.85
# Font size of the value on the full-colour piece (about 14 px on screen at 1440 px).
LEAD_SIZE = 13.0


@dataclass(frozen=True)
class _Segment:
    """One outcome of the ending bar: `kind` is "call", "par" or "loss"; texts are escaped and marked markup."""

    kind: str
    value: float
    text: str
    caption: str
    title: str


def call_shade(j: int) -> float:
    """Opacity of the piece of the call of rank `j`, 0 for the first."""
    return 1.0 if j == 0 else round(max(SECOND_SHADE * CALL_SHADE ** (j - 1), CALL_SHADE_FLOOR), 2)


def _piece(a: float, b: float, r_left: float, r_right: float) -> str:
    """Path of a piece from x = a to x = b, rounded at the left and right ends by the given radii."""
    top, bot = PIECE_TOP, PIECE_TOP + PIECE_H
    rl, rr = (min(r, (b - a) / 2, PIECE_H / 2) for r in (r_left, r_right))
    return (
        f"M{_n(a + rl)},{_n(top)}H{_n(b - rr)}Q{_n(b)},{_n(top)} {_n(b)},{_n(top + rr)}V{_n(bot - rr)}Q{_n(b)},{_n(bot)} {_n(b - rr)},{_n(bot)}"
        f"H{_n(a + rl)}Q{_n(a)},{_n(bot)} {_n(a)},{_n(bot - rl)}V{_n(top + rl)}Q{_n(a)},{_n(top)} {_n(a + rl)},{_n(top)}Z"
    )


def _ending(chart: str, title: str, segments: list[_Segment], series: str, on_series: str) -> str:
    """The bar of `segments`, widths proportional to their magnitudes, under two brackets: called early, held to maturity."""
    total = sum(abs(s.value) for s in segments)
    if total == 0:
        raise ChartError(f"{chart}: every outcome is zero")
    c = _Canvas(ENDING_W, ENDING_H)
    hatch = f"hatch-{chart}"
    c.parts.append(_hatch(hatch))
    avail = ENDING_W - PIECE_GAP * (len(segments) - 1)
    starts = [i * PIECE_GAP + avail * w / total for i, w in enumerate(accumulate((abs(s.value) for s in segments), initial=0.0))]
    spans = [(starts[i], starts[i + 1] - PIECE_GAP) for i in range(len(segments))]
    calls = [i for i, s in enumerate(segments) if s.kind == "call"]
    for i, (s, (a, b)) in enumerate(zip(segments, spans, strict=True)):
        if s.kind == "call":
            paint = {"fill": series, "fill_opacity": call_shade(calls.index(i))}
        elif s.kind == "par":
            paint = {"fill": series, "fill_opacity": PAR_SHADE}
        else:
            paint = {"fill": f"url(#{hatch})", "opacity": LOSS_OPACITY}
        radii = (PIECE_RADIUS if i == 0 else 0.0, PIECE_RADIUS if i == len(segments) - 1 else 0.0)
        c.add("path", s.title, d=_piece(a, b, *radii), **paint)

    c.parts.append('<g class="lbls" aria-hidden="true">')
    heads = [("Called early: par plus coupon", calls), ("Held to maturity", [i for i, s in enumerate(segments) if s.kind != "call"])]
    for head, members in heads:
        if not members:
            continue
        ga, gb = spans[members[0]][0], spans[members[-1]][1]
        c.text(ga, 12, _esc(head), "lbm")
        c.add("line", x1=ga, x2=gb, y1=20.0, y2=20.0, stroke=FAINT, stroke_width=1.0)
        for gx in (ga, gb):
            c.add("line", x1=gx, x2=gx, y1=14.0, y2=20.0, stroke=FAINT, stroke_width=1.0)
    mid = PIECE_TOP + PIECE_H / 2
    for i, (s, (a, b)) in enumerate(zip(segments, spans, strict=True)):
        if calls and i == calls[0]:  # the full-colour piece: value on the series colour, left-aligned
            c.text(a + 12, mid + 5, s.text, None, size=LEAD_SIZE, font_weight=600, fill=on_series)
        else:
            if s.kind == "loss":  # a surface chip under the value, over the hatching
                w = len(html.unescape(unmark(s.text))) * GLYPH_EM * TEXT_SIZE["vl"] + 12
                cx = min(max((a + b) / 2, w / 2), ENDING_W - w / 2)
                c.add("rect", x=cx - w / 2, y=mid - 10, width=w, height=19.0, rx=5.0, fill=SURFACE)
            c.text((a + b) / 2, mid + 4.5, s.text, "vl", "middle")
        c.text(a, 90, s.caption, "lbm")
    c.parts.append("</g>")
    return c.render(title)


def _years(p: _Reader, n_calls: int) -> list[tuple[str, str]]:
    """Caption and title prefix of the first `n_calls` observations, the years read from pricing: ("Year 1", "Called at year 1")."""
    out = []
    for i in range(n_calls):
        year = p.text(f"{OBS}[{i}].observation_year", "int")
        out.append(((_esc("Year ") if i == 0 else "") + year, _esc("Called at year ") + year))
    return out


def ending_model(metrics: Metrics, fmt: Fmt) -> str:
    """Probability of each outcome under the local-vol model: a call at each observation but the last, then par or a capital
    loss at maturity, each with its standard error in the tooltip."""
    p = _Reader("ending-model", metrics, fmt, "pricing")
    n_calls = p.length(OBS) - 1

    def segment(kind: str, path: str, caption: str, name: str) -> _Segment:
        value = p.text(f"{path}.value", "pct", "1")
        title = name + _esc(": ") + value + _esc(" (SE ") + p.text(f"{path}.stderr", "pct", "2") + _esc(")")
        return _Segment(kind, p.num(f"{path}.value"), value, caption, title)

    segments = [segment("call", f"{OBS}[{i}].probability", caption, name) for i, (caption, name) in enumerate(_years(p, n_calls))]
    segments.append(segment("par", f"{MATURITY}.p_full_redemption", _esc("Par repaid"), _esc("Par repaid at maturity")))
    segments.append(segment("loss", f"{MATURITY}.p_capital_loss", _esc("Capital loss"), _esc("Capital loss at maturity")))
    return _ending("ending-model", "How the note ends, local-vol model", segments, ACCENT, ON_ACCENT)


# Vega by expiry bucket of the quotes
VEGA = "vega_by_maturity_bucket.buckets"
VEGA_W, VEGA_ROW = 520, 36
VEGA_LABEL_W, VEGA_VALUE_W = 150, 104
VEGA_DOWN = 0.55  # opacity of a bucket whose vega is negative
# A bucket that starts at or beyond the note's maturity lies past its last observation: its vega is leakage of the
# parametric refit into the local vol before maturity (risk.json, vega_by_maturity_bucket.resolution), not an exposure.
VEGA_BEYOND = "beyond last observation"
VEGA_BEYOND_TITLE = "beyond the note's last observation: refit leakage, not an exposure"


def _bar(x0: float, x1: float, yc: float, h: float, r: float) -> str:
    """Path of a horizontal bar of height `h` centred on `yc`, from the baseline x0 to the data end x1, rounded at the data end
    only."""
    top, bot = yc - h / 2, yc + h / 2
    r = min(r, abs(x1 - x0) / 2, h / 2)
    e = x1 - r if x1 >= x0 else x1 + r
    return f"M{_n(x0)},{_n(top)}H{_n(e)}Q{_n(x1)},{_n(top)} {_n(x1)},{_n(top + r)}V{_n(bot - r)}Q{_n(x1)},{_n(bot)} {_n(e)},{_n(bot)}H{_n(x0)}Z"


def vega(metrics: Metrics, fmt: Fmt) -> str:
    """The issuer's vega on the quotes of each expiry bucket, in EUR per vol point, as bars from zero with the value and its
    standard error beside each; a bucket that starts at or beyond the note's maturity (pricing:spec.maturity_years) is
    annotated as beyond the last observation, under its name and in its tooltip."""
    p = _Reader("vega", metrics, fmt, "risk")
    maturity = _Reader("vega", metrics, fmt, "pricing").num("spec.maturity_years")
    n = p.length(VEGA)
    values = [p.num(f"{VEGA}[{i}].central.bank_eur_per_10m") for i in range(n)]
    width, height = VEGA_W, n * VEGA_ROW + 6
    x = Scale(nice_domain([0.0, *values]), (min(VEGA_LABEL_W, width * 0.3) + 8, float(width - VEGA_VALUE_W)))
    c = _Canvas(width, height)
    c.add("line", x1=x(0.0), x2=x(0.0), y1=0.0, y2=float(height), cls="base")
    for i, v in enumerate(values):
        yc, bucket = i * VEGA_ROW + 3 + VEGA_ROW / 2, f"{VEGA}[{i}]"
        name = p.text(f"{bucket}.bucket_years[0]", "num", "1") + _esc(" to ") + p.text(f"{bucket}.bucket_years[1]", "num", "1") + _esc(" years")
        value = p.text(f"{bucket}.central.bank_eur_per_10m", "num", "+0")
        se = _esc("SE ") + p.text(f"{bucket}.central.bank_stderr_eur_per_10m", "num", "0")
        beyond = p.num(f"{bucket}.bucket_years[0]") >= maturity
        if beyond:  # the name above the centre line, the annotation under it
            c.text(0, yc - 2, name, "lb")
            c.text(0, yc + 13, _esc(VEGA_BEYOND), "lbm")
        else:
            c.text(0, yc + 4, name, "lb")
        title = _esc("Quotes ") + name + _esc(": ") + value + _esc(" EUR per vol point (") + se + _esc(")")
        if beyond:
            title += _esc("; " + VEGA_BEYOND_TITLE)
        c.add("path", title, d=_bar(x(0.0), x(v), yc, 14.0, 4.0), fill=ACCENT, opacity=VEGA_DOWN if v < 0 else None)
        c.text((x(v) if v >= 0 else x(0.0)) + 8, yc + 4, value + _tspan(se, "sem"), "vl")
    return c.render("Vega by expiry bucket of the quotes", scroll=True)


# Monte Carlo minus PDE coupon by Euler steps per year
STEPS = "timestep_bias.rows"
PDE_W, PDE_H = 520, 212
PDE_MARGIN = (38, 16, 16, 34)  # left, right, top, bottom
PDE_TICKS = 5
# Whiskers of two standard errors either side of each row.
WHISKER_SE, WHISKER_OPACITY = 2.0, 0.55


def pde_bias(metrics: Metrics, fmt: Fmt) -> str:
    """The Monte Carlo coupon minus the PDE coupon at each Euler grid, in coupon basis points, on a log axis of steps per year,
    with whiskers of two standard errors; the PDE, which has no sampling error, is the zero line."""
    p = _Reader("pde-bias", metrics, fmt, "pde")
    n = p.length(STEPS)
    rows = [(p.num(f"{STEPS}[{i}].steps_per_year"), p.num(f"{STEPS}[{i}].bias_vs_pde_bp"), p.num(f"{STEPS}[{i}].bias_stderr_bp")) for i in range(n)]
    if any(steps <= 0 for steps, _, _ in rows):
        raise ChartError(f"pde-bias: pde:{STEPS}[*].steps_per_year must be positive on a log axis")
    left, right, top, bottom = PDE_MARGIN
    x_log = Scale(nice_domain([math.log(steps) for steps, _, _ in rows]), (left, PDE_W - right))
    y_dom = nice_domain([0.0, *(bias + k * WHISKER_SE * se for _, bias, se in rows for k in (-1, 1))])
    y = Scale(y_dom, (PDE_H - bottom, top))
    c = _Canvas(PDE_W, PDE_H)
    for v, label in _graduations(y_dom, PDE_TICKS, fmt, f"pde:{STEPS}[*].bias_vs_pde_bp", "num", "+"):
        c.add("line", x1=float(left), x2=float(PDE_W - right), y1=y(v), y2=y(v), cls="base" if v == 0 else "grid")
        c.text(left - 8, y(v) + 4, label, "ax", "end")
    c.text(left - 8, top - 4, _esc("bp"), "ax", "end")
    c.text(left + 6, y(0.0) - 7, _esc("PDE ") + p.text("timestep_bias.pde_coupon", "pct", "3") + _esc(", no sampling error"), "lbm")
    whisker = {"stroke": ACCENT, "stroke_width": 1.5, "opacity": WHISKER_OPACITY}
    for i, (steps, bias, se) in enumerate(rows):
        cx, row = x_log(math.log(steps)), f"{STEPS}[{i}]"
        lo, hi = y(bias - WHISKER_SE * se), y(bias + WHISKER_SE * se)
        c.text(cx, PDE_H - bottom + 18, p.text(f"{row}.steps_per_year", "int"), "ax", "middle")
        c.add("line", x1=cx, x2=cx, y1=lo, y2=hi, **whisker)
        for yw in (lo, hi):
            c.add("line", x1=cx - 4, x2=cx + 4, y1=yw, y2=yw, **whisker)
        title = (
            p.text(f"{row}.steps_per_year", "int") + _esc(" steps per year: Monte Carlo minus PDE ") + p.text(f"{row}.bias_vs_pde_bp", "num", "+2")
            + _esc(" bp (SE ") + p.text(f"{row}.bias_stderr_bp", "num", "2") + _esc(", z = ") + p.text(f"{row}.z", "num", "+1") + _esc(")")
        )
        _ring(c, cx, y(bias), 5.0, ACCENT, title)
    (first_steps, first_bias, _), (last_steps, last_bias, _) = rows[0], rows[-1]
    c.text(x_log(math.log(first_steps)) + 10, y(first_bias) + 4, p.text(f"{STEPS}[0].bias_vs_pde_bp", "num", "+2"), "vl")
    last = f"{STEPS}[{n - 1}]"
    last_se = _tspan(_esc("SE ") + p.text(f"{last}.bias_stderr_bp", "num", "2"), "sem")
    c.text(x_log(math.log(last_steps)) - 10, y(last_bias) + 22, p.text(f"{last}.bias_vs_pde_bp", "num", "+2") + _esc(" bp") + last_se, "vl", "end")
    c.text((left + PDE_W - right) / 2, PDE_H - 2, _esc("Euler steps per year, log scale"), "ax", "middle")
    return c.render("Monte Carlo minus PDE coupon by Euler steps per year", scroll=True)


# Solved coupon on each settlement date of the market history
ROWS = "rows"
REPRICING_W, REPRICING_H = 520, 236
REPRICING_MARGIN = (42, 16, 40, 30)  # left, right, top (room for the annotation of the last point), bottom
REPRICING_TICKS = 4
REPRICING_PAD = 0.15  # room above the highest point and below the lowest one for their labels
# Band of two standard errors either side of the solved coupon.
BAND_SE, BAND_OPACITY = 2.0, 0.1


def repricing(metrics: Metrics, fmt: Fmt) -> str:
    """The coupon solved on each settlement date of the market history with a band of two standard errors; the lowest and
    highest coupons labelled with their standard errors and dates; the last point, when its date is the valuation date of
    the headline, annotated with that and with its own grid, which is not the headline's."""
    h = _Reader("repricing", metrics, fmt, "market_history")
    p = _Reader("repricing", metrics, fmt, "pricing")
    n = h.length(ROWS)
    if n < 2:
        raise ChartError(f"repricing: market_history:{ROWS} has one row, the chart needs two")
    coupons = [h.num(f"{ROWS}[{i}].coupon_solved") for i in range(n)]
    ses = [h.num(f"{ROWS}[{i}].coupon_solved_stderr") for i in range(n)]
    left, right, top, bottom = REPRICING_MARGIN
    base = REPRICING_H - bottom
    x = Scale((0.0, n - 1.0), (left, REPRICING_W - right))
    y_dom = nice_domain([v + k * BAND_SE * se for v, se in zip(coupons, ses, strict=True) for k in (-1, 1)], REPRICING_PAD)
    y = Scale(y_dom, (base, top))
    c = _Canvas(REPRICING_W, REPRICING_H)
    for v, label in _graduations(y_dom, REPRICING_TICKS, fmt, f"market_history:{ROWS}[*].coupon_solved"):
        c.add("line", x1=float(left), x2=float(REPRICING_W - right), y1=y(v), y2=y(v), cls="grid")
        c.text(left - 8, y(v) + 4, label, "ax", "end")
    c.add("line", x1=float(left), x2=float(REPRICING_W - right), y1=float(base), y2=float(base), cls="base")
    c.text(x(0), base + 17, h.text(f"{ROWS}[0].valuation_date", "date", "long"), "ax")
    c.text(x(n - 1), base + 17, h.text(f"{ROWS}[{n - 1}].valuation_date", "date", "long"), "ax", "end")

    def point(i: int, v: float) -> str:
        return f"{_n(x(i))},{_n(y(v))}"

    upper = [point(i, v + BAND_SE * se) for i, (v, se) in enumerate(zip(coupons, ses, strict=True))]
    lower = [point(i, v - BAND_SE * se) for i, (v, se) in enumerate(zip(coupons, ses, strict=True))]
    c.add("path", d="M" + "L".join(upper + lower[::-1]) + "Z", fill=ACCENT, fill_opacity=BAND_OPACITY)
    c.add("path", d="M" + "L".join(point(i, v) for i, v in enumerate(coupons)), fill="none", stroke=ACCENT, stroke_width=2.0, stroke_linejoin="round", stroke_linecap="round")

    # the lowest and highest coupons: each label beside its point, on the side of the plot with more room (a point in the
    # lower half is labelled below itself, one in the right half to its left), so that it clears the line
    dates = [h.value(f"{ROWS}[{i}].valuation_date") for i in range(n)]
    for extreme in ("summary.coupon_min", "summary.coupon_max"):
        when = h.value(f"{extreme}.date")
        if when not in dates:
            raise ChartError(f"repricing: market_history:{extreme}.date is the date of no row of market_history:{ROWS}")
        cx, cy = x(dates.index(when)), y(h.num(f"{extreme}.value"))
        _ring(c, cx, cy, 4.0, ACCENT)
        label = h.text(f"{extreme}.value", "pct", "2") + _esc(" (SE ") + h.text(f"{extreme}.stderr", "bp", "1") + _esc(" bp), ") + h.text(f"{extreme}.date", "date", "long")
        on_right, below = cx > (left + REPRICING_W - right) / 2, cy > (top + base) / 2
        c.text(cx - 8 if on_right else cx + 8, cy + (12.0 if below else -6.0), label, "lbm", "end" if on_right else "start")

    # the last point; on the valuation date of the headline, an annotation in the top margin and a leader down to it
    xl, yl = x(n - 1), y(coupons[-1])
    _ring(c, xl, yl, 5.0, ACCENT)
    if dates[-1] == p.value("valuation_date"):
        c.text(xl, 14, _esc("same date as the headline, ") + h.text("mc.settings.n_paths", "int") + _esc("-path grid"), "lbm", "end")
        c.add("line", x1=xl, x2=xl, y1=19.0, y2=yl - 7, stroke=FAINT, stroke_width=1.0, stroke_dasharray="2 2")
    for i, v in enumerate(coupons):
        title = (
            h.text(f"{ROWS}[{i}].valuation_date", "date", "long") + _esc(": solved coupon ") + h.text(f"{ROWS}[{i}].coupon_solved", "pct", "2")
            + _esc(" (SE ") + h.text(f"{ROWS}[{i}].coupon_solved_stderr", "bp", "1") + _esc(" bp)")
        )
        c.add("circle", title, cx=x(i), cy=y(v), r=4.0, fill=ACCENT, stroke=SURFACE, stroke_width=2.0, opacity=0.0, cls="hit")
    return c.render("Solved coupon on each settlement date", scroll=True)


CHARTS: dict[str, Callable[[Metrics, Fmt], str]] = {
    "ending-model": ending_model,
    "ladder": ladder,
    "flat-vol": flat_vol,
    "bridge": bridge,
    "vega": vega,
    "pde-bias": pde_bias,
    "repricing": repricing,
}
