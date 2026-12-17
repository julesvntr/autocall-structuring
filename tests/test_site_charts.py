"""Tests of the site charts (scripts/site_charts.py): static SVG drawn at build time from the allowlisted metrics.

The primitives (scales, domains, graduations) are pure. The chart tests read the live metrics through `AllowlistedMetrics`
and skip inside the test gate of scripts/refresh.py. `traced_fmt` has the shape of the formatter the page builder passes:
every number a chart prints goes through it, so a number outside the marks is one the chart typed.
"""

from __future__ import annotations

import html
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import render_docs as rd  # noqa: E402
import site_allowlist as sa  # noqa: E402
import site_charts as sc  # noqa: E402
import site_guards as sg  # noqa: E402

METRICS = rd.default_metrics_dir(ROOT)
CSS = ROOT / "site" / "static" / "site.css"
CHART_NAMES = ["ending-model", "ladder", "flat-vol", "bridge", "vega", "pde-bias", "repricing"]
# The charts of a panel, which scroll sideways on a phone; the ending bar hides its labels there and the ladder shrinks.
PANEL_CHARTS = ["flat-vol", "bridge", "vega", "pde-bias", "repricing"]
MARK_ATTRS = {"circle": ("cx", "cy"), "rect": ("x", "y"), "line": ("x1", "y1", "x2", "y2"), "text": ("x", "y")}
SVG_NS = "{http://www.w3.org/2000/svg}"

# Rendered width in CSS px of each chart, from site.css. At 1440 px the .wrap content is 1120: hero 7fr / 5fr with a 64 gap,
# aside 440, ladder 440 - 2 - 44 = 394, ending bar 1120 - 2 x 30 - 2 = 1058, panel 1120 - 2 x 28 - 2 = 1062 with sub-grids
# (1062 - 36) / 2 = 513, duo panels (1120 - 24) / 2 = 548 with content 548 - 58 = 490. At 360 px the content is
# 360 - 2 x 16 = 328: ladder 328 - 2 - 44 = 282, panel content 328 - 2 x 18 - 2 = 290, below the min-width of a scrolling
# chart. The labels of the ending bar are hidden up to 950 px.
DESKTOP_WIDTH = {"ending-model": 1058, "ladder": 394, "flat-vol": 513, "bridge": 513, "repricing": 513}
DESKTOP_PANEL_WIDTH = 490
PHONE_LADDER_WIDTH, PHONE_PANEL_WIDTH = 282, 290
# Least and largest legible size of a chart label on screen, in CSS px.
LEGIBLE_PX, LARGEST_PX = 9.5, 15.0
# Inter's ascender and descender in ems (hhea 1984 and 494 of 2048): the box getBBox gives a label.
INTER_ASCENT, INTER_DESCENT = 0.97, 0.25

IN_REFRESH_STAGING = pytest.mark.skipif(
    bool(os.environ.get("AUTOCALL_RESULTS_DIR")),
    reason="AUTOCALL_RESULTS_DIR is set (test gate of scripts/refresh.py on staged metrics): the refresh's docs step renders the documents after the gate; on a render error it still publishes the metrics and leaves the documents stale under a banner",
)

traced_fmt = lambda v, f, a, label: sg.mark(html.escape(rd.format_value(v, f, a)))  # noqa: E731


def chart_svg(out: str) -> ET.Element:
    """The `<svg>` element of a chart's markup: the root, or the only child of the scroll container of a panel chart."""
    root = ET.fromstring(out)
    if root.tag == f"{SVG_NS}svg":
        return root
    assert root.tag == "div" and len(root) == 1 and root[0].tag == f"{SVG_NS}svg", root.tag
    return root[0]


def text_sizes(svg: ET.Element, inherited: float = 0.0, hidden: bool = False):
    """(font size in viewBox units, hidden up to 950 px) of every `<text>` and `<tspan>` of `svg`: the size of its class
    (site_charts.TEXT_SIZE) or its font-size attribute, else its parent's; hidden inside `<g class="lbls">`."""
    for el in svg:
        tag = el.tag.removeprefix(SVG_NS)
        cls = el.attrib.get("class", "")
        el_hidden = hidden or (tag == "g" and "lbls" in cls.split())
        size = sc.TEXT_SIZE[cls] if cls in sc.TEXT_SIZE else float(el.attrib.get("font-size", inherited))
        if tag in ("text", "tspan"):
            yield size, el_hidden
        yield from text_sizes(el, size, el_hidden)


def css_rule(selector: str) -> str:
    """The declarations of the rule of site.css whose selector is exactly `selector` (the first one, media queries included)."""
    css = CSS.read_text(encoding="utf-8")
    match = re.search(r"(?:^|[{}\s])" + re.escape(selector) + r"\{([^{}]*)\}", css)
    assert match, f"site.css has no rule {selector}"
    return match.group(1)


def phone_min_width() -> float:
    """The min-width, in px, that site.css gives a scrolling chart on a phone."""
    width = re.search(r"min-width:(\d+(?:\.\d+)?)px", css_rule(".chart-scroll>svg.chart"))
    assert width
    return float(width.group(1))


def all_marks_inside_viewbox(svg: str) -> bool:
    """Every position of a circle, rect, line or text of `svg` lies inside its viewBox [0, W] x [0, H]."""
    root = chart_svg(svg)
    _, _, width, height = (float(v) for v in root.attrib["viewBox"].split())
    for el in root.iter():
        for name in MARK_ATTRS.get(el.tag.rsplit("}", 1)[-1], ()):
            if name in el.attrib and not 0 <= float(el.attrib[name]) <= (width if name.startswith(("x", "cx")) else height):
                return False
    return True


def chart_words(svg: str) -> set[str]:
    """The words (runs of letters: a number is not a word) of the text and the non-geometric attributes of `svg`, marked
    segments removed."""
    return set(re.findall(r"[^\W\d_]+", sg.scannable_text(svg, include_code=False)))


def _apply(node: object, steps: tuple, fn) -> object:
    """`node` with `fn` applied at `steps` (site_allowlist.parse_allow_path); `[*]` applies it to every element."""
    if not steps:
        return fn(node)
    head, rest = steps[0], steps[1:]
    if head is None:
        return [_apply(child, rest, fn) for child in node]
    node[head] = _apply(node[head], rest, fn)
    return node


def _negate_floats(node: object) -> object:
    """`node` with every float leaf (neither an integer nor a boolean) negated."""
    if isinstance(node, dict):
        return {k: _negate_floats(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_negate_floats(v) for v in node]
    return -node if isinstance(node, float) else node


def _copy_live_sections(dest: Path, transform=lambda doc: doc) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for section in sa.load_allowlist():
        doc = json.loads((METRICS / f"{section}.json").read_text(encoding="utf-8"))
        (dest / f"{section}.json").write_text(json.dumps(transform(doc)), encoding="utf-8")


@pytest.fixture
def live_metrics() -> sa.AllowlistedMetrics:
    return sa.AllowlistedMetrics(METRICS, sa.load_allowlist())


@pytest.fixture
def perturbed_metrics(tmp_path):
    """`make(section, path, fn)`: the live sections copied once, `fn` applied at `path` of the copy (cumulatively)."""
    copy = tmp_path / "perturbed"
    _copy_live_sections(copy)

    def make(section: str, path: str, fn) -> sa.AllowlistedMetrics:
        file = copy / f"{section}.json"
        doc = _apply(json.loads(file.read_text(encoding="utf-8")), sa.parse_allow_path(path), fn)
        file.write_text(json.dumps(doc), encoding="utf-8")
        return sa.AllowlistedMetrics(copy, sa.load_allowlist())

    return make


@pytest.fixture
def negated_metrics(tmp_path) -> sa.AllowlistedMetrics:
    copy = tmp_path / "negated"
    _copy_live_sections(copy, _negate_floats)
    return sa.AllowlistedMetrics(copy, sa.load_allowlist())


# Primitives
def test_nice_domain_and_ticks():
    lo, hi = sc.nice_domain([0.0636, 0.0680])
    assert lo < 0.0636 and hi > 0.0680
    assert sc.ticks(0.0, 1.0, 4) == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_degenerate_domains_are_chart_errors():
    with pytest.raises(sc.ChartError):
        sc.nice_domain([])
    with pytest.raises(sc.ChartError):
        sc.ticks(1.0, 1.0)
    with pytest.raises(sc.ChartError):
        sc.Scale((1.0, 1.0), (0.0, 100.0))


def test_a_label_needs_a_class_or_a_font_size():
    canvas = sc._Canvas(100, 100)
    with pytest.raises(ValueError, match="class or a positive size"):
        canvas.text(0, 10, "x", None)
    canvas.text(0, 10, "x", None, size=12.0)
    canvas.text(0, 10, "x", "lb")
    assert len(canvas.parts) == 2


def test_the_charts_are_the_model_ones_and_none_reads_the_backtest():
    # the page publishes no statistic of the index history
    assert sorted(sc.CHARTS) == sorted(CHART_NAMES)
    source = (ROOT / "scripts" / "site_charts.py").read_text(encoding="utf-8")
    assert "backtest" not in source and "var(--hist)" not in source


# Charts on the live metrics
@IN_REFRESH_STAGING
@pytest.mark.parametrize("name", CHART_NAMES)
def test_chart_is_wellformed_responsive_svg_with_traced_labels(name, live_metrics):
    out = sc.CHARTS[name](live_metrics, traced_fmt)
    root = chart_svg(out)
    assert "viewBox" in root.attrib and "width" not in root.attrib
    assert root[0].tag.endswith("title")
    assert sg.untraced_numbers(out, allowed=frozenset()) == []


@IN_REFRESH_STAGING
@pytest.mark.parametrize("name", CHART_NAMES)
def test_a_panel_chart_sits_in_a_focusable_named_scroll_container(name, live_metrics):
    # on a phone a panel chart scrolls sideways at a legible width; a scroll region takes the keyboard focus
    # and has a name. The ladder and the ending bar do not scroll.
    root = ET.fromstring(sc.CHARTS[name](live_metrics, traced_fmt))
    if name in PANEL_CHARTS:  # named as its chart: the svg's first child is its <title>
        assert [el.tag for el in root] == [f"{SVG_NS}svg"]
        assert root.attrib == {"class": "chart-scroll", "tabindex": "0", "role": "group", "aria-label": root[0][0].text}
    else:
        assert root.tag == f"{SVG_NS}svg"


def test_the_stylesheet_sizes_chart_text_as_the_charts_lay_it_out():
    # a label is kept inside the viewBox at the size of its class (TEXT_SIZE), which the stylesheet must apply
    for cls, size in sc.TEXT_SIZE.items():
        css_size = re.search(r"font-size:(\d+(?:\.\d+)?)px", css_rule(f"svg.chart .{cls}"))
        assert css_size and float(css_size.group(1)) == size, cls


@IN_REFRESH_STAGING
@pytest.mark.parametrize("name", CHART_NAMES)
def test_chart_text_is_legible_on_a_phone_and_on_a_computer(name, live_metrics):
    # on screen, size x rendered width / viewBox width is at least 9.5 px for
    # every visible label at 360 px, and between 9.5 and 15 px for every label at 1440 px
    svg = chart_svg(sc.CHARTS[name](live_metrics, traced_fmt))
    vb_width = float(svg.attrib["viewBox"].split()[2])
    desktop = DESKTOP_WIDTH.get(name, DESKTOP_PANEL_WIDTH)
    phone = PHONE_LADDER_WIDTH if name == "ladder" else max(PHONE_PANEL_WIDTH, phone_min_width()) if name in PANEL_CHARTS else 0.0
    sizes = list(text_sizes(svg))
    assert sizes
    if any(hidden for _, hidden in sizes):  # the stylesheet hides the labels of the ending bar on a phone
        assert "display:none" in css_rule("#ending .lbls")
    for size, hidden_on_phone in sizes:
        assert LEGIBLE_PX <= size * desktop / vb_width <= LARGEST_PX, (size, desktop)
        if not hidden_on_phone:
            assert size * phone / vb_width >= LEGIBLE_PX, (size, phone)


@IN_REFRESH_STAGING
@pytest.mark.parametrize("name", CHART_NAMES)
@pytest.mark.parametrize("data", ["live", "negated"])
def test_every_label_box_lies_inside_the_viewbox_vertically(name, data, live_metrics, negated_metrics):
    # the box of a label runs from its baseline minus Inter's ascent to its baseline plus the descent
    svg = chart_svg(sc.CHARTS[name](live_metrics if data == "live" else negated_metrics, traced_fmt))
    height = float(svg.attrib["viewBox"].split()[3])
    for el in svg.iter(f"{SVG_NS}text"):
        size = sc.TEXT_SIZE[el.attrib["class"]] if "class" in el.attrib else float(el.attrib["font-size"])
        y = float(el.attrib["y"])
        assert y - INTER_ASCENT * size >= 0 and y + INTER_DESCENT * size <= height, "".join(el.itertext())


@IN_REFRESH_STAGING
def test_flat_vol_domain_follows_the_data(perturbed_metrics):
    m = perturbed_metrics("pricing", "flat_bs.coupon_vs_flat_vol[*].coupon.value", lambda v: v * 1.5)
    out = sc.CHARTS["flat-vol"](m, traced_fmt)
    assert all_marks_inside_viewbox(out)


@IN_REFRESH_STAGING
@pytest.mark.parametrize("name", CHART_NAMES)
def test_chart_words_do_not_depend_on_the_data(name, live_metrics, negated_metrics):
    # but for the conditional annotation of the vega chart, which negated bucket bounds lose
    annotation = f'<text class="lbm">{sc.VEGA_BEYOND}</text><title>{html.escape(sc.VEGA_BEYOND_TITLE)}</title>'
    conditional = chart_words(f"<svg>{annotation}</svg>") if name == "vega" else set()
    negated = chart_words(sc.CHARTS[name](negated_metrics, traced_fmt))
    assert negated - conditional == chart_words(sc.CHARTS[name](live_metrics, traced_fmt)) - conditional


@IN_REFRESH_STAGING
def test_a_chart_refuses_an_empty_series(perturbed_metrics):
    m = perturbed_metrics("pricing", "flat_bs.coupon_vs_flat_vol", lambda v: [])
    with pytest.raises(sc.ChartError, match="flat-vol"):
        sc.CHARTS["flat-vol"](m, traced_fmt)


@IN_REFRESH_STAGING
@pytest.mark.parametrize("name", CHART_NAMES)
def test_every_mark_lies_inside_the_viewbox(name, live_metrics, negated_metrics):
    assert all_marks_inside_viewbox(sc.CHARTS[name](live_metrics, traced_fmt))
    assert all_marks_inside_viewbox(sc.CHARTS[name](negated_metrics, traced_fmt))


@IN_REFRESH_STAGING
@pytest.mark.parametrize("name", CHART_NAMES)
def test_every_label_names_the_value_it_formats(name, live_metrics):
    # a value printed under a metrics label is that key's value; a computed graduation names its series, suffixed #axis
    calls = []
    sc.CHARTS[name](live_metrics, lambda v, f, a, label: calls.append((v, label)) or traced_fmt(v, f, a, label))
    assert calls
    for value, label in calls:
        section, _, path = label.partition(":")
        if path.endswith("#axis"):
            assert path.removesuffix("#axis") in sa.load_allowlist()[section], label
        else:
            assert rd.resolve(live_metrics.section(section), rd.parse_path(path)[0]) == value, label


@IN_REFRESH_STAGING
def test_bridge_runs_from_flat_black_scholes_to_local_volatility(live_metrics):
    out = sc.CHARTS["bridge"](live_metrics, traced_fmt)
    rows = ["Flat Black-Scholes", "Put, as borne by the client", "Redemption timing", "Coupon annuity", "Local volatility"]
    positions = [out.find(f'class="lb">{html.escape(row)}</text>') for row in rows]
    assert -1 not in positions and positions == sorted(positions)
    assert "Total" not in chart_words(out)


@IN_REFRESH_STAGING
def test_repricing_never_reads_the_spot(live_metrics):
    rows = live_metrics.section("market_history")["rows"]
    assert all("spot" not in r for r in rows)


@IN_REFRESH_STAGING
def test_repricing_annotates_the_last_point_only_on_the_headline_date(live_metrics, perturbed_metrics):
    assert "same date as the headline" in sc.CHARTS["repricing"](live_metrics, traced_fmt)
    m = perturbed_metrics("pricing", "valuation_date", lambda v: "2026-10-22")
    assert "same date as the headline" not in sc.CHARTS["repricing"](m, traced_fmt)


@IN_REFRESH_STAGING
def test_vega_marks_a_bucket_beyond_the_maturity_as_refit_leakage(live_metrics, perturbed_metrics):
    # a bucket that starts at or beyond the note's maturity measures refit leakage, not an exposure
    maturity = live_metrics.section("pricing")["spec"]["maturity_years"]
    starts = [b["bucket_years"][0] for b in live_metrics.section("risk")["vega_by_maturity_bucket"]["buckets"]]
    beyond = [i for i, start in enumerate(starts) if start >= maturity]
    assert beyond  # the live data has one: 6 to 10 years, for a 5-year note
    svg = chart_svg(sc.CHARTS["vega"](live_metrics, traced_fmt))
    notes = [el for el in svg.iter(f"{SVG_NS}text") if "".join(el.itertext()) == sc.VEGA_BEYOND]
    rows = [int((float(el.attrib["y"]) - 3) // sc.VEGA_ROW) for el in notes]
    assert rows == beyond  # next to its row
    titles = ["".join(el.itertext()) for el in svg.iter(f"{SVG_NS}title")]
    assert [i for i, t in enumerate(t for t in titles if t.startswith("Quotes ")) if sc.VEGA_BEYOND_TITLE in t] == beyond
    assert sg.untraced_numbers(f"<p>{sc.VEGA_BEYOND} {sc.VEGA_BEYOND_TITLE}</p>", allowed=frozenset()) == []  # no new number
    m = perturbed_metrics("pricing", "spec.maturity_years", lambda v: max(starts) + 1)
    out = sc.CHARTS["vega"](m, traced_fmt)
    assert sc.VEGA_BEYOND not in out and html.escape(sc.VEGA_BEYOND_TITLE) not in out
