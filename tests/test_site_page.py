"""Tests of the site page: its template (site/templates/index.html.tmpl) and its static files (site/static/).

Template and static-file tests read the files as text. The rendering tests read the live metrics through `AllowlistedMetrics`
and skip inside the test gate of scripts/refresh.py. The page is rendered with the marks of the build, so a number outside
the marks is one the template typed. Each conditional sentence has one `Case` per branch in CONDITIONAL_CASES.
"""

from __future__ import annotations

import html
import itertools
import json
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import render_docs as rd  # noqa: E402
import site_allowlist as sa  # noqa: E402
import site_charts as sc  # noqa: E402
import site_guards as sg  # noqa: E402

METRICS = rd.default_metrics_dir(ROOT)
TEMPLATE = ROOT / "site" / "templates" / "index.html.tmpl"
README = ROOT / "site" / "templates" / "README.md.tmpl"
STATIC = ROOT / "site" / "static"
RUN_VALIDATION = ROOT / "scripts" / "run_validation.py"
BANNER = rd.banner(TEMPLATE.relative_to(ROOT).as_posix())
# A line the build fills: a chart slot or the script slot, alone on its line.
SLOT_LINE = re.compile(r"^[ \t]*<!-- (?:chart:[a-z-]+|script:site\.js) -->[ \t]*\n", re.MULTILINE)

IN_REFRESH_STAGING = pytest.mark.skipif(
    bool(os.environ.get("AUTOCALL_RESULTS_DIR")),
    reason="AUTOCALL_RESULTS_DIR is set (test gate of scripts/refresh.py on staged metrics): the refresh's docs step renders the documents after the gate; on a render error it still publishes the metrics and leaves the documents stale under a banner",
)


def render_page(metrics: rd.Metrics) -> str:
    """The page rendered from `metrics`, every placeholder output escaped and marked as the build marks it."""
    return rd.render_template(TEMPLATE, metrics, ROOT, target_suffix=".html", mark=lambda text, label: sg.mark(html.escape(text))).text


def strip_slots(page: str) -> str:
    """`page` without the banner of render_docs and without the chart and script slots, which the build replaces."""
    assert page.startswith(BANNER), page[:80]
    return SLOT_LINE.sub("", page[len(BANNER) :])


def _apply(node: object, steps: tuple, perturb: Callable) -> object:
    """`node` with `perturb` applied at `steps` (site_allowlist.parse_allow_path); `[*]` applies it to every element."""
    if not steps:
        return perturb(node)
    head, rest = steps[0], steps[1:]
    if head is None:
        return [_apply(child, rest, perturb) for child in node]
    node[head] = _apply(node[head], rest, perturb)
    return node


def _copy_live_sections(dest: Path) -> None:
    dest.mkdir(parents=True)
    for section in sa.load_allowlist():
        (dest / f"{section}.json").write_text((METRICS / f"{section}.json").read_text(encoding="utf-8"), encoding="utf-8")


@pytest.fixture(scope="module")
def rendered_page() -> str:
    return render_page(sa.AllowlistedMetrics(METRICS, sa.load_allowlist()))


@pytest.fixture
def render_with(tmp_path):
    """`render(changes)`: the page rendered on a fresh copy of the live sections, with each `(section, path, perturb)` of
    `changes` applied in order (`perturb` maps the value at `path` to its replacement)."""
    copies = itertools.count()

    def render(changes: list[tuple[str, str, Callable]]) -> str:
        copy = tmp_path / f"copy{next(copies)}"
        _copy_live_sections(copy)
        for section, path, perturb in changes:
            file = copy / f"{section}.json"
            doc = _apply(json.loads(file.read_text(encoding="utf-8")), sa.parse_allow_path(path), perturb)
            file.write_text(json.dumps(doc), encoding="utf-8")
        return render_page(sa.AllowlistedMetrics(copy, sa.load_allowlist()))

    return render


# Conditional sentences
@dataclass(frozen=True)
class Case:
    """One branch of a conditional sentence: `changes` make the metrics take it; the page then holds `expected` (None when the
    branch writes nothing) and none of `forbidden`, the fragments of the other branches."""

    id: str
    changes: list[tuple[str, str, Callable]]
    expected: str | None
    forbidden: tuple[str, ...]


def to(value: object) -> Callable:
    return lambda _: value


def every_check(value: bool, *, but: tuple[str, ...] = ()) -> Callable:
    """A perturbation of validation:checks: every check set to `value`, the checks of `but` to the opposite."""
    return lambda checks: {name: (not value) if name in but else value for name in checks}


GAP = "flat_bs.skew_effect.coupon_difference_bp.value"
FIRST_CALL = "decomposition.end_probability_by_observation[0].probability.value"
BELOW_FIT = "decomposition.maturity.p_terminal_below_lowest_quoted_strike.value"
ATTRIBUTION = "flat_bs.skew_effect.attribution_of_the_coupon_difference"
PUT = f"{ATTRIBUTION}.put_as_borne.coupon_bp"
VOL_GAP = "flat_bs.skew_effect.implied_flat_vol_minus_5y_atm_forward_vol_vol_points.value"
UNHEDGED_2008 = "scenarios.crisis_2008_like.unhedged_eur"
VEGA = "vega_by_maturity_bucket.parallel.bank_eur_per_10m"
BUTTERFLY, CALENDAR = "arbitrage.final_wide_grid.n_butterfly_violations", "arbitrage.final_wide_grid.n_calendar_violations"
HEDGE_MEAN_OK = "model_world.by_frequency.daily.pnl_mean_within_2se_of_zero"
MORE, LESS, SAME = "More coupon than flat Black-Scholes", "Less coupon than flat Black-Scholes", "Same coupon as flat Black-Scholes at the 5-year ATM-forward vol, to the basis point"
PAYS_MORE, PAYS_LESS, PAY_SAME = "bp more than flat Black-Scholes", "less than flat Black-Scholes", "pay the same coupon"
ALL_PASS, ONE_FAILS, SOME_FAIL = "checks pass.", "checks, one fails and stays published:", "checks, these fail and stay published:"
ABOVE, BELOW, AT = "points above the ATM-forward level", "below the ATM-forward level", "at the ATM-forward level"
GAINS, LOSES, FLAT = "gains in a 2008-like crash", "loses in a 2008-like crash", "leaves the issuer's P&amp;L flat"
NO_ARBITRAGE, ARBITRAGE = "No butterfly or calendar violation on", "calendar violations on"
# Both branches say the comparison rests on the headline seed alone
AGREE, DIFFER = "On the headline seed, Monte Carlo and PDE agree within two standard errors", "On the headline seed, Monte Carlo and PDE differ by"
MORE_THAN_2SE = "more than two standard errors"
LESS_PRECISE, AS_PRECISE = "is less precise than the network", "at least as precise as the network"
# The matched path count is the one at which the Monte Carlo test-set standard error equals the network's noise-adjusted RMSE
EQUAL_ACCURACY = "the path count at which its test-set standard error equals the network's RMSE net of label noise"
PATH_CAP = "hit its path cap before matching the network"
# The standard error of the time-step bias assumes a weak error linear in dt, which the direct 52/252-step check can reject
COMPARISON = "timestep_convergence.pricing_check_comparison"
LINEAR_DT = "that standard error assumes an error linear in the time step"
ABOVE_LINE, BELOW_LINE = "lies above the line's prediction, at a z-score of", "lies below the line's prediction, at a z-score of"
# The SLV runs that set the band do not all pass the vanilla repricing check
REPRICING_V2 = "leverage.repricing_check_v2.passed"
NOT_REPRICED = "and the recalibrated runs do not all reprice the vanillas within tolerance plus Monte Carlo error"
EXAMPLE_MISS = "within two standard deviations of the forward"
# A vega bucket that starts at or beyond the maturity lies past the note's last observation
BEYOND = "(beyond the note's last observation: refit leakage, not an exposure)"
BUCKET_YEARS = "vega_by_maturity_bucket.buckets[*].bucket_years"
FAILS_LIST = re.compile(r'<ul class="fails">(.*?)</ul>', re.DOTALL)

CONDITIONAL_CASES = [
    Case("C1-more", [("pricing", GAP, to(50))], MORE, (LESS, SAME)),
    Case("C1-less", [("pricing", GAP, to(-50))], LESS, (MORE, SAME)),
    Case("C1-same", [("pricing", GAP, to(0)), ("pricing", "spec.maturity_years", to(5))], SAME, (MORE, LESS)),
    # a gap that prints as 0 bp is the same coupon, whatever its sign
    Case("C1-same-rounded", [("pricing", GAP, to(0.3)), ("pricing", "spec.maturity_years", to(5))], SAME, (MORE, LESS)),
    Case("C2-most-called-first", [("pricing", FIRST_CALL, to(0.60))], "Most paths are called at the first observation", ()),
    Case("C2-no-sentence", [("pricing", FIRST_CALL, to(0.40))], None, ("called at the first observation",)),
    Case("C4-none", [("pricing", BELOW_FIT, to(0))], None, ("where the surface is extrapolated",)),
    Case("C4-some", [("pricing", BELOW_FIT, to(0.01))], "where the surface is extrapolated", ()),
    Case("C5-more", [("pricing", GAP, to(50))], PAYS_MORE, (PAYS_LESS, PAY_SAME)),
    Case("C5-less", [("pricing", GAP, to(-50))], PAYS_LESS, (PAYS_MORE, PAY_SAME)),
    Case("C5-same", [("pricing", GAP, to(0))], PAY_SAME, (PAYS_MORE, PAYS_LESS)),
    Case("C5-same-rounded", [("pricing", GAP, to(0.3))], PAY_SAME, (PAYS_MORE, PAYS_LESS)),
    Case("C5-same-rounded-negative", [("pricing", GAP, to(-0.3))], PAY_SAME, (PAYS_MORE, PAYS_LESS)),
    Case("C7-above", [("pricing", VOL_GAP, to(2))], ABOVE, (BELOW, AT)),
    Case("C7-below", [("pricing", VOL_GAP, to(-2))], BELOW, (ABOVE, AT)),
    Case("C7-at", [("pricing", VOL_GAP, to(0))], AT, (ABOVE, BELOW)),
    Case("C9-gains", [("risk", UNHEDGED_2008, to(1e6))], "The issuer is long the put, and " + GAINS + ".", (LOSES, FLAT)),
    Case("C9-loses", [("risk", UNHEDGED_2008, to(-1e6))], "The issuer " + LOSES + ".", (GAINS, FLAT)),
    Case("C9-flat", [("risk", UNHEDGED_2008, to(0))], "A 2008-like crash " + FLAT + ".", (GAINS, LOSES)),
    Case("C10-long", [("risk", VEGA, to(1000))], "long vega", ("short vega", "flat in vega")),
    Case("C10-short", [("risk", VEGA, to(-1000))], "short vega", ("long vega", "flat in vega")),
    Case("C10-flat", [("risk", VEGA, to(0))], "flat in vega", ("long vega", "short vega")),
    Case("C11-agree", [("pde", "mc_headline_minus_pde_bp.within_2se", to(True))], AGREE, (DIFFER, MORE_THAN_2SE)),
    Case("C11-differ", [("pde", "mc_headline_minus_pde_bp.within_2se", to(False))], DIFFER, (AGREE,)),
    Case("C11-differ-by-more-than-2se", [("pde", "mc_headline_minus_pde_bp.within_2se", to(False))], MORE_THAN_2SE, (AGREE,)),
    Case("C12-none", [("calibration", BUTTERFLY, to(0)), ("calibration", CALENDAR, to(0))], NO_ARBITRAGE, (ARBITRAGE,)),
    Case("C12-some", [("calibration", BUTTERFLY, to(3)), ("calibration", CALENDAR, to(0))], ARBITRAGE, (NO_ARBITRAGE,)),
    Case("C13-all-pass", [("validation", "checks", every_check(True))], ALL_PASS, (ONE_FAILS, SOME_FAIL, "@@UNKNOWN_CHECK@@")),
    Case("C13-one-fails", [("validation", "checks", every_check(True, but=("antithetic_reduces_variance_and_stderr_consistent",)))],
         ONE_FAILS, (ALL_PASS, SOME_FAIL, "@@UNKNOWN_CHECK@@")),
    Case("C13-several-fail", [("validation", "checks", every_check(True, but=("vanilla_repricing_52_steps", "eurex_vs_surface_252_steps")))],
         SOME_FAIL, (ALL_PASS, ONE_FAILS, "@@UNKNOWN_CHECK@@")),
    Case("C14-quotable", [("model_risk", "band_bp.quotable", to(True))], "quotable range", ("not quotable",)),
    Case("C14-not-quotable", [("model_risk", "band_bp.quotable", to(False))], "indicative range, not quotable", ("quotable range",)),
    Case("C15-mean-zero", [("hedging", HEDGE_MEAN_OK, to(True))], "Mean consistent with zero over", ("is not consistent with zero",)),
    Case("C15-mean-not-zero", [("hedging", HEDGE_MEAN_OK, to(False))], "is not consistent with zero", ("Mean consistent with zero",)),
    Case("C16-less-precise", [("surrogate", "speed.mc_100k_price_se_bp", to(100.0))], "and that reference " + LESS_PRECISE, (AS_PRECISE,)),
    Case("C16-as-precise", [("surrogate", "speed.mc_100k_price_se_bp", to(0.01))], "though that reference is " + AS_PRECISE, (LESS_PRECISE,)),
    Case("C17-matched", [("surrogate", "speed.mc_matched_capped", to(False))], EQUAL_ACCURACY, (PATH_CAP,)),
    Case("C17-capped", [("surrogate", "speed.mc_matched_capped", to(True))], PATH_CAP, (EQUAL_ACCURACY,)),
    # a capped Monte Carlo makes the same-precision factor a lower bound as well
    Case("C17-float32-matched", [("surrogate", "speed.mc_matched_capped", to(False))], "against a float32 Monte Carlo the factor is ", ("the factor is at least",)),
    Case("C17-float32-capped", [("surrogate", "speed.mc_matched_capped", to(True))], "against a float32 Monte Carlo the factor is at least ", ()),
    Case("C18-example", [("validation", "vanilla_repricing_252.n_failed_inside_2sd", to(2))], EXAMPLE_MISS, ()),
    Case("C18-example-plural", [("validation", "vanilla_repricing_252.n_failed_inside_2sd", to(2))], "of the forward, 2 fail, on", ("2 fails",)),
    Case("C18-example-singular", [("validation", "vanilla_repricing_252.n_failed_inside_2sd", to(1))], "of the forward, 1 fails, on", ("1 fail,",)),
    Case("C18-no-example", [("validation", "vanilla_repricing_252.n_failed_inside_2sd", to(0))], None, (EXAMPLE_MISS,)),
    Case("C19-measured-gap-above-the-line", [("validation", f"{COMPARISON}.agree", to(False)), ("validation", f"{COMPARISON}.z", to(2.39))],
         LINEAR_DT + ", and the 52-step minus 252-step gap measured directly " + ABOVE_LINE + " +2.4.", (BELOW_LINE,)),
    Case("C19-measured-gap-below-the-line", [("validation", f"{COMPARISON}.agree", to(False)), ("validation", f"{COMPARISON}.z", to(-2.61))],
         LINEAR_DT + ", and the 52-step minus 252-step gap measured directly " + BELOW_LINE + " -2.6.", (ABOVE_LINE,)),
    Case("C19-agree", [("validation", f"{COMPARISON}.agree", to(True))], "paths per grid.</p>", (LINEAR_DT, ABOVE_LINE, BELOW_LINE)),
    Case("C20-not-repriced", [("model_risk", REPRICING_V2, to(False))], "eta is not identified by free data, " + NOT_REPRICED + "; ", ()),
    Case("C20-repriced", [("model_risk", REPRICING_V2, to(True))], "eta is not identified by free data; ", (NOT_REPRICED,)),
    Case("F2-bucket-from-maturity", [("pricing", "spec.maturity_years", to(5)), ("risk", BUCKET_YEARS, to([5.0, 10.0]))], BEYOND, ()),
    Case("F2-buckets-before-maturity", [("pricing", "spec.maturity_years", to(5)), ("risk", BUCKET_YEARS, to([0.0, 4.5]))], None, (BEYOND,)),
]

REQUIRED_PHRASES = (
    "Data as of", "Initial level: SX5E close on", "no issuer credit spread in the model value",
    "one exact decomposition (put and timing valued per unit of the flat-vol coupon annuity)", "Monte Carlo only",
    "checked on a grid, not proven", "a failed enforced check or source leaves the previous results in place",
    "refreshes the market data, the calibration and the analyses; the neural surrogate is trained by hand",
    "eta is not identified by free data", "simulated under the model itself, zero costs",
    "<li>archive</li>", "dividend yield ×", "for the PDE; a fit linear in the time step",
)
FORBIDDEN_PHRASES = ("exact attribution", "smile is worth", "listed", "one command refreshes", "<li>publish</li>",
                     "when the losses happened", "the terms of the note launched", "dividends ×", "seeds on the headline grid",
                     "every figure on this page", "no typed numbers",
                     # nothing derived from the history of the index, nor any trace of its sources or views
                     "backtest", "launches", "history", "2020-like", "priips", "yahoo", "covid")
# The pooled reading of the Method take: its seeds and their grid, then the PDE coupon next to it.
POOLED = re.compile(
    r"Pooled over the headline seed and \d+ independent seeds of [\d,]+ paths, all at \d+ steps per year, the coupon is [\d.]+% "
    r'<span class="se">SE [\d.]+ bp</span>, against [\d.]+% for the PDE; a fit linear in the time step leaves a bias of'
)


def run_validation_check_names() -> list[str]:
    """Every check name scripts/run_validation.py can write, read from its `checks = {...}` literal
    (it deletes two on some grids, so the live file may hold fewer)."""
    block = re.search(r"^    checks = \{\n(.*?)^    \}", RUN_VALIDATION.read_text(encoding="utf-8"), re.MULTILINE | re.DOTALL)
    assert block, "the checks literal of scripts/run_validation.py moved"
    return re.findall(r'^\s*"(\w+)":', block.group(1), re.MULTILINE)


@IN_REFRESH_STAGING
def test_page_top_renders_with_every_number_traced(rendered_page):
    assert sg.untraced_numbers(rendered_page) == []


@IN_REFRESH_STAGING
def test_page_top_has_no_forbidden_content_once_unmarked(rendered_page):
    assert sg.find_forbidden(sg.unmark(strip_slots(rendered_page))) == []


def test_every_placeholder_has_a_numeric_or_date_formatter():
    bodies = re.findall(r"\{\{(.*?)\}\}", TEMPLATE.read_text(encoding="utf-8"))
    assert bodies and all(re.search(r"\|(?:pct|bp|vp|num|int|ms|us|date|len|sign)\b(?!.*:fr)", b) for b in bodies)


def test_terms_written_in_words_are_asserted_against_the_metrics():
    html = TEMPLATE.read_text(encoding="utf-8")
    for line in ("<!-- assert pricing:spec.memory == true -->", "<!-- assert pricing:spec.obs_per_year == 1 -->",
                 "<!-- assert pricing:spec.first_call_obs == 1 -->", "<!-- assert pricing:spec.trigger_step_down == 0.0 -->",
                 "<!-- assert pricing:spec.autocall_trigger == 1.0 -->"):
        assert line in html.splitlines()


def test_nothing_is_hidden_and_the_page_needs_no_script():
    html = TEMPLATE.read_text(encoding="utf-8")
    assert " hidden" not in html and "display:none" not in html.replace(" ", "")
    assert not re.search(r"data-view|view-model|view-history|<script|script:site\.js|class=\"toggle", html)
    css = (STATIC / "site.css").read_text(encoding="utf-8")
    assert not re.search(r"\.js\b|\.toggle|\.view-|\[data-view|\.sw-hist|--hist", css)
    assert not (STATIC / "site.js").exists()


@pytest.mark.parametrize("name", ["site.css", "favicon.svg"])
def test_static_files_have_no_comment_and_nothing_forbidden(name):
    text = (STATIC / name).read_text(encoding="utf-8")
    assert sg.find_code_comments(text) == [] and sg.find_forbidden(text) == []
    assert not re.search(r"url\(\s*['\"]?(?:https?:)?//|@import", text)  # no external resource: fonts are url(fonts/...)


def test_the_site_script_if_any_has_no_comment_and_no_number_but_zero_and_one():
    script = STATIC / "site.js"  # the page has none; a script added later goes through the same guard
    assert not script.exists() or sg.find_js_problems(script.read_text(encoding="utf-8")) == []


@IN_REFRESH_STAGING
@pytest.mark.parametrize("case", CONDITIONAL_CASES, ids=lambda c: c.id)
def test_conditional_sentence_follows_the_metrics(case, render_with):
    page = sg.unmark(render_with(case.changes))
    assert case.expected is None or case.expected in page
    assert [f for f in case.forbidden if f in page] == []


@IN_REFRESH_STAGING
def test_whole_page_has_every_number_traced_and_nothing_forbidden(rendered_page):
    assert sg.untraced_numbers(rendered_page) == []
    assert sg.find_forbidden(sg.unmark(strip_slots(rendered_page))) == []


@IN_REFRESH_STAGING
def test_page_carries_the_required_wordings_and_none_of_the_withdrawn_ones(rendered_page):
    page = sg.unmark(rendered_page)
    assert [p for p in REQUIRED_PHRASES if p.lower() not in page.lower()] == []  # a phrase may open a sentence
    assert [p for p in FORBIDDEN_PHRASES if p in page.lower()] == []


@IN_REFRESH_STAGING
def test_every_chart_slot_names_a_known_chart(rendered_page):
    slots = re.findall(r"<!-- chart:([a-z-]+) -->", rendered_page)
    assert sorted(slots) == sorted(sc.CHARTS)


FOOTER_DISCLAIMER = (
    "Illustrative, non-binding, hypothetical product: no offer, no solicitation, no investment advice. The issuer is hypothetical: "
    "no issuer name, logo, ISIN or LEI is attached to this note, and the index is used as an illustration, without a licence from its administrator."
)
FOOTER_TRADEMARKS = (
    "EURO STOXX 50® and STOXX® are registered trademarks of STOXX Ltd.; Eurex® is a registered trademark of Deutsche Börse AG. "
    "This is an independent personal project, not affiliated with, sponsored or endorsed by STOXX, Deutsche Börse or the ECB; "
    "the note described here has never been issued."
)
FOOTER_SOURCES = "Data sources: Eurex, STOXX and the ECB (Source: ECB statistics, processed by the author). Derived figures only; no index or settlement series is reproduced."


def test_footer_names_the_sources_and_links_no_repository_document():
    html = TEMPLATE.read_text(encoding="utf-8")
    footer = html[html.index("<footer"):]
    assert [p.strip() for p in re.findall(r"<p>(.*?)</p>", footer, re.DOTALL)] == [FOOTER_DISCLAIMER, FOOTER_TRADEMARKS, FOOTER_SOURCES]
    assert all(name in footer for name in ("STOXX", "Eurex", "ECB"))
    assert "Yahoo" not in html and "Financial instruments based on the STOXX® indices" not in html
    assert not re.search(r"\b(?:scrap\w*|download\w*|fetch\w*|api|endpoint|yfinance)\b", footer, re.I)
    assert "hypothetical" in footer.lower() and "no offer, no solicitation, no investment advice" in footer.lower()
    assert not re.search(r"two-page note|readme|design and conventions|source code|>\s*Code\s*<|#repo", html, re.I)


@IN_REFRESH_STAGING
def test_an_unknown_validation_check_fails_the_render(render_with):
    page = render_with([("validation", "checks", lambda v: {**v, "brand_new_check": False})])
    assert "@@UNKNOWN_CHECK@@" in page


@IN_REFRESH_STAGING
def test_every_check_run_validation_can_write_has_a_label_that_names_its_grid(render_with):
    names = run_validation_check_names()
    page = sg.unmark(render_with([("validation", "checks", to(dict.fromkeys(names, False)))]))
    assert "@@UNKNOWN_CHECK@@" not in page
    listed = FAILS_LIST.search(page)
    assert listed, "no list of failing checks"
    labels = [label.strip() for label in re.findall(r"<li>(.*?)</li>", listed.group(1), re.DOTALL)]
    assert len(labels) == len(names) and all("steps per year" in label for label in labels), labels
    # the extrapolation reads its 1,008-step run, which covers maturities up to one year only
    assert any(re.fullmatch(r"vanilla and digital repricing extrapolated to a zero time step, from [\d,]+ paths at \d+ and [\d,]+ at \d+ "
                            r"steps per year, and [\d,]+ at [\d,]+ for maturities up to one year", label) for label in labels), labels


@IN_REFRESH_STAGING
@pytest.mark.parametrize(("failing", "lead", "items"), [
    ((), r"All \d+ checks pass\.", 0),
    (("antithetic_reduces_variance_and_stderr_consistent",), r"Of the \d+ checks, one fails and stays published:", 1),
    (("vanilla_repricing_52_steps", "eurex_vs_surface_252_steps"), r"Of the \d+ checks, these fail and stay published:", 2),
], ids=["none", "one", "two"])
def test_failing_checks_are_listed_one_per_item(failing, lead, items, render_with):
    page = sg.unmark(render_with([("validation", "checks", every_check(True, but=failing))]))
    assert re.search(r"<b>Failures are published\.</b> " + lead + ('<ul class="fails">' if items else "(?!<ul)"), page), lead
    listed = FAILS_LIST.findall(page)
    assert len(listed) == (1 if items else 0)
    assert [len(re.findall(r"<li>", block)) for block in listed] == ([items] if items else [])


@IN_REFRESH_STAGING
def test_method_take_names_the_grid_of_the_pooled_seeds_and_sets_the_pde_coupon_next_to_it(rendered_page):
    assert POOLED.search(sg.unmark(rendered_page))


@IN_REFRESH_STAGING
def test_a_pooled_seed_on_another_path_count_leaves_the_sentinel_the_build_refuses(render_with):
    # the take prints the path count of the first seed for all of them: a seed on another count must fail the build
    assert "@@SEED_GRID@@" not in render_with([])
    other = render_with([("pricing", "timestep_check.independent_seeds", lambda seeds: [*seeds[:-1], {**seeds[-1], "n_paths": seeds[-1]["n_paths"] + 1}])])
    assert "@@SEED_GRID@@" in other


@IN_REFRESH_STAGING
def test_a_vega_bucket_beyond_the_last_observation_carries_its_reserve_right_after_its_standard_error(render_with):
    page = sg.unmark(render_with([("pricing", "spec.maturity_years", to(5)), ("risk", BUCKET_YEARS, to([6.0, 10.0]))]))
    take = re.search(r'<p class="take">The issuer is .*?</p>', page, re.DOTALL).group(0)
    after_se = re.findall(r"years: [+-]?[\d,]+ <span class=\"se\">SE [\d,]+</span> " + re.escape(BEYOND), take)
    assert after_se and len(after_se) == take.count(BEYOND) == take.count("years: ")


@IN_REFRESH_STAGING
def test_the_repricing_example_counts_every_instrument_inside_two_standard_deviations(render_with):
    page = sg.unmark(render_with([("validation", "vanilla_repricing_252.n_failed_inside_2sd", to(2))]))
    assert re.search(r"For example, of the \d+ repricings \(vanillas, forwards and digitals\) whose strike lies within two standard "
                     r"deviations of the forward, 2 fail, on [\d,]+ paths at \d+ steps per year\.", page)


def test_link_previews_say_the_note_is_hypothetical_and_a_model_output():
    html = TEMPLATE.read_text(encoding="utf-8")
    description = re.search(r'<meta name="description" content="([^"]*)">', html).group(1)
    og = re.search(r'<meta property="og:description" content="([^"]*)">', html).group(1)
    lead = "A hypothetical Euro Stoxx 50 autocallable note priced under local volatility "
    assert description.startswith(lead) and og.startswith(lead)
    assert description.endswith(". Every computed figure is read from the project's results files.")
    assert og.endswith(". Model output, not an offer.")
    assert "backtest" not in description.lower() and "backtest" not in og.lower()
    assert description == lead + "on Eurex option settlements, cross-checked by a PDE, then stressed and hedged. Every computed figure is read from the project's results files."
    assert og == lead + "on Eurex option settlements, cross-checked by a PDE, then stressed and hedged. Model output, not an offer."


def test_the_traceability_claim_covers_computed_figures_and_names_a_definition_written_by_hand():
    html, readme = TEMPLATE.read_text(encoding="utf-8"), README.read_text(encoding="utf-8")
    assert "Every figure" not in html and "Every figure" not in readme
    assert html.count("Every computed figure") == 3  # meta description, hero lede, method list
    assert "Every computed figure on this page is read from the project's results files." in html  # hero lede
    assert ("<b>No typed results.</b> Every computed figure on this page is read from the project's results files, then formatted; "
            "only definitions, such as the 100,000-path reference, are written by hand.") in html
    assert "100,000-path" in sg.ALLOWED_LITERALS  # the definition it names is one the guards let through
    assert "Every computed figure on the page is read from the project's results files." in readme
    assert "backtested" not in readme


def test_hedging_card_puts_the_standard_error_next_to_the_figure_it_qualifies():
    html = TEMPLATE.read_text(encoding="utf-8")
    assert re.search(r'\{\{hedging:model_world\.by_frequency\.daily\.pnl_std_eur\|int\}\}<span class="u">EUR</span>'
                     r'<span class="se">SE \{\{hedging:model_world\.by_frequency\.daily\.pnl_std_stderr\|int\}\}</span></div>', html)
    assert html.count("pnl_std_stderr") == 1 and "of notes sold <span" not in html


def _hedging_card(page: str) -> str:
    return page[page.index('<div class="k">Delta hedging</div>') : page.index('<div class="k">Neural surrogate</div>')]


def test_hedging_card_caveat_is_the_reserve_and_the_mean_sentence_stays_in_the_body():
    card = _hedging_card(TEMPLATE.read_text(encoding="utf-8"))
    body, small = card.split("<small>")
    small = small.split("</small>")[0]
    assert small == "Simulated under the model itself, zero costs."
    assert "imulated under the model itself" not in body
    assert "{% if hedging:model_world.by_frequency.daily.pnl_mean_within_2se_of_zero %}Mean consistent with zero over " in body
    assert "{% else %}The mean, " in body and "is not consistent with zero.{% endif %}" in body
    assert card.count("<small>") == 1


@IN_REFRESH_STAGING
@pytest.mark.parametrize("within, sentence", [(True, "Mean consistent with zero over "), (False, "is not consistent with zero.")])
def test_hedging_card_renders_the_caveat_as_the_small_and_the_mean_sentence_before_it(render_with, within, sentence):
    page = sg.unmark(render_with([("hedging", HEDGE_MEAN_OK, to(within))]))
    body, small = _hedging_card(page).split("<small>")
    assert small.startswith("Simulated under the model itself, zero costs.</small>")
    assert sentence in body and "Simulated under" not in body


def test_every_anchor_the_page_links_to_exists():
    html = TEMPLATE.read_text(encoding="utf-8")
    anchors = set(re.findall(r'href="#([^"]+)"', html))
    assert {"pricing", "risk", "method", "repricing"} <= anchors and "life" not in anchors
    assert anchors <= set(re.findall(r'\bid="([^"]+)"', html))


def test_the_template_styles_through_classes_only():
    assert not re.search(r"\sstyle\s*=|<style\b", TEMPLATE.read_text(encoding="utf-8"), re.IGNORECASE)


def test_outcome_table_shows_at_every_width_and_is_read_aloud():
    # the table carries the standard error of every model probability, which the charts show only in tooltips
    html = TEMPLATE.read_text(encoding="utf-8")
    assert '<table class="end-table">' in html
    css = (STATIC / "site.css").read_text(encoding="utf-8")
    assert not [sel for sel, body in re.findall(r"([^{};]+)\{([^{}]*)\}", css)
                if ".end-table" in sel and re.search(r"display\s*:\s*none", body)]


@IN_REFRESH_STAGING
def test_labels_of_the_ending_bar_are_hidden_from_screen_readers():
    svg = sc.CHARTS["ending-model"](sa.AllowlistedMetrics(METRICS, sa.load_allowlist()), lambda v, f, a, label: html.escape(rd.format_value(v, f, a)))
    assert '<g class="lbls" aria-hidden="true">' in svg


def test_public_readme_says_what_the_page_is_with_its_link_and_date_and_nothing_private():
    lines = README.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "<!-- target: site/dist/README.md -->"
    assert "@@BASE_URL@@" in lines  # alone on its line: a draft build drops the lines that hold it
    text = "\n".join(lines[1:])
    assert "Data as of {{pricing:valuation_date|date:long}}" in text
    assert not sg.BANNED_WORDS.search(text) and not re.search(r"/(?:Users|private)/|results/|scripts/|docs/|\.json\b|github\.com", text)


def test_public_readme_ends_with_the_trademark_and_source_paragraphs_and_names_no_yahoo():
    text = README.read_text(encoding="utf-8")
    paragraphs = [p.strip() for p in text.split("\n\n")]
    assert paragraphs[-2:] == [FOOTER_TRADEMARKS, FOOTER_SOURCES]
    assert paragraphs[-3].startswith("Illustrative, non-binding, hypothetical product") and paragraphs[-3].endswith("without a licence from its administrator.")
    assert "Yahoo" not in text and "Financial instruments based on the STOXX® indices" not in text


def test_the_site_publishes_nothing_derived_from_the_history_of_the_index():
    # the terms of the data providers rule out any statistic of the STOXX or Yahoo closes or of VSTOXX
    allow = sa.load_allowlist()
    assert "backtest" not in allow and "priips" not in allow
    assert [path for paths in allow.values() for path in paths if "covid_2020_like" in path] == []
    for template in (TEMPLATE, README):
        text = template.read_text(encoding="utf-8")
        assert not re.search(r"\b(?:backtest|priips):", text) and "covid_2020_like" not in text, template.name
    assert not {"2020-like", "2020 vol shift", "5-year window"} & sg.ALLOWED_LITERALS


@IN_REFRESH_STAGING
def test_public_readme_renders_with_every_number_traced_and_nothing_forbidden():
    text = rd.render_template(README, sa.AllowlistedMetrics(METRICS, sa.load_allowlist()), ROOT, mark=lambda t, label: sg.mark(t)).text
    body = text.removeprefix(rd.banner(README.relative_to(ROOT).as_posix()))
    assert body != text and sg.untraced_numbers(body) == [] and sg.find_forbidden(sg.unmark(body)) == []


# Contrast, wording and markup
WCAG_AA = 4.5  # least contrast of normal-size text (WCAG 2.x, success criterion 1.4.3)
CSS_RULE = re.compile(r"([^{}]+)\{([^{}]*)\}")
CSS_TOKEN = re.compile(r"(--[\w-]+)\s*:\s*([^;]+)")
LIGHT_ROOT = re.compile(r"(?<![\w-]):root\s*\{([^{}]*)\}")
DARK_ROOT = re.compile(r"@media\s*\(prefers-color-scheme:\s*dark\)\s*\{\s*:root\s*\{([^{}]*)\}")
TEXT_COLOUR = re.compile(r"(?<![-\w])color\s*:\s*var\((--[\w-]+)\)")
FILL_COLOUR = re.compile(r"(?<![-\w])fill\s*:\s*var\((--[\w-]+)\)")
# A rule on the text of a chart: the element itself or one of the text classes of scripts/site_charts.py; its fill is a text colour.
CHART_TEXT_RULE = re.compile(r"svg\.chart\s+(?:text\b|\.(?:" + "|".join(sc.TEXT_SIZE) + r")\b)")
# The backgrounds text sits on: the page, the cards and panels, the raised strip of the term sheet.
TEXT_BACKGROUNDS = ("--bg", "--surface", "--raise")
SURROGATE_CARD = re.compile(r'<div class="k">Neural surrogate</div>.*?</p>', re.DOTALL)
PRICING_TAKE = re.compile(r'<p class="take">Flat Black-Scholes.*?</p>', re.DOTALL)
END_FOOT = re.compile(r'<div class="end-foot">\s*<p>(.*?)</p>', re.DOTALL)
ROUNDING = " Each probability is rounded on its own, so rows may not add up."


def _hex_luminance(colour: str) -> float:
    """Relative luminance of a #RRGGBB colour (WCAG 2.x)."""
    assert re.fullmatch(r"#[0-9A-Fa-f]{6}", colour), colour
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(a: str, b: str) -> float:
    """WCAG contrast ratio of two #RRGGBB colours, from 1 to 21."""
    hi, lo = sorted((_hex_luminance(a), _hex_luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def blend(colour: str, background: str, alpha: float) -> str:
    """The #RRGGBB colour seen when `colour` is drawn at opacity `alpha` over `background`."""
    return "#" + "".join(f"{round(int(colour[i : i + 2], 16) * alpha + int(background[i : i + 2], 16) * (1 - alpha)):02X}" for i in (1, 3, 5))


def css_themes(css: str) -> dict[str, dict[str, str]]:
    """The custom properties of the light `:root` and of the dark one, which keeps the light value of a token it does not redefine."""
    light = {k: v.strip() for k, v in CSS_TOKEN.findall(LIGHT_ROOT.search(css).group(1))}
    dark = {**light, **{k: v.strip() for k, v in CSS_TOKEN.findall(DARK_ROOT.search(css).group(1))}}
    return {"light": light, "dark": dark}


def css_text_tokens(css: str) -> set[str]:
    """Every token the stylesheet uses as a text colour: `color` in any rule, `fill` in a rule on chart text."""
    found = set()
    for selector, body in CSS_RULE.findall(css):
        found |= set(TEXT_COLOUR.findall(body))
        if CHART_TEXT_RULE.search(selector):
            found |= set(FILL_COLOUR.findall(body))
    return found


def test_every_text_colour_reaches_wcag_aa_on_its_backgrounds_in_both_themes():
    css = (STATIC / "site.css").read_text(encoding="utf-8")
    themes, used = css_themes(css), css_text_tokens(css)
    assert {"--ink", "--ink-2", "--muted"} <= used and "--faint" not in used
    checked = used | {"--accent"}  # the accent stays readable as text, should a rule use it
    failures = [
        (theme, token, background, round(contrast_ratio(tokens[token], tokens[background]), 2))
        for theme, tokens in themes.items()
        for token in sorted(checked)
        for background in TEXT_BACKGROUNDS
        if contrast_ratio(tokens[token], tokens[background]) < WCAG_AA
    ]
    assert failures == []
    # the label of the first call is drawn in --on-accent on the accent bar (scripts/site_charts.py, ending bar)
    assert [theme for theme, t in themes.items() if contrast_ratio(t["--on-accent"], t["--accent"]) < WCAG_AA] == []


def test_values_printed_on_the_shaded_pieces_of_the_ending_bar_reach_wcag_aa_in_both_themes():
    """Every call after the first, and par, are the accent at a shade over the card, with their value printed in ink; the key
    squares of the outcome table repeat those shades."""
    css = (STATIC / "site.css").read_text(encoding="utf-8")
    shades = [sc.call_shade(j) for j in range(1, 4)] + [sc.PAR_SHADE]
    ratios = {(theme, shade): contrast_ratio(t["--ink"], blend(t["--accent"], t["--surface"], shade)) for theme, t in css_themes(css).items() for shade in shades}
    assert {key: round(ratio, 2) for key, ratio in ratios.items() if ratio < WCAG_AA} == {}
    keys = [css_rule(css, f".end-table tr:nth-child({j + 1}) .call .k")["opacity"] for j in range(1, 4)] + [css_rule(css, ".end-table .par .k")["opacity"]]
    assert [float(key) for key in keys] == shades


def test_no_text_is_set_in_the_faint_token_which_stays_for_lines():
    css = (STATIC / "site.css").read_text(encoding="utf-8")
    assert [selector.strip() for selector, body in CSS_RULE.findall(css)
            if "--faint" in TEXT_COLOUR.findall(body) or "--faint" in FILL_COLOUR.findall(body)] == []
    assert re.search(r"svg\.chart \.base\{stroke:var\(--faint\)", css)  # a stroke, not text
    source = (ROOT / "scripts" / "site_charts.py").read_text(encoding="utf-8")
    assert not re.search(r"fill\s*=\s*FAINT\b", source)


@IN_REFRESH_STAGING
def test_no_chart_writes_text_in_the_faint_token():
    metrics = sa.AllowlistedMetrics(METRICS, sa.load_allowlist())
    for name, chart in sc.CHARTS.items():
        svg = chart(metrics, lambda v, f, a, label: html.escape(rd.format_value(v, f, a)))
        texts = re.findall(r"<(?:text|tspan)\b([^>]*)>", svg)
        assert texts, name
        assert [attrs for attrs in texts if "--faint" in attrs] == [], name


@IN_REFRESH_STAGING
def test_pricing_take_closes_the_sum_with_the_three_signed_terms_of_the_attribution(rendered_page):
    take = PRICING_TAKE.search(sg.unmark(rendered_page)).group(0)
    att = json.loads((METRICS / "pricing.json").read_text(encoding="utf-8"))["flat_bs"]["skew_effect"]["attribution_of_the_coupon_difference"]
    keys = [key for _, key in sc.BRIDGE_STEPS]
    assert keys == ["put_as_borne", "redemption_timing", "annuity"]  # the order of the bridge chart
    terms = [(rd.format_value(att[k]["coupon_bp"], "num", "+0"), rd.format_value(att[k]["stderr_bp"], "num", "1")) for k in keys]
    se = '<span class="se">SE {}</span>'
    assert (f"Per unit of the flat-vol coupon annuity, the put moves the coupon by {terms[0][0]} bp {se.format(terms[0][1])} and the redemption "
            f"timing by {terms[1][0]} bp {se.format(terms[1][1])}; the change of that annuity moves it by {terms[2][0]} bp {se.format(terms[2][1])}, "
            "and local vol pays ") in take
    assert "Local volatility prices the down-and-in put, knocked in below " in take and "% of initial at maturity, on the low-strike wing of the smile." in take
    page = sg.unmark(rendered_page)
    assert not re.search(r"\d+% (?:put|floor)\b", page) and "which adds" not in page and "a put term of" not in page


@IN_REFRESH_STAGING
@pytest.mark.parametrize("put_bp, printed", [(50.0, "+50"), (-50.0, "-50")])
def test_pricing_take_prints_the_put_term_signed_whatever_its_sign(render_with, put_bp, printed):
    take = PRICING_TAKE.search(sg.unmark(render_with([("pricing", PUT, to(put_bp))]))).group(0)
    assert f"the put moves the coupon by {printed} bp " in take


def test_term_sheet_names_the_protection_level_a_barrier_and_nothing_calls_it_a_put_or_a_floor():
    text = TEMPLATE.read_text(encoding="utf-8")
    assert ('<div class="row"><dt>Protection barrier</dt><dd>{{pricing:spec.protection_barrier|pct:0}}, European, observed at maturity '
            "only<small>Below it, the full index loss</small></dd></div>") in text
    assert "<dt>Protection</dt>" not in text
    for template in (TEMPLATE, README):
        assert not re.search(r"protection_barrier\|pct:0\}\} (?:put|floor)|\bfloor\b", template.read_text(encoding="utf-8"), re.IGNORECASE), template.name
    labels = [name for name, _ in sc.LADDER_LEVELS] + [name for name, _ in sc.BRIDGE_STEPS]
    assert [label for label in labels if re.search(r"\d|floor", label, re.IGNORECASE)] == []


@IN_REFRESH_STAGING
def test_surrogate_card_names_the_matched_path_count_and_the_noise_adjusted_rmse(render_with):
    card = SURROGATE_CARD.search(sg.unmark(render_with([("surrogate", "speed.mc_matched_capped", to(False))]))).group(0)
    s = json.loads((METRICS / "surrogate.json").read_text(encoding="utf-8"))
    speed, price, f = s["speed"], s["accuracy_bp"]["all"]["price"], rd.format_value
    factor = f(speed["speedup"]["mc_matched_cpu_over_nn_single_cpu"], "num", "0")
    assert f'<div class="fig">{factor}<span class="u">× faster</span></div>' in card
    assert (f"{factor} times faster than the Monte Carlo pricer run on {f(speed['mc_matched_paths'], 'int')} paths, the path count at which "
            f"its test-set standard error equals the network's RMSE net of label noise, {f(price['rmse_noise_adjusted'], 'num', '1')} bp "
            f"({f(price['rmse'], 'num', '1')} bp before netting).") in card
    assert f"a Monte Carlo standard error of {f(speed['mc_100k_price_se_bp'], 'num', '1')} bp against the network's {f(price['rmse'], 'num', '1')} bp." in card
    assert ("Monte Carlo in float64, the reference pricer, against a float32 network; against a float32 Monte Carlo the factor is "
            f"{f(speed['speedup']['mc_matched_cpu_float32_over_nn_single_cpu'], 'num', '0')}.</small>") in card
    assert "at equal accuracy" not in card
    assert {"float64", "float32"} <= sg.ALLOWED_LITERALS  # type names, not results


@IN_REFRESH_STAGING
def test_method_take_qualifies_the_bias_standard_error_by_the_direct_check(rendered_page):
    cmp_ = json.loads((METRICS / "validation.json").read_text(encoding="utf-8"))["timestep_convergence"]["pricing_check_comparison"]
    page = sg.unmark(rendered_page)
    if cmp_["agree"]:
        assert LINEAR_DT not in page and "paths per grid.</p>" in page
        return
    z = rd.format_value(cmp_["z"], "num", "+1")
    where = f"{ABOVE_LINE if cmp_['z'] > 0 else BELOW_LINE} {z}"
    assert (f" paths per grid; {LINEAR_DT}, and the {cmp_['check_steps_per_year']}-step minus {cmp_['headline_steps_per_year']}-step gap "
            f"measured directly {where}.</p>") in page


@IN_REFRESH_STAGING
def test_crash_card_fine_print_gives_the_unit_the_side_and_the_notional(rendered_page):
    page = sg.unmark(rendered_page)
    risk = page[page.index('<section id="risk"') : page.index('<section id="method"')]
    notional = rd.format_value(json.loads((METRICS / "risk.json").read_text(encoding="utf-8"))["notional_eur"], "int")
    fine = (f'<p class="fine">Issuer P&amp;L in EUR per EUR {notional} of notes sold. Instantaneous repricing at inception: no rehedging '
            "path, funding or bid-offer.</p>")
    assert fine in risk and risk.index('<div class="scen">') < risk.index(fine)


@IN_REFRESH_STAGING
def test_model_risk_small_print_gives_the_failed_repricing_check_as_a_reason(rendered_page):
    passed = json.loads((METRICS / "model_risk.json").read_text(encoding="utf-8"))["leverage"]["repricing_check_v2"]["passed"]
    small = re.search(r"<small>eta is not identified by free data.*?</small>", sg.unmark(rendered_page)).group(0)
    assert (NOT_REPRICED in small) == (not passed)


@IN_REFRESH_STAGING
@pytest.mark.parametrize("below_fit", [0.0, 0.01], ids=["no-extrapolation", "extrapolation"])
def test_outcome_foot_ends_with_the_rounding_note(render_with, below_fit):
    foot = END_FOOT.search(sg.unmark(render_with([("pricing", BELOW_FIT, to(below_fit))]))).group(1)
    assert foot.endswith(ROUNDING) and foot.count(ROUNDING) == 1


class _EndTable(HTMLParser):
    """The rows of `<table class="end-table">`: (section, [[tag, attributes, text], ...] for each cell)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[tuple[str | None, list[list]]] = []
        self.inside, self.section, self.cell = False, None, None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "table" and "end-table" in (a.get("class") or "").split():
            self.inside = True
        elif not self.inside:
            return
        elif tag in ("thead", "tbody", "tfoot"):
            self.section = tag
        elif tag == "tr":
            self.rows.append((self.section, []))
        elif tag in ("th", "td"):
            self.cell = [tag, a, ""]
            self.rows[-1][1].append(self.cell)

    def handle_endtag(self, tag: str) -> None:
        if tag == "table":
            self.inside = False
        elif tag in ("th", "td"):
            self.cell = None

    def handle_data(self, data: str) -> None:
        if self.inside and self.cell is not None:
            self.cell[2] += data


@IN_REFRESH_STAGING
def test_outcome_table_is_a_table_with_one_row_header_and_one_value_per_outcome(rendered_page):
    parser = _EndTable()
    parser.feed(sg.unmark(rendered_page))
    head = [row for section, row in parser.rows if section == "thead"]
    body = [row for section, row in parser.rows if section == "tbody"]
    assert len(parser.rows) == len(head) + len(body)
    assert [[(tag, a.get("scope"), text.strip()) for tag, a, text in row] for row in head] == [[("th", "col", "Outcome"), ("th", "col", "Local-vol model")]]
    assert body and all([tag for tag, _, _ in row] == ["th", "td"] and row[0][1].get("scope") == "row" for row in body)
    pricing = json.loads((METRICS / "pricing.json").read_text(encoding="utf-8"))
    obs, maturity = pricing["decomposition"]["end_probability_by_observation"], pricing["spec"]["maturity_years"]
    expected = [("call", f"Called at year {rd.format_value(o['observation_year'], 'int')}") if o["observation_year"] < maturity else ("held", "Held to maturity")
                for o in obs]
    expected += [("par", "Par repaid at maturity"), ("loss", "Capital loss at maturity")]
    assert [(row[0][1].get("class"), row[0][2].strip()) for row in body] == expected
    values = [o["probability"] for o in obs] + [pricing["decomposition"]["maturity"][k] for k in ("p_full_redemption", "p_capital_loss")]
    assert [row[1][2].strip() for row in body] == [f"{rd.format_value(v['value'], 'pct', '1')}SE {rd.format_value(v['stderr'], 'pct', '2')}" for v in values]


def test_outcome_table_markup_and_style_carry_no_trace_of_the_two_column_divs():
    text = TEMPLATE.read_text(encoding="utf-8")
    table = text[text.index('<table class="end-table">') : text.index("</table>")]
    assert '<th scope="col">Outcome</th><th scope="col">Local-vol model</th>' in table and "<div" not in table
    assert table.count('<th scope="row" class="') == 4 and table.count("<td>") == 4  # the loop row (call or held), then par and loss
    css = (STATIC / "site.css").read_text(encoding="utf-8")
    assert not re.search(r"\.end-table\s*(?:>\s*div|\.names|\.vals|\.hd)", css)


# Key table and style of the outcome table
KEY_TABLE = ROOT / "site" / "key_table.json"
TEMPLATE_TAG = re.compile(r"\{%\s*(if|endif)\b.*?%\}|\{\{\s*([a-z_]+):([^|}\s]+)")


def printed_under(text: str, condition_key: str) -> set[tuple[str, str]]:
    """(file, key) of every placeholder printed inside an `{% if %}` block whose test reads `condition_key`, in any branch."""
    found = set()
    for start in re.finditer(r"\{%\s*if\b[^%]*" + re.escape(condition_key) + r"\b[^%]*%\}", text):
        depth = 1
        for tag in TEMPLATE_TAG.finditer(text, start.end()):
            if tag.group(1):
                depth += 1 if tag.group(1) == "if" else -1
                if depth == 0:
                    break
            else:
                found.add((tag.group(2), tag.group(3)))
    return found


def key_table_entries(name: str, key: str) -> list[dict]:
    """The entries of the key table for `name:key`, those with a `status` (withdrawn or replaced) left out."""
    table = json.loads(KEY_TABLE.read_text(encoding="utf-8"))
    return [e for e in table if e["file"] == f"{name}.json" and e["key"] == key and "status" not in e]


def css_rule(css: str, selector: str) -> dict[str, str]:
    """The declarations of the one rule of `css` whose selector list is exactly `selector`."""
    bodies = [body for sel, body in CSS_RULE.findall(css) if sel.strip() == selector]
    assert len(bodies) == 1, selector
    return {k.strip(): v.strip() for k, _, v in (d.partition(":") for d in bodies[0].split(";") if d.strip())}


@pytest.mark.parametrize("label, condition_key", [("C17", "surrogate:speed.mc_matched_capped"),
                                                   ("C19", "validation:timestep_convergence.pricing_check_comparison.agree")])
def test_key_table_gives_every_number_of_a_conditional_sentence_its_condition(label, condition_key):
    printed = printed_under(TEMPLATE.read_text(encoding="utf-8"), condition_key)
    assert printed
    missing = [f"{name}:{key}" for name, key in sorted(printed)
               if not any(label in [c.strip() for c in e.get("condition", "").split(",")] for e in key_table_entries(name, key))]
    assert missing == []


def test_key_table_names_both_places_the_raw_rmse_of_the_surrogate_is_printed():
    (entry,) = key_table_entries("surrogate", "accuracy_bp.all.price.rmse")
    assert entry["condition"] == "C16, C17"
    assert "before netting" in entry["text"] and "100k comparison" in entry["text"]


def test_outcome_table_cells_sit_as_the_two_column_grid_they_replace():
    """The table keeps the layout of the two-column grid: cells stretch to the row so a value stays on the first line of a
    wrapped label (below about 350 px), a 16 px border spacing breaks each row line between label and value as the grid's
    column gap does, and the margins cancel the outer border spacing so the cells span the card."""
    css = (STATIC / "site.css").read_text(encoding="utf-8")
    table, cells = css_rule(css, ".end-table"), css_rule(css, ".end-table th,.end-table td")
    assert cells["vertical-align"] == "top" and cells["border-bottom"] == "1px solid var(--line-2)"
    assert table["border-collapse"] == "separate" and table["border-spacing"] == "16px 0"
    assert table["width"] == "calc(100% + 32px)" and table["margin"] == "16px -16px 0"
    assert [sel.strip() for sel, body in CSS_RULE.findall(css) if ".end-table" in sel and "padding-left" in body] == []
    # The values are `td` cells in tabular figures. The column header keeps them too: Inter's `tnum` swaps the hyphen of
    # "Local-vol" (5.5 px for 7.8 px at 12 px).
    (tabular,) = [sel for sel, body in CSS_RULE.findall(css) if "tabular-nums" in body and "td" in sel.split(",")]
    assert ".end-table thead th+th" in tabular.split(",")


# Teacher models (section #teachers)
# The teachers the page shows, in the order of the table: one row of the template each. "regime" stays off the page (its
# parameters are estimated on the history of three stocks), and so does every history-based key of the anchors.
SHOWN_TEACHERS = ("bs", "merton", "heston", "bates", "cev")
# The row header and the "What it adds" text of each teacher: a row must print the label of the teacher whose numbers it shows.
ROW_LABELS = {
    "bs": ("Black-Scholes", "Reference: flat smile, Gaussian tails"),
    "merton": ("Merton jump-diffusion", "Market crashes, as jumps that hit the three stocks on the same dates"),
    "heston": ("Heston stochastic volatility", "One variance factor common to the three stocks, correlated with them"),
    "bates": ("Bates", "Both: the common variance factor and the common jumps"),
    "cev": ("CEV local volatility", "A volatility that rises as the stock falls, hence a skew"),
}
TEACHERS_SECTION = re.compile(r'<section id="teachers".*?</section>', re.DOTALL)
TEACHERS_FULL = "Richer models teach networks of their own; their coupon gaps to Black-Scholes are shown under two matching rules."
TEACHERS_WITHHELD = "no figure of them is published on this page"
FIFTH_TEACHER = "A fifth teacher, with a calm and a crisis regime estimated on past stock prices, is part of the project and is kept off this page."
BASE_WORST = 'comparison.scenarios[0].teachers.{}.worst_of_at_maturity'
AT_BOUND = "a fitted parameter that ends on a bound of its calibration is set by that bound, not by the quotes"


def _teachers_section(page: str) -> str:
    found = TEACHERS_SECTION.findall(sg.unmark(page))
    assert len(found) == 1
    return found[0]


class _TeachTable(HTMLParser):
    """The body rows of `<table class="teach-table">`: the text of each cell, row header first."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self.inside = self.body = False
        self.cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table" and "teach-table" in (dict(attrs).get("class") or "").split():
            self.inside = True
        elif self.inside and tag == "tbody":
            self.body = True
        elif self.body and tag == "tr":
            self.rows.append([])
        elif self.body and tag in ("th", "td"):
            self.cell = [""]
            self.rows[-1].append(self.cell)

    def handle_endtag(self, tag: str) -> None:
        if tag == "table":
            self.inside = self.body = False
        elif tag in ("th", "td"):
            self.cell = None

    def handle_data(self, data: str) -> None:
        if self.cell is not None:
            self.cell[0] += data


def _teach_rows(page: str) -> list[list[str]]:
    parser = _TeachTable()
    parser.feed(_teachers_section(page))
    return [[cell[0].strip() for cell in row] for row in parser.rows]


TEACHER_CASES = [
    Case("T1-full", [], TEACHERS_FULL, (TEACHERS_WITHHELD,)),
    Case("T1-teachers-not-full", [("teachers", "mode", to("smoke"))], TEACHERS_WITHHELD, (TEACHERS_FULL, "Same average variance", FIFTH_TEACHER)),
    Case("T1-anchors-quick", [("teacher_anchors", "mode", to("quick"))], TEACHERS_WITHHELD, (TEACHERS_FULL, "Same average variance")),
    Case("T1-other-anchors", [("teachers", "comparison.anchors_source.valuation_date", to("2026-10-22"))], TEACHERS_WITHHELD,
         (TEACHERS_FULL, "Same average variance")),
    Case("T2-coupon-null", [("teachers", "summary[1].fair_coupon_base", to(None))], "<td>not available</td>", ()),
    Case("T2-gap-se-null", [("teachers", "summary[2].coupon_gap_to_bs_base_atm_rule_se_bp", to(None))], '<span class="se">(SE not available)</span>', ()),
    Case("T2-rmse-null", [("teachers", "summary[0].price_rmse_noise_adjusted_all_bp", to(None))], "<td>not available</td>", ()),
    Case("T2-nothing-null", [], None, ("not available",)),
    # a positive gap prints its sign (every gap of the live metrics is negative: without this case the "+" of the formatter is untested)
    Case("T2-gap-positive", [("teachers", "summary[4].coupon_gap_to_bs_base_atm_rule_bp", to(12.34)), ("teachers", "summary[1].coupon_gap_to_bs_base_bp", to(12.34))], "+12.3", ()),
    Case("T3-same-level", [], None, ("@@WORST_OF_LEVEL@@",)),
    Case("T4-two-at-bounds", [("teacher_anchors", "eurex_fit.bates.calibration.at_bounds", to(["lam (upper)", "sigma_j (lower)"]))],
         f"{AT_BOUND}, as some parameters of the Bates fit are;", ("as one parameter of the Bates fit is",)),
    Case("T4-one-at-bound", [("teacher_anchors", "eurex_fit.bates.calibration.at_bounds", to(["lam (upper)"]))],
         f"{AT_BOUND}, as one parameter of the Bates fit is;", ("as some parameters of the Bates fit are",)),
    Case("T4-none-at-bound", [("teacher_anchors", "eurex_fit.bates.calibration.at_bounds", to([]))], f"{AT_BOUND};", ("of the Bates fit is", "of the Bates fit are")),
    Case("T3-other-level", [("teachers", f"{BASE_WORST.format('heston')}.levels[1]", to(0.15))], "@@WORST_OF_LEVEL@@", ()),
]


@IN_REFRESH_STAGING
@pytest.mark.parametrize("case", TEACHER_CASES, ids=lambda c: c.id)
def test_teachers_section_follows_the_metrics(case, render_with):
    section = _teachers_section(render_with(case.changes))
    assert case.expected is None or case.expected in section
    assert [f for f in case.forbidden if f in section] == []


@IN_REFRESH_STAGING
def test_teachers_section_prints_no_figure_when_the_files_are_not_full(render_with):
    section = _teachers_section(render_with([("teachers", "mode", to("smoke"))]))
    assert not re.search(r"\d", re.sub(r"<[^>]*>", "", section)) and '<h2 id="teachers-h">' in section and "<table" not in section


@IN_REFRESH_STAGING
def test_teachers_table_shows_one_row_per_shown_teacher_with_the_figures_of_the_metrics(rendered_page):
    t = json.loads((METRICS / "teachers.json").read_text(encoding="utf-8"))
    summary = {row["teacher"]: row for row in t["summary"]}
    (base,) = [s for s in t["comparison"]["scenarios"] if s["name"] == "base"]
    f = rd.format_value
    expected = []
    for name in SHOWN_TEACHERS:
        row, worst = summary[name], base["teachers"][name]["worst_of_at_maturity"]
        assert worst["levels"][1] == 0.1
        cells = [f(row["price_rmse_noise_adjusted_all_bp"], "num", "1")]
        for suffix in ("", "_atm_rule"):
            cells.append(f"{f(row['fair_coupon_base' + suffix], 'pct', '2')}({f(row['fair_coupon_base' + suffix + '_se'], 'bp', '1')})")
            gap, se = row[f"coupon_gap_to_bs_base{suffix}_bp"], row[f"coupon_gap_to_bs_base{suffix}_se_bp"]
            cells.append("reference" if name == "bs" else f"{f(gap, 'num', '+1')}({f(se, 'num', '1')})")
        cells.append(f"{f(worst['probability_below'][1], 'pct', '2')}({f(worst['probability_below_se_total'][1], 'vp', '3')})")
        expected.append(cells)
    rows = _teach_rows(rendered_page)
    assert [row[2:] for row in rows] == expected
    assert [len(row) for row in rows] == [8] * len(SHOWN_TEACHERS) and rows[0][0] == "Black-Scholes"
    section = _teachers_section(rendered_page)
    assert f"Worst stock below {f(0.1, 'pct', '0')} at maturity" in section
    assert [tuple(row[:2]) for row in rows] == [ROW_LABELS[t] for t in SHOWN_TEACHERS]


@IN_REFRESH_STAGING
def test_teachers_take_quotes_the_eurex_fit_and_the_base_scenario_of_the_metrics(rendered_page):
    a = json.loads((METRICS / "teacher_anchors.json").read_text(encoding="utf-8"))
    t = json.loads((METRICS / "teachers.json").read_text(encoding="utf-8"))
    rmse, f = a["eurex_fit"]["rmse_vol_points"], rd.format_value
    section = _teachers_section(rendered_page)
    assert (f"Eurex index-option settlements of {f(a['valuation_date'], 'date', 'long')}: over {f(a['eurex_fit']['quotes']['n_quotes'], 'int')} "
            f"of those quotes, the implied volatility of flat Black-Scholes misses by {f(rmse['bs_flat']['overall'], 'num', '2')} vol points (RMSE), "
            f"that of Merton by {f(rmse['merton']['overall'], 'num', '2')}, Heston by {f(rmse['heston']['overall'], 'num', '2')} and Bates by "
            f"{f(rmse['bates']['overall'], 'num', '2')}; the CEV model is anchored on the calibrated surface instead, not fitted to these quotes.") in section
    (base,) = [s["bs"] for s in t["comparison"]["scenarios"] if s["name"] == "base"]
    assert (f"volatility {f(base['sigma'], 'pct', '0')}, correlation {f(base['rho'], 'num', '2')}, rate {f(base['rate'], 'pct', '1')}, "
            f"dividend yield {f(base['div'], 'pct', '1')}, protection barrier {f(base['barrier'], 'pct', '0')} and maturity {f(base['maturity'], 'int')} years") in section
    assert "same average variance of the returns as Black-Scholes" in section and "same at-the-money implied volatility at maturity" in section
    assert "A gap depends on what is held equal, which is why both are shown." in section and FIFTH_TEACHER in section
    assert f"the coupon that sets the model value at {f(t['comparison']['target_price'], 'pct', '0')} of notional" in section


@IN_REFRESH_STAGING
def test_teachers_section_has_every_number_traced_and_nothing_forbidden(rendered_page):
    marked = TEACHERS_SECTION.search(rendered_page).group(0)
    assert sg.untraced_numbers(marked) == [] and sg.find_forbidden(sg.unmark(marked)) == []


def test_teachers_section_stands_just_before_the_toolkit_with_its_id_and_a_scroll_frame():
    text = TEMPLATE.read_text(encoding="utf-8")
    start, toolkit = text.index('<section id="teachers" class="panel" aria-labelledby="teachers-h">'), text.index('<section aria-labelledby="tk-h">')
    assert start < toolkit and text[start:toolkit].rstrip().endswith("</section>")
    assert text.count('id="teachers"') == 1 and text.count('id="teachers-h"') == 2  # one heading per branch of the condition
    assert '<div class="teach-scroll" tabindex="0" role="group" aria-label="' in text[start:toolkit]
    css = (STATIC / "site.css").read_text(encoding="utf-8")
    assert css_rule(css, ".teach-scroll")["overflow-x"] == "auto"
    assert ".teach-scroll:focus-visible" in css
    assert css_rule(css, ".teach-table .se")["font-size"] == "11px"  # 13px x .78em would print a standard error at 10px
    section = text[start:toolkit]
    assert 'scope="colgroup"' not in section or "<colgroup" in section  # a colgroup scope needs a <colgroup> to cover


def test_the_teachers_shown_are_the_rows_of_the_template_and_the_allowlist_holds_nothing_of_regime():
    text = TEMPLATE.read_text(encoding="utf-8")
    section = text[text.index('<section id="teachers"') : text.index('<section aria-labelledby="tk-h">')]
    rows = re.findall(r"^\s*<tr><th scope=\"row\">.*$", section, re.MULTILINE)
    assert [sorted(set(re.findall(r'summary\[teacher="(\w+)"\]', row))) for row in rows] == [[t] for t in SHOWN_TEACHERS]
    for name, row in zip(SHOWN_TEACHERS, rows, strict=True):
        label, adds = ROW_LABELS[name]
        assert f'<th scope="row">{label}</th><td class="adds">{adds}</td>' in row, name
    assert set(re.findall(r'teachers\.(\w+)\.worst_of_at_maturity', section)) == set(SHOWN_TEACHERS)
    allow = sa.load_allowlist()
    assert not [p for paths in allow.values() for p in paths if "regime" in p or "tail_statistics" in p]
    assert not [p for p in allow["teacher_anchors"] if not p.startswith(("eurex_fit.", "valuation_date", "mode"))]
    assert not [p for p in allow["teachers"] if "[*]" in p]  # a wildcard over summary or the scenarios would reach regime
    assert "regime" not in section.replace(FIFTH_TEACHER, "") and "history" not in section.lower()


@IN_REFRESH_STAGING
def test_the_allowlisted_summary_rows_are_the_shown_teachers_in_the_live_metrics():
    summary = json.loads((METRICS / "teachers.json").read_text(encoding="utf-8"))["summary"]
    indices = {int(m) for p in sa.load_allowlist()["teachers"] for m in re.findall(r"^summary\[(\d+)\]", p)}
    assert sorted(summary[i]["teacher"] for i in indices) == sorted(SHOWN_TEACHERS)


@IN_REFRESH_STAGING
def test_no_number_label_or_stock_of_the_regime_teacher_reaches_the_page(rendered_page):
    a = json.loads((METRICS / "teacher_anchors.json").read_text(encoding="utf-8"))
    t = json.loads((METRICS / "teachers.json").read_text(encoding="utf-8"))
    page = sg.unmark(rendered_page)
    names = [*a["regimes"]["basket"], *(n for n in a["tail_statistics"].get("names", []) if isinstance(n, str))]
    assert names and [n for n in names if n in page] == []
    (regime,) = [row for row in t["summary"] if row["teacher"] == "regime"]
    assert regime["label"] not in page
    labels = []
    rd.render_template(TEMPLATE, sa.AllowlistedMetrics(METRICS, sa.load_allowlist()), ROOT, target_suffix=".html",
                       mark=lambda text, label: labels.append(label) or text)
    assert [lab for lab in labels if "regime" in lab or lab.startswith("teachers:summary[5]")] == []
    assert any(lab.startswith("teachers:summary[") for lab in labels)


@IN_REFRESH_STAGING
def test_every_key_the_teachers_section_reads_is_allowlisted_and_in_the_key_table_under_condition_t1():
    text = TEMPLATE.read_text(encoding="utf-8")
    section = text[text.index('<section id="teachers"') : text.index('<section aria-labelledby="tk-h">')]
    summary = json.loads((METRICS / "teachers.json").read_text(encoding="utf-8"))["summary"]
    scenarios = json.loads((METRICS / "teachers.json").read_text(encoding="utf-8"))["comparison"]["scenarios"]
    index = {row["teacher"]: i for i, row in enumerate(summary)}

    def allow_path(path: str) -> str:
        path = re.sub(r'summary\[teacher="(\w+)"\]', lambda m: f"summary[{index[m.group(1)]}]", path)
        return re.sub(r'scenarios\[name="(\w+)"\]', lambda m: f"scenarios[{[s['name'] for s in scenarios].index(m.group(1))}]", path)

    refs = set(re.findall(r'\b(teachers|teacher_anchors):([\w.\[\]="]+)', section))
    assert refs
    allow, table = sa.load_allowlist(), json.loads(KEY_TABLE.read_text(encoding="utf-8"))
    missing = []
    for name, path in sorted(refs):
        key = allow_path(path)
        if key not in allow[name] and f"{key}[*]" in allow[name]:
            key += "[*]"  # a list read whole, through |len in a condition, is allowlisted element by element
        entries = [e for e in table if e["file"] == f"{name}.json" and key in (e["key"], e["se"]) and "status" not in e]
        if key not in allow[name] or not any(e.get("condition", "").startswith("T1") for e in entries):
            missing.append(f"{name}:{key}")
    assert missing == []
