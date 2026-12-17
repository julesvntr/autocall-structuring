"""Streamlit app tests (streamlit.testing.v1.AppTest: the script runs without a browser)."""

import dataclasses
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import assert_json_close
from streamlit.testing.v1 import AppTest

from autocall import refresh_contract, runlock
from autocall.analysis.config import BASE_SPEC, TARGET_PRICE
from autocall.analysis.pricer import DEFAULT_BUMPS, PricingSettings, greeks
from autocall.analysis.pricing import round_down_coupon
from autocall.analysis.risk import fesx_contracts as risk_fesx_contracts
from autocall.analysis.sensitivity import realised_stats, window_start
from autocall.backtest import load_sx5e_history, run_backtest
from autocall.market import load_market
from autocall.market.snapshot import PROCESSED_PATH, fit_rmse_vol_points, list_record_kinds
from autocall.mc import price_note, simulate_black_scholes
from autocall.product import AutocallSpec, cashflow_components, mc_estimate
from autocall.results import METRICS, RESULTS  # follow AUTOCALL_RESULTS_DIR: the app and these tests read the same files

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"
sys.path.insert(0, str(ROOT / "app"))
import charts  # noqa: E402  (app/charts.py)
import sections  # noqa: E402  (app/sections.py)
import state  # noqa: E402  (app/state.py)

REF_SEED, REF_STEPS = int(state.REFERENCE_MC["seed"]), int(state.REFERENCE_MC["steps_per_year"])
DEFAULT_BATCH_SIZE = state.DEFAULT_BATCH_SIZE

pytestmark = pytest.mark.skipif(not PROCESSED_PATH.exists(), reason="processed market file missing: run scripts/calibrate_market.py")
TIMEOUT = 180
FAST_PATHS = 50_000


def in_gate() -> bool:
    """True in the weekly refresh run (AUTOCALL_REFRESH_GATE=1, future date, staged metrics): a wall-clock time or a sign that depends on the market is not asserted there."""
    return os.environ.get("AUTOCALL_REFRESH_GATE") == "1"


def quiet_machine() -> bool:
    """False in the refresh run and on a GitHub runner, whose shared cores are slower and vary from one run to the next: a wall-clock time is asserted on a quiet machine only."""
    return not in_gate() and not os.environ.get("GITHUB_ACTIONS")


def test_wall_clock_bounds_are_asserted_on_a_quiet_machine_only(monkeypatch):
    monkeypatch.delenv("AUTOCALL_REFRESH_GATE", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    assert quiet_machine()
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert not quiet_machine()
    monkeypatch.delenv("GITHUB_ACTIONS")
    monkeypatch.setenv("AUTOCALL_REFRESH_GATE", "1")
    assert not quiet_machine()


def basket_caption(at: AppTest) -> str:
    """The sidebar caption that describes the worst-of inputs (the sidebar also carries the first callable date)."""
    found = [c.value for c in at.sidebar.caption if c.value.startswith("Volatilities:")]
    assert found, f"no worst-of caption in {[c.value[:40] for c in at.sidebar.caption]}"
    return found[0]


def launch() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()


def worst_of_app(**widgets) -> AppTest:
    """Worst-of with the smallest path count of the selector, plus further widget values by key."""
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT)
    at.run()
    at.radio(key="underlying").set_value("worstof")
    at.select_slider(key="n_paths").set_value(FAST_PATHS)
    for key, value in widgets.items():
        (at.slider if key in ("maturity", "protection") else at.number_input)(key=key).set_value(value)
    return at.run()


def tab(at: AppTest, name: str):
    """The tab of that name."""
    return at.tabs[sections.TABS.index(name)]


def metric(at: AppTest, prefix: str) -> str:
    found = [m.value for m in at.metric if m.label.startswith(prefix)]
    assert found, f"no metric starting with {prefix!r}: {[m.label for m in at.metric]}"
    return found[0]


def percent(text: str) -> float:
    return float(text.replace("%", "").replace(",", "")) / 100.0


def solved_coupon(at: AppTest) -> float:
    """Coupon solved by this page's own Monte Carlo: the headline, or 'Live re-run on this page' next to the published quote."""
    labels = [m.label for m in at.metric]
    return percent(metric(at, "Live re-run" if any(label.startswith("Live re-run") for label in labels) else "Solved coupon"))


def warning_with(at: AppTest, text: str) -> str:
    found = [w.value for w in at.warning if text in w.value]
    assert found, f"no warning containing {text!r}: {[w.value[:80] for w in at.warning]}"
    return found[0]


def detail_with(at: AppTest, text: str) -> str:
    """Text of the worst-of expander 'Where the volatilities and the correlation come from' (the detail behind the warning)."""
    found = [m.value for e in at.expander if e.label.startswith("Where the volatilities") for m in e.markdown if text in m.value]
    assert found, f"no worst-of detail containing {text!r}"
    return found[0]


def words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def visible_text(node, strict: bool = False) -> list[str]:
    """Texts shown in `node` outside expanders: every string value (markdown, captions, metrics' values, warnings, a radio's
    selected option), and with `strict` also the labels of metrics and widgets and the cells of tables."""
    out = []
    for child in node.children.values():
        if type(child).__name__ == "Expander":
            continue
        value = getattr(child, "value", None)
        if isinstance(value, str):
            out.append(value)
        elif strict and isinstance(value, pd.DataFrame):
            out.append(" ".join(map(str, [*value.columns, *value.to_numpy().ravel()])))
        label = getattr(child, "label", None)
        if strict and isinstance(label, str) and type(child).__name__ != "Tab":
            out.append(label)
        if hasattr(child, "children"):
            out += visible_text(child, strict)
    return out


def basket_inputs(at: AppTest) -> tuple[list[float], float]:
    return [at.number_input(key=f"vol_{i}").value for i in range(3)], at.number_input(key="corr").value


def realised(window: str) -> dict:
    """The page's realised `window` (`state.realised_basket`), cut at the date of the snapshot it prices (`snapshot_date`)."""
    return state.realised_basket(window, snapshot_date())


def window_inputs(window: str) -> tuple[list[float], float]:
    """Widget values a realised window loads: vols in % to 0.1 point, correlation to 0.01."""
    est = realised(window)
    return [round(100 * v, 1) for v in est["vols"]], round(est["corr"], 2)


def table_with(at: AppTest, statistic: str):
    for t in at.table:
        frame = t.value
        if "Statistic" in frame.columns and statistic in frame["Statistic"].tolist():
            return frame
    raise AssertionError(f"no table with a {statistic!r} row")


def test_index_note_renders_with_base_defaults():
    at = launch()
    assert not at.exception
    assert at.radio(key="underlying").value == "index"
    assert at.slider(key="maturity").value == BASE_SPEC.maturity_years
    assert at.slider(key="protection").value == round(100 * BASE_SPEC.protection_barrier)
    assert at.slider(key="target_price").value == pytest.approx(98.0)
    assert at.slider(key="target_price").label.startswith("Target model value")  # issued at par: 98% is the model value, not the issue price
    assert at.select_slider(key="n_paths").value == 100_000
    assert [t.label for t in at.tabs] == ["Pricing", "Compare", "History", "Risk", "Market", "Surrogate"]
    assert "About this tool" in [e.label for e in at.expander]
    assert 0.0 < solved_coupon(at) < 1.0  # a coupon, not a value to pin: the market moves every week
    assert not any("not implied" in w.value for w in at.warning)  # the correlation warning is worst-of only
    assert "open_correlation_curve" not in {b.key for b in at.button}


def test_pricing_tab_reports_price_decomposition_and_life():
    at = launch()
    rows = [t.value for t in at.table if "Component" in t.value.columns][0]
    assert len(rows) == 4 and rows["Standard error"].str.contains("pt|0\\.").all()
    price = percent(rows.set_index("Component").loc["Price", "Value"])
    assert abs(price - 0.98) < 0.004  # quoted coupon is the solved one rounded down: price within MC noise of the target
    assert 1.0 < float(metric(at, "Expected life")) < 5.0
    assert 0.0 < percent(metric(at, "Probability of a capital loss")) < 0.5
    captions = " ".join(c.value for c in at.caption)
    assert "Standard error" in captions and "Reference" in captions


def test_reference_caption_when_pricing_json_is_missing(monkeypatch):
    monkeypatch.setattr(state, "reference_pricing", lambda: None)
    at = launch()
    assert not at.exception
    assert any("Reference pricing not yet generated" in c.value for c in at.caption)


def reference_captions(at: AppTest) -> list[str]:
    return [c.value for c in at.caption if c.value.startswith("Reference")]


@pytest.mark.parametrize(
    ("patch", "expected"),
    [
        ({"coupon_solved": None}, "Reference pricing not available: results/metrics/pricing.json has no numeric coupon_solved."),
        ({"spec": "not a dict"}, "not recorded in a readable form"),
        ({"coupon_solved_stderr": None}, "(standard error not recorded)"),
        ({"valuation_date": None}, "Its valuation date is not recorded"),
    ],
)
def test_reference_caption_survives_a_malformed_pricing_json(monkeypatch, patch, expected):
    real = state.reference_pricing()
    if real is None:
        pytest.skip("results/metrics/pricing.json missing: run scripts/run_pricing.py")
    monkeypatch.setattr(state, "reference_pricing", lambda: {**real, **patch})
    at = launch()
    assert not at.exception
    assert [t.label for t in at.tabs] == sections.TABS  # the later tabs still render
    captions = reference_captions(at)
    assert captions and expected in captions[0]
    if "coupon_solved_stderr" in patch:
        assert "combined s.e." not in captions[0]  # a missing reference s.e. is not treated as zero


def test_reference_of_another_valuation_date_is_not_compared(monkeypatch):
    real = state.reference_pricing()
    if real is None:
        pytest.skip("results/metrics/pricing.json missing: run scripts/run_pricing.py")
    monkeypatch.setattr(state, "reference_pricing", lambda: {**real, "valuation_date": "2000-01-03"})
    at = launch()
    caption = reference_captions(at)[0]
    assert "valuation date 2000-01-03" in caption and "not compared" in caption and "Difference with this run" not in caption
    assert not any("The reference run quotes" in c.value for c in at.caption)  # the rounding note quotes only a comparable reference


def test_paths_nested_in_reference_needs_the_same_seed_grid_layout_and_no_more_paths():
    ref = {"seed": REF_SEED, "n_paths": 4_000_000, "steps_per_year": REF_STEPS, "antithetic": True, "batch_size": DEFAULT_BATCH_SIZE}
    assert state.paths_nested_in_reference(100_000, REF_SEED, ref)
    assert state.paths_nested_in_reference(4_000_000, REF_SEED, ref)
    assert not state.paths_nested_in_reference(8_000_000, REF_SEED, ref)  # more paths than the reference
    assert not state.paths_nested_in_reference(100_000, REF_SEED + 1, ref)
    for key, value in (("steps_per_year", 52), ("antithetic", None), ("batch_size", 10_000), ("n_paths", None), ("seed", None)):
        assert not state.paths_nested_in_reference(100_000, REF_SEED, {**ref, key: value}), key


def test_paths_nested_in_reference_holds_on_the_engine():
    """The claim behind the nested standard error: a smaller run on the same seed draws a subset of the larger run's paths."""
    market = load_market()
    small = state.simulate_perf(market, BASE_SPEC, "local_vol", mc=state.mc_settings(2_000, REF_SEED) | {"batch_size": 1_000})
    large = state.simulate_perf(market, BASE_SPEC, "local_vol", mc=state.mc_settings(4_000, REF_SEED) | {"batch_size": 1_000})
    assert np.array_equal(small[:1_000], large[:1_000]) and np.array_equal(small[1_000:], large[2_000:3_000])  # originals, then twins


@pytest.mark.parametrize(("seed_shift", "expected", "absent"), [(0, "s.e. of the difference", "combined s.e."), (1, "independent paths", "subset")])
def test_reference_difference_uses_the_standard_error_of_how_the_paths_relate(monkeypatch, seed_shift, expected, absent):
    real = state.reference_pricing()
    if real is None:
        pytest.skip("results/metrics/pricing.json missing: run scripts/run_pricing.py")
    mc = {k: v for k, v in real.get("mc", {}).items() if k != "batch_size"}
    mc.update(seed=REF_SEED + seed_shift, n_paths=4_000_000, steps_per_year=REF_STEPS, antithetic=True)
    monkeypatch.setattr(state, "reference_pricing", lambda: {**real, "mc": mc})
    caption = reference_captions(launch())[0]
    if "Difference with this run" not in caption:
        pytest.skip(f"the published reference is not comparable with the page's snapshot and terms: {caption}")
    assert expected in caption and absent not in caption


def test_flat_black_scholes_comparison_is_shown_for_the_index():
    at = launch()
    diff = metric(at, "Difference (local vol minus flat)")
    assert diff.endswith("bp")
    se_bp = float(re.search(r"Standard error ([\d.]+) bp \(independent paths\)", " ".join(c.value for c in at.caption)).group(1))
    why = [m.value for m in at.markdown if m.value.startswith("Flat Black-Scholes reads") or m.value.startswith("The difference is not resolved")]
    assert why
    if abs(float(diff.removesuffix(" bp"))) > 2.0 * se_bp:  # the sign is claimed, and checked, only when the gap is resolved
        if not in_gate():  # which way the smile moves this structure's coupon is a fact about the market of the day, not about the code
            assert percent(metric(at, "Flat Black-Scholes coupon")) < solved_coupon(at)  # the skew raises the coupon of this structure
        assert "not resolved" not in why[0] and ("at the money forward" in why[0] or "net effect of the smile" in why[0])
    else:
        assert "not resolved" in why[0]
    # market.quotes are the quotes kept by the calibration filter, not every strike Eurex settles
    tail = [c.value for c in at.caption if "of the initial level" in c.value]
    assert tail and "the lowest strike kept in the fit" in tail[0] and "quote filter" in tail[0]


def test_rounding_of_the_live_coupon_is_flagged_when_not_resolved():
    at = launch()
    at.slider(key="protection").set_value(50).run()  # off the base note: the coupon is solved on this page and rounded down
    assert not at.exception
    # 100,000 paths give a coupon s.e. of a few bp: +/- 2 s.e. is wider than the 5 bp step, so the rounding is never resolved there
    notes = [c.value for c in at.caption if c.value.startswith("Rounding not resolved at 100,000 paths")]
    assert notes and "another seed could quote from" in notes[0]


def test_negative_coupon_has_positive_standard_errors_and_no_greeks():
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
    at.select_slider(key="n_paths").set_value(FAST_PATHS)
    at.slider(key="target_price").set_value(90.0)
    at.slider(key="maturity").set_value(2)
    at.run()
    assert not at.exception
    if solved_coupon(at) >= 0.0:
        pytest.skip("the solved coupon of this note is not negative on this snapshot")
    rows = [t.value for t in at.table if "Component" in t.value.columns][0]
    assert not rows["Standard error"].str.startswith("-").any()
    assert any("need a non-negative coupon" in w.value for w in tab(at, "Risk").warning)
    assert "risk_run" not in {b.key for b in at.button}


def test_worst_of_renders_with_reduced_paths_and_pays_more_than_the_index():
    index = solved_coupon(launch())
    at = worst_of_app()
    assert not at.exception
    assert at.radio(key="underlying").value == "worstof"
    coupon = solved_coupon(at)
    assert 0.0 < coupon < 10.0
    if not in_gate():  # low correlation and realised vols: richer than the index note on the snapshot of the day; not a fact to pin on every future date
        assert coupon > index
    assert {"vol_0", "vol_1", "vol_2", "corr", "rate", "div"} <= {w.key for w in at.number_input}
    assert not any("Flat Black-Scholes" in m.label for m in at.metric)


def test_history_tab_shows_launch_count_and_irr_statistics():
    at = launch()
    launches = table_with(at, "Launches")
    n = int(launches.set_index("Statistic").loc["Launches", "Value"].replace(",", ""))
    expected = len(run_backtest(load_sx5e_history(), BASE_SPEC, 0.07, "2000-01-03"))
    assert n == expected > 5000
    irr = table_with(at, "5th percentile")
    assert {"Mean", "Median", "95th percentile", "Share of launches below 0%"} <= set(irr["Statistic"])
    outcomes = table_with(at, "Matured with a capital loss")
    assert percent(outcomes.set_index("Statistic").loc["Matured with a capital loss", "Value"]) < 0.5
    assert any("independent" in i.value and "survivorship" in i.value for i in at.info)


def test_switching_memory_off_increases_the_solved_coupon():
    at = launch()
    with_memory = solved_coupon(at)
    at.toggle(key="memory").set_value(False).run()
    assert not at.exception
    assert solved_coupon(at) > with_memory


def test_changing_the_coupon_or_the_barriers_does_not_resimulate(monkeypatch):
    calls = []
    real = state.simulate_perf
    monkeypatch.setattr(state, "simulate_perf", lambda *a, **k: calls.append(1) or real(*a, **k))
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
    calls.clear()
    at.number_input(key="seed").set_value(31415).run()  # a seed no other test uses: cold cache
    assert len(calls) == 2  # local-vol paths and flat Black-Scholes paths, once each
    at.radio(key="coupon_mode").set_value("Custom").run()
    at.number_input(key="coupon_custom").set_value(9.0).run()
    at.slider(key="protection").set_value(70).run()
    at.toggle(key="memory").set_value(False).run()
    assert not at.exception and len(calls) == 2
    assert any(m.label == "Issuer margin at a 9.00% coupon" for m in at.metric)  # the Custom choice survives the moves off the base note


def test_custom_coupon_changes_the_margin_and_history():
    at = launch()
    margin = percent(metric(at, "Issuer margin"))
    at.radio(key="coupon_mode").set_value("Custom").run()
    at.number_input(key="coupon_custom").set_value(12.0).run()
    assert not at.exception
    assert percent(metric(at, "Issuer margin")) < margin  # a richer coupon is worth more to the investor: less margin
    assert table_with(at, "5th percentile") is not None


def test_surrogate_tab_for_the_index_states_scope_and_domain():
    at = launch()
    text = " ".join(i.value for i in at.info)
    assert "worst-of family" in text and "Training domain" in text and "maturity 2 to 8 years" in text


def test_surrogate_domain_warning_when_maturity_leaves_the_training_domain():
    inside = worst_of_app(maturity=8)
    assert not any("outside the training domain" in w.value for w in inside.warning)
    at = worst_of_app(maturity=9)
    assert not at.exception
    warnings = [w.value for w in at.warning if "outside the training domain" in w.value]
    assert warnings and "maturity" in warnings[0] and "9" in warnings[0]


def test_surrogate_tab_flags_terms_outside_the_family():
    at = worst_of_app()
    text = " ".join(w.value for w in at.warning)
    assert "outside the surrogate family" in text  # default vols are realised, hence not identical
    mism = [t.value for t in at.table if "Surrogate member" in t.value.columns][0]
    assert "Volatilities" in mism["Term"].tolist()
    at.selectbox(key="obs_per_year").select(4).run()
    mism = [t.value for t in at.table if "Surrogate member" in t.value.columns][0]
    assert {"Volatilities", "Observation frequency"} <= set(mism["Term"])


def test_network_matches_monte_carlo_at_the_same_inputs():
    x = (0.25, 0.5, 0.03, 0.02, 0.60, 5.0)
    legs = state.network_legs(x)
    mc = state.member_monte_carlo(x, 0.0, 0.98, 200_000, 7)
    network_coupon = (0.98 - legs["A"]) / legs["K"]
    assert abs(network_coupon - mc["coupon"]) < max(30e-4, 4 * mc["coupon_stderr"])
    if quiet_machine():
        assert legs["seconds"] < mc["seconds"]


def test_risk_tab_runs_on_click_only():
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
    at.select_slider(key="n_paths").set_value(FAST_PATHS).run()
    assert not any("Sensitivity" in t.value.columns for t in at.table)  # nothing runs before the click
    at.button(key="risk_run").click().run()
    assert not at.exception
    sens = [t.value for t in at.table if "Sensitivity" in t.value.columns][0]
    assert len(sens) == 5
    delta = float(sens.iloc[0, 1].rstrip("%"))
    vega = float(sens.iloc[2, 1].rstrip("%"))
    if not in_gate():  # the signs are those of this note on today's surface; the gate runs on the surface of a later date
        assert delta > 0 > vega  # investor long the note: gains when the index rises, loses when vol rises


def test_risk_sentences_state_a_sign_only_when_resolved():
    g = {
        "delta_per_1pct_spot": 0.01, "delta_stderr": 0.001,
        "gamma_per_1pct_spot_squared": -0.00034, "gamma_stderr": 0.00021,  # 1.6 s.e.: not resolved
        "vega_per_vol_point": -0.002, "vega_stderr": 0.0001,
        "rho_per_10bp": 0.0, "rho_stderr": 0.0,
        "dividend_per_10bp": -0.001, "dividend_stderr": 0.0001,
    }
    sentences = sections._risk_sentences(g, 50_000)
    assert sentences[0].startswith("Delta: positive") and sentences[2].startswith("Vega: negative") and sentences[4].startswith("Dividend: negative")
    assert sentences[1] == "Gamma: sign not resolved at 50,000 paths (the estimate is less than 2 standard errors from zero)."
    assert sentences[3].startswith("Rho: sign not resolved")


def test_risk_tab_is_index_only():
    at = worst_of_app()
    assert any("Sensitivities are computed for the Euro Stoxx 50 note" in i.value for i in at.info)
    assert not tab(at, "Risk").button and "risk_run" not in {b.key for b in at.button}


def test_market_tab_reads_the_snapshot():
    at = launch()
    snapshot = load_market()  # the live snapshot (market_latest.json), loaded outside the app: no date typed here
    assert metric(at, "Spot") == f"{snapshot.spot:,.2f}"
    assert metric(at, "Valuation date") == snapshot.valuation_date.isoformat()
    curves = [t.value for t in at.table if "Zero rate (continuous)" in t.value.columns][0]
    assert curves["Maturity (years)"].tolist() == ["1", "2", "3", "4", "5"]


def two_processed_dates() -> tuple:
    """The two newest processed snapshots that are full records: a compact record (no quotes) is an archive of a calibration,
    which the page never prices on."""
    dates = [d for d, kind in list_record_kinds().items() if kind == "full"]
    if len(dates) < 2:
        pytest.skip("fewer than two full processed market snapshots in data/processed")
    return dates[-2], dates[-1]


def test_market_cache_follows_the_pointer_and_the_file(monkeypatch, tmp_path):
    older, newest = two_processed_dates()
    monkeypatch.setattr(state, "resolve_market_date", lambda valuation_date=None: older if valuation_date is None else valuation_date)
    assert state.get_market().valuation_date == older  # what a long-running server shows after the pointer moved
    monkeypatch.setattr(state, "resolve_market_date", lambda valuation_date=None: newest if valuation_date is None else valuation_date)
    assert state.get_market().valuation_date == newest
    copy = tmp_path / "basket_closes.csv"
    copy.write_text("date\n")
    monkeypatch.setattr(state, "BASKET_PROCESSED_FILE", copy)
    before = state.history_key(state.WORSTOF)
    os.utime(copy, ns=(before[1] + 10**9, before[1] + 10**9))  # a refresh rewrote the file
    assert state.history_key(state.WORSTOF) != before


def test_unreadable_latest_snapshot_falls_back_to_an_older_one_with_a_warning(monkeypatch):
    older, newest = two_processed_dates()
    real = state.load_snapshot

    def damaged(source):
        if source[0] == newest.isoformat():
            raise ValueError("Expecting ',' delimiter: line 5794")
        return real(source)

    monkeypatch.setattr(state, "resolve_market_date", lambda valuation_date=None: newest if valuation_date is None else valuation_date)
    monkeypatch.setattr(state, "load_snapshot", damaged)
    at = launch()
    assert not at.exception
    banner = warning_with(at, "Market snapshot of")
    assert banner.startswith(f"Market snapshot of {older.isoformat()}") and "cannot be read" in banner and "Expecting" in banner
    assert metric(at, "Valuation date") == older.isoformat()


def test_banner_warns_when_the_published_metrics_describe_another_date(monkeypatch):
    monkeypatch.setattr(state, "published_valuation_dates", lambda: {"results/metrics/calibration.json": "2000-01-03"})
    at = launch()
    banner = warning_with(at, "Market snapshot of")
    assert "describe another valuation date (results/metrics/calibration.json: 2000-01-03)" in banner


def test_coupon_history_draws_one_standard_error(monkeypatch):
    frame = pd.DataFrame(
        {"valuation_date": pd.to_datetime(["2026-10-16", "2026-10-23"]), "coupon_solved": [0.066, 0.067], "coupon_solved_stderr": [7e-5, 7e-5], "atm_fwd_vol_5y": [0.18, 0.18]}
    )
    fig = charts.coupon_history(frame["valuation_date"], frame["coupon_solved"], frame["atm_fwd_vol_5y"], frame["coupon_solved_stderr"])
    assert fig.axes[0].containers  # errorbar container on the coupon axis
    monkeypatch.setattr(state, "timeseries", lambda: frame)
    at = launch()
    assert any("Error bars: one standard error" in c.value for c in tab(at, "Market").caption)
    monkeypatch.setattr(state, "timeseries", lambda: frame.drop(columns=["coupon_solved"]))
    at = launch()
    assert not at.exception
    assert any("has no column coupon_solved" in m.value for m in tab(at, "Market").markdown)


def test_missing_surrogate_model_degrades_to_a_message(monkeypatch, tmp_path):
    monkeypatch.setattr(state, "SURROGATE_DIR", tmp_path)
    at = launch()
    assert not at.exception
    assert any("The surrogate network is not available" in i.value and "model.json not found" in i.value for i in tab(at, "Surrogate").info)
    (tmp_path / "model.json").write_text(json.dumps({"features": ["rho", "sigma"], "domain": {}, "product": {}}))
    info, problem = state.read_surrogate_info()
    assert info is None and "unexpected layout" in problem


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("PytorchStreamReader failed reading zip archive"),  # truncated model.pt
        TypeError("Architecture.__init__() got an unexpected keyword argument 'width'"),  # model.json architecture block
    ],
)
def test_unloadable_surrogate_weights_degrade_to_a_message(monkeypatch, error):
    def broken(x):
        raise error

    monkeypatch.setattr(state, "network_legs", broken)
    at = worst_of_app()
    assert not at.exception
    assert any("The surrogate network cannot be loaded" in i.value and type(error).__name__ in i.value for i in tab(at, "Surrogate").info)
    assert metric(at, "Valuation date")  # the tabs after the Surrogate tab still render


def test_round_down_to_5bp():
    assert state.round_down_5bp(0.0675593) == 0.0675
    assert state.round_down_5bp(0.0675) == 0.0675
    assert state.round_down_5bp(0.0675 - 1e-15) == 0.0675  # floating-point noise below a grid point
    assert state.round_down_5bp(0.0679) == 0.0675
    assert state.round_down_5bp(0.0680) == 0.068


def test_antithetic_stats_matches_mc_estimate():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(1000, 3))
    v = np.concatenate([z**2 + z, z**2 - z])  # antithetic layout: [f(Z), f(-Z)]
    mean, se = state.antithetic_stats(v)
    ref = [mc_estimate(v[:, j], antithetic=True) for j in range(3)]
    np.testing.assert_allclose(mean, [r[0] for r in ref])
    np.testing.assert_allclose(se, [r[1] for r in ref])


def test_evaluate_paths_matches_price_note_and_reprices_any_coupon():
    market = state.get_market()
    spec = AutocallSpec(maturity_years=4, obs_per_year=2, coupon_rate=0.0)
    mc = state.mc_settings(40_000, 11)
    perf = simulate_black_scholes(0.2, market.fwd, market.spot, spec.obs_times(), mc["n_paths"], mc["seed"], True)
    df = np.exp(-0.03 * spec.obs_times())
    ev = state.evaluate_paths(perf, spec, df, 0.98)
    for coupon in (0.0, 0.05, 0.11):
        ref = price_note(perf, spec.with_(coupon_rate=coupon), df, True, 0.98)
        price, se = state.price_at(ev, coupon)
        assert price == pytest.approx(ref["price"], abs=1e-12) and se == pytest.approx(ref["stderr"], rel=1e-9)
    ref = price_note(perf, spec, df, True, 0.98)
    assert ev["coupon"] == pytest.approx(ref["coupon"]) and ev["coupon_se"] == pytest.approx(ref["coupon_stderr"])
    assert ev["end_probability"].sum() == pytest.approx(1.0)
    assert ev["end_probability"] == pytest.approx(ref["end_probability"])
    assert 0.0 <= ev["p_loss"] <= ev["p_alive"] <= 1.0


def test_realised_basket_defaults_are_plausible():
    for window in (state.WINDOW_LONGEST, state.WINDOW_RECENT):
        real = realised(window)
        assert real["tickers"] == ["TTE.PA", "MC.PA", "SAN.PA"]
        assert all(0.10 < v < 0.50 for v in real["vols"])
        assert 0.0 < real["corr"] < 0.8 and len(real["pairs"]) == 3
        assert real["corr"] == pytest.approx(np.mean(real["pairs"]))
    defaults = state.market_defaults(state.get_market())
    assert 0.0 < defaults["rate"] < 0.08 and 0.0 < defaults["div"] < 0.06


def test_longest_window_spans_every_return_of_the_basket_data_up_to_the_snapshot():
    asof = snapshot_date()
    windows = state.realised_windows(asof)
    full, recent = windows[state.WINDOW_LONGEST], windows[state.WINDOW_RECENT]
    closes = state.basket_history()
    returns = np.log(closes[closes.index <= pd.Timestamp(asof)]).diff().dropna(how="any")
    assert (full["start"], full["end"]) == (returns.index[0].date().isoformat(), returns.index[-1].date().isoformat())
    assert full["n_returns"] == len(returns) > recent["n_returns"]
    assert full["start"] < recent["start"] and full["end"] == recent["end"] <= asof


def test_realised_windows_read_no_close_after_the_snapshot_date(monkeypatch):
    """Point in time, as sensitivity.json and risk.json cut at their valuation date: closes that run ahead of
    the snapshot (a refresh that wrote the closes but not the pointer) move neither window, and the 5y window is anchored on
    the last close on or before the date."""
    closes = state.basket_history()
    last = closes.index[-1]
    ahead = pd.concat([closes, pd.DataFrame([0.5 * closes.iloc[-1], 1.5 * closes.iloc[-1]], index=last + pd.to_timedelta([3, 4], unit="D"))])
    monkeypatch.setattr(state, "basket_history", lambda: ahead)
    cut = state._realised_windows(("ahead", 1), last.date().isoformat())
    uncut = state._realised_windows(("ahead", 1), (last + pd.Timedelta(days=4)).date().isoformat())
    for name, est in cut.items():
        ref = realised_stats(closes) if name == state.WINDOW_LONGEST else realised_stats(closes, window_start(last, state.REALISED_YEARS))
        assert (est["start"], est["end"], est["n_returns"]) == (ref.first_return, ref.last_return, ref.n_returns)
        assert est["vols"] == ref.vols.tolist() and est["corr"] == ref.mean_pairwise_corr  # bit for bit: the later rows are not read
        assert uncut[name]["end"] > est["end"] and uncut[name]["vols"] != est["vols"]  # ... whereas a later date reads them


def test_on_a_fallback_snapshot_the_worst_of_windows_stop_at_its_date(monkeypatch):
    """The newest snapshot cannot be read, so the page prices the older full record: the windows it shows and the basket it
    prices are cut at that record's date, never at the last close on disk."""
    older, newest = two_processed_dates()
    real = state.load_snapshot

    def damaged(source):
        if source[0] == newest.isoformat():
            raise ValueError("Expecting ',' delimiter: line 5794")
        return real(source)

    monkeypatch.setattr(state, "resolve_market_date", lambda valuation_date=None: newest if valuation_date is None else valuation_date)
    monkeypatch.setattr(state, "load_snapshot", damaged)
    seen = worst_of_inputs_seen(monkeypatch)
    at = worst_of_app()
    assert not at.exception and metric(at, "Valuation date") == older.isoformat()
    closes = state.basket_history()
    returns = np.log(closes[closes.index <= pd.Timestamp(older)]).diff().dropna(how="any")
    full = state.realised_basket(state.WINDOW_LONGEST, older)
    assert full["end"] == returns.index[-1].date().isoformat() <= older.isoformat()
    label = at.radio(key="basket_window").options[0]
    assert f"({full['start']} to {full['end']})" in label
    assert seen[-1].basket.vols == tuple(full["vols"]) and seen[-1].basket.corr_matrix == state.matrix_key(full["matrix"])
    if closes.index[-1] > pd.Timestamp(older):  # the closes on disk run past the fallback's date (on 2026-10-23: one more close)
        assert full["end"] < closes.index[-1].date().isoformat() and f"to {closes.index[-1].date().isoformat()})" not in label


def test_realised_windows_use_the_estimator_of_sensitivity_and_risk_json():
    """Same estimator and window rules as results/metrics/sensitivity.json (basket.windows) and risk.json (worst_of.inputs, 5y)."""
    windows = state.realised_windows(snapshot_date())
    try:
        sens = json.loads((METRICS / "sensitivity.json").read_text())["basket"]["windows"]
        risk_inputs = json.loads((METRICS / "risk.json").read_text())["worst_of"]["inputs"]
    except (OSError, ValueError, KeyError):
        pytest.skip("sensitivity.json or risk.json without basket windows: run scripts/run_sensitivity.py and scripts/run_risk.py")
    if any(sens[w]["last_return_date"] != windows[w]["end"] for w in windows):
        pytest.skip("basket data newer than sensitivity.json: re-run scripts/run_sensitivity.py")
    for name, est in windows.items():
        ref = sens[name]
        assert (est["start"], est["end"], est["n_returns"]) == (ref["first_return_date"], ref["last_return_date"], ref["n_returns"])
        assert est["vols"] == pytest.approx([ref["vols"][t] for t in est["tickers"]], abs=1e-12)
        assert est["corr"] == pytest.approx(ref["mean_pairwise_correlation"], abs=1e-12)
    recent = windows[state.WINDOW_RECENT]
    assert risk_inputs["realised_window_returns"] == [recent["start"], recent["end"]]
    assert recent["corr"] == pytest.approx(risk_inputs["mean_pairwise_correlation"], abs=1e-12)


def test_worst_of_defaults_to_the_longest_realised_window():
    at = worst_of_app()
    assert not at.exception
    radio = at.radio(key="basket_window")
    assert radio.value == state.WINDOW_LONGEST
    full = realised(state.WINDOW_LONGEST)
    assert f"{full['start']} to {full['end']}" in radio.options[0] and "longest" in radio.options[0]
    vols, corr = basket_inputs(at)
    want_vols, want_corr = window_inputs(state.WINDOW_LONGEST)
    assert vols == pytest.approx(want_vols) and corr == pytest.approx(want_corr)
    assert any(f"from {full['start']} to {full['end']}" in c.value for c in at.sidebar.caption)


def test_correlation_warning_sits_under_the_worst_of_coupon_and_opens_the_surrogate_tab():
    at = worst_of_app()
    full = realised(state.WINDOW_LONGEST)
    pricing_tab = tab(at, "Pricing")
    texts = [w.value for w in pricing_tab.warning if "realised, not implied" in w.value]
    assert texts, "no correlation warning in the Pricing tab"
    text = texts[0]  # the visible part: two sentences, realised not implied, a model figure not a market level
    assert f"Correlation {window_inputs(state.WINDOW_LONGEST)[1]:.2f}" in text and f"from {full['start']} to {full['end']}" in text
    assert "not a market level" in text and "very sensitive" in text and words(text) <= 60
    assert len(re.findall(r"[.:] [A-Z]", text.replace("**", ""))) <= 2  # two sentences (the heading and one more)
    detail = detail_with(at, "realised, not implied")  # the rest sits in the expander under it
    assert f"{full['n_returns']:,} returns" in detail and "not an implied correlation" in detail and "unstable" in detail and "very sensitive" in detail
    assert sections.CURVE_TITLE in detail and "Surrogate tab" in detail and "full pairwise matrix" in detail
    coupon_caption = [c.value for c in pricing_tab.caption if c.value.startswith("Standard error") and "correlation" in c.value]
    assert coupon_caption and "realised, not implied" in coupon_caption[0] and "pairwise correlations" in coupon_caption[0]
    assert any(sections.CURVE_TITLE in s.value for s in tab(at, "Surrogate").subheader)  # the curve the warning points to
    assert at.session_state[sections.TAB_KEY] == "Pricing"
    at.button(key="open_correlation_curve").click().run()
    assert not at.exception
    assert at.session_state[sections.TAB_KEY] == sections.SURROGATE_TAB


def test_five_year_window_option_loads_its_realised_inputs():
    at = worst_of_app()
    longest_coupon, longest_inputs = solved_coupon(at), basket_inputs(at)
    at.radio(key="basket_window").set_value(state.WINDOW_RECENT).run()
    assert not at.exception
    recent = realised(state.WINDOW_RECENT)
    vols, corr = basket_inputs(at)
    want_vols, want_corr = window_inputs(state.WINDOW_RECENT)
    assert vols == pytest.approx(want_vols) and corr == pytest.approx(want_corr)
    text = warning_with(at, "realised, not implied")
    assert f"Correlation {want_corr:.2f}" in text and f"from {recent['start']} to {recent['end']}" in text
    assert f"last {state.REALISED_YEARS} years" in detail_with(at, "realised, not implied")
    if (vols, corr) != tuple(longest_inputs):
        assert solved_coupon(at) != longest_coupon


def test_typing_a_correlation_switches_to_manual_and_a_window_restores_it():
    at = worst_of_app()
    at.number_input(key="corr").set_value(0.6).run()
    assert not at.exception
    assert at.radio(key="basket_window").value == state.WINDOW_MANUAL
    assert at.number_input(key="corr").value == pytest.approx(0.6)
    text = warning_with(at, "manual input")
    assert "Correlation 0.60" in text and "not an implied correlation" in text and "very sensitive" in text and words(text) <= 60
    assert "full pairwise matrix" not in detail_with(at, "manual input")  # a typed correlation is one value for every pair
    at.radio(key="basket_window").set_value(state.WINDOW_LONGEST).run()
    assert not at.exception
    assert basket_inputs(at)[1] == pytest.approx(window_inputs(state.WINDOW_LONGEST)[1])


def test_typing_a_volatility_keeps_the_correlation_realised():
    at = worst_of_app()
    at.number_input(key="vol_0").set_value(35.0).run()
    assert not at.exception
    assert at.radio(key="basket_window").value == state.WINDOW_MANUAL
    full = realised(state.WINDOW_LONGEST)
    corr = window_inputs(state.WINDOW_LONGEST)[1]
    assert at.number_input(key="corr").value == pytest.approx(corr)  # still the realised value the window loaded
    text = detail_with(at, "Volatilities: manual inputs")
    assert f"**Correlation {corr:.2f}: realised, not implied.**" in text and f"from {full['start']} to {full['end']}" in text
    sidebar = basket_caption(at)
    assert sidebar.startswith("Volatilities: manual inputs.") and f"Correlation: realised from {full['start']} to {full['end']}" in sidebar


def test_typed_rate_is_labelled_typed():
    at = worst_of_app()
    assert "Rate: the calibrated 5y zero rate of the snapshot" in basket_caption(at)
    at.number_input(key="rate").set_value(1.0).run()
    assert not at.exception
    assert "Rate: typed (the snapshot's 5y zero rate is" in basket_caption(at)


def test_worst_of_inputs_survive_a_round_trip_through_the_index():
    at = worst_of_app()
    at.number_input(key="corr").set_value(0.7).run()
    at.number_input(key="div").set_value(3.0).run()
    before = (basket_inputs(at), at.number_input(key="div").value, at.radio(key="basket_window").value)
    at.radio(key="underlying").set_value("index").run()
    at.radio(key="underlying").set_value("worstof").run()
    assert not at.exception
    assert (basket_inputs(at), at.number_input(key="div").value, at.radio(key="basket_window").value) == before
    assert "Correlation: manual input" in basket_caption(at) and "Dividend yield: typed" in basket_caption(at)


def test_worst_of_warning_shows_the_realised_vols_of_the_window():
    at = worst_of_app()
    full = realised(state.WINDOW_LONGEST)
    text = detail_with(at, "realised, not implied")
    vols = window_inputs(state.WINDOW_LONGEST)[0]
    names = [state.TICKER_NAMES[t] for t in full["tickers"]]
    assert ", ".join(f"{n} {v:.1f}%" for n, v in zip(names, vols)) in text
    assert "single-stock implied volatilities, an implied correlation and single-stock dividends" in text and "not a market level" in text
    assert "each stock here carries the index's implied 5y dividend yield" in text
    # the same note on the other window, priced with the same random numbers: the coupon the selector would show there
    m = re.search(rf"With the inputs of the last {state.REALISED_YEARS} years \(.*?\) the same note solves to (\d+\.\d+)% \(s\.e\. [\d.]+ bp\), against (\d+\.\d+)%", text)
    assert m, text
    assert float(m.group(2)) / 100.0 == pytest.approx(solved_coupon(at), abs=5e-5)
    at.radio(key="basket_window").set_value(state.WINDOW_RECENT).run()
    assert not at.exception
    assert solved_coupon(at) == pytest.approx(float(m.group(1)) / 100.0, abs=5e-5)
    text = detail_with(at, "realised, not implied")
    assert "Against the longest window in the data" in text and f"against {m.group(1)}%" in text


STATUS_OK = {"status": "ok", "finished_at": "2026-10-26T17:13:21+00:00", "valuation_date": "2026-10-23", "up_to_date": False}


STALE_DOCS = {  # shape of the docs block scripts/refresh.py writes when rendering fails (stale_docs)
    "status": "stale",
    "detail": "rendering failed: the metrics, the history and the timeseries row are published",
    "failed_on": "2026-10-26",
    "problems": ["docs/templates/note.md.tmpl:12: assertion failed\ndetail", "docs/templates/README.md.tmpl:58: missing key"],
    "documents": {
        "README.md": {"banner": "added", "shows": "valuation date 2026-10-22"},
        "docs/note.md": {"banner": "kept from an earlier refresh, failure date updated", "shows": "valuation date 2026-10-22"},
        "docs/term_sheet.md": {"banner": "none: the file does not exist, not created"},
    },
}


def test_freshness_banner_shows_stale_documents(monkeypatch):
    monkeypatch.setattr(state, "refresh_status", lambda: {**STATUS_OK, "docs": STALE_DOCS})
    monkeypatch.setattr(state, "stale_documents", lambda: None)  # documents unreadable on disk: the status block is used alone
    at = launch()
    assert not at.exception
    banner = warning_with(at, "Market snapshot of")
    assert "Rendered documents: stale (rendering failed on 2026-10-26)" in banner
    assert (
        "README.md still shows the metrics of valuation date 2026-10-22; docs/note.md still shows the metrics of valuation date 2026-10-22;"
        in banner
    )
    assert "term_sheet" not in banner  # a document the refresh did not create is not reported as stale
    assert "First render problem: docs/templates/note.md.tmpl:12: assertion failed (2 in all)." in banner


def test_freshness_banner_without_a_docs_block_says_nothing_about_documents(monkeypatch):
    monkeypatch.setattr(state, "refresh_status", lambda: dict(STATUS_OK))
    monkeypatch.setattr(state, "stale_documents", lambda: {})
    at = launch()
    assert not at.exception
    banners = [e.value for e in [*at.info, *at.warning] if e.value.startswith("Market snapshot of")]
    assert banners and "Rendered documents" not in banners[0]


def test_documents_on_disk_win_over_the_status_block():
    on_disk = {"README.md": {"shows": "valuation date 2026-10-16", "failed_on": "2026-10-20"}}
    assert sections.docs_status_text({**STATUS_OK, "docs": STALE_DOCS}, {}) is None  # re-rendered since: no banner on disk
    text = sections.docs_status_text({**STATUS_OK, "docs": {"status": "ok"}}, on_disk)
    assert text == " Rendered documents: stale (rendering failed on 2026-10-20): README.md still shows the metrics of valuation date 2026-10-16; this page reads the current results."
    text = sections.docs_status_text({**STATUS_OK, "docs": STALE_DOCS}, on_disk)
    assert "README.md still shows the metrics of valuation date 2026-10-16" in text and "docs/note.md" not in text and "First render problem" in text
    assert sections.docs_status_text(None, on_disk).startswith(" Rendered documents: stale")


def load_refresh_script():
    """scripts/refresh.py as a module (it is a script): registered before it runs, as its dataclasses need."""
    name = "_refresh_for_app_tests"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "refresh.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_stale_documents_reads_the_banner_scripts_refresh_writes(tmp_path):
    refresh = load_refresh_script()
    assert state.stale_documents(tmp_path) == {}
    (tmp_path / "docs").mkdir()
    banner = refresh.STALE_BANNER.format(shown="valuation date 2026-10-22", failed_on="2026-10-26")
    (tmp_path / "README.md").write_text(banner + "\n\n# Title\n")
    (tmp_path / "docs" / "note.md").write_text("# Note\n" + banner + "\n")  # a banner not on the first line is not one
    assert state.stale_documents(tmp_path) == {"README.md": {"shows": "valuation date 2026-10-22", "failed_on": "2026-10-26"}}


def test_the_french_banner_of_the_product_sheet_is_shown_in_english_on_the_page(tmp_path):
    """The product sheet carries STALE_BANNER_FR (its `shown` in French); the page prints `shows` in an English sentence, so
    it reads the slot back in English, as the status file does."""
    refresh = load_refresh_script()
    (tmp_path / "docs").mkdir()
    for shown in ("la date de valorisation 2026-10-22", "une date de valorisation antérieure"):
        fr = refresh.STALE_BANNER_FR.format(shown=shown, failed_on="2026-10-26")
        (tmp_path / "docs" / "fiche_produit.md").write_text(fr + "\n\n# Fiche\n", encoding="utf-8")
        on_disk = state.stale_documents(tmp_path)
        english = "valuation date 2026-10-22" if "2026" in shown else "an earlier valuation date"
        assert on_disk == {"docs/fiche_produit.md": {"shows": english, "failed_on": "2026-10-26"}}
        assert f"docs/fiche_produit.md still shows the metrics of {english}" in sections.docs_status_text(None, on_disk)


def test_the_app_reads_the_refresh_contract_it_does_not_copy_it():
    """RENDERED_DOCS, STALE_BANNER_RE and RUNNING_STALE_HOURS are assigned once, in autocall.refresh_contract; the app and the script
    hold that very object (identity, not an equal copy), so a change there reaches both without a test to remember."""
    refresh = load_refresh_script()
    assert state.RENDERED_DOCS is refresh_contract.RENDERED_DOCS is refresh.RENDERED_DOCS
    assert state.STALE_BANNER_RE is refresh_contract.STALE_BANNER_RE is refresh.STALE_BANNER_RE
    assert sections.RUNNING_STALE_HOURS is state.RUNNING_STALE_HOURS is refresh_contract.RUNNING_STALE_HOURS is refresh.RUNNING_STALE_HOURS
    assignment = {name: re.compile(rf"^{name}\s*(?::[^=]+)?=[^=]", re.M) for name in ("RENDERED_DOCS", "STALE_BANNER_RE", "RUNNING_STALE_HOURS")}
    for name, pattern in assignment.items():
        in_src = [f.name for f in (ROOT / "src").rglob("*.py") if pattern.search(f.read_text())]
        in_app = [f.name for f in (ROOT / "app").glob("*.py") if pattern.search(f.read_text())]
        assert in_src == ["refresh_contract.py"] and in_app == [], (name, in_src, in_app)


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ({**STATUS_OK, "status": "failed", "reason": "calibrate: Eurex returned 503.\ntraceback"}, "Reason: calibrate: Eurex returned 503. The figures on this page"),
        ({**STATUS_OK, "status": "failed", "reason": None}, "for valuation date 2026-10-23. The figures on this page"),
        ({**STATUS_OK, "status": "running", "started_at": "2026-10-20T03:00:00+00:00"}, f"has not finished after {sections.RUNNING_STALE_HOURS} hours: it was probably interrupted."),
        ({"status": "running"}, "says a refresh is running but records no start time: it may have been interrupted."),
        ({state.UNREADABLE: "JSONDecodeError: Expecting value"}, "results/refresh_status.json exists but cannot be read (JSONDecodeError: Expecting value)"),
    ],
)
def test_freshness_banner_warns_on_failed_interrupted_or_unreadable_refreshes(monkeypatch, status, expected):
    monkeypatch.setattr(state, "refresh_status", lambda: status)
    monkeypatch.setattr("autocall.market.snapshot.MarketSnapshot.is_stale", lambda self, *args, **kwargs: False)  # premise: a fresh snapshot; a stale one puts its own sentence between the two halves of `expected`
    at = launch()
    assert not at.exception
    assert expected in warning_with(at, "Market snapshot of")


def test_freshness_banner_reports_a_more_recent_failure_record(monkeypatch, tmp_path):
    refresh = load_refresh_script()
    status = {
        "status": "failed", "reason": "fetch: eurex: HTTP 503\ntraceback", "started_at": "2026-10-27T04:00:00+00:00",
        "finished_at": "2026-10-27T04:10:00+00:00", "valuation_date": "2026-10-26", "host": "github-actions",
        "steps": [{"name": "fetch", "status": "failed"}],
    }
    refresh.write_failure_record(SimpleNamespace(failure_path=tmp_path / refresh.REFRESH_FAILURE_FILE), status)  # the record as the script writes it
    monkeypatch.setattr(state, "RESULTS", tmp_path)
    assert state.refresh_failure()["failed_step"] == "fetch"
    monkeypatch.setattr(state, "refresh_status", lambda: dict(STATUS_OK))  # the last successful run, older than the failure
    banner = warning_with(launch(), "Market snapshot of")
    assert "A more recent refresh failed (results/refresh_failure.json: 2026-10-27 04:10 UTC, valuation date 2026-10-26, fetch step). Reason: fetch: eurex: HTTP 503." in banner
    failure = state.refresh_failure()
    assert sections._failure_sentence({**failure, "finished_at": "2026-10-01T00:00:00+00:00"}, STATUS_OK) is None
    assert sections._failure_sentence(failure, {**STATUS_OK, "finished_at": status["finished_at"]}) is None  # the same failed run: said once
    # a later run still running (or interrupted): its status has no finished_at, the failure is the run before it
    running = {"status": "running", "started_at": "2026-11-03T04:00:00+00:00", "finished_at": None}
    assert sections._failure_sentence(failure, running).startswith("The refresh before it failed (results/refresh_failure.json: 2026-10-27 04:10 UTC")


@pytest.mark.parametrize(
    ("docs", "expected"),
    [
        (STALE_DOCS, "stale"),
        ({"status": "stale", "problems": [{"message": "template line 3: missing key", "line": 3}]}, "stale"),
        ({"status": "stale", "problems": "one problem\nsecond line", "documents": ["README.md"], "failed_on": 20261026}, "stale"),
        ({"status": "stale", "documents": {"README.md": {"shows": None}}}, "stale"),
        ({"status": "stale"}, "stale"),
        ("stale", "stale"),
        ({"status": "failed", "problems": []}, "failed"),
        ({"status": "ok", "rendered": ["README.md"], "changed": []}, None),
        ({"status": "unchanged", "detail": "no document was written in this run"}, None),
        ("unchanged", None),
        ({"problems": ["no status"]}, None),
        ({"status": ["stale"]}, None),
        (42, None),
        (None, None),
    ],
)
def test_docs_status_is_read_defensively(docs, expected):
    text = sections.docs_status_text({**STATUS_OK, "docs": docs})
    if expected is None:
        assert text is None
    else:
        assert text.startswith(f" Rendered documents: {expected}") and "\n" not in text
        if expected == "stale":
            assert "this page reads the current results" in text
    assert sections.docs_status_text(None) is None and sections.docs_status_text(dict(STATUS_OK)) is None


def test_refresh_status_flags_unreadable_files(monkeypatch, tmp_path):
    monkeypatch.setattr(state, "RESULTS", tmp_path)
    assert state.refresh_status() is None  # missing: no refresh yet
    assert state.refresh_failure() is None
    path = tmp_path / "refresh_status.json"
    for content in ("{not json", "[1, 2]", '"ok"'):
        path.write_text(content)
        record = state.refresh_status()
        assert set(record) == {state.UNREADABLE} and record[state.UNREADABLE]  # exists but unreadable: an anomaly, reported
    path.write_text(json.dumps(STATUS_OK))
    assert state.refresh_status() == STATUS_OK


# Published quote as the headline
def load_metrics_file(name: str) -> dict:
    try:
        return json.loads((METRICS / name).read_text())
    except (OSError, ValueError):
        pytest.skip(f"results/metrics/{name} missing or unreadable: run its script")


def published_quote_applies(at: AppTest) -> dict:
    """pricing.json when it prices the base note on the live snapshot and records a quoted coupon, else skip. Decided from
    the files, not from the page: when the files say the quote applies, a page that does not headline it fails here."""
    pricing = load_metrics_file("pricing.json")
    spec, target = pricing.get("spec"), state.finite_number(pricing.get("target_price"))
    applies = (
        pricing.get("valuation_date") == state.get_market().valuation_date.isoformat()
        and state.finite_number(pricing.get("coupon_quoted")) is not None
        and state.spec_matches(spec, state.spec_terms(BASE_SPEC))
        and target is not None
        and math.isclose(target, TARGET_PRICE, abs_tol=1e-12)
    )
    if not applies:
        pytest.skip("results/metrics/pricing.json does not price the base note on the live snapshot")
    assert any(m.label.startswith("Live re-run") for m in at.metric), "pricing.json applies to this page, which does not headline its quote"
    return pricing


def published_risk_applies(pricing: dict) -> dict:
    """risk.json when it describes the live snapshot at pricing.json's quoted coupon (the page then shows its bank book), else skip."""
    risk = load_metrics_file("risk.json")
    recorded = risk.get("coupon") if isinstance(risk.get("coupon"), dict) else {}
    coupon = state.finite_number(recorded.get("value"))
    where = risk.get("market") if isinstance(risk.get("market"), dict) else {}
    if where.get("valuation_date") != state.get_market().valuation_date.isoformat() or coupon is None or not math.isclose(
        coupon, pricing["coupon_quoted"], rel_tol=0.0, abs_tol=1e-12
    ):
        pytest.skip("results/metrics/risk.json is not computed on the live snapshot at the published quote")
    return risk


def test_default_headline_is_the_published_quote_and_history_reproduces_the_backtest():
    at = launch()
    assert not at.exception
    pricing = published_quote_applies(at)
    first = at.metric[0]  # the key figures sit above the tabs
    assert first.label.startswith("Quoted") and first.value == sections.pct(pricing["coupon_quoted"])
    captions = [c.value for c in at.caption]
    solved = sections.pct(pricing["coupon_solved"], 3)
    assert any(solved in c and f"{pricing['mc']['n_paths']:,}" in c and "rounding" in c for c in captions)
    assert not any("Rounding not resolved" in c for c in captions)
    assert at.radio(key="coupon_mode").value == sections.COUPON_PUBLISHED
    live = metric(at, "Live re-run on this page")  # this page's own run is the check next to it, with the nested difference
    assert any(c.startswith("+/-") and "against the published run" in c and "nested paths" in c for c in captions) and live.endswith("%")
    # History at the published coupon is the published backtest
    published = load_metrics_file("backtest.json")["scenarios"]["sx5e_base"]["coupon_dependent"]
    if not math.isclose(published["coupon_rate"], pricing["coupon_quoted"], abs_tol=1e-12):
        pytest.skip("backtest.json was not run at the published quote")
    irr = table_with(at, "5th percentile").set_index("Statistic")["Value"]
    assert irr["Mean"] == sections.pct(published["irr_mean"]) and irr["Median"] == sections.pct(published["irr_median"])


def test_off_the_base_note_the_live_solved_coupon_returns_with_its_rounding_caption():
    at = launch()
    published_quote_applies(at)
    at.slider(key="protection").set_value(50).run()
    assert not at.exception
    assert at.radio(key="coupon_mode").value == sections.COUPON_RULE
    assert sections.COUPON_PUBLISHED not in at.radio(key="coupon_mode").options
    assert metric(at, "Solved coupon").endswith("%") and not any(m.label.startswith(("Live re-run", "Quoted coupon (p.a.)")) for m in tab(at, "Pricing").metric)
    assert any(c.value.startswith("Rounding not resolved") for c in at.caption)
    rule_caption = next(c.value for c in tab(at, "Pricing").caption if c.value.endswith(" per annum"))
    assert metric(at, "Quoted coupon") == rule_caption.removesuffix(" per annum")  # the key figure follows the rounded live coupon
    at.slider(key="protection").set_value(round(100 * BASE_SPEC.protection_barrier)).run()  # back on the base note: the published quote again
    assert at.radio(key="coupon_mode").value == sections.COUPON_PUBLISHED and not any(c.value.startswith("Rounding not resolved") for c in at.caption)


def test_a_custom_coupon_chosen_on_the_base_note_is_kept_until_a_term_changes():
    at = launch()
    published_quote_applies(at)
    at.radio(key="coupon_mode").set_value(sections.COUPON_CUSTOM).run()
    at.number_input(key="coupon_custom").set_value(8.0).run()
    at.select_slider(key="n_paths").set_value(FAST_PATHS).run()  # not a term of the note: the choice stays
    assert at.radio(key="coupon_mode").value == sections.COUPON_CUSTOM and metric(at, "Quoted coupon") == "8.00%"


def test_without_a_comparable_pricing_json_the_page_solves_the_coupon_itself(monkeypatch):
    real = state.reference_pricing()
    for patched in (None, {**(real or {}), "valuation_date": "2000-01-03"}):
        monkeypatch.setattr(state, "reference_pricing", lambda patched=patched: patched)
        at = launch()
        assert not at.exception
        assert at.radio(key="coupon_mode").options == [sections.COUPON_RULE, sections.COUPON_CUSTOM] and at.radio(key="coupon_mode").value == sections.COUPON_RULE
        assert metric(at, "Solved coupon").endswith("%") and not any(m.label.startswith("Live re-run") for m in at.metric)
        assert any(c.value.startswith("Rounding not resolved") for c in at.caption)
        if real is not None and state.finite_number(real.get("coupon_solved")) is not None:
            assert not any(c.value.startswith(f"Solved {sections.pct(real['coupon_solved'], 3)}") for c in at.caption)


# Worst-of on the full pairwise matrix
def worst_of_inputs_seen(monkeypatch) -> list:
    """Inputs the page builds, in order (it prices them through state.evaluate_inputs, whose result is cached)."""
    seen, real = [], state.evaluate_inputs
    monkeypatch.setattr(state, "evaluate_inputs", lambda inputs: seen.append(inputs) or real(inputs))
    return seen


def test_worst_of_default_is_the_published_coupon_on_the_realised_matrix(monkeypatch):
    sensitivity = load_metrics_file("sensitivity.json")
    settings = sensitivity["settings"]["mc"]
    if (settings["n_paths"], settings["seed"], settings["antithetic"]) != (400_000, REF_SEED, True):
        pytest.skip("sensitivity.json was not run on the reference grid")
    seen = worst_of_inputs_seen(monkeypatch)
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
    at.radio(key="underlying").set_value("worstof")
    at.select_slider(key="n_paths").set_value(400_000)
    at.run()
    assert not at.exception
    inputs = seen[-1]
    basket = inputs.basket
    full = realised(state.WINDOW_LONGEST)
    assert (inputs.n_paths, inputs.seed) == (400_000, REF_SEED) and basket.corr_matrix is not None
    assert basket.vols == tuple(full["vols"]) and np.allclose(basket.corr_matrix, full["matrix"], rtol=0, atol=0)  # the unrounded realised inputs
    ev = state.evaluate_inputs(inputs)
    published = sensitivity["like_for_like"]["full_sample"]["worst_of_coupon"]
    if sensitivity["basket"]["windows"]["full_sample"]["last_return_date"] != full["end"]:
        pytest.skip("basket data newer than sensitivity.json: re-run scripts/run_sensitivity.py")
    assert abs(ev["coupon"] - published) < 1e-9, (ev["coupon"], published)
    assert abs(ev["coupon_se"] - sensitivity["like_for_like"]["full_sample"]["worst_of_coupon_se"]) < 1e-12


def test_a_typed_correlation_reverts_to_one_common_value_and_says_so(monkeypatch):
    seen = worst_of_inputs_seen(monkeypatch)
    at = worst_of_app()
    assert seen[-1].basket.corr_matrix is not None
    assert any("pairwise correlations" in c.value for c in tab(at, "Pricing").caption)
    at.number_input(key="corr").set_value(0.6).run()
    assert not at.exception
    basket = seen[-1].basket
    assert basket.corr_matrix is None and basket.corr == pytest.approx(0.6) and basket.corr_window == state.WINDOW_MANUAL
    assert any("correlation 0.60, manual input, one value for every pair" in c.value for c in tab(at, "Pricing").caption)
    assert any("one common value for every pair" in c.value for c in at.sidebar.caption)
    key = basket.key()
    assert key != state.Basket(basket.vols, 0.6, basket.rate, basket.div, corr_matrix=state.matrix_key(realised(state.WINDOW_LONGEST)["matrix"])).key()
    paths = state.simulate_paths(state.WORSTOF, 5, 1, 2_000, 5, key)
    assert np.array_equal(paths, state.simulate_paths(state.WORSTOF, 5, 1, 2_000, 5, key[:4]))  # a key without a matrix is the equicorrelation


def test_the_matrix_is_part_of_the_cache_key_and_changes_the_paths():
    full = realised(state.WINDOW_LONGEST)
    rate, div = 0.03, 0.02
    common = state.Basket(tuple(full["vols"]), full["corr"], rate, div)
    pairwise = state.Basket(tuple(full["vols"]), full["corr"], rate, div, corr_matrix=state.matrix_key(full["matrix"]))
    assert common.key() != pairwise.key() and hash(pairwise.key()) is not None
    a = state.simulate_paths(state.WORSTOF, 5, 1, 2_000, 3, common.key())
    b = state.simulate_paths(state.WORSTOF, 5, 1, 2_000, 3, pairwise.key())
    assert a.shape == b.shape and not np.array_equal(a, b)
    assert np.array_equal(b, state.simulate_paths(state.WORSTOF, 5, 1, 2_000, 3, pairwise.key()))


def test_the_surrogate_tab_says_it_takes_one_correlation():
    at = worst_of_app()
    captions = " ".join(c.value for c in tab(at, "Surrogate").caption)
    assert "Single correlation" in captions and "full matrix" in captions
    mism = [t.value for t in tab(at, "Surrogate").table if "Surrogate member" in t.value.columns][0]
    assert "Correlation" in mism["Term"].tolist()


# First screen
KEY_LABELS = (
    "Quoted coupon (p.a.)",
    "Issuer margin",
    "P(called at the first date), Q",
    "P(capital loss at maturity), Q",
    sections.HEDGE_LABEL,
)


def above_tabs(at: AppTest):
    """Elements of the page that come before the tab bar (the main block's children up to it)."""
    out = []
    for child in at.main.children.values():
        if type(child).__name__ == "Block" and getattr(child, "type", "") == "tab_container":
            break
        out.append(child)
    return out


def test_first_screen_states_the_terms_then_five_figures_with_a_help_text():
    at = launch()
    before = above_tabs(at)
    sheet = [m.value for b in before if getattr(b, "type", "") == "flex_container" for m in getattr(b, "markdown", [])]
    assert sheet, "no term-sheet block above the tabs"
    text = sheet[0]
    assert "Autocall" in text and "memory" in text and "60%" in text and "80%" in text and "100%" in text
    assert load_market().valuation_date.isoformat() in text
    assert not re.search(r"\d+\.\d+%", text)  # terms only: no result (a coupon, a probability, a margin) in it
    figures = [m for b in before if getattr(b, "type", "") == "flex_container" for m in getattr(b, "metric", [])]
    assert tuple(m.label for m in figures) == KEY_LABELS
    assert all(m.help and len(m.help) > 40 for m in figures)
    assert [m.label for m in at.metric[:5]] == list(KEY_LABELS)


def test_key_figures_carry_their_source_and_the_bank_hedge_comes_from_risk_json():
    at = launch()
    pricing = published_quote_applies(at)
    risk = published_risk_applies(pricing)
    contracts = risk["hedges_per_10m"]["delta"]
    assert metric(at, "Bank hedge") == f"{contracts['contracts']:.1f}"
    captions = [c.value for c in at.caption]
    assert any(f"s.e. {contracts['contracts_stderr']:.1f}" in c and "risk.json" in c for c in captions)
    assert metric(at, "Issuer margin") == sections.pct(pricing["issuer_margin_at_quoted"]["value"])
    assert any("P (history):" in c and "launches" in c for c in captions)  # P next to Q
    at.slider(key="protection").set_value(50).run()  # no published bank book for these terms
    assert metric(at, "Bank hedge") == "see Risk tab"
    assert not any("published" in c.value for c in above_tabs_captions(at))


def above_tabs_captions(at: AppTest) -> list:
    return [c for b in above_tabs(at) if hasattr(b, "caption") for c in b.caption]


@pytest.mark.parametrize("underlying", ["index", "worstof"])
def test_every_sidebar_widget_has_a_help_text(underlying):
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
    if underlying == "worstof":
        at.select_slider(key="n_paths").set_value(FAST_PATHS)
        at.radio(key="underlying").set_value(underlying).run()
    widgets = [w for w in at.sidebar if type(w).__name__ in ("Radio", "Slider", "SelectSlider", "Selectbox", "NumberInput", "Toggle")]
    assert len(widgets) >= (12 if underlying == "index" else 18)
    assert [w.label for w in widgets if not w.help] == []


def test_the_default_pricing_tab_is_short_and_the_worst_of_warning_is_two_sentences():
    at = launch()
    assert sum(words(x) for x in visible_text(tab(at, "Pricing"))) <= 200  # string values outside expanders
    # and with every label and table cell as well, with a little slack since a refresh changes the digits (each decimal counts as two words)
    assert sum(words(x) for x in visible_text(tab(at, "Pricing"), strict=True)) <= 210
    wo = worst_of_app()
    warning = warning_with(wo, "realised, not implied")
    assert words(warning) <= 60 and "realised, not implied" in warning
    assert "Where the volatilities and the correlation come from" in [e.label for e in tab(wo, "Pricing").expander]


# Bank book
def test_risk_tab_shows_the_published_bank_book_without_a_click():
    at = launch()
    risk = published_risk_applies(published_quote_applies(at))
    book = tab(at, "Risk")
    assert metric(at, "FESX contracts to buy") == f"{risk['hedges_per_10m']['delta']['contracts']:.1f}"
    vega = risk["exposures_inception"]["vega"]
    theta, net = risk["exposures_inception"]["theta_1w"], risk["exposures_inception"]["theta_1w_net_of_discount_unwind"]
    assert metric(at, "Vega, EUR per vol point") == f"{vega['bank_eur_per_10m']:+,.0f}"
    assert metric(at, "1-week theta, EUR") == f"{theta['bank_eur_per_10m']:+,.0f}"
    assert metric(at, "1-week theta net of carry") == f"{net['bank_eur_per_10m']:+,.0f}"
    assert any(f"s.e. {theta['bank_stderr_eur_per_10m']:,.0f}" in c.value for c in book.caption)
    grids = [t.value for t in book.table if t.value.shape == (4, 6)]  # unhedged and delta-hedged, with the standard errors
    assert len(grids) == 2 and all("+/-" in cell for g in grids for cell in g.to_numpy().ravel())
    grid = risk["scenarios"]["grid"]
    assert grids[0].iloc[1, 3] == f"{grid['unhedged_eur_per_10m'][1][3] / 1e3:+,.0f} +/- {grid['unhedged_stderr'][1][3] / 1e3:,.0f}"
    assert grids[1].iloc[2, 5] == f"{grid['delta_hedged_eur_per_10m'][2][5] / 1e3:+,.0f} +/- {grid['delta_hedged_stderr'][2][5] / 1e3:,.0f}"
    crisis = [t.value for t in book.table if "Scenario" in t.value.columns][0]
    assert len(crisis) == 2 and crisis["Bank P&L, delta-hedged"].str.contains("s.e.").all()
    assert f"{risk['scenarios']['crisis_2008_like']['delta_hedged_eur']:+,.0f}" in crisis.iloc[0, 2]
    assert len(book.get("image")) == 3  # scenario grid, delta and vega profiles, vega by bucket
    assert not any("Sensitivity" in t.value.columns for t in book.table)  # the live recompute still waits for its click
    assert any(b.key == "risk_run" for b in book.button)


@pytest.mark.parametrize(
    ("patch", "reason"),
    [
        (lambda r: r["market"].update(valuation_date="2000-01-03"), lambda r: "describes the market of 2000-01-03"),
        # 5 bp above the recorded coupon, whatever a refresh records: never the coupon on the page
        (lambda r: r["coupon"].update(value=r["coupon"]["value"] + 0.0005), lambda r: f"computed at a coupon of {100 * r['coupon']['value']:.2f}%"),
        (lambda r: r["spec"].update(maturity_years=4), lambda r: "describes the base note; the terms on this page differ"),
    ],
)
def test_published_bank_book_is_withdrawn_with_a_sentence_when_it_does_not_match(monkeypatch, tmp_path, patch, reason):
    risk = load_metrics_file("risk.json")
    patch(risk)
    reason = reason(risk)
    for name in ("pricing.json", "backtest.json", "sensitivity.json", "calibration.json", "surrogate.json"):
        if (METRICS / name).exists():
            shutil.copy(METRICS / name, tmp_path / name)
    (tmp_path / "risk.json").write_text(json.dumps(risk))
    monkeypatch.setattr(state, "METRICS", tmp_path)
    at = launch()
    assert not at.exception
    book = tab(at, "Risk")
    assert not any(m.label == "FESX contracts to buy" for m in book.metric) and not [t for t in book.table if t.value.shape == (4, 6)]
    assert any("No published bank book is shown" in i.value and reason in i.value for i in book.info)
    assert metric(at, "Bank hedge") == "see Risk tab"
    assert any(b.key == "risk_run" for b in book.button)


def test_published_risk_needs_the_same_snapshot_terms_and_coupon():
    market = state.get_market()
    terms = state.spec_terms(BASE_SPEC)
    record = load_metrics_file("risk.json")
    if record["market"]["valuation_date"] != market.valuation_date.isoformat():
        pytest.skip("risk.json describes another snapshot than the live one")
    assert state.published_risk(market) == record
    assert state.published_risk(market, terms, record["coupon"]["value"]) == record
    other = record["coupon"]["value"] + 0.0005  # 5 bp away from the recorded coupon, whatever a refresh records
    assert state.published_risk(market, terms, other) is None and state.published_risk(market, {**terms, "protection_barrier": 0.5}, record["coupon"]["value"]) is None
    assert state.published_risk(market, terms, record["coupon"]["value"], funding_spread=0.001) is None
    assert state.published_risk(market, {**terms, "memory": False}) is None
    _, why = state.published_risk_check(market, terms, other)
    assert why and f"{100 * other:.2f}%" in why


def test_published_worst_of_bank_book_follows_the_window_and_carries_the_warning():
    risk = load_metrics_file("risk.json")
    at = worst_of_app()
    if risk["market"]["valuation_date"] != state.get_market().valuation_date.isoformat():
        pytest.skip("risk.json describes another snapshot than the live one")
    book = tab(at, "Risk")
    block = risk["worst_of"]["full_sample_window"]  # the default window of the page is the longest one
    assert metric(at, "Correlation +0.05") == f"{block['correlation_per_plus_0_05_parallel']['bank_eur']:+,.0f}"
    assert metric(at, "Vega, TotalEnergies") == f"{block['vol_per_vol_point_by_stock']['TTE.PA']['bank_eur']:+,.0f}"
    assert metric(at, "Dividend +10 bp") == f"{block['dividend_per_10bp_all_stocks']['bank_eur']:+,.0f}"
    start = block["inputs"]["realised_window_returns"][0]
    assert any("Realised, not implied" in w.value and start in w.value for w in book.warning)
    assert any("short-correlation" in m.value for m in book.markdown)
    at.radio(key="basket_window").set_value(state.WINDOW_RECENT).run()
    assert metric(at, "Correlation +0.05") == f"{risk['worst_of']['correlation_per_plus_0_05_parallel']['bank_eur']:+,.0f}"
    at.number_input(key="corr").set_value(0.6).run()  # a typed correlation: no published block
    assert not any(m.label.startswith("Correlation +0.05") for m in tab(at, "Risk").metric)
    assert any("No published bank book is shown for the worst-of" in i.value for i in tab(at, "Risk").info)


def test_published_worst_of_bank_book_is_withdrawn_when_its_window_is_not_the_page_s(monkeypatch, tmp_path):
    """Basket closes newer than risk.json (same snapshot date): the page's realised window ends later, so the published
    exposures describe other inputs and are not shown."""
    risk = load_metrics_file("risk.json")
    if risk["market"]["valuation_date"] != state.get_market().valuation_date.isoformat():
        pytest.skip("risk.json describes another snapshot than the live one")
    risk["worst_of"]["full_sample_window"]["inputs"]["realised_window_returns"][1] = "1999-12-31"
    for name in ("pricing.json", "sensitivity.json", "surrogate.json"):
        if (METRICS / name).exists():
            shutil.copy(METRICS / name, tmp_path / name)
    (tmp_path / "risk.json").write_text(json.dumps(risk))
    monkeypatch.setattr(state, "METRICS", tmp_path)
    at = worst_of_app()
    assert not at.exception
    assert not any(m.label.startswith("Correlation +0.05") for m in tab(at, "Risk").metric)
    full = realised(state.WINDOW_LONGEST)
    assert any("No published bank book is shown for the worst-of" in i.value and f"{full['start']} to {full['end']}" in i.value for i in tab(at, "Risk").info)


def test_the_live_hedge_is_minus_the_notional_delta_over_the_contract_value():
    contracts, se = state.fesx_contracts(0.005839366887625852, 5.3146022763043636e-05, 6068.22)
    assert contracts == pytest.approx(96.22866157828575, rel=1e-12) and se == pytest.approx(0.8758090966221337, rel=1e-12)  # risk.json hedges_per_10m.delta
    assert state.fesx_contracts(-0.002, None, 5000.0) == (pytest.approx(-40.0), None)  # a note that loses when the index rises: the bank sells


def test_risk_cache_guard_keeps_large_grids_out_of_memory(monkeypatch):
    assert state.risk_runs_bytes(400_000, 36) == 9 * 400_000 * 36 * 8 > state.RISK_CACHE_LIMIT_BYTES  # 9 years, quarterly, 400k paths: 1.0 GB
    assert not state.risk_runs_cacheable(400_000, 36) and not state.risk_runs_cacheable(400_000, 20)
    assert state.risk_runs_cacheable(400_000, 5) and state.risk_runs_cacheable(100_000, 36)  # the reference grid (144 MB) and a full 100k grid (260 MB)
    terms = state.spec_terms(AutocallSpec(maturity_years=9, obs_per_year=4))
    stub = {"price": 0.9, "delta_per_1pct_spot": 0.0, "delta_stderr": 0.0, "bumps": dict(DEFAULT_BUMPS)}
    calls = []
    monkeypatch.setattr(state, "greeks", lambda *a, **k: calls.append(a) or dict(stub))
    monkeypatch.setattr(state, "_cached_runs", lambda *a: pytest.fail("the nine runs of a 1 GB grid must not be cached"))
    monkeypatch.setattr(state, "snapshot_of", lambda key: "market")
    out = state.compute_risk(terms, 0.07, TARGET_PRICE, 0.0, 400_000, REF_SEED, ("2026-10-23", "market_20261023.json", 1))
    assert out["cached_runs"] is False and calls and calls[0][2].model == "local_vol"


@pytest.mark.parametrize("n_paths", [20_000])
def test_cached_risk_run_equals_greeks_bit_for_bit(n_paths):
    """The bank-book run on cached snapshots and cached paths gives the numbers of pricer.greeks on the same market and settings."""
    market_key = state.market_source()
    terms = state.spec_terms(BASE_SPEC)
    got = state.compute_risk(terms, 0.067, TARGET_PRICE, 0.0, n_paths, REF_SEED, market_key)
    assert got.pop("cached_runs") is True
    spec = BASE_SPEC.with_(coupon_rate=0.067)
    want = greeks(state.snapshot_of(market_key), spec, PricingSettings("local_vol", target_price=TARGET_PRICE), state.mc_settings(n_paths, REF_SEED))
    assert got == want


def test_second_risk_click_after_a_barrier_change_reprices_the_cached_runs_in_under_two_seconds():
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()  # 100k paths, the page default
    at.button(key="risk_run").click().run()  # first click: refits the surface and simulates the nine runs
    assert not at.exception
    first = [t.value for t in at.table if "Sensitivity" in t.value.columns][0]
    at.slider(key="protection").set_value(50).run()
    assert any("changed since the last run" in i.value for i in tab(at, "Risk").info)
    load = os.getloadavg()
    start = time.perf_counter()
    at.button(key="risk_run").click().run()
    elapsed = time.perf_counter() - start
    print(f"second click: {elapsed:.2f} s, load average {load[0]:.1f}/{load[1]:.1f}/{load[2]:.1f}")
    assert not at.exception
    if quiet_machine():
        assert elapsed < 2.0, f"second click took {elapsed:.2f} s (load average {load[0]:.1f}); it was 16.4 s before the cache"
    second = [t.value for t in at.table if "Sensitivity" in t.value.columns][0]
    assert not first.equals(second)  # another barrier, other sensitivities
    assert metric(at, "FESX contracts the bank buys").replace(".", "").isdigit()
    assert any("live run" in c.value and "s.e." in c.value for c in tab(at, "Risk").caption)


def test_published_greeks_are_reproduced_on_the_reference_grid():
    """pricing.json greeks.sticky_moneyness (400,000 paths, 252 steps a year, seed 20261023) through the app's cached-run path."""
    published = load_metrics_file("pricing.json").get("greeks", {})
    market = state.get_market()
    mc = published.get("mc", {})
    if load_metrics_file("pricing.json").get("valuation_date") != market.valuation_date.isoformat() or mc != {**state.REFERENCE_MC}:
        pytest.skip("pricing.json greeks describe another snapshot or grid than the live one")
    terms = state.spec_terms(BASE_SPEC)
    got = state.compute_risk(terms, published["coupon_rate"], TARGET_PRICE, 0.0, mc["n_paths"], mc["seed"], state.market_source())
    rows = published["sticky_moneyness"]
    for ours, theirs in (("delta_per_1pct_spot", "delta"), ("gamma_per_1pct_spot_squared", "gamma"), ("vega_per_vol_point", "vega"), ("rho_per_10bp", "rho"), ("dividend_per_10bp", "dividend")):
        stderr_key = ours.replace("per_1pct_spot_squared", "stderr").replace("_per_1pct_spot", "_stderr").replace("_per_vol_point", "_stderr").replace("_per_10bp", "_stderr")
        # a bumped Greek divides the rounding of two prices by the bump, and pricing.json may have been written on another machine:
        # 1e-6 relative is far above that rounding and more than three orders below the standard errors
        assert_json_close({theirs: got[ours], f"{theirs}_stderr": got[stderr_key]}, {theirs: rows[theirs]["per_unit_notional"], f"{theirs}_stderr": rows[theirs]["stderr"]}, rel=1e-6)


# Surrogate caches, staging
def test_touching_the_network_files_invalidates_the_surrogate_caches(monkeypatch, tmp_path):
    source = state.SURROGATE_DIR
    if not (source / "model.pt").exists():
        pytest.skip("results/surrogate/model.pt missing: run scripts/train_surrogate.py")
    for name in ("model.pt", "model.json"):
        shutil.copy(source / name, tmp_path / name)
    monkeypatch.setattr(state, "SURROGATE_DIR", tmp_path)
    import autocall.surrogate as surrogate

    loads = []
    real = surrogate.load_surrogate
    monkeypatch.setattr(surrogate, "load_surrogate", lambda *a, **k: loads.append(a) or real(*a, **k))
    x = (0.2512, 0.4412, 0.0312, 0.0212, 0.6, 5.0)
    rhos = tuple(np.linspace(0.0, 1.0, 5))
    before = state.surrogate_key()
    legs = state.network_legs(x)
    curve = state.network_coupon_curve(x, rhos, 0.98)
    assert len(loads) == 1 and state.network_legs(x)["A"] == legs["A"] and len(loads) == 1
    state.network_coupon_curve(x, rhos, 0.98)
    assert len(loads) == 1
    for name in ("model.pt", "model.json"):
        stamp = (tmp_path / name).stat().st_mtime_ns + 5 * 10**9
        os.utime(tmp_path / name, ns=(stamp, stamp))  # touched: same bytes, new modification time
        assert state.surrogate_key() != before
        n = len(loads)
        assert state.network_legs(x)["A"] == legs["A"]
        assert len(loads) == n + 1, f"touching {name} did not reload the network"
        np.testing.assert_array_equal(state.network_coupon_curve(x, rhos, 0.98), curve)
        assert len(loads) == n + 1  # the curve was recomputed on the already reloaded network
        before = state.surrogate_key()


def test_the_tests_read_the_staged_results_directory(tmp_path):
    """Under AUTOCALL_RESULTS_DIR (the staging copy of scripts/refresh.py) the app and these tests read the same staged files."""
    code = (
        "import sys; sys.path.insert(0, 'tests'); import test_app as t; "
        "print(t.METRICS); print(t.RESULTS); print(t.state.METRICS); print(t.state.RESULTS); print(t.state.SURROGATE_DIR)"
    )
    staged = tmp_path / "staged"
    env = {**os.environ, "AUTOCALL_RESULTS_DIR": str(staged)}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr[-2000:]
    lines = out.stdout.strip().splitlines()[-5:]
    staged = staged.resolve()
    assert [Path(x) for x in lines] == [staged / "metrics", staged, staged / "metrics", staged, staged / "surrogate"]
    assert (METRICS, RESULTS) == (state.METRICS, state.RESULTS)  # and in this process, whatever it points at


# Shared contracts, snapshot fallback, running refresh
def test_round_down_5bp_is_the_pricing_rule_and_keeps_the_sign_of_a_negative_coupon():
    rng = np.random.default_rng(5)
    for coupon in rng.uniform(0.0, 0.3, size=200):
        assert state.round_down_5bp(float(coupon)) == round_down_coupon(float(coupon))
    assert state.round_down_5bp(0.0675) == 0.0675 == round_down_coupon(0.0675)  # a coupon on the grid stays on it
    negative = state.round_down_5bp(-0.0123)
    assert negative == -round_down_coupon(0.0123) and negative < 0.0  # the sign is put back (round_down_coupon refuses a negative coupon)
    assert math.copysign(1.0, state.round_down_5bp(-1e-12)) == 1.0 and state.round_down_5bp(0.0) == 0.0  # no negative zero on the page


def test_the_live_hedge_is_the_risk_module_convention_on_the_delta_and_on_its_standard_error():
    rng = np.random.default_rng(8)
    for delta, se, spot in zip(rng.normal(0.0, 0.01, 20), rng.uniform(1e-5, 1e-3, 20), rng.uniform(3000.0, 9000.0, 20)):
        contracts, hedge_se = state.fesx_contracts(float(delta), float(se), float(spot))
        assert contracts == pytest.approx(risk_fesx_contracts(-state.NOTIONAL * float(delta), float(spot))["contracts"], rel=1e-14)
        assert hedge_se == pytest.approx(abs(risk_fesx_contracts(-state.NOTIONAL * float(se), float(spot))["contracts"]), rel=1e-14)
    assert state.fesx_contracts(0.001, None, 6000.0)[1] is None


def test_the_fallback_snapshot_is_never_a_compact_record(monkeypatch):
    """A compact record (data/processed archive of an older calibration: no quotes) is skipped in the fallback and refused as the
    pointer's snapshot; with nothing else to read the page shows no number."""
    market = state.get_market()
    compact = dataclasses.replace(market, quotes=None)
    assert compact.is_compact
    days = [datetime(2026, 10, d).date() for d in (19, 20, 21, 22, 23)]
    kinds = {f"market_{d:%Y%m%d}.json": "full" for d in days}
    loaded = []

    def run(kind_of: dict, load):
        monkeypatch.setattr(state, "resolve_market_date", lambda valuation_date=None: days[-1] if valuation_date is None else valuation_date)
        monkeypatch.setattr(state, "list_processed_dates", lambda: list(days))
        monkeypatch.setattr(state, "record_kind", lambda path: kind_of[Path(path).name])
        monkeypatch.setattr(state, "load_snapshot", lambda source: loaded.append(source[0]) or load(source))
        loaded.clear()
        return state.live_market()

    def damaged_newest(source):
        if source[0] == days[-1].isoformat():
            raise ValueError("Expecting ',' delimiter")
        return market

    # the newest is damaged, the one before it is compact: the fallback goes on to the 21st, and never loads the compact one
    out = run({**kinds, "market_20261022.json": "compact"}, damaged_newest)
    assert out.source[0] == "2026-10-21" and not out.snapshot.is_compact and "20261023" in out.problem and "2026-10-22" not in loaded
    # the pointer's own record is compact: not priced on, the newest full older one is used and the page says why
    out = run({**kinds, "market_20261023.json": "compact"}, lambda source: compact if source[0] == days[-1].isoformat() else market)
    assert out.source[0] == "2026-10-22" and "compact" in out.problem
    # a record labelled full that loads without quotes is refused after loading
    out = run(kinds, lambda source: compact if source[0] in (days[-1].isoformat(), days[-2].isoformat()) else market)
    assert out.source[0] == "2026-10-21"
    # nothing readable and full: no number at all
    with pytest.raises(FileNotFoundError, match="no older full processed snapshot"):
        run({k: "compact" for k in kinds}, lambda source: compact)


def test_the_real_compact_records_on_disk_are_never_the_page_s_snapshot():
    kinds = list_record_kinds()
    compact = [d for d, kind in kinds.items() if kind == "compact"]
    if not compact:
        pytest.skip("no compact record in data/processed")
    live = state.live_market()
    assert live.snapshot.quotes is not None and not live.snapshot.is_compact
    assert kinds[datetime.fromisoformat(live.source[0]).date()] == "full"


def stamp(delta: timedelta) -> str:
    return (datetime.now(timezone.utc) - delta).isoformat(timespec="seconds")


def test_a_running_status_written_here_is_judged_by_the_run_lock_and_one_from_github_by_its_age(monkeypatch, tmp_path):
    monkeypatch.setattr(state, "RESULTS", tmp_path)
    local = {"status": "running", "host": "local", "valuation_date": "2026-10-23"}
    assert state.run_lock_held() is False  # no lock file: nothing holds it
    lock = runlock.RunLock(tmp_path / runlock.LOCK_NAME, "test").acquire()
    try:
        assert state.run_lock_held() is True
        sentences, outcome, _ = sections._refresh_sentences({**local, "started_at": stamp(timedelta(hours=20))})
        assert outcome == "ok" and "run lock is held" in sentences[0]  # 20 hours old and alive: a laptop that slept
        sentences, outcome, _ = sections._refresh_sentences({**local, "started_at": None})
        assert outcome == "ok" and "start time not recorded" in sentences[0]
    finally:
        lock.release()
    sentences, outcome, _ = sections._refresh_sentences({**local, "started_at": stamp(timedelta(minutes=1))})
    assert outcome == "failed" and "no longer running" in sentences[0] and "lock is free" in sentences[0]  # dead at once, however recent
    github = {"status": "running", "host": "github-actions", "valuation_date": "2026-10-23"}  # no lock on a runner: the age rule
    assert sections._refresh_sentences({**github, "started_at": stamp(timedelta(hours=1))})[1] == "ok"
    sentences, outcome, _ = sections._refresh_sentences({**github, "started_at": stamp(timedelta(hours=refresh_contract.RUNNING_STALE_HOURS + 1))})
    assert outcome == "failed" and f"has not finished after {refresh_contract.RUNNING_STALE_HOURS} hours" in sentences[0]
    monkeypatch.setattr(state, "run_lock_held", lambda: None)  # a lock that cannot be probed: the age rule again, for a local status too
    assert sections._refresh_sentences({**local, "started_at": stamp(timedelta(hours=refresh_contract.RUNNING_STALE_HOURS + 1))})[1] == "failed"
    assert sections._refresh_sentences({**local, "started_at": stamp(timedelta(minutes=5))})[1] == "ok"


def test_a_running_status_whose_run_died_under_another_writers_lock_is_not_shown_running(monkeypatch, tmp_path):
    """The rule of scripts/refresh.py `running_elsewhere`: the lock held by another pid than the status's (a
    short writer such as the daily Eurex fetch, after the refresh died) means the refresh is no longer running."""
    monkeypatch.setattr(state, "RESULTS", tmp_path)
    lock = runlock.RunLock(tmp_path / runlock.LOCK_NAME, "daily eurex fetch").acquire()  # its record names this pid
    try:
        dead = {"status": "running", "host": "local", "pid": 99999999, "started_at": stamp(timedelta(minutes=50))}
        assert state.run_alive(dead, datetime.now(timezone.utc)) == (False, state.LOCK_OTHER)
        sentences, outcome, _ = sections._refresh_sentences(dead)
        assert outcome == "failed" and "no longer running" in sentences[0] and "another process holds the run lock" in sentences[0]
        own = {**dead, "pid": os.getpid(), "started_at": stamp(timedelta(hours=20))}  # the holder's own run: alive, however old
        assert state.run_alive(own, datetime.now(timezone.utc)) == (True, state.LOCK_HELD)
        assert sections._refresh_sentences(own)[1] == "ok"
    finally:
        lock.release()


def test_the_banner_of_a_local_running_refresh_follows_the_lock(monkeypatch):
    status = {**STATUS_OK, "status": "running", "host": "local", "started_at": stamp(timedelta(hours=30)), "finished_at": None}
    monkeypatch.setattr(state, "refresh_status", lambda: status)
    monkeypatch.setattr(state, "run_lock_held", lambda: True)
    at = launch()
    assert not at.exception
    assert any("A refresh is running" in e.value and "run lock is held" in e.value for e in [*at.info, *at.warning])
    monkeypatch.setattr(state, "run_lock_held", lambda: False)
    assert "no longer running" in warning_with(launch(), "Market snapshot of")


# Variants on common random numbers
def test_compare_pairs_runs_that_share_their_paths_and_labels_the_others_independent():
    market = state.get_market()
    spec = AutocallSpec(maturity_years=5, obs_per_year=1, coupon_rate=0.0)
    perf = simulate_black_scholes(0.2, market.fwd, market.spot, spec.obs_times(), 40_000, 11, True)
    df = np.exp(-0.03 * spec.obs_times())
    a, b = state.evaluate_paths(perf, spec, df, 0.98), state.evaluate_paths(perf, spec.with_(memory=False), df, 0.98)
    a["paths_id"] = b["paths_id"] = ("same random numbers",)
    ref_a, ref_b = (price_note(perf, s, df, True, 0.98, return_influence=True) for s in (spec, spec.with_(memory=False)))
    assert np.array_equal(a["influence"], ref_a["coupon_influence"])  # the engine's influence, not a restated formula
    delta, se, how = state.compare(a, b)
    assert how == state.PAIRED == "paired" and delta == pytest.approx(1e4 * (ref_b["coupon"] - ref_a["coupon"]), rel=1e-12)
    assert se == pytest.approx(1e4 * mc_estimate(ref_b["coupon_influence"] - ref_a["coupon_influence"], True)[1], rel=1e-12)
    independent = 1e4 * math.hypot(a["coupon_se"], b["coupon_se"])
    assert se < 0.5 * independent  # the noise common to the two coupons cancels
    other = state.compare(a, {**b, "paths_id": ("other random numbers",)})
    assert other[2] == state.INDEPENDENT == "independent" and other[1] == pytest.approx(independent) and other[0] == delta
    assert state.compare(a, {k: v for k, v in b.items() if k != "paths_id"})[2] == "independent"  # no identity recorded: not assumed
    assert state.compare(a, a) == (0.0, 0.0, "paired")


def test_the_paths_identity_follows_the_grid_the_paths_the_seed_and_the_market_not_the_terms():
    key, terms = state.market_source(), state.spec_terms(BASE_SPEC)
    n = 4_000
    base = state.evaluate("index", terms, TARGET_PRICE, 0.0, n, 3, None, key)["paths_id"]
    assert state.evaluate("index", {**terms, "memory": False, "protection_barrier": 0.7}, 0.97, 0.001, n, 3, None, key)["paths_id"] == base
    for changed in (
        state.evaluate("index", {**terms, "maturity_years": 6}, TARGET_PRICE, 0.0, n, 3, None, key)["paths_id"],
        state.evaluate("index", {**terms, "obs_per_year": 2}, TARGET_PRICE, 0.0, n, 3, None, key)["paths_id"],
        state.evaluate("index", terms, TARGET_PRICE, 0.0, n, 4, None, key)["paths_id"],
        state.evaluate("index", terms, TARGET_PRICE, 0.0, n + 2, 3, None, key)["paths_id"],
    ):
        assert changed != base


def test_variants_on_the_published_snapshot_equal_the_sensitivity_rows_at_400k_paths():
    """At 400,000 paths and the reference seed, the difference with the base and its paired standard error are those of
    results/metrics/sensitivity.json (same paths, same code), for memory off, protection 70%, coupon barrier 90% and the step-down."""
    sens = load_metrics_file("sensitivity.json")
    mc, settings = sens["settings"]["mc"], sens["settings"]
    market = state.get_market()
    if settings.get("valuation_date") != market.valuation_date.isoformat() or (mc["n_paths"], mc["seed"], mc["antithetic"]) != (400_000, REF_SEED, True):
        pytest.skip("sensitivity.json does not describe the live snapshot on the reference grid")
    terms, key = state.spec_terms(BASE_SPEC), state.market_source()
    by_id = {r["id"]: r for r in sens["rows"] if r["model"] == "local_vol"}  # ids, which name the variant, rather than the labels, which are prose
    ids = ("memory|memory|off", "protection_barrier|protection_barrier|0.7", "coupon_barrier|coupon_barrier|0.9", "autocall_trigger|trigger_step_down_per_year|0.05")
    base = state.evaluate("index", terms, TARGET_PRICE, 0.0, 400_000, REF_SEED, None, key)
    # the coupon solved here against the one in sensitivity.json: equal up to the rounding of another machine
    assert_json_close({k: base[k] for k in ("coupon", "coupon_se")}, {k: by_id["base|none|base"][k] for k in ("coupon", "coupon_se")})
    for label in ids:
        row = by_id[label]
        variant = {k: v for k, v in row["spec"].items() if k in terms}
        ev = state.evaluate("index", variant, TARGET_PRICE, 0.0, 400_000, REF_SEED, None, key)
        delta, se, how = state.compare(base, ev)
        assert how == "paired"
        assert abs(delta - row["delta_vs_base_bp"]) < 0.05 and abs(se - row["delta_vs_base_paired_se_bp"]) < 0.01, (label, delta, se)


def compare_frame(at: AppTest) -> pd.DataFrame:
    for t in tab(at, "Compare").table:
        if "Solved coupon (p.a.)" in t.value.index:
            return t.value
    raise AssertionError("no variant table in the Compare tab")


DELTA_ROW = "Coupon minus the first pin's"


def pins_of(at: AppTest) -> list:
    return at.session_state[sections.PINS_KEY]


def pin_now(at: AppTest) -> AppTest:
    return at.button(key="pin_current").click().run()


def fast_app() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
    return at.select_slider(key="n_paths").set_value(FAST_PATHS).run()


def test_pinning_the_base_then_memory_off_gives_two_paired_columns_and_a_third_independent_one():
    at = fast_app()
    assert any("Nothing pinned yet" in i.value for i in tab(at, "Compare").info)
    pin_now(at)
    at.toggle(key="memory").set_value(False).run()
    pin_now(at)
    assert not at.exception and len(pins_of(at)) == 2
    frame = compare_frame(at)
    assert list(frame.columns) == ["A", "B"] and frame.loc[DELTA_ROW, "A"] == "(reference)"
    first, second = (state.evaluate_inputs(p.inputs) for p in pins_of(at))
    delta, se, how = state.compare(first, second)
    assert how == "paired" and frame.loc[DELTA_ROW, "B"] == f"{delta:+.1f} bp (s.e. {se:.2f}, paired)"
    assert frame.loc["Terms that differ from the first pin", "A"] == "reference" and frame.loc["Terms that differ from the first pin", "B"] == "memory off"
    assert se < 0.5 * 1e4 * math.hypot(first["coupon_se"], second["coupon_se"])
    assert frame.loc["Solved coupon (p.a.)", "B"].startswith(sections.pct(second["coupon"], 3))
    assert frame.loc["Quoted coupon (rounded down to 5 bp)", "B"] == sections.pct(state.round_down_5bp(second["coupon"]))
    assert len(tab(at, "Compare").get("image")) == 1  # the bars of the differences
    at.slider(key="maturity").set_value(6).run()  # another observation grid: the paths are not shared
    pin_now(at)
    frame = compare_frame(at)
    assert list(frame.columns) == ["A", "B", "C"] and "independent" in frame.loc[DELTA_ROW, "C"] and "paired" in frame.loc[DELTA_ROW, "B"]
    assert "maturity 6y" in frame.loc["Terms that differ from the first pin", "C"]
    assert any("independent" in c.value.lower() and "combined" in c.value for c in tab(at, "Compare").caption)


def test_pins_keep_their_terms_label_edits_and_survive_a_tab_change_and_the_worst_of_round_trip():
    at = fast_app()
    pin_now(at)
    at.toggle(key="memory").set_value(False).run()
    pin_now(at)
    before = list(pins_of(at))
    at.text_input(key=f"pin_label_{before[1].id}").set_value("No memory").run()
    assert list(compare_frame(at).columns) == ["A", "No memory"]
    at.session_state[sections.TAB_KEY] = "History"
    at.run()
    at.radio(key="underlying").set_value("worstof").run()
    assert not at.exception and pins_of(at) == before  # the index pins are untouched by a switch to the worst-of
    assert list(compare_frame(at).columns) == ["A", "No memory"]
    at.radio(key="underlying").set_value("index").run()
    assert pins_of(at) == before and list(compare_frame(at).columns) == ["A", "No memory"]
    at.button(key=f"pin_remove_{before[0].id}").click().run()
    assert [p.id for p in pins_of(at)] == [before[1].id]
    at.button(key="pins_clear").click().run()
    assert pins_of(at) == [] and any("Nothing pinned yet" in i.value for i in tab(at, "Compare").info)


def test_a_pin_is_refused_beyond_four_and_when_the_terms_are_already_pinned():
    at = fast_app()
    pin_now(at)
    pin_now(at)  # the same terms again
    assert len(pins_of(at)) == 1 and any("already pinned as A" in c.value for c in tab(at, "Compare").caption)
    for protection in (55, 65, 70):
        at.slider(key="protection").set_value(protection).run()
        pin_now(at)
    assert len(pins_of(at)) == sections.MAX_PINS == 4
    assert at.button(key="pin_current").disabled and all(at.button(key=f"preset_{n}").disabled for n in state.PRESETS)
    assert compare_frame(at).shape[1] == 4


def test_one_click_presets_pin_the_current_terms_first_then_the_variant_and_keep_the_non_call_months():
    at = fast_app()
    at.button(key="preset_memory_off").click().run()
    assert [p.label for p in pins_of(at)] == ["A", "Memory off"] and not at.exception
    a, b = pins_of(at)
    assert a.inputs.spec == BASE_SPEC.with_(coupon_rate=a.inputs.spec.coupon_rate) and b.inputs.spec.memory is False
    assert "paired" in compare_frame(at).loc[DELTA_ROW, "Memory off"]
    at.button(key="preset_protection_up").click().run()
    assert [p.label for p in pins_of(at)][-1] == "Protection +10 pts" and pins_of(at)[-1].inputs.spec.protection_barrier == pytest.approx(0.7)
    at.button(key="preset_memory_off").click().run()  # pinning the same variant again
    assert len(pins_of(at)) == 3 and any("already pinned" in c.value for c in tab(at, "Compare").caption)
    at.toggle(key="memory").set_value(False).run()  # a preset that does not apply to the current terms is disabled
    assert at.button(key="preset_memory_off").disabled and not at.button(key="preset_protection_down").disabled


def test_presets_move_one_term_keep_the_non_call_months_and_respect_the_bounds():
    base = BASE_SPEC
    assert state.preset_spec(base, "memory_off") == base.with_(memory=False) and state.preset_spec(base.with_(memory=False), "memory_off") is None
    assert state.preset_spec(base, "protection_down").protection_barrier == 0.5 and state.preset_spec(base, "protection_up").protection_barrier == 0.7
    assert state.preset_spec(base.with_(protection_barrier=0.3), "protection_down") is None and state.preset_spec(base.with_(protection_barrier=1.0), "protection_up") is None
    assert state.preset_spec(base, "coupon_barrier_down").coupon_barrier == 0.7 and state.preset_spec(base, "coupon_barrier_up").coupon_barrier == 0.9
    assert state.preset_spec(base.with_(coupon_barrier=1.0), "coupon_barrier_up") is None and state.preset_spec(base.with_(coupon_barrier=0.3), "coupon_barrier_down") is None
    assert state.preset_spec(base, "step_down_5").trigger_step_down == 0.05 and state.preset_spec(base.with_(trigger_step_down=0.05), "step_down_5") is None
    semi = state.preset_spec(base, "semi_annual")
    assert (semi.obs_per_year, semi.first_call_obs, state.noncall_months(semi)) == (2, 2, 12)
    assert state.preset_spec(semi, "semi_annual") is None
    assert state.preset_spec(base, "maturity_down").maturity_years == 4 and state.preset_spec(base, "maturity_up").maturity_years == 6
    assert state.preset_spec(base.with_(maturity_years=2), "maturity_down") is None and state.preset_spec(base.with_(maturity_years=9), "maturity_up") is None
    quarterly = base.with_(obs_per_year=4, first_call_obs=19)  # month 57 of a 5-year quarterly note
    assert state.noncall_months(quarterly) == 57
    shorter = state.preset_spec(quarterly, "maturity_down")  # 4 years: the last callable month is 45
    assert state.noncall_months(shorter) == 45 and shorter.first_call_obs == 15
    annual = state.preset_spec(quarterly, "semi_annual")
    assert state.noncall_months(annual) == 54 and annual.obs_per_year == 2  # 57 snapped to the nearest valid semi-annual month


def test_five_variants_at_100k_paths_price_in_a_second_and_a_half_with_the_paths_simulated():
    market_key = state.market_source()
    seed = 777_001  # no other test uses it: the paths and the evaluations are computed here
    base = state.Inputs(INDEX_NAME, BASE_SPEC, TARGET_PRICE, 0.0, 100_000, seed, None, market_key)
    variants = [base] + [dataclasses.replace(base, spec=state.preset_spec(BASE_SPEC, n)) for n in ("memory_off", "protection_up", "coupon_barrier_up", "step_down_5")]
    pins = [sections.Pin(i + 1, "ABCDE"[i], v) for i, v in enumerate(variants)]
    load = os.getloadavg()
    start = time.perf_counter()
    frame, evs, versus = sections.variant_table(pins, list("ABCDE"))
    elapsed = time.perf_counter() - start
    print(f"5 variants at 100k paths: {elapsed:.2f} s (one simulation included), load average {load[0]:.1f}/{load[1]:.1f}/{load[2]:.1f}")
    assert frame.shape[1] == 5 and all(c is not None and c[2] == "paired" for c in versus[1:])
    if quiet_machine():
        assert elapsed < 1.5, f"{elapsed:.2f} s (load average {load[0]:.1f}); a first prototype took 0.85 s"


INDEX_NAME = state.INDEX


def test_the_variant_table_reports_a_pin_that_cannot_be_priced_and_the_worst_of_pins_pair_on_one_basket():
    base = state.Inputs(INDEX_NAME, BASE_SPEC, TARGET_PRICE, 0.0, FAST_PATHS, REF_SEED, None, state.market_source())
    never_paid = dataclasses.replace(base, spec=BASE_SPEC.with_(coupon_barrier=1e9))  # a coupon barrier no path reaches: no coupon annuity, no solved coupon
    frame, evs, versus = sections.variant_table([sections.Pin(1, "A", base), sections.Pin(2, "B", never_paid)], ["A", "B"])
    assert evs[0] is not None and evs[1] is None and versus == [None, None]
    assert frame.loc["Solved coupon (p.a.)", "B"].startswith("cannot be priced (ValueError: coupon annuity is not positive") and frame.loc["Expected life (years)", "B"] == "n/a"
    assert frame.loc["Solved coupon (p.a.)", "A"].endswith("bp)") and frame.loc[DELTA_ROW, "B"] == "n/a" and frame.loc[DELTA_ROW, "A"] == "(reference)"
    basket = state.Basket(tuple(realised(state.WINDOW_LONGEST)["vols"]), 0.4, 0.03, 0.02)
    wo = state.Inputs(state.WORSTOF, BASE_SPEC, TARGET_PRICE, 0.0, FAST_PATHS, REF_SEED, basket, None)
    wo_off = dataclasses.replace(wo, spec=BASE_SPEC.with_(memory=False))
    frame, evs, versus = sections.variant_table([sections.Pin(1, "A", wo), sections.Pin(2, "B", wo_off)], ["A", "B"])
    assert versus[1][2] == "paired" and frame.loc["Terms that differ from the first pin", "B"] == "memory off"
    assert frame.loc["Underlying, snapshot, paths", "A"] == f"Worst-of, realised inputs, {FAST_PATHS // 1000}k paths, seed {REF_SEED}"
    other = dataclasses.replace(wo_off, basket=dataclasses.replace(basket, corr=0.5))  # another correlation: other random numbers' covariance, so not the same paths
    assert sections.variant_table([sections.Pin(1, "A", wo), sections.Pin(2, "B", other)], ["A", "B"])[2][1][2] == "independent"
    assert state.describe_difference(other, wo) == "memory off, basket inputs"
    assert state.describe_difference(wo, wo) == "same as A" and state.describe_difference(base, wo) == "Euro Stoxx 50"


# Outcomes for the client, payoff at maturity
def outcome_frame(at: AppTest) -> pd.DataFrame:
    for t in tab(at, "Pricing").table:
        if "Q, risk-neutral" in t.value.columns:
            return t.value
    raise AssertionError("no 'Outcomes for the client' table in the Pricing tab")


def page_inputs(monkeypatch) -> list:
    seen, real = [], state.evaluate_inputs
    monkeypatch.setattr(state, "evaluate_inputs", lambda inputs: seen.append(inputs) or real(inputs))
    return seen


def cell_pct(text: str) -> float:
    return float(re.match(r"-?[\d.,]+", text).group().replace(",", "")) / 100.0


def test_the_outcome_table_adds_up_to_one_and_reads_the_run_and_the_history(monkeypatch):
    seen = page_inputs(monkeypatch)
    at = launch()
    assert not at.exception
    inputs = seen[-1]
    ev = state.evaluate_inputs(inputs)
    coupon = percent(metric(at, "Quoted coupon"))
    frame = outcome_frame(at)
    assert list(frame.columns) == ["Outcome", "Client receives", "Q, risk-neutral", "P, one realised history"]
    # raw values: the Q of the rows add up to one and the first row is the end probability of the first observation
    history = state.backtest(state.INDEX, inputs.terms, coupon, asof=state.get_market().valuation_date.isoformat())
    rows = state.client_outcomes(ev, inputs.spec, history)
    assert abs(sum(r["q"] for r in rows) - 1.0) <= 1e-9 and abs(sum(r["p"] for r in rows) - 1.0) <= 1e-9
    assert rows[0]["key"] == "called_1" and rows[0]["q"] == ev["end_probability"][0] and rows[0]["q_se"] == ev["end_probability_se"][0]
    # the page shows those values
    first = frame.iloc[0]
    assert first["Outcome"].startswith("Called at observation 1 (month 12)")
    assert first["Q, risk-neutral"] == f"{sections.pct(ev['end_probability'][0])} (s.e. {sections.se_pt(ev['end_probability_se'][0])})"
    assert frame.iloc[-1].tolist()[0] == "All outcomes" and frame.iloc[-1]["Q, risk-neutral"] == "100.00%" and frame.iloc[-1]["P, one realised history"] == "100.00%"
    assert abs(sum(cell_pct(x) for x in frame["Q, risk-neutral"].iloc[:-1]) - 1.0) < 5e-4  # rounded cells
    assert abs(sum(cell_pct(x) for x in frame["P, one realised history"].iloc[:-1]) - 1.0) < 5e-4
    # P is the History tab's: called at the first callable date, capital loss
    outcomes = table_with(at, "Matured with a capital loss").set_index("Statistic")["Value"]
    assert first["P, one realised history"] == outcomes["Called at the first callable date"]
    assert frame[frame["Outcome"].str.startswith("Matured below")]["P, one realised history"].iloc[0] == outcomes["Matured with a capital loss"]
    assert frame[frame["Outcome"].str.startswith("Matured below")]["Q, risk-neutral"].iloc[0].startswith(sections.pct(ev["p_loss"]))
    assert ("on average" in frame.iloc[-2]["Client receives"]) == (ev["loss_given_loss"] is not None)  # the mean redemption below the barrier, when a path loses capital
    captions = " ".join(c.value for c in at.caption)
    assert "Q: probabilities under the pricing (risk-neutral) model" in captions and "one realised history" in captions and "independent windows" in captions


def test_the_outcome_table_shows_no_history_for_a_coupon_that_is_not_positive():
    at = launch()
    at.radio(key="coupon_mode").set_value(sections.COUPON_CUSTOM).run()
    at.number_input(key="coupon_custom").set_value(0.0).run()
    assert not at.exception
    frame = outcome_frame(at)
    assert set(frame["P, one realised history"]) == {"n/a"} and frame.iloc[-1]["Q, risk-neutral"] == "100.00%"
    assert any("P needs a positive coupon" in c.value for c in at.caption)


def test_the_outcome_classes_of_the_run_partition_the_notes_alive_at_maturity_and_follow_product_py():
    market = state.get_market()
    spec = AutocallSpec(maturity_years=4, obs_per_year=2, coupon_barrier=0.8, protection_barrier=0.6, coupon_rate=0.0)
    perf = simulate_black_scholes(0.25, market.fwd, market.spot, spec.obs_times(), 60_000, 5, True)
    ev = state.evaluate_paths(perf, spec, np.exp(-0.03 * spec.obs_times()), 0.98)
    alive = ev["p_alive"]
    assert ev["p_matured_par"] + ev["p_loss"] == pytest.approx(alive, abs=1e-12)
    assert ev["p_matured_par_coupon"] + ev["p_matured_par_no_coupon"] == pytest.approx(ev["p_matured_par"], abs=1e-12)
    assert sum(ev["end_probability"][:-1]) + alive == pytest.approx(1.0, abs=1e-12)
    # the classes by the payoff of product.py, on the final performances of the notes alive at maturity
    redemption, units = state.maturity_cash(ev["final_alive"], spec)
    n = perf.shape[0]
    assert ev["p_matured_par_coupon"] == pytest.approx(float(((redemption >= 1.0) & (units > 0)).sum()) / n, abs=1e-12)
    assert ev["p_matured_par_no_coupon"] == pytest.approx(float(((redemption >= 1.0) & (units <= 0)).sum()) / n, abs=1e-12)
    # and the classification is product.cashflow_components itself, whatever the earlier history of the path
    for final in (0.3, 0.59, 0.6, 0.75, 0.8, 0.95, 1.2):
        red, unit = state.maturity_cash([final], spec)
        for earlier in (-1.0, 0.0, 0.5, 0.85, 0.9):  # below the coupon barrier, at it, above it: never called below the 100% trigger
            path = np.full((1, spec.n_obs), earlier)
            path[0, -1] = final
            cf = cashflow_components(path, spec)
            assert cf.end_obs[0] == spec.n_obs - 1
            assert red[0] == cf.redemption[0, -1] and (unit[0] > 0) == (cf.coupon_units[0, -1] > 0)


def test_the_payoff_at_maturity_is_cashflow_components_of_product_py_not_a_restated_rule():
    spec = BASE_SPEC.with_(coupon_rate=0.0672)
    levels = np.array([0.0, 0.3, spec.protection_barrier - 1e-9, spec.protection_barrier, 0.7, spec.coupon_barrier - 1e-9, spec.coupon_barrier, 1.0, 1.3])
    cash = charts.maturity_cashflows(spec, spec.coupon_rate, levels)
    for name, earlier in (("paid", spec.coupon_barrier), ("missed", 0.0)):  # a history of the paths built here, not by the module
        perf = np.full((levels.size, spec.n_obs), earlier)
        perf[:, -1] = levels
        cf = cashflow_components(perf, spec)
        assert (cf.end_obs == spec.n_obs - 1).all()
        want = cf.redemption[:, -1] + spec.coupon_rate / spec.obs_per_year * cf.coupon_units[:, -1]
        np.testing.assert_allclose(cash[name], want, rtol=0, atol=1e-15)
    # shape of the payoff, read off the spec: the principal below the protection barrier, the coupon from the coupon barrier
    below, above = levels < spec.protection_barrier, levels >= spec.protection_barrier
    np.testing.assert_allclose(cash["paid"][below], levels[below], atol=1e-15)
    assert (cash["paid"][above & (levels < spec.coupon_barrier)] == 1.0).all()
    paid_at_barrier = cash["paid"][levels >= spec.coupon_barrier]
    assert (paid_at_barrier == 1.0 + spec.coupon_rate).all()  # one coupon: the earlier ones were paid on their dates
    missed_at_barrier = cash["missed"][levels >= spec.coupon_barrier]
    assert (missed_at_barrier == 1.0 + spec.n_obs * spec.coupon_rate).all()  # memory: every coupon of the life is paid now
    fig = charts.payoff_at_maturity(spec, spec.coupon_rate)
    lines = {line.get_label(): line for line in fig.axes[0].lines if line.get_label().startswith("Earlier")}
    assert len(lines) == 2
    x = 100.0 * np.linspace(0.0, 1.5, 301)
    drawn = charts.maturity_cashflows(spec, spec.coupon_rate, x / 100.0)
    for label, name in (("Earlier coupons were paid", "paid"), ("Earlier coupons were missed (memory pays them now)", "missed")):
        np.testing.assert_allclose(lines[label].get_ydata(), 100.0 * drawn[name])  # the figure plots those cash flows
    assert fig.axes[0].get_xlabel().startswith("Final performance") and "Cash received at maturity" in fig.axes[0].get_ylabel()


def test_the_payoff_without_memory_is_one_curve_and_a_note_that_cannot_be_called_below_its_coupon_barrier_has_no_paid_history():
    no_memory = BASE_SPEC.with_(memory=False, coupon_rate=0.05)
    cash = charts.maturity_cashflows(no_memory, 0.05, [0.9])
    assert cash["paid"][0] == cash["missed"][0] == 1.0 + 0.05
    assert len([line for line in charts.payoff_at_maturity(no_memory, 0.05).axes[0].lines if line.get_label().startswith(("Earlier", "Principal"))]) == 1
    athena = BASE_SPEC.with_(coupon_barrier=1.0, coupon_rate=0.05)  # trigger = coupon barrier: at the barrier the note is called, so no earlier coupon was paid and kept alive
    assert np.isnan(charts.maturity_cashflows(athena, 0.05, [1.1])["paid"]).all()
    assert len(charts.payoff_at_maturity(athena, 0.05).axes[0].lines) >= 1


def test_the_pricing_tab_draws_the_split_last_bar_and_the_extrapolation_line(monkeypatch):
    drawn = {}
    real_end, real_hist = charts.end_probability, charts.terminal_histogram
    monkeypatch.setattr(charts, "end_probability", lambda *a, **k: drawn.setdefault("end", []).append((a, k)) or real_end(*a, **k))
    monkeypatch.setattr(charts, "terminal_histogram", lambda *a, **k: drawn.setdefault("hist", []).append((a, k)) or real_hist(*a, **k))
    seen = page_inputs(monkeypatch)
    at = launch()
    assert not at.exception
    ev = state.evaluate_inputs(seen[-1])
    (_args, kwargs), = [x for x in drawn["end"] if "maturity_split" in x[1]][:1]  # the Pricing tab's chart; the History tab's has no split
    par, par_se, loss, loss_se = kwargs["maturity_split"]
    assert (par, par_se, loss, loss_se) == (ev["p_matured_par"], ev["p_matured_par_se"], ev["p_loss"], ev["p_loss_se"])
    assert par + loss == pytest.approx(ev["end_probability"][-1], abs=1e-12)  # the stack is as high as the unsplit bar
    (args, _kw), = drawn["hist"][:1]
    assert args[3] == ev["low_perf"] == pytest.approx(state.lowest_quoted_perf(state.get_market(), seen[-1].spec.maturity_years))


# Fit of the surface, launch window, non-call months
def staged_metrics(monkeypatch, tmp_path, **edits):
    """results/metrics copied to `tmp_path` (the app reads it there) with an edit applied to <name>.json: a function that changes the
    record in place, a dict that replaces the file, or "delete" that removes it."""
    for path in METRICS.glob("*.json"):
        shutil.copy(path, tmp_path / path.name)
    for name, edit in edits.items():
        path = tmp_path / f"{name}.json"
        if edit == "delete":
            path.unlink(missing_ok=True)
        elif isinstance(edit, dict):
            path.write_text(json.dumps(edit))
        else:
            record = json.loads(path.read_text()) if path.exists() else {}
            edit(record)
            path.write_text(json.dumps(record))
    monkeypatch.setattr(state, "METRICS", tmp_path)
    return tmp_path


def test_the_fit_residuals_are_market_minus_fitted_and_their_rmse_is_the_calibration_s():
    market = state.get_market()
    fit = state.fit_residuals(market)
    q = market.quotes
    np.testing.assert_allclose(fit["resid"], 100.0 * (q.iv - market.surface.implied_vol(q.k, q.T)), rtol=0, atol=0)
    assert fit["n"] == q.n == len(fit["resid"]) and fit["max_abs"] == np.abs(fit["resid"]).max()
    assert fit["rmse"] == pytest.approx(fit_rmse_vol_points(market), rel=1e-12)  # the unweighted RMSE the snapshot module computes
    assert set(np.unique(fit["bucket"])) <= set(range(len(state.FIT_BUCKETS))) and fit["bucket"].shape == q.T.shape
    for i, (lo, hi) in enumerate(state.FIT_BUCKETS):
        assert ((q.T[fit["bucket"] == i] >= lo) & (q.T[fit["bucket"] == i] < hi)).all()
    published = json.loads((METRICS / "calibration.json").read_text()) if (METRICS / "calibration.json").exists() else None
    if published is None or published.get("valuation_date") != market.valuation_date.isoformat():
        pytest.skip("results/metrics/calibration.json does not describe the live snapshot")
    assert abs(fit["rmse"] - published["fit"]["final_rmse_vol_points_unweighted"]) <= 1e-6  # same definition, same quotes, same number
    assert abs(fit["max_abs"] - published["fit"]["final_max_abs_error_vol_points"]) <= 1e-6
    assert fit["n"] == published["quote_counts"]["used"]


def test_the_market_tab_shows_the_fit_against_the_published_calibration():
    at = launch()
    fit = state.fit_residuals(state.get_market())
    assert metric(at, "RMSE of the fit") == f"{fit['rmse']:.3f}" and metric(at, "Largest absolute error") == f"{fit['max_abs']:.2f}"
    assert metric(at, "Quotes in the fit") == f"{fit['n']:,}"
    market_tab = tab(at, "Market")
    assert [s.value for s in market_tab.subheader].count("Fit of the surface to the quotes") == 1
    captions = " ".join(c.value for c in market_tab.caption)
    published = state.published_metrics("calibration.json", state.get_market())[0]
    if published is not None:
        assert "Same RMSE as the published calibration" in captions and "results/metrics/calibration.json" in captions
    ax = charts.fit_residuals(fit["k"], fit["resid"], fit["bucket"], ["a", "b", "c", "d", "e"]).axes[0]
    assert ax.get_xlabel().startswith("Log-moneyness") and "vol points" in ax.get_ylabel() and sum(len(c.get_offsets()) for c in ax.collections) == fit["n"]


def test_the_market_fit_says_when_the_calibration_file_is_not_the_snapshot_s(monkeypatch, tmp_path):
    staged_metrics(monkeypatch, tmp_path, calibration=lambda c: c.update(valuation_date="2000-01-03"))
    captions = " ".join(c.value for c in tab(launch(), "Market").caption)
    assert "Not compared with the published calibration" in captions and "describes the market of 2000-01-03" in captions
    staged_metrics(monkeypatch, tmp_path, calibration=lambda c: c["fit"].update(final_rmse_vol_points_unweighted=c["fit"]["final_rmse_vol_points_unweighted"] + 0.01))
    captions = " ".join(c.value for c in tab(launch(), "Market").caption)
    assert "Published calibration (results/metrics/calibration.json" in captions and "were not fitted on the same quotes" in captions


def history_window_options(at: AppTest) -> list[str]:
    return at.radio(key=sections.LAUNCH_WINDOW_KEY).options


def test_the_index_history_can_start_in_1986_and_then_has_the_published_launches():
    at = launch()
    since_2000, since_first = state.index_launch_starts()
    assert since_2000 == "2000-01-03" and since_first == "1986-12-31"
    assert at.radio(key=sections.LAUNCH_WINDOW_KEY).value == since_2000 and "shared with the worst-of" in history_window_options(at)[0]
    assert "back-calculations" in history_window_options(at)[1] and state.INDEX_LAUNCH in history_window_options(at)[1]
    assert not any("back-calculated" in c.value for c in tab(at, "History").caption)  # the 2000 window has none
    coupon = percent(metric(at, "Quoted coupon"))
    at.radio(key=sections.LAUNCH_WINDOW_KEY).set_value(since_first).run()
    assert not at.exception
    asof = state.get_market().valuation_date
    table = run_backtest(load_sx5e_history().loc[: pd.Timestamp(asof)], BASE_SPEC, coupon, since_first)
    n = int(table_with(at, "Launches").set_index("Statistic").loc["Launches", "Value"].replace(",", ""))
    assert n == len(table) > 8000
    back = int((table["launch_date"] < pd.Timestamp(state.INDEX_LAUNCH)).sum())
    labelled = [c.value for c in tab(at, "History").caption if "back-calculated" in c.value]
    assert labelled and f"{back:,} of the {n:,} launches" in labelled[0] and state.INDEX_LAUNCH in labelled[0]
    published = load_metrics_file("backtest.json")["scenarios"]["sx5e_base_full_history"]
    if published["launches"]["last_data_date"] != asof.isoformat() or not math.isclose(published["coupon_dependent"]["coupon_rate"], coupon, abs_tol=1e-12):
        pytest.skip("backtest.json was not run on this snapshot's history at the page's coupon")
    assert n == published["launches"]["n_launches"]
    outcomes = table_with(at, "Matured with a capital loss").set_index("Statistic")["Value"]
    assert outcomes["Called at the first callable date"] == sections.pct(published["coupon_independent"]["called_at_first_callable_date"])
    assert outcomes["Matured with a capital loss"] == sections.pct(published["coupon_independent"]["p_matured_capital_loss"])
    irr = table_with(at, "5th percentile").set_index("Statistic")["Value"]
    assert irr["Mean"] == sections.pct(published["coupon_dependent"]["irr_mean"]) and irr["Median"] == sections.pct(published["coupon_dependent"]["irr_median"])
    assert any(f"about {published['launches']['effective_independent_windows']:.1f}" in i.value for i in at.info)  # the independent windows of the chosen window
    at.radio(key=sections.LAUNCH_WINDOW_KEY).set_value(since_2000).run()
    assert at.radio(key=sections.LAUNCH_WINDOW_KEY).value == since_2000 and not any("back-calculated" in c.value for c in tab(at, "History").caption)


def test_the_worst_of_history_has_one_launch_window():
    at = worst_of_app()
    assert sections.LAUNCH_WINDOW_KEY not in {r.key for r in at.radio}
    assert any("worst-of" in w.value for w in tab(at, "History").markdown)


def summarize_like(table: pd.DataFrame) -> dict:
    from autocall.backtest import summarize

    return summarize(table, BASE_SPEC.with_(coupon_rate=0.067))


def test_the_launch_window_is_part_of_the_backtest_cache_key_and_a_history_that_runs_ahead_is_ignored(monkeypatch):
    terms = state.spec_terms(BASE_SPEC)
    full = load_sx5e_history()
    last = full.index[-1]
    ahead = pd.concat([full, pd.Series([0.2 * full.iloc[-1], 5.0 * full.iloc[-1]], index=last + pd.to_timedelta([3, 4], unit="D"))])  # rows after the snapshot
    monkeypatch.setattr(state, "sx5e_history", lambda: ahead)
    a = state._backtest("index", terms, 0.067, ("ahead", 1), state.LAUNCH_START, last.date().isoformat())
    b = state._backtest("index", terms, 0.067, ("ahead", 1), state.LAUNCH_START, None)
    c = state._backtest("index", terms, 0.067, ("ahead", 1), "1986-12-31", last.date().isoformat())
    assert a["summary"]["launches"]["last_data_date"] == last.date().isoformat() and b["summary"]["launches"]["last_data_date"] == (last + pd.Timedelta(days=4)).date().isoformat()
    ref = run_backtest(full, BASE_SPEC, 0.067, state.LAUNCH_START)
    assert a["summary"] == summarize_like(ref) and len(a["table"]) == len(ref)  # rows after the date are not history yet
    assert len(b["table"]) != len(a["table"]) or b["summary"] != a["summary"]  # ... whereas without a date they move the replay
    assert c["launch_start"] == "1986-12-31" and len(c["table"]) > len(a["table"]) > 5000
    assert state.history_rows_until([{"valuation_date": "2026-10-22"}, {"valuation_date": "2026-10-23"}, {"valuation_date": "2026-10-26"}, {"x": 1}, "junk"], "2026-10-23") == [
        {"valuation_date": "2026-10-22"}, {"valuation_date": "2026-10-23"}
    ]
    assert state.history_rows_until(None, "2026-10-23") == []


def noncall(at: AppTest):
    return at.select_slider(key=sections.NONCALL_KEY)


def test_the_non_call_period_is_typed_in_months_and_kept_across_frequency_and_maturity(monkeypatch):
    seen = page_inputs(monkeypatch)
    at = fast_app()
    assert noncall(at).label == "Non-call period (months)" and noncall(at).value == 12 and "first_call" not in {n.key for n in at.number_input}
    assert noncall(at).options == ["12", "24", "36", "48"] and seen[-1].spec.first_call_obs == 1
    at.selectbox(key="obs_per_year").select(4).run()  # quarterly, 12 months: the fourth observation
    assert noncall(at).value == 12 and seen[-1].spec.obs_per_year == 4 and seen[-1].spec.first_call_obs == 4
    assert any("First callable date: month 12 (observation 4)" in c.value for c in at.sidebar.caption)
    at.selectbox(key="obs_per_year").select(1).run()
    assert noncall(at).value == 12 and seen[-1].spec.first_call_obs == 1 and sections.NONCALL_NOTE_KEY not in at.session_state  # kept: nothing to say
    at.selectbox(key="obs_per_year").select(2).run()
    assert noncall(at).value == 12 and seen[-1].spec.first_call_obs == 2
    at.slider(key="maturity").set_value(7).run()
    assert noncall(at).value == 12 and seen[-1].spec.first_call_obs == 2 and noncall(at).options[-1] == "78"  # 13 observations, the last callable is the 13th: month 78


def test_a_non_call_period_that_the_new_frequency_cannot_have_moves_to_the_nearest_valid_one_with_a_caption(monkeypatch):
    seen = page_inputs(monkeypatch)
    at = fast_app()
    at.selectbox(key="obs_per_year").select(4).run()
    noncall(at).set_value(57).run()  # the last callable observation of a 5-year quarterly note: month 57
    assert seen[-1].spec.obs_per_year == 4 and seen[-1].spec.first_call_obs == 19 and state.noncall_months(seen[-1].spec) == 57
    at.selectbox(key="obs_per_year").select(1).run()  # annual: 48 months is the last valid value (the 5th observation is the maturity)
    assert not at.exception and noncall(at).value == 48 and seen[-1].spec.first_call_obs == 4
    note = [c.value for c in at.sidebar.caption if "moved from 57 to 48 months" in c.value]
    assert note and "5-year annual note can first be called after 12 to 48 months, in steps of 12" in note[0]
    at.slider(key="protection").set_value(55).run()  # another rerun: the sentence stays until the user chooses a period
    assert any("moved from 57 to 48 months" in c.value for c in at.sidebar.caption)
    at.selectbox(key="obs_per_year").select(4).run()  # 48 months exist in a quarterly note too: nothing moved, so the earlier sentence is gone
    assert noncall(at).value == 48 and seen[-1].spec.first_call_obs == 16 and not any("moved from" in c.value for c in at.sidebar.caption)
    at.selectbox(key="obs_per_year").select(1).run()
    noncall(at).set_value(24).run()
    assert not any("moved from" in c.value for c in at.sidebar.caption) and seen[-1].spec.first_call_obs == 2
    at.slider(key="maturity").set_value(3).run()  # 3 observations: months 12 and 24 only; 24 stays
    assert noncall(at).value == 24 and noncall(at).options == ["12", "24"]
    at.slider(key="maturity").set_value(2).run()  # 24 does not exist for a 2-year annual note: moved to 12, which is then the only value
    assert not at.exception and seen[-1].spec.first_call_obs == 1 and any("moved from 24 to 12 months" in c.value for c in at.sidebar.caption)
    assert sections.NONCALL_KEY not in {s.key for s in at.select_slider} and any("Non-call period (months)" in m.value for m in at.sidebar.markdown)
    at.slider(key="maturity").set_value(5).run()  # and the value comes back as a slider with the month kept
    assert noncall(at).value == 12


def test_the_non_call_options_and_the_snap_rule():
    assert state.noncall_options(5, 1) == [12, 24, 36, 48] and state.noncall_options(5, 2) == [6, 12, 18, 24, 30, 36, 42, 48, 54]
    assert state.noncall_options(5, 4)[0] == 3 and state.noncall_options(5, 4)[-1] == 57 and len(state.noncall_options(5, 4)) == 19
    assert state.noncall_options(2, 1) == [12]
    assert state.snap_months(57, [12, 24, 36, 48]) == 48 and state.snap_months(18, [12, 24]) == 12 and state.snap_months(13, [12, 24]) == 12  # the shorter on a tie
    spec = AutocallSpec(maturity_years=5, obs_per_year=4, first_call_obs=19)
    assert state.noncall_months(spec) == 57 and state.with_noncall(spec.with_(obs_per_year=1), 57).first_call_obs == 4


# Panels that read the new metrics (reference mode)
def expander_text(at: AppTest, label: str) -> str:
    found = [e for e in at.expander if e.label == label]
    assert found, f"no expander {label!r} in {[e.label for e in at.expander]}"
    return " ".join([m.value for m in found[0].markdown] + [c.value for c in found[0].caption])


def snapshot_date() -> str:
    return state.get_market().valuation_date.isoformat()


def reference_mode(at: AppTest) -> bool:
    return any(e.label == "Cross-checks of the published reference run" for e in at.expander)


CROSS_CHECKS = "Cross-checks of the published reference run"


def test_the_pde_cross_check_names_its_file_and_date_and_reads_the_gap_to_the_monte_carlo():
    at = launch()
    pde = load_metrics_file("pde.json")
    if pde["valuation_date"] != snapshot_date() or not reference_mode(at):
        pytest.skip("results/metrics/pde.json does not describe the live snapshot and the base note")
    text = expander_text(at, CROSS_CHECKS)
    gap = pde["mc_headline_minus_pde_bp"]
    assert f"results/metrics/pde.json, valuation date {pde['valuation_date']}" in text
    assert sections.pct(pde["pricing"]["coupon"], 3) in text
    assert f"{gap['value']:+.2f} bp (Monte Carlo s.e. {gap['stderr']:.2f} bp, z = {gap['z']:+.2f})" in text
    assert ("within two standard errors" in text) == (abs(gap["z"]) <= 2.0)


def test_the_cross_checks_are_shown_in_reference_mode_only_and_say_why_a_file_is_not_used(monkeypatch, tmp_path):
    at = launch()
    if not reference_mode(at):
        pytest.skip("the page is not in reference mode: results/metrics/pricing.json does not describe the base note on the live snapshot")
    off_base = fast_app()
    off_base.slider(key="protection").set_value(50).run()
    assert not reference_mode(off_base)
    staged_metrics(monkeypatch, tmp_path, pde=lambda p: p.update(valuation_date="2000-01-03"), model_risk="delete")
    text = expander_text(launch(), CROSS_CHECKS)
    assert "PDE cross-check not shown: results/metrics/pde.json describes the market of 2000-01-03" in text
    assert "Model-risk band not shown: results/metrics/model_risk.json does not exist yet" in text
    staged_metrics(monkeypatch, tmp_path, pde=lambda p: p.pop("mc_headline_minus_pde_bp"))
    assert "PDE cross-check not shown: results/metrics/pde.json has an unexpected layout" in expander_text(launch(), CROSS_CHECKS)


def band_record(valuation_date: str, quotable, band: dict, v1_passed=None) -> dict:
    """model_risk.json with band_bp.quotable = `quotable`; the repricing check in leverage must not change what the app says."""
    v1 = (quotable is not True) if v1_passed is None else v1_passed
    reason = None if quotable is True else "rule v2 decides: not quotable (eta 1.0: 1 resolved point(s) beyond tolerance + z_B x standard error)"
    return {
        "valuation_date": valuation_date,
        "leverage": {"repricing_check": {"passed": v1, "n_failed_resolved": 1, "n_failed_unresolved": 3, "n_points_tested": 400}},
        "band_bp": {**band, "quotable": quotable, "rule": "repricing_check_v2", **({"reason": reason} if reason else {})},
    }


BAND = {"min": -12.5, "max": 0.0, "eta_at_min": 1.0, "eta_at_max": 0.0, "min_paired_stderr": 0.4, "max_paired_stderr": 0.0}


def test_the_model_risk_band_is_quoted_only_when_band_bp_is_quotable():
    """band_bp.quotable is the single verdict; leverage.repricing_check is not read."""
    quoted = sections._band_text(band_record("2026-10-23", True, BAND))  # repricing check failed, band quotable: quoted
    assert "Model-risk band" in quoted and "+0.0 to -12.5 bp" in quoted and "paired s.e. up to 0.4 bp" in quoted and "not quotable" not in quoted
    assert "results/metrics/model_risk.json, valuation date 2026-10-23" in quoted and "rule repricing_check_v2" in quoted
    for record in (band_record("2026-10-23", False, BAND), band_record("2026-10-23", False, BAND, v1_passed=True), band_record("2026-10-23", None, BAND), {"valuation_date": "2026-10-23"}):
        text = sections._band_text(record)
        assert "not quotable" in text and "no band is quoted" in text and "-12.5" not in text and "paired s.e." not in text, text
    withdrawn = sections._band_text(band_record("2026-10-23", False, BAND, v1_passed=True))  # repricing check passed, band not quotable: not quoted
    assert "band_bp.quotable: false, rule repricing_check_v2; rule v2 decides: not quotable (eta 1.0" in withdrawn
    assert "leverage.repricing_check" not in withdrawn
    assert "band_bp.quotable: not recorded, rule not recorded" in sections._band_text({"valuation_date": "2026-10-23"})
    assert "but not recorded" in sections._band_text(band_record("2026-10-23", True, {}))


def test_the_model_risk_panel_follows_the_published_file(monkeypatch, tmp_path):
    at = launch()
    if not reference_mode(at):
        pytest.skip("the page is not in reference mode")
    record = load_metrics_file("model_risk.json")
    quotable = state.dig(record, "band_bp", "quotable")
    text = expander_text(at, CROSS_CHECKS)
    if record.get("valuation_date") == snapshot_date():  # the file as it is: whichever way its verdict came out
        assert ("not quotable" in text) == (quotable is not True)
    staged_metrics(monkeypatch, tmp_path, model_risk=band_record(snapshot_date(), True, BAND))
    quoted = expander_text(launch(), CROSS_CHECKS)
    assert "+0.0 to -12.5 bp" in quoted and "not quotable" not in quoted.split("PDE cross-check")[-1]
    staged_metrics(monkeypatch, tmp_path, model_risk=band_record(snapshot_date(), False, BAND, v1_passed=True))
    withdrawn = expander_text(launch(), CROSS_CHECKS)
    assert "not quotable" in withdrawn and "-12.5" not in withdrawn
    staged_metrics(monkeypatch, tmp_path, model_risk=band_record("2000-01-03", True, BAND))
    assert "Model-risk band not shown: results/metrics/model_risk.json describes the market of 2000-01-03" in expander_text(launch(), CROSS_CHECKS)


def test_the_structuring_grid_slice_reads_the_published_file_and_marks_the_terms_of_the_sidebar():
    at = fast_app()
    record = load_metrics_file("structuring.json")
    if record["valuation_date"] != snapshot_date():
        pytest.skip("results/metrics/structuring.json does not describe the live snapshot")
    axes, base = record["settings"]["axes"], record["settings"]["base_spec"]
    assert state.spec_terms(BASE_SPEC) == {k: base[k] for k in state.spec_terms(BASE_SPEC)}  # the grid is built around the page's default note
    label = next(e.label for e in at.expander if e.label.startswith("Published structuring grid"))
    assert label == f"Published structuring grid (structuring.json, {record['settings']['mc']['n_paths']:,} paths)"

    def grid_frame() -> pd.DataFrame:
        return next(t.value for t in tab(at, "Compare").table if any(str(c).startswith("Protection") for c in t.value.columns))

    def pc(x: float) -> str:
        return f"{100 * x:g}%"

    frame = grid_frame()
    point = record["reference_point"]  # the base note
    cell = frame.loc[f"Coupon barrier {pc(base['coupon_barrier'])}", f"Protection {pc(base['protection_barrier'])}"]
    assert cell == f"{sections.pct(point['coupon'], 2)} +/- {1e4 * point['coupon_se']:.1f} bp  <- terms of the sidebar"
    assert sum("terms of the sidebar" in x for x in frame.to_numpy().ravel()) == 1
    points = {(p["maturity_years"], p["coupon_barrier"], p["protection_barrier"], p["memory"], p["trigger_step_down"]): p for p in record["grid"]}
    cb, pb = axes["coupon_barrier"][-1], axes["protection_barrier"][-1]  # another cell of the same slice
    other = points[(base["maturity_years"], cb, pb, base["memory"], base["trigger_step_down"])]
    assert frame.loc[f"Coupon barrier {pc(cb)}", f"Protection {pc(pb)}"] == f"{sections.pct(other['coupon'], 2)} +/- {1e4 * other['coupon_se']:.1f} bp"
    text = expander_text(at, label)
    assert f"valuation date {record['valuation_date']}" in text and f"{base['maturity_years']}-year annual note, memory on, trigger step-down 0 points" in text
    pb_other = next(x for x in axes["protection_barrier"] if abs(x - base["protection_barrier"]) > 1e-9)
    at.slider(key="protection").set_value(round(100 * pb_other)).run()  # the marked cell follows the sidebar
    frame = grid_frame()
    assert "terms of the sidebar" in frame.loc[f"Coupon barrier {pc(base['coupon_barrier'])}", f"Protection {pc(pb_other)}"]
    assert "terms of the sidebar" not in frame.loc[f"Coupon barrier {pc(base['coupon_barrier'])}", f"Protection {pc(base['protection_barrier'])}"]
    off = max(axes["maturity_years"]) + 1
    if off <= 9:  # beyond the grid: the base slice, said so
        at.slider(key="maturity").set_value(off).run()
        assert "off the grid: the base slice is shown" in expander_text(at, label)
    longer = next(m for m in axes["maturity_years"] if m != base["maturity_years"])
    at.slider(key="maturity").set_value(longer).run()
    assert f"{longer}-year annual note" in expander_text(at, label)
    at.selectbox(key="obs_per_year").select(4).run()  # a quarterly note is not on the annual grid
    assert any("Published structuring grid not shown: the sidebar's trigger, first call, frequency" in c.value for c in tab(at, "Compare").caption)


def test_the_published_variants_panel_is_shown_on_the_base_terms_and_the_published_snapshot_only():
    at = launch()
    sens = load_metrics_file("sensitivity.json")
    if sens["settings"]["valuation_date"] != snapshot_date():
        pytest.skip("results/metrics/sensitivity.json does not describe the live snapshot")
    n_paths = sens["settings"]["mc"]["n_paths"]
    label = f"Published variants (sensitivity.json, {n_paths:,} paths)"
    assert label in [e.label for e in at.expander]
    frame = next(t.value for t in tab(at, "Compare").table if "Minus the base" in t.value.columns).set_index("Variant")
    row = next(r for r in sens["rows"] if r["id"] == "memory|memory|off")
    assert frame.loc[row["label"], "Minus the base"] == f"{row['delta_vs_base_bp']:+.1f} bp (paired s.e. {row['delta_vs_base_paired_se_bp']:.2f})"
    assert "Base" not in frame.index and not any(v.startswith(("Worst-of", "Flat Black-Scholes")) for v in frame.index)  # the local-vol rows only
    assert f"valuation date {sens['settings']['valuation_date']}" in expander_text(at, label)
    at.toggle(key="memory").set_value(False).run()  # not the base note any more
    assert label not in [e.label for e in at.expander]
    assert any("Published variants (sensitivity.json) are shown on the base terms" in c.value and "describes the base note" in c.value for c in tab(at, "Compare").caption)


def test_the_market_history_chart_replaces_the_empty_refresh_chart_and_ignores_rows_after_the_snapshot(monkeypatch, tmp_path):
    monkeypatch.setattr(state, "timeseries", lambda: None)  # results/timeseries.csv has fewer than two rows
    history = load_metrics_file("market_history.json")
    if history["valuation_date"] != snapshot_date() or len([r for r in history["rows"] if r["valuation_date"] <= snapshot_date()]) < 2:
        pytest.skip("results/metrics/market_history.json does not describe the live snapshot")
    drawn = []
    real = charts.coupon_history
    monkeypatch.setattr(charts, "coupon_history", lambda *a, **k: drawn.append(a) or real(*a, **k))
    after = {**history["rows"][-1], "valuation_date": (state.get_market().valuation_date + timedelta(days=3)).isoformat(), "coupon_solved": 0.5}
    staged_metrics(monkeypatch, tmp_path, market_history=lambda h: h["rows"].append(after))
    at = launch()
    assert not at.exception
    dates, coupons, vols = drawn[-1][:3]
    assert list(dates) == [r["valuation_date"] for r in history["rows"] if r["valuation_date"] <= snapshot_date()]
    assert after["valuation_date"] not in dates and 0.5 not in list(coupons)  # a row dated after the snapshot is never drawn
    market_tab = tab(at, "Market")
    caption = " ".join(c.value for c in market_tab.caption)
    assert "Source: results/metrics/market_history.json" in caption and f"to {snapshot_date()}" in caption and f"{len(dates)} valuation dates" in caption
    assert not any("appears here once results/timeseries.csv holds more than one refresh" in m.value for m in market_tab.markdown)
    staged_metrics(monkeypatch, tmp_path, market_history="delete")  # no file: the page keeps the sentence that waits for more refreshes
    assert any("appears here once results/timeseries.csv holds more than one refresh" in m.value for m in tab(launch(), "Market").markdown)


def test_the_index_launch_date_is_the_one_scripts_run_backtest_uses():
    found = re.search(r'^SX5E_LIVE_LAUNCH = "(\d{4}-\d{2}-\d{2})"', (ROOT / "scripts" / "run_backtest.py").read_text(), re.M)
    assert found and found.group(1) == state.INDEX_LAUNCH  # the date before which the SX5E file holds STOXX back-calculations


# Standard errors next to every Monte Carlo figure, history rows after the snapshot
def test_the_mean_redemption_below_the_barrier_carries_its_standard_error():
    spec = BASE_SPEC.with_(coupon_rate=0.067)
    row = {"key": "loss", "mean_redemption": 0.3034, "mean_redemption_se": 0.00099}
    text = sections._client_receives(row, spec, 0.067)
    assert text == f"{sections.pct(0.3034)} on average (the underlying's performance, s.e. {sections.se_pt(0.00099)})"
    assert "s.e." not in sections._client_receives({**row, "mean_redemption_se": None}, spec, 0.067)
    assert "no simulated path loses capital" in sections._client_receives({"key": "loss", "mean_redemption": None, "mean_redemption_se": None}, spec, 0.067)


def test_the_published_variants_show_the_standard_errors_the_file_records():
    at = launch()
    sens = load_metrics_file("sensitivity.json")
    if sens["settings"]["valuation_date"] != snapshot_date():
        pytest.skip("results/metrics/sensitivity.json does not describe the live snapshot")
    frame = next(t.value for t in tab(at, "Compare").table if "Minus the base" in t.value.columns).set_index("Variant")
    row = next(r for r in sens["rows"] if r["id"] == "protection_barrier|protection_barrier|0.7")
    assert frame.loc[row["label"], "Solved coupon"] == f"{sections.pct(row['coupon'], 3)} (s.e. {sections.bp(row['coupon_se'])})"
    assert frame.loc[row["label"], "P(capital loss)"] == f"{sections.pct(row['p_loss'])} (s.e. {sections.se_pt(row['p_loss_se'])})"
    assert frame.loc[row["label"], "Expected life (years)"] == f"{row['expected_life']:.2f} (s.e. {row['expected_life_se']:.4f})"


def test_the_refresh_chart_ignores_timeseries_rows_dated_after_the_snapshot(monkeypatch):
    day = pd.Timestamp(snapshot_date())
    frame = pd.DataFrame(
        {
            "valuation_date": [day - pd.Timedelta(days=7), day, day + pd.Timedelta(days=3)],
            "coupon_solved": [0.066, 0.067, 0.5],
            "coupon_solved_stderr": [7e-5, 7e-5, 7e-5],
            "atm_fwd_vol_5y": [0.18, 0.18, 0.9],
        }
    )
    drawn = []
    real = charts.coupon_history
    monkeypatch.setattr(charts, "coupon_history", lambda *a, **k: drawn.append(a) or real(*a, **k))
    monkeypatch.setattr(state, "timeseries", lambda: frame)
    at = launch()
    assert not at.exception
    dates, coupons = list(drawn[-1][0]), list(drawn[-1][1])
    assert dates == [day - pd.Timedelta(days=7), day] and 0.5 not in coupons  # the row after the snapshot is not history yet
    assert any("results/timeseries.csv" in c.value for c in tab(at, "Market").caption)
    drawn.clear()
    monkeypatch.setattr(state, "timeseries", lambda: frame.iloc[1:].reset_index(drop=True))  # one row up to the snapshot, one after it
    at = launch()
    assert not at.exception
    assert all(0.5 not in list(args[1]) for args in drawn)  # fewer than two rows up to the snapshot: the refresh chart is not drawn
