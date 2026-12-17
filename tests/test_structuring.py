import json
import math
import os
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import assert_json_close

from autocall.analysis import structuring as S
from autocall.analysis.config import BASE_SPEC, REFERENCE_MC, TARGET_PRICE
from autocall.analysis.pricer import simulate_perf
from autocall.analysis.sensitivity import note_statistics
from autocall.market import load_market
from autocall.market.snapshot import PROCESSED_PATH
from autocall.mc import price_note, simulate_black_scholes, simulate_local_vol
from autocall.results import METRICS

SPOT, RATE, DIV, SIGMA = 100.0, 0.03, 0.02, 0.20
TINY_MC = {"n_paths": 6_000, "steps_per_year": 12, "seed": 3, "antithetic": True}
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def in_gate() -> bool:
    """True in the weekly refresh run (AUTOCALL_REFRESH_GATE=1): the saved file then describes a later market, so only its consistency is asserted."""
    return os.environ.get("AUTOCALL_REFRESH_GATE") == "1"


class FlatMarket:
    """Flat local vol and flat rates: enough for the simulation, the discounting and the last-expiry guard."""

    valuation_date = date(2026, 10, 23)
    spot = SPOT
    quotes = SimpleNamespace(T=np.array([0.25, 9.2]))

    def df(self, T):
        return np.exp(-RATE * np.asarray(T, dtype=float))

    def fwd(self, T):
        return SPOT * np.exp((RATE - DIV) * np.asarray(T, dtype=float))

    def local_vol(self, k, t):
        return np.full_like(np.asarray(k, dtype=float), SIGMA)


@pytest.fixture(scope="module")
def pricer() -> S.Pricer:
    obs = np.arange(1, 9)
    perf = simulate_black_scholes(SIGMA, FlatMarket().fwd, SPOT, obs, 40_000, seed=11, antithetic=True)
    return S.Pricer(FlatMarket(), perf, True, TARGET_PRICE)


@pytest.fixture(scope="module")
def tiny_run() -> dict:
    return S.run_structuring(
        FlatMarket(), TINY_MC, TARGET_PRICE, maturities=(3, 5), coupon_barriers=(0.8, 1.0), protection_barriers=(0.5, 0.6), step_downs=(0.0, 0.05),
        pricing_reference={"valuation_date": "2026-10-23", "coupon_annuity": {"value": 1.5, "stderr": 0.001}, "source": "pricing.json (test input)"},
    )  # fmt: skip


# The truncation property


@pytest.mark.parametrize("obs_per_year", [1, 4])
def test_a_longer_simulation_extends_a_shorter_one_bit_for_bit(obs_per_year):
    """The reason one simulation per frequency is enough: a note of maturity T priced on the first T x obs_per_year columns is the T-year note."""
    def lv(k, t):
        return np.full_like(np.asarray(k, dtype=float), SIGMA)

    kw = dict(n_paths=4_000, steps_per_year=12, seed=5, antithetic=True)
    long = simulate_local_vol(lv, FlatMarket().fwd, SPOT, np.arange(1, 8 * obs_per_year + 1) / obs_per_year, **kw)
    short = simulate_local_vol(lv, FlatMarket().fwd, SPOT, np.arange(1, 5 * obs_per_year + 1) / obs_per_year, **kw)
    assert np.array_equal(long[:, : 5 * obs_per_year], short)


def test_the_pricer_solves_the_truncated_note_exactly(pricer):
    spec = BASE_SPEC
    direct = price_note(pricer.perf[:, :5], spec, np.exp(-RATE * spec.obs_times()), True, target_price=TARGET_PRICE, return_influence=True)
    solved = pricer.solve(spec)
    assert solved.coupon == direct["coupon"] and solved.coupon_se == direct["coupon_stderr"]
    assert np.array_equal(solved.influence, direct["coupon_influence"])
    with pytest.raises(ValueError):
        pricer.solve(BASE_SPEC.with_(maturity_years=9))  # more observations than the simulation holds


def test_lifetime_loss_statistics_are_those_of_the_sensitivity_table_and_ignore_coupon_barrier_and_memory(pricer):
    spec = BASE_SPEC.with_(maturity_years=7, trigger_step_down=0.05, protection_barrier=0.65)
    df = np.exp(-RATE * spec.obs_times())
    ref = S.lifetime_loss_statistics(pricer.paths(spec), spec, True)
    ns, _ = note_statistics(pricer.paths(spec), spec, df, True)
    for key in ("p_loss", "p_loss_se", "el_given_loss", "el_given_loss_se", "expected_life", "expected_life_se", "p_called_y1", "p_called_y1_se"):
        assert ref[key] == ns[key], key
    # the redemptions and the end date do not depend on the coupon barrier or the memory, which is why the grid caches these per (maturity, step-down, protection)
    for cb, mem in ((0.6, True), (1.0, False), (0.9, False)):
        other = spec.with_(coupon_barrier=cb, memory=mem)
        assert S.lifetime_loss_statistics(pricer.paths(other), other, True) == ref
    assert S._loss_key(spec) == S._loss_key(spec.with_(coupon_barrier=0.6, memory=False)) != S._loss_key(spec.with_(protection_barrier=0.6))


def test_loss_statistics_are_cached_per_key_and_nan_becomes_none(pricer):
    a = pricer.loss_statistics(BASE_SPEC)
    assert pricer.loss_statistics(BASE_SPEC.with_(coupon_barrier=0.7)) is a
    safe = BASE_SPEC.with_(protection_barrier=1e-9)  # a barrier no path crosses: no loss, so the expected loss given a loss does not exist
    stats = S.lifetime_loss_statistics(pricer.paths(safe), safe, True)
    assert stats["p_loss"] == 0.0 and stats["el_given_loss"] is None and stats["el_given_loss_se"] is None


def test_point_record_deltas_are_paired(pricer):
    base = pricer.solve(BASE_SPEC)
    other = pricer.solve(BASE_SPEC.with_(coupon_barrier=0.9))
    rec = S.point_record(pricer, other, base)
    assert rec["delta_vs_base_bp"] == pytest.approx(1e4 * (other.coupon - base.coupon), abs=1e-12)
    assert 0.0 < rec["paired_se_bp"] < 1e4 * math.hypot(base.coupon_se, other.coupon_se)  # common random numbers: far below the independent estimate
    ref = S.point_record(pricer, base, base)
    assert ref["delta_vs_base_bp"] == 0.0 and ref["paired_se_bp"] == 0.0
    assert ref["id"] == S.point_id(BASE_SPEC) == "5y|cb0.8|pb0.6|sd0|mem1|obs1"


# Grid, families


def test_default_axes_contain_the_reference_note():
    assert S.MATURITIES == (3, 4, 5, 6, 7, 8) and S.COUPON_BARRIERS == (0.6, 0.7, 0.8, 0.9, 1.0) and S.PROTECTION_BARRIERS == (0.5, 0.55, 0.6, 0.65, 0.7)
    assert S.STEP_DOWNS == (0.0, 0.05) and S.MEMORY_SETTINGS == (True, False) and S.TARGET_COUPONS == (0.06, 0.07, 0.08) and S.MARGIN_TARGETS == (0.98, 0.97, 0.96, 0.95)
    assert BASE_SPEC.coupon_barrier in S.COUPON_BARRIERS and BASE_SPEC.protection_barrier in S.PROTECTION_BARRIERS and BASE_SPEC.maturity_years in S.MATURITIES
    specs = [S.grid_spec(t, cb, pb, sd, m) for t in S.MATURITIES for cb in S.COUPON_BARRIERS for pb in S.PROTECTION_BARRIERS for sd in S.STEP_DOWNS for m in S.MEMORY_SETTINGS]
    assert len(specs) == 600 and len({S.point_id(s) for s in specs}) == 600 and all(s.obs_per_year == 1 for s in specs)


def test_families_are_autocall_spec_settings_not_new_payoffs():
    assert set(S.FAMILY_OVERRIDES) == set(S.FAMILY_DESCRIPTIONS) == {"phoenix_memory", "phoenix_no_memory", "athena", "phoenix_stepdown_5pts", "quarterly_phoenix"}
    assert S.family_spec("phoenix_memory", 5) == BASE_SPEC
    assert S.family_spec("phoenix_no_memory", 5) == BASE_SPEC.with_(memory=False)
    ath = S.family_spec("athena", 6)
    assert ath.coupon_barrier == ath.autocall_trigger == 1.0 and ath.memory and ath.maturity_years == 6 and ath.protection_barrier == BASE_SPEC.protection_barrier
    sd = S.family_spec("phoenix_stepdown_5pts", 5)
    assert sd.trigger_step_down == 0.05 and list(sd.triggers()[:4]) == pytest.approx([1.0, 0.95, 0.9, 0.85])
    q = S.family_spec("quarterly_phoenix", 5)
    assert q.obs_per_year == 4 and q.first_call_obs == 4 and q.n_obs == 20 and np.isinf(q.triggers()[:3]).all() and q.triggers()[3] == 1.0
    assert all(isinstance(v, type(getattr(BASE_SPEC, k))) for over in S.FAMILY_OVERRIDES.values() for k, v in over.items())


# Reverse solve


def test_bracket_target_interpolates_linearly_and_never_extrapolates():
    xs, cs = [0.5, 0.6, 0.7], [0.05, 0.06, 0.08]
    mid = S.bracket_target(xs, cs, 0.07)
    assert mid["status"] == "interpolated" and mid["i"] == 1 and mid["w"] == pytest.approx(0.5) and mid["x"] == pytest.approx(0.65)
    low_node = S.bracket_target(xs, cs, 0.05)
    assert low_node["status"] == "interpolated" and low_node["x"] == pytest.approx(0.5)
    top_node = S.bracket_target(xs, cs, 0.08)
    assert top_node["status"] == "interpolated" and top_node["x"] == pytest.approx(0.7)
    below, above = S.bracket_target(xs, cs, 0.0499), S.bracket_target(xs, cs, 0.0801)
    assert (below["status"], below["x"]) == ("below_grid", None) and (above["status"], above["x"]) == ("above_grid", None)
    with pytest.raises(ValueError):
        S.bracket_target([0.5], [0.05], 0.05)


def test_reverse_solve_row_brackets_the_target_and_prices_the_solution_on_the_same_paths(pricer):
    pbs = (0.5, 0.55, 0.6, 0.65, 0.7)
    solved = [pricer.solve(BASE_SPEC.with_(protection_barrier=b)) for b in pbs]
    target = 0.5 * (solved[2].coupon + solved[3].coupon)
    row = S.reverse_solve_row(pricer, [s.spec for s in solved], solved, "protection_barrier", target)
    assert row["status"] == "interpolated" and 0.6 < row["solution"] < 0.65 and row["solution"] == pytest.approx(0.625)
    assert row["bracket"]["low"]["protection_barrier"] == 0.6 and row["bracket"]["high"]["protection_barrier"] == 0.65 and row["bracket"]["weight_of_high"] == pytest.approx(0.5)
    assert row["coupon_at_solution"]["value"] == pytest.approx(target, abs=2e-4) and row["interpolation_residual_bp"] == pytest.approx(1e4 * (row["coupon_at_solution"]["value"] - target))
    assert 0.0 < row["solution_se"] < 0.05  # the paired delta-method error of a barrier: a fraction of the 5-point grid step
    out = S.reverse_solve_row(pricer, [s.spec for s in solved], solved, "protection_barrier", solved[-1].coupon + 0.01)
    assert out["status"] == "above_grid" and out["solution"] is None and out["bracket"] is None and out["coupon_at_solution"] is None and out["solution_se"] is None
    out = S.reverse_solve_row(pricer, [s.spec for s in solved], solved, "protection_barrier", solved[0].coupon - 0.01)
    assert out["status"] == "below_grid" and out["solution"] is None


def test_margin_section_costs_a_margin_point_at_100_over_k(pricer):
    base = pricer.solve(BASE_SPEC)
    ref = {"valuation_date": "2026-10-23", "coupon_annuity": {"value": 1.5463, "stderr": 0.0005}, "source": "pricing.json (test input)"}
    mg = S.margin_section(pricer, base, ref, "2026-10-23")
    assert mg["coupon_bp_per_margin_point"] == pytest.approx(100.0 / 1.5463, abs=1e-12) and mg["coupon_annuity_K"]["value"] == 1.5463
    assert mg["coupon_bp_per_margin_point_stderr"] == pytest.approx(100.0 * 0.0005 / 1.5463**2, abs=1e-12)
    k_run = mg["coupon_annuity_K_this_run"]["value"]
    assert mg["coupon_bp_per_margin_point_this_run"] == pytest.approx(100.0 / k_run, abs=1e-12)
    assert [r["target_price"] for r in mg["coupon_by_target"]] == [0.98, 0.97, 0.96, 0.95]
    assert [r["issuer_margin_to_par"] for r in mg["coupon_by_target"]] == [0.02, 0.03, 0.04, 0.05]  # no float noise from 1 - 0.98
    # the price is affine in the coupon: the measured cost of a margin point is 100 / K of this run's paths, whatever the target
    assert mg["max_abs_measured_bp_per_margin_point_minus_100_over_K_this_run"] < 1e-9
    for r in mg["coupon_by_target"][1:]:
        assert r["difference_to_base_target_bp"]["value"] == pytest.approx(-100.0 / k_run * 100 * (0.98 - r["target_price"]), rel=1e-9)
        assert 0.0 < r["difference_to_base_target_bp"]["stderr"] < 1.0
    life = mg["expected_life_years"]
    for r in mg["margin_per_year_of_expected_life"]:
        assert r["value"] == pytest.approx((1.0 - r["target_price"]) / life["value"], abs=1e-12) and r["stderr"] > 0.0
    assert mg["coupon_annuity_K_unavailable_reason"] is None and "100 / K" in mg["reading"]


@pytest.mark.parametrize(
    "ref, why",
    [
        (None, "pricing.json not available"),
        ({"valuation_date": "2026-10-22", "coupon_annuity": {"value": 1.5, "stderr": 0.001}}, "describes the valuation date 2026-10-22"),
        ({"valuation_date": "2026-10-23", "coupon_annuity": None}, "holds no legs_at_solved_coupon.coupon_annuity"),
    ],
)
def test_margin_section_without_k_for_the_valuation_date_gives_null_with_a_reason(pricer, ref, why):
    mg = S.margin_section(pricer, pricer.solve(BASE_SPEC), ref, "2026-10-23")
    assert mg["coupon_bp_per_margin_point"] is None and mg["coupon_annuity_K"] is None and mg["coupon_bp_per_margin_point_stderr"] is None
    assert why in mg["coupon_annuity_K_unavailable_reason"] and mg["reading"] is None
    assert mg["coupon_bp_per_margin_point_this_run"] > 0.0  # this run's own ratio is still reported, labelled as such


# Monotonicity and cross-check summaries


def test_monotonicity_summary_counts_falls_beyond_two_paired_standard_errors():
    def pair(d, se):
        return {"axis": "protection_barrier", "difference_bp": d, "paired_se_bp": se}

    ok =S.monotonicity_summary([pair(10.0, 1.0), pair(-1.5, 1.0), pair(5.0, 0.5)])  # a fall of 1.5 se is within the tolerance
    assert ok["n_pairs"] == 3 and ok["n_violations"] == 0 and ok["min_difference_over_paired_se"] == pytest.approx(-1.5) and ok["worst_pair"]["difference_bp"] == -1.5
    bad = S.monotonicity_summary([pair(10.0, 1.0), pair(-2.5, 1.0)])
    assert bad["n_violations"] == 1 and bad["violations"][0]["difference_bp"] == -2.5
    assert S.monotonicity_summary([])["n_pairs"] == 0 and S.monotonicity_summary([pair(0.0, 0.0)])["n_violations"] == 0


def _record(**kw):
    base = {"maturity_years": 5, "obs_per_year": 1, "first_call_obs": 1, "trigger_step_down": 0.0, "coupon_barrier": 0.8, "memory": True, "protection_barrier": 0.6, "id": "5y|x"}
    base.update({k: 0.1 for k, _ in S.SENSITIVITY_FIELDS})
    return {**base, **kw}


def _sens_row(**kw):
    row = {
        "id": "base|none|base", "model": "local_vol", "shocks": {"vol_shift": 0.0, "funding_spread": 0.0},
        "spec": {"maturity_years": 5, "obs_per_year": 1, "first_call_obs": 1, "autocall_trigger": 1.0, "trigger_step_down": 0.0, "coupon_barrier": 0.8, "memory": True, "protection_barrier": 0.6},
    }  # fmt: skip
    row.update({theirs: 0.1 for _, theirs in S.SENSITIVITY_FIELDS})
    return {**row, **kw}


def _sens(rows, date_="2026-10-23", mc=TINY_MC):
    return {"settings": {"valuation_date": date_, "mc": mc}, "rows": rows}


def test_crosscheck_sensitivity_compares_matching_rows_field_by_field():
    rec = [_record()]
    out = S.crosscheck_sensitivity(rec, _sens([_sens_row(), _sens_row(id="shocked", shocks={"vol_shift": 0.01}), _sens_row(id="other", spec={**_sens_row()["spec"], "maturity_years": 3})]), TINY_MC, "2026-10-23")
    assert out["compared"] and out["n_rows_matched"] == 1 and out["all_identical"] and out["max_abs_difference_by_field"]["coupon"] == 0.0  # shocked and unmatched rows are left out
    off = S.crosscheck_sensitivity(rec, _sens([_sens_row(coupon=0.1 + 1e-9)]), TINY_MC, "2026-10-23")
    assert off["compared"] and not off["all_identical"] and off["n_identical"] == 0 and off["max_abs_difference_by_field"]["coupon"] == pytest.approx(1e-9, rel=1e-3)
    assert not S.crosscheck_sensitivity(rec, None, TINY_MC, "2026-10-23")["compared"]


def test_crosscheck_sensitivity_refuses_another_date_or_other_random_numbers():
    rec = [_record()]
    assert "valuation date 2026-10-22" in S.crosscheck_sensitivity(rec, _sens([_sens_row()], date_="2026-10-22"), TINY_MC, "2026-10-23")["reason"]
    other = S.crosscheck_sensitivity(rec, _sens([_sens_row()], mc={**TINY_MC, "seed": 99}), TINY_MC, "2026-10-23")
    assert other["compared"] is False and "random numbers differ" in other["reason"]


# The whole run on a small flat market


def test_run_structuring_on_a_flat_market_has_the_documented_structure(tiny_run):
    m = tiny_run
    assert m["valuation_date"] == "2026-10-23" and m["model"] == "local_vol" and m["target_price"] == TARGET_PRICE
    s = m["settings"]
    assert s["n_grid_points"] == len(m["grid"]) == 2 * 2 * 2 * 2 * 2 and s["maturity_cap_years"] == 5 and s["last_eurex_expiry_years"] == 9.2
    assert s["maturities_requested"] == [3, 5] and s["maturities_dropped"] == [] and s["axes"]["maturity_years"] == [3, 5]
    assert [x["obs_per_year"] for x in s["simulations"]] == [1, 4] and all(x["horizon_years"] == 5 for x in s["simulations"])
    assert len({g["id"] for g in m["grid"]}) == len(m["grid"])
    needed = {"coupon", "coupon_se", "delta_vs_base_bp", "paired_se_bp", "p_loss", "el_given_loss", "expected_life", "p_called_y1"}
    assert all(needed <= set(g) for g in m["grid"]) and all(g["coupon_se"] > 0.0 for g in m["grid"])
    ref = m["reference_point"]
    assert ref["id"] == S.point_id(BASE_SPEC) and ref["delta_vs_base_bp"] == 0.0 and ref["paired_se_bp"] == 0.0 and m["checks"]["reference_point_is_base"] is True
    assert "coupon_rate" not in s["base_spec"] and "coupon_rate" not in m["margin"]["base_spec"] and s["base_spec"]["protection_barrier"] == BASE_SPEC.protection_barrier  # the 8% placeholder is not stored
    assert set(m["families"]) == set(S.FAMILY_OVERRIDES) and all([r["maturity_years"] for r in f["by_maturity"]] == [3, 5] for f in m["families"].values())
    assert m["families"]["phoenix_memory"]["by_maturity"][1]["delta_vs_phoenix_memory_same_maturity_bp"] == 0.0
    assert m["families"]["athena"]["by_maturity"][1]["coupon"] > m["families"]["phoenix_memory"]["by_maturity"][1]["coupon"]  # a 100% coupon barrier needs a higher coupon for the same value
    assert len(m["reverse_solve"]["rows"]) == 2 * 2 * len(S.TARGET_COUPONS)
    assert m["checks"]["sensitivity_crosscheck"] == {"compared": False, "reason": "results/metrics/sensitivity.json not available"}
    assert m["checks"]["monotone_in_coupon_barrier"]["n_pairs"] == 2 * 2 * 2 * 2 and m["checks"]["monotone_in_protection_barrier"]["n_pairs"] == 2 * 2 * 2 * 2
    assert m["margin"]["coupon_bp_per_margin_point"] == pytest.approx(100.0 / 1.5, abs=1e-12)
    assert m["runtime"]["seconds"] > 0.0 and m["runtime"]["load_average_1m_at_end"] >= 0.0
    assert m["checks"]["quarterly_paths_vs_annual_paths_max_relative_difference"] < 1e-9  # one normal per Euler step in both simulations: the same paths up to rounding of the time grid
    json.dumps(m, default=float, allow_nan=False)  # no NaN reaches the file


def test_run_structuring_prices_points_on_the_truncated_paths_exactly(tiny_run):
    """A grid point is the T-year note: its coupon equals a fresh T-year simulation priced directly, bit for bit (annual and quarterly)."""
    mkt = FlatMarket()
    for spec_note, key in ((BASE_SPEC, S.point_id(BASE_SPEC)), (S.family_spec("quarterly_phoenix", 5), None)):
        perf = simulate_perf(mkt, spec_note, "local_vol", mc=TINY_MC)
        direct = price_note(perf, spec_note, mkt.df(spec_note.obs_times()), True, target_price=TARGET_PRICE)
        if key is not None:
            row = next(g for g in tiny_run["grid"] if g["id"] == key)
        else:
            row = next(r for r in tiny_run["families"]["quarterly_phoenix"]["by_maturity"] if r["maturity_years"] == 5)
        assert row["coupon"] == direct["coupon"] and row["coupon_se"] == direct["coupon_stderr"]


def test_run_structuring_reverse_rows_stay_inside_the_grid(tiny_run):
    grid = {(g["maturity_years"], g["coupon_barrier"], g["protection_barrier"]): g["coupon"] for g in tiny_run["grid"] if g["trigger_step_down"] == 0.0 and g["memory"]}
    for r in tiny_run["reverse_solve"]["rows"]:
        axis = r["vary"]
        if axis == "protection_barrier":
            xs = [0.5, 0.6]
            cs = [grid[(r["maturity_years"], BASE_SPEC.coupon_barrier, x)] for x in xs]
        else:
            xs = [0.8, 1.0]
            cs = [grid[(r["maturity_years"], x, BASE_SPEC.protection_barrier)] for x in xs]
        b = S.bracket_target(xs, cs, r["target_coupon"])
        assert r["status"] == b["status"] and r["solution"] == b["x"]
        if r["solution"] is None:
            assert r["coupon_at_solution"] is None and r["bracket"] is None
        else:
            assert min(xs) <= r["solution"] <= max(xs)


def test_run_structuring_rejects_a_grid_without_the_reference_note_and_a_reference_note_beyond_the_quotes():
    with pytest.raises(ValueError, match="reference note"):
        S.run_structuring(FlatMarket(), TINY_MC, maturities=(3, 4), coupon_barriers=(0.7, 0.8), protection_barriers=(0.5, 0.6))
    short = FlatMarket()
    short.quotes = SimpleNamespace(T=np.array([0.5, 4.0]))
    with pytest.raises(ValueError, match="maturity 5y exceeds the last quoted expiry"):  # the reference note itself: nothing to publish
        S.run_structuring(short, TINY_MC, maturities=(3, 5), coupon_barriers=(0.8, 1.0), protection_barriers=(0.6,))


def test_maturities_beyond_the_last_quoted_expiry_are_dropped_with_null_and_a_reason():
    """A later market whose quotes stop before the longest maturity of the grid (8 years here, quotes to 5.5 years) must not
    stop the refresh: that maturity is dropped, listed with a null coupon and a reason, and nothing beyond the quotes is
    simulated or priced."""
    short = FlatMarket()
    short.quotes = SimpleNamespace(T=np.array([0.5, 5.5]))
    logged: list[str] = []
    m = S.run_structuring(short, TINY_MC, maturities=(3, 5, 8), coupon_barriers=(0.8, 1.0), protection_barriers=(0.5, 0.6), step_downs=(0.0, 0.05), log=logged.append)
    s = m["settings"]
    assert s["maturities_requested"] == [3, 5, 8] and s["axes"]["maturity_years"] == [3, 5]
    (dropped,) = s["maturities_dropped"]
    assert dropped["maturity_years"] == 8 and dropped["coupon"] is None and "5.50 years" in dropped["reason"] and "extrapolated" in dropped["reason"]
    assert s["maturity_cap_years"] == 5 and s["last_eurex_expiry_years"] == 5.5 and all(x["horizon_years"] == 5 for x in s["simulations"])
    assert {g["maturity_years"] for g in m["grid"]} == {3, 5} and s["n_grid_points"] == len(m["grid"])
    assert all([r["maturity_years"] for r in f["by_maturity"]] == [3, 5] for f in m["families"].values())
    assert {r["maturity_years"] for r in m["reverse_solve"]["rows"]} == {3, 5}
    assert any("dropped" in line and "8" in line for line in logged)
    json.dumps(m, default=float, allow_nan=False)
    sys.path.insert(0, str(SCRIPTS))
    try:
        import run_structuring  # noqa: PLC0415 (the script's assumption text, without running it)
    finally:
        sys.path.remove(str(SCRIPTS))
    m["margin"].setdefault("coupon_annuity_K_unavailable_reason", "test input")
    text = run_structuring.build_assumptions(m)
    assert any(line.startswith("Maturities 8 years of the grid were dropped") for line in text)
    m["settings"]["maturities_dropped"] = []
    assert not any("were dropped" in line for line in run_structuring.build_assumptions(m))


def test_the_last_quoted_expiry_of_a_compact_record_is_its_last_forward_pillar():
    """An older archived date is calibrated as a compact record (no quotes): its parity forward pillars, one per quoted expiry, stand in."""
    full = SimpleNamespace(quotes=SimpleNamespace(T=np.array([0.1, 9.17, 2.0])), forward=SimpleNamespace(times=np.array([0.1, 3.0])))
    compact = SimpleNamespace(quotes=None, forward=SimpleNamespace(times=np.array([0.1, 4.9, 2.0])))
    assert S.last_quoted_expiry(full) == 9.17 and S.last_quoted_expiry(compact) == 4.9


# On the calibrated market: the grid reproduces the independently simulated sensitivity rows


@pytest.fixture(scope="module")
def real():
    if not PROCESSED_PATH.exists():
        pytest.skip("no processed market file")
    sens_path = METRICS / "sensitivity.json"
    if not sens_path.exists():
        pytest.skip("results/metrics/sensitivity.json not generated")
    sens = json.loads(sens_path.read_text())
    market = load_market()
    if sens["settings"]["valuation_date"] != market.valuation_date.isoformat() or any(sens["settings"]["mc"].get(k) != REFERENCE_MC[k] for k in REFERENCE_MC):
        pytest.skip("sensitivity.json is not on this market and the reference Monte Carlo settings")
    perf = simulate_perf(market, BASE_SPEC.with_(maturity_years=S.MAX_MATURITY_YEARS), "local_vol", mc=REFERENCE_MC)
    return S.Pricer(market, perf, True, TARGET_PRICE), {r["id"]: r for r in sens["rows"]}


def test_the_reference_point_equals_the_sensitivity_base_coupon(real):
    pr, rows = real
    base = pr.solve(BASE_SPEC)
    assert_json_close({"coupon": base.coupon, "coupon_se": base.coupon_se}, {k: rows["base|none|base"][k] for k in ("coupon", "coupon_se")})
    # the committed baseline, up to the rounding of another machine, on its own market and outside the refresh gate (which may rerun that date with --force)
    if pr.market.valuation_date == date(2026, 10, 23) and not in_gate():
        assert base.coupon == pytest.approx(0.06727008071342487, rel=1e-12)


@pytest.mark.parametrize(
    "row_id, change",
    [
        ("protection_barrier|protection_barrier|0.5", {"protection_barrier": 0.5}),
        ("protection_barrier|protection_barrier|0.7", {"protection_barrier": 0.7}),
        ("coupon_barrier|coupon_barrier|0.7", {"coupon_barrier": 0.7}),
        ("coupon_barrier|coupon_barrier|0.9", {"coupon_barrier": 0.9}),
        ("coupon_barrier|coupon_barrier|1.0", {"coupon_barrier": 1.0}),
        ("memory|memory|off", {"memory": False}),
        ("autocall_trigger|trigger_step_down_per_year|0.05", {"trigger_step_down": 0.05}),
        ("maturity|maturity_years|3", {"maturity_years": 3}),
        ("maturity|maturity_years|8", {"maturity_years": 8}),
    ],
)
def test_grid_points_equal_the_sensitivity_rows_on_the_same_paths(real, row_id, change):
    pr, rows = real
    if row_id not in rows:  # a later market may not reach this row (the refresh run)
        pytest.skip(f"sensitivity.json has no row {row_id} on this market")
    row, base = rows[row_id], pr.solve(BASE_SPEC)
    solved = pr.solve(BASE_SPEC.with_(**change))
    rec = S.point_record(pr, solved, base)
    # the same paths give the same numbers up to the rounding of another machine (its BLAS, its libm)
    fields = dict(S.SENSITIVITY_FIELDS)
    delta_key = fields.pop("delta_vs_base_bp")
    assert_json_close({ours: rec[ours] for ours in fields}, {ours: row[theirs] for ours, theirs in fields.items()})
    # a difference of two coupons, in basis points: it keeps their rounding however small it is, hence the absolute floor
    assert_json_close(rec["delta_vs_base_bp"], row[delta_key], abs_tol=1e-9)


# The saved file


@pytest.fixture(scope="module")
def saved() -> dict:
    path = METRICS / "structuring.json"
    if not path.exists():
        pytest.skip("results/metrics/structuring.json not generated (run scripts/run_structuring.py)")
    return json.loads(path.read_text())


def dropped_maturities(m: dict) -> list[int]:
    """Maturities of the grid dropped on the market of a saved file (beyond its last quoted expiry)."""
    return [d["maturity_years"] for d in m["settings"].get("maturities_dropped", [])]


def test_saved_file_has_the_documented_blocks_and_a_valuation_date(saved):
    """Consistency on any valuation date; the committed 2026-10-23 file is also pinned."""
    m = saved
    s, axes = m["settings"], m["settings"]["axes"]
    assert date.fromisoformat(m["valuation_date"]) and m["generated_by"] == "scripts/run_structuring.py" and m["assumptions"]
    assert s["n_grid_points"] == len(m["grid"]) == math.prod(len(v) for v in axes.values())
    assert s["mc"] == {k: REFERENCE_MC[k] for k in ("n_paths", "steps_per_year", "seed", "antithetic")}
    assert s["maturity_cap_years"] == max(axes["maturity_years"]) <= s["last_eurex_expiry_years"] and "extrapolated" in s["maturity_cap_reason"]
    dropped = dropped_maturities(m)
    if "maturities_requested" in s:
        assert sorted(axes["maturity_years"] + dropped) == sorted(s["maturities_requested"])
        assert all(d["coupon"] is None and d["reason"] and d["maturity_years"] > s["last_eurex_expiry_years"] for d in s["maturities_dropped"])
    if not dropped:
        assert s["n_grid_points"] == 600 and s["maturity_cap_years"] == 8 == S.MAX_MATURITY_YEARS
    assert set(m["families"]) == set(S.FAMILY_OVERRIDES) and set(m) >= {"reverse_solve", "margin", "checks", "figures", "runtime"}
    assert m["figures"] == ["results/figures/structuring_heatmap_5y.png", "results/figures/structuring_maturity.png"]
    assert not any(g["el_given_loss"] is None for g in m["grid"] if g["p_loss"] > 0.0)
    assert m["checks"]["quarterly_paths_vs_annual_paths_max_relative_difference"] < 1e-9 and "coupon_rate" not in m["settings"]["base_spec"]


def test_saved_reference_point_and_selected_points_equal_the_sensitivity_rows(saved):
    sens_path = METRICS / "sensitivity.json"
    if not sens_path.exists():
        pytest.skip("results/metrics/sensitivity.json not generated")
    sens = json.loads(sens_path.read_text())
    if sens["settings"]["valuation_date"] != saved["valuation_date"]:
        pytest.skip("sensitivity.json describes another valuation date")
    rows = {r["id"]: r for r in sens["rows"]}
    grid = {g["id"]: g for g in saved["grid"]}
    ref = grid[S.point_id(BASE_SPEC)]
    assert ref["coupon"] == rows["base|none|base"]["coupon"]
    for pb in (0.5, 0.7):
        assert grid[S.point_id(BASE_SPEC.with_(protection_barrier=pb))]["coupon"] == rows[f"protection_barrier|protection_barrier|{pb}"]["coupon"]
    for cb in (0.7, 0.9, 1.0):
        assert grid[S.point_id(BASE_SPEC.with_(coupon_barrier=cb))]["coupon"] == rows[f"coupon_barrier|coupon_barrier|{cb}"]["coupon"]
    cc = saved["checks"]["sensitivity_crosscheck"]
    assert cc["compared"] and cc["all_identical"] and cc["n_rows_matched"] == len(cc["rows"])
    assert cc["n_rows_matched"] >= (11 if not dropped_maturities(saved) else 1)  # the rows of a dropped maturity have no grid point


def test_saved_margin_block_costs_a_point_at_100_over_k(saved):
    mg = saved["margin"]
    assert [r["target_price"] for r in mg["coupon_by_target"]] == [0.98, 0.97, 0.96, 0.95]
    k = mg["coupon_annuity_K"]
    if k is None:
        assert mg["coupon_annuity_K_unavailable_reason"] and mg["coupon_bp_per_margin_point"] is None
        pytest.skip("pricing.json was not available to this run: K is null with its reason")
    assert mg["coupon_bp_per_margin_point"] == pytest.approx(100.0 / k["value"], abs=1e-12)
    pricing = METRICS / "pricing.json"
    if pricing.exists():
        p = json.loads(pricing.read_text())
        if p["valuation_date"] == saved["valuation_date"]:
            assert k == p["legs_at_solved_coupon"]["coupon_annuity"]
    assert mg["max_abs_measured_bp_per_margin_point_minus_100_over_K_this_run"] < 1e-9
    assert mg["margin_per_year_of_expected_life"][0]["value"] == pytest.approx(0.02 / mg["expected_life_years"]["value"], abs=1e-12)


def test_saved_grid_is_monotone_within_two_paired_standard_errors(saved):
    axes = saved["settings"]["axes"]
    n_other = len(axes["maturity_years"]) * len(axes["trigger_step_down"]) * len(axes["memory"])
    for axis, other in (("coupon_barrier", "protection_barrier"), ("protection_barrier", "coupon_barrier")):
        c = saved["checks"][f"monotone_in_{axis}"]
        assert c["n_pairs"] == n_other * (len(axes[axis]) - 1) * len(axes[other]) and c["tolerance_paired_se"] == 2.0, axis
        assert c["n_violations"] == len(c["violations"]), axis
        if not in_gate():  # statistical bound, skipped on regenerated metrics in the refresh run
            assert c["n_violations"] == 0, axis
    if in_gate():
        pytest.skip("refresh gate: the counts are consistent; the 2-standard-error bounds are not asserted on a later market's regenerated grid")
    # and the unpaired reading of the grid itself: along every barrier, the coupons do not fall by more than two standard errors of the two points
    by = {}
    for g in saved["grid"]:
        by[(g["maturity_years"], g["trigger_step_down"], g["memory"], g["coupon_barrier"], g["protection_barrier"])] = g
    for (t, sd, mem, cb, pb), g in by.items():
        for nxt in ((t, sd, mem, round(cb + 0.1, 10), pb), (t, sd, mem, cb, round(pb + 0.05, 10))):
            if nxt in by:
                assert by[nxt]["coupon"] - g["coupon"] > -2.0 * math.hypot(g["coupon_se"], by[nxt]["coupon_se"])


def test_saved_reverse_solve_is_null_outside_the_grid_and_inside_the_bracket_otherwise(saved):
    grid = {(g["maturity_years"], g["coupon_barrier"], g["protection_barrier"]): g["coupon"] for g in saved["grid"] if g["trigger_step_down"] == 0.0 and g["memory"]}
    axes = saved["settings"]["axes"]
    rows = saved["reverse_solve"]["rows"]
    assert len(rows) == len(axes["maturity_years"]) * 2 * len(saved["reverse_solve"]["targets"])
    seen = set()
    for r in rows:
        t = r["maturity_years"]
        if r["vary"] == "protection_barrier":
            xs = axes["protection_barrier"]
            cs = [grid[(t, BASE_SPEC.coupon_barrier, x)] for x in xs]
        else:
            xs = axes["coupon_barrier"]
            cs = [grid[(t, x, BASE_SPEC.protection_barrier)] for x in xs]
        b = S.bracket_target(xs, cs, r["target_coupon"])
        assert r["status"] == b["status"]
        seen.add(r["status"])
        if r["target_coupon"] < min(cs) or r["target_coupon"] > max(cs):
            assert r["solution"] is None and r["solution_se"] is None and r["coupon_at_solution"] is None
        else:
            assert r["solution"] == pytest.approx(b["x"], abs=1e-12) and min(xs) <= r["solution"] <= max(xs) and r["solution_se"] > 0.0
            lo, hi = r["bracket"]["low"], r["bracket"]["high"]
            assert lo["coupon"] <= r["target_coupon"] <= hi["coupon"]
    assert seen <= {"interpolated", "below_grid", "above_grid"}
    if saved["valuation_date"] == "2026-10-23" and not in_gate():  # that market exercises both outcomes; another market (or the gate) may put every target inside or outside the grid
        assert {"interpolated", "below_grid", "above_grid"} <= seen
