"""In-life view (autocall.analysis.inlife, scripts/run_inlife.py).

Unit tests run on the two full snapshots under data/processed (2026-10-22 and 2026-10-23), on flat synthetic markets and on a
coarse PDE grid where only identities are checked. The published inlife.json is checked for identities and consistency flags;
statistical bounds (|z| <= 2) and market-dependent agreements are skipped when AUTOCALL_REFRESH_GATE=1.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from autocall.analysis import inlife as il
from autocall.analysis.config import BASE_SPEC, TARGET_PRICE
from autocall.market.snapshot import CALIBRATION_KEYS, MarketSnapshot, load_record, processed_path
from autocall.mc import black_digital_call
from autocall.pde import REFERENCE_PDE, PDEGrid, price_pde
from autocall.results import FIGURES, METRICS, ROOT

D1, D2, D3 = date(2026, 10, 22), date(2026, 10, 23), date(2026, 10, 26)
PROCESSED = ROOT / "data" / "processed"
HAVE_MARKET = all(processed_path(d, PROCESSED).exists() for d in (D1, D2))
needs_market = pytest.mark.skipif(not HAVE_MARKET, reason="data/processed/market_20261022.json and market_20261023.json are required")
COARSE = PDEGrid(nx=601, steps_per_year=100)  # identities hold at any grid; this one is fast
IN_GATE = os.environ.get("AUTOCALL_REFRESH_GATE") == "1"
GATE_REASON = "statistical or market-dependent bound: not asserted inside the unattended refresh gate (consistency is checked instead)"
HISTORY_PRICING = ROOT / "results" / "history" / f"{D2:%Y%m%d}" / "metrics" / "pricing.json"


@pytest.fixture(scope="module")
def snaps() -> dict[date, MarketSnapshot]:
    if not HAVE_MARKET:
        pytest.skip("processed snapshots absent")
    return {d: load_record(d, PROCESSED) for d in (D1, D2)}


# Synthetic flat market
@dataclass(frozen=True)
class FlatMarket:
    """Flat vol, flat rate and dividend yield: what price_pde and mc_check read."""

    spot: float = 100.0
    sigma: float = 0.2
    r: float = 0.02
    q: float = 0.03

    def df(self, T):
        return np.exp(-self.r * np.asarray(T, dtype=float))

    def fwd(self, T):
        return self.spot * np.exp((self.r - self.q) * np.asarray(T, dtype=float))

    def local_vol(self, k, t):
        return np.full(np.shape(k), self.sigma)


def test_notional_is_the_risk_notional():
    from autocall.analysis.risk import NOTIONAL

    assert il.NOTIONAL == NOTIONAL


def test_pde_bumps_are_those_of_the_risk_greeks():
    from autocall.analysis.pricer import DEFAULT_BUMPS

    assert il.SPOT_BUMP == DEFAULT_BUMPS["spot"] and il.VOL_SHIFT == DEFAULT_BUMPS["vol"]


def test_the_code_fingerprint_covers_every_module_that_computes_a_stored_number():
    """Rows, explains and checks are reused while the fingerprint of INLIFE_CODE is unchanged: every source file whose bytes
    can move a stored number (PDE, payoff, engine, curves, surface, local vol, the quotes of the refit vega, the records)
    must be in it."""
    numeric = {
        "analysis/inlife.py",
        "analysis/config.py",
        "analysis/pricer.py",
        "pde/solver.py",
        "product.py",
        "mc/engine.py",
        "market/curves.py",
        "market/localvol.py",
        "market/ssvi.py",
        "market/implied.py",
        "market/snapshot.py",
    }
    assert numeric <= set(il.INLIFE_CODE)
    assert all((il.SRC_ROOT / name).is_file() for name in il.INLIFE_CODE)


def test_observation_dates_status_and_first_observation_rule():
    note = il.SeasonedNote(date(2026, 9, 28), 6301.28, 0.065)
    assert [d.isoformat() for d in note.observation_dates()] == ["2027-09-28", "2028-09-27", "2029-09-27", "2030-09-27", "2031-09-27"]  # ACT/365, 2028 leap
    assert note.status_on(date(2027, 9, 27)) == (il.STATUS_OK, None)
    for d in (date(2027, 9, 28), date(2027, 9, 29), date(2030, 1, 1)):
        status, reason = note.status_on(d)
        assert status == il.STATUS_AFTER_FIRST_OBSERVATION and "2027-09-28" in reason
    with pytest.raises(ValueError):
        note.status_on(date(2026, 9, 27))
    assert note.to_dict()["spec"]["coupon_rate"] == 0.065


@needs_market
def test_parallel_shift_moves_every_implied_vol_by_the_shift_with_exact_derivatives(snaps):
    surf = snaps[D2].surface
    s = il.ParallelVolShift(surf, 0.01)
    k = np.array([-1.0, -0.3, 0.0, 0.2, 0.5])
    T = np.array([0.1, 0.5, 2.0, 5.0, 9.5])
    iv = np.sqrt(s.total_variance(k, T) / T)
    np.testing.assert_allclose(iv - surf.implied_vol(k, T), 0.01, atol=1e-12)
    w, w_k, w_kk, w_T = s.derivatives(k, T)
    e = 1e-5
    np.testing.assert_allclose((s.total_variance(k + e, T) - s.total_variance(k - e, T)) / (2 * e), w_k, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose((s.total_variance(k + e, T) - 2 * w + s.total_variance(k - e, T)) / e**2, w_kk, rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose((s.total_variance(k, T + e) - s.total_variance(k, T - e)) / (2 * e), w_T, rtol=1e-6, atol=1e-9)
    zero = il.ParallelVolShift(surf, 0.0)
    for a, b in zip(zero.derivatives(k, T), surf.derivatives(k, T)):
        np.testing.assert_array_equal(a, b)


# Identities and Monte Carlo
@needs_market
def test_t_start_zero_with_spot_ratio_one_equals_the_new_note_price(snaps):
    m = snaps[D2]
    note = il.SeasonedNote(D2, float(m.spot), 0.067)
    row, base = il.value_note(m, note, D2, COARSE)
    new = price_pde(m, BASE_SPEC, grid=COARSE, coupon_rate=0.067)
    assert row["status"] == il.STATUS_OK and row["t_start_years"] == 0.0 and row["spot_over_strike"] == 1.0
    assert row["price"] == new.price and base.price == new.price
    ident = il.new_note_identity(m, note, row, COARSE)
    assert ident["abs_difference"] == 0.0


@needs_market
def test_a_coupon_solved_on_the_strike_record_prices_the_note_at_the_target(snaps):
    m = snaps[D1]
    coupon = price_pde(m, BASE_SPEC, grid=COARSE, strike_spot=float(m.spot)).coupon_for_target(TARGET_PRICE)
    row, _ = il.value_note(m, il.SeasonedNote(D1, float(m.spot), coupon), D1, COARSE)
    assert row["price"] == pytest.approx(TARGET_PRICE, abs=1e-14)


def test_time_shift_and_spot_scaling_match_monte_carlo_and_the_closed_form_on_a_flat_market():
    """Flat vol: the log-Euler step is exact in law, so the MC has no time-step bias; fixed seed, so the test is deterministic."""
    m = FlatMarket()
    strike = 105.0  # the index fell about 4.8% since the strike
    note = il.SeasonedNote(date(2026, 1, 1), strike, 0.07)
    t = 73 / 365
    base = il.note_price(m, note, t, REFERENCE_PDE)
    tau = 1.0 - t
    p_closed = float(black_digital_call(m.fwd(tau) / m.spot, strike / m.spot, tau, m.sigma, 1.0))
    from autocall.pde import price_european

    p_pde = float(np.ravel(price_european(m, tau, [("digital_call", strike / m.spot)], grid=REFERENCE_PDE))[0]) / float(m.df(tau))
    assert p_pde == pytest.approx(p_closed, abs=2e-4)
    row = {"status": il.STATUS_OK, "valuation_date": "2026-03-15", "t_start_years": t, "spot_over_strike": m.spot / strike, "price": float(base.price), "p_call_next": p_pde}
    out = il.mc_check(m, note, row, {"n_paths": 200_000, "steps_per_year": 52, "seed": 7, "antithetic": True})
    assert out["shifted_observation_times_years"][0] == pytest.approx(1.0 - t)
    assert abs(out["z"]) < 3.0 and out["mc_stderr"] < 1e-3
    assert abs(out["p_call_next_z"]) < 3.0
    assert out["within_2se"] == (abs(out["z"]) <= 2.0)


@needs_market
def test_the_seasoned_value_is_monotone_in_spot_and_the_spot_scaling_is_the_engine_y0_bump(snaps):
    m = snaps[D2]
    note = il.SeasonedNote(date(2026, 9, 28), 6301.28, 0.0656)
    t = note.elapsed(D2)
    base = il.note_price(m, note, t, COARSE)
    bumped = price_pde(m, BASE_SPEC, grid=COARSE, t_start=t, strike_spot=6301.28, coupon_rate=0.0656, y0=1.01)
    assert float(base.price_at(1.01)) == pytest.approx(bumped.price, abs=1e-15)
    vals = base.price_at(np.array([0.9, 1.0, 1.1]))
    assert vals[0] < vals[1] < vals[2]


# Explain
@needs_market
def test_the_substitution_explain_telescopes_to_the_full_revaluation(snaps):
    m0, m1 = snaps[D1], snaps[D2]
    note = il.SeasonedNote(date(2026, 9, 28), 6301.28, 0.0656)
    r0, b0 = il.value_note(m0, note, D1, COARSE)
    r1, _ = il.value_note(m1, note, D2, COARSE)
    e = il.explain_pair(m0, m1, note, r0, r1, COARSE, b0)
    assert list(e["substitution_bank_eur_per_10m"]) == list(il.SUBSTITUTION_ORDER)
    assert abs(e["telescoping_residual_bank_eur_per_10m"]) < 1e-6
    assert e["actual_bank_eur_per_10m"] == pytest.approx(-il.NOTIONAL * (r1["price"] - r0["price"]), abs=1e-9)
    st = e["stage_values"]
    assert st["start"] == r0["price"] and st["end"] == r1["price"]
    t0 = r0["t_start_years"]
    y = m1.spot / m0.spot
    assert st["after_spot"] == pytest.approx(price_pde(m0, BASE_SPEC, grid=COARSE, t_start=t0, strike_spot=6301.28, coupon_rate=0.0656, y0=y).price, abs=1e-15)
    assert st["after_forward"] == il.note_price(m1, note, t0, COARSE).price  # the later market whole, still at t0
    # without a base solve the explain solves it again: same numbers
    assert il.jsonable(il.explain_pair(m0, m1, note, r0, r1, COARSE)) == il.jsonable(e)
    # Greek explain: the unexplained part is what the four terms leave
    g = e["greek_bank_eur_per_10m"]
    assert e["unexplained_bank_eur_per_10m"] == pytest.approx(e["actual_bank_eur_per_10m"] - sum(g.values()), abs=1e-6)
    assert g["theta"] == pytest.approx(-il.NOTIONAL * r0["theta_per_day"] * 1)
    assert g["delta"] == pytest.approx(-il.NOTIONAL * r0["delta_per_1pct_spot"] * 100 * (y - 1))
    net = e["unexplained_net_of_model_dynamics_bank_eur_per_10m"]
    assert net == pytest.approx(e["unexplained_bank_eur_per_10m"] + g["vega"] - e["vega_net_of_model_dynamics_bank_eur_per_10m"], abs=1e-6)


@needs_market
def test_the_model_atm_vol_at_the_unmoved_spot_is_the_surface_atm_vol(snaps):
    m = snaps[D2]
    assert il.model_atm_vol(m, 4.9, 1.0, REFERENCE_PDE) == pytest.approx(il.atm_fwd_vol(m, 4.9), abs=2e-4)


@needs_market
def test_after_the_first_observation_rows_carry_no_number_and_tracking_does_not_fail(snaps):
    from autocall.analysis.market_history import Record

    records = [Record(d, "full", s, s.fingerprint()) for d, s in snaps.items()]
    for strike in (date(2025, 10, 1), date(2025, 10, 23)):  # the second puts 2026-10-23 exactly on the first observation date
        note = il.SeasonedNote(strike, 5000.0, 0.07)
        out = il.track_note(note, records, COARSE)
        rows = [r for r in out["rows"] if r["valuation_date"] == "2026-10-23"]
        assert rows and rows[0]["status"] == il.STATUS_AFTER_FIRST_OBSERVATION and rows[0]["reason"]
        for r in out["rows"]:
            if r["status"] != il.STATUS_OK:
                assert all(r[k] is None for k in il.NUMERIC_ROW_KEYS)
        assert all(e["from"] < "2026-10-23" for e in out["pnl_explain"])
        summary = il.summarize(out["rows"], out["pnl_explain"], strike)
        assert summary["n_not_supported"] >= 1


# Inputs: strike terms, records, closes
def _calibration_block(snap: MarketSnapshot) -> dict:
    block = {k: None for k in CALIBRATION_KEYS}
    block.update(source="test", spot_source="sx5e_history", final_model="svi_theta", n_quotes=0, n_expiries=len(snap.parity), rmse_vol_points_unweighted=0.1, rmse_vol_points_weighted=0.1, max_abs_error_vol_points=0.5, arbitrage_passed=True)
    return block


def _processed(tmp: Path, snaps: dict[date, MarketSnapshot], later: bool = True) -> Path:
    """Records of 2026-10-22 and -23 (full), plus a record dated after the valuation date (compact) when `later`."""
    out = tmp / "processed"
    out.mkdir(parents=True, exist_ok=True)
    for d in snaps:
        shutil.copy(processed_path(d, PROCESSED), processed_path(d, out))
    if later:
        s = snaps[D2]
        replace(s.bumped(rate_shift=0.002), valuation_date=D3, quotes=None, calibration=_calibration_block(s)).to_json(processed_path(D3, out), compact=True)
    return out


def _history(tmp: Path) -> Path:
    root = tmp / "history"
    (root / f"{D2:%Y%m%d}" / "metrics").mkdir(parents=True)
    shutil.copy(HISTORY_PRICING, root / f"{D2:%Y%m%d}" / "metrics" / "pricing.json")
    return root


def test_missing_strike_terms_raise_a_clear_error(tmp_path):
    with pytest.raises(il.StrikeTermsMissing, match="no archived pricing.json"):
        il.read_strike_terms(D2, [tmp_path / "nowhere"])
    bad = tmp_path / "h" / f"{D2:%Y%m%d}" / "metrics"
    bad.mkdir(parents=True)
    (bad / "pricing.json").write_text(json.dumps({"valuation_date": "2026-10-22", "coupon_quoted": 0.067, "spot": 6000.0}))
    with pytest.raises(il.StrikeTermsMissing, match="dated 2026-10-22"):
        il.read_strike_terms(D2, [tmp_path / "h"])


@needs_market
def test_build_without_strike_terms_reports_the_live_note_unavailable_and_succeeds(tmp_path, snaps):
    res = il.build_inlife(
        D2, processed_dir=_processed(tmp_path, snaps, later=False), archive=tmp_path / "no_raw", roots=[tmp_path / "empty"], grid=COARSE,
        retro_strike=D1, retro_last=D2, validate=False,
    )
    live = res["live_tracking"]
    assert live["status"] == il.STATUS_UNAVAILABLE and "strike terms unavailable" in live["reason"] and live["rows"] == []
    assert res["retro_note"]["status"] == il.STATUS_OK and len(res["retro_note"]["rows"]) == 2


@needs_market
@pytest.mark.skipif(not HISTORY_PRICING.exists(), reason="results/history/20261023/metrics/pricing.json absent")
def test_records_dated_after_the_valuation_date_are_ignored(tmp_path, snaps):
    processed = _processed(tmp_path, snaps)
    assert processed_path(D3, processed).exists()
    res = il.build_inlife(D2, processed_dir=processed, archive=tmp_path / "no_raw", roots=[_history(tmp_path)], grid=COARSE, retro_strike=D1, retro_last=D3, validate=False)
    dates = [r["valuation_date"] for b in ("retro_note", "live_tracking") for r in res[b]["rows"]]
    assert dates and max(dates) == "2026-10-23" and "2026-10-26" not in dates
    assert res["retro_note"]["window"]["last"] == "2026-10-23"
    assert res["live_tracking"]["strike_date_check"]["status"] == il.STATUS_OK
    later = il.build_inlife(D3, processed_dir=processed, archive=tmp_path / "no_raw", roots=[_history(tmp_path / "b")], grid=COARSE, retro_strike=D1, retro_last=D2, validate=False)
    assert [r["valuation_date"] for r in later["live_tracking"]["rows"]] == ["2026-10-23", "2026-10-26"]
    assert len(later["live_tracking"]["pnl_explain"]) == 1


def test_the_strike_close_ignores_rows_after_the_valuation_date(tmp_path):
    csv = tmp_path / "sx5e_history.csv"
    csv.write_text("date,close,source\n2026-10-22,6087.01,stoxx_3m\n2026-10-23,6068.22,stoxx_3m\n2026-10-26,6100.00,stoxx_3m\n")
    assert il.strike_close(D2, D2, csv)[:2] == (6068.22, "stoxx_3m")
    close, source, why = il.strike_close(D3, D2, csv)
    assert close is None and source is None and "after the valuation date" in why
    assert il.strike_close(date(2026, 10, 21), D2, csv)[0] is None
    assert il.strike_close(D2, D2, tmp_path / "absent.csv")[0] is None


@needs_market
def test_incremental_tracking_reuses_rows_bit_for_bit_and_recomputes_on_a_failed_anchor(snaps):
    from autocall.analysis.market_history import Record

    records = [Record(d, "full", s, s.fingerprint()) for d, s in snaps.items()]
    note = il.SeasonedNote(date(2026, 9, 28), 6301.28, 0.0656)
    first = il.track_note(note, records, COARSE, code="c1")
    first.pop("_bases")
    stored = json.loads(json.dumps(first))
    again = il.track_note(note, records, COARSE, previous=stored, previous_code="c1", code="c1")
    assert again["incremental"]["rows_reused"] == 2 and again["incremental"]["explains_reused"] == 1 and not again["incremental"]["anchor"]["checked"]
    assert again["rows"] == stored["rows"] and again["pnl_explain"] == stored["pnl_explain"]
    moved = il.track_note(note, records, COARSE, previous=stored, previous_code="c1", code="c2")  # code changed, numbers did not
    assert moved["incremental"]["anchor"] == {"checked": True, "date": "2026-10-23", "row_bit_for_bit": True, "explain": ["2026-10-22", "2026-10-23"], "explain_bit_for_bit": True}
    assert moved["incremental"]["rows_reused"] == 2
    tampered = json.loads(json.dumps(stored))
    tampered["rows"][1]["price"] += 1e-9
    redone = il.track_note(note, records, COARSE, previous=tampered, previous_code="c1", code="c2")
    assert redone["incremental"]["anchor"]["row_bit_for_bit"] is False and redone["incremental"]["rows_computed"] == ["2026-10-22", "2026-10-23"]
    assert redone["rows"] == stored["rows"]
    refp = json.loads(json.dumps(stored))
    refp["rows"][0]["record_fingerprint"] = "another record"
    part = il.track_note(note, records, COARSE, previous=refp, previous_code="c1", code="c1")
    assert part["incremental"]["rows_computed"] == ["2026-10-22"] and part["incremental"]["explains_computed"] == 1


# Vega definitions
@needs_market
def test_a_compact_record_has_no_refit_vega():
    snap = load_record(D2, PROCESSED)
    out = il.vega_definitions(replace(snap, quotes=None), [])
    assert out["status"] == il.STATUS_UNAVAILABLE and "compact" in out["reason"]


@needs_market
@pytest.mark.skipif(IN_GATE, reason=GATE_REASON)
def test_parallel_surface_and_refit_vega_agree_on_the_full_record(snaps):
    m = snaps[D2]
    note = il.SeasonedNote(D2, float(m.spot), 0.067)
    row, _ = il.value_note(m, note, D2, COARSE)
    out = il.vega_definitions(m, [("live_note", note, row)], COARSE)
    item = out["items"]["live_note"]
    levels = out["refit_vol_shift_at_note_levels_vol_points"]
    assert list(levels) == ["1y", "2y", "3y", "4y", "5y"] and all(list(v) == ["60%", "80%", "100%"] for v in levels.values())
    assert levels["1y"]["100%"] == pytest.approx(out["refit_atm_fwd_vol_shift_vol_points"]["1y"], abs=0.05)  # ATM spot vs ATM forward
    assert item["within_tolerance"] == (abs(item["relative_difference"]) <= il.VEGA_AGREEMENT_TOLERANCE)
    assert item["within_tolerance"], f"parallel {item['parallel_surface_per_vol_point']} vs refit {item['refit_per_vol_point']}"


def test_strike_date_check_flags_follow_the_z():
    row = {"status": il.STATUS_OK, "valuation_date": "2026-10-23", "price": 0.9798}
    terms = {"price_at_quoted": 0.9800, "price_at_quoted_stderr": 0.0001, "source": "x", "mc": {}}
    out = il.strike_date_check(row, terms)
    assert out["z"] == pytest.approx(-2.0) and out["within_2se"] == (abs(out["z"]) <= 2.0)
    assert il.strike_date_check(None, terms)["status"] == il.STATUS_UNAVAILABLE


# The script, end to end
def _run_inlife_script():
    """Import scripts/run_inlife.py as a module (its main() is not run)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_script_run_inlife", ROOT / "scripts" / "run_inlife.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_previous_read_from_names_the_published_file_not_the_staging_folder(tmp_path, monkeypatch):
    """The refresh stages the run in results/.refresh-<stamp>/ (seeded with copies of the live metrics, deleted after the swap):
    previous_read_from names the published results/metrics/inlife.json, never that folder; --previous as given."""
    from autocall.data.store import repo_relative

    script = _run_inlife_script()
    staged, live = tmp_path / ".refresh-20261030T000000Z-1" / "metrics", tmp_path / "live"
    for folder in (staged, live):
        folder.mkdir(parents=True)
        (folder / "inlife.json").write_text(json.dumps({"source": folder.name}))
    monkeypatch.setattr(script, "METRICS", staged)
    monkeypatch.setattr(script, "LIVE_METRICS", live)
    assert script.previous_file(None) == ({"source": "metrics"}, "results/metrics/inlife.json")
    (staged / "inlife.json").unlink()  # no staged copy: the live file, under its published name
    assert script.previous_file(None) == ({"source": "live"}, "results/metrics/inlife.json")
    explicit = live / "inlife.json"
    assert script.previous_file(explicit) == ({"source": "live"}, repo_relative(explicit))
    monkeypatch.setattr(script, "LIVE_METRICS", tmp_path / "nowhere")
    explicit.unlink()
    assert script.previous_file(None) == (None, None)


@needs_market
def test_the_script_succeeds_with_a_tracked_note_past_its_first_observation(tmp_path, snaps, monkeypatch):
    """Build, both figures and the printed summary when the tracked note (struck 2025-10-23) is valued on 2026-10-22 and
    refused on 2026-10-23, its first observation date. Inputs, metrics and figures stay in tmp."""
    strike = date(2025, 10, 23)
    roots = tmp_path / "history"
    (roots / f"{strike:%Y%m%d}" / "metrics").mkdir(parents=True)
    (roots / f"{strike:%Y%m%d}" / "metrics" / "pricing.json").write_text(json.dumps({"valuation_date": strike.isoformat(), "coupon_quoted": 0.067, "spot": 5000.0}))
    processed = _processed(tmp_path, snaps, later=False)
    script = _run_inlife_script()
    saved: dict[str, dict] = {}

    def build(until, **kwargs):
        return il.build_inlife(
            until, full=True, processed_dir=processed, archive=tmp_path / "no_raw", roots=[roots], grid=COARSE,
            retro_strike=D1, retro_last=D2, live_strike=strike, validate=False, progress=kwargs.get("progress", print),
        )

    def save(section, data):
        saved[section] = json.loads(json.dumps(data, default=float))
        return tmp_path / f"{section}.json"

    monkeypatch.setattr(script, "build_inlife", build)
    monkeypatch.setattr(script, "figure_path", lambda name: tmp_path / name)
    monkeypatch.setattr(script, "save_metrics", save)
    import matplotlib

    with matplotlib.rc_context():  # the script's style must not leak into the other tests of the process
        assert script.main(["--full", "--until", D2.isoformat()]) == 0
    live = saved["inlife"]["live_tracking"]
    assert live["status"] == il.STATUS_OK
    assert [r["status"] for r in live["rows"]] == [il.STATUS_OK, il.STATUS_AFTER_FIRST_OBSERVATION]
    assert live["pnl_explain"] == [] and live["summary"]["n_not_supported"] == 1
    assert live["strike_date_check"]["status"] == il.STATUS_UNAVAILABLE
    assert live["summary"]["bank_pnl_since_strike_eur_per_10m"] is None and live["summary"]["bank_pnl_since_strike_reason"]
    assert saved["inlife"]["retro_note"]["summary"]["n_explains"] == 1
    for name in script.FIGURES:
        assert (tmp_path / name).stat().st_size > 0


def test_an_unchanged_price_gives_a_zero_bank_pnl_without_a_negative_zero():
    row = {"status": il.STATUS_OK, "valuation_date": "2026-10-23", "price": 0.9797482318904902, "spot_over_strike": 1.0, "p_call_next": 0.5}
    out = il.summarize([row], [], date(2026, 10, 23))
    assert out["bank_pnl_since_strike_eur_per_10m"] == 0.0 and str(out["bank_pnl_since_strike_eur_per_10m"]) == "0.0"


# The published file
def _published() -> dict:
    path = METRICS / "inlife.json"
    if not path.exists():
        pytest.skip("results/metrics/inlife.json not written yet: run scripts/run_inlife.py")
    return json.loads(path.read_text())


def test_published_file_has_the_contract_keys_and_figures():
    res = _published()
    for key in ("valuation_date", "settings", "assumptions", "generated_by", "retro_note", "live_tracking", "validation", "runtime_seconds", "load_average_at_start"):
        assert key in res
    assert res["generated_by"] == "scripts/run_inlife.py" and res["assumptions"]
    for name in res["figures"]:
        assert (FIGURES / name).exists(), name
    vd = res["valuation_date"]
    for block in ("retro_note", "live_tracking"):
        for r in res[block]["rows"]:
            assert r["valuation_date"] <= vd
            assert set(r) == set(il.ROW_KEYS)
            if r["status"] != il.STATUS_OK:
                assert all(r[k] is None for k in il.NUMERIC_ROW_KEYS) and r["reason"]


def test_published_explains_telescope_and_their_unexplained_part_is_reported():
    res = _published()
    for block in ("retro_note", "live_tracking"):
        b = res[block]
        ok = [r for r in b["rows"] if r["status"] == il.STATUS_OK]
        assert len(b["pnl_explain"]) == max(0, len(ok) - 1)
        for e in b["pnl_explain"]:
            steps = e["substitution_bank_eur_per_10m"]
            assert list(steps) == sorted(il.SUBSTITUTION_ORDER) or set(steps) == set(il.SUBSTITUTION_ORDER)
            assert abs(e["telescoping_residual_bank_eur_per_10m"]) < 1e-6
            assert sum(steps.values()) == pytest.approx(e["actual_bank_eur_per_10m"], abs=1e-6)
            g = sum(v for v in e["greek_bank_eur_per_10m"].values() if v is not None)
            assert e["unexplained_bank_eur_per_10m"] == pytest.approx(e["actual_bank_eur_per_10m"] - g, abs=1e-6)


def test_published_checks_are_consistent():
    res = _published()
    val = res["validation"]
    for ident in val.get("new_note_identity", {}).values():
        if ident["status"] == il.STATUS_OK:
            assert ident["abs_difference"] < 1e-12
    checks = [val.get("mc_check") or {}, res["live_tracking"].get("strike_date_check") or {}]
    for c in checks:
        if c.get("status") == il.STATUS_OK:
            assert c["within_2se"] == (abs(c["z"]) <= il.MC_Z_LIMIT)
    vd = val.get("vega_definitions") or {}
    for item in (vd.get("items") or {}).values():
        if item.get("status") == il.STATUS_OK:
            assert item["within_tolerance"] == (abs(item["relative_difference"]) <= vd["tolerance_relative"])


@pytest.mark.skipif(IN_GATE, reason=GATE_REASON)
def test_published_pde_agrees_with_monte_carlo_within_two_standard_errors():
    res = _published()
    mc = res["validation"]["mc_check"]
    assert mc["status"] == il.STATUS_OK and mc["within_2se"], mc
    check = res["live_tracking"]["strike_date_check"]
    assert check["status"] == il.STATUS_OK and check["within_2se"], check
    vd = res["validation"]["vega_definitions"]
    assert all(item["within_tolerance"] for item in vd["items"].values()), vd["items"]
