"""Hedge simulation of the bank's short note, delta-hedged with FESX at the PDE delta (results/metrics/hedging.json).

The risk report (risk.json) is instantaneous. Here the bank sells the note at its model value, holds the PDE delta in FESX,
rebalances daily, weekly or monthly and pays the note's cash flows. The terminal P&L (EUR per EUR 10m, present value at the
valuation date, positive = the bank gains) measures the hedge. Three parts:
- (a) model world: local-vol paths, hedge at the local-vol PDE delta (mean P&L zero within its standard error, spread falling with
  the rebalancing interval), plus a flat-vol check on exact Black-Scholes paths.
- (b) SLV world: the same hedge on stochastic-local-vol paths for the mixing fractions of model_risk.json, 'indicative' unless
  model_risk.json band_bp.quotable is true.
- (c) history: monthly launches with a complete 5-year window on the SX5E closes, P&L split into gamma-theta, dividend carry and
  residual. Standard errors are Newey-West HAC with 60 monthly lags (the windows overlap), next to the naive ones.

Run: uv run python scripts/run_hedging.py [--date YYYY-MM-DD] [--n-paths 20000] [--workers 4] [--cost-per-contract 0]
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from autocall.analysis import hedging as Hd  # noqa: E402
from autocall.analysis import historical_terms as H  # noqa: E402
from autocall.analysis.config import BASE_SPEC, TARGET_PRICE  # noqa: E402
from autocall.analysis.risk import FESX_POINT_VALUE, NOTIONAL  # noqa: E402
from autocall.backtest.history import load_sx5e_gross_return_history  # noqa: E402
from autocall.market import load_market  # noqa: E402
from autocall.market.heston import HestonParams  # noqa: E402
from autocall.mc import simulate_black_scholes, simulate_local_vol  # noqa: E402
from autocall.mc.slv import DEFAULT_SCHEME, VarianceFactor, calibrate_leverage, simulate_slv  # noqa: E402
from autocall.pde import REFERENCE_PDE  # noqa: E402
from autocall.plotting import GREEN, GREY, INDIGO, INK, ONE_COL, ROSE, label_lines, plt  # noqa: E402
from autocall.product import AutocallSpec, cashflow_components  # noqa: E402
from autocall.results import METRICS, figure_path, save_metrics  # noqa: E402

N_PATHS = 20_000
SEED_PATHS = 20261031  # also used by the SLV paths and their local-vol pair (common random numbers)
SEED_BLACK_SCHOLES = 20261101
BS_SIGMA = 0.20  # test value, not a market input
PUT_SPEC = AutocallSpec(maturity_years=1, obs_per_year=1, autocall_trigger=math.inf, coupon_rate=0.0, coupon_barrier=100.0, memory=False, protection_barrier=1.0)
HISTORY_LAUNCHES = ("2000-01-01", "2021-12-31")
WORST_N = 5
DEFAULT_WORKERS = 4
RUNTIME_BUDGET_SECONDS = 600.0
VOL_GAP_BINS = (-15.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 10.0, 40.0)  # vol points
FREQ_COLORS = {"daily": INDIGO, "weekly": ROSE, "monthly": GREEN}

T_START = time.perf_counter()


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T_START:6.0f} s, load {os.getloadavg()[0]:.1f}] {msg}", flush=True)


def load_average() -> list[float]:
    return [round(v, 2) for v in os.getloadavg()]


def _py(o):
    """JSON-safe copy (numpy scalars and arrays to Python, NaN to None)."""
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_py(v) for v in o.tolist()]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    return o


def read_metrics(section: str, attempts: int = 6) -> tuple[dict | None, str | None]:
    """results/metrics/<section>.json, retried while another job rewrites it; (None, reason) when unusable."""
    path = METRICS / f"{section}.json"
    for _ in range(attempts):
        if not path.exists():
            return None, f"results/metrics/{section}.json not found"
        try:
            return json.loads(path.read_text()), None
        except json.JSONDecodeError:
            time.sleep(5.0)
    return None, f"results/metrics/{section}.json did not parse after {attempts} attempts"


def same_market(d: dict | None, valuation_date: str, section: str) -> str | None:
    """None when `d` describes `valuation_date`, else the reason it cannot be used."""
    if d is None:
        return f"results/metrics/{section}.json unavailable"
    vd = d.get("valuation_date") or (d.get("market") or {}).get("valuation_date")
    if vd != valuation_date:
        return f"results/metrics/{section}.json is on the market of {vd}, this run on that of {valuation_date}"
    return None


def same_note(d: dict, coupon: float, spot: float, section: str) -> str | None:
    """None when `d` prices the note of this run (coupon.value and market.spot equal `coupon` and `spot` exactly), else the reason.
    The date alone is not enough: a re-run on the same date can move the quoted coupon by a 5 bp step or the spot."""
    c, s = (d.get("coupon") or {}).get("value"), (d.get("market") or {}).get("spot")
    if not isinstance(c, (int, float)) or float(c) != coupon:
        return f"results/metrics/{section}.json prices the note at the coupon {c}, this run at {coupon}"
    if not isinstance(s, (int, float)) or float(s) != spot:
        return f"results/metrics/{section}.json is at the spot {s}, this run at {spot}"
    return None


def fesx_vs_risk_json(risk: dict | None, risk_why: str | None, valuation_date: str, coupon: float, spot: float, pde_contracts: float) -> dict:
    """PDE inception hedge against risk.json's Monte Carlo delta hedge; not computed, with the reason, unless risk.json has the same market and note."""
    risk_why = risk_why or same_market(risk, valuation_date, "risk") or same_note(risk, coupon, spot, "risk")
    if risk_why is not None:
        return {"computed": False, "reason": risk_why}
    delta = (risk.get("hedges_per_10m") or {}).get("delta") or {}
    return {
        "risk_json_contracts": delta.get("contracts"),
        "risk_json_contracts_stderr": delta.get("contracts_stderr"),
        "pde_here": pde_contracts,
        "reading": "FESX contracts bought by the bank at inception: the PDE delta here against the Monte Carlo delta of risk.json (pricer bumps)",
    }


def stamp(t0: float, load0: list[float]) -> dict:
    return {"seconds": time.perf_counter() - t0, "load_average_1_5_15_start": load0, "load_average_1_5_15_end": load_average()}


def day_grid(spec: AutocallSpec) -> np.ndarray:
    return np.arange(Hd.TRADING_DAYS_PER_YEAR * spec.maturity_years + 1) / Hd.TRADING_DAYS_PER_YEAR


def to_y(perf: np.ndarray, spot: float, fwd: np.ndarray) -> np.ndarray:
    """Engine performances at times[1:] to Y = S / F(t), with a column of ones for the start."""
    return np.concatenate([np.ones((perf.shape[0], 1)), perf * spot / fwd[None, 1:]], axis=1)


def flat_vol(sigma: float):
    def lv(k, t):
        return np.full_like(np.asarray(k, dtype=float), sigma)

    return lv


# Model world


def frequency_table(run: Hd.HedgeRun, spec: AutocallSpec, with_variance: bool = True) -> dict:
    out = {f: Hd.frequency_block(run, f, Hd.REBALANCING[f], spec, with_variance=with_variance) for f in run.names}
    for f in run.names:
        before = NOTIONAL * (run.pnl[f] + run.costs[f])
        m, se = Hd.mean_se(before)
        out[f]["pnl_mean_before_costs_eur"], out[f]["pnl_mean_before_costs_stderr"] = m, se
        out[f]["pnl_mean_before_costs_within_2se_of_zero"] = bool(abs(m) <= 2.0 * se)
    names = list(run.names)
    order = []
    for slow, fast in zip(names[::-1][:-1], names[::-1][1:]):  # monthly > weekly > daily
        dv = Hd.variance_difference(NOTIONAL * run.pnl[slow], NOTIONAL * run.pnl[fast])
        order.append({"slower": slow, "faster": fast, "variance_slower_minus_faster_eur2": dv, "std_slower_eur": out[slow]["pnl_std_eur"], "std_faster_eur": out[fast]["pnl_std_eur"]})
    return {"by_frequency": out, "std_ordering": order, "std_decreases_monthly_weekly_daily": bool(all(o["std_slower_eur"] > o["std_faster_eur"] for o in order))}


def interpolation_check(run_w: Hd.HedgeRun, run_d: Hd.HedgeRun, record_steps: list[int]) -> dict:
    """Weekly-stored grids (with the daily last 21 days before each observation) against daily-stored grids on the same paths."""
    a, b = run_w.recorded_contracts, run_d.recorded_contracts
    ok = np.isfinite(a) & np.isfinite(b)
    diff = (a - b)[ok]
    scale = float(np.sqrt(np.mean(b[ok] ** 2)))
    pnl = {}
    for f in run_w.names:
        d = NOTIONAL * (run_w.pnl[f] - run_d.pnl[f])
        pnl[f] = {
            "mean_eur": float(d.mean()),
            "max_abs_eur": float(np.max(np.abs(d))),
            "rms_eur": float(np.sqrt(np.mean(d * d))),
            "std_weekly_store_minus_daily_store_eur": float(np.std(NOTIONAL * run_w.pnl[f], ddof=1) - np.std(NOTIONAL * run_d.pnl[f], ddof=1)),
        }
    return {
        "compared_on": f"{len(record_steps)} trading days that are not store times (2 days after a weekly store time, outside the daily windows), every path alive on them",
        "n_points": int(ok.sum()),
        "delta_fesx_contracts_max_abs_error": float(np.max(np.abs(diff))) if diff.size else None,
        "delta_fesx_contracts_rms_error": float(np.sqrt(np.mean(diff * diff))) if diff.size else None,
        "delta_fesx_contracts_rms_level": scale,
        "delta_rms_error_relative": float(np.sqrt(np.mean(diff * diff)) / scale) if diff.size and scale > 0 else None,
        "initial_value_difference": run_w.initial_value - run_d.initial_value,
        "pnl_weekly_store_minus_daily_store": pnl,
        "reading": "the P&L of the reported hedge (weekly store) minus the same hedge on grids stored every trading day, same paths: the error of the time interpolation",
    }


def model_world(market, spec: AutocallSpec, coupon: float, n_paths: int, seed: int, cost: float) -> tuple[dict, dict]:
    """Local-vol paths, the hedge on weekly-stored grids, the interpolation check on daily-stored grids."""
    times = day_grid(spec)
    fwd, df = np.asarray(market.fwd(times), dtype=float), np.asarray(market.df(times), dtype=float)
    t0, l0 = time.perf_counter(), load_average()
    grids = Hd.note_grids(market, spec, Hd.model_store_times(spec), coupon_rate=coupon)
    grids_daily = Hd.note_grids(market, spec, [float(t) for t in times[:-1]], coupon_rate=coupon)
    t_pde = stamp(t0, l0)
    log(f"(a) PDE grids: {grids.times.size} and {grids_daily.times.size} store times, N0 {grids.initial_value:.6f}")
    t0, l0 = time.perf_counter(), load_average()
    perf = simulate_local_vol(market.local_vol, market.fwd, market.spot, times[1:], n_paths, steps_per_year=Hd.TRADING_DAYS_PER_YEAR, seed=seed, antithetic=False)
    y = to_y(perf, market.spot, fwd)
    del perf
    t_paths = stamp(t0, l0)
    per_obs = Hd.TRADING_DAYS_PER_YEAR // spec.obs_per_year
    record = [k for k in range(1, times.size - 1) if (k % per_obs) % Hd.STORE_EVERY == 2 and k % per_obs < per_obs - Hd.STORE_DAILY_BEFORE_OBS]
    t0, l0 = time.perf_counter(), load_average()
    run = Hd.simulate_hedge(grids, spec, times, y, fwd, df, market.spot, vol=market.local_vol, cost_per_contract=cost, record_steps=record)
    t_hedge = stamp(t0, l0)
    run_d = Hd.simulate_hedge(grids_daily, spec, times, y, fwd, df, market.spot, vol=market.local_vol, cost_per_contract=cost, record_steps=record)
    log(f"(a) hedges done in {t_hedge['seconds']:.1f} s per run ({n_paths:,} paths)")
    table = frequency_table(run, spec)
    daily = table["by_frequency"]["daily"]
    block = {
        "computed": True,
        "paths": {"engine": "simulate_local_vol (log-Euler, Y = S/F an exact martingale step by step)", "n_paths": n_paths, "seed": seed, "antithetic": False, "steps_per_year": Hd.TRADING_DAYS_PER_YEAR},
        "coupon": coupon,
        "initial_value": grids.initial_value,
        "issue_margin_eur": NOTIONAL * (TARGET_PRICE - grids.initial_value),
        "initial_fesx_contracts": float(NOTIONAL * run.initial_delta[0] / FESX_POINT_VALUE),
        **table,
        "daily_mean_within_2se_of_zero": daily["pnl_mean_before_costs_within_2se_of_zero"],
        "share_of_variance_last_year_near_barrier_daily": {
            "value": daily["variance"]["share_last_year_near_barrier"],
            "stderr": daily["variance"]["share_last_year_near_barrier_stderr"],
        },
        "interpolation_check": interpolation_check(run, run_d, record),
        "pde_grid": REFERENCE_PDE.to_dict(),
        "store_times": {"n": int(grids.times.size), "rule": f"every {Hd.STORE_EVERY} trading days from each observation date and every trading day of the last {Hd.STORE_DAILY_BEFORE_OBS} before it"},
    }
    timings = {"pde_grids": t_pde, "paths": t_paths, "hedge_one_run": t_hedge}
    figure_data = {f: NOTIONAL * run.pnl[f] for f in run.names}
    return block, {"timings": timings, "figure": figure_data}


def black_scholes_check(market, spec: AutocallSpec, coupon: float, n_paths: int, seed: int) -> dict:
    """Exact Black-Scholes paths at a flat vol, the flat-vol PDE delta: the note and a 1-year at-the-money put."""
    lv = flat_vol(BS_SIGMA)
    times = day_grid(spec)
    fwd, df = np.asarray(market.fwd(times), dtype=float), np.asarray(market.df(times), dtype=float)
    perf = simulate_black_scholes(BS_SIGMA, market.fwd, market.spot, times[1:], n_paths, seed=seed, antithetic=False)
    y = to_y(perf, market.spot, fwd)
    del perf
    out = {"sigma": BS_SIGMA, "paths": {"engine": "simulate_black_scholes (exact log-normal sampling on the trading-day grid)", "n_paths": n_paths, "seed": seed, "antithetic": False}}
    for label, sp, c in (("note", spec, coupon), ("put_1y_atm", PUT_SPEC, 0.0)):
        n_cols = Hd.TRADING_DAYS_PER_YEAR * sp.maturity_years + 1
        g = Hd.note_grids(market, sp, Hd.model_store_times(sp), coupon_rate=c, local_vol=lv)
        run = Hd.simulate_hedge(g, sp, times[:n_cols], y[:, :n_cols], fwd[:n_cols], df[:n_cols], market.spot, vol=lv)
        tab = frequency_table(run, sp, with_variance=False)
        for f in tab["by_frequency"].values():
            f.pop("by_end_obs", None)
        out[label] = {"initial_value": g.initial_value, **tab}
    out["put_1y_atm"]["definition"] = "redemption min(S_T / S_0, 1) after one year (long zero-coupon, short an at-the-money put): smooth gamma, where the discrete-hedging formula is sharp"
    note_d, put_d = out["note"]["by_frequency"]["daily"], out["put_1y_atm"]["by_frequency"]["daily"]
    out["mean_within_2se_of_zero"] = {lbl: {f: b["pnl_mean_within_2se_of_zero"] for f, b in out[lbl]["by_frequency"].items()} for lbl in ("note", "put_1y_atm")}
    out["std_over_theory_daily"] = {"note": note_d["std_over_theory"], "put_1y_atm": put_d["std_over_theory"]}
    out["theory"] = (
        "discrete-hedging error variance ~ 0.5 h E[sum (Gamma S^2 sigma^2)^2 dt] for a rebalancing interval h (Bertsimas, Kogan and Lo 2000; Toft 1996), "
        "Gamma the PDE gamma along each path; the note's observation-date discontinuities (digital coupon, autocall, the 60% put at maturity) sit outside the "
        "small-h expansion, so the note's ratio is an order-of-magnitude check and the put's a sharp one"
    )
    return out


# SLV world

_MARKET = None


def _slv_init(date: str | None) -> None:
    os.environ["AUTOCALL_MC_WORKERS"] = "1"  # the pool is the parallelism
    global _MARKET
    _MARKET = load_market(date)
    _ = _MARKET.local_vol_model


def _slv_job(job: dict) -> dict:
    """One world: local vol (eta 0) or SLV at mixing fraction eta. Returns the path-wise P&L of the local-vol hedge and the discounted legs."""
    m = _MARKET
    spec = BASE_SPEC.with_(coupon_rate=job["coupon"])
    t0, load0 = time.perf_counter(), load_average()
    times = day_grid(spec)
    fwd, df = np.asarray(m.fwd(times), dtype=float), np.asarray(m.df(times), dtype=float)
    out: dict = {"eta": job["eta"]}
    if job["eta"] == 0.0:
        perf = simulate_local_vol(m.local_vol, m.fwd, m.spot, times[1:], job["n_paths"], steps_per_year=job["steps_per_year"], seed=job["seed"], antithetic=False)
    else:
        hp = HestonParams(**job["heston"])
        lev = calibrate_leverage(
            m, hp, eta=job["eta"], n_particles=job["n_particles"], seed=job["calibration_seed"], obs_times=spec.obs_times(), steps_per_year=job["steps_per_year"]
        )
        out["calibration_seconds"] = time.perf_counter() - t0
        s = lev.summary()
        out["leverage"] = {k: s.get(k) for k in ("eta", "n_particles", "seed", "steps_per_year", "antithetic", "variance_scheme", "vol_cap", "feller_ratio_of_factor")}
        perf = simulate_slv(
            leverage=lev,
            factor=VarianceFactor.from_heston(hp),
            eta=job["eta"],
            fwd=m.fwd,
            spot=m.spot,
            obs_times=times[1:],
            n_paths=job["n_paths"],
            steps_per_year=job["steps_per_year"],
            seed=job["seed"],
            antithetic=False,
        )
    per_obs = Hd.TRADING_DAYS_PER_YEAR // spec.obs_per_year
    perf_obs = perf[:, per_obs - 1 :: per_obs]
    comps = cashflow_components(perf_obs, spec)
    dfo = np.asarray(m.df(spec.obs_times()), dtype=float)
    y = to_y(perf, m.spot, fwd)
    del perf
    grids = Hd.note_grids(m, spec, Hd.model_store_times(spec), coupon_rate=job["coupon"])
    run = Hd.simulate_hedge(grids, spec, times, y, fwd, df, m.spot, vol=m.local_vol)
    out.update(
        {
            "pnl": {f: run.pnl[f] for f in run.names},
            "redemption_pv": comps.redemption @ dfo,
            "annuity_pv": (comps.coupon_units @ dfo) / spec.obs_per_year,
            "initial_value": grids.initial_value,
            "seconds": time.perf_counter() - t0,
            "load_average_start": load0,
            "load_average_end": load_average(),
        }
    )
    return out


def _coupon_influence(a: np.ndarray, k: np.ndarray) -> tuple[float, np.ndarray]:
    """Coupon (TARGET_PRICE - mean A) / mean K and its path-wise influence (delta method)."""
    am, km = float(a.mean()), float(k.mean())
    c = (TARGET_PRICE - am) / km
    return c, -(a - am) / km - c * (k - km) / km


def repricing_verdict(mr: dict) -> dict:
    """Verdict on the SLV runs' vanilla fit: model_risk.json band_bp.quotable, under the rule band_bp.rule names; no rule is applied here."""
    band = mr.get("band_bp") or {}
    quotable, rule = band.get("quotable"), band.get("rule")
    if quotable is True:
        reading = f"model_risk.json band_bp.quotable is true (rule {rule}): the SLV runs' vanilla fit is demonstrated"
    elif quotable is False:
        reading = f"model_risk.json band_bp.quotable is false (rule {rule}): {band.get('reason') or 'no reason recorded'}"
    else:
        reading = "model_risk.json records no band_bp.quotable verdict: the SLV runs' vanilla fit is not demonstrated"
    return {"source": "model_risk.json band_bp", "quotable": quotable, "rule": rule, "reason": band.get("reason"), "reading": reading}


def slv_world(market, coupon: float, n_paths: int, seed: int, workers: int, date: str | None, valuation_date: str) -> dict:
    mr, why = read_metrics("model_risk")
    why = why or same_market(mr, valuation_date, "model_risk")
    if why is not None:
        return {"computed": False, "reason": why}
    st = mr.get("settings", {})
    etas = [float(e) for e in st.get("etas", []) if float(e) > 0.0]
    try:
        heston = dict(mr["heston"]["params"])
        steps = int(st["mc"]["steps_per_year"])
        n_particles, cal_seed = int(st["n_particles"]), int(st["calibration_seed"])
        by_eta = {float(r["eta"]): r for r in mr["coupon_by_mixing"]}
        lv_row = by_eta[0.0]
    except (KeyError, TypeError, ValueError) as exc:
        return {"computed": False, "reason": f"model_risk.json lacks {exc}: no SLV block"}
    if not etas:
        return {"computed": False, "reason": "model_risk.json settings.etas holds no positive mixing fraction"}
    verdict = repricing_verdict(mr)
    indicative = verdict["quotable"] is not True
    jobs = [{"eta": e, "heston": heston, "n_particles": n_particles, "calibration_seed": cal_seed} for e in etas] + [{"eta": 0.0}]
    for j in jobs:
        j.update({"coupon": coupon, "n_paths": n_paths, "seed": seed, "steps_per_year": steps})
    t0, l0 = time.perf_counter(), load_average()
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs))), mp_context=mp.get_context("spawn"), initializer=_slv_init, initargs=(date,)) as pool:
        results = {r["eta"]: r for r in pool.map(_slv_job, jobs)}
    timing = stamp(t0, l0)
    log(f"(b) SLV worlds done in {timing['seconds']:.0f} s")
    lv = results[0.0]
    c_lv_mine, infl_lv = _coupon_influence(lv["redemption_pv"], lv["annuity_pv"])
    rows = []
    for e in etas:
        r, mr_row = results[e], by_eta.get(e)
        pnl = {f: Hd.pnl_summary(NOTIONAL * r["pnl"][f]) for f in r["pnl"]}
        paired = {f: Hd.paired_difference(NOTIONAL * r["pnl"][f], NOTIONAL * lv["pnl"][f]) for f in r["pnl"]}
        c_mine, infl = _coupon_influence(r["redemption_pv"], r["annuity_pv"])
        gap_mine = {"value": 1e4 * (c_mine - c_lv_mine), "paired_stderr": 1e4 * Hd.mean_se(infl - infl_lv)[1]}
        # cost of the hedge with the wrong model at coupon c: (A_LV - A_SLV) + c (K_LV - K_SLV) = gap K_SLV + (c - c_LV)(K_LV - K_SLV)
        k_slv_mine, k_lv_mine = float(r["annuity_pv"].mean()), float(lv["annuity_pv"].mean())
        expected_mine = NOTIONAL * (1e-4 * gap_mine["value"] * k_slv_mine + (coupon - c_lv_mine) * (k_lv_mine - k_slv_mine))
        price_gap = NOTIONAL * (lv["redemption_pv"] + coupon * lv["annuity_pv"] - r["redemption_pv"] - coupon * r["annuity_pv"])
        row = {
            "eta": e,
            "pnl_on_slv_paths": pnl,
            "pnl_slv_minus_lv_paths": paired,
            "own_paths": {
                "coupon_gap_bp": gap_mine,
                "coupon_annuity_slv": k_slv_mine,
                "price_gap_lv_minus_slv_eur": Hd.paired_difference(price_gap, np.zeros_like(price_gap)),
                "expected_cost_eur": expected_mine,
                "hedge_gain_difference_eur": Hd.paired_difference(NOTIONAL * r["pnl"]["daily"] - NOTIONAL * lv["pnl"]["daily"], price_gap),
            },
            "leverage": r.get("leverage"),
            "seconds": r["seconds"],
            "calibration_seconds": r.get("calibration_seconds"),
            "load_average_start": r["load_average_start"],
            "load_average_end": r["load_average_end"],
        }
        if mr_row is not None:
            gap, gap_se = float(mr_row["minus_lv_bp"]["value"]), float(mr_row["minus_lv_bp"]["paired_stderr"])
            k_slv, k_lv, c_lv = float(mr_row["legs"]["coupon_annuity"]), float(lv_row["legs"]["coupon_annuity"]), float(lv_row["coupon"])
            exp_v = NOTIONAL * (1e-4 * gap * k_slv + (coupon - c_lv) * (k_lv - k_slv))
            exp_se = NOTIONAL * 1e-4 * gap_se * k_slv
            meas = paired["daily"]
            se = math.hypot(meas["paired_stderr"], exp_se)
            row["model_risk_comparison"] = {
                "coupon_gap_bp": {"value": gap, "paired_stderr": gap_se},
                "coupon_annuity_slv": k_slv,
                "expected_cost_eur": {"value": exp_v, "stderr": exp_se, "definition": "NOTIONAL x (gap x K_SLV + (c - c_LV)(K_LV - K_SLV)), model_risk.json coupons and legs, c the hedged note's coupon"},
                "measured_minus_expected_eur": {"value": meas["value"] - exp_v, "stderr": se, "z": (meas["value"] - exp_v) / se if se > 0 else None},
            }
        else:
            row["model_risk_comparison"] = {"computed": False, "reason": f"model_risk.json has no row for eta {e}"}
        rows.append(row)
    lv_pnl = {f: Hd.pnl_summary(NOTIONAL * lv["pnl"][f]) for f in lv["pnl"]}
    reasons = [verdict["reading"]] if indicative else []
    lev_scheme = next((r["leverage"]["variance_scheme"] for r in rows if r.get("leverage")), DEFAULT_SCHEME)
    mr_scheme = st.get("variance_scheme")
    return {
        "computed": True,
        "status": "indicative" if indicative else "measured",
        "indicative_reasons": reasons,
        "repricing_verdict": verdict,
        "definition": (
            "the local-vol PDE delta hedge of (a) run on SLV paths: the bank sells at the local-vol value and hedges at the local-vol delta, the paths follow the SLV; "
            "the mean P&L, paired with local-vol paths on the same random numbers (pnl_slv_minus_lv_paths), is the cost of hedging with the wrong model. "
            "Expected: (A_LV - A_SLV) + c (K_LV - K_SLV) = gap x K_SLV + (c - c_LV)(K_LV - K_SLV) per unit of notional (gap = c_SLV - c_LV, K the coupon annuity)"
        ),
        "settings": {
            "etas": etas,
            "steps_per_year": steps,
            "n_paths": n_paths,
            "seed": seed,
            "antithetic": False,
            "leverage_n_particles": n_particles,
            "leverage_calibration_seed": cal_seed,
            "leverage_obs_times": "BASE_SPEC.obs_times() (as model_risk.json)",
            "variance_scheme_here": lev_scheme,
            "variance_scheme_of_model_risk_json": mr_scheme,
            "heston_params": heston,
        },
        "scheme_note": (
            f"the leverage is recalibrated here with the code's default scheme ({lev_scheme}); model_risk.json states '{mr_scheme}'. A scheme or code change between the two "
            "moves the SLV prices: own_paths compares the hedge with the legs of the same paths (consistent by construction), model_risk_comparison with the published gaps"
        ),
        "lv_paths_pnl": lv_pnl,
        "lv_paths_coupon_solved": c_lv_mine,
        "by_eta": rows,
        "timing": timing,
    }


# History

_CLOSES = None
_POINTS = None
_SPEC = None


def _hist_init(closes: pd.Series, points: pd.Series | None, spec: AutocallSpec) -> None:
    global _CLOSES, _POINTS, _SPEC
    os.environ["AUTOCALL_MC_WORKERS"] = "1"
    _CLOSES, _POINTS, _SPEC = closes, points, spec


def _hist_job(chunk: list[tuple[str, dict]]) -> list[dict]:
    return [Hd.hedge_launch(_CLOSES, pd.Timestamp(d), proxy, _SPEC, TARGET_PRICE, dividend_points=_POINTS) for d, proxy in chunk]


def load_history_inputs(valuation_date: str) -> tuple[H.ProxyInputs, pd.Series | None, str | None]:
    """The historical_terms series cut at the valuation date, and the realised dividend points by date (None with the reason if not buildable)."""
    raw = H.load_proxy_inputs()
    inputs = replace(
        raw,
        sx5e=Hd.cut_series(raw.sx5e, valuation_date),
        vstoxx=Hd.cut_series(raw.vstoxx, valuation_date),
        zero_curve=Hd.cut_series(raw.zero_curve, valuation_date),
        sx5t=Hd.cut_series(raw.sx5t, valuation_date),
        dividend_points=Hd.cut_series(raw.dividend_points, valuation_date),
    )
    if inputs.sx5t is None or inputs.dividend_points is None:
        return inputs, None, "sx5t_history.csv or sx5e_dividend_points.csv absent: no realised dividends, the dividend gap stays in the residual"
    try:
        gr = load_sx5e_gross_return_history(inputs.sx5e, inputs.sx5t, inputs.dividend_points, last_date=valuation_date)
    except (ValueError, KeyError) as exc:
        return inputs, None, f"return index not built ({exc}): the dividend gap stays in the residual"
    return inputs, Hd.dividend_points_series(inputs.sx5e, gr), None


def history(market, spec: AutocallSpec, workers: int, valuation_date: str) -> tuple[dict, pd.DataFrame | None]:
    t0, l0 = time.perf_counter(), load_average()
    inputs, points, div_reason = load_history_inputs(valuation_date)
    fallback_q = Hd.implied_dividend_yield(market, float(spec.obs_times()[-1]))
    sel = H.select_launches(inputs.sx5e, spec, HISTORY_LAUNCHES[0], HISTORY_LAUNCHES[1])
    proxy = H.build_proxy_market(inputs, sel.launches, spec, fallback_q)
    launches = Hd.monthly_launches(proxy)
    months_all = pd.PeriodIndex(sel.launches, freq="M").unique()
    months_used = pd.PeriodIndex(launches, freq="M").unique()
    missing = months_all.difference(months_used)
    if len(launches) == 0:
        return {"computed": False, "reason": "no launch with a complete proxy market (vol, curve, dividend yield)"}, None
    jobs = [(d.date().isoformat(), {k: (v.item() if isinstance(v, np.generic) else v) for k, v in proxy.loc[d].items()}) for d in launches]
    n_chunks = max(1, 4 * workers)
    chunks = [jobs[i::n_chunks] for i in range(n_chunks) if jobs[i::n_chunks]]
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=mp.get_context("spawn"), initializer=_hist_init, initargs=(inputs.sx5e, points, spec)) as pool:
        rows = [r for part in pool.map(_hist_job, chunks) for r in part]
    frame = pd.DataFrame(rows).sort_values("launch_date").reset_index(drop=True)
    timing = stamp(t0, l0)
    log(f"(c) history: {len(frame)} launches hedged in {timing['seconds']:.0f} s")
    pnl = frame["pnl_eur"].to_numpy()
    gap = frame["vol_gap_vol_points"].to_numpy()
    carry = frame["carry_eur"].astype(float).fillna(0.0).to_numpy()
    decomposition_error = float(np.max(np.abs(pnl - (frame["gamma_theta_eur"].to_numpy() + carry + frame["residual_eur"].to_numpy()))))
    slope, intercept = np.polyfit(gap, pnl, 1)
    resid = pnl - (slope * gap + intercept)
    slope_se = float(np.sqrt(np.sum(resid**2) / (len(pnl) - 2) / np.sum((gap - gap.mean()) ** 2)))
    worst = frame.nsmallest(WORST_N, "pnl_eur")
    loss = frame["capital_loss"].to_numpy()
    # HAC errors: monthly launches with overlapping 5-year windows; positions = months since the first launch
    months = Hd.month_positions(frame["launch_date"])
    lags = Hd.HAC_LAGS_MONTHS
    ols = Hd.newey_west_ols(pnl, gap, months, lags)  # slope and intercept stay those of np.polyfit above; only the errors come from here

    def hac_se(v: np.ndarray, mask: np.ndarray | None = None) -> float:
        sel = np.ones(len(frame), dtype=bool) if mask is None else mask
        return Hd.newey_west_mean_se(np.asarray(v, dtype=float)[sel], months[sel], lags)[1]

    def mean_block(col: str) -> dict:
        raw = frame[col].astype(float).to_numpy()
        ok = np.isfinite(raw)
        v = raw[ok]
        m, se = Hd.mean_se(v)
        hac = hac_se(raw, ok)
        return {
            "mean_eur": m,
            "stderr": hac,
            "naive_stderr": se,
            "z": m / hac if hac > 0.0 else None,
            "std_eur": float(np.std(v, ddof=1)) if v.size > 1 else None,
            "n": int(v.size),
        }

    def subset_block(mask: np.ndarray) -> dict:
        if mask.sum() <= 1:
            return {}
        return subset_errors(mask)

    def subset_errors(mask: np.ndarray) -> dict:
        """Mean P&L of a subset of launches; stderr = max(HAC on the subset, naive), since the HAC alone collapses when launches cluster in time."""
        s = Hd.subset_mean_se(pnl[mask], months[mask], lags)
        return {"pnl_mean_eur": s["mean"], "naive_stderr": s["naive_stderr"], "stderr": s["stderr"], "hac_stderr": s["hac_stderr"], "span_months": s["span_months"]}

    bins = []
    edges = np.asarray(VOL_GAP_BINS)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (gap >= lo) & (gap < hi)
        if mask.sum() >= 2:
            bins.append({"vol_gap_from": lo, "vol_gap_to": hi, "n": int(mask.sum()), **subset_errors(mask), "vol_gap_mean": float(gap[mask].mean())})
    negative = (pnl < 0.0).astype(float)
    pnl_mean, pnl_hac = float(pnl.mean()), hac_se(pnl)
    hac_block = {
        "estimator": (
            "Newey-West: Var(mean) = (1 / n^2) sum_i sum_j w_ij u_i u_j with u the deviations from the mean and Bartlett weights w_ij = max(0, 1 - |m_i - m_j| / (L + 1)) "
            "on the months m between launches (consecutive months: the textbook estimator; a subset of launches keeps the month distances); OLS slope: "
            "(X'X)^-1 (sum_i sum_j w_ij e_i e_j x_i x_j') (X'X)^-1 with the OLS residuals e; no small-sample correction (autocall.analysis.hedging.newey_west_mean_se, newey_west_ols)"
        ),
        "lags_months": lags,
        "lag_rule": (
            f"L = {lags} monthly lags, the length of the 5-year window: a note lives at most 5 years, so two launches more than {lags} months apart hedge disjoint "
            "windows and their P&Ls share no market day; launches closer than that share days and are correlated"
        ),
        "pnl_mean_eur": pnl_mean,
        "pnl_mean_stderr": pnl_hac,
        "pnl_mean_naive_stderr": Hd.mean_se(pnl)[1],
        "pnl_mean_z": pnl_mean / pnl_hac if pnl_hac > 0.0 else None,
        "pnl_mean_stderr_by_lags": {str(k): Hd.newey_west_mean_se(pnl, months, k)[1] for k in (12, 24, 36, lags)},
        "ols_slope_stderr_by_lags": {str(k): Hd.newey_west_ols(pnl, gap, months, k)["slope_hac_stderr"] for k in (12, 24, 36, lags)},
    }
    hac_block["reading"] = (
        f"mean P&L {pnl_mean:+,.0f} EUR, HAC standard error {pnl_hac:,.0f} ({lags} monthly lags), z {hac_block['pnl_mean_z']:+.2f}; the naive standard error "
        f"{hac_block['pnl_mean_naive_stderr']:,.0f} treats the {len(pnl)} overlapping launches as independent and is {pnl_hac / hac_block['pnl_mean_naive_stderr']:.1f} times "
        f"smaller. Across 12 to {lags} lags the HAC error of the mean ranges from {min(hac_block['pnl_mean_stderr_by_lags'].values()):,.0f} to "
        f"{max(hac_block['pnl_mean_stderr_by_lags'].values()):,.0f}: one history of overlapping windows is about {len(pnl) / lags:.1f} independent 5-year windows, "
        "so these errors are themselves imprecise"
    )
    by_capital_loss = {
        "capital_loss": {"n": int(loss.sum()), **subset_block(loss)},
        "no_capital_loss": {"n": int((~loss).sum()), **subset_block(~loss)},
    }
    hac_block["subset_rule"] = (
        "subset means (vol_gap.binned, by_capital_loss): stderr is the larger of hac_stderr (Newey-West on the subset's own launches and month distances) and "
        "naive_stderr, both kept. Inside a subset the deviations from its own mean sum to zero, so when its launches sit close together in time (Bartlett weights "
        "near 1 for every pair) the HAC estimate collapses towards zero although those launches share most of their market days; with no small-sample correction "
        "it also falls below the naive one for a handful of launches far apart. The larger one is quoted; for a subset clustered in time it is still a lower bound"
    )
    hac_block["subsets_hac_below_naive"] = [
        f"vol_gap.binned[{i}] ({b['vol_gap_from']:g} to {b['vol_gap_to']:g} vol points, n {b['n']}, launches over {b['span_months']} months)"
        for i, b in enumerate(bins)
        if b["hac_stderr"] < b["naive_stderr"]
    ] + [
        f"by_capital_loss.{k} (n {v['n']}, launches over {v['span_months']} months)"
        for k, v in by_capital_loss.items()
        if "hac_stderr" in v and v["hac_stderr"] < v["naive_stderr"]
    ]
    xcheck = coupon_cross_check(frame)
    per_launch_cols = [
        "launch_date",
        "end_date",
        "end_obs",
        "capital_loss",
        "final_perf",
        "sigma",
        "vol_source",
        "q",
        "q_source",
        "coupon",
        "realised_vol",
        "vol_gap_vol_points",
        "pnl_eur",
        "gamma_theta_eur",
        "carry_eur",
        "residual_eur",
        "identity_error_eur",
        "initial_fesx_contracts",
        "contracts_traded",
    ]
    block = {
        "computed": True,
        "label": (
            "FLAT-VOL SIMPLIFICATION: each launch is priced and hedged with a flat-vol PDE at its VSTOXX proxy (historical_terms.vol_proxy), not a local-vol surface: "
            "no historical EURO STOXX 50 option surfaces exist in free data (docs/data_sources.md lists licensed sources only). The hedge therefore carries no skew "
            "(no smile delta) and the gamma-theta measures the realised vol against one implied number per launch"
        ),
        "launch_rule": (
            f"first launch of each calendar month (the sampling of historical_terms.monthly_series) among the trading dates {HISTORY_LAUNCHES[0]} to {HISTORY_LAUNCHES[1]} whose "
            "5-year window is complete in data/processed/sx5e_history.csv and whose proxy market is complete (VSTOXX vol, ECB curve, dividend yield)"
        ),
        "n_launches": int(len(frame)),
        "first_launch": frame["launch_date"].iloc[0],
        "last_launch": frame["launch_date"].iloc[-1],
        "months_without_complete_launch": {
            "n": int(len(missing)),
            "first": str(missing.min()) if len(missing) else None,
            "last": str(missing.max()) if len(missing) else None,
            "reason": missing_months_reason(proxy, missing, inputs.zero_curve, spec),
        },
        "dividend_yield_fallback": dividend_fallback_block(frame, fallback_q, vd=valuation_date),
        "n_candidate_launches_in_window": int(sel.n_candidates),
        "n_excluded_in_flight": int(sel.n_excluded_in_flight),
        "data_last_date": sel.last_data_date,
        "pnl": {
            **mean_block("pnl_eur"),
            "q05_eur": float(np.quantile(pnl, 0.05)),
            "min_eur": float(pnl.min()),
            "max_eur": float(pnl.max()),
            "share_negative": float(np.mean(pnl < 0.0)),
            "share_negative_stderr": hac_se(negative),
            "share_negative_naive_stderr": Hd.mean_se(negative)[1],
        },
        "decomposition": {
            "definition": (
                "total = gamma_theta + carry + residual per launch. gamma_theta = sum over trading days of 0.5 Gamma_bank S^2 (r^2 - sigma^2 dt) with r the daily "
                "return, sigma the launch's flat vol, dt in model years and Gamma_bank = -Gamma_note (PDE, daily position); carry = the hedge position times realised "
                "minus model dividends (realised points from the chained return index, model points S (DF_k/DF_k+1 - F_k+1/F_k) at the proxy yield q); residual = "
                "the rest (higher orders, the observation-date jumps of the payoff, the PDE and time grids). The total is computed twice: as the sum of the "
                "per-day P&L and as premium - discounted cash flows + hedge gains + carry (identity_max_abs_error_eur)"
            ),
            "gamma_theta": mean_block("gamma_theta_eur"),
            "carry": mean_block("carry_eur") if np.isfinite(frame["carry_eur"].astype(float)).any() else None,
            "residual": mean_block("residual_eur"),
            "decomposition_max_abs_error_eur": decomposition_error,
            "identity_max_abs_error_eur": float(np.max(np.abs(frame["identity_error_eur"].to_numpy()))),
            "n_launches_with_realised_dividends": int(frame["dividends_realised"].sum()),
            "dividends_reason": div_reason,
            "dividend_basis": "realised dividends from the chained return index: SX5T net of withholding tax up to 2015-12-17, SX5E + gross STOXX distribution points after (load_sx5e_gross_return_history); the model yield q uses the same files (historical_terms.dividend_yield_proxy)",
        },
        "vol_gap": {
            "definition": "realised vol over the hedged life, sqrt(sum of squared daily log returns / life in model years), minus the launch's implied proxy vol, in vol points",
            "mean_vol_points": float(gap.mean()),
            "mean_vol_points_stderr": hac_se(gap),
            "mean_vol_points_naive_stderr": Hd.mean_se(gap)[1],
            "pearson_pnl": float(np.corrcoef(pnl, gap)[0, 1]),
            "spearman_pnl": float(pd.Series(pnl).rank().corr(pd.Series(gap).rank())),
            "pearson_gamma_theta": float(np.corrcoef(frame["gamma_theta_eur"].to_numpy(), gap)[0, 1]),
            "ols_slope_eur_per_vol_point": float(slope),
            "ols_slope_naive_stderr": slope_se,
            "ols_slope_stderr": ols["slope_hac_stderr"],
            "ols_slope_z": float(slope) / ols["slope_hac_stderr"] if ols["slope_hac_stderr"] > 0.0 else None,
            "ols_intercept_eur": float(intercept),
            "ols_intercept_stderr": ols["intercept_hac_stderr"],
            "binned": bins,
            "reading": vol_gap_reading(slope, float(gap.mean()), float(np.mean(frame["gamma_theta_eur"])), float(pnl.mean())),
        },
        "by_capital_loss": by_capital_loss,
        "worst_launches": [{c: r[c] for c in per_launch_cols} for _, r in worst.iterrows()],
        "coupon_cross_check": xcheck,
        "standard_errors": (
            f"stderr (and ols_slope_stderr, ols_intercept_stderr, share_negative_stderr, mean_vol_points_stderr): Newey-West HAC with {lags} monthly lags (history.hac), "
            "the standard error of every mean and share over all the launches and of the OLS slope; z = mean / stderr. naive_stderr (ols_slope_naive_stderr, "
            "share_negative_naive_stderr, mean_vol_points_naive_stderr): the independent-samples formula, kept for comparison only: the 5-year windows of monthly "
            "launches overlap (about 60 launches share any given day), so it understates the uncertainty. Subset means (vol_gap.binned, by_capital_loss): stderr is "
            "the larger of hac_stderr and naive_stderr (history.hac.subset_rule). Quantiles, extremes and correlations carry no standard error"
        ),
        "hac": hac_block,
        "per_launch": [{c: r[c] for c in per_launch_cols} for _, r in frame.iterrows()],
        "timing": timing,
    }
    return block, frame


def vol_gap_reading(slope: float, mean_gap: float, mean_gamma_theta: float, mean_pnl: float) -> str:
    side = "gains" if slope > 0 else "loses"
    return (
        f"the hedged book {side} {abs(slope):,.0f} EUR per vol point of realised minus implied vol (OLS over the launches): on balance the bank's "
        f"hedged book is {'long' if slope > 0 else 'short'} gamma (short the note, the bank holds the investor's down-and-in put and owes the coupon digitals); "
        f"the mean gap is {mean_gap:+.1f} vol points ({'implied above realised' if mean_gap < 0 else 'realised above implied'} on average) and the "
        f"gamma-theta term averages {mean_gamma_theta:+,.0f} EUR against a mean P&L of {mean_pnl:+,.0f} EUR"
    )


def dividend_fallback_block(frame: pd.DataFrame, fallback_q: float, vd: str) -> dict:
    """Launches on historical_terms' constant dividend-yield fallback (the valuation-date snapshot yield, a value from after the launch)."""
    const = (frame["q_source"] == "constant").to_numpy()
    dates = frame.loc[const, "launch_date"].tolist()
    return {
        "n_launches": int(const.sum()),
        "launch_dates": dates,
        "fallback_q": float(fallback_q),
        "reading": (
            f"{len(dates)} launch(es) take q = {fallback_q:.4f}, the 5-year dividend yield implied by the {vd} snapshot (historical_terms' flagged "
            "constant fallback, a value from after the launch): it sets their coupon and forward; the carry term books the realised dividends against it"
            if dates
            else "every launch has a dividend yield measured on or before its launch date"
        ),
    }


def history_assumptions(hist: dict) -> list[str]:
    fb = hist.get("dividend_yield_fallback") if hist.get("computed") else None
    if not fb or not fb["n_launches"]:
        return []
    return [f"History dividend yield: {fb['reading']} (history.dividend_yield_fallback, per_launch q_source 'constant')."]


def missing_months_reason(proxy: pd.DataFrame, missing: pd.PeriodIndex, zero_curve: pd.DataFrame | None, spec: AutocallSpec) -> str | None:
    """Why the months in `missing` have no launch, counted on their candidate dates' proxy rows."""
    if len(missing) == 0:
        return None
    rows = proxy[pd.PeriodIndex(proxy.index, freq="M").isin(missing)]
    rates = rows[H.rate_columns(spec)].to_numpy(dtype=float)
    counts = {
        "a VSTOXX vol": int((~np.isfinite(rows["sigma"].to_numpy(dtype=float))).sum()),
        "an ECB curve": int((~np.isfinite(rates).all(axis=1)).sum()),
        "a dividend yield": int((~np.isfinite(rows["q"].to_numpy(dtype=float))).sum()),
    }
    lacking = ", ".join(f"{n} lack {what}" for what, n in counts.items() if n) or "none lacks an input"
    curve_start = zero_curve.index.min().date().isoformat() if zero_curve is not None and len(zero_curve) else None
    return (
        f"no candidate date of these months has a complete proxy market (a vol, a curve and a dividend yield on the launch date): of their {len(rows)} candidate "
        f"dates, {lacking}" + (f"; the ECB AAA curve (ecb_yield_curve.csv, cut at the valuation date) starts on {curve_start}" if curve_start else "")
    )


def coupon_cross_check(frame: pd.DataFrame) -> dict:
    """The PDE coupon of each launch against the Monte Carlo coupon of backtest_historical_terms.json (same proxy definitions)."""
    bt, why = read_metrics("backtest_historical_terms")
    if why is not None:
        return {"computed": False, "reason": why}
    ref = {r["launch_date"]: r for r in bt.get("monthly_series") or []}
    rows = [(r, ref[r["launch_date"]]) for _, r in frame.iterrows() if r["launch_date"] in ref]
    if not rows:
        return {"computed": False, "reason": "no launch date in common with backtest_historical_terms.json monthly_series"}
    d = np.array([1e4 * (a["coupon"] - b["coupon"]) for a, b in rows])
    se = np.array([1e4 * b["coupon_stderr"] for _, b in rows])
    z = d / se
    sig = np.array([abs(a["sigma"] - b["sigma"]) for a, b in rows])
    return {
        "computed": True,
        "n_common": len(rows),
        "pde_minus_mc_bp_mean": float(d.mean()),
        "pde_minus_mc_bp_max_abs": float(np.max(np.abs(d))),
        "max_abs_z": float(np.max(np.abs(z))),
        "share_abs_z_above_2": float(np.mean(np.abs(z) > 2.0)),
        "max_abs_sigma_difference": float(sig.max()),
        "reading": "the flat-vol PDE coupon here against the flat-vol Monte Carlo coupon of the historical-terms backtest on the same proxy inputs: z = difference / Monte Carlo standard error",
    }


# Figures


def _signed(v: float, fmt: str) -> str:
    """A number for a figure label, with a real minus sign."""
    return format(v, fmt).replace("-", "−")


def fig_distribution(model: dict, model_pnl: dict, bs: dict, slv: dict, path) -> None:
    has_slv = slv.get("computed") is True
    fig = plt.figure(figsize=(7.0, 5.0), layout="constrained")
    fig.get_layout_engine().set(wspace=0.06)  # room between the tick labels of (b) and the axis label of (c)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])
    ax = fig.add_subplot(grid[0, :])
    # the 0.5% tails hold a handful of paths and would squeeze the peak
    lo, hi = np.quantile(np.concatenate(list(model_pnl.values())), [0.005, 0.995]) / 1e3
    bins = np.linspace(lo, hi, 61)
    centers = 0.5 * (bins[1:] + bins[:-1])
    for f, v in sorted(model_pnl.items(), key=lambda kv: Hd.REBALANCING.get(kv[0], 0)):
        counts, _ = np.histogram(v / 1e3, bins=bins)
        n = v.size
        dens = counts / n
        sd = model["by_frequency"][f]["pnl_std_eur"] / 1e3
        ax.step(centers, 100 * dens, where="mid", color=FREQ_COLORS[f], label=f"{f}, sd {sd:,.0f}k")
        if f == "daily":
            ax.errorbar(centers, 100 * dens, yerr=100 * np.sqrt(dens * (1 - dens) / n), fmt="none", ecolor=FREQ_COLORS[f], elinewidth=0.5, capsize=0)
    ax.axvline(0.0, color=GREY, lw=0.5)
    ax.set_xlabel("Hedged P&L at maturity or call (kEUR per EUR 10m)")
    ax.set_ylabel("Paths per bin (%)")
    ax.set_title("(a)", loc="left")
    ax.legend(loc="upper right")

    ax = fig.add_subplot(grid[1, 0])
    labels = sorted(model["by_frequency"], key=lambda f: Hd.REBALANCING.get(f, 0))  # the JSON file keeps its keys sorted by name
    xs = np.arange(len(labels))
    for off, (tab, col) in enumerate(((model["by_frequency"], INDIGO), (bs["note"]["by_frequency"], ROSE))):
        s = np.array([tab[f]["pnl_std_eur"] for f in labels]) / 1e3
        e = 2 * np.array([tab[f]["pnl_std_stderr"] for f in labels]) / 1e3
        th = np.array([tab[f]["theory_std_eur"] for f in labels]) / 1e3
        ax.errorbar(xs + 0.12 * (2 * off - 1), s, yerr=e, fmt="o", color=col, elinewidth=0.6)
        ax.plot(xs + 0.12 * (2 * off - 1), th, "x", color=col, ms=4)
    keys = [
        plt.Line2D([], [], color=INDIGO, lw=1.5, label="local vol"),
        plt.Line2D([], [], color=ROSE, lw=1.5, label="Black-Scholes 20%"),
        plt.Line2D([], [], color=INK, ls="none", marker="o", label="measured $\\pm$ 2 SE"),
        plt.Line2D([], [], color=INK, ls="none", marker="x", label="theory"),
    ]
    ax.legend(handles=keys, loc="upper left")
    ax.set_xticks(xs, labels)
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.minorticks_off()
    ax.set_xlabel("Rebalancing")
    ax.set_ylabel("P&L sd (kEUR per EUR 10m)")
    ax.set_title("(b)", loc="left")

    if has_slv:
        ax = fig.add_subplot(grid[1, 1])
        rows = slv["by_eta"]
        etas = np.array([r["eta"] for r in rows])
        meas = np.array([r["pnl_slv_minus_lv_paths"]["daily"]["value"] for r in rows]) / 1e3
        meas_e = 2 * np.array([r["pnl_slv_minus_lv_paths"]["daily"]["paired_stderr"] for r in rows]) / 1e3
        ax.errorbar(etas - 0.01, meas, yerr=meas_e, fmt="o", color=INDIGO, elinewidth=0.6, label="measured, daily hedge")
        exp = [(r["eta"], r["model_risk_comparison"]["expected_cost_eur"]) for r in rows if "expected_cost_eur" in r.get("model_risk_comparison", {})]
        if exp:
            ax.errorbar(
                np.array([e for e, _ in exp]) + 0.01,
                np.array([x["value"] for _, x in exp]) / 1e3,
                yerr=2 * np.array([x["stderr"] for _, x in exp]) / 1e3,
                fmt="s",
                color=ROSE,
                elinewidth=0.6,
                label="from the coupon gap",
            )
        ax.axhline(0.0, color=GREY, lw=0.5)
        ax.set_xlabel("SLV mixing fraction $\\eta$")
        ax.set_ylabel("Mean P&L (kEUR per EUR 10m)")
        ax.set_title("(c)", loc="left")
        # the cost grows with eta, so the upper right stays empty; the key starts below the zero line
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9))
    fig.savefig(path)
    plt.close(fig)


def fig_history(frame: pd.DataFrame, block: dict, path) -> None:
    fig, ax = plt.subplots(figsize=ONE_COL)
    loss = frame["capital_loss"].to_numpy()
    gap, pnl = frame["vol_gap_vol_points"].to_numpy(), frame["pnl_eur"].to_numpy() / 1e3
    ax.scatter(gap[~loss], pnl[~loss], s=5, color=INDIGO, alpha=0.5, linewidths=0, label="no capital loss")
    ax.scatter(gap[loss], pnl[loss], s=7, color=ROSE, alpha=0.9, linewidths=0, label="capital loss")
    b = block["vol_gap"]["binned"]
    if b:
        ax.errorbar(
            [r["vol_gap_mean"] for r in b],
            [r["pnl_mean_eur"] / 1e3 for r in b],
            yerr=[2 * r["stderr"] / 1e3 for r in b],
            fmt="D",
            ms=3,
            color=INK,
            elinewidth=0.6,
            label="binned mean $\\pm$ 2 SE",
        )
    xs = np.linspace(gap.min(), gap.max(), 50)
    vg = block["vol_gap"]
    ax.plot(xs, (vg["ols_slope_eur_per_vol_point"] * xs + vg["ols_intercept_eur"]) / 1e3, color=GREEN, label="OLS")
    ax.axhline(0.0, color=GREY, lw=0.5)
    ax.axvline(0.0, color=GREY, lw=0.5)
    ax.set_xlabel("Realised minus implied vol (vol points)")
    ax.set_ylabel("Hedged P&L (kEUR per EUR 10m)")
    handles, names = ax.get_legend_handles_labels()
    ax.legend([h for h, n in zip(handles, names) if n != "OLS"], [n for n in names if n != "OLS"], loc="upper left")
    label_lines(ax, labels={"OLS": f"OLS, r = {_signed(vg['pearson_pnl'], '+.2f')}"}, fontsize=7.5)
    fig.savefig(path)
    plt.close(fig)


# Main


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--date", default=None, help="valuation date of the market snapshot (default: the latest processed one)")
    p.add_argument("--n-paths", type=int, default=N_PATHS)
    p.add_argument("--seed", type=int, default=SEED_PATHS)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--cost-per-contract", type=float, default=0.0, help="EUR per FESX contract traded (default 0)")
    p.add_argument("--skip-slv", action="store_true")
    p.add_argument("--skip-history", action="store_true")
    args = p.parse_args(argv)
    load0 = load_average()
    market = load_market(args.date)
    vd = market.valuation_date.isoformat()
    log(f"market {vd}, spot {market.spot}")
    pricing, why = read_metrics("pricing")
    why = why or same_market(pricing, vd, "pricing")
    if why is None and pricing.get("coupon_quoted") is not None:
        coupon, coupon_source = float(pricing["coupon_quoted"]), "results/metrics/pricing.json coupon_quoted"
    else:
        from autocall.pde import price_pde

        coupon = price_pde(market, BASE_SPEC).coupon_for_target(TARGET_PRICE)
        coupon_source = f"local-vol PDE coupon for the target price {TARGET_PRICE} ({why or 'pricing.json has no coupon_quoted'})"
    spec = BASE_SPEC.with_(coupon_rate=coupon)
    log(f"coupon {coupon:.5f} ({coupon_source})")
    timings: dict = {}

    t0, l0 = time.perf_counter(), load_average()
    model, extra = model_world(market, spec, coupon, args.n_paths, args.seed, args.cost_per_contract)
    timings["model_world"] = {**stamp(t0, l0), **extra["timings"]}
    d = model["by_frequency"]["daily"]
    log(f"(a) daily mean {d['pnl_mean_eur']:+,.0f} +/- {d['pnl_mean_stderr']:,.0f}, std {d['pnl_std_eur']:,.0f}; weekly std {model['by_frequency']['weekly']['pnl_std_eur']:,.0f}; monthly std {model['by_frequency']['monthly']['pnl_std_eur']:,.0f}")

    t0, l0 = time.perf_counter(), load_average()
    bs = black_scholes_check(market, spec, coupon, args.n_paths, SEED_BLACK_SCHOLES)
    timings["black_scholes_check"] = stamp(t0, l0)
    log(f"(a) Black-Scholes check: note daily z {bs['note']['by_frequency']['daily']['pnl_mean_z']:+.2f}, std/theory {bs['std_over_theory_daily']}")

    risk, risk_why = read_metrics("risk")
    model["initial_fesx_contracts_vs_risk_json"] = fesx_vs_risk_json(risk, risk_why, vd, coupon, float(market.spot), model["initial_fesx_contracts"])

    if args.skip_slv:
        slv = {"computed": False, "reason": "skipped (--skip-slv)"}
    else:
        slv = slv_world(market, coupon, args.n_paths, args.seed, args.workers, args.date, vd)
    timings["slv_world"] = slv.get("timing")

    frame = None
    if args.skip_history:
        hist = {"computed": False, "reason": "skipped (--skip-history)"}
    else:
        hist, frame = history(market, spec, args.workers, vd)
    timings["history"] = hist.get("timing")

    figures = []
    path = figure_path("hedging_pnl_distribution.png")
    fig_distribution(model, extra["figure"], bs, slv, path)
    figures.append("results/figures/hedging_pnl_distribution.png")
    if frame is not None:
        fig_history(frame, hist, figure_path("hedging_history_pnl_vs_vol_gap.png"))
        figures.append("results/figures/hedging_history_pnl_vs_vol_gap.png")

    total = time.perf_counter() - T_START
    timings["total"] = {"seconds": total, "load_average_1_5_15_start": load0, "load_average_1_5_15_end": load_average(), "budget_seconds": RUNTIME_BUDGET_SECONDS, "within_budget": total <= RUNTIME_BUDGET_SECONDS}
    data = {
        "valuation_date": vd,
        "generated_by": "scripts/run_hedging.py",
        "units": "EUR per EUR 10m of notes sold (risk.NOTIONAL); P&L positive = the bank gains; present values at the note's strike date (the valuation date in (a) and (b), the launch date in (c))",
        "settings": {
            "spec": {k: getattr(spec, k) for k in ("maturity_years", "obs_per_year", "autocall_trigger", "trigger_step_down", "first_call_obs", "coupon_barrier", "memory", "protection_barrier")},
            "coupon": coupon,
            "coupon_source": coupon_source,
            "target_price": TARGET_PRICE,
            "notional_eur": NOTIONAL,
            "fesx_point_value_eur": FESX_POINT_VALUE,
            "cost_per_contract_eur": args.cost_per_contract,
            "cost_label": "transaction cost per FESX contract traded at each rebalancing, set up and unwind included; 0 by default (no cost assumed)",
            "rebalancing_trading_days": Hd.REBALANCING,
            "rebalancing_rule": "every n trading days counted from the last observation date; every observation date is a rebalancing date",
            "n_paths": args.n_paths,
            "seed_paths": args.seed,
            "seed_black_scholes": SEED_BLACK_SCHOLES,
            "black_scholes_sigma": BS_SIGMA,
            "trading_days_per_year": Hd.TRADING_DAYS_PER_YEAR,
            "pde_grid": REFERENCE_PDE.to_dict(),
            "store_every_trading_days": Hd.STORE_EVERY,
            "store_daily_before_observation_trading_days": Hd.STORE_DAILY_BEFORE_OBS,
            "barrier_band": Hd.BARRIER_BAND,
            "history_launch_window": HISTORY_LAUNCHES,
            "workers": args.workers,
        },
        "model_world": model,
        "black_scholes_check": bs,
        "slv_world": slv,
        "history": hist,
        "figures": figures,
        "assumptions": [
            "The bank sells the note at its model value N0 (the PDE value at the hedged coupon) and holds the PDE delta of the note for the path's memory state; the "
            "issue margin (target price minus N0, model_world.issue_margin_eur) is left out of the P&L so that a perfect model hedge has zero mean.",
            f"Hedge instrument: FESX at EUR {FESX_POINT_VALUE:g} per index point, modelled as an index position financed at the model rate that receives the model's "
            "dividends (equivalently futures with daily margin under deterministic rates); front-month basis, roll and margin financing are not modelled.",
            "Cash accrues at the snapshot's parity-implied discount curve (MarketSnapshot.df) in the model worlds and at the launch-date ECB AAA curve in history; every "
            "amount is a present value at the note's strike date.",
            "Rebalancing every 1, 5 or 21 trading days counted from the last observation date, plus every observation date; between rebalancings the position is held.",
            f"Transaction costs: EUR {args.cost_per_contract:g} per FESX contract (default 0, labelled); contracts_traded_mean prices any other cost linearly.",
            f"Value grids: one price_pde solve with store_times every {Hd.STORE_EVERY} trading days and on each of the last {Hd.STORE_DAILY_BEFORE_OBS} trading days before an "
            "observation; the note value and its x-derivatives are read by the cubic Lagrange stencil of interp_cubic in x and linearly in t inside an observation "
            "interval (model_world.interpolation_check measures the error against grids stored every trading day).",
            "Local-vol paths follow the engine's log-Euler scheme on the trading-day grid: the PDE and the paths disagree by the scheme's weak error, which shows in the "
            "mean P&L; the Black-Scholes check uses exact paths, where only the PDE grid error remains.",
            "Discrete-hedging theory: std ~ sqrt(0.5 h E[sum (Gamma S^2 sigma^2)^2 dt]); the payoff's observation-date jumps are outside its small-h expansion, so it is an "
            "order-of-magnitude reference for the note and a sharp one for the 1-year put.",
            "SLV world: the leverage is recalibrated in this run with model_risk.json's settings (particles, seed, steps) and the code's default variance scheme; the block is "
            "'indicative' unless model_risk.json band_bp.quotable is true, the single verdict on the SLV runs' vanilla fit (decided by the rule band_bp.rule names, "
            "repricing_check_v2; slv_world.repricing_verdict).",
            "History: flat-vol PDE at the launch-date VSTOXX proxy, dividend yield and ECB curve of autocall.analysis.historical_terms (reused read-only), coupon solved for the "
            "target price; no historical option surfaces in free data (docs/data_sources.md), so no skew in the hedge. Model time runs piecewise linearly in calendar days "
            "between the launch and the realised observation dates.",
            "History carry: realised minus model dividends on the hedge position; realised points from the chained return index (net of withholding tax up to 2015-12-17, "
            "gross after), the same basis as the dividend-yield proxy.",
            f"History standard errors: Newey-West HAC with {Hd.HAC_LAGS_MONTHS} monthly lags (the 5-year window; history.hac) on every mean and share over all "
            "the launches and on the OLS slope (stderr); the naive independent-samples errors sit next to them (naive_stderr) and understate the uncertainty of "
            "overlapping windows; a subset mean (vol_gap.binned, by_capital_loss) quotes the larger of its HAC and naive errors (history.hac.subset_rule); every "
            "input series is cut at the valuation date.",
            *history_assumptions(hist),
            "Wall-clock timings were measured on a shared machine (Apple M4, other jobs running): the load averages sit next to them.",
        ],
        "timings": timings,
    }
    out = save_metrics("hedging", _py(data))
    log(f"wrote {out} in {total:.0f} s (load {load_average()})")


if __name__ == "__main__":
    main()
