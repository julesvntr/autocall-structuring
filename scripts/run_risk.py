"""Risk of the bank's book after selling the reference note: exposures, hedges, profiles, buckets, scenarios.

Usage: uv run python scripts/run_risk.py

Writes results/metrics/risk.json and results/figures/risk_{vega_profile,delta_profile,vega_buckets,scenario_pnl,crisis_attribution}.png.
Every price comes from autocall.analysis.pricer on the calibrated market (local vol, REFERENCE_MC); bumped markets are built once and
cached in `MARKETS`. The run takes several minutes: the surface refits of the 2008-like scenario are the slowest part.
"""

from __future__ import annotations

import json
import time
from datetime import date

import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from autocall.analysis import risk
from autocall.analysis.config import BASE_SPEC, BASKET, REFERENCE_MC, TARGET_PRICE
from autocall.analysis.pricer import PricingSettings, greeks, price, price_paths
from autocall.analysis.risk import (
    COVID_2020,
    CRISIS_2008,
    CRISIS_2008_VSTOXX,
    NOTIONAL,
    ONE_MONTH_EXPIRY_RULE,
    SIGNIFICANCE_Z,
    SCENARIO_SPOT,
    SCENARIO_VOL,
    SPOT_LEVELS,
    THETA_DT,
    VEGA_BUCKETS,
    bank_exposure,
    bucket_dividend_market,
    bucket_vol_market,
    central_difference,
    dividend_futures_hedge,
    dividend_points_by_year,
    dividend_scaled_by_year_market,
    dividend_scaled_market,
    dividend_shock_by_year,
    dividend_strip_pnl,
    estimate,
    fesx_contracts,
    note_paths,
    note_values,
    peak_to_trough,
    pnl_attribution,
    realised_basket_inputs,
    realised_dividend_points,
    rolled_perf,
    scenario_forwards,
    scenario_pnl,
    significance,
    straddle_hedge,
    tenor_shift_function,
    term_vol_market,
    vstoxx_2008_shift,
    worst_of_exposures,
    zero_crossings,
)
from autocall.analysis.sensitivity import flat_rate_and_dividend, realised_stats
from autocall.backtest.history import load_basket_history, load_sx5e_history, read_dividend_points
from autocall.data.store import read_series
from autocall.market import load_market
from autocall.market.ssvi import arbitrage_check
from autocall.mc import DEFAULT_BATCH_SIZE
from autocall.plotting import CMAP_DIV, CYAN, GREEN, GREY, INDIGO, INK, ONE_COL, ROSE, SAND, TWO_COL, ink_on, label_lines, plt, save
from autocall.product import AutocallSpec, path_values
from autocall.results import DATA_PROCESSED, METRICS, save_metrics

MC = REFERENCE_MC
BUMP_VOL, BUMP_RATE, BUMP_DIV = 0.01, 0.0010, 0.0010
SPOT_H = 0.01

MARKETS: dict = {}  # cache of bumped snapshots, keyed by a description tuple
TIMINGS: dict[str, float] = {}
T_START = time.perf_counter()


def timed(name: str, fn, *args, **kw):
    t0 = time.perf_counter()
    out = fn(*args, **kw)
    TIMINGS[name] = TIMINGS.get(name, 0.0) + time.perf_counter() - t0
    return out


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T_START:6.0f} s] {msg}", flush=True)


def vol_market(market, shift: float):
    """Parallel vol bump, refitted once and cached."""
    key = ("vol", shift)
    if key not in MARKETS:
        MARKETS[key] = timed(f"refit vol {100 * shift:+.0f} vp", market.bumped, vol_shift=shift)
    return MARKETS[key]


def simulate_values(market, spec: AutocallSpec, y0: float = 1.0) -> np.ndarray:
    """Path values of `spec` on `market` at spot level y0 (one local-vol simulation, REFERENCE_MC)."""
    return timed("simulate", lambda: note_values(note_paths(market, spec, y0, MC), market, spec))


def arb(market) -> dict:
    a = arbitrage_check(market.surface)
    return {k: a[k] for k in ("passed", "min_durrleman_g", "n_butterfly_violations", "min_dw_dT", "n_calendar_violations")}


def refit_summary(market) -> dict:
    r = market.refit
    return {"rmse_vol_points": 100.0 * r.rmse_vol, "nfev": r.nfev, "message": r.message, **arb(market)}


def z_score(a: float, a_se: float, b: float, b_se: float) -> float:
    """(a - b) in units of the standard error of the difference, the two estimates taken as independent."""
    return float((a - b) / np.sqrt(a_se**2 + b_se**2))


# Inputs
def load_json(name: str) -> dict | None:
    path = METRICS / name
    return json.loads(path.read_text()) if path.exists() else None


def resolve_coupon(market) -> tuple[float, float | None, str]:
    """Quoted coupon from results/metrics/pricing.json when it holds one, else solved here with REFERENCE_MC.

    Stops with SystemExit when the coupon in pricing.json was quoted on another valuation date than the snapshot's.
    """
    d = load_json("pricing.json")
    if d is not None:
        for key in ("coupon_quoted", "coupon_solved", "coupon"):
            v = d.get(key)
            if isinstance(v, dict):
                v = v.get("value", v.get("coupon"))
            if isinstance(v, (int, float)) and np.isfinite(v) and v > 0:
                ours = market.valuation_date.isoformat()
                if d.get("valuation_date") != ours:
                    raise SystemExit(
                        f"error: results/metrics/pricing.json quotes {key} on the market of {d.get('valuation_date')}, the market snapshot is of {ours}: "
                        "re-run scripts/run_pricing.py on this snapshot first"
                    )
                return float(v), None, f"results/metrics/pricing.json: {key}"
    out = price(market, BASE_SPEC, mc=MC)
    return out["coupon"], out["coupon_stderr"], "solved here with pricer.price and REFERENCE_MC (pricing.json absent or without a positive coupon)"


def spec_dict(spec: AutocallSpec) -> dict:
    return {
        "maturity_years": spec.maturity_years,
        "obs_per_year": spec.obs_per_year,
        "autocall_trigger": None if not np.isfinite(spec.autocall_trigger) else spec.autocall_trigger,
        "first_call_obs": spec.first_call_obs,
        "coupon_rate": spec.coupon_rate,
        "coupon_barrier": spec.coupon_barrier,
        "memory": spec.memory,
        "protection_barrier": spec.protection_barrier,
    }


def buys_or_sells(quantity: float, what: str) -> str:
    """Sentence for a signed hedge size (> 0 = the bank buys)."""
    return f"the bank {'buys' if quantity > 0 else 'sells'} {abs(quantity):,.1f} {what}"


def bank_block(note_value: float, note_se: float, unit: str) -> dict:
    """Note sensitivity, bank exposure (EUR per EUR 10m) and their standard errors; z = bank value / SE and significant = |z| >= SIGNIFICANCE_Z."""
    bank = float(bank_exposure(note_value))
    return {
        "unit": unit,
        "note_per_unit_notional": note_value,
        "note_stderr": note_se,
        "bank_eur_per_10m": bank,
        "bank_stderr_eur_per_10m": NOTIONAL * note_se,
        **significance(bank, NOTIONAL * note_se),
    }


def side(bank_value: float, bank_se: float, positive: str = "long", negative: str = "short") -> str:
    """'long' / 'short' from the sign of a bank exposure, qualified when it is within SIGNIFICANCE_Z standard errors of zero."""
    word = positive if bank_value > 0 else negative
    sig = significance(bank_value, bank_se)
    if sig["significant"] is False:
        return f"{word} (not significant: z = {sig['z']:+.1f}, within {SIGNIFICANCE_Z:g} standard errors of zero)"
    return word


# Exposures at inception and hedge sizes
def theta_reading(theta: float, theta_se: float, unwind: float, unwind_se: float, net: float, net_se: float, g: dict) -> str:
    """Reading of theta_1w from the measured split; signs are stated only beyond SIGNIFICANCE_Z standard errors."""
    b_theta, b_unwind, b_net = (float(bank_exposure(x)) for x in (theta, unwind, net))
    s_theta, s_unwind, s_net = (NOTIONAL * x for x in (theta_se, unwind_se, net_se))
    long_gamma = significance(float(bank_exposure(g["gamma_per_1pct_spot_squared"])), NOTIONAL * g["gamma_stderr"])["significant"] and bank_exposure(g["gamma_per_1pct_spot_squared"]) > 0
    long_vega = significance(float(bank_exposure(g["vega_per_vol_point"])), NOTIONAL * g["vega_stderr"])["significant"] and bank_exposure(g["vega_per_vol_point"]) > 0
    net_sig = significance(b_net, s_net)["significant"]
    return (
        f"bank P&L over five trading days from the revaluation of the note it is short: {b_theta:+,.0f} EUR (SE {s_theta:,.0f}), of which {b_unwind:+,.0f} EUR (SE {s_unwind:,.0f}) "
        "is the discount unwind (the same cash flows discounted over five trading days less), which a desk P&L offsets with the interest earned on the issue proceeds "
        f"(not in this theta: no cash leg), and {b_net:+,.0f} EUR (SE {s_net:,.0f}) the rest, the time decay of the knock-in put, the autocall and the coupon digitals plus the "
        "drift of the forwards"
        + (
            ": net of the unwind the bank pays time decay, the usual sign for a book that is long gamma and long vega"
            if net_sig and b_net < 0 and long_gamma and long_vega
            else (f": net of the unwind the sign is not resolved at {SIGNIFICANCE_Z:g} standard errors" if not net_sig else "; compare its sign with the gamma and vega blocks before reading it as carry")
        )
    )


def inception_exposures(market, spec: AutocallSpec) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """Note Greeks from pricer.greeks (sticky moneyness), sticky-strike rho/dividend, yearly dividend buckets and theta by hand.

    Returns the note block, the hedge block, the inception path values and the path-wise central difference of the parallel dividend bump.
    """
    g = timed("greeks (pricer)", greeks, market, spec, PricingSettings(), MC, {"spot": SPOT_H, "vol": BUMP_VOL, "rate": BUMP_RATE, "div": BUMP_DIV}, "moneyness")
    v_base = simulate_values(market, spec)
    log("pricer.greeks done")

    # sticky strike: quotes keep their strikes and vols, the surface is refitted on the shifted forward
    strike = {}
    for name, kw in (("rho", "rate_shift"), ("dividend", "div_shift")):
        h = BUMP_RATE if kw == "rate_shift" else BUMP_DIV
        values = []
        for sgn in (+1, -1):
            key = (kw, "strike", sgn * h)
            if key not in MARKETS:
                MARKETS[key] = timed(f"refit {kw} sticky strike", market.bumped, **{kw: sgn * h, "sticky": "strike"})
            values.append(simulate_values(MARKETS[key], spec))
        strike[name] = central_difference(values[0], values[1], MC)

    # parallel dividend bump by hand (sticky moneyness, MarketSnapshot.bumped): path vectors for the bucket check
    v_div = [simulate_values(market.bumped(div_shift=sgn * BUMP_DIV), spec) for sgn in (+1, -1)]
    par_paths = 0.5 * (v_div[0] - v_div[1])
    par, par_se = estimate(par_paths, MC)

    # dividends by year: shift the yield between t_{i-1} and t_i only (sticky moneyness, no refit)
    edges = np.concatenate([[0.0], spec.obs_times()])
    buckets, bucket_paths = [], np.zeros_like(v_base)
    for i in range(spec.n_obs):
        t0, t1 = float(edges[i]), float(edges[i + 1])
        v_up = simulate_values(bucket_dividend_market(market, BUMP_DIV, t0, t1), spec)
        v_dn = simulate_values(bucket_dividend_market(market, -BUMP_DIV, t0, t1), spec)
        bucket_paths += 0.5 * (v_up - v_dn)
        d, se = central_difference(v_up, v_dn, MC)
        hedge = dividend_futures_hedge(float(bank_exposure(d)), market.spot, t1 - t0)
        buckets.append(
            {
                "year": i + 1,
                "bucket_years": [t0, t1],
                **bank_block(d, se, "per 10 bp of continuous dividend yield applied in the bucket only, sticky moneyness"),
                "dividend_points_per_10bp": hedge["dividend_points_per_10bp"],
                "bank_eur_per_dividend_point": hedge["bank_eur_per_dividend_point"],
                "bank_stderr_eur_per_dividend_point": NOTIONAL * se / hedge["dividend_points_per_10bp"],
                "dividend_futures_contracts": hedge["contracts_per_year"],
                "dividend_futures_contracts_stderr": NOTIONAL * se / hedge["dividend_points_per_10bp"] / risk.DIVIDEND_FUTURE_POINT_VALUE,
            }
        )
    bucket_sum, bucket_sum_se = estimate(bucket_paths, MC)
    gap, gap_se = estimate(bucket_paths - par_paths, MC)  # path-wise: the buckets and the parallel bump share the paths
    log("dividend buckets done")

    # theta: five trading days later, spot and quotes unchanged in time to maturity; the rolled paths discounted with the
    # inception DF(t_i) split it path-wise into the discount unwind and the rest (option decay and forward drift)
    perf_roll = timed("simulate", rolled_perf, market, spec, THETA_DT, 1.0, MC)
    obs = spec.obs_times()
    v_roll = path_values(perf_roll, spec, np.asarray(market.df(obs - THETA_DT), dtype=float))  # = risk.rolled_values
    v_roll_df_kept = path_values(perf_roll, spec, np.asarray(market.df(obs), dtype=float))
    del perf_roll
    theta, theta_se = estimate(v_roll - v_base, MC)
    unwind, unwind_se = estimate(v_roll - v_roll_df_kept, MC)
    theta_net, theta_net_se = estimate(v_roll_df_kept - v_base, MC)
    unwind_share = unwind / theta if theta != 0.0 else None
    unwind_share_se = estimate(((v_roll - v_roll_df_kept) - unwind_share * (v_roll - v_base)) / theta, MC)[1] if unwind_share is not None else None

    T5 = float(spec.obs_times()[-1])
    delta_hedge = fesx_contracts(float(bank_exposure(g["delta_per_1pct_spot"])), market.spot)
    gamma_hedge = fesx_contracts(float(bank_exposure(g["gamma_per_1pct_spot_squared"])), market.spot)
    vega_hedge = straddle_hedge(float(bank_exposure(g["vega_per_vol_point"])), market, T5)
    div_hedge = dividend_futures_hedge(float(bank_exposure(g["dividend_per_10bp"])), market.spot, T5)
    straddle_vega_unit = vega_hedge["vega_eur_per_vol_point_per_index_unit"]
    by_year_total = float(sum(b["dividend_futures_contracts"] for b in buckets))

    note = {
        "price": g["price"],
        "price_stderr": g["price_stderr"],
        "delta": bank_block(g["delta_per_1pct_spot"], g["delta_stderr"], "per +1% of spot, barriers at the original fixing (sticky strike)"),
        "gamma": bank_block(g["gamma_per_1pct_spot_squared"], g["gamma_stderr"], "per (1% of spot)^2: change of the per-1% delta for a +1% spot move"),
        "vega": bank_block(g["vega_per_vol_point"], g["vega_stderr"], "per +1 vol point parallel shift of the quoted implied vols, surface refitted"),
        "rho_sticky_moneyness": bank_block(g["rho_per_10bp"], g["rho_stderr"], "per +10 bp of continuously compounded zero rate, smile follows the forward"),
        "rho_sticky_strike": bank_block(*strike["rho"], "per +10 bp of zero rate, quotes keep strike and vol, surface refitted"),
        "dividend_sticky_moneyness": bank_block(g["dividend_per_10bp"], g["dividend_stderr"], "per +10 bp of continuous dividend yield, smile follows the forward"),
        "dividend_sticky_strike": bank_block(*strike["dividend"], "per +10 bp of continuous dividend yield, quotes keep strike and vol, surface refitted"),
        "theta_1w": {
            **bank_block(theta, theta_se, f"value change over {THETA_DT:.5f} years (5 trading days), spot and market quotes unchanged in time to maturity"),
            "horizon_years": THETA_DT,
            "bank_eur_per_calendar_day": float(bank_exposure(theta)) / (THETA_DT * 365.0),
            "convention": "Trading-desk theta: the observation dates move to t_i - dt, the curves and the local vol are read as functions of time to maturity on "
            "today's market, the spot is unchanged; not the model's calendar-time decay (the smile is not rolled along its forward variance). Same seed and "
            "batch size as the inception run: the normals are common and the step stays 1/252 (252 * (1 - dt) is an integer), so the paired standard error is small.",
            "discount_unwind": {
                **bank_block(
                    unwind,
                    unwind_se,
                    "part of theta from discounting the rolled cash flows with DF(t_i - dt) instead of DF(t_i), path-wise on the same paths; "
                    "a desk P&L offsets it with the interest earned on the issue proceeds, which this theta leaves out (no cash leg)",
                ),
                "share_of_theta": None if unwind_share is None else {"value": float(unwind_share), "stderr": float(unwind_share_se)},
            },
            "reading": theta_reading(theta, theta_se, unwind, unwind_se, theta_net, theta_net_se, g),
        },
        "theta_1w_net_of_discount_unwind": {
            **bank_block(
                theta_net,
                theta_net_se,
                f"theta over {THETA_DT:.5f} years minus its discount unwind: the rolled paths discounted with the inception DF(t_i); the time decay of the "
                "knock-in put, the autocall and the coupon digitals plus the drift of the forwards over dt",
            ),
            "horizon_years": THETA_DT,
        },
        "dividend_by_year": buckets,
        "dividend_by_year_sum": bank_block(bucket_sum, bucket_sum_se, "sum of the five yearly buckets (path-wise); compare with dividend_sticky_moneyness"),
        "dividend_by_year_check": {
            "parallel_by_hand": bank_block(par, par_se, "MarketSnapshot.bumped(div_shift=+/-10 bp), sticky moneyness, same paths as the buckets"),
            "sum_minus_parallel_note": gap,
            "sum_minus_parallel_stderr": gap_se,
            "z": float(gap / gap_se) if gap_se > 0 else None,
            "within_2se": bool(abs(gap) <= 2 * gap_se),
            "parallel_by_hand_minus_pricer_greeks": par - g["dividend_per_10bp"],
            "note": "The five bucket shifts add up to the parallel forward shift exactly for T <= 5 (ForwardShiftedMarket) while the parallel bump goes through "
            "MarketSnapshot.bumped: the residual is the second-order cross effect of 10 bp bumps plus Monte Carlo noise, path-wise.",
        },
        "bumps": {"spot": SPOT_H, "vol": BUMP_VOL, "rate": BUMP_RATE, "div": BUMP_DIV},
        "refits": {
            "vol_plus": refit_summary(vol_market(market, BUMP_VOL)),
            "vol_minus": refit_summary(vol_market(market, -BUMP_VOL)),
            "rate_strike_plus": refit_summary(MARKETS[("rate_shift", "strike", BUMP_RATE)]),
            "div_strike_plus": refit_summary(MARKETS[("div_shift", "strike", BUMP_DIV)]),
        },
    }
    hedges = {
        "delta": {
            "instrument": "FESX EURO STOXX 50 index future, EUR 10 per index point, assumed to move one for one with the spot",
            "spot": market.spot,
            "index_points_per_1pct": 0.01 * market.spot,
            **delta_hedge,
            "contracts_stderr": NOTIONAL * g["delta_stderr"] / (0.01 * market.spot) / risk.FESX_POINT_VALUE,
            "reading": buys_or_sells(delta_hedge["contracts"], "FESX contracts")
            + f": the note's delta is {'positive' if g['delta_per_1pct_spot'] > 0 else 'negative'} and the bank is short the note",
        },
        "gamma": {
            "contracts_change_per_1pct_spot_move": gamma_hedge["contracts"],
            "stderr": NOTIONAL * g["gamma_stderr"] / (0.01 * market.spot) / risk.FESX_POINT_VALUE,
            "reading": "how many futures the hedge must add (> 0) or shed (< 0) after the spot rises 1%: the bank is "
            + side(float(bank_exposure(g["gamma_per_1pct_spot_squared"])), NOTIONAL * g["gamma_stderr"])
            + " gamma, so it "
            + ("sells futures after a rise and buys after a fall (the hedge earns the realised variance)" if bank_exposure(g["gamma_per_1pct_spot_squared"]) > 0 else "buys after a rise and sells after a fall"),
        },
        "vega": {
            "instrument": "5y ATM-forward straddle on the index (Black-76 vega from the fitted surface, OESX EUR 10 per index point)",
            **vega_hedge,
            "index_units_stderr": NOTIONAL * g["vega_stderr"] / straddle_vega_unit,
            "reading": buys_or_sells(vega_hedge["oesx_contracts"], "OESX 5y ATM-forward straddles (EUR 10 per point)")
            + f": the bank is {side(float(bank_exposure(g['vega_per_vol_point'])), NOTIONAL * g['vega_stderr'])} parallel vega at inception",
        },
        "dividend": {
            "instrument": "EURO STOXX 50 index dividend futures, EUR 100 per dividend point (assumption), one annual expiry per year of the note",
            "approximation": "d(dividend points over T) = spot * T * dq: spot * dq points per year for a parallel yield shift dq (first order, growth and compounding "
            "ignored); the parallel exposure is hedged by the same number of contracts on each of the five annual expiries (a strip)",
            "parallel_sticky_moneyness": div_hedge,
            "parallel_contracts_per_year_stderr": NOTIONAL * g["dividend_stderr"] / div_hedge["dividend_points_per_10bp"] / risk.DIVIDEND_FUTURE_POINT_VALUE,
            "by_year_contracts": [b["dividend_futures_contracts"] for b in buckets],
            "by_year_contracts_stderr": [b["dividend_futures_contracts_stderr"] for b in buckets],
            "by_year_contracts_total": by_year_total,
            "by_year_total_minus_parallel_strip": by_year_total - div_hedge["contracts_strip_total"],
            "reading": buys_or_sells(div_hedge["contracts_per_year"], "index dividend futures on each of the five annual expiries")
            + f" ({abs(div_hedge['contracts_strip_total']):,.1f} contracts in the strip; the yearly buckets give "
            + ", ".join(f"{abs(b['dividend_futures_contracts']):.1f}" for b in buckets)
            + f" for years 1 to 5): the bank is {side(float(bank_exposure(g['dividend_per_10bp'])), NOTIONAL * g['dividend_stderr'])} dividends (higher dividends lower the forward: "
            "fewer early redemptions and a dearer knock-in put, so the note the bank is short is worth less)",
        },
    }
    return note, hedges, v_base, par_paths


CROSS_CHECK_MC_KEYS = ("n_paths", "steps_per_year", "seed", "antithetic")  # the batch size is compared as well
CROSS_CHECK_PAIRS = {  # row name: (stickiness table of pricing.json greeks, its key, our key in `note`)
    "delta": ("sticky_moneyness", "delta", "delta"),
    "gamma": ("sticky_moneyness", "gamma", "gamma"),
    "vega": ("sticky_moneyness", "vega", "vega"),
    "rho_sticky_moneyness": ("sticky_moneyness", "rho", "rho_sticky_moneyness"),
    "dividend_sticky_moneyness": ("sticky_moneyness", "dividend", "dividend_sticky_moneyness"),
    "rho_sticky_strike": ("sticky_strike", "rho", "rho_sticky_strike"),
    "dividend_sticky_strike": ("sticky_strike", "dividend", "dividend_sticky_strike"),
}


def effective_batch_size(mc: dict) -> int:
    """Batch size the local-vol engine ran with: the setting's batch_size, else DEFAULT_BATCH_SIZE (pricer.mc_batch_kwargs)."""
    return int(mc.get("batch_size", DEFAULT_BATCH_SIZE))


def same_mc_settings(theirs: dict, ours: dict) -> bool:
    """Same paths: equal n_paths, steps_per_year, seed, antithetic layout and effective batch size.

    pricing.json does not record the batch size; an absent key there is taken as today's DEFAULT_BATCH_SIZE.
    """
    return {k: theirs.get(k) for k in CROSS_CHECK_MC_KEYS} == {k: ours.get(k) for k in CROSS_CHECK_MC_KEYS} and effective_batch_size(theirs) == effective_batch_size(ours)


def shared_streams(theirs: dict, ours: dict) -> bool:
    """Same seed: the runs share random streams even if n_paths or steps_per_year differ, so their estimates are positively correlated.
    Runs count as independent only when the seeds differ.
    """
    return theirs.get("seed") is not None and theirs.get("seed") == ours.get("seed")


def _estimate_entry(entry) -> bool:
    return isinstance(entry, dict) and all(isinstance(entry.get(k), (int, float)) and np.isfinite(entry[k]) for k in ("per_unit_notional", "stderr"))


def not_comparable_block(reason: str, pricing_mc) -> dict:
    """Cross-check block when pricing.json cannot be compared: the reason, the settings known, and no difference or z."""
    return {
        "comparable": False,
        "reason": reason,
        "pricing_json_mc": pricing_mc,
        "risk_mc": dict(MC),
        "same_mc_settings": None,
        "independent_runs": None,
        "rows": {},
        "all_same_sign": None,
        "max_abs_z": None,
        "max_abs_difference_per_unit_notional": None,
        "note": f"not comparable: {reason}; no difference or z is reported.",
    }


def cross_check_pricing_json(note: dict, valuation_date: str, spot: float, coupon_rate: float) -> dict:
    """Our note sensitivities against the greeks block of pricing.json: a reproduction with the same Monte Carlo settings, else a z.

    The estimates count as independent only when the seeds differ. Missing inputs, another market or another coupon give
    "comparable": false with the reason."""
    d = load_json("pricing.json")
    if d is None:
        return not_comparable_block("results/metrics/pricing.json does not exist", None)
    if d.get("valuation_date") != valuation_date or d.get("spot") != spot:
        return not_comparable_block(
            f"pricing.json describes the market of {d.get('valuation_date')} (spot {d.get('spot')}), this run that of {valuation_date} (spot {spot}): re-run run_pricing.py first",
            None,
        )
    g = d.get("greeks")
    if not isinstance(g, dict):
        why = "is null (run_pricing.py --skip-greeks)" if "greeks" in d and g is None else ("is missing" if "greeks" not in d else f"is not a table ({type(g).__name__})")
        return not_comparable_block(f"the greeks block of pricing.json {why}", None)
    if g.get("coupon_rate") != coupon_rate:
        return not_comparable_block(f"pricing.json's Greeks are at the coupon {g.get('coupon_rate')}, this run's note at {coupon_rate}", g.get("mc"))
    g_mc = g.get("mc")
    if not isinstance(g_mc, dict):
        return not_comparable_block("pricing.json's greeks block does not record its Monte Carlo settings (greeks.mc), so neither a reproduction nor an independent comparison can be stated", g_mc)
    rows, missing = {}, []
    for name, (rule, key, ours) in CROSS_CHECK_PAIRS.items():
        table = g.get(rule)
        theirs = table.get(key) if isinstance(table, dict) else None
        if not _estimate_entry(theirs):
            missing.append(name)
            continue
        a, a_se = note[ours]["note_per_unit_notional"], note[ours]["note_stderr"]
        b, b_se = theirs["per_unit_notional"], theirs["stderr"]
        rows[name] = {
            "risk_note_per_unit_notional": a,
            "risk_stderr": a_se,
            "pricing_json_note_per_unit_notional": b,
            "pricing_json_stderr": b_se,
            "same_sign": bool(np.sign(a) == np.sign(b)),
            "z": z_score(a, a_se, b, b_se),
        }
    if not rows:
        return not_comparable_block(f"none of the Greeks {', '.join(CROSS_CHECK_PAIRS)} has a value and a standard error in pricing.json's greeks block", g_mc)
    same_grid = same_mc_settings(g_mc, MC)
    shared = (not same_grid) and shared_streams(g_mc, MC)
    max_abs_z = float(max(abs(r["z"]) for r in rows.values()))
    max_abs_diff = float(max(abs(r["risk_note_per_unit_notional"] - r["pricing_json_note_per_unit_notional"]) for r in rows.values()))
    out = {
        "pricing_json_mc": g_mc,
        "risk_mc": dict(MC),
        "same_mc_settings": same_grid,
        "independent_runs": None if same_grid else not shared,
        "rows": rows,
        "all_same_sign": bool(all(r["same_sign"] for r in rows.values())),
        "max_abs_z": max_abs_z,
        "max_abs_difference_per_unit_notional": max_abs_diff,
        "note": (
            "pricing.json's Greeks block was run with the same n_paths, steps per year, seed and antithetic layout as this script: the same paths and the same refits, "
            f"so the numbers must agree to rounding (a reproduction check, not an independent one): largest difference {max_abs_diff:.1e} per unit of notional."
            if same_grid
            else (
                "pricing.json's Greeks block was run with the same seed as this script but other Monte Carlo settings: the runs share random streams, so the two "
                "estimates are positively correlated and the z, computed as if they were independent, understates |z| (a consistency indication, not a test); if the "
                "steps per year differ, the two Euler grids also carry different time-step biases, outside either standard error."
                if shared
                else "pricing.json's Greeks block was run with another seed and other Monte Carlo settings, so the paths differ: the two estimates are independent in z; if the "
                "steps per year differ, the two Euler grids also carry different time-step biases, outside either standard error; agreement within a few z is the expectation, not equality."
            )
        ),
    }
    if missing:
        out["missing_in_pricing_json"] = missing
    return out


def cross_check_assumption(cross: dict | None) -> str:
    if cross is None:
        return "No cross-check against pricing.json: the file or its greeks block is missing."
    if cross.get("comparable", True) is False:
        return f"No cross-check against pricing.json: {cross['reason']}."
    keys = CROSS_CHECK_MC_KEYS
    theirs = cross.get("pricing_json_mc") or {}
    settings = ", ".join(f"{k} {theirs.get(k)}" for k in keys)
    if cross["same_mc_settings"]:
        return (
            f"pricing.json's Greeks block ran on the same Monte Carlo settings as this script ({settings}): same paths and refits, so cross_check_pricing_json is a "
            f"reproduction check, not an independent one (largest difference {cross['max_abs_difference_per_unit_notional']:.1e} per unit of notional)."
        )
    batch = f", batch_size {effective_batch_size(theirs)}"
    ours = ", ".join(f"{k} {cross['risk_mc'].get(k)}" for k in keys) + f", batch_size {effective_batch_size(cross['risk_mc'])}"
    if cross.get("independent_runs") is False or (cross.get("independent_runs") is None and shared_streams(theirs, cross["risk_mc"])):
        return (
            f"pricing.json's Greeks block ran on other Monte Carlo settings but the same seed ({settings}{batch}; this script: {ours}): the two runs share random streams, "
            "so the estimates are positively correlated and the z of cross_check_pricing_json, computed as if they were independent, understates |z|; a different Euler grid "
            "also carries a different time-step bias, outside both standard errors."
        )
    return (
        f"pricing.json's Greeks block ran on other Monte Carlo settings ({settings}{batch}; this script: {ours}): the cross-check treats the two runs as independent "
        "(different paths) and compares them in z; a different Euler grid also carries a different time-step bias, outside both standard errors."
    )


# Delta and vega profiles in the spot level
def profiles(market, specs: dict[str, AutocallSpec]) -> tuple[dict, dict]:
    """Price, delta (per 1% of the current spot) and parallel vega of each note at every spot level; same paths for all notes."""
    m_up, m_dn = vol_market(market, BUMP_VOL), vol_market(market, -BUMP_VOL)
    any_spec = next(iter(specs.values()))
    out = {name: {"price": [], "price_stderr": [], "delta": [], "delta_stderr": [], "vega": [], "vega_stderr": []} for name in specs}
    inception_paths = {}
    for y0 in SPOT_LEVELS:
        perf = timed("simulate", note_paths, market, any_spec, y0, MC)
        perf_u = timed("simulate", note_paths, market, any_spec, y0 * (1.0 + SPOT_H), MC)
        perf_d = timed("simulate", note_paths, market, any_spec, y0 * (1.0 - SPOT_H), MC)
        perf_vu = timed("simulate", note_paths, m_up, any_spec, y0, MC)
        perf_vd = timed("simulate", note_paths, m_dn, any_spec, y0, MC)
        for name, spec in specs.items():
            v = note_values(perf, market, spec)
            v_u, v_d = note_values(perf_u, market, spec), note_values(perf_d, market, spec)
            v_vu, v_vd = note_values(perf_vu, m_up, spec), note_values(perf_vd, m_dn, spec)
            p, p_se = estimate(v, MC)
            d, d_se = central_difference(v_u, v_d, MC)
            vg, vg_se = central_difference(v_vu, v_vd, MC)
            for key, val in (("price", p), ("price_stderr", p_se), ("delta", d), ("delta_stderr", d_se), ("vega", vg), ("vega_stderr", vg_se)):
                out[name][key].append(float(val))
            if y0 == 1.0 and name == "reference":
                inception_paths = {"base": v, "spot_up": v_u, "spot_down": v_d, "vol_up": v_vu, "vol_down": v_vd}
        log(f"profile level {y0:.2f} done")
    levels = np.asarray(SPOT_LEVELS)
    for name in specs:
        o = out[name]
        o["spot_levels"] = list(SPOT_LEVELS)
        o["bank_delta_eur_per_1pct"] = bank_exposure(o["delta"]).tolist()
        o["bank_delta_stderr"] = (NOTIONAL * np.asarray(o["delta_stderr"])).tolist()
        o["bank_vega_eur_per_vol_point"] = bank_exposure(o["vega"]).tolist()
        o["bank_vega_stderr"] = (NOTIONAL * np.asarray(o["vega_stderr"])).tolist()
        o["fesx_contracts_to_hedge"] = [fesx_contracts(b, market.spot * y)["contracts"] for b, y in zip(o["bank_delta_eur_per_1pct"], levels)]
        o["bank_vega_sign_changes_at_spot_level"] = zero_crossings(levels, o["bank_vega_eur_per_vol_point"])
        o["bank_delta_sign_changes_at_spot_level"] = zero_crossings(levels, o["bank_delta_eur_per_1pct"])
        o["spec"] = spec_dict(specs[name])
    return out, inception_paths


def region_sign(v: np.ndarray, se: np.ndarray) -> str:
    """'positive' / 'negative' when every point is beyond two standard errors on that side, else 'mixed' or 'not resolved'."""
    if v.size == 0:
        return "empty"
    if (v > 2 * se).all():
        return "positive"
    if (v < -2 * se).all():
        return "negative"
    if (np.abs(v) <= 2 * se).all():
        return "not resolved"
    return "mixed"


def resolved_crossings(levels: np.ndarray, v: np.ndarray, se: np.ndarray) -> list[dict]:
    """Sign changes of v between grid points, flagged as resolved when both neighbours are beyond two standard errors."""
    out = []
    for i in range(v.size - 1):
        if v[i] * v[i + 1] < 0.0:
            x = float(levels[i] - v[i] * (levels[i + 1] - levels[i]) / (v[i + 1] - v[i]))
            out.append({"spot_level": x, "between": [float(levels[i]), float(levels[i + 1])], "resolved_at_2se": bool(abs(v[i]) > 2 * se[i] and abs(v[i + 1]) > 2 * se[i + 1])})
    return out


def vega_sign_explanation(prof: dict, spec: AutocallSpec, contrast: dict | None = None) -> dict:
    """Where (and whether) the bank's vega changes sign along the spot level, and why, from the measured numbers (reference note).

    Three regions at inception: below the coupon barrier, between it and the autocall trigger, at or above the trigger. `contrast` is the
    no-autocall profile, used to show what the autocall does to the exposure above the trigger.
    """
    v = np.asarray(prof["bank_vega_eur_per_vol_point"])
    se = np.asarray(prof["bank_vega_stderr"])
    levels = np.asarray(prof["spot_levels"])
    cb, trig = spec.coupon_barrier, spec.autocall_trigger
    regions = [
        (
            "below the coupon barrier",
            levels < cb,
            "the autocall and the coupons are out of reach and the note is a zero-coupon bond minus the European put struck at 100% that knocks in below the "
            "protection barrier; the bank, short the note, is long that put, hence long vega; deeper below the barrier the put is in the money and its vega falls again",
        ),
        (
            "between the coupon barrier and the trigger",
            (levels >= cb) & (levels < trig),
            "two opposite exposures: the bank is long the knock-in put (long vega) and short the out-of-the-money autocall and coupon digitals (short vega: more vol "
            "raises the holder's chance of being redeemed at par plus coupon); the net sign is that of the larger one, and the put, written on the whole notional, "
            "is the larger unless the digitals are close to the money and the put far away",
        ),
        (
            "at or above the trigger",
            levels >= trig,
            "the digitals are in the money: the holder's payoff is capped at par plus coupon and more vol only raises the chance of missing the call and the far tail "
            "of the put, so the bank is long vega; the exposure fades to zero as the spot rises because the first call becomes near certain and ends the note, "
            "put included (without an autocall the put stays alive five years and the vega does not fade: see the no-autocall profile)",
        ),
    ]
    rows = []
    for name, mask, why in regions:
        rows.append(
            {
                "region": name,
                "spot_levels": levels[mask].tolist(),
                "bank_vega_eur_per_vol_point": v[mask].tolist(),
                "bank_vega_stderr": se[mask].tolist(),
                "measured_sign": region_sign(v[mask], se[mask]),
                "exposures": why,
            }
        )
    crossings = resolved_crossings(levels, v, se)
    i_peak = int(np.argmax(np.abs(v)))
    near_zero = [float(lvl) for lvl, x, s in zip(levels, v, se) if abs(x) <= 2 * s]
    text = (
        "Bank vega (EUR per vol point per EUR 10m, bank short the note) by spot level in % of the initial fixing: "
        + "; ".join(f"{100 * lvl:.0f}%: {x:,.0f} +/- {s:,.0f}" for lvl, x, s in zip(levels, v, se))
        + f". Autocall trigger {100 * trig:.0f}%, coupon barrier {100 * cb:.0f}%, protection barrier {100 * spec.protection_barrier:.0f}%. "
    )
    for r in rows:
        text += f"{r['region'].capitalize()} ({', '.join(f'{100 * lvl:.0f}%' for lvl in r['spot_levels'])}): measured sign {r['measured_sign']}; {r['exposures']}. "
    if crossings:
        text += "Sign change(s) at " + ", ".join(
            f"{100 * c['spot_level']:.1f}% (between {100 * c['between'][0]:.0f}% and {100 * c['between'][1]:.0f}%, "
            f"{'resolved' if c['resolved_at_2se'] else 'NOT resolved'} at two standard errors)"
            for c in crossings
        ) + " by linear interpolation between grid points. "
    else:
        text += (
            f"No sign change on the grid: the bank's vega keeps the sign of the knock-in put at every level from {100 * levels[0]:.0f}% to {100 * levels[-1]:.0f}%, "
            f"largest at {100 * levels[i_peak]:.0f}% ({v[i_peak]:,.0f} +/- {se[i_peak]:,.0f})"
            + (f" and within two standard errors of zero at {', '.join(f'{100 * lvl:.0f}%' for lvl in near_zero)}" if near_zero else "")
            + ". "
        )
    if contrast is not None:
        cv, cse = np.asarray(contrast["bank_vega_eur_per_vol_point"]), np.asarray(contrast["bank_vega_stderr"])
        text += (
            f"Without the autocall the bank's vega at {100 * levels[-1]:.0f}% is {cv[-1]:,.0f} +/- {cse[-1]:,.0f} against {v[-1]:,.0f} +/- {se[-1]:,.0f} for the "
            "reference note: the early redemption, not the barrier, is what removes the vega above the trigger. "
        )
    text += (
        "Consequence for hedging: the parallel vega at inception is a point on a profile that moves with the spot; the 5y straddle sized at inception offsets it "
        "only at the current level and has to be rebalanced as the spot moves toward the trigger (exposure rising) or away above it (exposure fading)."
    )
    return {"regions": rows, "sign_changes": crossings, "peak_spot_level": float(levels[i_peak]), "within_2se_of_zero_at": near_zero, "text": text}


# Vega by maturity bucket
def vega_buckets(market, spec: AutocallSpec, paths: dict, parallel: dict) -> dict:
    v_base = paths["base"]
    par_paths = 0.5 * (paths["vol_up"] - paths["vol_down"])
    rows, sum_paths = [], np.zeros_like(v_base)
    for t0, t1 in VEGA_BUCKETS:
        m_up, d_up = timed("refit vol bucket", bucket_vol_market, market, BUMP_VOL, t0, t1)
        m_dn, d_dn = timed("refit vol bucket", bucket_vol_market, market, -BUMP_VOL, t0, t1)
        v_up, v_dn = simulate_values(m_up, spec), simulate_values(m_dn, spec)
        sum_paths += 0.5 * (v_up - v_dn)
        c, c_se = central_difference(v_up, v_dn, MC)
        f, f_se = estimate(v_up - v_base, MC)
        rows.append(
            {
                "bucket_years": [t0, t1],
                "central": bank_block(c, c_se, "per +1 vol point on the quotes of the bucket, central difference (+1 / -1), surface refitted"),
                "forward_plus_1": bank_block(f, f_se, "per +1 vol point on the quotes of the bucket, one-sided (+1 minus base)"),
                "leakage_plus_1": d_up,
                "leakage_minus_1": d_dn,
                "refit_plus_1": arb(m_up),
                "refit_minus_1": arb(m_dn),
            }
        )
        log(f"vega bucket [{t0:g}, {t1:g}) done")
    sum_c, sum_c_se = estimate(sum_paths, MC)
    gap, gap_se = estimate(sum_paths - par_paths, MC)
    leakage_matrix = [[b["mean_change_vol_points"] for b in r["leakage_plus_1"]["change_by_bucket"]] for r in rows]
    T_max = float(spec.obs_times()[-1])
    beyond = [r for r in rows if r["bucket_years"][0] >= T_max]
    resolution = (
        "; ".join(
            f"the [{r['bucket_years'][0]:g}, {r['bucket_years'][1]:g}) bucket lies entirely beyond the note's last observation ({T_max:g}y), so its "
            f"{r['central']['bank_eur_per_10m']:,.0f} +/- {r['central']['bank_stderr_eur_per_10m']:,.0f} EUR is pure leakage of the parametric refit into the "
            "local vol before maturity (the local vol depends on the time derivative of the surface, which the shared shape parameters move even where the quotes "
            "barely change); it measures the resolution of this bucket decomposition"
            for r in beyond
        )
        if beyond
        else "no bucket lies entirely beyond the note's maturity"
    )
    return {
        "resolution": resolution,
        "buckets": rows,
        "sum_of_buckets_central": bank_block(sum_c, sum_c_se, "sum of the four bucket vegas (central), path-wise"),
        "parallel": parallel,
        "sum_minus_parallel": {
            "note_per_unit_notional": gap,
            "note_stderr": gap_se,
            "bank_eur_per_10m": float(bank_exposure(gap)),
            "z": float(gap / gap_se) if gap_se > 0 else None,
            "within_2se": bool(abs(gap) <= 2 * gap_se),
            "unit": "sum of the bucket central differences minus the parallel central difference, path-wise on the shared paths",
        },
        "leakage_matrix_vol_points": {
            "rows": "bumped bucket (+1 vol point on its quotes)",
            "columns": "mean change of the refitted vol at the quotes of each bucket, in vol points (diagonal = how much of the bump the fit takes)",
            "buckets_years": [list(b) for b in VEGA_BUCKETS],
            "values": leakage_matrix,
        },
        "note": "Indicative: the svi_theta surface is parametric in theta(T) and shape parameters shared across maturities, so a bump of one bucket's quotes "
        "moves the fitted surface outside the bucket (leakage reported as the mean and largest change at the quotes outside the bucket and per bucket, in vol "
        "points) and the bucket vegas need not add up to the parallel vega exactly.",
    }


# Worst-of correlation exposure
def sensitivity_coupon_match(sens: dict | None, row_id: str, coupon: float) -> dict | None:
    """The worst-of coupon of sensitivity.json's row `row_id` against ours (same inputs, seed and sampler: identical)."""
    row = next((r for r in (sens or {}).get("rows", []) if r.get("id") == row_id), None)
    if row is None:
        return None
    return {
        "sensitivity_json_row": row_id,
        "sensitivity_json_coupon": row["coupon"],
        "sensitivity_json_coupon_stderr": row.get("coupon_se"),
        "risk_coupon": coupon,
        "difference": coupon - row["coupon"],
        "identical_to_1e-12": bool(abs(coupon - row["coupon"]) < 1e-12),
        "note": "same inputs, seed and sampler: the worst-of coupon of sensitivity.json must be reproduced exactly",
    }


def worst_of_full_sample(prices, r5: float, q5: float, spec: AutocallSpec, sens: dict | None) -> dict:
    """The worst-of exposures on the full-sample realised inputs (sensitivity.json basket.windows.full_sample), same seed and sampler."""
    stats = realised_stats(prices)
    wo = timed("worst-of (BS basket)", worst_of_exposures, stats.vols, stats.corr, r5, np.full(len(BASKET), q5), spec, TARGET_PRICE, 0.05, 0.01, MC)
    return {
        "window": "full_sample",
        "inputs": {
            "realised_window_returns": [stats.first_return, stats.last_return],
            "n_daily_returns": stats.n_returns,
            "vols": dict(zip(stats.names, stats.vols.tolist())),
            "correlation": stats.corr.tolist(),
            "mean_pairwise_correlation": stats.mean_pairwise_corr,
        },
        "coupon_vs_sensitivity_json": sensitivity_coupon_match(sens, "worst_of|window|full_sample", wo["coupon"]),
        **wo,
        "vol_per_vol_point_by_stock": dict(zip(BASKET, wo["vol_per_vol_point_by_stock"])),
        "dividend_per_10bp_by_stock": dict(zip(BASKET, wo["dividend_per_10bp_by_stock"])),
    }


def worst_of_block(market, spec: AutocallSpec) -> dict:
    vd = pd.Timestamp(market.valuation_date)
    prices, _ = load_basket_history(list(BASKET))
    prices = prices[prices.index <= vd]  # no close after the valuation date
    stats = realised_basket_inputs(prices, years=5, until=vd)
    T5 = float(spec.obs_times()[-1])
    r5, q5 = flat_rate_and_dividend(market, T5)
    wo = timed("worst-of (BS basket)", worst_of_exposures, stats.vols, stats.corr, r5, np.full(len(BASKET), q5), spec, TARGET_PRICE, 0.05, 0.01, MC)
    corr = wo["correlation_per_plus_0_05_parallel"]
    sign_ok = corr["bank_eur"] < -2 * corr["bank_stderr"]
    vols = wo["vol_per_vol_point_by_stock"]
    vols_long = all(v["bank_eur"] > 2 * v["bank_stderr"] for v in vols)
    div_all = wo["dividend_per_10bp_all_stocks"]

    sens = load_json("sensitivity.json")
    full = worst_of_full_sample(prices, r5, q5, spec, sens)
    match, coupon_match = None, None
    if sens is not None:
        w = sens.get("basket", {}).get("windows", {}).get("last_5y")
        if w:
            dv = max(abs(float(w["vols"][t]) - float(v)) for t, v in zip(stats.names, stats.vols))
            dc = float(np.abs(np.asarray(w["correlation"]) - stats.corr).max())
            match = {"max_abs_vol_diff": dv, "max_abs_corr_diff": dc, "same_n_returns": int(w["n_returns"]) == stats.n_returns, "identical_to_1e-12": bool(dv < 1e-12 and dc < 1e-12)}
        coupon_match = sensitivity_coupon_match(sens, "worst_of|window|last_5y", wo["coupon"])

    explanation = (
        "The worst-of note pays on the lowest of the three performances. When pairwise correlations rise the three stocks move together, the dispersion between them "
        "falls and the worst performer is closer to the average: the autocall and the coupons are reached more often and the knock-in put on the worst-of is worth "
        "less, so the note is worth more to the investor (positive correlation sensitivity of the note). The bank is short the note and therefore short correlation: "
        f"it loses when correlation rises. Measured: {corr['bank_eur']:,.0f} +/- {corr['bank_stderr']:,.0f} EUR per EUR 10m for +0.05 on every pairwise "
        f"correlation ({'sign confirmed beyond two standard errors' if sign_ok else 'sign NOT confirmed at two standard errors'}). Each single-stock vol pushes the "
        "same way as the index vol on the index note at inception: a higher vol widens the dispersion, lowers the worst-of and raises the knock-in put the bank is long, "
        f"so the bank is long each stock's vega ({'all three confirmed beyond two standard errors' if vols_long else 'NOT all confirmed at two standard errors'}). "
        f"Dividends: every stock carries the index's implied {T5:g}y yield (no single-stock data); +{1e4 * div_all['shift']:g} bp on all three yields moves the bank by "
        f"{div_all['bank_eur']:+,.0f} +/- {div_all['bank_stderr']:,.0f} EUR per EUR 10m (the bank is {side(div_all['bank_eur'], div_all['bank_stderr'])} dividends: higher dividends lower the forwards). "
        f"Window: these numbers use the last 5 years of returns (mean pairwise correlation {stats.mean_pairwise_corr:.2f}); full_sample_window repeats them on the returns from "
        f"{full['inputs']['realised_window_returns'][0]} (mean correlation {full['inputs']['mean_pairwise_correlation']:.2f}): coupon {100 * full['coupon']:.2f}% +/- {1e4 * full['coupon_stderr']:.1f} bp "
        f"against {100 * wo['coupon']:.2f}% +/- {1e4 * wo['coupon_stderr']:.1f} bp, correlation exposure {full['correlation_per_plus_0_05_parallel']['bank_eur']:,.0f} +/- "
        f"{full['correlation_per_plus_0_05_parallel']['bank_stderr']:,.0f} EUR. "
        "WARNING: these correlations and vols are realised from daily closes, not market marks. A desk would mark implied single-stock vols (with skew) "
        "and an implied correlation above the realised one (correlation risk premium), which makes the worst-of coupon lower and the correlation exposure larger than "
        "shown here; the sign and the order of magnitude are the message, not the level."
    )
    return {
        "model": "multi-asset Black-Scholes, exact log-normal sampling at the observation dates (autocall.mc.simulate_bs_basket), flat rate and flat dividend yields",
        "basket": list(BASKET),
        "inputs": {
            "realised_window_returns": [stats.first_return, stats.last_return],
            "n_daily_returns": stats.n_returns,
            "annualisation_trading_days": 252,
            "vols": dict(zip(stats.names, stats.vols.tolist())),
            "correlation": stats.corr.tolist(),
            "mean_pairwise_correlation": stats.mean_pairwise_corr,
            "rate_flat_5y_zero": r5,
            "dividend_yield_each_stock_index_implied_5y": q5,
            "same_as_sensitivity_json_last_5y": match,
            "warning": "REALISED, NOT IMPLIED: no single-stock option data in the snapshot; a desk marks implied vols and an implied correlation",
        },
        "coupon_vs_sensitivity_json": coupon_match,
        "mc": {"model": "flat_bs_basket", "n_paths": MC["n_paths"], "seed": MC["seed"], "antithetic": MC["antithetic"], "steps_per_year": "exact sampling at the observation dates"},
        "target_price": TARGET_PRICE,
        "window": "last_5y",
        **wo,
        "vol_per_vol_point_by_stock": dict(zip(BASKET, vols)),
        "dividend_per_10bp_by_stock": dict(zip(BASKET, wo["dividend_per_10bp_by_stock"])),
        "full_sample_window": full,
        "bank_short_correlation_confirmed": bool(sign_ok),
        "bank_long_each_stock_vega_confirmed": bool(vols_long),
        "explanation": explanation,
    }


# Scenario P&L
def crisis_definition(c: dict) -> str:
    s, v, d = c["spot"], c["vol"], c["dividend_scale"]
    return (
        f"spot {100 * s:+.0f}%, every quoted implied vol {100 * v:+.0f} vol points then refit, dividend yield cut by {100 * (1.0 - d):.0f}%: the implied continuous yield q(T) "
        f"scaled by {d:g} on the pre-shock market (F' = S DF^-{1.0 - d:g} (F/S)^{d:g} with S the pre-shock spot, surface kept in k), then the spot move applied through "
        f"y0 = 1 + move, so the forward after the shock is (1 + move) F' (forward_5y_after) and the dividend amounts fall by about {100 * (1.0 - (1.0 + s) * d):.0f}% "
        "(spot and yield together); q(T) includes repo, so the cut also scales the repo part (documented approximation)"
    )


def load_vstoxx(path=DATA_PROCESSED / "vstoxx_term_structure.csv") -> pd.DataFrame | None:
    """VSTOXX and its sub-indices by date (vol points), None when the processed file is absent."""
    if not path.exists():
        return None
    frame = read_series(path)
    return frame.set_index(pd.DatetimeIndex(frame["date"], name="date")).drop(columns="date").sort_index()


def attribution_definition(spot: str, vol: str, dividend: str) -> str:
    return (
        f"unhedged bank P&L of the scenario split by shock, each shock repriced alone on the same random numbers (paired standard errors): spot ({spot}) with vol and dividends at their "
        f"inception values; vol ({vol}) at the inception spot; dividend ({dividend}) at the inception spot and vol. cross = total - spot - vol - dividend, the interaction of the shocks, so the four "
        "components add up to the total (sum_minus_total_eur is rounding). The futures hedge sized on the inception delta belongs to the spot move: spot_net_of_futures and total_delta_hedged"
    )


def one_month_rule_applied(rows: list[dict]) -> str:
    """The expiry-aware 1-month rule (risk.ONE_MONTH_EXPIRY_RULE) as applied to `rows` of `vstoxx_2008_shift`: the rule and the dates it switched."""
    row = next((r for r in rows if "replacement_near_expiry" in r), None)
    if row is None:
        return "the 1-month point is read at its nominal tenor (no expiry rule)"
    rule = {"sub_index": row["sub_index"], "replacement": row["replacement_near_expiry"], "max_target_business_days": row["max_target_business_days_to_expiry"]}
    return (
        f"{risk.one_month_rule_text(rule)}; here {row['n_days_pre_replaced']} of {row['n_days_pre']} pre-shock date(s) and {row['n_days_stress_replaced']} of "
        f"{row['n_days_stress']} stress date(s) are read from {row['replacement_near_expiry']}"
        + (f" ({', '.join(row['dates_replaced'])})" if row["dates_replaced"] else "")
    )


def crisis_term_structure(
    market, spec: AutocallSpec, paths: dict, vstoxx: pd.DataFrame | None, v_parallel: np.ndarray, parallel: dict, components: dict | None = None
) -> dict:
    """crisis_2008_like with each quoted vol moved by the autumn-2008 change of the VSTOXX sub-index at its expiry, then refitted.

    Same paths, spot move and dividend cut as the parallel scenario. `components`: values under the spot move alone and the
    dividend scaling alone, for the attribution. A missing or short source gives computed False with the reason."""
    if vstoxx is None:
        return {"computed": False, "reason": "data/processed/vstoxx_term_structure.csv absent: no term-structured scenario (no guessed shape)"}
    try:
        rows = vstoxx_2008_shift(vstoxx, CRISIS_2008_VSTOXX, one_month_rule=ONE_MONTH_EXPIRY_RULE)
        shift = tenor_shift_function(rows)
        m_term, diag = timed("refit 2008 term structure", term_vol_market, market, shift)
    except (ValueError, RuntimeError) as exc:
        return {"computed": False, "reason": str(exc)}
    m = dividend_scaled_market(m_term, CRISIS_2008["dividend_scale"])
    v = simulate_values(m, spec, 1.0 + CRISIS_2008["spot"])
    out = scenario_pnl(paths["base"], v, paths["spot_up"], paths["spot_down"], CRISIS_2008["spot"], MC)
    price, price_se = estimate(v, MC)
    diff, diff_se = estimate(-(v - v_parallel) * NOTIONAL, MC)  # the hedge is the same in both scenarios: unhedged and delta-hedged differ by the same amount
    attribution = None
    if components is not None:
        v_vol = simulate_values(m_term, spec, 1.0)
        attribution = {
            **pnl_attribution(paths["base"], v, components["spot"], v_vol, components["dividend"], paths["spot_up"], paths["spot_down"], CRISIS_2008["spot"], MC),
            "definition": attribution_definition(
                f"{100 * CRISIS_2008['spot']:+.0f}%, forwards scaled with the spot", "the 2008 VSTOXX term-structure shift, surface refitted", f"implied yield x{CRISIS_2008['dividend_scale']:g}"
            ),
        }
    tenors = sorted(rows, key=lambda r: r["tenor_years"])
    top = max(rows, key=lambda r: r["shift_vol_points"])
    largest = (
        f"largest at the short end ({top['sub_index']} {top['shift_vol_points']:+.1f} vol points)"
        if top is tenors[0]
        else f"largest at {top['sub_index']} ({12 * top['tenor_years']:g} months, {top['shift_vol_points']:+.1f} vol points; {tenors[0]['sub_index']} {tenors[0]['shift_vol_points']:+.1f})"
    )
    shift_5y = 100.0 * float(shift(5.0))
    log("2008 term-structured scenario done")
    return {
        "computed": True,
        "definition": (
            f"spot {100 * CRISIS_2008['spot']:+.0f}% and dividend yield x{CRISIS_2008['dividend_scale']:g} as in crisis_2008_like; every quoted implied vol shifted by the change of the "
            f"VSTOXX sub-index at its expiry between the mean over {CRISIS_2008_VSTOXX['pre'][0]}..{CRISIS_2008_VSTOXX['pre'][1]} and the mean over "
            f"{CRISIS_2008_VSTOXX['stress'][0]}..{CRISIS_2008_VSTOXX['stress'][1]} (data/processed/vstoxx_term_structure.csv), then the surface refitted; "
            f"{one_month_rule_applied(rows)}"
        ),
        "one_month_rule": dict(ONE_MONTH_EXPIRY_RULE),
        "vstoxx_windows": {key: list(val) if isinstance(val, tuple) else val for key, val in CRISIS_2008_VSTOXX.items()},
        "shift_by_tenor": rows,
        "shift_at_5y_vol_points": shift_5y,
        "extrapolation": (
            f"linear in expiry between the nominal sub-index tenors ({tenors[0]['tenor_years']:g}y to {tenors[-1]['tenor_years']:g}y, historical_terms.VOL_TENOR_MONTHS), flat outside them: "
            f"every expiry beyond {tenors[-1]['tenor_years']:g}y, the 5y of the note included, takes the {tenors[-1]['sub_index']} change ({tenors[-1]['shift_vol_points']:+.1f} vol points); "
            "the shift is the same at every strike of an expiry (the sub-indices are variance-swap style, one number per expiry), so the skew steepening of a crash is not in it"
        ),
        "quotes": diag,
        "refit": refit_summary(m_term),
        **out,
        "dividend_scale": CRISIS_2008["dividend_scale"],
        "note_price": float(price),
        "note_price_stderr": float(price_se),
        **scenario_forwards(market, m, CRISIS_2008["spot"], 5.0),
        "pnl_minus_parallel_eur": float(diff),
        "pnl_minus_parallel_stderr": float(diff_se),
        **{f"pnl_minus_parallel_{key}": val for key, val in significance(float(diff), float(diff_se)).items()},
        **({"attribution": attribution} if attribution is not None else {}),
        "reading": (
            f"bank P&L unhedged {out['unhedged_eur']:+,.0f} +/- {out['unhedged_stderr']:,.0f} EUR, delta-hedged {out['delta_hedged_eur']:+,.0f} +/- {out['delta_hedged_stderr']:,.0f} EUR per EUR 10m, "
            f"against {parallel['unhedged_eur']:+,.0f} and {parallel['delta_hedged_eur']:+,.0f} EUR with the parallel {100 * CRISIS_2008['vol']:+.0f} vol points: difference "
            f"{diff:+,.0f} +/- {diff_se:,.0f} EUR (paired paths). The 2008 move was {largest} and "
            f"{shift_5y:+.1f} vol points at 5y after the flat extrapolation; the vega of the shocked note by expiry is not measured here (vega_by_maturity_bucket is at inception)."
        ),
    }


def load_covid_inputs(valuation_date) -> tuple[dict | None, str | None]:
    """SX5E closes and cumulative dividend points of the 2020-like scenario, cut at the valuation date.

    Returns (inputs, None), or (None, reason) when a processed file is missing or breaks its contract.
    """
    try:
        sx5e = load_sx5e_history()
        points = read_dividend_points()
    except (FileNotFoundError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    cut = pd.Timestamp(valuation_date)
    return {"sx5e": sx5e[sx5e.index <= cut], "points": points[points.index <= cut]}, None


def realised_dividends_by_year(points: pd.Series, last_year: int) -> dict[str, float]:
    """Realised SX5E dividend points of every complete calendar year up to `last_year`; context only, not an input of the shock."""
    out = {}
    for year in range(points.index[0].year + 1, last_year + 1):
        try:
            out[str(year)] = realised_dividend_points(points, year)
        except ValueError:
            continue
    return out


def covid_definition(c: dict) -> str:
    sp, vol, dv = c["inputs"]["spot"], c["inputs"]["vol"], c["inputs"]["dividend"]
    rows = vol["shift_by_tenor"]
    scales = ", ".join(f"{x:.3f}" for x in dv["scale_by_year"])
    first = rows[0]
    label = first["sub_index"]
    if first.get("dates_replaced"):
        label = f"1-month point {first['replacement_near_expiry']} in place of {first['sub_index']} (expiry rule)"
    rule = f"; {one_month_rule_applied(rows)}" if "replacement_near_expiry" in first else ""
    return (
        f"spot {100 * sp['spot_move']:+.1f}% (SX5E peak {sp['peak']:,.2f} on {sp['peak_date']} to trough {sp['trough']:,.2f} on {sp['trough_date']}, data/processed/sx5e_history.csv); every quoted implied vol shifted "
        f"by the change of the VSTOXX sub-index of its tenor between those two dates ({label} {first['shift_vol_points']:+.1f} to {rows[-1]['sub_index']} {rows[-1]['shift_vol_points']:+.1f} vol points; "
        f"linear in expiry between the sub-index tenors, flat beyond the longest, data/processed/vstoxx_term_structure.csv{rule}) then the surface refitted; dividend yield scaled year by year by "
        f"{scales} on the pre-shock market (year 1: realised SX5E dividend points {dv['points_shock_year']:.1f} in {dv['shock_year']} against {dv['points_base_year']:.1f} in {dv['base_year']}, "
        f"{100 * dv['year_1_shock']:+.1f}%, data/processed/sx5e_dividend_points.csv; years 2 to {len(scales.split(', '))}: that shock times {dv['decay_per_year']:g} per further year, an ASSUMPTION), "
        f"then the spot move applied through y0 = 1 + move, so the dividend amounts of year 1 fall by about {100 * (1.0 - (1.0 + sp['spot_move']) * dv['scale_by_year'][0]):.0f}% (spot and yield together); "
        "q(T) includes repo, so the scaling also scales the repo part (documented approximation)"
    )


def short_end_check(vstoxx: pd.DataFrame, rows: list[dict], dates: list[str]) -> dict:
    """Shift of V2TX (30-day VSTOXX) between the two scenario dates against the shift of the shortest sub-index of `rows` (vol points).

    The shortest sub-index follows the first option expiry, which can be days away, whereas V2TX is interpolated to 30 days. None with the reason if V2TX is missing on either date.
    """
    first = min(rows, key=lambda r: r["tenor_years"])
    out = {"shortest_sub_index": first["sub_index"], "shortest_sub_index_tenor_years": first["tenor_years"], "shortest_sub_index_shift_vol_points": first["shift_vol_points"]}
    try:
        pre, stress = (float(vstoxx.at[pd.Timestamp(d), "V2TX"]) for d in dates)
    except (KeyError, ValueError):
        pre = stress = float("nan")
    if not (np.isfinite(pre) and np.isfinite(stress)):
        return {**out, "v2tx_shift_vol_points": None, "reason": f"V2TX not published on both {dates[0]} and {dates[1]}"}
    shift = stress - pre
    out = {**out, "v2tx_pre_vol_points": pre, "v2tx_stress_vol_points": stress, "v2tx_shift_vol_points": shift, "shortest_minus_v2tx_shift_vol_points": first["shift_vol_points"] - shift}
    if "replacement_near_expiry" not in first:
        out["reading"] = (
            f"V2TX (30 days, interpolated) moved {shift:+.1f} vol points between {dates[0]} and {dates[1]}, {first['sub_index']} (placed at {12 * first['tenor_years']:g} month) "
            f"{first['shift_vol_points']:+.1f}: a gap between the two means the first expiry is not at the nominal tenor on one of the dates. The scenario uses the sub-indices, as "
            "crisis_2008_term_structure does, not V2TX"
        )
        return out
    try:
        nominal = float(vstoxx.at[pd.Timestamp(dates[1]), first["sub_index"]]) - float(vstoxx.at[pd.Timestamp(dates[0]), first["sub_index"]])
    except (KeyError, ValueError):
        nominal = float("nan")
    out["nominal_tenor_shift_vol_points"] = nominal if np.isfinite(nominal) else None
    replaced = first.get("dates_replaced") or []
    out["reading"] = (
        f"V2TX (30 days, interpolated) moved {shift:+.1f} vol points between {dates[0]} and {dates[1]}; the scenario's 1-month point moved {first['shift_vol_points']:+.1f} "
        f"under the expiry rule (ONE_MONTH_EXPIRY_RULE: {first['replacement_near_expiry']} in place of {first['sub_index']} within {first['max_target_business_days_to_expiry']} "
        f"TARGET business days of the first OESX expiry, here on {', '.join(replaced) if replaced else 'no date'})"
        + (
            f"; {first['sub_index']} read at its nominal 1-month tenor on both dates would have moved {nominal:+.1f} (nominal_tenor_shift_vol_points), the reading the rule replaces"
            if np.isfinite(nominal)
            else f"; {first['sub_index']} is not published on both dates"
        )
    )
    return out


def covid_scenario(market, spec: AutocallSpec, paths: dict, vstoxx: pd.DataFrame | None, context: dict | None) -> dict:
    """The 2020-like crisis: SX5E peak-to-trough of February-March 2020, VSTOXX change, year-by-year dividend cut, with attribution and dividend-hedge P&L.

    Shocks measured from the processed files except the decay of the dividend cut after year 1; instantaneous repricing on the
    paths of the other scenarios. Dividend strip at first order, with and without the first expiry. A missing source: computed False."""
    if context is None or context.get("inputs") is None:
        return {"computed": False, "reason": (context or {}).get("why_not") or "SX5E closes and dividend points not provided"}
    if vstoxx is None:
        return {"computed": False, "reason": "data/processed/vstoxx_term_structure.csv absent: no term-structured vol shift (no guessed shape)"}
    inputs, par_paths, hedge = context["inputs"], context["par_paths"], context["hedge"]
    cut = pd.Timestamp(market.valuation_date)
    try:
        spot = peak_to_trough(inputs["sx5e"], *COVID_2020["window"], min_days=COVID_2020["min_days"])
        windows = {"pre": (spot["peak_date"],) * 2, "stress": (spot["trough_date"],) * 2, "columns": COVID_2020["columns"], "min_days": 1}
        rows = vstoxx_2008_shift(vstoxx[vstoxx.index <= cut], windows, one_month_rule=ONE_MONTH_EXPIRY_RULE)
        shift = tenor_shift_function(rows)
        div = dividend_shock_by_year(inputs["points"], COVID_2020["dividend_base_year"], COVID_2020["dividend_shock_year"], COVID_2020["dividend_decay"], spec.n_obs)
        m_term, diag = timed("refit covid term structure", term_vol_market, market, shift)
    except (ValueError, RuntimeError) as exc:
        return {"computed": False, "reason": str(exc)}
    move = spot["spot_move"]
    edges = np.concatenate([[0.0], spec.obs_times()])
    m_div = dividend_scaled_by_year_market(market, div["scale_by_year"], edges)
    m_full = dividend_scaled_by_year_market(m_term, div["scale_by_year"], edges)
    v0, v_up, v_dn = paths["base"], paths["spot_up"], paths["spot_down"]
    v_full = simulate_values(m_full, spec, 1.0 + move)
    v_spot = simulate_values(market, spec, 1.0 + move)
    v_vol = simulate_values(m_term, spec, 1.0)
    v_div = simulate_values(m_div, spec, 1.0)
    out = scenario_pnl(v0, v_full, v_up, v_dn, move, MC)
    price, price_se = estimate(v_full, MC)
    attribution = {
        **pnl_attribution(v0, v_full, v_spot, v_vol, v_div, v_up, v_dn, move, MC),
        "definition": attribution_definition(f"{100 * move:+.1f}%, forwards scaled with the spot", "the VSTOXX term-structure shift of the same two dates, surface refitted", "implied yield scaled year by year"),
    }

    # dividend strip: contracts per annual expiry, path-wise (the mean equals hedges_per_10m.dividend.parallel_sticky_moneyness.contracts_per_year)
    contracts = NOTIONAL * par_paths / (hedge["dividend_points_per_10bp"] * risk.DIVIDEND_FUTURE_POINT_VALUE)
    points_at_inception = dividend_points_by_year(market, edges)
    change = points_at_inception * (np.asarray(div["scale_by_year"]) - 1.0)
    leg = -(v_div - v0) * NOTIONAL
    delta_hedged = -(v_full - v0) * NOTIONAL + 0.5 * (v_up - v_dn) * NOTIONAL * (move / 0.01)
    strips = {"full_strip": dividend_strip_pnl(contracts, change, 1), "ex_current_year": dividend_strip_pnl(contracts, change, 2)}
    est = {
        "dividend_leg": estimate(leg, MC),
        **{f"dividend_hedge_pnl_{k}": estimate(v, MC) for k, v in strips.items()},
        **{f"dividend_leg_net_of_{k}": estimate(leg + v, MC) for k, v in strips.items()},
        **{f"delta_and_dividend_hedged_{k}": estimate(delta_hedged + v, MC) for k, v in strips.items()},
    }
    flat = {
        "dividend_leg_eur": est["dividend_leg"][0],
        "dividend_leg_stderr": est["dividend_leg"][1],
        "dividend_hedge_pnl_full_strip": est["dividend_hedge_pnl_full_strip"][0],
        "dividend_hedge_pnl_full_strip_stderr": est["dividend_hedge_pnl_full_strip"][1],
        "dividend_hedge_pnl_ex_current_year": est["dividend_hedge_pnl_ex_current_year"][0],
        "dividend_hedge_pnl_ex_current_year_stderr": est["dividend_hedge_pnl_ex_current_year"][1],
    }
    for k in strips:
        for name in (f"dividend_leg_net_of_{k}", f"delta_and_dividend_hedged_{k}"):
            flat[f"{name}_eur"], flat[f"{name}_stderr"] = est[name]
    # the same strip when its dividend points also follow the spot move (points proportional to the spot at constant yield, the convention of
    # the note repricing, whose forwards are scaled by 1 + move): D_k x ((1 + move) x scale_k - 1); the FESX count of hedges_per_10m covers the note only
    change_spot = points_at_inception * ((1.0 + move) * np.asarray(div["scale_by_year"]) - 1.0)
    strips_spot = {"full_strip": dividend_strip_pnl(contracts, change_spot, 1), "ex_current_year": dividend_strip_pnl(contracts, change_spot, 2)}
    with_spot: dict = {
        "points_change_by_year": change_spot.tolist(),
        "points_change_full_strip": float(change_spot.sum()),
        "points_change_ex_current_year": float(change_spot[1:].sum()),
    }
    for k, v in strips_spot.items():
        with_spot[f"dividend_hedge_pnl_{k}_eur"], with_spot[f"dividend_hedge_pnl_{k}_stderr"] = estimate(v, MC)
        with_spot[f"delta_and_dividend_hedged_{k}_eur"], with_spot[f"delta_and_dividend_hedged_{k}_stderr"] = estimate(delta_hedged + v, MC)
    with_spot["reading"] = (
        "the strip valued with the spot move as well: each year's dividend points move by D_k x ((1 + spot_move) x scale_k - 1), as the forwards of the note repricing do "
        "(constant yield under the spot move), so the strip also earns on the fall of the spot; delta_and_dividend_hedged_* here add it to the note hedged with the FESX "
        "count of hedges_per_10m, which is sized on the note alone. Neither convention is what dividend futures did in 2020 (not measured here)"
    )
    contracts_mean = float(contracts.mean())
    n_exp = len(div["scale_by_year"])
    realised = realised_dividends_by_year(inputs["points"], cut.year - 1)
    base_pts = realised.get(str(COVID_2020["dividend_base_year"]))
    result = {
        "computed": True,
        "inputs": {
            "spot": {**spot, "source": "data/processed/sx5e_history.csv"},
            "vol": {
                "source": "data/processed/vstoxx_term_structure.csv",
                "dates": [spot["peak_date"], spot["trough_date"]],
                "shift_by_tenor": rows,
                "shift_at_5y_vol_points": 100.0 * float(shift(5.0)),
                "extrapolation": "linear in expiry between the nominal sub-index tenors, flat beyond the longest (V6I8, 24 months): the 5y of the note takes that change; the same at every strike of an expiry",
                "one_month_rule": dict(ONE_MONTH_EXPIRY_RULE),
                "quotes": diag,
                "refit": refit_summary(m_term),
                "short_end_check": short_end_check(vstoxx[vstoxx.index <= cut], rows, [spot["peak_date"], spot["trough_date"]]),
            },
            "dividend": {
                **div,
                "source": "data/processed/sx5e_dividend_points.csv",
                "realised_points_by_year": realised,
                "realised_vs_base_year": {y: (v / base_pts - 1.0 if base_pts else None) for y, v in realised.items()},
                "realised_context": "measured for context only; the decay of the shock after year 1 is not fitted to these values",
                "implied_dividend_points_by_year_at_inception": points_at_inception.tolist(),
                "points_change_by_year_at_constant_spot": change.tolist(),
                "year_convention": "year k is the k-th twelve months after the shock date (the observation grid of the note); the current year is year 1, the first dividend season after the shock",
            },
        },
        "definition": None,
        **out,
        "note_price": float(price),
        "note_price_stderr": float(price_se),
        **scenario_forwards(market, m_full, move, 5.0),
        "shift_at_5y_vol_points": 100.0 * float(shift(5.0)),
        **flat,
        "dividend_hedge": {
            "instrument": "index dividend futures, EUR 100 per dividend point, the strip of hedges_per_10m.dividend: the same contracts on each of the five annual expiries",
            "contracts_per_expiry": contracts_mean,
            "contracts_per_expiry_published": hedge["contracts_per_year"],
            "contracts_per_expiry_pathwise_minus_published": contracts_mean - hedge["contracts_per_year"],
            "contracts_full_strip": contracts_mean * n_exp,
            "contracts_ex_current_year": contracts_mean * (n_exp - 1),
            "points_change_full_strip": float(change.sum()),
            "points_change_ex_current_year": float(change[1:].sum()),
            "convention": "first order, as the hedge sizing: under the dividend cut alone (constant spot, the shock of dividend_leg_eur) the change of year k's dividend points is spot x (change of the implied "
            "yield integral over year k) = D_k x (scale_k - 1) with D_k = spot x (Q(t_k) - Q(t_{k-1})) at the pre-shock spot. dividend_hedge_pnl_* and delta_and_dividend_hedged_* use that change: "
            "the move of the futures with the spot is left out, which matches, up to a cross term, a book whose FESX hedge also offsets the strip's own delta (the FESX count of hedges_per_10m is "
            "sized on the note alone); with_spot_move values the strip with the spot move as well. The strip without the current year is the same contracts on years 2 to 5: the variant of a desk that "
            "leaves the current dividend year unhedged",
            "with_spot_move": with_spot,
        },
        "attribution": attribution,
    }
    result["definition"] = covid_definition(result)
    full, ex1 = flat["dividend_hedge_pnl_full_strip"], flat["dividend_hedge_pnl_ex_current_year"]
    leg_eur = flat["dividend_leg_eur"]
    result["reading"] = (
        f"bank P&L unhedged {out['unhedged_eur']:+,.0f} +/- {out['unhedged_stderr']:,.0f} EUR, delta-hedged {out['delta_hedged_eur']:+,.0f} +/- {out['delta_hedged_stderr']:,.0f} EUR per EUR 10m, "
        f"instantaneous repricing at inception; attribution of the unhedged P&L: spot {attribution['spot']['eur']:+,.0f}, vol {attribution['vol']['eur']:+,.0f}, dividend {attribution['dividend']['eur']:+,.0f}, "
        f"cross {attribution['cross']['eur']:+,.0f} EUR. The dividend leg alone is {leg_eur:+,.0f} +/- {flat['dividend_leg_stderr']:,.0f} EUR "
        f"(the dividend cut {'costs' if leg_eur < 0 else 'earns'} the bank that much: it is {'long' if contracts_mean < 0 else 'short'} dividends through the note it is short); the strip of {abs(contracts_mean):.2f} dividend futures "
        f"{'sold' if contracts_mean < 0 else 'bought'} on each of the {n_exp} expiries earns {full:+,.0f} +/- {flat['dividend_hedge_pnl_full_strip_stderr']:,.0f} EUR, {ex1:+,.0f} +/- {flat['dividend_hedge_pnl_ex_current_year_stderr']:,.0f} EUR "
        f"without the current year, under the dividend cut alone, leaving the leg at {flat['dividend_leg_net_of_full_strip_eur']:+,.0f} and {flat['dividend_leg_net_of_ex_current_year_eur']:+,.0f} EUR; "
        f"with the spot move as well (dividend_hedge.with_spot_move) the strip earns {with_spot['dividend_hedge_pnl_full_strip_eur']:+,.0f} +/- {with_spot['dividend_hedge_pnl_full_strip_stderr']:,.0f} "
        f"and {with_spot['dividend_hedge_pnl_ex_current_year_eur']:+,.0f} +/- {with_spot['dividend_hedge_pnl_ex_current_year_stderr']:,.0f} EUR. "
        "Not in this repricing: rehedging through the gap, funding and basis, the path (scenarios.not_captured)."
    )
    log("2020-like scenario done")
    return result


def scenarios(market, spec: AutocallSpec, paths: dict, vstoxx: pd.DataFrame | None = None, covid_context: dict | None = None) -> dict:
    """Instantaneous scenario P&L: the spot-vol grid, the 2008-like scenarios (with attribution) and the 2020-like scenario.

    Without `covid_context` (SX5E closes and dividend points, or why they are unavailable, plus the dividend hedge inputs) the
    2020-like scenario is not computed and says why.
    """
    v0, v_up, v_dn = paths["base"], paths["spot_up"], paths["spot_down"]
    table, refits = [], {}
    for vol in SCENARIO_VOL:
        m = market if vol == 0.0 else vol_market(market, vol)
        if vol != 0.0:
            refits[f"{100 * vol:+.0f}vp"] = refit_summary(m)
        for s in SCENARIO_SPOT:
            v = simulate_values(m, spec, 1.0 + s)
            row = scenario_pnl(v0, v, v_up, v_dn, s, MC)
            price, price_se = estimate(v, MC)
            row.update(vol_move_vol_points=100 * vol, note_price=float(price), note_price_stderr=float(price_se))
            table.append(row)
        log(f"scenario vol {100 * vol:+.0f} vp done")
    # 2008-like: spot -40%, vols +25 points (refit), dividend yield scaled by 0.7 (forward up, smile follows the forward)
    m_vol = vol_market(market, CRISIS_2008["vol"])
    refits[f"{100 * CRISIS_2008['vol']:+.0f}vp"] = refit_summary(m_vol)
    m_crisis = dividend_scaled_market(m_vol, CRISIS_2008["dividend_scale"])
    v = simulate_values(m_crisis, spec, 1.0 + CRISIS_2008["spot"])
    crisis = scenario_pnl(v0, v, v_up, v_dn, CRISIS_2008["spot"], MC)
    price, price_se = estimate(v, MC)
    crisis.update(
        vol_move_vol_points=100 * CRISIS_2008["vol"],
        dividend_scale=CRISIS_2008["dividend_scale"],
        note_price=float(price),
        note_price_stderr=float(price_se),
        **scenario_forwards(market, m_crisis, CRISIS_2008["spot"], 5.0),  # after the -40%: (1 + move) * m_crisis.fwd, as simulated
    )
    log("2008-like scenario done")
    # attribution on the same paths: each shock alone (spot and dividend are shared with the term-structured variant)
    v_spot_only = simulate_values(market, spec, 1.0 + CRISIS_2008["spot"])
    v_div_only = simulate_values(dividend_scaled_market(market, CRISIS_2008["dividend_scale"]), spec, 1.0)
    v_vol_only = simulate_values(m_vol, spec, 1.0)
    crisis["attribution"] = {
        **pnl_attribution(v0, v, v_spot_only, v_vol_only, v_div_only, v_up, v_dn, CRISIS_2008["spot"], MC),
        "definition": attribution_definition(
            f"{100 * CRISIS_2008['spot']:+.0f}%, forwards scaled with the spot", f"every quoted implied vol {100 * CRISIS_2008['vol']:+.0f} vol points, surface refitted", f"implied yield x{CRISIS_2008['dividend_scale']:g}"
        ),
    }
    log("2008-like attribution done")
    term = crisis_term_structure(market, spec, paths, vstoxx, v, crisis, components={"spot": v_spot_only, "dividend": v_div_only})
    if not term["computed"]:
        log(f"2008 term-structured scenario not computed: {term['reason']}")
    covid = covid_scenario(market, spec, paths, vstoxx, covid_context)
    if not covid["computed"]:
        log(f"2020-like scenario not computed: {covid['reason']}")
    grid = {
        "spot_moves": list(SCENARIO_SPOT),
        "vol_moves_vol_points": [100 * v for v in SCENARIO_VOL],
        "delta_hedged_eur_per_10m": [[r["delta_hedged_eur"] for r in table if r["vol_move_vol_points"] == 100 * v] for v in SCENARIO_VOL],
        "delta_hedged_stderr": [[r["delta_hedged_stderr"] for r in table if r["vol_move_vol_points"] == 100 * v] for v in SCENARIO_VOL],
        "unhedged_eur_per_10m": [[r["unhedged_eur"] for r in table if r["vol_move_vol_points"] == 100 * v] for v in SCENARIO_VOL],
        "unhedged_stderr": [[r["unhedged_stderr"] for r in table if r["vol_move_vol_points"] == 100 * v] for v in SCENARIO_VOL],
    }
    return {
        "convention": "Instantaneous repricing at inception under local vol: spot moved with the barriers at the original fixing (y0 = 1 + move, sticky strike), "
        "quoted implied vols shifted in parallel and the surface refitted, hedge = index futures sized on the inception delta (EUR 10 per point, one for one with the spot). "
        "P&L in EUR per EUR 10m of notes sold, bank short the note; standard errors from the paired path differences (common random numbers).",
        "not_captured": "An instantaneous jump: no path between inception and the scenario, so no rehedging P&L (the gamma of the book changes sign near the "
        "protection barrier as maturity approaches, which is where autocall books lost money in 2008 through dynamic hedging), no funding or counterparty "
        "effects, no bid-offer on the hedges, and the vol shift of the grid and of crisis_2008_like is parallel (a crash steepens the skew and inverts the term structure: "
        "crisis_2008_term_structure applies the 2008 VSTOXX term-structure change, still the same at every strike). covid_2020_like is also one instantaneous repricing at inception, "
        "of one note struck before the shock, under the measured 2020 spot, vol and dividend shocks. It leaves out what the 2020 losses of issuers are commonly attributed to (not measured "
        "or sourced here): rehedging through the March gap (the path), the dividend exposure accumulated by a book of seasoned notes rather than one new note, the dividend hedges a desk "
        "actually held, funding and basis. Its dividend leg is the note repriced under the dividend cut alone; the decay of that cut after year 1 is an assumption; the dividend futures P&L "
        "is first order (spot x the change of the implied yield, as the hedge sizing) on the strip of hedges_per_10m, not on what a desk held, at constant spot (dividend_hedge.with_spot_move "
        "adds the move of the futures with the spot); the year-1 cut is applied to a full year of dividends at inception (a 2020 issue struck before the season); the VSTOXX sub-indices sit "
        f"at their nominal tenors except the 1-month point, which follows the expiry rule (risk.ONE_MONTH_EXPIRY_RULE: {ONE_MONTH_EXPIRY_RULE['replacement']} in place of "
        f"{ONE_MONTH_EXPIRY_RULE['sub_index']} within {ONE_MONTH_EXPIRY_RULE['max_target_business_days']} TARGET business days of the first OESX expiry; "
        "inputs.vol.short_end_check); the longer sub-indices keep their nominal tenor whatever the days left to their own expiry. The attributions (spot, vol, dividend, cross) "
        "split the instantaneous P&L only.",
        "table": table,
        "grid": grid,
        "crisis_2008_like": {
            "definition": crisis_definition(CRISIS_2008),
            **crisis,
        },
        "crisis_2008_term_structure": term,
        "covid_2020_like": covid,
        "refits": refits,
    }


# Figures
def signed(v: float, fmt: str = "{:+.0f}") -> str:
    """Tick text with a sign and a real minus; zero without a sign."""
    text = fmt.format(v)
    return "0" if float(text) == 0 else text.replace("-", "−")


def fig_profile(prof: dict, key: str, se_key: str, ylabel: str, name: str, markers: dict) -> None:
    fig, ax = plt.subplots(figsize=ONE_COL)
    colors = {"reference": INDIGO, "barrier_50": ROSE, "no_autocall": GREEN}
    labels = {"reference": "Reference", "barrier_50": "Barrier 50%", "no_autocall": "No autocall"}
    x = 100 * np.asarray(prof["reference"]["spot_levels"])
    ax.axhline(0.0, color=GREY, linewidth=0.5)
    for lvl, text in markers.items():
        ax.axvline(100 * lvl, color=GREY, linewidth=0.6, linestyle=":")
        ax.text(100 * lvl, 1.01, text, transform=ax.get_xaxis_transform(), fontsize=6.5, color=GREY, ha="center", va="bottom")
    for k in ("reference", "barrier_50", "no_autocall"):
        y, se = np.asarray(prof[k][key]) / 1e3, np.asarray(prof[k][se_key]) / 1e3
        ax.errorbar(x, y, yerr=se, fmt="none", ecolor=colors[k], elinewidth=0.5)
        ax.plot(x, y, color=colors[k], marker="o", label=labels[k])
    ax.set_xlabel("Spot (% of initial fixing)")
    ax.set_ylabel(ylabel)
    label_lines(ax, pad=5.0, fontsize=7)
    save(fig, name)


def fig_vega_buckets(vb: dict, name: str) -> None:
    rows = vb["buckets"]
    labels = [f"{r['bucket_years'][0]:g} to {r['bucket_years'][1]:g}y" for r in rows]
    y = np.array([r["central"]["bank_eur_per_10m"] for r in rows]) / 1e3
    se = np.array([r["central"]["bank_stderr_eur_per_10m"] for r in rows]) / 1e3
    par = vb["parallel"]["bank_eur_per_10m"] / 1e3
    par_se = vb["parallel"]["bank_stderr_eur_per_10m"] / 1e3
    tot = vb["sum_of_buckets_central"]["bank_eur_per_10m"] / 1e3
    fig, ax = plt.subplots(figsize=ONE_COL)
    x = np.arange(len(rows))
    ax.bar(x, y, width=0.6, color=INDIGO, yerr=se, error_kw={"elinewidth": 0.5, "ecolor": INK})
    for xi, yi, si in zip(x, y, se):
        ax.annotate(f"{yi:.1f}".replace("-", "\u2212"), (xi, max(yi + si, 0.0)), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7)
    ax.axhline(0.0, color=GREY, linewidth=0.5)
    ax.axhspan(par - par_se, par + par_se, color=ROSE, alpha=0.2, linewidth=0)
    ax.axhline(par, color=ROSE, linewidth=1.0)
    ax.axhline(tot, color=INK, linewidth=0.8, linestyle="--")
    ax.set_ylim(min(0.0, float(y.min())) * 1.3, max(par, tot, float(y.max())) * 1.15)
    side = ax.get_yaxis_transform()
    (lo, lo_text, lo_col), (hi, hi_text, hi_col) = sorted([(par, f"parallel {par:.1f}", ROSE), (tot, f"sum of buckets {tot:.1f}", INK)])
    ax.annotate(hi_text, (0.99, hi), xycoords=side, xytext=(0, 2), textcoords="offset points", ha="right", va="bottom", fontsize=7, color=hi_col)
    fig.canvas.draw()
    gap_pt = (ax.transData.transform((0, hi))[1] - ax.transData.transform((0, lo))[1]) * 72.0 / fig.dpi
    if gap_pt < 12.0:
        # the two lines nearly coincide: both labels above them, the lower line's on the left
        ax.annotate(lo_text, (0.01, hi), xycoords=side, xytext=(0, 2), textcoords="offset points", ha="left", va="bottom", fontsize=7, color=lo_col)
    else:
        ax.annotate(lo_text, (0.99, lo), xycoords=side, xytext=(0, -2), textcoords="offset points", ha="right", va="top", fontsize=7, color=lo_col)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Expiry bucket")
    ax.set_ylabel("Vega (kEUR per vol pt)")
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    save(fig, name)


def fig_scenarios(sc: dict, name: str) -> None:
    g = sc["grid"]
    z = np.asarray(g["delta_hedged_eur_per_10m"]) / 1e3
    vmax = float(np.abs(z).max())
    fig, ax = plt.subplots(figsize=ONE_COL)
    # reversed so that a loss of the bank is wine
    cmap, norm = plt.get_cmap(CMAP_DIV).reversed(), TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    im = ax.imshow(z, cmap=cmap, norm=norm, aspect="auto", origin="lower")
    ax.set_xticks(range(len(g["spot_moves"])), [signed(100 * s) for s in g["spot_moves"]])
    ax.set_yticks(range(len(g["vol_moves_vol_points"])), [signed(v) for v in g["vol_moves_vol_points"]])
    ax.tick_params(which="minor", bottom=False, top=False, left=False, right=False)
    ax.grid(False)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ax.text(j, i, f"{z[i, j]:,.0f}".replace("-", "−"), ha="center", va="center", fontsize=6.5, color=ink_on(cmap(norm(z[i, j]))))
    ax.set_xlabel("Spot move (%)")
    ax.set_ylabel("Vol shift (vol pts)")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("P&L (kEUR per EUR 10m)")
    cb.ax.minorticks_off()
    save(fig, name)


def attribution_assumptions(sc: dict) -> list[str]:
    out = [
        "Crisis attribution (scenarios.crisis_2008_like, crisis_2008_term_structure, covid_2020_like): the unhedged P&L of the full scenario against each shock repriced alone on the same paths "
        "(spot at inception vol and dividends, vol at inception spot and dividends, dividend at inception spot and vol); the cross term is the residual, so the components add up to the total exactly "
        "(rounding, attribution.sum_minus_total_eur) and every component has the paired standard error of its path-wise vector. It splits an instantaneous repricing; it is not a P&L explain of a path."
    ]
    c = sc.get("covid_2020_like") or {}
    if not c.get("computed"):
        return out + [f"covid_2020_like not computed: {c.get('reason', 'absent')}. No 2020-like number is quoted."]
    dv = c["inputs"]["dividend"]
    return out + [
        f"covid_2020_like: {c['definition']}. The spot move, the VSTOXX shifts and the year-1 dividend shock are measured from the processed files when the scenario is built; the only assumed number is the decay "
        f"of the dividend shock after year 1 ({dv['decay_per_year']:g} per year, decay_is_assumption), not fitted to the realised years listed next to it for context (inputs.dividend.realised_points_by_year). "
        "The dividend futures strip is that of hedges_per_10m (contracts of the parallel dividend bump, path-wise, on each of the five annual expiries, EUR 100 per point), valued at first order on the change "
        "of each year's dividend points (spot x change of the implied yield) under the dividend cut alone, at constant spot (dividend_hedge.with_spot_move adds the move of the futures with the spot); "
        "'without the current year' drops the first expiry (the first dividend season after the shock), the variant of a desk that leaves it unhedged. "
        "Instantaneous repricing at inception: rehedging through the gap, funding and basis are not in it (scenarios.not_captured)."
    ]


def fig_attribution(sc: dict, name: str) -> None:
    vp = (sc.get("crisis_2008_like") or {}).get("vol_move_vol_points")
    scenarios_ = [
        ("crisis_2008_like", f"2008\n{signed(vp)} vp" if vp is not None else "2008\nflat shift"),
        ("crisis_2008_term_structure", "2008\nVSTOXX"),
        ("covid_2020_like", "2020\nVSTOXX"),
    ]
    rows = [(label, sc[key]["attribution"]) for key, label in scenarios_ if (sc.get(key) or {}).get("computed", True) and "attribution" in (sc.get(key) or {})]
    # one colour per shock; the dividend colour is reused for the dividend leg on the right
    comps = [("spot", INDIGO, "Spot"), ("vol", ROSE, "Vol"), ("dividend", GREEN, "Dividend"), ("cross", SAND, "Cross"), ("total", GREY, "Total")]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=TWO_COL, gridspec_kw={"width_ratios": [1.3, 1]})
    w = 0.16
    x = np.arange(len(rows))
    for j, (key, color, label) in enumerate(comps):
        y = np.array([a[key]["eur"] for _, a in rows]) / 1e3
        e = np.array([a[key]["stderr"] for _, a in rows]) / 1e3
        ax.bar(x + (j - 2) * w, y, width=w - 0.01, color=color, yerr=e, error_kw={"elinewidth": 0.5, "ecolor": INK}, label=label)
    ax.axhline(0.0, color=GREY, linewidth=0.5)
    ax.set_xticks(x, [label for label, _ in rows])
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_ylabel("Unhedged P&L (kEUR per EUR 10m)")
    ax.legend(loc="upper center", ncol=len(comps), fontsize="small", handlelength=0.8, handletextpad=0.4, columnspacing=0.8)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.2)
    c = sc.get("covid_2020_like") or {}
    if c.get("computed"):
        items = [
            ("dividend_leg", "Div.\nleg", GREEN),
            ("dividend_hedge_pnl_full_strip", "Full\nstrip", CYAN),
            ("dividend_hedge_pnl_ex_current_year", "Strip,\nex yr 1", CYAN),
            ("dividend_leg_net_of_full_strip", "Net,\nfull", GREY),
            ("dividend_leg_net_of_ex_current_year", "Net,\nex yr 1", GREY),
        ]
        vals = [c[f"{k}_eur"] if f"{k}_eur" in c else c[k] for k, _, _ in items]
        ses = [c[f"{k}_stderr"] for k, _, _ in items]
        ax2.bar(range(len(items)), np.array(vals) / 1e3, width=0.6, color=[col for _, _, col in items], yerr=np.array(ses) / 1e3, error_kw={"elinewidth": 0.5, "ecolor": INK})
        ax2.axhline(0.0, color=GREY, linewidth=0.5)
        ax2.set_xticks(range(len(items)), [label for _, label, _ in items])
        ax2.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax2.set_title("2020: dividend leg and futures")
        ax2.set_ylabel("P&L (kEUR per EUR 10m)")
    else:
        ax2.text(0.5, 0.5, "2020 scenario not computed", ha="center", va="center", fontsize=8, color=GREY, transform=ax2.transAxes)
        ax2.set_axis_off()
    fig.tight_layout()
    save(fig, name)


PROFILE_MARKERS = {1.0: "trigger", 0.8: "coupon", 0.6: "protection"}


def draw_figures(prof: dict, vb: dict, sc: dict) -> None:
    fig_profile(prof, "bank_vega_eur_per_vol_point", "bank_vega_stderr", "Vega (kEUR per vol pt)", "risk_vega_profile.png", PROFILE_MARKERS)
    fig_profile(prof, "bank_delta_eur_per_1pct", "bank_delta_stderr", "Delta (kEUR per 1% of spot)", "risk_delta_profile.png", PROFILE_MARKERS)
    fig_vega_buckets(vb, "risk_vega_buckets.png")
    fig_scenarios(sc, "risk_scenario_pnl.png")
    fig_attribution(sc, "risk_crisis_attribution.png")


# Main
def main() -> None:
    market = load_market()
    coupon, coupon_se, coupon_source = resolve_coupon(market)
    spec = BASE_SPEC.with_(coupon_rate=coupon)
    log(f"coupon {coupon:.5f} ({coupon_source})")

    note, hedges, v_base, par_paths = inception_exposures(market, spec)
    log(f"note delta {note['delta']['note_per_unit_notional']:+.5f} vega {note['vega']['note_per_unit_notional']:+.5f} rho {note['rho_sticky_moneyness']['note_per_unit_notional']:+.5f} "
        f"div {note['dividend_sticky_moneyness']['note_per_unit_notional']:+.5f} theta_1w {note['theta_1w']['note_per_unit_notional']:+.6f} +/- {note['theta_1w']['note_stderr']:.6f}")
    cross = cross_check_pricing_json(note, market.valuation_date.isoformat(), float(market.spot), float(spec.coupon_rate))
    if cross.get("comparable", True) is False:
        log(f"cross-check vs pricing.json: not comparable ({cross['reason']})")
    else:
        log(f"cross-check vs pricing.json: same signs {cross['all_same_sign']}, max |z| {cross['max_abs_z']:.2f}")

    # contrast notes priced at the same target: their own coupon solved on the base paths
    base_perf = timed("simulate", note_paths, market, spec, 1.0, MC)
    contrast, contrast_coupons = {}, {}
    for name, s in (("barrier_50", spec.with_(protection_barrier=0.50)), ("no_autocall", spec.with_(autocall_trigger=np.inf))):
        out = price_paths(base_perf, market, s, mc=MC)
        contrast[name] = s.with_(coupon_rate=out["coupon"])
        contrast_coupons[name] = {"coupon": out["coupon"], "coupon_stderr": out["coupon_stderr"], "expected_life_years": out["expected_life_years"]}
        log(f"{name}: coupon {out['coupon']:.5f} +/- {out['coupon_stderr']:.5f}")
    specs = {"reference": spec, **contrast}
    prof, paths = profiles(market, specs)
    # consistency: the y0 = 1 point of the profile uses the same paths and markets as pricer.greeks
    i1 = SPOT_LEVELS.index(1.00)
    checks = {
        "profile_delta_at_100_minus_greeks": prof["reference"]["delta"][i1] - note["delta"]["note_per_unit_notional"],
        "profile_vega_at_100_minus_greeks": prof["reference"]["vega"][i1] - note["vega"]["note_per_unit_notional"],
        "profile_price_at_100_minus_greeks": prof["reference"]["price"][i1] - note["price"],
        "max_abs_profile_base_paths_minus_inception_paths": float(np.abs(paths["base"] - v_base).max()),
    }
    checks["same_paths_and_refits_to_1e-12"] = bool(all(abs(v) < 1e-12 for v in checks.values()))
    if not checks["same_paths_and_refits_to_1e-12"]:
        log(f"WARNING: profile at 100% does not reproduce pricer.greeks exactly: {checks}")
    vega_text = vega_sign_explanation(prof["reference"], spec, prof["no_autocall"])
    log(f"vega sign changes (reference): {vega_text['sign_changes'] or 'none on the grid'}; peak at {vega_text['peak_spot_level']:.2f}")

    vb = vega_buckets(market, spec, paths, note["vega"])
    wo = worst_of_block(market, spec)
    log(f"worst-of corr +0.05: bank {wo['correlation_per_plus_0_05_parallel']['bank_eur']:,.0f} +/- {wo['correlation_per_plus_0_05_parallel']['bank_stderr']:,.0f}")
    covid_inputs, covid_why = load_covid_inputs(market.valuation_date)
    covid_context = {"inputs": covid_inputs, "why_not": covid_why, "par_paths": par_paths, "hedge": hedges["dividend"]["parallel_sticky_moneyness"]}
    sc = scenarios(market, spec, paths, load_vstoxx(), covid_context)

    draw_figures(prof, vb, sc)

    runtime = time.perf_counter() - T_START
    assumptions = [
        "Sign convention: the bank is short the note; every bank exposure is minus the note sensitivity times EUR 10m of notional (autocall.analysis.risk.bank_exposure). "
        "Positive bank delta/vega = the bank gains when spot/vols rise. Hedge sizes are what the bank buys (> 0) or sells (< 0).",
        f"Coupon {coupon:.5f}: {coupon_source}" + (f" (standard error {coupon_se:.5f})." if coupon_se is not None else "."),
        f"Model local_vol on the market of {market.valuation_date.isoformat()} (spot {market.spot}); Monte Carlo n_paths {MC['n_paths']}, steps_per_year {MC['steps_per_year']}, "
        f"seed {MC['seed']}, antithetic {MC['antithetic']}, batch size autocall.mc.DEFAULT_BATCH_SIZE; bumped runs share the paths (common random numbers) and "
        "standard errors are those of the paired path differences. The worst-of block uses multi-asset Black-Scholes with exact sampling at the observation dates (no time steps).",
        "Spot bumps keep the barriers at the original fixing (y0 = 1 + h, sticky strike; the local vol is read at the same absolute level, so the vol surface is also "
        "fixed in strike); delta is per 1% of the current spot level, gamma per (1%)^2.",
        "Vol bumps shift every quoted implied vol and refit the svi_theta surface with the ridge BUMP_SHAPE_ANCHOR (MarketSnapshot.bumped); the local vol is re-tabulated. "
        "Bucketed vol bumps shift only the quotes whose expiry lies in the bucket and refit the same way; they are indicative because the parametric surface leaks across buckets (measured).",
        "Rate and dividend bumps are 10 bp of continuously compounded yield; under sticky moneyness the smile follows the forward (surface kept in k), under sticky strike the "
        "quotes keep strike and vol and the surface is refitted.",
        "Dividend by year: the yield shift is applied to ln F between t_{i-1} and t_i only (-d clip(T - t_{i-1}, 0, 1)); F stays continuous and the five buckets sum to the parallel shift for T <= 5. "
        "Sticky moneyness, no refit. The check against the parallel bump is path-wise.",
        f"Theta: trading-desk convention over {THETA_DT:.5f} years (5 trading days): observation dates moved to t_i - dt, spot, curves and local vol unchanged as functions of time to "
        "maturity (the smile is not rolled along its forward variance, which would be the model's own calendar decay). It bypasses the AutocallSpec date grid by calling the "
        "local-vol simulator directly on the shifted dates; same seed and batch size, so the normals are common with the inception run. theta_1w.discount_unwind is the "
        "part due to discounting the same rolled cash flows with DF(t_i - dt) instead of DF(t_i) (path-wise, paired standard error); theta_1w_net_of_discount_unwind is the rest "
        "(option decay and forward drift). A desk offsets the unwind with the carry of the issue proceeds, which this theta does not include.",
        f"Significance: every bank exposure carries z = value / standard error and significant = |z| >= {SIGNIFICANCE_Z:g} (autocall.analysis.risk.significance); a reading names "
        "a side (long / short) without qualification only when the exposure is significant.",
        "Hedge instruments: FESX index futures EUR 10 per index point, assumed to move one for one with the spot (front-month basis ignored); OESX options EUR 10 per index point; "
        "index dividend futures EUR 100 per dividend point (assumption), one annual expiry per year of the note; d(dividend points over T) = spot * T * dq, i.e. spot * dq per year "
        "(first order), so the parallel dividend exposure is hedged with the same number of contracts on each of the five annual expiries (a strip).",
        "Vega hedge: Black-76 vega of a 5y ATM-forward straddle read from the fitted surface at k = 0; the straddle offsets the parallel vega only, not the bucket or spot profile of the exposure.",
        f"Contrast notes (protection barrier 50%, no autocall) carry their own coupon solved at the same {100 * TARGET_PRICE:g}% target model value on the same base paths (pricer.price_paths), "
        "so the profiles compare structures with the same model value at issue, all issued at par.",
        f"Worst-of basket {', '.join(BASKET)}: multi-asset Black-Scholes with REALISED (not implied) vols and correlations of daily log returns over the last 5 calendar years of the Yahoo "
        f"closes (window last_5y: returns {wo['inputs']['realised_window_returns'][0]} to {wo['inputs']['realised_window_returns'][1]}, annualised with 252 days, the same numbers as sensitivity.json); "
        f"worst_of.full_sample_window repeats the block on every return of the file (from {wo['full_sample_window']['inputs']['realised_window_returns'][0]}), "
        "flat 5y parity-implied zero rate for every stock, the index's implied 5y continuous dividend yield for every stock (no single-stock data), discounting at the flat rate. "
        "Correlation bump: +/-0.05 on every pairwise correlation; vol bump: +/-1 vol point per stock; dividend bump: +/-10 bp on all three yields and on each yield alone. "
        "A desk would mark implied vols and an implied correlation above the realised one.",
        f"Scenarios are instantaneous repricings at inception (no time passes); the 2008-like dividend cut scales the implied continuous yield q(T) by {CRISIS_2008['dividend_scale']:g}, which includes repo. "
        "crisis_2008_term_structure replaces the parallel vol shift by the change of the VSTOXX sub-indices between "
        f"{CRISIS_2008_VSTOXX['pre'][0]}..{CRISIS_2008_VSTOXX['pre'][1]} and {CRISIS_2008_VSTOXX['stress'][0]}..{CRISIS_2008_VSTOXX['stress'][1]} (window means), linear between the nominal "
        "sub-index tenors and flat beyond 24 months, the same at every strike; without the VSTOXX file it is not computed. In it and in covid_2020_like, "
        f"{risk.one_month_rule_text(ONE_MONTH_EXPIRY_RULE)} (risk.ONE_MONTH_EXPIRY_RULE; the dates switched are in each scenario's 1-month row).",
        f"Wall-clock timings ({runtime:.0f} s in total) were measured on a shared machine (Apple M4) and are indicative only.",
        "Bumped surfaces are checked for static arbitrage on the dense default grid; a failed check (reported per refit) means a marginal violation of the penalty grid, not a pricing error: the local vol is clipped.",
        cross_check_assumption(cross),
        # earlier clauses keep their index (my notes cite assumptions 8, 11 and 16 by position): new clauses come last
        *attribution_assumptions(sc),
    ]
    metrics = {
        "generated_by": "scripts/run_risk.py",
        "generated_on": date.today().isoformat(),
        "assumptions": assumptions,
        "sign_convention": "bank exposure = -(note sensitivity) x EUR 10m; positive = the bank gains when the risk factor rises",
        "notional_eur": NOTIONAL,
        "coupon": {"value": coupon, "stderr": coupon_se, "source": coupon_source},
        "spec": spec_dict(spec),
        "contrast_coupons": contrast_coupons,
        "market": {
            "valuation_date": market.valuation_date.isoformat(),
            "spot": market.spot,
            "atm_forward_vol_5y": hedges["vega"]["implied_vol"],
            "forward_5y": hedges["vega"]["strike"],
            "df_5y": hedges["vega"]["discount_factor"],
            "zero_rate_5y": wo["inputs"]["rate_flat_5y_zero"],
            "implied_dividend_yield_5y": wo["inputs"]["dividend_yield_each_stock_index_implied_5y"],
        },
        "mc": {"model": "local_vol", **MC},
        "exposures_inception": note,
        "hedges_per_10m": hedges,
        "cross_check_pricing_json": cross,
        "profiles": {
            **prof,
            "convention": "per spot level y0 (barriers at the original fixing): price, delta per 1% of the current spot (sticky strike), vega per 1 vol point parallel (refit); "
            "bank values in EUR per EUR 10m; the same paths price the three notes",
            "vega_sign_explanation": vega_text["text"],
            "vega_sign_regions": vega_text["regions"],
            "vega_sign_changes_reference": vega_text["sign_changes"],
            "vega_peak_spot_level_reference": vega_text["peak_spot_level"],
            "vega_within_2se_of_zero_at_reference": vega_text["within_2se_of_zero_at"],
        },
        "vega_by_maturity_bucket": vb,
        "worst_of": wo,
        "scenarios": sc,
        "consistency_checks": checks,
        "timings_seconds": {**TIMINGS, "total": runtime},
        "figures": [
            "results/figures/risk_vega_profile.png",
            "results/figures/risk_delta_profile.png",
            "results/figures/risk_vega_buckets.png",
            "results/figures/risk_scenario_pnl.png",
            "results/figures/risk_crisis_attribution.png",
        ],
    }
    path = save_metrics("risk", metrics)
    log(f"bank per 10m: delta {note['delta']['bank_eur_per_10m']:,.0f} ({hedges['delta']['contracts']:+.1f} FESX), vega {note['vega']['bank_eur_per_10m']:,.0f} per vp "
        f"({hedges['vega']['index_units']:+,.0f} straddle units), div {note['dividend_sticky_moneyness']['bank_eur_per_10m']:,.0f} per 10bp "
        f"({hedges['dividend']['parallel_sticky_moneyness']['contracts_per_year']:+.2f} div futures per year)")
    log(f"wrote {path} in {runtime:.0f} s")


if __name__ == "__main__":
    main()
