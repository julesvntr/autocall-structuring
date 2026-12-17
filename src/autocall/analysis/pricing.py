"""Headline pricing of the reference note: quoted coupon, decomposition, skew effect, Greeks.

- Prices and cash flows are per unit of notional (0.98 = 98%), coupons per annum as a fraction of
  notional, time in years (ACT/365). Cash flows are paid on the observation dates.
- Monte Carlo numbers are {"value": v, "stderr": se}; the standard error accounts for the antithetic pairing.
- The printed coupon is the solved coupon rounded down to 5 bp, so the issuer keeps the target margin.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from autocall.analysis.config import BASE_SPEC, REFERENCE_MC, TARGET_PRICE
from autocall.analysis.pricer import (
    DEFAULT_BUMPS,
    PricingSettings,
    atm_forward_vol,
    discount_factors,
    greeks,
    mc_steps_per_year,
    price_paths,
    simulate_perf,
)
from autocall.backtest.history import target_closing_days
from autocall.market import MarketSnapshot
from autocall.mc import black_put
from autocall.product import AutocallSpec, cashflow_components, mc_estimate, path_values
from autocall.results import DATA_PROCESSED

# 4M paths bring the standard error of the solved coupon below 1 bp. Same seed and Euler grid as
# REFERENCE_MC: the time-step bias is in no standard error and on a coarser grid can move the
# coupon rounded down to 5 bp.
HEADLINE_MC = {**REFERENCE_MC, "n_paths": 4_000_000}
QUOTE_STEP_BP = 5.0
NOTIONAL_EUR = 10_000_000.0
FUNDING_SPREADS = (0.0, 0.0025, 0.0050, 0.0100)  # continuous, discounting only
SWEEP_SIGMAS = tuple(np.round(np.arange(0.10, 0.3001, 0.01), 4))
# Bracket of the implied flat vol: the sweep range first, widened geometrically on the side that misses,
# never beyond the hard range. Outside 1%-150% a flat vol says nothing about an index note.
FLAT_VOL_BRACKET_FACTOR = 1.5
FLAT_VOL_HARD_RANGE = (0.01, 1.5)
# Grid of the price-versus-coupon figure: linspace(0, 10%, 101), extended when a solved coupon falls outside.
COUPON_CURVE_GRID = (0.0, 0.10, 101)
QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
N_QUANTILE_BLOCKS = 20
STDERR_TARGET_BP = 1.0
# If the coupon standard error exceeds the target, the solve is repeated on the same seed with
# n (se / target)^2 * safety paths, rounded up to a multiple of PATH_QUANTUM, up to the cap.
MAX_HEADLINE_PATHS = 16_000_000
PATH_QUANTUM = 1_000_000
PATH_ESCALATION_SAFETY = 1.1
# The quoted coupon counts as resolved when it is at least 2 standard errors from the nearest 5 bp boundary.
ROUNDING_RESOLVED_Z = 2.0
# Weekly grid of the time-step cross-check, coarser than the headline grid; skipped if equal to it.
TIMESTEP_CHECK_STEPS = 52
# Extra seeds of the time-step cross-check, each paired across the two grids. They are disjoint from
# the seeds of the validation fit (REFERENCE_MC seed + steps_per_year).
TIMESTEP_EXTRA_SEEDS = (7, 123) + tuple(range(1001, 1011))
TIMESTEP_EXTRA_PATHS = 1_600_000


def static_view(spec: AutocallSpec) -> dict:
    """What the client is long and short, in words built from `spec`."""
    pct = lambda x: f"{100 * x:g}%"
    trig = spec.triggers()
    callable_obs = [i for i in range(spec.n_obs - 1) if np.isfinite(trig[i])]
    freq = {1: "annual", 2: "semi-annual", 4: "quarterly", 12: "monthly"}.get(spec.obs_per_year, f"{spec.obs_per_year}-per-year")
    b, k = pct(spec.protection_barrier), pct(spec.coupon_barrier)
    memory_leg = (
        [
            f"with memory, a path-dependent catch-up leg: at each observation where the index is at or above {k} of its initial level, the coupons "
            "missed since the last payment; the amount depends on the earlier observations, so no strip of European digitals replicates it "
            "(its value: validation.json static_replication.local_vol.memory)"
        ]
        if spec.memory
        else []
    )
    if callable_obs:
        first, last = callable_obs[0] + 1, callable_obs[-1] + 1
        same = np.all(trig[callable_obs] == trig[callable_obs[0]])
        trigger = pct(trig[callable_obs[0]]) if same else " / ".join(pct(trig[i]) for i in callable_obs)
        call_leg = (
            f"the early-redemption feature: at each observation from {first} to {last} (of {spec.n_obs}) the issuer redeems at par "
            f"if the index is at or above {trigger} of its initial level, which ends the remaining coupons and the put"
        )
        call_text = (
            f" The autocall adds a path dependence on top: at observations {first} to {last} the whole remaining package, coupons and put included, "
            f"is cancelled and replaced by par if the index is at or above {trigger} of its initial level, so the client is also short that knock-out."
        )
    else:
        call_leg, call_text = "no early-redemption feature", ""
    return {
        "client_long": [
            f"a zero-coupon bond paying 100% at maturity ({spec.maturity_years} years)",
            f"a strip of digital (cash-or-nothing) calls on the index struck at the {k} coupon barrier, one per {freq} observation, each paying the coupon of its own period",
            *memory_leg,
        ],
        "client_short": [
            f"a European down-and-in put struck at 100% with a {b} barrier observed at maturity only: it pays 1 - S_T/S_0 when S_T < {b} S_0 and nothing otherwise "
            f"(equivalently a {b}-strike put plus {pct(1.0 - spec.protection_barrier)} of a cash-or-nothing put at {b})",
            call_leg,
        ],
        "text": (
            f"Held to maturity (no early redemption){' and without its memory' if spec.memory else ''}, the note {'would be' if spec.memory else 'is'} exactly: long a zero-coupon bond, "
            f"long the {freq} coupon digitals at {k}, short a European down-and-in put struck at 100% with a {b} barrier."
            + (
                f" The memory adds a path-dependent leg: at each observation where the index is at or above {k} of its initial level it pays the coupons "
                "missed since the last payment, an amount that depends on the earlier observations and that no strip of European options replicates."
                if spec.memory
                else ""
            )
            + call_text
            + " The numeric check of the static replication against Black-Scholes closed forms (no autocall, no memory: validation.json "
            + (
                "static_replication.spec) and the value of the memory leg (static_replication.local_vol.memory) are in the validation section."
                if spec.memory
                else "static_replication.spec) is in the validation section."
            )
        ),
    }


EXPECTED_SIGNS = {
    "delta": (
        +1,
        "the coupon digitals gain value when the index rises and the capital-loss put the client is short loses value (a gain for the client); "
        "a higher index also makes early redemption at par plus coupon more likely; nothing in the structure is short the index outright",
    ),
    "gamma": (
        -1,
        "above the 100% trigger the package is replaced by par plus coupon, while below it the value keeps falling with the index: "
        "the value is capped above and not below, so it is concave around the trigger, hence short gamma",
    ),
    "vega": (
        -1,
        "mainly because the client is short the down-and-in put, which is worth more at a higher vol; the coupon digitals do not offset it",
    ),
    "rho": (
        0,
        "no sign predicted a priori: a rate rise lifts the forward (helps through the delta) and lowers the "
        "discount factors (hurts); the split is measured in rho_decomposition_sticky_moneyness",
    ),
    "dividend": (
        -1,
        "a higher dividend yield lowers the forward, hence the expected performance, while discounting is "
        "unchanged: with a positive delta the value falls",
    ),
}


def est(pair: tuple[float, float]) -> dict:
    return {"value": float(pair[0]), "stderr": float(pair[1])}


def round_down_coupon(coupon: float, step_bp: float = QUOTE_STEP_BP) -> float:
    """Largest multiple of `step_bp` basis points not above `coupon`; 1e-9 step absorbs float error (6.75% stays 6.75%)."""
    if coupon < 0.0:
        raise ValueError("coupon must be non-negative")
    if step_bp <= 0.0:
        raise ValueError("step_bp must be positive")
    bp = math.floor(coupon * 1e4 / step_bp + 1e-9) * step_bp
    return round(bp, 8) / 1e4


def rounding_stability(coupon_solved: float, coupon_quoted: float, stderr: float, step_bp: float = QUOTE_STEP_BP) -> dict:
    """Distance of the solved coupon to its two neighbouring grid points, in bp and standard errors."""
    below_bp = (coupon_solved - coupon_quoted) * 1e4
    above_bp = step_bp - below_bp
    z = min(below_bp, above_bp) / (stderr * 1e4)
    return {
        "distance_above_quoted_bp": float(below_bp),
        "distance_below_next_grid_point_bp": float(above_bp),
        "z_to_nearest_boundary": float(z),
        "resolution_threshold_z": ROUNDING_RESOLVED_Z,
        "resolved": bool(z >= ROUNDING_RESOLVED_Z),
    }


def escalated_paths(
    n_paths: int,
    stderr_bp: float,
    target_bp: float = STDERR_TARGET_BP,
    max_paths: int = MAX_HEADLINE_PATHS,
    quantum: int = PATH_QUANTUM,
    safety: float = PATH_ESCALATION_SAFETY,
) -> int:
    """Path count of the next attempt: n (se / target)^2 * safety, rounded up to `quantum`, within [n + quantum, max_paths]."""
    if n_paths < 1 or stderr_bp <= 0.0 or target_bp <= 0.0 or quantum < 1:
        raise ValueError("n_paths, stderr_bp, target_bp and quantum must be positive")
    wanted = math.ceil(n_paths * (stderr_bp / target_bp) ** 2 * safety / quantum) * quantum
    return int(min(max(wanted, n_paths + quantum), max_paths))


def _pairs(v: np.ndarray, antithetic: bool) -> np.ndarray:
    if not antithetic:
        return np.asarray(v, dtype=float)
    half = v.shape[0] // 2
    return 0.5 * (v[:half] + v[half:])


def ratio_estimate(num: np.ndarray, den: np.ndarray, antithetic: bool) -> tuple[float, float]:
    """E[num] / E[den] and its delta-method standard error (same paths)."""
    d = mc_estimate(den, antithetic)[0]
    r = mc_estimate(num, antithetic)[0] / d
    return r, mc_estimate((num - r * den) / d, antithetic)[1]


def leg_values(perf: np.ndarray, spec: AutocallSpec, df: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-path PV of the redemptions and of one unit of annual coupon: price = mean(red + c * ann)."""
    cf = cashflow_components(perf, spec)
    return cf.redemption @ df, (cf.coupon_units @ df) / spec.obs_per_year


def coupon_with_influence(red: np.ndarray, ann: np.ndarray, target: float, antithetic: bool) -> tuple[float, float, np.ndarray]:
    """Coupon solving mean(red + c * ann) = target, its standard error and the per-path influence.

    c = (target - A) / B and the influence of path p is -[(A_p - A) + c (B_p - B)] / B, so a difference of
    two coupons on the same paths has the standard error of the difference of influences.
    """
    a = mc_estimate(red, antithetic)[0]
    b = mc_estimate(ann, antithetic)[0]
    c = (target - a) / b
    influence = -((red - a) + c * (ann - b)) / b
    return float(c), mc_estimate(influence, antithetic)[1], influence


def price_curve(red: np.ndarray, ann: np.ndarray, coupons: np.ndarray, antithetic: bool) -> tuple[np.ndarray, np.ndarray]:
    """Price and standard error as functions of the coupon, using the covariance of the two legs."""
    r, b = _pairs(red, antithetic), _pairs(ann, antithetic)
    cov = np.cov(r, b, ddof=1)
    c = np.asarray(coupons, dtype=float)
    price = r.mean() + c * b.mean()
    se = np.sqrt((cov[0, 0] + 2.0 * c * cov[0, 1] + c**2 * cov[1, 1]) / r.size)
    return price, se


def block_quantiles(values: np.ndarray, mask: np.ndarray, qs: tuple[float, ...], antithetic: bool, n_blocks: int = N_QUANTILE_BLOCKS) -> tuple[np.ndarray, np.ndarray]:
    """Quantiles of `values[mask]` and standard errors from `n_blocks` independent blocks of pairs (a block keeps both paths of an antithetic pair)."""
    n = mask.size
    path = np.arange(n)
    pair = path % (n // 2) if antithetic else path
    width = n // 2 if antithetic else n
    block = pair * n_blocks // width
    v = np.asarray(values)[mask]
    b = block[mask]
    full = np.quantile(v, qs)
    per_block = np.array([np.quantile(v[b == k], qs) for k in range(n_blocks)])
    return full, per_block.std(axis=0, ddof=1) / math.sqrt(n_blocks)


def implied_flat_vol(coupon_of_sigma: Callable[[float], float], target_coupon: float, lo: float = 0.05, hi: float = 0.60, xtol: float = 1e-7) -> float:
    """Flat volatility whose coupon equals `target_coupon` (Brent). `coupon_of_sigma` must use common random numbers."""
    f_lo, f_hi = coupon_of_sigma(lo) - target_coupon, coupon_of_sigma(hi) - target_coupon
    if f_lo * f_hi > 0.0:
        raise ValueError(f"target coupon {target_coupon:.6f} is not bracketed by the coupons at sigma = {lo} and {hi}")
    return float(brentq(lambda s: coupon_of_sigma(s) - target_coupon, lo, hi, xtol=xtol))


def flat_vol_bracket(
    coupon_of_sigma: Callable[[float], float],
    target_coupon: float,
    lo: float,
    hi: float,
    factor: float = FLAT_VOL_BRACKET_FACTOR,
    bounds: tuple[float, float] = FLAT_VOL_HARD_RANGE,
) -> dict:
    """Bracket of the flat vol whose coupon equals `target_coupon`, for `implied_flat_vol`.

    `[lo, hi]` is kept if its end coupons bracket the target; otherwise the coupon is taken to rise with sigma
    and the missing side is widened by `factor` within `bounds`."""
    c_lo, c_hi = coupon_of_sigma(lo), coupon_of_sigma(hi)
    evaluated, widened = [float(lo), float(hi)], False
    while (c_lo - target_coupon) * (c_hi - target_coupon) > 0.0:
        if c_hi < target_coupon and hi < bounds[1]:
            lo, c_lo = hi, c_hi
            hi = float(bounds[1]) if hi * factor >= bounds[1] else round(hi * factor, 4)
            c_hi = coupon_of_sigma(hi)
            evaluated.append(float(hi))
        elif c_lo > target_coupon and lo > bounds[0]:
            hi, c_hi = lo, c_lo
            lo = float(bounds[0]) if lo / factor <= bounds[0] else round(lo / factor, 4)
            c_lo = coupon_of_sigma(lo)
            evaluated.append(float(lo))
        else:
            return {"lo": float(lo), "hi": float(hi), "bracketed": False, "widened": widened, "evaluated": evaluated}
        widened = True
    return {"lo": float(lo), "hi": float(hi), "bracketed": True, "widened": widened, "evaluated": evaluated}


def coupon_curve_grid(coupons, lo: float = COUPON_CURVE_GRID[0], hi: float = COUPON_CURVE_GRID[1], n: int = COUPON_CURVE_GRID[2]) -> np.ndarray:
    """linspace(lo, hi, n), extended on the same step to the whole percent two points beyond any coupon outside it."""
    c = [float(x) for x in coupons if math.isfinite(float(x))]
    if all(lo <= x <= hi for x in c):
        return np.linspace(lo, hi, n)
    step = (hi - lo) / (n - 1)
    new_lo = lo if min(c) >= lo else math.floor(100.0 * min(c)) / 100.0 - 0.02
    new_hi = hi if max(c) <= hi else math.ceil(100.0 * max(c)) / 100.0 + 0.02
    return np.linspace(new_lo, new_hi, int(round((new_hi - new_lo) / step)) + 1)


def pool_estimates(values, stderrs) -> dict:
    """Inverse-variance weighted mean of independent estimates, its standard error and the chi-square (dof = n - 1) of their dispersion."""
    v, s = np.asarray(values, dtype=float), np.asarray(stderrs, dtype=float)
    if v.size == 0 or v.shape != s.shape or np.any(s <= 0.0):
        raise ValueError("pool_estimates needs at least one estimate and positive standard errors")
    w = 1.0 / s**2
    mean = float(np.sum(w * v) / np.sum(w))
    return {
        "value": mean,
        "stderr": float(1.0 / math.sqrt(np.sum(w))),
        "chi2": float(np.sum(w * (v - mean) ** 2)),
        "dof": int(v.size - 1),
        "n_estimates": int(v.size),
    }


def timestep_reading(t: dict, step_bp: float = QUOTE_STEP_BP) -> str:
    """Text of the timestep_check block. Differences are stored as check grid minus headline grid."""
    head, chk = int(t["headline_steps_per_year"]), int(t["check_steps_per_year"])
    if head == chk:
        raise ValueError("a time-step cross-check needs two different grids")
    coarse, fine = sorted((head, chk))
    sign = 1.0 if chk == coarse else -1.0  # coarse minus fine = sign * (check minus headline)
    h, k, d = t["coupon_solved_headline"], t["coupon_solved_check"], t["difference_check_minus_headline_bp"]
    rows, pooled, head_pool = t["independent_seeds"], t["pooled_difference_check_minus_headline_bp"], t["pooled_coupon_solved_headline_grid"]
    text = (
        f"Same seed ({t['seed']}) and {t['n_paths']:,} paths on {chk} Euler steps per year, {'coarser' if chk == coarse else 'finer'} than the {head}-step headline grid: "
        f"the solved coupon is {100 * k['value']:.4f}% +- {1e4 * k['stderr']:.2f} bp, {d['value']:+.2f} +- {d['stderr']:.2f} bp from the headline "
        f"(standard error of the path-wise difference; {1e4 * math.hypot(h['stderr'], k['stderr']):.2f} bp if the two runs were independent). "
        f"Rounded down to {step_bp:g} bp the {chk}-step coupon would print {100 * t['coupon_quoted_on_check_grid']:.2f}% against {100 * t['coupon_quoted_headline']:.2f}% "
        f"on the {head}-step grid. "
    )
    if rows:
        diffs = [r["difference_check_minus_headline_bp"] for r in rows]
        if len(rows) <= 3:
            per_seed = ", ".join(f"{dd['value']:+.2f} +- {dd['stderr']:.2f} bp (seed {r['seed']})" for dd, r in zip(diffs, rows))
        else:
            se_lo, se_hi = min(dd["stderr"] for dd in diffs), max(dd["stderr"] for dd in diffs)
            per_seed = (
                f"differences from {min(dd['value'] for dd in diffs):+.2f} to {max(dd['value'] for dd in diffs):+.2f} bp, each with a standard error of "
                + (f"{se_lo:.2f}" if f"{se_lo:.2f}" == f"{se_hi:.2f}" else f"{se_lo:.2f} to {se_hi:.2f}")
                + f" bp (seeds {', '.join(str(r['seed']) for r in rows)}; independent_seeds)"
            )
        text += (
            f"The same comparison on {len(rows)} independent seed(s) with {rows[0]['n_paths']:,} paths gives {per_seed}"
            + f"; pooled with the headline seed (inverse-variance weights, {pooled['n_estimates']} estimates) {pooled['value']:+.2f} +- {pooled['stderr']:.2f} bp "
            f"(chi-square {pooled['chi2']:.1f} on {pooled['dof']} dof). Pooled over the same seeds the {head}-step coupon is {100 * head_pool['value']:.4f}% +- "
            f"{1e4 * head_pool['stderr']:.2f} bp, which prints {100 * head_pool['coupon_quoted']:.2f}%. "
        )
    text += (
        f"Up to Monte Carlo noise, the {coarse}-step coupon minus the {fine}-step coupon, {sign * pooled['value']:+.2f} +- {pooled['stderr']:.2f} bp "
        f"({'pooled over the seeds' if rows else 'headline seed'}), is the log-Euler time-step bias of the {coarse}-step grid relative to the {fine}-step grid: "
        f"what the move from {coarse} to {fine} steps per year buys. The {fine}-step grid keeps a bias of its own, which this check does not measure; "
        "its dt -> 0 extrapolation is in results/metrics/validation.json (timestep_convergence), and the comparison of the pooled difference above with "
        "the slope of that fit is validation.json: timestep_convergence.pricing_check_comparison (scripts/run_validation.py runs after this script)."
    )
    return text


def decompose_note(perf: np.ndarray, spec: AutocallSpec, df: np.ndarray, coupon_rate: float, antithetic: bool, quantiles: tuple[float, ...] = QUANTILES) -> dict:
    """Legs, probabilities and maturity statistics of the note at `coupon_rate`, with standard errors.

    Per unit of notional: price = redemption_leg + coupon_rate * coupon_annuity, and
    par_at_end_date = E[DF(end date)] = redemption_leg + pv_principal_shortfall."""
    df = np.asarray(df, dtype=float)
    cf = cashflow_components(perf, spec)
    n_obs, last = spec.n_obs, spec.n_obs - 1
    obs = spec.obs_times()
    perf_t = np.asarray(perf)[:, last]
    alive = cf.end_obs == last
    loss = alive & (perf_t < spec.protection_barrier)
    full = alive & ~loss
    shortfall = np.where(loss, 1.0 - perf_t, 0.0)

    def E(v: np.ndarray) -> dict:
        return est(mc_estimate(v, antithetic))

    red_cols = [cf.redemption[:, i] * df[i] for i in range(n_obs)]
    maturity_full = df[last] * full
    maturity_loss = df[last] * np.where(loss, perf_t, 0.0)
    red_total = np.sum(red_cols, axis=0)
    ann = (cf.coupon_units @ df) / spec.obs_per_year
    coupon_pv_cols = [(coupon_rate / spec.obs_per_year) * cf.coupon_units[:, i] * df[i] for i in range(n_obs)]
    price_vec = red_total + coupon_rate * ann
    early_total = np.sum(red_cols[:last], axis=0) if last else np.zeros_like(red_total)
    par_at_end = red_total + df[last] * shortfall  # 100% paid at the end date, whatever the outcome

    end_prob = [
        {"observation_year": float(obs[i]), "probability": E((cf.end_obs == i).astype(float))} for i in range(n_obs)
    ]
    n_loss = int(loss.sum())
    out = {
        "coupon_rate": float(coupon_rate),
        "price": E(price_vec),
        "redemption_leg": E(red_total),
        "coupon_annuity": E(ann),
        "pv_expected_coupons": E(coupon_rate * ann),
        "pv_redemption": {
            "early_by_year": [
                {"observation_year": float(obs[i]), "pv": E(red_cols[i]), "probability": end_prob[i]["probability"]}
                for i in range(last)
            ],
            "early_total": E(early_total),
            "maturity_full": E(maturity_full),
            "maturity_loss": E(maturity_loss),
            "total": E(red_total),
            "par_at_end_date": E(par_at_end),
        },
        "pv_coupons_by_year": [
            {
                "observation_year": float(obs[i]),
                "pv": E(coupon_pv_cols[i]),
                "expected_coupon_periods_paid": E(cf.coupon_units[:, i]),
            }
            for i in range(n_obs)
        ],
        "end_probability_by_observation": end_prob,
        "expected_life_years": E(obs[cf.end_obs]),
        "maturity": {
            "p_alive_at_maturity": E(alive.astype(float)),
            "p_full_redemption": E(full.astype(float)),
            "p_capital_loss": E(loss.astype(float)),
            "expected_loss_given_loss": None,
            "mean_terminal_perf_given_loss": None,
            "expected_principal_shortfall": E(shortfall),
            "pv_principal_shortfall": E(df[last] * shortfall),
            "pv_di_put_if_never_called": E(df[last] * np.where(perf_t < spec.protection_barrier, 1.0 - perf_t, 0.0)),
        },
        "terminal_perf_quantiles_alive": [],
        "identity_checks": {
            "max_abs_price_minus_legs": float(np.max(np.abs(price_vec - red_total - coupon_rate * ann))),
            "max_abs_last_redemption_minus_full_plus_loss": float(np.max(np.abs(red_cols[last] - maturity_full - maturity_loss))),
            "abs_redemption_pieces_minus_total": float(
                abs(early_total.mean() + maturity_full.mean() + maturity_loss.mean() - red_total.mean())
            ),
        },
    }
    if n_loss:
        loss_f = loss.astype(float)
        out["maturity"]["expected_loss_given_loss"] = est(ratio_estimate(shortfall, loss_f, antithetic))
        out["maturity"]["mean_terminal_perf_given_loss"] = est(ratio_estimate(np.where(loss, perf_t, 0.0), loss_f, antithetic))
    if alive.any():
        qv, qse = block_quantiles(perf_t, alive, quantiles, antithetic)
        out["terminal_perf_quantiles_alive"] = [
            {"quantile": float(q), "value": float(v), "stderr": float(s)} for q, v, s in zip(quantiles, qv, qse)
        ]
    return out


def coupon_attribution(lv: dict, bs: dict, target: float) -> dict:
    """Split c_lv - c_bs, with c = (target - R) / B, into the put, the redemption timing and the annuity.

    R = D - S, with D = E[DF(end date)] and S the PV of the principal not repaid. Exactly:

        c_lv - c_bs = (S_lv - S_bs) / B_bs + (D_bs - D_lv) / B_bs + (target - R_lv) (1 / B_lv - 1 / B_bs)

    The two models use independent random numbers: standard errors add in quadrature, annuity noise ignored in the first two.
    """
    v = lambda d, k: d[k]["value"]
    b_l, b_b = v(lv, "coupon_annuity"), v(bs, "coupon_annuity")
    put = (v(lv, "principal_shortfall") - v(bs, "principal_shortfall")) / b_b
    put_se = math.hypot(lv["principal_shortfall"]["stderr"], bs["principal_shortfall"]["stderr"]) / b_b
    timing = (v(bs, "par_at_end_date") - v(lv, "par_at_end_date")) / b_b
    timing_se = math.hypot(lv["par_at_end_date"]["stderr"], bs["par_at_end_date"]["stderr"]) / b_b
    r_l = v(lv, "redemption_leg")
    annuity = (target - r_l) * (1.0 / b_l - 1.0 / b_b)
    annuity_se = (target - r_l) * math.hypot(lv["coupon_annuity"]["stderr"] / b_l**2, bs["coupon_annuity"]["stderr"] / b_b**2)
    total = (target - r_l) / b_l - (target - v(bs, "redemption_leg")) / v(bs, "coupon_annuity")
    return {
        "put_as_borne": {"coupon_bp": 1e4 * put, "stderr_bp": 1e4 * put_se},
        "redemption_timing": {"coupon_bp": 1e4 * timing, "stderr_bp": 1e4 * timing_se},
        "annuity": {"coupon_bp": 1e4 * annuity, "stderr_bp": 1e4 * annuity_se},
        "total_coupon_difference_bp": 1e4 * total,
        "max_abs_reconstruction_error_bp": 1e4 * abs(total - (put + timing + annuity)),
    }


LOWEST_FITTED_STRIKE_DEFINITION = (
    "lowest strike of the 5y expiry among the quotes kept in the surface fit (MarketSnapshot.quotes, after the calibration's quote filter, "
    "calibration.json: quote_filter), not the lowest strike Eurex settles: lower settlements exist and are excluded by the filter, so below "
    "this strike the surface is extrapolated (unfitted), not unquoted; the keys named *_lowest_quoted_* refer to this strike"
)


def lowest_quoted_moneyness(market: MarketSnapshot, maturity: float) -> float:
    """Lowest log-moneyness k = ln(K/F) among the fitted quotes of the expiry closest to `maturity`."""
    q = market.quotes
    nearest = q.T[np.argmin(np.abs(q.T - maturity))]
    return float(q.k[q.T == nearest].min())


def terminal_cdf_vs_surface(market: MarketSnapshot, perf: np.ndarray, maturity: float, ks: tuple[float, ...], antithetic: bool) -> list[dict]:
    """P(S_T < F(T) e^k) from the paths against the surface value: the strike derivative of the Black-76 put
    (central difference, relative step 1e-4) divided by the discount factor.
    """
    f, df = float(market.fwd(maturity)), float(market.df(maturity))

    def put(strike: float) -> float:
        sigma = float(market.surface.implied_vol(np.array([np.log(strike / f)]), maturity)[0])
        return float(black_put(f, strike, maturity, sigma, df))

    k_t = np.log(np.asarray(perf)[:, -1] * market.spot / f)
    rows = []
    for k in ks:
        strike = f * math.exp(k)
        h = 1e-4 * strike
        rows.append(
            {
                "log_moneyness": float(k),
                "strike_over_initial_level": float(strike / market.spot),
                "surface_implied": float((put(strike + h) - put(strike - h)) / (2.0 * h) / df),
                "local_vol_mc": est(mc_estimate((k_t < k).astype(float), antithetic)),
            }
        )
    return rows


GREEK_FIELDS = {
    "delta": ("delta_per_1pct_spot", "delta_stderr", "value change for a +1% move of the spot, strike kept at the original fixing"),
    "gamma": ("gamma_per_1pct_spot_squared", "gamma_stderr", "change of the 1% delta for a further +1% move of the spot"),
    "vega": ("vega_per_vol_point", "vega_stderr", "value change for a +1 vol point parallel shift of the quoted implied vols (surface refitted)"),
    "rho": ("rho_per_10bp", "rho_stderr", "value change for +10 bp on the continuously compounded zero rate"),
    "dividend": ("dividend_per_10bp", "dividend_stderr", "value change for +10 bp on the continuous dividend yield"),
}


def greeks_table(g: dict, notional: float = NOTIONAL_EUR) -> dict:
    """Pricer `greeks` output as per-unit-of-notional values and EUR amounts for `notional`."""
    out = {}
    for name, (key, se_key, unit) in GREEK_FIELDS.items():
        out[name] = {
            "per_unit_notional": float(g[key]),
            "stderr": float(g[se_key]),
            "eur": float(g[key] * notional),
            "eur_stderr": float(g[se_key] * notional),
            "unit": unit,
        }
    out["price"] = est((g["price"], g["price_stderr"]))
    out["delta_equivalent_index_exposure_pct_of_notional"] = {
        "value": 100.0 * g["delta_per_1pct_spot"] / g["bumps"]["spot"],
        "stderr": 100.0 * g["delta_stderr"] / g["bumps"]["spot"],
    }
    return out


def check_sign(name: str, value: float, stderr: float) -> dict:
    expected, reason = EXPECTED_SIGNS[name]
    z = value / stderr if stderr > 0.0 else float("inf")
    measured = 0 if abs(z) < 2.0 else int(np.sign(value))
    sym = {1: "+", -1: "-", 0: "not predicted"}
    return {
        "expected_sign": sym[expected],
        "reason": reason,
        "measured_sign": sym[measured] if measured else "indistinguishable from 0",
        "z": float(z),
        "consistent": None if expected == 0 else bool(measured == expected),
    }


def rho_decomposition(market: MarketSnapshot, spec: AutocallSpec, mc: dict, bump: float = DEFAULT_BUMPS["rate"]) -> dict:
    """Rho split into a discounting effect (forward kept) and a forward effect (discount factors kept).

    Central differences on common random numbers, sticky moneyness; `bumped(div_shift=-bump)` moves the forward alone.
    The two add up to the total rho up to a second-order cross term."""
    anti = mc["antithetic"]
    t = spec.obs_times()
    df = discount_factors(market, spec)
    base = simulate_perf(market, spec, "local_vol", mc=mc)
    disc = mc_estimate((path_values(base, spec, df * np.exp(-bump * t)) - path_values(base, spec, df * np.exp(bump * t))) / 2.0, anti)
    up = simulate_perf(market.bumped(div_shift=-bump), spec, "local_vol", mc=mc)
    dn = simulate_perf(market.bumped(div_shift=bump), spec, "local_vol", mc=mc)
    fwd = mc_estimate((path_values(up, spec, df) - path_values(dn, spec, df)) / 2.0, anti)
    return {
        "discounting_only": est(disc),
        "forward_only": est(fwd),
        "sum": est((disc[0] + fwd[0], math.hypot(disc[1], fwd[1]))),
    }


def greeks_price_note(greeks_mc: dict, headline_mc: dict | None = None) -> str:
    """Text relating the base price of the Greeks tables to price_at_quoted. `headline_mc` None: not known here."""
    g_steps = mc_steps_per_year(greeks_mc)
    head = f"the price in these tables is the note at the quoted coupon on the Greeks grid ({greeks_mc['n_paths']:,} paths, {g_steps} steps per year); "
    if headline_mc is None:
        return head + "it differs from price_at_quoted by Monte Carlo noise and, if the two Euler grids differ, by the difference of their time-step biases"
    h_steps, h_paths = mc_steps_per_year(headline_mc), int(headline_mc["n_paths"])
    if h_steps == g_steps:
        return head + f"price_at_quoted uses {h_paths:,} paths on the same {h_steps}-step grid, so the two differ by Monte Carlo noise only (the time-step bias is common to both)"
    coarse, fine = sorted((g_steps, h_steps))
    return head + (
        f"price_at_quoted uses {h_paths:,} paths on {h_steps} steps per year, so the two differ by Monte Carlo noise and by the time-step bias "
        f"of the {coarse}-step grid relative to the {fine}-step grid"
    )


def greeks_section(
    market: MarketSnapshot,
    spec: AutocallSpec,
    mc: dict,
    notional: float = NOTIONAL_EUR,
    log: Callable[[str], None] = lambda s: None,
    headline_mc: dict | None = None,
) -> dict:
    """Greeks of the note at `spec.coupon_rate` under local vol, both stickiness rules, plus checks."""
    settings = PricingSettings("local_vol")
    tables, raw = {}, {}
    for sticky in ("moneyness", "strike"):
        t0 = time.perf_counter()
        raw[sticky] = greeks(market, spec, settings, mc, sticky=sticky)
        tables[sticky] = greeks_table(raw[sticky], notional)
        log(f"greeks sticky={sticky}: {time.perf_counter() - t0:.1f} s")
    m = tables["moneyness"]
    rho_parts = rho_decomposition(market, spec, mc)
    gm, gs = raw["moneyness"], raw["strike"]
    same = all(gm[k] == gs[k] for k in ("delta_per_1pct_spot", "gamma_per_1pct_spot_squared", "vega_per_vol_point"))
    signs = {n: check_sign(n, m[n]["per_unit_notional"], m[n]["stderr"]) for n in GREEK_FIELDS}
    rho_m, rho_s = m["rho"], tables["strike"]["rho"]
    div_m, div_s = m["dividend"], tables["strike"]["dividend"]
    d_rho = rho_s["per_unit_notional"] - rho_m["per_unit_notional"]
    d_div = div_s["per_unit_notional"] - div_m["per_unit_notional"]
    se_rho, se_div = math.hypot(rho_s["stderr"], rho_m["stderr"]), math.hypot(div_s["stderr"], div_m["stderr"])
    rho_text = (
        f"A 10 bp rate rise changes the value by {rho_parts['discounting_only']['value']:+.5f} through the lower discount factors "
        f"(EUR {notional * rho_parts['discounting_only']['value']:+,.0f}) and by {rho_parts['forward_only']['value']:+.5f} through the higher forward "
        f"(EUR {notional * rho_parts['forward_only']['value']:+,.0f}): net {rho_parts['sum']['value']:+.5f}, against {m['rho']['per_unit_notional']:+.5f} from the full bump; "
        f"the discounting effect {'dominates' if abs(rho_parts['discounting_only']['value']) > abs(rho_parts['forward_only']['value']) else 'is dominated'}, "
        f"so the note {'loses' if m['rho']['per_unit_notional'] < 0 else 'gains'} when rates rise."
    )
    comment = (
        f"Sticky strike keeps each quoted implied vol at its strike, so a move of the forward slides the at-the-money point along "
        f"the skew (vol falls when the forward rises, because the skew slopes down). The note is short vega ({m['vega']['per_unit_notional']:.5f} per vol point), "
        f"so the vol move is a further P&L: rho goes from {rho_m['per_unit_notional']:.5f} (sticky moneyness) to {rho_s['per_unit_notional']:.5f} "
        f"(difference {d_rho:+.5f}, {abs(d_rho) / se_rho:.0f} standard errors, taking the two runs as independent: conservative) and the dividend sensitivity from {div_m['per_unit_notional']:.5f} to "
        f"{div_s['per_unit_notional']:.5f} (difference {d_div:+.5f}, {abs(d_div) / se_div:.0f} standard errors; a higher dividend lowers the forward, "
        f"the ATM vol rises, and the short-vega note loses more). Delta, gamma and vega do not depend on the rule and are identical across the two runs: {same}."
    )
    return {
        "model": "local_vol",
        "coupon_rate": float(spec.coupon_rate),
        "notional_eur": float(notional),
        "mc": dict(mc),
        "bumps": dict(DEFAULT_BUMPS),
        "method": "central finite differences on common random numbers (same seed, n_paths and batch size); standard errors from paired path differences",
        "price_note": greeks_price_note(mc, headline_mc),
        "sticky_moneyness": m,
        "sticky_strike": tables["strike"],
        "delta_gamma_vega_identical_across_rules": bool(same),
        "sign_checks": signs,
        "rho_decomposition_sticky_moneyness": rho_parts,
        "rho_decomposition_consistent_with_total": bool(
            abs(rho_parts["sum"]["value"] - m["rho"]["per_unit_notional"]) <= 3.0 * math.hypot(rho_parts["sum"]["stderr"], m["rho"]["stderr"])
        ),
        "rho_comment": rho_text,
        "sticky_comment": comment,
        "units": "per unit of notional (0.001 = 0.1% of notional) and EUR for the stated notional; positive = the note gains when the risk factor rises",
    }


ECB_CURVE_FILE = "ecb_yield_curve.csv"
ECB_ESTR_FILE = "ecb_estr.csv"
ECB_CURVE_LABELS = {
    "aaa": "ECB euro-area government zero curve, AAA-rated issuers (sovereign proxy for a risk-free curve, not a bank funding curve)",
    "all": "ECB euro-area government zero curve, all issuers (sovereign proxy, not a bank funding curve)",
}
CURVE_SPREAD_TENORS = (1.0, 5.0)  # years


def _processed_rows(path: Path, day: str) -> tuple[pd.DataFrame | None, str]:
    """Rows of a processed ECB file dated exactly `day`, or None and the reason."""
    shown = f"data/processed/{path.name}"
    if not path.exists():
        return None, f"{shown} not found"
    frame = pd.read_csv(path, dtype={"date": str})
    rows = frame[frame["date"] == day]
    if rows.empty:
        last = frame["date"].max() if len(frame) else "empty file"
        return None, f"{shown} has no row dated {day} (last date in the file: {last}): nothing computed, a neighbouring date is never used"
    return rows, ""


def load_reference_rates(valuation_date: date, processed_dir: Path = DATA_PROCESSED) -> dict:
    """ECB zero curves (AAA, all issuers) and the ESTR on the valuation date only, from the processed files.

    Zero rates are continuously compounded decimals at `tenors` in years; the ESTR is overnight, ACT/360."""
    day = pd.Timestamp(valuation_date).date().isoformat()
    out: dict = {"valuation_date": day}
    curves, why = _processed_rows(Path(processed_dir) / ECB_CURVE_FILE, day)
    for key in ("aaa", "all"):
        rows = None if curves is None else curves[curves["curve"] == key].sort_values("tenor_years")
        if rows is None or rows.empty:
            out[key] = {"available": False, "reason": why or f"data/processed/{ECB_CURVE_FILE} has no '{key}' curve row dated {day}: nothing computed"}
        else:
            out[key] = {"available": True, "tenors": [float(t) for t in rows["tenor_years"]], "zero_rates": [float(z) for z in rows["zero_rate"]]}
    estr, why = _processed_rows(Path(processed_dir) / ECB_ESTR_FILE, day)
    out["estr"] = {"available": True, "rate": float(estr["rate"].iloc[0])} if estr is not None else {"available": False, "reason": why}
    return out


def curve_zero_rate(entry: dict | None, t: float) -> float | None:
    """Zero rate of a curve entry at tenor `t` (linear in the tenor), None outside the published tenors."""
    if not entry or not entry.get("available"):
        return None
    tenors, rates = np.asarray(entry["tenors"], dtype=float), np.asarray(entry["zero_rates"], dtype=float)
    if t < tenors[0] - 1e-12 or t > tenors[-1] + 1e-12:
        return None
    return float(np.interp(t, tenors, rates))


def parity_zero_rate(market: MarketSnapshot, t: float) -> float:
    """Continuously compounded zero rate of the parity-implied curve at `t` years."""
    return float(-np.log(np.asarray(market.df(np.array([t], dtype=float)))[0]) / t)


def issuer_economics(
    perf: np.ndarray,
    market: MarketSnapshot,
    spec: AutocallSpec,
    target: float,
    antithetic: bool,
    spreads: tuple[float, ...] = FUNDING_SPREADS,
    reference_rates: dict | None = None,
) -> dict:
    """Where the issuer margin goes: funding spread against investor credit premium, and the discount curve.

    An issuer funding at spread s discounts at DF(t) exp(-s t) and solves its coupon c_s for `target`. With A and B the
    redemption leg and the coupon annuity on the parity-implied curve (the risk-free proxy), V = A + c_s B is the
    risk-free value at that coupon, the investor credit premium is V - target, and par = target + premium + (1 - V).
    Every row re-discounts the same paths, so differences carry the paired standard error.
    """
    cf = cashflow_components(perf, spec)

    def legs(df: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return cf.redemption @ df, (cf.coupon_units @ df) / spec.obs_per_year

    day = market.valuation_date.isoformat()
    red0, ann0 = legs(discount_factors(market, spec))
    c0, c0_se, infl0 = coupon_with_influence(red0, ann0, target, antithetic)
    b0 = mc_estimate(ann0, antithetic)[0]
    rows = []
    for s in spreads:
        red_s, ann_s = legs(discount_factors(market, spec, s))
        c_s, c_s_se, infl_s = coupon_with_influence(red_s, ann_s, target, antithetic)
        premium = b0 * (c_s - c0)
        premium_se = mc_estimate((ann0 - b0) * (c_s - c0) + b0 * (infl_s - infl0), antithetic)[1]  # influence of B0 (c_s - c_0)
        value = target + premium
        rows.append(
            {
                "spread_bp": 1e4 * s,
                "coupon_solved": est((c_s, c_s_se)),
                "difference_to_zero_spread_bp": est((1e4 * (c_s - c0), 1e4 * mc_estimate(infl_s - infl0, antithetic)[1])),
                "risk_free_value_at_coupon": est((value, premium_se)),
                "investor_credit_premium": est((premium, premium_se)),
                "margin_to_par_at_issuer_curve": 1.0 - target,
                "margin_to_par_at_risk_free_curve": est((1.0 - value, premium_se)),
            }
        )

    def unavailable(key: str, reason: str) -> dict:
        return {"curve": f"ecb_{key}", "label": ECB_CURVE_LABELS[key], "proxy": True, "available": False, "reason": reason, "coupon_solved": None, "minus_base_bp": None}

    choice = [
        {
            "curve": "parity",
            "label": "Eurex put-call-parity implied curve (base case)",
            "proxy": False,
            "available": True,
            "coupon_solved": est((c0, c0_se)),
            "minus_base_bp": est((0.0, 0.0)),
        }
    ]
    t_obs = spec.obs_times()
    for key in ("aaa", "all"):
        entry = None if reference_rates is None else reference_rates.get(key)
        if reference_rates is None:
            choice.append(unavailable(key, "run_pricing was called without reference_rates"))
        elif reference_rates.get("valuation_date") != day:
            choice.append(unavailable(key, f"reference rates are those of {reference_rates.get('valuation_date')}, the valuation date is {day}: not used"))
        elif not entry or not entry.get("available"):
            choice.append(unavailable(key, (entry or {}).get("reason", "no curve entry")))
        else:
            z = [curve_zero_rate(entry, float(t)) for t in t_obs]
            if any(x is None for x in z):
                choice.append(unavailable(key, f"an observation date lies outside the tenors published on {day} ({entry['tenors'][0]:g} to {entry['tenors'][-1]:g} years): no extrapolation"))
                continue
            red_k, ann_k = legs(np.exp(-np.asarray(z) * t_obs))
            c_k, c_k_se, infl_k = coupon_with_influence(red_k, ann_k, target, antithetic)
            choice.append(
                {
                    "curve": f"ecb_{key}",
                    "label": ECB_CURVE_LABELS[key],
                    "proxy": True,
                    "available": True,
                    "coupon_solved": est((c_k, c_k_se)),
                    "minus_base_bp": est((1e4 * (c_k - c0), 1e4 * mc_estimate(infl_k - infl0, antithetic)[1])),
                }
            )

    spreads_bp: dict = {}
    reasons: dict = {}
    inputs: dict = {}
    t1, t5 = CURVE_SPREAD_TENORS
    parity = {t: parity_zero_rate(market, t) for t in CURVE_SPREAD_TENORS}
    inputs["parity_zero_rate_1y"], inputs["parity_zero_rate_5y"] = parity[t1], parity[t5]
    wanted = {
        "parity_minus_estr_1y_bp": ("estr", t1),
        "parity_minus_aaa_1y_bp": ("aaa", t1),
        "parity_minus_aaa_5y_bp": ("aaa", t5),
    }
    for name, (src, tenor) in wanted.items():
        entry = None if reference_rates is None else reference_rates.get(src)
        if reference_rates is None:
            spreads_bp[name], reasons[name] = None, "run_pricing was called without reference_rates"
        elif reference_rates.get("valuation_date") != day:
            spreads_bp[name], reasons[name] = None, f"reference rates are those of {reference_rates.get('valuation_date')}, the valuation date is {day}: not used"
        elif not entry or not entry.get("available"):
            spreads_bp[name], reasons[name] = None, (entry or {}).get("reason", "no entry")
        else:
            other = entry["rate"] if src == "estr" else curve_zero_rate(entry, tenor)
            if other is None:
                spreads_bp[name], reasons[name] = None, f"tenor {tenor:g}y is outside the published tenors on {day}"
            else:
                inputs[f"{src}_{'rate' if src == 'estr' else f'zero_rate_{tenor:g}y'}"] = float(other)
                spreads_bp[name] = float(1e4 * (parity[tenor] - other))
    return {
        "valuation_date": day,
        "target_price": float(target),
        "mc": {"n_paths": int(perf.shape[0]), "antithetic": bool(antithetic), "note": "the paths of the base case: no new simulation"},
        "convention": (
            "Rows re-discount the base-case paths with the issuer funding spread s added to the zero rate (DF(t) exp(-s t)) and solve the coupon for the target value on that curve; "
            "risk_free_value_at_coupon is the value of the note paying that coupon on the base (parity) curve, the risk-free proxy; investor_credit_premium = risk_free_value_at_coupon - target; "
            "margin_to_par_at_issuer_curve = 1 - target; margin_to_par_at_risk_free_curve = 1 - risk_free_value_at_coupon, i.e. the issuer-curve margin minus the credit premium; "
            "par = target + investor_credit_premium + margin_to_par_at_risk_free_curve. Every difference carries the standard error of the path-wise (paired) difference."
        ),
        "rows": rows,
        "discount_curve_choice": choice,
        "discount_curve_choice_note": (
            "The paths, hence the parity forward, are kept; only the discount factors change to exp(-z(t) t) with z the ECB zero rate read at the observation dates (linear in the tenor, continuously compounded as published). "
            "The ECB curves are euro-area government curves: sovereign proxies for a risk-free curve, not the funding curve of a bank."
        ),
        "curve_spreads": {
            **spreads_bp,
            "unavailable_reasons": reasons,
            "inputs": inputs,
            "convention": (
                "Parity-implied continuously compounded zero rate minus the ECB rate on the valuation date, in basis points. The ECB AAA curve is a sovereign proxy read at the tenor named; "
                "the ESTR is the published overnight rate (ACT/360) used as an overnight anchor as it stands: there is no free ESTR term curve, and no compounding conversion is applied."
            ),
        },
    }


LEVEL_DECIMALS = 2  # index points


def levels_in_index_points(spec: AutocallSpec, spot: float, decimals: int = LEVEL_DECIMALS) -> dict:
    """Barriers of `spec` as index levels (percentages times `spot`); `points` is rounded as a term sheet prints it, `exact` is not."""
    def level(pct: float) -> dict:
        return {"pct": float(pct), "points": round(float(pct) * float(spot), decimals), "exact": float(pct) * float(spot)}

    return {
        "spot": {"pct": 1.0, "points": round(float(spot), decimals), "exact": float(spot)},
        "trigger": level(spec.autocall_trigger),
        "coupon_barrier": level(spec.coupon_barrier),
        "protection_barrier": level(spec.protection_barrier),
        "trigger_step_down_pct_per_observation": float(spec.trigger_step_down),
        "rounding": f"nearest {10.0 ** -decimals:g} index point",
        "spot_definition": "the closing level of the underlying (EURO STOXX 50 price index) on the strike date, which is the valuation date",
    }


def is_target_business_day(d: date) -> bool:
    """Monday to Friday and not a TARGET closing day (1 Jan, Good Friday, Easter Monday, 1 May, 25 and 26 Dec)."""
    return d.weekday() < 5 and pd.Timestamp(d) not in target_closing_days([d.year])


def target_following_business_day(d: date) -> date:
    """`d` if it is a TARGET business day, else the next one."""
    while not is_target_business_day(d):
        d += timedelta(days=1)
    return d


def add_target_business_days(d: date, n: int) -> date:
    """`d` moved forward by `n` TARGET business days (n >= 0)."""
    if n < 0:
        raise ValueError("n must be non-negative")
    for _ in range(n):
        d = target_following_business_day(d + timedelta(days=1))
    return d


def observation_schedule(spec: AutocallSpec, strike_date: date, spot: float, payment_lag_business_days: int = 0) -> dict:
    """Observation dates of `spec` struck on `strike_date`: 12 k / obs_per_year months later (month ends clipped), rolled to the following TARGET business day.

    The model observes at t_k = k / obs_per_year and pays on the observation date; `payment_lag_business_days` is the
    lag a term sheet would add."""
    if 12 % spec.obs_per_year:
        raise ValueError("observation dates need an observation frequency that divides 12 months")
    strike = pd.Timestamp(strike_date)
    step = 12 // spec.obs_per_year
    trig = spec.triggers()
    rows = []
    for k in range(1, spec.n_obs + 1):
        anniversary = (strike + pd.DateOffset(months=step * k)).date()
        obs = target_following_business_day(anniversary)
        pay = add_target_business_days(obs, payment_lag_business_days)
        t_model = float(spec.obs_times()[k - 1])
        final = k == spec.n_obs
        rows.append(
            {
                "k": k,
                "model_time_years": t_model,
                "anniversary": anniversary.isoformat(),
                "anniversary_weekday": anniversary.strftime("%A"),
                "observation_date": obs.isoformat(),
                "observation_weekday": obs.strftime("%A"),
                "days_rolled_forward": (obs - anniversary).days,
                "payment_date": pay.isoformat(),
                "act365_years_from_strike": (obs - pd.Timestamp(strike).date()).days / 365.0,
                "is_maturity": final,
                "autocall_trigger_pct": None if not np.isfinite(trig[k - 1]) else float(trig[k - 1]),
                "autocall_trigger_level_points": None if not np.isfinite(trig[k - 1]) else round(float(trig[k - 1]) * float(spot), LEVEL_DECIMALS),
                "coupon_barrier_level_points": round(float(spec.coupon_barrier) * float(spot), LEVEL_DECIMALS),
                "protection_barrier_level_points": round(float(spec.protection_barrier) * float(spot), LEVEL_DECIMALS) if final else None,
            }
        )
    return {
        "strike_date": pd.Timestamp(strike_date).date().isoformat(),
        "strike_weekday": pd.Timestamp(strike_date).date().strftime("%A"),
        "calendar": "TARGET closing days (1 Jan, Good Friday, Easter Monday, 1 May, 25 and 26 Dec) and weekends: autocall.backtest.history.target_closing_days, the rule of the data layer",
        "business_day_convention": "following (the date moves forward to the next TARGET business day, never back, month end not preserved)",
        "payment_lag_business_days": int(payment_lag_business_days),
        "payment_lag_assumption": (
            f"the model pays every cash flow on its observation date (no payment lag, autocall.product); a payment lag of {payment_lag_business_days} TARGET business days is assumed here, "
            + (
                "so payment_date is the observation date; a real term sheet pays a few business days after the observation, which the model does not include"
                if payment_lag_business_days == 0
                else "so payment_date follows the observation date by that lag; the model's prices still pay on the observation date and do not include it"
            )
        ),
        "model_time_convention": "the model observes at t = k / obs_per_year years exactly; act365_years_from_strike is the actual time to the observation date, ACT/365, shown for comparison only",
        "rows": rows,
    }


def escalation_rule(cap: int | None, target_bp: float = STDERR_TARGET_BP) -> str:
    """Text of mc.escalation_rule for the settings of the run."""
    if cap is None:
        return "fixed path count: run_pricing was called without max_paths, so no attempt was repeated whatever the coupon standard error"
    return (
        f"adaptive path count: while the solved coupon's standard error exceeds {target_bp:g} bp, the base solve is repeated on the same seed with "
        f"n (se / target)^2 x {PATH_ESCALATION_SAFETY:g} paths rounded up to {PATH_QUANTUM:,} (at least {PATH_QUANTUM:,} more), up to {cap:,} paths; only the last "
        "attempt is used and every other block of this file runs on its path count; at the cap the file is published with its standard error and "
        "stderr_target_met false instead of failing (the attempts are listed in escalation)"
    )


@dataclass
class PricingRun:
    metrics: dict
    arrays: dict  # for the figures, not serialised


def _bs_pieces(dec: dict) -> dict:
    return {
        "redemption_leg": dec["redemption_leg"],
        "coupon_annuity": dec["coupon_annuity"],
        "principal_shortfall": dec["maturity"]["pv_principal_shortfall"],
        "par_at_end_date": dec["pv_redemption"]["par_at_end_date"],
    }


def _model_summary(dec: dict) -> dict:
    mat = dec["maturity"]
    return {
        "end_probability": [e["probability"] for e in dec["end_probability_by_observation"]],
        "expected_life_years": dec["expected_life_years"],
        "p_capital_loss": mat["p_capital_loss"],
        "pv_principal_shortfall": mat["pv_principal_shortfall"],
        "redemption_leg": dec["redemption_leg"],
        "coupon_annuity": dec["coupon_annuity"],
    }


def run_pricing(
    market: MarketSnapshot,
    spec: AutocallSpec = BASE_SPEC,
    mc: dict = HEADLINE_MC,
    greeks_mc: dict = REFERENCE_MC,
    include_greeks: bool = True,
    timestep_check_steps: int | None = TIMESTEP_CHECK_STEPS,
    timestep_extra_seeds: tuple[int, ...] = TIMESTEP_EXTRA_SEEDS,
    timestep_extra_paths: int = TIMESTEP_EXTRA_PATHS,
    sweep_sigmas: tuple[float, ...] = SWEEP_SIGMAS,
    target_price: float = TARGET_PRICE,
    notional: float = NOTIONAL_EUR,
    log: Callable[[str], None] = lambda s: None,
    max_paths: int | None = None,
    stderr_target_bp: float = STDERR_TARGET_BP,
    reference_rates: dict | None = None,
    flat_vol_bounds: tuple[float, float] = FLAT_VOL_HARD_RANGE,
) -> PricingRun:
    """Everything of the pricing section except the figures. Reads no file.

    With `max_paths`, the base solve is repeated on the same seed with more paths while the coupon standard error
    exceeds `stderr_target_bp`, up to max(max_paths, mc["n_paths"]); later blocks run on the final count."""
    if timestep_check_steps and timestep_check_steps != mc_steps_per_year(mc):
        extra_seeds = [int(x) for x in timestep_extra_seeds]
        if len(set(extra_seeds)) != len(extra_seeds):
            raise ValueError(f"timestep_extra_seeds repeat a seed ({extra_seeds}): the pooled estimates would not be independent")
        if int(mc["seed"]) in extra_seeds:
            raise ValueError(f"the headline seed {mc['seed']} is among timestep_extra_seeds: its rows would share the headline's random streams")
    anti = mc["antithetic"]
    t_obs = float(spec.obs_times()[-1])
    lv_set = PricingSettings("local_vol", target_price=target_price)
    df0 = discount_factors(market, spec)

    # Base case under local vol; with max_paths, repeated with more paths until the target is met (only the last attempt is used)
    n_requested = int(mc["n_paths"])
    cap = None if max_paths is None else max(int(max_paths), n_requested)
    escalation = []
    while True:
        t0 = time.perf_counter()
        perf_lv = simulate_perf(market, spec, "local_vol", mc=mc)
        res_lv = price_paths(perf_lv, market, spec, lv_set, mc)
        runtime = time.perf_counter() - t0
        se_bp = 1e4 * res_lv["coupon_stderr"]
        escalation.append({"n_paths": int(mc["n_paths"]), "coupon_stderr_bp": float(se_bp), "runtime_seconds": float(runtime)})
        if cap is None or se_bp <= stderr_target_bp or int(mc["n_paths"]) >= cap:
            break
        n_next = escalated_paths(int(mc["n_paths"]), se_bp, stderr_target_bp, cap)
        log(f"coupon standard error {se_bp:.2f} bp above the {stderr_target_bp:g} bp target on {mc['n_paths']:,} paths: repeating on {n_next:,} paths, same seed")
        del perf_lv, res_lv
        mc = {**mc, "n_paths": n_next}
    c_solved, c_se = res_lv["coupon"], res_lv["coupon_stderr"]
    c_quoted = round_down_coupon(c_solved)
    spec_q = spec.with_(coupon_rate=c_quoted)
    res_q = price_paths(perf_lv, market, spec_q, lv_set, mc)
    log(f"local vol: coupon {c_solved:.5f} +- {c_se:.5f}, quoted {c_quoted:.4f}, {runtime:.1f} s")

    dec_lv = decompose_note(perf_lv, spec_q, df0, c_quoted, anti)
    red_lv, ann_lv = leg_values(perf_lv, spec, df0)
    k_low = lowest_quoted_moneyness(market, t_obs)
    f_t = float(market.fwd(t_obs))

    def add_tail_share(dec: dict, perf: np.ndarray) -> None:
        """Share of paths ending below the lowest strike of the last expiry kept in the fit."""
        below = (np.log(perf[:, -1] * market.spot / f_t) < k_low).astype(float)
        dec["maturity"]["lowest_quoted_log_moneyness"] = k_low
        dec["maturity"]["lowest_fitted_strike_over_initial_level"] = float(f_t * math.exp(k_low) / market.spot)
        dec["maturity"]["lowest_fitted_strike_definition"] = LOWEST_FITTED_STRIKE_DEFINITION
        dec["maturity"]["p_terminal_below_lowest_quoted_strike"] = est(mc_estimate(below, anti))

    add_tail_share(dec_lv, perf_lv)
    tail_check = terminal_cdf_vs_surface(market, perf_lv, t_obs, (-0.5, -1.0, k_low, -2.0, -3.0, -3.5), anti)

    # Flat Black-Scholes on the same forward curve and seed
    def bs_run(sigma: float) -> tuple[np.ndarray, dict]:
        perf = simulate_perf(market, spec, "flat_bs", sigma, mc=mc)
        return perf, price_paths(perf, market, spec, PricingSettings("flat_bs", flat_sigma=sigma, target_price=target_price), mc)

    flat = {}
    for label, maturity in (("5y_atm_forward_vol", t_obs), ("1y_atm_forward_vol", 1.0)):
        sigma = atm_forward_vol(market, maturity)
        perf_bs, res_bs = bs_run(sigma)
        res_bs_q = price_paths(perf_bs, market, spec_q, PricingSettings("flat_bs", flat_sigma=sigma, target_price=target_price), mc)
        dec_bs = decompose_note(perf_bs, spec_q, df0, c_quoted, anti)
        add_tail_share(dec_bs, perf_bs)
        red_bs, ann_bs = leg_values(perf_bs, spec, df0)
        flat[label] = {
            "atm_forward_vol_maturity_years": float(maturity),
            "flat_sigma": float(sigma),
            "coupon_solved": est((res_bs["coupon"], res_bs["coupon_stderr"])),
            "price_of_lv_quoted_coupon": est((res_bs_q["price"], res_bs_q["stderr"])),
            "summary": _model_summary(dec_bs),
            "_dec": dec_bs,
            "_res": res_bs,
        }
        if label.startswith("5y"):
            red_bs5, ann_bs5 = red_bs, ann_bs
        log(f"flat BS {label}: sigma {sigma:.4f} coupon {res_bs['coupon']:.5f} +- {res_bs['coupon_stderr']:.5f}")
    bs5 = flat["5y_atm_forward_vol"]

    # Implied flat vol of the note and coupon-vs-vol curve (same seed for every sigma)
    lo0, hi0 = float(min(sweep_sigmas)), float(max(sweep_sigmas))
    cache: dict[float, tuple[float, float]] = {}

    def bs_coupon(sigma: float) -> tuple[float, float]:
        key = float(sigma)
        if key not in cache:
            r = bs_run(key)[1]
            cache[key] = (r["coupon"], r["coupon_stderr"])
        return cache[key]

    bounds = (float(flat_vol_bounds[0]), float(flat_vol_bounds[1]))
    bracket = flat_vol_bracket(lambda s: bs_coupon(s)[0], c_solved, lo0, hi0, FLAT_VOL_BRACKET_FACTOR, bounds)
    lo, hi = bracket["lo"], bracket["hi"]
    widening = None
    if bracket["widened"] or not bracket["bracketed"]:
        widening = {
            "sweep_range": [lo0, hi0],
            "factor": FLAT_VOL_BRACKET_FACTOR,
            "hard_range": list(bounds),
            "bracket": [lo, hi],
            "bracketed": bool(bracket["bracketed"]),
            "coupons_at_bracket_ends": [{"flat_sigma": s, "coupon": est(bs_coupon(s))} for s in bracket["evaluated"]],
            "rule": "the sweep range first; when its end coupons do not bracket the local-vol coupon, the side that misses moves "
            f"geometrically (factor {FLAT_VOL_BRACKET_FACTOR:g} per step, coupon taken to rise with the flat vol) until they do or the "
            "hard range is reached",
        }
    if bracket["bracketed"]:
        sigma_star = implied_flat_vol(lambda s: bs_coupon(s)[0], c_solved, lo, hi)
        h = 0.005
        slope = (bs_coupon(sigma_star + h)[0] - bs_coupon(sigma_star - h)[0]) / (2.0 * h)  # coupon per unit of vol
        c_star, c_star_se = bs_coupon(sigma_star)
        sigma_star_se = math.hypot(c_se, c_star_se) / abs(slope)
    else:
        sigma_star = sigma_star_se = None
        side, s_end = ("above", hi) if bs_coupon(hi)[0] < c_solved else ("below", lo)
        star_reason = (
            f"the solved local-vol coupon {c_solved:.6f} is {side} the flat Black-Scholes coupon {bs_coupon(s_end)[0]:.6f} at sigma = {s_end:g}, "
            f"the end of the range searched (hard range [{bounds[0]:g}, {bounds[1]:g}]; the coupon rises with the flat vol): no flat vol in that "
            "range reproduces it, so none is published (bracket_widening lists the coupons read)"
        )
    sweep = [{"flat_sigma": float(s), "coupon": est(bs_coupon(float(s)))} for s in sweep_sigmas]
    if sigma_star is not None:
        log(f"implied flat vol of the note {sigma_star:.4f} +- {sigma_star_se:.4f} (ATM forward vol {bs5['flat_sigma']:.4f})")
    else:
        log(f"implied flat vol of the note not computed: {star_reason}")

    attribution = coupon_attribution(_bs_pieces(dec_lv), _bs_pieces(bs5["_dec"]), target_price)
    diff_5y = res_lv["coupon"] - bs5["_res"]["coupon"]
    diff_5y_se = math.hypot(c_se, bs5["_res"]["coupon_stderr"])
    mat_l, mat_b = dec_lv["maturity"], bs5["_dec"]["maturity"]
    life_l, life_b = dec_lv["expected_life_years"]["value"], bs5["_dec"]["expected_life_years"]["value"]
    y1_l = dec_lv["end_probability_by_observation"][0]["probability"]["value"]
    y1_b = bs5["_dec"]["end_probability_by_observation"][0]["probability"]["value"]
    loss_l, loss_b = mat_l["p_capital_loss"]["value"], mat_b["p_capital_loss"]["value"]
    pvl_l, pvl_b = mat_l["pv_principal_shortfall"]["value"], mat_b["pv_principal_shortfall"]["value"]
    ann_l, ann_b = dec_lv["coupon_annuity"]["value"], bs5["_dec"]["coupon_annuity"]["value"]
    hi_lo = lambda a, b: "higher" if a > b else "lower"
    att = attribution
    price_bs_q = bs5["price_of_lv_quoted_coupon"]["value"]
    if sigma_star is not None:
        star_gap = est((100.0 * (sigma_star - bs5["flat_sigma"]), 100.0 * sigma_star_se))
        star_text = (
            f"Flat Black-Scholes needs a vol of {100 * sigma_star:.2f}% to reproduce the solved local-vol coupon, {abs(100 * (sigma_star - bs5['flat_sigma'])):.2f} vol points "
            f"{hi_lo(sigma_star, bs5['flat_sigma'])} than the ATM-forward vol: this is the implied flat vol of the note."
        )
    else:
        star_gap = {"value": None, "stderr": None, "reason": "no implied flat vol of the note to set against the ATM-forward vol (flat_bs.implied_flat_vol_of_note.unavailable_reason)"}
        star_text = (
            f"No flat Black-Scholes vol between {100 * bounds[0]:g}% and {100 * bounds[1]:g}% reproduces the solved local-vol coupon, so the implied flat vol "
            "of the note is not computed (flat_bs.implied_flat_vol_of_note.unavailable_reason)."
        )
    skew_effect = {
        "coupon_difference_lv_minus_flat_bs_5y_atm": est((diff_5y, diff_5y_se)),
        "coupon_difference_bp": est((1e4 * diff_5y, 1e4 * diff_5y_se)),
        "implied_flat_vol_minus_5y_atm_forward_vol_vol_points": star_gap,
        "attribution_of_the_coupon_difference": att,
        "explanation": [
            f"Direction: the solved local-vol coupon is {abs(1e4 * diff_5y):.0f} bp {hi_lo(diff_5y, 0.0)} than the solved coupon of flat Black-Scholes at the 5y ATM-forward vol. "
            f"Both are SOLVED coupons, each the coupon that prices the note at {100 * target_price:g}% in its model before any rounding: "
            f"{100 * res_lv['coupon']:.2f}% under local vol against {100 * bs5['_res']['coupon']:.2f}% under flat Black-Scholes (standard error of the difference {1e4 * diff_5y_se:.1f} bp). "
            f"The QUOTED local-vol coupon, the solved one rounded down to {QUOTE_STEP_BP:g} bp, is {100 * c_quoted:.2f}%: it is not to be set against the solved "
            f"Black-Scholes {100 * bs5['_res']['coupon']:.2f}%. " + star_text,
            f"The put the client is short: the probability of a capital loss at maturity is {100 * loss_l:.2f}% under local vol against {100 * loss_b:.2f}% in flat Black-Scholes, "
            f"and the PV of the principal not repaid is {100 * pvl_l:.3f}% against {100 * pvl_b:.3f}% of notional ({hi_lo(pvl_l, pvl_b)} under the skew). "
            f"The 60% barrier sits on the low-strike, high-implied-vol part of the surface, so the down-and-in put is worth more there than at the ATM vol. "
            f"Valued per unit of coupon annuity this term alone moves the coupon by {att['put_as_borne']['coupon_bp']:+.0f} bp (standard error {att['put_as_borne']['stderr_bp']:.1f}): "
            f"the investor, who is short the put, is paid more.",
            f"The call feature also moves the coupon, through the redemption timing and the annuity. The skew changes the probability of redemption at the first observation to "
            f"{100 * y1_l:.1f}% from {100 * y1_b:.1f}% (mechanism: the cash-or-nothing at 100% is worth more when implied vols fall with the strike) and moves the expected life "
            f"to {life_l:.2f} from {life_b:.2f} years. Par comes back earlier, which moves the coupon by {att['redemption_timing']['coupon_bp']:+.0f} bp, "
            f"and fewer coupons are expected (annuity {ann_l:.3f} against {ann_b:.3f}), which moves it by {att['annuity']['coupon_bp']:+.0f} bp.",
            f"Attribution of the {att['total_coupon_difference_bp']:+.0f} bp (exact identity, reconstruction error {att['max_abs_reconstruction_error_bp']:.1g} bp): "
            f"put {att['put_as_borne']['coupon_bp']:+.0f}, redemption timing {att['redemption_timing']['coupon_bp']:+.0f}, annuity {att['annuity']['coupon_bp']:+.0f}. "
            f"The put term is {100 * att['put_as_borne']['coupon_bp'] / att['total_coupon_difference_bp']:.0f}% of the total; the annuity term "
            f"{'adds to it' if att['annuity']['coupon_bp'] > 0 else 'takes part of it back'} (shorter coupon life) and the redemption timing term "
            f"{'adds to it' if att['redemption_timing']['coupon_bp'] > 0 else 'takes part of it back'} (par returned earlier). At the quoted coupon of {100 * c_quoted:.2f}% flat Black-Scholes at the ATM-forward vol values the note at {100 * price_bs_q:.2f}% "
            f"(margin {100 * (1.0 - price_bs_q):+.2f}% of notional), against {100 * res_q['price']:.2f}% under local vol"
            + (": a flat-vol model would read the skew premium as a loss for the issuer." if price_bs_q > res_q["price"] else "."),
        ],
    }
    root_find = f"Brent on [{lo}, {hi}], xtol 1e-7, same seed for every sigma; stderr = sqrt(se_lv^2 + se_bs^2) / slope"
    if sigma_star is not None:
        implied_block = {
            "flat_sigma": float(sigma_star),
            "stderr": float(sigma_star_se),
            "coupon_target_local_vol": est((c_solved, c_se)),
            "coupon_at_root": est((c_star, c_star_se)),
            "slope_coupon_per_vol_point": float(slope / 100.0),
            "root_find": root_find
            + (f"; the sweep range [{lo0}, {hi0}] does not bracket the local-vol coupon, so the bracket was widened (bracket_widening)" if widening else ""),
        }
    else:  # no root: the block stays null with the reason
        implied_block = {
            "flat_sigma": None,
            "stderr": None,
            "coupon_target_local_vol": est((c_solved, c_se)),
            "coupon_at_root": None,
            "slope_coupon_per_vol_point": None,
            "root_find": f"no root: the flat Black-Scholes coupons at the ends of [{lo}, {hi}], the last bracket tried, do not bracket the local-vol coupon (bracket_widening)",
            "unavailable_reason": star_reason,
        }
    if widening is not None:
        implied_block["bracket_widening"] = widening
    flat_block = {
        "model": "flat_bs",
        "n_paths": int(mc["n_paths"]),
        "seed": int(mc["seed"]),
        "antithetic": bool(anti),
        "sampling": "exact log-normal at the observation dates on the market forward curve",
        "variants": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in flat.items()},
        "implied_flat_vol_of_note": implied_block,
        "coupon_vs_flat_vol": sweep,
        "skew_effect": skew_effect,
    }

    # Funding spread (discounting only), same paths
    funding = []
    _, _, infl0 = coupon_with_influence(red_lv, ann_lv, target_price, anti)
    for s in FUNDING_SPREADS:
        out_s = price_paths(perf_lv, market, spec, PricingSettings("local_vol", funding_spread=s, target_price=target_price), mc)
        red_s, ann_s = leg_values(perf_lv, spec, discount_factors(market, spec, s))
        c_s, c_s_se, infl_s = coupon_with_influence(red_s, ann_s, target_price, anti)
        assert abs(c_s - out_s["coupon"]) < 1e-12, "path-level coupon differs from the pricer's"
        d_se = mc_estimate(infl_s - infl0, anti)[1]
        funding.append(
            {
                "spread_bp": 1e4 * s,
                "coupon_solved": est((out_s["coupon"], out_s["coupon_stderr"])),
                "coupon_quoted": round_down_coupon(out_s["coupon"]),
                "difference_to_zero_spread_bp": est((1e4 * (c_s - c_solved), 1e4 * d_se)),
                "expected_life_years": float(out_s["expected_life_years"]),
            }
        )
    funding_block = {
        "convention": "issuer funding spread, continuously compounded, added to the zero rate of the discount factors only: DF(t) exp(-s t); same paths for every spread",
        "rows": funding,
        "note_interpretation": f"a wider spread lowers the PV of every cash flow, so the coupon that restores the {100 * target_price:g}% target model value is higher: "
        f"the investor is paid for the issuer's funding level, which a structurer can pass on while keeping the {100 * (1.0 - target_price):g}% margin to par",
    }

    # Issuer economics: the same paths discounted on the funding-spread and ECB curves
    issuer_block = issuer_economics(perf_lv, market, spec, target_price, anti, FUNDING_SPREADS, reference_rates)
    issuer_block["checks"] = {
        "max_abs_coupon_difference_to_funding_spread_rows": float(max(abs(a["coupon_solved"]["value"] - b["coupon_solved"]["value"]) for a, b in zip(issuer_block["rows"], funding))),
        "risk_free_value_at_zero_spread_equals_target": bool(issuer_block["rows"][0]["risk_free_value_at_coupon"]["value"] == target_price),
        "credit_premium_rises_with_the_spread": bool(all(b["investor_credit_premium"]["value"] > a["investor_credit_premium"]["value"] for a, b in zip(issuer_block["rows"], issuer_block["rows"][1:]))),
    }

    # Time-step cross-check: same seed and paths on another Euler grid; None if there is none or it equals the headline grid
    steps_ref = mc_steps_per_year(mc)
    timestep_block = None
    if timestep_check_steps and timestep_check_steps != steps_ref:
        t1 = time.perf_counter()
        mc_chk = {**mc, "steps_per_year": int(timestep_check_steps)}
        perf_chk = simulate_perf(market, spec, "local_vol", mc=mc_chk)
        res_chk = price_paths(perf_chk, market, spec, lv_set, mc_chk)
        red_k, ann_k = leg_values(perf_chk, spec, df0)
        c_k, c_k_se, infl_k = coupon_with_influence(red_k, ann_k, target_price, anti)
        del perf_chk
        assert abs(c_k - res_chk["coupon"]) < 1e-12
        # Paired on the same seed, but each grid uses one normal per step, so the two Brownian paths are only
        # partly coupled; the reading also gives the independent-sample standard error.
        d_k = mc_estimate(infl_k - infl0, anti)[1]
        q_k = round_down_coupon(c_k)
        # Same comparison on independent seeds: one paired difference is one draw of the noise
        extra = []
        n_extra = int(min(timestep_extra_paths, mc["n_paths"]))
        for seed in timestep_extra_seeds:
            row = {"seed": int(seed), "n_paths": n_extra}
            infl = {}
            for key, steps in (("headline", steps_ref), ("check", int(timestep_check_steps))):
                mc_s = {**mc, "n_paths": n_extra, "seed": int(seed), "steps_per_year": steps}
                red_s, ann_s = leg_values(simulate_perf(market, spec, "local_vol", mc=mc_s), spec, df0)
                c_s, c_s_se, infl[key] = coupon_with_influence(red_s, ann_s, target_price, anti)
                row[f"coupon_solved_{key}_grid"] = est((c_s, c_s_se))
            diff = row["coupon_solved_check_grid"]["value"] - row["coupon_solved_headline_grid"]["value"]
            row["difference_check_minus_headline_bp"] = est((1e4 * diff, 1e4 * mc_estimate(infl["check"] - infl["headline"], anti)[1]))
            extra.append(row)
        diffs = [(1e4 * (c_k - c_solved), 1e4 * d_k)] + [(r["difference_check_minus_headline_bp"]["value"], r["difference_check_minus_headline_bp"]["stderr"]) for r in extra]
        pooled_diff = pool_estimates([d[0] for d in diffs], [d[1] for d in diffs])
        heads = [(c_solved, c_se)] + [(r["coupon_solved_headline_grid"]["value"], r["coupon_solved_headline_grid"]["stderr"]) for r in extra]
        pooled_head = pool_estimates([h[0] for h in heads], [h[1] for h in heads])
        pooled_quoted = round_down_coupon(pooled_head["value"])
        timestep_block = {
            "headline_steps_per_year": steps_ref,
            "check_steps_per_year": int(timestep_check_steps),
            "n_paths": int(mc["n_paths"]),
            "seed": int(mc["seed"]),
            "coupon_solved_headline": est((c_solved, c_se)),
            "coupon_solved_check": est((c_k, c_k_se)),
            "difference_check_minus_headline_bp": est((1e4 * (c_k - c_solved), 1e4 * d_k)),
            "coupon_quoted_headline": c_quoted,
            "coupon_quoted_on_check_grid": q_k,
            "quoted_coupon_differs": bool(q_k != c_quoted),
            "independent_seeds": extra,
            "pooled_difference_check_minus_headline_bp": pooled_diff,
            "pooled_coupon_solved_headline_grid": {
                **pooled_head,
                "coupon_quoted": pooled_quoted,
                "rounding_stability": rounding_stability(pooled_head["value"], pooled_quoted, pooled_head["stderr"]),
            },
            "runtime_seconds": float(time.perf_counter() - t1),
        }
        timestep_block["reading"] = timestep_reading(timestep_block)
        log(f"time-step check {timestep_check_steps} steps/y: coupon {100 * c_k:.4f}% +- {1e4 * c_k_se:.2f} bp, quoted {100 * q_k:.2f}%; pooled difference {pooled_diff['value']:+.2f} +- {pooled_diff['stderr']:.2f} bp")

    greeks_block = greeks_section(market, spec_q, greeks_mc, notional, log, headline_mc=mc) if include_greeks else None

    # Price as a function of the coupon (affine, so exact), on a grid that holds both solved coupons
    coupon_grid = coupon_curve_grid((c_solved, bs5["_res"]["coupon"]))
    price_lv, price_lv_se = price_curve(red_lv, ann_lv, coupon_grid, anti)
    price_bs, price_bs_se = price_curve(red_bs5, ann_bs5, coupon_grid, anti)

    obs = spec.obs_times()
    perf_t = perf_lv[:, -1]
    alive = cashflow_components(perf_lv, spec).end_obs == spec.n_obs - 1
    metrics = {
        "valuation_date": market.valuation_date.isoformat(),
        "spot": float(market.spot),
        "spec": asdict(spec_q),
        "spec_note": "coupon_rate is the quoted coupon; the 8% default of BASE_SPEC is a placeholder that every solve overrides",
        "target_price": float(target_price),
        "model": "local_vol",
        "coupon_solved": float(c_solved),
        "coupon_solved_stderr": float(c_se),
        "coupon_quoted": float(c_quoted),
        "coupon_quoted_rule": f"coupon_solved rounded down to the nearest {QUOTE_STEP_BP:g} bp",
        "coupon_rounding_stability": rounding_stability(c_solved, c_quoted, c_se),
        "price_at_quoted": float(res_q["price"]),
        "price_at_quoted_stderr": float(res_q["stderr"]),
        "issuer_margin_at_quoted": est((1.0 - res_q["price"], res_q["stderr"])),
        "issuer_margin_at_solved_coupon": float(1.0 - target_price),
        "mc": {
            "n_paths": int(mc["n_paths"]),
            "steps_per_year": steps_ref,
            "seed": int(mc["seed"]),
            "antithetic": bool(anti),
            "runtime_seconds": float(runtime),
            "runtime_note": f"wall time of the {mc['n_paths']:,}-path local-vol simulation at {steps_ref} steps per year plus the pricer call, on a machine shared with other processes: indicative",
            "coupon_stderr_bp": float(1e4 * c_se),
            "stderr_target_bp": float(stderr_target_bp),
            "stderr_target_met": bool(1e4 * c_se <= stderr_target_bp),
            "n_paths_requested": n_requested,
            "max_paths": cap,
            "paths_escalated": bool(int(mc["n_paths"]) != n_requested),
            "escalation": escalation,
            "escalation_rule": escalation_rule(cap, stderr_target_bp),
        },
        "legs_at_solved_coupon": {
            "redemption_leg": est((res_lv["redemption_leg"], res_lv["redemption_leg_stderr"])),
            "coupon_annuity": est((res_lv["coupon_annuity"], res_lv["coupon_annuity_stderr"])),
        },
        "decomposition": dec_lv,
        "terminal_distribution_vs_surface": {
            "maturity_years": t_obs,
            "lowest_quoted_log_moneyness": k_low,
            "lowest_fitted_strike_over_initial_level": float(f_t * math.exp(k_low) / market.spot),
            "lowest_fitted_strike_definition": LOWEST_FITTED_STRIKE_DEFINITION,
            "rows": tail_check,
            "max_relative_difference": float(max(abs(r["local_vol_mc"]["value"] / r["surface_implied"] - 1.0) for r in tail_check)),
            "reading": "P(S_T < F e^k): the local-vol paths reproduce the surface-implied distribution, including below the lowest strike kept in the fit, "
            "where it is the extrapolation of the fitted surface that carries the mass; the residual differences are of the order of the weak error of the Euler scheme in the wing, "
            "an attribution this table does not test",
        },
        "static_view": static_view(spec),
        "flat_bs": flat_block,
        "greeks": greeks_block,
        "funding_spread": funding_block,
        "issuer_economics": issuer_block,
        "levels_in_index_points": levels_in_index_points(spec, market.spot),
        "observation_schedule": observation_schedule(spec, market.valuation_date, market.spot),
        "timestep_check": timestep_block,
        "market_summary": {
            "atm_forward_vol_by_maturity": {f"{T:g}y": atm_forward_vol(market, float(T)) for T in obs},
            "discount_factors_at_observations": df0.tolist(),
            "forwards_at_observations": np.asarray(market.fwd(obs)).tolist(),
        },
    }
    arrays = {
        "obs_times": obs,
        "terminal_perf_alive": perf_t[alive],
        "n_paths": int(perf_t.size),
        "coupon_grid": coupon_grid,
        "price_lv": price_lv,
        "price_lv_se": price_lv_se,
        "price_bs": price_bs,
        "price_bs_se": price_bs_se,
        "end_probability_lv": [e["probability"] for e in dec_lv["end_probability_by_observation"]],
        "end_probability_bs": [e["probability"] for e in bs5["_dec"]["end_probability_by_observation"]],
        "loss_lv": mat_l["p_capital_loss"],
        "loss_bs": mat_b["p_capital_loss"],
    }
    return PricingRun(metrics, arrays)
