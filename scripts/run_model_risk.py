"""Model risk of the local-vol coupon: Heston calibration and a stochastic-local-vol (SLV) band over the mixing fraction.

Usage: uv run python scripts/run_model_risk.py [--workers N] [--date YYYY-MM-DD]
(default --workers: DEFAULT_WORKERS, printed by --help; the value used is recorded in model_risk.json settings.workers)

Writes results/metrics/model_risk.json, results/figures/model_risk_coupon_vs_mixing.png and model_risk_forward_skew.png.
- heston: Heston fit (COS pricer, vega-weighted least squares) to the out-of-the-money Eurex quotes of 0.5y to 6y expiry.
- leverage: particle-method leverage for every mixing fraction eta, and two repricing gates against local-vol Monte Carlo on
  the same grid and normals: repricing_check (|error| <= max(tolerance, 3 paired SE)) and repricing_check_v2
  (autocall.mc.slv.GATE_V2_RULE: resolved points only, Bonferroni threshold, coverage of the product strikes).
- coupon_by_mixing: the coupon solved for TARGET_PRICE for each eta and its paired difference to local vol (common random
  numbers); band_bp is the range of those differences, quotable only when repricing_check_v2 passed.
- heston_pure, parameter_sensitivity (bumps outside the HestonParams domain are not run, never clipped), grid_check,
  calibration_noise (leverage re-calibrated on other particle seeds), scheme_check (full truncation against QE) and
  forward_skew (1y -> 2y forward-start options).

The jobs run in a process pool (spawn, one market per worker, AUTOCALL_MC_WORKERS=1 inside each); results do not depend on --workers.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, replace

import numpy as np
from scipy.special import ndtr

from autocall.analysis.config import BASE_SPEC, REFERENCE_MC, TARGET_PRICE
from autocall.analysis.pricer import discount_factors
from autocall.market import load_market
from autocall.market.heston import LOWER, T_MAX_CALIBRATION, T_MIN_CALIBRATION, UPPER, HestonParams, calibrate_heston, implied_vols
from autocall.market.implied import black76_vega
from autocall.mc import price_note, simulate_local_vol
from autocall.mc.slv import (
    BANDWIDTH_RULE,
    DEFAULT_SCHEME,
    DIGITAL_STRIKES,
    DIGITAL_TOL,
    GATE_V2_RULE,
    N_SE,
    PRODUCT_VANILLA_STRIKES,
    PSI_C,
    SHRINKAGE,
    VANILLA_Z,
    VOL_TOL,
    VarianceFactor,
    calibrate_leverage,
    digital_check,
    forward_start_vols,
    gate_v2_points,
    repricing_gate_v2,
    simulate_heston,
    simulate_slv,
    strike_vanilla_check,
    summarize_checks,
    vanilla_check,
)
from autocall.plotting import GREEN, GREY, INDIGO, INK, ONE_COL, ROSE, TWO_COL, label_lines, plt, save
from autocall.product import cashflow_components, mc_estimate
from autocall.results import save_metrics

ETAS = (0.0, 0.25, 0.5, 0.75, 1.0)
# Pricing paths four times REFERENCE_MC's, on its seed, on a grid twice as fine.
MODEL_RISK_MC = {"n_paths": 1_600_000, "steps_per_year": 504, "seed": REFERENCE_MC["seed"], "antithetic": True}
GRID_CHECK_STEPS = REFERENCE_MC["steps_per_year"]  # eta = 1 repeated on the reference grid
N_PARTICLES = 800_000
CALIBRATION_SEED = REFERENCE_MC["seed"] + 1  # particles independent of the pricing paths (separate passes)
REPLICATE_CALIBRATION_SEEDS = (CALIBRATION_SEED + 1, CALIBRATION_SEED + 2)  # leverage re-calibrated on other particles
REPLICATE_CALIBRATION_SEED = REPLICATE_CALIBRATION_SEEDS[0]  # first eta = 1 replicate (calibration_noise_check)
NOISE_ETAS = (0.5, 1.0)  # calibration_noise: two replicates at each
SCHEME_CHECK = "full_truncation"  # scheme_check: eta = 1 with this variance scheme against the default (QE)
SCRIPT = "scripts/run_model_risk.py"
SENSITIVITIES = (  # (name, parameter, bump, mode) at eta = 1; normalised xi unchanged, leverage recalibrated
    ("rho_plus_0.2", "rho", 0.2, "add"),
    ("rho_minus_0.2", "rho", -0.2, "add"),
    ("kappa_x0.5", "kappa", 0.5, "mul"),
    ("kappa_x2", "kappa", 2.0, "mul"),
)
# Result keys of a parameter_sensitivity entry; null when the bump is not run (see bump_outside_reason).
SENSITIVITY_RESULT_KEYS = ("heston_params", "factor", "feller_ratio_of_factor", "coupon", "stderr", "minus_lv_bp", "minus_base_eta_1_bp", "repricing", "repricing_v2", "quotable")
FORWARD_MONEYNESS = tuple(float(m) for m in np.round(np.arange(0.80, 1.2001, 0.05), 2))
FORWARD_DATES = (1.0, 2.0)
DEFAULT_WORKERS = 6
# SETTINGS_PROBE and FIRST_RUN are quoted in the assumptions.
SETTINGS_PROBE: dict = {
    "probes": [
        {"n_particles": 1_600_000, "seconds": 369.2, "calibration_seconds": 207.4, "load_average_start": [6.17, 5.97, 4.11], "load_average_end": [5.78, 6.69, 5.24]},
        {"n_particles": 1_200_000, "seconds": 550.9, "calibration_seconds": 226.5, "load_average_start": [5.25, 6.42, 5.2], "load_average_end": [14.11, 16.19, 11.0]},
    ],
    "n_paths": 1_600_000,
    "steps_per_year": 504,
    "date": "2026-10-27",
    "extrapolation": (
        "estimate, not a measurement: with probe 1's costs split linearly (calibration in proportion to the particles, pricing to "
        "the paths), the 19 jobs on 6 workers take about 820 s at 1,600,000 particles, 760 s at 1,200,000 and 650 s at 800,000, "
        "before post-processing; probe 2 ran 1.5 times slower under load 14 to 16 from the other jobs of the machine"
    ),
    "chosen_n_particles": 800_000,
}
FIRST_RUN: dict = {
    "wall_seconds": 2130.2,
    "load_average_start": [6.81, 13.32, 10.42],
    "load_average_end": [61.2, 118.61, 128.75],
    "max_one_minute_load_at_job_ends": 166.83,
    "defect": "failing_points[*].z held error / SE instead of the moneyness z (z-grid vanillas)",
}

T_START = time.perf_counter()
_MARKET = None  # per worker process


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T_START:7.1f}s, load {os.getloadavg()[0]:.1f}] {msg}", flush=True)


def load_average() -> list[float]:
    return [round(v, 2) for v in os.getloadavg()]


def _py(o):
    """JSON-safe copy (numpy scalars and arrays to Python; NaN to None)."""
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


def _init_worker(date: str | None) -> None:
    os.environ["AUTOCALL_MC_WORKERS"] = "1"  # the pool is the parallelism
    global _MARKET
    _MARKET = load_market(date)
    _ = _MARKET.local_vol_model  # tabulated once per worker


def _run_job(job: dict) -> dict:
    """One simulation job; returns the performances at the observation dates and its timings."""
    m = _MARKET
    obs = BASE_SPEC.obs_times()
    mc = job["mc"]
    t0, load0 = time.perf_counter(), load_average()
    out: dict = {"label": job["label"], "kind": job["kind"]}
    if job["kind"] == "lv":
        out["perf"] = simulate_local_vol(m.local_vol, m.fwd, m.spot, obs, mc["n_paths"], mc["steps_per_year"], seed=mc["seed"], antithetic=mc["antithetic"])
    elif job["kind"] == "slv":
        hp = HestonParams(**job["heston"])
        scheme = job.get("scheme", DEFAULT_SCHEME)
        lev = calibrate_leverage(m, hp, job["eta"], job["n_particles"], job["calibration_seed"], obs, mc["steps_per_year"], antithetic=True, scheme=scheme)
        out["calibration_seconds"] = time.perf_counter() - t0
        out["perf"] = simulate_slv(lev, VarianceFactor.from_heston(hp), job["eta"], m.fwd, m.spot, obs, mc["n_paths"], mc["steps_per_year"], seed=mc["seed"], antithetic=mc["antithetic"])
        out["leverage"] = lev.summary()
    elif job["kind"] == "heston":
        out["perf"] = simulate_heston(HestonParams(**job["heston"]), m.fwd, m.spot, obs, mc["n_paths"], mc["steps_per_year"], seed=mc["seed"], antithetic=mc["antithetic"])
    else:
        raise ValueError(job["kind"])
    out["seconds"] = time.perf_counter() - t0
    out["load_average_start"], out["load_average_end"] = load0, load_average()
    return out


# Post-processing


def coupon_entry(priced: dict, perf: np.ndarray, ref: dict) -> dict:
    """Coupon, its standard error, the paired difference to `ref` (bp) and the legs."""
    cf = cashflow_components(perf, BASE_SPEC)
    ends = [mc_estimate((cf.end_obs == i).astype(float), True) for i in range(BASE_SPEC.n_obs)]
    diff_se = mc_estimate(priced["coupon_influence"] - ref["coupon_influence"], True)[1]
    return {
        "coupon": priced["coupon"],
        "stderr": priced["coupon_stderr"],
        "minus_lv_bp": {"value": 1e4 * (priced["coupon"] - ref["coupon"]), "paired_stderr": 1e4 * diff_se},
        "end_probability": [e[0] for e in ends],
        "end_probability_stderr": [e[1] for e in ends],
        "expected_life_years": priced["expected_life_years"],
        "legs": {
            "redemption_leg": priced["redemption_leg"],
            "redemption_leg_stderr": priced["redemption_leg_stderr"],
            "coupon_annuity": priced["coupon_annuity"],
            "coupon_annuity_stderr": priced["coupon_annuity_stderr"],
        },
    }


def paired_bp(a: dict, b: dict) -> dict:
    """1e4 (coupon_a - coupon_b) with the paired standard error (same random numbers)."""
    return {"value": 1e4 * (a["coupon"] - b["coupon"]), "paired_stderr": 1e4 * mc_estimate(a["coupon_influence"] - b["coupon_influence"], True)[1]}


def surface_view(dig: list[dict], van: list[dict]) -> list[dict]:
    """Per date: both samples against the surface (digitals with the SLV standard error; vanillas on the resolved strikes)."""
    rows = []
    for T in sorted({r["T"] for r in dig}):
        d = [r for r in dig if r["T"] == T]
        w = max(d, key=lambda r: abs(r["error_vs_surface_pct_points"]))
        v = [r for r in van if r["T"] == T and r["resolved"] and r["error_vs_surface_vol_points"] is not None]
        rows.append(
            {
                "T": T,
                "digital_max_abs_error_vs_surface_pct_points": abs(w["error_vs_surface_pct_points"]),
                "digital_error_vs_surface_stderr_pct_points": w["stderr_vs_surface_pct_points"],
                "digital_strike": w["strike"],
                "digital_reference_max_abs_error_vs_surface_pct_points": max(abs(r["reference_error_vs_surface_pct_points"]) for r in d),
                "digital_passed_vs_surface": all(abs(r["error_vs_surface_pct_points"]) <= max(100 * DIGITAL_TOL, N_SE * r["stderr_vs_surface_pct_points"]) for r in d),
                "vanilla_max_abs_error_vs_surface_vol_points_resolved": max((abs(r["error_vs_surface_vol_points"]) for r in v), default=None),
                "vanilla_reference_max_abs_error_vs_surface_vol_points_resolved": max(
                    (abs(r["reference_error_vs_surface_vol_points"]) for r in v if r["reference_error_vs_surface_vol_points"] is not None), default=None
                ),
            }
        )
    return rows


def run_checks(perf: np.ndarray, ref: np.ndarray, market) -> dict:
    """Both gates on one run: the repricing_check summary and the v2 verdict (same points plus the product-strike vanillas)."""
    obs = BASE_SPEC.obs_times()
    dig = digital_check(perf, ref, obs, DIGITAL_STRIKES, True, market)
    van = vanilla_check(perf, ref, market, obs, True)
    strike = strike_vanilla_check(perf, ref, market, obs, PRODUCT_VANILLA_STRIKES, True)
    v2 = repricing_gate_v2(gate_v2_points(dig, van, strike), obs)
    v2.pop("rule_text")  # published once, at leverage.repricing_check_v2.rule_text
    return {"summary": summarize_checks(dig, van), "vs_surface": surface_view(dig, van), "digital_rows": dig, "vanilla_rows": van, "strike_vanilla_rows": strike, "v2": v2}


def gate_v2_brief(check: dict, with_failing: bool = True) -> dict:
    """The v2 verdict of one run without the unresolved-point list; the failing points only if with_failing."""
    v2 = check["v2"]
    out = {
        "passed": v2["passed"],
        "reason": v2["reason"],
        "m": v2["m"],
        "z_B": v2["z_B"],
        "n_points": v2["n_points"],
        "n_unresolved": v2["n_unresolved"],
        "n_failing": len(v2["failing_points"]),
        "coverage_met": v2["coverage"]["met"],
        "coverage_missing": v2["coverage"]["missing"],
    }
    if with_failing:
        out["failing_points"] = v2["failing_points"]
    return out


def verdict_fields(check: dict) -> dict:
    """Both gate verdicts of a variant and its individual quotability (decided by the v2 rule)."""
    quotable = bool(check["v2"]["passed"])
    return {"repricing": gate_brief(check), "repricing_v2": gate_v2_brief(check), "quotable": quotable, "verdict": "quotable" if quotable else "not quotable"}


def combine_gate(summaries: dict[str, dict]) -> dict:
    """Worst point per observation date over several runs (labels), and the joint pass flag."""
    first = next(iter(summaries.values()))
    digital, vanilla = [], []
    for i, row in enumerate(first["digital_max_abs_error_pct_points"]):
        cands = [(lab, s["digital_max_abs_error_pct_points"][i]) for lab, s in summaries.items()]
        lab, w = max(cands, key=lambda c: c[1]["max_abs_error_pct_points"])
        digital.append(
            {
                "T": row["T"],
                "max_abs_error_pct_points": w["max_abs_error_pct_points"],
                "error_pct_points": w["error_pct_points"],
                "stderr_pct_points": w["stderr_pct_points"],
                "strike": w["strike"],
                "eta": lab,
                "n_points": sum(c[1]["n_points"] for c in cands),
                "n_failed": sum(c[1]["n_failed"] for c in cands),
                "n_failed_unresolved": sum(c[1]["n_failed_unresolved"] for c in cands),
                "passed": all(c[1]["passed"] for c in cands),
            }
        )
    for i, row in enumerate(first["vanilla_max_abs_error_vol_points_4sd"]):
        cands = [(lab, s["vanilla_max_abs_error_vol_points_4sd"][i]) for lab, s in summaries.items()]
        lab, w = max(cands, key=lambda c: np.inf if c[1]["max_abs_error_vol_points"] is None else c[1]["max_abs_error_vol_points"])
        res = [c for c in cands if c[1]["max_abs_error_vol_points_resolved"] is not None]
        lab_r, wr = max(res, key=lambda c: c[1]["max_abs_error_vol_points_resolved"]) if res else (None, None)
        vanilla.append(
            {
                "T": row["T"],
                "max_abs_error_vol_points": w["max_abs_error_vol_points"],
                "error_vol_points": w["error_vol_points"],
                "stderr_vol_points": w["stderr_vol_points"],
                "z": w["z"],
                "eta": lab,
                "max_abs_error_vol_points_resolved": wr["max_abs_error_vol_points_resolved"] if wr else None,
                "z_resolved": wr["z_resolved"] if wr else None,
                "eta_resolved": lab_r,
                "resolved_z_range_narrowest": min(
                    (c[1]["resolved_z_range"] for c in cands if c[1]["resolved_z_range"]), key=lambda r: r[1] - r[0], default=None
                ),
                "n_points": sum(c[1]["n_points"] for c in cands),
                "n_resolved": sum(c[1]["n_resolved"] for c in cands),
                "n_failed": sum(c[1]["n_failed"] for c in cands),
                "n_failed_unresolved": sum(c[1]["n_failed_unresolved"] for c in cands),
                "passed": all(c[1]["passed"] for c in cands),
            }
        )
    return {
        "digital_max_abs_error_pct_points": digital,
        "vanilla_max_abs_error_vol_points_4sd": vanilla,
        "passed": all(r["passed"] for r in digital) and all(r["passed"] for r in vanilla),
    }


def failing_points(check: dict, label: str | None = None) -> list[dict]:
    """Every point of one run that fails the pass rule, with its resolution and (vanillas) in-the-money path count."""
    out = []
    for r in check["digital_rows"]:
        if not r["passed"]:
            out.append({"kind": "digital", "T": r["T"], "strike": r["strike"], "error_pct_points": r["error_pct_points"], "stderr_pct_points": r["stderr_pct_points"], "resolved": r["resolved"]})
    for r in check["vanilla_rows"]:
        if r["passed"] is not True:
            out.append(
                {"kind": r["kind"], "T": r["T"], "z": r["z"], "error_vol_points": r["error_vol_points"], "stderr_vol_points": r["stderr_vol_points"], "resolved": r["resolved"], "n_paths_in_the_money": r["n_paths_in_the_money"]}
            )
    if label is not None:
        out = [{"eta": label, **r} for r in out]
    return out


def gate_brief(check: dict) -> dict:
    """Pass flag and the worst digital and resolved-vanilla errors of one run, for the sensitivity tables."""
    s = check["summary"]
    d = max(s["digital_max_abs_error_pct_points"], key=lambda r: r["max_abs_error_pct_points"])
    res = [r for r in s["vanilla_max_abs_error_vol_points_4sd"] if r["max_abs_error_vol_points_resolved"] is not None]
    v = max(res, key=lambda r: r["max_abs_error_vol_points_resolved"]) if res else None
    return {
        "passed": s["passed"],
        "n_failed": sum(r["n_failed"] for r in s["digital_max_abs_error_pct_points"]) + sum(r["n_failed"] for r in s["vanilla_max_abs_error_vol_points_4sd"]),
        "n_failed_unresolved": sum(r["n_failed_unresolved"] for r in s["digital_max_abs_error_pct_points"])
        + sum(r["n_failed_unresolved"] for r in s["vanilla_max_abs_error_vol_points_4sd"]),
        "failing_points": failing_points(check),
        "digital_max_abs_error_pct_points": d["max_abs_error_pct_points"],
        "digital_stderr_pct_points": d["stderr_pct_points"],
        "digital_at": {"T": d["T"], "strike": d["strike"]},
        "vanilla_max_abs_error_vol_points_resolved": v["max_abs_error_vol_points_resolved"] if v else None,
        "vanilla_at": {"T": v["T"], "z": v["z_resolved"]} if v else None,
    }


def forward_skew(market, perf_lv: np.ndarray, perf_by_eta: dict[float, np.ndarray]) -> dict:
    """Forward-start vols on (S_2y / F_2y) / (S_1y / F_1y): local vol, SLV by eta, slv minus lv with paired SE."""
    obs = list(BASE_SPEC.obs_times())
    i1, i2 = obs.index(FORWARD_DATES[0]), obs.index(FORWARD_DATES[1])
    f1, f2 = float(market.fwd(FORWARD_DATES[0])) / market.spot, float(market.fwd(FORWARD_DATES[1])) / market.spot
    tau = FORWARD_DATES[1] - FORWARD_DATES[0]
    lv_rows = forward_start_vols(perf_lv, f1, f2, i1, i2, tau, FORWARD_MONEYNESS)

    def payoff(perf, mny):
        r = (perf[:, i2] / f2) / (perf[:, i1] / f1)
        return np.maximum(r - mny, 0.0) if mny >= 1.0 else np.maximum(mny - r, 0.0)

    by_eta = {}
    for eta, perf in perf_by_eta.items():
        rows = forward_start_vols(perf, f1, f2, i1, i2, tau, FORWARD_MONEYNESS)
        diff, diff_se = [], []
        for mny, r_s, r_l in zip(FORWARD_MONEYNESS, rows, lv_rows):
            if r_s["vol"] is None or r_l["vol"] is None:
                diff.append(None)
                diff_se.append(None)
                continue
            se = mc_estimate(payoff(perf, mny) - payoff(perf_lv, mny), True)[1] / float(black76_vega(1.0, mny, tau, r_l["vol"], 1.0))
            diff.append(100.0 * (r_s["vol"] - r_l["vol"]))
            diff_se.append(100.0 * se)
        by_eta[str(eta)] = {"vol": [r["vol"] for r in rows], "stderr": [r["stderr"] for r in rows], "minus_lv_vol_points": diff, "minus_lv_paired_stderr_vol_points": diff_se}
    surf = np.asarray(market.surface.implied_vol(np.log(np.array(FORWARD_MONEYNESS)), FORWARD_DATES[0]), dtype=float)
    j90, j110 = FORWARD_MONEYNESS.index(0.9), FORWARD_MONEYNESS.index(1.1)

    def skew(vols):
        return None if vols[j90] is None or vols[j110] is None else 100.0 * (vols[j90] - vols[j110])

    eta1 = by_eta[str(1.0)]
    skew_diff_se = mc_estimate(
        (payoff(perf_by_eta[1.0], 0.9) - payoff(perf_lv, 0.9)) / float(black76_vega(1.0, 0.9, tau, lv_rows[j90]["vol"], 1.0))
        - (payoff(perf_by_eta[1.0], 1.1) - payoff(perf_lv, 1.1)) / float(black76_vega(1.0, 1.1, tau, lv_rows[j110]["vol"], 1.0)),
        True,
    )[1]
    return {
        "start_years": FORWARD_DATES[0],
        "expiry_years": FORWARD_DATES[1],
        "moneyness": list(FORWARD_MONEYNESS),
        "lv_vol": [r["vol"] for r in lv_rows],
        "lv_stderr": [r["stderr"] for r in lv_rows],
        "slv_vol": eta1["vol"],
        "slv_stderr": eta1["stderr"],
        "slv_eta": 1.0,
        "slv_minus_lv_vol_points": eta1["minus_lv_vol_points"],
        "slv_minus_lv_paired_stderr_vol_points": eta1["minus_lv_paired_stderr_vol_points"],
        "slv_by_eta": by_eta,
        "spot_start_1y_surface_vol": surf.tolist(),
        "skew_90_minus_110_vol_points": {
            "lv": skew([r["vol"] for r in lv_rows]),
            "slv_eta_1": skew(eta1["vol"]),
            "slv_minus_lv_paired_stderr": 100.0 * skew_diff_se,
            "spot_start_1y_surface": 100.0 * (surf[j90] - surf[j110]),
        },
    }


def heston_vanilla_misfit(market, hp: HestonParams) -> list[dict]:
    """Heston (COS) implied vols against the surface on the 4-sd strike grid of the repricing gate, per observation date."""
    rows = []
    z = np.asarray(VANILLA_Z, dtype=float)
    for T in BASE_SPEC.obs_times():
        sigma_atm = float(np.asarray(market.surface.implied_vol(np.array([0.0]), T)).ravel()[0])
        k = z * sigma_atm * np.sqrt(T)
        err = 100.0 * (implied_vols(k, float(T), hp) - np.asarray(market.surface.implied_vol(k, T), dtype=float))
        rows.append(
            {
                "T": float(T),
                "rmse_vol_points": float(np.sqrt(np.nanmean(err**2))),
                "max_abs_vol_points": float(np.nanmax(np.abs(err))),
                "atm_vol_points": float(err[z.size // 2]),
                "z_of_max": float(z[int(np.nanargmax(np.abs(err)))]),
            }
        )
    return rows


# Figures


MINUS = "−"
SYMBOL = {"rho": r"$\rho$", "kappa": r"$\kappa$"}


def variant_label(s: dict) -> str:
    """'$\\rho$ + 0.2', '$\\kappa$ x 0.5' from the parameter, bump and mode of a sensitivity entry."""
    sym = SYMBOL.get(s["parameter"], s["parameter"])
    if s.get("mode", "additive") == "multiplicative":
        text = f"{sym} $\\times$ {s['bump']:g}"
    else:
        text = f"{sym} {'+' if s['bump'] >= 0 else MINUS} {abs(s['bump']):g}"
    return text if s.get("computed", True) else f"{text} (not run)"


def figure_coupon_vs_mixing(data: dict) -> None:
    rows = data["coupon_by_mixing"]
    eta = np.array([r["eta"] for r in rows])
    val = np.array([r["minus_lv_bp"]["value"] for r in rows])
    se = np.array([r["minus_lv_bp"]["paired_stderr"] for r in rows])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=TWO_COL, sharey=True, gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax.axhline(0.0, color=GREY, linewidth=0.5)
    ax.errorbar(eta, val, yerr=2.0 * se, color=INDIGO, marker="o", elinewidth=0.5, label="SLV")
    first = True
    for e, block in data["calibration_noise"]["by_eta"].items():
        for i, r in enumerate(block["replicates"]):
            # replicates sit just right of their eta so that the two error bars stay apart
            ax.errorbar(
                float(e) + 0.03 * (i + 1), r["minus_lv_bp"]["value"], yerr=2.0 * r["minus_lv_bp"]["paired_stderr"], color=GREY, marker="s",
                markersize=2.5, elinewidth=0.5, linestyle="none", label="other particle seeds" if first else None,
            )
            first = False
    ax.set_xlabel(r"Mixing fraction $\eta$")
    ax.set_ylabel(f"Coupon {MINUS} LV coupon (bp p.a.)")
    ax.set_xticks(list(ETAS))
    note = {"fontsize": 7, "textcoords": "offset points", "bbox": {"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.9}}
    ax.annotate("SLV", (eta[1], val[1]), xytext=(5, 3), ha="left", va="bottom", color=INDIGO, **note)
    reps = next((float(e), b["replicates"]) for e, b in data["calibration_noise"]["by_eta"].items() if b["replicates"])
    top = max(r["minus_lv_bp"]["value"] + 2.0 * r["minus_lv_bp"]["paired_stderr"] for r in reps[1])
    ax.annotate("other particle seeds", (reps[0] + 0.03 * len(reps[1]), top), xytext=(0, 3), ha="left", va="bottom", color=GREY, **note)

    base = rows[-1]
    variants = [("base case", base["minus_lv_bp"], data["leverage"]["repricing_check_v2"]["by_eta"]["1.0"]["passed"])]
    variants += [(variant_label(s), s["minus_lv_bp"], s["quotable"]) for s in data["parameter_sensitivity"]]
    g = data["grid_check"]
    variants.append((f"{g['steps_per_year']} steps/y", g["minus_lv_bp"], g["quotable"]))
    sc = data["scheme_check"]
    variants.append(("full trunc.", sc["minus_lv_bp"], sc["quotable"]))
    bx.axhline(0.0, color=GREY, linewidth=0.5)
    for i, (_, d, ok) in enumerate(variants):
        if d is None:
            continue
        bx.errorbar(i, d["value"], yerr=2.0 * d["paired_stderr"], color=INDIGO, marker="o", elinewidth=0.5, linestyle="none", markerfacecolor=INDIGO if ok else "none")
    # two short lines each instead of slanted labels, so both panels keep their x label at the same height
    bx.set_xticks(range(len(variants)), [v[0].replace(" ", "\n", 1) for v in variants])
    bx.tick_params(axis="x", which="minor", bottom=False, top=False)
    bx.tick_params(axis="x", labelsize=7)
    bx.set_xlim(-0.6, len(variants) - 0.4)
    bx.set_xlabel(r"Variant at $\eta$ = 1")
    # one point of each kind carries the text, the first one drawn
    for kind, text in ((True, "quotable"), (False, "not quotable")):
        i, d = next(((i, d) for i, (_, d, ok) in enumerate(variants) if d is not None and ok == kind), (None, None))
        if d is not None:
            ha, dx = ("left", -3) if i == 0 else ("right", 3) if i == len(variants) - 1 else ("center", 0)
            # below the point when a neighbour sits higher, so the text does not run into its error bar
            near = [variants[j][1]["value"] for j in (i - 1, i + 1) if 0 <= j < len(variants) and variants[j][1] is not None]
            below = any(v > d["value"] for v in near)
            y = d["value"] - 2.0 * d["paired_stderr"] if below else d["value"] + 2.0 * d["paired_stderr"]
            bx.annotate(
                text, (i, y), xytext=(dx, -3 if below else 3), ha=ha, va="top" if below else "bottom", color=INDIGO, **note
            )
    fig.tight_layout()
    save(fig, "model_risk_coupon_vs_mixing.png")


def figure_forward_skew(data: dict) -> None:
    fs = data["forward_skew"]
    m = 100.0 * np.array(fs["moneyness"])

    def arr(v):
        return np.array([np.nan if x is None else 100.0 * x for x in v])

    fig, ax = plt.subplots(figsize=ONE_COL)
    ax.plot(m, arr(fs["spot_start_1y_surface_vol"]), color=INK, linestyle="--", label="spot-start 1y")
    # the SLV points are shifted by 0.4 strike point each side so that the error bars do not overlap
    series = [
        (m, fs["lv_vol"], fs["lv_stderr"], INDIGO, "o", "LV"),
        (m - 0.4, fs["slv_by_eta"]["0.5"]["vol"], fs["slv_by_eta"]["0.5"]["stderr"], GREEN, "s", r"SLV $\eta$ = 0.5"),
        (m + 0.4, fs["slv_vol"], fs["slv_stderr"], ROSE, "^", r"SLV $\eta$ = 1"),
    ]
    for x, vol, err, color, marker, label in series:
        ax.errorbar(x, arr(vol), yerr=2.0 * arr(err), fmt="none", ecolor=color, elinewidth=0.5)
        ax.plot(x, arr(vol), color=color, marker=marker, label=label)
    ax.set_xlabel("Forward-start strike (%)")
    ax.set_ylabel(r"Implied vol, 1y$\to$2y (%)")
    label_lines(ax, pad=6.0, fontsize=7)
    save(fig, "model_risk_forward_skew.png")


# Main


def bump_value(hp: HestonParams, parameter: str, bump: float, mode: str) -> float:
    """The bumped parameter: value + bump (mode "add") or value x bump (mode "mul")."""
    value = getattr(hp, parameter)
    return value + bump if mode == "add" else value * bump


def bumped(hp: HestonParams, parameter: str, bump: float, mode: str) -> HestonParams:
    """hp with `parameter` bumped (bump_value); raises ValueError outside the HestonParams domain (see bump_outside_reason)."""
    return replace(hp, **{parameter: bump_value(hp, parameter, bump, mode)})


def bump_outside_reason(hp: HestonParams, parameter: str, bump: float, mode: str) -> str | None:
    """None when the bump runs; otherwise why it is not run.

    The bumped value must give a valid HestonParams and lie in the calibration bounds [LOWER, UPPER]. A bump outside is not
    clipped: it would be published under the nominal name with another size (-0.8 - 0.2 is exactly -1.0 in floating point).
    """
    value, new = getattr(hp, parameter), bump_value(hp, parameter, bump, mode)
    step = f"{value:.12g} {'+' if bump >= 0.0 else '-'} {abs(bump):g}" if mode == "add" else f"{value:.12g} x {bump:g}"
    where = f"the fitted {parameter} bumped, {step} = {new:.12g}"
    tail = "the bump is not run (never clipped) and this entry publishes no number; the other jobs run unchanged"
    try:
        bumped(hp, parameter, bump, mode)
    except ValueError as exc:
        return f"{where}, lies outside the domain of HestonParams ({exc}): {tail}"
    i = [f.name for f in fields(HestonParams)].index(parameter)  # LOWER / UPPER follow the field order (HestonParams.to_array)
    lo, hi = float(LOWER[i]), float(UPPER[i])
    if not lo <= new <= hi:
        return f"{where}, lies outside the Heston calibration bounds [{lo:g}, {hi:g}] (autocall.market.heston LOWER, UPPER): {tail}"
    return None


def build_jobs(hp: HestonParams, mc: dict, mc_grid: dict) -> tuple[list[dict], dict[str, dict]]:
    """The jobs submitted after the Heston fit `hp`, and the sensitivities not run: {name: {"bumped_value", "reason"}}.

    Heaviest first, so that the pool ends with the short jobs. The two local-vol jobs are submitted by main() before the fit.
    """
    base = hp.to_dict()
    cal_args = {"n_particles": N_PARTICLES, "calibration_seed": CALIBRATION_SEED}
    jobs = [{"label": f"slv_{eta}", "kind": "slv", "eta": eta, "heston": base, "mc": mc, **cal_args} for eta in (1.0, 0.75, 0.5, 0.25)]
    skipped: dict[str, dict] = {}
    for name, p, b, mode in SENSITIVITIES:
        reason = bump_outside_reason(hp, p, b, mode)
        if reason is None:
            jobs.append({"label": name, "kind": "slv", "eta": 1.0, "heston": bumped(hp, p, b, mode).to_dict(), "mc": mc, **cal_args})
        else:
            skipped[name] = {"bumped_value": bump_value(hp, p, b, mode), "reason": reason}
    jobs += [
        {"label": f"slv_{eta}_rep{i + 1}", "kind": "slv", "eta": eta, "heston": base, "mc": mc, "n_particles": N_PARTICLES, "calibration_seed": seed}
        for eta in NOISE_ETAS
        for i, seed in enumerate(REPLICATE_CALIBRATION_SEEDS)
    ]
    jobs += [
        {"label": "slv_1.0_scheme_check", "kind": "slv", "eta": 1.0, "heston": base, "mc": mc, "scheme": SCHEME_CHECK, **cal_args},
        {"label": "slv_grid", "kind": "slv", "eta": 1.0, "heston": base, "mc": mc_grid, **cal_args},
        {"label": "heston", "kind": "heston", "heston": base, "mc": mc},
        {"label": "slv_0.0", "kind": "slv", "eta": 0.0, "heston": base, "mc": mc, **cal_args},
    ]
    return jobs, skipped


def skipped_sensitivity_entry(name: str, parameter: str, bump: float, mode: str, skip: dict) -> dict:
    """parameter_sensitivity entry of a bump that is not run: computed = false, the bumped value and reason, results null."""
    return {
        "name": name,
        "parameter": parameter,
        "bump": bump,
        "mode": "additive" if mode == "add" else "multiplicative",
        "eta": 1.0,
        "computed": False,
        "bumped_value": skip["bumped_value"],
        "reason": skip["reason"],
        **dict.fromkeys(SENSITIVITY_RESULT_KEYS),
        "verdict": "not run",
    }


def variance_scheme_assumption(feller_ratio: float) -> str:
    """The "Variance scheme" assumption, with the Feller ratio 2 kappa theta / xi^2 of this run's Heston fit."""
    return (
        "Variance scheme: Andersen's quadratic-exponential scheme with martingale correction (L. Andersen 2008, Journal of Computational "
        "Finance 11(3)) in the calibration and pricing passes: E[V_t] and Var[V_t] exact on any grid, V >= 0, S/F a martingale step by "
        "step; the leverage is frozen over each step (the SLV extension of the scheme, an assumption). Its formulas are checked by "
        "independent tests (CIR moments against the non-central chi-square law, the martingale correction by quadrature, Heston call "
        "prices against the characteristic function at 1,000,000 paths on 5 seeds); the paper's equation numbers "
        f"are not quoted. The earlier full-truncation Euler scheme, biased at this Feller ratio ({feller_ratio:.2f}), is kept in scheme_check."
    )


def sensitivity_assumption(skipped: dict[str, dict]) -> str:
    """The "Parameter sensitivity" assumption; one more sentence names the bumps that were not run."""
    text = (
        "Parameter sensitivity: kappa and rho of the variance factor bumped at eta = 1 with the normalised vol of vol unchanged; the "
        "leverage is recalibrated for each bump (the vanillas stay matched), the paths share the normals of the base run. Each "
        "variant publishes both gate verdicts and is quotable only when it passes rule v2 itself."
    )
    if skipped:
        text += (
            f" Not run on this date: {', '.join(skipped)} (bumped value outside the HestonParams domain or the Heston calibration "
            "bounds, never clipped); such an entry has computed = false, its reason and null results in place of the gate verdicts."
        )
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help=f"worker processes (default {DEFAULT_WORKERS}); results do not depend on it")
    parser.add_argument("--date", default=None, help="valuation date YYYY-MM-DD (default: the latest snapshot)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    load_start = load_average()
    market = load_market(args.date)
    _ = market.local_vol_model
    if market.quotes is None:
        raise SystemExit(f"the snapshot of {market.valuation_date.isoformat()} is a compact record without quotes: the Heston fit needs the full snapshot")
    df = discount_factors(market, BASE_SPEC)
    log(f"market {market.valuation_date}, spot {market.spot}, workers {args.workers}, cpus {os.cpu_count()}")

    mc = dict(MODEL_RISK_MC)
    mc_grid = {**mc, "steps_per_year": GRID_CHECK_STEPS}
    ctx = multiprocessing.get_context("spawn")
    futures = {}
    # The workers load the date resolved here, not args.date: with no --date, a market_latest.json rewritten while the
    # pool starts could give them another snapshot than the Heston fit.
    worker_date = market.valuation_date.isoformat()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=_init_worker, initargs=(worker_date,)) as pool:
        futures["lv"] = pool.submit(_run_job, {"label": "lv", "kind": "lv", "mc": mc})
        futures["lv_grid"] = pool.submit(_run_job, {"label": "lv_grid", "kind": "lv", "mc": mc_grid})
        t0, load0 = time.perf_counter(), load_average()
        cal = calibrate_heston(market.quotes, T_MIN_CALIBRATION, T_MAX_CALIBRATION)
        heston_seconds, heston_load = time.perf_counter() - t0, [load0, load_average()]
        hp = cal.params
        log(f"Heston fit in {heston_seconds:.1f}s: {hp}, RMSE {cal.rmse_vol_points:.3f} vol points, Feller ratio {hp.feller_ratio:.3f}")
        jobs, skipped = build_jobs(hp, mc, mc_grid)
        for name, skip in skipped.items():
            log(f"{name} not run: {skip['reason']}")
        for job in jobs:
            futures[job["label"]] = pool.submit(_run_job, job)
        results = {}
        for label, fut in futures.items():
            results[label] = fut.result()
            log(f"{label} done in {results[label]['seconds']:.1f}s")
    sim_seconds = time.perf_counter() - T_START

    priced = {lab: price_note(r["perf"], BASE_SPEC, df, True, TARGET_PRICE, return_influence=True) for lab, r in results.items()}
    lv = priced["lv"]
    perf_lv = results["lv"]["perf"]
    eta0_equal = bool(np.array_equal(results["slv_0.0"]["perf"], perf_lv))
    log("priced")

    compared_to_lv = [f"slv_{e}" for e in ETAS if e > 0.0] + [s[0] for s in SENSITIVITIES if s[0] not in skipped] + ["heston", "slv_1.0_scheme_check"]
    compared_to_lv += [f"slv_{e}_rep{i + 1}" for e in NOISE_ETAS for i in range(len(REPLICATE_CALIBRATION_SEEDS))]
    checks = {lab: run_checks(results[lab]["perf"], perf_lv, market) for lab in compared_to_lv}
    checks["slv_grid"] = run_checks(results["slv_grid"]["perf"], results["lv_grid"]["perf"], market)
    log("checks done")

    gate = combine_gate({str(e): checks[f"slv_{e}"]["summary"] for e in ETAS if e > 0.0})
    gate["eta_0_bitwise_equal_to_local_vol"] = eta0_equal
    gate["failing_points"] = [p for e in ETAS if e > 0.0 for p in failing_points(checks[f"slv_{e}"], str(e))]
    gate["n_failed_unresolved"] = sum(1 for p in gate["failing_points"] if not p["resolved"])
    gate["n_failed_resolved"] = sum(1 for p in gate["failing_points"] if p["resolved"])
    gate["n_points_tested"] = sum(r["n_points"] for r in gate["digital_max_abs_error_pct_points"]) + sum(r["n_points"] for r in gate["vanilla_max_abs_error_vol_points_4sd"])
    gate["expected_chance_failures_upper_bound"] = gate["n_points_tested"] * 2.0 * float(ndtr(-N_SE))
    gate["passed"] = bool(gate["passed"] and eta0_equal)

    etas_pos = [e for e in ETAS if e > 0.0]
    v2_by_eta = {str(e): checks[f"slv_{e}"]["v2"] for e in etas_pos}
    v2_passed = bool(all(v["passed"] for v in v2_by_eta.values()) and eta0_equal)
    v2_reasons = [f"eta {e}: {v['reason']}" for e, v in v2_by_eta.items() if not v["passed"]]
    if not eta0_equal:
        v2_reasons.append("eta 0 is not bitwise equal to local vol")
    gate_v2 = {
        "rule_text": GATE_V2_RULE,
        "passed": v2_passed,
        "reason": None if v2_passed else "; ".join(v2_reasons),
        "eta_0_bitwise_equal_to_local_vol": eta0_equal,
        "m_by_eta": {e: v["m"] for e, v in v2_by_eta.items()},
        "z_B_by_eta": {e: v["z_B"] for e, v in v2_by_eta.items()},
        "n_points_by_eta": {e: v["n_points"] for e, v in v2_by_eta.items()},
        "n_unresolved_by_eta": {e: v["n_unresolved"] for e, v in v2_by_eta.items()},
        "failing_points": [{"eta": e, **p} for e, v in v2_by_eta.items() for p in v["failing_points"]],
        "unresolved_points": [{"eta": e, **p} for e, v in v2_by_eta.items() for p in v["unresolved_points"]],
        "coverage": {e: {"met": v["coverage"]["met"], "missing": v["coverage"]["missing"]} for e, v in v2_by_eta.items()},
        "coverage_required": next(iter(v2_by_eta.values()))["coverage"]["required"],
        "by_eta": {str(e): gate_v2_brief(checks[f"slv_{e}"], with_failing=False) for e in etas_pos},
        "product_vanilla_strikes": list(PRODUCT_VANILLA_STRIKES),
        "points_eta_1_product_strikes": checks["slv_1.0"]["strike_vanilla_rows"],
    }

    coupon_by_mixing = []
    for eta in ETAS:
        lab = f"slv_{eta}"
        entry = {"eta": eta, **coupon_entry(priced[lab], results[lab]["perf"], lv)}
        entry["repricing_passed"] = checks[lab]["summary"]["passed"] if eta > 0.0 else eta0_equal
        entry["repricing_v2_passed"] = checks[lab]["v2"]["passed"] if eta > 0.0 else eta0_equal
        entry["feller_ratio_of_factor"] = results[lab]["leverage"]["feller_ratio_of_factor"]
        coupon_by_mixing.append(entry)
    diffs = [(r["minus_lv_bp"]["value"], r["minus_lv_bp"]["paired_stderr"], r["eta"]) for r in coupon_by_mixing]
    lo, hi = min(diffs), max(diffs)
    verdicts = (
        f"original rule (leverage.repricing_check: every point within max(tolerance, {N_SE:g} paired SE)) {'passed' if gate['passed'] else 'failed'}; "
        f"pre-registered rule v2 (leverage.repricing_check_v2: resolved points within tolerance + z_B SE, product strikes covered) "
        f"{'passed' if v2_passed else 'failed'}"
    )
    band = {
        "min": lo[0],
        "min_paired_stderr": lo[1],
        "eta_at_min": lo[2],
        "max": hi[0],
        "max_paired_stderr": hi[1],
        "eta_at_max": hi[2],
        "quotable": v2_passed,
        "rule": "repricing_check_v2",
        "reason": (
            f"{verdicts}; rule v2 decides: "
            + (
                "the band is the range of SLV minus local-vol coupons over eta in [0, 1]"
                if v2_passed
                else f"the vanilla fit of the SLV runs is not demonstrated, the band is not quotable ({gate_v2['reason']})"
            )
        ),
    }

    sensitivity = []
    base_eta1 = priced["slv_1.0"]
    for name, parameter, bump, mode in SENSITIVITIES:
        if name in skipped:
            sensitivity.append(skipped_sensitivity_entry(name, parameter, bump, mode, skipped[name]))
            continue
        hp_b = bumped(hp, parameter, bump, mode)
        sensitivity.append(
            {
                "name": name,
                "parameter": parameter,
                "bump": bump,
                "mode": "additive" if mode == "add" else "multiplicative",
                "eta": 1.0,
                "heston_params": hp_b.to_dict(),
                "factor": results[name]["leverage"]["factor"],
                "feller_ratio_of_factor": results[name]["leverage"]["feller_ratio_of_factor"],
                "coupon": priced[name]["coupon"],
                "stderr": priced[name]["coupon_stderr"],
                "minus_lv_bp": paired_bp(priced[name], lv),
                "minus_base_eta_1_bp": paired_bp(priced[name], base_eta1),
                **verdict_fields(checks[name]),
            }
        )

    grid_lv = priced["lv_grid"]
    grid_check = {
        "steps_per_year": GRID_CHECK_STEPS,
        "eta": 1.0,
        "lv_coupon": grid_lv["coupon"],
        "lv_stderr": grid_lv["coupon_stderr"],
        "slv_coupon": priced["slv_grid"]["coupon"],
        "slv_stderr": priced["slv_grid"]["coupon_stderr"],
        "minus_lv_bp": paired_bp(priced["slv_grid"], grid_lv),
        "lv_coupon_minus_main_grid_bp": paired_bp(grid_lv, lv),
        "slv_coupon_minus_main_grid_bp": paired_bp(priced["slv_grid"], priced["slv_1.0"]),
        **verdict_fields(checks["slv_grid"]),
        "repricing_by_date": checks["slv_grid"]["summary"],
        "note": (
            "same particle count, seeds and path count as the main runs, on the Euler grid of REFERENCE_MC. "
            "lv_coupon_minus_main_grid_bp and slv_coupon_minus_main_grid_bp compare this grid with the one of coupon_by_mixing: "
            "path j of both runs is built from the same random stream (read at other times on the two grids), so the paired "
            "standard error is valid; the difference is the O(dt) grid effect plus Monte Carlo noise"
        ),
    }

    noise_by_eta = {}
    for eta in NOISE_ETAS:
        base_lab = f"slv_{eta}"
        reps = []
        for i, seed in enumerate(REPLICATE_CALIBRATION_SEEDS):
            lab = f"slv_{eta}_rep{i + 1}"
            reps.append(
                {
                    "calibration_seed": seed,
                    "coupon": priced[lab]["coupon"],
                    "stderr": priced[lab]["coupon_stderr"],
                    "minus_lv_bp": paired_bp(priced[lab], lv),
                    "minus_base_bp": paired_bp(priced[lab], priced[base_lab]),
                    **verdict_fields(checks[lab]),
                }
            )
        a, b = priced[f"slv_{eta}_rep1"], priced[f"slv_{eta}_rep2"]
        spread = paired_bp(a, b)
        coupons = [priced[base_lab]["coupon"], a["coupon"], b["coupon"]]
        noise_by_eta[str(eta)] = {
            "eta": eta,
            "n_particles": N_PARTICLES,
            "base_calibration_seed": CALIBRATION_SEED,
            "base_coupon": priced[base_lab]["coupon"],
            "base_minus_lv_bp": paired_bp(priced[base_lab], lv),
            "replicates": reps,
            "spread_bp": {"value": abs(spread["value"]), "paired_stderr": spread["paired_stderr"]},
            "range_with_base_bp": 1e4 * (max(coupons) - min(coupons)),
        }
    calibration_noise = {
        "by_eta": noise_by_eta,
        "pricing": "the base and both replicates of an eta are priced on the same paths (seed, n_paths, grid of coupon_by_mixing)",
        "note": (
            "two leverage re-calibrations per eta on independent particle seeds, each priced on the paths of coupon_by_mixing: "
            "spread_bp is |coupon(replicate 1) - coupon(replicate 2)| and range_with_base_bp the range over the base calibration "
            "and both replicates. They are an indication of the particle noise of the leverage, not a standard error: with two "
            "replicates, |difference| / sqrt(2) is one draw of the noise standard deviation. paired_stderr is the pricing noise "
            "left on the same paths, not the particle noise."
        ),
    }

    rep = priced["slv_1.0_rep1"]
    calibration_noise_check = {
        "eta": 1.0,
        "calibration_seed": REPLICATE_CALIBRATION_SEED,
        "base_calibration_seed": CALIBRATION_SEED,
        "n_particles": N_PARTICLES,
        "coupon": rep["coupon"],
        "stderr": rep["coupon_stderr"],
        "minus_lv_bp": paired_bp(rep, lv),
        "minus_base_eta_1_bp": paired_bp(rep, base_eta1),
        "repricing": gate_brief(checks["slv_1.0_rep1"]),
        "note": (
            "key of the first version, kept: the first eta = 1 replicate of calibration_noise (same run). eta = 1 leverage re-calibrated on other "
            "particles (seed calibration_seed) and priced on the same paths as coupon_by_mixing: minus_base_eta_1_bp is one draw of "
            "the difference between two leverage estimates; its paired standard error is the pricing noise left on the same paths, "
            "not the particle noise"
        ),
    }

    ft = priced["slv_1.0_scheme_check"]
    scheme_check = {
        "eta": 1.0,
        "scheme": SCHEME_CHECK,
        "coupon": ft["coupon"],
        "stderr": ft["coupon_stderr"],
        "minus_lv_bp": paired_bp(ft, lv),
        "qe_minus_full_truncation_bp": paired_bp(base_eta1, ft),
        **verdict_fields(checks["slv_1.0_scheme_check"]),
        "leverage": results["slv_1.0_scheme_check"]["leverage"],
        "note": (
            "eta = 1 with the full-truncation Euler scheme in the particle calibration and the pricing pass, same seeds, particle "
            "count, paths and grid as coupon_by_mixing (QE). Both schemes read the same Z1 and Z_perp, so the paired standard error "
            "of qe_minus_full_truncation_bp is valid; the difference is the effect of the variance scheme (leverage included)"
        ),
    }

    hes = priced["heston"]
    heston_pure = {
        "coupon": hes["coupon"],
        "stderr": hes["coupon_stderr"],
        "minus_lv_bp": paired_bp(hes, lv),
        "end_probability": hes["end_probability"],
        "vanilla_misfit": {
            "calibration_rmse_vol_points": cal.rmse_vol_points,
            "cf_minus_surface_by_date": heston_vanilla_misfit(market, hp),
            "digitals_and_vanillas_vs_local_vol": gate_brief(checks["heston"]),
            "digital_vs_local_vol_by_date": checks["heston"]["summary"]["digital_max_abs_error_pct_points"],
            "note": "pure Heston (no leverage) does not reproduce the surface: its coupon is a different model, shown for context and outside the band",
        },
        "scheme": "Andersen QE-M (simulate_heston default), no vol cap, pricing seed and grid of the SLV runs; Z1 shared with local vol",
    }

    fwd = forward_skew(market, perf_lv, {eta: results[f"slv_{eta}"]["perf"] for eta in ETAS if eta > 0.0})

    leverage_by_eta = {str(e): results[f"slv_{e}"]["leverage"] for e in ETAS}
    probe = SETTINGS_PROBE
    runtime = time.perf_counter() - T_START
    data = {
        "valuation_date": market.valuation_date.isoformat(),
        "generated_by": SCRIPT,
        "settings": {
            "spec": "autocall.analysis.config.BASE_SPEC",
            "target_price": TARGET_PRICE,
            "mc": {**mc, "batch_size": "DEFAULT_BATCH_SIZE (engine)"},
            "reference_mc": REFERENCE_MC,
            "etas": list(ETAS),
            "n_particles": N_PARTICLES,
            "calibration_seed": CALIBRATION_SEED,
            "replicate_calibration_seed": REPLICATE_CALIBRATION_SEED,
            "replicate_calibration_seeds": list(REPLICATE_CALIBRATION_SEEDS),
            "calibration_noise_etas": list(NOISE_ETAS),
            "heston_calibration_window_years": [T_MIN_CALIBRATION, T_MAX_CALIBRATION],
            "variance_scheme": (
                f"qe: Andersen (2008) quadratic-exponential scheme for V (psi_c = {PSI_C:g}) with the martingale correction of the "
                "log-price step (central discretisation of int V dt), leverage frozen over each step, in the particle calibration and the pricing passes "
                f"(autocall.mc.slv); {SCHEME_CHECK} in scheme_check only"
            ),
            "digital_strikes": list(DIGITAL_STRIKES),
            "vanilla_z_grid": list(VANILLA_Z),
            "product_vanilla_strikes": list(PRODUCT_VANILLA_STRIKES),
            "digital_tolerance_pct_points": 100 * DIGITAL_TOL,
            "vanilla_tolerance_vol_points": 100 * VOL_TOL,
            "pass_rule": f"|error| <= max(tolerance, {N_SE:g} x paired standard error); resolved: standard error <= tolerance / 2",
            "pass_rule_v2": GATE_V2_RULE,
            "band_rule": "band_bp.quotable = leverage.repricing_check_v2.passed",
            "workers": args.workers,
            "sensitivities": [{"name": n, "parameter": p, "bump": b, "mode": m} for n, p, b, m in SENSITIVITIES],
            "forward_skew_dates_years": list(FORWARD_DATES),
            "settings_probe": probe,
            "first_run": FIRST_RUN,
        },
        "assumptions": [
            "Free data do not identify the mixing fraction eta: the leverage makes every eta reprice the Eurex vanilla surface, and no "
            "free quote of a forward-skew product (forward-start, cliquet) is available to pin it down. The output is a band of coupons "
            "over eta in [0, 1], not a price; the headline coupon stays the local-vol one (pricing.json).",
            "SLV: X = ln(S/F), dX = -0.5 L^2 V dt + L sqrt(V) dW1, dV = kappa (1 - V) dt + eta xi sqrt(V) dW2, V0 = 1, with kappa, rho and "
            "the normalised vol of vol xi = xi_Heston / sqrt(theta_Heston) of the Heston fit (heston.params); eta = 0 is local vol, eta = 1 "
            "the full Heston vol of vol. Deterministic rates and dividends, no issuer funding spread, as in pricing.json.",
            variance_scheme_assumption(hp.feller_ratio),
            "Leverage: particle method, L^2 = sigma_LV^2 / E[V | X], local-linear Gaussian-kernel regression on binned particles, "
            f"bandwidth rule: {BANDWIDTH_RULE}; thin wings shrunk to the unconditional mean with a pseudo-count of {SHRINKAGE:g} particles; "
            "rows stored at every Euler step start on the local-vol k grid (LocalVolTable conventions). Calibration particles "
            f"({N_PARTICLES:,}, seed {CALIBRATION_SEED}) and pricing paths ({mc['n_paths']:,}, seed {mc['seed']}) are separate passes.",
            "Safety cap: the instantaneous SLV vol L sqrt(V) at the start of each step is capped at the local-vol cap in the calibration "
            "and pricing passes (the path's leverage is lowered for that step); the share of path-steps where it binds is "
            "leverage.diagnostics_by_eta.*.vol_cap_binding_share_of_path_steps.",
            f"Grid: {mc['steps_per_year']} Euler steps per year, twice REFERENCE_MC's {REFERENCE_MC['steps_per_year']}. The SLV and local-vol "
            "schemes carry different O(dt) biases on at-the-money digitals; on the reference grid the gap is measured in grid_check. Every "
            "coupon of coupon_by_mixing, the local-vol one included, is on the finer grid and on "
            f"{mc['n_paths']:,} paths (REFERENCE_MC has {REFERENCE_MC['n_paths']:,}); the band is a difference on the same grid and "
            "normals. The headline coupon (pricing.json) is on its own grid and path count.",
            "Repricing gates: SLV against local-vol Monte Carlo on the same grid and the same Z1, so that the Euler bias both schemes share "
            "cancels; each sample's error against the surface is reported beside it (vs_surface). Two rules are published on the same "
            "points. leverage.repricing_check is the first rule, unchanged: every (date, strike) point of every eta must satisfy "
            f"|error| <= max(tolerance, {N_SE:g} paired SE), with no multiplicity correction (at most expected_chance_failures_upper_bound "
            "points would fail by chance were every true error zero) and unresolved points counting both ways. "
            "leverage.repricing_check_v2 is the pre-registered rule of settings.pass_rule_v2, written with its unit tests "
            "(tests/test_slv.py) before its first run and not changed after: unresolved points (SE > tolerance / 3) are listed and "
            "neither pass nor fail, resolved points are tested at tolerance + z_B SE with a Bonferroni z_B over the resolved points of "
            "each eta, and the product strikes (60%, 80%, 100%) must be resolved at every date. band_bp.quotable follows rule v2.",
            "Settings history: the first version published 400,000 pricing paths and 800,000 particles on 504 steps per year with the full-truncation "
            "scheme (lower settings had failed the original gate at eta = 1 in development; those runs are not stored). For this run "
            "the rule v2 and its unit tests were written first; then one settings set was chosen and not changed: "
            f"{mc['n_paths']:,} pricing paths, {N_PARTICLES:,} particles, {mc['steps_per_year']} steps per year, {args.workers} worker "
            "processes. The path count follows from the coverage requirement of rule v2 and the first version's published standard errors, before "
            "any run of rule v2: at 400,000 paths the eta = 1 standard errors of the 60% put at 1 year (about 0.055 vol point) and of "
            "the 100% digitals (up to 0.076 percentage point) exceed tolerance / 3, so coverage would fail by construction; scaled by "
            "sqrt(400,000 / n), 1,600,000 paths bring them to about 0.027 and 0.038. The particle count follows from the 15-minute "
            "budget: timing probes of one eta = 1 job alone (calibration and pricing on these paths, no gate or coupon computed) "
            + "; ".join(
                f"at {q['n_particles']:,} particles took {q['seconds']:.0f} s ({q['calibration_seconds']:.0f} s calibration) at load average "
                f"{q['load_average_start']} -> {q['load_average_end']}"
                for q in probe.get("probes", [])
            )
            + f" ({probe.get('date', 'date not recorded')}); {probe.get('extrapolation', 'no extrapolation recorded')}. "
            "The particle count of the first version was kept, so that a larger count did not push the run past the "
            "budget at the load of the machine. A first run of these settings (2026-10-27) completed in "
            f"{FIRST_RUN['wall_seconds']:.0f} s at load average {FIRST_RUN['load_average_start']} -> {FIRST_RUN['load_average_end']} "
            f"(1-minute load up to {FIRST_RUN['max_one_minute_load_at_job_ends']:.0f} from the other jobs of the machine), but its "
            "repricing_check_v2 failing points carried the z-score in place of their moneyness z (a reporting bug; the rule and every "
            "verdict unaffected); the bug was fixed and the run repeated once with the same settings and seeds, which reproduced every "
            "price and verdict leaf for leaf (every seed is fixed): the file published on 2026-10-27 for the valuation date 2026-10-23 "
            "was that second run. Every run of this script (a scheduled refresh included) publishes its numbers as measured, whatever "
            "the verdicts; runtime_seconds and timings are its own. "
            + ("The parameter sensitivities that run" if skipped else "The four parameter sensitivities")
            + ", the grid check, the "
            "calibration-noise replicates and the scheme "
            "check reuse the settings unchanged and publish both gate verdicts.",
            "Standard errors (stderr, paired_stderr) are the Monte Carlo errors of the pricing pass given the calibrated "
            "leverage: the particle noise of the leverage is not in them. calibration_noise re-calibrates the leverage on two other "
            "particle seeds at eta = 0.5 and eta = 1 and prices them on the same paths: an indication of that noise from two "
            "replicates, not a standard error.",
            sensitivity_assumption(skipped),
            "Forward skew: Black implied vols of options paying on R = (S_2y / F_2y) / (S_1y / F_1y) struck at m, out-of-the-money side, "
            "from the pricing paths; the spot-start 1y smile of the surface is the reference a sticky-moneyness forward smile would follow.",
            "Heston pure: the calibrated Heston simulated with the QE scheme (no leverage, no cap); it misfits the surface "
            "(heston_pure.vanilla_misfit), so its coupon is context, not part of the band.",
        ],
        "heston": {**cal.to_dict(), "calibration_seconds": heston_seconds, "calibration_load_average": heston_load},
        "leverage": {
            "n_particles": N_PARTICLES,
            "seed": CALIBRATION_SEED,
            "steps_per_year": mc["steps_per_year"],
            "variance_scheme": DEFAULT_SCHEME,
            "bandwidth_rule": BANDWIDTH_RULE,
            "shrinkage_pseudo_count": SHRINKAGE,
            "estimator": "binned local-linear Gaussian-kernel regression (Nadaraya-Watson with a local slope), autocall.mc.slv.conditional_mean",
            "repricing_check": {
                **gate,
                "reference": "local-vol Monte Carlo, same grid, seed and normals Z1 (paired standard errors)",
                "tolerances": {"digital_pct_points": 100 * DIGITAL_TOL, "vanilla_vol_points": 100 * VOL_TOL},
                "by_eta": {str(e): checks[f"slv_{e}"]["summary"] for e in ETAS if e > 0.0},
                "vs_surface_by_eta": {str(e): checks[f"slv_{e}"]["vs_surface"] for e in ETAS if e > 0.0},
                "points_eta_1": {"digital": checks["slv_1.0"]["digital_rows"], "vanilla": checks["slv_1.0"]["vanilla_rows"]},
            },
            "repricing_check_v2": gate_v2,
            "diagnostics_by_eta": leverage_by_eta,
        },
        "coupon_by_mixing": coupon_by_mixing,
        "local_vol_reference": {
            "coupon": lv["coupon"],
            "stderr": lv["coupon_stderr"],
            "steps_per_year": mc["steps_per_year"],
            "n_paths": mc["n_paths"],
            "eta_0_bitwise_equal": eta0_equal,
            "note": "simulate_local_vol on the pricing grid, seed and path count of this file; eta = 0 SLV reproduces it path for path",
        },
        "band_bp": band,
        "heston_pure": heston_pure,
        "parameter_sensitivity": sensitivity,
        "grid_check": grid_check,
        "calibration_noise": calibration_noise,
        "calibration_noise_check": calibration_noise_check,
        "scheme_check": scheme_check,
        "forward_skew": fwd,
        "runtime_seconds": runtime,
        "timings": {
            "simulation_wall_seconds": sim_seconds,
            "load_average_start": load_start,
            "load_average_end": load_average(),
            "cpu_count": os.cpu_count(),
            "jobs": {
                lab: {k: r[k] for k in ("seconds", "load_average_start", "load_average_end", "calibration_seconds") if k in r}
                for lab, r in results.items()
            },
        },
    }
    data = _py(data)
    figure_coupon_vs_mixing(data)
    figure_forward_skew(data)
    data["runtime_seconds"] = time.perf_counter() - T_START
    data["timings"]["load_average_end"] = load_average()
    path = save_metrics("model_risk", data)
    log(f"wrote {path}")
    for r in data["coupon_by_mixing"]:
        log(f"eta {r['eta']:.2f}: coupon {100 * r['coupon']:.4f}% (SE {1e4 * r['stderr']:.2f} bp), minus LV {r['minus_lv_bp']['value']:+.2f} bp (paired SE {r['minus_lv_bp']['paired_stderr']:.2f})")
    log(f"original gate passed {data['leverage']['repricing_check']['passed']}, gate v2 passed {v2_passed}, band [{band['min']:.2f}, {band['max']:.2f}] bp, quotable {band['quotable']}")


if __name__ == "__main__":
    main()
