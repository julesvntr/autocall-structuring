"""Validate the pricing chain end to end and write results/metrics/validation.json.

Usage: uv run python scripts/run_validation.py

Checks (autocall.analysis.validation): vanilla repricing by the local-vol Monte Carlo against Black-76 on the fitted
surface and against raw Eurex settlements; static replication of the no-autocall note; Monte Carlo and time-step
convergence of the base coupon, compared with the 52 vs 252-step check of pricing.json when it describes the same market
(run_pricing.py runs first); antithetic effectiveness. Figures go to results/figures/validation_*.png.
Needs the raw Eurex settlements of the snapshot's own valuation date (data/raw/eurex/<YYYYMMDD>/, git-ignored). Without
them main() exits with code 1 and a one-line message naming the fetch command, before any simulation; the Eurex API
only serves about the last 21 business days.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from matplotlib.ticker import FormatStrFormatter

from autocall.analysis import pricer
from autocall.analysis import validation as V
from autocall.analysis.config import BASE_SPEC, REFERENCE_MC, TARGET_PRICE
from autocall.analysis.pricer import PricingSettings
from autocall.market import load_market
from autocall.market.eurex import EUREX_ARCHIVE, EurexData, folder_name, list_available_dates, load_eurex, raw_dir_for
from autocall.market.implied import implied_vol
from autocall.market.snapshot import model_of
from autocall.mc import simulate_local_vol
from autocall.plotting import GREEN, GREY, INDIGO, INK, OLIVE, ONE_COL, ROSE, TEAL, TWO_COL, WINE, label_lines, plt, save
from autocall.product import mc_estimate, path_values
from autocall.results import METRICS, save_metrics

VANILLA_T = (0.5, 1.0, 2.0, 3.0, 5.0)
VANILLA_N_PATHS = 1_600_000
EUREX_T_TARGETS = (1.0, 3.0, 5.0)
CONVERGENCE_PATHS = (25_000, 50_000, 100_000, 200_000, 400_000, 800_000, 1_600_000)
N_SEEDS = 10
TIMESTEPS = (12, 26, 52, 104, 252)
TIMESTEP_REFERENCE = TIMESTEPS[-1]  # comparison grid of the project's time-step criterion (agreement within max(1 bp, 2 SE)); not config.REFERENCE_MC
TIMESTEP_N_PATHS = 1_600_000
FALLBACK_COUPON = 0.0675  # used when results/metrics/pricing.json is absent
FIGURE_T = (1.0, 3.0, 5.0)


def _py(obj):
    if isinstance(obj, dict):
        return {str(k): _py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_py(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _py(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def pricing_metrics() -> dict | None:
    """results/metrics/pricing.json when it exists, else None."""
    path = METRICS / "pricing.json"
    return json.loads(path.read_text()) if path.exists() else None


def quoted_coupon(pricing: dict | None) -> tuple[float, str]:
    """Coupon of the pricing section if it exists, else the fallback; the source string says which."""
    if pricing is not None:
        d = pricing
        for keys in (("coupon_quoted",), ("coupon",), ("base_case", "coupon"), ("local_vol", "coupon"), ("base", "coupon")):
            node = d
            for key in keys:
                node = node.get(key) if isinstance(node, dict) else None
            if isinstance(node, (int, float)) and 0.0 < float(node) < 1.0:
                return float(node), f"results/metrics/pricing.json [{'.'.join(keys)}]"
        return FALLBACK_COUPON, "results/metrics/pricing.json exists but no coupon key was recognised; fallback 0.0675"
    return FALLBACK_COUPON, "results/metrics/pricing.json does not exist yet; fallback 0.0675"


# Vanilla repricing
VANILLA_RUNS = (("vanilla_repricing", 5, 52), ("vanilla_repricing_252", 5, 252), ("vanilla_repricing_1008", 1, 1008))


def _and(items) -> str:
    """'a', 'a and b', 'a, b and c'."""
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def vanilla_grids() -> tuple[list[int], list[tuple[float, int]]]:
    """Grids of VANILLA_RUNS: steps/y run for every maturity, and (max maturity, steps/y) of the shorter runs."""
    t_max = max(m for _, m, _ in VANILLA_RUNS)
    return [s for _, m, s in VANILLA_RUNS if m == t_max], [(m, s) for _, m, s in VANILLA_RUNS if m < t_max]


def check_vanillas(market) -> tuple[dict, dict]:
    out, plot = {}, {}
    for label, maturity, steps in VANILLA_RUNS:
        mc = {"n_paths": VANILLA_N_PATHS, "steps_per_year": steps, "seed": REFERENCE_MC["seed"], "antithetic": True}
        spec = BASE_SPEC.with_(obs_per_year=2, maturity_years=maturity)
        t0 = time.perf_counter()
        perf = pricer.simulate_perf(market, spec, "local_vol", mc=mc)
        t_sim = time.perf_counter() - t0
        rows = []
        for T in (T for T in VANILLA_T if T <= maturity):
            col = int(round(T * spec.obs_per_year)) - 1
            assert abs(spec.obs_times()[col] - T) < 1e-12
            rows.extend(V.vanilla_rows(perf[:, col], market, T, antithetic=mc["antithetic"]))
        del perf
        out[label] = {
            "model": "local_vol", **mc, "maturities": [T for T in VANILLA_T if T <= maturity],
            "moneyness": list(V.MONEYNESS), "digital_strikes": {"call": V.DIGITAL_CALL_STRIKE, "put": V.DIGITAL_PUT_STRIKE},
            "simulate_seconds": t_sim, **V.summarize_rows(rows), "rows": rows,
        }
        plot[label] = rows
        print(f"{label}: {out[label]['n_failed_inside_2sd']} failures inside 2 sd of {out[label]['n_inside_2sd']} rows; max |z| {out[label]['max_abs_z_inside_2sd']:.2f}; sim {t_sim:.1f}s")

    # dt -> 0 limit of each instrument's price error across the grids run for its maturity
    def key(r):
        return (r["T"], r["kind"], r["moneyness"])

    by_key = {}
    for label, _, steps in VANILLA_RUNS:
        for r in out[label]["rows"]:
            by_key.setdefault(key(r), []).append((steps, r))
    ext_rows = []
    for (T, kind, m), items in by_key.items():
        fit = V.extrapolate_dt_zero([r["error_bp"] for _, r in items], [r["stderr_bp"] for _, r in items], [s for s, _ in items])
        r0 = items[0][1]
        ext_rows.append(
            {
                "T": T, "kind": kind, "moneyness": m, "otm": r0["otm"], "inside_2sd": r0["inside_2sd"], "tolerance_bp": r0["tolerance_bp"],
                "steps_per_year": fit["steps_per_year"], "error_bp_by_grid": [r["error_bp"] for _, r in items], "stderr_bp_by_grid": [r["stderr_bp"] for _, r in items],
                "limit_error_bp": fit["limit"], "limit_stderr_bp": fit["limit_stderr"], "z_limit": fit["limit"] / fit["limit_stderr"],
                "bias_bp_at_52": fit["slope_per_unit_dt"] / 52.0, "bias_bp_at_52_stderr": fit["slope_stderr"] / 52.0,
                "limit_iv_error_vp": (0.1 * fit["limit"] / r0["tolerance_bp"]) if (kind in ("call", "put") and r0["tolerance_bp"] > 0) else None,  # tolerance_bp is the 0.1 vp equivalent
                "chi2": fit["chi2"], "dof": fit["dof"],
                "passed": V.within_tolerance(fit["limit"], fit["limit_stderr"], abs_tol=r0["tolerance_bp"]),
            }
        )
    inside = [r for r in ext_rows if r["inside_2sd"]]
    failed = [r for r in inside if not r["passed"]]
    full, short = vanilla_grids()
    grids_txt = ", ".join(str(s) for s in full) + "".join(f" and, for T <= {m:g}, {s}" for m, s in short) + " steps/y"
    out["discretisation_extrapolation"] = {
        "method": f"weighted least squares error = a + b dt over the grids run for each maturity ({grids_txt}; same seed, so the runs are positively correlated and the fit standard errors are conservative); a is the dt -> 0 limit",
        "n_rows": len(ext_rows), "n_inside_2sd": len(inside), "n_failed_inside_2sd": len(failed),
        "failed_inside_2sd": [{"T": r["T"], "kind": r["kind"], "moneyness": r["moneyness"], "limit_error_bp": r["limit_error_bp"], "limit_stderr_bp": r["limit_stderr_bp"], "limit_iv_error_vp": r["limit_iv_error_vp"]} for r in failed],
        "max_abs_z_limit_inside_2sd": max(abs(r["z_limit"]) for r in inside),
        "max_abs_limit_iv_error_vp_otm_inside_2sd": max(abs(r["limit_iv_error_vp"]) for r in inside if r["limit_iv_error_vp"] is not None and r["otm"]),
        "passed": not failed, "rows": ext_rows,
    }
    print(f"dt -> 0 extrapolation: {len(failed)} failures inside 2 sd of {len(inside)} rows; max |z| {out['discretisation_extrapolation']['max_abs_z_limit_inside_2sd']:.2f}")
    return out, plot


EUREX_RUNS = (("eurex_repricing", 52), ("eurex_repricing_252", 252))


def eurex_for_market(market, archive: Path = EUREX_ARCHIVE) -> EurexData:
    """Eurex settlements of the market snapshot's own valuation date.

    Raises FileNotFoundError, with the fetch command, when that date's raw archive is absent (data/raw/ is not
    committed). The Eurex API keeps 21 business days, after which the date cannot be refetched."""
    vd = market.valuation_date
    raw_dir = raw_dir_for(vd, archive)
    if not (raw_dir / "overview.json").exists() or not any(raw_dir.glob("oesx_*.json")):
        archived = ", ".join(d.isoformat() for d in list_available_dates(archive)) or "none"
        raise FileNotFoundError(
            f"run_validation needs the raw Eurex OESX settlements of the market snapshot's valuation date {vd.isoformat()} "
            f"(overview.json and oesx_*.json in {raw_dir}; data/raw/ is git-ignored under the Eurex licence), found none "
            f"(archived Eurex dates: {archived}). Fetch them with `uv run python scripts/fetch_data.py fetch --source eurex --as-of {folder_name(vd)}` "
            "while the date is within the 21 business days the Eurex API serves; past that window the date cannot be refetched and "
            "validation.json cannot be regenerated for this snapshot. No metrics were written."
        )
    return load_eurex(valuation_date=vd, archive=archive)


def check_eurex(market, data: EurexData) -> tuple[dict, dict]:
    """Listed-option repricing against the Eurex settlements of the market's valuation date."""
    if data.valuation_date != market.valuation_date:
        raise ValueError(f"Eurex settlements of {data.valuation_date.isoformat()} against a market snapshot of {market.valuation_date.isoformat()}")
    chains = sorted({V.nearest_chain(data, T).expiry: V.nearest_chain(data, T) for T in EUREX_T_TARGETS}.values(), key=lambda c: c.T)
    obs = np.array([c.T for c in chains])
    smiles = {}
    for chain in chains:
        F, df = float(market.fwd(chain.T)), float(market.df(chain.T))
        is_call = chain.strikes >= F
        settle = np.where(is_call, chain.call, chain.put)
        ok = np.isfinite(settle) & (settle >= 1.0)
        iv = implied_vol(settle[ok] / market.spot, F / market.spot, chain.strikes[ok] / market.spot, chain.T, df, is_call[ok])
        iv_surf = market.surface.implied_vol(np.log(chain.strikes[ok] / F), chain.T)
        smiles[chain.expiry.isoformat()] = {"T": chain.T, "moneyness": (chain.strikes[ok] / F).tolist(), "iv": iv.tolist(), "iv_surface": iv_surf.tolist()}
    out, plot = {}, {"smiles": smiles}
    for label, steps in EUREX_RUNS:
        mc = {"n_paths": VANILLA_N_PATHS, "steps_per_year": steps, "seed": REFERENCE_MC["seed"], "antithetic": True}
        t0 = time.perf_counter()
        # Exact listed expiries are not equally spaced, so AutocallSpec cannot carry them: same engine
        # call as pricer.simulate_perf(model="local_vol"), with the snapshot's local vol and forward.
        perf = simulate_local_vol(market.local_vol, market.fwd, market.spot, obs, mc["n_paths"], mc["steps_per_year"], mc["seed"], mc["antithetic"])
        t_sim = time.perf_counter() - t0
        rows = []
        for i, chain in enumerate(chains):
            targets = V.eurex_targets(chain, float(market.fwd(chain.T)))
            rows.extend(V.eurex_rows(perf[:, i], market, chain, targets, antithetic=mc["antithetic"]))
        del perf
        summary = V.summarize_eurex_rows(rows)
        out[label] = {
            "model": "local_vol", **mc, "simulate_seconds": t_sim, "targets_years": list(EUREX_T_TARGETS),
            "expiries": [{"expiry": c.expiry.isoformat(), "T": c.T, "F": float(market.fwd(c.T)), "df": float(market.df(c.T))} for c in chains],
            **summary, "rows": rows,
        }
        plot[label] = rows
        print(
            f"{label}: vs settlement {summary['n_failed_vs_settlement_inside_2sd']} failures, vs surface {summary['n_failed_vs_surface_inside_2sd']} failures of {summary['n_inside_2sd']} inside 2 sd; "
            f"max |iv_MC - iv_settle| {summary['max_abs_iv_error_vp_inside_2sd']:.3f} vp, max |iv_MC - iv_surface| {summary['max_abs_mc_vs_surface_vp_inside_2sd']:.3f} vp, fit residual up to {summary['max_abs_fit_residual_vp_inside_2sd']:.3f} vp; sim {t_sim:.1f}s"
        )
    return out, plot


def check_static(market, coupon: float, coupon_source: str) -> dict:
    spec = BASE_SPEC.with_(autocall_trigger=np.inf, memory=False, coupon_rate=coupon)
    df = pricer.discount_factors(market, spec)
    out = {"coupon_used": coupon, "coupon_source": coupon_source, "spec": {"autocall_trigger": "inf", "memory": False, "coupon_rate": coupon, "obs_per_year": spec.obs_per_year, "maturity_years": spec.maturity_years}}
    big = {**REFERENCE_MC, "n_paths": 4 * REFERENCE_MC["n_paths"]}
    # a separate 252-step run only when REFERENCE_MC is on another grid: otherwise it would repeat `big` path for path
    fine = ({**big, "steps_per_year": 252},) if big["steps_per_year"] != 252 else ()
    for model in ("local_vol", "flat_bs"):
        t0 = time.perf_counter()
        settings = PricingSettings(model=model)
        runs = []
        for mc in (REFERENCE_MC, big) + (fine if model == "local_vol" else ()):
            res = pricer.price(market, spec, settings, mc)
            runs.append({"mc": dict(mc), "price": res["price"], "stderr": res["stderr"], "flat_sigma": res["flat_sigma"]})
        sigma = runs[0]["flat_sigma"]
        analytic = V.static_replication_analytic(market, spec, df, model, sigma)
        for r in runs:
            r["difference"] = r["price"] - analytic["total"]
            r["z"] = r["difference"] / r["stderr"]
            r["passed"] = V.within_tolerance(r["difference"], r["stderr"])
        perf = pricer.simulate_perf(market, spec, model, sigma, mc=REFERENCE_MC)
        legs_mc = V.static_replication_mc(perf, spec, df, REFERENCE_MC["antithetic"])
        assert abs(legs_mc["total"] - runs[0]["price"]) < 1e-10, "static legs do not reproduce pricer.price on the same paths"
        legs = {name: {"analytic": analytic[name], "mc": legs_mc[name], "mc_stderr": legs_mc[name + "_stderr"], "difference_bp": 1e4 * (legs_mc[name] - analytic[name])} for name in ("zero_coupon", "coupons", "put", "digital_put")}
        pv_mem = path_values(perf, spec.with_(memory=True), df)
        pv_nomem = path_values(perf, spec, df)
        mem, mem_se = mc_estimate(pv_mem - pv_nomem, REFERENCE_MC["antithetic"])
        price_mem, price_mem_se = mc_estimate(pv_mem, REFERENCE_MC["antithetic"])
        out[model] = {
            "flat_sigma": sigma, "analytic": analytic, "legs": legs, "runs": runs,
            "passed": all(r["passed"] for r in runs if r["mc"]["steps_per_year"] == REFERENCE_MC["steps_per_year"]),
            "passed_252": all(r["passed"] for r in runs if r["mc"]["steps_per_year"] == 252) if model == "local_vol" else None,
            "memory": {"mc": dict(REFERENCE_MC), "price_with_memory": price_mem, "price_with_memory_stderr": price_mem_se,
                       "price_without_memory": runs[0]["price"], "price_without_memory_stderr": runs[0]["stderr"],
                       "memory_value": mem, "memory_value_stderr": mem_se, "paired": True},
            "seconds": time.perf_counter() - t0,
        }
        del perf
        print(f"static {model}: analytic {analytic['total']:.6f}; MC " + "; ".join(f"{r['mc']['n_paths'] // 1000}k/{r['mc']['steps_per_year']}: {r['price']:.6f} +- {r['stderr']:.6f} (z {r['z']:+.2f})" for r in runs) + f"; memory {mem:.5f} +- {mem_se:.5f}")
    out["passed"] = out["local_vol"]["passed"] and out["flat_bs"]["passed"]
    return out


def check_mc_convergence(market) -> dict:
    t0 = time.perf_counter()
    rows = []
    for n in CONVERGENCE_PATHS:
        mc = {**REFERENCE_MC, "n_paths": n}
        t1 = time.perf_counter()
        res = pricer.price(market, BASE_SPEC, mc=mc)
        rows.append({"n_paths": n, "seed": mc["seed"], "coupon": res["coupon"], "coupon_stderr": res["coupon_stderr"], "price_at_spec_coupon": res["price"],
                     "price_stderr": res["stderr"], "expected_life_years": res["expected_life_years"], "seconds": time.perf_counter() - t1})
    seeds = [REFERENCE_MC["seed"] + i for i in range(1, N_SEEDS + 1)]
    seed_rows = []
    for s in seeds:
        res = pricer.price(market, BASE_SPEC, mc={**REFERENCE_MC, "seed": s})
        seed_rows.append({"seed": s, "coupon": res["coupon"], "coupon_stderr": res["coupon_stderr"], "price_at_spec_coupon": res["price"], "price_stderr": res["stderr"]})
    disp = V.dispersion_ratio([r["coupon"] for r in seed_rows], [r["coupon_stderr"] for r in seed_rows])
    disp_price = V.dispersion_ratio([r["price_at_spec_coupon"] for r in seed_rows], [r["price_stderr"] for r in seed_rows])
    ref = next(r for r in rows if r["n_paths"] == REFERENCE_MC["n_paths"])
    out = {
        "model": "local_vol", "steps_per_year": REFERENCE_MC["steps_per_year"], "antithetic": REFERENCE_MC["antithetic"], "seed": REFERENCE_MC["seed"],
        "rows": rows, "reference_n_paths": REFERENCE_MC["n_paths"], "coupon_at_reference": ref["coupon"],
        "coupon_stderr_bp_at_reference": 1e4 * ref["coupon_stderr"], "n_paths_for_1bp_stderr": V.paths_for_stderr(ref["n_paths"], ref["coupon_stderr"], 1e-4),
        "coupon_at_1_6M": rows[-1]["coupon"], "coupon_stderr_bp_at_1_6M": 1e4 * rows[-1]["coupon_stderr"],
        "seeds_at_reference_n_paths": {"n_paths": REFERENCE_MC["n_paths"], "seeds": seeds, "rows": seed_rows, "coupon": disp, "price": disp_price},
        "passed": bool(abs(disp["ratio_empirical_over_reported"] - 1.0) <= 2.0 * disp["ratio_stderr"]),
        "seconds": time.perf_counter() - t0,
    }
    print(f"mc convergence: SE {out['coupon_stderr_bp_at_reference']:.2f} bp at {REFERENCE_MC['n_paths']} paths; 1 bp needs {out['n_paths_for_1bp_stderr']:,} paths; dispersion ratio {disp['ratio_empirical_over_reported']:.2f} +- {disp['ratio_stderr']:.2f}")
    return out


# Time-step convergence
def check_reference_grid_in_timesteps() -> None:
    """config.REFERENCE_MC's grid must be one of TIMESTEPS: the fitted bias at the reference grid is read on a run grid."""
    if REFERENCE_MC["steps_per_year"] not in TIMESTEPS:
        raise ValueError(
            f"config.REFERENCE_MC steps_per_year = {REFERENCE_MC['steps_per_year']} is not one of run_validation.TIMESTEPS {TIMESTEPS}: "
            "add it to TIMESTEPS, so that timestep_convergence reports the fitted coupon bias on the reference grid "
            "(dt_extrapolation.coupon_bias_bp_at_reference_steps and checks.timestep_fitted_coupon_bias_at_reference_mc_below_1bp)"
        )


def check_timestep(market) -> dict:
    check_reference_grid_in_timesteps()
    t0 = time.perf_counter()
    rows = []
    for s in TIMESTEPS:
        mc = {"n_paths": TIMESTEP_N_PATHS, "steps_per_year": s, "seed": REFERENCE_MC["seed"] + s, "antithetic": True}
        t1 = time.perf_counter()
        res = pricer.price(market, BASE_SPEC, mc=mc)
        rows.append({"steps_per_year": s, "seed": mc["seed"], "n_paths": mc["n_paths"], "coupon": res["coupon"], "coupon_stderr": res["coupon_stderr"],
                     "price_at_spec_coupon": res["price"], "price_stderr": res["stderr"], "expected_life_years": res["expected_life_years"],
                     "end_probability": res["end_probability"], "seconds": time.perf_counter() - t1})
    ref = TIMESTEP_REFERENCE
    rec, annotated = V.recommended_steps(rows, reference_steps=ref)
    fit_c = V.extrapolate_dt_zero([r["coupon"] for r in rows], [r["coupon_stderr"] for r in rows], [r["steps_per_year"] for r in rows])
    fit_p = V.extrapolate_dt_zero([r["price_at_spec_coupon"] for r in rows], [r["price_stderr"] for r in rows], [r["steps_per_year"] for r in rows])
    i_ref = fit_c["steps_per_year"].index(REFERENCE_MC["steps_per_year"])
    bias_ok = [s for s, b in zip(fit_c["steps_per_year"], fit_c["bias_at_grid"]) if abs(b) < 1e-4]
    # The criterion can only fail for REFERENCE_MC's grid when the comparison grid is finer: on the comparison grid itself
    # the difference is 0 by construction, so `passed` and `reference_mc_steps_agree` would be True whatever the data.
    ref_mc = REFERENCE_MC["steps_per_year"]
    testable = ref_mc < ref
    out = {
        "model": "local_vol", "n_paths": TIMESTEP_N_PATHS, "antithetic": True, "seeds": "REFERENCE_MC seed + steps_per_year (independent streams)",
        "rows": annotated, "reference_steps_per_year": ref, "criterion": f"|coupon - coupon_{ref}| <= max(1 bp, 2 sqrt(se^2 + se_{ref}^2)), required from the recommended grid up to {ref}",
        "recommended_steps_per_year": rec, "reference_mc_steps_per_year": ref_mc,
        "reference_mc_tested_by_criterion": testable,
        "reference_mc_criterion_note": (
            f"config.REFERENCE_MC's {ref_mc} steps/y is coarser than the {ref}-step comparison grid: 'passed' tests it with the project's time-step criterion (agreement within max(1 bp, 2 SE))."
            if testable
            else f"config.REFERENCE_MC's {ref_mc} steps/y is {'the' if ref_mc == ref else 'finer than the'} {ref}-step comparison grid of the project's time-step criterion, "
            "which therefore cannot fail for it: 'passed' and 'reference_mc_steps_agree' are null (not tested) and the criterion is not in validation.json checks; "
            "the test of REFERENCE_MC's grid is the fitted O(dt) bias (checks.timestep_fitted_coupon_bias_at_reference_mc_below_1bp)."
        ),
        "reference_mc_steps_agree": bool(next(r["agrees_with_reference"] for r in annotated if r["steps_per_year"] == ref_mc)) if testable else None,
        "dt_extrapolation": {
            "method": "weighted least squares coupon = a + b dt over the five grids (independent seeds); bias at a grid = b dt",
            "coupon": fit_c, "price_at_spec_coupon": fit_p,
            "coupon_limit": fit_c["limit"], "coupon_limit_stderr": fit_c["limit_stderr"],
            "coupon_bias_bp_at_reference_steps": 1e4 * fit_c["bias_at_grid"][i_ref], "coupon_bias_bp_at_reference_steps_stderr": 1e4 * fit_c["bias_at_grid_stderr"][i_ref],
            "price_bias_bp_at_reference_steps": 1e4 * fit_p["bias_at_grid"][i_ref], "price_bias_bp_at_reference_steps_stderr": 1e4 * fit_p["bias_at_grid_stderr"][i_ref],
            "smallest_steps_with_fitted_coupon_bias_below_1bp": min(bias_ok) if bias_ok else None,
            "linear_in_dt_chi2": fit_c["chi2"], "dof": fit_c["dof"],
        },
        "passed": bool(rec is not None and rec <= ref_mc) if testable else None,
        "seconds": time.perf_counter() - t0,
    }
    print("timestep: " + "; ".join(f"{r['steps_per_year']}/y {100 * r['coupon']:.3f}% ({1e4 * r['coupon_minus_reference']:+.1f} bp, thr {1e4 * r['threshold']:.1f})" for r in annotated) + f"; recommended {rec}")
    d = out["dt_extrapolation"]
    print(f"timestep dt->0: coupon {100 * d['coupon_limit']:.4f}% +- {1e4 * d['coupon_limit_stderr']:.2f} bp; fitted bias at {REFERENCE_MC['steps_per_year']}/y {d['coupon_bias_bp_at_reference_steps']:+.2f} +- {d['coupon_bias_bp_at_reference_steps_stderr']:.2f} bp; chi2 {d['linear_in_dt_chi2']:.2f} / {d['dof']} dof; <1 bp from {d['smallest_steps_with_fitted_coupon_bias_below_1bp']} steps/y")
    return out


def recommended_steps_note(ts: dict) -> str:
    """Plain reading of recommended_steps_per_year next to config.REFERENCE_MC.

    The criterion is limited by the noise of two independent runs and the fitted O(dt) bias is the finer test; neither
    changes REFERENCE_MC, and a WARNING appears only when its grid fails one of them."""
    rec, ref, ref_mc = ts["recommended_steps_per_year"], ts["reference_steps_per_year"], REFERENCE_MC["steps_per_year"]
    d = ts["dt_extrapolation"]
    fit, rec_fit = d["coupon"], d["smallest_steps_with_fitted_coupon_bias_below_1bp"]
    thr_bp = 1e4 * max(r["threshold"] for r in ts["rows"])
    paths = f"{ts['n_paths'] / 1e6:.1f}M paths per grid and independent seeds"
    if rec is None:
        head = f"No grid in the sweep meets the project's time-step criterion (agreement with {ref} steps/y within max(1 bp, 2 SE of the difference) = {thr_bp:.1f} bp, {paths})."
    else:
        head = (
            f"{rec} steps/y is the result of the project's time-step criterion: the smallest grid such that it and every finer grid up to {ref} steps/y agree with {ref} steps/y "
            f"within max(1 bp, 2 SE of the difference) = {thr_bp:.1f} bp, with {paths}, so the criterion resolves about {thr_bp:.0f} bp, not 1 bp."
        )
    at_rec = ""
    if rec is not None and rec != ref_mc:
        i = fit["steps_per_year"].index(rec)
        at_rec = f"{1e4 * fit['bias_at_grid'][i]:+.2f} +- {1e4 * fit['bias_at_grid_stderr'][i]:.2f} bp at {rec} steps/y, "
    body = (
        f" The fitted O(dt) coupon bias is the finer test (weighted least squares coupon = a + b dt over the {len(fit['steps_per_year'])} grids): {at_rec}"
        f"{d['coupon_bias_bp_at_reference_steps']:+.2f} +- {d['coupon_bias_bp_at_reference_steps_stderr']:.2f} bp at {ref_mc} steps/y (note price at the {100 * BASE_SPEC.coupon_rate:.0f}% coupon "
        f"{d['price_bias_bp_at_reference_steps']:+.2f} +- {d['price_bias_bp_at_reference_steps_stderr']:.2f} bp of notional); "
        + (
            f"it falls below 1 bp from {rec_fit} steps/y (recommended_steps_per_year_fitted_bias_below_1bp)."
            if rec_fit is not None
            else "no grid in the sweep has a fitted bias below 1 bp (recommended_steps_per_year_fitted_bias_below_1bp is null)."
        )
    )
    keep = f" The project keeps config.REFERENCE_MC's {ref_mc} steps/y as its time grid: recommended_steps_per_year is a diagnostic of the project's time-step criterion (agreement within max(1 bp, 2 SE)), not the reference grid."
    warn = ""
    if rec is None or rec > ref_mc:
        warn += f" WARNING: REFERENCE_MC's {ref_mc} steps/y does not pass the project's time-step criterion (agreement within max(1 bp, 2 SE))."
    if rec_fit is None or rec_fit > ref_mc:
        warn += f" WARNING: by the fitted bias, REFERENCE_MC's {ref_mc} steps/y is NOT within 1 bp of the dt -> 0 coupon" + (f"; {rec_fit} steps/y is." if rec_fit is not None else ".")
    return head + body + keep + warn


def check_antithetic(market) -> dict:
    t0 = time.perf_counter()
    df = pricer.discount_factors(market, BASE_SPEC)
    perf = pricer.simulate_perf(market, BASE_SPEC, mc=REFERENCE_MC)
    v = path_values(perf, BASE_SPEC, df)
    _, se_paired = mc_estimate(v, True)
    _, se_formula = mc_estimate(v, False)
    perf_i = pricer.simulate_perf(market, BASE_SPEC, mc={**REFERENCE_MC, "antithetic": False})
    _, se_indep = mc_estimate(path_values(perf_i, BASE_SPEC, df), False)
    legs = V.leg_statistics(perf, BASE_SPEC, df, TARGET_PRICE, REFERENCE_MC["antithetic"])
    res = pricer.price(market, BASE_SPEC, mc=REFERENCE_MC)
    out = {
        "model": "local_vol", **REFERENCE_MC, "coupon_rate": BASE_SPEC.coupon_rate,
        "note_stderr_paired": se_paired, "note_stderr_unpaired_formula_same_paths": se_formula, "note_stderr_independent_run": se_indep,
        "variance_ratio_paired_over_independent_run": (se_paired / se_indep) ** 2,
        "variance_ratio_paired_over_unpaired_formula": (se_paired / se_formula) ** 2,
        "legs": legs, "pricer_coupon_stderr": res["coupon_stderr"],
        "coupon_stderr_consistent_with_pricer": abs(legs["coupon_stderr_delta_method"] - res["coupon_stderr"]) < 1e-12 * max(1.0, res["coupon_stderr"]) + 1e-15,
        "passed": bool((se_paired / se_indep) ** 2 < 1.0 and abs(legs["coupon_stderr_delta_method"] - res["coupon_stderr"]) < 1e-9),
        "seconds": time.perf_counter() - t0,
    }
    print(f"antithetic: variance ratio {out['variance_ratio_paired_over_independent_run']:.3f} (vs independent run), corr(redemption, annuity) {legs['correlation_redemption_annuity']:+.3f}")
    return out


# Monte Carlo grids keep one colour and marker across the validation figures.
MC_STYLE = {52: (ROSE, "o"), 252: (WINE, "D"), 1008: (OLIVE, "v")}


def _mc_style(steps: int) -> tuple[str, str]:
    return MC_STYLE.get(steps, (INK, "s"))


def plot_vanilla(market, van_runs: dict, eurex: dict) -> None:
    """Top row: smiles at T in FIGURE_T. Bottom row: residuals to the fitted surface in vol points.

    `van_runs` maps steps_per_year to vanilla rows (52 and 252 are drawn). On the smile scale the Monte Carlo error bars
    are invisible, so the residual row carries the information of the check."""
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), sharex="col", gridspec_kw={"height_ratios": (1.3, 1.0)})
    grids = sorted(van_runs)
    exp_by_T = {}
    for e in eurex["eurex_repricing"]:
        exp_by_T.setdefault(e["expiry"], e["T"])
    tol_vp = 100 * V.VOL_TOL
    err = {"ls": "none", "ms": 2.5, "elinewidth": 0.6}
    for j, T in enumerate(FIGURE_T):
        top, bot = axes[0, j], axes[1, j]
        m = np.linspace(0.55, 1.25, 200)
        expiry = min(exp_by_T, key=lambda e: abs(exp_by_T[e] - T))
        sm = eurex["smiles"][expiry]
        mm, iv, iv_s = np.asarray(sm["moneyness"]), np.asarray(sm["iv"]), np.asarray(sm["iv_surface"])
        shown = (mm >= m[0]) & (mm <= m[-1])
        top.plot(mm[shown], 100 * iv[shown], ls="none", marker=".", ms=2.5, color=GREY, label="Eurex settlements")
        top.plot(m, 100 * market.surface.implied_vol(np.log(m), T), color=INDIGO, label="Fitted surface")
        col, mk = _mc_style(grids[0])
        rows = [r for r in van_runs[grids[0]] if r["T"] == T and r["kind"] in ("call", "put") and r["otm"] and r["iv_mc"] is not None]
        top.errorbar([r["moneyness"] for r in rows], [100 * r["iv_mc"] for r in rows], yerr=[r["iv_mc_stderr_vp"] for r in rows], color=col, marker=mk, label=f"MC at $T$, {grids[0]} steps/y", **err)
        er = [r for r in eurex["eurex_repricing"] if r["expiry"] == expiry and r["iv_mc"] is not None]
        top.errorbar([r["moneyness"] for r in er], [100 * r["iv_mc"] for r in er], yerr=[r["iv_mc_stderr_vp"] for r in er], color=GREEN, marker="s", label="MC at listed expiry", **err)
        top.text(0.96, 0.95, f"$T$ = {T:.0f} y (listed {sm['T']:.2f} y)", transform=top.transAxes, ha="right", va="top", fontsize=7)
        top.set_xlim(m[0], m[-1])
        bot.axhline(0.0, color=GREY, lw=0.5)
        for y in (tol_vp, -tol_vp):
            bot.axhline(y, color=GREY, ls=":", lw=0.8, label=rf"$\pm${tol_vp:.1f} vol pt")
        bot.plot(mm[shown], 100 * (iv[shown] - iv_s[shown]), ls="none", marker=".", ms=2.5, color=GREY)
        for g, dx in zip(grids, (-0.006, 0.006)):
            col, mk = _mc_style(g)
            rr = [r for r in van_runs[g] if r["T"] == T and r["kind"] in ("call", "put") and r["otm"] and r["iv_mc"] is not None]
            bot.errorbar([r["moneyness"] + dx for r in rr], [r["iv_error_vp"] for r in rr], yerr=[r["iv_mc_stderr_vp"] for r in rr], color=col, marker=mk, label=f"MC at $T$, {g} steps/y", **err)
        bot.set_xlabel("$K/F(T)$")
    axes[0, 0].set_ylabel("Implied vol (%)")
    axes[1, 0].set_ylabel("Residual (vol points)")
    for ax in axes[0, 1:]:
        ax.sharey(axes[0, 0])
    for ax in axes[1, 1:]:
        ax.sharey(axes[1, 0])
    entries = {}
    for ax in (axes[0, 0], axes[1, 0]):
        for h, lab in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(lab, h)
    # the legend fills column by column: market and surface, then the Monte Carlo grids, then the tolerance
    tol = rf"$\pm${tol_vp:.1f} vol pt"
    order = [k for k in entries if k != tol and "listed" not in k] + [k for k in entries if "listed" in k] + [tol]
    fig.tight_layout()
    fig.legend([entries[k] for k in order], order, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
    save(fig, "validation_vanilla_repricing.png")


def plot_digitals(runs: dict) -> None:
    """`runs` maps steps_per_year -> rows; the top row shows levels, the bottom row errors by grid."""
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True)
    grids = sorted(runs)
    cases = (("digital_call", f"Digital call, $K$ = {100 * V.DIGITAL_CALL_STRIKE:g}%"), ("digital_put", f"Digital put, $K$ = {100 * V.DIGITAL_PUT_STRIKE:g}%"))
    err = {"ls": "none", "ms": 2.5, "elinewidth": 0.6}
    for j, (kind, title) in enumerate(cases):
        rows = sorted((r for r in runs[grids[0]] if r["kind"] == kind), key=lambda r: r["T"])
        T = [r["T"] for r in rows]
        top, bot = axes[0, j], axes[1, j]
        top.set_title(title)
        top.plot(T, [r["reference_naive"] for r in rows], color=TEAL, ls="--", label="Naive $DF\\,N(d_2)$")
        top.plot(T, [r["reference"] for r in rows], color=INDIGO, label="Skew-corrected")
        col, mk = _mc_style(grids[0])
        top.errorbar(T, [r["mc"] for r in rows], yerr=[r["mc_stderr"] for r in rows], color=col, marker=mk, **err)
        bot.axhline(0.0, color=GREY, lw=0.5)
        for i, g in enumerate(grids):
            rr = sorted((r for r in runs[g] if r["kind"] == kind), key=lambda r: r["T"])
            col, mk = _mc_style(g)
            bot.errorbar([r["T"] + 0.04 * i for r in rr], [r["error_bp"] for r in rr], yerr=[r["stderr_bp"] for r in rr], color=col, marker=mk, label=f"MC, {g} steps/y", **err)
        bot.set_xlabel("Maturity $T$ (years)")
    axes[0, 0].set_ylabel("Value (per unit notional)")
    axes[1, 0].set_ylabel("MC error (bp of notional)")
    # five series, the Monte Carlo grids interleaved: one legend under the grid, off the data
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for h, lab in zip(*axes[1, 0].get_legend_handles_labels()):
        handles.append(h)
        labels.append(lab)
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
    save(fig, "validation_digitals.png")


def plot_convergence(conv: dict) -> None:
    rows = conv["rows"]
    n = np.array([r["n_paths"] for r in rows])
    c = 100 * np.array([r["coupon"] for r in rows])
    se = 100 * np.array([r["coupon_stderr"] for r in rows])
    ref = 100 * conv["coupon_at_1_6M"]
    sd = conv["seeds_at_reference_n_paths"]
    fig, ax = plt.subplots(figsize=ONE_COL)
    ax.fill_between(n, c - 1.96 * se, c + 1.96 * se, color=GREY, alpha=0.15, lw=0)
    for y in (ref + 0.01, ref - 0.01):
        ax.axhline(y, color=GREY, ls=":", lw=0.8)
    ax.plot(n, c, color=INDIGO, marker="o", ms=2.5)
    seeds = [100 * r["coupon"] for r in sd["rows"]]
    ax.plot([sd["n_paths"]] * len(seeds), seeds, ls="none", marker="x", ms=3, mew=0.6, color=INK)
    ax.annotate(f"{len(seeds)} seeds", (sd["n_paths"], max(seeds)), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=7)
    ax.annotate(rf"{n[-1]:,} paths $\pm$1 bp", (n[0], ref - 0.01), xytext=(2, -2), textcoords="offset points", ha="left", va="top", color=INK, fontsize=7)
    ax.annotate("95% interval", (n[0], c[0] - 1.96 * se[0]), xytext=(3, 3), textcoords="offset points", ha="left", va="bottom", color=INK, fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("Number of paths")
    ax.set_ylabel("Coupon (% p.a.)")
    save(fig, "validation_convergence.png")


def plot_timestep(ts: dict) -> None:
    rows = ts["rows"]
    s = np.array([r["steps_per_year"] for r in rows])
    ref = next(r for r in rows if r["steps_per_year"] == ts["reference_steps_per_year"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=TWO_COL, layout="constrained")
    c, se = 100 * np.array([r["coupon"] for r in rows]), 100 * np.array([r["coupon_stderr"] for r in rows])
    thr = 100 * max(r["threshold"] for r in rows)
    grid = np.geomspace(s.min(), s.max(), 100)
    fc, fp = ts["dt_extrapolation"]["coupon"], ts["dt_extrapolation"]["price_at_spec_coupon"]
    err = {"ls": "none", "ms": 2.5, "elinewidth": 0.6, "color": INDIGO, "marker": "o"}
    p, pse = 100 * np.array([r["price_at_spec_coupon"] for r in rows]), 100 * np.array([r["price_stderr"] for r in rows])
    n_ref = ts["reference_steps_per_year"]
    a1.axhspan(100 * ref["coupon"] - thr, 100 * ref["coupon"] + thr, color=GREY, alpha=0.2, lw=0)
    a1.axhline(100 * ref["coupon"], color=GREY, ls=":", lw=0.8)
    a1.plot(grid, 100 * (fc["limit"] + fc["slope_per_unit_dt"] / grid), color=INDIGO, ls="--", lw=0.8, label="fit")
    a1.errorbar(s, c, yerr=se, **err)
    a1.text(0.97, 0.95, rf"$\Delta t \to 0$: {100 * fc['limit']:.3f}% $\pm$ {1e4 * fc['limit_stderr']:.1f} bp", transform=a1.transAxes, ha="right", va="top", fontsize=7)
    a1.annotate(rf"agreement band: {n_ref} steps/y $\pm$ {1e2 * thr:.1f} bp", (0.03, 100 * ref["coupon"] - thr), xycoords=("axes fraction", "data"), xytext=(0, 3), textcoords="offset points", ha="left", va="bottom", color=INK, fontsize=7)
    a1.set_ylabel("Coupon (% p.a.)")
    a2.axhline(100 * ref["price_at_spec_coupon"], color=GREY, ls=":", lw=0.8)
    a2.annotate(f"{n_ref} steps/y", (0.03, 100 * ref["price_at_spec_coupon"]), xycoords=("axes fraction", "data"), xytext=(0, 3), textcoords="offset points", ha="left", va="bottom", color=INK, fontsize=7)
    a2.plot(grid, 100 * (fp["limit"] + fp["slope_per_unit_dt"] / grid), color=INDIGO, ls="--", lw=0.8, label="fit")
    a2.errorbar(s, p, yerr=pse, **err)
    a2.set_ylabel(f"Price at {100 * BASE_SPEC.coupon_rate:g}% coupon (%)")
    a2.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    for ax, y in ((a1, c), (a2, p)):
        ax.set_xscale("log")
        ax.set_xticks(list(s))
        ax.set_xticklabels([str(int(v)) for v in s])
        ax.minorticks_off()
        ax.set_xlabel("Time steps per year")
        # the fit is labelled between the third and fourth grids, the points next to the second one
        label_lines(ax, at={"fit": float(np.sqrt(s[2] * s[3]))}, labels={"fit": r"$a + b\,\Delta t$"}, fontsize=7)
        ax.annotate(r"Monte Carlo $\pm$1 SE", (s[1], y[1]), xytext=(5, 0), textcoords="offset points", ha="left", va="center", color=INDIGO, fontsize=7)
    save(fig, "validation_timestep.png")


def main() -> None:
    t_all = time.perf_counter()
    check_reference_grid_in_timesteps()  # configuration errors stop the run before any simulation
    market = load_market()
    try:
        eurex_data = eurex_for_market(market)
    except FileNotFoundError as exc:
        raise SystemExit(f"error: {exc}") from None
    market.local_vol(np.zeros(1), 0.0)  # tabulated once, before the checks
    pricing = pricing_metrics()
    coupon, coupon_source = quoted_coupon(pricing)
    print(f"market {market.valuation_date}, spot {market.spot}, surface {model_of(market.surface)}; static-replication coupon {coupon:.4f} ({coupon_source})")
    market_block = {"valuation_date": market.valuation_date.isoformat(), "spot": market.spot, "surface": model_of(market.surface), "atm_forward_vol_5y": pricer.atm_forward_vol(market, 5.0)}
    # every term the pricing check compares (autocall.analysis.validation.SPEC_TERMS) is recorded, so the two cannot drift apart
    base_spec_block = {**{k: getattr(BASE_SPEC, k) for k in V.SPEC_TERMS}, "coupon_rate": BASE_SPEC.coupon_rate, "target_price": TARGET_PRICE}

    vanilla, van_plot = check_vanillas(market)
    eurex, eurex_plot = check_eurex(market, eurex_data)
    static = check_static(market, coupon, coupon_source)
    conv = check_mc_convergence(market)
    ts = check_timestep(market)
    # the 52 vs 252-step cross-check of pricing.json against this dt fit (run_pricing.py runs first in a refresh)
    ts["pricing_check_comparison"] = V.pricing_check_comparison(_py(pricing), _py(ts), _py(market_block), _py(base_spec_block))
    cmp_ = ts["pricing_check_comparison"]
    print(
        f"timestep vs pricing.json check: measured {cmp_['measured_difference_check_minus_headline_bp']['value']:+.2f} +- {cmp_['measured_difference_check_minus_headline_bp']['stderr']:.2f} bp, "
        f"implied {cmp_['implied_difference_check_minus_headline_bp']['value']:+.2f} +- {cmp_['implied_difference_check_minus_headline_bp']['stderr']:.2f} bp, z {cmp_['z']:+.2f}, agree {cmp_['agree']}"
        if cmp_["compared"]
        else f"timestep vs pricing.json check: not compared ({cmp_['reason']})"
    )
    anti = check_antithetic(market)

    plot_vanilla(market, {steps: van_plot[label] for label, _, steps in VANILLA_RUNS if steps in (52, 252)}, eurex_plot)
    plot_digitals({steps: van_plot[label] for label, _, steps in VANILLA_RUNS})
    plot_convergence(conv)
    plot_timestep(ts)

    checks = {
        "vanilla_repricing_52_steps": vanilla["vanilla_repricing"]["passed"],
        "vanilla_repricing_252_steps": vanilla["vanilla_repricing_252"]["passed"],
        "vanilla_repricing_1008_steps_T_le_1": vanilla["vanilla_repricing_1008"]["passed"],
        "vanilla_repricing_dt_to_zero": vanilla["discretisation_extrapolation"]["passed"],
        "eurex_vs_settlement_52_steps": eurex["eurex_repricing"]["passed_vs_settlement"],
        "eurex_vs_surface_52_steps": eurex["eurex_repricing"]["passed_vs_surface"],
        "eurex_vs_settlement_252_steps": eurex["eurex_repricing_252"]["passed_vs_settlement"],
        "eurex_vs_surface_252_steps": eurex["eurex_repricing_252"]["passed_vs_surface"],
        # "reference_mc" keys test runs on config.REFERENCE_MC's grid, whatever its steps_per_year
        "static_replication_local_vol_reference_mc_steps": static["local_vol"]["passed"],
        "static_replication_local_vol_252_steps": static["local_vol"]["passed_252"],
        "static_replication_flat_bs": static["flat_bs"]["passed"],
        "mc_stderr_matches_seed_dispersion": conv["passed"],
        "timestep_reference_mc_adequate_by_criterion": ts["passed"],
        "timestep_fitted_coupon_bias_at_reference_mc_below_1bp": bool(abs(ts["dt_extrapolation"]["coupon_bias_bp_at_reference_steps"]) < 1.0),
        "antithetic_reduces_variance_and_stderr_consistent": anti["passed"],
    }
    # A check is listed only when it can fail: with REFERENCE_MC on 252 steps/y the 252-step static check repeats the
    # REFERENCE_MC one on the same runs, and the time-step criterion compares REFERENCE_MC's grid with itself
    # (timestep_convergence.reference_mc_criterion_note).
    if REFERENCE_MC["steps_per_year"] == 252:
        del checks["static_replication_local_vol_252_steps"]
    if ts["passed"] is None:
        del checks["timestep_reference_mc_adequate_by_criterion"]
    rec = ts["recommended_steps_per_year"]
    bias = ts["dt_extrapolation"]
    lv = market.lv_settings
    rec_fit = bias["smallest_steps_with_fitted_coupon_bias_below_1bp"]
    ref_mc = REFERENCE_MC["steps_per_year"]
    full, short = vanilla_grids()
    coarse, fine = min(full), max(full)
    thr_bp = 1e4 * max(r["threshold"] for r in ts["rows"])
    assumptions = [
        "Vanillas and digitals are priced per unit of spot = per unit of notional (initial fixing = spot); strikes K/F(T) use the parity-implied forward; discounting with market.df(T).",
        "Black-76 references read the fitted svi_theta surface at k = ln(K/F(T)); the skew-corrected digital is -dC/dK = DF N(d2) - vega_K dsigma/dK with dsigma/dK analytic (dw/dk from the surface). A Dupire local vol reproduces these exactly; residuals are Monte Carlo noise, the O(dt) weak error of the log-Euler scheme and the local vol tabulation "
        f"(dk {(lv.k_max - lv.k_min) / (lv.n_k - 1):.4f}, dt {lv.dt:.5f} y, t frozen below {lv.t_min:.4f} y, clipped to [{100 * lv.floor:.0f}%, {100 * lv.cap:.0f}%]).",
        "Pass criterion (checks 1 and 1b): |error| <= max(3 SE, 0.1 vol point) applied to rows with |ln(K/F)| <= 2 sigma_ATM(T) sqrt(T); the 0.1 vol point is converted to price with the Black-76 vega for vanillas and with |d N(d2)/dsigma| for digitals; it is applied to in-the-money rows too, which also carry the sampling noise of the forward through parity. Rows outside the band are reported, not tested.",
        "Implied vols of Monte Carlo prices are inverted on the out-of-the-money instrument (put below the forward, call above), as in the surface fit; their standard error is SE_price / vega.",
        f"Grids: {_and(full)} steps/y for every maturity" + "".join(f", {s} steps/y for T <= {m:g}" for m, s in short)
        + f" (config.REFERENCE_MC uses {ref_mc} steps/y{'' if ref_mc in full else ', not one of these grids'}; these grids are a design choice, and the extra runs separate the O(dt) weak error from Monte Carlo noise and from the market layer). "
        "The dt -> 0 limit of each price error is a weighted least-squares fit error = a + b dt over the grids run for that maturity; 'limit_iv_error_vp' converts it with the vega (0.1 vol point = tolerance_bp). "
        f"The grids share the seed, so they draw the same normal sequence but apply it at different times: up to a common observation date the {coarse} steps/y run uses the first {coarse}/{fine} of the normals of the {fine} steps/y run, "
        f"so their Brownian drivers at that date correlate at about sqrt({coarse}/{fine}) = {np.sqrt(coarse / fine):.2f}; the fit treats the runs as independent, which overstates its standard errors (conservative).",
        "Eurex comparison: nearest listed expiry to 1y, 3y, 5y and nearest listed strike to each K/F target, OTM settlement; the Monte Carlo is re-simulated with the exact listed expiries among its observation dates (autocall.mc.simulate_local_vol with the snapshot's local vol and forward, the same call pricer.simulate_perf makes; AutocallSpec cannot hold unequally spaced dates), "
        f"at {' and at '.join(str(s) for _, s in EUREX_RUNS)} steps/y (config.REFERENCE_MC uses {ref_mc}). Settlements are Eurex model prices, not traded quotes. "
        "Two flags with the criterion max(3 SE, 0.1 vol point): iv_MC - iv_settlement (end to end: calibration error plus simulation error, the check copied to 'passed') and iv_MC - iv_surface (the simulation alone; the calibration residual iv_surface - iv_settlement is reported per row and in calibration.json).",
        f"Static replication coupon: {coupon_source}. The identity holds leg by leg on every path for autocall_trigger = inf and memory = False; the memory value is the paired Monte Carlo difference (same paths) with memory on, no autocall.",
        "Flat Black-Scholes uses the ATM-forward implied vol at 5 years (pricer default) on the parity-implied forward and discount curves; its legs are exact closed forms and its sampler is exact, so any difference is Monte Carlo noise.",
        f"Monte Carlo convergence: REFERENCE_MC seed for the path sweep (nested streams per batch, so the estimates at different n_paths share part of their paths); {N_SEEDS} independent seeds (REFERENCE_MC seed + 1..{N_SEEDS}) at {REFERENCE_MC['n_paths']:,} paths; the dispersion ratio has a standard error of about ratio / sqrt(2(n-1)) = ratio x {1 / np.sqrt(2 * (N_SEEDS - 1)):.3f} with {N_SEEDS} seeds. Paths for 1 bp assume 1/sqrt(n) scaling.",
        f"Time-step convergence: independent seeds per grid (REFERENCE_MC seed + steps_per_year), so differences carry the Monte Carlo noise of both runs; recommended_steps_per_year is the smallest grid such that it and every finer grid up to {TIMESTEP_REFERENCE} agree with {TIMESTEP_REFERENCE} within max(1 bp, 2 SE of the difference), the project's time-step criterion, "
        f"whose resolution with {TIMESTEP_N_PATHS / 1e6:.1f}M paths per grid is the 2 SE term (about {thr_bp:.0f} bp), not the 1 bp floor; it is a diagnostic: config.REFERENCE_MC stays at {ref_mc} steps/y. "
        f"recommended_steps_per_year_fitted_bias_below_1bp is the smallest grid whose fitted O(dt) coupon bias (weighted least squares over the {len(TIMESTEPS)} grids) is below 1 bp in absolute value. "
        + (
            ""
            if ts["reference_mc_tested_by_criterion"]
            else f"The criterion compares every grid with {TIMESTEP_REFERENCE} steps/y, which is not finer than config.REFERENCE_MC's {ref_mc} steps/y, so it cannot fail for REFERENCE_MC and is not a check here; "
            "checks.timestep_fitted_coupon_bias_at_reference_mc_below_1bp is the test of REFERENCE_MC's grid. "
        )
        + "The annual observation dates are grid points on every grid tested, 12/y included (autocall.mc.build_time_grid places every observation date on the grid).",
        "Antithetic variance ratio: paired standard error (400k paths = 200k pairs) over the standard error of an independent run with 400k non-antithetic paths and the same seed label (different stream), at equal path count; the formula ratio treats the paired sample as independent. The 'passed' flag only asks for a ratio below 1 and a coupon standard error equal to the pricer's; it does not test the size of the reduction.",
        "Wall times are single runs on a shared machine (Apple M4, other jobs running): indicative only.",
    ]
    metrics = {
        "generated_by": "scripts/run_validation.py",
        "assumptions": assumptions,
        "market": market_block,
        "base_spec": base_spec_block,
        "reference_mc": dict(REFERENCE_MC),
        "checks": checks,
        "all_passed": all(checks.values()),
        "vanilla_repricing": vanilla["vanilla_repricing"],
        "vanilla_repricing_252": vanilla["vanilla_repricing_252"],
        "vanilla_repricing_1008": vanilla["vanilla_repricing_1008"],
        "discretisation_extrapolation": vanilla["discretisation_extrapolation"],
        "eurex_repricing": eurex["eurex_repricing"],
        "eurex_repricing_252": eurex["eurex_repricing_252"],
        "static_replication": static,
        "mc_convergence": conv,
        "timestep_convergence": ts,
        "recommended_steps_per_year": rec,
        "recommended_steps_per_year_fitted_bias_below_1bp": rec_fit,
        "recommended_steps_per_year_note": recommended_steps_note(ts),
        "antithetic": anti,
        "figures": [f"results/figures/validation_{n}.png" for n in ("vanilla_repricing", "digitals", "convergence", "timestep")],
        "runtime_seconds": time.perf_counter() - t_all,
    }
    path = save_metrics("validation", _py(metrics))
    print(f"all_passed {metrics['all_passed']}; checks {checks}; recommended steps/y {rec}; {metrics['runtime_seconds']:.0f}s; wrote {path}")


if __name__ == "__main__":
    main()
