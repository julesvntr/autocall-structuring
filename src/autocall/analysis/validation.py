"""Validation of the pricing chain on the calibrated market: vanilla repricing against Black-76 and Eurex
settlements, static replication, Monte Carlo and time-step convergence, antithetic effectiveness.

- perf = S_t / S_0, so prices are per unit of spot and of notional; strikes are in performance units,
  forwards are F(t) / S_0.
- Price errors are in bp of spot, vol errors in vol points. Standard errors are those of `mc_estimate`.
- Pass criterion `within_tolerance`: |error| <= max(n_se x stderr, abs_tol), with abs_tol = 0.1 vol point
  converted to price by the vega (for a digital, by |d N(d2) / dsigma|).
- Digital call = -dC/dK = DF N(d2) - vega_K dsigma/dK, digital put = DF N(-d2) + vega_K dsigma/dK.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from autocall.market import MarketSnapshot
from autocall.market.eurex import EurexData, OptionChain
from autocall.market.implied import black76_vega, implied_vol
from autocall.mc import black_call, black_digital_call, black_digital_put, black_put
from autocall.product import AutocallSpec, cashflow_components, mc_estimate, path_values

_SQRT2PI = np.sqrt(2.0 * np.pi)

MONEYNESS = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2)  # K / F(T)
DIGITAL_CALL_STRIKE = 0.8  # coupon barrier, in performance units
DIGITAL_PUT_STRIKE = 0.6  # protection barrier, in performance units
N_SE = 3.0
VOL_TOL = 0.001  # 0.1 vol point, in vol units
N_SD_INSIDE = 2.0  # |ln(K/F)| <= 2 sigma_ATM sqrt(T) defines the region where the criterion applies

REQUIRED_METRIC_KEYS = (
    "generated_by",
    "assumptions",
    "checks",
    "all_passed",
    "vanilla_repricing",
    "vanilla_repricing_252",
    "vanilla_repricing_1008",
    "discretisation_extrapolation",
    "eurex_repricing",
    "eurex_repricing_252",
    "static_replication",
    "mc_convergence",
    "timestep_convergence",
    "recommended_steps_per_year",
    "antithetic",
)




def within_tolerance(error: float, stderr: float, n_se: float = N_SE, abs_tol: float = 0.0) -> bool:
    e = float(error)
    return bool(np.isfinite(e) and abs(e) <= max(n_se * float(stderr), float(abs_tol)))




def _d12(F, K, T, sigma) -> tuple[np.ndarray, np.ndarray]:
    F, K, T, sigma = (np.asarray(a, dtype=float) for a in (F, K, T, sigma))
    s = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * s**2) / s
    return d1, d1 - s


def skew_digital(F, K, T, sigma, dsigma_dK, df=1.0, is_call=True) -> np.ndarray:
    """Skew-corrected cash-or-nothing digital under Black-76 with a strike-dependent vol.

    Call: -dC/dK = DF N(d2) - vega_K dsigma/dK; put: DF N(-d2) + vega_K dsigma/dK. `vega_K` = DF F n(d1) sqrt(T);
    `dsigma_dK` is the slope of the implied vol in the strike.
    """
    d1, d2 = _d12(F, K, T, sigma)
    vega = np.asarray(df, dtype=float) * np.asarray(F, dtype=float) * np.exp(-0.5 * d1 * d1) / _SQRT2PI * np.sqrt(np.asarray(T, dtype=float))
    skew = vega * np.asarray(dsigma_dK, dtype=float)
    return np.where(is_call, df * ndtr(d2) - skew, df * ndtr(-d2) + skew)


def digital_vol_sensitivity(F, K, T, sigma, df=1.0) -> np.ndarray:
    """|d(DF N(d2)) / dsigma| = DF n(d2) |d1| / sigma: price change of a digital per unit of flat vol."""
    d1, d2 = _d12(F, K, T, sigma)
    return np.asarray(df, dtype=float) * np.exp(-0.5 * d2 * d2) / _SQRT2PI * np.abs(d1) / np.asarray(sigma, dtype=float)


def surface_vol_skew(surface, k, T) -> tuple[np.ndarray, np.ndarray]:
    w, w_k, _, _ = surface.derivatives(np.asarray(k, dtype=float), T)
    sigma = np.sqrt(w / T)
    return sigma, w_k / (2.0 * sigma * T)


def implied_vol_with_stderr(price, stderr, F, K, T, df, is_call) -> tuple[np.ndarray, np.ndarray]:
    iv = implied_vol(price, F, K, T, df, is_call)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.asarray(stderr, dtype=float) / black76_vega(F, K, T, iv, df)
    return iv, se




@dataclass(frozen=True)
class EuropeanReferences:
    """Black-76 values on the fitted surface at one maturity, per unit of spot (DF included)."""

    T: float
    F: float  # F(T) / spot
    df: float
    K: np.ndarray  # strikes in performance units
    k: np.ndarray  # ln(K / F)
    sigma: np.ndarray
    dsigma_dK: np.ndarray
    call: np.ndarray
    put: np.ndarray
    digital_call: np.ndarray  # skew-corrected
    digital_put: np.ndarray
    digital_call_naive: np.ndarray  # DF N(d2)
    digital_put_naive: np.ndarray
    vega: np.ndarray  # per unit of vol
    digital_dsigma: np.ndarray  # |d N(d2)/dsigma|, DF included


def european_references(market: MarketSnapshot, T: float, K) -> EuropeanReferences:
    K = np.atleast_1d(np.asarray(K, dtype=float))
    F = float(market.fwd(T)) / market.spot
    df = float(market.df(T))
    k = np.log(K / F)
    sigma, dsig_dk = surface_vol_skew(market.surface, k, T)
    dsig_dK = dsig_dk / K
    return EuropeanReferences(
        T=T,
        F=F,
        df=df,
        K=K,
        k=k,
        sigma=sigma,
        dsigma_dK=dsig_dK,
        call=black_call(F, K, T, sigma, df),
        put=black_put(F, K, T, sigma, df),
        digital_call=skew_digital(F, K, T, sigma, dsig_dK, df, True),
        digital_put=skew_digital(F, K, T, sigma, dsig_dK, df, False),
        digital_call_naive=black_digital_call(F, K, T, sigma, df),
        digital_put_naive=black_digital_put(F, K, T, sigma, df),
        vega=black76_vega(F, K, T, sigma, df),
        digital_dsigma=digital_vol_sensitivity(F, K, T, sigma, df),
    )




def _mc(values: np.ndarray, antithetic: bool) -> tuple[float, float]:
    return mc_estimate(values, antithetic)


def vanilla_rows(perf_T: np.ndarray, market: MarketSnapshot, T: float, moneyness=MONEYNESS, antithetic: bool = True) -> list[dict]:
    """Monte Carlo European calls, puts and the two product digitals at maturity T against the surface.

    `perf_T` is the (n_paths,) performance at T in the antithetic layout. Price errors are in bp of spot,
    the implied vol of the out-of-the-money vanilla in vol points. `inside_2sd` marks |ln(K/F)| <= 2 sigma_ATM sqrt(T),
    where the criterion is meant to hold.
    """
    perf_T = np.asarray(perf_T, dtype=float)
    F = float(market.fwd(T)) / market.spot
    df = float(market.df(T))
    sigma_atm = float(market.surface.implied_vol(np.array([0.0]), T)[0])
    band = N_SD_INSIDE * sigma_atm * np.sqrt(T)
    rows = []

    fwd_mc, fwd_se = _mc(perf_T, antithetic)
    rows.append(
        {
            "T": T, "kind": "forward", "moneyness": None, "strike": None, "k": None, "otm": None,
            "mc": fwd_mc, "mc_stderr": fwd_se, "reference": F, "reference_naive": None,
            "error_bp": 1e4 * (fwd_mc - F), "stderr_bp": 1e4 * fwd_se, "z": (fwd_mc - F) / fwd_se,
            "tolerance_bp": 0.0, "iv_surface": None, "iv_mc": None, "iv_mc_stderr_vp": None, "iv_error_vp": None,
            "inside_2sd": True, "passed": within_tolerance(fwd_mc - F, fwd_se),
        }
    )

    K_van = np.asarray(moneyness, dtype=float) * F
    ref = european_references(market, T, K_van)
    for j, K in enumerate(K_van):
        for kind, payoff, reference in (
            ("call", df * np.maximum(perf_T - K, 0.0), ref.call[j]),
            ("put", df * np.maximum(K - perf_T, 0.0), ref.put[j]),
        ):
            mc, se = _mc(payoff, antithetic)
            otm = (kind == "call") == (K >= F)
            err = mc - reference
            iv_mc, iv_se = implied_vol_with_stderr(mc, se, F, K, T, df, kind == "call")
            rows.append(
                {
                    "T": T, "kind": kind, "moneyness": float(moneyness[j]), "strike": float(K), "k": float(ref.k[j]), "otm": bool(otm),
                    "mc": mc, "mc_stderr": se, "reference": float(reference), "reference_naive": None,
                    "error_bp": 1e4 * err, "stderr_bp": 1e4 * se, "z": err / se,
                    "tolerance_bp": 1e4 * float(ref.vega[j]) * VOL_TOL,
                    "iv_surface": float(ref.sigma[j]),
                    "iv_mc": float(iv_mc) if np.isfinite(iv_mc) else None,
                    "iv_mc_stderr_vp": 100.0 * float(iv_se) if np.isfinite(iv_se) else None,
                    "iv_error_vp": 100.0 * float(iv_mc - ref.sigma[j]) if np.isfinite(iv_mc) else None,
                    "inside_2sd": bool(abs(ref.k[j]) <= band),
                    "passed": within_tolerance(err, se, abs_tol=float(ref.vega[j]) * VOL_TOL),
                }
            )

    K_dig = np.array([DIGITAL_CALL_STRIKE, DIGITAL_PUT_STRIKE])
    dref = european_references(market, T, K_dig)
    for j, (kind, payoff, reference, naive) in enumerate(
        (
            ("digital_call", df * (perf_T > K_dig[0]), dref.digital_call[0], dref.digital_call_naive[0]),
            ("digital_put", df * (perf_T < K_dig[1]), dref.digital_put[1], dref.digital_put_naive[1]),
        )
    ):
        mc, se = _mc(payoff.astype(float), antithetic)
        err = mc - float(reference)
        tol = float(dref.digital_dsigma[j]) * VOL_TOL
        rows.append(
            {
                "T": T, "kind": kind, "moneyness": float(K_dig[j] / F), "strike": float(K_dig[j]), "k": float(dref.k[j]), "otm": None,
                "mc": mc, "mc_stderr": se, "reference": float(reference), "reference_naive": float(naive),
                "error_bp": 1e4 * err, "stderr_bp": 1e4 * se, "z": err / se, "tolerance_bp": 1e4 * tol,
                "iv_surface": float(dref.sigma[j]), "iv_mc": None, "iv_mc_stderr_vp": None, "iv_error_vp": None,
                "inside_2sd": bool(abs(dref.k[j]) <= band),
                "passed": within_tolerance(err, se, abs_tol=tol),
            }
        )
    return rows


def summarize_rows(rows: list[dict]) -> dict:
    """Pass flag and worst statistics over the rows inside the 2 sd band."""
    inside = [r for r in rows if r["inside_2sd"]]
    failed = [r for r in inside if not r["passed"]]
    iv_err = [abs(r["iv_error_vp"]) for r in inside if r["iv_error_vp"] is not None and r["otm"]]
    return {
        "n_rows": len(rows),
        "n_inside_2sd": len(inside),
        "n_failed_inside_2sd": len(failed),
        "failed_inside_2sd": [{"T": r["T"], "kind": r["kind"], "moneyness": r["moneyness"], "z": r["z"], "error_bp": r["error_bp"]} for r in failed],
        "max_abs_z_inside_2sd": max(abs(r["z"]) for r in inside),
        "max_abs_iv_error_vp_otm_inside_2sd": max(iv_err) if iv_err else None,
        "n_failed_outside_2sd": sum(1 for r in rows if not r["inside_2sd"] and not r["passed"]),
        "passed": not failed,
    }




def nearest_chain(data: EurexData, T_target: float) -> OptionChain:
    return min(data.chains, key=lambda c: abs(c.T - T_target))


def eurex_targets(chain: OptionChain, F: float, moneyness=MONEYNESS) -> list[dict]:
    """Nearest listed strike to each K/F target whose out-of-the-money side settles: puts for K < F, calls for K >= F, as in the surface fit. Duplicates are dropped."""
    out, seen = [], set()
    for m in moneyness:
        otm_ok = np.where(chain.strikes < F, np.isfinite(chain.put), np.isfinite(chain.call))
        cand = np.flatnonzero(otm_ok)
        if cand.size == 0:
            continue
        i = int(cand[np.argmin(np.abs(chain.strikes[cand] - m * F))])
        K = float(chain.strikes[i])
        if K in seen:
            continue
        seen.add(K)
        is_call = bool(K >= F)
        out.append(
            {
                "target_moneyness": float(m), "strike": K, "moneyness": K / F, "is_call": is_call,
                "settle": float(chain.call[i] if is_call else chain.put[i]),
                "open_interest": float(chain.call_oi[i] if is_call else chain.put_oi[i]),
            }
        )
    return out


def eurex_rows(perf_T: np.ndarray, market: MarketSnapshot, chain: OptionChain, targets: list[dict], antithetic: bool = True) -> list[dict]:
    """Monte Carlo at the listed expiry and strikes against the settlement and the fitted surface.

    iv_MC - iv_settlement = (iv_MC - iv_surface) + (iv_surface - iv_settlement): `mc_vs_surface_vp` is the
    simulation error, `fit_residual_vp` the calibration error at the quote. `passed_vs_settlement` (also
    `passed`) and `passed_vs_surface` use max(3 SE, 0.1 vol point).
    """
    T = chain.T
    spot = market.spot
    F = float(market.fwd(T))
    df = float(market.df(T))
    q = market.quotes
    sigma_atm = float(market.surface.implied_vol(np.array([0.0]), T)[0])
    band = N_SD_INSIDE * sigma_atm * np.sqrt(T)
    rows = []
    for tg in targets:
        K, is_call = tg["strike"], tg["is_call"]
        payoff = df * (np.maximum(perf_T - K / spot, 0.0) if is_call else np.maximum(K / spot - perf_T, 0.0))
        mc, se = _mc(payoff, antithetic)
        settle = tg["settle"] / spot
        iv_mkt = float(implied_vol(settle, F / spot, K / spot, T, df, is_call))
        iv_surf = float(market.surface.implied_vol(np.array([np.log(K / F)]), T)[0])
        iv_mc, iv_se = implied_vol_with_stderr(mc, se, F / spot, K / spot, T, df, is_call)
        iv_mc, iv_se = float(iv_mc), float(iv_se)
        err_vp = 100.0 * (iv_mc - iv_mkt) if np.isfinite(iv_mc) and np.isfinite(iv_mkt) else np.nan
        fit_vp = 100.0 * (iv_surf - iv_mkt) if np.isfinite(iv_mkt) else np.nan
        surf_vp = 100.0 * (iv_mc - iv_surf) if np.isfinite(iv_mc) else np.nan
        se_vp = 100.0 * iv_se
        tol_vp = 100.0 * VOL_TOL
        ok_settle = within_tolerance(err_vp, se_vp, abs_tol=tol_vp)
        ok_surface = within_tolerance(surf_vp, se_vp, abs_tol=tol_vp)
        rows.append(
            {
                "expiry": chain.expiry.isoformat(), "T": T, "strike": K, "moneyness": tg["moneyness"], "k": float(np.log(K / F)),
                "is_call": is_call, "settle_index_points": tg["settle"], "open_interest": tg["open_interest"],
                "used_in_fit": bool(np.any((q.T == T) & (q.K == K))),
                "mc": mc, "mc_stderr": se, "settle": settle,
                "error_bp": 1e4 * (mc - settle), "stderr_bp": 1e4 * se, "z": (mc - settle) / se,
                "iv_eurex": iv_mkt if np.isfinite(iv_mkt) else None, "iv_surface": iv_surf,
                "iv_mc": iv_mc if np.isfinite(iv_mc) else None, "iv_mc_stderr_vp": se_vp if np.isfinite(se_vp) else None,
                "iv_error_vp": err_vp if np.isfinite(err_vp) else None, "fit_residual_vp": fit_vp if np.isfinite(fit_vp) else None,
                "mc_vs_surface_vp": surf_vp if np.isfinite(surf_vp) else None,
                "tolerance_vp": max(N_SE * se_vp, tol_vp) if np.isfinite(se_vp) else None,
                "inside_2sd": bool(abs(np.log(K / F)) <= band),
                "passed_vs_settlement": ok_settle, "passed_vs_surface": ok_surface, "passed": ok_settle,
            }
        )
    return rows


def summarize_eurex_rows(rows: list[dict]) -> dict:
    inside = [r for r in rows if r["inside_2sd"]]
    fail_settle = [r for r in inside if not r["passed_vs_settlement"]]
    fail_surf = [r for r in inside if not r["passed_vs_surface"]]
    def summary(r):
        return {k: r[k] for k in ("expiry", "strike", "moneyness", "iv_error_vp", "mc_vs_surface_vp", "fit_residual_vp", "tolerance_vp")}

    def worst(key):
        vals = [abs(r[key]) for r in inside if r[key] is not None]
        return max(vals) if vals else None

    def rmse(key):
        vals = [r[key] ** 2 for r in inside if r[key] is not None]
        return float(np.sqrt(np.mean(vals))) if vals else None

    return {
        "n_rows": len(rows),
        "n_inside_2sd": len(inside),
        "n_failed_vs_settlement_inside_2sd": len(fail_settle),
        "n_failed_vs_surface_inside_2sd": len(fail_surf),
        "failed_vs_settlement_inside_2sd": [summary(r) for r in fail_settle],
        "failed_vs_surface_inside_2sd": [summary(r) for r in fail_surf],
        "max_abs_iv_error_vp_inside_2sd": worst("iv_error_vp"),
        "max_abs_mc_vs_surface_vp_inside_2sd": worst("mc_vs_surface_vp"),
        "max_abs_fit_residual_vp_inside_2sd": worst("fit_residual_vp"),
        "rmse_iv_error_vp_inside_2sd": rmse("iv_error_vp"),
        "rmse_mc_vs_surface_vp_inside_2sd": rmse("mc_vs_surface_vp"),
        "rmse_fit_residual_vp_inside_2sd": rmse("fit_residual_vp"),
        "passed_vs_settlement": not fail_settle,
        "passed_vs_surface": not fail_surf,
        "passed": not fail_settle,
    }




def _check_static_spec(spec: AutocallSpec) -> None:
    if np.isfinite(spec.autocall_trigger) or spec.memory:
        raise ValueError("static replication needs autocall_trigger = inf and memory = False")


def static_leg_paths(perf: np.ndarray, spec: AutocallSpec, discount_factors) -> dict[str, np.ndarray]:
    """Per-path discounted legs of the no-autocall, no-memory note; they sum to `path_values`.

    With b the protection barrier, the maturity redemption equals 1 - (b - perf_T)^+ - (1 - b) 1{perf_T < b},
    which gives the put and digital put legs.
    """
    _check_static_spec(spec)
    perf = np.atleast_2d(np.asarray(perf, dtype=float))
    df = np.asarray(discount_factors, dtype=float)
    if perf.shape[1] != spec.n_obs or df.shape != (spec.n_obs,):
        raise ValueError("perf and discount_factors must have spec.n_obs observations")
    b = spec.protection_barrier
    p_T = perf[:, -1]
    return {
        "zero_coupon": np.full(perf.shape[0], df[-1]),
        "coupons": spec.period_coupon * ((perf >= spec.coupon_barrier).astype(float) @ df),
        "put": -df[-1] * np.maximum(b - p_T, 0.0),
        "digital_put": -df[-1] * (1.0 - b) * (p_T < b).astype(float),
    }


def static_replication_mc(perf: np.ndarray, spec: AutocallSpec, discount_factors, antithetic: bool = True) -> dict:
    legs = static_leg_paths(perf, spec, discount_factors)
    out = {}
    for name, v in legs.items():
        m, s = _mc(v, antithetic)
        out[name], out[name + "_stderr"] = m, s
    total, total_se = _mc(path_values(perf, spec, discount_factors), antithetic)
    out["total"], out["total_stderr"] = total, total_se
    return out


def static_replication_analytic(market: MarketSnapshot, spec: AutocallSpec, discount_factors, model: str = "local_vol", flat_sigma: float | None = None) -> dict:
    """Analytic legs of the no-autocall, no-memory note, per unit of notional.

    "local_vol": Black-76 on the fitted surface with skew-corrected digitals. "flat_bs": closed forms at
    `flat_sigma`. `discount_factors` are those used for the note.
    """
    _check_static_spec(spec)
    t = spec.obs_times()
    T = float(t[-1])
    df = np.asarray(discount_factors, dtype=float)
    F = np.asarray(market.fwd(t), dtype=float) / market.spot
    cb, b = spec.coupon_barrier, spec.protection_barrier
    if model == "local_vol":
        dig = np.array([float(european_references(market, float(ti), cb).digital_call[0] / market.df(ti)) for ti in t])  # undiscounted Q(perf_i >= cb)
        refT = european_references(market, T, b)
        put = float(refT.put[0] / market.df(T)) * df[-1]
        dput = float(refT.digital_put[0] / market.df(T)) * df[-1]
        sigma = None
    elif model == "flat_bs":
        if flat_sigma is None:
            raise ValueError("flat_bs needs flat_sigma")
        sigma = float(flat_sigma)
        dig = black_digital_call(F, cb, t, sigma, 1.0)
        put = float(black_put(F[-1], b, T, sigma, df[-1]))
        dput = float(black_digital_put(F[-1], b, T, sigma, df[-1]))
    else:
        raise ValueError(f"unknown model {model!r}")
    legs = {
        "zero_coupon": float(df[-1]),
        "coupons": float(spec.period_coupon * np.sum(df * dig)),
        "put": -put,
        "digital_put": -(1.0 - b) * dput,
    }
    legs["total"] = float(sum(legs.values()))
    legs["model"], legs["flat_sigma"] = model, sigma
    return legs




def dispersion_ratio(estimates, stderrs) -> dict:
    """Dispersion of independent estimates against their mean reported standard error; about 1 if the errors are right."""
    x, s = np.asarray(estimates, dtype=float), np.asarray(stderrs, dtype=float)
    n = x.size
    if n < 2:
        raise ValueError("need at least two estimates")
    emp = float(x.std(ddof=1))
    ratio = emp / float(s.mean())
    return {
        "n": int(n),
        "mean": float(x.mean()),
        "empirical_std": emp,
        "mean_reported_stderr": float(s.mean()),
        "ratio_empirical_over_reported": ratio,
        "ratio_stderr": ratio / np.sqrt(2.0 * (n - 1)),
    }


def paths_for_stderr(n_paths: int, stderr: float, target_stderr: float) -> int:
    return int(np.ceil(n_paths * (stderr / target_stderr) ** 2))


def extrapolate_dt_zero(values, stderrs, steps_per_year) -> dict:
    """Weighted least squares of value = a + b dt, dt = 1 / steps_per_year, on independent runs.

    `a` is the dt -> 0 limit (weak error O(dt)). Two points fit exactly; `chi2` on dof = n - 2 tests
    whether the error is linear in dt.
    """
    y, s, n = (np.asarray(a, dtype=float) for a in (values, stderrs, steps_per_year))
    if y.size < 2 or np.unique(n).size < 2:
        raise ValueError("need at least two different grids")
    x = 1.0 / n
    X = np.column_stack([np.ones_like(x), x])
    W = 1.0 / s**2
    cov = np.linalg.inv(X.T @ (W[:, None] * X))
    beta = cov @ (X.T @ (W * y))
    resid = y - X @ beta
    return {
        "steps_per_year": n.astype(int).tolist(),
        "limit": float(beta[0]),
        "limit_stderr": float(np.sqrt(cov[0, 0])),
        "slope_per_unit_dt": float(beta[1]),
        "slope_stderr": float(np.sqrt(cov[1, 1])),
        "bias_at_grid": (beta[1] * x).tolist(),
        "bias_at_grid_stderr": (np.sqrt(cov[1, 1]) * x).tolist(),
        "chi2": float(np.sum(W * resid**2)),
        "dof": int(y.size - 2),
    }


def recommended_steps(rows: list[dict], reference_steps: int = 252, min_bp: float = 1e-4, n_se: float = 2.0) -> tuple[int | None, list[dict]]:
    """Smallest steps_per_year such that it and every finer grid agree with the reference grid.

    Agreement: |coupon - coupon_ref| <= max(min_bp, n_se * sqrt(se^2 + se_ref^2)), independent seeds.
    """
    ref = next(r for r in rows if r["steps_per_year"] == reference_steps)
    annotated = []
    for r in sorted(rows, key=lambda r: r["steps_per_year"]):
        diff = r["coupon"] - ref["coupon"]
        se = float(np.hypot(r["coupon_stderr"], ref["coupon_stderr"]))
        thr = max(min_bp, n_se * se)
        annotated.append({**r, "coupon_minus_reference": diff, "difference_stderr": se, "threshold": thr, "agrees_with_reference": bool(abs(diff) <= thr)})
    rec = None
    for i, r in enumerate(annotated):
        if all(a["agrees_with_reference"] for a in annotated[i:]):
            rec = int(r["steps_per_year"])
            break
    return rec, annotated



PRICING_CHECK_SOURCE = "results/metrics/pricing.json: timestep_check.pooled_difference_check_minus_headline_bp"
TIMESTEP_AGREEMENT_Z = 2.0  # |z| at or below which the two time-step differences agree
# Terms of the note that the pricing check and the dt fit must share.
SPEC_TERMS = ("maturity_years", "obs_per_year", "autocall_trigger", "trigger_step_down", "first_call_obs", "coupon_barrier", "memory", "protection_barrier")
# Surface fingerprint besides the date and the spot: the ATM-forward vol at 5 years.
ATM_VOL_KEY = "5y"


def _est(value: float, stderr: float) -> dict:
    return {"value": float(value), "stderr": float(stderr)}


def pricing_check_comparison(pricing: dict | None, timestep: dict, market: dict, base_spec: dict) -> dict:
    """Pooled check-minus-headline coupon difference of pricing.json's `timestep_check` against the dt fit of `timestep`.

    If the weak error is b dt, the difference is b (1/check - 1/headline); with disjoint seeds the two are independent and
    agree when |z| <= TIMESTEP_AGREEMENT_Z. Without a comparable pricing.json, `compared` is False with a reason.
    """

    def skip(reason: str) -> dict:
        return {"compared": False, "source": PRICING_CHECK_SOURCE, "reason": reason, "reading": pricing_check_reading({"compared": False, "reason": reason})}

    if pricing is None:
        return skip("results/metrics/pricing.json is absent (run scripts/run_pricing.py before scripts/run_validation.py)")
    t = pricing.get("timestep_check")
    if not isinstance(t, dict):
        return skip("pricing.json has no timestep_check (its check grid equals its headline grid, or the file predates the check)")
    pooled = t.get("pooled_difference_check_minus_headline_bp") or {}
    t_needed = ("headline_steps_per_year", "check_steps_per_year", "seed", "independent_seeds")
    if any(t.get(k) is None for k in t_needed) or any(pooled.get(k) is None for k in ("value", "stderr")):
        return skip(f"pricing.json's timestep_check is incomplete (needs {', '.join(t_needed)} and pooled_difference_check_minus_headline_bp value and stderr)")
    fit = (timestep.get("dt_extrapolation") or {}).get("coupon") or {}
    needed = ("slope_per_unit_dt", "slope_stderr", "steps_per_year", "chi2", "dof")
    if any(fit.get(k) is None for k in needed):
        return skip(f"this validation has no complete coupon fit (needs {', '.join(needed)} under timestep_convergence.dt_extrapolation.coupon)")
    vd, spot = market.get("valuation_date"), market.get("spot")
    if pricing.get("valuation_date") != vd or pricing.get("spot") != spot:
        return skip(f"pricing.json describes the market of {pricing.get('valuation_date')} (spot {pricing.get('spot')}), this validation that of {vd} (spot {spot})")
    p_vol = ((pricing.get("market_summary") or {}).get("atm_forward_vol_by_maturity") or {}).get(ATM_VOL_KEY)
    if p_vol != market.get("atm_forward_vol_5y"):
        return skip(
            f"pricing.json was computed on another surface of {vd} (market_summary.atm_forward_vol_by_maturity.{ATM_VOL_KEY} {p_vol}, "
            f"this validation {market.get('atm_forward_vol_5y')}): the market was recalibrated since"
        )
    ps = pricing.get("spec") or {}
    mismatched = [k for k in SPEC_TERMS if ps.get(k) != base_spec.get(k)] + (["target_price"] if pricing.get("target_price") != base_spec.get("target_price") else [])
    if mismatched:
        return skip(f"pricing.json prices another note: {', '.join(mismatched)} differ")
    if pricing.get("model") != "local_vol" or timestep.get("model") != "local_vol":
        return skip(f"the pricing check is on model {pricing.get('model')!r} and the time-step fit on {timestep.get('model')!r}, not both local_vol")
    head, chk = int(t["headline_steps_per_year"]), int(t["check_steps_per_year"])
    grids = [int(s) for s in fit["steps_per_year"]]
    if not (min(grids) <= min(head, chk) and max(head, chk) <= max(grids)):
        return skip(f"the {chk}- and {head}-step grids are not both inside the fitted range {min(grids)}-{max(grids)} steps per year (no extrapolation of the fit)")
    v_seeds = sorted({int(r["seed"]) for r in timestep.get("rows") or [] if r.get("seed") is not None})
    p_seeds = sorted({int(t["seed"])} | {int(r["seed"]) for r in t["independent_seeds"]})
    shared = sorted(set(v_seeds) & set(p_seeds))
    if not v_seeds or shared:
        return skip(f"independence not established: seeds of the fit {v_seeds or 'unknown'}, shared with the pricing check {shared}")
    se_of_grid = {int(r["steps_per_year"]): r.get("coupon_stderr") for r in timestep.get("rows") or [] if r.get("steps_per_year") is not None}
    no_se = [s for s in grids if not (isinstance(se_of_grid.get(s), (int, float)) and se_of_grid[s] > 0.0)]
    if no_se:
        return skip(f"timestep_convergence.rows lack a positive coupon_stderr for the {', '.join(map(str, no_se))}-step grid(s)")
    delta_dt = 1.0 / chk - 1.0 / head
    b, b_se = float(fit["slope_per_unit_dt"]), float(fit["slope_stderr"])
    implied = (1e4 * b * delta_dt, 1e4 * b_se * abs(delta_dt))
    diff = (pooled["value"] - implied[0], math.hypot(pooled["stderr"], implied[1]))
    z = diff[0] / diff[1]
    out = {
        "compared": True,
        "source": PRICING_CHECK_SOURCE,
        "pricing_valuation_date": pricing["valuation_date"],
        "headline_steps_per_year": head,
        "check_steps_per_year": chk,
        "pricing_seeds": p_seeds,
        "pricing_n_estimates": int(pooled.get("n_estimates", len(p_seeds))),
        "fit_steps_per_year": grids,
        "fit_seeds": v_seeds,
        "fit_coupon_stderr_bp_by_grid": [float(1e4 * se_of_grid[s]) for s in grids],
        "fit_chi2": float(fit["chi2"]),
        "fit_dof": int(fit["dof"]),
        "slope_coupon_per_unit_dt": _est(b, b_se),
        "dt_check_minus_dt_headline_years": float(delta_dt),
        "implied_difference_check_minus_headline_bp": _est(*implied),
        "measured_difference_check_minus_headline_bp": _est(pooled["value"], pooled["stderr"]),
        "measured_minus_implied_bp": _est(*diff),
        "z": float(z),
        "p_value_two_sided": float(math.erfc(abs(z) / math.sqrt(2.0))),
        "agreement_threshold_abs_z": TIMESTEP_AGREEMENT_Z,
        "agree": bool(abs(z) <= TIMESTEP_AGREEMENT_Z),
        "method": "implied = slope (1/check - 1/headline) from the weighted least squares fit coupon = a + b dt (linear weak error assumed between the two grids); "
        "measured = pricing.json timestep_check.pooled_difference_check_minus_headline_bp; disjoint seeds, so the standard error of measured minus implied adds the two "
        "in quadrature; p_value_two_sided = P(|N(0,1)| >= |z|), the probability of a gap at least this large from Monte Carlo noise alone",
    }
    out["reading"] = pricing_check_reading(out)
    return out


def pricing_check_reading(c: dict) -> str:
    if not c.get("compared"):
        return f"Not compared with the time-step cross-check of pricing.json: {c['reason']}."
    head, chk = int(c["headline_steps_per_year"]), int(c["check_steps_per_year"])
    i, m, d = c["implied_difference_check_minus_headline_bp"], c["measured_difference_check_minus_headline_bp"], c["measured_minus_implied_bp"]
    b = c["slope_coupon_per_unit_dt"]
    grids = c["fit_steps_per_year"]
    thr = c["agreement_threshold_abs_z"]
    se_lo, se_hi = min(c["fit_coupon_stderr_bp_by_grid"]), max(c["fit_coupon_stderr_bp_by_grid"])
    se_txt = f"{se_lo:.2f}" if f"{se_lo:.2f}" == f"{se_hi:.2f}" else f"{se_lo:.2f} to {se_hi:.2f}"
    both = f"the {min(head, chk)}- and {max(head, chk)}-step grids"
    covers = f"includes {both}" if {head, chk} <= set(grids) else f"spans {both} (they are not both among its grids)"
    verdict = (
        f"the two agree within {thr:g} standard errors."
        if c["agree"]
        else f"the two do NOT agree within {thr:g} standard errors. Either Monte Carlo noise gave such a rare gap, or the weak error is not linear in dt between {both}: "
        f"the fit's chi-square {covers}, but with a coupon standard error of {se_txt} bp per grid it has little power against a departure from a straight line "
        f"of the size of this gap ({abs(d['value']):.2f} bp)."
    )
    return (
        f"The fit of the coupon linear in dt (timestep_convergence.dt_extrapolation.coupon, {len(grids)} grids from {min(grids)} to {max(grids)} steps per year, "
        f"chi-square {c['fit_chi2']:.1f} on {c['fit_dof']} dof) has a slope of {1e4 * b['value']:.1f} +- {1e4 * b['stderr']:.1f} bp of coupon per unit of dt (years), "
        f"which implies a {chk}-step minus {head}-step coupon of {i['value']:+.2f} +- {i['stderr']:.2f} bp; pricing.json measures that difference directly "
        f"(timestep_check.pooled_difference_check_minus_headline_bp, {c['pricing_n_estimates']} estimates on seeds disjoint from those of the fit): {m['value']:+.2f} +- {m['stderr']:.2f} bp, "
        f"which differs from the implied value by {d['value']:+.2f} +- {d['stderr']:.2f} bp (z = {c['z']:+.2f}, independent estimates; Monte Carlo noise alone gives a gap at least this large "
        f"with probability {c['p_value_two_sided']:.3f}, two-sided): {verdict}"
    )


def leg_statistics(perf: np.ndarray, spec: AutocallSpec, discount_factors, target_price: float, antithetic: bool = True) -> dict:
    """Correlation of the redemption leg and the coupon annuity, and its effect on the coupon standard error."""
    cf = cashflow_components(perf, spec)
    df = np.asarray(discount_factors, dtype=float)
    red = cf.redemption @ df
    ann = (cf.coupon_units @ df) / spec.obs_per_year
    if antithetic:
        half = red.size // 2
        red, ann = 0.5 * (red[:half] + red[half:]), 0.5 * (ann[:half] + ann[half:])
    n = red.size
    A, B = red.mean(), ann.mean()
    c = (target_price - A) / B
    cov = np.cov(red, ann, ddof=1)
    var_c = (cov[0, 0] + c**2 * cov[1, 1] + 2.0 * c * cov[0, 1]) / (B**2 * n)
    var_c_nocov = (cov[0, 0] + c**2 * cov[1, 1]) / (B**2 * n)
    return {
        "redemption_leg": float(A),
        "coupon_annuity": float(B),
        "coupon": float(c),
        "correlation_redemption_annuity": float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])),
        "coupon_stderr_delta_method": float(np.sqrt(var_c)),
        "coupon_stderr_ignoring_covariance": float(np.sqrt(var_c_nocov)),
        "n_pairs" if antithetic else "n_paths": int(n),
    }
