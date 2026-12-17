"""Risk of the bank's book after selling the reference note: exposures, hedge sizes, profiles, scenarios.

- Sign: the bank is short the note and only `bank_exposure` flips the sign: bank = -notional * dV, EUR per `NOTIONAL`
  (EUR 10m). Positive delta = the bank gains when the index rises; hedge sizes are bought (> 0) or sold (< 0).
- Bumps: spot y0 = level * (1 +/- h) with the barriers at the original fixing, delta per 1% of spot; quoted vols shifted
  and the surface refitted, in parallel or per expiry bucket; rates and dividends 10 bp, continuous.
- Theta: the note revalued `dt` years later with quotes unchanged in time to maturity; the discount unwind is reported apart.
- An exposure is worded long or short only when |z| >= SIGNIFICANCE_Z.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Union

import numpy as np
import pandas as pd

from autocall.analysis.config import REFERENCE_MC
from autocall.analysis.historical_terms import VOL_TENOR_MONTHS
from autocall.analysis.pricer import discount_factors, mc_batch_kwargs, mc_steps_per_year, simulate_perf
from autocall.analysis.sensitivity import RealisedStats, cut_at, realised_stats, window_start
from autocall.backtest.history import target_closing_days
from autocall.market import MarketSnapshot
from autocall.market.implied import black76_vega
from autocall.market.snapshot import model_of
from autocall.market.ssvi import BUMP_SHAPE_ANCHOR, fit_surface
from autocall.mc import price_note, simulate_bs_basket, simulate_local_vol
from autocall.product import AutocallSpec, mc_estimate, path_values, worst_of

NOTIONAL = 10_000_000.0  # EUR of notes sold, the unit of every bank exposure
FESX_POINT_VALUE = 10.0  # EUR per index point, EURO STOXX 50 index future
OESX_POINT_VALUE = 10.0  # EUR per index point, EURO STOXX 50 index option
DIVIDEND_FUTURE_POINT_VALUE = 100.0  # EUR per index dividend point

VEGA_BUCKETS = ((0.0, 1.5), (1.5, 3.0), (3.0, 6.0), (6.0, 10.0))  # years, [lo, hi)
SPOT_LEVELS = (0.60, 0.70, 0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20, 1.30)
SCENARIO_SPOT = (-0.30, -0.20, -0.10, 0.0, 0.10, 0.20)
SCENARIO_VOL = (-0.05, 0.0, 0.05, 0.10)
CRISIS_2008 = {"spot": -0.40, "vol": 0.25, "dividend_scale": 0.70}
# Term-structured 2008 vol shock: change of each VSTOXX sub-index from its mean before Lehman (15 Sep 2008) to its
# mean over the six weeks after the October peak. Window means rather than daily maxima, since the sub-indices peak
# on different days.
CRISIS_2008_VSTOXX = {
    "pre": ("2008-09-01", "2008-09-12"),
    "stress": ("2008-10-20", "2008-11-28"),
    "columns": ("V6I1", "V6I2", "V6I3", "V6I4", "V6I5", "V6I6", "V6I7", "V6I8"),
    "min_days": 5,  # published days required in each window and sub-index
}
# 2020-like scenario: spot move, vol shift and year-1 dividend shock are measured from the processed files; the decay
# of the dividend shock after year 1 is the only assumed number.
COVID_2020 = {
    "window": ("2020-02-01", "2020-03-31"),  # peak searched in it, then the trough on or after the peak
    "dividend_base_year": 2019,
    "dividend_shock_year": 2020,
    "dividend_decay": 0.5,  # assumed: the year-1 dividend shock is multiplied by this for each further year
    "columns": CRISIS_2008_VSTOXX["columns"],
    "min_days": 20,  # SX5E closes required in the window
}
# V6I1 follows the first OESX expiry, so within a few days of it the index measures a few days of vol; the 30-day
# V2TX replaces it there.
ONE_MONTH_EXPIRY_RULE = {"sub_index": "V6I1", "replacement": "V2TX", "max_target_business_days": 5}
SIGNIFICANCE_Z = 2.0  # |value / standard error|

Market = Union[MarketSnapshot, "ForwardShiftedMarket"]


def bank_exposure(note_sensitivity, notional: float = NOTIONAL):
    return -notional * np.asarray(note_sensitivity, dtype=float)


def significance(value: float, stderr: float, threshold: float = SIGNIFICANCE_Z) -> dict:
    if not (np.isfinite(stderr) and stderr > 0.0):
        return {"z": None, "significant": None}
    z = float(value) / float(stderr)
    return {"z": z, "significant": bool(abs(z) >= threshold)}


def fesx_contracts(bank_delta_eur_per_1pct: float, spot: float, point_value: float = FESX_POINT_VALUE) -> dict:
    eur_per_point = bank_delta_eur_per_1pct / (0.01 * spot)
    return {"bank_delta_eur_per_index_point": eur_per_point, "contracts": -eur_per_point / point_value}


def straddle_vega_per_vol_point(market: Market, T: float) -> dict:
    """Black-76 vega of a T-year ATM-forward straddle on one index unit, EUR per vol point."""
    F = float(np.asarray(market.fwd(T)))
    DF = float(np.asarray(market.df(T)))
    sigma = float(np.asarray(market.surface.implied_vol(np.array([0.0]), T))[0])
    vega = 2.0 * float(black76_vega(F, F, T, sigma, DF)) / 100.0
    return {"maturity_years": T, "strike": F, "implied_vol": sigma, "discount_factor": DF, "vega_eur_per_vol_point_per_index_unit": vega}


def straddle_hedge(bank_vega_eur_per_vp: float, market: Market, T: float = 5.0) -> dict:
    s = straddle_vega_per_vol_point(market, T)
    units = -bank_vega_eur_per_vp / s["vega_eur_per_vol_point_per_index_unit"]
    return {
        **s,
        "index_units": units,
        "oesx_contracts": units / OESX_POINT_VALUE,
        "notional_eur_at_spot": units * market.spot,
        "notional_eur_at_strike": units * s["strike"],
    }


def dividend_points_per_yield_bump(spot: float, horizon_years: float, dq: float = 0.001) -> float:
    return spot * horizon_years * dq


def dividend_futures_hedge(bank_div_eur_per_10bp: float, spot: float, horizon_years: float, point_value: float = DIVIDEND_FUTURE_POINT_VALUE) -> dict:
    """Dividend futures the bank buys (> 0) or sells (< 0) against a dividend exposure per 10 bp of yield.

    A 10 bp yield shift moves the dividends of every year in the horizon by spot * dq points, so the hedge is a
    strip: `contracts_per_year` on each annual expiry, `contracts_strip_total` in all.
    """
    points = dividend_points_per_yield_bump(spot, horizon_years)
    eur_per_point = bank_div_eur_per_10bp / points
    per_year = -eur_per_point / point_value
    return {
        "dividend_points_per_10bp": points,
        "bank_eur_per_dividend_point": eur_per_point,
        "contracts_per_year": per_year,
        "contracts_strip_total": per_year * horizon_years,
    }


@dataclass(frozen=True)
class ForwardShiftedMarket:
    """`base` with ln F(T) shifted by `log_shift(T)`; discounting, surface and local vol unchanged.

    Duck-types `MarketSnapshot` for the pricer. `log_shift(0)` must be 0 so that fwd(0) = spot.
    """

    base: Market
    log_shift: Callable[[np.ndarray], np.ndarray]

    @property
    def spot(self) -> float:
        return self.base.spot

    @property
    def valuation_date(self):
        return self.base.valuation_date

    @property
    def surface(self):
        return self.base.surface

    def df(self, T) -> np.ndarray:
        return self.base.df(T)

    def fwd(self, T) -> np.ndarray:
        T = np.asarray(T, dtype=float)
        return self.base.fwd(T) * np.exp(self.log_shift(T))

    def local_vol(self, k, t: float) -> np.ndarray:
        return self.base.local_vol(k, t)


def bucket_log_shift(d: float, t0: float, t1: float) -> Callable[[np.ndarray], np.ndarray]:
    """ln F shift of a dividend yield bump d applied between t0 and t1 only: -d * clip(T - t0, 0, t1 - t0)."""
    if not 0.0 <= t0 < t1:
        raise ValueError("bucket must satisfy 0 <= t0 < t1")

    def shift(T):
        return -d * np.clip(np.asarray(T, dtype=float) - t0, 0.0, t1 - t0)

    return shift


def bucket_dividend_market(market: Market, d: float, t0: float, t1: float) -> ForwardShiftedMarket:
    return ForwardShiftedMarket(market, bucket_log_shift(d, t0, t1))


def dividend_scaled_market(market: Market, scale: float) -> ForwardShiftedMarket:
    """Implied dividend yield q(T) scaled by `scale`: ln F' = ln S + (1 - scale) r(T) T + scale ln(F / S)."""
    if scale < 0.0:
        raise ValueError("scale must be >= 0")

    def shift(T):
        T = np.asarray(T, dtype=float)
        qT = -np.log(np.asarray(market.df(T), dtype=float)) - np.log(np.asarray(market.fwd(T), dtype=float) / market.spot)
        return (1.0 - scale) * qT

    return ForwardShiftedMarket(market, shift)


def vol_change_by_bucket(T: np.ndarray, change_vol_points: np.ndarray, buckets=VEGA_BUCKETS) -> list[dict]:
    T, c = np.asarray(T, dtype=float), np.asarray(change_vol_points, dtype=float)
    out = []
    for lo, hi in buckets:
        m = (T >= lo) & (T < hi)
        out.append(
            {
                "bucket_years": [lo, hi],
                "n_quotes": int(m.sum()),
                "mean_change_vol_points": float(c[m].mean()) if m.any() else None,
                "max_abs_change_vol_points": float(np.abs(c[m]).max()) if m.any() else None,
            }
        )
    return out


def bucket_vol_market(market: MarketSnapshot, shift: float, t0: float, t1: float, buckets=VEGA_BUCKETS) -> tuple[MarketSnapshot, dict]:
    """Quoted implied vols with expiry in [t0, t1) shifted by `shift`, surface refitted, with leakage diagnostics.

    The parametric surface cannot move one bucket alone: the change of the fitted vol at the quotes outside
    the bucket measures the leakage, in vol points.
    """
    q = market.quotes
    inside = (q.T >= t0) & (q.T < t1)
    if not inside.any():
        raise ValueError(f"no quote with expiry in [{t0}, {t1})")
    quotes = q.repriced(q.K, q.k, q.iv + shift * inside, market.fwd(q.T), market.df(q.T))
    refit = fit_surface(quotes, model_of(market.surface), init=market.surface, shape_anchor=BUMP_SHAPE_ANCHOR)
    if not refit.success:
        raise RuntimeError(f"bucket refit [{t0}, {t1}) did not converge: {refit.message}")
    bumped = replace(market, surface=refit.surface, quotes=quotes, parity=[], refit=refit, _lv=None)
    change = 100.0 * (bumped.surface.implied_vol(q.k, q.T) - market.surface.implied_vol(q.k, q.T))
    diag = {
        "bucket_years": [t0, t1],
        "shift_vol_points": 100.0 * shift,
        "n_quotes_inside": int(inside.sum()),
        "n_quotes_outside": int((~inside).sum()),
        "mean_change_inside_vol_points": float(change[inside].mean()),
        "mean_change_outside_vol_points": float(change[~inside].mean()),
        "max_abs_change_outside_vol_points": float(np.abs(change[~inside]).max()),
        "change_by_bucket": vol_change_by_bucket(q.T, change, buckets),
        "refit_rmse_vol_points": 100.0 * refit.rmse_vol,
        "refit_nfev": refit.nfev,
    }
    return bumped, diag


def oesx_expiry(year: int, month: int) -> pd.Timestamp:
    """Monthly OESX expiry: third Friday, or the preceding TARGET business day when it is a closing day (Good Friday)."""
    first = pd.Timestamp(year=year, month=month, day=1)
    day = first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 14)
    closing = set(target_closing_days([year]))
    while day.weekday() >= 5 or day in closing:
        day -= pd.Timedelta(days=1)
    return day


def first_oesx_expiry(d) -> pd.Timestamp:
    """First monthly OESX expiry on or after `d` (the one V6I1 follows)."""
    d = pd.Timestamp(d).normalize()
    expiry = oesx_expiry(d.year, d.month)
    if expiry < d:
        nxt = d + pd.offsets.MonthBegin(1)
        expiry = oesx_expiry(nxt.year, nxt.month)
    return expiry


def target_business_days_until(d, expiry) -> int:
    d, expiry = pd.Timestamp(d).normalize(), pd.Timestamp(expiry).normalize()
    if expiry <= d:
        return 0
    days = pd.bdate_range(d + pd.Timedelta(days=1), expiry)
    closing = target_closing_days(sorted({d.year, expiry.year}))
    return int((~days.isin(closing)).sum())


def one_month_rule_text(rule: dict) -> str:
    return (
        f"the 1-month point is {rule['sub_index']} (it follows the first OESX expiry) except on a date within {rule['max_target_business_days']} TARGET business days "
        f"of that expiry (the third Friday of the month, or the preceding TARGET business day when that Friday is a closing day; the expiry day itself included), "
        f"where it is {rule['replacement']} (the 30-day VSTOXX, interpolated): that close to its expiry {rule['sub_index']} measures a few days of vol, not one month"
    )


def expiry_aware_one_month(vstoxx: pd.DataFrame, rule: dict) -> tuple[pd.Series, pd.Series]:
    """1-month VSTOXX level per date under `rule`, and the flag of the dates read from the replacement column."""
    for col in (rule["sub_index"], rule["replacement"]):
        if col not in vstoxx.columns:
            raise ValueError(f"VSTOXX column {col} (expiry-aware 1-month point) missing from the term-structure file")
    near = [target_business_days_until(d, first_oesx_expiry(d)) <= rule["max_target_business_days"] for d in vstoxx.index]
    flag = pd.Series(np.asarray(near, dtype=bool), index=vstoxx.index)
    values = vstoxx[rule["sub_index"]].where(~flag, vstoxx[rule["replacement"]])
    return values, flag


def vstoxx_2008_shift(vstoxx: pd.DataFrame, windows: dict = CRISIS_2008_VSTOXX, one_month_rule: dict | None = None) -> list[dict]:
    """Change of each VSTOXX sub-index (vol points) from its mean over windows["pre"] to its mean over windows["stress"].

    With `one_month_rule` the sub-index it names is read expiry-aware and its row adds the replaced dates."""
    missing = [col for col in windows["columns"] if col not in vstoxx.columns]
    if missing:
        raise ValueError(f"VSTOXX sub-index {missing[0]} missing from the term-structure file")
    rows = []
    for col in windows["columns"]:
        series, flag = vstoxx[col], None
        if one_month_rule is not None and col == one_month_rule["sub_index"]:
            series, flag = expiry_aware_one_month(vstoxx, one_month_rule)
        pre = series.loc[windows["pre"][0] : windows["pre"][1]].dropna()
        stress = series.loc[windows["stress"][0] : windows["stress"][1]].dropna()
        if min(len(pre), len(stress)) < windows["min_days"]:
            raise ValueError(f"{col}: {len(pre)} and {len(stress)} published days in the 2008 windows, fewer than {windows['min_days']}")
        row = {
            "sub_index": col,
            "tenor_years": VOL_TENOR_MONTHS[col] / 12.0,
            "n_days_pre": int(len(pre)),
            "n_days_stress": int(len(stress)),
            "pre_mean_vol_points": float(pre.mean()),
            "stress_mean_vol_points": float(stress.mean()),
            "shift_vol_points": float(stress.mean() - pre.mean()),
        }
        if flag is not None:
            used = pre.index.append(stress.index)
            row.update(
                {
                    "replacement_near_expiry": one_month_rule["replacement"],
                    "max_target_business_days_to_expiry": int(one_month_rule["max_target_business_days"]),
                    "n_days_pre_replaced": int(flag.reindex(pre.index).sum()),
                    "n_days_stress_replaced": int(flag.reindex(stress.index).sum()),
                    "dates_replaced": [d.date().isoformat() for d in used if bool(flag.loc[d])],
                }
            )
        rows.append(row)
    return rows


def tenor_shift_function(rows: list[dict]) -> Callable[[np.ndarray], np.ndarray]:
    """Vol shift (decimal) as a function of expiry T in years: linear between the sub-index tenors, flat outside."""
    t = np.array([r["tenor_years"] for r in rows], dtype=float)
    v = np.array([r["shift_vol_points"] for r in rows], dtype=float) / 100.0
    order = np.argsort(t)
    if np.any(np.diff(t[order]) <= 0.0):
        raise ValueError("sub-index tenors must be distinct")
    t, v = t[order], v[order]

    def shift(T) -> np.ndarray:
        return np.interp(np.asarray(T, dtype=float), t, v)

    return shift


def term_vol_market(market: MarketSnapshot, shift: Callable[[np.ndarray], np.ndarray], buckets=VEGA_BUCKETS) -> tuple[MarketSnapshot, dict]:
    """Every quoted implied vol shifted by shift(T) of its expiry, surface refitted, with diagnostics.

    The parametric surface cannot follow any term structure: target shift and fitted change are reported per bucket.
    """
    q = market.quotes
    dv = shift(q.T)
    quotes = q.repriced(q.K, q.k, q.iv + dv, market.fwd(q.T), market.df(q.T))
    refit = fit_surface(quotes, model_of(market.surface), init=market.surface, shape_anchor=BUMP_SHAPE_ANCHOR)
    if not refit.success:
        raise RuntimeError(f"term-structured vol refit did not converge: {refit.message}")
    bumped = replace(market, surface=refit.surface, quotes=quotes, parity=[], refit=refit, _lv=None)
    change = 100.0 * (bumped.surface.implied_vol(q.k, q.T) - market.surface.implied_vol(q.k, q.T))
    diag = {
        "target_shift_by_bucket": vol_change_by_bucket(q.T, 100.0 * dv, buckets),
        "fitted_change_by_bucket": vol_change_by_bucket(q.T, change, buckets),
        "max_abs_fitted_minus_target_vol_points": float(np.abs(change - 100.0 * dv).max()),
        "refit_rmse_vol_points": 100.0 * refit.rmse_vol,
        "refit_nfev": refit.nfev,
    }
    return bumped, diag


def note_paths(market: Market, spec: AutocallSpec, y0: float = 1.0, mc: dict = REFERENCE_MC) -> np.ndarray:
    """Local-vol performances at the observation dates, (n_paths, n_obs); depends on `spec` through its dates only."""
    return simulate_perf(market, spec, "local_vol", y0=y0, mc=mc)


def note_values(perf: np.ndarray, market: Market, spec: AutocallSpec, funding_spread: float = 0.0) -> np.ndarray:
    return path_values(perf, spec, discount_factors(market, spec, funding_spread))


THETA_DT = 5.0 / 252.0  # five trading days: 252 * (1 - dt) is an integer, so the Euler grid keeps the step 1 / 252


def rolled_values(market: Market, spec: AutocallSpec, dt: float = THETA_DT, y0: float = 1.0, mc: dict = REFERENCE_MC) -> np.ndarray:
    """Path values of the note `dt` years after inception, market quotes unchanged in time to maturity.

    Observation dates move to t_i - dt while spot, curves and local vol are read on today's market (the smile does not
    roll). Same normals as `note_paths`, so the paired difference with the inception values gives theta."""
    perf = rolled_perf(market, spec, dt, y0, mc)
    return path_values(perf, spec, np.asarray(market.df(spec.obs_times() - dt), dtype=float))


def rolled_perf(market: Market, spec: AutocallSpec, dt: float = THETA_DT, y0: float = 1.0, mc: dict = REFERENCE_MC) -> np.ndarray:
    """Local-vol performances at the observation dates moved to t_i - dt, (n_paths, n_obs).

    Discounted with DF(t_i - dt) they give `rolled_values`; with DF(t_i) the difference is the discount unwind of theta.
    """
    obs = spec.obs_times() - dt
    if obs[0] <= 0.0:
        raise ValueError("dt must be shorter than the first observation time")
    return simulate_local_vol(
        market.local_vol,
        market.fwd,
        market.spot,
        obs,
        n_paths=mc["n_paths"],
        steps_per_year=mc_steps_per_year(mc),
        seed=mc["seed"],
        antithetic=mc["antithetic"],
        y0=y0,
        **mc_batch_kwargs(mc),
    )


def estimate(values: np.ndarray, mc: dict = REFERENCE_MC) -> tuple[float, float]:
    return mc_estimate(values, mc["antithetic"])


def central_difference(v_up: np.ndarray, v_down: np.ndarray, mc: dict = REFERENCE_MC) -> tuple[float, float]:
    """Mean and standard error of (v_up - v_down) / 2 on paired paths."""
    return estimate(0.5 * (v_up - v_down), mc)


def second_difference(v_up: np.ndarray, v_base: np.ndarray, v_down: np.ndarray, mc: dict = REFERENCE_MC) -> tuple[float, float]:
    return estimate(v_up - 2.0 * v_base + v_down, mc)


def zero_crossings(x: np.ndarray, y: np.ndarray) -> list[float]:
    """Linear-interpolated x where y changes sign between consecutive points."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    out = []
    for i in range(y.size - 1):
        if y[i] == 0.0:
            out.append(float(x[i]))
        elif y[i] * y[i + 1] < 0.0:
            out.append(float(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])))
    return out


def scenario_forwards(before: Market, after: Market, spot_move: float, T: float) -> dict:
    """Spot and T-year forward before and after an instantaneous scenario.

    `after` carries the scenario's curve, dividend and vol changes on the unshocked spot; the spot move is applied
    through y0, so the shocked forward is (1 + spot_move) * after.fwd(T). Keys carry the tenor, e.g. `forward_5y_after`.
    """
    if after.spot != before.spot:
        raise ValueError(f"the scenario market must keep the inception spot ({after.spot} against {before.spot}): the spot move is applied through y0")
    spot_after = float(before.spot) * (1.0 + spot_move)
    f_before = float(np.asarray(before.fwd(T)))
    f_after = (1.0 + spot_move) * float(np.asarray(after.fwd(T)))
    tenor = f"{T:g}y"
    return {
        "spot_after": spot_after,
        f"forward_{tenor}_before": f_before,
        f"forward_{tenor}_before_over_spot_before": f_before / float(before.spot),
        f"forward_{tenor}_after": f_after,
        f"forward_{tenor}_after_over_spot_after": f_after / spot_after,
    }


def scenario_pnl(
    v_base: np.ndarray,
    v_scenario: np.ndarray,
    v_spot_up: np.ndarray,
    v_spot_down: np.ndarray,
    spot_move: float,
    mc: dict = REFERENCE_MC,
    notional: float = NOTIONAL,
) -> dict:
    """Bank P&L (EUR per `notional`) of the unhedged short note and of the position delta-hedged at inception.

    The futures hedge sized on the inception delta (v_spot_up - v_spot_down) / 2 per 1% earns delta * notional *
    spot_move / 1%; that leg has its own standard error since the delta is estimated."""
    unhedged = -(v_scenario - v_base) * notional
    hedge = 0.5 * (v_spot_up - v_spot_down) * notional * (spot_move / 0.01)
    u, u_se = estimate(unhedged, mc)
    h, h_se = estimate(unhedged + hedge, mc)
    f, f_se = estimate(hedge, mc)
    return {
        "spot_move": spot_move,
        "unhedged_eur": u,
        "unhedged_stderr": u_se,
        "delta_hedged_eur": h,
        "delta_hedged_stderr": h_se,
        "futures_pnl_eur": float(f),
        "futures_pnl_stderr": float(f_se),
    }


def pnl_attribution(
    v_base: np.ndarray,
    v_full: np.ndarray,
    v_spot: np.ndarray,
    v_vol: np.ndarray,
    v_div: np.ndarray,
    v_spot_up: np.ndarray,
    v_spot_down: np.ndarray,
    spot_move: float,
    mc: dict = REFERENCE_MC,
    notional: float = NOTIONAL,
) -> dict:
    """Bank P&L (EUR per `notional`, short the note) of a scenario split into spot, vol, dividend and a cross residual.

    Inputs are path-wise note values on the same random numbers: `v_full` under every shock, `v_spot`, `v_vol`, `v_div`
    under one each, `v_base` at inception. The futures hedge of `scenario_pnl` belongs to the spot move."""
    n = notional
    total = -(v_full - v_base) * n
    parts = {"spot": -(v_spot - v_base) * n, "vol": -(v_vol - v_base) * n, "dividend": -(v_div - v_base) * n}
    cross = total - sum(parts.values())
    futures = 0.5 * (v_spot_up - v_spot_down) * n * (spot_move / 0.01)
    out: dict = {}
    for name, vec in (*parts.items(), ("cross", cross), ("total", total), ("futures_hedge", futures), ("spot_net_of_futures", parts["spot"] + futures), ("total_delta_hedged", total + futures)):
        mean, se = estimate(vec, mc)
        out[name] = {"eur": float(mean), "stderr": float(se)}
    # the cross mean is the residual of the means: the sum is exact to rounding, whatever the estimator
    out["cross"]["eur"] = out["total"]["eur"] - sum(out[k]["eur"] for k in parts)
    s = sum(out[k]["eur"] for k in (*parts, "cross"))
    out["sum_of_components_eur"] = float(s)
    out["sum_minus_total_eur"] = float(s - out["total"]["eur"])
    return out


def peak_to_trough(close: pd.Series, start: str, end: str, min_days: int = 20) -> dict:
    """Highest close in [start, end], lowest close on or after it within the window, and the move between them (decimal).

    Raises when the window holds fewer than `min_days` closes or when there is no fall after the peak.
    """
    w = close.loc[start:end].dropna()
    if len(w) < min_days:
        raise ValueError(f"only {len(w)} index closes between {start} and {end}, fewer than {min_days}")
    peak_date = w.idxmax()
    trough_date = w.loc[peak_date:].idxmin()
    if trough_date == peak_date:
        raise ValueError(f"no fall after the peak of {peak_date.date()} within {start}..{end}")
    return {
        "window": [start, end],
        "n_closes": int(len(w)),
        "peak_date": peak_date.date().isoformat(),
        "peak": float(w[peak_date]),
        "trough_date": trough_date.date().isoformat(),
        "trough": float(w[trough_date]),
        "spot_move": float(w[trough_date] / w[peak_date] - 1.0),
    }


def realised_dividend_points(points: pd.Series, year: int) -> float:
    """Index dividend points paid in `year`: increase of the cumulative STOXX series from its last row of `year - 1` to its last row of `year`.

    Raises without a row in `year - 1` or when `year` is incomplete (no row from 20 December on).
    """
    before = points[points.index.year == year - 1]
    during = points[points.index.year == year]
    if len(before) == 0:
        raise ValueError(f"no dividend-point row in {year - 1}: the base of {year} is unknown")
    if len(during) == 0 or during.index[-1] < pd.Timestamp(year=year, month=12, day=20):
        raise ValueError(f"dividend points of {year} are incomplete (last row {during.index[-1].date() if len(during) else 'none'})")
    return float(during.iloc[-1] - before.iloc[-1])


def dividend_shock_by_year(points: pd.Series, base_year: int, shock_year: int, decay: float, n_years: int) -> dict:
    """Dividend shock of each year of the note: year 1 = realised `shock_year` points over `base_year` points minus 1, then times `decay` per further year.

    The year-1 shock is measured, the decay is assumed. `scale_by_year` = 1 + shock multiplies the implied dividend yield.
    """
    before, during = realised_dividend_points(points, base_year), realised_dividend_points(points, shock_year)
    if not before > 0.0:
        raise ValueError(f"realised dividend points of {base_year} are {before}: no relative shock")
    first = during / before - 1.0
    shock = [first * decay**k for k in range(n_years)]
    return {
        "base_year": base_year,
        "shock_year": shock_year,
        "points_base_year": before,
        "points_shock_year": during,
        "year_1_shock": first,
        "decay_per_year": decay,
        "decay_is_assumption": True,
        "shock_by_year": shock,
        "scale_by_year": [1.0 + x for x in shock],
    }


def implied_yield_time(market: Market, T) -> np.ndarray:
    """Q(T) = -ln DF(T) - ln(F(T) / S): implied continuous dividend-plus-repo yield times T."""
    T = np.asarray(T, dtype=float)
    return -np.log(np.asarray(market.df(T), dtype=float)) - np.log(np.asarray(market.fwd(T), dtype=float) / market.spot)


def dividend_scaled_by_year_market(market: Market, scales, edges) -> ForwardShiftedMarket:
    """Implied dividend yield scaled by scales[k] on year k = [edges[k], edges[k+1]): ln F' = ln F + sum_k (1 - scales[k]) (Q(clip(T, lo_k, hi_k)) - Q(lo_k)).

    Beyond the last edge the yield is unscaled. F' stays continuous and F'(0) = spot.
    """
    edges = np.asarray(edges, dtype=float)
    scales = np.asarray(scales, dtype=float)
    if edges.size != scales.size + 1 or edges[0] != 0.0 or (np.diff(edges) <= 0.0).any() or (scales < 0.0).any():
        raise ValueError("edges must be increasing from 0, one scale >= 0 per year")
    q_lo = implied_yield_time(market, edges[:-1])

    def shift(T):
        T = np.asarray(T, dtype=float)
        total = np.zeros_like(T)
        for k in range(scales.size):
            total = total + (1.0 - scales[k]) * (implied_yield_time(market, np.clip(T, edges[k], edges[k + 1])) - q_lo[k])
        return total

    return ForwardShiftedMarket(market, shift)


def dividend_points_by_year(market: Market, edges) -> np.ndarray:
    """Index dividend points per year implied by the market, first order: spot * (Q(t_k) - Q(t_{k-1}))."""
    q = implied_yield_time(market, np.asarray(edges, dtype=float))
    return float(market.spot) * np.diff(q)


def dividend_strip_pnl(contracts_per_year, points_change_by_year, from_year: int = 1, point_value: float = DIVIDEND_FUTURE_POINT_VALUE):
    """P&L (EUR) of the same number of dividend futures on every annual expiry from year `from_year` (1-based) on.

    `contracts_per_year` > 0 buys, < 0 sells. P&L = contracts * point_value * sum of the changes of the hedged years.
    """
    change = np.asarray(points_change_by_year, dtype=float)[from_year - 1 :]
    return np.asarray(contracts_per_year, dtype=float) * point_value * float(change.sum())


def realised_basket_inputs(prices: pd.DataFrame, years: int = 5, until=None) -> RealisedStats:
    """Realised vols and correlation over the last `years` calendar years.

    Closes dated after `until` are dropped first; the window rule is that of `sensitivity.realised_stats`.
    """
    cut = cut_at(prices, until)
    return realised_stats(cut, window_start(cut.index[-1], years))


def shifted_correlation(corr: np.ndarray, shift: float) -> np.ndarray:
    c = np.asarray(corr, dtype=float).copy()
    off = ~np.eye(c.shape[0], dtype=bool)
    c[off] = np.clip(c[off] + shift, -0.999, 0.999)
    return c


def worst_of_values(sigmas, corr, rate: float, div_yields, spec: AutocallSpec, mc: dict = REFERENCE_MC) -> np.ndarray:
    """Path values of the worst-of note under correlated Black-Scholes with a flat rate."""
    obs = spec.obs_times()
    perf = worst_of(simulate_bs_basket(sigmas, corr, rate, div_yields, obs, mc["n_paths"], mc["seed"], mc["antithetic"]))
    return path_values(perf, spec, np.exp(-rate * obs))


def worst_of_exposures(
    sigmas,
    corr,
    rate: float,
    div_yields,
    spec: AutocallSpec,
    target_price: float,
    corr_shift: float = 0.05,
    vol_shift: float = 0.01,
    mc: dict = REFERENCE_MC,
    notional: float = NOTIONAL,
    div_shift: float = 0.001,
) -> dict:
    """Coupon of the worst-of note at `target_price`, then central-difference correlation, single-stock vol and dividend exposures.

    Dividend yields are shifted by +/-`div_shift` for all stocks together, then each alone. Every stock carries the
    index's implied yield, so these are sensitivities to that assumption.
    """
    sigmas = np.asarray(sigmas, dtype=float)
    obs = spec.obs_times()
    perf = worst_of(simulate_bs_basket(sigmas, corr, rate, div_yields, obs, mc["n_paths"], mc["seed"], mc["antithetic"]))
    priced = price_note(perf, spec, np.exp(-rate * obs), mc["antithetic"], target_price=target_price)
    wo = spec.with_(coupon_rate=priced["coupon"])
    base = path_values(perf, wo, np.exp(-rate * obs))

    kw = {"sigmas": sigmas, "corr": corr, "rate": rate, "div_yields": div_yields, "spec": wo, "mc": mc}

    def sens(up_kw: dict, down_kw: dict) -> dict:
        v_up = worst_of_values(**{**kw, **up_kw})
        v_dn = worst_of_values(**{**kw, **down_kw})
        d, se = central_difference(v_up, v_dn, mc)
        bank = float(bank_exposure(d, notional))
        return {"note_per_unit_notional": d, "note_stderr": se, "bank_eur": bank, "bank_stderr": notional * se, **significance(bank, notional * se)}

    corr_sens = sens({"corr": shifted_correlation(corr, corr_shift)}, {"corr": shifted_correlation(corr, -corr_shift)})
    vol_sens = []
    for a in range(sigmas.size):
        up, dn = sigmas.copy(), sigmas.copy()
        up[a] += vol_shift
        dn[a] -= vol_shift
        vol_sens.append(sens({"sigmas": up}, {"sigmas": dn}))
    q = np.asarray(div_yields, dtype=float)
    div_all = sens({"div_yields": q + div_shift}, {"div_yields": q - div_shift})
    div_by_stock = []
    for a in range(q.size):
        up, dn = q.copy(), q.copy()
        up[a] += div_shift
        dn[a] -= div_shift
        div_by_stock.append(sens({"div_yields": up}, {"div_yields": dn}))
    price, price_se = estimate(base, mc)
    return {
        "coupon": priced["coupon"],
        "coupon_stderr": priced["coupon_stderr"],
        "price_at_coupon": price,
        "price_stderr": price_se,
        "expected_life_years": priced["expected_life_years"],
        "end_probability": priced["end_probability"],
        "correlation_per_plus_0_05_parallel": {**corr_sens, "shift": corr_shift},
        "vol_per_vol_point_by_stock": vol_sens,
        "vol_shift": vol_shift,
        "dividend_per_10bp_all_stocks": {**div_all, "shift": div_shift},
        "dividend_per_10bp_by_stock": div_by_stock,
        "dividend_shift": div_shift,
    }
