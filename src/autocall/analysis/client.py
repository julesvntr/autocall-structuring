"""Client view of the reference note: what the investor receives and what else the money could have earned.

Simulated IRRs are risk-neutral, so their mean is not an expected return. Historical launches overlap: the
backtest holds only a handful of independent five-year windows.

- IRR: effective annual rate, price paid 100%, no fees, tax or issuer default; proceeds of a called note are not reinvested.
- Times: `spec.obs_times()` in the model, ACT/365 from the launch in the backtest.
- ECB zero rates are continuously compounded: a zero bond earns exp(z + s) - 1 a year, s an issuer spread.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from autocall.analysis.pricing import block_quantiles
from autocall.backtest import (
    irr,
    launches_on_continuous_series,
    load_sx5e_gross_return_history,
    load_sx5e_history,
    run_backtest,
    series_gaps,
    summarize,
)
from autocall.data.store import CONTRACTS, read_series
from autocall.mc import price_note
from autocall.product import AutocallSpec, cashflow_components, mc_estimate
from autocall.results import DATA_PROCESSED

ECB_CURVE_PATH = DATA_PROCESSED / "ecb_yield_curve.csv"
CLIENT_PROCESSED_FILES = ("sx5e_history.csv", "sx5t_history.csv", "sx5e_dividend_points.csv", "ecb_yield_curve.csv", "ecb_estr.csv")


def input_files(valuation_date, processed: Path = DATA_PROCESSED) -> list[Path]:
    """Processed files read by the client run: market pointer, record of the valuation date, CLIENT_PROCESSED_FILES."""
    from autocall.market.snapshot import LATEST_POINTER_NAME, processed_path

    return [Path(processed) / LATEST_POINTER_NAME, processed_path(valuation_date, processed), *(Path(processed) / n for n in CLIENT_PROCESSED_FILES)]


def input_fingerprints(paths) -> dict[str, str]:
    """{repository-relative path: sha256} of the files of `paths` that exist."""
    from autocall.data.store import repo_relative
    from autocall.results import file_sha256

    out: dict[str, str] = {}
    for p in paths:
        sha = file_sha256(p) if Path(p).is_file() else None
        if sha is not None:
            out[repo_relative(p)] = sha
    return out

RISK_NEUTRAL_LABEL = "risk-neutral, not a forecast"
CALL_LEVEL = 1.05  # at or above the 100% trigger
COUPON_ZONE_LEVEL = 0.90  # between the 80% coupon barrier and the trigger: coupon, no call
MISSED_COUPON_LEVEL = 0.70  # between the 60% protection barrier and the 80% coupon barrier: no coupon
MATURITY_BAND_LEVELS = {"80_100": 0.90, "60_80": 0.70}
LOSS_LEVELS = (0.50, 0.40, 0.30)  # below the protection barrier
Q_QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
ISSUER_SPREADS = (0.0, 0.005, 0.01)  # continuously compounded, over the ECB AAA zero
BOND_TENOR_YEARS = 5.0
YEAR_DAYS = 365.0
# Two IRRs closer than this are a tie. The note IRR comes from a root finder and the alternatives are closed
# forms, so a note that pays exactly the index differs by noise of order 1e-16 that would split those launches at random.
IRR_TIE_TOLERANCE = 1e-10


def _est(value: float, stderr: float) -> dict:
    return {"value": float(value), "stderr": float(stderr)}


def effective_annual(z: float) -> float:
    return math.expm1(z)


def archetypal_paths(spec: AutocallSpec) -> list[dict]:
    """Named deterministic paths (one performance per observation) with the observation they must end on.

    Called at k: 90% before, 105% from k on; also 70% before, so memory pays the missed coupons at the call (k >= 2).
    At maturity: flat paths at 90%, 70% and 50 / 40 / 30%.
    """
    n = spec.n_obs
    out: list[dict] = []
    for k in range(spec.first_call_obs, n):
        perf = np.full(n, COUPON_ZONE_LEVEL)
        perf[k - 1 :] = CALL_LEVEL
        level = f"at {COUPON_ZONE_LEVEL:.0%} at the observations before {k} (coupon, no call), {CALL_LEVEL:.0%}" if k > 1 else f"at {CALL_LEVEL:.0%}"
        out.append({"name": f"called_at_{k}", "end_obs": k, "perf": perf, "description": f"index {level} at observation {k}: called"})
    for k in range(max(spec.first_call_obs, 2), n):
        perf = np.full(n, MISSED_COUPON_LEVEL)
        perf[k - 1 :] = CALL_LEVEL
        out.append(
            {
                "name": f"called_at_{k}_after_missed_coupons",
                "end_obs": k,
                "perf": perf,
                "description": f"index at {MISSED_COUPON_LEVEL:.0%} before {k} (no coupon), {CALL_LEVEL:.0%} at observation {k}: called, memory pays the missed coupons",
            }
        )
    for band, level in MATURITY_BAND_LEVELS.items():
        out.append({"name": f"maturity_band_{band}", "end_obs": n, "perf": np.full(n, level), "description": f"index at {level:.0%} at every observation: no call, ends in the {band.replace('_', '-')}% band"})
    for level in LOSS_LEVELS:
        out.append({"name": f"maturity_below_protection_at_{round(100 * level)}", "end_obs": n, "perf": np.full(n, level), "description": f"index at {level:.0%} at every observation: no coupon, capital loss at maturity"})
    return out


def scenario_row(spec: AutocallSpec, coupon_rate: float, perf: np.ndarray) -> dict:
    """Cash flows, IRR and the price index over the same period for one path."""
    perf = np.asarray(perf, dtype=float)
    comps = cashflow_components(perf[None, :], spec)
    cf = comps.cashflows(spec, coupon_rate)[0]
    times = spec.obs_times().astype(float)
    end = int(comps.end_obs[0])
    t_end = float(times[end])
    note_irr = irr(times, cf)
    index_irr = float(perf[end] ** (1.0 / t_end) - 1.0)
    redemption = float(comps.redemption[0, end])
    return {
        "path": perf.tolist(),
        "end_obs": end + 1,
        "end_time_years": t_end,
        "called": bool(end < spec.n_obs - 1),
        "cashflows": cf.tolist(),
        "times_years": times.tolist(),
        "coupons_received": float((coupon_rate / spec.obs_per_year) * comps.coupon_units[0].sum()),
        "redemption": redemption,
        "total_received": float(cf.sum()),
        "capital_loss": bool(redemption < 1.0),
        "irr": float(note_irr),
        "index_price_performance_at_end": float(perf[end]),
        "index_price_irr_same_period": index_irr,
        "note_minus_index_price_irr_bp": 1e4 * (float(note_irr) - index_irr),
    }


def scenario_table(spec: AutocallSpec, coupon_rate: float) -> list[dict]:
    """One row per archetypal path; raises when a path does not end where its name says."""
    rows = []
    for a in archetypal_paths(spec):
        row = scenario_row(spec, coupon_rate, a["perf"])
        if row["end_obs"] != a["end_obs"]:
            raise ValueError(f"archetype {a['name']} ends at observation {row['end_obs']}, not {a['end_obs']}: the levels do not fit this spec")
        rows.append({"name": a["name"], "description": a["description"], **row})
    return rows


def path_irrs(perf: np.ndarray, spec: AutocallSpec, coupon_rate: float) -> np.ndarray:
    """IRR of every path on the model times, solved once per distinct cash-flow row."""
    cf = cashflow_components(perf, spec).cashflows(spec, coupon_rate)
    uniq, inverse = np.unique(cf, axis=0, return_inverse=True)
    times = spec.obs_times().astype(float)
    values = np.array([irr(times, row) for row in uniq])
    return values[np.asarray(inverse).ravel()]


def yield_spread_to_curve(perf: np.ndarray, spec: AutocallSpec, coupon_rate: float, discount_factors: np.ndarray, antithetic: bool, price: float = 1.0) -> dict:
    """Constant continuously compounded spread s over the discount curve with E_Q[sum_k CF_k DF_k exp(-s t_k)] = price.

    s < 0 means the expected cash flows are worth less than the price paid. Standard error by the delta method:
    SE(mean V(s*)) / |dE[V]/ds|.
    """
    cf = cashflow_components(perf, spec).cashflows(spec, coupon_rate)
    t = spec.obs_times().astype(float)
    dcf = cf * np.asarray(discount_factors, dtype=float)[None, :]

    def excess(s: float) -> float:
        return float((dcf @ np.exp(-s * t)).mean() - price)

    s = brentq(excess, -1.0, 1.0, xtol=1e-14)
    v = dcf @ np.exp(-s * t)
    slope = float((dcf @ (t * np.exp(-s * t))).mean())
    return {"value_bp": 1e4 * s, "stderr_bp": 1e4 * mc_estimate(v, antithetic)[1] / slope}


def irr_distribution(
    perf: np.ndarray,
    spec: AutocallSpec,
    coupon_rate: float,
    discount_factors: np.ndarray,
    antithetic: bool,
    zero_rate_5y: float,
    quantiles: tuple[float, ...] = Q_QUANTILES,
    lowest_fitted_level: float | None = None,
) -> dict:
    """IRR statistics of the simulated paths at `coupon_rate`, with Monte Carlo standard errors (risk-neutral).

    `zero_rate_5y` is continuously compounded and compared through its effective annual rate; quantile standard errors
    come from 20 blocks of antithetic pairs. `lowest_fitted_level`: lowest fitted strike over the initial level."""
    spec_c = spec.with_(coupon_rate=coupon_rate)
    r = path_irrs(perf, spec_c, coupon_rate)
    zero_eff = effective_annual(zero_rate_5y)
    mean = mc_estimate(r, antithetic)
    q, q_se = block_quantiles(r, np.ones(r.size, dtype=bool), quantiles, antithetic)
    priced = price_note(perf, spec_c, discount_factors, antithetic=antithetic)
    return {
        "label": RISK_NEUTRAL_LABEL,
        "coupon_rate": float(coupon_rate),
        "n_paths": int(r.size),
        "mean": _est(*mean),
        "quantiles": [{"q": float(p), "value": float(v), "stderr": float(s)} for p, v, s in zip(quantiles, q, q_se)],
        "p_negative": _est(*mc_estimate((r < 0.0).astype(float), antithetic)),
        "p_zero": _est(*mc_estimate((r == 0.0).astype(float), antithetic)),
        "p_below_zero_rate_5y": _est(*mc_estimate((r < zero_eff).astype(float), antithetic)),
        "zero_rate_5y": {"continuous": float(zero_rate_5y), "effective_annual": zero_eff},
        "mean_minus_zero_5y": _est(mean[0] - zero_eff, mean[1]),
        "model_value_at_coupon": _est(priced["price"], priced["stderr"]),
        "yield_spread_to_curve": yield_spread_to_curve(perf, spec_c, coupon_rate, discount_factors, antithetic),
        "left_wing": None if lowest_fitted_level is None else left_wing(perf, spec_c, antithetic, lowest_fitted_level, quantiles),
    }


def left_wing(perf: np.ndarray, spec: AutocallSpec, antithetic: bool, lowest_fitted_level: float, quantiles: tuple[float, ...] = Q_QUANTILES) -> dict:
    """Probability of ending below the lowest fitted strike, and the IRR quantiles lying in that mass.

    Those paths have the worst IRRs, so a quantile below that probability depends on the extrapolated wing of the surface.
    """
    end = cashflow_components(perf, spec).end_obs
    below = (end == spec.n_obs - 1) & (perf[:, -1] < lowest_fitted_level)
    p = mc_estimate(below.astype(float), antithetic)
    return {
        "lowest_fitted_strike_over_initial_level": float(lowest_fitted_level),
        "p_maturity_below_lowest_fitted_strike": _est(*p),
        "quantiles_set_by_the_extrapolated_wing": [float(q) for q in quantiles if q < p[0]],
    }


def holding_period_returns(series: pd.Series, launch_dates, end_dates, years) -> np.ndarray:
    """Annualised return of `series` from each launch date to its end date: (I_end / I_launch)^(1 / years) - 1.

    `years` is the note's life in ACT/365 (backtest `life_years`). KeyError when a date is missing from `series`.
    """
    start = series.loc[pd.DatetimeIndex(launch_dates)].to_numpy(dtype=float)
    end = series.loc[pd.DatetimeIndex(end_dates)].to_numpy(dtype=float)
    y = np.asarray(years, dtype=float)
    if (y <= 0).any():
        raise ValueError("holding periods must be positive")
    return (end / start) ** (1.0 / y) - 1.0


def note_vs_index_table(price: pd.Series, total_return: pd.Series | None, spec: AutocallSpec, coupon_rate: float, launch_start, gaps: pd.DataFrame | None = None) -> pd.DataFrame:
    """Backtest of the note on `price`, with the alternatives held over each launch's own holding period.

    `total_return` (or None) must share the calendar of `price`. Launches whose window holds a gap of `gaps` are
    dropped (`n_excluded_discontinuity` in attrs). index_total_return_irr is NaN without a total-return series.
    """
    if total_return is not None and not price.index.equals(total_return.index):
        raise ValueError("price and total-return series must share one calendar")
    df = run_backtest(price, spec, coupon_rate, launch_start)
    attrs = dict(df.attrs)
    n0 = len(df)
    if gaps is not None and len(gaps):
        df = df[launches_on_continuous_series(df["launch_date"], df["maturity_date"], gaps)].reset_index(drop=True)
    df.attrs.update(attrs, n_excluded_discontinuity=n0 - len(df))
    df["holding_years"] = df["life_years"]
    df["index_price_irr"] = holding_period_returns(price, df["launch_date"], df["end_date"], df["holding_years"])
    df["index_total_return_irr"] = holding_period_returns(total_return, df["launch_date"], df["end_date"], df["holding_years"]) if total_return is not None else np.nan
    return df


def _mean_or_none(x: np.ndarray) -> float | None:
    return float(np.mean(x)) if x.size else None


def outcome_labels(table: pd.DataFrame, spec: AutocallSpec) -> np.ndarray:
    """called_at_<k>, matured_full_redemption or matured_capital_loss, per launch."""
    end_obs = table["end_obs"].to_numpy()
    loss = table["capital_loss"].to_numpy()
    return np.where(end_obs < spec.n_obs, np.char.add("called_at_", end_obs.astype(str)), np.where(loss, "matured_capital_loss", "matured_full_redemption"))


def note_beats(note_irr, alt_irr) -> tuple[np.ndarray, np.ndarray]:
    """(note better, alternative better) per launch; IRRs within IRR_TIE_TOLERANCE are a tie."""
    diff = np.asarray(note_irr, dtype=float) - np.asarray(alt_irr, dtype=float)
    return diff > IRR_TIE_TOLERANCE, diff < -IRR_TIE_TOLERANCE


def compare_irrs(note_irr: np.ndarray, alt_irr: np.ndarray, table: pd.DataFrame, spec: AutocallSpec) -> dict:
    """Shares, conditional means and the capital-loss launches of the note against one alternative, launch by launch."""
    note, alt = np.asarray(note_irr, dtype=float), np.asarray(alt_irr, dtype=float)
    if note.shape != alt.shape or note.size != len(table):
        raise ValueError("one note IRR and one alternative IRR per launch")
    diff = note - alt
    better, worse = note_beats(note, alt)
    equal = ~better & ~worse
    labels = outcome_labels(table, spec)
    order = [f"called_at_{k}" for k in range(spec.first_call_obs, spec.n_obs)] + ["matured_full_redemption", "matured_capital_loss"]
    by_outcome = {}
    for name in order:
        m = labels == name
        by_outcome[name] = {
            "n_launches": int(m.sum()),
            "share_of_launches": float(m.mean()),
            "share_note_better": _mean_or_none(better[m]),
            "mean_note_irr": _mean_or_none(note[m]),
            "mean_alternative_irr": _mean_or_none(alt[m]),
            "mean_difference": _mean_or_none(diff[m]),
        }
    loss = table["capital_loss"].to_numpy()
    worst = int(np.argmin(note)) if note.size else None
    return {
        "n_launches": int(note.size),
        "irr_tie_tolerance": IRR_TIE_TOLERANCE,
        "share_note_better": float(better.mean()),
        "share_alternative_better": float(worse.mean()),
        "share_equal": float(equal.mean()),
        "mean_note_irr": float(note.mean()),
        "mean_alternative_irr": float(alt.mean()),
        "median_note_irr": float(np.median(note)),
        "median_alternative_irr": float(np.median(alt)),
        "mean_difference": float(diff.mean()),
        "median_difference": float(np.median(diff)),
        "mean_difference_when_note_better": _mean_or_none(diff[better]),
        "mean_difference_when_alternative_better": _mean_or_none(diff[worse]),
        "by_outcome": by_outcome,
        "capital_loss_launches": {
            "n_launches": int(loss.sum()),
            "share_alternative_better": _mean_or_none(worse[loss]),
            "share_note_better": _mean_or_none(better[loss]),
            "share_equal": _mean_or_none(equal[loss]),
            "mean_note_irr": _mean_or_none(note[loss]),
            "mean_alternative_irr": _mean_or_none(alt[loss]),
            "mean_difference": _mean_or_none(diff[loss]),
            "share_alternative_irr_negative": _mean_or_none((alt[loss] < 0.0).astype(float)),
        },
        "worst_note_launch": None
        if worst is None
        else {
            "launch_date": pd.Timestamp(table["launch_date"].iloc[worst]).date().isoformat(),
            "note_irr": float(note[worst]),
            "alternative_irr": float(alt[worst]),
        },
    }


def curve_on_launch_dates(curve: pd.DataFrame, launch_dates) -> pd.DataFrame:
    """Zero curve (date, tenor_years, zero_rate) pivoted to one row per launch date that has a curve row on that exact date."""
    wide = curve.pivot_table(index="date", columns="tenor_years", values="zero_rate", aggfunc="first").sort_index(axis=1)
    return wide.reindex(pd.DatetimeIndex(launch_dates)).dropna(how="all")


def interpolated_zero(wide: pd.DataFrame, tenors) -> np.ndarray:
    """Zero rate of each row of a pivoted curve at its own tenor, linear, no extrapolation."""
    cols = wide.columns.to_numpy(dtype=float)
    vals = wide.to_numpy(dtype=float)
    t = np.asarray(tenors, dtype=float)
    if (t < cols[0]).any() or (t > cols[-1]).any():
        raise ValueError("tenor outside the published curve: no extrapolation")
    return np.array([np.interp(ti, cols[np.isfinite(v)], v[np.isfinite(v)]) for ti, v in zip(t, vals)])


def bond_comparison(table: pd.DataFrame, curve: pd.DataFrame, spec: AutocallSpec, spreads: tuple[float, ...] = ISSUER_SPREADS, tenor: float = BOND_TENOR_YEARS) -> dict:
    """Note against a zero-coupon bond bought at launch, for each issuer spread, on launches with a curve row that day.

    `five_year_zero`: bond of the scheduled maturity, yield exp(z_5y + s) - 1. `holding_period_zero`: zero maturing
    on the note's own end date, exp(z_T + s) - 1 with T its ACT/365 life (known only ex post).
    """
    wide = curve_on_launch_dates(curve, table["launch_date"])
    first = curve["date"].min() if len(curve) else None
    in_span = table[table["launch_date"] >= first] if first is not None else table.iloc[0:0]
    sub = table[table["launch_date"].isin(wide.index)].reset_index(drop=True)
    wide = wide.loc[pd.DatetimeIndex(sub["launch_date"])]
    out = {
        "n_launches": int(len(sub)),
        "n_launches_in_curve_span_without_a_curve_row": int(len(in_span) - len(sub)),
        "first_launch": None if sub.empty else pd.Timestamp(sub["launch_date"].iloc[0]).date().isoformat(),
        "last_launch": None if sub.empty else pd.Timestamp(sub["launch_date"].iloc[-1]).date().isoformat(),
        "by_spread": [],
    }
    if sub.empty:
        return out
    z5 = interpolated_zero(wide, np.full(len(sub), tenor))
    zh = interpolated_zero(wide, sub["holding_years"].to_numpy())
    note = sub["irr"].to_numpy()
    out["zero_rate_5y_at_launch"] = {"mean": float(z5.mean()), "min": float(z5.min()), "max": float(z5.max())}
    for s in spreads:
        b5, bh = np.expm1(z5 + s), np.expm1(zh + s)
        out["by_spread"].append(
            {
                "issuer_spread": float(s),
                "five_year_zero": {**compare_irrs(note, b5, sub, spec), "mean_bond_yield": float(b5.mean())},
                "holding_period_zero": {**compare_irrs(note, bh, sub, spec), "mean_bond_yield": float(bh.mean())},
            }
        )
    return out


def window_basis(table: pd.DataFrame, last_net, first_gross) -> np.ndarray:
    """Basis of each launch's scheduled window on the chained series: net_only, crossing_the_switch or gross_only."""
    net_only = (table["maturity_date"] <= pd.Timestamp(last_net)).to_numpy()
    gross_only = (table["launch_date"] >= pd.Timestamp(first_gross)).to_numpy()
    return np.where(net_only, "net_only", np.where(gross_only, "gross_only", "crossing_the_switch"))


def continuous_calendar(price: pd.Series, total_return: pd.Series) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Both series on their common dates, and the gaps of that calendar that launches must not straddle."""
    common = price.index.intersection(total_return.index)
    return price.reindex(common), total_return.reindex(common), series_gaps(common)


def breakeven(spec: AutocallSpec, coupon_rate: float, spot: float | None = None) -> dict:
    """Index levels and annual index returns at which the note and the index are equal.

    At maturity above the coupon barrier the note pays a fixed amount, matched by the price index at P* = (1 + IRR)^T.
    Called at k, the matching price-index level is (1 + IRR)^k, dividends excluded."""
    n = spec.n_obs
    times = spec.obs_times().astype(float)
    T = float(times[-1])
    above = max(CALL_LEVEL, 1.0) + 0.15  # above the trigger, the maturity payment no longer depends on the level
    maturity = []
    for history, level in (("coupon_every_year", COUPON_ZONE_LEVEL), ("no_coupon_before_maturity", MISSED_COUPON_LEVEL)):
        perf = np.full(n, level)
        perf[-1] = above
        row = scenario_row(spec, coupon_rate, perf)
        p_star = (1.0 + row["irr"]) ** T
        coupons_before = float(sum(row["cashflows"][:-1]))
        maturity.append(
            {
                "history": history,
                "level_before_maturity": level,
                "note_irr_if_final_level_at_or_above_coupon_barrier": row["irr"],
                "total_received": row["total_received"],
                "coupons_received_before_maturity": coupons_before,
                "breakeven_index_performance": p_star,
                "breakeven_index_level_points": None if spot is None else p_star * spot,
                # below the protection barrier the note pays the index performance plus the coupons already received
                "note_beats_price_index_for_final_performance_in": [0.0 if coupons_before > 0.0 else spec.protection_barrier, p_star],
                "note_equals_price_index_below": None if coupons_before > 0.0 else spec.protection_barrier,
            }
        )
    calls = []
    for k in range(spec.first_call_obs, n):
        for history, level in (("coupon_every_year", COUPON_ZONE_LEVEL), ("missed_coupons_before_call", MISSED_COUPON_LEVEL)):
            if history == "missed_coupons_before_call" and k < 2:
                continue
            perf = np.full(n, level)
            perf[k - 1 :] = CALL_LEVEL
            row = scenario_row(spec, coupon_rate, perf)
            tk = float(times[k - 1])
            calls.append(
                {
                    "call_obs": k,
                    "history": history,
                    "note_irr": row["irr"],
                    "breakeven_index_total_return_per_year": row["irr"],
                    "breakeven_price_index_performance_at_call": (1.0 + row["irr"]) ** tk,
                    "breakeven_price_index_level_points": None if spot is None else (1.0 + row["irr"]) ** tk * spot,
                }
            )
    return {
        "maturity": maturity,
        "below_protection_barrier": f"below {spec.protection_barrier:.0%} at maturity the note pays the index performance: with no coupon received before, equal to the price index and below the total-return index by the dividends; with coupons received before, above the price index by those coupons",
        "at_call": calls,
        "spot": spot,
    }


def history_inputs(valuation_date, sx5e: pd.Series | None = None, sx5t: pd.Series | None = None, dividend_points: pd.Series | None = None) -> dict:
    """Price index and chained total-return series on their common calendar, nothing dated after `valuation_date`.

    If the total-return chain cannot be built, `total_return` is None with the reason and the price index keeps
    its own calendar.
    """
    vd = pd.Timestamp(valuation_date)
    sx5e = load_sx5e_history() if sx5e is None else sx5e
    n_after = int((sx5e.index > vd).sum())
    sx5e = sx5e[sx5e.index <= vd]
    out = {
        "valuation_date": vd.date().isoformat(),
        "price": sx5e,
        "total_return": None,
        "gaps": series_gaps(sx5e.index),
        "total_return_reason": None,
        "net_gross_switch": None,
        "n_price_rows_after_valuation_date_ignored": n_after,
        "n_price_dates_not_in_chain": None,
    }
    try:
        chain = load_sx5e_gross_return_history(sx5e=sx5e, sx5t=sx5t, dividend_points=dividend_points, last_date=vd)
    except (FileNotFoundError, ValueError) as exc:
        out["total_return_reason"] = f"{type(exc).__name__}: {exc}"
        return out
    chain = chain[chain.index <= vd]
    price, tr, gaps = continuous_calendar(sx5e, chain)
    span = sx5e.index[(sx5e.index >= price.index[0]) & (sx5e.index <= price.index[-1])]
    out.update(
        price=price,
        total_return=tr,
        gaps=gaps,
        net_gross_switch=chain.attrs.get("net_gross_switch"),
        chain_end=chain.attrs.get("chain_end"),
        n_price_dates_not_in_chain=int(len(span.difference(price.index))),
    )
    return out


def read_aaa_curve(valuation_date, path: Path = ECB_CURVE_PATH) -> tuple[pd.DataFrame | None, dict]:
    """ECB AAA zero curve rows (date, tenor_years, zero_rate) on or before `valuation_date`, and a description of what was read."""
    path = Path(path)
    vd = pd.Timestamp(valuation_date)
    if not path.exists():
        return None, {"available": False, "reason": f"{path.name} not found"}
    frame = read_series(path, CONTRACTS["ecb_yield_curve"], key=("date", "curve", "tenor_years"))
    aaa = frame[frame["curve"] == "aaa"]
    n_after = int((aaa["date"] > vd).sum())
    aaa = aaa[aaa["date"] <= vd][["date", "tenor_years", "zero_rate"]].reset_index(drop=True)
    if aaa.empty:
        return None, {"available": False, "reason": f"{path.name} has no AAA row on or before {vd.date()}"}
    return aaa, {
        "available": True,
        "file": f"data/processed/{path.name}",
        "curve": "ECB euro-area government zero curve, AAA-rated issuers (sovereign proxy, continuously compounded as published)",
        "first_date": aaa["date"].min().date().isoformat(),
        "last_date": aaa["date"].max().date().isoformat(),
        "n_rows_after_valuation_date_ignored": n_after,
    }


def index_comparison(inputs: dict, spec: AutocallSpec, coupon_rate: float) -> tuple[dict, pd.DataFrame]:
    """vs_index block and the launch table: every launch on the continuous calendar, note against price and total return."""
    price, tr, gaps = inputs["price"], inputs["total_return"], inputs["gaps"]
    table = note_vs_index_table(price, tr, spec, coupon_rate, price.index[0], gaps)
    s = summarize(table, spec)
    ln = s["launches"]
    out = {
        "launches": {
            "n_launches": ln["n_launches"],
            "first_launch": ln["first_launch"],
            "last_launch": ln["last_launch"],
            "last_maturity_date_used": ln["last_maturity_date_used"],
            "n_excluded_in_flight": ln["n_excluded_in_flight"],
            "n_excluded_discontinuity": int(table.attrs.get("n_excluded_discontinuity", 0)),
            "data_span_years": ln["data_span_years"],
            "effective_independent_windows": ln["effective_independent_windows"],
            "mean_holding_years": float(table["holding_years"].mean()),
        },
        "calendar": {
            "first_date": price.index[0].date().isoformat(),
            "last_date": price.index[-1].date().isoformat(),
            "n_dates": int(len(price)),
            "n_gaps": int(len(gaps)),
            "n_price_dates_not_in_chain": inputs.get("n_price_dates_not_in_chain"),
            "n_price_rows_after_valuation_date_ignored": inputs.get("n_price_rows_after_valuation_date_ignored"),
        },
        "note": {
            "p_called": s["coupon_independent"]["p_called"],
            "p_matured_capital_loss": s["coupon_independent"]["p_matured_capital_loss"],
            "irr_mean": s["coupon_dependent"]["irr_mean"],
            "irr_median": s["coupon_dependent"]["irr_median"],
        },
        "price_index": compare_irrs(table["irr"].to_numpy(), table["index_price_irr"].to_numpy(), table, spec),
        "total_return": None,
        "total_return_unavailable_reason": inputs.get("total_return_reason"),
        "by_window_basis": None,
    }
    if tr is not None:
        out["total_return"] = compare_irrs(table["irr"].to_numpy(), table["index_total_return_irr"].to_numpy(), table, spec)
        sw = inputs["net_gross_switch"]
        basis = window_basis(table, sw["last_net_date"], sw["first_gross_date"])
        out["by_window_basis"] = {}
        beats_tr = note_beats(table["irr"], table["index_total_return_irr"])[0]
        beats_price = note_beats(table["irr"], table["index_price_irr"])[0]
        for label in ("net_only", "crossing_the_switch", "gross_only"):
            m = basis == label
            out["by_window_basis"][label] = {
                "n_launches": int(m.sum()),
                "share_note_better_than_total_return": _mean_or_none(beats_tr[m].astype(float)),
                "share_note_better_than_price_index": _mean_or_none(beats_price[m].astype(float)),
            }
        out["net_gross_switch"] = {"last_net_date": sw["last_net_date"], "first_gross_date": sw["first_gross_date"]}
    return out, table
