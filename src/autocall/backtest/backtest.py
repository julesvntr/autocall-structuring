"""Backtest of the autocallable launched on every trading date.

- A launch is struck at its launch-date close. Observation i is the first trading date on or after the i-th
  anniversary (a 29 Feb anniversary falls on 28 Feb in common years).
- A launch whose last observation is after the last data date is excluded and counted: keeping the recent launches
  already called would overstate the call rate.
- Consecutive launches share most of their path: the effective sample is the number of non-overlapping windows.
- IRR in ACT/365 years, no issuer default, fees or tax.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from autocall.product import AutocallSpec, cashflow_components, worst_of


def observation_positions(
    trading_dates: pd.DatetimeIndex, launch_dates: pd.DatetimeIndex, spec: AutocallSpec
) -> np.ndarray:
    """Position in `trading_dates` of every observation date, shape (n_launch, n_obs).

    A position equal to `len(trading_dates)` means the date falls after the last data date.
    """
    if 12 % spec.obs_per_year:
        raise ValueError("obs_per_year must divide 12 for calendar-month observation dates")
    months_per_obs = 12 // spec.obs_per_year
    pos = np.empty((len(launch_dates), spec.n_obs), dtype=np.int64)
    for i in range(spec.n_obs):
        anniversary = launch_dates + pd.DateOffset(months=months_per_obs * (i + 1))
        pos[:, i] = trading_dates.searchsorted(anniversary, side="left")
    return pos


def calendar_gap_impact(
    trading_dates: pd.DatetimeIndex,
    missing_dates: pd.DatetimeIndex,
    launch_dates: pd.DatetimeIndex,
    spec: AutocallSpec,
) -> dict:
    """Delay of the observation dates caused by trading dates missing from the price calendar.

    Compares with the calendar `trading_dates | missing_dates`; the delay is in trading days of
    that reference calendar.
    """
    used = pd.DatetimeIndex(trading_dates)
    ref = used.union(pd.DatetimeIndex(missing_dates))
    launches = pd.DatetimeIndex(launch_dates)
    pos_used = observation_positions(used, launches, spec)
    pos_ref = observation_positions(ref, launches, spec)
    if (pos_used >= len(used)).any():
        raise ValueError("every launch must have its last observation inside the data")
    used_dates = used.to_numpy()[pos_used]
    delay = ref.get_indexer(used_dates.ravel()).reshape(pos_used.shape) - pos_ref
    window = (ref >= launches[0]) & (ref <= launches[-1])
    return {
        "n_observations": int(delay.size),
        "n_observations_moved": int((delay > 0).sum()),
        "n_launches_with_a_moved_observation": int((delay > 0).any(axis=1).sum()),
        "max_delay_reference_trading_days": int(delay.max()),
        "n_launch_dates_missing": int(ref[window].difference(used).size),
    }


def irr(times: np.ndarray, cashflows: np.ndarray, price: float = 1.0) -> float:
    """Effective annual rate r with sum_k cashflows_k * (1 + r)^(-times_k) = price.

    The root is unique since cashflows >= 0. Returns 0.0 when they sum to the price (to 1e-12),
    so a bare 100% redemption is not a negative IRR from root-finder noise, and -1.0 if all are zero.
    """
    t = np.asarray(times, dtype=float)
    cf = np.asarray(cashflows, dtype=float)
    if (cf < 0).any():
        raise ValueError("irr expects non-negative cash flows after the initial price")
    keep = cf != 0.0
    t, cf = t[keep], cf[keep]
    if cf.size == 0:
        return -1.0
    if (t <= 0).any():
        raise ValueError("cash-flow times must be strictly positive")
    if abs(cf.sum() - price) <= 1e-12 * abs(price):
        return 0.0

    def excess(r: float) -> float:
        return float(np.sum(cf * (1.0 + r) ** (-t)) - price)

    lo, hi = -0.999999, 1.0
    while excess(hi) > 0.0:
        hi *= 2.0
        if hi > 1e6:
            raise ValueError("IRR not bracketed: cash flows far exceed the price")
    return float(brentq(excess, lo, hi, xtol=1e-14, rtol=1e-13))


def _clean_prices(prices: pd.Series | pd.DataFrame) -> pd.DataFrame:
    df = prices.to_frame() if isinstance(prices, pd.Series) else prices.copy()
    df = df.sort_index().dropna(how="any")
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.has_duplicates:
        raise ValueError("prices need a unique DatetimeIndex")
    if (df.to_numpy() <= 0).any():
        raise ValueError("prices must be strictly positive")
    return df


def run_backtest(
    prices: pd.Series | pd.DataFrame,
    spec: AutocallSpec,
    coupon_rate: float,
    launch_start,
    launch_end=None,
) -> pd.DataFrame:
    """Launch `spec` on every trading date in [launch_start, launch_end] and measure the outcome.

    `prices`: Series, or DataFrame with one column per asset (worst-of on S_i(t) / S_i(t0)). end_obs is 1-based,
    life_years ACT/365; loss_amount and coupons_paid are fractions of notional, coupons undiscounted. Excluded in-flight
    launches are counted in `df.attrs["n_excluded_in_flight"]`.
    """
    px = _clean_prices(prices)
    dates = px.index
    start = pd.Timestamp(launch_start)
    end = dates[-1] if launch_end is None else pd.Timestamp(launch_end)
    launches = dates[(dates >= start) & (dates <= end)]
    if len(launches) == 0:
        raise ValueError("no trading date in the launch window")

    pos = observation_positions(dates, launches, spec)
    complete = pos[:, -1] < len(dates)  # anniversaries increase with i: the last one decides
    n_excluded = int((~complete).sum())
    first_excluded = launches[~complete][0].date().isoformat() if n_excluded else None
    launches, pos = launches[complete], pos[complete]
    if len(launches) == 0:
        raise ValueError("every launch is still in flight: history shorter than one maturity")

    launch_pos = dates.get_indexer(launches)
    levels = px.to_numpy().T  # (n_assets, n_dates)
    perf_assets = levels[:, pos] / levels[:, launch_pos][:, :, None]  # (n_assets, n_launch, n_obs)
    perf = worst_of(perf_assets)

    comps = cashflow_components(perf, spec)
    rows = np.arange(len(launches))
    end_obs = comps.end_obs
    redemption_end = comps.redemption[rows, end_obs]
    cashflows = comps.cashflows(spec, coupon_rate)

    obs_dates = dates.to_numpy()[pos]  # (n_launch, n_obs) datetime64
    end_dates = obs_dates[rows, end_obs]
    maturity_dates = obs_dates[:, -1]
    years = ((obs_dates - launches.to_numpy()[:, None]) / np.timedelta64(1, "D")) / 365.0  # ACT/365

    irrs = np.array([irr(years[k], cashflows[k]) for k in range(len(launches))])
    loss_amount = 1.0 - redemption_end
    capital_loss = redemption_end < 1.0

    out = pd.DataFrame(
        {
            "launch_date": launches,
            "end_obs": end_obs + 1,
            "end_date": end_dates,
            "maturity_date": maturity_dates,
            "life_years": years[rows, end_obs],
            "called": end_obs < spec.n_obs - 1,
            "final_perf": perf[rows, end_obs],
            "capital_loss": capital_loss,
            "loss_amount": np.where(capital_loss, loss_amount, 0.0),
            "coupons_paid": (coupon_rate / spec.obs_per_year) * comps.coupon_units.sum(axis=1),
            "irr": irrs,
        }
    )
    out.attrs.update(
        {
            "coupon_rate": float(coupon_rate),
            "n_excluded_in_flight": n_excluded,
            "n_candidate_launches": int(n_excluded + len(launches)),
            "last_data_date": dates[-1].date().isoformat(),
            "first_excluded_launch": first_excluded,
        }
    )
    return out


def _runs(flags: np.ndarray, dates: pd.DatetimeIndex, losses: np.ndarray) -> list[dict]:
    runs: list[dict] = []
    n = len(flags)
    k = 0
    while k < n:
        if not flags[k]:
            k += 1
            continue
        j = k
        while j + 1 < n and flags[j + 1]:
            j += 1
        runs.append(
            {
                "start": dates[k].date().isoformat(),
                "end": dates[j].date().isoformat(),
                "count": int(j - k + 1),
                "worst_loss": float(losses[k : j + 1].max()),
            }
        )
        k = j + 1
    return runs


def _merge_runs(runs: list[dict], max_gap_days: int) -> list[dict]:
    merged: list[dict] = []
    for run in runs:
        if merged:
            gap = (pd.Timestamp(run["start"]) - pd.Timestamp(merged[-1]["end"])).days
            if gap <= max_gap_days:
                prev = merged[-1]
                prev["end"] = run["end"]
                prev["count"] += run["count"]
                prev["worst_loss"] = max(prev["worst_loss"], run["worst_loss"])
                prev["n_runs"] += 1
                continue
        merged.append({**run, "n_runs": 1})
    return merged


def _none_if_nan(x: float) -> float | None:
    return None if not np.isfinite(x) else float(x)


def summarize(df: pd.DataFrame, spec: AutocallSpec, cluster_gap_days: int = 30) -> dict:
    """Statistics of a backtest table, split into what depends on the coupon and what does not.

    `loss_launch_periods` are contiguous runs of loss-making launches; the final performance
    hovers around the barrier, so they flicker. `loss_launch_clusters` merges runs at most
    `cluster_gap_days` apart for display only.
    """
    n = len(df)
    if n == 0:
        raise ValueError("empty backtest table")
    first, last = df["launch_date"].iloc[0], df["launch_date"].iloc[-1]
    last_maturity = df["maturity_date"].max()
    span_years = (last_maturity - first).days / 365.0
    maturity_years = float(spec.maturity_years)

    end_probability = (np.bincount(df["end_obs"].to_numpy() - 1, minlength=spec.n_obs) / n).tolist()
    first_call = spec.first_call_obs - 1
    loss = df["capital_loss"].to_numpy()
    called = df["called"].to_numpy()
    loss_amount = df["loss_amount"].to_numpy()
    loss_values = loss_amount[loss]

    irr_v = df["irr"].to_numpy()
    runs = _runs(loss, pd.DatetimeIndex(df["launch_date"]), loss_amount)
    return {
        "launches": {
            "n_launches": int(n),
            "first_launch": first.date().isoformat(),
            "last_launch": last.date().isoformat(),
            "last_maturity_date_used": last_maturity.date().isoformat(),
            "n_excluded_in_flight": df.attrs.get("n_excluded_in_flight"),
            "first_excluded_launch": df.attrs.get("first_excluded_launch"),
            "last_data_date": df.attrs.get("last_data_date"),
            "data_span_years": span_years,
            "maturity_years": maturity_years,
            "effective_independent_windows": span_years / maturity_years,
        },
        "coupon_independent": {
            "end_probability": end_probability,
            "called_at_first_callable_date": end_probability[first_call],
            "p_called": float(called.mean()),
            "p_matured_full_redemption": float((~called & ~loss).mean()),
            "p_matured_capital_loss": float(loss.mean()),
            "loss_given_loss_mean": _none_if_nan(loss_values.mean()) if loss_values.size else None,
            "loss_given_loss_worst": _none_if_nan(loss_values.max()) if loss_values.size else None,
            "n_capital_loss_launches": int(loss.sum()),
            "loss_launch_periods": runs,
            "loss_launch_clusters": _merge_runs(runs, cluster_gap_days),
            "cluster_gap_days": cluster_gap_days,
            "expected_life_years": float(spec.obs_times()[df["end_obs"].to_numpy() - 1].mean()),
            "expected_life_years_act365": float(df["life_years"].mean()),
        },
        "coupon_dependent": {
            "coupon_rate": df.attrs.get("coupon_rate"),
            "irr_mean": float(irr_v.mean()),
            "irr_median": float(np.median(irr_v)),
            "irr_p5": float(np.percentile(irr_v, 5)),
            "irr_p95": float(np.percentile(irr_v, 95)),
            "irr_share_negative": float((irr_v < 0.0).mean()),
            "irr_min": float(irr_v.min()),
            "mean_coupons_paid": float(df["coupons_paid"].mean()),
        },
    }
