"""Historical-terms backtest: the note re-struck on every launch date with that date's market proxy.

On each launch date d the coupon is solved for config.TARGET_PRICE under flat Black-Scholes on a proxy of the
market of d; the realised SX5E path is then run through the payoff with that coupon.

- Vol: VSTOXX sub-index of the longest tenor published on d (V6I8, V6I6, V6I4, V2TX), in vol points in the file.
- Rate: ECB AAA zero curve (continuously compounded), linear in tenor, flat beyond; last curve on or before d.
- Dividend yield: trailing 12 months from SX5T (net return) against SX5E, else dividend points, else a flagged constant.
- F(T) = S exp((r(T) - q) T), DF(T) = exp(-r(T) T), no funding spread; the seed of a launch is int(YYYYMMDD).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from autocall.analysis.config import TARGET_PRICE
from autocall.backtest.backtest import irr, observation_positions
from autocall.backtest.history import load_sx5e_history, load_sx5t_history
from autocall.data.store import read_series
from autocall.mc import black_call, black_put, price_note, simulate_black_scholes
from autocall.product import AutocallSpec, cashflow_components, mc_estimate
from autocall.results import DATA_PROCESSED

VOL_FALLBACK = ("V6I8", "V6I6", "V6I4", "V2TX")
VOL_TENOR_MONTHS = {"V2TX": 1, "V6I1": 1, "V6I2": 2, "V6I3": 3, "V6I4": 6, "V6I5": 9, "V6I6": 12, "V6I7": 18, "V6I8": 24}
VOL_SPIKE_REFERENCE = {"V6I8": "V6I4", "V6I7": "V6I4", "V6I6": "V6I4", "V6I5": "V6I4", "V6I4": "V2TX"}  # V2TX is not screened
# A value is a spike when it moves more than this from both neighbours in the same direction while the reference
# sub-index moves less than the second figure on both sides.
MAX_ONE_DAY_SPIKE_VOL_POINTS = 2.5
MAX_REFERENCE_MOVE_VOL_POINTS = 1.5
TENOR_INCONSISTENCY_VOL_POINTS = 5.0  # |V6I8 - V6I7| beyond which a date is listed (not rejected)
TENOR_INCONSISTENCY_EPISODE_GAP_DAYS = 5
ECB_CURVE = "aaa"
MAX_CURVE_STALENESS_DAYS = 7  # calendar days between a launch date and the ECB curve used for it
MAX_ANNIVERSARY_GAP_DAYS = 10  # calendar days between d - 1 year and the data date used for it
DEFAULT_N_PATHS = 200_000
LOSS_EPISODE_GAP_DAYS = 365  # loss-making launches further apart than this belong to different episodes

Forward = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class ProxyInputs:
    """Processed series the proxy is built from."""

    sx5e: pd.Series  # daily closes, price index
    vstoxx: pd.DataFrame  # columns V2TX, V6I1..V6I8 in vol points; NaN where not published
    zero_curve: pd.DataFrame  # columns tenor_years ascending; continuously compounded decimals
    sx5t: pd.Series | None = None  # net-return index (gaps allowed)
    dividend_points: pd.Series | None = None  # cumulative index points

    def ranges(self) -> dict:
        def rng(s: pd.Series | pd.DataFrame | None) -> dict | None:
            if s is None or len(s) == 0:
                return None
            return {"first_date": s.index[0].date().isoformat(), "last_date": s.index[-1].date().isoformat(), "n_rows": int(len(s))}

        return {
            "sx5e": rng(self.sx5e),
            "sx5t": rng(self.sx5t),
            "vstoxx": {**rng(self.vstoxx), "columns": list(self.vstoxx.columns)},
            "zero_curve": {**rng(self.zero_curve), "tenors_years": [float(t) for t in self.zero_curve.columns]},
            "dividend_points": rng(self.dividend_points),
        }


def _indexed(frame: pd.DataFrame, value: str | None = None) -> pd.Series | pd.DataFrame:
    out = frame.set_index(pd.DatetimeIndex(frame["date"], name="date")).drop(columns="date").sort_index()
    return out[value] if value is not None else out


def _until(series: pd.Series | pd.DataFrame | None, until) -> pd.Series | pd.DataFrame | None:
    return series if series is None or until is None else series[series.index <= pd.Timestamp(until)]


def load_proxy_inputs(processed_dir: Path = DATA_PROCESSED, curve: str = ECB_CURVE, until=None) -> ProxyInputs:
    """Read the processed CSVs. SX5T and the dividend points are None when their file is absent.

    `until` (the valuation date; None reads every row) cuts every series, so a replay sees only what was known that day.
    """
    processed_dir = Path(processed_dir)
    sx5e = load_sx5e_history(processed_dir / "sx5e_history.csv")
    try:
        sx5t = load_sx5t_history(processed_dir / "sx5t_history.csv")
    except FileNotFoundError:
        sx5t = None
    vstoxx = _indexed(read_series(processed_dir / "vstoxx_term_structure.csv"))
    ecb = read_series(processed_dir / "ecb_yield_curve.csv")
    ecb = ecb[ecb["curve"] == curve]
    if len(ecb) == 0:
        raise ValueError(f"ecb_yield_curve.csv holds no rows for curve {curve!r}")
    zero_curve = ecb.pivot(index="date", columns="tenor_years", values="zero_rate").sort_index()
    zero_curve = zero_curve[sorted(zero_curve.columns)]
    zero_curve.index = pd.DatetimeIndex(zero_curve.index, name="date")
    dp_path = processed_dir / "sx5e_dividend_points.csv"
    dividend_points = _indexed(read_series(dp_path), "dividend_points") if dp_path.exists() else None
    return ProxyInputs(
        sx5e=_until(sx5e, until),
        vstoxx=_until(vstoxx, until),
        zero_curve=_until(zero_curve, until),
        sx5t=_until(sx5t, until),
        dividend_points=_until(dividend_points, until),
    )


# Proxy construction
def flag_vol_spikes(
    vstoxx: pd.DataFrame,
    columns: tuple[str, ...] = VOL_FALLBACK,
    tol: float = MAX_ONE_DAY_SPIKE_VOL_POINTS,
    ref_tol: float = MAX_REFERENCE_MOVE_VOL_POINTS,
) -> pd.DataFrame:
    """True where a value of a screened column of `vstoxx` is a one-day spike.

    Spike: |x_d - x_prev| > tol and |x_d - x_next| > tol in the same direction over published values, while the reference
    column moves less than `ref_tol` on both sides. It looks one day ahead, so it cannot screen the last date."""
    frame = vstoxx.sort_index()
    out = pd.DataFrame(False, index=frame.index, columns=list(columns))
    for col in columns:
        ref = VOL_SPIKE_REFERENCE.get(col)
        if ref is None or ref not in frame.columns or col not in frame.columns:
            continue
        x = frame[col].astype(float).where(lambda s: s > 0.0)
        r = frame[ref].astype(float).where(lambda s: s > 0.0)
        a, b = x - x.ffill().shift(1), x - x.bfill().shift(-1)
        ra, rb = r - r.ffill().shift(1), r - r.bfill().shift(-1)
        spike = (a.abs() > tol) & (b.abs() > tol) & (np.sign(a) == np.sign(b)) & (ra.abs() < ref_tol) & (rb.abs() < ref_tol)
        out[col] = spike.fillna(False).to_numpy(dtype=bool)
    return out


def vol_proxy(vstoxx: pd.DataFrame, dates, order: tuple[str, ...] = VOL_FALLBACK, screen: bool = True) -> pd.DataFrame:
    """Flat vol per date (decimal) from the first column of `order` published on that date.

    Columns: `sigma` (NaN when no column of `order` has a value), `vol_source` (column name), `vol_rejected` (values
    skipped by the spike screen, as "V6I8=40.76"). `screen=False` uses every published value.
    """
    dates = pd.DatetimeIndex(dates)
    missing = [c for c in order if c not in vstoxx.columns]
    if missing:
        raise ValueError(f"vstoxx frame lacks column(s) {missing}")
    sub = vstoxx.reindex(dates)
    flags = flag_vol_spikes(vstoxx, order).reindex(dates).fillna(False) if screen else None
    sigma = np.full(len(dates), np.nan)
    source = np.full(len(dates), None, dtype=object)
    rejected: list[list[str]] = [[] for _ in range(len(dates))]
    for col in order:
        v = sub[col].to_numpy(dtype=float)
        published = np.isfinite(v) & (v > 0.0)
        if flags is not None:
            bad = published & flags[col].to_numpy(dtype=bool)
            for i in np.flatnonzero(bad & np.isnan(sigma)):
                rejected[i].append(f"{col}={v[i]:.2f}")
            published &= ~bad
        take = np.isnan(sigma) & published
        sigma[take] = v[take] / 100.0
        source[take] = col
    return pd.DataFrame({"sigma": sigma, "vol_source": source, "vol_rejected": [", ".join(r) if r else None for r in rejected]}, index=dates)


def vol_tenor_inconsistencies(
    frame: pd.DataFrame,
    vstoxx: pd.DataFrame,
    tol: float = TENOR_INCONSISTENCY_VOL_POINTS,
    column: str = "V6I8",
    neighbour: str = "V6I7",
    gap_days: int = TENOR_INCONSISTENCY_EPISODE_GAP_DAYS,
) -> dict:
    """Launch dates whose vol comes from `column` while it differs from `neighbour` by more than `tol` vol points.

    Listed only, the proxy keeps the published value: episodes of dates less than `gap_days` apart, with the mean and
    extreme gap (column minus neighbour).
    """
    used = frame.index[frame["vol_source"].to_numpy() == column]
    if neighbour not in vstoxx.columns or len(used) == 0:
        return {"column": column, "neighbour": neighbour, "tolerance_vol_points": tol, "n_dates": 0, "share_of_launches": 0.0, "episodes": []}
    gap = (vstoxx[column] - vstoxx[neighbour]).reindex(used)
    flagged = gap[gap.abs() > tol]
    episodes = []
    if len(flagged):
        start = prev = flagged.index[0]
        for d in list(flagged.index[1:]) + [None]:
            if d is None or (d - prev).days > gap_days:
                seg = flagged[start:prev]
                episodes.append({"start": start.date().isoformat(), "end": prev.date().isoformat(), "n_dates": int(len(seg)), "mean_gap_vol_points": float(seg.mean()), "extreme_gap_vol_points": float(seg.iloc[np.argmax(np.abs(seg.to_numpy()))])})
                if d is not None:
                    start = d
            if d is not None:
                prev = d
    return {"column": column, "neighbour": neighbour, "tolerance_vol_points": tol, "n_dates": int(len(flagged)), "share_of_launches": float(len(flagged) / len(frame)), "episodes": episodes}


def _asof_positions(index: pd.DatetimeIndex, targets: pd.DatetimeIndex) -> np.ndarray:
    """Position in `index` of the last date <= each target; -1 when none."""
    return index.searchsorted(targets, side="right") - 1


def dividend_yield_proxy(
    dates,
    sx5e: pd.Series,
    sx5t: pd.Series | None = None,
    dividend_points: pd.Series | None = None,
    fallback_q: float | None = None,
    max_gap_days: int = MAX_ANNIVERSARY_GAP_DAYS,
) -> pd.DataFrame:
    """Trailing 12-month dividend yield per date: SX5T vs SX5E, else dividend points, else `fallback_q`.

    Columns: `q` (decimal, continuously compounded; NaN when no source applies) and `q_source` in
    {sx5t_vs_sx5e, dividend_points, constant}. The SX5T yield is net of withholding tax.
    """
    dates = pd.DatetimeIndex(dates)
    n = len(dates)
    q = np.full(n, np.nan)
    source = np.full(n, None, dtype=object)
    anniversary = dates - pd.DateOffset(years=1)
    sx5e = sx5e.sort_index()

    if sx5t is not None and len(sx5t):
        # d0 and d1: last common SX5E / SX5T dates on or before d and d - 1 year (SX5T misses a few sessions).
        common = sx5e.index.intersection(sx5t.sort_index().index)
        if len(common):
            pos0 = _asof_positions(common, dates)
            pos1 = _asof_positions(common, anniversary)
            d0 = common[np.clip(pos0, 0, len(common) - 1)]
            d1 = common[np.clip(pos1, 0, len(common) - 1)]
            gap0 = (dates - d0).days.to_numpy()
            gap1 = (anniversary - d1).days.to_numpy()
            valid = (pos0 >= 0) & (pos1 >= 0) & (gap0 <= max_gap_days) & (gap1 >= 0) & (gap1 <= max_gap_days) & (d0 > d1)
            if valid.any():
                e, e1 = sx5e.reindex(d0).to_numpy(), sx5e.reindex(d1).to_numpy()
                t, t1 = sx5t.reindex(d0).to_numpy(), sx5t.reindex(d1).to_numpy()
                tau = (d0 - d1).days.to_numpy() / 365.0
                with np.errstate(invalid="ignore", divide="ignore"):
                    val = (np.log(t / t1) - np.log(e / e1)) / tau
                valid &= np.isfinite(val)
                q[valid] = val[valid]
                source[valid] = "sx5t_vs_sx5e"

    if dividend_points is not None and len(dividend_points):
        dp = dividend_points.sort_index()
        need = np.isnan(q)
        pos_d = _asof_positions(dp.index, dates)
        pos_1 = _asof_positions(dp.index, anniversary)
        dd = dp.index[np.clip(pos_d, 0, len(dp) - 1)]
        d1 = dp.index[np.clip(pos_1, 0, len(dp) - 1)]
        valid = need & (pos_d >= 0) & (pos_1 >= 0)
        valid &= ((dates - dd).days.to_numpy() <= max_gap_days) & ((anniversary - d1).days.to_numpy() <= max_gap_days)
        if valid.any():
            e = sx5e.reindex(dates).to_numpy()
            tau = (dd - d1).days.to_numpy() / 365.0
            with np.errstate(invalid="ignore", divide="ignore"):
                val = (dp.to_numpy()[np.clip(pos_d, 0, None)] - dp.to_numpy()[np.clip(pos_1, 0, None)]) / e / tau
            valid &= np.isfinite(val)
            q[valid] = val[valid]
            source[valid] = "dividend_points"

    if fallback_q is not None:
        need = np.isnan(q)
        q[need] = float(fallback_q)
        source[need] = "constant"
    return pd.DataFrame({"q": q, "q_source": source}, index=dates)


def zero_rates_at(
    zero_curve: pd.DataFrame, dates, times, max_staleness_days: int = MAX_CURVE_STALENESS_DAYS
) -> tuple[np.ndarray, pd.DatetimeIndex, np.ndarray]:
    """Zero rates at `times` (years) for each date, from the last curve on or before it.

    Linear in tenor, flat beyond the published tenors. Returns (rates (n_dates, n_times), curve dates used (NaT when
    none within the staleness bound), staleness in calendar days (-1 when none)). Rows with a non-finite rate are NaN.
    """
    dates = pd.DatetimeIndex(dates)
    times = np.asarray(times, dtype=float)
    zc = zero_curve.sort_index()
    tenors = zc.columns.to_numpy(dtype=float)
    if tenors.size < 2 or np.any(np.diff(tenors) <= 0):
        raise ValueError("zero_curve columns must be at least two ascending tenors")
    pos = _asof_positions(zc.index, dates)
    found = pos >= 0
    used = zc.index[np.clip(pos, 0, len(zc) - 1)]
    staleness = np.where(found, (dates - used).days.to_numpy(), -1)
    valid = found & (staleness <= max_staleness_days)
    values = zc.to_numpy(dtype=float)[np.clip(pos, 0, None)]

    t = np.clip(times, tenors[0], tenors[-1])
    hi = np.clip(np.searchsorted(tenors, t, side="right"), 1, tenors.size - 1)
    lo = hi - 1
    w = (t - tenors[lo]) / (tenors[hi] - tenors[lo])
    rates = values[:, lo] * (1.0 - w) + values[:, hi] * w
    valid &= np.isfinite(rates).all(axis=1)
    rates[~valid] = np.nan
    curve_dates = pd.DatetimeIndex(np.where(valid, used.to_numpy(), np.datetime64("NaT", "ns")))
    staleness = np.where(valid, staleness, -1)
    return rates, curve_dates, staleness


def rate_columns(spec: AutocallSpec) -> list[str]:
    """Zero-rate column names of the proxy frame, one per observation time (`r_1y`, `r_2y`, ...)."""
    return [f"r_{t:g}y" for t in spec.obs_times()]


def build_proxy_market(inputs: ProxyInputs, dates, spec: AutocallSpec, fallback_q: float | None = None, screen_vol: bool = True) -> pd.DataFrame:
    """Proxy market per launch date; `complete` when the vol, the curve and the dividend yield are all available."""
    dates = pd.DatetimeIndex(dates)
    vol = vol_proxy(inputs.vstoxx, dates, screen=screen_vol)
    div = dividend_yield_proxy(dates, inputs.sx5e, inputs.sx5t, inputs.dividend_points, fallback_q)
    rates, curve_dates, staleness = zero_rates_at(inputs.zero_curve, dates, spec.obs_times())
    out = pd.concat([vol, div], axis=1)
    out["curve_date"] = curve_dates
    out["curve_staleness_days"] = staleness
    for j, col in enumerate(rate_columns(spec)):
        out[col] = rates[:, j]
    out["complete"] = np.isfinite(out["sigma"].to_numpy()) & np.isfinite(out["q"].to_numpy()) & np.isfinite(rates).all(axis=1)
    out.index.name = "launch_date"
    return out


# Coupon solve
def seed_for_date(d) -> int:
    """Seed of a launch date: its YYYYMMDD integer (20040906 for 2004-09-06)."""
    return int(pd.Timestamp(d).strftime("%Y%m%d"))


def flat_forward(rates: np.ndarray, times: np.ndarray, q: float, spot: float = 1.0) -> Forward:
    """F(T) = spot exp((r(T) - q) T) with r linearly interpolated between (times, rates), flat outside."""
    r = np.asarray(rates, dtype=float)
    t = np.asarray(times, dtype=float)

    def fwd(T) -> np.ndarray:
        T = np.asarray(T, dtype=float)
        return spot * np.exp((np.interp(T, t, r) - q) * T)

    return fwd


def solve_coupon_flat_bs(
    sigma: float,
    fwd: Forward,
    spot: float,
    discount_factors: np.ndarray,
    spec: AutocallSpec,
    n_paths: int = DEFAULT_N_PATHS,
    seed: int = 0,
    target_price: float = TARGET_PRICE,
    with_influence: bool = False,
) -> dict:
    """Coupon of `spec` worth `target_price` under flat Black-Scholes on the given curves.

    Two solves with the same `seed` and `n_paths` share their normals whatever sigma and the curves: the standard error
    of their difference comes from the difference of their `coupon_influence` (per path, `with_influence=True`)."""
    obs = spec.obs_times()
    perf = simulate_black_scholes(sigma, fwd, spot, obs, n_paths, seed=seed, antithetic=True)
    out = price_note(perf, spec, np.asarray(discount_factors, dtype=float), antithetic=True, target_price=target_price, return_influence=with_influence)
    res = {
        "coupon": out["coupon"],
        "coupon_stderr": out["coupon_stderr"],
        "expected_life_years": out["expected_life_years"],
        "p_alive_at_maturity": out["end_probability"][-1],
        "end_probability": out["end_probability"],
        "n_paths": int(n_paths),
        "seed": int(seed),
        "sigma": float(sigma),
    }
    if with_influence:
        res["coupon_influence"] = out["coupon_influence"]
    return res


def solve_coupon_on_proxy(
    sigma: float,
    rates: np.ndarray,
    q: float,
    spec: AutocallSpec,
    n_paths: int = DEFAULT_N_PATHS,
    seed: int = 0,
    target_price: float = TARGET_PRICE,
    with_influence: bool = False,
) -> dict:
    """`solve_coupon_flat_bs` on the proxy curves F(T) = exp((r(T) - q) T), DF(T) = exp(-r(T) T), spot 1."""
    obs = spec.obs_times()
    r = np.asarray(rates, dtype=float)
    if r.shape != obs.shape:
        raise ValueError(f"rates must have one value per observation time, got {r.shape} for {obs.shape}")
    return solve_coupon_flat_bs(sigma, flat_forward(r, obs, q), 1.0, np.exp(-r * obs), spec, n_paths, seed, target_price, with_influence)


def solve_historical_coupons(
    proxy: pd.DataFrame,
    spec: AutocallSpec,
    n_paths: int = DEFAULT_N_PATHS,
    target_price: float = TARGET_PRICE,
    log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """One coupon solve per row of a complete proxy frame, seed `seed_for_date(row date)`; `_rn` columns are risk-neutral."""
    if not proxy["complete"].all():
        raise ValueError("solve_historical_coupons expects complete proxy rows only")
    cols = rate_columns(spec)
    rates = proxy[cols].to_numpy(dtype=float)
    sig = proxy["sigma"].to_numpy(dtype=float)
    qs = proxy["q"].to_numpy(dtype=float)
    first = spec.first_call_obs - 1
    n = len(proxy)
    rows = np.empty((n, 5))
    t0 = time.perf_counter()
    for k, d in enumerate(proxy.index):
        seed = seed_for_date(d)
        out = solve_coupon_on_proxy(sig[k], rates[k], qs[k], spec, n_paths, seed, target_price)
        rows[k] = (out["coupon"], out["coupon_stderr"], out["expected_life_years"], out["p_alive_at_maturity"], out["end_probability"][first])
        if log is not None and (k + 1) % 500 == 0:
            log(f"  solved {k + 1}/{n} launch dates ({time.perf_counter() - t0:.0f} s)")
    out = pd.DataFrame(rows, index=proxy.index, columns=["coupon", "coupon_stderr", "expected_life_rn", "p_alive_at_maturity_rn", "p_called_first_obs_rn"])
    out["seed"] = [seed_for_date(d) for d in proxy.index]
    out.attrs["wall_time_s"] = time.perf_counter() - t0
    return out


# Realised outcomes with one coupon per launch
@dataclass(frozen=True)
class LaunchSelection:
    launches: pd.DatetimeIndex  # complete launches (last observation inside the data)
    n_candidates: int
    n_excluded_in_flight: int
    first_excluded_launch: str | None
    last_data_date: str


def select_launches(prices: pd.Series, spec: AutocallSpec, launch_start, launch_end=None) -> LaunchSelection:
    """Trading dates in [launch_start, launch_end] whose last observation is inside the data."""
    px = prices.sort_index().dropna()
    dates = px.index
    start = pd.Timestamp(launch_start)
    end = dates[-1] if launch_end is None else pd.Timestamp(launch_end)
    launches = dates[(dates >= start) & (dates <= end)]
    if len(launches) == 0:
        raise ValueError("no trading date in the launch window")
    pos = observation_positions(dates, launches, spec)
    complete = pos[:, -1] < len(dates)
    n_excluded = int((~complete).sum())
    return LaunchSelection(
        launches=launches[complete],
        n_candidates=int(len(launches)),
        n_excluded_in_flight=n_excluded,
        first_excluded_launch=launches[~complete][0].date().isoformat() if n_excluded else None,
        last_data_date=dates[-1].date().isoformat(),
    )


def per_launch_outcomes(prices: pd.Series, spec: AutocallSpec, launches, coupons, fixed_coupon: float) -> pd.DataFrame:
    """Realised outcome of `spec` launched on each of `launches` with its own coupon, and with `fixed_coupon`.

    Columns as in `autocall.backtest.run_backtest`, plus `coupon` and `coupons_paid_fixed`, `irr_fixed` for `fixed_coupon`.
    """
    px = prices.sort_index().dropna()
    if not isinstance(px.index, pd.DatetimeIndex) or px.index.has_duplicates:
        raise ValueError("prices need a unique DatetimeIndex")
    if (px.to_numpy() <= 0).any():
        raise ValueError("prices must be strictly positive")
    dates = px.index
    launches = pd.DatetimeIndex(launches)
    c = np.asarray(coupons, dtype=float)
    if c.shape != (len(launches),):
        raise ValueError(f"coupons must have one value per launch, got {c.shape} for {len(launches)} launches")
    if not launches.isin(dates).all():
        raise ValueError("every launch must be a trading date of the price series")
    pos = observation_positions(dates, launches, spec)
    if (pos[:, -1] >= len(dates)).any():
        raise ValueError("every launch must have its last observation inside the data (right-censor first)")

    launch_pos = dates.get_indexer(launches)
    levels = px.to_numpy()[None, :]  # (1, n_dates)
    perf = (levels[:, pos] / levels[:, launch_pos][:, :, None])[0]
    comps = cashflow_components(perf, spec)
    rows = np.arange(len(launches))
    end_obs = comps.end_obs
    redemption_end = comps.redemption[rows, end_obs]
    cf_hist = comps.redemption + (c[:, None] / spec.obs_per_year) * comps.coupon_units
    cf_fixed = comps.cashflows(spec, fixed_coupon)

    obs_dates = dates.to_numpy()[pos]
    years = ((obs_dates - launches.to_numpy()[:, None]) / np.timedelta64(1, "D")) / 365.0
    irr_hist = np.array([irr(years[k], cf_hist[k]) for k in rows])
    irr_fixed = np.array([irr(years[k], cf_fixed[k]) for k in rows])
    loss = redemption_end < 1.0
    units = comps.coupon_units.sum(axis=1)
    out = pd.DataFrame(
        {
            "launch_date": launches,
            "end_obs": end_obs + 1,
            "end_date": obs_dates[rows, end_obs],
            "maturity_date": obs_dates[:, -1],
            "life_years": years[rows, end_obs],
            "called": end_obs < spec.n_obs - 1,
            "final_perf": perf[rows, end_obs],
            "capital_loss": loss,
            "loss_amount": np.where(loss, 1.0 - redemption_end, 0.0),
            "coupon": c,
            "coupons_paid": (c / spec.obs_per_year) * units,
            "irr": irr_hist,
            "coupons_paid_fixed": (fixed_coupon / spec.obs_per_year) * units,
            "irr_fixed": irr_fixed,
        }
    )
    out.attrs.update({"fixed_coupon": float(fixed_coupon), "last_data_date": dates[-1].date().isoformat()})
    return out


def run_historical_terms(
    inputs: ProxyInputs,
    spec: AutocallSpec,
    today_coupon: float,
    fallback_q: float | None = None,
    launch_start=None,
    launch_end=None,
    n_paths: int = DEFAULT_N_PATHS,
    target_price: float = TARGET_PRICE,
    log: Callable[[str], None] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Proxy market, per-date coupon solve and realised outcomes for every usable launch date.

    The window starts where both the VSTOXX and the ECB curve exist and ends with the last right-censored launch;
    launches without a complete proxy are excluded and counted."""
    first_proxy = max(inputs.vstoxx.index[0], inputs.zero_curve.index[0])
    start = first_proxy if launch_start is None else max(pd.Timestamp(launch_start), first_proxy)
    sel = select_launches(inputs.sx5e, spec, start, launch_end)
    proxy = build_proxy_market(inputs, sel.launches, spec, fallback_q)
    ok = proxy["complete"].to_numpy()
    if not ok.any():
        raise ValueError("no launch date has a complete proxy market")
    excluded = proxy[~ok]
    if log is not None:
        log(f"{int(ok.sum())} launches with a complete proxy ({sel.launches[0].date()} to {sel.launches[-1].date()}), {int((~ok).sum())} excluded, {sel.n_excluded_in_flight} in flight")
    solved = solve_historical_coupons(proxy[ok], spec, n_paths, target_price, log)
    outcomes = per_launch_outcomes(inputs.sx5e, spec, proxy.index[ok], solved["coupon"].to_numpy(), today_coupon).set_index("launch_date")
    frame = pd.concat([proxy[ok], solved, outcomes.drop(columns="coupon")], axis=1)
    frame.index.name = "launch_date"
    info = {
        "launch_window_requested_start": None if launch_start is None else pd.Timestamp(launch_start).date().isoformat(),
        "first_date_with_vol_and_curve": first_proxy.date().isoformat(),
        "first_launch": frame.index[0].date().isoformat(),
        "last_launch": frame.index[-1].date().isoformat(),
        "n_launches": int(len(frame)),
        "n_candidate_launches": sel.n_candidates,
        "n_excluded_in_flight": sel.n_excluded_in_flight,
        "first_excluded_launch": sel.first_excluded_launch,
        "last_data_date": sel.last_data_date,
        "n_excluded_incomplete_proxy": int((~ok).sum()),
        "excluded_no_vol": int(excluded["sigma"].isna().sum()),
        "excluded_no_curve": int(excluded[rate_columns(spec)[0]].isna().sum()),
        "excluded_no_dividend": int(excluded["q"].isna().sum()),
        "excluded_dates": [d.date().isoformat() for d in excluded.index[:60]],
        "vol_source_counts": {k: int(v) for k, v in frame["vol_source"].value_counts().sort_index().items()},
        "vol_spikes_rejected": [
            {"launch_date": d.date().isoformat(), "rejected": r, "used": f"{s}={100 * sig:.2f}"}
            for d, r, s, sig in zip(frame.index, frame["vol_rejected"], frame["vol_source"], frame["sigma"])
            if isinstance(r, str)  # missing entries are None or NaN
        ],
        "vol_spike_rule": {
            "max_one_day_spike_vol_points": MAX_ONE_DAY_SPIKE_VOL_POINTS,
            "max_reference_move_vol_points": MAX_REFERENCE_MOVE_VOL_POINTS,
            "reference": {k: VOL_SPIKE_REFERENCE.get(k) for k in VOL_FALLBACK},
        },
        "vol_tenor_inconsistencies": vol_tenor_inconsistencies(frame, inputs.vstoxx),
        "dividend_source_counts": {k: int(v) for k, v in frame["q_source"].value_counts().sort_index().items()},
        "dividend_source_ranges": _source_ranges(frame, "q_source"),
        "curve_staleness_counts": {str(int(k)): int(v) for k, v in frame["curve_staleness_days"].value_counts().sort_index().items()},
        "fallback_q": None if fallback_q is None else float(fallback_q),
        "wall_time_solve_s": float(solved.attrs.get("wall_time_s", float("nan"))),
    }
    return frame, info


def _source_ranges(frame: pd.DataFrame, column: str) -> dict:
    out = {}
    for name, g in frame.groupby(column, sort=True):
        out[str(name)] = {"first_launch": g.index[0].date().isoformat(), "last_launch": g.index[-1].date().isoformat(), "n": int(len(g))}
    return out


# Summary
def _dist(v: np.ndarray) -> dict:
    v = np.asarray(v, dtype=float)
    return {
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if v.size > 1 else None,
        "median": float(np.median(v)),
        "p5": float(np.percentile(v, 5)),
        "p95": float(np.percentile(v, 95)),
        "min": float(v.min()),
        "max": float(v.max()),
        "n": int(v.size),
    }


def _irr_dist(v: np.ndarray) -> dict:
    return {**_dist(v), "share_negative": float((np.asarray(v) < 0.0).mean())}


def _none_if_nan(x: float) -> float | None:
    return None if not np.isfinite(x) else float(x)


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 3 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 3 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    return _none_if_nan(float(spearmanr(a, b).statistic))


def drivers_regression(frame: pd.DataFrame, spec: AutocallSpec) -> dict:
    """OLS of the historical coupon on the proxy drivers (descriptive only).

    coupon = a + b_vol * sigma + b_rate * r_maturity + b_div * q; coefficients per vol point and per 100 bp.
    """
    rate_col = rate_columns(spec)[-1]
    c = frame["coupon"].to_numpy(dtype=float)
    sig, r, q = (frame[k].to_numpy(dtype=float) for k in ("sigma", rate_col, "q"))
    X = np.column_stack([np.ones_like(c), sig, r, q])
    beta, *_ = np.linalg.lstsq(X, c, rcond=None)
    resid = c - X @ beta
    ss_tot = float(((c - c.mean()) ** 2).sum())
    r2 = 1.0 - float((resid**2).sum()) / ss_tot if ss_tot > 0 else None
    return {
        "model": f"coupon = a + b_vol * sigma + b_rate * {rate_col} + b_div * q (OLS over launch dates, overlapping windows: descriptive only)",
        "intercept": float(beta[0]),
        "coupon_bp_per_vol_point": float(beta[1] * 1e4 / 100.0),
        "coupon_bp_per_100bp_rate": float(beta[2] * 1e4 / 100.0),
        "coupon_bp_per_100bp_dividend_yield": float(beta[3] * 1e4 / 100.0),
        "r_squared": r2,
        "rate_tenor_used": rate_col,
        "correlation_coupon_vol": _pearson(c, sig),
        "correlation_coupon_rate": _pearson(c, r),
        "correlation_coupon_dividend_yield": _pearson(c, q),
        "drivers": {"sigma": _dist(sig), rate_col: _dist(r), "q": _dist(q)},
    }


def coupon_vs_irr(frame: pd.DataFrame, today_coupon: float, independent_windows: float | None = None) -> dict:
    """Does a high historical coupon go with a bad realised outcome?

    The coupon-IRR correlation is largely mechanical (a note called with every coupon paid returns its coupon), so the
    path effect is measured on `irr_fixed`, the IRR with `today_coupon` replayed on every date."""
    c = frame["coupon"].to_numpy(dtype=float)
    irr_h = frame["irr"].to_numpy(dtype=float)
    irr_f = frame["irr_fixed"].to_numpy(dtype=float)
    loss = frame["capital_loss"].to_numpy(dtype=bool)
    called = frame["called"].to_numpy(dtype=bool)
    sig = frame["sigma"].to_numpy(dtype=float)
    quartile_edges = np.percentile(c, [25, 50, 75])
    quartile = np.searchsorted(quartile_edges, c, side="right")
    by_quartile = []
    for k in range(4):
        m = quartile == k
        if not m.any():
            continue
        by_quartile.append(
            {
                "quartile": k + 1,
                "coupon_min": float(c[m].min()),
                "coupon_max": float(c[m].max()),
                "n": int(m.sum()),
                "share_capital_loss": float(loss[m].mean()),
                "irr_mean_historical_coupon": float(irr_h[m].mean()),
                "irr_mean_fixed_coupon": float(irr_f[m].mean()),
                "share_irr_negative_historical_coupon": float((irr_h[m] < 0).mean()),
            }
        )
    out = {
        "pearson_coupon_vs_irr_historical": _pearson(c, irr_h),
        "spearman_coupon_vs_irr_historical": _spearman(c, irr_h),
        "pearson_coupon_vs_irr_historical_called_launches": _pearson(c[called], irr_h[called]),
        "pearson_coupon_vs_irr_fixed": _pearson(c, irr_f),
        "spearman_coupon_vs_irr_fixed": _spearman(c, irr_f),
        "pearson_coupon_vs_capital_loss": _pearson(c, loss.astype(float)),
        "pearson_vol_vs_capital_loss": _pearson(sig, loss.astype(float)),
        "mean_coupon_loss_launches": _none_if_nan(float(c[loss].mean())) if loss.any() else None,
        "mean_coupon_other_launches": _none_if_nan(float(c[~loss].mean())) if (~loss).any() else None,
        "mean_vol_loss_launches": _none_if_nan(float(sig[loss].mean())) if loss.any() else None,
        "mean_vol_other_launches": _none_if_nan(float(sig[~loss].mean())) if (~loss).any() else None,
        "n_loss_launches": int(loss.sum()),
        "share_loss_launches_with_coupon_above_today": float((c[loss] > today_coupon).mean()) if loss.any() else None,
        "by_coupon_quartile": by_quartile,
    }
    years = frame.index.year
    yearly_mean = pd.Series(c, index=years).groupby(level=0).mean()
    yearly_losses = pd.Series(loss.astype(int), index=years).groupby(level=0).sum()
    high_bar = float(c.mean() + (c.std(ddof=1) if c.size > 1 else 0.0))
    context = {
        "share_called": float(called.mean()),
        "coupon_mean": float(c.mean()),
        "coupon_median": float(np.median(c)),
        "irr_fixed_mean": float(irr_f.mean()),
        "loss_episodes": loss_episodes(frame.index[loss]),
        "high_coupon_years": {int(y): int(yearly_losses[y]) for y, m in yearly_mean.items() if m > high_bar},
        "independent_windows": independent_windows,
    }
    out["reading"] = _reading(out, today_coupon, context)
    return out


def loss_episodes(loss_dates, max_gap_days: int = LOSS_EPISODE_GAP_DAYS) -> list[dict]:
    """Loss-making launch dates grouped into episodes; a new one starts after a gap of more than `max_gap_days`.

    Calendar years would split an episode across a year end and merge two episodes of one year."""
    out: list[dict] = []
    for t in pd.DatetimeIndex(loss_dates).sort_values():
        if out and (t - out[-1]["end"]).days <= max_gap_days:
            out[-1]["end"] = t
            out[-1]["count"] += 1
        else:
            out.append({"start": t, "end": t, "count": 1})
    return out


def _strength(r: float) -> str:
    a = abs(r)
    return "negligible" if a < 0.1 else "weak" if a < 0.3 else "moderate" if a < 0.5 else "strong"


def _path_conclusion(r: float, rho: float, quartile_trend: int) -> str:
    """Sentence on whether high-coupon dates had worse (or better) paths, from the replayed-coupon correlations.

    A direction needs Pearson and Spearman of the same sign; "worse" or "better" needs one of them at 0.3 or more in
    size, "slightly" 0.1. `quartile_trend`: sign of the trend of the mean replayed IRR across coupon quartiles."""
    big = max(abs(r), abs(rho))
    for sign, word in ((-1, "worse"), (1, "better")):
        if np.sign(r) == sign and np.sign(rho) == sign:
            if big >= 0.3:
                tail = "" if quartile_trend == sign else ", though not monotonically across coupon quartiles"
                return f"In this history the dates that commanded a high coupon were followed by {word} realised paths{tail}."
            if big >= 0.1:
                return f"At most a weak tendency: in this history the dates that commanded a high coupon were followed by slightly {word} realised paths."
    return "This history shows neither that the dates that commanded a high coupon were followed by worse realised paths nor that they were followed by better ones."


def _reading(cv: dict, today_coupon: float, ctx: dict) -> list[str]:
    """Sentences generated from the measured numbers; signs and sizes decide the wording."""
    lines = []
    q = cv["by_coupon_quartile"]
    r_h, rho_h = cv["pearson_coupon_vs_irr_historical"], cv["spearman_coupon_vs_irr_historical"]
    r_called = cv["pearson_coupon_vs_irr_historical_called_launches"]
    share_called = ctx["share_called"]
    if r_h is not None:
        head = f"Across launch dates the historical coupon and the realised IRR with that coupon have a Pearson correlation of {r_h:+.2f} (Spearman {rho_h:+.2f})"
        if r_called is not None and r_called >= 0.9:
            lines.append(
                head
                + f". This is {'largely' if share_called >= 0.5 else 'partly'} mechanical, not a finding about markets: a note called with every coupon paid returns about its own coupon as IRR "
                f"(Pearson {r_called:+.2f} between coupon and IRR over the called launches) and {100 * share_called:.1f}% of the launches were called; it measures how much of the IRR "
                "is the coupon itself, not whether high-coupon dates were followed by better or worse paths."
            )
        else:
            lines.append(head + f"; part of it is mechanical, since a called note returns about its coupon as IRR ({100 * share_called:.1f}% of the launches were called).")
    r_f, rho_f = cv["pearson_coupon_vs_irr_fixed"], cv["spearman_coupon_vs_irr_fixed"]
    if r_f is not None and rho_f is not None:
        text = (
            f"The non-mechanical measure replays today's coupon ({100 * today_coupon:.2f}%) on every launch date, so the coupon is the same everywhere and only the realised path differs: "
            f"between the coupon the proxy market offered and that IRR, Pearson {r_f:+.2f} ({_strength(r_f)}) and Spearman {rho_f:+.2f} ({_strength(rho_f)})."
        )
        trend = 0
        if len(q) == 4:
            v = np.array([x["irr_mean_fixed_coupon"] for x in q])
            steps = np.diff(v)
            trend = -1 if (steps < 0).all() else 1 if (steps > 0).all() else 0
            shape = {-1: "falling with the coupon", 1: "rising with the coupon"}.get(trend, f"not monotonic, lowest in quartile {int(v.argmin()) + 1} and highest in quartile {int(v.argmax()) + 1}")
            text += (
                f" Mean IRR at today's coupon by coupon quartile, lowest to highest: {', '.join(f'{100 * x:.2f}%' for x in v)} (all launches {100 * ctx['irr_fixed_mean']:.2f}%): {shape}; "
                f"the highest-coupon quartile is {'above' if v[3] > ctx['irr_fixed_mean'] else 'below'} the all-launch mean."
            )
        text += " " + _path_conclusion(r_f, rho_f, trend)
        if ctx.get("independent_windows") is not None:
            text += f" The launches cover about {ctx['independent_windows']:.1f} independent windows: this describes one history and carries no confidence interval."
        lines.append(text)
    n_loss = cv["n_loss_launches"]
    if n_loss > 0 and cv["mean_coupon_loss_launches"] is not None and cv["mean_coupon_other_launches"] is not None:
        a, b = cv["mean_coupon_loss_launches"], cv["mean_coupon_other_launches"]
        mean_all, median_all = ctx["coupon_mean"], ctx["coupon_median"]
        episodes = ctx["loss_episodes"]
        single = len(episodes) == 1
        if single:
            e = episodes[0]
            span = f"in {e['start'].year}" if e["start"].year == e["end"].year else f"from {e['start'].date().isoformat()} to {e['end'].date().isoformat()}"
            when = f"all launched {span}, a single loss episode"
        else:
            when = (
                f"launched in {len(episodes)} episodes more than {LOSS_EPISODE_GAP_DAYS} days apart: "
                + ", ".join(
                    (e["start"].date().isoformat() if e["start"] == e["end"] else f"{e['start'].date().isoformat()} to {e['end'].date().isoformat()}") + f" ({e['count']})" for e in episodes
                )
            )
        vs_mean, vs_median = ("below" if a < mean_all else "above"), ("below" if a < median_all else "above")
        position = (
            f"{vs_mean} both the mean ({100 * mean_all:.2f}%) and the median ({100 * median_all:.2f}%) of all launches"
            if vs_mean == vs_median
            else f"{vs_mean} the mean of all launches ({100 * mean_all:.2f}%) but {vs_median} their median ({100 * median_all:.2f}%)"
        )
        text = (
            f"Launches that ended with a capital loss: {n_loss}, {when}. Their mean historical coupon, {100 * a:.2f}%, is {position}, against {100 * b:.2f}% for the other launches "
            f"(mean proxy vol {100 * cv['mean_vol_loss_launches']:.1f}% against {100 * cv['mean_vol_other_launches']:.1f}%)."
        )
        if len(q) == 4:
            counts = np.array([round(x["share_capital_loss"] * x["n"]) for x in q], dtype=float)
            share = counts / counts.sum() if counts.sum() > 0 else counts
            if share[0] < 0.1 and share[3] < 0.1:
                text += (
                    f" {100 * (share[1] + share[2]):.0f}% of them fall in the two middle coupon quartiles ({100 * share[3]:.0f}% in the highest, {100 * share[0]:.0f}% in the lowest): "
                    f"the losses came {'only' if share[0] == 0 and share[3] == 0 else 'almost entirely' if round(100 * (share[1] + share[2])) >= 95 else 'mostly'} from mid-range coupons, "
                    "not from the highest-coupon launches."
                )
            elif share[3] >= 0.5:
                text += f" {100 * share[3]:.0f}% of them fall in the highest coupon quartile: most losses came from the highest-coupon launches."
            elif share[0] >= 0.5:
                text += f" {100 * share[0]:.0f}% of them fall in the lowest coupon quartile: most losses came from the lowest-coupon launches."
            else:
                text += " By coupon quartile, lowest to highest, they split " + ", ".join(f"{100 * s:.0f}%" for s in share) + ": no coupon range holds most of the losses."
        high = ctx["high_coupon_years"]
        if high:
            n_high_loss = sum(high.values())
            text += (
                f" The launch years whose mean coupon exceeds the sample mean by more than one standard deviation ({', '.join(str(y) for y in high)}) had "
                + ("no capital loss." if n_high_loss == 0 else f"{n_high_loss} loss launch{'' if n_high_loss == 1 else 'es'}.")
            )
        text += (
            " With one loss episode this describes one market episode, not a rule linking the coupon level to losses."
            if single
            else f" With {len(episodes)} loss episodes this describes {len(episodes)} market episodes, not a rule linking the coupon level to losses."
        )
        lines.append(text)
    if len(q) == 4:
        lines.append(
            "Share of launches ending with a capital loss by coupon quartile (lowest to highest): "
            + ", ".join(f"{100 * x['share_capital_loss']:.1f}%" for x in q)
            + "; mean IRR with the historical coupon: "
            + ", ".join(f"{100 * x['irr_mean_historical_coupon']:.2f}%" for x in q)
            + "."
        )
    if cv["share_loss_launches_with_coupon_above_today"] is not None:
        lines.append(
            f"{100 * cv['share_loss_launches_with_coupon_above_today']:.0f}% of the loss-making launches carried a historical coupon above today's {100 * today_coupon:.2f}%; "
            "the historical coupon is a flat-vol proxy, so this comparison is not like for like (see bias)."
        )
    return lines


def by_launch_year(frame: pd.DataFrame, today_coupon: float, spec: AutocallSpec) -> list[dict]:
    rate_col = rate_columns(spec)[-1]
    out = []
    for year, g in frame.groupby(frame.index.year):
        c = g["coupon"].to_numpy(dtype=float)
        out.append(
            {
                "launch_year": int(year),
                "n_launches": int(len(g)),
                "coupon_mean": float(c.mean()),
                "coupon_min": float(c.min()),
                "coupon_max": float(c.max()),
                "share_coupon_above_today": float((c > today_coupon).mean()),
                "vol_mean": float(g["sigma"].mean()),
                "rate_maturity_mean": float(g[rate_col].mean()),
                "dividend_yield_mean": float(g["q"].mean()),
                "irr_historical_coupon": _irr_dist(g["irr"].to_numpy()),
                "irr_fixed_coupon": _irr_dist(g["irr_fixed"].to_numpy()),
                "share_capital_loss": float(g["capital_loss"].mean()),
                "share_called": float(g["called"].mean()),
            }
        )
    return out


def monthly_series(frame: pd.DataFrame, spec: AutocallSpec) -> list[dict]:
    rate_col = rate_columns(spec)[-1]
    first = frame.groupby([frame.index.year, frame.index.month]).head(1)
    return [
        {
            "launch_date": d.date().isoformat(),
            "coupon": float(r["coupon"]),
            "coupon_stderr": float(r["coupon_stderr"]),
            "sigma": float(r["sigma"]),
            "vol_source": r["vol_source"],
            "rate_maturity": float(r[rate_col]),
            "q": float(r["q"]),
            "q_source": r["q_source"],
            "irr_historical_coupon": float(r["irr"]),
            "irr_fixed_coupon": float(r["irr_fixed"]),
            "capital_loss": bool(r["capital_loss"]),
            "end_obs": int(r["end_obs"]),
        }
        for d, r in first.iterrows()
    ]


def summarize_historical_terms(frame: pd.DataFrame, spec: AutocallSpec, today_coupon: float) -> dict:
    if len(frame) == 0:
        raise ValueError("empty historical-terms frame")
    c = frame["coupon"].to_numpy(dtype=float)
    irr_h = frame["irr"].to_numpy(dtype=float)
    irr_f = frame["irr_fixed"].to_numpy(dtype=float)
    first, last = frame.index[0], frame.index[-1]
    last_maturity = pd.Timestamp(frame["maturity_date"].max())
    span_years = (last_maturity - first).days / 365.0
    loss = frame["capital_loss"].to_numpy(dtype=bool)
    called = frame["called"].to_numpy(dtype=bool)
    return {
        "launches": {
            "n_launches": int(len(frame)),
            "first_launch": first.date().isoformat(),
            "last_launch": last.date().isoformat(),
            "last_maturity_date_used": last_maturity.date().isoformat(),
            "data_span_years": span_years,
            "maturity_years": float(spec.maturity_years),
            "effective_independent_windows": span_years / spec.maturity_years,
        },
        "historical_coupon": {
            **_dist(c),
            "date_of_min": frame["coupon"].idxmin().date().isoformat(),
            "date_of_max": frame["coupon"].idxmax().date().isoformat(),
            "today_coupon": float(today_coupon),
            "share_above_today": float((c > today_coupon).mean()),
            "mean_minus_today_bp": float((c.mean() - today_coupon) * 1e4),
            "coupon_stderr_bp": {"mean": float(frame["coupon_stderr"].mean() * 1e4), "max": float(frame["coupon_stderr"].max() * 1e4)},
            "expected_life_rn": _dist(frame["expected_life_rn"].to_numpy()),
            "p_called_first_obs_rn": _dist(frame["p_called_first_obs_rn"].to_numpy()),
        },
        "coupon_independent": {
            "p_called": float(called.mean()),
            "p_matured_full_redemption": float((~called & ~loss).mean()),
            "p_matured_capital_loss": float(loss.mean()),
            "n_capital_loss_launches": int(loss.sum()),
            "expected_life_years": float(spec.obs_times()[frame["end_obs"].to_numpy() - 1].mean()),
        },
        "irr": {
            "historical_coupon": _irr_dist(irr_h),
            "fixed_today_coupon": _irr_dist(irr_f),
            "difference_historical_minus_fixed": {
                "mean": float((irr_h - irr_f).mean()),
                "median": float(np.median(irr_h - irr_f)),
                "share_historical_above_fixed": float((irr_h > irr_f).mean()),
            },
            "loss_launches": {
                "irr_historical_coupon": _irr_dist(irr_h[loss]) if loss.any() else None,
                "irr_fixed_coupon": _irr_dist(irr_f[loss]) if loss.any() else None,
            },
        },
        "by_launch_year": by_launch_year(frame, today_coupon, spec),
        "coupon_vs_irr": coupon_vs_irr(frame, today_coupon, span_years / spec.maturity_years),
        "drivers": drivers_regression(frame, spec),
    }


def compare_with_proxy_today(frame: pd.DataFrame, bias: dict) -> dict:
    """Historical proxy coupons against the same proxy applied to today's market (like for like).

    The launch-date solves use independent seeds: the standard error of their mean is sqrt(sum se_i^2) / n, combined
    in quadrature with that of today's proxy coupon."""
    keys = ("proxy_today_coupon", "proxy_today_coupon_stderr", "share_above_proxy_today", "mean_minus_proxy_today_bp", "mean_minus_proxy_today_bp_stderr", "median_minus_proxy_today_bp")
    if not bias.get("available"):
        return {**dict.fromkeys(keys), "like_for_like_unavailable_reason": f"no bias block: {bias.get('reason', 'not computed')}"}
    ref = bias["proxy_applied_to_today"]
    c = frame["coupon"].to_numpy(dtype=float)
    se_mean = float(np.sqrt(np.sum(frame["coupon_stderr"].to_numpy(dtype=float) ** 2)) / c.size)
    return {
        "proxy_today_coupon": float(ref["coupon"]),
        "proxy_today_coupon_stderr": float(ref["coupon_stderr"]),
        "share_above_proxy_today": float((c > ref["coupon"]).mean()),
        "mean_minus_proxy_today_bp": float((c.mean() - ref["coupon"]) * 1e4),
        "mean_minus_proxy_today_bp_stderr": float(np.hypot(se_mean, ref["coupon_stderr"]) * 1e4),
        "median_minus_proxy_today_bp": float((np.median(c) - ref["coupon"]) * 1e4),
        "like_for_like_unavailable_reason": None,
    }


# Direction of the proxy bias, measured on today's snapshot
MODEL_FREE_WIDE_RANGE = (-3.0, 2.0)  # log-moneyness: strikes 5% to 740% of the forward (extrapolated wings)
MODEL_FREE_INNER_RANGE = (-1.5, 1.0)  # strikes 22% to 272% of the forward


def model_free_vol(market, T: float, k_min: float = MODEL_FREE_WIDE_RANGE[0], k_max: float = MODEL_FREE_WIDE_RANGE[1], n: int = 4001) -> float:
    """Variance-swap (log-contract) volatility of the implied surface at maturity T, as a decimal.

    sigma^2 = (2 / T) integral of the undiscounted out-of-the-money Black price over K^2, trapezoidal on a uniform
    grid in log-moneyness k = ln(K / F(T)) from `k_min` to `k_max`. On a flat surface it returns the flat vol; with a
    put skew it grows with the downside range (the far wing is extrapolated by the surface fit).
    """
    k = np.linspace(k_min, k_max, n)
    F = float(np.asarray(market.fwd(T), dtype=float))
    K = F * np.exp(k)
    iv = np.broadcast_to(np.asarray(market.surface.implied_vol(k, T), dtype=float), k.shape)
    otm = np.where(K < F, black_put(F, K, T, iv), black_call(F, K, T, iv))
    return float(np.sqrt(2.0 / T * np.trapezoid(otm / K**2, K)))


def bias_quantification(
    market,
    spec: AutocallSpec,
    sigma_proxy_today: float,
    proxy_rates_today: np.ndarray,
    q_proxy_today: float,
    pricing_metrics: dict | None = None,
    n_paths: int = 4_000_000,
    seed: int = 20261023,
    target_price: float = TARGET_PRICE,
) -> dict:
    """What the flat-vol proxy would quote today against the local-vol coupon, piece by piece.

    Four flat Black-Scholes solves on common paths swap the vol (5y ATM forward or VSTOXX) and the curves (snapshot or
    proxy) one at a time. Their differences carry paired standard errors; against the local-vol coupon they add in quadrature."""
    from autocall.analysis.pricer import atm_forward_vol  # local import: pricer pulls the market layer

    obs = spec.obs_times()
    T = float(obs[-1])
    proxy_tenor = VOL_TENOR_MONTHS[VOL_FALLBACK[0]] / 12.0
    atm_5y = atm_forward_vol(market, T)
    atm_proxy_tenor = atm_forward_vol(market, proxy_tenor)
    mf_proxy_tenor = model_free_vol(market, proxy_tenor, *MODEL_FREE_WIDE_RANGE)
    mf_inner = model_free_vol(market, proxy_tenor, *MODEL_FREE_INNER_RANGE)
    df_snap = np.asarray(market.df(obs), dtype=float)
    r_parity = -np.log(market.df(T)) / T
    q_implied = r_parity - np.log(market.fwd(T) / market.spot) / T
    r_proxy = np.asarray(proxy_rates_today, dtype=float)

    def on_snapshot(sigma: float) -> dict:
        return solve_coupon_flat_bs(sigma, market.fwd, market.spot, df_snap, spec, n_paths, seed, target_price, with_influence=True)

    def on_proxy(sigma: float) -> dict:
        return solve_coupon_on_proxy(sigma, r_proxy, q_proxy_today, spec, n_paths, seed, target_price, with_influence=True)

    bs_atm = on_snapshot(atm_5y)
    bs_vstoxx = on_snapshot(sigma_proxy_today)
    proxy_full = on_proxy(sigma_proxy_today)
    proxy_curves_atm = on_proxy(atm_5y)

    def paired_se_bp(a: dict, b: dict) -> float:
        return float(mc_estimate(a["coupon_influence"] - b["coupon_influence"], antithetic=True)[1] * 1e4)

    paired = {
        "vol_level_proxy_minus_atm_on_snapshot_curves": paired_se_bp(bs_vstoxx, bs_atm),
        "rate_and_dividend_proxy_at_atm_vol": paired_se_bp(proxy_curves_atm, bs_atm),
        "rate_and_dividend_proxy_at_proxy_vol": paired_se_bp(proxy_full, bs_vstoxx),
    }
    for res in (bs_atm, bs_vstoxx, proxy_full, proxy_curves_atm):
        del res["coupon_influence"]  # one float per path

    lv_quoted = lv_solved = lv_se = ref_flat = None
    if pricing_metrics is not None:
        lv_quoted = pricing_metrics.get("coupon_quoted")
        lv_solved = pricing_metrics.get("coupon_solved")
        lv_se = pricing_metrics.get("coupon_solved_stderr")
        try:
            ref_flat = pricing_metrics["flat_bs"]["variants"]["5y_atm_forward_vol"]["coupon_solved"]["value"]
        except (KeyError, TypeError):
            ref_flat = None

    def bp(x: float | None, y: float | None) -> float | None:
        return None if x is None or y is None else float((x - y) * 1e4)

    def independent_se_bp(se_bs: float, se_lv: float | None, against: float | None) -> float | None:
        return None if se_lv is None or against is None else float(np.hypot(se_bs, se_lv) * 1e4)

    out = {
        "mc": {"n_paths": int(n_paths), "seed": int(seed), "antithetic": True, "target_price": target_price, "sampling": "exact log-normal at the observation dates, common random numbers across the four solves"},
        "today": {
            "valuation_date": market.valuation_date.isoformat(),
            "spot": float(market.spot),
            "atm_forward_vol_5y": float(atm_5y),
            "atm_forward_vol_2y": float(atm_proxy_tenor),
            "model_free_vol_2y_from_surface": float(mf_proxy_tenor),
            "model_free_vol_2y_from_surface_strikes_22_to_272pct": float(mf_inner),
            "model_free_vol_strike_ranges_log_moneyness": {"wide": list(MODEL_FREE_WIDE_RANGE), "inner": list(MODEL_FREE_INNER_RANGE)},
            "proxy_tenor_years": proxy_tenor,
            "proxy_vol": float(sigma_proxy_today),
            "proxy_vol_minus_atm_forward_vol_2y_vol_points": float((sigma_proxy_today - atm_proxy_tenor) * 100.0),
            "proxy_vol_minus_atm_forward_vol_5y_vol_points": float((sigma_proxy_today - atm_5y) * 100.0),
            "proxy_vol_minus_model_free_vol_2y_vol_points": float((sigma_proxy_today - mf_proxy_tenor) * 100.0),
            "model_free_minus_atm_forward_vol_2y_vol_points": float((mf_proxy_tenor - atm_proxy_tenor) * 100.0),
            "parity_implied_zero_5y": float(r_parity),
            "proxy_zero_5y": float(r_proxy[-1]),
            "proxy_minus_parity_zero_5y_bp": float((r_proxy[-1] - r_parity) * 1e4),
            "implied_dividend_yield_5y": float(q_implied),
            "proxy_dividend_yield": float(q_proxy_today),
            "proxy_minus_implied_dividend_yield_bp": float((q_proxy_today - q_implied) * 1e4),
        },
        "local_vol": {"coupon_quoted": lv_quoted, "coupon_solved": lv_solved, "coupon_solved_stderr": lv_se, "source": "results/metrics/pricing.json" if pricing_metrics else None},
        "flat_bs_5y_atm_on_snapshot_curves": {"coupon": bs_atm["coupon"], "coupon_stderr": bs_atm["coupon_stderr"], "sigma": atm_5y, "pricing_json_value": ref_flat, "difference_to_pricing_json_bp": bp(bs_atm["coupon"], ref_flat)},
        "flat_bs_proxy_vol_on_snapshot_curves": {"coupon": bs_vstoxx["coupon"], "coupon_stderr": bs_vstoxx["coupon_stderr"], "sigma": float(sigma_proxy_today)},
        "flat_bs_5y_atm_on_proxy_curves": {"coupon": proxy_curves_atm["coupon"], "coupon_stderr": proxy_curves_atm["coupon_stderr"], "sigma": atm_5y},
        "proxy_applied_to_today": {"coupon": proxy_full["coupon"], "coupon_stderr": proxy_full["coupon_stderr"], "sigma": float(sigma_proxy_today), "expected_life_rn": proxy_full["expected_life_years"]},
        "effects_bp": {
            "no_skew_at_atm_vol": bp(bs_atm["coupon"], lv_solved),
            "vol_level_proxy_minus_atm_on_snapshot_curves": bp(bs_vstoxx["coupon"], bs_atm["coupon"]),
            "rate_and_dividend_proxy_at_atm_vol": bp(proxy_curves_atm["coupon"], bs_atm["coupon"]),
            "rate_and_dividend_proxy_at_proxy_vol": bp(proxy_full["coupon"], bs_vstoxx["coupon"]),
            "total_proxy_minus_local_vol_solved": bp(proxy_full["coupon"], lv_solved),
            "total_proxy_minus_local_vol_quoted": bp(proxy_full["coupon"], lv_quoted),
        },
        "effects_bp_stderr": {
            "no_skew_at_atm_vol": independent_se_bp(bs_atm["coupon_stderr"], lv_se, lv_solved),
            **paired,
            "total_proxy_minus_local_vol_solved": independent_se_bp(proxy_full["coupon_stderr"], lv_se, lv_solved),
            "total_proxy_minus_local_vol_quoted": None if lv_quoted is None else float(proxy_full["coupon_stderr"] * 1e4),
        },
        "effects_bp_stderr_method": {
            "paired": sorted(paired),
            "independent_in_quadrature": ["no_skew_at_atm_vol", "total_proxy_minus_local_vol_solved"],
            "proxy_coupon_only": ["total_proxy_minus_local_vol_quoted"],
        },
        "protection_barrier": float(spec.protection_barrier),
    }
    out["statement"] = _bias_statement(out)
    return out


def effect_relation(effect: float | None, no_skew: float | None) -> str | None:
    """Wording for two effects: 'works against' if the signs differ, 'adds to' if they match, None if either is 0 or missing."""
    if effect is None or no_skew is None or effect == 0 or no_skew == 0:
        return None
    return "adds to" if np.sign(effect) == np.sign(no_skew) else "works against"


def _bias_statement(b: dict) -> list[str]:
    e, t = b["effects_bp"], b["today"]
    se = b.get("effects_bp_stderr", {})
    lv = b["local_vol"]

    def with_se(key: str) -> str:
        v = se.get(key)
        return "" if v is None else f", standard error {v:.1f} bp"

    lines = [
        f"Mechanism: with one flat volatility there is no skew, so the implied vol at the {100 * b['protection_barrier']:g}% protection barrier equals the at-the-money vol instead of sitting above it; "
        "the down-and-in put the investor is short is therefore cheaper, and the coupon that the note can pay for a given target model value at issue is lower. "
        "In theory, at a given at-the-money vol, a flat-vol coupon is biased LOW relative to a skewed market."
    ]
    ns = e["no_skew_at_atm_vol"]
    if ns is not None:
        lines.append(
            f"Measured on the {t['valuation_date']} snapshot: flat Black-Scholes at the 5y ATM-forward vol ({100 * t['atm_forward_vol_5y']:.2f}%) on the market curves solves "
            f"{100 * b['flat_bs_5y_atm_on_snapshot_curves']['coupon']:.2f}% against {100 * lv['coupon_solved']:.2f}% under local vol: {ns:+.0f} bp{with_se('no_skew_at_atm_vol')}"
            + (" (the measured sign matches the theory)." if ns < 0 else " (the measured sign does NOT match the theory: the no-skew effect is not a LOW bias on this snapshot).")
        )
    vl = e["vol_level_proxy_minus_atm_on_snapshot_curves"]
    relation = effect_relation(vl, ns)
    if ns is None:
        relation_text = "; the no-skew effect is not measured in this run (no local-vol coupon in pricing.json), so the two are not compared."
    elif relation is None:
        relation_text = "; one of the two effects is zero, so neither adds to nor works against the other."
    else:
        relation_text = f", which {relation} the measured no-skew effect ({ns:+.0f} bp)."
    mf_lo, mf_hi = sorted((t["model_free_vol_2y_from_surface_strikes_22_to_272pct"], t["model_free_vol_2y_from_surface"]))
    inside = mf_lo - 0.005 <= t["proxy_vol"] <= mf_hi + 0.005
    lines.append(
        f"The proxy does not use the ATM vol but the VSTOXX 24-month sub-index, a model-free (variance-swap type) volatility whose level embeds the skew: today "
        f"{100 * t['proxy_vol']:.2f}% against a 2y ATM-forward vol of {100 * t['atm_forward_vol_2y']:.2f}% ({t['proxy_vol_minus_atm_forward_vol_2y_vol_points']:+.1f} points) "
        f"and a 5y ATM-forward vol of {100 * t['atm_forward_vol_5y']:.2f}%. The calibrated surface's own log-contract (variance-swap) vol at 2y is {100 * mf_lo:.2f}% with strikes from 22% to 272% "
        f"of the forward and {100 * mf_hi:.2f}% with the extrapolated wings (5% to 740%): "
        + (
            "the VSTOXX print sits within half a point of that bracket, so its gap to the ATM vol is the skew of the Eurex surface, not a data mismatch."
            if inside
            else "the VSTOXX print lies outside that bracket, so part of its gap to the ATM vol is not explained by the calibrated surface."
        )
        + f" On the market curves this vol level moves the flat-vol coupon by {vl:+.0f} bp{with_se('vol_level_proxy_minus_atm_on_snapshot_curves')} (paired)"
        + relation_text
    )
    rd = e["rate_and_dividend_proxy_at_proxy_vol"]
    lines.append(
        f"The rate and dividend proxies (ECB AAA zero {100 * t['proxy_zero_5y']:.2f}% at 5y against the parity-implied {100 * t['parity_implied_zero_5y']:.2f}%, {t['proxy_minus_parity_zero_5y_bp']:+.0f} bp; "
        f"trailing dividend yield {100 * t['proxy_dividend_yield']:.2f}% against the implied {100 * t['implied_dividend_yield_5y']:.2f}%, {t['proxy_minus_implied_dividend_yield_bp']:+.0f} bp) move the coupon by {rd:+.0f} bp at the proxy vol"
        f"{with_se('rate_and_dividend_proxy_at_proxy_vol')} (paired)."
    )
    tot = e["total_proxy_minus_local_vol_quoted"]
    if tot is not None:
        word = "HIGH" if tot > 0 else "LOW"
        tot_solved = e["total_proxy_minus_local_vol_solved"]
        decomposition = (
            f" The three effects above add up to {tot_solved:+.0f} bp against the solved local-vol coupon{with_se('total_proxy_minus_local_vol_solved')} (no skew {ns:+.0f}, VSTOXX level {vl:+.0f}, rate and dividend {rd:+.0f}"
            + ("" if round(ns) + round(vl) + round(rd) == round(tot_solved) else "; each part rounded to 1 bp")
            + ")."
            if ns is not None and tot_solved is not None
            else ""
        )
        lines.append(
            f"Net: the full proxy applied to today's data quotes {100 * b['proxy_applied_to_today']['coupon']:.2f}% against the quoted local-vol coupon of {100 * lv['coupon_quoted']:.2f}% "
            f"({tot:+.0f} bp, standard error {1e4 * b['proxy_applied_to_today']['coupon_stderr']:.1f} bp): on the {t['valuation_date']} market the historical-coupon proxy is biased {word}."
            + decomposition
            + f" This net bias is measured on one date, {t['valuation_date']}; its sign on past launch dates is unknown, because it depends on the gap between the VSTOXX level and the ATM vol "
            "of each day (and on the rate and dividend gaps), which the free data do not show, so the historical coupons cannot be corrected by it. "
            "The historical coupon series is a proxy of the level and timing of historical terms, not a reconstruction of them."
        )
    return lines
