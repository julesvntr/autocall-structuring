"""Index dividends from Eurex FEXD settlements: discrete schedule, implied repo, seasonal forward, decrement index.

- FEXD December of year Y settles on the points gone ex in (E_{Y-1}, E_Y], E_Y the third Friday of December (holiday
  shifts ignored); March, June and September are year to date. STOXX points are cumulative since 2015-12-18.
- Schedule: one flow per day. The unpaid part of the current year is spread over (valuation date, E_Y], later years
  are split at the quarterly contracts and by the historical profile; beyond the last December, its yield.
- Q_div(T) = -ln(1 - PV_div(T) / S); F(T) = (S - PV_div(T)) exp(R(T) - Repo(T)); Repo = Q_parity - Q_div at the
  pillars, linear in T between them, a residual that the calibration does not use.
- Decrement index: F_D(t_i) = D0 exp(R - Repo - rate x T), on the SX5E surface in forward moneyness.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from autocall.backtest.history import DECREMENT_RATE, read_dividend_points
from autocall.data.store import CONTRACTS, read_series
from autocall.market.curves import DiscountCurve, ForwardCurve, SeasonalCarry
from autocall.market.snapshot import MarketSnapshot
from autocall.results import DATA_PROCESSED

FEXD_FILE = DATA_PROCESSED / "fexd_settlements.csv"
FESX_FILE = DATA_PROCESSED / "fesx_settlements.csv"
DIVIDEND_POINTS_FILE = DATA_PROCESSED / "sx5e_dividend_points.csv"
DAYS_PER_YEAR = 365.0
MAX_POINTS_LAG_DAYS = 7  # calendar days the last dividend-point row may lag the valuation date (else no realised count)
NEGATIVE_REMAINDER_TOLERANCE = 0.5  # index points: a remainder down to -0.5 is read as 0 (rounding of the settlement)
TAIL_YEARS = 50.0  # length of the last-yield segment of the clock beyond the last December contract
CLOCK_EPS = 1e-12  # clock increment below which a pillar interval is treated as dividend-free (log-linear)
SPLITS = ("whole_carry", "dividends")
QUARTERLY_MONTHS = (3, 6, 9)

__all__ = [
    "CLOCK_EPS",
    "DECREMENT_RATE",
    "DIVIDEND_POINTS_FILE",
    "DividendSchedule",
    "FESX_FILE",
    "FEXD_FILE",
    "HistoricalSeason",
    "SPLITS",
    "YearDividends",
    "build_schedule",
    "decrement_forward",
    "decrement_market",
    "december_expiry",
    "dividend_bumped_market",
    "dividend_points_until",
    "dividend_shift_forward",
    "fesx_minus_parity",
    "fexd_on",
    "implied_repo",
    "parity_carry",
    "pillar_dates",
    "quarterly_reading",
    "seasonal_forward",
    "shift_years",
    "third_friday",
    "with_forward",
    "year_fraction",
]


# Calendar


def third_friday(year: int, month: int) -> date:
    """Third Friday of the month (Eurex expiry day of the equity index derivatives)."""
    d = date(year, month, 15)
    return d + timedelta(days=(4 - d.weekday()) % 7)


def december_expiry(year: int) -> date:
    """E_Y: last day of FEXD year Y (third Friday of December, holiday shifts ignored)."""
    return third_friday(year, 12)


def shift_years(d: date, years: int) -> date:
    """Same month and day `years` later (29 February read as 28 February)."""
    y = d.year + years
    try:
        return d.replace(year=y)
    except ValueError:
        return date(y, 2, 28)


def year_fraction(valuation_date: date, d) -> np.ndarray:
    """ACT/365 years from the valuation date to each date of `d` (a date or a sequence of dates)."""
    days = [(x - valuation_date).days for x in (d if isinstance(d, (list, tuple, np.ndarray)) else [d])]
    out = np.asarray(days, dtype=float) / DAYS_PER_YEAR
    return out if isinstance(d, (list, tuple, np.ndarray)) else out[0]


def pillar_dates(valuation_date: date, times: np.ndarray) -> list[date]:
    """Expiry date of each parity pillar (T = calendar days / 365, rounded to the day)."""
    return [valuation_date + timedelta(days=int(round(float(t) * DAYS_PER_YEAR))) for t in np.asarray(times, dtype=float)]


def _ordinals(days: Sequence[date]) -> np.ndarray:
    return np.fromiter((d.toordinal() for d in days), dtype=np.int64, count=len(days))


# Processed files, cut at the valuation date


def dividend_points_until(valuation_date: date, path: Path = DIVIDEND_POINTS_FILE) -> tuple[pd.Series, dict]:
    """Cumulative STOXX dividend points with rows after the valuation date dropped, and what was read.

    ValueError when no row is left, or when the last row is more than MAX_POINTS_LAG_DAYS calendar days old.
    """
    points = read_dividend_points(path)
    cut = points[points.index <= pd.Timestamp(valuation_date)]
    after = int((points.index > pd.Timestamp(valuation_date)).sum())
    if cut.empty:
        raise ValueError(f"{path}: no dividend-point row on or before {valuation_date}")
    last = cut.index[-1].date()
    lag = (valuation_date - last).days
    if lag > MAX_POINTS_LAG_DAYS:
        raise ValueError(f"{path}: last dividend-point row {last} is {lag} days before the valuation date {valuation_date} (limit {MAX_POINTS_LAG_DAYS})")
    info = {
        "file": _relative(path),
        "first_row": cut.index[0].date().isoformat(),
        "last_row_used": last.isoformat(),
        "lag_calendar_days": lag,
        "rows_used": int(cut.size),
        "rows_after_valuation_date_ignored": after,
    }
    return cut, info


def _relative(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(DATA_PROCESSED.parent.parent))
    except ValueError:
        return Path(path).name


def _settlements_on(valuation_date: date, path: Path, name: str) -> tuple[pd.DataFrame, dict]:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found")
    frame = read_series(Path(path), CONTRACTS[name])
    day = pd.Timestamp(valuation_date)
    after = int((frame["date"] > day).sum())
    rows = frame[frame["date"] == day]
    if rows.empty:
        raise ValueError(f"{Path(path).name}: no settlement dated {valuation_date} (rows up to {frame['date'].max().date() if len(frame) else 'none'})")
    rows = rows[["maturity", "settle"]].sort_values("maturity").reset_index(drop=True)
    info = {"file": _relative(path), "date": valuation_date.isoformat(), "rows": int(len(rows)), "rows_after_valuation_date_ignored": after}
    return rows, info


def fexd_on(valuation_date: date, path: Path = FEXD_FILE) -> tuple[pd.DataFrame, dict]:
    """FEXD settlements of the valuation date only (`maturity` Timestamp, `settle` index points)."""
    return _settlements_on(valuation_date, path, "fexd_settlements")


# Historical season


@dataclass(frozen=True)
class HistoricalSeason:
    """Share of each complete FEXD year's dividend points gone ex by a calendar date."""

    row_ordinals: np.ndarray
    cumulative: np.ndarray
    years: tuple[int, ...]  # complete FEXD years: (E_{y-1}, E_y] inside the series
    totals: np.ndarray

    @classmethod
    def from_points(cls, points: pd.Series) -> "HistoricalSeason":
        """Complete years of a cumulative series, already cut at the valuation date."""
        if points.empty:
            raise ValueError("empty dividend-point series")
        ords = _ordinals([d.date() for d in points.index])
        cum = points.to_numpy(dtype=float)
        first, last = date.fromordinal(int(ords[0])), date.fromordinal(int(ords[-1]))
        years, totals = [], []
        for y in range(first.year, last.year + 1):
            start, end = december_expiry(y - 1), december_expiry(y)
            if start < first or end > last:
                continue
            total = float(_cum_at(ords, cum, np.array([end.toordinal()]))[0] - _cum_at(ords, cum, np.array([start.toordinal()]))[0])
            if total > 0.0:
                years.append(y)
                totals.append(total)
        if not years:
            raise ValueError(f"no complete FEXD year in the dividend points ({first} to {last})")
        return cls(ords, cum, tuple(years), np.asarray(totals, dtype=float))

    def shares(self, days: Sequence[date], contract_year: int) -> np.ndarray:
        """(n_years, n_days): for each complete year y, the share of its points gone ex by each day read in year y."""
        out = np.empty((len(self.years), len(days)))
        for j, (y, total) in enumerate(zip(self.years, self.totals)):
            shifted = _ordinals([shift_years(d, y - contract_year) for d in days])
            base = _cum_at(self.row_ordinals, self.cumulative, np.array([december_expiry(y - 1).toordinal()]))[0]
            out[j] = np.clip((_cum_at(self.row_ordinals, self.cumulative, shifted) - base) / total, 0.0, 1.0)
        return out

    def profile(self, days: Sequence[date], contract_year: int) -> np.ndarray:
        """Mean share over the complete years, non-decreasing in the day."""
        return self.shares(days, contract_year).mean(axis=0)

    def share_on(self, day: date, contract_year: int) -> dict:
        """Share gone ex by `day` across the complete years: mean, sd (ddof 1), min, max, n and by year."""
        s = self.shares([day], contract_year)[:, 0]
        return {
            "mean": float(s.mean()),
            "sd": float(s.std(ddof=1)) if s.size > 1 else None,
            "min": float(s.min()),
            "max": float(s.max()),
            "n_years": int(s.size),
            "by_year": {str(y): float(v) for y, v in zip(self.years, s)},
        }

    def realised_between(self, start: date, end: date) -> float:
        """Points gone ex in (start, end] (as-of reads of the cumulative series)."""
        c = _cum_at(self.row_ordinals, self.cumulative, np.array([start.toordinal(), end.toordinal()]))
        return float(c[1] - c[0])


def _cum_at(row_ordinals: np.ndarray, cumulative: np.ndarray, ords: np.ndarray) -> np.ndarray:
    """As-of value of the cumulative series at each ordinal (0 before the first row)."""
    i = np.searchsorted(row_ordinals, ords, side="right") - 1
    return np.where(i >= 0, cumulative[np.maximum(i, 0)], 0.0)


def quarterly_reading(season: HistoricalSeason, year: int) -> dict:
    """Realised year-to-date points of FEXD year `year` at its March, June, September and December expiries."""
    start = december_expiry(year - 1)
    expiries = [third_friday(year, m) for m in (*QUARTERLY_MONTHS, 12)]
    ytd = [season.realised_between(start, e) for e in expiries]
    return {"year": year, "expiries": [e.isoformat() for e in expiries], "ytd_points": ytd, "ytd_share": [v / ytd[-1] for v in ytd] if ytd[-1] > 0 else None}


# Schedule


@dataclass(frozen=True)
class YearDividends:
    """Unpaid dividends of one FEXD year, as daily flows."""

    year: int
    period_start: date  # E_{Y-1} (exclusive)
    period_end: date  # E_Y (inclusive), the December contract's expiry
    fexd_settle: float  # December contract, index points
    realised: float  # points gone ex in (E_{Y-1}, valuation date]; 0 for a future year
    unpaid: float  # fexd_settle - realised, >= 0
    split: str  # "fexd_quarterly" | "historical_profile"
    anchors: tuple[tuple[str, float], ...]  # (ISO date, cumulative points) at the window start, the quarterlies used, E_Y
    ex_dates: tuple[date, ...]
    weights: np.ndarray  # share of the unpaid points (and of a bump) on each day, sum 1
    notes: tuple[str, ...] = ()

    @property
    def points(self) -> np.ndarray:
        return self.unpaid * self.weights

    def summary(self) -> dict:
        return {
            "year": self.year,
            "period_start_exclusive": self.period_start.isoformat(),
            "period_end": self.period_end.isoformat(),
            "fexd_settle": self.fexd_settle,
            "realised_to_valuation_date": self.realised,
            "unpaid": self.unpaid,
            "split": self.split,
            "anchors": [{"date": d, "cumulative_points": v} for d, v in self.anchors],
            "first_ex_date": self.ex_dates[0].isoformat() if self.ex_dates else None,
            "last_ex_date": self.ex_dates[-1].isoformat() if self.ex_dates else None,
            "n_flow_days": len(self.ex_dates),
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class DividendSchedule:
    """Discrete dividend flows of every listed FEXD year from the valuation date on."""

    valuation_date: date
    spot: float
    years: tuple[YearDividends, ...]

    def __post_init__(self) -> None:
        if not self.years:
            raise ValueError("a schedule needs at least one FEXD year")
        for a, b in zip(self.years[:-1], self.years[1:]):
            if b.year != a.year + 1:
                raise ValueError(f"FEXD years must be consecutive ({a.year} then {b.year})")

    def year(self, y: int) -> YearDividends:
        for yd in self.years:
            if yd.year == y:
                return yd
        raise KeyError(f"no FEXD year {y} in the schedule ({self.years[0].year} to {self.years[-1].year})")

    @property
    def flow_times(self) -> np.ndarray:
        return np.concatenate([year_fraction(self.valuation_date, list(yd.ex_dates)) for yd in self.years])

    @property
    def flow_points(self) -> np.ndarray:
        return np.concatenate([yd.points for yd in self.years])

    @property
    def end_time(self) -> float:
        return float(year_fraction(self.valuation_date, self.years[-1].period_end))

    def _pv_cumulative(self, discount: DiscountCurve) -> tuple[np.ndarray, np.ndarray]:
        t = self.flow_times
        return t, np.cumsum(self.flow_points * np.asarray(discount(t), dtype=float))

    def _q_from_pv(self, pv: np.ndarray) -> np.ndarray:
        if (pv >= self.spot).any():
            raise ValueError("present value of the dividends reaches the spot")
        return -np.log1p(-pv / self.spot)

    def tail_yield(self, discount: DiscountCurve) -> float:
        """Continuous dividend yield of the last December contract year, used beyond it."""
        last = self.years[-1]
        a = float(year_fraction(self.valuation_date, max(last.period_start, self.valuation_date)))
        b = self.end_time
        qa, qb = self.q_cum(discount, np.array([a, b]), tail=False)
        return float((qb - qa) / (b - a))

    def q_cum(self, discount: DiscountCurve, T, tail: bool = True) -> np.ndarray:
        """Q_div(T) = -ln(1 - PV_div(T) / S), right-continuous; beyond the last December contract the tail yield (if `tail`)."""
        T = np.asarray(T, dtype=float)
        t, pv_cum = self._pv_cumulative(discount)
        i = np.searchsorted(t, T, side="right")
        pv = np.where(i > 0, pv_cum[np.maximum(i - 1, 0)], 0.0)
        q = self._q_from_pv(np.atleast_1d(pv)).reshape(pv.shape)
        if not tail:
            return q
        end = self.end_time
        q_end = self._q_from_pv(pv_cum[-1:])[0]
        return np.where(T > end, q_end + self.tail_yield(discount) * (T - end), q)

    def q_div(self, discount: DiscountCurve, T) -> np.ndarray:
        T = np.asarray(T, dtype=float)
        return self.q_cum(discount, T) / T

    def clock_knots(self, discount: DiscountCurve) -> tuple[np.ndarray, np.ndarray]:
        """Knots of the clock Q_div for `curves.SeasonalCarry`: a jump at each ex-date, then the tail yield (TAIL_YEARS)."""
        t, pv_cum = self._pv_cumulative(discount)
        q = self._q_from_pv(pv_cum)
        q_before = np.concatenate([[0.0], q[:-1]])
        end = self.end_time
        q_end = float(q[-1])
        times = np.concatenate([[0.0], np.repeat(t, 2), [end, end + TAIL_YEARS]])
        values = np.concatenate([[0.0], np.column_stack([q_before, q]).ravel(), [q_end, q_end + self.tail_yield(discount) * TAIL_YEARS]])
        return times, values

    def bumped(self, year: int, points: float) -> "DividendSchedule":
        """`points` added to the unpaid points of FEXD year `year`, spread like that year's flows (its weights)."""
        yd = self.year(year)
        if yd.unpaid + points < 0.0:
            raise ValueError(f"bump {points} would make the unpaid points of {year} negative ({yd.unpaid})")
        new = replace(yd, unpaid=yd.unpaid + points, fexd_settle=yd.fexd_settle + points)
        return replace(self, years=tuple(new if y.year == year else y for y in self.years))

    def summary(self) -> list[dict]:
        return [yd.summary() for yd in self.years]


def _spread(increments: np.ndarray, total: float) -> np.ndarray:
    """`total` spread over days in proportion to the profile increments, evenly when the profile is flat there."""
    inc = np.clip(increments, 0.0, None)
    s = float(inc.sum())
    if inc.size == 0:
        return inc
    return total * (inc / s if s > CLOCK_EPS else np.full(inc.size, 1.0 / inc.size))


def _year_flows(
    year: int,
    window_start: date,
    start_cumulative: float,
    period_start: date,
    period_end: date,
    settle: float,
    quarterlies: list[tuple[date, float]],
    season: HistoricalSeason,
) -> tuple[list[date], np.ndarray, np.ndarray, str, tuple[tuple[str, float], ...], tuple[str, ...]]:
    """Daily flows of one FEXD year over (window_start, period_end]: (days, points, weights, split, anchors, notes)."""
    notes: list[str] = []
    days = [window_start + timedelta(days=k) for k in range(1, (period_end - window_start).days + 1)]
    prof = season.profile([window_start, *days], year)
    p0, pd_ = float(prof[0]), prof[1:]
    unpaid = settle - start_cumulative
    usable = [(d, v) for d, v in quarterlies if window_start < d < period_end]
    anchors = [(window_start, start_cumulative), *usable, (period_end, settle)]
    cum = np.array([v for _, v in anchors])
    if usable and (np.diff(cum) < -NEGATIVE_REMAINDER_TOLERANCE).any():
        notes.append(f"year-to-date quarterlies {[(d.isoformat(), v) for d, v in usable]} not increasing up to the December settlement {settle}: historical profile used")
        anchors = [(window_start, start_cumulative), (period_end, settle)]
        cum = np.array([start_cumulative, settle])
    split = "fexd_quarterly" if len(anchors) > 2 else "historical_profile"
    increments = np.diff(np.concatenate([[p0], pd_]))
    points = np.zeros(len(days))
    ords = _ordinals(days)
    for (a, va), (b, vb) in zip(anchors[:-1], anchors[1:]):
        seg = (ords > a.toordinal()) & (ords <= b.toordinal())
        points[seg] = _spread(increments[seg], max(vb - va, 0.0))
    if unpaid > 0.0:
        weights = points / points.sum()
    else:
        weights = _spread(increments, 1.0)
    keep = weights > 0.0
    kept_days = [d for d, k in zip(days, keep) if k]
    return kept_days, points[keep], weights[keep], split, tuple((d.isoformat(), float(v)) for d, v in anchors), tuple(notes)


def build_schedule(valuation_date: date, spot: float, fexd: pd.DataFrame, points: pd.Series) -> DividendSchedule:
    """Daily dividend flows from the FEXD settlements of the valuation date and the realised STOXX points.

    `fexd` is the output of `fexd_on`, `points` the cumulative series cut at the valuation date. December contracts
    must be consecutive years from the current FEXD year on. ValueError when the realised points exceed the current
    December settlement by more than NEGATIVE_REMAINDER_TOLERANCE.
    """
    val = valuation_date
    if points.empty or points.index[-1] > pd.Timestamp(val):
        raise ValueError("the dividend points must be cut at the valuation date (dividend_points_until)")
    season = HistoricalSeason.from_points(points)
    rows = [(m.date(), float(s)) for m, s in zip(pd.to_datetime(fexd["maturity"]), fexd["settle"]) if m.date() > val]
    annual = {m.year: (m, s) for m, s in rows if m.month == 12}
    quarterly: dict[int, list[tuple[date, float]]] = {}
    for m, s in rows:
        if m.month in QUARTERLY_MONTHS:
            quarterly.setdefault(m.year, []).append((m, s))
    current = val.year if val < december_expiry(val.year) else val.year + 1
    if current not in annual:
        raise ValueError(f"no FEXD December {current} contract on {val}")
    years: list[YearDividends] = []
    y = current
    while y in annual:
        maturity, settle = annual[y]
        start, end = december_expiry(y - 1), december_expiry(y)
        notes: list[str] = []
        if maturity != end:
            notes.append(f"December contract expires {maturity}, third Friday {end}: the third Friday is used")
        if y == current:
            if pd.Timestamp(start) < points.index[0]:
                raise ValueError(f"dividend points start {points.index[0].date()}, after E_{y - 1} = {start}: realised points of {y} unknown")
            realised = season.realised_between(start, val)
            window = max(start, val)
        else:
            realised, window = 0.0, start
        unpaid = settle - realised
        if unpaid < -NEGATIVE_REMAINDER_TOLERANCE:
            raise ValueError(f"FEXD December {y} settles at {settle} points, below the {realised:.2f} points already gone ex")
        if unpaid < 0.0:
            notes.append(f"remainder {unpaid:.3f} points read as 0 (settlement rounding)")
            settle, unpaid = realised, 0.0
        days, _, weights, split, anchors, more = _year_flows(y, window, realised, start, end, settle, sorted(quarterly.get(y, [])), season)
        years.append(
            YearDividends(
                year=y,
                period_start=start,
                period_end=end,
                fexd_settle=settle,
                realised=realised,
                unpaid=max(unpaid, 0.0),
                split=split,
                anchors=anchors,
                ex_dates=tuple(days),
                weights=weights,
                notes=tuple(notes) + more,
            )
        )
        y += 1
    ignored = sorted(set(annual) - {yd.year for yd in years})
    if ignored:
        raise ValueError(f"FEXD December contracts not consecutive from {current}: {ignored} left after a gap")
    return DividendSchedule(val, float(spot), tuple(years))


# Carry, repo, seasonal forward


def parity_carry(discount: DiscountCurve, forward: ForwardCurve, T) -> np.ndarray:
    """Q_parity(T) = -ln DF(T) - ln(F(T) / S): dividends and repo together, integrated (q_parity x T)."""
    T = np.asarray(T, dtype=float)
    return -np.log(np.asarray(discount(T), dtype=float)) - np.log(np.asarray(forward(T), dtype=float) / forward.spot)


def _linear_from_origin(times: np.ndarray, values: np.ndarray, T) -> np.ndarray:
    """Linear interpolation through (0, 0) and the pillars, last segment extrapolated."""
    t = np.concatenate([[0.0], times])
    v = np.concatenate([[0.0], values])
    T = np.asarray(T, dtype=float)
    slope = (v[-1] - v[-2]) / (t[-1] - t[-2])
    return np.where(T > t[-1], v[-1] + slope * (T - t[-1]), np.interp(T, t, v))


def implied_repo(discount: DiscountCurve, forward: ForwardCurve, schedule: DividendSchedule, T) -> np.ndarray:
    """repo(T) = Repo(T) / T, Repo = Q_parity - Q_div at the pillars of `forward`, linear in T between them."""
    pillars = forward.times
    rep = parity_carry(discount, forward, pillars) - schedule.q_cum(discount, pillars)
    T = np.asarray(T, dtype=float)
    return _linear_from_origin(pillars, rep, T) / T


def seasonal_forward(forward: ForwardCurve, discount: DiscountCurve, schedule: DividendSchedule, split: str = "dividends") -> ForwardCurve:
    """The log-linear parity curve with its carry placed by the dividend clock Q_div (`split` in SPLITS)."""
    if forward.seasonal is not None:
        raise ValueError("start from the log-linear parity curve")
    times, values = schedule.clock_knots(discount)
    if split == "dividends":
        return replace(forward, seasonal=SeasonalCarry(times, values))
    if split != "whole_carry":
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    nodes = np.concatenate([[0.0], forward.times])
    dc = np.diff(SeasonalCarry(times, values).clock(nodes))
    dq = np.diff(np.concatenate([[0.0], parity_carry(discount, forward, forward.times)]))
    scale = np.where(dc > CLOCK_EPS, dq / np.where(dc > CLOCK_EPS, dc, 1.0), 0.0)
    return replace(forward, seasonal=SeasonalCarry(times, values, scale))


def dividend_shift_forward(forward: ForwardCurve, discount: DiscountCurve, base: DividendSchedule, bumped: DividendSchedule) -> ForwardCurve:
    """F'(T) = F(T) exp(-(Q'_div(T) - Q_div(T))) at fixed rates and repo, F the log-linear `forward`.

    F' equals F before the first ex-date that changed and is lower after it (higher for a cut).
    """
    if forward.seasonal is not None:
        raise ValueError("dividend bumps are taken on the log-linear parity curve")
    tb, vb = base.clock_knots(discount)
    tp, vp = bumped.clock_knots(discount)
    if not np.array_equal(tb, tp):
        raise ValueError("the two schedules must carry the same ex-dates")
    clock = SeasonalCarry(tb, vp - vb)
    return ForwardCurve(forward.spot, forward.times, forward.fwds * np.exp(-clock.clock(forward.times)), clock)


# Markets


def with_forward(market: MarketSnapshot, forward: ForwardCurve) -> MarketSnapshot:
    """`market` with `forward` in place of its forward curve; discounting, surface and local vol are kept.

    The surface and local vol are in forward moneyness, so they follow the new forward. Quotes, parity fits, refit and
    calibration block are dropped (`quotes` None: a vol bump or a sticky-strike bump of the result raises).
    """
    lv = market.local_vol_model
    return replace(market, forward=forward, quotes=None, parity=[], refit=None, path=None, written_at=None, calibration=None, _lv=lv)


def decrement_forward(market: MarketSnapshot, q_div_pillars: np.ndarray, rate: float = DECREMENT_RATE, deduction: np.ndarray | None = None) -> ForwardCurve:
    """Decrement-index forward at the parity pillars, F_D(t_i) = D0 exp(R(t_i) - Repo(t_i) - Delta(t_i)).

    `q_div_pillars` is Q_div at `market.forward.times`; Delta = `rate` x T, or `deduction` (one value per pillar).
    D0 = `market.spot`; only F_D / D0 enters a note.
    """
    t = market.forward.times
    q_div = np.asarray(q_div_pillars, dtype=float)
    if q_div.shape != t.shape:
        raise ValueError("q_div_pillars needs one value per forward pillar")
    r = -np.log(np.asarray(market.discount(t), dtype=float))
    repo = parity_carry(market.discount, market.forward, t) - q_div
    delta = rate * t if deduction is None else np.asarray(deduction, dtype=float)
    d0 = float(market.spot)
    return ForwardCurve(d0, t, d0 * np.exp(r - repo - delta))


def decrement_market(
    market: MarketSnapshot, schedule: DividendSchedule, rate: float = DECREMENT_RATE, deduction: Callable[[np.ndarray], np.ndarray] | None = None
) -> MarketSnapshot:
    """`MarketSnapshot` of the decrement index: repo from `schedule`, decrement `rate` or the cumulative `deduction(T)`.

    With `deduction` = Q_div the forward is the parity forward.
    """
    t = market.forward.times
    q = schedule.q_cum(market.discount, t)
    ded = None if deduction is None else np.asarray(deduction(t), dtype=float)
    return with_forward(market, decrement_forward(market, q, rate, ded))


def dividend_bumped_market(market: MarketSnapshot, schedule: DividendSchedule, year: int, points: float) -> MarketSnapshot:
    """`market` with `points` more dividends in FEXD year `year` (rates and repo fixed; `dividend_shift_forward`)."""
    fwd = dividend_shift_forward(market.forward, market.discount, schedule, schedule.bumped(year, points))
    return with_forward(market, fwd)


def fesx_minus_parity(valuation_date: date, forward: ForwardCurve, path: Path = FESX_FILE) -> dict:
    """FESX settlement minus parity forward (index points) on the expiries both list, valuation date only.

    FESX settles on a 1-point tick, so differences within 0.5 point are rounding.
    """
    rows, info = _settlements_on(valuation_date, path, "fesx_settlements")
    pillars = {d: float(f) for d, f in zip(pillar_dates(valuation_date, forward.times), forward.fwds)}
    by_expiry = {}
    for m, s in zip(pd.to_datetime(rows["maturity"]), rows["settle"]):
        d = m.date()
        if d in pillars:
            by_expiry[d.isoformat()] = float(s) - pillars[d]
    if not by_expiry:
        raise ValueError(f"no FESX maturity on {valuation_date} matches a parity expiry")
    diffs = np.array(list(by_expiry.values()))
    return {
        "max_abs": float(np.abs(diffs).max()),
        "mean": float(diffs.mean()),
        "by_expiry": by_expiry,
        "n_common": len(by_expiry),
        "n_fesx_maturities": int(len(rows)),
        "inputs": info,
    }
