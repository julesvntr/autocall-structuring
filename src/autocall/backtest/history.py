"""Daily price histories for the backtest.

- SX5E: `data/processed/sx5e_history.csv` when present, else the raw STOXX file spliced with the Yahoo chart after its
  last date (they overlap from 2007-03-30 to 2016-10-04, which checks the splice).
- Gross return: SX5T (net) up to 2015-12-17, then SX5E plus the STOXX distribution points; the level is continuous at
  the switch, the return basis is not. The 5% decrement index is synthetic, GR x exp(-0.05 t), ACT/365.
- Stocks: Yahoo closes, split-adjusted, not dividend-adjusted.
- Weekends, TARGET closing days and non-positive closes are dropped, and in a basket a row where no asset moved.
- A processed file that fails its contract raises; there is no fallback to the raw files.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from autocall.results import DATA_PROCESSED, DATA_RAW

STOXX_FILE = DATA_RAW / "stoxx" / "hbrbcpe.txt"
YAHOO_DIR = DATA_RAW / "yahoo"
SX5E_YAHOO_FILE = YAHOO_DIR / "STOXX50E.json"
SX5E_PROCESSED_FILE = DATA_PROCESSED / "sx5e_history.csv"
SX5T_PROCESSED_FILE = DATA_PROCESSED / "sx5t_history.csv"
SX5E_DIVIDEND_POINTS_FILE = DATA_PROCESSED / "sx5e_dividend_points.csv"
BASKET_PROCESSED_FILE = DATA_PROCESSED / "basket_closes.csv"
BASKET_COLUMNS = ("date", "ticker", "close", "source")
BASKET_SOURCES = ("yahoo", "yahoo_chart_json")
BASKET_BUILD_HINT = (
    "fetch and build it with `uv run python scripts/fetch_data.py fetch --source yahoo` "
    "then `uv run python scripts/fetch_data.py build --series basket`"
)

SPLICE_TOLERANCE = 5e-4  # 0.05%
HISTORY_COLUMNS = ("date", "close", "source")
HISTORY_SOURCES = ("stoxx_file", "stoxx_3m", "yahoo")
INDEX_DECIMALS = 2
DECREMENT_RATE = 0.05  # per year, EURO iSTOXX 50 Decrement 5%
DECREMENT_YEAR_DAYS = 365.0
MAX_CHAIN_GAP_DAYS = 10  # calendar days
MAX_DAILY_DIVIDEND_SHARE = 0.05  # of the previous close


# Calendar
def easter_sunday(year: int) -> date:
    """Gregorian Easter Sunday (Meeus algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7  # "L" of the algorithm
    m = (a + 11 * h + 22 * ell) // 451
    month, day = divmod(h + ell - 7 * m + 114, 31)
    return date(year, month, day + 1)


def target_closing_days(years: range | list[int]) -> pd.DatetimeIndex:
    """TARGET closing days: 1 Jan, Good Friday, Easter Monday, 1 May, 25 Dec, 26 Dec."""
    days: list[date] = []
    for y in years:
        easter = easter_sunday(y)
        days += [
            date(y, 1, 1),
            easter - timedelta(days=2),
            easter + timedelta(days=1),
            date(y, 5, 1),
            date(y, 12, 25),
            date(y, 12, 26),
        ]
    return pd.DatetimeIndex(pd.to_datetime(days))


def six_extra_holiday(d: pd.Timestamp) -> str:
    """Name of the SIX (Zurich) holiday, beyond the TARGET days, that falls on `d`, or 'other'."""
    easter = pd.Timestamp(easter_sunday(d.year))
    named = {
        (1, 2): "2 Jan",
        (8, 1): "1 Aug",
        (12, 24): "24 Dec",
        (12, 31): "31 Dec",
    }
    if (d.month, d.day) in named:
        return named[(d.month, d.day)]
    if d == easter + pd.Timedelta(days=39):
        return "Ascension"
    if d == easter + pd.Timedelta(days=50):
        return "Whit Monday"
    return "other"


def _count_by(labels: list[str]) -> dict:
    return {k: labels.count(k) for k in sorted(set(labels))}


def _closing_days_of(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return target_closing_days(range(idx.year.min(), idx.year.max() + 1))


def drop_non_trading_days(raw: pd.Series) -> tuple[pd.Series, dict]:
    """Drop weekends, TARGET closing days, non-positive and repeated closes; also returns the counts."""
    s = raw.sort_index()
    n0 = len(s)
    weekend = s.index.day_of_week >= 5
    s = s[~weekend]
    holiday = s.index.isin(_closing_days_of(s.index))
    s = s[~holiday]
    nonpositive = ~(s > 0)
    s = s[~nonpositive]
    stale = (s.diff() == 0).to_numpy()
    s = s[~stale]
    counts = {
        "rows_in_file": int(n0),
        "dropped_weekend": int(weekend.sum()),
        "dropped_target_closing_day": int(holiday.sum()),
        "dropped_non_positive": int(nonpositive.sum()),
        "dropped_stale_repeat": int(stale.sum()),
        "rows_kept": int(len(s)),
    }
    return s, counts


# Raw readers
def read_stoxx_file(path: Path = STOXX_FILE, column: str = "SX5E") -> pd.Series:
    """Raw column of the STOXX history file, no calendar cleaning.

    The row format changes in the middle of the file (trailing ';' from 27.12.2001), so rows are
    split by hand: the column position comes from the header line, data rows start with dd.mm.yyyy.
    """
    pos: int | None = None
    dates: list[str] = []
    values: list[float] = []
    with open(path) as fh:
        for line in fh:
            parts = [p.strip() for p in line.rstrip("\n").split(";")]
            if pos is None and column in parts:
                pos = parts.index(column)
                continue
            if len(parts[0]) == 10 and parts[0][2] == "." and parts[0][5] == ".":
                if pos is None:
                    raise ValueError(f"{path}: data row before the header naming column {column!r}")
                dates.append(parts[0])
                values.append(float(parts[pos]))
    if pos is None:
        raise ValueError(f"{path}: column {column!r} not found")
    idx = pd.DatetimeIndex(pd.to_datetime(dates, format="%d.%m.%Y"), name="date")
    if idx.has_duplicates:
        raise ValueError(f"{path}: duplicated dates")
    return pd.Series(values, index=idx, name=column, dtype=float)


def read_yahoo_chart(path: Path, decimals: int | None = None) -> pd.Series:
    """Yahoo chart JSON -> closes indexed by the local date (exchange time zone, not UTC)."""
    result = json.loads(Path(path).read_text())["chart"]["result"][0]
    tz = ZoneInfo(result["meta"]["exchangeTimezoneName"])
    ts = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert(tz)
    close = pd.Series(result["indicators"]["quote"][0]["close"], dtype="float64")  # None -> NaN
    local_date = pd.DatetimeIndex(ts.tz_localize(None).normalize(), name="date")
    s = pd.Series(close.to_numpy(), index=local_date)
    s = s[np.isfinite(s) & (s > 0)]
    if s.index.has_duplicates:
        raise ValueError(f"{path}: two bars on the same local date")
    if decimals is not None:
        s = s.round(decimals)  # removes float32 noise from the JSON
    s = s.sort_index()
    s.attrs["exchange"] = result["meta"].get("exchangeName")
    return s


# Processed files
def _dates_str(idx: pd.DatetimeIndex, limit: int = 5) -> str:
    shown = ", ".join(d.date().isoformat() for d in idx[:limit])
    return shown + (f" and {len(idx) - limit} more" if len(idx) > limit else "")


def read_processed_history(path: Path, sources: tuple[str, ...] | None = HISTORY_SOURCES) -> pd.DataFrame:
    """`date,close,source` CSV -> DataFrame(close, source) indexed by date.

    `sources` is the set of allowed labels (None: any non-empty label). Rows on weekends or TARGET
    closing days are rejected; missing trading days are allowed.
    """
    path = Path(path)
    df = pd.read_csv(path, dtype={"date": str, "source": str}, keep_default_na=False)
    missing = [c for c in HISTORY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s) {missing}; expected header {','.join(HISTORY_COLUMNS)}")
    if len(df) == 0:
        raise ValueError(f"{path}: no data rows")
    try:
        idx = pd.DatetimeIndex(pd.to_datetime(df["date"], format="%Y-%m-%d"), name="date")
    except ValueError as exc:
        raise ValueError(f"{path}: dates must be ISO YYYY-MM-DD ({exc})") from None
    if not idx.is_monotonic_increasing:
        raise ValueError(f"{path}: dates are not sorted ascending")
    if idx.has_duplicates:
        raise ValueError(f"{path}: duplicated dates: {_dates_str(idx[idx.duplicated()])}")
    close = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
    bad = ~np.isfinite(close) | ~(close > 0)
    if bad.any():
        raise ValueError(f"{path}: missing or non-positive close on {_dates_str(idx[bad])}")
    labels = df["source"].astype(str).str.strip()
    if sources is None:
        unknown = labels[labels == ""]
    else:
        unknown = labels[~labels.isin(sources)]
    if len(unknown):
        raise ValueError(f"{path}: unknown source label(s) {sorted(set(unknown))}; allowed {list(sources) if sources else 'any non-empty'}")
    weekend = idx.day_of_week >= 5
    if weekend.any():
        raise ValueError(f"{path}: rows on weekends: {_dates_str(idx[weekend])}")
    holiday = idx.isin(_closing_days_of(idx))
    if holiday.any():
        raise ValueError(f"{path}: rows on TARGET closing days: {_dates_str(idx[holiday])}")
    return pd.DataFrame({"close": close, "source": labels.to_numpy()}, index=idx)


def _series_of(frame: pd.DataFrame, name: str, path: Path) -> pd.Series:
    s = pd.Series(frame["close"].to_numpy(), index=frame.index, name=name)
    s.attrs["history_source"] = "processed"
    s.attrs["history_file"] = str(path)
    s.attrs["source_counts"] = {k: int(v) for k, v in frame["source"].value_counts().sort_index().items()}
    return s


# Splice rules
def splice_sources(sources: list[tuple[str, pd.Series]]) -> pd.DataFrame:
    """Sources in order of authority -> DataFrame(close, source) indexed by date.

    The first source is kept whole; each later one supplies only the dates after the last date of
    everything before it. Round and clean each source before splicing.
    """
    if not sources:
        raise ValueError("splice_sources: no sources")
    frames: list[pd.DataFrame] = []
    last: pd.Timestamp | None = None
    for name, s in sources:
        s = s.sort_index()
        part = s if last is None else s[s.index > last]
        if len(part) == 0:
            continue
        frames.append(pd.DataFrame({"close": part.to_numpy(dtype=float), "source": name}, index=part.index))
        last = part.index[-1] if last is None else max(last, part.index[-1])
    if not frames:
        raise ValueError("splice_sources: every source is empty")
    out = pd.concat(frames)
    out.index.name = "date"
    return out


def tail_calendar_gaps(tail: pd.Series) -> pd.DatetimeIndex:
    """Weekdays inside the span of `tail` that it lacks and that are not TARGET closing days."""
    if len(tail) == 0:
        return pd.DatetimeIndex([])
    weekdays = pd.bdate_range(tail.index[0], tail.index[-1])
    return weekdays.difference(tail.index).difference(_closing_days_of(weekdays))


def overlap_validation(
    primary: pd.Series,
    secondary: pd.Series,
    primary_name: str = "stoxx",
    secondary_name: str = "yahoo",
    tolerance: float = SPLICE_TOLERANCE,
) -> dict:
    """Agreement of two sorted, non-empty sources on their common dates; keys carry the source names."""
    p, s = primary_name, secondary_name
    last_primary = primary.index[-1]
    overlap_start = max(primary.index[0], secondary.index[0])
    common = primary.index.intersection(secondary.index)
    rel = (primary[common] / secondary[common] - 1.0).abs()
    in_overlap = (primary.index >= overlap_start) & (primary.index <= min(last_primary, secondary.index[-1]))
    primary_only = primary.index[in_overlap].difference(secondary.index)
    secondary_only = secondary.index[(secondary.index >= overlap_start) & (secondary.index <= last_primary)].difference(primary.index)
    tail = secondary[secondary.index > last_primary]
    join_return = float(tail.iloc[0] / primary.iloc[-1] - 1.0) if len(tail) else float("nan")
    has_overlap = len(common) > 0
    last_year = rel[rel.index > rel.index[-1] - pd.Timedelta(days=365)] if has_overlap else rel
    return {
        f"{p}_first_date": primary.index[0].date().isoformat(),
        f"{p}_last_date": last_primary.date().isoformat(),
        f"{s}_first_date": secondary.index[0].date().isoformat(),
        f"{s}_last_date": secondary.index[-1].date().isoformat(),
        "overlap_first_date": common[0].date().isoformat() if has_overlap else None,
        "overlap_last_date": common[-1].date().isoformat() if has_overlap else None,
        "n_common_days": int(len(common)),
        "max_relative_difference": float(rel.max()) if has_overlap else float("nan"),
        "date_of_max_relative_difference": rel.idxmax().date().isoformat() if has_overlap else None,
        "tolerance": tolerance,
        "n_days_above_tolerance": int((rel > tolerance).sum()),
        "dates_above_tolerance": [d.date().isoformat() for d in rel.index[rel > tolerance]],
        "median_relative_difference": float(rel.median()) if has_overlap else float("nan"),
        "max_relative_difference_last_365_days_of_overlap": float(last_year.max()) if has_overlap else float("nan"),
        "n_days_above_tolerance_last_365_days_of_overlap": int((last_year > tolerance).sum()),
        f"n_{p}_only_days_in_overlap": int(len(primary_only)),
        f"n_{s}_only_days_in_overlap": int(len(secondary_only)),
        f"join_return_last_{p}_to_first_{s}": join_return,
        f"{p}_only_days_in_overlap_by_holiday": _count_by([six_extra_holiday(d) for d in primary_only]),
    }


# SX5E
def build_sx5e_history(stoxx_path: Path = STOXX_FILE, yahoo_path: Path = SX5E_YAHOO_FILE) -> tuple[pd.Series, dict]:
    """Spliced SX5E closes from the raw files, and the validation of the splice on the overlap.

    Yahoo closes are rounded to two decimals (float32 noise); the STOXX file wins on the overlap.
    """
    stoxx, calendar_counts = drop_non_trading_days(read_stoxx_file(stoxx_path))
    yahoo = read_yahoo_chart(yahoo_path, decimals=INDEX_DECIMALS)
    frame = splice_sources([("stoxx_file", stoxx), ("yahoo", yahoo)])
    spliced = pd.Series(frame["close"].to_numpy(), index=frame.index, name="SX5E")
    spliced.attrs["history_source"] = "raw"
    tail = yahoo[yahoo.index > stoxx.index[-1]]
    # Weekdays absent from the Yahoo-sourced tail that are not TARGET closing days: possible
    # Eurex/Xetra sessions missing because Yahoo follows the SIX (Zurich) calendar.
    tail_gaps = tail_calendar_gaps(tail)
    validation = {
        "yahoo_exchange": yahoo.attrs.get("exchange"),
        "yahoo_tail_weekdays_missing_not_target_holiday": [d.date().isoformat() for d in tail_gaps],
        "yahoo_tail_missing_by_holiday": _count_by([six_extra_holiday(d) for d in tail_gaps]),
        **overlap_validation(stoxx, yahoo, "stoxx", "yahoo", SPLICE_TOLERANCE),
        "n_yahoo_tail_weekdays_missing_not_target_holiday": int(len(tail_gaps)),
        "n_yahoo_tail_days": int(len(tail)),
        "stoxx_calendar_cleaning": calendar_counts,
        "n_days_spliced": int(len(spliced)),
    }
    return spliced, validation


def load_sx5e_history(
    processed_path: Path = SX5E_PROCESSED_FILE, stoxx_path: Path = STOXX_FILE, yahoo_path: Path = SX5E_YAHOO_FILE
) -> pd.Series:
    """Daily SX5E closes: the processed CSV when present, else the raw-file splice.

    `attrs["history_source"]` is "processed" or "raw".
    """
    processed_path = Path(processed_path)
    if processed_path.exists():
        return _series_of(read_processed_history(processed_path, HISTORY_SOURCES), "SX5E", processed_path)
    return build_sx5e_history(stoxx_path, yahoo_path)[0]


def load_sx5t_history(processed_path: Path = SX5T_PROCESSED_FILE) -> pd.Series:
    """Daily SX5T closes from the processed CSV (gaps allowed, no raw fallback)."""
    processed_path = Path(processed_path)
    if not processed_path.exists():
        raise FileNotFoundError(f"{processed_path} not found: SX5T has no raw file in this repository, run the data refresh (autocall.data)")
    return _series_of(read_processed_history(processed_path, sources=None), "SX5T", processed_path)


def sx5e_splice_validation() -> dict:
    return build_sx5e_history()[1]


# Gross return and decrement index
def read_dividend_points(path: Path = SX5E_DIVIDEND_POINTS_FILE) -> pd.Series:
    """`date,dividend_points` CSV -> cumulative EURO STOXX 50 distribution points (index points).

    The series is cumulative since its base date (0.00, never reset): the dividend of a day is the
    increase over the previous row.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: the dividend points have no raw fallback, run the data refresh (autocall.data)")
    df = pd.read_csv(path, dtype={"date": str}, keep_default_na=False)
    if list(df.columns) != ["date", "dividend_points"]:
        raise ValueError(f"{path}: expected header date,dividend_points, got {','.join(df.columns)}")
    if len(df) == 0:
        raise ValueError(f"{path}: no data rows")
    try:
        idx = pd.DatetimeIndex(pd.to_datetime(df["date"], format="%Y-%m-%d"), name="date")
    except ValueError as exc:
        raise ValueError(f"{path}: dates must be ISO YYYY-MM-DD ({exc})") from None
    if not idx.is_monotonic_increasing:
        raise ValueError(f"{path}: dates are not sorted ascending")
    if idx.has_duplicates:
        raise ValueError(f"{path}: duplicated dates: {_dates_str(idx[idx.duplicated()])}")
    pts = pd.to_numeric(df["dividend_points"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(pts).all():
        raise ValueError(f"{path}: missing or non-numeric dividend points on {_dates_str(idx[~np.isfinite(pts)])}")
    if pts[0] != 0.0:
        raise ValueError(f"{path}: the cumulative series must start at its base value 0.00, the first row ({idx[0].date()}) is {pts[0]}")
    if (np.diff(pts) < 0.0).any():
        raise ValueError(f"{path}: cumulative dividend points decrease on {_dates_str(idx[1:][np.diff(pts) < 0.0])}")
    return pd.Series(pts, index=idx, name="dividend_points")


def dividend_coverage(points: pd.Series, trading_dates: pd.DatetimeIndex) -> dict:
    """Coverage of the distribution points over the trading dates on or after the first row.

    A date inside the span with no row would lump its dividends into the next row; rows on non-trading
    dates are counted apart and credited to the next trading date.
    """
    dates = pd.DatetimeIndex(trading_dates)
    wanted = dates[dates >= points.index[0]]
    inside = wanted[wanted <= points.index[-1]]
    without_row = inside.difference(points.index)
    after_last = wanted[wanted > points.index[-1]]
    increments = points.diff().dropna()
    return {
        "first_row": points.index[0].date().isoformat(),
        "last_row": points.index[-1].date().isoformat(),
        "n_rows": int(len(points)),
        "base_value": float(points.iloc[0]),
        "n_trading_dates_in_span": int(len(inside)),
        "trading_dates_without_row": [d.date().isoformat() for d in without_row],
        "trading_dates_after_last_row": [d.date().isoformat() for d in after_last],
        "n_rows_not_on_trading_dates": int(len(points.index.difference(dates))),
        "total_points": float(points.iloc[-1]),
        "max_daily_increment_points": float(increments.max()) if len(increments) else 0.0,
        "n_days_with_a_dividend": int((increments > 0.0).sum()),
    }


def load_sx5e_gross_return_history(
    sx5e: pd.Series | None = None,
    sx5t: pd.Series | None = None,
    dividend_points: pd.Series | None = None,
    last_date=None,
) -> pd.Series:
    """Chained gross-return series of the EURO STOXX 50 (index points).

    SX5T (net return) before the first dividend row (2015-12-18), then GR_t = GR_{t-1} (S_t + d_t) / S_{t-1}, d_t the
    day's increase of the cumulative points, anchored on the last SX5T close; nothing is interpolated.
    `attrs["chain_check"]` is the growth of the chain against the official net index over the SX5T window after the gap.
    """
    sx5e = load_sx5e_history() if sx5e is None else sx5e
    sx5t = load_sx5t_history() if sx5t is None else sx5t
    points = read_dividend_points() if dividend_points is None else dividend_points
    first_gross = points.index[0]
    net = sx5t[sx5t.index < first_gross]
    if len(net) == 0:
        raise ValueError(f"no SX5T close before the first dividend row {first_gross.date()}: the net segment of the chain is empty")
    last_net = net.index[-1]
    if last_net not in sx5e.index:
        raise ValueError(f"the SX5E price index has no close on {last_net.date()}, the last SX5T date before the switch: the gross segment cannot be anchored")
    end = min(sx5e.index[-1], points.index[-1], pd.Timestamp(last_date) if last_date is not None else sx5e.index[-1])
    n_rows_after_end = int((points.index > end).sum())
    points = points[points.index <= end]
    coverage = {**dividend_coverage(points, sx5e.index[sx5e.index <= end]), "n_rows_after_chain_end_ignored": n_rows_after_end}
    if coverage["trading_dates_without_row"]:
        raise ValueError(f"the dividend points lack a row on {len(coverage['trading_dates_without_row'])} SX5E trading dates, from {coverage['trading_dates_without_row'][0]}")
    price = sx5e[(sx5e.index >= first_gross) & (sx5e.index <= end)]
    if len(price) == 0:
        raise ValueError(f"no SX5E close between {first_gross.date()} and {end.date()}: the gross segment is empty")
    cum = points.reindex(points.index.union(price.index)).ffill().reindex(price.index)  # a holiday row is credited to the next trading date
    daily = cum.diff().fillna(0.0).to_numpy()  # the first row is the base: no dividend is known for that day
    previous = np.concatenate([[float(sx5e.loc[last_net])], price.to_numpy()[:-1]])
    share = daily / previous
    if (share > MAX_DAILY_DIVIDEND_SHARE).any():
        bad = price.index[share > MAX_DAILY_DIVIDEND_SHARE]
        raise ValueError(f"daily dividend above {MAX_DAILY_DIVIDEND_SHARE:.0%} of the previous close on {_dates_str(bad)}: implausible, the file is not used")
    growth = (price.to_numpy() + daily) / previous
    gross = float(net.iloc[-1]) * np.cumprod(growth)
    chain = pd.concat([net, pd.Series(gross, index=price.index)])
    chain.index.name = "date"
    chain.name = "SX5E_GR"
    window = sx5t[sx5t.index > last_net].index.intersection(chain.index)
    check = None
    if len(window) >= 2:
        a, b = window[0], window[-1]
        net_growth = float(sx5t.loc[b] / sx5t.loc[a])
        gross_growth = float(chain.loc[b] / chain.loc[a])
        price_growth = float(sx5e.loc[b] / sx5e.loc[a]) if a in sx5e.index and b in sx5e.index else None
        cum_a, cum_b = (float(points.reindex(points.index.union([d])).ffill().loc[d]) for d in (a, b))
        check = {
            "window": [a.date().isoformat(), b.date().isoformat()],
            "n_dates": int(len(window)),
            "official_net_return_growth": net_growth,
            "chained_gross_return_growth": gross_growth,
            "price_index_growth": price_growth,
            "gross_over_net_growth_minus_1": gross_growth / net_growth - 1.0,
            "dividend_points_in_window": cum_b - cum_a,
            "reading": "growth of the official rolling-file SX5T (net) against the chain (gross) over the same dates: gross at least net, the gap is the withholding tax on the dividends of that window "
            "only (a short window, few dividends: not an estimate of the annual withholding drag)",
        }
    chain.attrs.update(
        {
            "history_source": "chained",
            "net_gross_switch": {
                "last_net_date": last_net.date().isoformat(),
                "first_gross_date": price.index[0].date().isoformat(),
                "net_segment": "SX5T, net return index (after withholding tax), from the processed sx5t_history.csv",
                "gross_segment": "SX5E price index + STOXX cumulative distribution points (gross, before withholding), reinvested at the ex-date close",
                "level_continuous_at_switch": True,
                "return_basis_continuous_at_switch": False,
            },
            "dividend_coverage": coverage,
            "chain_check": check,
            "chain_end": end.date().isoformat(),
        }
    )
    return chain


def decrement_series(gross_return: pd.Series, rate: float = DECREMENT_RATE) -> pd.Series:
    """Synthetic decrement index D_t = GR_t exp(-rate t), t = calendar days since the first date / 365.

    Stand-in for EURO iSTOXX 50 Decrement 5% (ISXE50D5), whose history is licensed data. The base
    date only scales the level, the backtest reads ratios.
    """
    gr = gross_return.sort_index()
    t = (gr.index - gr.index[0]).days.to_numpy(dtype=float) / DECREMENT_YEAR_DAYS
    out = pd.Series(gr.to_numpy(dtype=float) * np.exp(-rate * t), index=gr.index, name=f"{gr.name}_decrement")
    out.attrs.update({**gross_return.attrs, "decrement_rate": float(rate), "day_count": "ACT/365: t = calendar days since the first date / 365", "base_date": gr.index[0].date().isoformat()})
    return out


def series_gaps(index: pd.DatetimeIndex, max_gap_days: int = MAX_CHAIN_GAP_DAYS) -> pd.DataFrame:
    """Consecutive dates of `index` more than `max_gap_days` calendar days apart.

    A normal market closure is under a week; the free SX5T source has a ten-year gap (2015-12-18 to
    2026-07-23), bridged by the chain above.
    """
    idx = pd.DatetimeIndex(index).sort_values()
    days = np.diff(idx.to_numpy()).astype("timedelta64[D]").astype(int)
    keep = days > max_gap_days
    return pd.DataFrame({"before": idx[:-1][keep], "after": idx[1:][keep], "calendar_days": days[keep]})


def launches_on_continuous_series(launch_dates, maturity_dates, gaps: pd.DataFrame) -> np.ndarray:
    """True for the launches whose window [launch, last scheduled observation] contains no gap of `gaps`.

    The window is the scheduled one: choosing launches by the date a note ended would select on the outcome.
    """
    launch = pd.DatetimeIndex(launch_dates).to_numpy()
    maturity = pd.DatetimeIndex(maturity_dates).to_numpy()
    ok = np.ones(len(launch), dtype=bool)
    for before, after in zip(gaps["before"].to_numpy(), gaps["after"].to_numpy()):
        ok &= ~((launch <= before) & (maturity >= after))
    return ok


# Stocks
def drop_stock_non_trading_days(raw: pd.Series) -> tuple[pd.Series, dict]:
    """Drop weekends, TARGET closing days and non-positive closes of one stock; also returns the counts."""
    s = raw.sort_index()
    weekend = s.index.day_of_week >= 5
    holiday = s.index.isin(_closing_days_of(s.index))
    nonpositive = ~(s > 0).to_numpy()
    drop = weekend | holiday | nonpositive
    counts = {
        "rows_in_file": int(len(s)),
        "dropped_weekend": int(weekend.sum()),
        "dropped_target_closing_day": int((holiday & ~weekend).sum()),
        "dropped_non_positive": int((nonpositive & ~weekend & ~holiday).sum()),
        "rows_kept": int((~drop).sum()),
    }
    return s[~drop], counts


def read_processed_basket(path: Path = BASKET_PROCESSED_FILE) -> pd.DataFrame:
    """`date,ticker,close,source` CSV -> DataFrame with those columns.

    Weekend and TARGET-closing-day bars are kept as Yahoo publishes them; the loaders drop and count them.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: the worst-of basket is read from this processed file only; {BASKET_BUILD_HINT}")
    df = pd.read_csv(path, dtype={"date": str, "ticker": str, "source": str}, keep_default_na=False)
    missing = [c for c in BASKET_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s) {missing}; expected header {','.join(BASKET_COLUMNS)}")
    if len(df) == 0:
        raise ValueError(f"{path}: no data rows")
    try:
        dates = pd.to_datetime(df["date"], format="%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"{path}: dates must be ISO YYYY-MM-DD ({exc})") from None
    tickers = df["ticker"].astype(str).str.strip()
    if (tickers == "").any():
        raise ValueError(f"{path}: empty ticker on {_dates_str(pd.DatetimeIndex(dates[tickers == '']))}")
    key = pd.DataFrame({"date": dates, "ticker": tickers})
    order = key.sort_values(["date", "ticker"], kind="mergesort").index
    if not (order == key.index).all():
        raise ValueError(f"{path}: rows are not sorted by (date, ticker)")
    dup = key.duplicated(keep=False)
    if dup.any():
        raise ValueError(f"{path}: duplicated (date, ticker): {key[dup].head(3).to_dict('records')}")
    close = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
    bad = ~np.isfinite(close) | ~(close > 0)
    if bad.any():
        raise ValueError(f"{path}: missing or non-positive close: {key[bad].head(3).to_dict('records')}")
    labels = df["source"].astype(str).str.strip()
    unknown = labels[~labels.isin(BASKET_SOURCES)]
    if len(unknown):
        raise ValueError(f"{path}: unknown source label(s) {sorted(set(unknown))}; allowed {list(BASKET_SOURCES)}")
    return pd.DataFrame({"date": dates.to_numpy(), "ticker": tickers.to_numpy(), "close": close, "source": labels.to_numpy()})


def _stock_closes(tickers: list[str], directory: Path | None, processed_path: Path) -> dict[str, pd.Series]:
    """Uncleaned closes per ticker: chart JSON from `directory` when given, else the processed file."""
    if directory is not None:
        return {t: read_yahoo_chart(Path(directory) / f"{t}.json") for t in tickers}
    frame = read_processed_basket(processed_path)
    out = {}
    for t in tickers:
        rows = frame[frame["ticker"] == t]
        if len(rows) == 0:
            held = sorted(frame["ticker"].unique())
            raise ValueError(f"{processed_path}: no rows for ticker {t!r} (file holds {held}); add it to the fetch/build and {BASKET_BUILD_HINT}")
        out[t] = pd.Series(rows["close"].to_numpy(dtype=float), index=pd.DatetimeIndex(rows["date"], name="date"))
    return out


def load_stock_history(ticker: str, directory: Path | None = None, processed_path: Path = BASKET_PROCESSED_FILE) -> pd.Series:
    """Daily close of a Yahoo-listed stock, split-adjusted, non-trading days removed."""
    s, _ = drop_stock_non_trading_days(_stock_closes([ticker], directory, processed_path)[ticker])
    s.name = ticker
    return s


def clean_basket(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Common dates of the assets, without rows where every asset repeats its previous retained close."""
    df = frame.sort_index().dropna(how="any")
    stale = (df.diff() == 0).all(axis=1).to_numpy(copy=True)
    stale[:1] = False  # first row has no previous close
    out = df[~stale]
    counts = {
        "n_common_dates": int(len(df)),
        "dropped_all_assets_unchanged": int(stale.sum()),
        "dates_dropped_all_assets_unchanged": [d.date().isoformat() for d in df.index[stale]],
        "rows_kept": int(len(out)),
    }
    return out, counts


def load_basket_history(tickers: list[str], directory: Path | None = None, processed_path: Path = BASKET_PROCESSED_FILE) -> tuple[pd.DataFrame, dict]:
    """Daily closes of a stock basket on common trading dates, plus the counts dropped per stock."""
    per_stock, counts = [], {}
    raw = _stock_closes(list(tickers), directory, processed_path)
    for t in tickers:
        s, c = drop_stock_non_trading_days(raw[t])
        s.name = t
        per_stock.append(s)
        counts[t] = c
    basket, basket_counts = clean_basket(pd.concat(per_stock, axis=1))
    return basket, {"per_stock": counts, "basket": basket_counts}
