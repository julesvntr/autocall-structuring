"""Health checks of the data sources and informational quality checks of the processed series.

- a source check returns `{"ok", "detail", "latency_s", "last_date"}` and fails when the source is unreachable, malformed
  or older than `STALE_AFTER_BUSINESS_DAYS` TARGET business days; checks never raise;
- processed-series freshness uses the stalest series of each file (each basket ticker, ECB curve, VSTOXX column);
- quality checks read `data/processed/` only and never block a refresh: `passed` is False while a flag lies within
  `QUALITY_RECENT_DAYS` calendar days of the last date. They cover VSTOXX spikes (long and short end), VSTOXX
  cross-tenor outliers, one-day SX5T / SX5E reversals and logged vendor revisions.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from autocall.analysis.config import BASKET
from autocall.backtest.history import target_closing_days
from autocall.data.store import CONTRACTS, VSTOXX_COLUMNS, Contract, read_build_checks, read_series, today_utc, utc_now
from autocall.results import DATA_PROCESSED

log = logging.getLogger(__name__)

STALE_AFTER_BUSINESS_DAYS = 10
VSTOXX_SHORT_END = ("V2TX", "V6I1", "V6I2", "V6I3")  # 30 days to 3 months
VSTOXX_LONG_END = ("V6I4", "V6I5", "V6I6", "V6I7", "V6I8")  # 6 to 24 months
# reference index per column: V6I4 for V2TX and the long end, V2TX for V6I4 and the 1-3 month sub-indices
VSTOXX_SPIKE_REFERENCE = {c: ("V2TX" if c in ("V6I1", "V6I2", "V6I3", "V6I4") else "V6I4") for c in VSTOXX_COLUMNS}
# sub-indices in tenor order (nominal tenors historical_terms.VOL_TENOR_MONTHS); V2TX is left out: it is a 30-day
# constant maturity interpolated from the front sub-indices
VSTOXX_TERM_STRUCTURE = ("V6I1", "V6I2", "V6I3", "V6I4", "V6I5", "V6I6", "V6I7", "V6I8")
VSTOXX_CROSS_TENOR_LONG_END = ("V6I4", "V6I5", "V6I6", "V6I7")  # inner tenors 6-18 months
VSTOXX_CROSS_TENOR_SHORT_END = ("V6I2", "V6I3")  # inner tenors 2-3 months
CROSS_TENOR_VOL_POINTS = 1.5  # |value - interpolation of the neighbouring tenors|, vol points
CROSS_TENOR_ISOLATION = 0.5  # a neighbour re-interpolated without the flagged tenor deviates by at most this share
QUALITY_RECENT_DAYS = 31  # calendar days
SX5T_REVERSAL_LOG_POINTS = 0.002  # ln(SX5T / SX5E) excursion that counts as a reversal
SX5T_MAX_GAP_DAYS = 7  # calendar days: dates further apart are not compared

Check = Callable[[], Mapping]


def business_days_between(start: date, end: date) -> int:
    """Number of TARGET business days in (start, end]; negative when end < start."""
    if end < start:
        return -business_days_between(end, start)
    days = pd.bdate_range(pd.Timestamp(start) + pd.Timedelta(days=1), pd.Timestamp(end))
    if len(days) == 0:
        return 0
    closing = target_closing_days(range(days.year.min(), days.year.max() + 1))
    return int(len(days.difference(closing)))


def freshness(last_date: date | None, today: date | None = None, max_business_days: int = STALE_AFTER_BUSINESS_DAYS) -> tuple[bool, str]:
    """(ok, detail) for the age of `last_date` relative to `today` (UTC calendar day by default)."""
    if last_date is None:
        return False, "no last date in payload"
    today = today or today_utc()
    age = business_days_between(last_date, today)
    if age > max_business_days:
        return False, f"last date {last_date.isoformat()} is {age} business days old (limit {max_business_days})"
    return True, f"last date {last_date.isoformat()} ({age} business days old)"


def result(ok: bool, detail: str, latency_s: float | None = None, last_date: date | None = None) -> dict:
    return {
        "ok": bool(ok),
        "detail": detail,
        "latency_s": None if latency_s is None else round(float(latency_s), 3),
        "last_date": last_date.isoformat() if isinstance(last_date, date) else last_date,
    }


def guarded(check: Check) -> dict:
    """Run one check; an exception becomes a failed result."""
    t0 = time.perf_counter()
    try:
        out = dict(check())
    except Exception as e:  # noqa: BLE001 - a health check reports, it never raises
        return result(False, f"{type(e).__name__}: {e}", time.perf_counter() - t0)
    out.setdefault("latency_s", round(time.perf_counter() - t0, 3))
    out.setdefault("last_date", None)
    out.setdefault("detail", "")
    out["ok"] = bool(out.get("ok", False))
    return out


def default_checks(today: date | None = None) -> dict[str, Check]:
    from autocall.data import ecb, eurex_api, stoxx_files, yahoo

    return {
        "eurex": lambda: eurex_api.health(today=today),
        "stoxx": lambda: stoxx_files.health(today=today),
        "yahoo": lambda: yahoo.health(today=today),
        "ecb": lambda: ecb.health(today=today),
    }


def run_health_checks(checks: Mapping[str, Check] | None = None, today: date | None = None) -> dict:
    """Run every check; returns {"ok", "checked_at", "sources": {name: result}}."""
    checks = checks if checks is not None else default_checks(today)
    sources = {name: guarded(check) for name, check in checks.items()}
    report = {
        "ok": all(r["ok"] for r in sources.values()) and bool(sources),
        "checked_at": utc_now().isoformat(timespec="seconds"),
        "stale_after_business_days": STALE_AFTER_BUSINESS_DAYS,
        "sources": sources,
    }
    for name, r in sources.items():
        log.info("health %s: %s (%s)", name, "ok" if r["ok"] else "FAIL", r["detail"])
    return report


def series_last_date(frame: pd.DataFrame, basket: Sequence[str] = BASKET) -> tuple[date, str | None]:
    """Last date of the stalest series of a processed frame, and a label naming the laggards (None on a tie).

    Series: each ticker of `basket` (tickers outside it, such as a retired symbol, are not judged), else each curve,
    else each VSTOXX column by its last value (an empty column counts as of the first date), else the whole frame.
    """
    if "ticker" in frame.columns:
        tickers = frame["ticker"].astype(str)
        held = set(tickers)
        current = [t for t in basket if t in held]
        retired = sorted(held - set(current)) if current else []
        per_ticker = (frame[tickers.isin(current)] if current else frame).groupby("ticker")["date"].max()
        laggards = sorted(per_ticker.index[per_ticker == per_ticker.min()])
        label = f"all {len(per_ticker)} tickers" if len(laggards) == len(per_ticker) else f"stalest ticker {', '.join(laggards)}"
        if retired:
            label += f" (not in the basket, not judged: {', '.join(retired)})"
        return per_ticker.min().date(), label
    if "curve" in frame.columns:
        per_series, kind = frame.groupby("curve")["date"].max(), "curve"
    else:
        columns = [c for c in VSTOXX_COLUMNS if c in frame.columns]
        if not columns:
            return frame["date"].max().date(), None
        per_series = pd.Series({c: frame.loc[frame[c].notna(), "date"].max() for c in columns}).fillna(frame["date"].min())
        kind = "column"
    laggards = sorted(str(s) for s in per_series.index[per_series == per_series.min()])
    label = None if len(laggards) == len(per_series) else f"stalest {kind} {', '.join(laggards)}"
    return pd.Timestamp(per_series.min()).date(), label


def series_freshness(path: Path, contract: Contract | None = None, today: date | None = None, max_business_days: int = STALE_AFTER_BUSINESS_DAYS) -> dict:
    """{"ok", "detail", "last_date", "rows"} of one processed CSV (`series_last_date` rule); never raises."""
    path = Path(path)
    if not path.exists():
        return {"ok": False, "detail": "missing", "last_date": None, "rows": 0}
    try:
        frame = read_series(path, contract)
        last, label = series_last_date(frame)
    except Exception as e:  # noqa: BLE001 - a health check reports, it never raises
        return {"ok": False, "detail": f"unreadable: {type(e).__name__}: {e}", "last_date": None, "rows": 0}
    ok, detail = freshness(last, today, max_business_days)
    return {"ok": ok, "detail": f"{len(frame)} rows, " + (f"{label}: " if label else "") + detail, "last_date": last.isoformat(), "rows": int(len(frame))}


def processed_series_freshness(processed: Path = DATA_PROCESSED, today: date | None = None) -> dict[str, dict]:
    """`series_freshness` of every processed CSV of `store.CONTRACTS`."""
    return {name: series_freshness(Path(processed) / f"{name}.csv", contract, today) for name, contract in CONTRACTS.items()}


def format_table(report: Mapping) -> str:
    rows = [("source", "ok", "last_date", "latency_s", "detail")]
    for name, r in report["sources"].items():
        rows.append((name, "ok" if r["ok"] else "FAIL", str(r.get("last_date")), str(r.get("latency_s")), str(r.get("detail"))))
    widths = [max(len(r[i]) for r in rows) for i in range(4)]
    lines = ["  ".join(r[i].ljust(widths[i]) for i in range(4)) + "  " + r[4] for r in rows]
    lines.append(f"overall: {'ok' if report['ok'] else 'FAIL'} (checked {report['checked_at']})")
    return "\n".join(lines)


# Data quality
def _spikes_against(x: pd.Series, ref: pd.Series, ref_name: str, tol: float, ref_tol: float) -> np.ndarray:
    """`historical_terms.flag_vol_spikes` of `x` screened against `ref`.

    flag_vol_spikes reads its reference from VOL_SPIKE_REFERENCE, so `x` is passed under a column name whose
    reference is `ref_name`. `x` and `ref` share a sorted, unique index.
    """
    from autocall.analysis.historical_terms import VOL_SPIKE_REFERENCE, flag_vol_spikes  # lazy: heavy, and imports autocall.data

    alias = next((k for k, v in VOL_SPIKE_REFERENCE.items() if v == ref_name and k != ref_name), None)
    if alias is None:
        raise ValueError(f"{ref_name!r} is not a reference index of historical_terms.VOL_SPIKE_REFERENCE")
    frame = pd.DataFrame({alias: x.to_numpy(dtype=float), ref_name: ref.to_numpy(dtype=float)}, index=x.index)
    return flag_vol_spikes(frame, (alias,), tol, ref_tol)[alias].to_numpy(dtype=bool)


def vstoxx_spike_flags(vstoxx: pd.DataFrame, tol: float | None = None, ref_tol: float | None = None) -> pd.DataFrame:
    """Suspected bad prints of the VSTOXX columns (vol points), one row per (date, column).

    `historical_terms.flag_vol_spikes` against VSTOXX_SPIKE_REFERENCE, non-positive values unpublished. `kind`: "one_day",
    "two_day_run" (longer runs are left to the cross-tenor check) or "suspect_unconfirmed" (last date, reversion assumed).
    """
    from autocall.analysis.historical_terms import MAX_ONE_DAY_SPIKE_VOL_POINTS, MAX_REFERENCE_MOVE_VOL_POINTS

    tol = MAX_ONE_DAY_SPIKE_VOL_POINTS if tol is None else tol
    ref_tol = MAX_REFERENCE_MOVE_VOL_POINTS if ref_tol is None else ref_tol
    frame = vstoxx.sort_index()
    if frame.index.has_duplicates:
        raise ValueError("vstoxx frame has duplicated dates")
    columns = ["date", "column", "kind", "value", "previous", "next", "reference", "reference_value"]
    rows: list[dict] = []
    n = len(frame)
    for col in (c for c in VSTOXX_COLUMNS if c in frame.columns):
        ref_name = VSTOXX_SPIKE_REFERENCE[col]
        if ref_name not in frame.columns or n < 2:
            continue
        x = frame[col].astype(float).where(lambda s: s > 0.0)
        ref = frame[ref_name].astype(float)
        prev = x.ffill().shift(1).to_numpy()
        nxt = x.bfill().shift(-1).to_numpy()
        one_day = _spikes_against(x, ref, ref_name, tol, ref_tol)
        # two-day runs, masked by the rank k of each published value (not by row): rank k = r (mod 3) is tested
        # with rank k + 1 hidden (first of a pair), rank k + 1 with rank k hidden (second). A row-based mask
        # could hide the value after the pair when unpublished rows follow it.
        published = x.notna().to_numpy()
        rank = np.cumsum(published) - 1
        first, second = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        for r in range(3):
            f = _spikes_against(x.mask(published & (rank % 3 == (r + 1) % 3)), ref, ref_name, tol, ref_tol)
            s = _spikes_against(x.mask(published & (rank % 3 == r)), ref, ref_name, tol, ref_tol)
            first |= f & published & (rank % 3 == r)
            second |= s & published & (rank % 3 == (r + 1) % 3)
        xv = x.to_numpy()
        rows_pub = np.flatnonzero(published)
        a, b = rows_pub[:-1], rows_pub[1:]  # consecutive published values
        pair = first[a] & second[b] & (np.sign(xv[a] - prev[a]) == np.sign(xv[b] - nxt[b]))
        run = np.zeros(n, dtype=bool)
        before, after = prev.copy(), nxt.copy()
        for i, j in zip(a[pair], b[pair]):
            run[i] = run[j] = True
            before[j], after[i] = prev[i], nxt[j]
        # latest date: a synthetic next print equal to the previous published value (assumed reversion)
        ext_index = frame.index.append(pd.DatetimeIndex([frame.index[-1] + pd.Timedelta(days=1)]))
        x_ext = pd.Series(np.append(x.to_numpy(), prev[-1]), index=ext_index)
        ref_ext = pd.Series(np.append(ref.to_numpy(), ref.to_numpy()[-1]), index=ext_index)
        suspect = np.zeros(n, dtype=bool)
        suspect[-1] = _spikes_against(x_ext, ref_ext, ref_name, tol, ref_tol)[n - 1] and not (one_day[-1] or run[-1])
        for i in np.flatnonzero(one_day | run | suspect):
            kind = "two_day_run" if run[i] else ("one_day" if one_day[i] else "suspect_unconfirmed")
            rows.append(
                {
                    "date": frame.index[i],
                    "column": col,
                    "kind": kind,
                    "value": float(x.iloc[i]),
                    "previous": float(before[i]),
                    "next": float(after[i]) if kind != "suspect_unconfirmed" else float("nan"),
                    "reference": ref_name,
                    "reference_value": float(ref.iloc[i]),
                }
            )
    out = pd.DataFrame(rows, columns=columns)
    if len(out):
        order = {c: k for k, c in enumerate(VSTOXX_COLUMNS)}
        out = out.sort_values(["date", "column"], key=lambda s: s.map(order) if s.name == "column" else s, kind="mergesort")
    return out.reset_index(drop=True)


def _nearest_published(published: np.ndarray, side: int) -> np.ndarray:
    """(m, n) index of the nearest published column below (side -1) or above (side +1) each column, per row; -1 when none."""
    n, m = published.shape
    out = np.full((m, n), -1, dtype=int)
    last = np.full(n, -1, dtype=int)
    for k in range(m) if side < 0 else range(m - 1, -1, -1):
        out[k] = last
        last = np.where(published[:, k], k, last)
    return out


def _total_variance_interpolation(vols: np.ndarray, tenors: np.ndarray, lo: np.ndarray, hi: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Vol (points) at column `at` interpolated linearly in total variance sigma^2 T between columns `lo` and `hi`, per row.

    `lo` < `at` < `hi` are per-row column indices of `vols` (n, m), `tenors` the m tenors in years;
    NaN where an index is -1, a vol is missing or the interpolated variance is not positive.
    """
    rows = np.arange(vols.shape[0])
    ok = (lo >= 0) & (hi >= 0) & (at >= 0)
    lo_, hi_, at_ = (np.where(ok, a, 0) for a in (lo, hi, at))
    t_lo, t_hi, t = tenors[lo_], tenors[hi_], tenors[at_]
    w_lo = (vols[rows, lo_] / 100.0) ** 2 * t_lo
    w_hi = (vols[rows, hi_] / 100.0) ** 2 * t_hi
    with np.errstate(invalid="ignore", divide="ignore"):
        w = w_lo + (w_hi - w_lo) * (t - t_lo) / (t_hi - t_lo)
        out = 100.0 * np.sqrt(np.where(w > 0.0, w, np.nan) / t)
    return np.where(ok, out, np.nan)


def vstoxx_cross_tenor_flags(vstoxx: pd.DataFrame, tol: float = CROSS_TENOR_VOL_POINTS, isolation: float = CROSS_TENOR_ISOLATION) -> pd.DataFrame:
    """Sub-indices out of line with their neighbouring tenors on the same date (vol points), one row per (date, column).

    Inner sub-indices only (V6I2..V6I7). The value is compared with the interpolation of w = (sigma / 100)^2 T, linear in
    T between the nearest published tenors (nominal), and flagged when |deviation| > `tol` and each neighbour,
    re-interpolated without it, deviates by at most `isolation` x |deviation|, since one wrong tenor also shifts the
    interpolation of its neighbours. `tol` is absolute, so steep crisis curves flag more; two adjacent wrong tenors usually
    go unflagged.
    """
    from autocall.analysis.historical_terms import VOL_TENOR_MONTHS  # lazy: heavy, and imports autocall.data

    columns = ["date", "column", "kind", "value", "interpolated", "deviation", "lower", "upper", "lower_value", "upper_value"]
    frame = vstoxx.sort_index()
    if frame.index.has_duplicates:
        raise ValueError("vstoxx frame has duplicated dates")
    cols = [c for c in VSTOXX_TERM_STRUCTURE if c in frame.columns]
    if len(cols) < 3 or len(frame) == 0:
        return pd.DataFrame(columns=columns)
    raw = frame[cols].to_numpy(dtype=float)
    vols = np.where(raw > 0.0, raw, np.nan)
    tenors = np.array([VOL_TENOR_MONTHS[c] / 12.0 for c in cols])
    n = len(frame)
    rows_n = np.arange(n)
    published = np.isfinite(vols)
    below, above = _nearest_published(published, -1), _nearest_published(published, +1)
    rows: list[dict] = []
    for i, col in enumerate(cols):
        lo, hi = below[i], above[i]
        interpolated = _total_variance_interpolation(vols, tenors, lo, hi, np.full(n, i))
        deviation = vols[:, i] - interpolated
        bound = isolation * np.abs(deviation)
        lo_, hi_ = np.where(lo >= 0, lo, 0), np.where(hi >= 0, hi, 0)
        # lower neighbour re-interpolated without column i, between its own lower neighbour and the upper one of i (and symmetrically)
        far_lo = np.where(lo >= 0, below[lo_, rows_n], -1)
        far_hi = np.where(hi >= 0, above[hi_, rows_n], -1)
        res_lo = vols[rows_n, lo_] - _total_variance_interpolation(vols, tenors, far_lo, hi, lo)
        res_hi = vols[rows_n, hi_] - _total_variance_interpolation(vols, tenors, lo, far_hi, hi)
        isolated = np.ones(n, dtype=bool)
        for res in (res_lo, res_hi):  # no far tenor: no evidence against isolation on that side
            isolated &= ~np.isfinite(res) | (np.abs(res) <= bound)
        with np.errstate(invalid="ignore"):
            flag = published[:, i] & np.isfinite(deviation) & (np.abs(deviation) > tol) & isolated
        for r in np.flatnonzero(flag):
            rows.append(
                {
                    "date": frame.index[r],
                    "column": col,
                    "kind": "low" if deviation[r] < 0 else "high",
                    "value": float(vols[r, i]),
                    "interpolated": float(interpolated[r]),
                    "deviation": float(deviation[r]),
                    "lower": cols[lo[r]],
                    "upper": cols[hi[r]],
                    "lower_value": float(vols[r, lo[r]]),
                    "upper_value": float(vols[r, hi[r]]),
                }
            )
    out = pd.DataFrame(rows, columns=columns)
    if len(out):
        order = {c: k for k, c in enumerate(VSTOXX_TERM_STRUCTURE)}
        out = out.sort_values(["date", "column"], key=lambda s: s.map(order) if s.name == "column" else s, kind="mergesort")
    return out.reset_index(drop=True)


def cross_tenor_episodes(flags: pd.DataFrame, vstoxx: pd.DataFrame) -> pd.DataFrame:
    """Runs of `vstoxx_cross_tenor_flags`: one column and kind on consecutive published dates of that column.

    A published unflagged date or a change of kind ends a run; unpublished dates do not.
    Columns: column, kind, first, last, n_dates, max_abs_deviation.
    """
    columns = ["column", "kind", "first", "last", "n_dates", "max_abs_deviation"]
    rows: list[dict] = []
    for col in (c for c in VSTOXX_TERM_STRUCTURE if c in set(flags["column"])):
        f = flags[flags["column"] == col].sort_values("date")
        published = vstoxx.index[vstoxx[col].astype(float).to_numpy() > 0.0].sort_values()
        pos = published.get_indexer(pd.DatetimeIndex(f["date"]))
        kinds = f["kind"].to_numpy()
        start = np.ones(len(f), dtype=bool)
        start[1:] = (np.diff(pos) != 1) | (kinds[1:] != kinds[:-1])
        run = np.cumsum(start)
        for _, g in f.groupby(run, sort=True):
            rows.append(
                {
                    "column": col,
                    "kind": g["kind"].iloc[0],
                    "first": g["date"].iloc[0],
                    "last": g["date"].iloc[-1],
                    "n_dates": int(len(g)),
                    "max_abs_deviation": float(g["deviation"].abs().max()),
                }
            )
    out = pd.DataFrame(rows, columns=columns)
    return out.sort_values(["first", "column"], kind="mergesort").reset_index(drop=True) if len(out) else out


def sx5t_sx5e_reversals(
    sx5e: pd.Series, sx5t: pd.Series, tol: float = SX5T_REVERSAL_LOG_POINTS, max_gap_days: int = SX5T_MAX_GAP_DAYS
) -> pd.DataFrame:
    """One-day excursions of y = ln(SX5T / SX5E) that reverse on the next common date (closes indexed by date).

    y only rises apart from close-time noise, so a value off both neighbours by more than `tol` (log points) in the same
    direction is a bad print of one close. Common dates more than `max_gap_days` apart are not compared.
    """
    columns = ["date", "direction", "move", "reversal", "previous_date", "next_date", "sx5e", "sx5t"]
    common = sx5e.index.intersection(sx5t.index).sort_values()
    if len(common) < 3:
        return pd.DataFrame(columns=columns)
    e, t = sx5e[common].astype(float), sx5t[common].astype(float)
    y = np.log(t / e)
    dates = pd.Series(common, index=common)
    gap_before = (dates - dates.shift(1)).dt.days
    gap_after = (dates.shift(-1) - dates).dt.days
    a, b = y - y.shift(1), y.shift(-1) - y
    near = (gap_before <= max_gap_days) & (gap_after <= max_gap_days)
    flag = near & (a.abs() > tol) & (b.abs() > tol) & (np.sign(a) == -np.sign(b))
    idx = np.flatnonzero(flag.to_numpy())
    out = pd.DataFrame(
        {
            "date": common[idx],
            "direction": np.where(a.to_numpy()[idx] > 0, "up", "down"),
            "move": a.to_numpy()[idx],
            "reversal": b.to_numpy()[idx],
            "previous_date": common[idx - 1],
            "next_date": common[idx + 1],
            "sx5e": e.to_numpy()[idx],
            "sx5t": t.to_numpy()[idx],
        },
        columns=columns,
    )
    return out.reset_index(drop=True)


def _records(frame: pd.DataFrame, digits: int = 6) -> list[dict]:
    """JSON-ready records: ISO dates, rounded floats, None for NaN."""
    out = []
    for rec in frame.to_dict("records"):
        clean = {}
        for k, v in rec.items():
            if isinstance(v, pd.Timestamp):
                clean[k] = v.date().isoformat()
            elif isinstance(v, float):
                clean[k] = None if not np.isfinite(v) else round(v, digits)
            else:
                clean[k] = v
        out.append(clean)
    return out


def spikes_contradicted_by_cross_tenor(spikes: pd.DataFrame, cross: pd.DataFrame, vstoxx: pd.DataFrame) -> np.ndarray:
    """Per row of `spikes`: True when the cross-tenor flags `cross` of the same frame contradict it.

    Contradicted: an inner tenor, not flagged by the cross-tenor check on the spike's date but flagged on the previous
    or next published date. The spike screen then most likely compared a good value with bad neighbours.
    """
    out = np.zeros(len(spikes), dtype=bool)
    if len(spikes) == 0 or len(cross) == 0:
        return out
    tested = set(VSTOXX_TERM_STRUCTURE[1:-1])
    flagged = set(zip(pd.to_datetime(cross["date"]), cross["column"]))
    frame = vstoxx.sort_index()
    for k, (d, col) in enumerate(zip(pd.to_datetime(spikes["date"]), spikes["column"])):
        if col not in tested or col not in frame.columns or (d, col) in flagged:
            continue
        dates = frame.index[frame[col].astype(float).to_numpy() > 0.0]
        pos = dates.searchsorted(d)
        neighbours = ([dates[pos - 1]] if pos > 0 else []) + ([dates[pos + 1]] if pos + 1 < len(dates) and dates[pos] == d else [])
        out[k] = any((n, col) in flagged for n in neighbours)
    return out


def _quality_entry(flags: pd.DataFrame, last_date: date, recent_days: int, details: bool, label: str, extra: dict) -> dict:
    """Check entry: passed when no flag lies within `recent_days` calendar days of `last_date`."""
    recent = flags[flags["date"] >= pd.Timestamp(last_date) - pd.Timedelta(days=recent_days)] if len(flags) else flags
    shown = "; ".join(f"{r['date']} {r.get('column', r.get('direction', ''))} {r.get('kind', '')}".rstrip() for r in _records(recent))
    detail = f"{len(flags)} {label} over the whole history to {last_date.isoformat()}" + (
        f"; last {recent_days} days: {shown}" if len(recent) else f"; none in the last {recent_days} days"
    )
    entry = {
        "passed": len(recent) == 0,
        "recent_days": recent_days,
        "informational": True,
        "detail": detail,
        "last_date": last_date.isoformat(),
        "n_flags": int(len(flags)),
        **extra,
        "recent": _records(recent),
    }
    if details:
        entry["flags"] = _records(flags)
    return entry


def vstoxx_quality(
    processed: Path = DATA_PROCESSED,
    recent_days: int = QUALITY_RECENT_DAYS,
    details: bool = False,
    today: date | None = None,
    columns: tuple[str, ...] = VSTOXX_LONG_END,
) -> dict:
    """Check entry over the `columns` of `vstoxx_term_structure.csv`; `today` is unused (the window ends at the last date)."""
    frame = read_series(Path(processed) / "vstoxx_term_structure.csv")
    v = frame.set_index(pd.DatetimeIndex(frame["date"], name="date")).drop(columns="date")
    flags = vstoxx_spike_flags(v)
    flags = flags[flags["column"].isin(columns)].reset_index(drop=True)
    flags["contradicted_by_cross_tenor"] = spikes_contradicted_by_cross_tenor(flags, vstoxx_cross_tenor_flags(v), v)
    by_column = {c: {k: int(n) for k, n in g["kind"].value_counts().sort_index().items()} for c, g in flags.groupby("column", sort=False)}
    suspect = flags[flags["kind"] == "suspect_unconfirmed"]
    contradicted = flags[flags["contradicted_by_cross_tenor"]]
    label = f"suspected VSTOXX bad prints ({', '.join(columns)})"
    extra = {
        "columns": list(columns),
        "reference": {c: VSTOXX_SPIKE_REFERENCE[c] for c in columns},
        "by_column": by_column,
        "suspect_unconfirmed": _records(suspect),
        "n_contradicted_by_cross_tenor": int(len(contradicted)),
    }
    entry = _quality_entry(flags, v.index[-1].date(), recent_days, details, label, extra)
    if len(suspect):
        entry["detail"] += f"; latest date suspect, unconfirmed: {', '.join(suspect['column'])}"
    since = pd.Timestamp(v.index[-1]) - pd.Timedelta(days=recent_days)
    recent_contradicted = contradicted[contradicted["date"] >= since]
    if len(recent_contradicted):
        entry["detail"] += (
            "; contradicted by vstoxx_cross_tenor (in line with the neighbouring tenors on their date, the prints they were "
            "compared with out of line, so most likely good values next to bad ones): "
            + ", ".join(f"{c} {pd.Timestamp(d).date().isoformat()}" for d, c in zip(recent_contradicted["date"], recent_contradicted["column"]))
        )
    return entry


def vstoxx_short_end_quality(processed: Path = DATA_PROCESSED, recent_days: int = QUALITY_RECENT_DAYS, details: bool = False, today: date | None = None) -> dict:
    """`vstoxx_quality` on V2TX and V6I1..V6I3, apart because the 1-month sub-index jumps around option expiries."""
    return vstoxx_quality(processed, recent_days, details, today, VSTOXX_SHORT_END)


def vstoxx_cross_tenor_quality(
    processed: Path = DATA_PROCESSED,
    recent_days: int = QUALITY_RECENT_DAYS,
    details: bool = False,
    today: date | None = None,
    columns: tuple[str, ...] = VSTOXX_CROSS_TENOR_LONG_END,
) -> dict:
    """Check entry over the `columns` of `vstoxx_term_structure.csv`, listing the runs that reach the recent window.

    `details` adds every flag and run. `today` is unused (the window ends at the last date).
    """
    frame = read_series(Path(processed) / "vstoxx_term_structure.csv")
    v = frame.set_index(pd.DatetimeIndex(frame["date"], name="date")).drop(columns="date")
    flags = vstoxx_cross_tenor_flags(v)
    flags = flags[flags["column"].isin(columns)].reset_index(drop=True)
    episodes = cross_tenor_episodes(flags, v)
    last = v.index.max().date()
    since = pd.Timestamp(last) - pd.Timedelta(days=recent_days)
    recent_episodes = episodes[episodes["last"] >= since] if len(episodes) else episodes
    by_column = {c: {k: int(n) for k, n in g["kind"].value_counts().sort_index().items()} for c, g in flags.groupby("column", sort=False)}
    label = f"cross-tenor VSTOXX outliers ({', '.join(columns)})"
    extra = {
        "columns": list(columns),
        "interpolation": "linear in total variance between the nearest published tenors (nominal tenors)",
        "tolerance_vol_points": CROSS_TENOR_VOL_POINTS,
        "isolation_ratio": CROSS_TENOR_ISOLATION,
        "by_column": by_column,
        "n_episodes": int(len(episodes)),
        "recent_episodes": _records(recent_episodes),
    }
    entry = _quality_entry(flags, last, recent_days, details, label, extra)
    if details:
        entry["episodes"] = _records(episodes)
    shown = "; ".join(
        f"{e['column']} {e['kind']} {e['first']}" + (f"..{e['last']}" if e["last"] != e["first"] else "") + f" ({e['n_dates']} date{'s' if e['n_dates'] > 1 else ''})"
        for e in _records(recent_episodes)
    )
    entry["detail"] = f"{len(flags)} {label} in {len(episodes)} runs over the whole history to {last.isoformat()}" + (
        f"; last {recent_days} days: {shown}" if len(recent_episodes) else f"; none in the last {recent_days} days"
    )
    return entry


def vstoxx_cross_tenor_short_end_quality(
    processed: Path = DATA_PROCESSED, recent_days: int = QUALITY_RECENT_DAYS, details: bool = False, today: date | None = None
) -> dict:
    """`vstoxx_cross_tenor_quality` on V6I2 and V6I3, apart because of expiry noise in the front sub-indices."""
    return vstoxx_cross_tenor_quality(processed, recent_days, details, today, VSTOXX_CROSS_TENOR_SHORT_END)


def sx5t_quality(processed: Path = DATA_PROCESSED, recent_days: int = QUALITY_RECENT_DAYS, details: bool = False, today: date | None = None) -> dict:
    """Check entry over `sx5e_history.csv` and `sx5t_history.csv`; `today` is unused."""
    closes = {}
    for name in ("sx5e", "sx5t"):
        f = read_series(Path(processed) / f"{name}_history.csv")
        closes[name] = pd.Series(f["close"].to_numpy(dtype=float), index=pd.DatetimeIndex(f["date"]))
    flags = sx5t_sx5e_reversals(closes["sx5e"], closes["sx5t"])
    common = closes["sx5e"].index.intersection(closes["sx5t"].index)
    entry = _quality_entry(flags, common.max().date(), recent_days, details, "one-day reversals of ln(SX5T / SX5E)", {"tolerance_log_points": SX5T_REVERSAL_LOG_POINTS})
    if details or len(flags) <= 20:
        entry["flags"] = _records(flags)
    return entry


def revisions_quality(processed: Path = DATA_PROCESSED, recent_days: int = QUALITY_RECENT_DAYS, details: bool = False, today: date | None = None) -> dict:
    """Check entry over the vendor revisions logged in `build_checks.json`.

    passed = no revision recorded within `recent_days` calendar days of `today` (UTC day by default).
    A missing log raises.
    """
    revisions = read_build_checks(processed)["revisions"]
    today = today or today_utc()
    since = today - pd.Timedelta(days=recent_days).to_pytimedelta()
    recent = [r for r in revisions if date.fromisoformat(r["recorded_on"]) >= since]
    whole = [r for r in revisions if r.get("kind") == "whole_group_replacement"]
    shown = "; ".join(
        f"{r['recorded_on']} {r['ticker']} {r['rows_revised']} of {r['rows_on_disk']} rows ({r['kind']}, dates {r.get('first_revised_date')}..{r.get('last_revised_date')})"
        for r in recent
    )
    detail = f"{len(revisions)} vendor revisions recorded ({len(whole)} whole-series replacements)" + (
        f"; last {recent_days} days: {shown}" if recent else f"; none in the last {recent_days} days"
    )
    entry = {
        "passed": not recent,
        "recent_days": recent_days,
        "informational": True,
        "detail": detail,
        "last_date": max((r["recorded_on"] for r in revisions), default=None),
        "n_flags": len(revisions),
        "n_whole_series_replacements": len(whole),
        "recent": recent,
    }
    if details:
        entry["flags"] = list(revisions)
    return entry


QUALITY_CHECKS: dict[str, Callable[..., dict]] = {
    "vstoxx_spikes": vstoxx_quality,
    "vstoxx_spikes_short_end": vstoxx_short_end_quality,
    "vstoxx_cross_tenor": vstoxx_cross_tenor_quality,
    "vstoxx_cross_tenor_short_end": vstoxx_cross_tenor_short_end_quality,
    "sx5t_sx5e_reversals": sx5t_quality,
    "vendor_revisions": revisions_quality,
}


def data_quality_checks(
    processed: Path = DATA_PROCESSED, recent_days: int = QUALITY_RECENT_DAYS, details: bool = False, today: date | None = None
) -> dict[str, dict]:
    """Every data-quality check; a check that cannot run is reported with passed False.

    `details` adds the full flag list to each entry; `today` dates the recent window of the revision log.
    """
    out = {}
    for name, check in QUALITY_CHECKS.items():
        try:
            out[name] = check(processed, recent_days, details, today)
        except Exception as e:  # noqa: BLE001 - an informational check reports, it never raises
            out[name] = {"passed": False, "informational": True, "detail": f"not run: {type(e).__name__}: {e}"}
        log.info("quality %s: %s", name, out[name]["detail"])
    return out
