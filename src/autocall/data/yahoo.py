"""Yahoo Finance daily closes through yfinance: `^STOXX50E` (SX5E), `SX5T.Z` (SX5T, history ends 2015-12-17) and the
worst-of basket stocks of `autocall.analysis.config.BASKET`.

- each frame is archived as `data/raw/yahoo/<fetch date>/<name>.csv` with the chart metadata in `<name>_meta.json`;
- bar dates are the local exchange dates; bars dated on or after the archive date (live session) are dropped by `parse`;
- index closes are rounded to 2 decimals, stock closes are not (split-adjusted values are off the tick grid);
- without a CSV archive, `data/raw/yahoo/<name>.json` (chart API JSON of the first snapshot) is read instead.
"""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from autocall.analysis.config import BASKET
from autocall.backtest.history import read_yahoo_chart
from autocall.data.health import freshness, result
from autocall.data.store import latest_archive, repo_relative, today_utc, write_raw
from autocall.results import DATA_RAW

log = logging.getLogger(__name__)

SOURCE = "yahoo"
SYMBOLS = {"SX5E": "^STOXX50E", "SX5T": "SX5T.Z"}
BASKET_SYMBOLS: tuple[str, ...] = tuple(BASKET)
FROZEN_SYMBOLS: tuple[str, ...] = (SYMBOLS["SX5T"],)  # no new bar since 2015-12-17: fetched once
DEFAULT_SYMBOLS: tuple[str, ...] = (SYMBOLS["SX5E"], *BASKET_SYMBOLS)
CRITICAL_SYMBOLS: tuple[str, ...] = (SYMBOLS["SX5E"],)  # a refresh fails when these are not served
INDEX_DECIMALS = 2
STOCK_DECIMALS: int | None = None
META_KEYS = ("symbol", "currency", "exchangeName", "fullExchangeName", "exchangeTimezoneName", "instrumentType", "firstTradeDate", "regularMarketTime", "dataGranularity")
CSV_COLUMNS = ["date", "timestamp", "open", "high", "low", "close", "adj_close", "volume"]

Downloader = Callable[[str, str], tuple[pd.DataFrame, dict]]


def archive_name(symbol: str) -> str:
    return symbol.lstrip("^")


def decimals_for(symbol: str) -> int | None:
    """INDEX_DECIMALS for the index symbols, None (unrounded) for the stocks."""
    return INDEX_DECIMALS if symbol in SYMBOLS.values() else STOCK_DECIMALS


def legacy_chart_path(symbol: str, root: Path = DATA_RAW) -> Path:
    """Chart API JSON of the first snapshot, `<root>/yahoo/<name>.json` (may not exist)."""
    return Path(root) / SOURCE / f"{archive_name(symbol)}.json"


def yfinance_history(symbol: str, period: str = "max") -> tuple[pd.DataFrame, dict]:
    """Daily bars via yfinance (auto_adjust=False) and the chart metadata as a dict."""
    import warnings

    import yfinance as yf

    ticker = yf.Ticker(symbol)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # yfinance 1.7.0 uses a deprecated pandas inplace sort internally
        frame = ticker.history(period=period, interval="1d", auto_adjust=False, actions=False)
    meta_raw = ticker.history_metadata or {}
    meta = {}
    for k in META_KEYS:
        v = meta_raw.get(k)
        meta[k] = v.isoformat() if isinstance(v, pd.Timestamp) else v
    return frame, meta


def frame_to_csv(frame: pd.DataFrame) -> str:
    """yfinance history frame -> CSV text with ISO local dates and the original timestamps."""
    df = pd.DataFrame(
        {
            "date": frame.index.tz_localize(None).normalize().strftime("%Y-%m-%d") if frame.index.tz is not None else frame.index.normalize().strftime("%Y-%m-%d"),
            "timestamp": [t.isoformat() for t in frame.index],
            "open": frame["Open"].to_numpy(),
            "high": frame["High"].to_numpy(),
            "low": frame["Low"].to_numpy(),
            "close": frame["Close"].to_numpy(),
            "adj_close": frame["Adj Close"].to_numpy() if "Adj Close" in frame.columns else np.nan,
            "volume": frame["Volume"].to_numpy(),
        }
    )
    return df.to_csv(index=False, lineterminator="\n")


def fetch(
    as_of: date | None = None,
    symbols: list[str] | None = None,
    *,
    downloader: Downloader = yfinance_history,
    root: Path = DATA_RAW,
) -> dict[str, dict]:
    """Archive the full daily history of each symbol (default DEFAULT_SYMBOLS) under `as_of` (default today, UTC)."""
    as_of = as_of or today_utc()
    out = {}
    for symbol in symbols or list(DEFAULT_SYMBOLS):
        name = archive_name(symbol)
        try:
            frame, meta = downloader(symbol, "max")
        except Exception as e:  # noqa: BLE001 - recorded as a failed symbol
            log.error("yahoo %s: download failed (%s)", symbol, e)
            out[symbol] = {"ok": False, "detail": f"{type(e).__name__}: {e}"}
            continue
        if frame is None or len(frame) == 0:
            log.error("yahoo %s: empty history", symbol)
            out[symbol] = {"ok": False, "detail": "empty history"}
            continue
        url = f"yfinance:{symbol}:history(period=max, interval=1d, auto_adjust=False)"
        entry, changed = write_raw(SOURCE, as_of, f"{name}.csv", frame_to_csv(frame).encode(), url=url, status=200, root=root)
        write_raw(SOURCE, as_of, f"{name}_meta.json", (json.dumps(meta, indent=2, sort_keys=True, default=str) + "\n").encode(), url=url, status=200, root=root)
        out[symbol] = {**entry, "file": f"{name}.csv", "ok": True, "changed": changed, "rows": int(len(frame))}
        log.info("yahoo %s: %d bars, %s", symbol, len(frame), "written" if changed else "unchanged")
    return out


def fetch_frozen_if_missing(
    as_of: date | None = None, *, downloader: Downloader = yfinance_history, root: Path = DATA_RAW, symbols: tuple[str, ...] = FROZEN_SYMBOLS
) -> dict[str, dict]:
    """`fetch` of each frozen symbol that has neither a CSV archive nor a chart JSON; the others are skipped.

    Their history no longer changes, so a later delisting by Yahoo cannot block a refresh.
    """
    out: dict[str, dict] = {}
    for symbol in symbols:
        name = archive_name(symbol)
        found = latest_archive(SOURCE, f"{name}.csv", root)
        if found is not None:
            out[symbol] = {"ok": True, "changed": False, "skipped": f"frozen series, archive of {found[1].isoformat()} kept"}
        elif legacy_chart_path(symbol, root).exists():
            out[symbol] = {"ok": True, "changed": False, "skipped": "frozen series, legacy chart JSON kept"}
        else:
            out.update(fetch(as_of, [symbol], downloader=downloader, root=root))
    return out


def parse(csv_text: str, *, as_of: date | None = None, decimals: int | None = 2) -> pd.Series:
    """Archived CSV -> close Series by local date; null or non-positive closes and bars from `as_of` on are dropped."""
    df = pd.read_csv(io.StringIO(csv_text))
    if "date" not in df.columns or "close" not in df.columns:
        raise ValueError(f"unexpected Yahoo CSV columns {list(df.columns)}")
    idx = pd.DatetimeIndex(pd.to_datetime(df["date"], format="%Y-%m-%d"), name="date")
    s = pd.Series(pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float), index=idx)
    s = s[np.isfinite(s) & (s > 0)]
    if as_of is not None:
        s = s[s.index < pd.Timestamp(as_of)]
    if s.index.has_duplicates:
        raise ValueError("two Yahoo bars on the same local date")
    if decimals is not None:
        s = s.round(decimals)
    return s.sort_index()


def latest_close_series(symbol: str, root: Path = DATA_RAW, decimals: int | None | Literal["policy"] = "policy") -> tuple[pd.Series, dict] | None:
    """Closes from the most recent CSV archive of `symbol`, else its chart JSON; None when neither exists.

    `decimals="policy"` applies `decimals_for(symbol)`. The info dict holds archive_date, file, format and exchange.
    """
    if decimals == "policy":
        decimals = decimals_for(symbol)
    name = archive_name(symbol)
    found = latest_archive(SOURCE, f"{name}.csv", root)
    if found is not None:
        folder, as_of = found
        s = parse((folder / f"{name}.csv").read_text(), as_of=as_of, decimals=decimals)
        meta_path = folder / f"{name}_meta.json"
        exchange = json.loads(meta_path.read_text()).get("exchangeName") if meta_path.exists() else None
        return s, {"archive_date": as_of.isoformat(), "file": repo_relative(folder / f"{name}.csv"), "format": "csv", "exchange": exchange}
    legacy = legacy_chart_path(symbol, root)
    if legacy.exists():
        s = read_yahoo_chart(legacy, decimals=decimals)
        info = {"archive_date": None, "file": repo_relative(legacy), "format": "chart_json", "exchange": s.attrs.get("exchange")}
        return s, {**info, "note": "legacy chart JSON, no live-session guard applied"}
    return None


def health(downloader: Downloader = yfinance_history, today: date | None = None, symbol: str = SYMBOLS["SX5E"]) -> dict:
    """A one-month SX5E history downloads and its last completed session is recent."""
    import time

    t0 = time.perf_counter()
    try:
        frame, _ = downloader(symbol, "1mo")
    except Exception as e:  # noqa: BLE001
        return result(False, f"download failed: {type(e).__name__}: {e}", time.perf_counter() - t0)
    latency = time.perf_counter() - t0
    if frame is None or len(frame) == 0 or "Close" not in frame.columns:
        return result(False, "empty or malformed history", latency)
    today = today or today_utc()
    closes = frame["Close"].dropna()
    dates = pd.DatetimeIndex(closes.index.tz_localize(None) if closes.index.tz is not None else closes.index).normalize()
    completed = dates[dates < pd.Timestamp(today)]
    if len(completed) == 0:
        return result(False, "no completed session in the last month", latency)
    last = completed[-1].date()
    ok, detail = freshness(last, today)
    return result(ok, f"{symbol}: {len(closes)} bars; {detail}", latency, last)
