"""STOXX per-index history files, downloaded from the static path under stoxx.com/document/Indices/Current/HistoricalData/.

- VSTOXX 30d and the 1M-24M sub-indices (`h_v2tx.txt`, `h_v6i1.txt` .. `h_v6i8.txt`), SX5E price and SX5T net-return
  rolling three months, SX5E cumulative distribution points (`h_sx5edd.txt`, index points);
- format `Date;Symbol;Indexvalue`, dates dd.mm.yyyy, decimal point; the 3-month files end each row with `;`;
- a non-200 answer is archived as `<file>.failed`; the frozen `hbrbcpe.txt` is read through `autocall.backtest.history`.

STOXX treats historical index values as Restricted Data: raw files are not redistributed.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import pandas as pd

from autocall.backtest.history import STOXX_FILE, drop_non_trading_days, read_stoxx_file
from autocall.data.health import freshness, result
from autocall.data.http import Transport, http_get
from autocall.data.store import latest_archive, today_utc, write_raw
from autocall.results import DATA_RAW

log = logging.getLogger(__name__)

SOURCE = "stoxx"
BASE_URL = "https://www.stoxx.com/document/Indices/Current/HistoricalData/"
FILES = {
    "V2TX": "h_v2tx.txt",
    "V6I1": "h_v6i1.txt",
    "V6I2": "h_v6i2.txt",
    "V6I3": "h_v6i3.txt",
    "V6I4": "h_v6i4.txt",
    "V6I5": "h_v6i5.txt",
    "V6I6": "h_v6i6.txt",
    "V6I7": "h_v6i7.txt",
    "V6I8": "h_v6i8.txt",
    "SX5E_3M": "h_3msx5e.txt",
    "SX5T_3M": "h_3msx5t.txt",
    "SX5EDD": "h_sx5edd.txt",
}
SYMBOL_OF = {"SX5E_3M": "SX5E", "SX5T_3M": "SX5T"}
FROZEN_FILE_NAME = "hbrbcpe.txt"
FROZEN_LAST_DATE = date(2016, 10, 4)  # last SX5E close of the frozen file
HEALTH_FILE = "SX5E_3M"  # 1.7 KB, updated daily: the cheapest liveness probe

__all__ = ["FILES", "fetch", "parse", "parse_dividend_points", "read_archived", "read_frozen_sx5e", "health", "drop_non_trading_days"]


def url_for(name: str) -> str:
    return BASE_URL + FILES[name]


def parse(text: str, expected_symbol: str | None = None) -> pd.Series:
    """`Date;Symbol;Indexvalue[;]` text -> float Series indexed by date (name = symbol), sorted, unique dates.

    Rows with an empty value are skipped. Raises ValueError on an unexpected header, a
    mixed symbol, an unparsable row or duplicated dates.
    """
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    if not lines:
        raise ValueError("empty STOXX file")
    header = [h.strip() for h in lines[0].rstrip(";").split(";")]
    if header != ["Date", "Symbol", "Indexvalue"]:
        raise ValueError(f"unexpected STOXX header {lines[0]!r}")
    dates, values, symbols = [], [], set()
    for ln in lines[1:]:
        parts = [p.strip() for p in ln.split(";")]
        if len(parts) == 4 and parts[3] == "":
            parts = parts[:3]  # trailing ';' of the 3-month files
        if len(parts) != 3:
            raise ValueError(f"unexpected STOXX row {ln!r}")
        d, sym, val = parts  # val may be '' (e.g. V6I1 on 21.06.2006): the row is skipped
        if val == "":
            continue
        dates.append(d)
        symbols.add(sym)
        values.append(float(val))
    if len(symbols) != 1:
        raise ValueError(f"expected one symbol per file, found {sorted(symbols)}")
    symbol = symbols.pop()
    if expected_symbol is not None and symbol != expected_symbol:
        raise ValueError(f"expected symbol {expected_symbol!r}, file holds {symbol!r}")
    idx = pd.DatetimeIndex(pd.to_datetime(dates, format="%d.%m.%Y"), name="date")
    s = pd.Series(values, index=idx, name=symbol, dtype=float).sort_index()
    if s.index.has_duplicates:
        raise ValueError(f"{symbol}: duplicated dates {s.index[s.index.duplicated()][:3].tolist()}")
    return s


def parse_dividend_points(text: str) -> pd.DataFrame:
    """`h_sx5edd.txt` -> frame (date, dividend_points): cumulative SX5E distribution points, index points."""
    s = parse(text, expected_symbol="SX5EDD")
    return pd.DataFrame({"date": s.index, "dividend_points": s.to_numpy()})


def fetch(
    as_of: date | None = None,
    names: list[str] | None = None,
    *,
    transport: Transport = http_get,
    root: Path = DATA_RAW,
) -> dict[str, dict]:
    """Download `names` (default all) into the archive of `as_of` (default today, UTC).

    A failed or unparsable answer is archived as `<file>.failed` and reported with ok False.
    """
    as_of = as_of or today_utc()
    out = {}
    for name in names or list(FILES):
        url = url_for(name)
        resp = transport(url)
        ok = resp.ok
        if ok:
            try:
                parse(resp.text, SYMBOL_OF.get(name, name))
            except ValueError as e:
                ok = False
                log.error("stoxx %s: HTTP %d but unparsable (%s)", name, resp.status, e)
        else:
            log.error("stoxx %s: HTTP %d", name, resp.status)
        filename = FILES[name] if ok else FILES[name] + ".failed"
        entry, changed = write_raw(SOURCE, as_of, filename, resp.content, url=url, status=resp.status, root=root)
        out[name] = {**entry, "file": filename, "ok": ok, "changed": changed, "latency_s": resp.latency_s}
        log.info("stoxx %s: %s, %d bytes, %s", name, "ok" if ok else "FAILED", len(resp.content), "written" if changed else "unchanged")
    return out


def read_archived(name: str, root: Path = DATA_RAW) -> tuple[pd.Series, date] | None:
    """Parsed series of the most recent archive holding `name`, with the archive date; None when never fetched."""
    found = latest_archive(SOURCE, FILES[name], root)
    if found is None:
        return None
    folder, as_of = found
    return parse((folder / FILES[name]).read_text(), SYMBOL_OF.get(name, name)), as_of


def read_frozen_sx5e(path: Path = STOXX_FILE) -> tuple[pd.Series, dict]:
    """Frozen file -> SX5E closes on TARGET trading days."""
    return drop_non_trading_days(read_stoxx_file(path, "SX5E"))


def check_frozen_file(path: Path) -> None:
    """ValueError unless the file parses, ends on FROZEN_LAST_DATE and its last line is complete.

    A body cut inside the last row still parses, with a short last close (3029.0 for 3029.50).
    """
    try:
        s, _ = read_frozen_sx5e(path)
    except (ValueError, IndexError, TypeError) as e:  # a login page, a body cut inside a row, binary garbage
        raise ValueError(f"{type(e).__name__}: {e}") from e
    if len(s) == 0 or s.index[-1].date() != FROZEN_LAST_DATE:
        raise ValueError(f"SX5E closes end on {s.index[-1].date() if len(s) else None}, not on {FROZEN_LAST_DATE} (truncated?)")
    if not Path(path).read_bytes().endswith(b"\n"):
        raise ValueError("the last line has no line end (truncated inside the last row?)")


def fetch_frozen_if_missing(transport: Transport = http_get, root: Path = DATA_RAW) -> bool:
    """Download `hbrbcpe.txt` when absent; True when fetched.

    The answer is checked in a `.tmp` file before it is renamed. An HTTP 200 that is not the file (a redirect to the
    login page) or a truncated body raises RuntimeError and leaves nothing behind.
    """
    target = Path(root) / SOURCE / FROZEN_FILE_NAME
    if target.exists():
        return False
    url = BASE_URL + FROZEN_FILE_NAME
    resp = transport(url)
    if not resp.ok:
        raise RuntimeError(f"hbrbcpe.txt: HTTP {resp.status}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    try:
        tmp.write_bytes(resp.content)
        try:
            check_frozen_file(tmp)
        except ValueError as e:
            html = " (HTML answer: the free path was closed, see docs/data_sources.md)" if resp.text.lstrip().startswith("<") else ""
            where = f", final url {resp.final_url}" if resp.final_url and resp.final_url != url else ""
            raise RuntimeError(f"hbrbcpe.txt: HTTP {resp.status} but not the frozen STOXX file ({e}){html}{where}; nothing written") from e
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    write_raw(SOURCE, today_utc(), FROZEN_FILE_NAME, resp.content, url=url, status=resp.status, root=root)
    return True


def health(transport: Transport = http_get, today: date | None = None, name: str = HEALTH_FILE) -> dict:
    """The rolling 3-month SX5E file is reachable, parses and ends on a recent date."""
    url = url_for(name)
    try:
        resp = transport(url)
    except Exception as e:  # noqa: BLE001
        return result(False, f"unreachable: {e}")
    if not resp.ok:
        return result(False, f"HTTP {resp.status} (login redirect means the free path was closed)", resp.latency_s)
    try:
        s = parse(resp.text, SYMBOL_OF.get(name, name))
    except ValueError as e:
        # urllib follows redirects: a 302 to the login page arrives as HTTP 200 with an HTML body
        hint = " (HTML answer: the free path was closed, see docs/data_sources.md)" if resp.text.lstrip().startswith("<") else ""
        where = f", final url {resp.final_url}" if resp.final_url and resp.final_url != url else ""
        return result(False, f"malformed: {e}{hint}{where}", resp.latency_s)
    last = s.index[-1].date()
    ok, detail = freshness(last, today)
    return result(ok, f"{FILES[name]}: {len(s)} rows; {detail}", resp.latency_s, last)
