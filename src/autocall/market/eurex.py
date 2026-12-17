"""Eurex OESX (EURO STOXX 50 index options) daily settlement prices, one archive folder per business date.

- Layout: `data/raw/eurex/<YYYYMMDD>/` (the folder name is the valuation date) with `overview.json` and one
  `oesx_YYYYMMDD.json` per expiry (the file-name date is the expiry).
- Spot: `underlyingClosingPrice` of the overview when positive (Eurex fills it only for the latest business date),
  else the official SX5E close in `data/processed/sx5e_history.csv`; otherwise the load raises.
- Prices are daily settlements (`dSettle`) in index points; zero settlements are dropped. T is ACT/365.
- Every listed monthly expiry after the valuation date must have a non-empty chain, or the load raises.
- Loaders take the date or the folder explicitly; no date means the newest archived folder.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from autocall.results import DATA_PROCESSED, DATA_RAW

DEFAULT_VALUATION_DATE = date(2026, 10, 23)
EUREX_ARCHIVE = DATA_RAW / "eurex"
SX5E_HISTORY_FILE = DATA_PROCESSED / "sx5e_history.csv"  # official closes, spot fallback
SPOT_SOURCES = ("eurex_overview", "sx5e_history")
_FOLDER_RE = re.compile(r"^\d{8}$")


def year_fraction(start: date, end: date) -> float:
    return (end - start).days / 365.0


def _parse_date(s: str) -> date:
    return date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def as_date(value: date | str) -> date:
    """`date` passthrough; strings accepted as YYYY-MM-DD or YYYYMMDD."""
    if isinstance(value, date):
        return value
    s = str(value).strip()
    if _FOLDER_RE.match(s):
        return _parse_date(s)
    return date.fromisoformat(s)


def folder_name(valuation_date: date) -> str:
    return valuation_date.strftime("%Y%m%d")


def raw_dir_for(valuation_date: date | str, archive: Path = EUREX_ARCHIVE) -> Path:
    return Path(archive) / folder_name(as_date(valuation_date))


def _is_snapshot_dir(path: Path) -> bool:
    return path.is_dir() and _FOLDER_RE.match(path.name) is not None and (path / "overview.json").exists() and any(path.glob("oesx_*.json"))


def list_available_dates(archive: Path = EUREX_ARCHIVE) -> list[date]:
    """Valuation dates archived under `archive` (folders YYYYMMDD with overview.json and oesx files), ascending."""
    archive = Path(archive)
    if not archive.exists():
        return []
    return sorted(_parse_date(p.name) for p in archive.iterdir() if _is_snapshot_dir(p))


def latest_available_date(archive: Path = EUREX_ARCHIVE) -> date:
    """Newest archived valuation date; FileNotFoundError when the archive is empty."""
    dates = list_available_dates(archive)
    if not dates:
        raise FileNotFoundError(f"no Eurex snapshot folder (YYYYMMDD with overview.json and oesx_*.json) under {archive}")
    return dates[-1]


def resolve_valuation_date(valuation_date: date | str | None, archive: Path = EUREX_ARCHIVE) -> date:
    return latest_available_date(archive) if valuation_date is None else as_date(valuation_date)


@dataclass(frozen=True)
class OptionChain:
    """Settlement prices of one expiry; NaN where a side is not quoted (or settles at zero)."""

    expiry: date
    T: float
    strikes: np.ndarray  # sorted, unique
    call: np.ndarray
    put: np.ndarray
    call_oi: np.ndarray
    put_oi: np.ndarray

    @property
    def both_sides(self) -> np.ndarray:
        return np.isfinite(self.call) & np.isfinite(self.put)


@dataclass(frozen=True)
class EurexData:
    valuation_date: date
    spot: float
    chains: tuple[OptionChain, ...]
    spot_source: str = "eurex_overview"

    @property
    def expiries(self) -> np.ndarray:
        return np.array([c.T for c in self.chains])


def official_close(valuation_date: date | str, history_path: Path | None = SX5E_HISTORY_FILE) -> float | None:
    """SX5E close of `valuation_date` in the processed history CSV; None when the file or the date is absent.

    A present but invalid file raises: a broken history must not become a spot.
    """
    if history_path is None or not Path(history_path).exists():
        return None
    from autocall.backtest.history import read_processed_history

    frame = read_processed_history(Path(history_path))
    ts = pd.Timestamp(as_date(valuation_date))
    return float(frame["close"].loc[ts]) if ts in frame.index else None


def _resolve_spot(header: dict, valuation_date: date, raw_dir: Path, history_path: Path | None) -> tuple[float, str]:
    """Header spot when positive, else the official close; ValueError when neither exists."""
    raw = header.get("underlyingClosingPrice")
    try:
        spot = float(raw) if raw is not None else float("nan")
    except (TypeError, ValueError):
        spot = float("nan")
    if np.isfinite(spot) and spot > 0.0:
        return round(spot, 2), "eurex_overview"  # files hold 6068.220000000051: float noise on a 2-decimal close
    close = official_close(valuation_date, history_path)
    if close is None:
        raise ValueError(
            f"no spot for {valuation_date.isoformat()}: {raw_dir / 'overview.json'} has underlyingClosingPrice {raw!r} "
            f"(Eurex fills it only for the latest business date) and {history_path} has no close for that date; "
            "run `scripts/fetch_data.py fetch --source stoxx` then `scripts/fetch_data.py build --series sx5e` first"
        )
    return close, "sx5e_history"


def _rows(rows: list[dict]) -> dict[float, tuple[float, float]]:
    out = {}
    for r in rows:
        settle = float(r.get("dSettle") or 0.0)
        if settle > 0.0:
            out[float(r["strike"])] = (settle, float(r.get("openInterest") or 0.0))
    return out


def load_chain(path: Path, valuation_date: date) -> OptionChain:
    """One `oesx_YYYYMMDD.json` file -> OptionChain with T measured from `valuation_date`."""
    raw = json.loads(Path(path).read_text())
    expiry = _parse_date(Path(path).stem.split("_")[1])
    calls, puts = _rows(raw.get("dataRowsCall", [])), _rows(raw.get("dataRowsPut", []))
    strikes = np.array(sorted(set(calls) | set(puts)))
    nan = (np.nan, 0.0)
    c = np.array([calls.get(k, nan) for k in strikes]).reshape(-1, 2)
    p = np.array([puts.get(k, nan) for k in strikes]).reshape(-1, 2)
    return OptionChain(
        expiry=expiry,
        T=year_fraction(valuation_date, expiry),
        strikes=strikes,
        call=c[:, 0],
        put=p[:, 0],
        call_oi=c[:, 1],
        put_oi=p[:, 1],
    )


def _valuation_date_of_dir(raw_dir: Path) -> date:
    if not _FOLDER_RE.match(raw_dir.name):
        raise ValueError(f"{raw_dir}: folder name is not YYYYMMDD, pass valuation_date explicitly")
    return _parse_date(raw_dir.name)


def load_snapshot_dir(valuation_date: date | str, archive: Path = EUREX_ARCHIVE) -> list[OptionChain]:
    """Option chains of one archived valuation date (expired or empty chains dropped), sorted by expiry.

    The chains do not need the spot: a zero header spot without an official close is not an error here.
    """
    raw_dir = raw_dir_for(valuation_date, archive)
    vd = as_date(valuation_date)
    files = sorted(raw_dir.glob("oesx_*.json"))
    if not files:
        raise FileNotFoundError(_no_snapshot_message(vd, raw_dir, archive))
    return sorted((c for c in (load_chain(f, vd) for f in files) if c.T > 0 and c.strikes.size), key=lambda c: c.T)


def _no_snapshot_message(vd: date, raw_dir: Path, archive: Path) -> str:
    available = ", ".join(d.isoformat() for d in list_available_dates(archive)) or "none"
    return f"no Eurex snapshot for {vd.isoformat()}: no oesx_*.json in {raw_dir} (archived dates: {available})"


def load_eurex(
    raw_dir: Path | None = None,
    valuation_date: date | str | None = None,
    archive: Path = EUREX_ARCHIVE,
    history_path: Path | None = SX5E_HISTORY_FILE,
) -> EurexData:
    """Spot and option chains of one business date.

    The folder is `raw_dir`, else `archive/<YYYYMMDD>` for `valuation_date`, else the newest archived one.
    `history_path` is the spot fallback (None: no fallback).
    """
    if raw_dir is None:
        vd = resolve_valuation_date(valuation_date, archive)
        raw_dir = raw_dir_for(vd, archive)
    else:
        raw_dir = Path(raw_dir)
        vd = _valuation_date_of_dir(raw_dir) if valuation_date is None else as_date(valuation_date)
    files = sorted(raw_dir.glob("oesx_*.json"))
    if not files:
        raise FileNotFoundError(_no_snapshot_message(vd, raw_dir, archive))
    overview = json.loads((raw_dir / "overview.json").read_text())
    header = overview.get("header") or {}
    chains = tuple(c for c in (load_chain(f, vd) for f in files) if c.T > 0 and c.strikes.size)
    _check_complete(overview, chains, vd, raw_dir)
    spot, spot_source = _resolve_spot(header, vd, raw_dir, history_path)
    return EurexData(vd, spot, tuple(sorted(chains, key=lambda c: c.T)), spot_source)


def listed_monthly_expiries(overview: dict) -> list[date]:
    """Monthly expiries (`contractType` "M") listed in an overview's `dataRows`, ascending; empty when none are listed."""
    out = []
    for row in overview.get("dataRows") or []:
        if row.get("contractType") == "M" and isinstance(row.get("date"), str) and _FOLDER_RE.match(row["date"]):
            out.append(_parse_date(row["date"]))
    return sorted(out)


def _check_complete(overview: dict, chains: tuple[OptionChain, ...], vd: date, raw_dir: Path) -> None:
    """Every monthly expiry the overview lists beyond `vd` must have a non-empty chain."""
    listed = [e for e in listed_monthly_expiries(overview) if e > vd]
    if not listed:
        return  # overview without dataRows: nothing to check against
    missing = sorted(set(listed) - {c.expiry for c in chains})
    if missing:
        raise ValueError(
            f"incomplete Eurex archive for {vd.isoformat()} in {raw_dir}: overview.json lists {len(listed)} monthly expiries but "
            f"{len(missing)} have no oesx file or no positive settlement ({', '.join(e.isoformat() for e in missing)}); "
            "a partial fetch must not be calibrated: refetch the date (scripts/fetch_data.py fetch --source eurex --as-of "
            f"{folder_name(vd)})"
        )


RAW_DIR = raw_dir_for(DEFAULT_VALUATION_DATE)
