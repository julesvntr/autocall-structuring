"""Processed series builders: raw archives -> `data/processed/*.csv` through `store.merge_series`.

- index histories: each official STOXX file is authoritative over its own span and Yahoo fills the other dates
  (`history.splice_sources`); SX5E = frozen `hbrbcpe.txt` > rolling `h_3msx5e.txt` > Yahoo, SX5T = rolling file >
  Yahoo, with the 2015-12 to 2026-07 gap left open; an official print stays once it leaves the 3-month window;
- calendar: index series and VSTOXX lose weekends and TARGET closing days; ECB, FEXD and FESX rows are kept as
  published; the basket keeps every Yahoo bar; a missing raw source raises `MissingRawData`, nothing is filled;
- the worst-of basket needs every ticker of `autocall.analysis.config.BASKET`, closes unrounded;
- revisions of rows already on disk are logged to `build_checks.json` before the CSV is written.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from autocall.backtest import history
from autocall.backtest.history import SPLICE_TOLERANCE, STOXX_FILE, drop_non_trading_days, target_closing_days
from autocall.data import ecb, eurex_api, stoxx_files, yahoo
from autocall.data.store import (
    BUILD_CHECKS_FILE,
    CONTRACTS,
    REVISION_MIN_ROWS,
    REVISION_SHARE_LIMIT,
    REVISION_WHOLE_FILE,
    VSTOXX_COLUMNS,
    Contract,
    HistoryShrinkError,
    MergeResult,
    SchemaError,
    merge_series,
    read_build_checks,
    read_series,
    today_utc,
    utc_now,
    write_json_if_changed,
)
from autocall.results import DATA_PROCESSED, DATA_RAW

log = logging.getLogger(__name__)

SERIES = ("sx5e", "sx5t", "vstoxx", "ecb", "dividends", "fexd", "fesx", "basket")

BASKET_CONTRACT = CONTRACTS["basket_closes"]
BASKET_SOURCE_LABELS = {"csv": "yahoo", "chart_json": "yahoo_chart_json"}
OFFICIAL_ROLLING_LABEL = "stoxx_3m"
# vendor series named in build_checks.json for a wholesale revision of a file
SOURCE_LABELS = {
    "vstoxx_term_structure.csv": "STOXX h_v2tx.txt, h_v6i1..8.txt",
    "sx5e_dividend_points.csv": "STOXX h_sx5edd.txt",
    "ecb_yield_curve.csv": "ECB YC (aaa, all)",
    "ecb_estr.csv": "ECB EST",
    "fexd_settlements.csv": "Eurex FEXD overview",
    "fesx_settlements.csv": "Eurex FESX overview",
}


class MissingRawData(FileNotFoundError):
    """A builder has no archived raw file to work from (run `scripts/fetch_data.py fetch` first)."""


def drop_weekends_and_target_days(s: pd.Series) -> pd.Series:
    s = s.sort_index()
    if len(s) == 0:
        return s
    weekend = s.index.day_of_week >= 5
    closing = s.index.isin(target_closing_days(range(s.index.year.min(), s.index.year.max() + 1)))
    return s[~(weekend | closing)]


def splice_index(official: list[tuple[str, pd.Series]], rolling: pd.Series | None, yahoo_closes: pd.Series | None) -> pd.DataFrame:
    """Frame (date, close, source) of an index history, spliced by `history.splice_sources`.

    Each series of `official` (frozen files, oldest first) rules its own span, then the rolling three-month file
    (`stoxx_3m`) its window, Yahoo the rest. `splice_sources` takes each source after the last date of the previous
    ones, so the sources are passed in date order: official, Yahoo before the window, the window, Yahoo after it.
    """
    sources = list(official)
    window = rolling if rolling is not None and len(rolling) else None
    if yahoo_closes is not None and window is not None:
        sources += [("yahoo", yahoo_closes[yahoo_closes.index < window.index[0]]), ("stoxx_3m", window), ("yahoo", yahoo_closes)]
    elif window is not None:
        sources.append(("stoxx_3m", window))
    elif yahoo_closes is not None:
        sources.append(("yahoo", yahoo_closes))
    return history.splice_sources(sources).reset_index()


def _overlap(official: pd.Series | None, name: str, yahoo_closes: pd.Series | None) -> dict | None:
    """`history.overlap_validation` of an official series against Yahoo; None when either is absent."""
    if official is None or yahoo_closes is None or len(official) == 0 or len(yahoo_closes) == 0:
        return None
    return history.overlap_validation(official, yahoo_closes, name, "yahoo", SPLICE_TOLERANCE)


def _file_state(result: MergeResult) -> dict:
    return {"path": result.path, "rows": result.rows_after, "first_date": result.first_date, "last_date": result.last_date}


def append_revisions(
    file_name: str, revisions: Sequence[Mapping], symbols: Mapping[str, str], archive_dates: Mapping[str, str | None], processed: Path = DATA_PROCESSED
) -> list[dict]:
    """Append `revisions` of the merge into `file_name` to `<processed>/build_checks.json`; returns the entries added.

    `symbols` maps a revision group (a basket ticker, or "yahoo" for the index histories) to its Yahoo symbol,
    `archive_dates` to the fetch date of the archive that carried the revision. The log is append-only; one that
    cannot be read raises and is never overwritten.
    """
    try:
        log_data = read_build_checks(processed)
    except FileNotFoundError:
        log_data = {"revisions": []}
    entries = [
        {
            "file": file_name,
            "ticker": symbols.get(r["group"], r["group"]),
            "recorded_on": today_utc().isoformat(),
            "archive_date": archive_dates.get(r["group"]),
            **{k: r[k] for k in ("kind", "rows_on_disk", "rows_revised", "share", "first_revised_date", "last_revised_date", "max_abs_relative_change")},
            **({"accepted": r["accepted"]} if r.get("accepted") else {}),
        }
        for r in revisions
    ]
    data = {
        "description": (
            "Vendor revisions of rows already in data/processed, appended by autocall.data.build. kind 'rows': an ordinary "
            "correction applied row by row; 'whole_group_replacement': more than revision_share_limit of the series' rows on "
            "disk (and at least revision_min_rows) revised, carrying the whole history of the series, accepted automatically for "
            "a basket stock or by a human (`accepted`); 'whole_file_revision': the same for a STOXX, ECB or Eurex file, accepted "
            "by a human with `scripts/fetch_data.py build --accept-revision FILE` (autocall.data.store module docstring). The "
            "field 'ticker' names the vendor series (a Yahoo symbol, or the source file)."
        ),
        "revision_share_limit": REVISION_SHARE_LIMIT,
        "revision_min_rows": REVISION_MIN_ROWS,
        "revisions": list(log_data["revisions"]) + entries,
    }
    write_json_if_changed(Path(processed) / BUILD_CHECKS_FILE, data)
    for e in entries:
        log.warning("build: %s %s revised by its vendor: %d of %d rows (%s), recorded in %s", e["file"], e["ticker"], e["rows_revised"], e["rows_on_disk"], e["kind"], BUILD_CHECKS_FILE)
    return entries


def record_revisions(result: MergeResult, symbols: Mapping[str, str], archive_dates: Mapping[str, str | None], processed: Path = DATA_PROCESSED) -> list[dict]:
    return append_revisions(Path(result.path).name, result.revisions, symbols, archive_dates, processed)


def merge_logged(
    path: Path,
    frame: pd.DataFrame,
    symbols: Mapping[str, str],
    archive_dates: Mapping[str, str | None],
    processed: Path = DATA_PROCESSED,
    contract: Contract | None = None,
    accept: Collection[str] = (),
) -> tuple[MergeResult, list[dict]]:
    """`store.merge_series` with its vendor revisions appended to build_checks.json before the CSV is written.

    A log that cannot be written raises and leaves the CSV untouched. `accept` lists the processed file names
    whose wholesale revision is accepted. Returns (merge result, entries logged).
    """
    logged: list[dict] = []

    def log_revisions(revisions: tuple[dict, ...]) -> None:
        logged.extend(append_revisions(Path(path).name, revisions, symbols, archive_dates, processed))

    result = merge_series(Path(path), frame, contract=contract, accept_revision=Path(path).name in accept, on_revisions=log_revisions)
    return result, logged


def merge_source_file(path: Path, frame: pd.DataFrame, archive_date: str | None, processed: Path, accept: Collection[str]) -> tuple[MergeResult, list[dict]]:
    """`merge_logged` of a STOXX, ECB or Eurex file; an accepted wholesale revision is logged under SOURCE_LABELS."""
    name = Path(path).name
    return merge_logged(path, frame, {REVISION_WHOLE_FILE: SOURCE_LABELS.get(name, name)}, {REVISION_WHOLE_FILE: archive_date}, processed, accept=accept)


def keep_official_rows(frame: pd.DataFrame, path: Path, labels: tuple[str, ...] = (OFFICIAL_ROLLING_LABEL,)) -> tuple[pd.DataFrame, int]:
    """`frame` (date, close, source) with the official rows of the processed file at `path` kept over Yahoo.

    A date that leaves the rolling three-month STOXX file would otherwise come from Yahoo and replace the official print
    under a new label, which the revision guard (same label only) does not see. Returns (frame, rows taken back).
    """
    path = Path(path)
    if not path.exists():
        return frame, 0
    disk = read_series(path)
    if disk["date"].duplicated().any():
        return frame, 0
    disk = disk.set_index("date")
    out = frame.set_index("date")
    official = disk.index[disk["source"].isin(labels)]
    taken = out.index.intersection(official)
    taken = taken[(out.loc[taken, "source"] == "yahoo").to_numpy()]
    if len(taken):
        out.loc[taken, "close"] = disk.loc[taken, "close"].to_numpy(dtype=float)
        out.loc[taken, "source"] = disk.loc[taken, "source"].to_numpy()
    return out.reset_index(), int(len(taken))


def _series_summary(s: pd.Series) -> dict:
    return {"rows": int(len(s)), "first_date": s.index[0].date().isoformat() if len(s) else None, "last_date": s.index[-1].date().isoformat() if len(s) else None}


# SX5E, SX5T
def legacy_reproduction_check(frame: pd.DataFrame) -> dict:
    """Compare the composed SX5E series with the raw-file splice `history.build_sx5e_history()` on common dates.

    The raw splice stops at the last date of the first Yahoo chart JSON, so `n_only_in_new` grows with every
    refresh; `n_days_different` and `n_only_in_legacy` must stay 0.
    """
    try:
        legacy, _ = history.build_sx5e_history()
    except (FileNotFoundError, ValueError, KeyError) as e:
        return {"available": False, "reason": f"{type(e).__name__}: {e}"}
    new = frame.set_index("date")["close"]
    common = legacy.index.intersection(new.index)
    diff = (legacy[common] - new[common]).abs()
    return {
        "available": True,
        "compared_with": "autocall.backtest.history.build_sx5e_history (raw splice: frozen STOXX file + legacy Yahoo JSON)",
        "legacy_last_date": legacy.index[-1].date().isoformat() if len(legacy) else None,
        "rows_legacy": int(len(legacy)),
        "rows_new": int(len(new)),
        "n_common_days": int(len(common)),
        "common_first_date": common[0].date().isoformat() if len(common) else None,
        "common_last_date": common[-1].date().isoformat() if len(common) else None,
        "max_abs_difference": float(diff.max()) if len(common) else None,
        "n_days_different": int((diff > 1e-9).sum()),
        "dates_different": [d.date().isoformat() for d in diff.index[diff > 1e-9][:50]],
        "only_in_legacy": [d.date().isoformat() for d in legacy.index.difference(new.index)[:50]],
        "n_only_in_legacy": int(len(legacy.index.difference(new.index))),
        "only_in_new": [d.date().isoformat() for d in new.index.difference(legacy.index)[:50]],
        "n_only_in_new": int(len(new.index.difference(legacy.index))),
    }


def build_sx5e_history(
    root: Path = DATA_RAW, processed: Path = DATA_PROCESSED, frozen_path: Path = STOXX_FILE, accept: Collection[str] = ()
) -> tuple[MergeResult, dict]:
    """Splice SX5E closes, merge, write the checks JSON when its content changed.

    The returned checks add the merge delta (`merge`) and the revisions logged (`revisions`).
    """
    if not Path(frozen_path).exists():
        raise MissingRawData(f"frozen STOXX file missing: {frozen_path}")
    frozen, calendar_counts = stoxx_files.read_frozen_sx5e(Path(frozen_path))
    parts: list[tuple[str, pd.Series]] = [("stoxx_file", frozen)]
    checks: dict = {"generated_at": utc_now().isoformat(timespec="seconds"), "sources": {"stoxx_file": {**_series_summary(frozen), "calendar_cleaning": calendar_counts}}}

    s3 = sy = None
    rolling = stoxx_files.read_archived("SX5E_3M", root)
    if rolling is not None:
        s3, counts3 = drop_non_trading_days(rolling[0])
        checks["sources"]["stoxx_3m"] = {**_series_summary(s3), "archive_date": rolling[1].isoformat(), "calendar_cleaning": counts3}
    found = yahoo.latest_close_series(yahoo.SYMBOLS["SX5E"], root)
    if found is not None:
        sy = drop_weekends_and_target_days(found[0])
        checks["sources"]["yahoo"] = {**_series_summary(sy), **found[1]}
    if rolling is None and found is None:
        raise MissingRawData("no Yahoo archive and no STOXX 3-month archive for SX5E: run `fetch_data.py fetch`")

    path = Path(processed) / "sx5e_history.csv"
    frame, kept = keep_official_rows(splice_index(parts, s3, sy), path)
    checks["overlap_yahoo_vs_stoxx_file"] = _overlap(frozen, "stoxx_file", sy)
    checks["overlap_yahoo_vs_stoxx_3m"] = _overlap(s3, "stoxx_3m", sy)
    checks["rows_by_source"] = {k: int(v) for k, v in frame["source"].value_counts().sort_index().items()}
    checks["stoxx_3m_rows_kept_from_processed_file"] = kept
    checks["legacy_reproduction"] = legacy_reproduction_check(frame)

    result, logged = merge_logged(
        path, frame, {"yahoo": yahoo.SYMBOLS["SX5E"]}, {"yahoo": checks["sources"].get("yahoo", {}).get("archive_date")}, processed, accept=accept
    )
    checks["processed_file"] = _file_state(result)
    write_json_if_changed(Path(processed) / "sx5e_history_checks.json", checks)
    checks["merge"] = result.as_dict()
    checks["revisions"] = logged
    return result, checks


def build_sx5t_history(root: Path = DATA_RAW, processed: Path = DATA_PROCESSED, accept: Collection[str] = ()) -> tuple[MergeResult, dict]:
    """SX5T closes: rolling official file over Yahoo `SX5T.Z`; the 2015-12 to 2026-07 gap stays open."""
    s3 = sy = None
    checks: dict = {"sources": {}}
    rolling = stoxx_files.read_archived("SX5T_3M", root)
    if rolling is not None:
        s3, counts3 = drop_non_trading_days(rolling[0])
        checks["sources"]["stoxx_3m"] = {**_series_summary(s3), "archive_date": rolling[1].isoformat(), "calendar_cleaning": counts3}
    found = yahoo.latest_close_series(yahoo.SYMBOLS["SX5T"], root)
    if found is not None:
        sy, countsy = drop_non_trading_days(found[0])  # Yahoo mirrors the STOXX file, holiday prints included
        checks["sources"]["yahoo"] = {**_series_summary(sy), **found[1], "calendar_cleaning": countsy}
    if rolling is None and found is None:
        raise MissingRawData("no Yahoo SX5T.Z archive and no STOXX 3-month SX5T archive: run `fetch_data.py fetch`")
    path = Path(processed) / "sx5t_history.csv"
    frame, checks["stoxx_3m_rows_kept_from_processed_file"] = keep_official_rows(splice_index([], s3, sy), path)
    checks["overlap_yahoo_vs_stoxx_3m"] = _overlap(s3, "stoxx_3m", sy)
    result, checks["revisions"] = merge_logged(
        path, frame, {"yahoo": yahoo.SYMBOLS["SX5T"]}, {"yahoo": checks["sources"].get("yahoo", {}).get("archive_date")}, processed, accept=accept
    )
    checks["merge"] = result.as_dict()
    return result, checks


# VSTOXX, dividend points, ECB, Eurex futures
def build_vstoxx(root: Path = DATA_RAW, processed: Path = DATA_PROCESSED, accept: Collection[str] = ()) -> tuple[MergeResult, dict]:
    """Nine STOXX files -> wide frame date, V2TX, V6I1..V6I8 (vol in %, empty where a sub-index is not published).

    Weekends and TARGET closing days are dropped (the files repeat the previous print on Good Friday 2005).
    """
    series, missing, info = {}, [], {}
    for name in VSTOXX_COLUMNS:
        found = stoxx_files.read_archived(name, root)
        if found is None:
            missing.append(name)
            continue
        series[name] = found[0]
        info[name] = {**_series_summary(found[0]), "archive_date": found[1].isoformat()}
    if missing:
        raise MissingRawData(f"no archive for VSTOXX files {missing}: run `fetch_data.py fetch --source stoxx`")
    wide = pd.concat(series, axis=1).sort_index()
    keep = drop_weekends_and_target_days(pd.Series(0.0, index=wide.index)).index
    dropped = int(len(wide) - len(keep))
    wide = wide.loc[keep]
    frame = wide.reset_index().rename(columns={"index": "date"})
    frame.columns = ["date", *VSTOXX_COLUMNS]
    archive_date = max((i["archive_date"] for i in info.values()), default=None)
    result, logged = merge_source_file(Path(processed) / "vstoxx_term_structure.csv", frame, archive_date, processed, accept)
    return result, {"sources": info, "dropped_weekend_or_target_day": dropped, "merge": result.as_dict(), "revisions": logged}


def build_dividend_points(root: Path = DATA_RAW, processed: Path = DATA_PROCESSED, accept: Collection[str] = ()) -> tuple[MergeResult, dict]:
    """`h_sx5edd.txt` -> date, dividend_points (cumulative, base 0 on 2015-12-18); weekends and TARGET days dropped."""
    found = stoxx_files.read_archived("SX5EDD", root)
    if found is None:
        raise MissingRawData("no archive of h_sx5edd.txt: run `fetch_data.py fetch --source stoxx`")
    s, as_of = found
    s = drop_weekends_and_target_days(s)
    frame = pd.DataFrame({"date": s.index, "dividend_points": s.to_numpy()})
    decreases = int((np.diff(s.to_numpy()) < 0).sum())
    if decreases:
        log.warning("sx5edd: %d decreases in a cumulative series (corrections?)", decreases)
    result, logged = merge_source_file(Path(processed) / "sx5e_dividend_points.csv", frame, as_of.isoformat(), processed, accept)
    return result, {"source": {**_series_summary(s), "archive_date": as_of.isoformat(), "n_decreases": decreases}, "merge": result.as_dict(), "revisions": logged}


def build_ecb(root: Path = DATA_RAW, processed: Path = DATA_PROCESSED, accept: Collection[str] = ()) -> tuple[dict[str, MergeResult], dict]:
    """Latest ECB archive -> ecb_yield_curve.csv (long, both curves) and ecb_estr.csv."""
    frames, info, missing = [], {}, []
    for curve in ("aaa", "all"):
        found = ecb.read_archived(curve, root)
        if found is None:
            missing.append(curve)
            continue
        frames.append(found[0])
        info[curve] = {"rows": int(len(found[0])), "first_date": found[0]["date"].min().date().isoformat(), "last_date": found[0]["date"].max().date().isoformat(), "archive_date": found[1].isoformat()}
    estr = ecb.read_archived("estr", root)
    if estr is None:
        missing.append("estr")
    if missing:
        raise MissingRawData(f"no ECB archive for {missing}: run `fetch_data.py fetch --source ecb`")
    curve_date = max((i["archive_date"] for i in info.values()), default=None)
    curves, logged_curves = merge_source_file(Path(processed) / "ecb_yield_curve.csv", pd.concat(frames, ignore_index=True), curve_date, processed, accept)
    rates, logged_estr = merge_source_file(Path(processed) / "ecb_estr.csv", estr[0], estr[1].isoformat(), processed, accept)
    results = {"ecb_yield_curve": curves, "ecb_estr": rates}
    info["estr"] = {"rows": int(len(estr[0])), "first_date": estr[0]["date"].min().date().isoformat(), "last_date": estr[0]["date"].max().date().isoformat(), "archive_date": estr[1].isoformat()}
    return results, {"sources": info, "merge": {k: v.as_dict() for k, v in results.items()}, "revisions": logged_curves + logged_estr}


def build_fexd_settlements(root: Path = DATA_RAW, processed: Path = DATA_PROCESSED, accept: Collection[str] = ()) -> tuple[MergeResult, dict]:
    """Every archived FEXD overview -> fexd_settlements.csv (date, maturity, settle)."""
    frame = eurex_api.archived_fexd_settlements(root)
    if len(frame) == 0:
        raise MissingRawData("no archived FEXD overview: run `fetch_data.py fetch --source eurex`")
    result, logged = merge_source_file(Path(processed) / "fexd_settlements.csv", frame, frame["date"].max().date().isoformat(), processed, accept)
    return result, {"n_business_dates": int(frame["date"].nunique()), "merge": result.as_dict(), "revisions": logged}


def build_fesx_settlements(
    root: Path = DATA_RAW, processed: Path = DATA_PROCESSED, accept: Collection[str] = (), until: date | None = None
) -> tuple[MergeResult, dict]:
    """Every archived FESX overview -> fesx_settlements.csv (date, maturity, settle), index points.

    `until`: archived business dates after it are ignored (a frozen valuation date); the weekly refresh passes none.
    """
    frame = eurex_api.archived_fesx_settlements(root, until)
    if len(frame) == 0:
        raise MissingRawData("no archived FESX overview: run `fetch_data.py fetch --source eurex`")
    result, logged = merge_source_file(Path(processed) / "fesx_settlements.csv", frame, frame["date"].max().date().isoformat(), processed, accept)
    return result, {
        "n_business_dates": int(frame["date"].nunique()),
        "n_maturities_last_date": int((frame["date"] == frame["date"].max()).sum()),
        "until": until.isoformat() if until else None,
        "merge": result.as_dict(),
        "revisions": logged,
    }


# Worst-of basket
def legacy_basket_check(series: dict[str, pd.Series], root: Path = DATA_RAW) -> dict:
    """Per ticker: the built closes against the first chart JSON `<root>/yahoo/<ticker>.json` on common dates.

    The comparison is exact, neither side is rounded. `n_days_different` and `n_only_in_legacy` must stay 0;
    `n_only_in_new` grows with every refresh.
    """
    out = {}
    for t, new in series.items():
        path = yahoo.legacy_chart_path(t, root)
        if not path.exists():
            out[t] = {"available": False, "reason": f"{path.name} not found"}
            continue
        legacy = history.read_yahoo_chart(path, decimals=yahoo.decimals_for(t))
        common = legacy.index.intersection(new.index)
        diff = (legacy[common] - new[common]).abs()
        out[t] = {
            "available": True,
            "legacy_last_date": legacy.index[-1].date().isoformat() if len(legacy) else None,
            "n_common_days": int(len(common)),
            "max_abs_difference": float(diff.max()) if len(common) else None,
            "n_days_different": int((diff > 0).sum()),
            "dates_different": [d.date().isoformat() for d in diff.index[diff > 0][:50]],
            "n_only_in_legacy": int(len(legacy.index.difference(new.index))),
            "only_in_legacy": [d.date().isoformat() for d in legacy.index.difference(new.index)[:50]],
            "n_only_in_new": int(len(new.index.difference(legacy.index))),
        }
    return out


def _tickers_on_disk(path: Path) -> set[str]:
    """Tickers with at least one row in the processed basket file at `path`; empty when absent or unreadable."""
    if not Path(path).exists():
        return set()
    try:
        return set(read_series(Path(path), BASKET_CONTRACT)["ticker"].astype(str))
    except (SchemaError, ValueError, KeyError):
        return set()


def build_basket_closes(
    root: Path = DATA_RAW, processed: Path = DATA_PROCESSED, tickers: tuple[str, ...] | list[str] | None = None, accept: Collection[str] = ()
) -> tuple[MergeResult, dict]:
    """Yahoo closes of the basket stocks -> basket_closes.csv (date, ticker, close, source), bars as published.

    A ticker with no archive keeps its rows on disk and is named in `info["degraded"]`; MissingRawData when it has no
    row on disk either, or when no ticker has an archive.
    """
    tickers = list(tickers or yahoo.BASKET_SYMBOLS)
    path = Path(processed) / f"{BASKET_CONTRACT.name}.csv"
    found, missing = {}, []
    for t in tickers:
        f = yahoo.latest_close_series(t, root)
        if f is None or len(f[0]) == 0:
            missing.append(t)
        else:
            found[t] = f
    on_disk = _tickers_on_disk(path) if missing else set()
    lost = [t for t in missing if t not in on_disk]
    if lost or not found:
        raise MissingRawData(
            f"no Yahoo archive and no legacy chart JSON for basket ticker(s) {lost or missing}"
            + ("" if not on_disk else f" (rows in {path.name} kept only for {sorted(on_disk & set(missing))})")
            + ": run `fetch_data.py fetch --source yahoo`"
        )
    for t in missing:
        log.warning("build basket: %s has no Yahoo archive; its rows in %s are kept as they are (degraded)", t, path.name)
    frames, sources = [], {}
    for t, (s, info) in found.items():
        if not (np.isfinite(s.to_numpy()).all() and (s > 0).all()):
            raise SchemaError(f"basket {t}: non-finite or non-positive close after parsing")
        frames.append(pd.DataFrame({"date": s.index, "ticker": t, "close": s.to_numpy(dtype=float), "source": BASKET_SOURCE_LABELS[info["format"]]}))
        sources[t] = {**_series_summary(s), **info}
    frame = pd.concat(frames, ignore_index=True)
    result, logged = merge_logged(
        path, frame, {t: t for t in tickers}, {t: sources.get(t, {}).get("archive_date") for t in tickers}, processed, BASKET_CONTRACT, accept=accept
    )
    info = {
        "tickers": tickers,
        "degraded": missing,
        "decimals": {t: yahoo.decimals_for(t) for t in tickers},
        "sources": sources,
        "legacy_equality": legacy_basket_check({t: f[0] for t, f in found.items()}, root),
        "merge": result.as_dict(),
        "revisions": logged,
    }
    return result, info


BUILDERS = {
    "sx5e": build_sx5e_history,
    "sx5t": build_sx5t_history,
    "vstoxx": build_vstoxx,
    "ecb": build_ecb,
    "dividends": build_dividend_points,
    "fexd": build_fexd_settlements,
    "fesx": build_fesx_settlements,
    "basket": build_basket_closes,
}


def build_all(
    series: list[str] | None = None, root: Path = DATA_RAW, processed: Path = DATA_PROCESSED, accept_revisions: Collection[str] = ()
) -> dict[str, dict]:
    """Run the requested builders; a failure is recorded and the others still run.

    `accept_revisions`: processed file names (e.g. "vstoxx_term_structure.csv") whose wholesale vendor revision is
    accepted for this build.
    """
    out = {}
    for name in series or list(BUILDERS):
        try:
            result, info = BUILDERS[name](root=root, processed=processed, accept=tuple(accept_revisions))
        except (MissingRawData, SchemaError, HistoryShrinkError, ValueError, KeyError) as e:
            log.error("build %s: %s: %s", name, type(e).__name__, e)
            out[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            continue
        results = result if isinstance(result, dict) else {name: result}
        for r in results.values():
            log.info("build %s: %s", name, r.summary())
        out[name] = {"ok": True, "results": {k: v.as_dict() for k, v in results.items()}, "info": info}
    return out
