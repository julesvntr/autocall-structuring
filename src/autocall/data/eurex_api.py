"""Eurex website statistics endpoint: OESX option settlements, FEXD dividend futures, FESX index futures.

- `https://www.eurex.com/api/v1/overallstatistics/<productId>`: `filtertype=overview` (header `tradingDates`, about 21
  business dates; `dataRows` one row per expiry) and `filtertype=detail` (one expiry, calls and puts);
- a date outside the window answers HTTP 200 with an empty header: such payloads are never archived;
- archive `data/raw/eurex/<busdate>/`: `overview.json` + `oesx_<expiry>.json`, `fexd_overview.json`, `fesx_overview.json`;
  an archived file is never rewritten;
- the header `underlyingClosingPrice` is 0.0 on most past dates, so the spot comes from `data/processed/sx5e_history.csv`;
- FEXD and FESX settlements (`dSettle` per maturity, rounded to 2 decimals) are in the overview only.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from autocall.backtest.history import target_closing_days
from autocall.data.health import business_days_between, freshness, result
from autocall.data.http import Response, Transport, http_get
from autocall.data.store import archive_dates, archive_dir, parse_yyyymmdd, read_series, register_existing, today_utc, write_raw, yyyymmdd
from autocall.results import DATA_PROCESSED, DATA_RAW

log = logging.getLogger(__name__)

SOURCE = "eurex"
BASE_URL = "https://www.eurex.com/api/v1/overallstatistics/{product_id}"
PRODUCTS = {"OESX": 69660, "FEXD": 54036, "FESX": 34652}
OVERVIEW_FILE = {"OESX": "overview.json", "FEXD": "fexd_overview.json", "FESX": "fesx_overview.json"}
DEFAULT_PRODUCTS = ("OESX", "FEXD", "FESX")
FUTURES = ("FEXD", "FESX")  # the overview alone carries the settlements
PAUSE_S = 0.25  # seconds between requests


def overview_url(product_id: int, busdate: date | None = None) -> str:
    url = BASE_URL.format(product_id=product_id) + "?filtertype=overview"
    return url if busdate is None else f"{BASE_URL.format(product_id=product_id)}?busdate={yyyymmdd(busdate)}&filtertype=overview"


def detail_url(product_id: int, busdate: date, expiry: str, contract_type: str = "M") -> str:
    return (
        f"{BASE_URL.format(product_id=product_id)}?busdate={yyyymmdd(busdate)}&filtertype=detail"
        f"&productdate={expiry}&contracttype={contract_type}"
    )


def trading_dates(overview: dict) -> list[date]:
    """Business dates on offer, newest first (header strings 'dd-mm-yyyy 12:00')."""
    out = []
    for s in overview.get("header", {}).get("tradingDates", []) or []:
        d, m, y = s[:10].split("-")
        out.append(date(int(y), int(m), int(d)))
    return out


def has_data(overview: dict) -> bool:
    return bool(overview.get("dataRows"))


def monthly_expiries(overview: dict) -> list[str]:
    """Expiry dates 'YYYYMMDD' of the monthly contracts (contractType 'M'), ascending."""
    return sorted(r["date"] for r in overview.get("dataRows", []) if r.get("contractType") == "M")


def parse_futures(overview: dict, business_date: date) -> pd.DataFrame:
    """Futures overview (FEXD, FESX) -> frame (date, maturity, settle), positive settlements only.

    `settle` is rounded to 2 decimals: the payload carries float noise (172.30000000000007) on a 0.1 tick.
    """
    rows = []
    for r in overview.get("dataRows", []):
        settle = float(r.get("dSettle") or 0.0)
        if settle > 0.0:
            rows.append({"date": pd.Timestamp(business_date), "maturity": pd.Timestamp(parse_yyyymmdd(r["date"])), "settle": round(settle, 2)})
    if not rows:
        return pd.DataFrame(columns=["date", "maturity", "settle"])
    return pd.DataFrame(rows).sort_values(["date", "maturity"]).reset_index(drop=True)


def parse_fexd(overview: dict, business_date: date) -> pd.DataFrame:
    return parse_futures(overview, business_date)


def parse_fesx(overview: dict, business_date: date) -> pd.DataFrame:
    """FESX overview -> frame (date, maturity, settle) in index points."""
    return parse_futures(overview, business_date)


def parse_oesx_chain(payload: dict, expiry: str | None = None) -> pd.DataFrame:
    """OESX detail payload -> long frame (expiry, call_or_put, strike, settle, open_interest, volume), zero settles dropped."""
    expiry = expiry or payload.get("header", {}).get("date")
    rows = []
    for side in ("dataRowsCall", "dataRowsPut"):
        for r in payload.get(side, []) or []:
            settle = float(r.get("dSettle") or 0.0)
            if settle > 0.0:
                rows.append(
                    {
                        "expiry": pd.Timestamp(parse_yyyymmdd(expiry)),
                        "call_or_put": r.get("callOrPut"),
                        "strike": float(r["strike"]),
                        "settle": settle,
                        "open_interest": float(r.get("openInterest") or 0.0),
                        "volume": float(r.get("volume") or 0.0),
                    }
                )
    cols = ["expiry", "call_or_put", "strike", "settle", "open_interest", "volume"]
    return pd.DataFrame(rows, columns=cols).sort_values(["expiry", "call_or_put", "strike"]).reset_index(drop=True)


def _get_json(transport: Transport, url: str) -> tuple[dict, Response]:
    resp = transport(url)
    if not resp.ok:
        raise RuntimeError(f"HTTP {resp.status} for {url}")
    try:
        payload = json.loads(resp.content)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"malformed JSON from {url}: {e}") from e
    if not isinstance(payload, dict):
        raise RuntimeError(f"unexpected payload type {type(payload).__name__} from {url}")
    return payload, resp


@dataclass
class FetchReport:
    business_date: date | None
    requests: int = 0
    files_written: int = 0
    files_unchanged: int = 0
    skipped: list[str] = field(default_factory=list)
    files_kept: int = 0

    def summary(self) -> str:
        d = self.business_date.isoformat() if self.business_date else "n/a"
        s = f"eurex {d}: {self.requests} requests, {self.files_written} files written, {self.files_unchanged} unchanged"
        if self.files_kept:
            s += f", {self.files_kept} kept as archived (the re-download differs, the archive is never rewritten)"
        return s + (f", skipped {self.skipped}" if self.skipped else "")


def fetch(
    as_of: date | None = None,
    *,
    products: Sequence[str] = DEFAULT_PRODUCTS,
    transport: Transport = http_get,
    root: Path = DATA_RAW,
    pause_s: float = PAUSE_S,
    sleep: Callable[[float], None] = time.sleep,
    overview: tuple[dict, Response] | None = None,
) -> FetchReport:
    """Archive one business date (the latest when `as_of` is None) for the given products.

    `overview` may carry the latest OESX overview (payload, response) already fetched; it is reused only when it
    is the overview of `as_of`. Raises when the date is outside the window offered by Eurex. A product with an
    empty payload is skipped. An archived file is never rewritten; a differing re-download counts in `files_kept`.
    """
    report = FetchReport(as_of)
    oesx_id = PRODUCTS["OESX"]
    if overview is not None and (as_of is None or trading_dates(overview[0])[:1] == [as_of]):
        overview, resp = overview
        overview_requested = resp.url or overview_url(oesx_id)  # the latest overview was requested without busdate
    else:
        overview_requested = overview_url(oesx_id, as_of)
        overview, resp = _get_json(transport, overview_requested)
        report.requests += 1
    dates = trading_dates(overview)
    if not dates:
        raise RuntimeError("Eurex overview without tradingDates: endpoint changed or blocked")
    if as_of is None:
        as_of = dates[0]
        report.business_date = as_of
    elif as_of not in dates:
        raise ValueError(f"{as_of.isoformat()} is not among the {len(dates)} business dates offered by Eurex ({dates[-1]}..{dates[0]})")

    def _save(name: str, content: bytes, url: str, status: int) -> None:
        entry, changed = write_raw(SOURCE, as_of, name, content, url=url, status=status, root=root, immutable=True)
        if changed:
            report.files_written += 1
        elif entry.get("kept_original"):
            report.files_kept += 1
        else:
            report.files_unchanged += 1

    if "OESX" in products:
        if not has_data(overview):
            report.skipped.append("OESX")
            log.warning("eurex OESX %s: empty payload, nothing archived", as_of)
        else:
            # Expiry files first, overview.json last: the overview marks the snapshot as complete, so an
            # interrupted run leaves a folder without it and the date is fetched again.
            for expiry in monthly_expiries(overview):
                sleep(pause_s)
                url = detail_url(oesx_id, as_of, expiry)
                payload, r = _get_json(transport, url)
                report.requests += 1
                if "dataRowsCall" not in payload and "dataRowsPut" not in payload:
                    log.warning("eurex OESX %s expiry %s: no option rows in payload, file not written", as_of, expiry)
                    continue
                _save(f"oesx_{expiry}.json", r.content, url, r.status)
            _save(OVERVIEW_FILE["OESX"], resp.content, overview_requested, resp.status)
    for product in FUTURES:
        if product not in products:
            continue
        sleep(pause_s)
        url = overview_url(PRODUCTS[product], as_of)
        payload, r = _get_json(transport, url)
        report.requests += 1
        if not has_data(payload):
            report.skipped.append(product)
            log.warning("eurex %s %s: empty payload, nothing archived", product, as_of)
        else:
            _save(OVERVIEW_FILE[product], r.content, url, r.status)
    log.info(report.summary())
    return report


def oesx_snapshot_complete(folder: Path) -> bool:
    """True when `overview.json` parses and every monthly expiry it lists has its `oesx_<expiry>.json`."""
    path = Path(folder) / OVERVIEW_FILE["OESX"]
    if not path.exists():
        return False
    try:
        expiries = monthly_expiries(json.loads(path.read_text()))
    except (OSError, ValueError, TypeError, AttributeError):
        return False
    return bool(expiries) and all((Path(folder) / f"oesx_{e}.json").exists() for e in expiries)


def archived_products(business_date: date, root: Path = DATA_RAW) -> set[str]:
    """Products whose snapshot of `business_date` is complete (a partial OESX folder counts as missing)."""
    folder = archive_dir(SOURCE, business_date, root)
    out = {product for product in FUTURES if (folder / OVERVIEW_FILE[product]).exists()}
    if oesx_snapshot_complete(folder):
        out.add("OESX")
    return out


class FetchFailed(RuntimeError):
    """Business dates failed in `fetch_missing_days`; the other dates were archived first.

    `failures` maps each failed date to its exception, `reports` holds the `FetchReport` of the others.
    """

    def __init__(self, failures: dict[date, Exception], reports: list[FetchReport]):
        self.failures, self.reports = dict(failures), list(reports)
        detail = "; ".join(f"{d.isoformat()}: {type(e).__name__}: {e}" for d, e in sorted(self.failures.items()))
        super().__init__(
            f"eurex: {len(self.failures)} business date(s) failed ({detail}); {len(self.reports)} other date(s) attempted and archived "
            "(a failed date is fetched again by the next run while it stays in the API window)"
        )


def fetch_missing_days(
    *,
    products: Sequence[str] = DEFAULT_PRODUCTS,
    transport: Transport = http_get,
    root: Path = DATA_RAW,
    pause_s: float = PAUSE_S,
    sleep: Callable[[float], None] = time.sleep,
) -> list[FetchReport]:
    """Archive every business date Eurex offers that is not archived yet (per product), oldest first.

    The window is about 21 business days, so a weekly job loses no day. Complete snapshots cost no request; an
    incomplete folder is fetched again. A failing date is recorded and the others go on; one `FetchFailed` is
    raised at the end. A failure of the latest-overview listing raises at once.
    """
    latest = _get_json(transport, overview_url(PRODUCTS["OESX"]))
    dates = trading_dates(latest[0])
    reports: list[FetchReport] = []
    failures: dict[date, Exception] = {}
    for d in sorted(dates):
        missing = [p for p in products if p not in archived_products(d, root)]
        if not missing:
            continue
        try:
            reports.append(fetch(d, products=missing, transport=transport, root=root, pause_s=pause_s, sleep=sleep, overview=latest))
        except Exception as exc:  # noqa: BLE001 - isolated per date, re-raised in aggregate below
            log.error("eurex %s: %s: %s (the other dates are still archived)", d, type(exc).__name__, exc)
            failures[d] = exc
        sleep(pause_s)
    if not reports and not failures:
        log.info("eurex: all %d offered business dates already archived, nothing to do", len(dates))
    index_legacy_snapshots(root)
    if failures:
        raise FetchFailed(failures, reports) from next(iter(failures.values()))
    return reports


def index_legacy_snapshots(root: Path = DATA_RAW) -> int:
    """Manifest entries (status and fetched_at null) for snapshot files that have none."""
    added = 0
    for d in archive_dates(SOURCE, root):
        folder = archive_dir(SOURCE, d, root)
        urls: dict[str, str | None] = {OVERVIEW_FILE[p]: overview_url(PRODUCTS[p], d) for p in DEFAULT_PRODUCTS}
        for f in folder.glob("oesx_*.json"):
            urls[f.name] = detail_url(PRODUCTS["OESX"], d, f.stem.split("_")[1])
        added += register_existing(SOURCE, d, urls, root)
    return added


def official_close(business_date: date, processed: Path = DATA_PROCESSED) -> float:
    """SX5E close of `business_date` from `data/processed/sx5e_history.csv`.

    The overview header's `underlyingClosingPrice` is reliable only for the latest business date (0.0 on most past
    ones), so past snapshots take the spot from here. Raises KeyError when the date is missing.
    """
    path = Path(processed) / "sx5e_history.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `fetch_data.py build --series sx5e`")
    frame = read_series(path).set_index("date")
    ts = pd.Timestamp(business_date)
    if ts not in frame.index:
        raise KeyError(f"no SX5E close for {business_date.isoformat()} in {path.name} (last {frame.index[-1].date()})")
    return float(frame.loc[ts, "close"])


def archived_futures_settlements(product: str, root: Path = DATA_RAW, until: date | None = None) -> pd.DataFrame:
    """Every archived overview of a futures `product` (FEXD, FESX) -> (date, maturity, settle) rows.

    `until` drops the business dates after it. Empty frame without any archive.
    """
    if product not in FUTURES:
        raise ValueError(f"{product!r} is not a futures product of this archive {FUTURES}")
    frames = []
    for d in archive_dates(SOURCE, root, containing=OVERVIEW_FILE[product]):
        if until is not None and d > until:
            continue
        payload = json.loads((archive_dir(SOURCE, d, root) / OVERVIEW_FILE[product]).read_text())
        frames.append(parse_futures(payload, d))
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=["date", "maturity", "settle"])
    return pd.concat(frames, ignore_index=True)


def archived_fexd_settlements(root: Path = DATA_RAW) -> pd.DataFrame:
    return archived_futures_settlements("FEXD", root)


def archived_fesx_settlements(root: Path = DATA_RAW, until: date | None = None) -> pd.DataFrame:
    return archived_futures_settlements("FESX", root, until)


def add_business_days(start: date, n: int) -> date:
    """The TARGET business day `n` >= 0 business days after `start`."""
    if n < 0:
        raise ValueError("n must be >= 0")
    closing = set(target_closing_days(range(start.year, start.year + 2 + n // 200)).date)
    d, done = start, 0
    while done < n:
        d += timedelta(days=1)
        if d.weekday() < 5 and d not in closing:
            done += 1
    return d


def _header_dates(folder: Path) -> list[date]:
    """`tradingDates` of the OESX overview of one archive folder; [] when the file is absent or unreadable."""
    path = Path(folder) / OVERVIEW_FILE["OESX"]
    if not path.exists():
        return []
    try:
        return trading_dates(json.loads(path.read_text()))
    except (OSError, ValueError, TypeError, AttributeError):
        log.warning("eurex archive: %s is unreadable, its header is ignored", path)
        return []


def archive_status(root: Path = DATA_RAW, today: date | None = None) -> dict:
    """Health of the raw OESX archive: complete dates, gaps, and the margin before the API window closes.

    `margin_business_days` = dates offered by the newest header minus 1 (the oldest is empty), minus the TARGET business
    days in (last complete date, today]: how long the first unarchived date stays fetchable; 0 or less, it may be gone.
    """
    today = today or today_utc()
    archived = archive_dates(SOURCE, root)
    complete = [d for d in archived if oesx_snapshot_complete(archive_dir(SOURCE, d, root))]
    partial = [d for d in archived if d not in set(complete)]
    calendar: set[date] = set()
    newest_header: list[date] = []
    header_of: date | None = None
    for d in archived:
        header = _header_dates(archive_dir(SOURCE, d, root))
        calendar.update(header)
        if header:
            newest_header, header_of = header, d  # `archived` is ascending: the last readable header wins
    status: dict = {
        "today": today.isoformat(),
        "n_archived_folders": len(archived),
        "n_complete": len(complete),
        "complete_dates": [d.isoformat() for d in complete],
        "partial_dates": [d.isoformat() for d in partial],
        "first": None,
        "last": None,
        "gaps": [],
        "window_size": len(newest_header) or None,
        "usable_window": len(newest_header) - 1 if newest_header else None,
        "header_of": header_of.isoformat() if header_of else None,
        "business_days_since_last": None,
        "margin_business_days": None,
        "first_unarchived": None,
        "first_unarchived_leaves_api": None,
        "margin_zero_date": None,
    }
    if not complete:
        return status
    first, last = complete[0], complete[-1]
    known = set(complete)
    expected = {d for d in calendar | set(partial) if first <= d <= last}
    status.update(first=first.isoformat(), last=last.isoformat(), gaps=[d.isoformat() for d in sorted(expected - known)])
    status["first_unarchived"] = add_business_days(last, 1).isoformat()
    since = business_days_between(last, today)
    status["business_days_since_last"] = since
    if status["usable_window"] is not None:
        status["first_unarchived_leaves_api"] = add_business_days(add_business_days(last, 1), status["usable_window"]).isoformat()
        margin = status["usable_window"] - since
        status["margin_business_days"] = margin
        status["margin_zero_date"] = add_business_days(today, margin).isoformat() if margin >= 0 else None
    return status


def health(transport: Transport = http_get, today: date | None = None) -> dict:
    """The latest OESX overview is reachable, well-formed and recent."""
    url = overview_url(PRODUCTS["OESX"])
    try:
        resp = transport(url)
    except Exception as e:  # noqa: BLE001
        return result(False, f"unreachable: {e}")
    if not resp.ok:
        return result(False, f"HTTP {resp.status}", resp.latency_s)
    try:
        payload = json.loads(resp.content)
        dates = trading_dates(payload)
    except (json.JSONDecodeError, ValueError, KeyError, AttributeError) as e:
        return result(False, f"malformed payload: {e}", resp.latency_s)
    if not dates or not has_data(payload):
        return result(False, "payload without tradingDates or dataRows", resp.latency_s)
    ok, detail = freshness(dates[0], today)
    return result(ok, f"{len(dates)} business dates offered; {detail}", resp.latency_s, dates[0])
