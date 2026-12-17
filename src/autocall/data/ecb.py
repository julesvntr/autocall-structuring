"""ECB Data Portal SDMX API: euro area government spot curves (dataflow YC) and the euro short-term rate (EST).

- YC keys `YC/B.U2.EUR.4F.<G_N_A|G_N_C>.SV_C_YM.SR_<tenor>` (AAA issuers, all issuers); EST key `EST/B.EU000A2X2A25.WT`;
- YC spot rates come in percent and are already continuously compounded, so `zero_rate` = OBS_VALUE / 100;
- EST is a simple ACT/360 overnight rate, stored as a decimal rounded to 8 places, and is not a zero rate;
- a full pull is archived as `yc_aaa.csv`, `yc_all.csv`, `estr.csv`, an incremental one as `<stem>_since<YYYYMMDD>.csv`.

Source: ECB (free reuse with attribution).
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from autocall.data.health import freshness, result
from autocall.data.http import Transport, http_get
from autocall.data.store import archive_dates, archive_dir, read_manifest, read_series, today_utc, write_raw
from autocall.results import DATA_PROCESSED, DATA_RAW

log = logging.getLogger(__name__)

SOURCE = "ecb"
BASE_URL = "https://data-api.ecb.europa.eu/service/data/"
TENORS: dict[str, float] = {
    "3M": 0.25,
    "6M": 0.5,
    **{f"{y}Y": float(y) for y in range(1, 11)},
    "15Y": 15.0,
    "20Y": 20.0,
    "30Y": 30.0,
}
CURVES = {"aaa": "G_N_A", "all": "G_N_C"}
ESTR_KEY = "EST/B.EU000A2X2A25.WT"
HEALTH_KEY = "YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_5Y"  # full detail, for the title check
COMPOUNDING = "continuous"
TITLE_MARKER = "continuous compounding"
FILES = {"aaa": "yc_aaa.csv", "all": "yc_all.csv", "estr": "estr.csv"}
INCREMENTAL_MARK = "_since"
KEYS = {"aaa": ("date", "curve", "tenor_years"), "all": ("date", "curve", "tenor_years"), "estr": ("date",)}
ESTR_DECIMALS = 8
INCREMENTAL_OVERLAP_DAYS = 30  # calendar days re-pulled before the last processed date, for revisions


def yc_key(curve: str) -> str:
    tenors = "+".join(f"SR_{t}" for t in TENORS)
    return f"YC/B.U2.EUR.4F.{CURVES[curve]}.SV_C_YM.{tenors}"


def series_url(key: str, *, start_period: str | None = None, updated_after: str | None = None, last_n: int | None = None, detail: str | None = "dataonly") -> str:
    params = ["format=csvdata"]
    if detail:
        params.append(f"detail={detail}")
    if start_period:
        params.append(f"startPeriod={start_period}")
    if updated_after:
        params.append("updatedAfter=" + updated_after.replace(":", "%3A").replace("+", "%2B"))
    if last_n:
        params.append(f"lastNObservations={int(last_n)}")
    return f"{BASE_URL}{key}?{'&'.join(params)}"


def archive_name(name: str, start_period: str | None = None) -> str:
    """FILES[name] for a full history, `<stem>_since<YYYYMMDD>.csv` for a pull from `start_period` (ISO date)."""
    if start_period is None:
        return FILES[name]
    stem, ext = FILES[name].rsplit(".", 1)
    return f"{stem}{INCREMENTAL_MARK}{date.fromisoformat(start_period):%Y%m%d}.{ext}"


def _incremental_pattern(name: str) -> re.Pattern:
    stem, ext = FILES[name].rsplit(".", 1)
    return re.compile(rf"^{re.escape(stem + INCREMENTAL_MARK)}(\d{{8}})\.{re.escape(ext)}$")


def to_continuous(rate: np.ndarray | float, compounding: str = COMPOUNDING) -> np.ndarray | float:
    """Decimal rate -> continuously compounded decimal. 'continuous': identity; 'annual': ln(1 + r)."""
    if compounding == "continuous":
        return rate
    if compounding == "annual":
        return np.log1p(rate)
    raise ValueError(f"unknown compounding {compounding!r}")


def parse_sdmx_csv(text: str) -> pd.DataFrame:
    """ECB `csvdata` text -> frame with at least KEY, TIME_PERIOD, OBS_VALUE (empty frame on an empty body)."""
    if not text.strip():
        return pd.DataFrame(columns=["KEY", "TIME_PERIOD", "OBS_VALUE"])
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    for col in ("KEY", "TIME_PERIOD", "OBS_VALUE"):
        if col not in df.columns:
            raise ValueError(f"ECB CSV without column {col}: {list(df.columns)[:8]}")
    return df


def parse_yield_curve(text: str, curve: str) -> pd.DataFrame:
    """YC csvdata of one curve -> long frame (date, curve, tenor_years, zero_rate), rates as decimals (continuous)."""
    if curve not in CURVES:
        raise ValueError(f"curve must be one of {list(CURVES)}")
    df = parse_sdmx_csv(text)
    if len(df) == 0:
        return pd.DataFrame(columns=["date", "curve", "tenor_years", "zero_rate"])
    tenor_code = df["KEY"].str.rsplit(".", n=1).str[-1].str.removeprefix("SR_")
    unknown = sorted(set(tenor_code) - set(TENORS))
    if unknown:
        raise ValueError(f"unknown tenor codes {unknown}")
    instrument = df["KEY"].str.split(".").str[5]
    if not (instrument == CURVES[curve]).all():
        raise ValueError(f"keys of curve {curve!r} must carry {CURVES[curve]}, found {sorted(set(instrument))}")
    value = pd.to_numeric(df["OBS_VALUE"].replace("", np.nan), errors="coerce")
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df["TIME_PERIOD"], format="%Y-%m-%d"),
            "curve": curve,
            "tenor_years": tenor_code.map(TENORS).astype(float),
            "zero_rate": to_continuous(value.to_numpy(dtype=float) / 100.0, COMPOUNDING),
        }
    )
    out = out[np.isfinite(out["zero_rate"])]
    return out.sort_values(["date", "curve", "tenor_years"]).reset_index(drop=True)


def parse_estr(text: str) -> pd.DataFrame:
    """EST csvdata -> frame (date, rate): the rate as a decimal rounded to ESTR_DECIMALS places."""
    df = parse_sdmx_csv(text)
    if len(df) == 0:
        return pd.DataFrame(columns=["date", "rate"])
    if not df["KEY"].str.startswith("EST.").all():
        raise ValueError(f"not an EST series: {sorted(set(df['KEY']))[:3]}")
    value = pd.to_numeric(df["OBS_VALUE"].replace("", np.nan), errors="coerce")
    rate = np.round(value.to_numpy(dtype=float) / 100.0, ESTR_DECIMALS)
    out = pd.DataFrame({"date": pd.to_datetime(df["TIME_PERIOD"], format="%Y-%m-%d"), "rate": rate})
    return out[np.isfinite(out["rate"])].sort_values("date").reset_index(drop=True)


def _parse(name: str, text: str) -> pd.DataFrame:
    return parse_estr(text) if name == "estr" else parse_yield_curve(text, name)


def incremental_start(processed: Path = DATA_PROCESSED, overlap_days: int = INCREMENTAL_OVERLAP_DAYS) -> str | None:
    """`startPeriod` for the next pull: last processed yield-curve date minus the overlap; None for a full pull."""
    path = Path(processed) / "ecb_yield_curve.csv"
    if not path.exists():
        return None
    last = read_series(path)["date"].max()
    if pd.isna(last):
        return None
    return (last.date() - timedelta(days=overlap_days)).isoformat()


def fetch(
    as_of: date | None = None,
    *,
    start_period: str | None = None,
    transport: Transport = http_get,
    root: Path = DATA_RAW,
) -> dict[str, dict]:
    """Archive the two curves and EST (one CSV each) under `as_of` (default today, UTC), from `start_period` if given."""
    as_of = as_of or today_utc()
    jobs = {"aaa": yc_key("aaa"), "all": yc_key("all"), "estr": ESTR_KEY}
    out = {}
    for name, key in jobs.items():
        url = series_url(key, start_period=start_period)
        resp = transport(url)
        ok = resp.ok
        if ok:
            try:
                frame = _parse(name, resp.text)
                ok = len(frame) > 0
                if not ok:
                    log.error("ecb %s: HTTP 200 but no observations", name)
            except ValueError as e:
                ok = False
                log.error("ecb %s: HTTP %d but unparsable (%s)", name, resp.status, e)
        else:
            log.error("ecb %s: HTTP %d", name, resp.status)
        filename = archive_name(name, start_period) + ("" if ok else ".failed")
        entry, changed = write_raw(SOURCE, as_of, filename, resp.content, url=url, status=resp.status, root=root)
        out[name] = {
            **entry,
            "file": filename,
            "ok": ok,
            "changed": changed,
            "latency_s": resp.latency_s,
            "start_period": start_period,
            "kind": "full" if start_period is None else "incremental",
        }
        log.info("ecb %s: %s, %d bytes, %s", name, "ok" if ok else "FAILED", len(resp.content), "written" if changed else "unchanged")
    return out


@dataclass(frozen=True)
class ArchivedPull:
    """One archived pull: file, folder date, manifest fetched_at (None when unknown), full history or not."""

    path: Path
    as_of: date
    fetched_at: str | None
    full: bool

    @property
    def order(self) -> tuple[datetime, date, str]:
        """Fetch time (UTC, 00:00 of the folder date when unknown), then folder date, name.

        The folder date alone would misorder a pull filed under an earlier folder with `--as-of`.
        """
        if self.fetched_at:
            t = datetime.fromisoformat(self.fetched_at)
            t = t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)
        else:
            t = datetime.combine(self.as_of, time.min, tzinfo=timezone.utc)
        return (t, self.as_of, self.path.name)


def archived_pulls(name: str, root: Path = DATA_RAW) -> list[ArchivedPull]:
    """Every successful archived pull of `name` in {"aaa", "all", "estr"}, full and incremental, in fetch order."""
    if name not in FILES:
        raise ValueError(f"name must be one of {list(FILES)}")
    pattern = _incremental_pattern(name)
    pulls = []
    for as_of in archive_dates(SOURCE, root):
        folder = archive_dir(SOURCE, as_of, root)
        files = read_manifest(folder)["files"]
        for f in folder.iterdir():
            full = f.name == FILES[name]
            if not (full or pattern.match(f.name)) or not f.is_file():
                continue
            pulls.append(ArchivedPull(f, as_of, (files.get(f.name) or {}).get("fetched_at"), full))
    return sorted(pulls, key=lambda p: p.order)


def read_archived(name: str, root: Path = DATA_RAW) -> tuple[pd.DataFrame, date] | None:
    """Latest full pull of `name` plus the later incremental pulls, and the newest archive date; None if never archived.

    Later pulls win on common keys (ECB revisions).
    """
    pulls = archived_pulls(name, root)
    if not pulls:
        return None
    last_full = max((i for i, p in enumerate(pulls) if p.full), default=0)
    used = pulls[last_full:]
    frames = [_parse(name, p.path.read_text()) for p in used]
    frame = pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames) else frames[-1]
    keys = list(KEYS[name])
    frame = frame.drop_duplicates(keys, keep="last").sort_values(keys).reset_index(drop=True)
    return frame, max(p.as_of for p in used)


def health(transport: Transport = http_get, today: date | None = None) -> dict:
    """AAA 5Y key reachable, parseable, titled 'continuous compounding', and recent."""
    url = series_url(HEALTH_KEY, last_n=1, detail=None)
    try:
        resp = transport(url)
    except Exception as e:  # noqa: BLE001
        return result(False, f"unreachable: {e}")
    if not resp.ok:
        return result(False, f"HTTP {resp.status}", resp.latency_s)
    try:
        df = parse_sdmx_csv(resp.text)
        frame = parse_yield_curve(resp.text, "aaa")
    except ValueError as e:
        return result(False, f"malformed: {e}", resp.latency_s)
    if len(frame) == 0:
        return result(False, "no observation returned", resp.latency_s)
    title = " ".join(df["TITLE_COMPL"].astype(str)) if "TITLE_COMPL" in df.columns else ""
    if TITLE_MARKER not in title.lower():
        return result(False, f"series title no longer says {TITLE_MARKER!r}: loader assumes {COMPOUNDING} compounding, review ecb.py", resp.latency_s)
    last = frame["date"].max().date()
    ok, detail = freshness(last, today)
    return result(ok, f"AAA 5Y = {frame['zero_rate'].iloc[-1] * 100:.4f}% ({COMPOUNDING}); {detail}", resp.latency_s, last)
