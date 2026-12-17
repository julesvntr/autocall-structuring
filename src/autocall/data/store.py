"""Raw archive writer and processed-CSV merger.

- Raw archive `data/raw/<source>/<YYYYMMDD>/<file>` plus `manifest.json` (url, status, fetched_at UTC, sha256, bytes);
  a file takes other bytes only from a re-fetch on the same UTC day, and never in the `immutable` Eurex folders.
- Processed CSVs: UTF-8, ISO dates, sorted unique keys, shortest round-trip floats; a merge never shrinks a file.
- A vendor revision of more than REVISION_SHARE_LIMIT of a series' rows (and at least REVISION_MIN_ROWS) is wholesale:
  `RevisionError` unless accepted, and then only as a whole-group replacement.
- `Contract.bounds` are wide screens; a x100 or /100 unit change is caught by `check_units` (median |new / reference|
  per series beyond UNIT_RATIO_LIMIT), which `accept_revision` does not waive. Paths in JSON are repository-relative.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from autocall.results import DATA_PROCESSED, DATA_RAW, ROOT

log = logging.getLogger(__name__)

MANIFEST = "manifest.json"
FLOAT_ATOL = 1e-9  # two stored floats closer than this are "unchanged" (CSV round-trip noise)
REVISION_SHARE_LIMIT = 0.05  # share of a series' rows on disk that a refresh may revise row by row
REVISION_MIN_ROWS = 10
REVISION_WHOLE_FILE = "*"
BUILD_CHECKS_FILE = "build_checks.json"
UNIT_RATIO_LIMIT = 30.0  # a median |new / reference| beyond it, or under its inverse, is a unit change


# Contracts
@dataclass(frozen=True)
class Contract:
    """Schema of one processed CSV: column order, key columns, dtype per column (date | float | str).

    `revision_group` names the vendor series of a row (none: the whole file); `bounds` are inclusive; `unit_floors`: no
    unit check where |reference| is at or under the floor; `unit_series`: key columns (not `date`) of one unit-check series.
    `revision_labels`: labels under the revision guard (None: all); `auto_accept_group_replacement` accepts a wholesale
    revision that carries the group's whole history (stock splits).
    """

    name: str
    columns: tuple[str, ...]
    key: tuple[str, ...]
    dtypes: dict[str, str]
    revision_group: str | None = None
    revision_labels: tuple[str, ...] | None = None
    auto_accept_group_replacement: bool = False
    bounds: dict[str, tuple[float, float]] | None = None
    unit_floors: dict[str, float] | None = None
    unit_series: tuple[str, ...] = ()

    @property
    def path(self) -> Path:
        return DATA_PROCESSED / f"{self.name}.csv"


def _contract(
    name: str,
    columns: Sequence[str],
    key: Sequence[str],
    *,
    revision_group: str | None = None,
    revision_labels: Sequence[str] | None = None,
    auto_accept_group_replacement: bool = False,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    unit_floors: Mapping[str, float] | None = None,
    unit_series: Sequence[str] = (),
    **dtypes: str,
) -> Contract:
    types = {c: "float" for c in columns}
    types["date"] = "date"
    types.update(dtypes)
    labels = tuple(revision_labels) if revision_labels is not None else None
    if not set(unit_series) <= set(key) - {"date"}:
        raise ValueError(f"{name}: unit_series {list(unit_series)} must be key columns other than date {list(key)}")
    return Contract(
        name,
        tuple(columns),
        tuple(key),
        types,
        revision_group,
        labels,
        auto_accept_group_replacement,
        dict(bounds) if bounds else None,
        dict(unit_floors) if unit_floors else None,
        tuple(unit_series),
    )


VSTOXX_COLUMNS = ("V2TX", "V6I1", "V6I2", "V6I3", "V6I4", "V6I5", "V6I6", "V6I7", "V6I8")
# Plausibility bounds: wide screens around what the series have printed (VSTOXX 9.5 to 120.8 vol points, ECB zero
# rates -1% to 5.8% and ESTR -0.6% to 3.9% as decimals, SX5T 553 to 16273, cumulated dividend points 0 to 1423,
# FEXD settlements 17.9 to 197, FESX 6053 to 6552). They catch both a x100 and a /100 change only for VSTOXX and FESX
# (high < 100 x low); for the others a /100 stays in range (a rate, a settlement or dividend point near 0, SX5T / 100
# above 100), and the unit check (`unit_floors`) covers both directions.
VSTOXX_BOUNDS = (3.0, 200.0)  # vol points
RATE_BOUNDS = (-0.05, 0.20)  # decimals
# Unit-check floors: |reference| at or below them is not compared. Rates: 0.1 % (10 bp), below which a day-to-day
# ratio is noise; index points: 1 point; cumulated dividend points: 100, since near the 2015-12-18 base a ratio over a
# long gap can reach 46 (2.6 to 121 points in a year).
RATE_UNIT_FLOOR = 0.001  # decimals
POINTS_UNIT_FLOOR = 1.0  # index points
DIVIDEND_POINTS_UNIT_FLOOR = 100.0  # cumulated dividend points
# Unit-check series (`unit_series`): one median per ECB curve (each curve is its own request, so one can change unit
# alone), pooled over its tenors because a median per tenor would refuse genuine moves (the all-issuer 5y on 2020-03-26,
# the AAA 10y on 2016-09-08); one median per FEXD maturity.

CONTRACTS: dict[str, Contract] = {
    c.name: c
    for c in (
        _contract(
            "sx5e_history", ("date", "close", "source"), ("date",), revision_group="source", revision_labels=("yahoo",), unit_floors={"close": POINTS_UNIT_FLOOR}, source="str"
        ),
        _contract(
            "sx5t_history",
            ("date", "close", "source"),
            ("date",),
            revision_group="source",
            revision_labels=("yahoo",),
            bounds={"close": (100.0, 1e6)},
            unit_floors={"close": POINTS_UNIT_FLOOR},
            source="str",
        ),
        _contract("vstoxx_term_structure", ("date", *VSTOXX_COLUMNS), ("date",), bounds={c: VSTOXX_BOUNDS for c in VSTOXX_COLUMNS}),
        _contract(
            "ecb_yield_curve",
            ("date", "curve", "tenor_years", "zero_rate"),
            ("date", "curve", "tenor_years"),
            bounds={"zero_rate": RATE_BOUNDS},
            unit_floors={"zero_rate": RATE_UNIT_FLOOR},
            unit_series=("curve",),
            curve="str",
        ),
        _contract("ecb_estr", ("date", "rate"), ("date",), bounds={"rate": RATE_BOUNDS}, unit_floors={"rate": RATE_UNIT_FLOOR}),
        _contract(
            "sx5e_dividend_points",
            ("date", "dividend_points"),
            ("date",),
            bounds={"dividend_points": (0.0, 20000.0)},
            unit_floors={"dividend_points": DIVIDEND_POINTS_UNIT_FLOOR},
        ),
        _contract(
            "fexd_settlements",
            ("date", "maturity", "settle"),
            ("date", "maturity"),
            bounds={"settle": (0.0, 1000.0)},
            unit_floors={"settle": POINTS_UNIT_FLOOR},
            unit_series=("maturity",),
            maturity="date",
        ),
        # FESX: one row per business date and quarterly maturity, in index points
        _contract("fesx_settlements", ("date", "maturity", "settle"), ("date", "maturity"), bounds={"settle": (1000.0, 30000.0)}, maturity="date"),
        # worst-of basket: a stock split re-adjusts a whole ticker, accepted when the refresh carries its whole history
        _contract(
            "basket_closes", ("date", "ticker", "close", "source"), ("date", "ticker"), revision_group="ticker", auto_accept_group_replacement=True, ticker="str", source="str"
        ),
    )
}


class SchemaError(ValueError):
    """A frame does not match its processed-file contract."""


class HistoryShrinkError(RuntimeError):
    """A merge would leave fewer rows than the file on disk, or drop one of its duplicated keys."""


class RevisionError(HistoryShrinkError):
    """A wholesale vendor revision not accepted, or not carrying the whole history of its series."""


class PlausibilityError(SchemaError):
    """A value a merge would write lies outside the bounds of its contract."""


class UnitChangeError(PlausibilityError):
    """The values a merge would write are about 100 times (or 1/100 of) the values on disk."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def today_utc() -> date:
    return utc_now().date()


def yyyymmdd(d: date) -> str:
    return d.strftime("%Y%m%d")


def parse_yyyymmdd(s: str) -> date:
    return date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def repo_relative(path: Path | str) -> str:
    """`path` relative to the repository root when it lies inside it, else as given."""
    p = Path(path)
    absolute = p if p.is_absolute() else ROOT / p
    try:
        return absolute.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


# Raw archive
def archive_dir(source: str, as_of: date, root: Path = DATA_RAW) -> Path:
    return Path(root) / source / yyyymmdd(as_of)


def read_manifest(folder: Path) -> dict:
    path = Path(folder) / MANIFEST
    if not path.exists():
        return {"files": {}}
    data = json.loads(path.read_text())
    data.setdefault("files", {})
    return data


def _write_manifest(folder: Path, manifest: dict) -> None:
    path = Path(folder) / MANIFEST
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def sha256_hex(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _utc_day(value: datetime | str | None) -> date | None:
    """UTC calendar day of a fetch time (a datetime or a manifest string; naive means UTC); None when unknown."""
    if value is None:
        return None
    try:
        moment = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return (moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)).astimezone(timezone.utc).date()


def write_raw(
    source: str,
    as_of: date,
    filename: str,
    content: bytes,
    *,
    url: str,
    status: int | None,
    root: Path = DATA_RAW,
    fetched_at: datetime | None = None,
    immutable: bool = False,
) -> tuple[dict, bool]:
    """Archive `content` as `<root>/<source>/<YYYYMMDD>/<filename>` and record it in the manifest; returns (entry, changed).

    Same bytes keep their fetched_at. Other bytes are not written (`kept_original` True, `refetched_sha256` set), except
    on a re-fetch the same UTC day as the recorded fetch outside `immutable` folders.
    """
    folder = archive_dir(source, as_of, root)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(folder)
    manifest.setdefault("source", source)
    manifest.setdefault("as_of", as_of.isoformat())
    digest = sha256_hex(content)
    target = folder / filename
    previous = manifest["files"].get(filename)
    if previous is not None and previous.get("sha256") == digest and target.exists():
        return previous, False
    now = fetched_at or utc_now()
    if target.exists():
        on_disk = sha256_hex(target.read_bytes())
        if on_disk != digest and (immutable or previous is None or _utc_day(previous.get("fetched_at")) != _utc_day(now)):
            kept = dict(previous) if previous is not None else {"url": None, "status": None, "fetched_at": None, "sha256": on_disk, "bytes": target.stat().st_size}
            log.warning(
                "%s/%s/%s: archived file kept, the re-download differs (sha256 %s on disk, %s not written; fetched %s, now %s)",
                source, yyyymmdd(as_of), filename, on_disk[:12], digest[:12], kept.get("fetched_at"), now.isoformat(timespec="seconds"),
            )
            return {**kept, "kept_original": True, "refetched_sha256": digest}, False
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(target)
    entry = {
        "url": url,
        "status": status,
        "fetched_at": now.isoformat(timespec="seconds"),
        "sha256": digest,
        "bytes": len(content),
    }
    manifest["files"][filename] = entry
    _write_manifest(folder, manifest)
    return entry, True


def register_existing(source: str, as_of: date, urls: dict[str, str | None], root: Path = DATA_RAW) -> int:
    """Add manifest entries for files already in the folder but not fetched by this package; returns the count.

    sha256 and bytes are measured; status and fetched_at are stored as null.
    """
    folder = archive_dir(source, as_of, root)
    if not folder.exists():
        return 0
    manifest = read_manifest(folder)
    manifest.setdefault("source", source)
    manifest.setdefault("as_of", as_of.isoformat())
    added = 0
    for f in sorted(folder.iterdir()):
        if f.name == MANIFEST or f.name.endswith(".tmp") or f.name in manifest["files"] or not f.is_file():
            continue
        content = f.read_bytes()
        manifest["files"][f.name] = {
            "url": urls.get(f.name),
            "status": None,
            "fetched_at": None,
            "sha256": sha256_hex(content),
            "bytes": len(content),
            "note": "pre-existing file; manifest entry reconstructed, fetch details unknown",
        }
        added += 1
    if added:
        _write_manifest(folder, manifest)
    return added


def archive_dates(source: str, root: Path = DATA_RAW, containing: str | None = None) -> list[date]:
    """Archived dates for `source`, ascending; with `containing`, only folders holding that file."""
    base = Path(root) / source
    if not base.exists():
        return []
    out = []
    for d in base.iterdir():
        if not (d.is_dir() and len(d.name) == 8 and d.name.isdigit()):
            continue
        if containing is not None and not (d / containing).exists():
            continue
        out.append(parse_yyyymmdd(d.name))
    return sorted(out)


def latest_archive(source: str, containing: str, root: Path = DATA_RAW) -> tuple[Path, date] | None:
    """Most recent archive folder of `source` that holds `containing`, with its date."""
    dates = archive_dates(source, root, containing)
    if not dates:
        return None
    return archive_dir(source, dates[-1], root), dates[-1]


# Processed CSV
def _coerce(frame: pd.DataFrame, contract: Contract | None, keys: Sequence[str]) -> pd.DataFrame:
    df = frame.copy()
    if contract is not None:
        missing = [c for c in contract.columns if c not in df.columns]
        extra = [c for c in df.columns if c not in contract.columns]
        if missing or extra:
            raise SchemaError(f"{contract.name}: columns {list(df.columns)} do not match contract {list(contract.columns)}")
        df = df[list(contract.columns)]
        dtypes = contract.dtypes
    else:
        dtypes = {c: ("date" if c == "date" else "float") for c in df.columns}
        for k in keys:
            if k not in df.columns:
                raise SchemaError(f"key column {k!r} missing from {list(df.columns)}")
        dtypes.update({k: "str" for k in keys if k != "date" and not pd.api.types.is_numeric_dtype(df[k])})
    for col in df.columns:
        kind = dtypes.get(col, "float")
        if kind == "date":
            parsed = pd.to_datetime(df[col], format="%Y-%m-%d", errors="coerce") if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]) else pd.to_datetime(df[col], errors="coerce")
            if parsed.isna().any() and df[col].notna().any():
                bad = df[col][parsed.isna() & df[col].notna()].head(3).tolist()
                raise SchemaError(f"column {col!r}: unparsable ISO dates {bad}")
            df[col] = parsed.dt.normalize()
        elif kind == "float":
            s = df[col]
            if s.dtype == object or pd.api.types.is_string_dtype(s):
                s = s.replace("", np.nan)
            df[col] = pd.to_numeric(s, errors="raise").astype(float)
        else:
            df[col] = df[col].astype(str)
    for k in keys:
        if df[k].isna().any():
            raise SchemaError(f"key column {k!r} holds null values")
    return df.sort_values(list(keys), kind="mergesort").reset_index(drop=True)


def validate_frame(frame: pd.DataFrame, contract: Contract | None = None, key: str | Sequence[str] = "date") -> pd.DataFrame:
    """Coerce dtypes, check columns against the contract, require unique non-null keys; returns a sorted copy."""
    keys = _keys(key, contract)
    df = _coerce(frame, contract, keys)
    dup = df.duplicated(list(keys), keep=False)
    if dup.any():
        raise SchemaError(f"duplicated keys: {df.loc[dup, list(keys)].head(3).to_dict('records')}")
    return df


def _keys(key: str | Sequence[str], contract: Contract | None) -> tuple[str, ...]:
    if contract is not None:
        return contract.key
    return (key,) if isinstance(key, str) else tuple(key)


def read_series(path: Path, contract: Contract | None = None, key: str | Sequence[str] = "date") -> pd.DataFrame:
    """Processed CSV -> typed frame (dates as Timestamps, floats as float). Does not check duplicates."""
    path = Path(path)
    contract = contract or CONTRACTS.get(path.stem)
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    return _coerce(raw, contract, _keys(key, contract))


def _to_csv_bytes(frame: pd.DataFrame, contract: Contract | None) -> bytes:
    out = frame.copy()
    for col in out.columns:
        kind = contract.dtypes.get(col) if contract is not None else ("date" if col == "date" else None)
        if kind == "date" or pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = pd.to_datetime(out[col]).dt.strftime("%Y-%m-%d")
    return out.to_csv(index=False, lineterminator="\n").encode("utf-8")


def write_series(path: Path, frame: pd.DataFrame, contract: Contract | None = None) -> None:
    """Atomic write of a validated frame (callers normally go through `merge_series`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    tmp.write_bytes(_to_csv_bytes(frame, contract))
    tmp.replace(path)


@dataclass(frozen=True)
class MergeResult:
    path: str
    rows_before: int
    rows_after: int
    appended: int
    changed: int
    unchanged: int
    missing_in_new: int
    written: bool
    first_date: str | None
    last_date: str | None
    revisions: tuple[dict, ...] = ()

    @property
    def no_change(self) -> bool:
        return not self.written

    def summary(self) -> str:
        if self.no_change:
            return f"{self.path}: no change ({self.rows_after} rows, {self.first_date}..{self.last_date})"
        revised = "".join(
            f"; {r['group_column']} {r['group']}: {r['rows_revised']} of {r['rows_on_disk']} rows revised ({r['kind']})" for r in self.revisions
        )
        return (
            f"{self.path}: +{self.appended} rows, {self.changed} changed, {self.missing_in_new} kept from disk; "
            f"{self.rows_before} -> {self.rows_after} rows ({self.first_date}..{self.last_date})" + revised
        )

    def as_dict(self) -> dict:
        out = asdict(self)
        out["revisions"] = [dict(r) for r in self.revisions]
        return out


def _values_differ(a: pd.DataFrame, b: pd.DataFrame) -> np.ndarray:
    """Row mask: any value column differs (floats beyond FLOAT_ATOL, NaN == NaN; strings by equality)."""
    diff = np.zeros(len(a), dtype=bool)
    for col in a.columns:
        x, y = a[col].to_numpy(), b[col].to_numpy()
        if pd.api.types.is_float_dtype(a[col]) and pd.api.types.is_float_dtype(b[col]):
            diff |= ~np.isclose(x.astype(float), y.astype(float), rtol=0.0, atol=FLOAT_ATOL, equal_nan=True)
        else:
            both_null = pd.isna(x) & pd.isna(y)
            diff |= ~both_null & (x != y)
    return diff


def _labels(frame: pd.DataFrame, column: str, index: pd.Index | None = None) -> np.ndarray:
    """Values of `column` (a key level or a value column of the keyed `frame`) on `index` (default: every row)."""
    rows = frame if index is None else frame.loc[index]
    if column in rows.index.names:
        return rows.index.get_level_values(column).astype(str).to_numpy()
    return rows[column].astype(str).to_numpy()


def _first_date(keys: pd.Index) -> str | None:
    """ISO date of the first key of `keys` (a date index, or a MultiIndex with a `date` level); None without one."""
    if len(keys) == 0:
        return None
    if "date" in (keys.names or []):
        return pd.Timestamp(pd.DatetimeIndex(keys.get_level_values("date")).min()).date().isoformat()
    first = keys[0][0] if isinstance(keys[0], tuple) else keys[0]
    try:
        return pd.Timestamp(first).date().isoformat()
    except (TypeError, ValueError):
        return None


def vendor_revisions(
    existing: pd.DataFrame,
    new: pd.DataFrame,
    contract: Contract | None,
    name: str,
    share_limit: float = REVISION_SHARE_LIMIT,
    min_rows: int = REVISION_MIN_ROWS,
    accept: bool = False,
) -> list[dict]:
    """Revisions by the refresh `new` of the float values on disk (`existing`), per vendor series (keyed, unique frames).

    A group with at least `min_rows` rows changed beyond FLOAT_ATOL and more than `share_limit` of its rows on disk is a
    wholesale revision: RevisionError unless accepted and, for a `revision_group`, carrying every key the group holds.
    """
    if contract is None or len(existing) == 0:
        return []
    group = contract.revision_group
    common = existing.index.intersection(new.index)
    floats = [c for c in existing.columns if pd.api.types.is_float_dtype(existing[c]) and c in new.columns]
    if len(common) == 0 or not floats:
        return []
    old_values, new_values = existing.loc[common, floats], new.loc[common, floats]
    if group is None:
        revised_mask = _values_differ(old_values, new_values)
        disk_labels = np.full(len(existing), REVISION_WHOLE_FILE, dtype=object)
    else:
        same_label = _labels(existing, group, common) == _labels(new, group, common)
        revised_mask = _values_differ(old_values, new_values) & same_label
        disk_labels = _labels(existing, group)
    if not revised_mask.any():
        return []
    revised = common[revised_mask]
    revised_labels = np.full(len(revised), REVISION_WHOLE_FILE, dtype=object) if group is None else _labels(existing, group, revised)
    guarded = contract.revision_labels
    what = "the whole file" if group is None else f"{group} {{g!r}}"
    out = []
    for g in sorted(set(revised_labels)):
        if guarded is not None and g not in guarded:
            continue
        keys_g = revised[revised_labels == g]
        n_revised, n_disk = int(len(keys_g)), int((disk_labels == g).sum())
        share = n_revised / n_disk
        wholesale = n_revised >= min_rows and share > share_limit
        label = what.format(g=g)
        accepted = None
        if wholesale:
            if group is not None:
                missing = existing.index[disk_labels == g].difference(new.index)
                if len(missing):
                    raise RevisionError(
                        f"{name}: {label}: the refresh revises {n_revised} of its {n_disk} rows on disk ({share:.1%}, limit "
                        f"{share_limit:.0%}): a re-adjustment of the whole series (split, spin-off) is accepted only as a whole-{group} "
                        f"replacement, but the refresh lacks {len(missing)} of its keys on disk (first {_first_date(missing)}); "
                        "nothing written, review by hand"
                    )
            if group is not None and contract.auto_accept_group_replacement:
                accepted = f"automatic (whole-{group} replacement: a stock split re-adjusts every bar)"
            elif accept:
                accepted = "--accept-revision (reviewed by hand)"
            else:
                raise RevisionError(
                    f"{name}: {label}: the refresh revises {n_revised} of its {n_disk} rows on disk ({share:.1%}, limit {share_limit:.0%}, "
                    f"first revised date {_first_date(keys_g)}): a wholesale vendor revision (a unit or base change, a rebased series) is "
                    "never merged without review; nothing written. Compare the new raw archive with the processed file, then accept it "
                    f"with `uv run python scripts/fetch_data.py build --accept-revision {name}` (logged in {BUILD_CHECKS_FILE})"
                )
        elif group is None:
            continue  # an ordinary correction of an ungrouped file: applied, not reported
        old_g, new_g = existing.loc[keys_g, floats].to_numpy(dtype=float), new.loc[keys_g, floats].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.abs(new_g / old_g - 1.0)
        rel = rel[np.isfinite(rel)]
        dates = pd.DatetimeIndex(keys_g.get_level_values("date")) if "date" in (keys_g.names or []) else None
        entry = {
            "group_column": group if group is not None else "file",
            "group": g,
            "kind": ("whole_group_replacement" if group is not None else "whole_file_revision") if wholesale else "rows",
            "rows_on_disk": n_disk,
            "rows_revised": n_revised,
            "share": share,
            "first_revised_date": dates.min().date().isoformat() if dates is not None else None,
            "last_revised_date": dates.max().date().isoformat() if dates is not None else None,
            "max_abs_relative_change": float(rel.max()) if rel.size else None,
        }
        if accepted:
            entry["accepted"] = accepted
        out.append(entry)
    return out


def check_bounds(frame: pd.DataFrame, contract: Contract | None, name: str) -> None:
    """Raise PlausibilityError when a value of `frame` (the keyed rows a merge would write) lies outside the bounds
    of `contract`; NaN is not checked."""
    if contract is None or not contract.bounds or len(frame) == 0:
        return
    problems = []
    for col, (low, high) in contract.bounds.items():
        if col not in frame.columns:
            continue
        x = frame[col].to_numpy(dtype=float)
        bad = ~np.isnan(x) & ((x < low) | (x > high))
        if bad.any():
            problems.append(
                f"{col}: {int(bad.sum())} value(s) outside [{low:g}, {high:g}] (min {x[bad].min():g}, max {x[bad].max():g}, first on {_first_date(frame.index[bad])})"
            )
    if problems:
        raise PlausibilityError(
            f"{name}: {'; '.join(problems)}: a unit or scale change of the source? nothing written (bounds: autocall.data.store.CONTRACTS)"
        )


def _median_ratio(values: np.ndarray, reference: np.ndarray, floor: float) -> tuple[float | None, np.ndarray]:
    """Median of |values / reference| over the rows where both are finite and |reference| > floor, and that row mask."""
    ok = np.isfinite(values) & np.isfinite(reference) & (np.abs(reference) > floor)
    if not ok.any():
        return None, ok
    return float(np.median(np.abs(values[ok] / reference[ok]))), ok


def _last_on_disk(existing: pd.DataFrame, column: str, keys: pd.Index, levels: Sequence[str]) -> np.ndarray:
    """Last finite value on disk of `column` for the series of each key of `keys` (NaN for a series not on disk).

    `levels`: the key columns other than `date`; without any the column is one series.
    """
    disk = existing[column]
    disk = disk[np.isfinite(disk.to_numpy(dtype=float))]
    if len(disk) == 0:
        return np.full(len(keys), np.nan)
    if not levels:
        return np.full(len(keys), float(disk.sort_index(kind="mergesort").iloc[-1]))
    last = disk.reset_index().sort_values("date", kind="mergesort").groupby(list(levels), sort=False)[column].last()
    return last.reindex(keys.droplevel("date")).to_numpy(dtype=float)


def _series_ratios(values: np.ndarray, reference: np.ndarray, keys: pd.Index, series: Sequence[str], floor: float) -> list[tuple[tuple, float, np.ndarray]]:
    """(series label, median ratio, row mask over `keys`) of `_median_ratio` per series holding a row above `floor`.

    A series is one value of the key columns `series` (`Contract.unit_series`); the whole set without any (label `()`).
    """
    if not series:
        ratio, ok = _median_ratio(values, reference, floor)
        return [] if ratio is None else [((), ratio, ok)]
    labels = keys.droplevel([n for n in keys.names if n not in series])
    codes, uniques = labels.factorize()
    out = []
    for code in range(len(uniques)):
        rows = np.flatnonzero(codes == code)
        ratio, ok = _median_ratio(values[rows], reference[rows], floor)
        if ratio is not None:
            mask = np.zeros(len(keys), dtype=bool)
            mask[rows[ok]] = True
            label = uniques[code]
            out.append((label if isinstance(label, tuple) else (label,), ratio, mask))
    return out


def _series_label(series: tuple) -> str:
    """'aaa', '2026-12-18', 'aaa/5': the values of a unit-check series, ISO dates, floats in %g."""
    return "/".join(pd.Timestamp(v).date().isoformat() if isinstance(v, (datetime, np.datetime64)) else (f"{v:g}" if isinstance(v, float) else str(v)) for v in series)


def _unit_problem(col: str, kind: str, judged: list[tuple[tuple, float, np.ndarray]], keys: pd.Index, series: Sequence[str], floor: float, limit: float) -> str | None:
    """The UnitChangeError text of one column and row set (`kind` "revised" or "appended") when a `judged` series
    lies beyond `limit`, else None."""
    refused = [(s, r, m) for s, r, m in judged if not (1.0 / limit <= r <= limit)]
    if not refused:
        return None
    used = np.logical_or.reduce([m for _, _, m in refused])
    ratio = float(np.median([r for _, r, _ in refused]))
    if kind == "revised":
        head = f"{col}: the {int(used.sum())} revised row(s) with |value on disk| > {floor:g} are {ratio:.3g} times their values on disk"
        rows = ""
    else:
        head = f"{col}: the {int(used.sum())} appended row(s) are {ratio:.3g} times the last values on disk of their series"
        rows = f" over the rows whose last value on disk exceeds {floor:g} in absolute value"
    if not series:
        return f"{head} (median ratio{rows}, first on {_first_date(keys[used])})"
    names = ", ".join(_series_label(s) for s, _, _ in refused[:4]) + (", ..." if len(refused) > 4 else "")
    shown = ", the median of their ratios shown" if len(refused) > 1 else ""
    return (
        f"{head} (median ratio per {'/'.join(series)}{rows}: {len(refused)} of the {len(judged)} judged refused, "
        f"{names}{shown}, first on {_first_date(keys[used])})"
    )


def check_units(existing: pd.DataFrame, new: pd.DataFrame, contract: Contract | None, name: str, limit: float = UNIT_RATIO_LIMIT) -> None:
    """Raise UnitChangeError when the refresh `new` is about x100 or /100 the values on disk (`existing`).

    Per column of `contract.unit_floors`: changed rows against their value on disk, appended keys against the last value
    of their series; a series fails when its median |new / reference| over |reference| > floor is beyond `limit` or 1 / `limit`.
    """
    if contract is None or not contract.unit_floors or len(existing) == 0 or len(new) == 0:
        return
    levels = [k for k in contract.key if k != "date"]
    series = list(contract.unit_series)
    common = existing.index.intersection(new.index)
    appended = new.index.difference(existing.index)
    problems = []
    for col, floor in contract.unit_floors.items():
        if col not in existing.columns or col not in new.columns:
            continue
        if len(common):
            old_v, new_v = existing.loc[common, col].to_numpy(dtype=float), new.loc[common, col].to_numpy(dtype=float)
            revised = ~np.isclose(new_v, old_v, rtol=0.0, atol=FLOAT_ATOL, equal_nan=True)
            keys = common[revised]
            problems.append(_unit_problem(col, "revised", _series_ratios(new_v[revised], old_v[revised], keys, series, floor), keys, series, floor, limit))
        if len(appended):
            new_v = new.loc[appended, col].to_numpy(dtype=float)
            judged = _series_ratios(new_v, _last_on_disk(existing, col, appended, levels), appended, series, floor)
            problems.append(_unit_problem(col, "appended", judged, appended, series, floor, limit))
    problems = [p for p in problems if p]
    if problems:
        raise UnitChangeError(
            f"{name}: {'; '.join(problems)}: a unit change of the source (x100 or /100, e.g. percent vs decimals)? nothing written; "
            f"fix the unit conversion of its loader, --accept-revision does not waive this check (limit {limit:g}, floors: "
            "autocall.data.store.CONTRACTS unit_floors)"
        )


def merge_series(
    path: Path,
    new_frame: pd.DataFrame,
    key: str | Sequence[str] = "date",
    contract: Contract | None = None,
    *,
    revision_share_limit: float = REVISION_SHARE_LIMIT,
    revision_min_rows: int = REVISION_MIN_ROWS,
    accept_revision: bool = False,
    on_revisions: Callable[[tuple[dict, ...]], object] | None = None,
) -> MergeResult:
    """Merge `new_frame` into the processed CSV at `path`; returns what changed.

    The contract comes from the file stem when it is in CONTRACTS (its key overrides `key`). Every check runs before the
    write; `on_revisions` receives the vendor revisions (possibly none) after the checks and before the CSV is written.
    """
    path = Path(path)
    contract = contract or CONTRACTS.get(path.stem)
    keys = list(_keys(key, contract))
    new = validate_frame(new_frame, contract, keys)
    if len(new) == 0:
        raise SchemaError(f"{path.name}: refusing to merge an empty frame")

    if path.exists():
        existing = read_series(path, contract, keys)
    else:
        existing = new.iloc[0:0]
    rows_before = len(existing)
    dup = existing.duplicated(keys, keep=False)
    if dup.any():
        n_keys = int(existing.loc[dup].drop_duplicates(keys).shape[0])
        shown = existing.loc[dup, keys].drop_duplicates().head(3).astype(str).to_dict("records")
        raise HistoryShrinkError(
            f"refusing to write {path}: the file on disk holds {n_keys} duplicated keys (e.g. {shown}); merging would drop "
            "rows and a refresh never deletes history (inspect it by hand)"
        )

    ex = existing.set_index(keys)
    nw = new.set_index(keys)
    check_units(ex, nw, contract, path.name)  # before the revision guard: a unit change is never an acceptable revision
    revisions = vendor_revisions(ex, nw, contract, path.name, revision_share_limit, revision_min_rows, accept_revision)
    if rows_before:
        common = ex.index.intersection(nw.index)
        differ = _values_differ(ex.loc[common], nw.loc[common]) if len(common) else np.zeros(0, dtype=bool)
        changed = int(differ.sum())
        new_keys = nw.index.difference(ex.index)
        appended = int(len(new_keys))
        missing_in_new = int(len(ex.index.difference(nw.index)))
        to_write = nw.loc[new_keys.append(common[differ])] if (appended or changed) else nw.iloc[0:0]
        merged = pd.concat([ex, nw])
        merged = merged[~merged.index.duplicated(keep="last")]
    else:
        changed, appended, missing_in_new, common = 0, len(nw), 0, nw.index[:0]
        to_write = nw
        merged = nw
    check_bounds(to_write, contract, path.name)
    merged = merged.sort_index().reset_index()
    unchanged = int(len(common)) - changed

    if len(merged) < rows_before:  # unreachable with unique keys on disk
        raise HistoryShrinkError(f"refusing to write {path}: {rows_before} rows on disk but {len(merged)} after the merge; a refresh never deletes history")

    written = (not path.exists()) or appended > 0 or changed > 0
    if on_revisions is not None:
        on_revisions(tuple(revisions))  # logged before the write: a log that cannot be written leaves the CSV untouched
    if written:
        write_series(path, merged, contract)
        log.info("%s: appended %d, changed %d, kept %d rows absent from the refresh", path.name, appended, changed, missing_in_new)
    else:
        log.info("%s: no change", path.name)
    for r in revisions:
        log.warning("%s: %s %s revised: %d of %d rows on disk (%s)", path.name, r["group_column"], r["group"], r["rows_revised"], r["rows_on_disk"], r["kind"])
    dates = pd.to_datetime(merged["date"]) if "date" in merged.columns else None
    return MergeResult(
        path=repo_relative(path),
        rows_before=rows_before,
        rows_after=len(merged),
        appended=appended,
        changed=changed,
        unchanged=unchanged,
        missing_in_new=missing_in_new,
        written=written,
        first_date=dates.min().date().isoformat() if dates is not None and len(dates) else None,
        last_date=dates.max().date().isoformat() if dates is not None and len(dates) else None,
        revisions=tuple(revisions),
    )


# JSON files of data/processed
def json_safe(obj):
    """JSON-ready copy: non-finite floats -> None, tuples -> lists, numpy scalars -> Python scalars, dates -> ISO."""
    if isinstance(obj, Mapping):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    return obj


def write_json_if_changed(path: Path, data: Mapping, volatile: Sequence[str] = ("generated_at",)) -> bool:
    """Write `data` (json_safe, sorted keys) unless the file already holds it, top-level `volatile` keys ignored.

    Returns True when the file was written.
    """
    path = Path(path)
    payload = json_safe(data)
    if path.exists():
        try:
            current = json.loads(path.read_text())
        except ValueError:
            current = None
        if isinstance(current, dict) and {k: v for k, v in current.items() if k not in volatile} == {k: v for k, v in payload.items() if k not in volatile}:
            return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)
    return True


def read_build_checks(processed: Path = DATA_PROCESSED) -> dict:
    """`data/processed/build_checks.json`, the revision log; FileNotFoundError when absent."""
    path = Path(processed) / BUILD_CHECKS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{repo_relative(path)} missing: run `uv run python scripts/fetch_data.py build`")
    data = json.loads(path.read_text())
    data.setdefault("revisions", [])
    return data


def recorded_revisions(
    ticker: str,
    *,
    recorded_after: date | None = None,
    revised_on_or_before: date | None = None,
    processed: Path = DATA_PROCESSED,
) -> list[dict]:
    """Logged vendor revisions of `ticker` (a Yahoo symbol), optionally only those recorded after `recorded_after`
    that revised a date on or before `revised_on_or_before`; [] when the log is absent."""
    try:
        revisions = read_build_checks(processed)["revisions"]
    except FileNotFoundError:
        return []
    out = []
    for r in revisions:
        if r.get("ticker") != ticker:
            continue
        if recorded_after is not None and date.fromisoformat(r["recorded_on"]) <= recorded_after:
            continue
        first = r.get("first_revised_date")
        if revised_on_or_before is not None and first is not None and date.fromisoformat(first) > revised_on_or_before:
            continue
        out.append(r)
    return out
