"""Market snapshot: curves, implied vol surface and local vol on one valuation date.

- `surface` works in k = ln(K / F(T)); `local_vol(k, t)` in k = ln(S_t / F(t)), vectorised in k, scalar t.
- Bumps: a rate shift d gives DF exp(-d T) and F exp(+d T), a dividend shift F exp(-d T), both sticky moneyness unless
  `sticky="strike"`; a vol shift adds to every quoted vol and refits.
- Files: `data/processed/market_<YYYYMMDD>.json` and the pointer `market_latest.json`. A compact record has no
  `quotes`, so it refuses a vol or sticky-strike bump.
- Age in TARGET business days after the valuation date, stale beyond 10.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from autocall.market.curves import DiscountCurve, ForwardCurve, ParityFit, build_curves
from autocall.market.eurex import (
    DEFAULT_VALUATION_DATE,
    EUREX_ARCHIVE,
    as_date,
    folder_name,
    list_available_dates,
    load_eurex,
    raw_dir_for,
    resolve_valuation_date,
)
from autocall.market.implied import QuoteFilter, VolQuotes, build_quotes
from autocall.market.localvol import LocalVol, LocalVolSettings
from autocall.market.ssvi import (
    BUMP_SHAPE_ANCHOR,
    FitResult,
    SSVISurface,
    ThetaSurface,
    arbitrage_check,
    fit_free_slices,
    fit_multistart,
    fit_surface,
    surface_from_dict,
    svi_theta_starts,
)
from autocall.results import DATA_PROCESSED

log = logging.getLogger(__name__)

FINAL_MODEL = "svi_theta"
SCHEMA_VERSION = 1
LATEST_POINTER_NAME = "market_latest.json"
STALE_THRESHOLD_BUSINESS_DAYS = 10
_PROCESSED_GLOB = "market_????????.json"
RECORD_FULL, RECORD_COMPACT = "full", "compact"
# Compact record: the keys of a full snapshot but `quotes`, plus `record_kind` and `calibration`.
COMPACT_KEYS = (
    "schema_version",
    "record_kind",
    "valuation_date",
    "spot",
    "conventions",
    "discount",
    "forward",
    "parity",
    "quote_filter",
    "surface",
    "local_vol",
    "calibration",
    "written_at",
)
CALIBRATION_KEYS = (
    "source",
    "spot_source",
    "final_model",
    "n_quotes",
    "n_expiries",
    "rmse_vol_points_unweighted",
    "rmse_vol_points_weighted",
    "max_abs_error_vol_points",
    "arbitrage_passed",
)
FINGERPRINT_KEYS = ("valuation_date", "spot", "discount", "forward", "surface", "local_vol")


def processed_path(valuation_date: date | str, processed_dir: Path = DATA_PROCESSED) -> Path:
    """`<processed_dir>/market_<YYYYMMDD>.json`."""
    return Path(processed_dir) / f"market_{folder_name(as_date(valuation_date))}.json"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def business_days_between(start: date, end: date) -> int:
    """TARGET business days in (start, end], negative when end < start (a Friday snapshot is 0 days old on Saturday)."""
    from autocall.data.health import business_days_between as count

    return count(start, end)


@dataclass
class MarketSnapshot:
    valuation_date: date
    spot: float
    discount: DiscountCurve
    forward: ForwardCurve
    surface: ThetaSurface
    quotes: VolQuotes | None  # filtered OTM quotes used in the fit; None on a compact record
    quote_filter: QuoteFilter = QuoteFilter()
    lv_settings: LocalVolSettings = LocalVolSettings()
    parity: list[ParityFit] = field(default_factory=list)  # empty on bumped snapshots
    refit: FitResult | None = field(default=None, repr=False, compare=False)
    path: Path | None = field(default=None, repr=False, compare=False)
    written_at: datetime | None = field(default=None, repr=False, compare=False)  # UTC
    calibration: dict | None = field(default=None, repr=False, compare=False)
    _lv: LocalVol | None = field(default=None, repr=False, compare=False)

    def df(self, T) -> np.ndarray:
        return self.discount(T)

    def fwd(self, T) -> np.ndarray:
        return self.forward(T)

    def implied_vol_strike(self, K, T) -> np.ndarray:
        """Implied vol at absolute strike K (index points) and maturity T."""
        return self.surface.implied_vol(np.log(np.asarray(K, dtype=float) / self.fwd(T)), T)

    @property
    def local_vol_model(self) -> LocalVol:
        if self._lv is None:
            self._lv = LocalVol(self.surface, self.lv_settings)
            self._lv.tabulate()
        return self._lv

    def local_vol(self, k, t: float) -> np.ndarray:
        """Tabulated Dupire local vol at k = ln(S_t / F(t)); vectorised in k, scalar t."""
        return self.local_vol_model(k, t)

    @property
    def is_compact(self) -> bool:
        return self.quotes is None

    def fingerprint(self) -> str:
        """sha256 of what prices a note: valuation date, spot, curves, surface and local-vol settings.

        Quotes, parity diagnostics and `written_at` are left out, so a full snapshot and its compact record share it.
        """
        d = self.to_dict(compact=True)
        payload = json.dumps({k: d[k] for k in FINGERPRINT_KEYS}, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    def age_business_days(self, as_of: date | None = None) -> int:
        """TARGET business days from the valuation date to `as_of` (default: today's UTC calendar day)."""
        from autocall.data.store import today_utc

        return business_days_between(self.valuation_date, as_of or today_utc())

    def is_stale(self, threshold: int = STALE_THRESHOLD_BUSINESS_DAYS, as_of: date | None = None) -> bool:
        return self.age_business_days(as_of) > threshold

    def bumped(
        self,
        vol_shift: float = 0.0,
        rate_shift: float = 0.0,
        div_shift: float = 0.0,
        sticky: str = "moneyness",
    ) -> "MarketSnapshot":
        if sticky not in ("moneyness", "strike"):
            raise ValueError("sticky must be 'moneyness' or 'strike'")
        discount = self.discount.shifted(rate_shift)
        forward = self.forward.shifted(rate_shift - div_shift)
        q = self.quotes
        quotes, surface, refit = q, self.surface, None
        fwd_moves = rate_shift != div_shift
        if q is None and (vol_shift != 0.0 or (sticky == "strike" and fwd_moves)):
            raise ValueError("compact record without quotes: a vol shift or a sticky-strike shift refits the surface on the quotes; load the full snapshot")
        if q is not None and (vol_shift != 0.0 or rate_shift != 0.0 or div_shift != 0.0):
            F = forward(q.T)
            if sticky == "strike":
                K, k = q.K, np.log(q.K / F)  # each quote keeps its strike and vol, its moneyness moves
            else:
                K, k = F * np.exp(q.k), q.k  # each quote keeps its moneyness and vol, its strike moves
            quotes = q.repriced(K, k, q.iv + vol_shift, F, discount(q.T))
        if vol_shift != 0.0 or (sticky == "strike" and fwd_moves):
            assert quotes is not None
            refit = fit_surface(quotes, model_of(self.surface), init=self.surface, shape_anchor=BUMP_SHAPE_ANCHOR)
            if not refit.success:
                raise RuntimeError(f"bumped surface refit did not converge: {refit.message}")
            surface = refit.surface
        # parity fits and file identity describe the unbumped market: not carried over
        return replace(
            self,
            discount=discount,
            forward=forward,
            surface=surface,
            quotes=quotes,
            parity=[],
            refit=refit,
            path=None,
            written_at=None,
            _lv=None,
        )

    def to_dict(self, compact: bool = False) -> dict:
        """Snapshot as a dict; `compact` (or no quotes) drops `quotes` and adds `record_kind` and `calibration`."""
        compact = compact or self.quotes is None
        out = {
            "schema_version": SCHEMA_VERSION,
            **({"record_kind": RECORD_COMPACT} if compact else {}),
            "valuation_date": self.valuation_date.isoformat(),
            "spot": self.spot,
            "conventions": {
                "time": "ACT/365 from valuation_date, years",
                "rates": "continuously compounded",
                "moneyness": "k = ln(K / F(T))",
                "discount_interpolation": "ln DF linear in T, DF(0) = 1, last segment extrapolated",
                "forward_interpolation": "ln F linear in T, F(0) = spot, last segment extrapolated",
            },
            "discount": {"times": self.discount.times.tolist(), "dfs": self.discount.dfs.tolist()},
            "forward": {"times": self.forward.times.tolist(), "fwds": self.forward.fwds.tolist()},
            "parity": [asdict(p) for p in self.parity],
            "quote_filter": self.quote_filter.to_dict(),
            "surface": self.surface.to_dict(),
            "local_vol": self.lv_settings.to_dict(),
        }
        if compact:
            if self.calibration is not None:
                out["calibration"] = dict(self.calibration)
        elif self.quotes is not None:
            out["quotes"] = self.quotes.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "MarketSnapshot":
        """Snapshot of a full or compact record; a compact record has `quotes` None."""
        if d.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported market file schema {d.get('schema_version')}")
        validate_record(d)
        spot = float(d["spot"])
        return cls(
            valuation_date=date.fromisoformat(d["valuation_date"]),
            spot=spot,
            discount=DiscountCurve(np.asarray(d["discount"]["times"], float), np.asarray(d["discount"]["dfs"], float)),
            forward=ForwardCurve(spot, np.asarray(d["forward"]["times"], float), np.asarray(d["forward"]["fwds"], float)),
            surface=surface_from_dict(d["surface"]),
            quotes=VolQuotes.from_dict(d["quotes"]) if "quotes" in d else None,
            quote_filter=QuoteFilter(**d["quote_filter"]),
            lv_settings=LocalVolSettings(**d["local_vol"]),
            parity=[ParityFit(**p) for p in d.get("parity", [])],
            written_at=_parse_datetime(d.get("written_at")),
            calibration=d.get("calibration"),
        )

    def to_json(self, path: Path | None = None, compact: bool = False) -> Path:
        """Write the snapshot atomically to `path` (default `processed_path(valuation_date)`) and stamp `written_at`.

        `compact` (or a snapshot without quotes) writes the compact record, without indentation.
        """
        compact = compact or self.quotes is None
        if compact and self.calibration is None:
            raise ValueError("a compact record is written with its calibration block (`calibration_summary`): without it the file could not be read back")
        path = processed_path(self.valuation_date) if path is None else Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        written_at = _utc_now()
        payload = {**self.to_dict(compact=compact), "written_at": written_at.isoformat()}
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text((json.dumps(payload, separators=(",", ":")) if compact else json.dumps(payload, indent=1)) + "\n")
        tmp.replace(path)
        self.path, self.written_at = path, written_at
        return path

    @classmethod
    def from_json(cls, path: Path) -> "MarketSnapshot":
        """Read a processed file; `written_at` falls back to the file mtime."""
        path = Path(path)
        snap = cls.from_dict(json.loads(path.read_text()))
        snap.path = path
        if snap.written_at is None:
            snap.written_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).replace(microsecond=0)
        return snap


def model_of(surface: ThetaSurface) -> str:
    """Fit model name of a surface ("ssvi" when rho is constant)."""
    if surface.kind == "ssvi":
        return "ssvi" if surface.params.rho_0 == surface.params.rho_inf else "essvi"
    return surface.kind


def validate_record(d: dict) -> str:
    """Kind ("full" | "compact") of a record dict; ValueError when it lacks what its kind requires.

    A compact record needs every key of `COMPACT_KEYS` but `written_at`, and `CALIBRATION_KEYS` in `calibration`.
    """
    kind = d.get("record_kind", RECORD_FULL)
    if kind == RECORD_FULL:
        if "quotes" not in d:
            raise ValueError("market record without a quotes block and not marked compact (record_kind)")
        return kind
    if kind != RECORD_COMPACT:
        raise ValueError(f"unknown market record kind {kind!r}")
    if "quotes" in d:
        raise ValueError("a compact market record carries no quotes block")
    missing = [k for k in COMPACT_KEYS if k != "written_at" and k not in d]
    if missing:
        raise ValueError(f"compact market record lacks {missing}")
    lacking = [k for k in CALIBRATION_KEYS if k not in d["calibration"]]
    if lacking:
        raise ValueError(f"compact market record: calibration block lacks {lacking}")
    return kind


def fit_rmse_vol_points(snap: MarketSnapshot) -> float:
    """Unweighted RMSE (vol points) of the surface against the fitted quotes; needs a full snapshot."""
    if snap.quotes is None:
        raise ValueError("a compact record has no quotes: read its calibration block")
    err = snap.surface.implied_vol(snap.quotes.k, snap.quotes.T) - snap.quotes.iv
    return float(100 * np.sqrt(np.mean(err**2)))


@dataclass
class Calibration:
    """Everything measured while building the snapshot."""

    snapshot: MarketSnapshot
    quote_stats: dict
    fits: dict[str, FitResult]  # "ssvi", "essvi", "svi_theta"
    multistart_objectives: list[float]
    free_slices: list[dict]
    spot_source: str = "eurex_overview"  # EurexData.spot_source


def calibrate(
    valuation_date: date | str | None = None,
    *,
    raw_dir: Path | None = None,
    quote_filter: QuoteFilter = QuoteFilter(),
    lv_settings: LocalVolSettings = LocalVolSettings(),
    model: str = FINAL_MODEL,
    archive: Path = EUREX_ARCHIVE,
) -> Calibration:
    """Raw Eurex files of one date -> curves -> quotes -> SSVI, eSSVI, SVI-theta -> snapshot.

    `valuation_date` None means the newest archived date; `raw_dir` overrides the archive folder.
    """
    data = load_eurex(raw_dir, valuation_date, archive)
    discount, forward, parity = build_curves(data)
    quotes, stats = build_quotes(data, discount, forward, quote_filter)
    ssvi = fit_surface(quotes, "ssvi")
    assert isinstance(ssvi.surface, SSVISurface)
    essvi = fit_surface(quotes, "essvi", init=ssvi.surface)
    svi, costs = fit_multistart(quotes, "svi_theta", svi_theta_starts(ssvi.surface))
    fits = {"ssvi": ssvi, "essvi": essvi, "svi_theta": svi}
    snap = MarketSnapshot(
        valuation_date=data.valuation_date,
        spot=data.spot,
        discount=discount,
        forward=forward,
        surface=fits[model].surface,
        quotes=quotes,
        quote_filter=quote_filter,
        lv_settings=lv_settings,
        parity=parity,
    )
    return Calibration(snap, stats, fits, costs, fit_free_slices(quotes), data.spot_source)


def calibration_summary(cal: Calibration) -> dict:
    """The `calibration` block of a compact record: what the record cannot give back without quotes."""
    snap = cal.snapshot
    fit = cal.fits[model_of(snap.surface)]
    assert snap.quotes is not None
    return {
        "source": f"Eurex OESX daily settlement prices, business date {snap.valuation_date.isoformat()}",
        "spot_source": cal.spot_source,
        "final_model": model_of(snap.surface),
        "n_quotes": int(snap.quotes.n),
        "n_expiries": int(len(snap.parity)),
        "rmse_vol_points_unweighted": float(100 * fit.rmse_vol),
        "rmse_vol_points_weighted": float(100 * fit.weighted_rmse_vol),
        "max_abs_error_vol_points": float(100 * fit.max_abs_err_vol),
        "arbitrage_passed": bool(arbitrage_check(snap.surface)["passed"]),
    }


def write_compact_record(cal: Calibration, path: Path | None = None) -> Path:
    """Write the compact record of a calibration (default `processed_path(valuation_date)`) and return the path.

    Writes one file only. FileExistsError when the file is a full snapshot; an unreadable file is replaced.
    """
    snap = cal.snapshot
    path = processed_path(snap.valuation_date) if path is None else Path(path)
    if existing_record_kind(path) == RECORD_FULL:
        raise FileExistsError(f"{path} is a full snapshot: a compact record never replaces it")
    return replace(snap, calibration=calibration_summary(cal)).to_json(path, compact=True)


def record_kind(path: Path) -> str:
    return validate_record(json.loads(Path(path).read_text()))


def existing_record_kind(path: Path) -> str | None:
    """"full" or "compact" for the processed file at `path`, "unreadable" when it cannot be read as a record, None when absent."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        return record_kind(path)
    except (ValueError, OSError, TypeError, AttributeError):
        return "unreadable"


def list_record_kinds(processed_dir: Path = DATA_PROCESSED) -> dict[date, str]:
    """{valuation date: kind} of the processed files, ascending; kind is "full", "compact" or "unreadable"."""
    return {d: existing_record_kind(processed_path(d, processed_dir)) or "unreadable" for d in list_processed_dates(processed_dir)}


def load_record(valuation_date: date | str, processed_dir: Path = DATA_PROCESSED) -> MarketSnapshot:
    """Processed snapshot (full or compact) of `valuation_date`; never recalibrates.

    FileNotFoundError when there is no file, ValueError when it holds another date.
    """
    vd = as_date(valuation_date)
    path = processed_path(vd, processed_dir)
    if not path.exists():
        raise FileNotFoundError(f"no processed record for {vd.isoformat()}: {path}")
    snap = MarketSnapshot.from_json(path)
    if snap.valuation_date != vd:
        raise ValueError(f"{path} holds the snapshot of {snap.valuation_date.isoformat()}, not of {vd.isoformat()}: the file is misnamed")
    return snap


# Processed files and the latest pointer
def list_processed_dates(processed_dir: Path = DATA_PROCESSED) -> list[date]:
    """Valuation dates with a processed `market_<YYYYMMDD>.json`, ascending (by name)."""
    processed_dir = Path(processed_dir)
    if not processed_dir.exists():
        return []
    out = []
    for p in processed_dir.glob(_PROCESSED_GLOB):
        try:
            out.append(as_date(p.stem[len("market_") :]))
        except ValueError:
            continue
    return sorted(out)


def read_latest_pointer(processed_dir: Path = DATA_PROCESSED) -> dict | None:
    """Content of `market_latest.json`, or None when it is absent, unreadable or names the wrong file (warning logged)."""
    path = Path(processed_dir) / LATEST_POINTER_NAME
    if not path.exists():
        return None
    try:
        d = json.loads(path.read_text())
        vd = as_date(d["valuation_date"])
        if d.get("file") != processed_path(vd).name:
            raise ValueError(f"file {d.get('file')!r} does not match valuation_date {vd.isoformat()}")
        return d
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        log.warning("%s is unreadable (%s: %s): falling back to the newest market_*.json by name", path, type(exc).__name__, exc)
        return None


def write_latest_pointer(valuation_date: date | str, processed_dir: Path = DATA_PROCESSED) -> Path:
    """Point `market_latest.json` at the processed file of `valuation_date` (which must exist)."""
    vd = as_date(valuation_date)
    file = processed_path(vd, processed_dir)
    if not file.exists():
        raise FileNotFoundError(f"cannot point market_latest.json at a missing file: {file}")
    pointer = {"valuation_date": vd.isoformat(), "file": file.name, "written_at": _utc_now().isoformat()}
    path = Path(processed_dir) / LATEST_POINTER_NAME
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(pointer, indent=1) + "\n")
    tmp.replace(path)
    return path


def resolve_market_date(
    valuation_date: date | str | None = None, processed_dir: Path = DATA_PROCESSED, archive: Path = EUREX_ARCHIVE
) -> date:
    """Explicit date as given; None -> pointer, else newest processed file, else newest raw archive folder."""
    if valuation_date is not None:
        return as_date(valuation_date)
    pointer = read_latest_pointer(processed_dir)
    if pointer is not None:
        if (Path(processed_dir) / pointer["file"]).exists():
            return as_date(pointer["valuation_date"])
        log.warning("%s points at a missing file %s: falling back to the newest market_*.json by name", LATEST_POINTER_NAME, pointer["file"])
    processed = list_processed_dates(processed_dir)
    if processed:
        return processed[-1]
    archived = list_available_dates(archive)
    if archived:
        return archived[-1]
    raise FileNotFoundError(
        f"no market snapshot: no market_*.json in {processed_dir} and no raw Eurex archive under {archive}; "
        "fetch the Eurex files and run scripts/calibrate_market.py"
    )


def plan_calibration_dates(
    archived: list[date],
    processed: set[date] | list[date],
    target: date | str | None = None,
    all_missing: bool = False,
    until: date | str | None = None,
) -> list[date]:
    """Dates to calibrate, ascending: `target`, plus every archived date without a processed file with `all_missing`.

    Neither given: the newest archived date. `until` drops later archived dates and refuses a later `target`.
    """
    if until is not None:
        limit = as_date(until)
        archived = [d for d in archived if d <= limit]
        if target is not None and as_date(target) > limit:
            raise ValueError(f"{as_date(target).isoformat()} is after --until {limit.isoformat()}")
    if not archived:
        raise ValueError("no Eurex archive folder under data/raw/eurex/<YYYYMMDD>/: fetch the raw files first" + (" (up to --until)" if until is not None else ""))
    done = set(processed)
    todo = [d for d in archived if d not in done] if all_missing else []
    if target is not None:
        vd = as_date(target)
        if vd not in archived:
            raise ValueError(f"{vd.isoformat()} is not archived under data/raw/eurex/ (archived: {', '.join(d.isoformat() for d in archived)})")
        if vd not in todo:
            todo.append(vd)
    elif not all_missing:
        todo.append(archived[-1])
    return sorted(todo)


def load_market(
    valuation_date: date | str | Path | None = None,
    *,
    processed_dir: Path = DATA_PROCESSED,
    archive: Path = EUREX_ARCHIVE,
) -> MarketSnapshot:
    """Snapshot of `valuation_date` (None: the latest), or of the file when given a `Path`.

    The processed file is read when present, else the snapshot is rebuilt from the raw folder and not saved.
    """
    if isinstance(valuation_date, Path):
        return MarketSnapshot.from_json(valuation_date)
    vd = resolve_market_date(valuation_date, processed_dir, archive)
    path = processed_path(vd, processed_dir)
    if path.exists():
        snap = MarketSnapshot.from_json(path)
        if snap.valuation_date != vd:
            raise ValueError(f"{path} holds the snapshot of {snap.valuation_date.isoformat()}, not of {vd.isoformat()}: the file is misnamed")
        return snap
    raw_dir = raw_dir_for(vd, archive)
    if (raw_dir / "overview.json").exists() and any(raw_dir.glob("oesx_*.json")):
        return calibrate(vd, archive=archive).snapshot
    fmt = lambda ds: ", ".join(d.isoformat() for d in ds) or "none"  # noqa: E731
    raise FileNotFoundError(
        f"no market snapshot for {vd.isoformat()}: neither {path} nor raw Eurex data in {raw_dir} "
        f"(processed dates: {fmt(list_processed_dates(processed_dir))}; archived raw dates: {fmt(list_available_dates(archive))}); "
        f"fetch the Eurex files of that date and run scripts/calibrate_market.py --date {vd.isoformat()}"
    )


PROCESSED_PATH = processed_path(DEFAULT_VALUATION_DATE)
__all__ = [
    "CALIBRATION_KEYS",
    "COMPACT_KEYS",
    "Calibration",
    "FINAL_MODEL",
    "LATEST_POINTER_NAME",
    "MarketSnapshot",
    "PROCESSED_PATH",
    "RECORD_COMPACT",
    "RECORD_FULL",
    "STALE_THRESHOLD_BUSINESS_DAYS",
    "business_days_between",
    "calibrate",
    "calibration_summary",
    "existing_record_kind",
    "fit_rmse_vol_points",
    "list_processed_dates",
    "list_record_kinds",
    "load_market",
    "load_record",
    "model_of",
    "plan_calibration_dates",
    "processed_path",
    "read_latest_pointer",
    "record_kind",
    "resolve_market_date",
    "resolve_valuation_date",
    "validate_record",
    "write_compact_record",
    "write_latest_pointer",
]
