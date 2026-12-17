"""Daily history of the solved coupon of the reference note, and of what moved it.

On every date with a processed record the base note, struck that day, is priced under local vol on
`config.REFERENCE_MC` and its coupon solved for `config.TARGET_PRICE`. The same seed and grid on every date make the
difference between two dates a common-random-number estimate with a paired standard error.

- Units: coupons in decimal per annum, moves in bp, vols in decimal, skews in vol points (sigma(0.9 F) - sigma(1.1 F)).
- A move is split by sequential substitution in `SUBSTITUTION_ORDER`; the split depends on the order, the total does not.
- A date with raw Eurex files but no readable record goes to `skipped_dates` and is not interpolated.
"""

from __future__ import annotations

import ast
import hashlib
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np

from autocall.analysis.config import BASE_SPEC, REFERENCE_MC, TARGET_PRICE
from autocall.analysis.pricer import discount_factors, simulate_perf
from autocall.data.eurex_api import add_business_days
from autocall.data.health import business_days_between
from autocall.market.curves import implied_div_yield
from autocall.market.eurex import EUREX_ARCHIVE, SPOT_SOURCES, list_available_dates, load_eurex
from autocall.market.snapshot import MarketSnapshot, fit_rmse_vol_points, list_processed_dates, load_record
from autocall.mc import price_note
from autocall.product import AutocallSpec, mc_estimate
from autocall.results import DATA_PROCESSED, ROOT

SCHEMA_VERSION = 1
SUBSTITUTION_ORDER = ("surface", "discount", "forward_dividend")
YEARS = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
SE_BAND = 2.0  # the figure draws the level +/- SE_BAND standard errors
WEEK_BUSINESS_DAYS = 5
WEEKLY_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
# Source files whose bytes decide the numbers of a row: a change of any of them triggers the anchor checks.
PRICING_CODE = (
    "analysis/market_history.py",
    "analysis/pricer.py",
    "analysis/config.py",
    "mc/engine.py",
    "product.py",
    "market/curves.py",
    "market/localvol.py",
    "market/ssvi.py",
    "market/snapshot.py",
)
SRC_ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTICS_FROM = {
    "record": "calibration block of the compact record",
    "metrics": "RMSE from the quotes of the full snapshot, spot source from results/metrics/calibration.json",
    "raw": "RMSE from the quotes of the full snapshot, spot source from the raw Eurex folder",
    "quotes": "RMSE from the quotes of the full snapshot, spot source unknown",
}

def assumptions(mc: dict) -> list[str]:
    """The `assumptions` of the metrics file, with the Monte Carlo grid written from `mc`."""
    grid = f"{mc['n_paths']} antithetic paths, {mc['steps_per_year']} steps a year, seed {mc['seed']}" if mc.get("antithetic") else f"{mc['n_paths']} paths, seed {mc['seed']}"
    return [
        f"Each row prices the base note (config.BASE_SPEC) struck on that date, under local vol on that date's own record, on the Monte Carlo grid of the run ({grid}; config.REFERENCE_MC for the published history): one seed and grid for every date, so differences between dates are paired.",
        "coupon_solved is the annual coupon that gives the note the model value config.TARGET_PRICE on the date's market (the note is issued at par; the gap is the issuer margin including distribution); its standard error is the Monte Carlo one of the solve (delta method on the legs estimated on the same paths).",
        "Moves are sequential substitutions of the later date's surface (with its local-vol settings), then discount curve, then forward curve and spot, into the earlier date's market. The split depends on this order (the surface-forward interaction goes to the forward step), the total does not; the interaction was not measured.",
        "The forward step is the change of the forward curve F(T) = S exp(int (r - q)), i.e. of the carry r - q and of the level F(t) / S, not of dividends alone: the rate also enters the forward. The discount step is the change of the discount factors alone.",
        "Standard errors of moves are paired: the difference of the per-path influences of the two solved coupons on the same random numbers. A weekly move is a difference of two dated coupons on the same random numbers; its noise is the paired one, not the sum of two independent standard errors of a level.",
        "Only dates with a processed record are priced. A date with raw Eurex files and no readable record is listed in skipped_dates; nothing is interpolated, and the move across it joins its neighbours (gap_business_days).",
        "The spot, the curves and the surface of each date are those of its record, calibrated on that date's Eurex settlements; the spot of a past date is the official SX5E close when Eurex's header carries 0.0 (spot_source).",
        "The history stops at the published valuation date: records of later dates are ignored until the pointer moves.",
        "A stored row is reused only while its record fingerprint and the Monte Carlo and note settings are unchanged; the earlier end of a new move (and, when the pricing source files changed, the newest stored date) is simulated again and must reproduce its stored coupon bit for bit (anchors_checked_bit_for_bit); when the pricing source files changed, the newest stored move is recomputed too and must equal the stored one bit for bit (move_anchors_checked_bit_for_bit); otherwise everything is recomputed.",
        "A weekly move carries no simulated standard error of its own: stderr_upper_bound_bp is the sum of the paired standard errors of the daily moves that chain its two dates (the weekly change is their sum, and the standard deviation of a sum is at most the sum of the standard deviations whatever their correlation).",
    ]


UNITS = {
    "spot": "index points",
    "atm_fwd_vol_1y, atm_fwd_vol_5y": "decimal implied vol at K = F(T)",
    "skew_90_110_1y, skew_90_110_5y": "vol points, sigma(0.9 F) - sigma(1.1 F)",
    "zero_rate_5y, div_yield_5y": "decimal, continuously compounded (div_yield: implied by the forward curve, absorbs repo)",
    "calibration_rmse_vol_points": "vol points, unweighted, surface against the fitted quotes",
    "coupon_solved, coupon_solved_stderr": "decimal per annum (0.067 = 6.7%)",
    "moves.*_bp": "basis points of annual coupon (1 bp = 0.0001 per annum)",
}


class StaleCache(RuntimeError):
    """The stored history cannot be reused (anchor coupon differs): the caller recomputes everything."""


# Fingerprints and settings
def code_fingerprint(files: tuple[str, ...] = PRICING_CODE, root: Path = SRC_ROOT) -> str:
    """sha256 of the bytes of the pricing source files (paths relative to src/autocall), names included."""
    h = hashlib.sha256()
    for name in files:
        h.update(name.encode())
        h.update(b"\0")
        h.update((Path(root) / name).read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def settings_block(mc: dict, spec: AutocallSpec, code: str | None = None) -> dict:
    """The Monte Carlo and note settings a stored row depends on (compared before any reuse) and the code fingerprint
    (a difference triggers an anchor check, not a recomputation)."""
    return {
        "settings": {k: (v.item() if isinstance(v, np.generic) else v) for k, v in sorted(mc.items())},
        "spec": asdict(spec),
        "target_price": TARGET_PRICE,
        "code_fingerprint": code if code is not None else code_fingerprint(),
    }


# Records
@dataclass
class Record:
    valuation_date: date
    kind: str  # "full" | "compact"
    snapshot: MarketSnapshot
    fingerprint: str


def collect_records(
    processed_dir: Path = DATA_PROCESSED, archive: Path = EUREX_ARCHIVE, until: date | None = None
) -> tuple[list[Record], list[dict]]:
    """(records ascending, skipped dates) up to `until`; a date with a processed file or raw Eurex files but no readable
    record goes to `skipped` with the reason."""
    candidates = set(list_processed_dates(processed_dir)) | set(list_available_dates(archive))
    records: list[Record] = []
    skipped: list[dict] = []
    for d in sorted(candidates):
        if until is not None and d > until:
            continue
        try:
            snap = load_record(d, processed_dir)
        except FileNotFoundError:
            skipped.append({"date": d.isoformat(), "reason": "raw Eurex files but no processed record (its calibration failed or has not run)"})
            continue
        except (ValueError, KeyError, TypeError, OSError) as exc:
            skipped.append({"date": d.isoformat(), "reason": f"unreadable record: {type(exc).__name__}: {exc}"})
            continue
        records.append(Record(d, "compact" if snap.is_compact else "full", snap, snap.fingerprint()))
    return records, skipped


def diagnostics(record: Record, calibration_metrics: dict | None, archive: Path = EUREX_ARCHIVE) -> tuple[dict, str]:
    """({"spot_source", "calibration_rmse_vol_points"}, key of DIAGNOSTICS_FROM) of one record."""
    snap = record.snapshot
    if snap.calibration is not None:
        return (
            {"spot_source": snap.calibration["spot_source"], "calibration_rmse_vol_points": float(snap.calibration["rmse_vol_points_unweighted"])},
            "record",
        )
    rmse = fit_rmse_vol_points(snap)
    if calibration_metrics and calibration_metrics.get("valuation_date") == record.valuation_date.isoformat() and calibration_metrics.get("spot_source") in SPOT_SOURCES:
        return {"spot_source": calibration_metrics["spot_source"], "calibration_rmse_vol_points": rmse}, "metrics"
    try:
        source = load_eurex(valuation_date=record.valuation_date, archive=archive).spot_source
    except (FileNotFoundError, ValueError, KeyError, OSError):
        return {"spot_source": None, "calibration_rmse_vol_points": rmse}, "quotes"
    return {"spot_source": source, "calibration_rmse_vol_points": rmse}, "raw"


def market_fields(snap: MarketSnapshot) -> dict:
    """Spot, ATM-forward vols, 90-110 skews, 5y zero rate and implied dividend yield of a snapshot."""
    surf = snap.surface
    atm = surf.implied_vol(0.0, YEARS)
    k90, k110 = np.log(0.9), np.log(1.1)
    skew = 100 * (surf.implied_vol(k90, YEARS) - surf.implied_vol(k110, YEARS))
    return {
        "spot": float(snap.spot),
        "atm_fwd_vol_1y": float(atm[0]),
        "atm_fwd_vol_5y": float(atm[4]),
        "skew_90_110_1y": float(skew[0]),
        "skew_90_110_5y": float(skew[4]),
        "zero_rate_5y": float(snap.discount.zero_rate(YEARS)[4]),
        "div_yield_5y": float(implied_div_yield(snap.discount, snap.forward, YEARS)[4]),
    }


# Solves
@dataclass
class Solved:
    coupon: float
    stderr: float
    influence: np.ndarray


def _price_paths(perf: np.ndarray, market: MarketSnapshot, spec: AutocallSpec, mc: dict) -> Solved:
    """Solved coupon of `perf` discounted on `market`'s curve, with the per-path influence."""
    out = price_note(perf, spec, discount_factors(market, spec), antithetic=mc["antithetic"], target_price=TARGET_PRICE, return_influence=True)
    return Solved(float(out["coupon"]), float(out["coupon_stderr"]), out["coupon_influence"])


def solve_market(market: MarketSnapshot, spec: AutocallSpec = BASE_SPEC, mc: dict = REFERENCE_MC) -> Solved:
    """Local-vol solve of the base coupon on `market`; same numbers as `pricer.solve_coupon`, plus the influence."""
    return _price_paths(simulate_perf(market, spec, "local_vol", None, mc=mc), market, spec, mc)


def paired_se_bp(a: Solved, b: Solved, mc: dict) -> float:
    """Standard error (bp) of the coupon difference a - b solved on the same random numbers."""
    return float(1e4 * mc_estimate(a.influence - b.influence, mc["antithetic"])[1])


def substitution_move(m0: MarketSnapshot, m1: MarketSnapshot, s0: Solved, s1: Solved, spec: AutocallSpec = BASE_SPEC, mc: dict = REFERENCE_MC) -> dict:
    """Change of the solved coupon from market `m0` to market `m1`, split by sequential substitution.

    `s0`, `s1`: `solve_market` of the two markets (same `spec` and `mc`). One new simulation prices two steps: the paths
    of (surface of m1, forward and spot of m0) are priced on the discount curve of m0, then of m1."""
    m1.local_vol_model  # tabulate the later date's local vol once; the substituted market shares it
    step_a = replace(m0, surface=m1.surface, lv_settings=m1.lv_settings, _lv=m1._lv)
    perf = simulate_perf(step_a, spec, "local_vol", None, mc=mc)
    s_a = _price_paths(perf, m0, spec, mc)  # surface of m1 on the curves of m0
    s_b = _price_paths(perf, m1, spec, mc)  # plus the discount curve of m1
    surface_bp = 1e4 * (s_a.coupon - s0.coupon)
    discount_bp = 1e4 * (s_b.coupon - s_a.coupon)
    forward_bp = 1e4 * (s1.coupon - s_b.coupon)
    total_bp = (surface_bp + discount_bp) + forward_bp  # summed in this order so the identity holds in floating point
    return {
        "total_bp": total_bp,
        "total_bp_stderr": paired_se_bp(s1, s0, mc),
        "surface_bp": surface_bp,
        "surface_bp_stderr": paired_se_bp(s_a, s0, mc),
        "discount_bp": discount_bp,
        "discount_bp_stderr": paired_se_bp(s_b, s_a, mc),
        "forward_dividend_bp": forward_bp,
        "forward_dividend_bp_stderr": paired_se_bp(s1, s_b, mc),
        "telescoping_residual_bp": abs(total_bp - 1e4 * (s1.coupon - s0.coupon)),
        "substitution_order": list(SUBSTITUTION_ORDER),
    }


# History
def reusable_previous(previous: dict | None, current: dict) -> tuple[dict | None, str]:
    """(previous, reason): `previous` when its schema and settings equal `current` (code fingerprint apart), else (None, why)."""
    if not previous:
        return None, "no previous history"
    if previous.get("schema_version") != SCHEMA_VERSION:
        return None, f"previous schema {previous.get('schema_version')} != {SCHEMA_VERSION}"
    stored = previous.get("mc")
    compared = [k for k in current if k != "code_fingerprint"]
    if not isinstance(stored, dict) or any(stored.get(k) != current[k] for k in compared):
        changed = [k for k in compared if not isinstance(stored, dict) or stored.get(k) != current[k]]
        return None, f"settings changed ({', '.join(changed)})"
    if not isinstance(previous.get("rows"), list) or not isinstance(previous.get("moves"), list) or not isinstance(previous.get("records"), dict):
        return None, "previous history malformed"
    if stored.get("code_fingerprint") != current["code_fingerprint"]:
        return previous, "settings and note identical; pricing code changed (anchor check on the newest stored date)"
    return previous, "settings, note and pricing code identical"


def read_drift_limit(refresh_path: Path = ROOT / "scripts" / "refresh.py") -> tuple[float | None, str | None]:
    """(COUPON_DRIFT_LIMIT as a decimal per annum, None) read from the refresh script without importing it, or (None, reason)."""
    try:
        tree = ast.parse(Path(refresh_path).read_text())
    except (OSError, SyntaxError) as exc:
        return None, f"{refresh_path} unreadable: {type(exc).__name__}: {exc}"
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "COUPON_DRIFT_LIMIT" for t in node.targets):
            try:
                return float(ast.literal_eval(node.value)), None
            except (ValueError, TypeError):
                return None, "COUPON_DRIFT_LIMIT is not a literal in scripts/refresh.py"
    return None, "COUPON_DRIFT_LIMIT not found in scripts/refresh.py"


def weekly_moves(rows: list[dict], moves: list[dict] | tuple = ()) -> list[dict]:
    """Coupon change (bp) between each date and the date WEEK_BUSINESS_DAYS TARGET business days later, when both have a row.

    `stderr_upper_bound_bp`: sum of the paired standard errors of the `moves` chaining the two dates, a bound on the
    standard error whatever their correlation."""
    by_date = {date.fromisoformat(r["valuation_date"]): r for r in rows}
    chain = {m["from"]: m for m in moves}
    out = []
    for d, r in by_date.items():
        later = add_business_days(d, WEEK_BUSINESS_DAYS)
        if later in by_date:
            bound, cur, end = 0.0, d.isoformat(), later.isoformat()
            while cur < end and cur in chain:  # ISO dates sort as dates
                bound += chain[cur]["total_bp_stderr"]
                cur = chain[cur]["to"]
            out.append(
                {
                    "from": d.isoformat(),
                    "to": end,
                    "change_bp": 1e4 * (by_date[later]["coupon_solved"] - r["coupon_solved"]),
                    "stderr_upper_bound_bp": bound if cur == end else None,
                }
            )
    return sorted(out, key=lambda m: m["from"])


def summarize(rows: list[dict], moves: list[dict], drift_limit: float | None, drift_reason: str | None) -> dict:
    coupons = np.array([r["coupon_solved"] for r in rows])
    lo, hi = int(np.argmin(coupons)), int(np.argmax(coupons))
    daily = [m for m in moves if m["gap_business_days"] == 1]
    largest = max(daily, key=lambda m: abs(m["total_bp"])) if daily else None
    weekly = weekly_moves(rows, moves)
    if weekly:
        w = np.array([m["change_bp"] for m in weekly])
        top = max(weekly, key=lambda m: abs(m["change_bp"]))
        weekly_block = {
            "n": len(w),
            "definition": f"coupon change between a date and the date {WEEK_BUSINESS_DAYS} TARGET business days later, both with a row (overlapping windows); "
            "stderr_upper_bound_bp: sum of the paired standard errors of the daily moves between them (an upper bound of the Monte Carlo standard error)",
            "quantiles": {f"{q:g}": float(np.quantile(w, q)) for q in WEEKLY_QUANTILES},
            "min": float(w.min()),
            "max": float(w.max()),
            "largest_abs": {"change_bp": top["change_bp"], "stderr_upper_bound_bp": top["stderr_upper_bound_bp"], "from": top["from"], "to": top["to"]},
        }
    else:
        weekly_block = {"n": 0, "reason": "fewer than 6 dated rows within the window"}
    drift_bp = None if drift_limit is None else 1e4 * drift_limit
    return {
        "n_dates": len(rows),
        "first_date": rows[0]["valuation_date"],
        "last_date": rows[-1]["valuation_date"],
        "coupon_min": {"value": float(coupons[lo]), "date": rows[lo]["valuation_date"], "stderr": rows[lo]["coupon_solved_stderr"]},
        "coupon_max": {"value": float(coupons[hi]), "date": rows[hi]["valuation_date"], "stderr": rows[hi]["coupon_solved_stderr"]},
        "n_moves": len(moves),
        "n_daily_moves": len(daily),
        "largest_daily_move_bp": None
        if largest is None
        else {"value": largest["total_bp"], "stderr": largest["total_bp_stderr"], "date": largest["to"], "from": largest["from"]},
        "weekly_move_quantiles_bp": weekly_block,
        "drift_limit_bp": drift_bp,
        "drift_limit_reason": drift_reason,
        "largest_abs_weekly_move_over_drift_limit": (
            None if drift_bp is None or not weekly else abs(weekly_block["largest_abs"]["change_bp"]) / drift_bp
        ),
        "max_telescoping_residual_bp": max((m["telescoping_residual_bp"] for m in moves), default=None),
    }


def build_history(
    *,
    processed_dir: Path = DATA_PROCESSED,
    archive: Path = EUREX_ARCHIVE,
    until: date | None = None,
    spec: AutocallSpec = BASE_SPEC,
    mc: dict = REFERENCE_MC,
    previous: dict | None = None,
    full: bool = False,
    calibration_metrics: dict | None = None,
    drift_limit: tuple[float | None, str | None] = (None, "not read"),
    progress: Callable[[str], None] = lambda message: None,
) -> dict:
    """The market history as a dict ready for `save_metrics`, minus the script's run bookkeeping.

    `previous`: the stored `market_history.json`; rows with an unchanged record fingerprint and settings are reused, and
    the anchor rows simulated again must reproduce their stored coupon bit for bit, otherwise everything is recomputed."""
    records, skipped = collect_records(processed_dir, archive, until)
    if not records:
        raise ValueError(f"no processed market record up to {until} in {processed_dir}: run scripts/calibrate_market.py")
    current = settings_block(mc, spec)
    stored, why = (None, "--full") if full else reusable_previous(previous, current)
    try:
        return _assemble(records, skipped, stored, why, current, spec, mc, archive, calibration_metrics, drift_limit, progress)
    except StaleCache as exc:
        progress(f"stored history discarded: {exc}")
        return _assemble(records, skipped, None, f"discarded: {exc}", current, spec, mc, archive, calibration_metrics, drift_limit, progress)


def _assemble(
    records: list[Record],
    skipped: list[dict],
    stored: dict | None,
    why: str,
    current: dict,
    spec: AutocallSpec,
    mc: dict,
    archive: Path,
    calibration_metrics: dict | None,
    drift_limit: tuple[float | None, str | None],
    progress: Callable[[str], None],
) -> dict:
    t0 = time.perf_counter()
    stored_rows = {r["valuation_date"]: r for r in (stored or {}).get("rows", [])}
    stored_moves = {(m["from"], m["to"]): m for m in (stored or {}).get("moves", [])}
    stored_records = (stored or {}).get("records", {})
    iso = [r.valuation_date.isoformat() for r in records]
    reuse = {
        d
        for d, rec in zip(iso, records)
        if d in stored_rows and set(ROW_KEYS) <= set(stored_rows[d]) and stored_records.get(d, {}).get("fingerprint") == rec.fingerprint
    }
    by_date = dict(zip(iso, records))
    solved: dict[str, Solved] = {}
    anchored: list[str] = []
    move_anchors: list[list[str]] = []
    code_changed = stored is not None and stored["mc"].get("code_fingerprint") != current["code_fingerprint"]

    def solve(d: str) -> Solved:
        if d not in solved:
            t = time.perf_counter()
            solved[d] = solve_market(by_date[d].snapshot, spec, mc)
            if d in reuse:  # a stored row simulated again as the earlier end of a new move must not have changed
                anchored.append(d)
                if solved[d].coupon != stored_rows[d]["coupon_solved"]:
                    raise StaleCache(f"{d}: coupon {solved[d].coupon!r} now, {stored_rows[d]['coupon_solved']!r} stored")
            progress(f"solved {d}: {1e2 * solved[d].coupon:.4f}% (SE {1e4 * solved[d].stderr:.2f} bp, {time.perf_counter() - t:.1f}s)")
        return solved[d]

    if code_changed and reuse:
        solve(max(reuse))  # changed code must still reproduce the newest stored coupon
        # rows do not exercise the split code, so the newest stored move between two reused dates is recomputed too
        pairs = [(d0, d1) for d0, d1 in zip(iso, iso[1:]) if (d0, d1) in stored_moves and d0 in reuse and d1 in reuse]
        if pairs:
            d0, d1 = pairs[-1]
            again = substitution_move(by_date[d0].snapshot, by_date[d1].snapshot, solve(d0), solve(d1), spec, mc)
            differ = sorted(k for k, v in again.items() if stored_moves[(d0, d1)].get(k) != v)
            if differ:
                raise StaleCache(f"move {d0} -> {d1}: {', '.join(differ)} differ from the stored move")
            move_anchors.append([d0, d1])
    rows, records_block = [], {}
    for d, rec in zip(iso, records):
        diag, source = diagnostics(rec, calibration_metrics, archive)
        records_block[d] = {"kind": rec.kind, "fingerprint": rec.fingerprint, "diagnostics_from": source}
        if d in reuse:
            # the anchors test the coupon only; columns derived from the record must also match the stored ones
            derived = {**market_fields(rec.snapshot), "calibration_rmse_vol_points": diag["calibration_rmse_vol_points"]}
            differ = sorted(k for k in DERIVED_KEYS if not _same_value(derived[k], stored_rows[d].get(k)))
            if differ:
                raise StaleCache(f"{d}: {', '.join(differ)} derived again from the record differ from the stored row")
            rows.append(stored_rows[d])
            continue
        s = solve(d)
        rows.append({"valuation_date": d, **market_fields(rec.snapshot)} | {"spot_source": diag["spot_source"], "calibration_rmse_vol_points": diag["calibration_rmse_vol_points"], "coupon_solved": s.coupon, "coupon_solved_stderr": s.stderr})
    rows = [_ordered_row(r) for r in rows]

    moves, moves_reused = [], 0
    for d0, d1 in zip(iso, iso[1:]):
        key = (d0, d1)
        if key in stored_moves and d0 in reuse and d1 in reuse:
            moves.append(stored_moves[key])
            moves_reused += 1
            continue
        t = time.perf_counter()
        move = substitution_move(by_date[d0].snapshot, by_date[d1].snapshot, solve(d0), solve(d1), spec, mc)
        gap = business_days_between(date.fromisoformat(d0), date.fromisoformat(d1))
        moves.append({"from": d0, "to": d1, "gap_business_days": gap, **move})
        progress(f"move {d0} -> {d1}: {move['total_bp']:+.2f} bp (SE {move['total_bp_stderr']:.2f}) in {time.perf_counter() - t:.1f}s")

    rows_recomputed = [d for d in iso if d not in reuse]
    moves_recomputed = len(moves) - moves_reused
    drift, drift_reason = drift_limit
    return {
        "schema_version": SCHEMA_VERSION,
        "valuation_date": iso[-1],
        "rows": rows,
        "moves": moves,
        "summary": summarize(rows, moves, drift, drift_reason),
        "skipped_dates": skipped,
        "records": records_block,
        "mc": {**current, "grid": f"{mc['n_paths']} antithetic paths, {mc['steps_per_year']} steps a year, seed {mc['seed']}"},
        "incremental": {
            "mode": "incremental" if stored is not None else "full",
            "reason": why,
            "rows_reused": len(iso) - len(rows_recomputed),
            "rows_recomputed": rows_recomputed,
            "moves_reused": moves_reused,
            "moves_recomputed": moves_recomputed,
            "anchors_checked_bit_for_bit": anchored,
            "move_anchors_checked_bit_for_bit": move_anchors,
            "seconds": time.perf_counter() - t0,
            "load_average": list(os.getloadavg()),
        },
        "units": UNITS,
        "assumptions": assumptions(mc),
    }


ROW_KEYS = (
    "valuation_date",
    "spot",
    "spot_source",
    "atm_fwd_vol_1y",
    "atm_fwd_vol_5y",
    "skew_90_110_1y",
    "skew_90_110_5y",
    "zero_rate_5y",
    "div_yield_5y",
    "calibration_rmse_vol_points",
    "coupon_solved",
    "coupon_solved_stderr",
)


# Columns derived from the record without simulation, compared on every reused row; spot_source is left out (it depends
# on the machine and the run for a full snapshot).
DERIVED_KEYS = (
    "spot",
    "atm_fwd_vol_1y",
    "atm_fwd_vol_5y",
    "skew_90_110_1y",
    "skew_90_110_5y",
    "zero_rate_5y",
    "div_yield_5y",
    "calibration_rmse_vol_points",
)


def _same_value(a, b) -> bool:
    """Equality of two row values with NaN equal to NaN, so a stored NaN does not force a recomputation."""
    return a == b or (isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b))


def _ordered_row(row: dict) -> dict:
    return {k: row[k] for k in ROW_KEYS}
