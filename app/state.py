"""Cached data access and pricing helpers of the app (no layout code).

Caches are keyed on file modification times, so a refresh invalidates them. Paths are keyed on grid, model inputs, path
count, seed and snapshot only: barriers, trigger, memory and coupon reprice the same paths.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from autocall.analysis.config import BASKET, REFERENCE_MC
from autocall.analysis.pricer import (
    DEFAULT_BUMPS,
    GREEKS_RUNS,
    PricingSettings,
    atm_forward_vol,
    bump_plan,
    discount_factors,
    greeks,
    greeks_on_paths,
    simulate_perf,
)
from autocall.analysis.pricing import round_down_coupon
from autocall.analysis.risk import FESX_POINT_VALUE, NOTIONAL  # noqa: F401
from autocall.analysis.risk import fesx_contracts as risk_fesx_contracts
from autocall.analysis.sensitivity import RealisedStats, cut_at, realised_stats, window_start
from autocall.backtest import load_basket_history, load_sx5e_history, run_backtest, summarize
from autocall.backtest.history import BASKET_PROCESSED_FILE, SX5E_PROCESSED_FILE
from autocall.market import MarketSnapshot, load_market
from autocall.market.curves import implied_div_yield
from autocall.market.snapshot import list_processed_dates, processed_path, record_kind, resolve_market_date
from autocall.mc import DEFAULT_BATCH_SIZE, price_note, simulate_bs_basket
from autocall.product import AutocallSpec, cashflow_components, mc_estimate, worst_of
from autocall.refresh_contract import RENDERED_DOCS, RUNNING_STALE_HOURS, STALE_BANNER_RE, shown_in_language  # noqa: F401
from autocall.results import METRICS, RESULTS, ROOT
from autocall.runlock import LOCK_NAME, is_held, read_holder

INDEX, WORSTOF = "index", "worstof"
LAUNCH_START = "2000-01-03"  # first date of the basket closes, shared by both backtests
INDEX_LAUNCH = "1998-02-26"  # Euro Stoxx 50 launch date; earlier values are back-calculated
SURROGATE_DIR = RESULTS / "surrogate"
TICKER_NAMES = {"TTE.PA": "TotalEnergies", "MC.PA": "LVMH", "SAN.PA": "Sanofi"}
REALISED_YEARS = 5
# Realised windows of the worst-of inputs, named as in sensitivity.json; MANUAL means typed by the user.
WINDOW_LONGEST, WINDOW_RECENT, WINDOW_MANUAL = "full_sample", "last_5y", "manual"


# Inputs
@dataclass(frozen=True)
class Basket:
    """Black-Scholes inputs of the worst-of. The window and typed fields only label the source and do not enter `key`.
    `corr_matrix`, when given, is the pairwise matrix the paths are drawn with; `corr` is then its mean off-diagonal entry.
    """

    vols: tuple[float, ...]
    corr: float
    rate: float
    div: float
    vol_window: str = WINDOW_MANUAL
    corr_window: str = WINDOW_MANUAL
    rate_typed: bool = False
    div_typed: bool = False
    corr_matrix: tuple[tuple[float, ...], ...] | None = None

    def key(self) -> tuple:
        return (self.vols, self.corr, self.rate, self.div, self.corr_matrix)


@dataclass(frozen=True)
class Inputs:
    """Everything the sidebar sets. `spec.coupon_rate` is a placeholder: the coupon is chosen in the Pricing tab."""

    underlying: str
    spec: AutocallSpec
    target_price: float
    funding_spread: float  # continuously compounded, decimal
    n_paths: int
    seed: int
    basket: Basket | None = None
    market_key: tuple | None = None  # `market_source()` of the snapshot the index note is priced on

    @property
    def terms(self) -> dict:
        return spec_terms(self.spec)

    @property
    def basket_key(self) -> tuple | None:
        return self.basket.key() if self.underlying == WORSTOF and self.basket else None

    @property
    def asof(self) -> str:
        """ISO valuation date of the snapshot of `market_key` (the live one when None); the realised windows are cut there."""
        return (self.market_key if self.market_key is not None else market_source())[0]


def spec_terms(spec: AutocallSpec) -> dict:
    """Payoff terms without the coupon."""
    return {k: v for k, v in asdict(spec).items() if k != "coupon_rate"}


def mc_settings(n_paths: int, seed: int) -> dict:
    return {**REFERENCE_MC, "n_paths": int(n_paths), "seed": int(seed)}


def round_down_5bp(coupon: float) -> float:
    """Coupon rounded down to 5 bp with `round_down_coupon`. That refuses a negative coupon, so the magnitude is rounded
    and the sign put back (towards zero)."""
    return math.copysign(round_down_coupon(abs(coupon)), coupon) + 0.0  # + 0.0: no negative zero


def equicorrelation(rho: float, n: int = 3) -> np.ndarray:
    return rho * np.ones((n, n)) + (1.0 - rho) * np.eye(n)


def matrix_key(matrix) -> tuple[tuple[float, ...], ...]:
    """A correlation matrix as nested tuples of floats (hashable, for cache keys)."""
    return tuple(tuple(float(x) for x in row) for row in np.asarray(matrix, dtype=float))


def basket_correlation(basket_key: tuple) -> np.ndarray:
    """Correlation matrix a `Basket.key()` is simulated with: its pairwise matrix if any, else the common correlation."""
    vols, corr, _rate, _div, *rest = basket_key
    matrix = rest[0] if rest else None
    return np.asarray(matrix, dtype=float) if matrix is not None else equicorrelation(corr, len(vols))


# Market and histories
# Errors a damaged processed snapshot can raise (truncated JSON, missing or mistyped fields).
SNAPSHOT_ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError)


def _mtime_ns(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def market_source(valuation_date: date | str | None = None) -> tuple[str, str, int | None]:
    """Cache key of a snapshot: (valuation date, processed file name, mtime in ns or None without a processed file, which
    `load_market` rebuilds from the raw Eurex folder). `source` None resolves the live date through market_latest.json.
    Cheap enough to run on every rerun.
    """
    vd = resolve_market_date(valuation_date)
    path = processed_path(vd)
    return vd.isoformat(), path.name, _mtime_ns(path)


@st.cache_resource(show_spinner="Loading the market snapshot", max_entries=4)
def load_snapshot(source: tuple) -> MarketSnapshot:
    market = load_market(source[0])
    market.local_vol_model  # noqa: B018  tabulate the Dupire local vol once, before sessions share it
    return market


def get_market() -> MarketSnapshot:
    """The live snapshot (market_latest.json)."""
    return load_snapshot(market_source())


def snapshot_of(market_key: tuple | None) -> MarketSnapshot:
    """Snapshot of `Inputs.market_key`; the live one when None."""
    return load_snapshot(market_key) if market_key is not None else get_market()


@dataclass(frozen=True)
class LiveMarket:
    """Snapshot the page prices, its cache key, and why the pointer's snapshot was not used (None when it was)."""

    snapshot: MarketSnapshot
    source: tuple
    problem: str | None = None


def _usable(snapshot: MarketSnapshot) -> MarketSnapshot:
    """`snapshot` when it is a full record; a compact record has no quotes, which the Market tab needs, so it raises ValueError."""
    if snapshot.is_compact or snapshot.quotes is None:
        raise ValueError("a compact record (no quotes) is an archive of a calibration, not a snapshot the page can price on")
    return snapshot


def live_market() -> LiveMarket:
    """The snapshot market_latest.json points at; when it cannot be read, the newest older full snapshot that can, with
    the reason in `problem`. Compact records are never used. Raises FileNotFoundError when none can be read."""
    source = market_source()
    try:
        return LiveMarket(_usable(load_snapshot(source)), source)
    except SNAPSHOT_ERRORS as err:
        problem = f"{source[1]}: {type(err).__name__}: {err}"
    latest = date.fromisoformat(source[0])
    for vd in reversed(list_processed_dates()):
        if vd >= latest:
            continue
        older = market_source(vd)
        try:
            if record_kind(processed_path(vd)) != "full":
                continue  # compact record: skipped before it is loaded
            return LiveMarket(_usable(load_snapshot(older)), older, problem)
        except SNAPSHOT_ERRORS:
            continue
    raise FileNotFoundError(f"{problem}; no older full processed snapshot can be read")


def market_defaults(market: MarketSnapshot) -> dict:
    """5y zero rate and implied dividend yield of the snapshot (the worst-of defaults)."""
    t = np.array([5.0])
    return {
        "rate": float(market.discount.zero_rate(t)[0]),
        "div": float(implied_div_yield(market.discount, market.forward, t)[0]),
    }


def history_key(underlying: str) -> tuple[str, int | None]:
    """Cache key of the history a backtest of `underlying` reads: file name and modification time (ns)."""
    path = SX5E_PROCESSED_FILE if underlying == INDEX else BASKET_PROCESSED_FILE
    return path.name, _mtime_ns(path)


@st.cache_data(show_spinner=False, max_entries=2)
def _sx5e_history(file_key: tuple) -> pd.Series:
    return load_sx5e_history()


def sx5e_history() -> pd.Series:
    return _sx5e_history(history_key(INDEX))


@st.cache_data(show_spinner=False, max_entries=2)
def _basket_history(file_key: tuple) -> pd.DataFrame:
    return load_basket_history(list(BASKET))[0]


def basket_history() -> pd.DataFrame:
    return _basket_history(history_key(WORSTOF))


def _window_summary(stats: RealisedStats) -> dict:
    pairs = stats.corr[np.triu_indices_from(stats.corr, k=1)]
    return {
        "tickers": list(stats.names),
        "vols": [float(v) for v in stats.vols],
        "corr": stats.mean_pairwise_corr,
        "pairs": [float(p) for p in pairs],
        "matrix": [[float(x) for x in row] for row in stats.corr],
        "start": stats.first_return,
        "end": stats.last_return,
        "n_returns": stats.n_returns,
    }


def realised_windows(asof: date | str) -> dict[str, dict]:
    """Realised vols (std ddof 1 x sqrt(252)) and mean Pearson correlation of the basket's daily log returns, as in
    sensitivity.json. Closes after `asof` are dropped; WINDOW_RECENT starts REALISED_YEARS calendar years before the last
    close.
    """
    return _realised_windows(history_key(WORSTOF), pd.Timestamp(asof).date().isoformat())


@st.cache_data(show_spinner=False, max_entries=2)
def _realised_windows(file_key: tuple, asof: str) -> dict[str, dict]:
    px = cut_at(basket_history(), asof)
    return {
        WINDOW_LONGEST: _window_summary(realised_stats(px)),
        WINDOW_RECENT: _window_summary(realised_stats(px, window_start(px.index[-1], REALISED_YEARS))),
    }


def realised_basket(window: str, asof: date | str) -> dict:
    """Realised vols and mean pairwise correlation of one window of `realised_windows(asof)`."""
    return realised_windows(asof)[window]


def reference_pricing() -> dict | None:
    """results/metrics/pricing.json (the reference run of the base note) if it exists, else None."""
    try:
        return json.loads((METRICS / "pricing.json").read_text())
    except (OSError, ValueError):
        return None


def finite_number(x) -> float | None:
    """`x` as a float when it is a finite real number (not a bool), else None."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x) if math.isfinite(x) else None


def reference_run() -> dict | None:
    """Fields of pricing.json the app quotes, type-checked. None when the file is missing or unreadable, {"problem": ...}
    when it has no numeric `coupon_solved`; otherwise coupon, se, quoted, n_paths, spec, target, valuation_date, the
    simulation settings (seed, steps_per_year, antithetic, batch_size) and the rounding check (rounding_resolved,
    rounding_z). Each is None when absent or mistyped; a missing batch size means the engine default."""
    ref = reference_pricing()
    if ref is None:
        return None
    if not isinstance(ref, dict) or finite_number(ref.get("coupon_solved")) is None:
        return {"problem": "results/metrics/pricing.json has no numeric coupon_solved"}
    mc = ref.get("mc") if isinstance(ref.get("mc"), dict) else {}
    stability = ref.get("coupon_rounding_stability") if isinstance(ref.get("coupon_rounding_stability"), dict) else {}
    n = mc.get("n_paths")
    vd = ref.get("valuation_date")

    def integer(v: object) -> int | None:
        return v if isinstance(v, int) and not isinstance(v, bool) else None

    return {
        "coupon": finite_number(ref["coupon_solved"]),
        "se": finite_number(ref.get("coupon_solved_stderr")),
        "quoted": finite_number(ref.get("coupon_quoted")),
        "n_paths": n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else None,
        "spec": ref.get("spec") if isinstance(ref.get("spec"), dict) else None,
        "target": finite_number(ref.get("target_price")),
        "valuation_date": vd if isinstance(vd, str) and vd else None,
        "seed": integer(mc.get("seed")),
        "steps_per_year": integer(mc.get("steps_per_year")),
        "antithetic": mc.get("antithetic") if isinstance(mc.get("antithetic"), bool) else None,
        "batch_size": integer(mc.get("batch_size", DEFAULT_BATCH_SIZE)),
        "rounding_resolved": stability.get("resolved") if isinstance(stability.get("resolved"), bool) else None,
        "rounding_z": finite_number(stability.get("z_to_nearest_boundary")),
    }


def paths_nested_in_reference(n_paths: int, seed: int, ref: dict) -> bool:
    """True when this page's local-vol paths are a subset of the reference run's: same seed, antithetic layout, grid and
    batch size, and no more paths. `simulate_local_vol` draws one `SeedSequence.spawn` stream per batch whatever n_paths,
    so the smaller run is the first batches of the larger one."""
    mine = mc_settings(n_paths, seed)
    return (
        ref.get("seed") == mine["seed"]
        and ref.get("antithetic") is True
        and bool(mine["antithetic"])
        and ref.get("steps_per_year") == mine["steps_per_year"]
        and ref.get("batch_size") == int(mine.get("batch_size", DEFAULT_BATCH_SIZE))
        and isinstance(ref.get("n_paths"), int)
        and mine["n_paths"] <= ref["n_paths"]
    )


def published_valuation_dates() -> dict[str, str]:
    """Valuation date of calibration.json and pricing.json, by file; a missing, unreadable or dateless file is left out."""
    out = {}
    for name in ("calibration.json", "pricing.json"):
        try:
            vd = json.loads((METRICS / name).read_text()).get("valuation_date")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(vd, str) and vd:
            out[f"results/metrics/{name}"] = vd
    return out


def surrogate_metrics() -> dict | None:
    """results/metrics/surrogate.json (test-set accuracy and timings of the network) if it exists, else None."""
    try:
        return json.loads((METRICS / "surrogate.json").read_text())
    except (OSError, ValueError):
        return None


def value_and_se(node) -> tuple[float, float | None] | None:
    """(value, stderr) of a metrics leaf {"value": x, "stderr": s}; None when `value` is not finite, stderr None when absent."""
    if not isinstance(node, dict) or finite_number(node.get("value")) is None:
        return None
    return float(node["value"]), finite_number(node.get("stderr"))


def published_figures(first_call_obs: int = 1) -> dict:
    """Risk-neutral figures of the reference run in pricing.json: issuer margin at the quoted coupon, probability of
    ending at the first callable observation, probability of a capital loss. Each is (value, stderr) or None."""
    ref = reference_pricing()
    out: dict = {"margin": None, "p_call_first": None, "p_loss": None}
    if not isinstance(ref, dict):
        return out
    out["margin"] = value_and_se(ref.get("issuer_margin_at_quoted"))
    decomposition = ref.get("decomposition") if isinstance(ref.get("decomposition"), dict) else {}
    by_obs = decomposition.get("end_probability_by_observation")
    if isinstance(by_obs, list) and 1 <= first_call_obs <= len(by_obs) and isinstance(by_obs[first_call_obs - 1], dict):
        out["p_call_first"] = value_and_se(by_obs[first_call_obs - 1].get("probability"))
    maturity = decomposition.get("maturity")
    if isinstance(maturity, dict):
        out["p_loss"] = value_and_se(maturity.get("p_capital_loss"))
    return out


def spec_matches(recorded: dict | None, terms: dict) -> bool:
    """True when a recorded `spec` block holds the payoff terms `terms`. A term the block lacks must equal the
    AutocallSpec default (risk.json has no `trigger_step_down`, whose default is 0)."""
    if not isinstance(recorded, dict):
        return False
    defaults = spec_terms(AutocallSpec())
    for key, value in terms.items():
        have = recorded.get(key, defaults[key])
        if isinstance(value, bool):
            if have is not value:
                return False
        elif finite_number(have) is None or not math.isclose(have, value, rel_tol=1e-12, abs_tol=1e-12):
            return False
    return True


def published_risk_check(
    market: MarketSnapshot, terms: dict | None = None, coupon: float | None = None, funding_spread: float = 0.0
) -> tuple[dict | None, str | None]:
    """(risk.json, None) when it describes this snapshot, these terms, this coupon and no funding spread; otherwise
    (None, why), the reason being a sentence the page shows. `terms` and `coupon` are skipped when None."""
    record = _read_json_object(METRICS / "risk.json")
    if record is None:
        return None, "results/metrics/risk.json does not exist yet (scripts/run_risk.py writes it)."
    if UNREADABLE in record:
        return None, f"results/metrics/risk.json cannot be read ({_short(record[UNREADABLE])})."
    where = record.get("market") if isinstance(record.get("market"), dict) else {}
    vd, this_date = where.get("valuation_date"), market.valuation_date.isoformat()
    if vd != this_date:
        return None, f"results/metrics/risk.json describes the market of {vd if isinstance(vd, str) else 'an unrecorded date'}, not the snapshot of {this_date}."
    if funding_spread != 0.0:
        return None, "results/metrics/risk.json is computed without an issuer funding spread; the page uses one."
    if terms is not None and not spec_matches(record.get("spec"), terms):
        return None, "results/metrics/risk.json describes the base note; the terms on this page differ."
    if coupon is not None:
        recorded = record.get("coupon") if isinstance(record.get("coupon"), dict) else {}
        have = finite_number(recorded.get("value"))
        if have is None or not math.isclose(have, coupon, rel_tol=0.0, abs_tol=1e-12):
            shown = f"{100 * have:.2f}%" if have is not None else "an unrecorded coupon"
            return None, f"results/metrics/risk.json is computed at a coupon of {shown}; the coupon on this page is {100 * coupon:.2f}%."
    return record, None


def published_risk(market: MarketSnapshot, terms: dict | None = None, coupon: float | None = None, funding_spread: float = 0.0) -> dict | None:
    """risk.json when `published_risk_check` accepts it, else None."""
    return published_risk_check(market, terms, coupon, funding_spread)[0]


METRICS_SCRIPT = {
    "pde.json": "scripts/run_pde.py",
    "model_risk.json": "scripts/run_model_risk.py",
    "structuring.json": "scripts/run_structuring.py",
    "market_history.json": "scripts/run_market_history.py",
    "sensitivity.json": "scripts/run_sensitivity.py",
    "calibration.json": "scripts/calibrate_market.py",
}


def dig(record, *path):
    """`record[path[0]][path[1]]...`; None as soon as a step is missing or not a dict."""
    for key in path:
        if not isinstance(record, dict) or key not in record:
            return None
        record = record[key]
    return record


def published_metrics(
    name: str, market: MarketSnapshot, terms: dict | None = None, date_path: tuple = ("valuation_date",), spec_path: tuple = ("spec",),
    require_date: bool = True,
) -> tuple[dict | None, str | None]:
    """(results/metrics/<name>, None) when the file is readable, has the valuation date of `market` (at `date_path`;
    `require_date=False` for a series cut with `history_rows_until`) and, if `terms` is given, a spec block at `spec_path`
    with these terms; otherwise (None, why), a sentence the page shows."""
    where = f"results/metrics/{name}"
    record = _read_json_object(METRICS / name)
    if record is None:
        return None, f"{where} does not exist yet ({METRICS_SCRIPT.get(name, 'its script')} writes it)."
    if UNREADABLE in record:
        return None, f"{where} cannot be read ({_short(record[UNREADABLE])})."
    vd, this_date = dig(record, *date_path), market.valuation_date.isoformat()
    if require_date and vd != this_date:
        return None, f"{where} describes the market of {vd if isinstance(vd, str) else 'an unrecorded date'}, not the snapshot of {this_date}."
    if terms is not None and not spec_matches(dig(record, *spec_path), terms):
        return None, f"{where} describes the base note; the terms on this page differ."
    return record, None


def history_rows_until(rows, valuation_date: str, key: str = "valuation_date") -> list[dict]:
    """The dict rows whose `key` is an ISO date not after `valuation_date`, in order."""
    if not isinstance(rows, list):
        return []
    return [r for r in rows if isinstance(r, dict) and isinstance(r.get(key), str) and r[key] <= valuation_date]


def fesx_contracts(delta_per_1pct_spot: float, delta_stderr: float | None, spot: float) -> tuple[float, float | None]:
    """FESX contracts the bank buys (positive) to hedge EUR 10m of the note it is short, and their standard error.
    `delta_per_1pct_spot` is the note's delta per unit of notional (positive when the note gains as the index rises), so
    the bank's delta is -NOTIONAL * delta per +1% index, hedged with contracts worth 0.01 * spot * 10 EUR each for 1%.
    """
    contracts = risk_fesx_contracts(-NOTIONAL * delta_per_1pct_spot, spot)["contracts"]
    se = None if delta_stderr is None else abs(risk_fesx_contracts(-NOTIONAL * abs(delta_stderr), spot)["contracts"])
    return contracts, se


def _short(value, limit: int = 200) -> str:
    return str(value).strip().splitlines()[0][:limit] if str(value).strip() else ""


# Paths and pricing
@st.cache_data(show_spinner="Simulating paths", max_entries=2)
def simulate_paths(
    underlying: str, maturity: int, obs_per_year: int, n_paths: int, seed: int, basket_key: tuple | None, market_key: tuple | None = None
) -> np.ndarray:
    """(n_paths, n_obs) performance of the index (local vol on the snapshot of `market_key`) or worst performance of the
    basket (Black-Scholes; `market_key` is then None and everything is in `basket_key`, a `Basket.key()`)."""
    grid = AutocallSpec(maturity_years=maturity, obs_per_year=obs_per_year)
    if underlying == INDEX:
        return simulate_perf(snapshot_of(market_key), grid, "local_vol", mc=mc_settings(n_paths, seed))
    vols, _corr, rate, div, *_ = basket_key
    perf = simulate_bs_basket(vols, basket_correlation(basket_key), rate, div, grid.obs_times(), n_paths, seed, True)
    return worst_of(perf)


def basket_discount(spec: AutocallSpec, rate: float, funding_spread: float) -> np.ndarray:
    return np.exp(-(rate + funding_spread) * spec.obs_times())


def antithetic_stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error along axis 0 on antithetic pair averages (as `mc_estimate`)."""
    v = np.asarray(values, dtype=float)
    half = v.shape[0] // 2
    pairs = 0.5 * (v[:half] + v[half:])
    return pairs.mean(axis=0), pairs.std(axis=0, ddof=1) / math.sqrt(half)


UNREADABLE = "_unreadable"  # key of the record returned for a status file that exists but cannot be read


def _read_json_object(path: Path) -> dict | None:
    """JSON object of `path`; None when the file does not exist; {UNREADABLE: why} when it exists but is not a readable object."""
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as err:
        return {UNREADABLE: f"{type(err).__name__}: {err}"[:200]}
    return data if isinstance(data, dict) else {UNREADABLE: f"a JSON {type(data).__name__}, not an object"}


def refresh_status() -> dict | None:
    """results/refresh_status.json (last refresh run) as a JSON object; None when absent; {UNREADABLE: why} when unreadable."""
    return _read_json_object(RESULTS / "refresh_status.json")


def refresh_failure() -> dict | None:
    """results/refresh_failure.json when it holds a JSON object, else None. A failed run leaves it while
    refresh_status.json keeps the last successful run; the next successful run removes it.
    """
    record = _read_json_object(RESULTS / "refresh_failure.json")
    return None if record is None or UNREADABLE in record else record


LOCK_HELD, LOCK_FREE, BY_AGE = "lock held", "lock free", "age"  # how `run_alive` judged a "running" status
LOCK_OTHER = "lock held by another writer"  # the run died; another process holds the lock


def run_lock_held() -> bool | None:
    """Whether a process holds the run lock of the results folder: True held, False free, None when it cannot be probed.
    Read-only."""
    try:
        return is_held(RESULTS / LOCK_NAME)
    except OSError:
        return None


def run_lock_holder_pid() -> int | None:
    """The pid the run lock's record names, None when there is no readable record."""
    holder = read_holder(RESULTS / LOCK_NAME)
    return holder.pid if holder is not None else None


def run_alive(status: dict, now: datetime) -> tuple[bool, str]:
    """(alive, how it was judged) for the run a "running" status describes. A local status is judged by the run lock:
    alive while its own run (or an unknown pid) holds it. The RUNNING_STALE_HOURS age rule applies to a status from
    GitHub, an unknown host, or a lock that cannot be probed."""
    if status.get("host") == "local":
        held = run_lock_held()
        if held is not None:
            if not held:
                return False, LOCK_FREE
            holder_pid = run_lock_holder_pid()
            try:
                pid = int(status.get("pid"))
            except (TypeError, ValueError):
                pid = None
            if holder_pid is not None and pid is not None and holder_pid != pid:
                return False, LOCK_OTHER
            return True, LOCK_HELD
    started = status.get("started_at")
    try:
        t = datetime.fromisoformat(started.strip().replace("Z", "+00:00")) if isinstance(started, str) else None
    except ValueError:
        t = None
    if t is None:
        return False, BY_AGE
    t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    return (now - t).total_seconds() / 3600 <= RUNNING_STALE_HOURS, BY_AGE



def stale_documents(root: Path = ROOT) -> dict[str, dict] | None:
    """{target: {"shows", "failed_on"}} for every rendered document whose first line is the stale banner ({} when none).
    None when a document exists but cannot be read. `shows` is in English whichever language the banner is in."""
    out = {}
    for target in RENDERED_DOCS:
        try:
            with (Path(root) / target).open(encoding="utf-8") as f:
                first = f.readline().rstrip("\r\n")
        except FileNotFoundError:
            continue
        except (OSError, UnicodeDecodeError):
            return None
        m = STALE_BANNER_RE.match(first)
        if m:
            out[target] = {"shows": shown_in_language(m.group("shown"), False), "failed_on": m.group("failed_on")}
    return out


TIMESERIES_NUMERIC = ("coupon_solved", "coupon_solved_stderr", "atm_fwd_vol_5y")


def timeseries() -> pd.DataFrame | None:
    """results/timeseries.csv (one row per refresh) sorted by valuation date; None when absent, unreadable or without a
    valuation_date column. The plotted numeric columns are coerced (a malformed cell becomes NaN)."""
    try:
        frame = pd.read_csv(RESULTS / "timeseries.csv")
    except (OSError, ValueError):
        return None
    if "valuation_date" not in frame.columns:
        return None
    frame["valuation_date"] = pd.to_datetime(frame["valuation_date"], errors="coerce")
    frame = frame.dropna(subset=["valuation_date"])
    for column in TIMESERIES_NUMERIC:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.sort_values("valuation_date").reset_index(drop=True)


def lowest_quoted_perf(market: MarketSnapshot, maturity: float) -> float:
    """S_T / S_0 of the lowest strike kept in the fit (`market.quotes`, after the quote filter, not the lowest Eurex
    strike) at the listed expiry nearest to `maturity`."""
    q = market.quotes
    expiries = np.unique(q.T)
    t_near = float(expiries[np.argmin(np.abs(expiries - maturity))])
    k_min = float(q.k[np.isclose(q.T, t_near)].min())
    return float(np.exp(k_min) * market.fwd(t_near) / market.spot)


def evaluate_paths(perf: np.ndarray, spec: AutocallSpec, df: np.ndarray, target: float, low_perf: float | None = None) -> dict:
    """Solved coupon, price legs, life, end distribution and loss statistics on simulated paths (antithetic layout).
    `influence` is the per-path influence of the solved coupon (delta method): on the same random numbers the standard
    error of a coupon difference is `mc_estimate(a["influence"] - b["influence"], True)`.
    """
    note = price_note(perf, spec, df, True, target, return_influence=True)
    cf = cashflow_components(perf, spec)
    red = cf.redemption @ df
    ann = (cf.coupon_units @ df) / spec.obs_per_year
    ends = cf.end_obs
    onehot = (ends[:, None] == np.arange(spec.n_obs)).astype(float)
    p_end, p_end_se = antithetic_stats(onehot)

    final = perf[:, -1]
    alive = ends == spec.n_obs - 1
    loss = (alive & (final < spec.protection_barrier)).astype(float)
    loss_amt = np.where(loss > 0, 1.0 - final, 0.0)
    p_loss, p_loss_se = antithetic_stats(loss)
    lgl = lgl_se = None
    if loss.sum() > 0:
        lgl = float(loss_amt.sum() / loss.sum())
        lgl_se = float(antithetic_stats((loss_amt - lgl * loss) / loss.mean())[1])
    p_alive, p_alive_se = antithetic_stats(alive.astype(float))
    par = alive & (cf.redemption[:, -1] >= 1.0)
    par_coupon = par & (cf.coupon_units[:, -1] > 0.0)
    called_by_1y = (~alive) & (spec.obs_times()[ends] <= 1.0 + 1e-9)
    out = {
        "coupon": note["coupon"],
        "coupon_se": note["coupon_stderr"],
        "influence": note["coupon_influence"],
        "redemption_leg": note["redemption_leg"],
        "redemption_leg_se": note["redemption_leg_stderr"],
        "coupon_annuity": note["coupon_annuity"],
        "coupon_annuity_se": note["coupon_annuity_stderr"],
        "expected_life": note["expected_life_years"],
        "expected_life_se": float(antithetic_stats(spec.obs_times()[ends])[1]),
        "end_probability": p_end,
        "end_probability_se": p_end_se,
        "p_alive": float(p_alive),
        "p_alive_se": float(p_alive_se),
        "p_loss": float(p_loss),
        "p_loss_se": float(p_loss_se),
        "loss_given_loss": lgl,
        "loss_given_loss_se": lgl_se,
        "final_alive": final[alive],
        "red_path": red,
        "ann_path": ann,
        "n_paths": int(perf.shape[0]),
        "p_below_low": None,
        "p_below_low_se": None,
        "low_perf": low_perf,
    }
    for name, flags in (("p_matured_par", par), ("p_matured_par_coupon", par_coupon), ("p_matured_par_no_coupon", par & ~par_coupon), ("p_called_year1", called_by_1y)):
        mean, se = antithetic_stats(flags.astype(float))
        out[name], out[f"{name}_se"] = float(mean), float(se)
    if low_perf is not None:
        below, below_se = antithetic_stats((final < low_perf).astype(float))
        out["p_below_low"], out["p_below_low_se"] = float(below), float(below_se)
    return out


PAIRED, INDEPENDENT = "paired", "independent"  # how `compare` relates two evaluations


def compare(base: dict, ev: dict) -> tuple[float, float, str]:
    """(coupon of `ev` minus `base` in bp, its standard error in bp, PAIRED | INDEPENDENT). Paired when both share a
    `paths_id`: the s.e. of the per-path influence difference. Otherwise sqrt(se_a^2 + se_b^2), which overstates the
    noise of positively correlated runs."""
    delta = 1e4 * (ev["coupon"] - base["coupon"])
    same = base.get("paths_id") is not None and base.get("paths_id") == ev.get("paths_id")
    if same and ev.get("influence") is not None and base.get("influence") is not None and ev["influence"].shape == base["influence"].shape:
        return delta, 1e4 * mc_estimate(ev["influence"] - base["influence"], True)[1], PAIRED
    return delta, 1e4 * math.hypot(ev["coupon_se"], base["coupon_se"]), INDEPENDENT


def price_at(ev: dict, coupon: float) -> tuple[float, float]:
    """Price (per unit of notional) and standard error at `coupon`; the legs are affine in the coupon."""
    return mc_estimate(ev["red_path"] + coupon * ev["ann_path"], antithetic=True)


@st.cache_data(show_spinner="Pricing", max_entries=16)
def evaluate(
    underlying: str, terms: dict, target: float, funding: float, n_paths: int, seed: int, basket_key: tuple | None, market_key: tuple | None = None
) -> dict:
    """`evaluate_paths` on the cached paths of the inputs, plus `paths_id` (equal ids mean the same random numbers).
    16 entries: the Compare tab prices up to four pins and the live terms on every rerun."""
    spec = AutocallSpec(**terms)
    perf = simulate_paths(underlying, spec.maturity_years, spec.obs_per_year, n_paths, seed, basket_key, market_key)
    if underlying == INDEX:
        market = snapshot_of(market_key)
        df = discount_factors(market, spec, funding)
        low = lowest_quoted_perf(market, spec.maturity_years)
    else:
        df, low = basket_discount(spec, basket_key[2], funding), None
    ev = evaluate_paths(perf, spec, df, target, low)
    ev["paths_id"] = (underlying, spec.maturity_years, spec.obs_per_year, int(n_paths), int(seed), market_key if underlying == INDEX else basket_key)
    return ev


def evaluate_inputs(inputs: Inputs) -> dict:
    market_key = inputs.market_key if inputs.underlying == INDEX else None
    return evaluate(
        inputs.underlying, inputs.terms, inputs.target_price, inputs.funding_spread, inputs.n_paths, inputs.seed, inputs.basket_key, market_key
    )


# Variants (Compare tab)
FREQUENCY_WORDS = {1: "annual", 2: "semi-annual", 4: "quarterly"}


def noncall_months(spec: AutocallSpec) -> int:
    """Months before the first callable observation (observation k falls 12 k / obs_per_year months after issue)."""
    return spec.first_call_obs * 12 // spec.obs_per_year


def noncall_options(maturity: int, obs_per_year: int) -> list[int]:
    """Non-call periods (months) a note of this maturity and frequency can have; the last observation is the maturity, not a call."""
    unit = 12 // obs_per_year
    return [unit * k for k in range(1, max(1, maturity * obs_per_year - 1) + 1)]


def snap_months(months: int, options: list[int]) -> int:
    """The option nearest to `months` (the shorter one on a tie)."""
    return min(options, key=lambda m: (abs(m - months), m))


def with_noncall(spec: AutocallSpec, months: int) -> AutocallSpec:
    """`spec` with the non-call period `months` snapped to a valid value of its maturity and frequency."""
    snapped = snap_months(months, noncall_options(spec.maturity_years, spec.obs_per_year))
    return spec.with_(first_call_obs=snapped * spec.obs_per_year // 12)


def _pts(x: float) -> float:
    return round(x, 4)


# name -> (button label, spec -> modified spec, or None when the preset does not apply); bounds are those of the sidebar
PRESETS: dict[str, tuple[str, object]] = {
    "memory_off": ("Memory off", lambda s: s.with_(memory=False) if s.memory else None),
    "protection_down": ("Protection -10 pts", lambda s: s.with_(protection_barrier=_pts(s.protection_barrier - 0.10)) if s.protection_barrier - 0.10 >= 0.30 - 1e-9 else None),
    "protection_up": ("Protection +10 pts", lambda s: s.with_(protection_barrier=_pts(s.protection_barrier + 0.10)) if s.protection_barrier + 0.10 <= 1.0 + 1e-9 else None),
    "coupon_barrier_down": ("Coupon barrier -10 pts", lambda s: s.with_(coupon_barrier=_pts(s.coupon_barrier - 0.10)) if s.coupon_barrier - 0.10 >= 0.30 - 1e-9 else None),
    "coupon_barrier_up": ("Coupon barrier +10 pts", lambda s: s.with_(coupon_barrier=_pts(s.coupon_barrier + 0.10)) if s.coupon_barrier + 0.10 <= 1.0 + 1e-9 else None),
    "step_down_5": ("Step-down 5 pts", lambda s: s.with_(trigger_step_down=0.05) if abs(s.trigger_step_down - 0.05) > 1e-12 else None),
    "semi_annual": ("Semi-annual", lambda s: with_noncall(s.with_(obs_per_year=2), noncall_months(s)) if s.obs_per_year != 2 else None),
    "maturity_down": ("Maturity -1 year", lambda s: with_noncall(s.with_(maturity_years=s.maturity_years - 1), noncall_months(s)) if s.maturity_years - 1 >= 2 else None),
    "maturity_up": ("Maturity +1 year", lambda s: with_noncall(s.with_(maturity_years=s.maturity_years + 1), noncall_months(s)) if s.maturity_years + 1 <= 9 else None),
}


def preset_spec(spec: AutocallSpec, name: str) -> AutocallSpec | None:
    """The note of preset `name` derived from `spec`, or None when it does not apply (already memory-less, at a bound).
    The non-call period in months is kept across a change of frequency or maturity, snapped to a valid value."""
    return PRESETS[name][1](spec)


def describe_difference(inputs: Inputs, base: Inputs) -> str:
    """The terms and settings in which `inputs` differs from `base`, in words ('memory off, protection 70%'), else 'same as A'."""
    a, b, out = inputs.spec, base.spec, []
    pct = lambda x: f"{100 * x:g}%"  # noqa: E731
    if inputs.underlying != base.underlying:
        out.append("worst-of basket" if inputs.underlying == WORSTOF else "Euro Stoxx 50")
    if a.maturity_years != b.maturity_years:
        out.append(f"maturity {a.maturity_years}y")
    if a.obs_per_year != b.obs_per_year:
        out.append(f"{FREQUENCY_WORDS.get(a.obs_per_year, str(a.obs_per_year))} observation")
    if noncall_months(a) != noncall_months(b):
        out.append(f"non-call {noncall_months(a)} months")
    if a.autocall_trigger != b.autocall_trigger:
        out.append(f"trigger {pct(a.autocall_trigger)}")
    if a.trigger_step_down != b.trigger_step_down:
        out.append(f"step-down {100 * a.trigger_step_down:g} pts")
    if a.coupon_barrier != b.coupon_barrier:
        out.append(f"coupon barrier {pct(a.coupon_barrier)}")
    if a.memory != b.memory:
        out.append("memory on" if a.memory else "memory off")
    if a.protection_barrier != b.protection_barrier:
        out.append(f"protection {pct(a.protection_barrier)}")
    if inputs.target_price != base.target_price:
        out.append(f"target value {pct(inputs.target_price)}")
    if inputs.funding_spread != base.funding_spread:
        out.append(f"funding {1e4 * inputs.funding_spread:g} bp")
    if inputs.basket_key != base.basket_key and inputs.underlying == base.underlying == WORSTOF:
        out.append("basket inputs")
    if inputs.market_key != base.market_key and inputs.underlying == base.underlying == INDEX:
        out.append("another snapshot")
    if inputs.n_paths != base.n_paths:
        out.append(f"{inputs.n_paths // 1000}k paths")
    if inputs.seed != base.seed:
        out.append(f"seed {inputs.seed}")
    return ", ".join(out) if out else "same as A"


@st.cache_data(show_spinner="Simulating flat Black-Scholes paths", max_entries=2)
def simulate_flat_paths(maturity: int, obs_per_year: int, n_paths: int, seed: int, market_key: tuple | None = None) -> tuple[np.ndarray, float]:
    """Paths under flat Black-Scholes at the ATM-forward vol for the note's maturity, and that vol."""
    market, grid = snapshot_of(market_key), AutocallSpec(maturity_years=maturity, obs_per_year=obs_per_year)
    sigma = atm_forward_vol(market, float(grid.obs_times()[-1]))
    return simulate_perf(market, grid, "flat_bs", sigma, mc=mc_settings(n_paths, seed)), sigma


def flat_bs_coupon(terms: dict, target: float, funding: float, n_paths: int, seed: int, market_key: tuple | None = None) -> dict:
    """Coupon of the index note under flat Black-Scholes (same forward curve, discounting and seed as the local-vol run)."""
    spec = AutocallSpec(**terms)
    perf, sigma = simulate_flat_paths(spec.maturity_years, spec.obs_per_year, n_paths, seed, market_key)
    note = price_note(perf, spec, discount_factors(snapshot_of(market_key), spec, funding), True, target)
    return {"coupon": note["coupon"], "coupon_se": note["coupon_stderr"], "sigma": sigma, "maturity": float(spec.obs_times()[-1])}


# Outcomes for the client and fit of the surface (Pricing and Market tabs)
BEFORE_MATURITY = -1.0  # performance of the earlier observations: below every trigger and coupon barrier


def maturity_cash(final, spec: AutocallSpec) -> tuple[np.ndarray, np.ndarray]:
    """(redemption, coupon periods paid) at the last observation of a note still alive there, for the performances `final`.

    Uses `cashflow_components` on synthetic paths whose earlier observations sit at `BEFORE_MATURITY` (not called, no
    coupon earned; with memory every missed coupon is paid with the last one)."""
    final = np.atleast_1d(np.asarray(final, dtype=float))
    perf = np.full((final.size, spec.n_obs), BEFORE_MATURITY)
    perf[:, -1] = final
    cf = cashflow_components(perf, spec)
    return cf.redemption[:, -1], cf.coupon_units[:, -1]


def client_outcomes(ev: dict, spec: AutocallSpec, history: dict | None = None) -> list[dict]:
    """Rows of the 'Outcomes for the client' table, one per way the note can end. q and q_se: risk-neutral probability
    and its standard error (they add up to 1); p: share of the historical launches of `history` that ended this way;
    mean_redemption on the loss row: 1 - loss given loss."""
    obs, n = spec.obs_times(), spec.n_obs
    summary = history["summary"] if history else None
    p_end = summary["coupon_independent"]["end_probability"] if summary else None
    p_par_coupon = p_par_no_coupon = p_loss = None
    if history:
        table = history["table"]
        matured = table[~table["called"].to_numpy()]
        loss = matured["capital_loss"].to_numpy()
        redemption, units = maturity_cash(matured["final_perf"].to_numpy(), spec)
        par = ~loss
        p_par_coupon = float((par & (units > 0.0)).sum()) / len(table)
        p_par_no_coupon = float((par & (units <= 0.0)).sum()) / len(table)
        p_loss = float(loss.sum()) / len(table)
    rows = []
    for i in range(spec.first_call_obs - 1, n - 1):
        rows.append(
            {"key": f"called_{i + 1}", "label": f"Called at observation {i + 1}", "month": int(round(12 * obs[i])), "q": float(ev["end_probability"][i]),
             "q_se": float(ev["end_probability_se"][i]), "p": None if p_end is None else float(p_end[i])}
        )
    rows += [
        {"key": "par_coupon", "label": "Matured, capital repaid, last coupon paid", "month": None, "q": ev["p_matured_par_coupon"], "q_se": ev["p_matured_par_coupon_se"], "p": p_par_coupon},
        {"key": "par_no_coupon", "label": "Matured, capital repaid, last coupon not paid", "month": None, "q": ev["p_matured_par_no_coupon"], "q_se": ev["p_matured_par_no_coupon_se"], "p": p_par_no_coupon},
        {"key": "loss", "label": "Matured below the protection barrier", "month": None, "q": ev["p_loss"], "q_se": ev["p_loss_se"], "p": p_loss,
         "mean_redemption": None if ev["loss_given_loss"] is None else 1.0 - ev["loss_given_loss"], "mean_redemption_se": ev["loss_given_loss_se"]},
    ]
    return rows


FIT_BUCKETS = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 100.0))  # maturity buckets (years)


def fit_residuals(market: MarketSnapshot) -> dict:
    """Market minus fitted implied vol (vol points) at every quote kept by the calibration filter, against k = ln(K / F(T)).
    `bucket` indexes FIT_BUCKETS for each quote. ValueError on a compact record, which has no quotes."""
    q = market.quotes
    if q is None:
        raise ValueError("a compact record has no quotes: its calibration block carries the RMSE")
    resid = 100.0 * (q.iv - market.surface.implied_vol(q.k, q.T))
    edges = np.array([hi for _lo, hi in FIT_BUCKETS[:-1]])
    return {
        "k": q.k, "T": q.T, "resid": resid, "n": int(q.n), "rmse": float(np.sqrt(np.mean(resid**2))),
        "max_abs": float(np.abs(resid).max()), "bucket": np.searchsorted(edges, q.T, side="right"),
    }


# Backtest
def backtest(underlying: str, terms: dict, coupon: float, launch_start: str = LAUNCH_START, asof: str | None = None) -> dict:
    """Backtest on every trading date from `launch_start`, cached on the window, `asof` and the history file's mtime.

    `asof` (ISO date, normally the snapshot's valuation date): later history rows are ignored; None keeps every row.
    The index can start on `index_launch_starts()[1]`; the worst-of basket starts where its closes do."""
    return _backtest(underlying, terms, coupon, history_key(underlying), str(launch_start), asof)


@st.cache_data(show_spinner="Replaying the note on every launch date", max_entries=8)
def _backtest(underlying: str, terms: dict, coupon: float, file_key: tuple, launch_start: str, asof: str | None) -> dict:
    prices = sx5e_history() if underlying == INDEX else basket_history()
    if asof is not None:
        prices = prices.loc[: pd.Timestamp(asof)]
    spec = AutocallSpec(**terms, coupon_rate=coupon)
    t0 = time.perf_counter()
    table = run_backtest(prices, spec, coupon, launch_start)
    summary = summarize(table, spec)
    return {"table": table, "summary": summary, "seconds": time.perf_counter() - t0, "launch_start": str(launch_start)}


def index_launch_starts() -> tuple[str, str]:
    """(LAUNCH_START, first date of the SX5E history): the two launch windows of the History tab for the index."""
    return LAUNCH_START, sx5e_history().index[0].date().isoformat()


# Risk
RISK_CACHE_LIMIT_BYTES = 300 * 1024**2  # largest set of nine runs `bumped_runs` keeps (400k paths, 5y annual: 144 MB)
RISK_RUNS_ENTRIES = 2  # grids kept at once


def bump_key(kwargs: dict) -> tuple:
    """Hashable form of the keyword arguments of `MarketSnapshot.bumped`."""
    return tuple(sorted(kwargs.items()))


def risk_runs_bytes(n_paths: int, n_obs: int) -> int:
    """Memory of the nine simulated performance arrays of one risk run (float64)."""
    return len(GREEKS_RUNS) * int(n_paths) * int(n_obs) * 8


def risk_runs_cacheable(n_paths: int, n_obs: int) -> bool:
    """True when the nine runs fit RISK_CACHE_LIMIT_BYTES; a larger grid is recomputed each time, one run at a time."""
    return risk_runs_bytes(n_paths, n_obs) <= RISK_CACHE_LIMIT_BYTES


@st.cache_resource(show_spinner="Refitting the surface on bumped quotes", max_entries=8)
def bumped_snapshot(market_key: tuple, bump: tuple) -> MarketSnapshot:
    """`snapshot_of(market_key).bumped(**dict(bump))` with its local vol tabulated; shared by every session, never mutated.
    A +1 vol point bump refits the surface (about 7 s), the others take well under a second."""
    market = snapshot_of(market_key).bumped(**dict(bump))
    market.local_vol_model  # noqa: B018  tabulate the Dupire local vol once, before sessions share it
    return market


def _run_markets(market_key: tuple, plan: dict) -> dict[str, MarketSnapshot]:
    return {name: (bumped_snapshot(market_key, bump_key(kw)) if kw else snapshot_of(market_key)) for name, (kw, _y0) in plan.items()}


def _simulate_runs(maturity: int, obs_per_year: int, n_paths: int, seed: int, market_key: tuple, bumps: tuple, sticky: str) -> dict[str, np.ndarray]:
    grid, mc = AutocallSpec(maturity_years=maturity, obs_per_year=obs_per_year), mc_settings(n_paths, seed)
    plan = bump_plan(dict(bumps), sticky)
    out = {}
    for name, market in _run_markets(market_key, plan).items():
        perf = simulate_perf(market, grid, "local_vol", y0=plan[name][1], mc=mc)
        perf.flags.writeable = False  # shared by every session
        out[name] = perf
    return out


@st.cache_resource(show_spinner="Re-simulating the nine bumped runs", max_entries=RISK_RUNS_ENTRIES)
def _cached_runs(maturity: int, obs_per_year: int, n_paths: int, seed: int, market_key: tuple, bumps: tuple, sticky: str) -> dict[str, np.ndarray]:
    return _simulate_runs(maturity, obs_per_year, n_paths, seed, market_key, bumps, sticky)


def bumped_runs(
    maturity: int, obs_per_year: int, n_paths: int, seed: int, market_key: tuple, bumps: tuple = bump_key(DEFAULT_BUMPS), sticky: str = "moneyness"
) -> dict[str, np.ndarray]:
    """The nine local-vol runs of the finite differences (`GREEKS_RUNS`), keyed on the grid, path count, seed, snapshot,
    bumps and stickiness. Barriers, coupon and memory never enter, so they reprice the same paths. Read-only arrays;
    callers check `risk_runs_cacheable` first."""
    return _cached_runs(maturity, obs_per_year, n_paths, seed, market_key, bumps, sticky)


def compute_risk(terms: dict, coupon: float, target: float, funding: float, n_paths: int, seed: int, market_key: tuple | None = None) -> dict:
    """Bumped Greeks of the index note at `coupon` (the keys of `greeks`, plus `cached_runs`). Within
    RISK_CACHE_LIMIT_BYTES the nine runs are cached: about 15 s at 100k paths the first time, then a repricing.
    """
    spec = AutocallSpec(**terms, coupon_rate=coupon)
    key = market_key if market_key is not None else market_source()
    if not risk_runs_cacheable(n_paths, spec.n_obs):
        settings = PricingSettings(model="local_vol", funding_spread=funding, target_price=target)
        return {**greeks(snapshot_of(key), spec, settings, mc_settings(n_paths, seed)), "cached_runs": False}
    runs = bumped_runs(spec.maturity_years, spec.obs_per_year, n_paths, seed, key)
    dfs = {name: discount_factors(market, spec, funding) for name, market in _run_markets(key, bump_plan(DEFAULT_BUMPS)).items()}
    out = greeks_on_paths(runs, dfs, spec, True, DEFAULT_BUMPS, "moneyness", "local_vol")
    return {**out, "cached_runs": True}


@st.cache_data(show_spinner="Computing the sensitivities", max_entries=4)
def risk(terms: dict, coupon: float, target: float, funding: float, n_paths: int, seed: int, market_key: tuple | None = None) -> dict:
    return compute_risk(terms, coupon, target, funding, n_paths, seed, market_key)


# Surrogate
SURROGATE_FEATURES = ("sigma", "rho", "rate", "div", "barrier", "maturity")  # network input order
SURROGATE_PRODUCT_KEYS = ("autocall_trigger", "first_call_year", "coupon_barrier", "memory")


def read_surrogate_info() -> tuple[dict | None, str | None]:
    """(metadata of results/surrogate/model.json, None), or (None, why) when the file is missing, unreadable or lacks
    the features (in SURROGATE_FEATURES order), a numeric domain for each, or the product block. Does not import torch."""
    path = SURROGATE_DIR / "model.json"
    try:
        info = json.loads(path.read_text())
    except FileNotFoundError:
        return None, "results/surrogate/model.json not found (written by scripts/train_surrogate.py)"
    except (OSError, ValueError) as err:
        return None, f"results/surrogate/model.json cannot be read ({type(err).__name__}: {err})"[:300]
    try:
        features = tuple(info["features"])
        if features != SURROGATE_FEATURES:
            raise ValueError(f"features {list(features)}, expected {list(SURROGATE_FEATURES)}")
        for name in features:
            lo, hi = info["domain"][name]
            if finite_number(lo) is None or finite_number(hi) is None:
                raise TypeError(f"domain of {name} is not numeric")
        for key in SURROGATE_PRODUCT_KEYS:
            info["product"][key]  # noqa: B018  presence check
    except (KeyError, TypeError, ValueError) as err:
        return None, f"results/surrogate/model.json has an unexpected layout ({type(err).__name__}: {err})"[:300]
    return info, None


def surrogate_info() -> dict | None:
    """Surrogate metadata from model.json, or None when it is not usable."""
    return read_surrogate_info()[0]


def surrogate_family() -> dict:
    """Terms of the worst-of family the network was trained on: the product block of model.json, annual observations, no step-down."""
    product = surrogate_info()["product"]
    return {
        "obs_per_year": 1,
        "autocall_trigger": product["autocall_trigger"],
        "trigger_step_down": 0.0,
        "first_call_obs": product["first_call_year"],
        "coupon_barrier": product["coupon_barrier"],
        "memory": product["memory"],
    }


def family_spec(maturity: int, barrier: float, coupon: float = 0.0) -> AutocallSpec:
    """The surrogate-family note with this maturity, protection barrier and coupon."""
    return AutocallSpec(maturity_years=int(round(maturity)), protection_barrier=barrier, coupon_rate=coupon, **surrogate_family())


def surrogate_member(inputs: Inputs) -> tuple[AutocallSpec, tuple]:
    """Nearest member of the surrogate family to the app terms, and its network inputs (sigma is the mean of the three vols)."""
    b = inputs.basket
    spec = family_spec(inputs.spec.maturity_years, inputs.spec.protection_barrier)
    x = (float(np.mean(b.vols)), b.corr, b.rate, b.div, inputs.spec.protection_barrier, float(inputs.spec.maturity_years))
    return spec, x


def surrogate_mismatches(inputs: Inputs) -> list[tuple[str, str, str]]:
    """(term, app value, surrogate value) for every app term outside the surrogate family."""
    s, fam, rows = inputs.spec, surrogate_family(), []
    pct = lambda v, d=None: f"{100 * v:g}%" if d is None else f"{100 * v:.{d}f}%"  # noqa: E731
    freq = {1: "annual", 2: "semi-annual", 4: "quarterly"}
    if s.obs_per_year != fam["obs_per_year"]:
        rows.append(("Observation frequency", freq.get(s.obs_per_year, str(s.obs_per_year)), "annual"))
    if s.autocall_trigger != fam["autocall_trigger"]:
        rows.append(("Autocall trigger", pct(s.autocall_trigger), pct(fam["autocall_trigger"])))
    if s.trigger_step_down != fam["trigger_step_down"]:
        rows.append(("Trigger step-down", f"{100 * s.trigger_step_down:g} points", "none"))
    if s.first_call_obs != fam["first_call_obs"]:
        rows.append(("First callable observation", str(s.first_call_obs), "1"))
    if s.coupon_barrier != fam["coupon_barrier"]:
        rows.append(("Coupon barrier", pct(s.coupon_barrier), pct(fam["coupon_barrier"])))
    if s.memory != fam["memory"]:
        rows.append(("Memory", "off", "on"))
    vols = inputs.basket.vols
    if max(vols) - min(vols) > 1e-9:
        rows.append(("Volatilities", " / ".join(pct(v) for v in vols), f"identical, mean {pct(float(np.mean(vols)), 1)}"))
    if inputs.basket.corr_matrix is not None:
        matrix = np.asarray(inputs.basket.corr_matrix)
        pairs = "/".join(f"{c:.2f}" for c in matrix[np.triu_indices_from(matrix, k=1)])
        rows.append(("Correlation", f"pairwise matrix ({pairs})", f"one correlation for every pair, {inputs.basket.corr:.2f} (the mean)"))
    if inputs.funding_spread != 0.0:
        rows.append(("Issuer funding spread", f"{1e4 * inputs.funding_spread:g} bp", "none (discounting at the rate)"))
    return rows


def outside_domain(x: tuple, info: dict) -> list[tuple[str, float, float, float]]:
    """(feature, value, low, high) for every network input outside the training domain."""
    out = []
    for name, value in zip(info["features"], x):
        lo, hi = info["domain"][name]
        if value < lo - 1e-12 or value > hi + 1e-12:
            out.append((name, float(value), float(lo), float(hi)))
    return out


def surrogate_key() -> tuple[int | None, int | None]:
    """Cache key of the trained network: modification times (ns) of model.pt and model.json (None for a missing file)."""
    return _mtime_ns(SURROGATE_DIR / "model.pt"), _mtime_ns(SURROGATE_DIR / "model.json")


@st.cache_resource(show_spinner="Loading the surrogate network", max_entries=2)
def _load_network(key: tuple):
    from autocall.surrogate import load_surrogate  # torch is imported only when the worst-of tab needs it

    return load_surrogate(SURROGATE_DIR)[0]


def get_surrogate():
    """The trained network, reloaded when model.pt or model.json changes."""
    return _load_network(surrogate_key())


@st.cache_data(show_spinner=False, max_entries=16)
def _network_legs(x: tuple, key: tuple) -> dict:
    import torch

    model = _load_network(key)
    xt = torch.tensor([x], dtype=torch.float32)
    with torch.no_grad():
        model(xt)
        t0 = time.perf_counter()
        ak = model(xt)
        seconds = time.perf_counter() - t0
    return {"A": float(ak[0, 0]), "K": float(ak[0, 1]), "seconds": seconds}


def network_legs(x: tuple) -> dict:
    """A, K from the network at x, and the wall time of one call after a warm-up call."""
    return _network_legs(x, surrogate_key())


@st.cache_data(show_spinner=False, max_entries=16)
def _network_coupon_curve(x: tuple, rhos: tuple, target: float, key: tuple) -> np.ndarray:
    import torch

    model = _load_network(key)
    grid = np.tile(np.asarray(x, dtype=float), (len(rhos), 1))
    grid[:, 1] = rhos
    with torch.no_grad():
        ak = model(torch.tensor(grid, dtype=torch.float32)).numpy().astype(float)
    return (target - ak[:, 0]) / ak[:, 1]


def network_coupon_curve(x: tuple, rhos: tuple, target: float) -> np.ndarray:
    """Network coupon for the target model value at each correlation of `rhos` (one batched call)."""
    return _network_coupon_curve(x, rhos, target, surrogate_key())


@st.cache_data(show_spinner="Monte Carlo at the surrogate inputs", max_entries=16)
def member_monte_carlo(x: tuple, coupon: float, target: float, n_paths: int, seed: int) -> dict:
    """Monte Carlo (numpy reference pricer) of the surrogate-family member at network inputs x, with wall time."""
    sigma, rho, rate, div, barrier, maturity = x
    spec = family_spec(maturity, barrier, coupon)
    t0 = time.perf_counter()
    perf = simulate_bs_basket([sigma] * 3, equicorrelation(rho), rate, div, spec.obs_times(), n_paths, seed, True)
    note = price_note(worst_of(perf), spec, np.exp(-rate * spec.obs_times()), True, target)
    seconds = time.perf_counter() - t0
    keys = ("price", "stderr", "redemption_leg", "redemption_leg_stderr", "coupon_annuity", "coupon_annuity_stderr", "coupon", "coupon_stderr")
    return {**{k: note[k] for k in keys}, "seconds": seconds}
