"""In-life view of a note already sold: seasoned-note value, Greeks, daily P&L explain, live tracking.

Two notes: the retro note (`config.BASE_SPEC` struck at the SX5E close of `RETRO_STRIKE_DATE`, coupon solved by
the PDE) and the live note (the reference note struck at `LIVE_STRIKE_DATE` at its published spot and quoted coupon).

- Clock ACT/365: t = (d - strike date) / 365; observation i falls on strike date + round(365 t_i) days.
- Before the first observation the note is a new note shifted in time and scaled in spot; after it, no value.
- Values per unit of notional, present values at the valuation date; bank = -`NOTIONAL` x note, short and unhedged.
- Greeks: delta and gamma per 1% of spot (sticky strike), vega per vol point (no refit), theta per calendar day.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

from autocall.analysis.config import BASE_SPEC, REFERENCE_MC, TARGET_PRICE
from autocall.analysis.market_history import Record, code_fingerprint, collect_records
from autocall.analysis.pricer import mc_batch_kwargs, mc_steps_per_year
from autocall.market.eurex import EUREX_ARCHIVE, SX5E_HISTORY_FILE, as_date
from autocall.market.localvol import LocalVol
from autocall.mc import simulate_local_vol
from autocall.pde import PDE_BUMPS, REFERENCE_PDE, PDEGrid, PDEResult, price_european, price_pde
from autocall.product import AutocallSpec, cashflow_components, mc_estimate, path_values
from autocall.results import DATA_PROCESSED, RESULTS, ROOT

SCHEMA_VERSION = 1
NOTIONAL = 10_000_000.0  # EUR of notes sold, the unit of every bank number (same as autocall.analysis.risk.NOTIONAL)
DAYS_PER_YEAR = 365.0  # ACT/365
RETRO_STRIKE_DATE = date(2026, 9, 28)  # first archived Eurex date
RETRO_LAST_DATE = date(2026, 10, 23)
LIVE_STRIKE_DATE = date(2026, 10, 23)  # first published quote of the reference note
VEGA_CHECK_DATE = date(2026, 10, 23)  # full record on which the two vega definitions are compared
SPOT_BUMP = PDE_BUMPS["spot"]  # relative, sticky strike
VOL_SHIFT = PDE_BUMPS["vol"]  # one vol point
THETA_DAYS = 1
VEGA_AGREEMENT_TOLERANCE = 0.05  # relative gap allowed between the parallel-surface and the refit vega
MC_Z_LIMIT = 2.0  # the PDE and Monte Carlo agree when |z| <= 2
STATUS_OK = "ok"
STATUS_AFTER_FIRST_OBSERVATION = "not_supported_after_first_observation"
STATUS_UNAVAILABLE = "unavailable"
STATUS_NOT_STARTED = "not_started"
SUBSTITUTION_ORDER = ("spot", "surface", "discount", "forward", "time")
STAGES = ("start", "after_spot", "after_surface", "after_discount", "after_forward", "end")
GREEK_TERMS = ("delta", "gamma", "vega", "theta")
VEGA_DEFINITION = (
    "per vol point: parallel shift of the fitted implied surface, sigma(k, T) +/- 1 vol point at every (k, T), no refit, "
    "local vol rebuilt by Dupire from the shifted surface (central difference)"
)
THETA_DEFINITION = "per calendar day: the note revalued one day later on the same market, curves, surface and local vol read in time to maturity (forward difference)"
# Source files whose bytes decide the numbers (fingerprinted for the incremental rule).
INLIFE_CODE = (
    "analysis/inlife.py",
    "analysis/config.py",
    "analysis/pricer.py",
    "pde/solver.py",
    "product.py",
    "mc/engine.py",
    "market/curves.py",
    "market/localvol.py",
    "market/ssvi.py",
    "market/implied.py",  # VolQuotes, shifted and refitted by `vega_definitions`
    "market/snapshot.py",
)
SRC_ROOT = Path(__file__).resolve().parents[1]

ROW_KEYS = (
    "valuation_date",
    "status",
    "reason",
    "record_kind",
    "record_fingerprint",
    "days_since_strike",
    "t_start_years",
    "spot",
    "spot_over_strike",
    "price",
    "redemption_leg",
    "coupon_annuity",
    "next_observation_date",
    "years_to_next_observation",
    "p_call_next",
    "remaining_maturity_years",
    "atm_fwd_vol_remaining_maturity",
    "delta_per_1pct_spot",
    "gamma_per_1pct_spot_squared",
    "vega_per_vol_point",
    "theta_per_day",
    "theta_reason",
    "bank_value_eur_per_10m",
    "bank_delta_eur_per_10m",
    "bank_gamma_eur_per_10m",
    "bank_vega_eur_per_10m",
    "bank_theta_eur_per_day_per_10m",
)
NUMERIC_ROW_KEYS = (
    "price",
    "redemption_leg",
    "coupon_annuity",
    "p_call_next",
    "atm_fwd_vol_remaining_maturity",
    "delta_per_1pct_spot",
    "gamma_per_1pct_spot_squared",
    "vega_per_vol_point",
    "theta_per_day",
    "bank_value_eur_per_10m",
    "bank_delta_eur_per_10m",
    "bank_gamma_eur_per_10m",
    "bank_vega_eur_per_10m",
    "bank_theta_eur_per_day_per_10m",
)

UNITS = {
    "price, redemption_leg, coupon_annuity": "per unit of notional (0.98 = 98%), present value at the row's date; coupon_annuity per unit of annual coupon rate",
    "spot": "index points (SX5E)",
    "spot_over_strike": "S / K, K the strike fixing",
    "p_call_next": "risk-neutral probability (local-vol model), 0..1",
    "atm_fwd_vol_remaining_maturity": "decimal implied vol at K = F(T), T the note's remaining maturity",
    "delta_per_1pct_spot, gamma_per_1pct_spot_squared": "note per unit of notional per 1% of spot (gamma: per (1% of spot)^2), sticky strike",
    "vega_per_vol_point": "note per unit of notional per vol point, parallel shift of the fitted surface",
    "theta_per_day": "note per unit of notional per calendar day",
    "bank_*_eur_per_10m": "EUR per EUR 10m of notes sold, bank = -notional x note (the bank is short the note)",
    "*_bank_eur_per_10m (explain)": "EUR per EUR 10m of notes sold, bank P&L (> 0: the bank gains)",
    "d_atm_fwd_vol_vol_points": "vol points (0.01 decimal = 1 point)",
    "t_start_years, *_years": "years, ACT/365",
}

Progress = Callable[[str], None]


def _quiet(_message: str) -> None:
    return None


def load_now() -> list[float]:
    """1, 5 and 15 minute load averages."""
    return [round(float(x), 2) for x in os.getloadavg()]


def jsonable(obj):
    """Plain JSON types (numpy converted), so a row compares equal to its stored copy."""
    return json.loads(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))


# The note
def year_fraction(start: date, end: date) -> float:
    """ACT/365 years from `start` to `end`."""
    return (end - start).days / DAYS_PER_YEAR


@dataclass(frozen=True)
class SeasonedNote:
    """A note already struck: strike date, strike fixing (index points), annual coupon rate, terms."""

    strike_date: date
    strike_spot: float
    coupon_rate: float
    spec: AutocallSpec = BASE_SPEC

    def __post_init__(self) -> None:
        if not self.strike_spot > 0.0:
            raise ValueError("strike_spot must be positive")

    def elapsed(self, valuation_date: date | str) -> float:
        return year_fraction(self.strike_date, as_date(valuation_date))

    def observation_dates(self) -> list[date]:
        return [self.strike_date + timedelta(days=int(round(DAYS_PER_YEAR * float(t)))) for t in self.spec.obs_times()]

    @property
    def first_observation_date(self) -> date:
        return self.observation_dates()[0]

    def status_on(self, valuation_date: date | str) -> tuple[str, str | None]:
        """(status, reason): `STATUS_OK` strictly before the first observation date, else `STATUS_AFTER_FIRST_OBSERVATION`."""
        d = as_date(valuation_date)
        if d < self.strike_date:
            raise ValueError(f"{d.isoformat()} is before the strike date {self.strike_date.isoformat()}")
        if d >= self.first_observation_date:
            return STATUS_AFTER_FIRST_OBSERVATION, (
                f"on or after the first observation date {self.first_observation_date.isoformat()}: the value needs the realised fixing "
                "and the memory state (not implemented); no number is given"
            )
        return STATUS_OK, None

    def to_dict(self) -> dict:
        return {
            "strike_date": self.strike_date.isoformat(),
            "strike_spot": float(self.strike_spot),
            "coupon_rate": float(self.coupon_rate),
            "first_observation_date": self.first_observation_date.isoformat(),
            "observation_dates": [d.isoformat() for d in self.observation_dates()],
            "spec": asdict(self.spec) | {"coupon_rate": float(self.coupon_rate)},  # the note's coupon overrides the spec's default
        }


# Market views
class ParallelVolShift:
    """The implied surface `base` with every implied vol moved by `shift`: sigma'(k, T) = sigma(k, T) + shift, no refit.

    Total variance w' = (sqrt(w / T) + s)^2 T = w + 2 s sqrt(w T) + s^2 T, derivatives at fixed k:
    w'_k = w_k (1 + s sqrt(T / w)), w'_kk = w_kk (1 + s sqrt(T / w)) - s sqrt(T) w_k^2 / (2 w^(3/2)),
    w'_T = w_T + s (w + T w_T) / sqrt(w T) + s^2.
    """

    def __init__(self, base, shift: float):
        self.base, self.shift = base, float(shift)

    def derivatives(self, k, T) -> tuple[np.ndarray, ...]:
        w, w_k, w_kk, w_T = self.base.derivatives(k, T)
        T = np.asarray(T, dtype=float)
        s = self.shift
        sw, sT = np.sqrt(w), np.sqrt(T)
        f = 1.0 + s * sT / sw
        return (
            w + 2.0 * s * sw * sT + s * s * T,
            w_k * f,
            w_kk * f - 0.5 * s * sT * w_k**2 / (w * sw),
            w_T + s * (w_T * T + w) / (sw * sT) + s * s,
        )

    def total_variance(self, k, T) -> np.ndarray:
        return self.derivatives(k, T)[0]

    def implied_vol(self, k, T) -> np.ndarray:
        return np.asarray(self.base.implied_vol(k, T), dtype=float) + self.shift


@dataclass(frozen=True)
class MarketView:
    """What `price_pde` reads of a market: spot, discount factors, forwards, local vol in k = ln(S / F(t))."""

    spot: float
    df: Callable
    fwd: Callable
    local_vol: Callable

    @classmethod
    def of(cls, market) -> "MarketView":
        return cls(float(market.spot), market.df, market.fwd, market.local_vol)


def vol_shifted(market, shift: float) -> MarketView:
    """`market` with its surface shifted in parallel by `shift` (decimal), local vol rebuilt, curves kept."""
    lv = LocalVol(ParallelVolShift(market.surface, shift), market.lv_settings)
    lv.tabulate()
    return MarketView(float(market.spot), market.df, market.fwd, lv)


def scaled_forward(fwd: Callable, ratio: float) -> Callable:
    """F(T) x ratio: the forward of a spot moved by `ratio`, carry F / S kept."""

    def f(T):
        return np.asarray(fwd(T), dtype=float) * ratio

    return f


def atm_fwd_vol(market, T: float) -> float:
    return float(np.asarray(market.surface.implied_vol(np.array([0.0]), float(T)), dtype=float)[0])


def model_atm_vol(market, T: float, y: float = 1.0, grid: PDEGrid = REFERENCE_PDE) -> float:
    """ATM-forward Black implied vol of the local-vol model of `market` after a sticky-strike spot move to y x spot.

    The PDE prices a call struck at the moved forward F(T) y (the `y0` bump keeps the local vol in absolute strike) and
    the at-the-money Black formula is inverted in closed form: C / (DF F) = 2 N(sigma sqrt(T) / 2) - 1."""
    fp = float(np.asarray(market.fwd(T), dtype=float)) / float(market.spot) * y  # in units of today's spot
    c = float(np.asarray(price_european(market, T, [("call", fp)], grid=grid, y0=y), dtype=float).ravel()[0])
    undiscounted = c / float(np.asarray(market.df(T), dtype=float))
    return float(2.0 / np.sqrt(T) * ndtri(0.5 * (1.0 + undiscounted / fp)))


# Valuation of one date
def _empty_row(d: date) -> dict:
    return {k: None for k in ROW_KEYS} | {"valuation_date": d.isoformat()}


def _next_observation(note: SeasonedNote, t: float) -> int:
    future = np.flatnonzero(note.spec.obs_times() > t + 1e-10)
    return int(future[0])


def note_price(market, note: SeasonedNote, t_start: float, grid: PDEGrid = REFERENCE_PDE) -> PDEResult:
    """PDE value of `note` on `market`, `t_start` years after its strike."""
    return price_pde(market, note.spec, grid=grid, t_start=t_start, strike_spot=note.strike_spot, coupon_rate=note.coupon_rate)


def value_note(
    market,
    note: SeasonedNote,
    valuation_date: date | str,
    grid: PDEGrid = REFERENCE_PDE,
    record_kind: str | None = None,
    record_fingerprint: str | None = None,
) -> tuple[dict, PDEResult | None]:
    """(row, base solve) of `note` on `market` (a `MarketSnapshot` of `valuation_date`); keys `ROW_KEYS`.
    On or after the first observation date the row carries the status and reason, no number, and the base solve is None."""
    d = as_date(valuation_date)
    row = _empty_row(d)
    status, reason = note.status_on(d)
    t = note.elapsed(d)
    spot = float(market.spot)
    row.update(
        status=status,
        reason=reason,
        record_kind=record_kind,
        record_fingerprint=record_fingerprint,
        days_since_strike=(d - note.strike_date).days,
        t_start_years=t,
        spot=spot,
        spot_over_strike=spot / note.strike_spot,
    )
    if status != STATUS_OK:
        return row, None
    spec, K = note.spec, note.strike_spot
    base = note_price(market, note, t, grid)
    h = SPOT_BUMP
    up, mid, dn = (float(v) for v in base.price_at(np.array([1.0 + h, 1.0, 1.0 - h])))
    vega = 0.5 * (note_price(vol_shifted(market, VOL_SHIFT), note, t, grid).price - note_price(vol_shifted(market, -VOL_SHIFT), note, t, grid).price)
    t_obs = spec.obs_times()
    i_next = _next_observation(note, t)
    tau_next = float(t_obs[i_next] - t)
    theta, theta_reason = None, None
    dt = THETA_DAYS / DAYS_PER_YEAR
    if t + dt < float(t_obs[0]) - 1e-10:
        theta = float(note_price(market, note, t + dt, grid).price) - float(base.price)
    else:
        theta_reason = f"the first observation falls within {THETA_DAYS} day(s): the forward difference would cross it"
    trig = float(spec.triggers()[i_next])
    if np.isfinite(trig):
        digital = float(np.asarray(price_european(market, tau_next, [("digital_call", trig * K / spot)], grid=grid), dtype=float).ravel()[0])
        p_call = digital / float(np.asarray(market.df(tau_next), dtype=float))
    else:
        p_call = 0.0
    remaining = float(t_obs[-1] - t)
    gamma = up - 2.0 * mid + dn
    delta = (up - dn) / 2.0
    row.update(
        price=float(base.price),
        redemption_leg=float(base.A),
        coupon_annuity=float(base.K),
        next_observation_date=note.observation_dates()[i_next].isoformat(),
        years_to_next_observation=tau_next,
        p_call_next=float(p_call),
        remaining_maturity_years=remaining,
        atm_fwd_vol_remaining_maturity=atm_fwd_vol(market, remaining),
        delta_per_1pct_spot=delta,
        gamma_per_1pct_spot_squared=gamma,
        vega_per_vol_point=float(vega),
        theta_per_day=theta,
        theta_reason=theta_reason,
        bank_value_eur_per_10m=-NOTIONAL * float(base.price),
        bank_delta_eur_per_10m=-NOTIONAL * delta,
        bank_gamma_eur_per_10m=-NOTIONAL * gamma,
        bank_vega_eur_per_10m=-NOTIONAL * float(vega),
        bank_theta_eur_per_day_per_10m=None if theta is None else -NOTIONAL * theta,
    )
    return row, base


# P&L explain between two dates
def explain_pair(
    m0,
    m1,
    note: SeasonedNote,
    row0: dict,
    row1: dict,
    grid: PDEGrid = REFERENCE_PDE,
    base0: PDEResult | None = None,
) -> dict:
    """Bank P&L of `note` from the date of `row0` (market `m0`) to that of `row1` (market `m1`), explained by sequential
    substitution in `SUBSTITUTION_ORDER` (the split depends on the order, the total does not) and by the Greeks of `row0`.
    The local-vol delta already moves the model's ATM vol, so `vega_net_of_model_dynamics` applies the vega to the
    market ATM change minus the model's. `base0`: the base solve of `row0` if at hand (else solved again)."""
    if row0["status"] != STATUS_OK or row1["status"] != STATUS_OK:
        raise ValueError("an explain needs two valued rows")
    d0, d1 = as_date(row0["valuation_date"]), as_date(row1["valuation_date"])
    t0 = float(row0["t_start_years"])
    S0, S1 = float(m0.spot), float(m1.spot)
    ratio = S1 / S0
    base0 = base0 if base0 is not None else note_price(m0, note, t0, grid)
    fwd_mid = scaled_forward(m0.fwd, ratio)
    stages = [
        float(base0.price),
        float(base0.price_at(ratio)),
        float(note_price(MarketView(S1, m0.df, fwd_mid, m1.local_vol), note, t0, grid).price),
        float(note_price(MarketView(S1, m1.df, fwd_mid, m1.local_vol), note, t0, grid).price),
        float(note_price(m1, note, t0, grid).price),
        float(row1["price"]),
    ]
    steps = {name: -NOTIONAL * (stages[i + 1] - stages[i]) for i, name in enumerate(SUBSTITUTION_ORDER)}
    total = 0.0
    for name in SUBSTITUTION_ORDER:
        total += steps[name]
    actual = -NOTIONAL * (float(row1["price"]) - float(row0["price"]))

    days = (d1 - d0).days
    ds_pct = 100.0 * (ratio - 1.0)
    tenor = float(row0["remaining_maturity_years"])
    d_vol_points = 100.0 * (atm_fwd_vol(m1, tenor) - atm_fwd_vol(m0, tenor))
    d_model_points = 100.0 * (model_atm_vol(m0, tenor, ratio, grid) - model_atm_vol(m0, tenor, 1.0, grid))
    theta = row0["theta_per_day"]
    bank_vega = -NOTIONAL * float(row0["vega_per_vol_point"])
    greeks = {
        "delta": -NOTIONAL * float(row0["delta_per_1pct_spot"]) * ds_pct,
        "gamma": -NOTIONAL * 0.5 * float(row0["gamma_per_1pct_spot_squared"]) * ds_pct**2,
        "vega": bank_vega * d_vol_points,
        "theta": None if theta is None else -NOTIONAL * float(theta) * days,
    }
    greek_sum = sum(v for v in greeks.values() if v is not None)
    unexplained = actual - greek_sum
    vega_net = bank_vega * (d_vol_points - d_model_points)
    unexplained_net = actual - (greek_sum - greeks["vega"] + vega_net)
    return {
        "from": d0.isoformat(),
        "to": d1.isoformat(),
        "calendar_days": days,
        "spot_from": S0,
        "spot_to": S1,
        "spot_move_pct": ds_pct,
        "price_from": float(row0["price"]),
        "price_to": float(row1["price"]),
        "actual_bank_eur_per_10m": actual,
        "stage_values": dict(zip(STAGES, stages)),
        "substitution_bank_eur_per_10m": steps,
        "substitution_sum_bank_eur_per_10m": total,
        "telescoping_residual_bank_eur_per_10m": total - actual,
        "atm_tenor_years": tenor,
        "d_atm_fwd_vol_vol_points": d_vol_points,
        "greek_bank_eur_per_10m": greeks,
        "greek_sum_bank_eur_per_10m": greek_sum,
        "unexplained_bank_eur_per_10m": unexplained,
        "unexplained_share_of_actual": unexplained / actual if abs(actual) >= 1.0 else None,
        "d_atm_fwd_vol_model_spot_move_vol_points": d_model_points,
        "vega_net_of_model_dynamics_bank_eur_per_10m": vega_net,
        "unexplained_net_of_model_dynamics_bank_eur_per_10m": unexplained_net,
        "factor_comparison_bank_eur_per_10m": {
            "spot": {"substitution": steps["spot"], "greeks": greeks["delta"] + greeks["gamma"]},
            "surface": {"substitution": steps["surface"], "greeks": greeks["vega"], "greeks_net_of_model_dynamics": vega_net},
            "curves": {"substitution": steps["discount"] + steps["forward"], "greeks": 0.0},
            "time": {"substitution": steps["time"], "greeks": greeks["theta"]},
        },
    }


# Tracking a note over records (incremental)
def _reusable_rows(previous: dict | None) -> dict[str, dict]:
    if not previous or not isinstance(previous.get("rows"), list):
        return {}
    out = {}
    for r in previous["rows"]:
        if isinstance(r, dict) and set(r) == set(ROW_KEYS):
            out[r["valuation_date"]] = r
    return out


def _reusable_explains(previous: dict | None) -> dict[tuple[str, str], dict]:
    if not previous or not isinstance(previous.get("pnl_explain"), list):
        return {}
    return {(e["from"], e["to"]): e for e in previous["pnl_explain"] if isinstance(e, dict) and "from" in e and "to" in e}


def track_note(
    note: SeasonedNote,
    records: Sequence[Record],
    grid: PDEGrid = REFERENCE_PDE,
    previous: dict | None = None,
    previous_code: str | None = None,
    code: str | None = None,
    progress: Progress = _quiet,
) -> dict:
    """Rows (one per record, ascending), explains (one per pair of consecutive valued rows) and what was reused.

    `previous` must be a stored block of the same note and settings: the caller checks it. A stored row is reused when its
    record fingerprint is unchanged. When `previous_code` differs from `code`, the newest stored row and explain are
    recomputed and must match bit for bit, otherwise every row is recomputed."""
    code = code if code is not None else code_fingerprint(INLIFE_CODE, SRC_ROOT)
    stored_rows = _reusable_rows(previous)
    stored_explains = _reusable_explains(previous)
    by_date = {r.valuation_date.isoformat(): r for r in records}
    candidates = {d: r for d, r in stored_rows.items() if d in by_date and r.get("record_fingerprint") == by_date[d].fingerprint}
    anchor: dict = {"checked": False}
    bases: dict[str, PDEResult] = {}
    t_start = time.perf_counter()

    def compute(rec: Record) -> dict:
        row, base = value_note(rec.snapshot, note, rec.valuation_date, grid, rec.kind, rec.fingerprint)
        if base is not None:
            bases[rec.valuation_date.isoformat()] = base
        return jsonable(row)

    if candidates and previous_code != code:
        newest = max(candidates)
        recomputed = compute(by_date[newest])
        anchor = {"checked": True, "date": newest, "row_bit_for_bit": recomputed == candidates[newest]}
        if anchor["row_bit_for_bit"]:
            pairs = sorted(k for k in stored_explains if k[0] in candidates and k[1] in candidates)
            if pairs:
                f, t = pairs[-1]
                e = jsonable(explain_pair(by_date[f].snapshot, by_date[t].snapshot, note, candidates[f], candidates[t], grid, bases.get(f)))
                anchor.update(explain=[f, t], explain_bit_for_bit=e == stored_explains[(f, t)])
        if not anchor["row_bit_for_bit"] or anchor.get("explain_bit_for_bit") is False:
            progress(f"anchor check failed on {newest}: the stored rows came from other code, recomputing every row")
            candidates, stored_explains = {}, {}
    rows: list[dict] = []
    computed: list[str] = []
    for rec in records:
        d = rec.valuation_date.isoformat()
        if d in candidates:
            rows.append(candidates[d])
            continue
        t1 = time.perf_counter()
        rows.append(compute(rec))
        computed.append(d)
        progress(f"  {d}: {rows[-1]['status']} ({time.perf_counter() - t1:.1f}s, load {load_now()[0]:.2f})")
    ok = [r for r in rows if r["status"] == STATUS_OK]
    explains: list[dict] = []
    n_reused = 0
    for r0, r1 in zip(ok[:-1], ok[1:]):
        key = (r0["valuation_date"], r1["valuation_date"])
        if key in stored_explains and key[0] in candidates and key[1] in candidates:
            explains.append(stored_explains[key])
            n_reused += 1
            continue
        t1 = time.perf_counter()
        explains.append(jsonable(explain_pair(by_date[key[0]].snapshot, by_date[key[1]].snapshot, note, r0, r1, grid, bases.get(key[0]))))
        progress(f"  explain {key[0]} -> {key[1]} ({time.perf_counter() - t1:.1f}s, load {load_now()[0]:.2f})")
    return {
        "rows": rows,
        "pnl_explain": explains,
        "incremental": {
            "mode": "incremental" if candidates else "full",
            "rows_reused": len(rows) - len(computed),
            "rows_computed": computed,
            "explains_reused": n_reused,
            "explains_computed": len(explains) - n_reused,
            "anchor": anchor,
            "seconds": time.perf_counter() - t_start,
            "load_average_at_end": load_now(),
        },
        "_bases": bases,
    }


def summarize(rows: list[dict], explains: list[dict], strike_date: date) -> dict:
    """Window totals: values at strike and on the last date, bank P&L since strike, sums of the explain terms, and the
    share of the daily P&L the Greeks leave unexplained (sum of |unexplained| over sum of |actual|)."""
    ok = [r for r in rows if r["status"] == STATUS_OK]
    out: dict = {"n_rows": len(rows), "n_valued": len(ok), "n_not_supported": sum(r["status"] == STATUS_AFTER_FIRST_OBSERVATION for r in rows), "n_explains": len(explains)}
    if not ok:
        return out
    first, last = ok[0], ok[-1]
    at_strike = first if first["valuation_date"] == strike_date.isoformat() else None
    out.update(
        first_date=first["valuation_date"],
        last_date=last["valuation_date"],
        price_first=first["price"],
        price_last=last["price"],
        price_min={"value": min(r["price"] for r in ok), "date": min(ok, key=lambda r: r["price"])["valuation_date"]},
        price_max={"value": max(r["price"] for r in ok), "date": max(ok, key=lambda r: r["price"])["valuation_date"]},
        spot_over_strike_last=last["spot_over_strike"],
        p_call_next_first=first["p_call_next"],
        p_call_next_last=last["p_call_next"],
        # written NOTIONAL x (strike - last) to avoid a -0.0 when the price is unchanged
        bank_pnl_since_strike_eur_per_10m=None if at_strike is None else NOTIONAL * (at_strike["price"] - last["price"]),
        bank_pnl_since_strike_reason=None if at_strike is not None else "no valued row on the strike date",
    )
    if not explains:
        return out
    steps = {k: sum(e["substitution_bank_eur_per_10m"][k] for e in explains) for k in SUBSTITUTION_ORDER}
    greeks = {k: sum((e["greek_bank_eur_per_10m"][k] or 0.0) for e in explains) for k in GREEK_TERMS}
    actual = np.array([e["actual_bank_eur_per_10m"] for e in explains])
    unexplained = np.array([e["unexplained_bank_eur_per_10m"] for e in explains])
    unexplained_net = np.array([e["unexplained_net_of_model_dynamics_bank_eur_per_10m"] for e in explains])
    worst = int(np.argmax(np.abs(unexplained)))
    out.update(
        actual_sum_bank_eur_per_10m=float(actual.sum()),
        substitution_sum_by_step_bank_eur_per_10m=steps,
        greek_sum_by_term_bank_eur_per_10m=greeks,
        unexplained_sum_bank_eur_per_10m=float(unexplained.sum()),
        sum_abs_actual_bank_eur_per_10m=float(np.abs(actual).sum()),
        sum_abs_unexplained_bank_eur_per_10m=float(np.abs(unexplained).sum()),
        unexplained_abs_share=float(np.abs(unexplained).sum() / np.abs(actual).sum()) if np.abs(actual).sum() > 0 else None,
        sum_abs_unexplained_net_of_model_dynamics_bank_eur_per_10m=float(np.abs(unexplained_net).sum()),
        unexplained_net_of_model_dynamics_abs_share=float(np.abs(unexplained_net).sum() / np.abs(actual).sum()) if np.abs(actual).sum() > 0 else None,
        rms_actual_bank_eur_per_10m=float(np.sqrt(np.mean(actual**2))),
        rms_unexplained_bank_eur_per_10m=float(np.sqrt(np.mean(unexplained**2))),
        largest_abs_unexplained={"value_bank_eur_per_10m": float(unexplained[worst]), "from": explains[worst]["from"], "to": explains[worst]["to"], "actual_bank_eur_per_10m": float(actual[worst])},
        max_abs_telescoping_residual_bank_eur_per_10m=max(abs(e["telescoping_residual_bank_eur_per_10m"]) for e in explains),
    )
    return out


# Checks
def new_note_identity(market, note: SeasonedNote, row: dict, grid: PDEGrid = REFERENCE_PDE) -> dict:
    """The seasoned path at t_start = 0 and spot ratio 1 against the new-note PDE price."""
    new = float(price_pde(market, note.spec, grid=grid, coupon_rate=note.coupon_rate).price)
    return {
        "date": row["valuation_date"],
        "t_start_years": row["t_start_years"],
        "spot_over_strike": row["spot_over_strike"],
        "seasoned_path_price": row["price"],
        "new_note_price": new,
        "abs_difference": abs(float(row["price"]) - new),
    }


def mc_check(market, note: SeasonedNote, row: dict, mc: dict = REFERENCE_MC) -> dict:
    """Monte Carlo value of the seasoned note on the row's market: `simulate_local_vol` with y0 = 1 and observation times
    t_i - t, performances scaled by S / K; z = (MC - PDE) / SE. Also the next-observation call probability against the
    PDE digital."""
    if row["status"] != STATUS_OK:
        return {"status": row["status"], "reason": row["reason"], "date": row["valuation_date"]}
    t = float(row["t_start_years"])
    spec = note.spec
    obs = spec.obs_times() - t
    load0, t0 = load_now(), time.perf_counter()
    y0 = 1.0
    perf = simulate_local_vol(
        market.local_vol,
        market.fwd,
        market.spot,
        obs,
        n_paths=mc["n_paths"],
        steps_per_year=mc_steps_per_year(mc),
        seed=mc["seed"],
        antithetic=mc["antithetic"],
        y0=y0,
        **mc_batch_kwargs(mc),
    )
    perf = perf * (float(market.spot) / note.strike_spot)  # S_{t_i} / S_d to S_{t_i} / K
    values = path_values(perf, spec, np.asarray(market.df(obs), dtype=float), coupon_rate=note.coupon_rate)
    price, se = mc_estimate(values, mc["antithetic"])
    i_next = _next_observation(note, t)
    called = (cashflow_components(perf, spec).end_obs == i_next).astype(float) if i_next < spec.n_obs - 1 else np.zeros(perf.shape[0])
    p_call, p_se = mc_estimate(called, mc["antithetic"])
    seconds = time.perf_counter() - t0
    z = (price - row["price"]) / se
    z_p = (p_call - row["p_call_next"]) / p_se if p_se > 0 else None
    return {
        "status": STATUS_OK,
        "date": row["valuation_date"],
        "t_start_years": t,
        "spot_over_strike": row["spot_over_strike"],
        "y0": y0,
        "shifted_observation_times_years": obs.tolist(),
        "pde_price": row["price"],
        "mc_price": price,
        "mc_stderr": se,
        "mc_minus_pde": price - row["price"],
        "z": z,
        "within_2se": bool(abs(z) <= MC_Z_LIMIT),
        "pde_p_call_next": row["p_call_next"],
        "mc_p_call_next": p_call,
        "mc_p_call_next_stderr": p_se,
        "p_call_next_z": z_p,
        "p_call_next_within_2se": None if z_p is None else bool(abs(z_p) <= MC_Z_LIMIT),
        "mc": dict(mc),
        "seconds": seconds,
        "load_average_before": load0,
        "load_average_after": load_now(),
    }


def vega_definitions(market, items: Sequence[tuple[str, SeasonedNote, dict]], grid: PDEGrid = REFERENCE_PDE, tolerance: float = VEGA_AGREEMENT_TOLERANCE) -> dict:
    """Parallel-surface vega of the rows against the refit vega (quoted vols shifted by one point, surface refitted with
    `MarketSnapshot.bumped(vol_shift=...)`) on a full record. `items`: (label, note, row)."""
    if getattr(market, "quotes", None) is None:
        return {"status": STATUS_UNAVAILABLE, "reason": "the record is compact (no quotes): the refit vega needs a full snapshot"}
    t0, load0 = time.perf_counter(), load_now()
    up, dn = market.bumped(vol_shift=VOL_SHIFT), market.bumped(vol_shift=-VOL_SHIFT)
    refit_seconds = time.perf_counter() - t0
    out_items = {}
    for label, note, row in items:
        if row["status"] != STATUS_OK:
            out_items[label] = {"status": row["status"], "reason": row["reason"]}
            continue
        t = float(row["t_start_years"])
        refit = 0.5 * (float(note_price(up, note, t, grid).price) - float(note_price(dn, note, t, grid).price))
        parallel = float(row["vega_per_vol_point"])
        rel = parallel / refit - 1.0
        out_items[label] = {
            "status": STATUS_OK,
            "t_start_years": t,
            "parallel_surface_per_vol_point": parallel,
            "refit_per_vol_point": refit,
            "bank_parallel_surface_eur_per_10m": -NOTIONAL * parallel,
            "bank_refit_eur_per_10m": -NOTIONAL * refit,
            "parallel_minus_refit_bank_eur_per_10m": -NOTIONAL * (parallel - refit),
            "relative_difference": rel,
            "within_tolerance": bool(abs(rel) <= tolerance),
        }
    tenors = (0.25, 1.0, 3.0, 5.0, 8.0)
    refit_atm_shift = {f"{T:g}y": 100.0 * 0.5 * (atm_fwd_vol(up, T) - atm_fwd_vol(dn, T)) for T in tenors}
    # refit move at the note's barrier and trigger levels (% of the spot of the check date) at each observation year,
    # where the note's vega sits
    spec = items[0][1].spec if items else BASE_SPEC
    levels = sorted({float(spec.protection_barrier), float(spec.coupon_barrier), float(spec.autocall_trigger)})
    refit_at_levels = {}
    for T in spec.obs_times():
        k = np.log(np.array(levels) * float(market.spot) / float(np.asarray(market.fwd(float(T)), dtype=float)))
        move = 100.0 * 0.5 * (np.asarray(up.surface.implied_vol(k, float(T)), dtype=float) - np.asarray(dn.surface.implied_vol(k, float(T)), dtype=float))
        refit_at_levels[f"{float(T):g}y"] = {f"{100.0 * lvl:g}%": float(v) for lvl, v in zip(levels, move)}
    return {
        "status": STATUS_OK,
        "date": market.valuation_date.isoformat(),
        "tolerance_relative": tolerance,
        "items": out_items,
        "refit_atm_fwd_vol_shift_vol_points": refit_atm_shift,
        "refit_vol_shift_at_note_levels_vol_points": refit_at_levels,
        "why_they_differ": (
            "the refit moves the quoted vols by one point but refits the surface by least squares with anchored shape parameters, so the fitted "
            "surface does not move by exactly one point everywhere: refit_vol_shift_at_note_levels_vol_points gives its move at the note's "
            "barrier and trigger levels (% of the spot of the check date, at each observation year), where the note's vega sits, and "
            "refit_atm_fwd_vol_shift_vol_points at the money; the parallel shift moves every fitted vol by exactly one point, extrapolated "
            "wings included"
        ),
        "refit_seconds": refit_seconds,
        "seconds": time.perf_counter() - t0,
        "load_average_before": load0,
        "load_average_after": load_now(),
    }


def strike_date_check(row: dict | None, terms: dict) -> dict:
    """The live note's PDE row on its strike date against the published Monte Carlo price at the quoted coupon."""
    if row is None or row["status"] != STATUS_OK:
        return {"status": STATUS_UNAVAILABLE, "reason": "no valued row on the strike date"}
    mc, se = terms["price_at_quoted"], terms["price_at_quoted_stderr"]
    if mc is None or not se:
        return {"status": STATUS_UNAVAILABLE, "reason": "pricing.json has no price_at_quoted with a standard error"}
    z = (float(row["price"]) - float(mc)) / float(se)
    return {
        "status": STATUS_OK,
        "date": row["valuation_date"],
        "pde_price": row["price"],
        "mc_price_at_quoted": mc,
        "mc_stderr": se,
        "pde_minus_mc": float(row["price"]) - float(mc),
        "z": z,
        "within_2se": bool(abs(z) <= MC_Z_LIMIT),
        "mc_source": terms["source"],
        "mc_settings": terms.get("mc"),
    }


# Inputs: strike close, published terms, records
class StrikeTermsMissing(FileNotFoundError):
    """The archived pricing.json of the live note's strike date is absent or unusable."""


def history_roots() -> list[Path]:
    """Where results/history may live: the results folder of this run (AUTOCALL_RESULTS_DIR), then the repository's."""
    roots = [RESULTS / "history", ROOT / "results" / "history"]
    return list(dict.fromkeys(Path(p) for p in roots))


def read_strike_terms(strike_date: date, roots: Sequence[Path] | None = None) -> dict:
    """`coupon_quoted`, `spot`, `price_at_quoted` and its standard error from results/history/<YYYYMMDD>/metrics/pricing.json
    (first root that has it); StrikeTermsMissing otherwise."""
    roots = history_roots() if roots is None else [Path(r) for r in roots]
    name = f"{strike_date:%Y%m%d}"
    tried = []
    for root in roots:
        path = Path(root) / name / "metrics" / "pricing.json"
        tried.append(str(path))
        if not path.exists():
            continue
        try:
            p = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise StrikeTermsMissing(f"{path} is unreadable ({type(exc).__name__}: {exc})") from None
        if p.get("valuation_date") != strike_date.isoformat():
            raise StrikeTermsMissing(f"{path} is dated {p.get('valuation_date')}, not {strike_date.isoformat()}")
        if p.get("coupon_quoted") is None or p.get("spot") is None:
            raise StrikeTermsMissing(f"{path} has no coupon_quoted or spot")
        try:
            source = path.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            source = str(path)
        return {
            "coupon_quoted": float(p["coupon_quoted"]),
            "spot": float(p["spot"]),
            "price_at_quoted": p.get("price_at_quoted"),
            "price_at_quoted_stderr": p.get("price_at_quoted_stderr"),
            "mc": {k: p.get("mc", {}).get(k) for k in ("n_paths", "steps_per_year", "seed", "antithetic")},
            "source": source,
        }
    raise StrikeTermsMissing(f"no archived pricing.json for the strike date {strike_date.isoformat()} (looked for {', '.join(tried)})")


def strike_close(strike_date: date, until: date, history_csv: Path = SX5E_HISTORY_FILE) -> tuple[float | None, str | None, str]:
    """(close, source label, how it was found) of `strike_date` in the processed SX5E history, rows after `until` ignored;
    (None, None, reason) when the file or the date is absent or after `until`."""
    path = Path(history_csv)
    if strike_date > until:
        return None, None, f"strike date {strike_date.isoformat()} is after the valuation date {until.isoformat()}"
    if not path.exists():
        return None, None, f"{path.name} absent"
    from autocall.backtest.history import read_processed_history

    frame = read_processed_history(path)
    frame = frame[frame.index <= pd.Timestamp(until)]
    ts = pd.Timestamp(strike_date)
    if ts not in frame.index:
        return None, None, f"no close on {strike_date.isoformat()} in {path.name}"
    return float(frame.loc[ts, "close"]), str(frame.loc[ts, "source"]), f"{path.name} close"


def window_records(records: Sequence[Record], start: date, end: date) -> list[Record]:
    return [r for r in records if start <= r.valuation_date <= end]


def window_skipped(skipped: Sequence[dict], start: date, end: date) -> list[dict]:
    return [s for s in skipped if start <= date.fromisoformat(s["date"]) <= end]


# The whole analysis
def settings_block(grid: PDEGrid, mc: dict, spec: AutocallSpec, retro: tuple[date, date], live_strike: date, code: str) -> dict:
    return jsonable(
        {
            "schema_version": SCHEMA_VERSION,
            "pde_grid": grid.to_dict(),
            "spec": asdict(spec),
            "target_price": TARGET_PRICE,
            "notional_eur": NOTIONAL,
            "bumps": {"spot": SPOT_BUMP, "vol": VOL_SHIFT, "theta_days": THETA_DAYS},
            "vega_definition": VEGA_DEFINITION,
            "theta_definition": THETA_DEFINITION,
            "substitution_order": list(SUBSTITUTION_ORDER),
            "mc_check": dict(mc),
            "retro_window": [retro[0].isoformat(), retro[1].isoformat()],
            "live_strike_date": live_strike.isoformat(),
            "vega_check_date": VEGA_CHECK_DATE.isoformat(),
            "vega_agreement_tolerance_relative": VEGA_AGREEMENT_TOLERANCE,
            "code_files": list(INLIFE_CODE),
            "code_fingerprint": code,
        }
    )


def _same_settings(previous: dict | None, settings: dict) -> bool:
    if not previous or not isinstance(previous.get("settings"), dict):
        return False
    old = previous["settings"]
    return all(old.get(k) == v for k, v in settings.items() if k != "code_fingerprint")


def assumptions() -> list[str]:
    return [
        "Seasoned state before the first observation: a time shift and a spot scaling of the new note (no fixing has happened, no coupon is missed); valued by the Crank-Nicolson PDE on the row's own record (curves, fitted surface, Dupire local vol), reference grid autocall.pde.REFERENCE_PDE, no sampling error.",
        "On or after the first observation date the note needs its realised fixing and memory state (not implemented; the first observation date falls in 2027): status not_supported_after_first_observation and no number.",
        "Bank side: the bank is short the note and unhedged; bank numbers are -EUR 10m x the note's (risk.json sign convention). A bank P&L is the change of the liability's mark-to-market only: no hedge, no interest on the issue proceeds, no day-one margin.",
        "Vega is a parallel shift of the fitted implied surface by one vol point at every (k, T), without refit, because compact records carry no quotes; risk.json and pde.json shift the quotes and refit. The gap between the two is measured on the full record of the vega check date (validation.vega_definitions).",
        "Theta is the note revalued one calendar day later on the same market read in time to maturity (risk.py's desk convention, per calendar day here, per five trading days in risk.json).",
        "p_call_next is a risk-neutral probability under the local-vol model of the row's market (PDE digital at the next observation, undiscounted), not a forecast.",
        "The substitution explain depends on its order (spot, surface, discount, forward, time): an interaction goes to the factor substituted second; the spot step keeps the carry and the local vol sticky in strike, the surface step reads the later local vol in moneyness on the moved forward. The total does not depend on the order and equals the difference of the two full revaluations (telescoping residual at rounding level).",
        "The Greek-based explain uses the earlier date's Greeks and the change of the ATM-forward implied vol at the note's remaining maturity (fixed moneyness); it has no rate or dividend term, so curve moves sit in its unexplained part. Its delta is a local-vol delta (local vol fixed in absolute strike), under which a spot move already shifts the model's implied vols; the diagnostic vega_net_of_model_dynamics applies the vega to the market ATM change net of that model move.",
        "The retro note is a demonstration: the base terms struck at the official SX5E close of the first archived Eurex date with the PDE coupon for the target model value on that date's record; it was never sold.",
        "The live note is the reference note struck at its first published quote: spot and coupon_quoted of the archived pricing.json of its strike date; it is valued on every record from the strike date to the published valuation date, records after it ignored.",
        "Records are those of data/processed (compact records carry the surface and curves, not the quotes); a date with raw Eurex files and no readable record is listed in skipped_dates and never interpolated.",
    ]


def build_inlife(
    until: date,
    *,
    previous: dict | None = None,
    full: bool = False,
    processed_dir: Path = DATA_PROCESSED,
    archive: Path = EUREX_ARCHIVE,
    history_csv: Path = SX5E_HISTORY_FILE,
    roots: Sequence[Path] | None = None,
    grid: PDEGrid = REFERENCE_PDE,
    mc: dict = REFERENCE_MC,
    spec: AutocallSpec = BASE_SPEC,
    retro_strike: date = RETRO_STRIKE_DATE,
    retro_last: date = RETRO_LAST_DATE,
    live_strike: date = LIVE_STRIKE_DATE,
    validate: bool = True,
    progress: Progress = _quiet,
) -> dict:
    """Content of results/metrics/inlife.json: retro note, live note, checks."""
    until = as_date(until)
    code = code_fingerprint(INLIFE_CODE, SRC_ROOT)
    settings = settings_block(grid, mc, spec, (retro_strike, retro_last), live_strike, code)
    previous = None if full or not _same_settings(previous, settings) else previous
    previous_code = (previous or {}).get("settings", {}).get("code_fingerprint")
    records, skipped = collect_records(processed_dir, archive, until)
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    retro_end = min(retro_last, until)
    retro: dict = {"status": STATUS_UNAVAILABLE, "reason": None, "note": None, "rows": [], "pnl_explain": [], "summary": {}, "skipped_dates": window_skipped(skipped, retro_strike, retro_end)}
    retro_note = None
    retro_recs = window_records(records, retro_strike, retro_end)
    close, close_source, close_how = strike_close(retro_strike, until, history_csv)
    strike_rec = next((r for r in retro_recs if r.valuation_date == retro_strike), None)
    if close is None:
        retro["reason"] = f"no strike fixing: {close_how}"
    elif strike_rec is None:
        retro["reason"] = f"no processed record on the strike date {retro_strike.isoformat()}"
    else:
        progress(f"retro note struck {retro_strike.isoformat()} at {close} ({len(retro_recs)} records to {retro_end.isoformat()})")
        coupon = price_pde(strike_rec.snapshot, spec, grid=grid, strike_spot=close).coupon_for_target(TARGET_PRICE)
        retro_note = SeasonedNote(retro_strike, close, coupon, spec)
        note_block = jsonable(
            retro_note.to_dict()
            | {
                "strike_spot_source": f"{Path(history_csv).name} close ({close_source})",
                "record_spot_on_strike_date": float(strike_rec.snapshot.spot),
                "coupon_rule": "PDE coupon for the target model value on the strike date's record (t_start = 0, strike = the official close)",
            }
        )
        prev_retro = (previous or {}).get("retro_note") if previous else None
        if prev_retro and prev_retro.get("note") != note_block:
            prev_retro = None
        tracked = track_note(retro_note, retro_recs, grid, prev_retro, previous_code, code, progress)
        tracked.pop("_bases")
        retro.update(
            status=STATUS_OK,
            note=note_block,
            window={"first": retro_strike.isoformat(), "last": retro_end.isoformat(), "n_records": len(retro_recs)},
            rows=tracked["rows"],
            pnl_explain=tracked["pnl_explain"],
            summary=summarize(tracked["rows"], tracked["pnl_explain"], retro_strike),
            incremental=tracked["incremental"],
        )
    timings["retro_note"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    live: dict = {"status": STATUS_UNAVAILABLE, "reason": None, "note": None, "rows": [], "pnl_explain": [], "summary": {}, "strike_date_check": None, "skipped_dates": window_skipped(skipped, live_strike, until)}
    live_note = None
    if until < live_strike:
        live.update(status=STATUS_NOT_STARTED, reason=f"the valuation date {until.isoformat()} is before the strike date {live_strike.isoformat()}")
    else:
        try:
            terms = read_strike_terms(live_strike, roots)
        except StrikeTermsMissing as exc:
            live["reason"] = f"strike terms unavailable: {exc}"
            progress(f"WARNING live note: {live['reason']}")
            terms = None
        if terms is not None:
            live_note = SeasonedNote(live_strike, terms["spot"], terms["coupon_quoted"], spec)
            live_recs = window_records(records, live_strike, until)
            strike_live = next((r for r in live_recs if r.valuation_date == live_strike), None)
            note_block = jsonable(
                live_note.to_dict()
                | {
                    "coupon_source": f"{terms['source']}: coupon_quoted",
                    "strike_spot_source": f"{terms['source']}: spot",
                    "record_spot_on_strike_date": None if strike_live is None else float(strike_live.snapshot.spot),
                }
            )
            prev_live = (previous or {}).get("live_tracking") if previous else None
            if prev_live and prev_live.get("note") != note_block:
                prev_live = None
            progress(f"live note struck {live_strike.isoformat()} at {terms['spot']} with coupon {terms['coupon_quoted']} ({len(live_recs)} records to {until.isoformat()})")
            tracked = track_note(live_note, live_recs, grid, prev_live, previous_code, code, progress)
            tracked.pop("_bases")
            strike_row = next((r for r in tracked["rows"] if r["valuation_date"] == live_strike.isoformat()), None)
            live.update(
                status=STATUS_OK,
                note=note_block,
                rows=tracked["rows"],
                pnl_explain=tracked["pnl_explain"],
                summary=summarize(tracked["rows"], tracked["pnl_explain"], live_strike),
                strike_date_check=strike_date_check(strike_row, terms),
                incremental=tracked["incremental"],
            )
    timings["live_tracking"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    validation: dict = {}
    if validate:
        dates = {"retro_strike": retro_strike, "retro_last": retro_end, "live_strike": live_strike, "vega": VEGA_CHECK_DATE}
        validation = _validation(previous, code, records, retro, retro_note, live, live_note, dates, grid, mc, progress)
    timings["validation"] = time.perf_counter() - t0
    return {
        "schema_version": SCHEMA_VERSION,
        "valuation_date": until.isoformat(),
        "settings": settings,
        "retro_note": retro,
        "live_tracking": live,
        "validation": validation,
        "skipped_dates": [s for s in skipped],
        "units": UNITS,
        "assumptions": assumptions(),
        "timings_seconds": timings,
    }


def _validation(previous, code, records, retro, retro_note, live, live_note, dates: dict[str, date], grid, mc, progress) -> dict:
    """New-note identities, Monte Carlo check of the seasoned state and the two vega definitions; reused when the code,
    notes and records they read are unchanged. `dates`: retro_strike, retro_last (Monte Carlo check), live_strike,
    vega (full record of the vega comparison)."""
    by_date = {r.valuation_date: r for r in records}
    fingerprints = {r.valuation_date.isoformat(): r.fingerprint for r in records}
    used = sorted({d.isoformat() for d in dates.values() if d.isoformat() in fingerprints})
    key = jsonable(
        {
            "code_fingerprint": code,
            "dates": {k: d.isoformat() for k, d in dates.items()},
            "records": {d: fingerprints[d] for d in used},
            "retro_note": retro.get("note"),
            "live_note": live.get("note"),
        }
    )
    stored = (previous or {}).get("validation") if previous else None
    if isinstance(stored, dict) and stored.get("key") == key:
        progress("checks: reused (same code, notes and records)")
        return stored | {"reused": True}

    def row_of(block: dict, d: date) -> dict | None:
        return next((r for r in block.get("rows", []) if r["valuation_date"] == d.isoformat()), None)

    out: dict = {"key": key, "reused": False}
    identity = {}
    for label, block, note, d in (("retro_note_on_strike_date", retro, retro_note, dates["retro_strike"]), ("live_note_on_strike_date", live, live_note, dates["live_strike"])):
        row = row_of(block, d) if note is not None else None
        rec = by_date.get(d)
        if row is None or rec is None or row["status"] != STATUS_OK:
            identity[label] = {"status": STATUS_UNAVAILABLE, "reason": f"no valued row on {d.isoformat()}"}
            continue
        if row["spot_over_strike"] != 1.0:
            identity[label] = {"status": "not_applicable", "reason": f"the strike fixing differs from the record spot on {d.isoformat()} (spot / strike {row['spot_over_strike']!r})"}
            continue
        identity[label] = {"status": STATUS_OK} | new_note_identity(rec.snapshot, note, row, grid)
        if label.startswith("retro"):
            identity[label]["target_price"] = TARGET_PRICE
            identity[label]["price_minus_target"] = float(row["price"]) - TARGET_PRICE
    out["new_note_identity"] = jsonable(identity)

    d_mc = dates["retro_last"]
    row = row_of(retro, d_mc) if retro_note is not None else None
    rec = by_date.get(d_mc)
    if row is None or rec is None:
        out["mc_check"] = {"status": STATUS_UNAVAILABLE, "reason": f"no valued retro row on {d_mc.isoformat()}"}
    else:
        progress(f"checks: Monte Carlo of the seasoned retro note on {d_mc.isoformat()} ({mc['n_paths']} paths, {mc['steps_per_year']} steps a year)")
        out["mc_check"] = jsonable(mc_check(rec.snapshot, retro_note, row, mc))

    d_vega = dates["vega"]
    rec = by_date.get(d_vega)
    items = []
    for label, block, note in (("retro_note", retro, retro_note), ("live_note", live, live_note)):
        r = row_of(block, d_vega) if note is not None else None
        if r is not None:
            items.append((label, note, r))
    if rec is None or not items:
        out["vega_definitions"] = {"status": STATUS_UNAVAILABLE, "reason": f"no record or valued row on {d_vega.isoformat()}"}
    else:
        progress(f"checks: refit vega against the parallel-surface vega on {d_vega.isoformat()}")
        out["vega_definitions"] = jsonable(vega_definitions(rec.snapshot, items, grid))
    return out


__all__ = [
    "GREEK_TERMS",
    "INLIFE_CODE",
    "LIVE_STRIKE_DATE",
    "MarketView",
    "NOTIONAL",
    "ParallelVolShift",
    "RETRO_LAST_DATE",
    "RETRO_STRIKE_DATE",
    "ROW_KEYS",
    "STATUS_AFTER_FIRST_OBSERVATION",
    "STATUS_OK",
    "SUBSTITUTION_ORDER",
    "SeasonedNote",
    "StrikeTermsMissing",
    "build_inlife",
    "explain_pair",
    "mc_check",
    "new_note_identity",
    "read_strike_terms",
    "strike_close",
    "strike_date_check",
    "summarize",
    "track_note",
    "value_note",
    "vega_definitions",
    "vol_shifted",
]
