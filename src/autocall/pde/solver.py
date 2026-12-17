"""Crank-Nicolson PDE pricer of the autocallable note under one-factor local volatility; also values a seasoned note.

- Clock: tau in years (ACT/365) from the valuation date; a note struck `t_start` years earlier observes at t_i - t_start.
- State: x = ln(S_tau / F(tau)), local vol read at k = x as in `simulate_local_vol` (a spot bump y0 starts x at ln y0).
- Values are present values at the valuation date, so V_tau + 0.5 sigma^2 (V_xx - V_x) = 0 has no discount term.
- Price = A + c K (redemption leg, coupon annuity per unit of annual rate); one column per number of missed coupons.
- Scheme: uniform x grid, theta = 1/2, local vol at mid-step, Rannacher half steps after each observation, boundary
  rows frozen, cell-averaged payoffs; the time grid is that of `build_time_grid`, cubic interpolation off the nodes.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, replace
from typing import Callable, Sequence

import numpy as np
from scipy.linalg import solve_banded

from autocall.product import AutocallSpec

LocalVolFn = Callable[[np.ndarray, float], np.ndarray]  # (k = ln(S/F), tau) -> sigma

# Same sizes as autocall.analysis.pricer.DEFAULT_BUMPS, copied so that this layer does not import the analysis layer.
# Spot: relative; vol: parallel shift of the quoted vols, refitted; rate and dividend: continuously compounded shifts.
PDE_BUMPS = {"spot": 0.01, "vol": 0.01, "rate": 0.0010, "div": 0.0010}

_TIME_TOL = 1e-10  # years: dates closer than this are the same date


@dataclass(frozen=True)
class PDEGrid:
    """Space and time grid of the PDE (x = ln(S/F))."""

    nx: int = 3000
    steps_per_year: int = 400
    x_lo: float = -4.5
    x_hi: float = 1.5
    rannacher_half_steps: int = 4  # implicit Euler half steps after each observation date (replace the first 2 CN steps)

    def __post_init__(self) -> None:
        if self.nx < 10:
            raise ValueError("nx must be >= 10")
        if self.steps_per_year < 1:
            raise ValueError("steps_per_year must be >= 1")
        if not self.x_lo < 0.0 < self.x_hi:
            raise ValueError("the x domain must contain 0 (x_lo < 0 < x_hi)")
        if self.rannacher_half_steps < 0 or self.rannacher_half_steps % 2:
            raise ValueError("rannacher_half_steps must be a non-negative even number")

    @property
    def h(self) -> float:
        return (self.x_hi - self.x_lo) / (self.nx - 1)

    def nodes(self) -> np.ndarray:
        return np.linspace(self.x_lo, self.x_hi, self.nx)

    def with_(self, **changes) -> "PDEGrid":
        return replace(self, **changes)

    def refined(self, factor: int = 2) -> "PDEGrid":
        """Same domain, `factor` times the space steps and the time steps (nx - 1 intervals scaled)."""
        return replace(self, nx=(self.nx - 1) * factor + 1, steps_per_year=self.steps_per_year * factor)

    def with_domain(self, x_lo: float | None = None, x_hi: float | None = None) -> "PDEGrid":
        """Another domain with the same space step h (nx adjusted)."""
        lo = self.x_lo if x_lo is None else x_lo
        hi = self.x_hi if x_hi is None else x_hi
        nx = int(round((hi - lo) / self.h)) + 1
        return replace(self, x_lo=lo, x_hi=hi, nx=nx)

    def to_dict(self) -> dict:
        return {**asdict(self), "h": self.h}


# The lower edge sits far out because the wing local vol is near its cap there.
REFERENCE_PDE = PDEGrid()


def _log_level(level: float, ratio: float) -> float:
    """x at which perf = ratio e^x equals `level` (-inf for level <= 0, +inf for level = inf)."""
    if not np.isfinite(level):
        return np.inf
    if level <= 0.0:
        return -np.inf
    return float(np.log(level / ratio))


def frac_above(x: np.ndarray, h: float, xb: float) -> np.ndarray:
    """Cell average of 1{x >= xb} over [x - h/2, x + h/2]."""
    if xb == np.inf:
        return np.zeros_like(x)
    if xb == -np.inf:
        return np.ones_like(x)
    return np.clip((x + 0.5 * h - xb) / h, 0.0, 1.0)


def ramp_below(x: np.ndarray, h: float, ratio: float, xb: float) -> np.ndarray:
    """Cell average of ratio e^x 1{x < xb} over [x - h/2, x + h/2]."""
    a = x - 0.5 * h
    hi = np.minimum(x + 0.5 * h, xb)
    out = ratio * (np.exp(hi) - np.exp(a)) / h
    return np.where(hi > a, out, 0.0)


def observation_weights(x: np.ndarray, h: float, ratio: float, i: int, spec: AutocallSpec) -> dict[str, np.ndarray]:
    """Cell-averaged indicators of observation i on the x grid, perf = ratio e^x (input of `apply_observation`)."""
    trig = spec.triggers()
    w = {
        "coupon": frac_above(x, h, _log_level(spec.coupon_barrier, ratio)),
        "trigger": frac_above(x, h, _log_level(float(trig[i]), ratio)),
    }
    if i == spec.n_obs - 1:
        xb = _log_level(spec.protection_barrier, ratio)
        w["protection"] = frac_above(x, h, xb)
        w["perf_below"] = ramp_below(x, h, ratio, xb)
    return w


def hard_weights(perf_nodes: np.ndarray, i: int, spec: AutocallSpec) -> dict[str, np.ndarray]:
    """Indicators of observation i at the given performances, with the inclusive tests of `product.cashflow_components`."""
    p = np.asarray(perf_nodes, dtype=float)
    trig = float(spec.triggers()[i])
    w = {"coupon": (p >= spec.coupon_barrier).astype(float), "trigger": (p >= trig).astype(float)}
    if i == spec.n_obs - 1:
        below = p < spec.protection_barrier
        w["protection"] = (~below).astype(float)
        w["perf_below"] = np.where(below, p, 0.0)
    return w


def apply_observation(
    values_after: tuple[np.ndarray, np.ndarray] | None,
    perf_nodes: np.ndarray,
    i: int,
    spec: AutocallSpec,
    discount_factor: float = 1.0,
    n_states: int | None = None,
    weights: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One backward-induction step of the payoff, vectorised twin of `autocall.product.cashflow_components`.
    `values_after` is (A_after, K_after), each (n_nodes, n_after) with column m = m missed coupon periods, None at the last
    observation; returns (A_before, K_before), each (n_nodes, n_states). `weights` replaces the hard indicators.
    `perf_nodes` is S_{t_i} / S_0 at each node, `discount_factor` that of observation i.
    """
    perf = np.atleast_1d(np.asarray(perf_nodes, dtype=float))
    n = spec.n_obs
    if not 0 <= i < n:
        raise ValueError(f"observation index {i} outside 0..{n - 1}")
    if n_states is None:
        n_states = i + 1 if spec.memory else 1
    if n_states < 1:
        raise ValueError("n_states must be >= 1")
    w = hard_weights(perf, i, spec) if weights is None else weights
    wc = np.asarray(w["coupon"], dtype=float)
    m = np.arange(n_states, dtype=float)
    units = 1.0 + m if spec.memory else np.ones(n_states)
    K = (discount_factor / spec.obs_per_year) * wc[:, None] * units[None, :]

    if i == n - 1:
        if values_after is not None:
            raise ValueError("nothing follows the last observation: values_after must be None")
        red = discount_factor * (np.asarray(w["protection"], dtype=float) + np.asarray(w["perf_below"], dtype=float))
        return np.repeat(red[:, None], n_states, axis=1), K

    if values_after is None:
        raise ValueError(f"observation {i} is not the last one: values_after is required")
    A_after, K_after = (np.asarray(v, dtype=float) for v in values_after)
    wt = np.asarray(w["trigger"], dtype=float)
    called_and_paid = np.minimum(wc, wt)
    go_on_paid = (wc - called_and_paid)[:, None]  # coupon paid, not called: memory resets to 0
    go_on_missed = (1.0 - np.maximum(wc, wt))[:, None]  # no coupon, not called: one more missed period
    if spec.memory:
        if A_after.shape[1] < n_states + 1 or K_after.shape[1] < n_states + 1:
            raise ValueError(f"values_after needs at least {n_states + 1} memory columns, got {A_after.shape[1]}")
        nxt = slice(1, n_states + 1)
        A = discount_factor * wt[:, None] + go_on_paid * A_after[:, [0]] + go_on_missed * A_after[:, nxt]
        K = K + go_on_paid * K_after[:, [0]] + go_on_missed * K_after[:, nxt]
    else:
        go_on = go_on_paid + go_on_missed
        A = discount_factor * wt[:, None] + go_on * A_after[:, [0]]
        K = K + go_on * K_after[:, [0]]
    return A, K


def _theta_step(V: np.ndarray, a: np.ndarray, dt: float, h: float, theta: float) -> np.ndarray:
    """One backward step of length dt of V_tau + a (V_xx - V_x) = 0; boundary rows frozen. V: (nx, ncols)."""
    c2, c1 = 1.0 / (h * h), 0.5 / h
    lo = a * (c2 + c1)
    di = -2.0 * c2 * a
    up = a * (c2 - c1)
    lo[0] = lo[-1] = di[0] = di[-1] = up[0] = up[-1] = 0.0
    if theta < 1.0:
        LV = di[:, None] * V
        LV[1:] += lo[1:, None] * V[:-1]
        LV[:-1] += up[:-1, None] * V[1:]
        rhs = V + ((1.0 - theta) * dt) * LV
    else:
        rhs = V.copy()
    nx = a.size
    ab = np.empty((3, nx))
    ab[0, 0] = 0.0
    ab[0, 1:] = -theta * dt * up[:-1]
    ab[1] = 1.0 - theta * dt * di
    ab[2, :-1] = -theta * dt * lo[1:]
    ab[2, -1] = 0.0
    return solve_banded((1, 1), ab, rhs, overwrite_ab=True, overwrite_b=True, check_finite=False)


def _half_variance(local_vol: LocalVolFn, x: np.ndarray, t: float) -> np.ndarray:
    sig = np.broadcast_to(np.asarray(local_vol(x, float(t)), dtype=float), x.shape)
    if not np.all(np.isfinite(sig)):
        raise FloatingPointError(f"non-finite local vol at tau = {t}")
    return 0.5 * sig * sig


def _propagate(
    V: np.ndarray,
    t0: float,
    t1: float,
    x: np.ndarray,
    grid: PDEGrid,
    local_vol: LocalVolFn,
    store: Sequence[float] = (),
    rannacher: bool = True,
) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    """Solve backward from t1 to t0 (> t0 >= 0); returns V(t0) and V at the store times in [t0, t1)."""
    h = grid.h
    n = max(1, int(np.ceil((t1 - t0) * grid.steps_per_year - 1e-9)))
    nodes = np.linspace(t0, t1, n + 1)
    inner = [s for s in store if t0 + _TIME_TOL < s < t1 - _TIME_TOL]
    if inner:
        nodes = np.unique(np.concatenate([nodes, np.asarray(inner, dtype=float)]))
        keep = np.concatenate([[True], np.diff(nodes) > _TIME_TOL])
        nodes = nodes[keep]
        nodes[-1] = t1
    stored: dict[float, np.ndarray] = {}
    n_rannacher = grid.rannacher_half_steps // 2 if rannacher else 0
    for k, j in enumerate(range(nodes.size - 1, 0, -1)):
        ta, tb = float(nodes[j - 1]), float(nodes[j])
        if k < n_rannacher:
            tm = 0.5 * (ta + tb)
            V = _theta_step(V, _half_variance(local_vol, x, 0.5 * (tm + tb)), tb - tm, h, 1.0)
            V = _theta_step(V, _half_variance(local_vol, x, 0.5 * (ta + tm)), tm - ta, h, 1.0)
        else:
            V = _theta_step(V, _half_variance(local_vol, x, 0.5 * (ta + tb)), tb - ta, h, 0.5)
        for s in inner:
            if abs(s - ta) <= _TIME_TOL:
                stored[s] = V.copy()
    for s in store:
        if abs(s - t0) <= _TIME_TOL:
            stored[s] = V.copy()
    return V, stored


def interp_cubic(x: np.ndarray, values: np.ndarray, xq) -> np.ndarray:
    """Local cubic Lagrange interpolation on a uniform grid (4 nearest nodes); values (nx,) or (nx, ncols)."""
    xq = np.asarray(xq, dtype=float)
    h = (x[-1] - x[0]) / (x.size - 1)
    if np.any(xq < x[0] - 1e-12) or np.any(xq > x[-1] + 1e-12):
        raise ValueError("interpolation point outside the PDE grid")
    u = (xq - x[0]) / h
    j = np.clip(np.floor(u).astype(np.intp), 1, x.size - 3)
    s = u - j  # position from node j, in [0, 1] inside the grid
    w0 = -s * (s - 1.0) * (s - 2.0) / 6.0
    w1 = (s + 1.0) * (s - 1.0) * (s - 2.0) / 2.0
    w2 = -(s + 1.0) * s * (s - 2.0) / 2.0
    w3 = (s + 1.0) * s * (s - 1.0) / 6.0
    v = np.asarray(values, dtype=float)
    if v.ndim == 1:
        return w0 * v[j - 1] + w1 * v[j] + w2 * v[j + 1] + w3 * v[j + 2]
    return w0[..., None] * v[j - 1] + w1[..., None] * v[j] + w2[..., None] * v[j + 1] + w3[..., None] * v[j + 2]


@dataclass(frozen=True)
class ValueGrid:
    """Both legs of the alive note at one date, per memory state, on the x grid.
    `redemption_leg` and `coupon_annuity` are (nx, n_states) present values at the valuation date of the cash flows
    strictly after `time`; divide by `discount_factor` for money of that date.
    """

    time: float  # years from the valuation date
    note_time: float  # years from the strike date (time + t_start)
    x: np.ndarray
    forward_over_strike: float  # F(time) / strike_spot: perf = forward_over_strike * e^x
    memory_states: np.ndarray
    redemption_leg: np.ndarray
    coupon_annuity: np.ndarray
    discount_factor: float

    @property
    def perf(self) -> np.ndarray:
        return self.forward_over_strike * np.exp(self.x)

    def price(self, coupon_rate: float) -> np.ndarray:
        return self.redemption_leg + coupon_rate * self.coupon_annuity

    def legs_at(self, perf, missed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """(A, K) present values at performances `perf` (S / strike_spot) for `missed` coupon periods (cubic in x)."""
        cols = np.flatnonzero(self.memory_states == missed)
        if cols.size != 1:
            raise ValueError(f"memory state {missed} not in {self.memory_states.tolist()}")
        xq = np.log(np.asarray(perf, dtype=float) / self.forward_over_strike)
        c = int(cols[0])
        return interp_cubic(self.x, self.redemption_leg[:, c], xq), interp_cubic(self.x, self.coupon_annuity[:, c], xq)


@dataclass(frozen=True)
class PDEResult:
    """PDE value of the note at the valuation date, per unit of notional; `price` = A + coupon_rate K.
    `A_grid`, `K_grid`: legs on the x grid (x = ln(S / spot)) for `missed_coupons`; `initial` holds every memory state
    up to it, `grids` one `ValueGrid` per store time.
    """

    A: float
    K: float
    coupon_rate: float | None
    price: float | None
    x: np.ndarray
    A_grid: np.ndarray
    K_grid: np.ndarray
    initial: ValueGrid
    grids: dict[float, ValueGrid]
    y0: float
    t_start: float
    strike_spot: float
    missed_coupons: int
    funding_spread: float
    obs_times: np.ndarray  # remaining observation dates, years from the valuation date
    discount_factors: np.ndarray
    grid: PDEGrid
    runtime_seconds: float

    def coupon_for_target(self, target: float) -> float:
        """Annual coupon rate that makes the note worth `target` (exact: the price is affine in the coupon)."""
        if self.K <= 0.0:
            raise ValueError("coupon annuity is not positive: the coupon is never paid")
        return (target - self.A) / self.K

    def legs_at(self, y) -> tuple[np.ndarray, np.ndarray]:
        """(A, K) at spot ratios y = S / spot (strike unchanged: sticky-strike bumps), cubic in x = ln y."""
        xq = np.log(np.asarray(y, dtype=float))
        return interp_cubic(self.x, self.A_grid, xq), interp_cubic(self.x, self.K_grid, xq)

    def price_at(self, y, coupon_rate: float | None = None) -> np.ndarray:
        c = self.coupon_rate if coupon_rate is None else coupon_rate
        if c is None:
            raise ValueError("no coupon rate: pass coupon_rate")
        A, K = self.legs_at(y)
        return A + c * K


def _remaining(spec: AutocallSpec, t_start: float) -> tuple[int, np.ndarray]:
    t = spec.obs_times()
    future = np.flatnonzero(t > t_start + _TIME_TOL)
    if future.size == 0:
        raise ValueError(f"t_start {t_start} is at or after the last observation {t[-1]}: nothing left to value")
    i_first = int(future[0])
    return i_first, t[i_first:] - t_start


def price_pde(
    market,
    spec: AutocallSpec,
    grid: PDEGrid = REFERENCE_PDE,
    y0: float = 1.0,
    t_start: float = 0.0,
    strike_spot: float | None = None,
    missed_coupons: int = 0,
    coupon_rate: float | None = None,
    store_times: Sequence[float] | None = None,
    local_vol: LocalVolFn | None = None,
    funding_spread: float = 0.0,
) -> PDEResult:
    """Price `spec` by Crank-Nicolson on `market` (needs `spot`, `df(T)`, `fwd(T)` and `local_vol(k, t)`).
    `y0` is a spot ratio, S_0 = y0 x spot, with the strike unchanged; `t_start` is years since the strike date and
    `strike_spot` the fixing in index points (default spot). `store_times` in years from valuation; `funding_spread`
    gives DF(tau) exp(-s tau).
    """
    t0_clock = time.perf_counter()
    t_start = float(t_start)
    if t_start < 0.0:
        raise ValueError("t_start must be >= 0")
    if y0 <= 0.0:
        raise ValueError("y0 must be positive")
    spot = float(market.spot)
    strike = spot if strike_spot is None else float(strike_spot)
    if strike <= 0.0:
        raise ValueError("strike_spot must be positive")
    i_first, tau = _remaining(spec, t_start)
    n = spec.n_obs
    m0 = int(missed_coupons) if spec.memory else 0
    if missed_coupons < 0 or missed_coupons > i_first:
        raise ValueError(f"missed_coupons must be in 0..{i_first} (observations already past)")
    lv = market.local_vol if local_vol is None else local_vol
    x = grid.nodes()
    h = grid.h
    x0 = float(np.log(y0))
    if not grid.x_lo < x0 < grid.x_hi:
        raise ValueError(f"ln(y0) = {x0:.4f} outside the grid [{grid.x_lo}, {grid.x_hi}]")

    df = np.asarray(market.df(tau), dtype=float) * np.exp(-funding_spread * tau)
    ratio = np.asarray(market.fwd(tau), dtype=float) / strike

    store = sorted({float(s) for s in (store_times or ())})
    if store and (store[0] < -_TIME_TOL or store[-1] >= tau[-1] - _TIME_TOL):
        raise ValueError(f"store_times must lie in [0, {tau[-1]}) (years from the valuation date)")

    def n_states(i: int) -> int:
        """Memory columns before observation i (states m0 .. m0 + i - i_first can occur; columns 0.. are kept)."""
        return m0 + (i - i_first) + 1 if spec.memory else 1

    def states_after(i: int) -> int:
        return n_states(i + 1) if i + 1 < n else 0

    grids: dict[float, ValueGrid] = {}
    V: np.ndarray | None = None
    for j in range(n - 1, i_first - 1, -1):
        jj = j - i_first
        w = observation_weights(x, h, float(ratio[jj]), j, spec)
        after = None
        if V is not None:
            s_after = states_after(j)
            after = (V[:, :s_after], V[:, s_after:])
        A, K = apply_observation(after, ratio[jj] * np.exp(x), j, spec, float(df[jj]), n_states(j), w)
        V = np.concatenate([A, K], axis=1)
        t_prev = float(tau[jj - 1]) if jj > 0 else 0.0
        seg_store = [s for s in store if t_prev - _TIME_TOL <= s < float(tau[jj]) - _TIME_TOL]
        V, kept = _propagate(V, t_prev, float(tau[jj]), x, grid, lv, seg_store)
        ns = n_states(j)
        for s, Vs in kept.items():
            t_s = float(s)
            grids[t_s] = ValueGrid(
                time=t_s,
                note_time=t_s + t_start,
                x=x,
                forward_over_strike=float(np.asarray(market.fwd(t_s), dtype=float)) / strike,
                memory_states=np.arange(ns),
                redemption_leg=Vs[:, :ns],
                coupon_annuity=Vs[:, ns:],
                discount_factor=float(np.asarray(market.df(t_s), dtype=float)) * float(np.exp(-funding_spread * t_s)),
            )

    ns0 = n_states(i_first)
    A0, K0 = V[:, :ns0], V[:, ns0:]
    initial = ValueGrid(
        time=0.0,
        note_time=t_start,
        x=x,
        forward_over_strike=spot / strike,
        memory_states=np.arange(ns0),
        redemption_leg=A0,
        coupon_annuity=K0,
        discount_factor=1.0,
    )
    A_grid, K_grid = A0[:, m0].copy(), K0[:, m0].copy()
    A_val = float(interp_cubic(x, A_grid, x0))
    K_val = float(interp_cubic(x, K_grid, x0))
    return PDEResult(
        A=A_val,
        K=K_val,
        coupon_rate=coupon_rate,
        price=None if coupon_rate is None else A_val + coupon_rate * K_val,
        x=x,
        A_grid=A_grid,
        K_grid=K_grid,
        initial=initial,
        grids=dict(sorted(grids.items())),
        y0=float(y0),
        t_start=t_start,
        strike_spot=strike,
        missed_coupons=m0,
        funding_spread=float(funding_spread),
        obs_times=tau,
        discount_factors=df,
        grid=grid,
        runtime_seconds=time.perf_counter() - t0_clock,
    )


EUROPEAN_KINDS = ("call", "put", "digital_call", "digital_put", "down_in_put")


def european_terminal(kind: str, strike: float, x: np.ndarray, h: float, ratio: float, barrier: float | None = None) -> np.ndarray:
    """Cell average of a European payoff on perf_T = ratio e^x (S_T / S_0).
    down_in_put is (K - perf) 1{perf < barrier} with barrier <= K, observed at T only.
    """
    a, b = x - 0.5 * h, x + 0.5 * h
    xk = _log_level(strike, ratio)
    if kind == "call":
        lo = np.maximum(a, xk)
        return np.where(b > lo, (ratio * (np.exp(b) - np.exp(lo)) - strike * (b - lo)) / h, 0.0)
    if kind == "put":
        hi = np.minimum(b, xk)
        return np.where(hi > a, (strike * (hi - a) - ratio * (np.exp(hi) - np.exp(a))) / h, 0.0)
    if kind == "digital_call":
        return frac_above(x, h, xk)
    if kind == "digital_put":
        return 1.0 - frac_above(x, h, xk)
    if kind == "down_in_put":
        if barrier is None or barrier > strike:
            raise ValueError("down_in_put needs a barrier <= strike")
        xb = _log_level(barrier, ratio)
        return strike * (1.0 - frac_above(x, h, xb)) - ramp_below(x, h, ratio, xb)
    raise ValueError(f"unknown payoff kind {kind!r}; expected one of {EUROPEAN_KINDS}")


def price_european(
    market,
    T: float,
    payoffs: Sequence[tuple],
    grid: PDEGrid = REFERENCE_PDE,
    local_vol: LocalVolFn | None = None,
    y0: float = 1.0,
) -> np.ndarray:
    """Discounted values (DF(T) included) of European payoffs on S_T / spot, per unit of spot.
    `payoffs` are (kind, strike) or (kind, strike, barrier) tuples, strikes in performance units.
    """
    if T <= 0.0:
        raise ValueError("T must be positive")
    lv = market.local_vol if local_vol is None else local_vol
    x, h = grid.nodes(), grid.h
    ratio = float(np.asarray(market.fwd(T), dtype=float)) / float(market.spot)
    V = np.column_stack([european_terminal(p[0], float(p[1]), x, h, ratio, *(p[2:] if len(p) > 2 else ())) for p in payoffs])
    V, _ = _propagate(V, 0.0, float(T), x, grid, lv)
    return float(np.asarray(market.df(T), dtype=float)) * interp_cubic(x, V, np.log(y0))


def spot_profile(result: PDEResult, levels, coupon_rate: float | None = None, h: float = PDE_BUMPS["spot"]) -> dict:
    """Price, delta and gamma at spot levels y = S / spot from one solve, per unit of notional, strike unchanged.
    delta = (V(y (1 + h)) - V(y (1 - h))) / 2, gamma = V(y (1 + h)) - 2 V(y) + V(y (1 - h)): per 1% of the level for h = 0.01.
    """
    y = np.asarray(levels, dtype=float)
    up, mid, dn = (result.price_at(y * f, coupon_rate) for f in (1.0 + h, 1.0, 1.0 - h))
    return {"spot_levels": y.tolist(), "price": mid.tolist(), "delta": ((up - dn) / 2.0).tolist(), "gamma": (up - 2.0 * mid + dn).tolist()}


def greeks_pde(
    market,
    spec: AutocallSpec,
    coupon_rate: float,
    grid: PDEGrid = REFERENCE_PDE,
    bumps: dict = PDE_BUMPS,
    sticky: str = "moneyness",
    funding_spread: float = 0.0,
    base: PDEResult | None = None,
) -> dict:
    """Central finite-difference sensitivities at `coupon_rate`, per unit of notional, as `autocall.analysis.pricer.greeks`:
    delta and gamma per 1% of spot, vega per +1 vol point (refitted), rho and dividend per +10 bp. `base` reuses a solve
    at the reference spot.
    """
    timings: dict[str, float] = {}
    t = time.perf_counter()
    base = base or price_pde(market, spec, grid=grid, coupon_rate=coupon_rate, funding_spread=funding_spread)
    timings["base"] = time.perf_counter() - t
    hs = bumps["spot"]
    up, mid, dn = (float(v) for v in base.price_at(np.array([1.0 + hs, 1.0, 1.0 - hs]), coupon_rate))

    def bumped_value(**kw) -> float:
        return float(price_pde(market.bumped(**kw), spec, grid=grid, coupon_rate=coupon_rate, funding_spread=funding_spread).price)

    def central(name: str, **kw) -> float:
        t1 = time.perf_counter()
        plus = bumped_value(**kw)
        minus = bumped_value(**{k: (-v if isinstance(v, float) else v) for k, v in kw.items()})
        timings[name] = time.perf_counter() - t1
        return (plus - minus) / 2.0

    return {
        "price": mid,
        "delta_per_1pct_spot": (up - dn) / 2.0,
        "gamma_per_1pct_spot_squared": up - 2.0 * mid + dn,
        "vega_per_vol_point": central("vega", vol_shift=float(bumps["vol"])),
        "rho_per_10bp": central("rho", rate_shift=float(bumps["rate"]), sticky=sticky),
        "dividend_per_10bp": central("dividend", div_shift=float(bumps["div"]), sticky=sticky),
        "bumps": dict(bumps),
        "sticky": sticky,
        "coupon_rate": coupon_rate,
        "grid": grid.to_dict(),
        "timings_seconds": timings,
    }
