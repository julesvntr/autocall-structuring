"""Delta-hedge simulation of the note sold by the bank, hedged with index futures at the PDE delta along paths.

- Units: per unit of notional in the engine, EUR per EUR 10m (`risk.NOTIONAL`) in the metrics; P&L positive = bank gains.
  All amounts are present values at the valuation date (strike date).
- Clock: years from the valuation date, t_k = k / 252 in the model worlds; in history the trading dates are mapped
  so the PDE observation times land on the realised ones.
- State: Y = S / F(t), x = ln Y; the note value N(t, x, m) is read on the PDE grids for the memory state m.
- Hedge: Delta_k = N_x / (Y DF(t_k) F(t_k)) index units per unit of notional, FESX at EUR 10 per index point.
- Per-step P&L: e_k = hedge gain + carry_k - (N_{k+1} + DF_{k+1} CF_{k+1} - N_k) - cost_k, N = 0 once the note has ended.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from autocall.analysis.risk import FESX_POINT_VALUE, NOTIONAL
from autocall.pde import REFERENCE_PDE, PDEGrid, price_pde
from autocall.product import AutocallSpec, cashflow_components

TRADING_DAYS_PER_YEAR = 252
# Trading days between rebalancings, counted from the last observation date.
REBALANCING = {"daily": 1, "weekly": 5, "monthly": 21}
# Value grids are stored every 5 trading days and daily over the last 21 before an observation (delta moves fast there).
STORE_EVERY = 5
STORE_DAILY_BEFORE_OBS = 21
BARRIER_BAND = (0.50, 0.70)  # performance band around the 60% protection barrier
_TIME_TOL = 1e-9


@dataclass(frozen=True)
class NoteGrids:
    """Present value of the note on the PDE x grid at the store times, per memory state.

    `values[s]` is (nx, n_states) at `times[s]` (years): value of the cash flows strictly after that time, x = ln(S / F),
    column m = coupon periods missed. At an observation date it is the value just after it.
    """

    times: np.ndarray
    values: tuple[np.ndarray, ...]
    x: np.ndarray
    obs_times: np.ndarray
    coupon_rate: float
    coupon_solved: bool
    initial_value: float
    redemption_leg: float
    coupon_annuity: float
    grid: PDEGrid
    runtime_seconds: float

    @property
    def x0(self) -> float:
        return float(self.x[0])

    @property
    def h(self) -> float:
        return float(self.x[1] - self.x[0])


def note_grids(
    market,
    spec: AutocallSpec,
    store_times: Sequence[float],
    coupon_rate: float | None = None,
    target_price: float | None = None,
    grid: PDEGrid = REFERENCE_PDE,
    local_vol: Callable[[np.ndarray, float], np.ndarray] | None = None,
) -> NoteGrids:
    """One `price_pde` solve with the value grids at `store_times` (years).

    The coupon is `coupon_rate`, or the one that makes the note worth `target_price` (the price is affine in the coupon).
    `local_vol` overrides `market.local_vol`.
    """
    if (coupon_rate is None) == (target_price is None):
        raise ValueError("give exactly one of coupon_rate and target_price")
    store = sorted({float(t) for t in store_times})
    res = price_pde(market, spec, grid=grid, store_times=store, local_vol=local_vol)
    c = res.coupon_for_target(float(target_price)) if coupon_rate is None else float(coupon_rate)
    times = np.array(sorted(res.grids), dtype=float)
    values = tuple(res.grids[t].redemption_leg + c * res.grids[t].coupon_annuity for t in times)
    return NoteGrids(
        times=times,
        values=values,
        x=res.x,
        obs_times=np.asarray(res.obs_times, dtype=float),
        coupon_rate=c,
        coupon_solved=coupon_rate is None,
        initial_value=float(res.A + c * res.K),
        redemption_leg=float(res.A),
        coupon_annuity=float(res.K),
        grid=grid,
        runtime_seconds=float(res.runtime_seconds),
    )


def model_store_times(
    spec: AutocallSpec,
    steps_per_year: int = TRADING_DAYS_PER_YEAR,
    every: int = STORE_EVERY,
    daily_before_obs: int = STORE_DAILY_BEFORE_OBS,
) -> list[float]:
    """Store times (years): every `every` steps from each observation date and every step of the last `daily_before_obs`
    steps before it; the last observation is excluded."""
    steps: set[int] = set()
    per_obs = int(round(steps_per_year / spec.obs_per_year))
    if abs(per_obs * spec.obs_per_year - steps_per_year) > 0:
        raise ValueError("steps_per_year must be a multiple of obs_per_year")
    for i in range(spec.n_obs):
        lo, hi = i * per_obs, (i + 1) * per_obs
        steps.update(range(lo, hi, every))
        steps.update(range(max(lo, hi - daily_before_obs), hi))
    return [k / steps_per_year for k in sorted(steps)]


def _interval(t: np.ndarray | float, obs_times: np.ndarray) -> np.ndarray:
    """Number of observation times at or before t (a grid stored at an observation time holds the value after it)."""
    return np.searchsorted(obs_times, np.asarray(t, dtype=float) + _TIME_TOL, side="right")


def time_brackets(grids: NoteGrids, times: np.ndarray, strict: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each time: store indices (a, b) bracketing it inside its observation interval, and the weight of b.

    Times at or after the last observation get a = b = -1. A time with no store time on one side inside its interval
    raises ValueError when `strict`, else gets a = b = -2.
    """
    times = np.asarray(times, dtype=float)
    st = grids.times
    st_int = _interval(st, grids.obs_times)
    t_int = _interval(times, grids.obs_times)
    a = np.full(times.size, -1, dtype=np.int64)
    b = np.full(times.size, -1, dtype=np.int64)
    w = np.zeros(times.size)
    last = grids.obs_times[-1]
    for k, (t, j) in enumerate(zip(times, t_int)):
        if t >= last - _TIME_TOL:
            continue
        cand = np.flatnonzero(st_int == j)
        left = cand[st[cand] <= t + _TIME_TOL]
        right = cand[st[cand] >= t - _TIME_TOL]
        if left.size == 0 or right.size == 0:
            if strict:
                raise ValueError(f"t = {t:.6f} is not bracketed by stored grids inside its observation interval")
            a[k] = b[k] = -2
            continue
        ia, ib = int(left[-1]), int(right[0])
        a[k], b[k] = ia, ib
        if ib != ia:
            w[k] = (t - st[ia]) / (st[ib] - st[ia])
    return a, b, w


def stencil(values: np.ndarray, x0: float, h: float, xq: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Value and first and second x-derivatives at `xq` of column `cols[p]` of `values` (nx, n_states), by the cubic
    Lagrange stencil on the 4 nearest nodes. Outside the grid the value is extended linearly in Y = e^x from the edge."""
    nx = values.shape[0]
    lo, hi = x0 + h, x0 + (nx - 2) * h
    xq = np.asarray(xq, dtype=float)
    xc = np.clip(xq, lo, hi)
    u = (xc - x0) / h
    j = np.clip(np.floor(u).astype(np.intp), 1, nx - 3)
    s = u - j
    f_m, f_0, f_1, f_2 = (values[j + o, cols] for o in (-1, 0, 1, 2))
    v = (-s * (s - 1.0) * (s - 2.0) / 6.0) * f_m + ((s + 1.0) * (s - 1.0) * (s - 2.0) / 2.0) * f_0
    v += (-(s + 1.0) * s * (s - 2.0) / 2.0) * f_1 + ((s + 1.0) * s * (s - 1.0) / 6.0) * f_2
    s2 = s * s
    dv = (-(3.0 * s2 - 6.0 * s + 2.0) / 6.0 * f_m + (3.0 * s2 - 4.0 * s - 1.0) / 2.0 * f_0 - (3.0 * s2 - 2.0 * s - 2.0) / 2.0 * f_1 + (3.0 * s2 - 1.0) / 6.0 * f_2) / h
    d2v = (-(s - 1.0) * f_m + (3.0 * s - 2.0) * f_0 - (3.0 * s - 1.0) * f_1 + s * f_2) / (h * h)
    out = xq != xc
    if out.any():
        ye, yq = np.exp(xc[out]), np.exp(xq[out])
        slope = dv[out] / ye
        v[out] = v[out] + slope * (yq - ye)
        dv[out] = slope * yq
        d2v[out] = slope * yq  # N linear in Y: N_xx = N_x
    return v, dv, d2v


def evaluate(grids: NoteGrids, a: int, b: int, w: float, xq: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(N, N_x, N_xx) at one bracketed time, linear in t between the two stored grids."""
    v, dv, d2v = stencil(grids.values[a], grids.x0, grids.h, xq, cols)
    if b != a and w > 0.0:
        v2, dv2, d2v2 = stencil(grids.values[b], grids.x0, grids.h, xq, cols)
        v, dv, d2v = (1.0 - w) * v + w * v2, (1.0 - w) * dv + w * dv2, (1.0 - w) * d2v + w * d2v2
    return v, dv, d2v


def memory_after(coupon_units: np.ndarray, spec: AutocallSpec) -> np.ndarray:
    """Coupon periods missed after each observation (n_paths, n_obs): consecutive observations without coupon up to and
    including i, read from `coupon_units`; 0 everywhere without memory."""
    units = np.atleast_2d(np.asarray(coupon_units, dtype=float))
    out = np.zeros(units.shape, dtype=np.int64)
    if not spec.memory:
        return out
    run = np.zeros(units.shape[0], dtype=np.int64)
    for i in range(units.shape[1]):
        run = np.where(units[:, i] > 0.0, 0, run + 1)
        out[:, i] = run
    return out


# Hedge engine


@dataclass
class HedgeRun:
    """Path-wise output of `simulate_hedge`, per unit of notional, present values at the valuation date.

    Dicts are keyed by rebalancing name; `pnl_direct` is `pnl` recomputed from the cash flows. `step_sq_region`: squared
    step P&L from the last observation year with S_k / S_0 in `region`. `contracts_traded` includes set-up and unwind.
    `realised_variance` is the sum of squared daily log returns, not annualised."""

    names: tuple[str, ...]
    pnl: dict[str, np.ndarray]
    pnl_direct: dict[str, np.ndarray]
    step_sq: dict[str, np.ndarray]
    step_sq_region: dict[str, np.ndarray]
    step_sq_by_year: dict[str, np.ndarray]
    contracts_traded: dict[str, np.ndarray]
    costs: dict[str, np.ndarray]
    carry: dict[str, np.ndarray]
    gamma_theta: np.ndarray
    theory_sum: np.ndarray
    realised_variance: np.ndarray
    life_years: np.ndarray
    end_obs: np.ndarray
    final_perf: np.ndarray
    initial_value: float
    initial_delta: np.ndarray
    region_steps: np.ndarray
    recorded_contracts: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))


def rebalancing_schedule(n_steps: int, obs_steps: np.ndarray, every: int) -> np.ndarray:
    """(n_steps + 1,) True on step 0, on every observation step, and every `every` steps after the last of these."""
    if every < 1:
        raise ValueError("every must be >= 1")
    reb = np.zeros(n_steps + 1, dtype=bool)
    obs = {int(s) for s in obs_steps}
    last = 0
    for k in range(n_steps + 1):
        if k == 0 or k in obs:
            last = k
            reb[k] = True
        elif (k - last) % every == 0:
            reb[k] = True
    return reb


def simulate_hedge(
    grids: NoteGrids,
    spec: AutocallSpec,
    times: np.ndarray,
    y: np.ndarray,
    fwd: np.ndarray,
    df: np.ndarray,
    strike_spot: float,
    rebalancing: dict[str, int] = REBALANCING,
    vol: Callable[[np.ndarray, float], np.ndarray] | None = None,
    dividends: np.ndarray | None = None,
    cost_per_contract: float = 0.0,
    notional: float = NOTIONAL,
    point_value: float = FESX_POINT_VALUE,
    region: tuple[float, float] = BARRIER_BAND,
    record_steps: Sequence[int] = (),
) -> HedgeRun:
    """Delta-hedge the short note along `y` (Y = S / F(t), shape (n_paths, n_steps + 1)) on `times`.

    `fwd`, `df`: F(t_k) in index points and DF(t_k) on the same grid. `vol(x, t)` feeds gamma-theta and the theory term
    (zero when None); `dividends` (n_steps,) are realised points for the carry (None: carry 0)."""
    times = np.asarray(times, dtype=float)
    y = np.atleast_2d(np.asarray(y, dtype=float))
    fwd, df = np.asarray(fwd, dtype=float), np.asarray(df, dtype=float)
    n_paths, n_cols = y.shape
    n_steps = n_cols - 1
    if times.shape != (n_cols,) or fwd.shape != (n_cols,) or df.shape != (n_cols,):
        raise ValueError("times, fwd and df need one value per column of y")
    if abs(times[0]) > _TIME_TOL:
        raise ValueError("times[0] must be 0 (the valuation date)")
    if grids.obs_times.size != spec.n_obs:
        raise ValueError("simulate_hedge values a new note: every observation of spec must lie ahead")
    n_in = int(np.sum(grids.obs_times <= times[-1] + _TIME_TOL))
    if n_in == 0:
        raise ValueError("no observation date inside `times`")
    obs_steps = np.searchsorted(times, grids.obs_times[:n_in] - _TIME_TOL)
    if obs_steps.max() >= n_cols or not np.allclose(times[obs_steps], grids.obs_times[:n_in], rtol=0.0, atol=1e-9):
        raise ValueError("every observation time up to times[-1] must be a point of `times`")
    if dividends is not None and np.asarray(dividends).shape != (n_steps,):
        raise ValueError("dividends need one value per step")
    a_idx, b_idx, w_idx = time_brackets(grids, times, strict=False)
    obs_of_step = {int(s): i for i, s in enumerate(obs_steps)}
    names = tuple(rebalancing)
    reb = {f: rebalancing_schedule(n_steps, obs_steps, every) for f, every in rebalancing.items()}
    region_start = float(grids.obs_times[-2]) if grids.obs_times.size > 1 else 0.0
    record_steps = [int(k) for k in record_steps]
    recorded = np.full((n_paths, len(record_steps)), np.nan)
    record_col = {k: j for j, k in enumerate(record_steps)}

    perf_obs = y[:, obs_steps] * fwd[obs_steps] / strike_spot
    if n_in < spec.n_obs:  # padded with the last performance; a path still alive there raises below
        perf_obs = np.concatenate([perf_obs, np.repeat(perf_obs[:, -1:], spec.n_obs - n_in, axis=1)], axis=1)
    comps = cashflow_components(perf_obs, spec)
    if np.any(comps.end_obs >= n_in):
        raise ValueError("a path is still alive at the last time: pass its observation dates up to its end")
    cf = comps.cashflows(spec, grids.coupon_rate)
    m_after = memory_after(comps.coupon_units, spec)
    end_obs = comps.end_obs

    def contracts(delta: np.ndarray) -> np.ndarray:
        return notional * delta / point_value

    def brackets(k: int) -> tuple[int, int, float]:
        if a_idx[k] < 0:
            raise ValueError(f"t = {times[k]:.6f}: no stored value grid brackets it inside its observation interval")
        return int(a_idx[k]), int(b_idx[k]), float(w_idx[k])

    x0 = np.log(y[:, 0])
    m = np.zeros(n_paths, dtype=np.int64)
    v, dv, d2v = evaluate(grids, *brackets(0), x0, m)
    initial_value = float(np.mean(v)) if n_paths else float("nan")
    N = v.copy()
    G = d2v - dv
    delta0 = dv / y[:, 0] / (df[0] * fwd[0])
    if 0 in record_col:
        recorded[:, record_col[0]] = contracts(delta0)
    pos = {f: delta0.copy() for f in names}
    setup = cost_per_contract * np.abs(contracts(delta0)) * df[0]
    pnl = {f: -setup.copy() for f in names}
    pnl_direct = {f: N - setup for f in names}
    zeros = lambda: np.zeros(n_paths)  # noqa: E731
    step_sq = {f: zeros() for f in names}
    step_sq_region = {f: zeros() for f in names}
    step_sq_by_year = {f: np.zeros((n_paths, spec.n_obs)) for f in names}
    traded = {f: np.abs(contracts(delta0)) for f in names}
    costs = {f: setup.copy() for f in names}
    carry_sum = {f: zeros() for f in names}
    gamma_theta, theory, realised = zeros(), zeros(), zeros()
    region_steps = zeros()
    alive = np.ones(n_paths, dtype=bool)
    life = np.zeros(n_paths)

    for k in range(n_steps):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        t0, t1 = float(times[k]), float(times[k + 1])
        dt = t1 - t0
        yk, yk1 = y[idx, k], y[idx, k + 1]
        s_k, s_k1 = yk * fwd[k], yk1 * fwd[k + 1]
        unit_gain = df[k + 1] * fwd[k + 1] * (yk1 - yk)
        i_obs = obs_of_step.get(k + 1)
        if i_obs is not None:
            cf_pv = cf[idx, i_obs] * df[k + 1]
            ends = end_obs[idx] == i_obs
            m_new = m_after[idx, i_obs]
        else:
            cf_pv = np.zeros(idx.size)
            ends = np.zeros(idx.size, dtype=bool)
            m_new = m[idx]
        still = ~ends
        n1, dv1, d2v1 = np.zeros(idx.size), np.zeros(idx.size), np.zeros(idx.size)
        if still.any():
            n1[still], dv1[still], d2v1[still] = evaluate(grids, *brackets(k + 1), np.log(yk1[still]), m_new[still])
        delta1 = np.where(still, dv1 / yk1 / (df[k + 1] * fwd[k + 1]), 0.0)
        if (k + 1) in record_col:
            recorded[idx, record_col[k + 1]] = np.where(still, contracts(delta1), np.nan)
        d_note = n1 + cf_pv - N[idx]
        ret = s_k1 / s_k - 1.0
        sig = np.zeros(idx.size) if vol is None else np.broadcast_to(np.asarray(vol(np.log(yk), t0), dtype=float), idx.shape)
        g_k = G[idx]
        gamma_theta[idx] += -0.5 * g_k * (ret * ret - sig * sig * dt)
        theory[idx] += (g_k * sig * sig) ** 2 * dt
        realised[idx] += np.log(s_k1 / s_k) ** 2
        if dividends is not None:
            model_div = s_k * (df[k] / df[k + 1] - fwd[k + 1] / fwd[k])
            div_gap = df[k + 1] * (float(dividends[k]) - model_div)
        in_region = (t0 >= region_start - _TIME_TOL) & (s_k / strike_spot >= region[0]) & (s_k / strike_spot <= region[1])
        region_steps[idx] += in_region
        year = min(int(_interval(t0, grids.obs_times)), spec.n_obs - 1)
        for f in names:
            held = pos[f][idx]
            gain = held * unit_gain
            carry = held * div_gap if dividends is not None else 0.0
            new = np.where(still, delta1 if reb[f][k + 1] else held, 0.0)
            trade = np.abs(contracts(new - held))
            cost = cost_per_contract * trade * df[k + 1]
            e = gain + carry - d_note - cost
            pnl[f][idx] += e
            pnl_direct[f][idx] += gain + carry - cf_pv - cost
            e2 = e * e
            step_sq[f][idx] += e2
            step_sq_region[f][idx] += np.where(in_region, e2, 0.0)
            step_sq_by_year[f][idx, year] += e2
            traded[f][idx] += trade
            costs[f][idx] += cost
            if dividends is not None:
                carry_sum[f][idx] += carry
            pos[f][idx] = new
        N[idx] = n1
        G[idx] = np.where(still, d2v1 - dv1, 0.0)
        m[idx] = m_new
        life[idx] = t1
        alive[idx[ends]] = False

    rows = np.arange(n_paths)
    return HedgeRun(
        names=names,
        pnl=pnl,
        pnl_direct=pnl_direct,
        step_sq=step_sq,
        step_sq_region=step_sq_region,
        step_sq_by_year=step_sq_by_year,
        contracts_traded=traded,
        costs=costs,
        carry=carry_sum,
        gamma_theta=gamma_theta,
        theory_sum=theory,
        realised_variance=realised,
        life_years=life,
        end_obs=end_obs,
        final_perf=perf_obs[rows, end_obs],
        initial_value=initial_value,
        initial_delta=delta0,
        region_steps=region_steps,
        recorded_contracts=recorded,
    )


# Summaries (EUR per EUR 10m)


def mean_se(values: np.ndarray) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    if v.size < 2:
        return float(v.mean()) if v.size else float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(v.size))


# HAC standard errors (overlapping windows)
HAC_LAGS_MONTHS = 60  # Bartlett bandwidth: the 5-year window, in months between launches


def bartlett_weights(positions: np.ndarray, lags: int) -> np.ndarray:
    """Bartlett weights w_ij = max(0, 1 - |p_i - p_j| / (lags + 1)) on integer positions (months).

    Positive semi-definite on any subset of integer positions, so every variance built on it is >= 0."""
    p = np.asarray(positions, dtype=float)
    if lags < 0:
        raise ValueError("lags must be >= 0")
    return np.clip(1.0 - np.abs(p[:, None] - p[None, :]) / (lags + 1.0), 0.0, None)


def newey_west_mean_se(values: np.ndarray, positions: np.ndarray | None = None, lags: int = HAC_LAGS_MONTHS) -> tuple[float, float]:
    """Mean and its Newey-West (HAC) standard error with Bartlett weights over `lags` positions.

    Var(mean) = (1 / n^2) sum_i sum_j w_ij u_i u_j, u = values - mean, `positions` default 0..n-1. No small-sample
    correction; with lags = 0 it is the variance of the mean with divisor n (not n - 1).
    """
    v = np.asarray(values, dtype=float)
    n = v.size
    if n < 2:
        return (float(v.mean()) if n else float("nan")), float("nan")
    pos = np.arange(n, dtype=float) if positions is None else np.asarray(positions, dtype=float)
    if pos.shape != v.shape:
        raise ValueError("positions and values must have the same length")
    u = v - v.mean()
    var = float(u @ bartlett_weights(pos, lags) @ u) / n**2
    return float(v.mean()), math.sqrt(max(var, 0.0))


def newey_west_ols(y: np.ndarray, x: np.ndarray, positions: np.ndarray | None = None, lags: int = HAC_LAGS_MONTHS) -> dict:
    """OLS of y on [1, x] with Newey-West (HAC) and naive standard errors of slope and intercept.

    HAC: (X'X)^-1 (sum_i sum_j w_ij e_i e_j x_i x_j') (X'X)^-1, no small-sample correction;
    naive: s^2 (X'X)^-1 with s^2 = sum e^2 / (n - 2).
    """
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    n = y.size
    if n < 3 or x.shape != y.shape:
        raise ValueError("newey_west_ols needs at least 3 points and x, y of the same length")
    pos = np.arange(n, dtype=float) if positions is None else np.asarray(positions, dtype=float)
    X = np.column_stack([np.ones(n), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    e = y - X @ beta
    g = X * e[:, None]
    omega = g.T @ bartlett_weights(pos, lags) @ g
    v_hac = xtx_inv @ omega @ xtx_inv
    v_naive = float(e @ e) / (n - 2) * xtx_inv
    return {
        "intercept": float(beta[0]),
        "slope": float(beta[1]),
        "slope_hac_stderr": math.sqrt(max(float(v_hac[1, 1]), 0.0)),
        "slope_naive_stderr": math.sqrt(float(v_naive[1, 1])),
        "intercept_hac_stderr": math.sqrt(max(float(v_hac[0, 0]), 0.0)),
        "lags": int(lags),
    }


def month_positions(dates: Iterable) -> np.ndarray:
    """Calendar months since the first of `dates`: the HAC positions of monthly launches."""
    idx = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    m = idx.year.to_numpy() * 12 + idx.month.to_numpy()
    return (m - m.min()).astype(float)


def subset_mean_se(values: np.ndarray, positions: np.ndarray, lags: int = HAC_LAGS_MONTHS) -> dict:
    """Mean of a subset of the launches with the HAC and the naive standard errors; `stderr` is the larger of the two.

    Within a subset of launches close in time the deviations from its own mean sum to zero and the HAC variance
    collapses towards zero, so even the larger one is a lower bound for a clustered subset."""
    v, p = np.asarray(values, dtype=float), np.asarray(positions, dtype=float)
    if v.size < 2 or p.shape != v.shape:
        raise ValueError("subset_mean_se needs at least 2 values and one position per value")
    mean, naive = mean_se(v)
    hac = newey_west_mean_se(v, p, lags)[1]
    return {"mean": mean, "stderr": max(hac, naive), "hac_stderr": hac, "naive_stderr": naive, "span_months": int(p.max() - p.min())}


def std_se(values: np.ndarray) -> tuple[float, float]:
    """Sample standard deviation and its standard error sqrt((m4 - s^4) / n) / (2 s) (delta method)."""
    v = np.asarray(values, dtype=float)
    s = float(v.std(ddof=1))
    m4 = float(np.mean((v - v.mean()) ** 4))
    return s, (math.sqrt(max(m4 - s**4, 0.0) / v.size) / (2.0 * s) if s > 0.0 else float("nan"))


def quantile_se(values: np.ndarray, p: float) -> tuple[float, float]:
    """Empirical p-quantile and a distribution-free standard error: half the distance between the order statistics
    n p -/+ sqrt(n p (1 - p))."""
    v = np.sort(np.asarray(values, dtype=float))
    n = v.size
    q = float(np.quantile(v, p))
    half = math.sqrt(n * p * (1.0 - p))
    lo = v[int(np.clip(math.floor(n * p - half), 0, n - 1))]
    hi = v[int(np.clip(math.ceil(n * p + half), 0, n - 1))]
    return q, float(0.5 * (hi - lo))


def pnl_summary(pnl_eur: np.ndarray) -> dict:
    mean, se = mean_se(pnl_eur)
    std, std_err = std_se(pnl_eur)
    q05, q05_se = quantile_se(pnl_eur, 0.05)
    q01, q01_se = quantile_se(pnl_eur, 0.01)
    z = mean / se if se > 0.0 else float("nan")
    return {
        "pnl_mean_eur": mean,
        "pnl_mean_stderr": se,
        "pnl_mean_z": z,
        "pnl_mean_within_2se_of_zero": bool(abs(z) <= 2.0),
        "pnl_std_eur": std,
        "pnl_std_stderr": std_err,
        "q05_eur": q05,
        "q05_stderr": q05_se,
        "q01_eur": q01,
        "q01_stderr": q01_se,
        "min_eur": float(np.min(pnl_eur)),
        "max_eur": float(np.max(pnl_eur)),
    }


def by_end_obs(pnl_eur: np.ndarray, end_obs: np.ndarray, final_perf: np.ndarray, spec: AutocallSpec) -> list[dict]:
    """P&L by the observation at which the note ended (1-based, the last is maturity); maturity split by capital loss."""
    rows = []
    n = pnl_eur.size
    groups = [(f"obs_{i + 1}", end_obs == i) for i in range(spec.n_obs)]
    last = end_obs == spec.n_obs - 1
    groups += [("maturity_capital_loss", last & (final_perf < spec.protection_barrier)), ("maturity_no_loss", last & (final_perf >= spec.protection_barrier))]
    for label, mask in groups:
        k = int(mask.sum())
        mean, se = mean_se(pnl_eur[mask]) if k else (None, None)
        std = float(pnl_eur[mask].std(ddof=1)) if k > 1 else None
        rows.append(
            {
                "end": label,
                "end_obs": int(label.split("_")[1]) if label.startswith("obs_") else spec.n_obs,
                "n_paths": k,
                "share": k / n,
                "pnl_mean_eur": mean,
                "pnl_mean_stderr": se if k > 1 else None,
                "pnl_std_eur": std,
            }
        )
    return rows


def ratio_se(num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
    """mean(num) / mean(den) and its delta-method standard error."""
    a, b = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    r = float(a.mean() / b.mean())
    return r, float(np.std(a - r * b, ddof=1) / math.sqrt(a.size) / abs(b.mean()))


def variance_block(run: HedgeRun, name: str, spec: AutocallSpec, region: tuple[float, float] = BARRIER_BAND) -> dict:
    """Share of the squared per-step P&L from the last observation year near the protection barrier."""
    share, se = ratio_se(run.step_sq_region[name], run.step_sq[name])
    by_year = [ratio_se(run.step_sq_by_year[name][:, i], run.step_sq[name]) for i in range(spec.n_obs)]
    var_pnl = float(np.var(run.pnl[name], ddof=1))
    return {
        "share_last_year_near_barrier": share,
        "share_last_year_near_barrier_stderr": se,
        "region": f"steps in the last observation year (t >= {spec.obs_times()[-2]:g}y) with S/S0 in [{region[0]:.0%}, {region[1]:.0%}] at the start of the step",
        "share_of_path_steps_in_region": float(run.region_steps.sum() / max(1.0, np.sum(run.life_years) * TRADING_DAYS_PER_YEAR)),
        "share_by_observation_year": [{"year": i + 1, "share": s, "stderr": e} for i, (s, e) in enumerate(by_year)],
        "sum_of_step_variances_over_pnl_variance": float(np.mean(run.step_sq[name]) / var_pnl) if var_pnl > 0 else None,
        "definition": "share = E[sum of squared per-step P&L over the region] / E[sum over all steps]; the per-step P&L are martingale increments "
        "under the model, so the sum of their variances is the P&L variance (sum_of_step_variances_over_pnl_variance checks it)",
    }


def theory_std(run: HedgeRun, every: int, steps_per_year: int = TRADING_DAYS_PER_YEAR, notional: float = NOTIONAL) -> float:
    """sqrt(0.5 h E[sum (Gamma S^2 sigma^2)^2 dt]) with h = every / steps_per_year, EUR per `notional` (Bertsimas, Kogan and Lo; Toft)."""
    h = every / steps_per_year
    return float(notional * math.sqrt(0.5 * h * float(np.mean(run.theory_sum))))


def frequency_block(run: HedgeRun, name: str, every: int, spec: AutocallSpec, notional: float = NOTIONAL, with_variance: bool = True) -> dict:
    pnl = notional * run.pnl[name]
    out = {"rebalance_every_trading_days": every, **pnl_summary(pnl)}
    th = theory_std(run, every, notional=notional)
    out["theory_std_eur"] = th
    out["std_over_theory"] = out["pnl_std_eur"] / th if th > 0 else None
    out["contracts_traded_mean"], out["contracts_traded_stderr"] = mean_se(run.contracts_traded[name])
    out["costs_mean_eur"], out["costs_stderr"] = mean_se(notional * run.costs[name])
    out["identity_max_abs_error_eur"] = float(np.max(np.abs(notional * (run.pnl[name] - run.pnl_direct[name]))))
    out["by_end_obs"] = by_end_obs(pnl, run.end_obs, run.final_perf, spec)
    if with_variance:
        out["variance"] = variance_block(run, name, spec)
    return out


def paired_difference(a: np.ndarray, b: np.ndarray) -> dict:
    mean, se = mean_se(np.asarray(a) - np.asarray(b))
    return {"value": mean, "paired_stderr": se, "z": mean / se if se > 0 else None}


def variance_difference(a: np.ndarray, b: np.ndarray) -> dict:
    """Var(a) - Var(b) on the same paths with its paired standard error."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    u = (a - a.mean()) ** 2 - (b - b.mean()) ** 2
    mean, se = mean_se(u)
    return {"value": mean, "paired_stderr": se, "z": mean / se if se > 0 else None}


# History (flat-vol proxy market)


@dataclass(frozen=True)
class FlatProxyMarket:
    """Launch-date proxy market as the PDE reads it: spot S, flat vol sigma, F(T) = S exp((r(T) - q) T),
    DF(T) = exp(-r(T) T), r linear in tenor between the observation times and flat outside."""

    spot: float
    sigma: float
    q: float
    rate_times: np.ndarray
    rates: np.ndarray

    def _r(self, T) -> np.ndarray:
        return np.interp(np.asarray(T, dtype=float), self.rate_times, self.rates)

    def df(self, T) -> np.ndarray:
        T = np.asarray(T, dtype=float)
        return np.exp(-self._r(T) * T)

    def fwd(self, T) -> np.ndarray:
        T = np.asarray(T, dtype=float)
        return self.spot * np.exp((self._r(T) - self.q) * T)

    def local_vol(self, k, t: float) -> np.ndarray:
        return np.full_like(np.asarray(k, dtype=float), self.sigma)


def model_time(dates: pd.DatetimeIndex, launch: pd.Timestamp, obs_dates: pd.DatetimeIndex, obs_times: np.ndarray) -> np.ndarray:
    """Model time (years) of each date: piecewise linear in calendar days through (launch, 0) and (obs_dates[i], obs_times[i]),
    so realised observation dates fall on the PDE observation times; linear beyond the last knot."""
    knots_days = np.concatenate([[0.0], (obs_dates - launch).days.to_numpy(dtype=float)])
    knots_t = np.concatenate([[0.0], np.asarray(obs_times, dtype=float)[: len(obs_dates)]])
    if np.any(np.diff(knots_days) <= 0.0):
        raise ValueError("observation dates must follow the launch strictly")
    return np.interp((dates - launch).days.to_numpy(dtype=float), knots_days, knots_t)


def dividend_points_series(closes: pd.Series, gross_return: pd.Series) -> pd.Series:
    """Realised dividend points on each date common to the price and the return index (after the first one).

    Over consecutive common dates a < b: S_b ((GR_b / GR_a) / (S_b / S_a) - 1), in index points of b. The tax basis is
    that of `gross_return` (net of withholding tax up to 2015-12-17, gross after)."""
    common = closes.dropna().index.intersection(gross_return.dropna().index).sort_values()
    s = closes.reindex(common).to_numpy(dtype=float)
    g = gross_return.reindex(common).to_numpy(dtype=float)
    return pd.Series(s[1:] * ((g[1:] / g[:-1]) / (s[1:] / s[:-1]) - 1.0), index=common[1:], name="dividend_points")


def step_dividends(dates: pd.DatetimeIndex, points: pd.Series | None) -> np.ndarray | None:
    """Dividend points over each step (dates[k], dates[k + 1]]: the sum of the `points` booked in it.

    None when `points` does not cover the window (first booking after the second date, or last before the end)."""
    if points is None or len(points) == 0 or len(dates) < 2:
        return None
    if points.index[0] > dates[1] or points.index[-1] < dates[-1]:
        return None
    sel = points[(points.index > dates[0]) & (points.index <= dates[-1])]
    k = np.searchsorted(dates.to_numpy(), sel.index.to_numpy(), side="left") - 1
    out = np.zeros(len(dates) - 1)
    np.add.at(out, k, sel.to_numpy(dtype=float))
    return out


def hedge_launch(
    closes: pd.Series,
    launch: pd.Timestamp,
    proxy: dict,
    spec: AutocallSpec,
    target_price: float,
    dividend_points: pd.Series | None = None,
    grid: PDEGrid = REFERENCE_PDE,
    cost_per_contract: float = 0.0,
    notional: float = NOTIONAL,
) -> dict:
    """Daily delta hedge of the note struck on `launch`, on the realised closes, under the flat-vol proxy.

    `proxy`: the launch's row of the proxy table (sigma, q, r_<t>y); the coupon is solved for `target_price`.
    Without `dividend_points` the dividend gap stays in the residual. Amounts in EUR per `notional`."""
    from autocall.backtest.backtest import observation_positions

    px = closes.sort_index().dropna()
    dates = px.index
    launch = pd.Timestamp(launch)
    pos = observation_positions(dates, pd.DatetimeIndex([launch]), spec)[0]
    if pos[-1] >= len(dates) or launch not in dates:
        raise ValueError(f"{launch.date()}: the launch or its last observation is outside the closes")
    i0 = dates.get_loc(launch)
    s0 = float(px.iloc[i0])
    obs_dates = dates[pos]
    perf = px.to_numpy()[pos] / s0
    comps = cashflow_components(perf[None, :], spec)
    end = int(comps.end_obs[0])
    window = px.iloc[i0 : pos[end] + 1]
    obs_t = spec.obs_times()
    t = model_time(window.index, launch, obs_dates[: end + 1], obs_t)
    rates = np.array([proxy[f"r_{T:g}y"] for T in obs_t], dtype=float)
    market = FlatProxyMarket(spot=s0, sigma=float(proxy["sigma"]), q=float(proxy["q"]), rate_times=obs_t, rates=rates)
    store = [float(v) for v in t[:-1]]
    grids = note_grids(market, spec, store, target_price=target_price, grid=grid, local_vol=market.local_vol)
    fwd, df = market.fwd(t), market.df(t)
    y = (window.to_numpy(dtype=float) / fwd)[None, :]
    divs = step_dividends(window.index, dividend_points)
    run = simulate_hedge(
        grids, spec, t, y, fwd, df, s0, rebalancing={"daily": 1}, vol=market.local_vol, dividends=divs, cost_per_contract=cost_per_contract, notional=notional
    )
    total = notional * float(run.pnl["daily"][0])
    gt = notional * float(run.gamma_theta[0])
    carry = notional * float(run.carry["daily"][0]) if divs is not None else None
    life = float(t[-1])
    realised_vol = math.sqrt(float(run.realised_variance[0]) / life) if life > 0 else float("nan")
    return {
        "launch_date": launch.date().isoformat(),
        "end_date": window.index[-1].date().isoformat(),
        "end_obs": end + 1,
        "life_years": life,
        "final_perf": float(perf[end]),
        "capital_loss": bool(end == spec.n_obs - 1 and perf[end] < spec.protection_barrier),
        "sigma": float(proxy["sigma"]),
        "vol_source": proxy.get("vol_source"),
        "q": float(proxy["q"]),
        "q_source": proxy.get("q_source"),
        "rate_maturity": float(rates[-1]),
        "coupon": grids.coupon_rate,
        "initial_value": grids.initial_value,
        "initial_fesx_contracts": float(notional * run.initial_delta[0] / FESX_POINT_VALUE),
        "pnl_eur": total,
        "gamma_theta_eur": gt,
        "carry_eur": carry,
        "residual_eur": total - gt - (carry or 0.0),
        "identity_error_eur": notional * float(run.pnl["daily"][0] - run.pnl_direct["daily"][0]),
        "contracts_traded": float(run.contracts_traded["daily"][0]),
        "realised_vol": realised_vol,
        "vol_gap_vol_points": 100.0 * (realised_vol - float(proxy["sigma"])),
        "n_hedge_dates": int(len(window)),
        "dividends_realised": divs is not None,
    }


def implied_dividend_yield(market, T: float) -> float:
    """Continuously compounded dividend yield implied by a snapshot's forward and discount curves at T."""
    r = -math.log(float(market.df(T))) / T
    return float(r - math.log(float(market.fwd(T)) / market.spot) / T)


def monthly_launches(proxy: pd.DataFrame) -> pd.DatetimeIndex:
    """First launch of each calendar month among the complete proxy rows."""
    ok = proxy[proxy["complete"]]
    first = ok.groupby([ok.index.year, ok.index.month]).head(1)
    return pd.DatetimeIndex(first.index)


def cut_series(series: pd.Series | pd.DataFrame | None, last_date) -> pd.Series | pd.DataFrame | None:
    if series is None:
        return None
    return series[series.index <= pd.Timestamp(last_date)]
