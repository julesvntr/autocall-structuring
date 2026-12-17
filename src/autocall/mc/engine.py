"""Monte Carlo engine: path simulators and note pricing on simulated paths.

- Time in years from the strike date; `obs_times` positive and strictly increasing. `fwd(T)` is vectorised, `fwd(0) = spot`.
- Simulators return performances `S_{t_i} / spot`, the input of `autocall.product`.
- Antithetic layout: first half of the paths from Z, second half from -Z (path j pairs with j + n_paths/2); `n_paths` even.
- Seeds: PCG64 from `SeedSequence(seed)`, one spawned stream per local-vol batch, so the paths depend on
  `(seed, n_paths, batch_size)` but not on `workers`. Bumped Greeks keep all three.
- The Black references at the bottom are discounted and in performance units.
"""

from __future__ import annotations

import operator
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

import numpy as np
from scipy.special import ndtr

from autocall.product import (
    AutocallSpec,
    PriceDecomposition,
    cashflow_components,
    lifetime_stats,
    mc_estimate,
)

LocalVol = Callable[[np.ndarray, float], np.ndarray]  # (k = log Y, t) -> sigma
Forward = Callable[[np.ndarray], np.ndarray]  # T -> F(T)

# Simulated paths per batch (an antithetic pair counts as two). Fixed, since the paths depend on it.
DEFAULT_BATCH_SIZE = 50_000

# Thread count of `simulate_local_vol`: $AUTOCALL_MC_WORKERS when set, else min(4, cpus).
WORKERS_ENV = "AUTOCALL_MC_WORKERS"
DEFAULT_MAX_WORKERS = 4


def _as_obs_times(obs_times) -> np.ndarray:
    t = np.asarray(obs_times, dtype=float)
    if t.ndim != 1 or t.size == 0:
        raise ValueError("obs_times must be a non-empty 1-D array")
    if not np.all(np.isfinite(t)) or t[0] <= 0.0 or np.any(np.diff(t) <= 0.0):
        raise ValueError("obs_times must be finite, positive and strictly increasing")
    return t


def _n_base_paths(n_paths: int, antithetic: bool) -> int:
    """Number of independent normal draws per time step (n_paths / 2 with antithetics)."""
    if n_paths < 1:
        raise ValueError("n_paths must be >= 1")
    if antithetic:
        if n_paths % 2:
            raise ValueError("antithetic sampling needs an even n_paths")
        return n_paths // 2
    return n_paths


def resolve_workers(workers: int | None = None) -> int:
    """Thread count for `simulate_local_vol`: `workers`, else `$AUTOCALL_MC_WORKERS`, else `min(4, os.cpu_count())`.
    Raises ValueError below 1."""
    if workers is None:
        raw = os.environ.get(WORKERS_ENV, "").strip()
        if raw:
            try:
                workers = int(raw)
            except ValueError:
                raise ValueError(f"{WORKERS_ENV} must be an integer, got {raw!r}") from None
        else:
            workers = min(DEFAULT_MAX_WORKERS, os.cpu_count() or 1)
    workers = operator.index(workers)
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    return workers


def _generator(seed) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))


def _forward_ratio(fwd: Forward, obs: np.ndarray, spot: float) -> np.ndarray:
    if spot <= 0.0:
        raise ValueError("spot must be positive")
    f = np.broadcast_to(np.asarray(fwd(obs), dtype=float), obs.shape)
    if not np.all(np.isfinite(f)) or np.any(f <= 0.0):
        raise ValueError("fwd must return positive finite forwards")
    return f / spot


def build_time_grid(obs_times, steps_per_year: int) -> tuple[np.ndarray, np.ndarray]:
    """Euler time grid containing every observation time exactly, `(grid, obs_idx)` with `grid[obs_idx] == obs_times`.

    Each interval (the first starts at 0) is cut into `max(1, ceil(length * steps_per_year))` equal steps.
    """
    obs = _as_obs_times(obs_times)
    if steps_per_year < 1:
        raise ValueError("steps_per_year must be >= 1")
    edges = np.concatenate(([0.0], obs))
    # The 1e-9 absorbs rounding noise such as 1/12 * 12 = 1.0000000000000002.
    n_sub = np.maximum(1, np.ceil(np.diff(edges) * steps_per_year - 1e-9).astype(np.int64))
    pieces = [np.zeros(1)]
    for a, b, n in zip(edges[:-1], edges[1:], n_sub):
        pieces.append(np.linspace(a, b, int(n) + 1)[1:])  # linspace sets the last point to b exactly
    return np.concatenate(pieces), np.cumsum(n_sub)


def simulate_local_vol(
    local_vol: LocalVol,
    fwd: Forward,
    spot: float,
    obs_times,
    n_paths: int,
    steps_per_year: int = 52,
    seed: int = 0,
    antithetic: bool = True,
    y0: float = 1.0,
    batch_size: int = DEFAULT_BATCH_SIZE,
    workers: int | None = None,
) -> np.ndarray:
    """Local-volatility paths, `perf` (n_paths, n_obs); log-Euler on X = ln(S / F(t)), vol read at the step start:

        X_{n+1} = X_n - 0.5 sigma_n^2 dt + sigma_n sqrt(dt) Z,   sigma_n = local_vol(X_n, t_n),

    so S / F stays a martingale; the weak error is O(dt), largest on at-the-money digitals. `local_vol(k, t)` must not
    modify k, must be finite at t = 0 and thread-safe (batches run concurrently). `y0 = 1 + h` bumps the spot with the
    strike at the original fixing (sticky strike).
    """
    obs = _as_obs_times(obs_times)
    if y0 <= 0.0:
        raise ValueError("y0 must be positive")
    if batch_size < 2:
        raise ValueError("batch_size must be >= 2")
    n_workers = resolve_workers(workers)
    n_base = _n_base_paths(n_paths, antithetic)
    ratio = _forward_ratio(fwd, obs, spot)
    grid, obs_idx = build_time_grid(obs, steps_per_year)

    n_obs, n_steps = obs.size, grid.size - 1
    slot = np.full(grid.size, -1, dtype=np.int64)  # grid index -> observation column
    slot[obs_idx] = np.arange(n_obs)
    dt = np.diff(grid)
    sqrt_dt = np.sqrt(dt)
    t_start = grid[:-1].tolist()

    per_batch = max(1, batch_size // 2) if antithetic else batch_size
    n_batches = -(-n_base // per_batch)
    out = np.empty((n_paths, n_obs))
    x_init = float(np.log(y0))

    def _run_batch(j: int, child: np.random.SeedSequence) -> None:
        """Simulate batch j on its own stream into its own rows of `out` (touches no shared state)."""
        rng = np.random.Generator(np.random.PCG64(child))
        lo, hi = j * per_batch, min((j + 1) * per_batch, n_base)
        b = hi - lo
        m = 2 * b if antithetic else b  # state rows: [paths from Z ; paths from -Z]
        x = np.full(m, x_init)
        z_half = np.empty(b)
        z = np.empty(m)
        for n in range(n_steps):
            rng.standard_normal(out=z_half)
            z[:b] = z_half
            if antithetic:
                np.negative(z_half, out=z[b:])
            sig = np.broadcast_to(np.asarray(local_vol(x, t_start[n]), dtype=float), x.shape)
            step = sig * (-0.5 * dt[n])
            step += sqrt_dt[n] * z
            step *= sig
            x += step
            s = slot[n + 1]
            if s >= 0:
                y = np.exp(x)
                y *= ratio[s]
                out[lo:hi, s] = y[:b]
                if antithetic:
                    out[n_base + lo : n_base + hi, s] = y[b:]

    children = np.random.SeedSequence(seed).spawn(n_batches)
    if min(n_workers, n_batches) > 1:
        local_vol(np.zeros(1), t_start[0])  # build a lazily tabulated local vol once, on this thread
        with ThreadPoolExecutor(max_workers=min(n_workers, n_batches)) as pool:
            futures = [pool.submit(_run_batch, j, child) for j, child in enumerate(children)]
            try:
                for future in as_completed(futures):
                    future.result()  # re-raises the first failure as soon as it happens
            except BaseException:  # a failed batch, or Ctrl-C in this thread: do not run the batches still queued
                for future in futures:
                    future.cancel()  # no effect on a batch already running, which finishes its own rows
                raise
    else:
        for j, child in enumerate(children):
            _run_batch(j, child)

    if not np.isfinite(out).all():
        raise FloatingPointError("non-finite performance: check that local_vol returns finite values")
    return out


def simulate_black_scholes(
    sigma: float,
    fwd: Forward,
    spot: float,
    obs_times,
    n_paths: int,
    seed: int = 0,
    antithetic: bool = True,
) -> np.ndarray:
    """Exact log-normal sampling at the observation dates, (n_paths, n_obs), flat `sigma`, any forward curve.

    `perf_i = F(t_i)/spot * exp(-0.5 sigma^2 t_i + sigma W_{t_i})`.
    """
    obs = _as_obs_times(obs_times)
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    n_base = _n_base_paths(n_paths, antithetic)
    ratio = _forward_ratio(fwd, obs, spot)
    z = _generator(seed).standard_normal((n_base, obs.size))
    if antithetic:
        z = np.concatenate([z, -z])
    w = np.cumsum(z * np.sqrt(np.diff(obs, prepend=0.0)), axis=1)
    return np.exp(sigma * w - 0.5 * sigma**2 * obs) * ratio


def _correlation_factor(corr: np.ndarray) -> np.ndarray:
    """Cholesky factor L (L L^T = corr) after validating `corr`; a singular matrix falls back to the eigen-decomposition."""
    n = corr.shape[0]
    if corr.shape != (n, n):
        raise ValueError("corr must be a square matrix")
    if not np.allclose(corr, corr.T, rtol=0.0, atol=1e-12):
        raise ValueError("corr must be symmetric")
    if not np.allclose(np.diag(corr), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("corr must have a unit diagonal")
    eigval, eigvec = np.linalg.eigh(corr)
    if eigval[0] < -1e-10:
        raise ValueError(f"corr is not positive semi-definite (smallest eigenvalue {eigval[0]:.3g})")
    try:
        return np.linalg.cholesky(corr)
    except np.linalg.LinAlgError:
        return eigvec * np.sqrt(np.clip(eigval, 0.0, None))


def simulate_bs_basket(
    sigmas,
    corr,
    rate: float,
    div_yields,
    obs_times,
    n_paths: int,
    seed: int = 0,
    antithetic: bool = True,
) -> np.ndarray:
    """Correlated multi-asset Black-Scholes, `perf_assets` (n_assets, n_paths, n_obs), exact at the observation dates.

    Asset a: `perf = exp((rate - q_a - 0.5 sigma_a^2) t + sigma_a W^a_t)`, flat continuously compounded `rate` and yields `q_a`.
    """
    obs = _as_obs_times(obs_times)
    sig = np.atleast_1d(np.asarray(sigmas, dtype=float))
    q = np.broadcast_to(np.asarray(div_yields, dtype=float), sig.shape)
    corr = np.asarray(corr, dtype=float)
    n_assets = sig.size
    if corr.shape != (n_assets, n_assets):
        raise ValueError(f"corr must be {n_assets}x{n_assets} for {n_assets} assets")
    if np.any(sig <= 0.0):
        raise ValueError("sigmas must be positive")
    chol = _correlation_factor(corr)
    n_base = _n_base_paths(n_paths, antithetic)

    z = _generator(seed).standard_normal((n_base, obs.size, n_assets)) @ chol.T
    if antithetic:
        z = np.concatenate([z, -z])
    w = np.cumsum(z * np.sqrt(np.diff(obs, prepend=0.0))[None, :, None], axis=1)
    drift = (rate - q - 0.5 * sig**2)[None, None, :] * obs[None, :, None]
    perf = np.exp(drift + sig[None, None, :] * w)  # (n_paths, n_obs, n_assets)
    return np.ascontiguousarray(perf.transpose(2, 0, 1))


def price_note(
    perf: np.ndarray,
    spec: AutocallSpec,
    discount_factors: np.ndarray,
    antithetic: bool,
    target_price: float | None = None,
    return_influence: bool = False,
) -> dict:
    """Price of the note on `perf` (n_paths, n_obs, after `worst_of` for a basket), per unit of notional, with its legs.
    With `antithetic=True`, `perf` must be in the antithetic layout (path j paired with j + n_paths/2). With `target_price`,
    `coupon` is the rate that makes the note worth it and `coupon_stderr` its delta-method error; `return_influence=True`
    adds `coupon_influence`, and the error of a coupon difference on the same random numbers is
    `mc_estimate(influence_a - influence_b, antithetic)[1]`.
    """
    df = np.asarray(discount_factors, dtype=float)
    if df.shape != (spec.n_obs,):
        raise ValueError(f"expected {spec.n_obs} discount factors, got shape {df.shape}")
    cf = cashflow_components(perf, spec)
    red = cf.redemption @ df
    ann = (cf.coupon_units @ df) / spec.obs_per_year
    price, price_se = mc_estimate(red + spec.coupon_rate * ann, antithetic)
    red_mean, red_se = mc_estimate(red, antithetic)
    ann_mean, ann_se = mc_estimate(ann, antithetic)

    out = {
        "price": price,
        "stderr": price_se,
        "redemption_leg": red_mean,
        "redemption_leg_stderr": red_se,
        "coupon_annuity": ann_mean,
        "coupon_annuity_stderr": ann_se,
        "coupon_rate": spec.coupon_rate,
        "target_price": target_price,
        "coupon": None,
        "coupon_stderr": None,
        **lifetime_stats(cf.end_obs, spec),
        "n_paths": int(cf.end_obs.size),
        "antithetic": bool(antithetic),
    }
    if target_price is not None:
        if ann_mean <= 0.0:
            raise ValueError("coupon annuity is not positive: the coupon is never paid on these paths")
        coupon = PriceDecomposition(red_mean, ann_mean).coupon_for_price(target_price)
        # c = (target - A) / B: per-path influence dc_p = -[(A_p - A) + c (B_p - B)] / B
        influence = -((red - red_mean) + coupon * (ann - ann_mean)) / ann_mean
        out["coupon"] = coupon
        out["coupon_stderr"] = mc_estimate(influence, antithetic)[1]
        if return_influence:
            out["coupon_influence"] = influence
    elif return_influence:
        raise ValueError("return_influence needs a target_price: the influence is the one of the solved coupon")
    return out


def _black_d(fwd, strike, maturity, sigma) -> tuple[np.ndarray, np.ndarray]:
    args = (np.asarray(a, dtype=float) for a in (fwd, strike, maturity, sigma))
    fwd, strike, maturity, sigma = np.broadcast_arrays(*args)
    sd = sigma * np.sqrt(maturity)
    d1 = (np.log(fwd / strike) + 0.5 * sd**2) / sd
    return d1, d1 - sd


def black_call(fwd, strike, maturity, sigma, df=1.0):
    """Discounted Black call: df * (F N(d1) - K N(d2))."""
    d1, d2 = _black_d(fwd, strike, maturity, sigma)
    return df * (np.asarray(fwd) * ndtr(d1) - np.asarray(strike) * ndtr(d2))


def black_put(fwd, strike, maturity, sigma, df=1.0):
    """Discounted Black put: df * (K N(-d2) - F N(-d1))."""
    d1, d2 = _black_d(fwd, strike, maturity, sigma)
    return df * (np.asarray(strike) * ndtr(-d2) - np.asarray(fwd) * ndtr(-d1))


def black_digital_call(fwd, strike, maturity, sigma, df=1.0):
    """Discounted cash-or-nothing call, pays 1 if S_T > K: df * N(d2)."""
    return df * ndtr(_black_d(fwd, strike, maturity, sigma)[1])


def black_digital_put(fwd, strike, maturity, sigma, df=1.0):
    """Discounted cash-or-nothing put, pays 1 if S_T < K: df * N(-d2)."""
    return df * ndtr(-_black_d(fwd, strike, maturity, sigma)[1])
