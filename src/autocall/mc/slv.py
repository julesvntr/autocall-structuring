"""Stochastic local volatility (SLV): leverage calibration by the particle method, and path simulation.

    X_t = ln(S_t / F(t)),  dX = -0.5 L(t, X)^2 V dt + L(t, X) sqrt(V) dW1,
    dV = kappa (1 - V) dt + eta xi sqrt(V) dW2,   d<W1, W2> = rho dt,   V_0 = 1.

- kappa, rho and xi = xi_Heston / sqrt(theta_Heston) come from a Heston fit; eta in [0, 1] scales the vol of vol.
- L(t, x)^2 = sigma_LV(x, t)^2 / E[V_t | X_t = x], so every eta reproduces the vanilla surface (Guyon and Henry-Labordere).
- Same grid, streams and antithetic layout as `simulate_local_vol`: eta = 0 gives the local-vol paths. Outputs S_{t_i} / spot.
- Variance schemes: "qe" (Andersen 2008, with martingale correction) and "full_truncation" (Lord et al. 2010).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple, cast

import numpy as np
from scipy.special import log_ndtr, ndtr, ndtri

from autocall.market.heston import HestonParams
from autocall.market.implied import black76_vega, implied_vol
from autocall.market.localvol import LocalVolTable
from autocall.mc.engine import DEFAULT_BATCH_SIZE, build_time_grid
from autocall.product import mc_estimate

PERP_STREAM_KEY = 0x51F  # spawn-key suffix of the Z_perp stream of each batch (the engine never spawns grandchildren)

SCHEMES = ("qe", "full_truncation")
DEFAULT_SCHEME = "qe"
PSI_C = 1.5  # QE switching level of psi = s^2 / m^2
GAMMA1 = 0.5  # weights of dt (g1 V_n + g2 V_{n+1}) for the integrated variance
GAMMA2 = 0.5

BANDWIDTH_FACTOR = 1.06  # Silverman's rule of thumb: h = 1.06 s N^(-1/5)
BANDWIDTH_RULE = (
    "h_n = 1.06 * sqrt(w_ATM(t_n)) * N^(-1/5) (Silverman's rule of thumb on the scale of the target "
    "local-vol marginal, w_ATM the ATM total implied variance), Gaussian kernel, local-linear regression"
)
N_GRID = 801
GRID_LEFT_SD = 10.0  # binning range [c - 10 s, c + 6 s]: the left tail is the longer one
GRID_RIGHT_SD = 6.0
KERNEL_RADIUS = 4.0
SHRINKAGE = 10.0  # pseudo-count (particles) of the shrinkage to the unconditional mean
M_FLOOR = 1e-8

DIGITAL_TOL = 0.002  # 0.2 percentage point of probability
VOL_TOL = 0.001  # 0.1 vol point
N_SE = 3.0  # a point passes if |error| <= max(tolerance, N_SE x paired standard error)
VANILLA_Z = tuple(float(z) for z in np.round(np.linspace(-4.0, 4.0, 17), 2))  # k = z sigma_ATM(T) sqrt(T)
DIGITAL_STRIKES = (0.6, 0.8, 1.0)  # protection barrier, coupon barrier, autocall trigger (performance units)
PRODUCT_VANILLA_STRIKES = (0.6, 1.0)  # put at the protection barrier, call/put at the initial level (performance units)

# Repricing gate
GATE_V2_RESOLUTION = 3.0  # resolved when standard error <= tolerance / 3
GATE_V2_FAMILY_ALPHA = 0.05  # two-sided family-wise level, Bonferroni over the m resolved points of a run
GATE_V2_COVERAGE = (("digital", 0.6), ("digital", 0.8), ("digital", 1.0), ("vanilla", 0.6), ("vanilla", 1.0))
GATE_V2_RULE = (
    "Repricing gate v2 (pre-registered: written with its unit tests before the first run that uses it, not changed "
    f"after). Tolerances: {100 * DIGITAL_TOL:g} percentage point (digitals), {100 * VOL_TOL:g} vol point (vanillas). "
    f"A point is resolved when its paired Monte Carlo standard error is at most tolerance / {GATE_V2_RESOLUTION:g}; "
    "unresolved points are listed (count, T, strike, in-the-money path count) and neither pass nor fail. A resolved "
    "point fails when |error| > tolerance + z_B x standard error, z_B = N^-1(1 - "
    f"{GATE_V2_FAMILY_ALPHA / 2:g} / m), m the number of resolved points tested in the run (two-sided "
    f"{100 * GATE_V2_FAMILY_ALPHA:g}% family-wise level, Bonferroni). Coverage: at every observation date the "
    "resolved points must include the digitals at 60%, 80% and 100% of the initial level and the out-of-the-money "
    "vanillas at 60% (put) and 100% (call or put, whichever is out of the money); missing coverage fails the run "
    "with reason 'insufficient coverage'. A run passes when no resolved point fails and coverage is met; the band "
    "passes when the run of every eta > 0 passes and eta = 0 equals local vol bit for bit."
)


@dataclass(frozen=True)
class VarianceFactor:
    """Normalised CIR factor: dV = kappa (1 - V) dt + eta xi sqrt(V) dW2, d<W1, W2> = rho dt."""

    kappa: float
    xi: float  # normalised vol of vol
    rho: float

    def __post_init__(self) -> None:
        if self.kappa <= 0.0 or self.xi < 0.0:
            raise ValueError("kappa must be positive and xi non-negative")
        if not -1.0 < self.rho < 1.0:
            raise ValueError("rho must lie in (-1, 1)")

    @classmethod
    def from_heston(cls, p: HestonParams) -> "VarianceFactor":
        """kappa and rho of the Heston fit, xi / sqrt(theta)."""
        return cls(kappa=float(p.kappa), xi=float(p.normalised_xi), rho=float(p.rho))

    def feller_ratio(self, eta: float = 1.0) -> float:
        """2 kappa / (eta xi)^2 (long-run mean 1); below 1 the factor reaches zero."""
        vol = eta * self.xi
        return float("inf") if vol == 0.0 else float(2.0 * self.kappa / vol**2)

    def to_dict(self) -> dict:
        return {"kappa": float(self.kappa), "xi": float(self.xi), "rho": float(self.rho)}


def conditional_mean(
    x: np.ndarray,
    v: np.ndarray,
    k_grid: np.ndarray,
    center: float,
    scale: float,
    bandwidth_factor: float = BANDWIDTH_FACTOR,
    shrinkage: float = SHRINKAGE,
    n_grid: int = N_GRID,
) -> tuple[np.ndarray, dict]:
    """E[v | x] at `k_grid` by binned local-linear Gaussian-kernel regression, shrunk to the mean E[v] in the thin wings.
    Binning range [center - 10 scale, center + 6 scale], bandwidth h = bandwidth_factor * scale * N^(-1/5); m = (S0 m_loc +
    lambda m_bar) / (S0 + lambda), S0 the kernel-weighted count. Flat beyond the range. Returns (m, info).
    """
    n = x.size
    m_bar = float(v.mean())
    if not scale > 0.0 or n < 2:
        return np.full(k_grid.shape, m_bar), {"bandwidth": 0.0, "m_bar": m_bar, "wing_weight_below_half": 0.0, "outside_range": 0.0}
    lo = center - GRID_LEFT_SD * scale
    dx = (GRID_LEFT_SD + GRID_RIGHT_SD) * scale / (n_grid - 1)
    idx = np.rint((x - lo) * (1.0 / dx))
    np.clip(idx, -1.0, float(n_grid), out=idx)
    idx = idx.astype(np.intp) + 1  # bins 0 and n_grid + 1 collect the particles beyond the range
    all_counts = np.bincount(idx, minlength=n_grid + 2)
    counts = all_counts[1:-1].astype(float)
    sums = np.bincount(idx, weights=v, minlength=n_grid + 2)[1:-1]

    h = bandwidth_factor * scale * n ** (-0.2)
    radius = int(np.ceil(KERNEL_RADIUS * h / dx))
    u = np.arange(-radius, radius + 1) * dx / h  # node offsets in bandwidths
    ker = np.exp(-0.5 * u * u)
    s0 = np.correlate(counts, ker, "same")  # sum_i K((x_i - g) / h)
    s1 = np.correlate(counts, u * ker, "same")
    s2 = np.correlate(counts, u * u * ker, "same")
    t0 = np.correlate(sums, ker, "same")
    t1 = np.correlate(sums, u * ker, "same")
    det = s0 * s2 - s1 * s1
    with np.errstate(divide="ignore", invalid="ignore"):
        local_const = np.where(s0 > 0.0, t0 / s0, m_bar)
        local_lin = (s2 * t0 - s1 * t1) / det
        ok = (s0 >= 2.0 * shrinkage) & (det > 1e-6 * s0 * s2)
    m_loc = np.where(ok, local_lin, local_const)
    weight = np.divide(s0, s0 + shrinkage, out=np.zeros_like(s0), where=s0 + shrinkage > 0.0)  # 0 on empty nodes when lambda = 0
    m_nodes = weight * m_loc + (1.0 - weight) * m_bar
    nodes = lo + dx * np.arange(n_grid)
    m = np.interp(k_grid, nodes, m_nodes)
    info = {
        "bandwidth": float(h),
        "m_bar": m_bar,
        "wing_weight_below_half": float(counts[weight < 0.5].sum() / n),
        "outside_range": float((all_counts[0] + all_counts[-1]) / n),
    }
    return m, info


# QE-M step for the normalised variance (long-run mean 1, eps = eta xi, e = exp(-kappa dt)):
#   m = 1 + (V_n - 1) e,  s^2 = V_n eps^2 e (1 - e) / kappa + eps^2 (1 - e)^2 / (2 kappa),  psi = s^2 / m^2,
# the exact conditional mean and variance of V_{n+1}. For psi <= PSI_C, V_{n+1} = a (b + Z_V)^2 with
#   b^2 = 2 / psi - 1 + sqrt(2 / psi) sqrt(2 / psi - 1),  a = m / (1 + b^2).
# Otherwise V_{n+1} = 0 with probability p = (psi - 1) / (psi + 1), else exponential with rate beta = (1 - p) / m,
# sampled by inversion. Both branches match m and s^2.
# Log step with the leverage L frozen over the step:
#   X_{n+1} = X_n + K0 + K1 V_n + K2 V_{n+1} + sqrt(K3 V_n + K4 V_{n+1}) Z_X
# and K0 is replaced by -ln M - (K1 + K3 / 2) V_n, M = E[exp(A V_{n+1}) | V_n], A = K2 + K4 / 2, so that
# exp(X) is a martingale step by step. Where M does not exist (rho > 0 and a large step) ln M is replaced by its
# Gaussian value and the path-steps are counted. Z_V = rho Z1 + sqrt(1 - rho^2) Z_perp drives V, and
# Z_X = sqrt(1 - rho^2) Z1 - rho Z_perp, so the X shock stays close to the local-vol engine's Z1.


class QEVariance(NamedTuple):
    """One QE variance step: V_{n+1}, D = V_{n+1} - m and what the martingale correction needs."""

    v_next: np.ndarray
    d: np.ndarray  # V_{n+1} - m, no cancellation in the quadratic branch
    m: np.ndarray
    s2: np.ndarray
    a: np.ndarray  # quadratic-branch a (garbage where exponential)
    b2: np.ndarray  # quadratic-branch b^2 (garbage where exponential)
    exp_idx: np.ndarray  # indices in the exponential branch
    p: np.ndarray  # exponential-branch p on exp_idx
    beta: np.ndarray  # exponential-branch beta on exp_idx


def qe_step_constants(dt: float, kappa: float, eps: float, rho: float) -> dict[str, float]:
    """Per-step scalars of the QE-M scheme, vol of vol eps > 0: s^2 = c1 V_n + c2, A = alpha L - h2 L^2,
    K2 = A - h4 L^2, and K3 V_n + K4 V_{n+1} = w L^2 (g1 V_n + g2 V_{n+1})."""
    one_minus_e = float(-np.expm1(-kappa * dt))
    e = 1.0 - one_minus_e
    return {
        "e": e,
        "one_minus_e": one_minus_e,
        "c1": eps * eps * e * one_minus_e / kappa,
        "c2": eps * eps * one_minus_e * one_minus_e / (2.0 * kappa),
        "alpha": rho * (1.0 + kappa * GAMMA2 * dt) / eps,
        "h2": 0.5 * GAMMA2 * dt * rho * rho,
        "h4": 0.5 * GAMMA2 * dt * (1.0 - rho * rho),
        "w": dt * (1.0 - rho * rho),
    }


def qe_variance_step(v: np.ndarray, z_v: np.ndarray, c: dict[str, float]) -> QEVariance:
    """QE draw of V_{n+1} given V_n = v >= 0 and the normal z_v."""
    m = v * c["e"]
    m += c["one_minus_e"]
    s2 = v * c["c1"]
    s2 += c["c2"]
    psi = s2 / (m * m)
    with np.errstate(invalid="ignore", divide="ignore"):  # psi > 2 gives NaN in the quadratic branch: overwritten below
        inv = 2.0 / psi
        b2 = inv - 1.0
        b2 *= inv
        np.sqrt(b2, out=b2)
        b2 += inv
        b2 -= 1.0
        b = np.sqrt(b2)
        a = m / (1.0 + b2)
        v_next = b + z_v
        v_next *= v_next
        v_next *= a  # a (b + Z)^2 >= 0
        d = 2.0 * b
        d += z_v
        d *= z_v
        d -= 1.0
        d *= a  # a (2 b Z + Z^2 - 1) = V_{n+1} - m
    exp_idx = np.flatnonzero(psi > PSI_C)
    if exp_idx.size:
        pe, me = psi[exp_idx], m[exp_idx]
        p = (pe - 1.0) / (pe + 1.0)
        beta = (1.0 - p) / me
        ve = np.log1p(-p)
        ve -= log_ndtr(-z_v[exp_idx])  # ln((1 - p) / (1 - U)), 1 - U = N(-Z)
        ve /= beta
        np.maximum(ve, 0.0, out=ve)  # U <= p: the atom at zero
        v_next[exp_idx] = ve
        d[exp_idx] = ve - me
    else:
        p = beta = np.empty(0)
    return QEVariance(v_next, d, m, s2, a, b2, exp_idx, p, beta)


def qe_log_increment(v: np.ndarray, q: QEVariance, lev: np.ndarray, z_x: np.ndarray, c: dict[str, float]) -> tuple[np.ndarray, int]:
    """X_{n+1} - X_n of the QE-M scheme with leverage `lev` frozen over the step; returns (increment, fallback count).

    Centered form of the log step: X_n - (K3 V_n + K4 m) / 2 + K2 D - Lambda + sqrt(K3 V_n + K4 V_{n+1}) Z_X,
    with D = V_{n+1} - m and Lambda = ln E[exp(A D) | V_n]. In the quadratic branch
    Lambda = 2 u^2 b^2 / (1 - 2 u) - (u + log1p(-2 u) / 2), u = A a, which stays accurate as eta -> 0.
    """
    L2 = lev * lev
    A = lev * c["alpha"]
    A -= c["h2"] * L2
    u = A * q.a
    with np.errstate(invalid="ignore", divide="ignore"):
        den = 1.0 - 2.0 * u
        lam = u * u
        lam *= q.b2
        lam *= 2.0
        lam /= den
        lam -= u + 0.5 * np.log1p(-2.0 * u)
    bad = den <= 0.0
    ex = q.exp_idx
    if ex.size:
        bad[ex] = False
        Ae = A[ex]
        gap = q.beta - Ae
        ok = gap > 0.0
        with np.errstate(invalid="ignore", divide="ignore"):
            lam_e = np.log(q.p + (1.0 - q.p) * q.beta / gap) - Ae * q.m[ex]
        lam[ex] = lam_e
        bad[ex[~ok]] = True
    n_bad = int(np.count_nonzero(bad))
    if n_bad:  # correction undefined (rho > 0 and a large step): Gaussian value of ln E[exp(A D)]
        lam[bad] = 0.5 * A[bad] ** 2 * q.s2[bad]
    K2 = A
    K2 -= c["h4"] * L2
    dx = K2 * q.d
    dx -= lam
    wL2 = L2 * c["w"]
    var = v * GAMMA1
    var += GAMMA2 * q.v_next
    var *= wL2  # K3 V_n + K4 V_{n+1}
    drift = v * GAMMA1
    drift += GAMMA2 * q.m
    drift *= wL2
    drift *= -0.5  # -(K3 V_n + K4 m) / 2
    dx += drift
    np.sqrt(var, out=var)
    var *= z_x
    dx += var
    return dx, n_bad


def _streams(seed, n_base: int, batch_size: int, antithetic: bool, with_perp: bool):
    """Per-batch generators of Z1 (those of simulate_local_vol) and of Z_perp, with their row ranges."""
    if batch_size < 2:
        raise ValueError("batch_size must be >= 2")
    per_batch = max(1, batch_size // 2) if antithetic else batch_size
    n_batches = -(-n_base // per_batch)
    children = np.random.SeedSequence(seed).spawn(n_batches)
    bounds = [(j * per_batch, min((j + 1) * per_batch, n_base)) for j in range(n_batches)]
    g1 = [np.random.Generator(np.random.PCG64(c)) for c in children]
    g2 = []
    if with_perp:
        g2 = [
            np.random.Generator(np.random.PCG64(np.random.SeedSequence(c.entropy, spawn_key=tuple(c.spawn_key) + (PERP_STREAM_KEY,))))
            for c in children
        ]
    return bounds, g1, g2


def _check_scheme(scheme: str) -> str:
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
    return scheme


def _simulate(
    leverage,
    factor: VarianceFactor,
    eta: float,
    v_init: float,
    fwd,
    spot: float,
    obs_times,
    n_paths: int,
    steps_per_year: int,
    seed,
    antithetic: bool,
    y0: float,
    batch_size: int,
    hook: Callable[[int, float, np.ndarray, np.ndarray], Any] | None = None,
    return_variance: bool = False,
    vol_cap: float | None = None,
    stats: dict | None = None,
    scheme: str = DEFAULT_SCHEME,
):
    """Paths of the SLV dynamics; `hook(n, t, x, v) -> L(x)` replaces `leverage(x, t)` when given (calibration).
    `stats` receives `vol_cap_binding` and, under QE, `qe_exponential_branch` and `martingale_correction_fallback`,
    all counted in path-steps.
    """
    _check_scheme(scheme)
    obs = np.asarray(obs_times, dtype=float)
    grid, obs_idx = build_time_grid(obs, steps_per_year)  # validates obs_times
    if spot <= 0.0 or y0 <= 0.0:
        raise ValueError("spot and y0 must be positive")
    if not eta >= 0.0:
        raise ValueError("eta must be non-negative")
    if v_init <= 0.0:
        raise ValueError("the initial variance factor must be positive")
    if n_paths < 1 or (antithetic and n_paths % 2):
        raise ValueError("n_paths must be >= 1 (and even with antithetic sampling)")
    n_base = n_paths // 2 if antithetic else n_paths
    f = np.broadcast_to(np.asarray(fwd(obs), dtype=float), obs.shape)
    if not np.all(np.isfinite(f)) or np.any(f <= 0.0):
        raise ValueError("fwd must return positive finite forwards")
    ratio = f / spot

    vol_v = float(eta) * factor.xi
    stochastic = vol_v > 0.0
    const_v = not stochastic and v_init == 1.0  # V stays exactly 1: the local-vol scheme, bit for bit
    qe = scheme == "qe" and not const_v
    bounds, g1, g2 = _streams(seed, n_base, batch_size, antithetic, stochastic)

    n_obs, n_steps = obs.size, grid.size - 1
    slot = np.full(grid.size, -1, dtype=np.int64)
    slot[obs_idx] = np.arange(n_obs)
    dt = np.diff(grid)
    sqrt_dt = np.sqrt(dt)
    t_start = grid[:-1].tolist()
    kappa, rho = factor.kappa, factor.rho
    rho_bar = float(np.sqrt(1.0 - rho * rho))
    capped = n_exp = n_fallback = 0
    cap2 = None if vol_cap is None else float(vol_cap) ** 2
    cap1 = 0.0 if vol_cap is None else float(vol_cap)  # used only when cap2 is not None
    consts: dict[float, dict[str, float]] = {}

    x = np.full(n_paths, float(np.log(y0)))
    v = np.full(n_paths, float(v_init))
    z1 = np.empty(n_paths)
    z2 = np.empty(n_paths) if stochastic else np.empty(0)
    vp = v
    out = np.empty((n_paths, n_obs))
    var_out = np.empty((n_paths, n_obs)) if return_variance else None
    for n in range(n_steps):
        for (lo, hi), g in zip(bounds, g1):
            g.standard_normal(out=z1[lo:hi])
        if antithetic:
            np.negative(z1[:n_base], out=z1[n_base:])
        if stochastic:
            for (lo, hi), g in zip(bounds, g2):
                g.standard_normal(out=z2[lo:hi])
            if antithetic:
                np.negative(z2[:n_base], out=z2[n_base:])
        t = t_start[n]
        if const_v:
            lev = hook(n, t, x, v) if hook is not None else leverage(x, t)
            sig = np.broadcast_to(np.asarray(lev, dtype=float), x.shape)
        elif qe:
            lev = hook(n, t, x, v) if hook is not None else leverage(x, t)
            lev_arr = np.array(lev, dtype=float)  # own copy: the cap writes into it
            if lev_arr.ndim == 0:
                lev_arr = np.full(n_paths, float(lev_arr))
            if cap2 is not None:
                sig2 = lev_arr * lev_arr
                sig2 *= v
                over = np.flatnonzero(sig2 > cap2)
                if over.size:
                    capped += int(over.size)
                    lev_arr[over] *= cap1 / np.sqrt(sig2[over])  # L sqrt(V_n) = vol_cap on those paths
            dtn = float(dt[n])
            if stochastic:
                c = consts.get(dtn)
                if c is None:
                    c = consts[dtn] = qe_step_constants(dtn, kappa, vol_v, rho)
                z_v = z1 * rho
                z_v += rho_bar * z2
                z_x = z1 * rho_bar
                z_x -= rho * z2
                q = qe_variance_step(v, z_v, c)
                dx, bad = qe_log_increment(v, q, lev_arr, z_x, c)
                n_exp += int(q.exp_idx.size)
                n_fallback += bad
                x += dx
                v = q.v_next
            else:  # zero vol of vol, V_0 != 1: V follows its ODE exactly, X its log-normal step on Z1
                e = float(np.exp(-kappa * dtn))
                v_next = v * e
                v_next += 1.0 - e
                var = v * GAMMA1
                var += GAMMA2 * v_next
                var *= lev_arr * lev_arr
                var *= dtn
                x += -0.5 * var + np.sqrt(var) * z1
                v = v_next
            sig = None
        else:
            vp = np.maximum(v, 0.0)
            sq = np.sqrt(vp)
            lev = hook(n, t, x, vp) if hook is not None else leverage(x, t)
            sig = np.asarray(lev, dtype=float) * sq
            if vol_cap is not None:
                capped += int(np.count_nonzero(sig > vol_cap))
                np.minimum(sig, vol_cap, out=sig)
        if sig is not None:
            # X: the log-Euler step of simulate_local_vol, operation for operation
            step = sig * (-0.5 * dt[n])
            step += sqrt_dt[n] * z1
            step *= sig
            x += step
            if not const_v:  # V: full-truncation Euler, coefficients at V+ of the start of the step
                dv = 1.0 - vp
                dv *= kappa * dt[n]
                if stochastic:
                    w = rho * z1
                    w += rho_bar * z2
                    w *= vol_v * sqrt_dt[n]
                    w *= sq
                    dv += w
                v += dv
        s = slot[n + 1]
        if s >= 0:
            y = np.exp(x)
            y *= ratio[s]
            out[:, s] = y
            if var_out is not None:
                var_out[:, s] = np.maximum(v, 0.0)
    if stats is not None:
        stats["vol_cap_binding"] = capped
        stats["scheme"] = scheme
        if qe:
            stats["qe_exponential_branch"] = n_exp
            stats["martingale_correction_fallback"] = n_fallback
    if not np.isfinite(out).all():
        raise FloatingPointError("non-finite performance: check the leverage function")
    return (out, var_out) if return_variance else out


@dataclass
class Leverage:
    """Calibrated leverage L(t, k) on a (t, k) grid, with the `LocalVolTable` conventions; callable like a local vol."""

    table: LocalVolTable
    eta: float
    factor: VarianceFactor
    vol_cap: float | None
    n_particles: int
    seed: int
    steps_per_year: int
    antithetic: bool
    batch_size: int
    bandwidths: np.ndarray = field(repr=False)  # per Euler step
    diagnostics: dict = field(default_factory=dict)
    particle_perf: np.ndarray | None = field(default=None, repr=False)
    scheme: str = DEFAULT_SCHEME

    def __call__(self, k, t: float) -> np.ndarray:
        return self.table(k, t)

    def summary(self) -> dict:
        return {
            "eta": float(self.eta),
            "factor": self.factor.to_dict(),
            "feller_ratio_of_factor": self.factor.feller_ratio(self.eta),
            "vol_cap": None if self.vol_cap is None else float(self.vol_cap),
            "n_particles": int(self.n_particles),
            "seed": int(self.seed),
            "steps_per_year": int(self.steps_per_year),
            "antithetic": bool(self.antithetic),
            "batch_size": int(self.batch_size),
            "variance_scheme": self.scheme,
            "bandwidth_rule": BANDWIDTH_RULE,
            "shrinkage_pseudo_count": SHRINKAGE,
            **self.diagnostics,
        }


def calibrate_leverage(
    market,
    heston: HestonParams,
    eta: float,
    n_particles: int,
    seed: int,
    obs_times,
    steps_per_year: int,
    antithetic: bool = True,
    batch_size: int = DEFAULT_BATCH_SIZE,
    bandwidth_factor: float = BANDWIDTH_FACTOR,
    shrinkage: float = SHRINKAGE,
    vol_cap: float | None = None,
    return_paths: bool = False,
    scheme: str = DEFAULT_SCHEME,
) -> Leverage:
    """Particle-method leverage of the SLV, variance factor of `heston` and mixing fraction `eta` (eta = 0: the local vol).
    Rows sit at the start of each Euler step of `build_time_grid(obs_times, steps_per_year)`. `vol_cap` None is the
    market's local-vol cap (`float("inf")` for none); `scheme` must be the one used to price.
    """
    _check_scheme(scheme)
    if not 0.0 <= eta:
        raise ValueError("eta must be non-negative")
    factor = VarianceFactor.from_heston(heston)
    lv_model = market.local_vol_model
    lv_table = lv_model.table if lv_model.table is not None else lv_model.tabulate()
    k_grid = lv_table.k_grid
    cap = float(lv_model.settings.cap)
    vol_cap = cap if vol_cap is None else float(vol_cap)
    grid, _ = build_time_grid(obs_times, steps_per_year)
    n_steps = grid.size - 1
    values = np.zeros((n_steps + 1, k_grid.size))
    table = LocalVolTable(k_grid, grid.copy(), values)  # filled row by row; read at t_n after row n is set
    bandwidths = np.zeros(n_steps)
    stochastic = eta * factor.xi > 0.0
    stats = {"wing": 0.0, "outside": 0.0, "cap_rows": 0, "m_bar_min": 1.0, "m_bar_max": 1.0}

    def hook(n: int, t: float, x: np.ndarray, vp: np.ndarray) -> np.ndarray:
        sigma_row = lv_table.row(t)[0]
        if stochastic:
            w_atm = float(np.asarray(market.surface.total_variance(np.array([0.0]), t)).ravel()[0]) if t > 0.0 else 0.0
            m, info = conditional_mean(x, vp, k_grid, -0.5 * w_atm, float(np.sqrt(max(w_atm, 0.0))), bandwidth_factor, shrinkage)
            bandwidths[n] = info["bandwidth"]
            stats["wing"] = max(stats["wing"], info["wing_weight_below_half"])
            stats["outside"] = max(stats["outside"], info["outside_range"])
            stats["m_bar_min"] = min(stats["m_bar_min"], info["m_bar"])
            stats["m_bar_max"] = max(stats["m_bar_max"], info["m_bar"])
            row = sigma_row / np.sqrt(np.maximum(m, M_FLOOR))
            if row.max() > cap:
                stats["cap_rows"] += 1
                np.minimum(row, cap, out=row)
        else:
            row = sigma_row  # E[V | X] = 1 exactly: the local-vol row, unchanged
        values[n] = row
        if n == n_steps - 1:
            values[n + 1] = row
        return table(x, t)

    sim_stats: dict = {}
    perf = cast(np.ndarray, _simulate(
        None, factor, eta, 1.0, market.fwd, market.spot, obs_times, n_particles, steps_per_year, seed, antithetic, 1.0, batch_size,
        hook, False, vol_cap if stochastic else None, sim_stats, scheme,
    ))
    path_steps = n_particles * n_steps
    diagnostics = {
        "n_steps": int(n_steps),
        "bandwidth_over_scale": float(bandwidth_factor * n_particles ** (-0.2)) if stochastic else 0.0,
        "bandwidth_min": float(bandwidths[1:].min()) if stochastic and n_steps > 1 else 0.0,
        "bandwidth_max": float(bandwidths.max()) if stochastic else 0.0,
        "leverage_cap": cap,
        "leverage_cap_binding_rows": int(stats["cap_rows"]),
        "share_of_particles_in_thin_wings_max": float(stats["wing"]),
        "share_of_particles_outside_binning_range_max": float(stats["outside"]),
        "mean_variance_factor_min": float(stats["m_bar_min"]),
        "mean_variance_factor_max": float(stats["m_bar_max"]),
        "vol_cap_binding_share_of_path_steps": float(sim_stats.get("vol_cap_binding", 0) / path_steps),
    }
    if "qe_exponential_branch" in sim_stats:
        diagnostics["qe_exponential_branch_share_of_path_steps"] = float(sim_stats["qe_exponential_branch"] / path_steps)
        diagnostics["martingale_correction_fallback_path_steps"] = int(sim_stats["martingale_correction_fallback"])
    return Leverage(
        table=LocalVolTable(k_grid, grid.copy(), values),  # fresh row cache
        eta=float(eta),
        factor=factor,
        vol_cap=vol_cap if stochastic else None,
        n_particles=int(n_particles),
        seed=int(seed),
        steps_per_year=int(steps_per_year),
        antithetic=bool(antithetic),
        batch_size=int(batch_size),
        bandwidths=bandwidths,
        diagnostics=diagnostics,
        particle_perf=perf if return_paths else None,
        scheme=scheme,
    )


def simulate_slv(
    leverage,
    factor: VarianceFactor,
    eta: float,
    fwd,
    spot: float,
    obs_times,
    n_paths: int,
    steps_per_year: int,
    seed: int = 0,
    antithetic: bool = True,
    y0: float = 1.0,
    batch_size: int = DEFAULT_BATCH_SIZE,
    return_variance: bool = False,
    vol_cap: float | None = None,
    scheme: str | None = None,
):
    """SLV paths `perf` (n_paths, n_obs), plus V at the observation dates with `return_variance`.
    A `Leverage` needs the `eta`, `factor` and scheme it was calibrated with (`vol_cap` None: its own cap); another
    local-vol callable has no cap. Keep (seed, n_paths, batch_size) fixed across eta for common random numbers.
    """
    if isinstance(leverage, Leverage):
        if leverage.eta != float(eta) or leverage.factor != factor:
            raise ValueError(f"leverage calibrated for eta={leverage.eta}, {leverage.factor}; simulated with eta={eta}, {factor}")
        if scheme is not None and scheme != leverage.scheme:
            raise ValueError(f"leverage calibrated with the {leverage.scheme!r} scheme; simulated with {scheme!r}")
        scheme = leverage.scheme
        if vol_cap is None:
            vol_cap = leverage.vol_cap
    scheme = _check_scheme(DEFAULT_SCHEME if scheme is None else scheme)
    return _simulate(
        leverage, factor, eta, 1.0, fwd, spot, obs_times, n_paths, steps_per_year, seed, antithetic, y0, batch_size, None, return_variance, vol_cap,
        None, scheme,
    )


def simulate_heston(
    params: HestonParams,
    fwd,
    spot: float,
    obs_times,
    n_paths: int,
    steps_per_year: int,
    seed: int = 0,
    antithetic: bool = True,
    batch_size: int = DEFAULT_BATCH_SIZE,
    return_variance: bool = False,
    scheme: str = DEFAULT_SCHEME,
    stats: dict | None = None,
):
    """Pure Heston paths (no leverage, no cap) with the SLV schemes and streams: V = v / theta, L = sqrt(theta).
    With `return_variance` the second output is v = theta V at the observation dates.
    """
    factor = VarianceFactor.from_heston(params)
    level = float(np.sqrt(params.theta))

    def flat(k, t):
        return level

    res = _simulate(
        flat, factor, 1.0, params.v0 / params.theta, fwd, spot, obs_times, n_paths, steps_per_year, seed, antithetic, 1.0, batch_size, None,
        return_variance, None, stats, scheme,
    )
    if return_variance:
        perf, var = cast(tuple[np.ndarray, np.ndarray], res)
        return perf, var * params.theta
    return res


# Repricing checks


def _passes(error: float, stderr: float, tol: float) -> bool:
    return bool(np.isfinite(error) and abs(error) <= max(tol, N_SE * stderr))


def surface_digital_probability(market, K: float, T: float) -> float:
    """P(S_T / S_0 >= K) implied by the surface: N(d2) - F n(d1) sqrt(T) dsigma/dK (Black-76 with skew, undiscounted)."""
    F = float(market.fwd(T)) / market.spot
    k = float(np.log(K / F))
    w, w_k, _, _ = market.surface.derivatives(np.array([k]), T)
    sigma = float(np.sqrt(w[0] / T))
    dsig_dK = float(w_k[0]) / (2.0 * sigma * T) / K
    s = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * s * s) / s
    return float(ndtr(d1 - s) - F * np.exp(-0.5 * d1 * d1) / np.sqrt(2.0 * np.pi) * np.sqrt(T) * dsig_dK)


def digital_check(perf: np.ndarray, perf_ref: np.ndarray, obs_times, strikes=DIGITAL_STRIKES, antithetic: bool = True, market=None) -> list[dict]:
    """P(perf_i >= K) under `perf` against `perf_ref` (same Z1, paired standard error), per date and strike.
    Errors in percentage points; `n_paths_in_the_money` is the smaller of the two counts. `market` adds the surface
    probability and both errors against it.
    """
    rows = []
    for i, T in enumerate(np.asarray(obs_times, dtype=float)):
        for K in strikes:
            a = (perf[:, i] >= K).astype(float)
            b = (perf_ref[:, i] >= K).astype(float)
            pa, sa = mc_estimate(a, antithetic)
            pb, _ = mc_estimate(b, antithetic)
            d, sd = mc_estimate(a - b, antithetic)
            row = {
                "T": float(T),
                "strike": float(K),
                "probability": float(pa),
                "probability_stderr": float(sa),
                "reference_probability": float(pb),
                "error_pct_points": float(100.0 * d),
                "stderr_pct_points": float(100.0 * sd),
                "n_paths_in_the_money": int(min(np.count_nonzero(a), np.count_nonzero(b))),
                "resolved": bool(sd <= 0.5 * DIGITAL_TOL),
                "passed": _passes(d, sd, DIGITAL_TOL),
            }
            if market is not None:
                ps = surface_digital_probability(market, float(K), float(T))
                row.update(
                    surface_probability=ps,
                    error_vs_surface_pct_points=float(100.0 * (pa - ps)),
                    reference_error_vs_surface_pct_points=float(100.0 * (pb - ps)),
                    stderr_vs_surface_pct_points=float(100.0 * sa),
                )
            rows.append(row)
    return rows


def _vanilla_row(ya: np.ndarray, yb: np.ndarray, K: float, k: float, T: float, iv_surf: float, antithetic: bool) -> dict:
    """One out-of-the-money vanilla point on Y = perf / F (put for k < 0, call for k >= 0): vols, paired error and SE."""
    call = k >= 0.0
    pa_path = np.maximum(ya - K, 0.0) if call else np.maximum(K - ya, 0.0)
    pb_path = np.maximum(yb - K, 0.0) if call else np.maximum(K - yb, 0.0)
    pa, _ = mc_estimate(pa_path, antithetic)
    pb, _ = mc_estimate(pb_path, antithetic)
    n_itm = int(min(np.count_nonzero(pa_path), np.count_nonzero(pb_path)))
    _, sd = mc_estimate(pa_path - pb_path, antithetic)
    iv_a = float(implied_vol(pa, 1.0, K, T, 1.0, call))
    iv_b = float(implied_vol(pb, 1.0, K, T, 1.0, call))
    err = se = None
    passed, resolved = None, False
    if np.isfinite(iv_a) and np.isfinite(iv_b):
        vega = float(black76_vega(1.0, K, T, iv_b, 1.0))
        e, s = iv_a - iv_b, sd / vega
        err, se = float(100.0 * e), float(100.0 * s)
        passed = _passes(e, s, VOL_TOL)
        resolved = bool(s <= 0.5 * VOL_TOL)
    return {
        "kind": "call" if call else "put",
        "iv": iv_a if np.isfinite(iv_a) else None,
        "reference_iv": iv_b if np.isfinite(iv_b) else None,
        "surface_iv": float(iv_surf),
        "error_vol_points": err,
        "stderr_vol_points": se,
        "error_vs_surface_vol_points": float(100.0 * (iv_a - float(iv_surf))) if np.isfinite(iv_a) else None,
        "reference_error_vs_surface_vol_points": float(100.0 * (iv_b - float(iv_surf))) if np.isfinite(iv_b) else None,
        "resolved": resolved,
        "n_paths_in_the_money": n_itm,
        "passed": passed,
    }


def vanilla_check(perf: np.ndarray, perf_ref: np.ndarray, market, obs_times, antithetic: bool = True, z_grid=VANILLA_Z) -> list[dict]:
    """OTM vanilla implied vols under `perf` against `perf_ref`, strikes k = z sigma_ATM(T) sqrt(T) for z in `z_grid`.
    Undiscounted, per unit of forward. Error in vol points, iv(perf) - iv(perf_ref), with a delta-method paired standard
    error (price error over vega), None where a price has no implied vol; far out of the money few paths pay and the
    error is unreliable.
    """
    rows = []
    z_arr = np.asarray(z_grid, dtype=float)
    for i, T in enumerate(np.asarray(obs_times, dtype=float)):
        F = float(market.fwd(T)) / market.spot
        sigma_atm = float(np.asarray(market.surface.implied_vol(np.array([0.0]), T)).ravel()[0])
        ya, yb = perf[:, i] / F, perf_ref[:, i] / F
        iv_surface = np.atleast_1d(np.asarray(market.surface.implied_vol(z_arr * sigma_atm * np.sqrt(T), T), dtype=float))
        for z, iv_surf in zip(z_arr, iv_surface):
            k = float(z) * sigma_atm * float(np.sqrt(T))
            K = float(np.exp(k))
            row = _vanilla_row(ya, yb, K, k, float(T), float(iv_surf), antithetic)
            rows.append({"T": float(T), "z": float(z), "k": k, **row})
    return rows


def strike_vanilla_check(
    perf: np.ndarray, perf_ref: np.ndarray, market, obs_times, strikes=PRODUCT_VANILLA_STRIKES, antithetic: bool = True
) -> list[dict]:
    """Out-of-the-money vanillas at fixed strikes in performance units (K / S_0), per date; as `vanilla_check`.

    The strike per unit of forward is K S_0 / F(T), k its log and z = k / (sigma_ATM(T) sqrt(T)).
    """
    rows = []
    for i, T in enumerate(np.asarray(obs_times, dtype=float)):
        F = float(market.fwd(T)) / market.spot
        sigma_atm = float(np.asarray(market.surface.implied_vol(np.array([0.0]), T)).ravel()[0])
        ya, yb = perf[:, i] / F, perf_ref[:, i] / F
        for level in strikes:
            K = float(level) / F
            k = float(np.log(K))
            iv_surf = float(np.asarray(market.surface.implied_vol(np.array([k]), T), dtype=float).ravel()[0])
            row = _vanilla_row(ya, yb, K, k, float(T), iv_surf, antithetic)
            rows.append({"T": float(T), "strike": float(level), "z": k / (sigma_atm * float(np.sqrt(T))), "k": k, **row})
    return rows


def summarize_checks(digital_rows: list[dict], vanilla_rows: list[dict]) -> dict:
    """Worst errors per observation date and the pass flag of `digital_check` / `vanilla_check` rows.
    A point passes if |error| <= max(tolerance, 3 x paired standard error) and is resolved when its standard error is
    at most half the tolerance; a vanilla point without an implied vol fails.
    """
    dates = sorted({r["T"] for r in digital_rows} | {r["T"] for r in vanilla_rows})
    digital, vanilla = [], []
    for T in dates:
        d = [r for r in digital_rows if r["T"] == T]
        if d:
            w = max(d, key=lambda r: abs(r["error_pct_points"]))
            digital.append(
                {
                    "T": T,
                    "max_abs_error_pct_points": abs(w["error_pct_points"]),
                    "error_pct_points": w["error_pct_points"],
                    "stderr_pct_points": w["stderr_pct_points"],
                    "strike": w["strike"],
                    "n_points": len(d),
                    "n_failed": sum(1 for r in d if not r["passed"]),
                    "n_failed_unresolved": sum(1 for r in d if not r["passed"] and not r["resolved"]),
                    "passed": all(r["passed"] for r in d),
                }
            )
        v = [r for r in vanilla_rows if r["T"] == T]
        if v:
            measured = [r for r in v if r["error_vol_points"] is not None]
            resolved = [r for r in measured if r["resolved"]]
            w = max(measured, key=lambda r: abs(r["error_vol_points"])) if measured else None
            wr = max(resolved, key=lambda r: abs(r["error_vol_points"])) if resolved else None
            vanilla.append(
                {
                    "T": T,
                    "max_abs_error_vol_points": abs(w["error_vol_points"]) if w else None,
                    "error_vol_points": w["error_vol_points"] if w else None,
                    "stderr_vol_points": w["stderr_vol_points"] if w else None,
                    "z": w["z"] if w else None,
                    "max_abs_error_vol_points_resolved": abs(wr["error_vol_points"]) if wr else None,
                    "z_resolved": wr["z"] if wr else None,
                    "resolved_z_range": [min(r["z"] for r in resolved), max(r["z"] for r in resolved)] if resolved else None,
                    "n_points": len(v),
                    "n_resolved": len(resolved),
                    "n_failed": sum(1 for r in v if r["passed"] is not True),
                    "n_failed_unresolved": sum(1 for r in v if r["passed"] is not True and not r["resolved"]),
                    "passed": all(r["passed"] is True for r in v),
                }
            )
    return {
        "digital_max_abs_error_pct_points": digital,
        "vanilla_max_abs_error_vol_points_4sd": vanilla,
        "passed": bool(all(r["passed"] for r in digital) and all(r["passed"] for r in vanilla)),
    }


# Repricing gate


def gate_v2_points(digital_rows: Sequence[dict], vanilla_rows: Sequence[dict], strike_vanilla_rows: Sequence[dict] = ()) -> list[dict]:
    """Rows of `digital_check`, `vanilla_check` and `strike_vanilla_check` as gate points.
    Error, stderr and tolerance in percentage points (digitals) or vol points (vanillas), stderr None without an implied
    vol; strike in performance units, None for the z-grid vanillas.
    """
    pts: list[dict] = []
    for r in digital_rows:
        pts.append(
            {
                "kind": "digital", "group": "digital", "T": float(r["T"]), "strike": float(r["strike"]), "z": None,
                "error": r["error_pct_points"], "stderr": r["stderr_pct_points"], "tolerance": 100.0 * DIGITAL_TOL,
                "units": "percentage points", "n_paths_in_the_money": r.get("n_paths_in_the_money"), "source": "digital_check",
            }
        )
    for source, rows in (("vanilla_check", vanilla_rows), ("strike_vanilla_check", strike_vanilla_rows)):
        for r in rows:
            pts.append(
                {
                    "kind": r["kind"], "group": "vanilla", "T": float(r["T"]),
                    "strike": float(r["strike"]) if r.get("strike") is not None else None, "z": float(r["z"]),
                    "error": r["error_vol_points"], "stderr": r["stderr_vol_points"], "tolerance": 100.0 * VOL_TOL,
                    "units": "vol points", "n_paths_in_the_money": r.get("n_paths_in_the_money"), "source": source,
                }
            )
    return pts


def _is_resolved(p: dict) -> bool:
    se, err = p["stderr"], p["error"]
    return se is not None and err is not None and bool(np.isfinite(se)) and bool(np.isfinite(err)) and se <= p["tolerance"] / GATE_V2_RESOLUTION


def bonferroni_z(m: int, family_alpha: float = GATE_V2_FAMILY_ALPHA) -> float | None:
    """z_B = N^-1(1 - family_alpha / (2 m)); None when m = 0."""
    return float(ndtri(1.0 - 0.5 * family_alpha / m)) if m > 0 else None


def repricing_gate_v2(points: Sequence[dict], obs_times, coverage=GATE_V2_COVERAGE) -> dict:
    """Verdict of `GATE_V2_RULE` on one run's points; `reason` is None when the run passes.
    A point with standard error <= tolerance / 3 fails when |error| > tolerance + z_B x standard error, z_B the Bonferroni
    quantile over the m such points; the product's strikes must be resolved at every observation date.
    """
    resolved = [p for p in points if _is_resolved(p)]
    unresolved = [p for p in points if not _is_resolved(p)]
    m = len(resolved)
    z_b = bonferroni_z(m)
    failing = []
    for p in resolved:
        threshold = p["tolerance"] + (z_b or 0.0) * p["stderr"]
        if abs(p["error"]) > threshold:
            # z_score is error / SE; "z" stays the moneyness of the z-grid vanillas
            failing.append({**p, "threshold": float(threshold), "z_score": float(p["error"] / p["stderr"]) if p["stderr"] > 0.0 else None})
    missing = []
    for T in np.asarray(obs_times, dtype=float):
        for group, level in coverage:
            found = any(p["group"] == group and p["strike"] is not None and abs(p["strike"] - level) <= 1e-12 and abs(p["T"] - T) <= 1e-12 for p in resolved)
            if not found:
                missing.append({"T": float(T), "group": group, "strike": float(level)})
    covered = not missing
    passed = covered and not failing
    reasons = []
    if not covered:
        reasons.append(f"insufficient coverage ({len(missing)} product-strike points not resolved)")
    if failing:
        reasons.append(f"{len(failing)} resolved point(s) beyond tolerance + z_B x standard error")
    keep = ("kind", "T", "strike", "z", "error", "stderr", "units", "n_paths_in_the_money")
    return {
        "rule_text": GATE_V2_RULE,
        "m": m,
        "z_B": z_b,
        "n_points": len(points),
        "n_unresolved": len(unresolved),
        "failing_points": [{k: p[k] for k in (*keep, "threshold", "z_score")} for p in failing],
        "unresolved_points": [{k: p[k] for k in keep} for p in unresolved],
        "coverage": {"met": covered, "missing": missing, "required": [{"group": g, "strike": s} for g, s in coverage]},
        "passed": bool(passed),
        "reason": None if passed else "; ".join(reasons),
    }


def forward_start_vols(perf: np.ndarray, fwd_ratio_1: float, fwd_ratio_2: float, i1: int, i2: int, tau: float, moneyness, antithetic: bool = True) -> list[dict]:
    """Implied vols of forward-start options on R = Y_{t2} / Y_{t1} (Y = S / F, E[R] = 1) struck at m, `tau` = t2 - t1.
    `fwd_ratio_j` = F(t_j) / spot; `i1`, `i2` the columns of the two dates. OTM side, undiscounted Black-76 on F = 1,
    K = m; delta-method standard error, None where the price has no implied vol.
    """
    r = (perf[:, i2] / fwd_ratio_2) / (perf[:, i1] / fwd_ratio_1)
    rows = []
    for mny in moneyness:
        call = mny >= 1.0
        pay = np.maximum(r - mny, 0.0) if call else np.maximum(mny - r, 0.0)
        p, se = mc_estimate(pay, antithetic)
        iv = float(implied_vol(p, 1.0, mny, tau, 1.0, call))
        ok = bool(np.isfinite(iv))
        vega = float(black76_vega(1.0, mny, tau, iv, 1.0)) if ok else float("nan")
        rows.append({"moneyness": float(mny), "vol": iv if ok else None, "stderr": float(se / vega) if ok and vega > 0.0 else None})
    return rows
