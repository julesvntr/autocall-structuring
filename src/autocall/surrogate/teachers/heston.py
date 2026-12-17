"""Heston teacher: stochastic volatility with one variance factor common to the three assets (torch, QE-M scheme).

Columns: vol0 = sqrt(v_0), rho (rho_B), rate, div, barrier, vol_inf = sqrt(theta), kappa, nu = xi / sqrt(theta), rho_sv, maturity.

    d ln S_a = (r - q - v / 2) dt + sqrt(v) dW_a,   dv = kappa (theta - v) dt + xi sqrt(v) dW_v,
    dW_a = rho_sv dW_v + sqrt(1 - rho_sv^2) dB_a,   corr(dB_a, dB_b) = rho_B.

Andersen's QE scheme with martingale correction on V = v / theta (`autocall.mc.slv` in torch, flat leverage vol_inf),
one variance path for the three assets; nu = 0 is a regular point. Antithetic: negated normals, own variance path.
"""

from __future__ import annotations

import math
import operator
from typing import NamedTuple

import numpy as np
import torch

from autocall.mc.slv import GAMMA1, GAMMA2, PSI_C
from autocall.surrogate.data import N_ASSETS
from autocall.surrogate.simulate import annual_obs_times, equicorrelate
from autocall.surrogate.teachers.base import BARRIER, CORRELATION_LIMITS, DIV, MATURITY, RATE, Feature, Teacher, bs_columns, correlation_feature
from autocall.surrogate.teachers.bs import SIGMA_FLOOR

HESTON_STEPS_PER_YEAR = 16
PSI_MARGIN = 1e-4  # relative margin below which the exponential branch counts as out of reach
VOL_RANGE = (0.10, 0.45)
KAPPA_RANGE = (0.5, 4.0)
KAPPA_FLOOR = 0.05  # the variance must revert
NU_RANGE = (0.0, 4.0)  # zero is the deterministic variance
RHO_SV_RANGE = (-0.9, 0.0)
RHO_SV_LIMIT = 0.99  # the scheme needs |rho_sv| < 1

# Black-Scholes limit: no vol of vol, no asset-variance correlation. kappa is irrelevant there.
BS_NU = 0.0
BS_RHO_SV = 0.0
BS_KAPPA = 0.5 * (KAPPA_RANGE[0] + KAPPA_RANGE[1])

VOL0 = Feature("vol0", *VOL_RANGE, hard_lo=SIGMA_FLOOR)
RHO_B = correlation_feature("rho")  # residual correlation rho_B, not the asset-asset one
VOL_INF = Feature("vol_inf", *VOL_RANGE, hard_lo=SIGMA_FLOOR)  # positive: the variance is simulated in units of theta
KAPPA = Feature("kappa", *KAPPA_RANGE, hard_lo=KAPPA_FLOOR)
NU = Feature("nu", *NU_RANGE, hard_lo=0.0)
RHO_SV = Feature("rho_sv", *RHO_SV_RANGE, hard_lo=-RHO_SV_LIMIT, hard_hi=RHO_SV_LIMIT)
FEATURES = (VOL0, RHO_B, RATE, DIV, BARRIER, VOL_INF, KAPPA, NU, RHO_SV, MATURITY)

MODEL_COLUMNS = ("vol0", "rho", "rate", "div", "vol_inf", "kappa", "nu", "rho_sv")

_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def asset_correlation(rho, rho_sv):
    """Correlation of the Brownian motions of two assets, rho_sv^2 + (1 - rho_sv^2) rho_B."""
    return rho_sv * rho_sv + (1.0 - rho_sv * rho_sv) * rho


# QE-M step


class QEConstants(NamedTuple):
    """Per-step constants of the QE-M scheme, as in `autocall.mc.slv.qe_step_constants` with the powers of eps taken out.

    s^2 = eps^2 (c1_unit V_n + c2_unit), A = (alpha_eps L - eps h2 L^2) / eps.
    """

    eps: torch.Tensor
    eps_safe: torch.Tensor  # eps, or 1 where eps = 0 (a divisor the exponential branch never reaches then)
    e: torch.Tensor
    one_minus_e: torch.Tensor
    c1_unit: torch.Tensor
    c2_unit: torch.Tensor
    alpha_eps: torch.Tensor
    h2: torch.Tensor
    h4: torch.Tensor
    w: torch.Tensor
    exponential: bool  # False when no point can reach the exponential branch, which is then skipped


class QEVariance(NamedTuple):
    """One QE variance step, scaled as `QEConstants`: d = eps d_unit, s2 = eps^2 s2_unit, a = eps a_unit, a^2 b2 =
    eps^2 ab2_unit, p = 1 - 1 / hp, beta = 1 / (m hp). a_unit, ab2_unit and hp mean nothing outside their branch;
    exponential and hp are None when that branch is ruled out.
    """

    v_next: torch.Tensor
    d_unit: torch.Tensor  # (V_{n+1} - m) / eps
    m: torch.Tensor  # conditional mean of V_{n+1}
    s2_unit: torch.Tensor  # conditional variance of V_{n+1} over eps^2
    exponential: torch.Tensor | None  # bool, psi = s^2 / m^2 > PSI_C
    a_unit: torch.Tensor
    ab2_unit: torch.Tensor
    hp: torch.Tensor | None  # (psi + 1) / 2


def qe_step_constants(dt: float, kappa: torch.Tensor, eps: torch.Tensor, rho: torch.Tensor) -> QEConstants:
    """QE-M step constants for the normalised variance; kappa, eps, rho have one entry per point.
    psi = s^2 / m^2 decreases in V_n from eps^2 / (2 kappa), so the exponential branch is reachable only if
    eps^2 > 2 PSI_C kappa (tested with the margin `PSI_MARGIN`).
    """
    one_minus_e = -torch.expm1(-kappa * dt)
    e = 1.0 - one_minus_e
    rho2 = rho * rho
    return QEConstants(
        eps=eps,
        eps_safe=torch.where(eps > 0.0, eps, torch.ones_like(eps)),
        e=e,
        one_minus_e=one_minus_e,
        c1_unit=e * one_minus_e / kappa,
        c2_unit=one_minus_e * one_minus_e / (2.0 * kappa),
        alpha_eps=rho * (1.0 + kappa * (GAMMA2 * dt)),
        h2=(0.5 * GAMMA2 * dt) * rho2,
        h4=(0.5 * GAMMA2 * dt) * (1.0 - rho2),
        w=dt * (1.0 - rho2),
        exponential=bool((eps * eps > (2.0 * PSI_C * (1.0 - PSI_MARGIN)) * kappa).any()),
    )


def qe_variance_step(v: torch.Tensor, z_v: torch.Tensor, c: QEConstants) -> QEVariance:
    """Andersen's QE draw of V_{n+1} given V_n = v >= 0 and the normal z_v.
    Quadratic (psi <= PSI_C), t = psi / 2: t b^2 = 1 - t + sqrt(1 - t), a = m t / (t + t b^2), V_{n+1} = a (b + Z)^2.
    Exponential, hp = (psi + 1) / 2: V_{n+1} = m hp max(0, -ln(hp N(-Z))), N(-Z) from erfc since log_ndtr is missing on MPS,
    hp N(-Z) floored at the dtype's smallest normal number so that V_{n+1} stays finite.
    """
    m = v * c.e + c.one_minus_e  # exactly 1 at V_n = 1
    s2_unit = c.c1_unit * v + c.c2_unit
    hs = torch.sqrt(0.5 * s2_unit)
    r = c.eps * hs / m
    half_psi = r * r

    g = torch.sqrt(1.0 - torch.clamp(half_psi, max=0.5 * PSI_C))  # the clamp keeps the branch finite where it is not used
    root = torch.sqrt(g * (1.0 + g))
    tb2 = root * root  # squared back so that at eps = 0 the ratio below is exactly 1
    den = half_psi + tb2
    y = root + r * z_v
    v_next = m * (y * y / den)
    hd = hs / den
    d_unit = hd * ((root + y) * z_v - r)  # no cancellation, finite as eps -> 0

    exponential = hp = None
    if c.exponential:
        exponential = half_psi > 0.5 * PSI_C
        hp = half_psi + 0.5
        tail = hp * (0.5 * torch.erfc(z_v * _INV_SQRT2))
        v_exp = m * hp * torch.clamp(-torch.log(torch.clamp(tail, min=torch.finfo(tail.dtype).tiny)), min=0.0)  # zero is the atom U <= p
        v_next = torch.where(exponential, v_exp, v_next)
        d_unit = torch.where(exponential, (v_exp - m) / c.eps_safe, d_unit)
    return QEVariance(v_next, d_unit, m, s2_unit, exponential, r * hd, hd * hd * tb2, hp)


def qe_log_increment(v: torch.Tensor, q: QEVariance, lev: torch.Tensor, z_x: torch.Tensor, c: QEConstants) -> tuple[torch.Tensor, torch.Tensor]:
    """X_{n+1} - X_n of the QE-M scheme with leverage `lev` frozen over the step; z_x is the variance-independent normal,
    assets on the leading axes. Returns (increment, bad): bad flags the path-steps where the martingale correction is
    undefined (rho > 0, large step), which take A^2 s^2 / 2.
    """
    lev2 = lev * lev
    a_eps = lev * c.alpha_eps - c.eps * c.h2 * lev2
    u = a_eps * q.a_unit
    minus_2u = -2.0 * u
    den_u = 1.0 + minus_2u
    lam = (2.0 * a_eps * a_eps) * q.ab2_unit / den_u - (u + 0.5 * torch.log1p(minus_2u))
    defined = den_u  # positive where the correction exists
    if q.exponential is not None and q.hp is not None:
        am = (a_eps / c.eps_safe) * q.m
        gap = 1.0 - am * q.hp
        lam = torch.where(q.exponential, torch.log1p(am / gap) - am, lam)
        defined = torch.where(q.exponential, gap, den_u)
    bad = defined <= 0.0
    lam = torch.where(bad, (0.5 * a_eps * a_eps) * q.s2_unit, lam)

    k2_eps = a_eps - c.eps * c.h4 * lev2
    k3 = (GAMMA1 * c.w) * lev2
    k4 = (GAMMA2 * c.w) * lev2
    mean = k2_eps * q.d_unit - lam + ((-0.5 * k3) * v + (-0.5 * k4) * q.m)
    return mean + torch.sqrt(k3 * v + k4 * q.v_next) * z_x, bad


# Sampler


def sample_log_assets(
    vol0: torch.Tensor,
    rho: torch.Tensor,
    rate: torch.Tensor,
    div: torch.Tensor,
    vol_inf: torch.Tensor,
    kappa: torch.Tensor,
    nu: torch.Tensor,
    rho_sv: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    antithetic: bool = True,
    steps_per_year: int = HESTON_STEPS_PER_YEAR,
    branch_counts: dict | None = None,
) -> torch.Tensor:
    """Log-performances ln(S_a(t_i) / S_a(0)), (3, n_points, n_paths, n_obs), t_i = 1..n_obs years; parameters (n_points,).
    Antithetic: negated normals (n_paths even). `branch_counts` receives "exponential" and "fallback", (n_points,) int64
    path-step counts in the exponential branch and without the exact martingale correction.
    """
    steps = operator.index(steps_per_year)
    if antithetic and n_paths % 2:
        raise ValueError("antithetic sampling needs an even number of paths")
    if steps < 1 or n_obs < 1:
        raise ValueError(f"steps_per_year and n_obs must be at least 1, got {steps} and {n_obs}")
    lo, hi = CORRELATION_LIMITS
    valid = (vol0 >= 0.0) & (vol_inf > 0.0) & (kappa > 0.0) & (nu >= 0.0) & (rho_sv.abs() < 1.0) & (rho >= lo) & (rho <= hi)
    if not bool(valid.all()):
        raise ValueError(f"Heston parameters out of range: need vol0 >= 0, vol_inf > 0, kappa > 0, nu >= 0, |rho_sv| < 1 and rho in [{lo}, {hi}]")
    dtype, device = vol0.dtype, vol0.device
    n_points = vol0.shape[0]
    n_base = n_paths // 2 if antithetic else n_paths
    col = lambda t: t.reshape(n_points, 1)  # noqa: E731

    c = qe_step_constants(1.0 / steps, col(kappa), col(nu), col(rho_sv))
    lev, rho_b = col(vol_inf), col(rho)
    v = ((col(vol0) / lev) ** 2).expand(n_points, n_paths).clone()
    x = torch.zeros((N_ASSETS, n_points, n_paths), dtype=dtype, device=device)
    tally = torch.zeros((2, n_points), dtype=torch.int64, device=device) if branch_counts is not None else None
    annual = []
    for _ in range(n_obs):
        for _ in range(steps):
            z = torch.randn((N_ASSETS + 1, n_points, n_base), generator=generator, dtype=dtype, device=device)
            z_v, z_x = z[0], equicorrelate(z[1:], rho_b)
            if antithetic:
                z_v, z_x = torch.cat([z_v, -z_v], dim=1), torch.cat([z_x, -z_x], dim=2)
            q = qe_variance_step(v, z_v, c)
            dx, bad = qe_log_increment(v, q, lev, z_x, c)
            x = x + dx
            v = q.v_next
            if tally is not None:
                if q.exponential is not None:
                    tally[0] += q.exponential.sum(dim=1)
                tally[1] += bad.sum(dim=1)
        annual.append(x)
    log_perf = torch.stack(annual, dim=-1)
    log_perf += (rate - div).reshape(n_points, 1, 1) * annual_obs_times(n_obs, dtype, device)
    if not bool(torch.isfinite(log_perf).all()):
        raise FloatingPointError("non-finite Heston log-performance: check the parameter rows")
    if branch_counts is not None and tally is not None:
        branch_counts.update(exponential=tally[0].cpu(), fallback=tally[1].cpu())
    return log_perf


def _model_columns(x: torch.Tensor) -> tuple:
    if x.ndim != 2 or x.shape[1] != TEACHER.dim:
        raise ValueError(f"rows must be (n_points, {TEACHER.dim}) in the order {TEACHER.names}, got shape {tuple(x.shape)}")
    return TEACHER.columns(x, *MODEL_COLUMNS)


def sample_assets(
    x: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    antithetic: bool = True,
    *,
    steps_per_year: int = HESTON_STEPS_PER_YEAR,
) -> torch.Tensor:
    """Per-asset performances S_a(t_i) / S_a(0), (3, n_points, n_paths, n_obs), t_i = 1..n_obs years.
    x: (n_points, 10) raw features in `FEATURES` order; second half of the paths from the negated normals (n_paths even).
    """
    perf = sample_log_assets(*_model_columns(x), n_obs=n_obs, n_paths=n_paths, generator=generator, antithetic=antithetic, steps_per_year=steps_per_year).exp_()
    if not bool(torch.isfinite(perf).all()):
        raise FloatingPointError("non-finite Heston performance: a log-performance is above the range of the dtype, check the parameter rows")
    return perf


def sample_worst_of(
    x: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    antithetic: bool = True,
    *,
    steps_per_year: int = HESTON_STEPS_PER_YEAR,
) -> torch.Tensor:
    return sample_assets(x, n_obs, n_paths, generator, antithetic, steps_per_year=steps_per_year).amin(dim=0)


def qe_branch_shares(
    x: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    steps_per_year: int = HESTON_STEPS_PER_YEAR,
    antithetic: bool = True,
) -> dict[str, torch.Tensor]:
    """Shares of path-steps in the exponential branch and in the fallback, (n_points,) float64, on the paths
    `sample_assets` draws from the same generator state; they need nu^2 > 2 PSI_C kappa and rho_sv > 0 respectively.
    """
    branch_counts: dict = {}
    sample_log_assets(*_model_columns(x), n_obs=n_obs, n_paths=n_paths, generator=generator, antithetic=antithetic, steps_per_year=steps_per_year, branch_counts=branch_counts)
    path_steps = n_paths * n_obs * operator.index(steps_per_year)
    return {key: value.double() / path_steps for key, value in branch_counts.items()}


def bs_limit(bs_rows: np.ndarray) -> np.ndarray:
    """Black-Scholes rows -> rows of this teacher: nu = 0, rho_sv = 0, vol0 = vol_inf = sigma (kappa is irrelevant)."""
    cols = bs_columns(bs_rows)
    sigma = cols.pop("sigma")
    return TEACHER.rows(**cols, vol0=sigma, vol_inf=sigma, kappa=BS_KAPPA, nu=BS_NU, rho_sv=BS_RHO_SV)


ASSUMPTIONS = (
    "one variance factor common to the three assets (a market volatility): the three diffusive volatilities are equal at every date, there is no idiosyncratic volatility factor",
    "each asset's Brownian motion is rho_sv times the variance's plus an independent part; the independent parts have one equal pairwise correlation rho, "
    "so the asset-asset correlation is rho_sv^2 + (1 - rho_sv^2) rho",
    "the three assets share the variance parameters, rho_sv and the dividend yield (stylised family)",
    f"Andersen's QE scheme with martingale correction, {HESTON_STEPS_PER_YEAR} steps per year: the forward is exact at every step, the law of the performances carries a discretisation error",
    "flat continuously compounded rate, used for the drift and for the discounting",
)

TEACHER = Teacher(
    name="heston",
    label="Stochastic volatility (Heston)",
    features=FEATURES,
    sampler=sample_worst_of,
    scheme={"kind": "qe", "steps_per_year": HESTON_STEPS_PER_YEAR, "psi_c": PSI_C},
    assumptions=(*ASSUMPTIONS, "no jump: the paths are continuous, the smile comes from the stochastic volatility alone"),
    bs_limit=bs_limit,
)
