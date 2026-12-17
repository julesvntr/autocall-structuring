"""Bates teacher: Heston stochastic volatility plus Merton jumps on dates common to the three assets.

Columns: the Heston ones, then lam, mu_j, sigma_j as in `merton` with their own domains, then maturity.

    ln perf_a(t) = ln perf_a(t; Heston) - lam kappa_J t + sum_{n <= N(t)} J_a,n,
    kappa_J = exp(mu_j + sigma_j^2 / 2) - 1,   J_a,n ~ N(mu_j, sigma_j^2),

N one Poisson process independent of the Brownian motions and the variance; jump sizes at a date have the correlation
of the assets' Brownian motions. Heston paths from `heston.sample_log_assets`, each year's jumps added at the annual
date (Gaussian given their number); the antithetic half reuses the jump counts. lam = 0 gives the Heston paths.
"""

from __future__ import annotations

import numpy as np
import torch

from autocall.surrogate.data import N_ASSETS
from autocall.surrogate.simulate import equicorrelate
from autocall.surrogate.teachers import heston
from autocall.surrogate.teachers.base import MATURITY, Feature, Teacher, jump_compensator, sample_jump_counts
from autocall.surrogate.teachers.heston import HESTON_STEPS_PER_YEAR

LAM_RANGE = (0.0, 1.25)  # jumps per year
MU_J_RANGE = (-0.40, 0.0)
SIGMA_J_RANGE = (0.0, 0.25)

LAM = Feature("lam", *LAM_RANGE, hard_lo=0.0)
MU_J = Feature("mu_j", *MU_J_RANGE)
SIGMA_J = Feature("sigma_j", *SIGMA_J_RANGE, hard_lo=0.0)
JUMP_FEATURES = (LAM, MU_J, SIGMA_J)
FEATURES = (*heston.FEATURES[:-1], *JUMP_FEATURES, MATURITY)

# Black-Scholes limit: Heston without a jump, jump sizes at the middle of their domains.
BS_LAM = 0.0
BS_MU_J = 0.5 * (MU_J.lo + MU_J.hi)
BS_SIGMA_J = 0.5 * (SIGMA_J.lo + SIGMA_J.hi)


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
    x: (n_points, 13) raw features in `FEATURES` order; the antithetic half (n_paths even) reuses the jump counts.
    steps_per_year: QE steps per year of the Heston part.
    """
    if x.ndim != 2 or x.shape[1] != TEACHER.dim:
        raise ValueError(f"rows must be (n_points, {TEACHER.dim}) in the order {TEACHER.names}, got shape {tuple(x.shape)}")
    rho, rho_sv, lam, mu_j, sigma_j = TEACHER.columns(x, "rho", "rho_sv", "lam", "mu_j", "sigma_j")
    # lam kappa_J is zero without a jump, where kappa_J itself may overflow the dtype (0 x inf)
    compensation = torch.where(lam > 0.0, lam * jump_compensator(mu_j, sigma_j), torch.zeros_like(lam))
    if not bool((torch.isfinite(mu_j) & torch.isfinite(sigma_j) & (sigma_j >= 0.0) & torch.isfinite(compensation)).all()):
        raise ValueError("jump sizes out of range: need a finite mu_j, a finite sigma_j >= 0 and a finite compensation lam (exp(mu_j + sigma_j^2 / 2) - 1)")
    log_perf = heston.sample_log_assets(
        *TEACHER.columns(x, *heston.MODEL_COLUMNS), n_obs=n_obs, n_paths=n_paths, generator=generator, antithetic=antithetic, steps_per_year=steps_per_year
    )

    n_points = x.shape[0]
    n_base = n_paths // 2 if antithetic else n_paths
    z = torch.randn((N_ASSETS, n_points, n_base, n_obs), generator=generator, dtype=x.dtype, device=x.device)
    counts = sample_jump_counts(lam, n_base, n_obs, generator)
    col = lambda v: v.reshape(n_points, 1, 1)  # noqa: E731
    mean = counts * col(mu_j) - col(compensation)  # unchanged by Z -> -Z
    shock = torch.sqrt(counts) * col(sigma_j) * equicorrelate(z, col(heston.asset_correlation(rho, rho_sv)))
    jumps = torch.cat([mean + shock, mean - shock], dim=2) if antithetic else mean + shock
    perf = log_perf.add_(torch.cumsum(jumps, dim=-1)).exp_()
    if not bool(torch.isfinite(perf).all()):
        raise FloatingPointError("non-finite Bates performance: a log-performance is above the range of the dtype, check the parameter rows")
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


def bs_limit(bs_rows: np.ndarray) -> np.ndarray:
    """Black-Scholes rows -> rows of this teacher: the Heston limit (`heston.bs_limit`) with lam = 0."""
    cols = dict(zip(heston.TEACHER.names, heston.bs_limit(bs_rows).T))
    return TEACHER.rows(**cols, lam=BS_LAM, mu_j=BS_MU_J, sigma_j=BS_SIGMA_J)


TEACHER = Teacher(
    name="bates",
    label="Stochastic volatility with jumps (Bates)",
    features=FEATURES,
    sampler=sample_worst_of,
    scheme=dict(heston.TEACHER.scheme),
    assumptions=(
        *heston.ASSUMPTIONS,
        "jump dates are common to the three assets: one Poisson process of constant intensity lam, independent of the Brownian motions and of the variance (a crash hits the three stocks on the same day)",
        "log jump sizes are Gaussian, N(mu_j, sigma_j^2), the same law for the three assets, independent from one jump date to the next; across the assets they have the correlation of the "
        "Brownian motions, rho_sv^2 + (1 - rho_sv^2) rho",
        "the jumps of a year are added at the annual observation date, exactly in law: the note is observed once a year and nothing is monitored in between",
    ),
    bs_limit=bs_limit,
)
