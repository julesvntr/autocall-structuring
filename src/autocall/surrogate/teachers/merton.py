"""Merton jump-diffusion teacher: Black-Scholes plus crashes that hit the three assets on the same dates.

Columns: sigma, rho (of the Brownian motions and of the jump sizes), rate, div, barrier, lam (per year), mu_j, sigma_j, maturity.

    ln perf_a(t) = (r - q - sigma^2 / 2 - lam kappa_J) t + sigma W_a(t) + sum_{n <= N(t)} J_a,n,
    kappa_J = exp(mu_j + sigma_j^2 / 2) - 1,   J_a,n ~ N(mu_j, sigma_j^2),

N one Poisson process common to the three assets. Sampled exactly at the annual dates (Gaussian given the year's jump
count); the antithetic half uses -Z and the same counts.
"""

from __future__ import annotations

import numpy as np
import torch

from autocall.surrogate.data import N_ASSETS
from autocall.surrogate.simulate import annual_obs_times, equicorrelate
from autocall.surrogate.teachers.base import (
    BARRIER,
    DIV,
    MATURITY,
    RATE,
    Feature,
    Teacher,
    bs_columns,
    correlation_feature,
    jump_compensator,
    sample_jump_counts,
)

SIGMA_RANGE = (0.08, 0.40)
LAM_RANGE = (0.0, 0.5)  # jumps per year
MU_J_RANGE = (-0.80, 0.0)  # crashes only
SIGMA_J_RANGE = (0.0, 0.50)
BS_LAM = 0.0

LAM = Feature("lam", *LAM_RANGE, hard_lo=0.0)
MU_J = Feature("mu_j", *MU_J_RANGE)
SIGMA_J = Feature("sigma_j", *SIGMA_J_RANGE, hard_lo=0.0)
JUMP_FEATURES = (LAM, MU_J, SIGMA_J)

FEATURES = (
    Feature("sigma", *SIGMA_RANGE, hard_lo=0.0),
    correlation_feature("rho"),
    RATE,
    DIV,
    BARRIER,
    *JUMP_FEATURES,
    MATURITY,
)


def _no_scheme_setting(scheme_overrides: dict) -> None:
    if scheme_overrides:
        raise TypeError(f"the Merton sampler is exact and takes no scheme setting, got {sorted(scheme_overrides)}")


def sample_assets(
    x: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    antithetic: bool = True,
    **scheme_overrides,
) -> torch.Tensor:
    """Per-asset performances S_a(t_i) / S_a(0), (3, n_points, n_paths, n_obs), t_i = 1..n_obs years.
    x: (n_points, 9) raw features in `FEATURES` order; second half of the paths from -Z, same jump counts (n_paths even).
    """
    _no_scheme_setting(scheme_overrides)
    if x.ndim != 2 or x.shape[1] != TEACHER.dim:
        raise ValueError(f"rows must be (n_points, {TEACHER.dim}) in the order {TEACHER.names}, got shape {tuple(x.shape)}")
    if antithetic and n_paths % 2:
        raise ValueError("antithetic sampling needs an even number of paths")
    if n_obs < 1:
        raise ValueError(f"n_obs must be at least 1, got {n_obs}")
    sigma, rho, rate, div, lam, mu_j, sigma_j = TEACHER.columns(x, "sigma", "rho", "rate", "div", "lam", "mu_j", "sigma_j")
    # lam kappa_J is zero without a jump, where kappa_J itself may overflow the dtype (0 x inf)
    compensation = torch.where(lam > 0.0, lam * jump_compensator(mu_j, sigma_j), torch.zeros_like(lam))
    if not bool((torch.isfinite(mu_j) & torch.isfinite(sigma_j * sigma_j) & torch.isfinite(compensation)).all()):
        raise ValueError("jump sizes out of range: need a finite mu_j, a finite sigma_j^2 and a finite compensation lam (exp(mu_j + sigma_j^2 / 2) - 1)")
    n_points = x.shape[0]
    n_base = n_paths // 2 if antithetic else n_paths
    z = torch.randn((N_ASSETS, n_points, n_base, n_obs), generator=generator, dtype=x.dtype, device=x.device)
    counts = sample_jump_counts(lam, n_base, n_obs, generator)
    col = lambda v: v.reshape(n_points, 1, 1)  # noqa: E731
    jumps = counts * col(mu_j)  # mean of the year's jumps given their number: unchanged by Z -> -Z
    shock = torch.sqrt(col(sigma) ** 2 + counts * col(sigma_j) ** 2) * equicorrelate(z, col(rho))
    increments = torch.cat([jumps + shock, jumps - shock], dim=2) if antithetic else jumps + shock
    drift = col(rate - div - 0.5 * sigma**2 - compensation)
    t = annual_obs_times(n_obs, x.dtype, x.device)
    perf = torch.exp(drift * t + torch.cumsum(increments, dim=-1))
    if not bool(torch.isfinite(drift).all() & torch.isfinite(perf).all()):  # a drift of minus infinity would pass as zero performances
        raise FloatingPointError("non-finite Merton performance: a drift or a log-performance is not a finite number or is above the range of the dtype, check the parameter rows")
    return perf


def sample_worst_of(
    x: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    antithetic: bool = True,
    **scheme_overrides,
) -> torch.Tensor:
    return sample_assets(x, n_obs, n_paths, generator, antithetic, **scheme_overrides).amin(dim=0)


def _middle(feature: Feature) -> float:
    return 0.5 * (feature.lo + feature.hi)


def bs_limit(bs_rows: np.ndarray) -> np.ndarray:
    """Black-Scholes rows -> rows of this teacher with lam = 0 (mu_j and sigma_j at the middle of their domains)."""
    return TEACHER.rows(**bs_columns(bs_rows), lam=BS_LAM, mu_j=_middle(MU_J), sigma_j=_middle(SIGMA_J))


TEACHER = Teacher(
    name="merton",
    label="Jump-diffusion (Merton)",
    features=FEATURES,
    sampler=sample_worst_of,
    scheme={"kind": "exact"},
    assumptions=(
        "jump dates are common to the three assets: one Poisson process of constant intensity lam, independent of the Brownian motions (a crash hits the three stocks on the same day)",
        "log jump sizes are Gaussian, N(mu_j, sigma_j^2), independent from one jump date to the next; across the assets they have the pairwise correlation rho of the Brownian motions",
        "rho is the correlation of the log-returns given the jump dates; these being common, a mean jump different from zero moves the three assets together on top of it",
        "constant diffusive volatility: no volatility clustering, the smile comes from the jumps alone",
        "the three assets share the volatility, the jump parameters and the dividend yield, with one equal pairwise correlation (stylised family)",
        "flat continuously compounded rate, used for the drift and for the discounting",
        "exact sampling at the annual observation dates, no time stepping: the note is observed once a year and nothing is monitored in between",
    ),
    bs_limit=bs_limit,
)
