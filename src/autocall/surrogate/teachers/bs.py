"""Black-Scholes teacher: the sampler of `autocall.surrogate.simulate` behind the `Teacher` interface.

Columns as in `autocall.surrogate.data.FEATURES`: sigma, rho (equal pairwise correlation),
rate, div, barrier, maturity. perf_a(t_i) = exp((r - q - sigma^2 / 2) t_i + sigma W_a(t_i)),
sampled exactly at the annual dates t_i = 1..T. Domain and hard limits are those of `data.Domain`.
"""

from __future__ import annotations

import numpy as np
import torch

from autocall.surrogate import simulate
from autocall.surrogate.data import N_ASSETS, Domain
from autocall.surrogate.teachers.base import BARRIER, DIV, MATURITY, RATE, Feature, Teacher, bs_columns, correlation_feature

SIGMA_FLOOR = 1e-3
_DOMAIN = Domain()

FEATURES = (
    Feature("sigma", *_DOMAIN.sigma, hard_lo=SIGMA_FLOOR),
    correlation_feature("rho", *_DOMAIN.rho),
    RATE,
    DIV,
    BARRIER,
    MATURITY,
)


def _no_scheme_setting(scheme_overrides: dict) -> None:
    if scheme_overrides:
        raise TypeError(f"the Black-Scholes sampler is exact and takes no scheme setting, got {sorted(scheme_overrides)}")


def sample_assets(
    x: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    antithetic: bool = True,
    **scheme_overrides,
) -> torch.Tensor:
    """Per-asset performances S_a(t_i) / S_a(0), (3, n_points, n_paths, n_obs), t_i = 1..n_obs years.
    x: (n_points, 6) raw features in `FEATURES` order; first half of the paths from Z, second from -Z (n_paths even).
    """
    _no_scheme_setting(scheme_overrides)
    sigma, rho, rate, div = TEACHER.columns(x, "sigma", "rho", "rate", "div")
    return simulate.sample_basket(sigma, rho, rate, div, n_obs, n_paths, generator, N_ASSETS, antithetic)


def sample_worst_of(
    x: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    antithetic: bool = True,
    **scheme_overrides,
) -> torch.Tensor:
    _no_scheme_setting(scheme_overrides)
    sigma, rho, rate, div = TEACHER.columns(x, "sigma", "rho", "rate", "div")
    return simulate.sample_worst_of(sigma, rho, rate, div, n_obs, n_paths, generator, N_ASSETS, antithetic)


def bs_limit(bs_rows: np.ndarray) -> np.ndarray:
    return TEACHER.rows(**bs_columns(bs_rows))


TEACHER = Teacher(
    name="bs",
    label="Black-Scholes",
    features=FEATURES,
    sampler=sample_worst_of,
    scheme={"kind": "exact"},
    assumptions=(
        "constant volatility and Gaussian log-returns: no smile, no jump, no volatility clustering",
        "the three assets share the volatility and the dividend yield, with one equal pairwise correlation (stylised family)",
        "flat continuously compounded rate, used for the drift and for the discounting",
    ),
    bs_limit=bs_limit,
)
