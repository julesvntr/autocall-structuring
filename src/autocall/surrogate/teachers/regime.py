"""Regime-switching teacher: two market states, calm and crisis, each with its own volatility and correlation.

Columns: sigma, rho (calm), rate, div, barrier, vol_ratio (crisis / calm vol), rho_crisis, crisis_share (stationary share
of months in crisis), crisis_months (mean length of a crisis, in months), maturity.
One monthly two-state Markov chain common to the three assets, started from its stationary law:

    p11 = 1 - 1 / crisis_months,   p01 = crisis_share (1 - p11) / (1 - crisis_share).

Sampled exactly at the annual dates: given c_i crisis months, the year's log-return is Gaussian with variance
((12 - c_i) sigma^2 + c_i (vol_ratio sigma)^2) / 12. Antithetic: (-Z0, -Z1), same chain path.
"""

from __future__ import annotations

import numpy as np
import torch

from autocall.surrogate.data import N_ASSETS
from autocall.surrogate.simulate import annual_obs_times, equicorrelate
from autocall.surrogate.teachers.base import BARRIER, DIV, MATURITY, RATE, Feature, Teacher, bs_columns, correlation_feature

MONTHS_PER_YEAR = 12
SIGMA_RANGE = (0.08, 0.35)
VOL_RATIO_RANGE = (1.0, 3.0)
CRISIS_SHARE_RANGE = (0.02, 0.50)
CRISIS_SHARE_LIMITS = (0.0, 0.55)  # with CRISIS_MONTHS_FLOOR, keeps p01 a probability
CRISIS_MONTHS_RANGE = (1.5, 18.0)
CRISIS_MONTHS_FLOOR = 1.25  # a spell lasts at least one month
BS_VOL_RATIO = 1.0

FEATURES = (
    Feature("sigma", *SIGMA_RANGE, hard_lo=0.0),
    correlation_feature("rho"),
    RATE,
    DIV,
    BARRIER,
    Feature("vol_ratio", *VOL_RATIO_RANGE, hard_lo=BS_VOL_RATIO),
    correlation_feature("rho_crisis"),
    Feature("crisis_share", *CRISIS_SHARE_RANGE, hard_lo=CRISIS_SHARE_LIMITS[0], hard_hi=CRISIS_SHARE_LIMITS[1]),
    Feature("crisis_months", *CRISIS_MONTHS_RANGE, hard_lo=CRISIS_MONTHS_FLOOR),
    MATURITY,
)


def transition_probabilities(crisis_share, crisis_months):
    """(p01, p11) of the monthly chain, from the calm and from the crisis state.
    Torch tensors give tensors of their dtype and device; numbers and numpy arrays give float64 numpy values.
    """
    if not isinstance(crisis_share, torch.Tensor) and not isinstance(crisis_months, torch.Tensor):
        crisis_share, crisis_months = np.asarray(crisis_share, dtype=float), np.asarray(crisis_months, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):  # an invalid point raises below
        p11 = 1.0 - 1.0 / crisis_months
        p01 = crisis_share / (crisis_months * (1.0 - crisis_share))
    valid = (crisis_months >= 1.0) & (crisis_share >= 0.0) & (crisis_share < 1.0) & (p01 <= 1.0)
    if not bool(valid.all()):
        raise ValueError(
            "the regime chain needs crisis_months >= 1, 0 <= crisis_share < 1 and "
            "p01 = crisis_share / (crisis_months (1 - crisis_share)) <= 1 (a crisis share that large cannot be made of spells that short)"
        )
    return p01, p11


# p01 is largest at the corner of the hard limits
MAX_P01 = float(transition_probabilities(CRISIS_SHARE_LIMITS[1], CRISIS_MONTHS_FLOOR)[0])


def sample_crisis_months(crisis_share: torch.Tensor, crisis_months: torch.Tensor, n_base: int, n_obs: int, generator: torch.Generator) -> torch.Tensor:
    """Crisis months in each year, (n_points, n_base, n_obs), whole numbers 0..12; crisis_share, crisis_months (n_points,).
    One monthly chain per point and base path, from the stationary law; the antithetic half reuses the same counts.
    """
    if crisis_share.ndim != 1 or crisis_months.shape != crisis_share.shape:
        raise ValueError(f"crisis_share and crisis_months must both be (n_points,), got shapes {tuple(crisis_share.shape)} and {tuple(crisis_months.shape)}")
    p01, p11 = (p.reshape(-1, 1) for p in transition_probabilities(crisis_share, crisis_months))
    shape = (crisis_share.shape[0], n_base)

    def uniform() -> torch.Tensor:
        return torch.rand(shape, generator=generator, dtype=crisis_share.dtype, device=crisis_share.device)

    in_crisis = uniform() < crisis_share.reshape(-1, 1)
    counts = []
    for _year in range(n_obs):
        count = torch.zeros(shape, dtype=crisis_share.dtype, device=crisis_share.device)
        for _month in range(MONTHS_PER_YEAR):
            in_crisis = uniform() < torch.where(in_crisis, p11, p01)
            count += in_crisis
        counts.append(count)
    return torch.stack(counts, dim=-1)


def _no_scheme_setting(scheme_overrides: dict) -> None:
    if scheme_overrides:
        raise TypeError(f"the regime-switching sampler is exact and takes no scheme setting, got {sorted(scheme_overrides)}")


def sample_assets(
    x: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    antithetic: bool = True,
    **scheme_overrides,
) -> torch.Tensor:
    """Per-asset performances S_a(t_i) / S_a(0), (3, n_points, n_paths, n_obs), t_i = 1..n_obs years.
    x: (n_points, 10) raw features in `FEATURES` order; second half of the paths from (-Z0, -Z1), same chain path (n_paths even).
    """
    _no_scheme_setting(scheme_overrides)
    if x.ndim != 2 or x.shape[1] != TEACHER.dim:
        raise ValueError(f"rows must be (n_points, {TEACHER.dim}) in the order {TEACHER.names}, got shape {tuple(x.shape)}")
    if antithetic and n_paths % 2:
        raise ValueError("antithetic sampling needs an even number of paths")
    if n_obs < 1:
        raise ValueError(f"n_obs must be at least 1, got {n_obs}")
    sigma, rho, rate, div, vol_ratio, rho_crisis, crisis_share, crisis_months = TEACHER.columns(
        x, "sigma", "rho", "rate", "div", "vol_ratio", "rho_crisis", "crisis_share", "crisis_months"
    )
    n_points = x.shape[0]
    n_base = n_paths // 2 if antithetic else n_paths
    z_calm = torch.randn((N_ASSETS, n_points, n_base, n_obs), generator=generator, dtype=x.dtype, device=x.device)
    z_crisis = torch.randn((N_ASSETS, n_points, n_base, n_obs), generator=generator, dtype=x.dtype, device=x.device)
    counts = sample_crisis_months(crisis_share, crisis_months, n_base, n_obs, generator)
    col = lambda v: v.reshape(n_points, 1, 1)  # noqa: E731
    calm, crisis = (MONTHS_PER_YEAR - counts) / MONTHS_PER_YEAR, counts / MONTHS_PER_YEAR  # shares of the year in each state
    sigma_calm, sigma_crisis = col(sigma), col(sigma * vol_ratio)
    convexity = -0.5 * (calm * sigma_calm**2 + crisis * sigma_crisis**2)  # -var_i / 2: unchanged by Z -> -Z
    shock = torch.sqrt(calm) * sigma_calm * equicorrelate(z_calm, col(rho)) + torch.sqrt(crisis) * sigma_crisis * equicorrelate(z_crisis, col(rho_crisis))
    increments = torch.cat([convexity + shock, convexity - shock], dim=2) if antithetic else convexity + shock
    t = annual_obs_times(n_obs, x.dtype, x.device)
    return torch.exp(col(rate - div) * t + torch.cumsum(increments, dim=-1))


def sample_worst_of(
    x: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    antithetic: bool = True,
    **scheme_overrides,
) -> torch.Tensor:
    return sample_assets(x, n_obs, n_paths, generator, antithetic, **scheme_overrides).amin(dim=0)


def _middle(lo: float, hi: float) -> float:
    return 0.5 * (lo + hi)


def bs_limit(bs_rows: np.ndarray) -> np.ndarray:
    """Black-Scholes rows -> rows of this teacher with two identical states (vol_ratio = 1, rho_crisis = rho)."""
    cols = bs_columns(bs_rows)
    return TEACHER.rows(**cols, vol_ratio=BS_VOL_RATIO, rho_crisis=cols["rho"], crisis_share=_middle(*CRISIS_SHARE_RANGE), crisis_months=_middle(*CRISIS_MONTHS_RANGE))


TEACHER = Teacher(
    name="regime",
    label="Regime switching (calm and crisis)",
    features=FEATURES,
    sampler=sample_worst_of,
    scheme={"kind": "exact"},
    assumptions=(
        "two market states, calm and crisis, common to the three assets; the state follows a monthly Markov chain with constant transition probabilities, 12 months a year",
        "the state before the first month is drawn from the stationary law of the chain: the note is not struck knowing the regime",
        "within a month the log-returns are Gaussian with the volatility and the equal pairwise correlation of the state, independent of the chain: no jump on a change of state, no link between the returns and the next state",
        "the states differ by volatility and correlation only: the drift is r - q in both, the risk of a change of regime carries no premium",
        "the three assets share the volatilities, the correlations and the dividend yield (stylised family)",
        "flat continuously compounded rate, used for the drift and for the discounting",
        "exact sampling at the annual observation dates, no time stepping: given the number of crisis months of a year, its log-return is Gaussian",
    ),
    bs_limit=bs_limit,
)
