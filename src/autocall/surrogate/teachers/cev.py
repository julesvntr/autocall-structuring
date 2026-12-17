"""Local-volatility teacher of CEV form: the volatility rises when the stock falls (torch, log-Euler scheme).

Columns: sigma (local vol at the forward), rho (correlation of the Brownian motions), rate, div, barrier, beta, maturity.

    sigma_loc(X) = clip(sigma exp((beta - 1) clip(X, -W, W)), LOCAL_VOL_FLOOR, LOCAL_VOL_CAP),   X = ln(S / F(t)), W = ln 2,

the CEV form sigma (S / F)^(beta - 1) inside the window, flat outside as `LocalVolTable` beyond its grid. beta < 1 gives
a negative skew. `CEV_STEPS_PER_YEAR` log-Euler steps per year keep S / F a martingale; exact for beta = 1. When beta
differs from 1 the realised covariance is below rho times the realised variance (`realised_moments`).
"""

from __future__ import annotations

import math
import operator

import numpy as np
import torch

from autocall.surrogate.data import N_ASSETS
from autocall.surrogate.simulate import equicorrelate
from autocall.surrogate.teachers.base import BARRIER, DIV, MATURITY, RATE, Feature, Teacher, bs_columns, correlation_feature

LOCAL_VOL_FLOOR = 0.02
LOCAL_VOL_CAP = 2.00
LOG_MONEYNESS_WINDOW = math.log(2.0)  # CEV form between half and double the forward
CEV_STEPS_PER_YEAR = 48
SIGMA_RANGE = (0.10, 0.45)
BETA_RANGE = (-0.75, 1.0)
BS_BETA = 1.0

FEATURES = (
    # sigma is the local volatility at the forward only between the floor and the cap
    Feature("sigma", *SIGMA_RANGE, hard_lo=LOCAL_VOL_FLOOR, hard_hi=LOCAL_VOL_CAP),
    correlation_feature("rho"),
    RATE,
    DIV,
    BARRIER,
    Feature("beta", *BETA_RANGE),
    MATURITY,
)


def local_vol(k, sigma, beta) -> np.ndarray:
    """Local volatility at k = ln(S / F(t)), as a fraction; k, sigma, beta broadcast.
    sigma exp((beta - 1) k) between the floor and the cap for |k| <= W, constant at its edge value beyond.
    """
    k, sigma, beta = (np.asarray(v, dtype=float) for v in (k, sigma, beta))
    inside = np.clip(k, -LOG_MONEYNESS_WINDOW, LOG_MONEYNESS_WINDOW)
    with np.errstate(over="ignore"):  # an extreme elasticity overflows to inf, clipped below
        return np.clip(sigma * np.exp((beta - 1.0) * inside), LOCAL_VOL_FLOOR, LOCAL_VOL_CAP)


def _local_vol(x: torch.Tensor, sigma: torch.Tensor, elasticity: torch.Tensor) -> torch.Tensor:
    """Torch version of `local_vol` at k = x, with elasticity = beta - 1."""
    return x.clamp(-LOG_MONEYNESS_WINDOW, LOG_MONEYNESS_WINDOW).mul_(elasticity).exp_().mul_(sigma).clamp_(LOCAL_VOL_FLOOR, LOCAL_VOL_CAP)


_COUNTED = {
    "cap": lambda state, vol: vol >= LOCAL_VOL_CAP,
    "window": lambda state, vol: state.abs() > LOG_MONEYNESS_WINDOW,
}


def _paths(
    x: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    antithetic: bool,
    steps_per_year: int,
    count: str | None = None,
    moments: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Log-Euler paths for the rows x: performances (3, n_points, n_paths, n_obs), counts and moments.
    counts: (n_points,) int64 on the CPU, the (asset, path, step) triples in case `count` of `_COUNTED`, zeros if count is
    None; moments: as `realised_moments` when asked, else None.
    """
    if x.ndim != 2 or x.shape[1] != TEACHER.dim:
        raise ValueError(f"rows must be (n_points, {TEACHER.dim}) in the order {TEACHER.names}, got shape {tuple(x.shape)}")
    if antithetic and n_paths % 2:
        raise ValueError("antithetic sampling needs an even number of paths")
    steps = operator.index(steps_per_year)
    if steps < 1 or n_obs < 1:
        raise ValueError(f"steps_per_year and n_obs must be at least 1, got {steps} and {n_obs}")
    sigma, rho, rate, div, beta = (v.reshape(-1, 1) for v in TEACHER.columns(x, "sigma", "rho", "rate", "div", "beta"))
    elasticity = beta - BS_BETA
    carry = rate - div
    n_points = x.shape[0]
    n_base = n_paths // 2 if antithetic else n_paths
    dt = 1.0 / steps
    sqrt_dt = math.sqrt(dt)

    state = torch.zeros((N_ASSETS, n_points, n_paths), dtype=x.dtype, device=x.device)
    counted = None if count is None else _COUNTED[count]
    counts = torch.zeros(n_points, dtype=torch.int64)
    # sums over the steps of sum_a sigma_a^2 and (sum_a sigma_a)^2; the difference is twice the sum over pairs
    sums = [torch.zeros((n_points, n_paths), dtype=x.dtype, device=x.device) for _ in range(2)] if moments else []
    perf = []
    for year in range(1, n_obs + 1):
        for _ in range(steps):
            z = torch.randn((N_ASSETS, n_points, n_base), generator=generator, dtype=x.dtype, device=x.device)
            e = equicorrelate(z, rho)
            if antithetic:
                e = torch.cat([e, -e], dim=2)
            vol = _local_vol(state, sigma, elasticity)
            if counted is not None:
                counts += counted(state, vol).sum(dim=(0, 2)).cpu()
            if sums:
                sums[0] += (vol * vol).sum(dim=0)
                total = vol.sum(dim=0)
                sums[1].addcmul_(total, total)
            state.addcmul_(vol, e, value=sqrt_dt).addcmul_(vol, vol, value=-0.5 * dt)
        perf.append(torch.exp(state + carry * year))
    if not sums:
        return torch.stack(perf, dim=-1), counts, None
    squares, squared_sums = sums
    variance = squares * (dt / N_ASSETS)
    covariance = rho * (squared_sums - squares) * (dt / (N_ASSETS * (N_ASSETS - 1)))
    return torch.stack(perf, dim=-1), counts, (variance, covariance)


def sample_assets(
    x: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    antithetic: bool = True,
    *,
    steps_per_year: int = CEV_STEPS_PER_YEAR,
) -> torch.Tensor:
    """Per-asset performances S_a(t_i) / S_a(0), (3, n_points, n_paths, n_obs), t_i = 1..n_obs years.
    x: (n_points, 7) raw features in `FEATURES` order; second half of the paths from -Z (n_paths even).
    """
    return _paths(x, n_obs, n_paths, generator, antithetic, steps_per_year)[0]


def sample_worst_of(
    x: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    antithetic: bool = True,
    *,
    steps_per_year: int = CEV_STEPS_PER_YEAR,
) -> torch.Tensor:
    return sample_assets(x, n_obs, n_paths, generator, antithetic, steps_per_year=steps_per_year).amin(dim=0)


def _share(count: str, x: torch.Tensor, n_obs: int, n_paths: int, generator: torch.Generator, steps_per_year: int, antithetic: bool) -> torch.Tensor:
    _, counts, _ = _paths(x, n_obs, n_paths, generator, antithetic, steps_per_year, count=count)
    return counts.double() / (N_ASSETS * n_paths * n_obs * operator.index(steps_per_year))


def cap_share(
    x: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    steps_per_year: int = CEV_STEPS_PER_YEAR,
    antithetic: bool = True,
) -> torch.Tensor:
    """Share of path-steps at which the cap binds, per point, (n_points,) float64, over the three assets, all paths and
    steps of the paths `sample_assets` draws from the same generator state.
    """
    return _share("cap", x, n_obs, n_paths, generator, steps_per_year, antithetic)


def window_share(
    x: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    steps_per_year: int = CEV_STEPS_PER_YEAR,
    antithetic: bool = True,
) -> torch.Tensor:
    """Share of path-steps with |ln(S / F(t))| > `LOG_MONEYNESS_WINDOW`, per point, (n_points,) float64 in [0, 1].

    There the volatility is frozen at its edge value. Counted as in `cap_share`.
    """
    return _share("window", x, n_obs, n_paths, generator, steps_per_year, antithetic)


def realised_moments(
    x: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    antithetic: bool = True,
    *,
    steps_per_year: int = CEV_STEPS_PER_YEAR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Realised variance and covariance of the scheme per point and path, each (n_points, n_paths), totals over n_obs years.

        variance   = mean over the three assets of sum_n sigma_{a,n}^2 dt,
        covariance = rho times the mean over the three pairs of sum_n sigma_{a,n} sigma_{b,n} dt,

    sigma_{a,n} the local vol at the start of step n. Covariance <= rho variance for rho >= 0, equal when beta = 1 or rho = 1.
    """
    return _paths(x, n_obs, n_paths, generator, antithetic, steps_per_year, moments=True)[2]  # type: ignore[return-value]


def bs_limit(bs_rows: np.ndarray) -> np.ndarray:
    """Black-Scholes rows -> rows of this teacher with beta = 1; ValueError for sigma outside the floor and cap, where the clip binds."""
    cols = bs_columns(bs_rows)
    if not np.all((cols["sigma"] >= LOCAL_VOL_FLOOR) & (cols["sigma"] <= LOCAL_VOL_CAP)):
        raise ValueError(f"no Black-Scholes limit for a volatility outside [{LOCAL_VOL_FLOOR}, {LOCAL_VOL_CAP}]: the local volatility is clipped there")
    return TEACHER.rows(**cols, beta=BS_BETA)


TEACHER = Teacher(
    name="cev",
    label="Local volatility (CEV)",
    features=FEATURES,
    sampler=sample_worst_of,
    scheme={"kind": "log_euler", "steps_per_year": CEV_STEPS_PER_YEAR},
    assumptions=(
        f"local volatility of CEV form, sigma (S / F(t))^(beta - 1), for a level between {math.exp(-LOG_MONEYNESS_WINDOW):.0%} and {math.exp(LOG_MONEYNESS_WINDOW):.0%} of the forward: "
        "a function of the level relative to the forward only, the same at every date; no jump, no volatility factor of its own",
        "outside that window the local volatility keeps its value on the edge (flat extrapolation in log-moneyness, as a tabulated local volatility beyond its grid): the elasticity describes "
        "the skew around the forward, not the volatility far from it (`window_share` measures the time spent outside)",
        f"local volatility kept within [{LOCAL_VOL_FLOOR:.0%}, {LOCAL_VOL_CAP:.0%}] (floor and cap are guards: they do not bind for parameters of the domain; `cap_share` measures how often the cap binds)",
        "the three assets share sigma, beta and the dividend yield (stylised family); rho is the equal pairwise correlation of their Brownian motions, the instantaneous correlation of the returns; "
        "the realised correlation over the life of a note (expected realised covariance over expected realised variance) is lower than a positive rho below one when beta differs from 1, and the anchors of "
        "the comparison across teachers solve rho for it",
        f"log-Euler scheme with {CEV_STEPS_PER_YEAR} steps per year, the volatility read at the start of the step: exact when beta = 1, a discretisation error that shrinks with the step otherwise",
        "flat continuously compounded rate, used for the drift and for the discounting",
    ),
    bs_limit=bs_limit,
)
