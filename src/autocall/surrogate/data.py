"""Parameter domain, Sobol designs and Monte Carlo labels for the surrogate.

Worst-of 3 assets, annual observations, autocall trigger 100% from year 1, coupon barrier
80% with memory, European protection barrier B, DF_i = exp(-r t_i). Inputs in column order:
sigma, rho (common), r, q (common), B, T (integer years). Labels per unit of notional:
A = E[sum DF_i redemption_i], K = E[sum DF_i coupon_units_i].
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import torch
from scipy.stats import qmc

from autocall.surrogate.payoff import discounted_legs
from autocall.surrogate.simulate import sample_worst_of

FEATURES = ("sigma", "rho", "rate", "div", "barrier", "maturity")
COUPON_BARRIER = 0.80
AUTOCALL_TRIGGER = 1.00
N_ASSETS = 3


@dataclass(frozen=True)
class Domain:
    """Parameter box; T is an integer number of annual observations."""

    sigma: tuple[float, float] = (0.10, 0.45)
    rho: tuple[float, float] = (0.0, 1.0)
    rate: tuple[float, float] = (-0.01, 0.05)
    div: tuple[float, float] = (0.0, 0.05)
    barrier: tuple[float, float] = (0.40, 0.80)
    maturity: tuple[int, int] = (2, 8)

    @property
    def lo(self) -> np.ndarray:
        return np.array([getattr(self, f.name)[0] for f in fields(self)], dtype=float)

    @property
    def hi(self) -> np.ndarray:
        return np.array([getattr(self, f.name)[1] for f in fields(self)], dtype=float)

    def as_dict(self) -> dict:
        return {f.name: list(getattr(self, f.name)) for f in fields(self)}

    def resized(self, frac: float) -> "Domain":
        """Each continuous range moved out (frac > 0) or in (frac < 0) by frac x width per side.
        rho stays in [-1/(n_assets - 1), 1] (equicorrelation must be PSD), sigma above zero; T is unchanged.
        """
        out = {}
        for f in fields(self):
            lo, hi = getattr(self, f.name)
            if f.name != "maturity":
                d = frac * (hi - lo)
                lo, hi = lo - d, hi + d
                if f.name == "rho":
                    lo, hi = max(lo, -1.0 / (N_ASSETS - 1)), min(hi, 1.0)
                if f.name == "sigma":
                    lo = max(lo, 1e-3)
            out[f.name] = (lo, hi)
        return Domain(**out)


def sobol_params(n: int, seed: int, domain: Domain = Domain()) -> np.ndarray:
    """(n, 6) scrambled Sobol design over the domain."""
    u = qmc.Sobol(d=len(FEATURES), scramble=True, seed=seed).random(n)
    lo, hi = domain.lo, domain.hi
    x = lo + u * (hi - lo)
    t_lo, t_hi = domain.maturity
    x[:, -1] = t_lo + np.minimum(np.floor(u[:, -1] * (t_hi - t_lo + 1)), t_hi - t_lo)
    return x


def boundary_mask(x: np.ndarray, domain: Domain = Domain(), frac: float = 0.10) -> np.ndarray:
    """True where any input lies within `frac` of its range width from an edge (T = lo and T = hi included)."""
    lo, hi = domain.lo, domain.hi
    d = frac * (hi - lo)
    return ((x <= lo + d) | (x >= hi - d)).any(axis=1)


def _columns(x: torch.Tensor):
    return x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4], x[:, 5]


def path_legs(x: torch.Tensor, n_paths: int, generator: torch.Generator, antithetic: bool = True):
    sigma, rho, rate, div, barrier, maturity = _columns(x)
    n_obs = int(maturity.max().item())
    worst = sample_worst_of(sigma, rho, rate, div, n_obs, n_paths, generator, N_ASSETS, antithetic)
    mat = maturity.round().to(torch.int64)[:, None]
    return discounted_legs(
        worst, mat, barrier[:, None], rate[:, None],
        coupon_barrier=COUPON_BARRIER, autocall_trigger=AUTOCALL_TRIGGER, memory=True,
    )


def training_labels(
    x: np.ndarray,
    paths_per_point: int,
    seed: int,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    paths_per_chunk: int = 2_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-point averages of the legs over a few antithetic paths (Huge and Savine), y (n, 2) = [A_hat, K_hat].
    Also the variance of these averages (n, 2), from the antithetic pair spread; each point has its own paths.
    """
    g = torch.Generator(device=device).manual_seed(seed)
    n = x.shape[0]
    y = np.empty((n, 2))
    var = np.empty((n, 2))
    chunk = max(1, paths_per_chunk // paths_per_point)
    for s in range(0, n, chunk):
        xt = torch.as_tensor(x[s : s + chunk], dtype=dtype, device=device)
        a, k = path_legs(xt, paths_per_point, g)
        legs = torch.stack([a, k], dim=-1)  # (m, n_paths, 2)
        half = paths_per_point // 2
        pairs = (0.5 * (legs[:, :half] + legs[:, half:])).cpu().double()
        y[s : s + chunk] = pairs.mean(dim=1).cpu().numpy()
        var[s : s + chunk] = (pairs.var(dim=1, correction=1) / half).cpu().numpy()
    return y, var


def mc_legs(
    x: np.ndarray,
    n_paths: int,
    seed: int,
    device: str = "cpu",
    dtype: torch.dtype = torch.float64,
    paths_per_chunk: int = 1_000_000,
) -> dict[str, np.ndarray]:
    """Antithetic MC legs per row of x, point j on its own generator seeded with seed + j.
    Returns A, K and var_A, var_K, cov_AK of the mean estimators: Var(A + c K) = var_A + c^2 var_K + 2 c cov_AK.
    """
    if n_paths % 2:
        raise ValueError("n_paths must be even (antithetic)")
    n = x.shape[0]
    out = {k: np.empty(n) for k in ("A", "K", "var_A", "var_K", "cov_AK")}
    half = n_paths // 2
    sub = max(2, min(n_paths, paths_per_chunk) // 2 * 2)
    for j in range(n):
        g = torch.Generator(device=device).manual_seed(seed + j)
        xt = torch.as_tensor(x[j : j + 1], dtype=dtype, device=device)
        sums = torch.zeros(5, dtype=torch.float64)
        done = 0
        while done < half:
            m = min(sub // 2, half - done)
            a, k = path_legs(xt, 2 * m, g)
            pa = (0.5 * (a[0, :m] + a[0, m:])).cpu().double()
            pk = (0.5 * (k[0, :m] + k[0, m:])).cpu().double()
            sums += torch.stack([pa.sum(), pk.sum(), (pa * pa).sum(), (pk * pk).sum(), (pa * pk).sum()])
            done += m
        sa, sk, saa, skk, sak = sums.tolist()
        ma, mk = sa / half, sk / half
        out["A"][j], out["K"][j] = ma, mk
        out["var_A"][j] = (saa - half * ma * ma) / (half - 1) / half
        out["var_K"][j] = (skk - half * mk * mk) / (half - 1) / half
        out["cov_AK"][j] = (sak - half * ma * mk) / (half - 1) / half
    return out
