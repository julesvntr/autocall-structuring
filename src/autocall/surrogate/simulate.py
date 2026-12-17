"""Exact multi-asset Black-Scholes sampling at the observation dates (torch).

- perf_a(t_i) = S_a(t_i) / S_a(0) = exp((r - q_a - sigma_a^2 / 2) t_i + sigma_a W_a(t_i)),
  flat continuously compounded rate r, dividend yield q_a, corr(dW_a, dW_b) = rho_ab.
- Antithetic layout: first half of the paths from Z, second half from -Z.
- The batched sampler uses equal sigma, q and pairwise rho across assets.
"""

from __future__ import annotations

import numpy as np
import torch


def annual_obs_times(n_obs: int, dtype=torch.float64, device="cpu") -> torch.Tensor:
    return torch.arange(1, n_obs + 1, dtype=dtype, device=device)


def equicorrelate(z: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    """Give iid normals (assets on axis 0) an equal pairwise correlation rho, broadcast against z.shape[1:].
    Symmetric square root of C = (1 - rho) I + rho 1 1^T, x = sqrt(1 - rho) (z - zbar) + sqrt(1 + (n - 1) rho) zbar:
    valid for rho in [-1/(n-1), 1] and smooth in rho (common random numbers under a correlation bump).
    """
    n = z.shape[0]
    zbar = z.mean(dim=0, keepdim=True)
    return torch.sqrt(1.0 - rho) * (z - zbar) + torch.sqrt(1.0 + (n - 1) * rho) * zbar


def sample_worst_of(
    sigma: torch.Tensor,
    rho: torch.Tensor,
    rate: torch.Tensor,
    div: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    n_assets: int = 3,
    antithetic: bool = True,
) -> torch.Tensor:
    """Worst-of performance (n_points, n_paths, n_obs) at t = 1..n_obs; sigma, rho, rate, div are (n_points,) tensors.
    Normals drawn as (n_assets, n_points, n_base, n_obs) from `generator`, so a fixed seed and shape give common random
    numbers across bumps.
    """
    perf = sample_basket(sigma, rho, rate, div, n_obs, n_paths, generator, n_assets, antithetic)
    return perf.amin(dim=0)


def sample_basket(
    sigma: torch.Tensor,
    rho: torch.Tensor,
    rate: torch.Tensor,
    div: torch.Tensor,
    n_obs: int,
    n_paths: int,
    generator: torch.Generator,
    n_assets: int = 3,
    antithetic: bool = True,
) -> torch.Tensor:
    """Per-asset performances, (n_assets, n_points, n_paths, n_obs)."""
    if antithetic and n_paths % 2:
        raise ValueError("antithetic sampling needs an even number of paths")
    dtype, device = sigma.dtype, sigma.device
    n_points = sigma.shape[0]
    n_base = n_paths // 2 if antithetic else n_paths
    z = torch.randn((n_assets, n_points, n_base, n_obs), generator=generator, dtype=dtype, device=device)
    if antithetic:
        z = torch.cat([z, -z], dim=2)
    col = lambda v: v.reshape(n_points, 1, 1)  # noqa: E731
    w = torch.cumsum(equicorrelate(z, col(rho)), dim=-1)  # annual steps: sqrt(dt) = 1
    t = annual_obs_times(n_obs, dtype, device)
    s = col(sigma)
    return torch.exp((col(rate) - col(div) - 0.5 * s**2) * t + s * w)


def simulate_bs_basket(
    sigmas,
    corr,
    rate: float,
    div_yields,
    obs_times,
    n_paths: int,
    seed: int = 0,
    antithetic: bool = True,
    *,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
) -> np.ndarray:
    """Torch version of `autocall.mc.engine.simulate_bs_basket` for one parameter set, numpy (n_assets, n_paths, n_obs).
    Symmetric eigen square root of the correlation, so rho = 1 is allowed; same law as the engine, other random numbers.
    """
    sig = torch.as_tensor(np.atleast_1d(sigmas), dtype=dtype, device=device)
    n_assets = sig.shape[0]
    q = torch.as_tensor(np.broadcast_to(np.asarray(div_yields, dtype=float), (n_assets,)).copy(), dtype=dtype, device=device)
    c = np.asarray(corr, dtype=float)
    if c.shape != (n_assets, n_assets) or not np.allclose(c, c.T) or not np.allclose(np.diag(c), 1.0):
        raise ValueError("corr must be a symmetric correlation matrix matching sigmas")
    lam, vec = np.linalg.eigh(c)
    if lam.min() < -1e-10:
        raise ValueError("corr is not positive semi-definite")
    # A null eigenvalue of a singular matrix comes out as rounding noise whose sign depends on the machine. Left positive,
    # its square root (1e-8 for 1e-16) would move perfectly correlated assets apart: below the rank tolerance it is zero.
    lam = np.where(lam > lam.max() * n_assets * np.finfo(float).eps, lam, 0.0)
    root = torch.as_tensor(vec @ np.diag(np.sqrt(lam)) @ vec.T, dtype=dtype, device=device)
    t = torch.as_tensor(np.asarray(obs_times, dtype=float), dtype=dtype, device=device)
    dt = torch.diff(t, prepend=t.new_zeros(1))

    if antithetic and n_paths % 2:
        raise ValueError("antithetic sampling needs an even number of paths")
    n_base = n_paths // 2 if antithetic else n_paths
    g = torch.Generator(device=device).manual_seed(seed)
    z = torch.randn((n_assets, n_base, t.shape[0]), generator=g, dtype=dtype, device=device)
    if antithetic:
        z = torch.cat([z, -z], dim=1)
    w = torch.cumsum(torch.einsum("ab,bpi->api", root, z) * torch.sqrt(dt), dim=-1)
    perf = torch.exp((rate - q - 0.5 * sig**2)[:, None, None] * t + sig[:, None, None] * w)
    return perf.cpu().numpy()
