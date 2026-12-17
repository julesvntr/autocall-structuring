"""Accuracy, speed and Greek diagnostics of the surrogate against Monte Carlo.

Errors are surrogate minus Monte Carlo, in basis points of notional (1 bp = 1e-4).
For K (PV of one unit of annual coupon rate) "bp" means 1e-4 x K, so the price error
it causes at coupon rate c is c times that. Coupon-solve errors are in bp per annum.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from autocall.surrogate.data import path_legs
from autocall.surrogate.model import SurrogateMLP

BP = 1e4
GREEK_COLUMNS = {"sigma": 0, "rho": 1, "rate": 2, "div": 3}


def error_stats(err: np.ndarray, se: np.ndarray | None = None) -> dict:
    """RMSE, MAE, 99th percentile and max of |err|, bias; with `se`, the noise-adjusted RMSE
    sqrt(max(RMSE^2 - mean(se^2), 0)), label noise and surrogate error taken as independent.
    """
    a = np.abs(err)
    out = {
        "n": int(err.size),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(a.mean()),
        "p99_abs": float(np.quantile(a, 0.99)),
        "max_abs": float(a.max()),
        "bias": float(err.mean()),
    }
    if se is not None:
        out["rms_label_se"] = float(np.sqrt(np.mean(se**2)))
        out["rmse_noise_adjusted"] = float(np.sqrt(max(out["rmse"] ** 2 - np.mean(se**2), 0.0)))
    return out


def predict(model: SurrogateMLP, x: np.ndarray) -> np.ndarray:
    """(n, 6) parameters -> (n, 2) [A, K] as float64 (the network runs in float32)."""
    dev = next(model.parameters()).device
    with torch.no_grad():
        return model(torch.as_tensor(x, dtype=torch.float32, device=dev)).double().cpu().numpy()


def test_errors(pred: np.ndarray, mc: dict, coupon: np.ndarray, target: float = 0.98) -> dict:
    a, k = mc["A"], mc["K"]
    va, vk, cak = mc["var_A"], mc["var_K"], mc["cov_AK"]
    lin_se = lambda c: np.sqrt(np.maximum(va + c**2 * vk + 2 * c * cak, 0.0))  # noqa: E731
    c_mc = (target - a) / k
    c_nn = (target - pred[:, 0]) / pred[:, 1]
    return {
        "A": ((pred[:, 0] - a) * BP, np.sqrt(va) * BP),
        "K": ((pred[:, 1] - k) * BP, np.sqrt(vk) * BP),
        "price": ((pred[:, 0] + coupon * pred[:, 1] - a - coupon * k) * BP, lin_se(coupon) * BP),
        # delta method: dc = -(dA + c dK) / K
        "coupon_98": ((c_nn - c_mc) * BP, lin_se(c_mc) / k * BP),
    }


def summarise(errors: dict, mask: np.ndarray | None = None) -> dict:
    m = slice(None) if mask is None else mask
    return {name: error_stats(e[m], s[m]) for name, (e, s) in errors.items()}


def timed(fn, repeats: int, sync=None) -> float:
    """Minimum wall time of fn() over `repeats` calls, in seconds, after one warm-up."""
    fn()
    if sync:
        sync()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        times.append(time.perf_counter() - t0)
    return float(np.min(times))


def network_greeks(model: SurrogateMLP, x: np.ndarray, coupon: np.ndarray) -> np.ndarray:
    """d price(c) / d [sigma, rho, r, q] by autodiff, (n, 4), per unit of each input."""
    model = model.cpu()
    xt = torch.as_tensor(x, dtype=torch.float32).requires_grad_(True)
    model.price(xt, torch.as_tensor(coupon, dtype=torch.float32)).sum().backward()
    return xt.grad[:, list(GREEK_COLUMNS.values())].double().numpy()


def fd_greeks(
    x: np.ndarray,
    coupon: np.ndarray,
    bumps: dict[str, float],
    n_paths: int,
    seed: int,
    paths_per_chunk: int = 500_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Central finite differences of the MC price, float64 CPU: (n, len(bumps)) derivatives and SEs per unit of input,
    columns in the order of `bumps` (GREEK_COLUMNS gives the input each one bumps). Up and down valuations share their
    normals; the SE comes from the per-path differences, antithetic pairs averaged.
    """
    n = x.shape[0]
    est, se = np.empty((n, len(bumps))), np.empty((n, len(bumps)))
    for j in range(n):
        for col, (name, h) in enumerate(bumps.items()):
            up, dn = x[j : j + 1].copy(), x[j : j + 1].copy()
            up[0, GREEK_COLUMNS[name]] += h
            dn[0, GREEK_COLUMNS[name]] -= h
            g_up = torch.Generator().manual_seed(seed + j)
            g_dn = torch.Generator().manual_seed(seed + j)
            pair_diffs = []
            done = 0
            while done < n_paths:
                m = min(paths_per_chunk, n_paths - done)
                au, ku = path_legs(torch.as_tensor(up, dtype=torch.float64), m, g_up)
                ad, kd = path_legs(torch.as_tensor(dn, dtype=torch.float64), m, g_dn)
                d = ((au + coupon[j] * ku) - (ad + coupon[j] * kd))[0] / (2 * h)
                pair_diffs.append(0.5 * (d[: m // 2] + d[m // 2 :]))
                done += m
            p = torch.cat(pair_diffs).numpy()
            est[j, col] = p.mean()
            se[j, col] = p.std(ddof=1) / np.sqrt(p.size)
    return est, se
