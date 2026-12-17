"""Torch version of `autocall.product.cashflow_components`, one tensor for a family of notes.

- `perf` is (..., n_max), observation i at t = i + 1 years; `maturity` (1 <= maturity <= n_max)
  and `protection_barrier` broadcast against perf.shape[:-1]. Cash flows after maturity are zero.
- The barrier is cast to perf's dtype: pass it in that dtype (a float32 0.6 is not the
  float64 0.6), or ties at the barrier move.
"""

from __future__ import annotations

import torch


def cashflow_components(
    perf: torch.Tensor,
    maturity: torch.Tensor,
    protection_barrier: torch.Tensor,
    coupon_barrier: float = 0.80,
    autocall_trigger: float = 1.00,
    memory: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = perf.shape[:-1]
    n_max = perf.shape[-1]
    mat = torch.as_tensor(maturity, device=perf.device).expand(batch)
    barrier = torch.as_tensor(protection_barrier, dtype=perf.dtype, device=perf.device).expand(batch)
    if int(mat.min()) < 1 or int(mat.max()) > n_max:
        raise ValueError(f"maturity must be in [1, {n_max}]")

    redemption = torch.zeros_like(perf)
    units = torch.zeros_like(perf)
    end_obs = (mat - 1).to(torch.int64)
    alive = torch.ones(batch, dtype=torch.bool, device=perf.device)
    missed = torch.zeros(batch, dtype=perf.dtype, device=perf.device)
    one = torch.ones((), dtype=perf.dtype, device=perf.device)

    for i in range(n_max):
        p = perf[..., i]
        live = alive & (i < mat)
        pay = live & (p >= coupon_barrier)
        if memory:
            units[..., i] = torch.where(pay, 1.0 + missed, 0.0)
            missed = torch.where(pay, 0.0, missed + 1.0)
        else:
            units[..., i] = pay.to(perf.dtype)

        at_maturity = live & (mat == i + 1)
        called = live & ~at_maturity & (p >= autocall_trigger)
        final = torch.where(p >= barrier, one, p)
        redemption[..., i] = torch.where(called, one, torch.where(at_maturity, final, 0.0))
        end_obs = torch.where(called, i, end_obs)
        alive = alive & ~called & ~at_maturity

    return redemption, units, end_obs


def discounted_legs(
    perf: torch.Tensor,
    maturity: torch.Tensor,
    protection_barrier: torch.Tensor,
    rate: torch.Tensor,
    **rules,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-path PV of the two legs, DF_i = exp(-r t_i): a = sum DF_i redemption_i, k = sum DF_i coupon_units_i.

    The path value at coupon rate c is a + c k. `rate` broadcasts like `maturity`.
    """
    red, units, _ = cashflow_components(perf, maturity, protection_barrier, **rules)
    t = torch.arange(1, perf.shape[-1] + 1, dtype=perf.dtype, device=perf.device)
    df = torch.exp(-torch.as_tensor(rate, dtype=perf.dtype, device=perf.device)[..., None] * t)
    return (red * df).sum(dim=-1), (units * df).sum(dim=-1)
