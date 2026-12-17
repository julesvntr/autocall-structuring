"""Autocallable note definition and path-wise cash-flow engine; the payoff is coded once, in `cashflow_components`.

- `perf[p, i]`: underlying level at observation i over its initial fixing (worst-of for a basket, see `worst_of`).
- Observations are equally spaced, t_i = (i + 1) / obs_per_year in years, paid on the date.
- Per unit of notional: a coupon of coupon_rate / obs_per_year when perf >= coupon_barrier (missed periods too with
  memory); 100% and the note ends if perf >= trigger_i; at maturity 100% if perf >= protection_barrier, else perf
  (a short European down-and-in put struck at 100%).
- For fixed paths the price is affine in the coupon rate, PV = A + coupon_rate * B.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class AutocallSpec:
    maturity_years: int = 5
    obs_per_year: int = 1
    autocall_trigger: float = 1.00
    trigger_step_down: float = 0.0  # trigger decrease per observation after the first callable one
    first_call_obs: int = 1  # 1-based index of the first callable observation
    coupon_rate: float = 0.08  # per annum, fraction of notional
    coupon_barrier: float = 0.80
    memory: bool = True
    protection_barrier: float = 0.60  # European, observed at maturity only

    def __post_init__(self) -> None:
        if self.maturity_years < 1 or self.obs_per_year < 1:
            raise ValueError("maturity_years and obs_per_year must be >= 1")
        if not 0.0 < self.protection_barrier <= 1.0:
            raise ValueError("protection_barrier must be in (0, 1]")
        if self.first_call_obs < 1:
            raise ValueError("first_call_obs is 1-based and must be >= 1")

    @property
    def n_obs(self) -> int:
        return self.maturity_years * self.obs_per_year

    @property
    def period_coupon(self) -> float:
        return self.coupon_rate / self.obs_per_year

    def obs_times(self) -> np.ndarray:
        return np.arange(1, self.n_obs + 1) / self.obs_per_year

    def triggers(self) -> np.ndarray:
        """Autocall trigger per observation; inf where the note cannot be called, the last observation included
        (redemption at maturity follows the protection rule).
        """
        trig = np.full(self.n_obs, np.inf)
        first = self.first_call_obs - 1
        if np.isfinite(self.autocall_trigger):
            steps = np.arange(self.n_obs) - first
            trig[first:] = np.maximum(self.autocall_trigger - self.trigger_step_down * steps[first:], 0.0)
        trig[-1] = np.inf
        return trig

    def with_(self, **changes) -> "AutocallSpec":
        return replace(self, **changes)


@dataclass(frozen=True)
class CashflowComponents:
    redemption: np.ndarray  # (n_paths, n_obs) principal paid at each observation
    coupon_units: np.ndarray  # (n_paths, n_obs) coupon periods paid at each observation
    end_obs: np.ndarray  # (n_paths,) 0-based observation index at which the note ends

    def cashflows(self, spec: AutocallSpec, coupon_rate: float | None = None) -> np.ndarray:
        c = spec.coupon_rate if coupon_rate is None else coupon_rate
        return self.redemption + (c / spec.obs_per_year) * self.coupon_units


def worst_of(perf_assets: np.ndarray) -> np.ndarray:
    """(n_assets, n_paths, n_obs) performances -> (n_paths, n_obs) worst performance."""
    return np.min(np.asarray(perf_assets, dtype=float), axis=0)


def cashflow_components(perf: np.ndarray, spec: AutocallSpec) -> CashflowComponents:
    perf = np.atleast_2d(np.asarray(perf, dtype=float))
    n_paths, n_obs = perf.shape
    if n_obs != spec.n_obs:
        raise ValueError(f"perf has {n_obs} observations, spec expects {spec.n_obs}")

    trig = spec.triggers()
    redemption = np.zeros_like(perf)
    units = np.zeros_like(perf)
    end_obs = np.full(n_paths, n_obs - 1, dtype=np.int64)
    alive = np.ones(n_paths, dtype=bool)
    missed = np.zeros(n_paths)

    for i in range(n_obs):
        p = perf[:, i]
        pay = alive & (p >= spec.coupon_barrier)
        if spec.memory:
            units[pay, i] = 1.0 + missed[pay]
            missed = np.where(pay, 0.0, missed + 1.0)
        else:
            units[pay, i] = 1.0

        if i < n_obs - 1:
            called = alive & (p >= trig[i])
            redemption[called, i] = 1.0
            end_obs[called] = i
            alive &= ~called
        else:
            redemption[alive, i] = np.where(p[alive] >= spec.protection_barrier, 1.0, p[alive])

    return CashflowComponents(redemption, units, end_obs)


def path_values(
    perf: np.ndarray,
    spec: AutocallSpec,
    discount_factors: np.ndarray,
    coupon_rate: float | None = None,
) -> np.ndarray:
    """Discounted value of each path, per unit of notional; `discount_factors` at the n_obs observation dates
    (include any issuer funding spread there).
    """
    df = np.asarray(discount_factors, dtype=float)
    if df.shape != (spec.n_obs,):
        raise ValueError(f"expected {spec.n_obs} discount factors, got shape {df.shape}")
    return cashflow_components(perf, spec).cashflows(spec, coupon_rate) @ df


def mc_estimate(values: np.ndarray, antithetic: bool = False) -> tuple[float, float]:
    """Mean and standard error of a Monte Carlo sample.
    With antithetic=True the layout is [paths from Z, paths from -Z] and the standard error is taken on pair averages.
    """
    v = np.asarray(values, dtype=float)
    if antithetic:
        if v.shape[0] % 2:
            raise ValueError("antithetic sample must have an even number of paths")
        half = v.shape[0] // 2
        v = 0.5 * (v[:half] + v[half:])
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.shape[0]))


@dataclass(frozen=True)
class PriceDecomposition:
    redemption_leg: float  # E[sum_i DF_i * redemption_i]
    coupon_annuity: float  # E[sum_i DF_i * coupon_units_i] / obs_per_year: PV of 1 unit of annual coupon rate

    def price(self, coupon_rate: float) -> float:
        return self.redemption_leg + coupon_rate * self.coupon_annuity

    def coupon_for_price(self, target: float) -> float:
        return (target - self.redemption_leg) / self.coupon_annuity


def decompose_price(perf: np.ndarray, spec: AutocallSpec, discount_factors: np.ndarray) -> PriceDecomposition:
    cf = cashflow_components(perf, spec)
    df = np.asarray(discount_factors, dtype=float)
    return PriceDecomposition(
        redemption_leg=float((cf.redemption @ df).mean()),
        coupon_annuity=float((cf.coupon_units @ df).mean() / spec.obs_per_year),
    )


def solve_coupon(perf: np.ndarray, spec: AutocallSpec, discount_factors: np.ndarray, target_price: float = 0.98) -> float:
    """Annual coupon rate that makes the note worth `target_price` on these paths.
    Exact: call dates do not depend on the coupon, so the price is affine in it.
    """
    return decompose_price(perf, spec, discount_factors).coupon_for_price(target_price)


def lifetime_stats(end_obs: np.ndarray, spec: AutocallSpec) -> dict:
    end_obs = np.asarray(end_obs)
    probs = np.bincount(end_obs, minlength=spec.n_obs) / end_obs.size
    return {
        "end_probability": probs.tolist(),
        "expected_life_years": float(spec.obs_times()[end_obs].mean()),
    }
