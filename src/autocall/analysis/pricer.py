"""Price a note on the calibrated market, with a local-vol or a flat Black-Scholes model.

Both models share payoff, discounting and random numbers. Greeks are central finite differences
with common random numbers: the bumped market is rebuilt and the paths re-simulated with the same
seed, n_paths and batch_size. The spot bump keeps the strike at the original fixing.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from autocall.analysis.config import REFERENCE_MC, TARGET_PRICE
from autocall.market import MarketSnapshot
from autocall.mc import price_note, simulate_black_scholes, simulate_local_vol
from autocall.product import AutocallSpec, mc_estimate, path_values

Model = str  # "local_vol" or "flat_bs"


def discount_factors(market: MarketSnapshot, spec: AutocallSpec, funding_spread: float = 0.0) -> np.ndarray:
    """Discount factors at the observation dates, with an optional issuer funding spread.

    `funding_spread` is continuously compounded and added to the parity-implied zero
    rate: DF_issuer(t) = DF(t) exp(-s t).
    """
    t = spec.obs_times()
    return np.asarray(market.df(t), dtype=float) * np.exp(-funding_spread * t)


def atm_forward_vol(market: MarketSnapshot, T: float) -> float:
    """Implied volatility at k = 0 (strike = forward) for maturity T."""
    return float(np.asarray(market.surface.implied_vol(np.array([0.0]), T))[0])


def mc_steps_per_year(mc: dict) -> int:
    """Euler steps per year; no default grid, a missing key raises."""
    if "steps_per_year" not in mc:
        raise KeyError(f"local-vol Monte Carlo settings need 'steps_per_year' (no default grid; the reference is config.REFERENCE_MC), got keys {sorted(mc)}")
    return int(mc["steps_per_year"])


def mc_batch_kwargs(mc: dict) -> dict:
    """`batch_size` keyword when the setting has one. The paths depend on (seed, n_paths, batch_size)."""
    return {"batch_size": int(mc["batch_size"])} if "batch_size" in mc else {}


def simulate_perf(
    market: MarketSnapshot,
    spec: AutocallSpec,
    model: Model = "local_vol",
    flat_sigma: float | None = None,
    y0: float = 1.0,
    mc: dict = REFERENCE_MC,
) -> np.ndarray:
    """Performances S_{t_i} / S_0 at the observation dates, shape (n_paths, n_obs).

    `mc` holds n_paths, seed, antithetic and, for local vol, steps_per_year and an optional
    batch_size. The flat_bs sampler is exact and ignores the last two.
    """
    obs = spec.obs_times()
    if model == "local_vol":
        return simulate_local_vol(
            market.local_vol,
            market.fwd,
            market.spot,
            obs,
            n_paths=mc["n_paths"],
            steps_per_year=mc_steps_per_year(mc),
            seed=mc["seed"],
            antithetic=mc["antithetic"],
            y0=y0,
            **mc_batch_kwargs(mc),
        )
    if model == "flat_bs":
        if flat_sigma is None:
            flat_sigma = atm_forward_vol(market, float(obs[-1]))
        perf = simulate_black_scholes(
            flat_sigma, market.fwd, market.spot, obs, n_paths=mc["n_paths"], seed=mc["seed"], antithetic=mc["antithetic"]
        )
        return perf * y0  # spot bump, strike kept at the original fixing
    raise ValueError(f"unknown model {model!r}")


@dataclass(frozen=True)
class PricingSettings:
    model: Model = "local_vol"
    flat_sigma: float | None = None  # flat_bs only; None = ATM-forward vol at maturity
    funding_spread: float = 0.0
    target_price: float = TARGET_PRICE


def price_paths(
    perf: np.ndarray,
    market: MarketSnapshot,
    spec: AutocallSpec,
    settings: PricingSettings = PricingSettings(),
    mc: dict = REFERENCE_MC,
) -> dict:
    """`price` on performances already simulated; `perf` must come from `simulate_perf` with the same `mc`."""
    sigma = settings.flat_sigma
    if settings.model == "flat_bs" and sigma is None:
        sigma = atm_forward_vol(market, float(spec.obs_times()[-1]))
    df = discount_factors(market, spec, settings.funding_spread)
    out = price_note(perf, spec, df, antithetic=mc["antithetic"], target_price=settings.target_price)
    out.update(
        model=settings.model,
        flat_sigma=sigma if settings.model == "flat_bs" else None,
        funding_spread=settings.funding_spread,
        discount_factors=df.tolist(),
        mc=dict(mc),
    )
    return out


def price(
    market: MarketSnapshot,
    spec: AutocallSpec,
    settings: PricingSettings = PricingSettings(),
    mc: dict = REFERENCE_MC,
    y0: float = 1.0,
) -> dict:
    """Keys are those of `autocall.mc.price_note` plus model, flat_sigma, funding_spread, discount_factors and mc."""
    sigma = settings.flat_sigma
    if settings.model == "flat_bs" and sigma is None:
        sigma = atm_forward_vol(market, float(spec.obs_times()[-1]))
    perf = simulate_perf(market, spec, settings.model, sigma, y0=y0, mc=mc)
    return price_paths(perf, market, spec, replace(settings, flat_sigma=sigma), mc)


def solve_coupon(market: MarketSnapshot, spec: AutocallSpec, settings: PricingSettings = PricingSettings(), mc: dict = REFERENCE_MC) -> tuple[float, float]:
    out = price(market, spec, settings, mc)
    return out["coupon"], out["coupon_stderr"]


DEFAULT_BUMPS = {"spot": 0.01, "vol": 0.01, "rate": 0.0010, "div": 0.0010}

# The nine runs of the finite differences.
GREEKS_RUNS = ("base", "spot_up", "spot_down", "vol_up", "vol_down", "rate_up", "rate_down", "div_up", "div_down")


def bump_plan(bumps: dict = DEFAULT_BUMPS, sticky: str = "moneyness") -> dict[str, tuple[dict, float]]:
    """Run name -> (keyword arguments of `MarketSnapshot.bumped`, spot multiplier y0).

    An empty dict means the unbumped market (base and the spot runs, which bump y0 instead).
    Paths depend on (market, y0) only, never on the coupon, barriers or memory.
    """
    h, v, r, d = bumps["spot"], bumps["vol"], bumps["rate"], bumps["div"]
    return {
        "base": ({}, 1.0),
        "spot_up": ({}, 1.0 + h),
        "spot_down": ({}, 1.0 - h),
        "vol_up": ({"vol_shift": v}, 1.0),
        "vol_down": ({"vol_shift": -v}, 1.0),
        "rate_up": ({"rate_shift": r, "sticky": sticky}, 1.0),
        "rate_down": ({"rate_shift": -r, "sticky": sticky}, 1.0),
        "div_up": ({"div_shift": d, "sticky": sticky}, 1.0),
        "div_down": ({"div_shift": -d, "sticky": sticky}, 1.0),
    }


class _Streamed(Mapping):
    """Builds each value when read and keeps none, so only one performance array is alive at a time."""

    def __init__(self, names: tuple[str, ...], build: Callable[[str], np.ndarray]) -> None:
        self._names, self._build = names, build

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self._names:
            raise KeyError(name)
        return self._build(name)

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)


def greeks_on_paths(
    perfs: Mapping[str, np.ndarray],
    dfs: Mapping[str, np.ndarray],
    spec: AutocallSpec,
    antithetic: bool = True,
    bumps: dict = DEFAULT_BUMPS,
    sticky: str = "moneyness",
    model: Model = "local_vol",
) -> dict:
    """Sensitivities of `greeks` from already simulated runs.

    `perfs` and `dfs` map every name of `GREEKS_RUNS` to (n_paths, n_obs) performances and to the discount factors
    of that run's market; the runs must share seed, n_paths, batch size and antithetic layout."""
    v = {name: path_values(perfs[name], spec, dfs[name]) for name in GREEKS_RUNS}

    def pair_mean_se(x: np.ndarray) -> tuple[float, float]:
        return mc_estimate(x, antithetic)

    base = v["base"]
    delta, delta_se = pair_mean_se((v["spot_up"] - v["spot_down"]) / 2.0)
    gamma, gamma_se = pair_mean_se(v["spot_up"] - 2.0 * base + v["spot_down"])
    vega, vega_se = pair_mean_se((v["vol_up"] - v["vol_down"]) / 2.0)
    rho, rho_se = pair_mean_se((v["rate_up"] - v["rate_down"]) / 2.0)
    div, div_se = pair_mean_se((v["div_up"] - v["div_down"]) / 2.0)
    price_, price_se = pair_mean_se(base)
    return {
        "price": price_,
        "price_stderr": price_se,
        "delta_per_1pct_spot": delta,
        "delta_stderr": delta_se,
        "gamma_per_1pct_spot_squared": gamma,
        "gamma_stderr": gamma_se,
        "vega_per_vol_point": vega,
        "vega_stderr": vega_se,
        "rho_per_10bp": rho,
        "rho_stderr": rho_se,
        "dividend_per_10bp": div,
        "dividend_stderr": div_se,
        "bumps": dict(bumps),
        "sticky": sticky,
        "model": model,
        "coupon_rate": spec.coupon_rate,
    }


def greeks(
    market: MarketSnapshot,
    spec: AutocallSpec,
    settings: PricingSettings = PricingSettings(),
    mc: dict = REFERENCE_MC,
    bumps: dict = DEFAULT_BUMPS,
    sticky: str = "moneyness",
) -> dict:
    """Central finite-difference sensitivities of the note price at `spec.coupon_rate`.

    Per unit of notional: delta and gamma per 1% of spot (sticky strike), vega per vol point of the quoted vols
    (surface refitted), rho and dividend per 10 bp; `sticky` applies to the rate and dividend shifts only."""
    plan = bump_plan(bumps, sticky)
    flat = settings.model == "flat_bs"
    sigma = None
    if flat:
        # A parallel shift of the quoted vols is a shift of the flat vol.
        sigma = settings.flat_sigma if settings.flat_sigma is not None else atm_forward_vol(market, float(spec.obs_times()[-1]))
    flat_vol_runs = ("vol_up", "vol_down") if flat else ()  # these shift the flat vol, not the market
    markets = {name: (market.bumped(**kw) if kw and name not in flat_vol_runs else market) for name, (kw, _y0) in plan.items()}
    dfs = {name: discount_factors(mkt, spec, settings.funding_spread) for name, mkt in markets.items()}

    def simulate(name: str) -> np.ndarray:
        _kw, y0 = plan[name]
        if name in flat_vol_runs:
            return simulate_perf(market, spec, "flat_bs", sigma + (bumps["vol"] if name == "vol_up" else -bumps["vol"]), mc=mc)
        return simulate_perf(markets[name], spec, settings.model, settings.flat_sigma, y0=y0, mc=mc)

    return greeks_on_paths(_Streamed(GREEKS_RUNS, simulate), dfs, spec, mc["antithetic"], bumps, sticky, settings.model)
