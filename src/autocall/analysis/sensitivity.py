"""Coupon sensitivity table: the annual coupon that prices each variant of the reference note at `TARGET_PRICE`.

- All rows run on `REFERENCE_MC` with the same seed, so a paired difference of two coupons (from the per-path
  influences) is much more precise than either standard error.
- Models: `local_vol` (Dupire, the reference), `flat_bs` (one flat vol on the same curves), `bs_basket` and
  `bs_single` (Black-Scholes with flat rate and yield, constant vols and correlations).
- Coupons are annual rates per unit of notional solving pv_par - put_pv + coupon * coupon_annuity = TARGET_PRICE;
  `delta_vs_base_bp` is in bp against the base row; `el_given_loss` is the mean fraction of notional lost given a loss,
  undiscounted; `p_called_y1` is the probability of a call by the first anniversary.
- Realised vol: sd (ddof 1) of daily log returns times sqrt(252); correlation: Pearson on the same returns.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations

import numpy as np
import pandas as pd

from autocall.analysis.config import BASE_SPEC, REFERENCE_MC, TARGET_PRICE
from autocall.analysis.pricer import PricingSettings, discount_factors, price, simulate_perf
from autocall.market import MarketSnapshot
from autocall.mc import price_note, simulate_bs_basket
from autocall.product import AutocallSpec, cashflow_components, mc_estimate, worst_of

CSV_COLUMNS = [
    "variant",
    "parameter",
    "value",
    "model",
    "coupon",
    "coupon_se",
    "delta_vs_base_bp",
    "expected_life",
    "p_called_y1",
    "p_loss",
    "el_given_loss",
    "n_paths",
    "seed",
]

PROTECTION_GRID = (0.50, 0.55, 0.60, 0.65, 0.70, 0.80)
COUPON_BARRIER_GRID = (0.60, 0.70, 0.80, 0.90, 1.00)
MATURITY_GRID = (3, 5, 7, 8)
OBS_PER_YEAR_GRID = (1, 2, 4)
FUNDING_SPREAD_BP = (0, 50, 100)
VOL_SHIFT_POINTS = (-5, -2, 2, 5)  # parallel shift of the quoted vols, vol points
DIV_SHIFT_BP = (-50, 50)
RATE_SHIFT_BP = (-100, 100)
RHO_GRID = (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0)
BASKET_DIV_SHIFT_BP = (-100, 100)
TRADING_DAYS = 252
LOCAL_VOL, FLAT_BS, BS_BASKET, BS_SINGLE = "local_vol", "flat_bs", "bs_basket", "bs_single"




@dataclass(frozen=True, eq=False)
class RealisedStats:
    """Annualised volatilities and correlation matrix of daily log returns over one window."""

    names: tuple[str, ...]
    vols: np.ndarray
    corr: np.ndarray
    mean_log_returns: np.ndarray  # annualised mean of the daily log returns (the realised log drift)
    n_returns: int
    first_return: str
    last_return: str

    @property
    def mean_pairwise_corr(self) -> float:
        n = len(self.names)
        return float(np.mean([self.corr[i, j] for i, j in combinations(range(n), 2)])) if n > 1 else float("nan")

    def to_dict(self) -> dict:
        return {
            "names": list(self.names),
            "vols": {n: float(v) for n, v in zip(self.names, self.vols)},
            "mean_log_returns_annualised": {n: float(v) for n, v in zip(self.names, self.mean_log_returns)},
            "correlation": np.asarray(self.corr, dtype=float).tolist(),
            "mean_pairwise_correlation": self.mean_pairwise_corr,
            "n_returns": int(self.n_returns),
            "first_return_date": self.first_return,
            "last_return_date": self.last_return,
            "annualisation": f"sqrt({TRADING_DAYS})",
        }


def window_start(last_date: pd.Timestamp, years: int) -> pd.Timestamp:
    """Returns dated strictly after this date belong to the last `years` calendar years."""
    return pd.Timestamp(last_date) - pd.DateOffset(years=years)


def cut_at(prices: pd.DataFrame | pd.Series, until) -> pd.DataFrame | pd.Series:
    """Rows dated on or before `until` (None keeps every row)."""
    return prices if until is None else prices[prices.index <= pd.Timestamp(until)]


def realised_stats(prices: pd.DataFrame | pd.Series, start_after: pd.Timestamp | None = None, until=None) -> RealisedStats:
    """Realised volatilities and correlations from daily closes.

    Closes dated after `until` are dropped first; only log returns dated strictly after `start_after` are kept
    (a return carries the date of its later close).
    """
    frame = prices.to_frame() if isinstance(prices, pd.Series) else prices
    frame = cut_at(frame, until)
    ret = np.log(frame).diff().dropna(how="any")
    if start_after is not None:
        ret = ret[ret.index > pd.Timestamp(start_after)]
    if len(ret) < 3:
        raise ValueError("fewer than 3 returns in the window")
    vols = ret.std(ddof=1).to_numpy() * np.sqrt(TRADING_DAYS)
    corr = np.atleast_2d(ret.corr().to_numpy()) if ret.shape[1] > 1 else np.ones((1, 1))
    return RealisedStats(
        names=tuple(str(c) for c in frame.columns),
        vols=vols,
        corr=corr,
        mean_log_returns=ret.mean().to_numpy() * TRADING_DAYS,
        n_returns=int(len(ret)),
        first_return=ret.index[0].date().isoformat(),
        last_return=ret.index[-1].date().isoformat(),
    )


def common_corr(n_assets: int, rho: float) -> np.ndarray:
    """Equicorrelation matrix with unit diagonal."""
    return np.full((n_assets, n_assets), float(rho)) + (1.0 - float(rho)) * np.eye(n_assets)


def flat_rate_and_dividend(market: MarketSnapshot, horizon: float) -> tuple[float, float]:
    """Parity-implied zero rate r = -ln DF(T) / T and dividend yield q = r - ln(F(T) / S) / T at `horizon` years."""
    t = float(horizon)
    r = -float(np.log(np.asarray(market.df(t)))) / t
    q = r - float(np.log(np.asarray(market.fwd(t)) / market.spot)) / t
    return r, q




@dataclass(frozen=True)
class BasketCase:
    """Inputs of a multi-asset (or one-asset) Black-Scholes pricing."""

    name: str
    tickers: tuple[str, ...]
    sigmas: tuple[float, ...]
    corr: tuple[tuple[float, ...], ...]
    rate: float
    div_yields: tuple[float, ...]

    def shifted_dividends(self, shift: float, name: str) -> "BasketCase":
        return BasketCase(name, self.tickers, self.sigmas, self.corr, self.rate, tuple(q + shift for q in self.div_yields))

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "tickers": list(self.tickers),
            "vols": dict(zip(self.tickers, self.sigmas)),
            "correlation": [list(r) for r in self.corr],
            "rate": self.rate,
            "dividend_yields": dict(zip(self.tickers, self.div_yields)),
        }


def basket_case(name: str, stats: RealisedStats, rate: float, div_yield: float, corr: np.ndarray | None = None) -> BasketCase:
    """Basket priced with the realised vols of `stats`, its correlation (or `corr`), flat rate and yield."""
    c = stats.corr if corr is None else corr
    return BasketCase(
        name=name,
        tickers=stats.names,
        sigmas=tuple(float(v) for v in stats.vols),
        corr=tuple(tuple(float(x) for x in row) for row in np.asarray(c, dtype=float)),
        rate=float(rate),
        div_yields=tuple(float(div_yield) for _ in stats.names),
    )


def single_case(name: str, ticker: str, sigma: float, rate: float, div_yield: float) -> BasketCase:
    return BasketCase(name, (ticker,), (float(sigma),), ((1.0,),), float(rate), (float(div_yield),))


@dataclass(frozen=True)
class Variant:
    """One row: a change from the base note/market, or a basket/model comparison."""

    family: str
    parameter: str
    value: float | int | str
    label: str
    spec: AutocallSpec = BASE_SPEC
    model: str = LOCAL_VOL
    vol_shift: float = 0.0  # parallel shift of the quoted implied vols (0.01 = 1 vol point)
    rate_shift: float = 0.0  # continuously compounded zero-rate shift, sticky moneyness
    div_shift: float = 0.0  # continuous dividend-yield shift, sticky moneyness
    funding_spread: float = 0.0
    basket: BasketCase | None = None
    reference: str | None = None  # row_id of the like-for-like comparison row (besides the base row)

    @property
    def row_id(self) -> str:
        return f"{self.family}|{self.parameter}|{self.value}"

    @property
    def market_key(self) -> tuple[float, float, float]:
        return (self.vol_shift, self.rate_shift, self.div_shift)

    @property
    def key(self) -> tuple:
        """Identity of the computation: rows with the same key give bit-identical results."""
        return (self.spec, self.model, self.market_key, self.funding_spread, self.basket)

    @property
    def is_base(self) -> bool:
        return self.model == LOCAL_VOL and self.spec == BASE_SPEC and self.market_key == (0.0, 0.0, 0.0) and self.funding_spread == 0.0

    @property
    def in_tornado(self) -> bool:
        """One-at-a-time changes of the index note under local vol (no model or basket rows)."""
        return self.model == LOCAL_VOL and not self.is_base


def _pct(x: float) -> str:
    return f"{100 * x:g}%"


def trigger_path(spec: AutocallSpec) -> str:
    """Callable triggers as 'a/b/c' in percent, from the spec itself."""
    trig = spec.triggers()
    return "/".join(f"{100 * t:g}" for t in trig[np.isfinite(trig)])


def build_index_variants(base: AutocallSpec = BASE_SPEC) -> list[Variant]:
    """Rows of the SX5E table: one-at-a-time changes of the product and of the market, starting with the base.

    A family that lists the base value in its grid repeats the base row, so each scan reads as a whole.
    """
    v: list[Variant] = [Variant("base", "none", "base", "Base", base)]

    for b in PROTECTION_GRID:
        v.append(Variant("protection_barrier", "protection_barrier", b, f"Protection barrier {_pct(b)}", base.with_(protection_barrier=b)))
    for b in COUPON_BARRIER_GRID:
        v.append(Variant("coupon_barrier", "coupon_barrier", b, f"Coupon barrier {_pct(b)}", base.with_(coupon_barrier=b)))
    for on in (True, False):
        v.append(Variant("memory", "memory", "on" if on else "off", f"Memory {'on' if on else 'off'}", base.with_(memory=on)))

    v.append(Variant("autocall_trigger", "trigger_level", base.autocall_trigger, f"Trigger {_pct(base.autocall_trigger)} flat", base))
    for step in (0.05, 0.10):
        spec = base.with_(trigger_step_down=step)
        v.append(
            Variant("autocall_trigger", "trigger_step_down_per_year", step, f"Trigger step-down {100 * step:g} pts/yr ({trigger_path(spec)})", spec)
        )
    for lvl in (0.95, 1.05):
        v.append(Variant("autocall_trigger", "trigger_level", lvl, f"Trigger {_pct(lvl)} flat", base.with_(autocall_trigger=lvl)))

    for yr in (1, 2, 3):
        v.append(Variant("first_call", "first_call_year", yr, f"First call year {yr}", base.with_(first_call_obs=yr * base.obs_per_year)))
    for m in MATURITY_GRID:
        v.append(Variant("maturity", "maturity_years", m, f"Maturity {m}y", base.with_(maturity_years=m)))

    # First call kept at one year to isolate the frequency, then callable from the first observation.
    freq_name = {1: "Annual", 2: "Semi-annual", 4: "Quarterly"}
    for n in OBS_PER_YEAR_GRID:
        v.append(Variant("observation_frequency", "obs_per_year", n, f"{freq_name[n]} observations, first call 1y", base.with_(obs_per_year=n, first_call_obs=n)))
    for n in OBS_PER_YEAR_GRID[1:]:
        v.append(
            Variant(
                "observation_frequency_early_call",
                "obs_per_year",
                n,
                f"{freq_name[n]} observations, callable from {12 // n}m",
                base.with_(obs_per_year=n, first_call_obs=1),
            )
        )

    for bp in FUNDING_SPREAD_BP:
        v.append(Variant("funding_spread", "funding_spread_bp", bp, f"Issuer funding spread {bp} bp", base, funding_spread=bp / 1e4))
    for vp in VOL_SHIFT_POINTS:
        v.append(Variant("market_vol", "implied_vol_shift_vp", vp, f"Implied vols {vp:+d} vol pts", base, vol_shift=vp / 100.0))
    for bp in DIV_SHIFT_BP:
        v.append(Variant("market_dividend", "dividend_yield_shift_bp", bp, f"Dividend yield {bp:+d} bp", base, div_shift=bp / 1e4))
    for bp in RATE_SHIFT_BP:
        v.append(Variant("market_rate", "zero_rate_shift_bp", bp, f"Zero rates {bp:+d} bp (sticky moneyness)", base, rate_shift=bp / 1e4))
    return v


def build_basket_variants(
    base: AutocallSpec,
    index_ticker: str,
    stats_5y: RealisedStats,
    stats_full: RealisedStats,
    index_5y: RealisedStats,
    index_full: RealisedStats,
    rate: float,
    div_yield: float,
    implied_atm_vol: float,
) -> list[Variant]:
    """Model and basket rows. The like-for-like comparison of a worst-of is the single index priced by flat Black-Scholes at the realised vol of the same window."""
    out: list[Variant] = []
    out.append(Variant("model", "flat_bs_market_curves_atm_vol_5y", implied_atm_vol, "Flat Black-Scholes, 5y ATM-forward vol, market curves", base, model=FLAT_BS))

    sing_atm = single_case("single_index_implied_atm", index_ticker, implied_atm_vol, rate, div_yield)
    out.append(Variant("model", "flat_bs_flat_curves_atm_vol_5y", implied_atm_vol, "Flat Black-Scholes, 5y ATM-forward vol, flat rate and yield", base, model=BS_SINGLE, basket=sing_atm))

    sing5 = single_case("single_index_last_5y", index_ticker, float(index_5y.vols[0]), rate, div_yield)
    singf = single_case("single_index_full_sample", index_ticker, float(index_full.vols[0]), rate, div_yield)
    ref5 = "single_index_realised|window|last_5y"
    reff = "single_index_realised|window|full_sample"
    out.append(Variant("single_index_realised", "window", "last_5y", "Index, flat BS, realised vol last 5y", base, model=BS_SINGLE, basket=sing5))
    out.append(Variant("single_index_realised", "window", "full_sample", "Index, flat BS, realised vol 2000-2026", base, model=BS_SINGLE, basket=singf))

    wo5 = basket_case("worst_of_last_5y", stats_5y, rate, div_yield)
    wof = basket_case("worst_of_full_sample", stats_full, rate, div_yield)
    out.append(Variant("worst_of", "window", "last_5y", "Worst-of, realised vols/correlations last 5y", base, model=BS_BASKET, basket=wo5, reference=ref5))
    out.append(Variant("worst_of", "window", "full_sample", "Worst-of, realised vols/correlations 2000-2026", base, model=BS_BASKET, basket=wof, reference=reff))
    for rho in RHO_GRID:
        case = basket_case(f"worst_of_rho_{rho:g}", stats_5y, rate, div_yield, corr=common_corr(len(stats_5y.names), rho))
        out.append(Variant("worst_of_correlation", "common_rho", rho, f"Worst-of, 5y vols, common rho {rho:g}", base, model=BS_BASKET, basket=case, reference=ref5))
    # Dividend-yield brackets on both windows, each compared with the unshifted worst-of of its window.
    for family, window, case, label in (
        ("worst_of_dividend", "last_5y", wo5, "last 5y"),
        ("worst_of_dividend_full_sample", "full_sample", wof, "full sample"),
    ):
        for bp in BASKET_DIV_SHIFT_BP:
            out.append(
                Variant(
                    family,
                    "stock_dividend_yield_shift_bp",
                    bp,
                    f"Worst-of {label}, stock dividend yields {bp:+d} bp",
                    base,
                    model=BS_BASKET,
                    basket=case.shifted_dividends(bp / 1e4, f"{case.name}_q{bp:+d}bp"),
                    reference=f"worst_of|window|{window}",
                )
            )
    return out




class MarketCache:
    """Base market plus bumped markets, each refitted once (a vol-bumped refit takes seconds)."""

    def __init__(self, base: MarketSnapshot):
        self.base = base
        self._bumped: dict[tuple[float, float, float], MarketSnapshot] = {}

    def get(self, vol_shift: float = 0.0, rate_shift: float = 0.0, div_shift: float = 0.0) -> MarketSnapshot:
        key = (vol_shift, rate_shift, div_shift)
        if key == (0.0, 0.0, 0.0):
            return self.base
        if key not in self._bumped:
            self._bumped[key] = self.base.bumped(vol_shift=vol_shift, rate_shift=rate_shift, div_shift=div_shift, sticky="moneyness")
        return self._bumped[key]


@dataclass
class PathVectors:
    """Per-path quantities behind a row, for paired standard errors of differences."""

    redemption: np.ndarray  # PV of principal paid (par at the ending date less the capital loss)
    annuity: np.ndarray  # PV of one unit of annual coupon rate
    pv_par: np.ndarray  # discount factor at the ending date
    put: np.ndarray  # PV of the capital loss at maturity
    influence: np.ndarray  # per-path influence of the solved coupon (delta method)


def _mean_se(x: np.ndarray, antithetic: bool) -> tuple[float, float]:
    return mc_estimate(x, antithetic)


def note_statistics(perf: np.ndarray, spec: AutocallSpec, df: np.ndarray, antithetic: bool, target: float = TARGET_PRICE) -> tuple[dict, PathVectors]:
    """Solved coupon, lifetime and loss statistics and decomposition of a spec on simulated performances, each mean with its standard error."""
    cf = cashflow_components(perf, spec)
    df = np.asarray(df, dtype=float)
    last = spec.n_obs - 1
    matured = cf.end_obs == last
    final_red = cf.redemption[:, last]
    loss = matured & (final_red < 1.0)
    loss_amt = np.where(loss, 1.0 - final_red, 0.0)
    t_end = spec.obs_times()[cf.end_obs]

    redemption = cf.redemption @ df
    annuity = (cf.coupon_units @ df) / spec.obs_per_year
    pv_par = df[cf.end_obs]
    put = df[last] * loss_amt
    red_mean, red_se = _mean_se(redemption, antithetic)
    ann_mean, ann_se = _mean_se(annuity, antithetic)
    coupon = (target - red_mean) / ann_mean
    influence = -((redemption - red_mean) + coupon * (annuity - ann_mean)) / ann_mean

    p_loss, p_loss_se = _mean_se(loss.astype(float), antithetic)
    if loss.any():
        el = float(loss_amt.mean() / p_loss)
        el_influence = (loss_amt - el * loss) / p_loss
        el_se = _mean_se(el_influence, antithetic)[1]
    else:
        el, el_se = float("nan"), float("nan")
    life, life_se = _mean_se(t_end, antithetic)
    p_called, p_called_se = _mean_se((~matured).astype(float), antithetic)
    p_y1, p_y1_se = _mean_se((~matured & (t_end <= 1.0 + 1e-9)).astype(float), antithetic)
    pv_par_mean, pv_par_se = _mean_se(pv_par, antithetic)
    put_mean, put_se = _mean_se(put, antithetic)

    stats = {
        "coupon": float(coupon),
        "coupon_se": _mean_se(influence, antithetic)[1],
        "expected_life": life,
        "expected_life_se": life_se,
        "p_called_y1": p_y1,
        "p_called_y1_se": p_y1_se,
        "p_called": p_called,
        "p_called_se": p_called_se,
        "p_loss": p_loss,
        "p_loss_se": p_loss_se,
        "el_given_loss": el,
        "el_given_loss_se": el_se,
        "redemption_leg": red_mean,
        "redemption_leg_se": red_se,
        "coupon_annuity": ann_mean,
        "coupon_annuity_se": ann_se,
        "pv_par": pv_par_mean,
        "pv_par_se": pv_par_se,
        "put_pv": put_mean,
        "put_pv_se": put_se,
        "end_probability": (np.bincount(cf.end_obs, minlength=spec.n_obs) / cf.end_obs.size).tolist(),
    }
    return stats, PathVectors(redemption, annuity, pv_par, put, influence)


def _basket_perf(case: BasketCase, spec: AutocallSpec, mc: dict) -> tuple[np.ndarray, np.ndarray]:
    """Worst-of performance (n_paths, n_obs) and flat-rate discount factors for a basket case."""
    obs = spec.obs_times()
    assets = simulate_bs_basket(
        np.asarray(case.sigmas), np.asarray(case.corr), case.rate, np.asarray(case.div_yields), obs, mc["n_paths"], mc["seed"], mc["antithetic"]
    )
    return worst_of(assets), np.exp(-case.rate * obs)


def evaluate(variant: Variant, markets: MarketCache, mc: dict = REFERENCE_MC, target: float = TARGET_PRICE) -> tuple[dict, PathVectors]:
    """Statistics of one variant. Index rows go through `pricer.price`; the other statistics are computed on the same paths and must agree with its coupon, standard error and expected life."""
    spec, anti = variant.spec, mc["antithetic"]
    if variant.model in (LOCAL_VOL, FLAT_BS):
        market = markets.get(*variant.market_key)
        settings = PricingSettings(model=variant.model, funding_spread=variant.funding_spread, target_price=target)
        out = price(market, spec, settings, mc)
        perf = simulate_perf(market, spec, variant.model, out["flat_sigma"], mc=mc)
        df = discount_factors(market, spec, variant.funding_spread)
    elif variant.model in (BS_BASKET, BS_SINGLE):
        if variant.basket is None:
            raise ValueError("basket variants need a BasketCase")
        perf, df = _basket_perf(variant.basket, spec, mc)
        out = price_note(perf, spec, df, anti, target)
    else:
        raise ValueError(f"unknown model {variant.model!r}")
    stats, paths = note_statistics(perf, spec, df, anti, target)
    for ours, theirs in (("coupon", "coupon"), ("coupon_se", "coupon_stderr"), ("expected_life", "expected_life_years")):
        if not np.isclose(stats[ours], out[theirs], rtol=1e-9, atol=1e-12):
            raise AssertionError(f"{variant.row_id}: {ours} {stats[ours]!r} disagrees with the pricer {out[theirs]!r}")
    if not np.isclose(stats["redemption_leg"], stats["pv_par"] - stats["put_pv"], rtol=0, atol=1e-12):
        raise AssertionError(f"{variant.row_id}: redemption leg is not pv_par - put_pv")
    stats["flat_sigma"] = out.get("flat_sigma")
    return stats, paths


def paired_se(a: np.ndarray, b: np.ndarray, antithetic: bool) -> float:
    """Standard error of mean(a) - mean(b) when a and b are per-path values on the same sample layout."""
    return mc_estimate(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), antithetic)[1]


@dataclass
class RowResult:
    variant: Variant
    stats: dict
    delta_vs_base_bp: float = 0.0
    delta_vs_base_se_bp: float = 0.0
    decomposition_vs_base: dict = field(default_factory=dict)  # name -> (difference, paired se)
    delta_vs_reference_bp: float | None = None
    delta_vs_reference_se_bp: float | None = None

    @property
    def coupon(self) -> float:
        return self.stats["coupon"]

    def record(self, mc: dict) -> dict:
        """CSV row (the columns of `CSV_COLUMNS`)."""
        v, s = self.variant, self.stats
        return {
            "variant": v.family,
            "parameter": v.parameter,
            "value": v.value,
            "model": v.model,
            "coupon": s["coupon"],
            "coupon_se": s["coupon_se"],
            "delta_vs_base_bp": self.delta_vs_base_bp,
            "expected_life": s["expected_life"],
            "p_called_y1": s["p_called_y1"],
            "p_loss": s["p_loss"],
            "el_given_loss": s["el_given_loss"],
            "n_paths": int(mc["n_paths"]),
            "seed": int(mc["seed"]),
        }


@dataclass
class SensitivityRun:
    rows: list[RowResult]
    influence: dict[tuple, np.ndarray]  # variant key -> per-path influence of the coupon
    mc: dict
    seconds: float = 0.0

    @property
    def by_id(self) -> dict[str, RowResult]:
        return {r.variant.row_id: r for r in self.rows}

    @property
    def base(self) -> RowResult:
        return self.rows[0]

    def paired_delta(self, id_a: str, id_b: str) -> tuple[float, float]:
        """(coupon_a - coupon_b, paired standard error) in basis points."""
        ra, rb = self.by_id[id_a], self.by_id[id_b]
        d = (ra.coupon - rb.coupon) * 1e4
        se = paired_se(self.influence[ra.variant.key], self.influence[rb.variant.key], self.mc["antithetic"]) * 1e4
        return d, se


def run_variants(variants: list[Variant], markets: MarketCache, mc: dict = REFERENCE_MC, target: float = TARGET_PRICE, log=None) -> SensitivityRun:
    """Evaluate every variant (identical computations once) and attach paired differences; the first variant must be the base row."""
    import time

    t0 = time.perf_counter()
    if not variants or not variants[0].is_base:
        raise ValueError("the first variant must be the base row")
    anti = mc["antithetic"]
    results: dict[tuple, RowResult] = {}
    influence: dict[tuple, np.ndarray] = {}
    base_paths: PathVectors | None = None
    rows: list[RowResult] = []
    for v in variants:
        if v.key not in results:
            ts = time.perf_counter()
            stats, paths = evaluate(v, markets, mc, target)
            if base_paths is None:
                base_paths, base_coupon = paths, stats["coupon"]
            row = RowResult(v, stats)
            row.delta_vs_base_bp = (stats["coupon"] - base_coupon) * 1e4
            row.delta_vs_base_se_bp = paired_se(paths.influence, base_paths.influence, anti) * 1e4
            row.decomposition_vs_base = {
                name: (float(np.mean(getattr(paths, name)) - np.mean(getattr(base_paths, name))), paired_se(getattr(paths, name), getattr(base_paths, name), anti))
                for name in ("redemption", "annuity", "pv_par", "put")
            }
            # Value of the change to the investor at the base coupon, per unit of notional.
            pv_variant = paths.redemption + base_coupon * paths.annuity
            pv_base = base_paths.redemption + base_coupon * base_paths.annuity
            row.decomposition_vs_base["price_at_base_coupon"] = (float(pv_variant.mean() - pv_base.mean()), paired_se(pv_variant, pv_base, anti))
            results[v.key] = row
            influence[v.key] = paths.influence  # the other path vectors are only needed against the base row
            if log:
                log(f"  {v.row_id:62s} coupon {100 * stats['coupon']:7.3f}%  ({time.perf_counter() - ts:5.1f}s)")
        rows.append(replace(results[v.key], variant=v))
    run = SensitivityRun(rows, influence, dict(mc))
    for r in rows:
        if r.variant.reference is not None:
            r.delta_vs_reference_bp, r.delta_vs_reference_se_bp = run.paired_delta(r.variant.row_id, r.variant.reference)
    run.seconds = time.perf_counter() - t0
    return run


def to_frame(run: SensitivityRun) -> pd.DataFrame:
    return pd.DataFrame([r.record(run.mc) for r in run.rows], columns=CSV_COLUMNS)




def _check(name: str, expectation: str, passed: bool, evidence: dict) -> dict:
    return {"name": name, "expectation": expectation, "passed": bool(passed), "evidence": evidence}


def sanity_checks(run: SensitivityRun) -> list[dict]:
    """Directional expectations tested on the measured rows, with paired z-scores."""
    rid = lambda fam, par, val: f"{fam}|{par}|{val}"
    rows = run.by_id
    base_id = run.base.variant.row_id
    out: list[dict] = []

    def vs_base(row_id: str) -> dict:
        d, se = run.paired_delta(row_id, base_id)
        return {"delta_bp": d, "paired_se_bp": se, "z": d / se if se > 0 else float("inf")}

    def signed(name: str, expectation: str, ids: list[str], sign: int) -> None:
        ev = {i: vs_base(i) for i in ids}
        out.append(_check(name, expectation, all(np.sign(e["delta_bp"]) == sign and abs(e["z"]) > 3 for e in ev.values()), ev))

    signed("protection_barrier_down", "lower protection barrier -> lower coupon", [rid("protection_barrier", "protection_barrier", b) for b in (0.50, 0.55)], -1)
    signed("protection_barrier_up", "higher protection barrier -> higher coupon", [rid("protection_barrier", "protection_barrier", b) for b in (0.65, 0.70, 0.80)], 1)
    signed("memory_off", "memory off -> higher coupon", [rid("memory", "memory", "off")], 1)
    signed("coupon_barrier_down", "lower coupon barrier -> lower coupon (more coupons paid)", [rid("coupon_barrier", "coupon_barrier", b) for b in (0.60, 0.70)], -1)
    signed("vol_up", "higher implied vols -> higher coupon", [rid("market_vol", "implied_vol_shift_vp", s) for s in (2, 5)], 1)
    signed("vol_down", "lower implied vols -> lower coupon", [rid("market_vol", "implied_vol_shift_vp", s) for s in (-2, -5)], -1)
    signed("dividend_up", "higher dividend yield -> higher coupon", [rid("market_dividend", "dividend_yield_shift_bp", 50)], 1)
    signed("dividend_down", "lower dividend yield -> lower coupon", [rid("market_dividend", "dividend_yield_shift_bp", -50)], -1)
    signed("funding_spread_up", "higher issuer funding spread -> higher coupon (lower PV of the same cash flows)", [rid("funding_spread", "funding_spread_bp", b) for b in (50, 100)], 1)

    base_s = run.base.stats
    for step in (0.05, 0.10):
        i = rid("autocall_trigger", "trigger_step_down_per_year", step)
        s = rows[i].stats
        ev = {
            "coupon": vs_base(i),
            "p_called": {"base": base_s["p_called"], "variant": s["p_called"], "variant_se": s["p_called_se"]},
            "expected_life": {"base": base_s["expected_life"], "variant": s["expected_life"], "variant_se": s["expected_life_se"]},
            "p_loss": {"base": base_s["p_loss"], "variant": s["p_loss"], "variant_se": s["p_loss_se"]},
            "decomposition_vs_base": {k: {"difference": d, "paired_se": se} for k, (d, se) in rows[i].decomposition_vs_base.items()},
        }
        passed = s["p_called"] > base_s["p_called"] and s["expected_life"] < base_s["expected_life"] and ev["coupon"]["delta_bp"] < 0
        out.append(_check(f"step_down_{int(round(step * 100))}", "step-down trigger -> more early calls, shorter life, lower coupon", passed, ev))

    rho_ids = [rid("worst_of_correlation", "common_rho", r) for r in RHO_GRID if rid("worst_of_correlation", "common_rho", r) in rows]
    if len(rho_ids) > 1:
        steps = {f"{a.split('|')[-1]}->{b.split('|')[-1]}": dict(zip(("delta_bp", "paired_se_bp"), run.paired_delta(b, a))) for a, b in zip(rho_ids[:-1], rho_ids[1:])}
        out.append(_check("worst_of_correlation", "lower correlation -> higher worst-of coupon", all(e["delta_bp"] < 0 for e in steps.values()), steps))
    return out




def surface_tail_probability(market: MarketSnapshot, x: float, horizon: float, h: float = 1e-4) -> float:
    """Risk-neutral P(S_T < x F(T)) from the fitted surface.

    p(x) = x N(-d2) - N(-d1) is the put per unit of forward at strike x F with the surface vol at k = ln x;
    the probability is dp/dx (central difference, relative step h).
    """
    from scipy.special import ndtr

    def put(y: float) -> float:
        sd = float(np.asarray(market.surface.implied_vol(np.array([np.log(y)]), horizon))[0]) * np.sqrt(horizon)
        d1 = (-np.log(y) + 0.5 * sd**2) / sd
        return float(y * ndtr(-(d1 - sd)) - ndtr(-d1))

    return (put(x * (1 + h)) - put(x * (1 - h))) / (2 * x * h)
