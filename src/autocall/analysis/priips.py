"""PRIIPs-type risk and cost estimate of the reference note: market risk measure (Category 3), credit risk
measure, summary risk indicator (SRI), entry cost and reduction in yield.

The formulas follow Delegated Regulation (EU) 2017/653 (Annex II, Annex VI) in the UK onshored text of the FCA
Handbook as of 2026-10-27; readings where the text is silent are in `INTERPRETATIONS`. The performance scenarios
(Annex IV) are not implemented, and the output is an estimate of PRIIPs type, not a regulatory KID (`LABEL`).

Per unit of notional (issued at par, amount invested 1); times in years from the valuation date; discount factors
and forwards come from the market snapshot (parity-implied curves, not an ECB curve).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from autocall.backtest.history import target_closing_days
from autocall.product import AutocallSpec, cashflow_components

LABEL = "estimate of PRIIPs type, not a regulatory KID"

FCA_ANNEX_II_URL = "https://handbook.fca.org.uk/techstandards/PRIIPs/2017/reg_del_2017_653_oj/annex02.html"
FCA_ANNEX_IV_URL = "https://handbook.fca.org.uk/techstandards/PRIIPs/2017/reg_del_2017_653_oj/annex04.html"
FCA_ANNEX_VI_URL = "https://handbook.fca.org.uk/techstandards/PRIIPs/2017/reg_del_2017_653_oj/annex06.html"
FCA_POINT_17_FORMULA_URL = "https://api.prod.handbook.fca.org.uk/files/graphic/PRIIPS_2017_653_Annex_II_point_17_formula.png"
FCA_POINT_22_FORMULA_URL = "https://api.prod.handbook.fca.org.uk/files/graphic/PRIIPS_2017_653_Annex_II_point_22_formula.png"
EU_2017_653_ELI = "https://eur-lex.europa.eu/eli/reg_del/2017/653/oj"
EU_2021_2268_ELI = "https://eur-lex.europa.eu/eli/reg_del/2021/2268/oj"
TEXT_RETRIEVED_ON = "2026-10-27"

# Annex II Part 1 point 2: VEV boundaries between the seven MRM classes.
MRM_BOUNDARIES = (0.005, 0.05, 0.12, 0.20, 0.30, 0.80)
VAR_CONFIDENCE = 0.975  # Annex II Part 1 points 1 and 16
MIN_SIMULATIONS = 10_000  # Annex II Part 1 point 19
HISTORY_YEARS = 5  # Annex II Part 1 point 22(a): "the past 5 years"
MAX_HISTORY_LAG_DAYS = 7  # calendar days; a project limit, not in the RTS
VEV_CONSTANT = 3.842  # Annex II Part 1 point 17 formula
VEV_Z = 1.96  # Annex II Part 1 point 17 formula

# Annex II Part 3 point 52: SRI by CRM class (rows CR1..CR6) and MRM class (columns MR1..MR7).
SRI_TABLE = (
    (1, 2, 3, 4, 5, 6, 7),
    (1, 2, 3, 4, 5, 6, 7),
    (3, 3, 3, 4, 5, 6, 7),
    (5, 5, 5, 5, 5, 6, 7),
    (5, 5, 5, 5, 5, 6, 7),
    (6, 6, 6, 6, 6, 6, 7),
)
# Annex II Part 2 point 42: adjusted credit quality step for a maturity (or RHP when there is no maturity)
# (up to one year, from one year up to 12 years, above 12 years).
ADJUSTED_CREDIT_QUALITY_STEP = {0: (0, 0, 0), 1: (1, 1, 1), 2: (1, 2, 2), 3: (2, 3, 3), 4: (3, 4, 5), 5: (4, 5, 6), 6: (6, 6, 6)}
# Annex II Part 2 point 45: adjusted credit quality step -> credit risk measure.
CRM_BY_ADJUSTED_STEP = {0: 1, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}
# Annex II Part 2 points 50 (subordinated claim, + 2 classes) and 51 (own funds, + 3 classes).
CRM_INCREASE_BY_RANK = {"senior": 0, "subordinated": 2, "own_funds": 3}
DERIVATIVE_BASED_PERFORMANCE = 0.03  # Annex VI point 71(c)

RTS_REFERENCE = {
    "regulation": "Commission Delegated Regulation (EU) 2017/653 (PRIIPs RTS: KID presentation, content, review and revision)",
    "label": LABEL,
    "text_used": {
        "source": "FCA Handbook, Technical Standards: UK onshored copy of Commission Delegated Regulation (EU) 2017/653",
        "annex_ii_url": FCA_ANNEX_II_URL,
        "annex_ii_page_last_updated": "2022-03-25",
        "annex_vi_url": FCA_ANNEX_VI_URL,
        "annex_vi_page_last_updated": "2022-06-24",
        "annex_ii_point_17_formula_image": FCA_POINT_17_FORMULA_URL,
        "annex_ii_point_22_formula_image": FCA_POINT_22_FORMULA_URL,
        "retrieved_on": TEXT_RETRIEVED_ON,
        "retrieval": "read-only web fetch; the point 17 and point 22 formulas are images on that page and were read from the images",
    },
    "eu_text": {
        "consolidated_eli": EU_2017_653_ELI,
        "amending_act": "Commission Delegated Regulation (EU) 2021/2268 (performance scenarios, costs and other amendments)",
        "amending_act_eli": EU_2021_2268_ELI,
        "retrieved": False,
        "reason": "EUR-Lex returned an empty page to a read-only fetch of the ELI, CELEX HTML and Official Journal PDF URLs of both acts on 2026-10-27",
    },
    "differences_eu_vs_uk": (
        "Not verified: the EU text was not retrieved, so the EU wording of the points used here (and any change made by "
        "Delegated Regulation (EU) 2021/2268 to Annex II or Annex VI) could not be compared. Seen in the UK copy of Annex II: points "
        "that refer to UK law or to UK annexes, namely 4(b) (Category 1 defined through the Financial Services and Markets Act 2000 "
        "(Regulated Activities) Order 2001), 7A (benchmarks or proxies, referring to an Annex 4A), 37 and 37A (ECAIs registered with "
        "ESMA or the FCA), 43(a), 46, 47, 49 and 51 ('IP completion day', UK law); whether the EU text has the same points is not "
        "verified. None of them changes the formulas of points 16-22 or the tables of points 2, 42, 45 and 52 used here. Annex IV "
        "(performance scenarios) is marked '[deleted]' (page last updated 2022-03-25), so the UK copy cannot stand in for the EU "
        "Annex IV as amended in 2021."
    ),
    "points_used": {
        "annex_ii_point_1": "market risk = annualised volatility corresponding to the VaR at 97.5 % over the recommended holding period",
        "annex_ii_point_2": "MRM class table on the VEV: < 0,5 %; 0,5-5,0 %; 5,0-12 %; 12-20 %; 20-30 %; 30-80 %; > 80 %",
        "annex_ii_point_6": "Category 3: values reflect the underlying prices but not as a constant multiple (at least 2 years of daily prices)",
        "annex_ii_point_16": "VaR in price space from the distribution of PRIIP values at the end of the RHP; value at 97.5 % confidence, discounted with the expected risk-free discount factor",
        "annex_ii_point_17": "VEV = {sqrt(3,842 - 2 * ln(VaR_PRICE SPACE)) - 1,96} / sqrt(T), T = RHP in years, or the period until the call when the product is called before the end of the RHP according to the simulation",
        "annex_ii_point_18": "class from the VEV via point 2 (one class higher with monthly prices only: not the case here, daily prices)",
        "annex_ii_point_19": "the minimum number of simulations is 10000",
        "annex_ii_point_20": "bootstrap of the observed distribution of returns, with replacement",
        "annex_ii_point_22": "(a) log return of each observed period in the past 5 years; (b) one observed period drawn per simulated period, reuse allowed; (c) sum and correct to the risk-neutral expectation: Return = E[Return_risk-neutral] - E[Return_measured] - 0,5 sigma^2 N - rho sigma sigma_ccy N; (d) price = exponential of the return",
        "annex_ii_points_42_44_45": "credit quality step adjusted to the maturity (point 42 table), then mapped to a CRM 1-6 (point 45 table)",
        "annex_ii_points_50_51": "CRM + 2 classes for a claim subordinate to senior creditors; + 3 for own funds",
        "annex_ii_point_52": "SRI from the CRM (rows) and MRM (columns) table",
        "annex_vi_point_37": "the difference between the price and the fair value of the product is an estimation of the entry costs",
        "annex_vi_points_38_40d": "fair value is an exit price; the fair value policy takes into account the issuer credit risk (point 40(d))",
        "annex_vi_points_70_72": "summary cost indicator = i - r, r the annual IRR of the gross payments and the benefit payments net of costs, i the IRR of the cost-free scenario (gross payments reduced by the costs)",
        "annex_vi_point_71c": "for derivative-based PRIIPs the performance shall be 3 %",
        "annex_vi_point_90": "costs shown for 10000 EUR; for derivative-based PRIIPs they may be shown only at maturity or at the end of the RHP",
    },
    "not_implemented": {
        "annex_iv_performance_scenarios": "EU text (as amended by 2021/2268) not retrieved; deleted in the UK copy",
        "annex_ii_point_23": "curve simulation (PCA): rates are not simulated, the snapshot curves are used (INTERPRETATIONS)",
        "annex_ii_point_24": "unconditional capital protection: not applicable, the note has no unconditional protection",
    },
}

SCENARIOS_NOT_IMPLEMENTED = {
    "status": "not_implemented",
    "reason": (
        "Annex IV (performance scenarios: stress, unfavourable, moderate, favourable) as amended by Delegated Regulation (EU) 2021/2268 "
        "could not be read (EUR-Lex returned empty pages on 2026-10-27), and the FCA Handbook copy of Annex IV is marked '[deleted]'. "
        "No verified text gives the percentiles, the drift or the stress method, so no scenario is published."
    ),
    "label": LABEL,
}

INTERPRETATIONS = [
    "MRM class boundaries (Annex II point 2): the text pins only the two ends ('< 0,5 %' for class 1, '> 80 %' for class 7); an interior "
    "boundary (5, 12, 20, 30 %) is read as belonging to the lower class, so the classes are [0,5; 5], (5; 12], (12; 20], (20; 30], (30; 80].",
    "VaR (Annex II point 16): 'the value of the PRIIP at a confidence level of 97,5 %' is read as the empirical 2.5 % quantile (inverted "
    "empirical CDF: the k-th smallest simulated value, k = ceil(0.025 n)) of the discounted values, per unit of amount invested (par).",
    "Value at the end of the RHP of a path called early (point 16): the cash received at the call is assumed reinvested at the risk-free forward "
    "rate until the end of the RHP, so discounting it from the end of the RHP is discounting it from its payment date: the discounted value of a path "
    "is the sum of its cash flows times the snapshot discount factors of their dates (autocall.product, no payment lag).",
    "Holding period in the VEV (point 17): T is the RHP unless the simulated path that carries the VaR is called before the end of the RHP, "
    "in which case T is that path's time to call.",
    "Risk-neutral correction (point 22(c)): the corrected log return to a date is the sum of the N bootstrapped daily returns plus "
    "E[Return_risk-neutral] - E[Return_measured] - 0,5 sigma^2 N (quanto term 0: the index and the note are in EUR). The text does not define "
    "N or the two expectations; read here as N = number of simulated periods to the date, E[Return_measured] = N x the mean observed daily log "
    "return, sigma = the standard deviation of the observed daily log returns (population, ddof 0: the distribution the bootstrap samples), and "
    "E[Return_risk-neutral] = ln(F(t)/S0) on the snapshot forward curve, so that the simulated index has the forward as its expectation up to "
    "the higher cumulants of the daily returns (checked: drift_check).",
    "Path dependence: the correction is applied at every observation date with that date's N, on the running sum of the same draws, so an "
    "autocall observation sees a consistent path.",
    "Simulated periods per year: the number of observed returns in the 5-year window divided by 5 (a few Yahoo days are missing from the "
    "processed history, so some observed returns span two trading days; counting periods the same way keeps the annual variance).",
    "Curves (point 21 and 23): rates are not simulated; discount factors and forwards are those of the snapshot (parity-implied).",
    "Credit (Annex II Part 2): the credit quality step is an input assumption (no ECAI assessment exists for a hypothetical issuer); the "
    "maturity bucket of point 42 is read as: up to one year inclusive, then above one year up to 12 years inclusive, then above 12 years.",
    "Reduction in yield (Annex VI points 70-72): r = the stated performance (the IRR of the gross payment and the benefit net of costs), i = the "
    "IRR when the gross payment is reduced by the entry cost (point 72(a)); the only cost is the entry cost of point 37 (no exit, recurring "
    "or transaction cost is modelled).",
]


# Market risk measure (Annex II Part 1)
def mrm_class(vev: float) -> int:
    """MRM class 1-7 of a VaR-equivalent volatility (Annex II Part 1 point 2).

    An interior boundary belongs to the lower class: 5 % -> 2, 12 % -> 3, 80 % -> 6.
    """
    v = float(vev)
    if math.isnan(v):
        raise ValueError("VEV is NaN")
    if v < MRM_BOUNDARIES[0]:
        return 1
    for k, upper in enumerate(MRM_BOUNDARIES[1:], start=2):
        if v <= upper:
            return k
    return 7


def vev_from_var(var_price_space: float, holding_years: float) -> float:
    """VaR-equivalent volatility (Annex II Part 1 point 17):

        VEV = {sqrt(3,842 - 2 * ln(VaR_PRICE SPACE)) - 1,96} / sqrt(T)

    `var_price_space` per unit invested, `holding_years` = T. A VaR of zero or below (total loss) gives +inf.
    """
    t = float(holding_years)
    if not t > 0.0:
        raise ValueError("holding period must be positive")
    v = float(var_price_space)
    if v <= 0.0:
        return math.inf
    inside = VEV_CONSTANT - 2.0 * math.log(v)
    if inside < 0.0:
        raise ValueError(f"VaR {v} is outside the domain of the point 17 formula (3,842 - 2 ln VaR < 0)")
    return (math.sqrt(inside) - VEV_Z) / math.sqrt(t)


def var_order_index(n: int, confidence: float = VAR_CONFIDENCE) -> int:
    """0-based rank of the VaR among n sorted values: k-th smallest, k = ceil((1 - confidence) n)."""
    if n < 1:
        raise ValueError("no values")
    k = math.ceil(round((1.0 - confidence) * n, 9))  # round: (1 - 0.975) * 10000 is 250.00000000000003 in floating point
    return max(k, 1) - 1


def var_price_space(values: np.ndarray, amount_invested: float = 1.0, confidence: float = VAR_CONFIDENCE) -> tuple[float, int]:
    """VaR in price space (Annex II Part 1 point 16): the empirical 2.5 % quantile of discounted values.

    Returns (VaR per unit invested, index of the path that carries it).
    """
    v = np.asarray(values, dtype=float)
    k = var_order_index(v.size, confidence)
    idx = int(np.argpartition(v, k)[k])
    return float(v[idx]) / float(amount_invested), idx


@dataclass(frozen=True)
class ReturnWindow:
    """Observed daily log returns of the past `years` years (Annex II Part 1 point 22(a))."""

    log_returns: np.ndarray
    first_close_date: date
    last_close_date: date
    valuation_date: date
    years: int
    n_rows_after_valuation_date_ignored: int
    n_returns_spanning_missing_trading_days: int

    @property
    def n_returns(self) -> int:
        return int(self.log_returns.size)

    @property
    def mean(self) -> float:
        return float(self.log_returns.mean())

    @property
    def std(self) -> float:
        """Population standard deviation (ddof 0), the distribution the bootstrap draws from."""
        return float(self.log_returns.std())

    @property
    def periods_per_year(self) -> float:
        return self.n_returns / self.years

    @property
    def annualised_volatility(self) -> float:
        return self.std * math.sqrt(self.periods_per_year)


def history_window(prices: pd.Series, valuation_date: date | str, years: int = HISTORY_YEARS) -> ReturnWindow:
    """Log returns of each observed period in the past `years` years (Annex II Part 1 point 22(a)).

    Closes from `valuation_date - years` to `valuation_date`, both inclusive. Raises when the window is not covered
    within `MAX_HISTORY_LAG_DAYS` at either end (`periods_per_year` would be wrong) or holds fewer than two closes."""
    val = pd.Timestamp(valuation_date).normalize()
    s = pd.Series(prices, dtype=float).sort_index()
    s.index = pd.DatetimeIndex(s.index).normalize()
    after = int((s.index > val).sum())
    start = val - pd.DateOffset(years=years)
    w = s[(s.index >= start) & (s.index <= val)]
    if len(w) < 2:
        raise ValueError(f"fewer than two closes between {start.date()} and {val.date()}")
    if not (w.to_numpy() > 0).all():
        raise ValueError("non-positive close in the window")
    lag = (val - w.index[-1]).days
    if lag > MAX_HISTORY_LAG_DAYS:
        raise ValueError(f"the last close ({w.index[-1].date()}) is {lag} days before the valuation date {val.date()}")
    head = (w.index[0] - start).days
    if head > MAX_HISTORY_LAG_DAYS:
        raise ValueError(f"the first close ({w.index[0].date()}) is {head} days after the start of the window {start.date()}: the history does not cover {years} years")
    closing = target_closing_days(range(w.index[0].year, w.index[-1].year + 1))
    d = w.index.to_numpy().astype("datetime64[D]")
    spans = np.busday_count(d[:-1], d[1:], holidays=closing.to_numpy().astype("datetime64[D]"))
    return ReturnWindow(
        log_returns=np.diff(np.log(w.to_numpy())),
        first_close_date=w.index[0].date(),
        last_close_date=w.index[-1].date(),
        valuation_date=val.date(),
        years=int(years),
        n_rows_after_valuation_date_ignored=after,
        n_returns_spanning_missing_trading_days=int((spans > 1).sum()),
    )


def simulation_periods(obs_times: np.ndarray, periods_per_year: float) -> np.ndarray:
    """Simulated daily periods from the valuation date to each observation date: round(t x periods_per_year)."""
    n = np.rint(np.asarray(obs_times, dtype=float) * periods_per_year).astype(np.int64)
    if n[0] < 1 or np.any(np.diff(n) < 1):
        raise ValueError("observation dates must be at least one simulated period apart")
    return n


def bootstrap_performance(
    log_returns: np.ndarray,
    periods: np.ndarray,
    log_forward: np.ndarray,
    n_sims: int,
    seed: int,
) -> np.ndarray:
    """Simulated index performance S(t_k)/S0 at the observation dates, shape (n_sims, n_obs) (Annex II Part 1 points 20, 22(b)-(d)).

    Each simulated period draws one observed period with replacement; the draws are summed to each observation date
    and corrected by + ln(F(t_k)/S0) - N_k mean - 0,5 var N_k (no quanto term); the performance is the exponential.
    `periods` = N_k (strictly increasing), `log_forward` = ln(F(t_k)/S0).
    """
    r = np.asarray(log_returns, dtype=float)
    n_k = np.asarray(periods, dtype=np.int64)
    lf = np.asarray(log_forward, dtype=float)
    if n_k.shape != lf.shape:
        raise ValueError("periods and log_forward must have one entry per observation date")
    if n_k[0] < 1 or np.any(np.diff(n_k) < 1):
        raise ValueError("periods must be positive and strictly increasing")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, r.size, size=(int(n_sims), int(n_k[-1])), dtype=np.int32)
    starts = np.concatenate(([0], n_k[:-1]))
    summed = np.cumsum(np.add.reduceat(r[idx], starts, axis=1), axis=1)
    nf = n_k.astype(float)
    corrected = summed + lf - nf * r.mean() - 0.5 * r.var() * nf
    return np.exp(corrected)


@dataclass(frozen=True)
class RunSample:
    """One simulation run of the Category 3 method on one seed."""

    seed: int
    values: np.ndarray  # (n_sims,) discounted value per unit of notional (autocall.product cash flows x snapshot DF)
    end_time_years: np.ndarray  # (n_sims,) time of the last cash flow (call or maturity)
    terminal_over_forward: np.ndarray  # (n_sims,) S(T)/F(T) at the last observation date (linear forward check)
    perf_mean: np.ndarray  # (n_obs,) mean simulated S(t_k)/S0 (drift check)
    perf_var: np.ndarray  # (n_obs,) variance (ddof 1) of S(t_k)/S0


def simulate_run(
    window: ReturnWindow,
    spec: AutocallSpec,
    coupon_rate: float,
    discount_factors: np.ndarray,
    forward_ratio: np.ndarray,
    n_sims: int,
    seed: int,
) -> RunSample:
    """Bootstrap the index to the observation dates and value the note path by path.

    `discount_factors` and `forward_ratio` (= F(t_k)/S0) are given at `spec.obs_times()`.
    """
    obs = spec.obs_times()
    fr = np.asarray(forward_ratio, dtype=float)
    df = np.asarray(discount_factors, dtype=float)
    perf = bootstrap_performance(window.log_returns, simulation_periods(obs, window.periods_per_year), np.log(fr), n_sims, seed)
    comps = cashflow_components(perf, spec)
    return RunSample(
        seed=int(seed),
        values=comps.cashflows(spec, coupon_rate) @ df,
        end_time_years=obs[comps.end_obs],
        terminal_over_forward=perf[:, -1] / fr[-1],
        perf_mean=perf.mean(axis=0),
        perf_var=perf.var(axis=0, ddof=1),
    )


def run_vev(sample_values: np.ndarray, end_time_years: np.ndarray, rhp_years: float) -> dict:
    var, idx = var_price_space(sample_values)
    t_end = float(end_time_years[idx])
    called_early = t_end < rhp_years - 1e-12
    t = t_end if called_early else float(rhp_years)
    return {"var_price_space": var, "holding_years": t, "var_path_called_before_rhp": bool(called_early), "vev": vev_from_var(var, t)}


def boundary_proximity(vev: float, se: float) -> dict:
    b = min(MRM_BOUNDARIES, key=lambda x: abs(x - vev))
    dist = abs(vev - b)
    return {
        "nearest_boundary": b,
        "distance": dist,
        "z_to_nearest_boundary": dist / se if se > 0 else math.inf,
        "within_2se_of_boundary": bool(dist < 2.0 * se),
        "class_at_minus_2se": mrm_class(vev - 2.0 * se),
        "class_at_plus_2se": mrm_class(vev + 2.0 * se),
    }


def empirical_quantiles(values: np.ndarray, quantiles: tuple[float, ...]) -> np.ndarray:
    """Inverted empirical CDF at each level q: the k-th smallest value, k = ceil(q n), as for the VaR."""
    v = np.sort(np.asarray(values, dtype=float))
    return np.array([v[var_order_index(v.size, 1.0 - q)] for q in quantiles])


QUANTILE_INTERVAL_Z = 1.96  # two-sided 95 %


def quantile_intervals(values: np.ndarray, quantiles: tuple[float, ...], z: float = QUANTILE_INTERVAL_Z) -> np.ndarray:
    """Distribution-free 95 % interval of each quantile, shape (len(quantiles), 2).

    Bounds are the sample quantiles at q -/+ z sqrt(q (1 - q) / n), clipped to [1/n, 1]; they stay valid where the
    quantile function jumps, at the edge of an atom of the value distribution."""
    v = np.asarray(values, dtype=float)
    n = v.size
    levels = []
    for q in quantiles:
        s = z * math.sqrt(q * (1.0 - q) / n)
        levels += [max(q - s, 1.0 / n), min(q + s, 1.0)]
    return empirical_quantiles(v, tuple(levels)).reshape(len(quantiles), 2)


def _pooled_with_batch_se(per_run: np.ndarray, pooled: float) -> dict:
    x = np.asarray(per_run, dtype=float)
    return {"value": float(pooled), "stderr": float(x.std(ddof=1) / math.sqrt(x.size))}


def category3_estimate(
    window: ReturnWindow,
    spec: AutocallSpec,
    coupon_rate: float,
    discount_factors: np.ndarray,
    forward_ratio: np.ndarray,
    rhp_years: float,
    n_sims: int,
    seeds: list[int],
    quantiles: tuple[float, ...] = (0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90),
    keep_samples: bool = False,
) -> dict:
    """Category 3 market risk measure (Annex II Part 1 points 16-22) on one independent run of `n_sims` per seed.

    The headline VEV is that of the pooled sample, its standard error std(run VEVs) / sqrt(runs); the RHP must be the
    note's maturity. `keep_samples` adds the per-run arrays under "samples" (drop them before saving)."""
    if n_sims < MIN_SIMULATIONS:
        raise ValueError(f"Annex II point 19: at least {MIN_SIMULATIONS} simulations per run (got {n_sims})")
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("need at least two distinct seeds for a standard error")
    if abs(rhp_years - spec.obs_times()[-1]) > 1e-12:
        raise NotImplementedError("the recommended holding period must be the note's maturity")
    runs = [simulate_run(window, spec, coupon_rate, discount_factors, forward_ratio, n_sims, s) for s in seeds]
    per_run = [run_vev(r.values, r.end_time_years, rhp_years) for r in runs]
    values = np.concatenate([r.values for r in runs])
    ends = np.concatenate([r.end_time_years for r in runs])
    pooled = run_vev(values, ends, rhp_years)
    vev_runs = np.array([p["vev"] for p in per_run])
    var_runs = np.array([p["var_price_space"] for p in per_run])
    vev = _pooled_with_batch_se(vev_runs, pooled["vev"])
    single_se = float(vev_runs.std(ddof=1))
    classes = [mrm_class(v) for v in vev_runs]

    # a note paying S(T)/F(T) at T bought at its fair price DF(T) should have the window's volatility as VEV
    lin_runs = np.array([vev_from_var(var_price_space(r.terminal_over_forward)[0], rhp_years) for r in runs])
    lin_pooled = vev_from_var(var_price_space(np.concatenate([r.terminal_over_forward for r in runs]))[0], rhp_years)

    n_total = values.size
    perf_mean = np.mean([r.perf_mean for r in runs], axis=0)
    perf_var = np.mean([r.perf_var for r in runs], axis=0)
    fr = np.asarray(forward_ratio, dtype=float)
    drift_rel = perf_mean / fr - 1.0
    drift_se = np.sqrt(perf_var / n_total) / fr
    # exact expectation of the corrected bootstrap is (mean of exp(r - mean))^N exp(-0.5 var N): the relative bias to the
    # forward is expm1(N (ln mean exp(r - mean) - 0.5 var)), from the higher cumulants of the daily returns
    r = window.log_returns
    per_period_bias = float(np.log(np.mean(np.exp(r - r.mean()))) - 0.5 * r.var())
    exact_bias = np.expm1(simulation_periods(spec.obs_times(), window.periods_per_year) * per_period_bias)

    q_runs = np.array([empirical_quantiles(r.values, quantiles) for r in runs])
    q_pooled = empirical_quantiles(values, quantiles)
    q_interval = quantile_intervals(values, quantiles)
    q_se = np.array([q_runs[:, j].std(ddof=1) / math.sqrt(len(seeds)) for j in range(len(quantiles))])
    mean_runs = np.array([r.values.mean() for r in runs])

    out = {
        "label": LABEL,
        "method": "Category 3 (Annex II Part 1 points 16-22): bootstrap of the observed daily log returns, risk-neutral correction, note valued path by path",
        "n_runs": len(seeds),
        "n_sims_per_run": int(n_sims),
        "n_sims_pooled": int(n_total),
        "rhp_years": float(rhp_years),
        "var_price_space": _pooled_with_batch_se(var_runs, pooled["var_price_space"]),
        "var_return_space": {
            "value": math.log(pooled["var_price_space"]) if pooled["var_price_space"] > 0 else -math.inf,
            "stderr": float(np.log(var_runs).std(ddof=1) / math.sqrt(var_runs.size)),
            "definition": "ln(var_price_space): the log return at the VaR, the quantity under the logarithm of the point 17 formula (Category 3 itself names only VaR_PRICE SPACE)",
        },
        "holding_years_used": pooled["holding_years"],
        "var_path_called_before_rhp": pooled["var_path_called_before_rhp"],
        "vev": vev["value"],
        "vev_se": vev["stderr"],
        "vev_se_single_run": single_se,
        "vev_mean_of_runs": float(vev_runs.mean()),
        "vev_by_run": [float(v) for v in vev_runs],
        "mrm_class": mrm_class(vev["value"]),
        "near_boundary": boundary_proximity(vev["value"], vev["stderr"]),
        "near_boundary_single_run": boundary_proximity(vev["value"], single_se),
        "mrm_class_share_of_single_runs": {str(k): classes.count(k) / len(classes) for k in sorted(set(classes))},
        "share_var_paths_called_before_rhp_single_runs": float(np.mean([p["var_path_called_before_rhp"] for p in per_run])),
        "value_distribution_at_rhp": {
            "note": (
                "descriptive quantiles (inverted empirical CDF, the VaR's convention: the 0.025 row is var_price_space) of the Annex II point 16 "
                "distribution (discounted value per unit invested); NOT the Annex IV performance scenarios, which are not implemented. stderr: "
                "batch means over the runs. interval_95: distribution-free interval from the order statistics of the pooled sample "
                "(quantile_intervals). interval_much_wider_than_stderr: interval_95 wider than twice the band value +- 1.96 stderr; the "
                "stderr then does not describe the error (typically a level at the edge of an atom of the value distribution, where the "
                "quantile of a single run switches between two values): quote the interval, not value +- stderr"
            ),
            "quantiles": [
                {
                    "quantile": q,
                    "value": float(v),
                    "stderr": float(q_se[j]),
                    "interval_95": [float(q_interval[j, 0]), float(q_interval[j, 1])],
                    "interval_much_wider_than_stderr": bool(q_interval[j, 1] - q_interval[j, 0] > 2.0 * (2.0 * QUANTILE_INTERVAL_Z * q_se[j])),
                }
                for j, (q, v) in enumerate(zip(quantiles, q_pooled))
            ],
            "mean": {"value": float(values.mean()), "stderr": float(mean_runs.std(ddof=1) / math.sqrt(len(seeds)))},
            "share_ending_before_rhp": float(np.mean(ends < rhp_years - 1e-12)),
        },
        "drift_check": {
            "definition": "mean simulated S(t)/S0 divided by F(t)/S0 minus 1 at each observation date (point 22(c) correction); stderr from the pooled sample",
            "relative_error": [
                {"t_years": float(t), "value": float(d), "stderr": float(s), "exact_expected_value": float(b)}
                for t, d, s, b in zip(spec.obs_times(), drift_rel, drift_se, exact_bias)
            ],
            "exact_expected_value_definition": "expm1(N (ln mean(exp(r - mean r)) - 0.5 var r)): the relative gap to the forward that the corrected bootstrap has in expectation, from the higher cumulants of the observed returns",
            "max_abs_z": float(np.max(np.abs((drift_rel - exact_bias) / drift_se))),
        },
        "linear_forward_check": {
            "definition": "VEV of a note paying S(T)/F(T) at T = RHP bought at its fair price DF(T), through the same bootstrap; for a near-normal summed return it should be close to the window's annualised volatility",
            "vev": _pooled_with_batch_se(lin_runs, lin_pooled),
            "window_annualised_volatility": window.annualised_volatility,
        },
    }
    if keep_samples:
        out["samples"] = {"values": [r.values for r in runs], "end_time_years": [r.end_time_years for r in runs]}
    return out


# Credit risk measure and SRI (Annex II Parts 2 and 3)
def adjusted_credit_quality_step(credit_quality_step: int, maturity_years: float) -> int:
    """Credit quality step adjusted to the maturity (Annex II Part 2 point 42 table).

    Buckets: up to 1 year, above 1 up to 12 years, above 12 years, upper bounds inclusive.
    """
    if credit_quality_step not in ADJUSTED_CREDIT_QUALITY_STEP:
        raise ValueError("credit quality step must be an integer 0-6")
    if not maturity_years > 0:
        raise ValueError("maturity must be positive")
    bucket = 0 if maturity_years <= 1.0 else (1 if maturity_years <= 12.0 else 2)
    return ADJUSTED_CREDIT_QUALITY_STEP[credit_quality_step][bucket]


def uncapped_credit_risk_measure(credit_quality_step: int, maturity_years: float, rank: str = "senior") -> int:
    """CRM class before any cap (points 42, 44, 45; + 2 if subordinate, point 50; + 3 if own funds, point 51); may exceed 6."""
    if rank not in CRM_INCREASE_BY_RANK:
        raise ValueError(f"rank must be one of {sorted(CRM_INCREASE_BY_RANK)}")
    return CRM_BY_ADJUSTED_STEP[adjusted_credit_quality_step(credit_quality_step, maturity_years)] + CRM_INCREASE_BY_RANK[rank]


def credit_risk_measure_reason(credit_quality_step: int, maturity_years: float, rank: str = "senior") -> str | None:
    crm = uncapped_credit_risk_measure(credit_quality_step, maturity_years, rank)
    if crm <= 6:
        return None
    return (
        f"CRM {crm} above 6 (credit quality step {credit_quality_step}, {rank}: + {CRM_INCREASE_BY_RANK[rank]} classes, points 50-51): the text "
        "read does not say how the increase is capped, so no CRM class and no SRI are published"
    )


def credit_risk_measure(credit_quality_step: int, maturity_years: float, rank: str = "senior") -> int | None:
    """CRM class 1-6 (Annex II Part 2 points 42, 44, 45, 50, 51).

    Collateral reliefs (points 46-49) are not modelled: the note is a senior unsecured claim. A class above 6 is
    None, since the text does not say how it is capped.
    """
    crm = uncapped_credit_risk_measure(credit_quality_step, maturity_years, rank)
    return crm if crm <= 6 else None


def summary_risk_indicator_or_none(mrm: int, crm: int | None) -> int | None:
    return None if crm is None else summary_risk_indicator(mrm, crm)


def summary_risk_indicator(mrm: int, crm: int) -> int:
    """SRI 1-7 from the MRM class (1-7) and the CRM class (1-6) (Annex II Part 3 point 52)."""
    if mrm not in range(1, 8) or crm not in range(1, 7):
        raise ValueError("MRM must be 1-7 and CRM 1-6")
    return SRI_TABLE[crm - 1][mrm - 1]


# Costs (Annex VI)
def entry_cost(price: float, fair_value: float) -> float:
    return float(price) - float(fair_value)


def annual_irr(times: np.ndarray, flows: np.ndarray) -> float:
    """Annual IRR x solving sum flows_j (1 + x)^(-t_j) = 0, one sign change expected."""
    t = np.asarray(times, dtype=float)
    f = np.asarray(flows, dtype=float)
    return float(brentq(lambda x: float(np.sum(f * (1.0 + x) ** (-t))), -0.99, 10.0, xtol=1e-14, rtol=1e-14, maxiter=500))


def reduction_in_yield(entry_cost_value: float, holding_years: float, performance: float = DERIVATIVE_BASED_PERFORMANCE) -> float:
    """Reduction in yield i - r of a one-off entry cost (Annex VI points 70-72).

    r: IRR of paying 1 at t = 0 and receiving the benefit, which grows at `performance` to `holding_years`;
    i: the same with the payment reduced by the entry cost. 3 % is the point 71(c) value for derivative-based PRIIPs.
    """
    if not 0.0 <= entry_cost_value < 1.0:
        raise ValueError("entry cost must be in [0, 1)")
    t = np.array([0.0, float(holding_years)])
    benefit = (1.0 + performance) ** holding_years
    r = annual_irr(t, np.array([-1.0, benefit]))
    i = annual_irr(t, np.array([-(1.0 - entry_cost_value), benefit]))
    return i - r


# Inputs from pricing.json and the full estimate
PRICING_SOURCE = "results/metrics/pricing.json: coupon_quoted, price_at_quoted, price_at_quoted_stderr"


def pricing_inputs(pricing: dict | None, valuation_date: date, spec: AutocallSpec) -> dict:
    """Quoted coupon and model value of the reference note from pricing.json, or None values with the reason.

    The file must have the same valuation date and the same terms (every AutocallSpec field but the coupon).
    """
    out = {"source": PRICING_SOURCE, "coupon_quoted": None, "model_value": None, "reason": None}
    if pricing is None:
        out["reason"] = "results/metrics/pricing.json not found (run scripts/run_pricing.py first)"
        return out
    if pricing.get("valuation_date") != valuation_date.isoformat():
        out["reason"] = f"pricing.json is of {pricing.get('valuation_date')}, not of the valuation date {valuation_date.isoformat()}"
        return out
    terms = {k: v for k, v in (pricing.get("spec") or {}).items() if k != "coupon_rate"}
    expected = {k: v for k, v in asdict(spec).items() if k != "coupon_rate"}
    if terms != expected:
        out["reason"] = f"pricing.json describes other terms ({terms}) than the reference note ({expected})"
        return out
    c, p, se = pricing.get("coupon_quoted"), pricing.get("price_at_quoted"), pricing.get("price_at_quoted_stderr")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (c, p, se)):
        out["reason"] = "pricing.json lacks a numeric coupon_quoted, price_at_quoted or price_at_quoted_stderr"
        return out
    out["coupon_quoted"] = float(c)
    out["model_value"] = {"value": float(p), "stderr": float(se)}
    return out


def costs_block(model_value: dict | None, reason: str | None, maturity_years: float, issue_price: float = 1.0) -> dict:
    if model_value is None:
        return {"label": LABEL, "entry_cost": None, "riy_at_rhp": None, "reason": reason}
    ec = entry_cost(issue_price, model_value["value"])
    se = model_value["stderr"]
    h = 1e-6
    if not h <= ec < 1.0 - h:  # model value at or above the issue price: no cost to spread
        return {
            "label": LABEL,
            "entry_cost": {"value": ec, "stderr": se, "basis": "Annex VI point 37: issue price (par) minus the fair value (local-vol model value)", "source": PRICING_SOURCE},
            "riy_at_rhp": None,
            "reason": f"entry cost {ec:.6f} outside (0, 1): the reduction in yield of Annex VI points 70-72 is not computed",
        }
    riy = reduction_in_yield(ec, maturity_years)
    slope = (reduction_in_yield(ec + h, maturity_years) - reduction_in_yield(ec - h, maturity_years)) / (2.0 * h)
    return {
        "label": LABEL,
        "entry_cost": {
            "value": ec,
            "stderr": se,
            "basis": (
                "Annex VI point 37: issue price (par) minus the fair value, here the local-vol model value of the note at the quoted coupon, "
                "discounted on the parity-implied curve with no issuer credit or funding spread; point 40(d) asks the fair value to take the "
                "issuer credit risk into account, so for a real issuer with a positive spread the fair value is lower and the entry cost larger"
            ),
            "source": PRICING_SOURCE,
        },
        "entry_cost_eur_per_10000": {"value": 10_000.0 * ec, "stderr": 10_000.0 * se, "basis": "Annex VI point 90: amounts shown for 10000 EUR invested"},
        "riy_at_rhp": {
            "value": riy,
            "stderr": abs(slope) * se,
            "holding_years": float(maturity_years),
            "performance_assumption": DERIVATIVE_BASED_PERFORMANCE,
            "basis": (
                "Annex VI points 70-72: i - r for the entry cost alone, per year over the RHP. Performance 3 % of point 71(c) "
                "(derivative-based PRIIPs), an assumption: whether the note falls under 71(c) or under 71(a) (moderate scenario, "
                "which needs the unimplemented Annex IV) is not settled by the text read; riy_by_performance shows how little it matters."
            ),
        },
        "riy_by_performance": [{"performance": g, "riy_at_rhp": reduction_in_yield(ec, maturity_years, g)} for g in (-0.05, 0.0, 0.03, 0.05, 0.10)],
        "other_costs": "not modelled: exit costs (secondary market spread), recurring and transaction costs; the reduction in yield covers the entry cost only",
    }


def run_priips(
    market,
    prices: pd.Series,
    pricing: dict | None,
    spec: AutocallSpec,
    n_sims: int,
    seeds: list[int],
    credit_quality_step: int,
    rank: str = "senior",
    keep_samples: bool = False,
) -> dict:
    """Market risk (Category 3), credit risk, SRI and costs; a block whose input is missing is null with a reason.

    `market` provides `valuation_date`, `spot`, `df(T)` and `fwd(T)`; `prices` are the daily index closes.
    """
    val = market.valuation_date
    obs = spec.obs_times()
    rhp = float(spec.maturity_years)
    inputs = pricing_inputs(pricing, val, spec)
    crm = credit_risk_measure(credit_quality_step, spec.maturity_years, rank)
    crm_reason = credit_risk_measure_reason(credit_quality_step, spec.maturity_years, rank)
    out: dict = {
        "label": LABEL,
        "valuation_date": val.isoformat(),
        "rts_reference": RTS_REFERENCE,
        "rhp": {
            "years": rhp,
            "choice": f"RHP = maturity of the note ({rhp:g} years): an assumption standing for the manufacturer's choice; the Annex II text read gives "
            "no rule for choosing it, and market practice was not checked. Early redemption enters through the point 17 rule (time to call of the VaR path).",
        },
        "crm_assumption": {
            "credit_quality_step": int(credit_quality_step),
            "rank": rank,
            "maturity_years": float(spec.maturity_years),
            "adjusted_credit_quality_step": adjusted_credit_quality_step(credit_quality_step, spec.maturity_years),
            "crm": crm,
            **({"crm_reason": crm_reason} if crm is None else {}),
            "basis": "assumption: hypothetical issuer whose ECAI assessment maps to the stated credit quality step (Annex II point 38); senior "
            "unsecured, no collateral (points 46-49 not applied); point 42 adjustment and point 45 mapping. The rating-to-step mapping is not part of the text read. "
            "For an obligor with no external credit assessment, point 43 (UK copy) sets the default step: 3 under the conditions of 43(a) (credit "
            "institution or insurance undertaking, domicile state rated at step 3), otherwise 5 (43(b)); sri.by_credit_quality_step covers both.",
        },
        "scenarios": SCENARIOS_NOT_IMPLEMENTED,
    }
    try:
        window = history_window(prices, val)
    except ValueError as exc:
        window, reason = None, f"history unusable: {exc}"
    else:
        reason = inputs["reason"]
    out["history_window"] = (
        None
        if window is None
        else {
            "first_close_date": window.first_close_date.isoformat(),
            "last_close_date": window.last_close_date.isoformat(),
            "years": window.years,
            "n_returns": window.n_returns,
            "periods_per_year": window.periods_per_year,
            "mean_daily_log_return": window.mean,
            "daily_log_return_std": window.std,
            "annualised_volatility": window.annualised_volatility,
            "n_returns_spanning_missing_trading_days": window.n_returns_spanning_missing_trading_days,
            "n_rows_after_valuation_date_ignored": window.n_rows_after_valuation_date_ignored,
            "basis": "Annex II point 22(a): log returns of each observed period in the past 5 years, closes from valuation_date - 5 years to the valuation date",
        }
    )
    out["n_sims"] = int(n_sims)
    out["seeds"] = [int(s) for s in seeds]
    if window is None or inputs["coupon_quoted"] is None:
        out["market_risk"] = None
        out["sri"] = None
        out["unavailable_reason"] = reason
    else:
        df = np.asarray(market.df(obs), dtype=float)
        fr = np.asarray(market.fwd(obs), dtype=float) / float(market.spot)
        mr = category3_estimate(window, spec, inputs["coupon_quoted"], df, fr, rhp, n_sims, list(seeds), keep_samples=keep_samples)
        mr["coupon_rate"] = inputs["coupon_quoted"]
        mv = inputs["model_value"]
        diff = mr["value_distribution_at_rhp"]["mean"]["value"] - mv["value"]
        mr["mean_value_vs_pricing_model"] = {
            "bootstrap_mean_minus_local_vol_value": diff,
            "stderr": math.hypot(mr["value_distribution_at_rhp"]["mean"]["stderr"], mv["stderr"]),
            "note": "two measures, not expected to agree: the 5-year historical return distribution with a risk-neutral drift (PRIIPs) against the local-vol model calibrated to the Eurex surface (pricing.json)",
        }
        out["market_risk"] = mr
        out["sri"] = {
            "value": summary_risk_indicator_or_none(mr["mrm_class"], crm),
            **({"reason": crm_reason} if crm is None else {}),
            "mrm_class": mr["mrm_class"],
            "crm": crm,
            "label": LABEL,
            "by_credit_quality_step": {
                str(q): summary_risk_indicator_or_none(mr["mrm_class"], credit_risk_measure(q, spec.maturity_years, rank)) for q in sorted(ADJUSTED_CREDIT_QUALITY_STEP)
            },
            "at_mrm_class_minus_2se": summary_risk_indicator_or_none(mr["near_boundary"]["class_at_minus_2se"], crm),
            "at_mrm_class_plus_2se": summary_risk_indicator_or_none(mr["near_boundary"]["class_at_plus_2se"], crm),
        }
    out["costs"] = costs_block(inputs["model_value"], inputs["reason"], float(spec.maturity_years))
    out["pricing_inputs"] = inputs
    out["interpretations"] = INTERPRETATIONS
    return out
