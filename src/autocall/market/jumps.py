"""Jump models: Merton and Bates characteristic functions, a generic COS pricer and calibrations to the Eurex quotes.

- Same setting as `heston`: dynamics on the forward, Y_T = ln(F_T / F_0), prices undiscounted per unit of forward at
  k = ln(K / F), annual variances, times in years.
- Jumps: intensity lam per year, log sizes J ~ N(mu_j, sigma_j^2), compensator kappa_J = exp(mu_j + sigma_j^2 / 2) - 1;
  Merton: Y_T = -(sigma^2 / 2 + lam kappa_J) T + sigma W_T + sum J_j; Bates: Heston log-return - lam kappa_J T + sum J_j.
- The COS truncation can fail for rare, very large jumps on a small total variance (raise `width`), and N_COS terms
  resolve the diffusion poorly when nearly all the variance is jumps (raise `n_terms`).
- For Bates, expiries of six months and more constrain the jumps weakly, so the fit can end on a bound (`at_bounds`).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from numbers import Real
from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import poisson

from autocall.market.heston import CUMULANT_STEP, L_COS, N_COS, T_MAX_CALIBRATION, T_MIN_CALIBRATION, HestonParams, _chi_psi, _select, heston_cf
from autocall.market.heston import LOWER as HESTON_LOWER
from autocall.market.heston import UPPER as HESTON_UPPER
from autocall.market.heston import cumulants as heston_cumulants
from autocall.market.heston import default_starts as heston_default_starts
from autocall.market.heston import implied_vols as heston_implied_vols
from autocall.market.implied import VolQuotes, black76_price, black76_vega, implied_vol

CharFn = Callable[[np.ndarray], np.ndarray]  # u -> E[exp(i u Y_T)]
ExpiryQuotes = tuple[float, np.ndarray, np.ndarray, np.ndarray]  # (T, k, iv, is_call) of one expiry
Bounds = tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray]  # (lower, upper) in the order of to_array

C2_FLOOR = 1e-12

SERIES_TAIL = 1e-15  # Poisson mass left beyond the last term of the series

# Prices below this floor are rounding noise of the expansion and are not inverted into an implied vol.
IMPLIED_VOL_PRICE_FLOOR = 1e-12

MERTON_NAMES = ("sigma", "lam", "mu_j", "sigma_j")
BATES_NAMES = ("kappa", "theta", "xi", "rho", "v0", "lam", "mu_j", "sigma_j")

# Calibration bounds. The intensity is capped at one jump per year (more frequent jumps look like a second diffusion
# on expiries of six months and more) and the mean log jump is non-positive and above -1. The Merton diffusion is
# floored for the accuracy of the COS expansion. lam = 0 is allowed. The Heston block of Bates is the box of
# `calibrate_heston`.
JUMP_LOWER = np.array([0.0, -1.0, 0.0])  # lam, mu_j, sigma_j
JUMP_UPPER = np.array([1.0, 0.0, 0.6])
MERTON_SIGMA_BOUNDS = (0.03, 1.0)
MERTON_LOWER = np.concatenate([[MERTON_SIGMA_BOUNDS[0]], JUMP_LOWER])  # sigma, lam, mu_j, sigma_j
MERTON_UPPER = np.concatenate([[MERTON_SIGMA_BOUNDS[1]], JUMP_UPPER])
BATES_LOWER = np.concatenate([HESTON_LOWER, JUMP_LOWER])  # kappa, theta, xi, rho, v0, lam, mu_j, sigma_j
BATES_UPPER = np.concatenate([HESTON_UPPER, JUMP_UPPER])
FLAT_VOL_BOUNDS = (0.01, 2.0)

START_MARGIN = 1e-6  # starts are moved this far inside the bounds
BOUND_TOLERANCE = 1e-4  # relative to the width of the range: closer than this counts as "at the bound"
LSQ_TOLERANCE = 1e-12  # ftol, xtol and gtol of the least squares
MAX_NFEV = 300  # evaluations per start (calibrate_heston allows 2000)

# Starting jumps (lam, mu_j, sigma_j).
MERTON_START_JUMPS = ((0.8, -0.10, 0.10), (0.3, -0.20, 0.15), (0.1, -0.40, 0.20))  # frequent small, intermediate, rare large
MERTON_START_MIN_DIFFUSIVE_SHARE = 0.25  # share of the ATM variance kept in the diffusion
BATES_SMALL_JUMPS = (0.1, -0.10, 0.10)  # added to each Heston start
BATES_LARGE_JUMPS = (0.05, -0.50, 0.30)  # one start with rare large jumps and a milder vol of vol
BATES_LARGE_JUMPS_XI = 0.4

# Factors on width and term count for the refined expansion of the Bates pricing check.
CHECK_WIDTH_FACTOR = 2.0
CHECK_TERMS_FACTOR = 4

# Log-moneyness buckets of `bucket_rmse`: k < -0.5 (strike below 61% of the forward), [-0.5, -0.1), [-0.1, 0.1), k >= 0.1.
MONEYNESS_EDGES = (-0.5, -0.1, 0.1)
MONEYNESS_BUCKETS = ("deep_left", "left", "centre", "right")

MODEL_KINDS = ("bs_flat", "merton", "heston", "bates")


def jump_compensator(mu_j, sigma_j):
    """kappa_J = E[exp(J)] - 1 = exp(mu_j + sigma_j^2 / 2) - 1 for J ~ N(mu_j, sigma_j^2); vectorised."""
    return np.expm1(np.asarray(mu_j, dtype=float) + 0.5 * np.asarray(sigma_j, dtype=float) ** 2)


def _check_jumps(lam: float, mu_j: float, sigma_j: float) -> None:
    if not lam >= 0.0:
        raise ValueError("lam must be non-negative")
    if not sigma_j >= 0.0:
        raise ValueError("sigma_j must be non-negative")
    if not np.isfinite(mu_j):
        raise ValueError("mu_j must be finite")


@dataclass(frozen=True)
class MertonParams:
    """Merton jump diffusion: diffusive volatility sigma (annual), lam jumps per year, log jump size N(mu_j, sigma_j^2)."""

    sigma: float
    lam: float
    mu_j: float
    sigma_j: float

    def __post_init__(self) -> None:
        if not self.sigma > 0.0:
            raise ValueError("sigma must be positive")
        _check_jumps(self.lam, self.mu_j, self.sigma_j)

    @property
    def compensator(self) -> float:
        return float(jump_compensator(self.mu_j, self.sigma_j))

    @property
    def jump_variance(self) -> float:
        """Annual variance of the log-return due to the jumps: lam (mu_j^2 + sigma_j^2)."""
        return self.lam * (self.mu_j**2 + self.sigma_j**2)

    @property
    def total_variance(self) -> float:
        """Var[Y_T] / T = sigma^2 + lam (mu_j^2 + sigma_j^2)."""
        return self.sigma**2 + self.jump_variance

    def to_array(self) -> np.ndarray:
        return np.array([self.sigma, self.lam, self.mu_j, self.sigma_j])

    @classmethod
    def from_array(cls, x) -> "MertonParams":
        return cls(*(float(v) for v in x))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MertonParams":
        return cls.from_array([d[name] for name in MERTON_NAMES])


@dataclass(frozen=True)
class BatesParams:
    """Bates model: Heston parameters plus the Merton jumps (lam per year, log jump size N(mu_j, sigma_j^2))."""

    heston: HestonParams
    lam: float
    mu_j: float
    sigma_j: float

    def __post_init__(self) -> None:
        if not isinstance(self.heston, HestonParams):
            raise TypeError("heston must be a HestonParams")
        _check_jumps(self.lam, self.mu_j, self.sigma_j)

    @property
    def compensator(self) -> float:
        return float(jump_compensator(self.mu_j, self.sigma_j))

    @property
    def jump_variance(self) -> float:
        """Annual variance of the log-return due to the jumps: lam (mu_j^2 + sigma_j^2)."""
        return self.lam * (self.mu_j**2 + self.sigma_j**2)

    def to_array(self) -> np.ndarray:
        return np.concatenate([self.heston.to_array(), [self.lam, self.mu_j, self.sigma_j]])

    @classmethod
    def from_array(cls, x) -> "BatesParams":
        x = [float(v) for v in x]
        return cls(HestonParams(*x[:5]), *x[5:])

    def to_dict(self) -> dict:
        return {**self.heston.to_dict(), "lam": self.lam, "mu_j": self.mu_j, "sigma_j": self.sigma_j}

    @classmethod
    def from_dict(cls, d: dict) -> "BatesParams":
        return cls.from_array([d[name] for name in BATES_NAMES])


# Characteristic functions and cumulants


def jump_cf_factor(u, T: float, lam: float, mu_j: float, sigma_j: float) -> np.ndarray:
    """exp(lam T (exp(i u mu_j - sigma_j^2 u^2 / 2) - 1 - i u kappa_J)): characteristic function of the compensated jumps."""
    u = np.asarray(u, dtype=complex)
    iu = 1j * u
    return np.exp(lam * T * (np.exp(iu * mu_j - 0.5 * sigma_j**2 * u * u) - 1.0 - iu * jump_compensator(mu_j, sigma_j)))


def merton_cf(u, T: float, p: MertonParams) -> np.ndarray:
    """E[exp(i u ln(F_T / F_0))] under Merton, vectorised in u, scalar T > 0."""
    u = np.asarray(u, dtype=complex)
    return np.exp(-0.5 * p.sigma**2 * T * (u * u + 1j * u)) * jump_cf_factor(u, T, p.lam, p.mu_j, p.sigma_j)


def bates_cf(u, T: float, p: BatesParams) -> np.ndarray:
    """E[exp(i u ln(F_T / F_0))] under Bates, vectorised in u, scalar T > 0."""
    return heston_cf(u, T, p.heston) * jump_cf_factor(u, T, p.lam, p.mu_j, p.sigma_j)


def _jump_cumulants(T: float, lam: float, mu_j: float, sigma_j: float) -> tuple[float, float]:
    """Mean and variance of the compensated jump sum: lam T (mu_j - kappa_J) and lam T (mu_j^2 + sigma_j^2)."""
    return lam * T * (mu_j - float(jump_compensator(mu_j, sigma_j))), lam * T * (mu_j**2 + sigma_j**2)


def merton_cumulants(T: float, p: MertonParams) -> tuple[float, float]:
    j1, j2 = _jump_cumulants(T, p.lam, p.mu_j, p.sigma_j)
    return -0.5 * p.sigma**2 * T + j1, p.sigma**2 * T + j2


def bates_cumulants(T: float, p: BatesParams) -> tuple[float, float]:
    """(c1, c2): mean and variance of Y_T under Bates, the Heston ones plus the jump terms."""
    h1, h2 = heston_cumulants(T, p.heston)
    j1, j2 = _jump_cumulants(T, p.lam, p.mu_j, p.sigma_j)
    return h1 + j1, h2 + j2


def cf_cumulants(cf: CharFn, step: float = CUMULANT_STEP) -> tuple[float, float]:
    """(c1, c2) from log cf at one small real u: c1 = Im log cf(h) / h, c2 = -2 Re log cf(h) / h^2."""
    log_phi = np.log(np.asarray(cf(np.array([step])), dtype=complex))[0]
    return float(log_phi.imag) / step, max(-2.0 * float(log_phi.real) / step**2, C2_FLOOR)


# Generic COS pricer


def _otm_from_put(k: np.ndarray, put: np.ndarray) -> np.ndarray:
    """Out-of-the-money price from the put: the put for k < 0, the call by parity C = P + 1 - K / F for k >= 0."""
    return np.where(k < 0.0, put, np.maximum(put + 1.0 - np.exp(k), 0.0))


def cos_put_prices(cf: CharFn, k, T: float, n_terms: int = N_COS, width: float = L_COS, cumulants: tuple[float, float] | None = None) -> np.ndarray:
    """Undiscounted put prices per unit of forward, E[(K/F - F_T/F)^+], at k = ln(K / F), for any characteristic function.

    `cf(u)` = E[exp(i u Y_T)] for a real array u. Truncation range c1 +/- width sqrt(c2), with `cumulants` = (c1, c2)
    or `cf_cumulants(cf)` by default. T is only validated here: the characteristic function carries the maturity.
    """
    k = np.atleast_1d(np.asarray(k, dtype=float))
    if T <= 0.0:
        raise ValueError("T must be positive")
    c1, c2 = cf_cumulants(cf) if cumulants is None else cumulants
    half = width * np.sqrt(c2)
    a, b = c1 - half, c1 + half
    u = np.arange(n_terms) * np.pi / (b - a)
    A = (cf(u) * np.exp(-1j * u * a)).real
    A[0] *= 0.5
    chi, psi = _chi_psi(u, a, np.full(k.size, a), np.clip(k, a, b))
    return np.maximum((2.0 / (b - a)) * (A @ (np.exp(k) * psi - chi)), 0.0)  # clip a -1e-17 of truncation noise


def cos_otm_prices(cf: CharFn, k, T: float, n_terms: int = N_COS, width: float = L_COS, cumulants: tuple[float, float] | None = None) -> np.ndarray:
    """Undiscounted out-of-the-money prices per unit of forward at k = ln(K / F): put for k < 0, call for k >= 0."""
    k = np.atleast_1d(np.asarray(k, dtype=float))
    return _otm_from_put(k, cos_put_prices(cf, k, T, n_terms, width, cumulants))


def _otm_implied_vols(otm: np.ndarray, k: np.ndarray, T: float) -> np.ndarray:
    """Black-76 implied vols of out-of-the-money prices per unit of forward; NaN below `IMPLIED_VOL_PRICE_FLOOR` or on a failed inversion."""
    return np.where(otm >= IMPLIED_VOL_PRICE_FLOOR, implied_vol(otm, 1.0, np.exp(k), T, 1.0, k >= 0.0), np.nan)


def cos_implied_vols(cf: CharFn, k, T: float, n_terms: int = N_COS, width: float = L_COS, cumulants: tuple[float, float] | None = None) -> np.ndarray:
    """Black-76 implied vols of the COS prices at k = ln(K / F), maturity T; NaN as in `_otm_implied_vols`."""
    k = np.atleast_1d(np.asarray(k, dtype=float))
    return _otm_implied_vols(cos_otm_prices(cf, k, T, n_terms, width, cumulants), k, T)


def merton_put_prices(k, T: float, p: MertonParams, n_terms: int = N_COS, width: float = L_COS) -> np.ndarray:
    return cos_put_prices(lambda u: merton_cf(u, T, p), k, T, n_terms, width, merton_cumulants(T, p))


def merton_otm_prices(k, T: float, p: MertonParams, n_terms: int = N_COS, width: float = L_COS) -> np.ndarray:
    return cos_otm_prices(lambda u: merton_cf(u, T, p), k, T, n_terms, width, merton_cumulants(T, p))


def merton_implied_vols(k, T: float, p: MertonParams, n_terms: int = N_COS, width: float = L_COS) -> np.ndarray:
    return cos_implied_vols(lambda u: merton_cf(u, T, p), k, T, n_terms, width, merton_cumulants(T, p))


def bates_put_prices(k, T: float, p: BatesParams, n_terms: int = N_COS, width: float = L_COS) -> np.ndarray:
    return cos_put_prices(lambda u: bates_cf(u, T, p), k, T, n_terms, width, bates_cumulants(T, p))


def bates_otm_prices(k, T: float, p: BatesParams, n_terms: int = N_COS, width: float = L_COS) -> np.ndarray:
    return cos_otm_prices(lambda u: bates_cf(u, T, p), k, T, n_terms, width, bates_cumulants(T, p))


def bates_implied_vols(k, T: float, p: BatesParams, n_terms: int = N_COS, width: float = L_COS) -> np.ndarray:
    return cos_implied_vols(lambda u: bates_cf(u, T, p), k, T, n_terms, width, bates_cumulants(T, p))


def merton_put_series(k, T: float, p: MertonParams, n_max: int | None = None) -> np.ndarray:
    """Undiscounted Merton put prices per unit of forward at k = ln(K / F) by the Poisson-weighted Black series.

    With n jumps, F_T / F_0 is lognormal with mean f_n = exp(-lam kappa_J T + n (mu_j + sigma_j^2 / 2)) and log-variance
    sigma^2 T + n sigma_j^2. `n_max` defaults to the smallest count leaving a Poisson mass of at most `SERIES_TAIL`;
    a given `n_max` leaving more raises.
    """
    k = np.atleast_1d(np.asarray(k, dtype=float))
    if T <= 0.0:
        raise ValueError("T must be positive")
    mean_jumps = p.lam * T
    if n_max is None:
        n_max = int(poisson.isf(SERIES_TAIL, mean_jumps))
        while float(poisson.sf(n_max, mean_jumps)) > SERIES_TAIL:
            n_max += 1
    elif float(poisson.sf(n_max, mean_jumps)) > SERIES_TAIL:
        raise ValueError(f"n_max = {n_max} leaves a Poisson tail above {SERIES_TAIL:g} for lam T = {mean_jumps:g}")
    n = np.arange(n_max + 1)
    weights = poisson.pmf(n, mean_jumps)
    forward = np.exp(-p.lam * p.compensator * T + n * (p.mu_j + 0.5 * p.sigma_j**2))
    stdev = np.sqrt(p.sigma**2 * T + n * p.sigma_j**2)
    puts = black76_price(forward[:, None], np.exp(k)[None, :], 1.0, stdev[:, None], 1.0, False)  # maturity 1: the vol is the stdev
    return weights @ puts


# Calibration


def _finite(x: float) -> float | None:
    """x, or None when it is not finite (JSON has no NaN)."""
    return float(x) if np.isfinite(x) else None


def _json_row(row: dict) -> dict:
    """The row with its non-finite floats replaced by None."""
    return {key: (_finite(value) if isinstance(value, float) else value) for key, value in row.items()}


def _error_stats(err: np.ndarray) -> dict:
    """Quote count, RMSE, largest and mean of implied-vol errors in vol points; NaN errors are counted and skipped."""
    n_nan = int(np.isnan(err).sum())
    if err.size == n_nan:
        rmse = worst = mean = float("nan")
    else:
        rmse, worst, mean = float(np.sqrt(np.nanmean(err**2))), float(np.nanmax(np.abs(err))), float(np.nanmean(err))
    return {"n_quotes": int(err.size), "rmse_vol_points": rmse, "max_abs_error_vol_points": worst, "mean_error_vol_points": mean, "n_no_implied_vol": n_nan}


def _error_table(data: list[ExpiryQuotes], model_iv: Callable[[np.ndarray, float], np.ndarray]) -> tuple[np.ndarray, list[dict]]:
    """Model minus market implied vol in vol points for every selected quote, and the per-expiry rows."""
    errors, per_expiry = [], []
    for T, k, iv, _ in data:
        err = 100.0 * (model_iv(k, T) - iv)
        errors.append(err)
        per_expiry.append({"T": T, **_error_stats(err)})
    return np.concatenate(errors), per_expiry


def _targets(data: list[ExpiryQuotes]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Market out-of-the-money prices per unit of forward and Black-76 vegas of the selected quotes, per expiry."""
    market = [black76_price(1.0, np.exp(k), T, iv, 1.0, call) for T, k, iv, call in data]
    vegas = [black76_vega(1.0, np.exp(k), T, iv, 1.0) for T, k, iv, _ in data]
    return market, vegas


def _resolve_bounds(bounds: Bounds | None, lower: np.ndarray, upper: np.ndarray, from_array: Callable[[np.ndarray], object]) -> tuple[np.ndarray, np.ndarray]:
    """The default box, or the caller's (lower, upper) once checked.

    The box must be finite and both corners must build valid parameters (each constraint is an interval on one
    parameter, so valid corners mean a valid box). Checked before any start runs.
    """
    if bounds is None:
        return lower, upper
    lo, hi = (np.asarray(b, dtype=float) for b in bounds)
    if lo.shape != lower.shape or hi.shape != upper.shape or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo < hi)):
        raise ValueError(f"bounds must be (lower, upper), each of {lower.size} finite numbers, with lower < upper")
    for corner in (lo, hi):
        try:
            from_array(corner)
        except ValueError as exc:
            raise ValueError(f"bounds must hold valid parameters only: {exc}") from None
    return lo, hi


def _least_squares_runs(residuals: Callable[[np.ndarray], np.ndarray], starts: Sequence[np.ndarray], lower: np.ndarray, upper: np.ndarray) -> list:
    """One bounded trust-region least squares per start, with the settings of `calibrate_heston` except `MAX_NFEV`."""
    runs = []
    for start in starts:
        x0 = np.clip(start, lower + START_MARGIN, upper - START_MARGIN)
        runs.append(least_squares(residuals, x0, bounds=(lower, upper), method="trf", x_scale="jac", ftol=LSQ_TOLERANCE, xtol=LSQ_TOLERANCE, gtol=LSQ_TOLERANCE, max_nfev=MAX_NFEV))
    return runs


def _at_bounds(x: np.ndarray, lower: np.ndarray, upper: np.ndarray, names: Sequence[str]) -> list[str]:
    """Fitted parameters within BOUND_TOLERANCE of a bound, e.g. "lam (upper)"."""
    out = []
    for value, lo, hi, name in zip(x, lower, upper, names):
        if value - lo <= BOUND_TOLERANCE * (hi - lo):
            out.append(f"{name} (lower)")
        elif hi - value <= BOUND_TOLERANCE * (hi - lo):
            out.append(f"{name} (upper)")
    return out


def _pricing_check(data: list[ExpiryQuotes], used: Callable[[np.ndarray, float], np.ndarray], reference: Callable[[np.ndarray, float], np.ndarray], label: str) -> dict:
    """Largest gap over the selected quotes between the OTM prices of the fit and a reference pricer.

    Both callables map (k, T) to prices per unit of forward. The vol gap is in vol points.
    """
    price_gap, vol_gap = 0.0, 0.0
    for T, k, _, _ in data:
        ours, ref = used(k, T), reference(k, T)
        price_gap = max(price_gap, float(np.max(np.abs(ours - ref))))
        gap = 100.0 * np.abs(_otm_implied_vols(ours, k, T) - _otm_implied_vols(ref, k, T))
        if np.any(np.isfinite(gap)):
            vol_gap = max(vol_gap, float(np.nanmax(gap)))
    return {"reference": label, "max_abs_price_difference": price_gap, "max_abs_implied_vol_difference_vol_points": vol_gap}


def _calibration_dict(cal: "MertonCalibration | BatesCalibration", derived: dict) -> dict:
    return {
        "params": cal.params.to_dict(),
        **derived,
        "rmse_vol_points": _finite(cal.rmse_vol_points),
        "per_expiry": [_json_row(row) for row in cal.per_expiry],
        "n_quotes": cal.n_quotes,
        "expiry_range_years": list(cal.t_range),
        "success": cal.success,
        "message": cal.message,
        "objective": cal.cost,
        "bounds": cal.bounds,
        "at_bounds": cal.at_bounds,
        "pricing_check": cal.pricing_check,
        "starts": cal.starts,
    }


@dataclass
class MertonCalibration:
    params: MertonParams
    rmse_vol_points: float
    per_expiry: list[dict]
    n_quotes: int
    t_range: tuple[float, float]
    success: bool
    message: str
    cost: float  # 0.5 x sum of squared residuals (scipy's convention)
    bounds: dict[str, list[float]]  # parameter name -> [lower, upper]
    at_bounds: list[str]
    pricing_check: dict  # COS prices against the Poisson series
    starts: list[dict]

    def to_dict(self) -> dict:
        return _calibration_dict(self, {"jump_compensator": self.params.compensator, "jump_variance": self.params.jump_variance, "total_variance": self.params.total_variance})


@dataclass
class BatesCalibration:
    params: BatesParams
    rmse_vol_points: float
    per_expiry: list[dict]
    n_quotes: int
    t_range: tuple[float, float]
    success: bool
    message: str
    cost: float  # 0.5 x sum of squared residuals (scipy's convention)
    bounds: dict[str, list[float]]  # parameter name -> [lower, upper]
    at_bounds: list[str]
    pricing_check: dict  # COS prices against a refined expansion
    starts: list[dict]

    def to_dict(self) -> dict:
        derived = {
            "feller_ratio": self.params.heston.feller_ratio,
            "normalised_xi": self.params.heston.normalised_xi,
            "jump_compensator": self.params.compensator,
            "jump_variance": self.params.jump_variance,
        }
        return _calibration_dict(self, derived)


def _atm_variances(data: list[ExpiryQuotes]) -> tuple[float, float]:
    """Squared ATM implied vols (quote nearest to k = 0) of the shortest and longest selected expiries."""

    def atm_var(T, k, iv, _):
        return float(iv[np.argmin(np.abs(k))] ** 2)

    return atm_var(*data[0]), atm_var(*data[-1])


def default_merton_starts(quotes: VolQuotes, t_min: float = T_MIN_CALIBRATION, t_max: float = T_MAX_CALIBRATION) -> list[MertonParams]:
    """Starts with the jumps of MERTON_START_JUMPS and the diffusion taking the rest of the mean ATM variance."""
    v_short, v_long = _atm_variances(_select(quotes, t_min, t_max))
    v_atm = 0.5 * (v_short + v_long)
    starts = []
    for lam, mu_j, sigma_j in MERTON_START_JUMPS:
        diffusive = max(v_atm - lam * (mu_j**2 + sigma_j**2), MERTON_START_MIN_DIFFUSIVE_SHARE * v_atm)
        starts.append(MertonParams(sigma=float(np.sqrt(diffusive)), lam=lam, mu_j=mu_j, sigma_j=sigma_j))
    return starts


def default_bates_starts(quotes: VolQuotes, t_min: float = T_MIN_CALIBRATION, t_max: float = T_MAX_CALIBRATION) -> list[BatesParams]:
    """Every Heston start with small jumps, then one with rare large jumps and a milder vol of vol."""
    heston_starts = heston_default_starts(quotes, t_min, t_max)
    lam, mu_j, sigma_j = BATES_SMALL_JUMPS
    starts = [BatesParams(h, lam=lam, mu_j=mu_j, sigma_j=sigma_j) for h in heston_starts]
    first = heston_starts[0]
    lam, mu_j, sigma_j = BATES_LARGE_JUMPS
    starts.append(BatesParams(HestonParams(kappa=first.kappa, theta=first.theta, xi=BATES_LARGE_JUMPS_XI, rho=first.rho, v0=first.v0), lam=lam, mu_j=mu_j, sigma_j=sigma_j))
    return starts


def calibrate_merton(
    quotes: VolQuotes,
    t_min: float = T_MIN_CALIBRATION,
    t_max: float = T_MAX_CALIBRATION,
    starts: list[MertonParams] | None = None,
    bounds: Bounds | None = None,
) -> MertonCalibration:
    """Vega-weighted least squares of the Merton model on the OTM quotes with expiry in [t_min, t_max].

    `bounds` = (lower, upper) in the order (sigma, lam, mu_j, sigma_j); ValueError when the box is invalid.
    """
    data = _select(quotes, t_min, t_max)
    market, vegas = _targets(data)
    lower, upper = _resolve_bounds(bounds, MERTON_LOWER, MERTON_UPPER, MertonParams.from_array)

    def residuals(x: np.ndarray) -> np.ndarray:
        p = MertonParams.from_array(x)
        return np.concatenate([(merton_otm_prices(k, T, p) - m) / v for (T, k, _, _), m, v in zip(data, market, vegas)])

    used = starts or default_merton_starts(quotes, t_min, t_max)
    runs = _least_squares_runs(residuals, [s.to_array() for s in used], lower, upper)
    best = min(runs, key=lambda r: r.cost)
    params = MertonParams.from_array(best.x)
    all_err, per_expiry = _error_table(data, lambda k, T: merton_implied_vols(k, T, params))
    return MertonCalibration(
        params=params,
        rmse_vol_points=_error_stats(all_err)["rmse_vol_points"],
        per_expiry=per_expiry,
        n_quotes=int(all_err.size),
        t_range=(float(t_min), float(t_max)),
        success=bool(best.success),
        message=str(best.message),
        cost=float(best.cost),
        bounds={name: [float(lo), float(hi)] for name, lo, hi in zip(MERTON_NAMES, lower, upper)},
        at_bounds=_at_bounds(best.x, lower, upper, MERTON_NAMES),
        pricing_check=_pricing_check(data, lambda k, T: merton_otm_prices(k, T, params), lambda k, T: _otm_from_put(k, merton_put_series(k, T, params)), "Poisson-weighted Black series"),
        starts=[
            {"start": s.to_dict(), "result": MertonParams.from_array(r.x).to_dict(), "objective": float(r.cost), "nfev": int(r.nfev), "success": bool(r.success)}
            for r, s in zip(runs, used)
        ],
    )


def calibrate_bates(
    quotes: VolQuotes,
    t_min: float = T_MIN_CALIBRATION,
    t_max: float = T_MAX_CALIBRATION,
    starts: list[BatesParams] | None = None,
    bounds: Bounds | None = None,
) -> BatesCalibration:
    """Vega-weighted least squares of the Bates model on the OTM quotes with expiry in [t_min, t_max].

    `bounds` = (lower, upper) in the order of `BATES_NAMES`; ValueError when the box is invalid. Read `at_bounds` with
    the result.
    """
    data = _select(quotes, t_min, t_max)
    market, vegas = _targets(data)
    lower, upper = _resolve_bounds(bounds, BATES_LOWER, BATES_UPPER, BatesParams.from_array)

    def residuals(x: np.ndarray) -> np.ndarray:
        p = BatesParams.from_array(x)
        return np.concatenate([(bates_otm_prices(k, T, p) - m) / v for (T, k, _, _), m, v in zip(data, market, vegas)])

    used = starts or default_bates_starts(quotes, t_min, t_max)
    runs = _least_squares_runs(residuals, [s.to_array() for s in used], lower, upper)
    best = min(runs, key=lambda r: r.cost)
    params = BatesParams.from_array(best.x)
    all_err, per_expiry = _error_table(data, lambda k, T: bates_implied_vols(k, T, params))
    refined = (CHECK_TERMS_FACTOR * N_COS, CHECK_WIDTH_FACTOR * L_COS)
    return BatesCalibration(
        params=params,
        rmse_vol_points=_error_stats(all_err)["rmse_vol_points"],
        per_expiry=per_expiry,
        n_quotes=int(all_err.size),
        t_range=(float(t_min), float(t_max)),
        success=bool(best.success),
        message=str(best.message),
        cost=float(best.cost),
        bounds={name: [float(lo), float(hi)] for name, lo, hi in zip(BATES_NAMES, lower, upper)},
        at_bounds=_at_bounds(best.x, lower, upper, BATES_NAMES),
        pricing_check=_pricing_check(data, lambda k, T: bates_otm_prices(k, T, params), lambda k, T: bates_otm_prices(k, T, params, *refined), f"COS expansion with {refined[0]} terms and width {refined[1]:g}"),
        starts=[
            {"start": s.to_dict(), "result": BatesParams.from_array(r.x).to_dict(), "objective": float(r.cost), "nfev": int(r.nfev), "success": bool(r.success)}
            for r, s in zip(runs, used)
        ],
    )


@dataclass
class FlatVolFit:
    """The constant volatility (Black-Scholes) that minimises the objective of the calibrations."""

    sigma: float
    rmse_vol_points: float
    per_expiry: list[dict]
    n_quotes: int
    t_range: tuple[float, float]
    success: bool
    message: str
    cost: float  # 0.5 x sum of squared residuals (scipy's convention)
    mean_quote_vol: float  # the constant with the smallest RMSE in vol points
    rmse_vol_points_at_mean_quote_vol: float  # the standard deviation of the quote vols, in vol points

    def to_dict(self) -> dict:
        return {
            "params": {"sigma": self.sigma},
            "mean_quote_vol": self.mean_quote_vol,
            "rmse_vol_points_at_mean_quote_vol": self.rmse_vol_points_at_mean_quote_vol,
            "rmse_vol_points": _finite(self.rmse_vol_points),
            "per_expiry": [_json_row(row) for row in self.per_expiry],
            "n_quotes": self.n_quotes,
            "expiry_range_years": list(self.t_range),
            "success": self.success,
            "message": self.message,
            "objective": self.cost,
        }


def flat_vol_fit(quotes: VolQuotes, t_min: float = T_MIN_CALIBRATION, t_max: float = T_MAX_CALIBRATION) -> FlatVolFit:
    """One volatility for every strike and expiry, fitted with the residual of the calibrations.

    The residual is the vol error to first order only, so on a skewed surface the fitted constant tends to sit below
    the mean quote vol, which the result also carries with its RMSE.
    """
    data = _select(quotes, t_min, t_max)
    market, vegas = _targets(data)

    def residuals(x: np.ndarray) -> np.ndarray:
        return np.concatenate([(black76_price(1.0, np.exp(k), T, x[0], 1.0, call) - m) / v for (T, k, _, call), m, v in zip(data, market, vegas)])

    quote_vols = np.concatenate([iv for _, _, iv, _ in data])
    mean_vol = float(np.mean(quote_vols))
    (res,) = _least_squares_runs(residuals, [np.array([mean_vol])], np.array([FLAT_VOL_BOUNDS[0]]), np.array([FLAT_VOL_BOUNDS[1]]))
    sigma = float(res.x[0])
    all_err, per_expiry = _error_table(data, lambda k, T: np.full(k.size, sigma))
    return FlatVolFit(
        sigma=sigma,
        rmse_vol_points=_error_stats(all_err)["rmse_vol_points"],
        per_expiry=per_expiry,
        n_quotes=int(all_err.size),
        t_range=(float(t_min), float(t_max)),
        success=bool(res.success),
        message=str(res.message),
        cost=float(res.cost),
        mean_quote_vol=mean_vol,
        rmse_vol_points_at_mean_quote_vol=float(100.0 * np.sqrt(np.mean((quote_vols - mean_vol) ** 2))),
    )


# Fit quality by moneyness


class ModelSmile(NamedTuple):
    """Selected quotes (flat arrays, by expiry then strike) with the implied vols of one model."""

    T: np.ndarray
    k: np.ndarray  # ln(K / F)
    iv: np.ndarray  # market implied vol
    model_iv: np.ndarray  # NaN where the model price has no implied vol


ModelParams = float | FlatVolFit | MertonParams | HestonParams | BatesParams


def model_implied_vols(kind: str, params: ModelParams, quotes: VolQuotes, t_min: float = T_MIN_CALIBRATION, t_max: float = T_MAX_CALIBRATION) -> ModelSmile:
    """Model implied vols on the quotes with expiry in [t_min, t_max] (the selection of the calibrations).

    `kind` is one of MODEL_KINDS; `params` is a volatility or `FlatVolFit` for "bs_flat", else the model's parameters.
    """
    if kind not in MODEL_KINDS:
        raise ValueError(f"unknown model kind {kind!r}: expected one of {MODEL_KINDS}")
    data = _select(quotes, t_min, t_max)
    if kind == "bs_flat":
        if isinstance(params, FlatVolFit):
            sigma = params.sigma
        elif isinstance(params, Real):
            sigma = float(params)
        else:
            raise TypeError('kind "bs_flat" needs a volatility or a FlatVolFit')
        if not sigma > 0.0:
            raise ValueError("the flat volatility must be positive")
        model = [np.full(k.size, sigma) for _, k, _, _ in data]
    elif kind == "merton":
        if not isinstance(params, MertonParams):
            raise TypeError('kind "merton" needs MertonParams')
        model = [merton_implied_vols(k, T, params) for T, k, _, _ in data]
    elif kind == "heston":
        if not isinstance(params, HestonParams):
            raise TypeError('kind "heston" needs HestonParams')
        model = [heston_implied_vols(k, T, params) for T, k, _, _ in data]
    else:
        if not isinstance(params, BatesParams):
            raise TypeError('kind "bates" needs BatesParams')
        model = [bates_implied_vols(k, T, params) for T, k, _, _ in data]
    return ModelSmile(
        T=np.concatenate([np.full(k.size, T) for T, k, _, _ in data]),
        k=np.concatenate([k for _, k, _, _ in data]),
        iv=np.concatenate([iv for _, _, iv, _ in data]),
        model_iv=np.concatenate(model),
    )


def bucket_rmse(model_iv, quotes_T, quotes_k, quotes_iv, edges: Sequence[float] = MONEYNESS_EDGES, names: Sequence[str] | None = None) -> dict:
    """Implied-vol errors (model minus market, vol points) by log-moneyness bucket, by expiry and overall.

    Flat arrays of equal length. Bucket j holds the quotes with edges[j-1] <= k < edges[j], k = ln(K / F). Returns
    {"edges", "buckets", "per_expiry", "overall"}; NaN model vols are counted and left out of the statistics, and the
    statistics of a row without any error are None.
    """
    model_iv, quotes_T, quotes_k, quotes_iv = (np.asarray(x, dtype=float).ravel() for x in (model_iv, quotes_T, quotes_k, quotes_iv))
    if not model_iv.size == quotes_T.size == quotes_k.size == quotes_iv.size:
        raise ValueError("model_iv, quotes_T, quotes_k and quotes_iv must have the same length")
    edges = [float(e) for e in edges]
    if any(hi <= lo for lo, hi in zip(edges[:-1], edges[1:])):
        raise ValueError("edges must be strictly increasing")
    if names is None:
        names = MONEYNESS_BUCKETS if tuple(edges) == MONEYNESS_EDGES else [f"bucket_{j}" for j in range(len(edges) + 1)]
    if len(names) != len(edges) + 1:
        raise ValueError("names must have one more entry than edges")
    err = 100.0 * (model_iv - quotes_iv)

    def row(mask: np.ndarray) -> dict:
        return _json_row(_error_stats(err[mask]))

    index = np.digitize(quotes_k, edges)
    ends = [None, *edges, None]
    buckets = [{"name": str(name), "k_min": ends[j], "k_max": ends[j + 1], **row(index == j)} for j, name in enumerate(names)]
    per_expiry = [{"T": float(T), **row(quotes_T == T)} for T in np.unique(quotes_T)]
    return {"edges": edges, "buckets": buckets, "per_expiry": per_expiry, "overall": _json_row(_error_stats(err))}
