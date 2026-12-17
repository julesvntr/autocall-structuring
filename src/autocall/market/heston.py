"""Heston model: characteristic function, COS pricer and calibration to the Eurex quotes.

- Dynamics on the forward (deterministic rates and dividends), Y_T = ln(F_T / F_0):
      dF/F = sqrt(v) dW1,   dv = kappa (theta - v) dt + xi sqrt(v) dW2,   d<W1, W2> = rho dt.
- Characteristic function in the "little Heston trap" form (Albrecher et al. 2007), stable as xi -> 0.
- COS method (Fang and Oosterlee 2008): undiscounted prices per unit of forward at k = ln(K / F); puts are expanded,
  calls follow by parity C = P + 1 - K / F.
- Calibration: vega-weighted least squares on the out-of-the-money quotes with expiry in [t_min, t_max], from a
  fixed set of starts; RMSE in vol points.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares

from autocall.market.implied import VolQuotes, black76_price, black76_vega, implied_vol

N_COS = 1024
L_COS = 20.0  # truncation half-width in standard deviations of Y_T
CUMULANT_STEP = 1e-2  # u step of the numerical second cumulant (relative error O(step^2 c4 / c2))

T_MIN_CALIBRATION = 0.5  # years
T_MAX_CALIBRATION = 6.0  # years

# Calibration bounds, wide enough not to bind on equity-index surfaces.
LOWER = np.array([0.05, 1e-4, 0.01, -0.999, 1e-4])  # kappa, theta, xi, rho, v0
UPPER = np.array([10.0, 1.0, 5.0, 0.999, 1.0])


@dataclass(frozen=True)
class HestonParams:
    """Heston parameters; variances in annual units (v = sigma^2), kappa in 1/years."""

    kappa: float
    theta: float
    xi: float
    rho: float
    v0: float

    def __post_init__(self) -> None:
        if self.kappa <= 0.0 or self.theta <= 0.0 or self.v0 <= 0.0:
            raise ValueError("kappa, theta and v0 must be positive")
        if self.xi < 0.0:
            raise ValueError("xi must be non-negative")
        if not -1.0 < self.rho < 1.0:
            raise ValueError("rho must lie in (-1, 1)")

    @property
    def feller_ratio(self) -> float:
        """2 kappa theta / xi^2; >= 1 means the variance process stays away from zero."""
        return float("inf") if self.xi == 0.0 else 2.0 * self.kappa * self.theta / self.xi**2

    @property
    def normalised_xi(self) -> float:
        """Vol of vol of v / theta (long-run mean 1): xi / sqrt(theta)."""
        return self.xi / np.sqrt(self.theta)

    def integrated_variance(self, T) -> np.ndarray:
        """E[int_0^T v_t dt] = theta T + (v0 - theta)(1 - exp(-kappa T)) / kappa."""
        T = np.asarray(T, dtype=float)
        return self.theta * T + (self.v0 - self.theta) * (-np.expm1(-self.kappa * T)) / self.kappa

    def variance_moments(self, T) -> tuple[np.ndarray, np.ndarray]:
        """(E[v_T], Var[v_T]) of the CIR variance started at v0, with e = exp(-kappa T)."""
        T = np.asarray(T, dtype=float)
        one_minus_e = -np.expm1(-self.kappa * T)
        e = 1.0 - one_minus_e
        mean = self.theta + (self.v0 - self.theta) * e
        var = self.xi**2 * (self.v0 * e * one_minus_e / self.kappa + self.theta * one_minus_e**2 / (2.0 * self.kappa))
        return mean, var

    def to_array(self) -> np.ndarray:
        return np.array([self.kappa, self.theta, self.xi, self.rho, self.v0])

    @classmethod
    def from_array(cls, x) -> "HestonParams":
        return cls(*(float(v) for v in x))

    def to_dict(self) -> dict:
        return asdict(self)


# Characteristic function and cumulants


def _log1p_complex(z: np.ndarray) -> np.ndarray:
    """log(1 + z) accurate for small |z| (numpy's complex log1p loses the real part)."""
    x, y = np.real(z), np.imag(z)
    return 0.5 * np.log1p(2.0 * x + x * x + y * y) + 1j * np.arctan2(y, 1.0 + x)


def heston_cf(u, T: float, p: HestonParams) -> np.ndarray:
    """E[exp(i u ln(F_T / F_0))] under Heston, vectorised in u (real or complex), scalar T > 0."""
    u = np.asarray(u, dtype=complex)
    iu = 1j * u
    alpha = -0.5 * (u * u + iu)
    beta = p.kappa - p.rho * p.xi * iu
    d = np.sqrt(beta * beta - 2.0 * alpha * p.xi**2)  # principal root, Re(d) >= 0
    bpd = beta + d  # Re(beta) = kappa > 0: never zero
    r_minus = 2.0 * alpha / bpd  # (beta - d) / xi^2 without the cancellation
    e = np.exp(-d * T)
    if p.xi == 0.0:
        D = r_minus * (1.0 - e)
        C = p.kappa * (r_minus * T - 2.0 * r_minus * (1.0 - e) / bpd)  # limit of the log term / xi^2
    else:
        g = r_minus * p.xi**2 / bpd  # (beta - d) / (beta + d)
        D = r_minus * (1.0 - e) / (1.0 - g * e)
        log_term = _log1p_complex(-g * e) - _log1p_complex(-g)
        C = p.kappa * (r_minus * T - 2.0 / p.xi**2 * log_term)
    return np.exp(C * p.theta + D * p.v0)


def cumulants(T: float, p: HestonParams) -> tuple[float, float]:
    """(c1, c2): mean and variance of Y_T = ln(F_T / F_0); c1 closed form, c2 from the characteristic function."""
    c1 = -0.5 * float(p.integrated_variance(T))
    h = CUMULANT_STEP
    c2 = -2.0 * float(np.log(heston_cf(np.array([h]), T, p))[0].real) / h**2
    return c1, max(c2, 1e-12)


# COS pricer


def _chi_psi(u: np.ndarray, a: float, c: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """chi_n = int_c^d e^y cos(u_n (y - a)) dy and psi_n = int_c^d cos(u_n (y - a)) dy, shape (n_terms, n_strikes)."""
    uu = u[:, None]
    ac, ad = uu * (c[None, :] - a), uu * (d[None, :] - a)
    ec, ed = np.exp(c)[None, :], np.exp(d)[None, :]
    chi = (ed * (np.cos(ad) + uu * np.sin(ad)) - ec * (np.cos(ac) + uu * np.sin(ac))) / (1.0 + uu * uu)
    psi = np.empty_like(chi)
    psi[0] = d - c
    psi[1:] = (np.sin(ad[1:]) - np.sin(ac[1:])) / uu[1:]
    return chi, psi


def put_prices(k, T: float, p: HestonParams, n_terms: int = N_COS, width: float = L_COS) -> np.ndarray:
    """Undiscounted put prices per unit of forward, E[(K/F - F_T/F)^+], at k = ln(K / F) (COS expansion)."""
    k = np.atleast_1d(np.asarray(k, dtype=float))
    if T <= 0.0:
        raise ValueError("T must be positive")
    c1, c2 = cumulants(T, p)
    half = width * np.sqrt(c2)
    a, b = c1 - half, c1 + half
    u = np.arange(n_terms) * np.pi / (b - a)
    A = (heston_cf(u, T, p) * np.exp(-1j * u * a)).real
    A[0] *= 0.5
    chi, psi = _chi_psi(u, a, np.full(k.size, a), np.clip(k, a, b))
    return np.maximum((2.0 / (b - a)) * (A @ (np.exp(k) * psi - chi)), 0.0)  # clip a -1e-17 of truncation noise


def otm_prices(k, T: float, p: HestonParams, n_terms: int = N_COS, width: float = L_COS) -> np.ndarray:
    """Undiscounted out-of-the-money prices per unit of forward at k = ln(K / F): put for k < 0, call for k >= 0."""
    k = np.atleast_1d(np.asarray(k, dtype=float))
    put = put_prices(k, T, p, n_terms, width)
    return np.where(k < 0.0, put, np.maximum(put + 1.0 - np.exp(k), 0.0))


def call_prices(F, K, T: float, p: HestonParams, df: float = 1.0) -> np.ndarray:
    """Discounted call prices df * E[(F_T - K)^+], vectorised over K (index points or performance units)."""
    K = np.atleast_1d(np.asarray(K, dtype=float))
    F = float(F)
    k = np.log(K / F)
    otm = otm_prices(k, T, p) * F
    return df * np.where(k >= 0.0, otm, otm + F - K)  # put-call parity for the in-the-money calls


def implied_vols(k, T: float, p: HestonParams) -> np.ndarray:
    """Black-76 implied vols of the Heston prices at k = ln(K / F), maturity T."""
    k = np.atleast_1d(np.asarray(k, dtype=float))
    return implied_vol(otm_prices(k, T, p), 1.0, np.exp(k), T, 1.0, k >= 0.0)


# Calibration


@dataclass
class HestonCalibration:
    params: HestonParams
    rmse_vol_points: float
    per_expiry: list[dict]
    n_quotes: int
    t_range: tuple[float, float]
    success: bool
    message: str
    cost: float
    starts: list[dict]  # every start: initial params, final params, cost

    def to_dict(self) -> dict:
        return {
            "params": self.params.to_dict(),
            "feller_ratio": self.params.feller_ratio,
            "normalised_xi": self.params.normalised_xi,
            "rmse_vol_points": self.rmse_vol_points,
            "per_expiry": self.per_expiry,
            "n_quotes": self.n_quotes,
            "expiry_range_years": list(self.t_range),
            "success": self.success,
            "message": self.message,
            "objective": self.cost,
            "starts": self.starts,
        }


def _select(quotes: VolQuotes, t_min: float, t_max: float) -> list[tuple[float, np.ndarray, np.ndarray, np.ndarray]]:
    """(T, k, iv, is_call) per expiry with t_min <= T <= t_max."""
    out = []
    for T in quotes.expiries:
        if t_min <= T <= t_max:
            s = quotes.T == T
            out.append((float(T), quotes.k[s], quotes.iv[s], quotes.k[s] >= 0.0))
    if not out:
        raise ValueError(f"no quote with expiry in [{t_min}, {t_max}]")
    return out


def default_starts(quotes: VolQuotes, t_min: float = T_MIN_CALIBRATION, t_max: float = T_MAX_CALIBRATION) -> list[HestonParams]:
    """Deterministic starting points from the ATM vols of the shortest and longest selected expiries."""
    data = _select(quotes, t_min, t_max)

    def atm_var(T, k, iv, _):
        return float(iv[np.argmin(np.abs(k))] ** 2)

    v_short, v_long = atm_var(*data[0]), atm_var(*data[-1])
    return [
        HestonParams(kappa=1.5, theta=v_long, xi=0.6, rho=-0.7, v0=v_short),
        HestonParams(kappa=0.5, theta=v_long, xi=0.4, rho=-0.8, v0=v_short),
        HestonParams(kappa=3.0, theta=v_long, xi=1.0, rho=-0.6, v0=v_short),
    ]


def calibrate_heston(
    quotes: VolQuotes,
    t_min: float = T_MIN_CALIBRATION,
    t_max: float = T_MAX_CALIBRATION,
    starts: list[HestonParams] | None = None,
) -> HestonCalibration:
    """Vega-weighted least squares on the out-of-the-money quotes with expiry in [t_min, t_max]."""
    data = _select(quotes, t_min, t_max)
    market = [black76_price(1.0, np.exp(k), T, iv, 1.0, call) for T, k, iv, call in data]
    vegas = [black76_vega(1.0, np.exp(k), T, iv, 1.0) for T, k, iv, _ in data]

    def residuals(x: np.ndarray) -> np.ndarray:
        p = HestonParams.from_array(x)
        return np.concatenate([(otm_prices(k, T, p) - m) / v for (T, k, _, _), m, v in zip(data, market, vegas)])

    runs = []
    for start in starts or default_starts(quotes, t_min, t_max):
        x0 = np.clip(start.to_array(), LOWER + 1e-6, UPPER - 1e-6)
        res = least_squares(residuals, x0, bounds=(LOWER, UPPER), method="trf", x_scale="jac", ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=2000)
        runs.append((res, start))
    best, _ = min(runs, key=lambda r: r[0].cost)
    params = HestonParams.from_array(best.x)

    errors, per_expiry = [], []
    for T, k, iv, _ in data:
        err = 100.0 * (implied_vols(k, T, params) - iv)
        errors.append(err)
        per_expiry.append(
            {
                "T": T,
                "n_quotes": int(k.size),
                "rmse_vol_points": float(np.sqrt(np.nanmean(err**2))),
                "max_abs_error_vol_points": float(np.nanmax(np.abs(err))),
                "mean_error_vol_points": float(np.nanmean(err)),
                "n_no_implied_vol": int(np.isnan(err).sum()),
            }
        )
    all_err = np.concatenate(errors)
    return HestonCalibration(
        params=params,
        rmse_vol_points=float(np.sqrt(np.nanmean(all_err**2))),
        per_expiry=per_expiry,
        n_quotes=int(all_err.size),
        t_range=(float(t_min), float(t_max)),
        success=bool(best.success),
        message=str(best.message),
        cost=float(best.cost),
        starts=[{"start": s.to_dict(), "result": HestonParams.from_array(r.x).to_dict(), "objective": float(r.cost), "nfev": int(r.nfev)} for r, s in runs],
    )
