"""Arbitrage-free implied volatility surfaces in total variance w(k, T) = sigma_imp^2 T, k = ln(K / F(T)).

- theta(T) = w(0, T): PCHIP through (0, 0) and one node per expiry, linear after the last. Slices depend on theta only,
  so dw/dT = theta'(T) dw/dtheta and calendar no-arbitrage is dw/dtheta >= 0.
- "ssvi" (Gatheral and Jacquier 2014): constant rho, phi(theta) = eta / (theta^gamma (1 + theta)^(1 - gamma)), psi = theta phi,
  w = 0.5 (theta + rho psi k + sqrt(psi^2 k^2 + 2 rho psi theta k + theta^2)); butterfly-free through the bound `eta_max`.
- "essvi" (Hendriks and Martini 2019): rho(theta) = rho_inf + (rho_0 - rho_inf) exp(-theta / rho_scale), calendar by penalty.
- "svi_theta": raw SVI slices w = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2)) whose parameters are functions of theta,
  nesting SSVI; no-arbitrage by penalties on a (k, theta) grid. After the last expiry the slice shape is frozen, so
  dw/dT and the local vol jump at T_last.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields, replace
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from autocall.market.implied import VolQuotes

T_FLOOR = 1e-6  # implied vol at T -> 0 is evaluated at this T
LEE_BOUND = 2.0


def _fmax(gamma: float) -> float:
    """sup over theta > 0 of theta^(1-2 gamma) / (1 + theta)^(2 - 2 gamma), gamma in (0, 1/2]."""
    a = 1.0 - 2.0 * gamma
    return 1.0 if a <= 0 else a**a / (1.0 + a) ** (1.0 + a)


def eta_max(rho_abs: float, gamma: float, margin: float = 1e-3) -> float:
    """Largest eta meeting GJ Theorem 4.2 for every theta > 0 (power-law phi)."""
    return (1.0 - margin) * min(4.0 / (1.0 + rho_abs), np.sqrt(4.0 / ((1.0 + rho_abs) * _fmax(gamma))))


def durrleman_g(k, w, w_k, w_kk):
    """g(k) = (1 - k w'/(2w))^2 - w'^2/4 (1/w + 1/4) + w''/2; butterfly-free iff g >= 0."""
    return (1.0 - 0.5 * k * w_k / w) ** 2 - 0.25 * w_k**2 * (1.0 / w + 0.25) + 0.5 * w_kk


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


@dataclass(frozen=True)
class _Params:
    times: np.ndarray  # strictly increasing, > 0
    theta: np.ndarray  # ATM total variance at the pillars, strictly increasing

    def to_dict(self) -> dict:
        d = asdict(self)
        d["times"], d["theta"] = self.times.tolist(), self.theta.tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict):
        kw: dict[str, Any] = {f.name: (_arr(d[f.name]) if f.name in ("times", "theta") else float(d[f.name])) for f in fields(cls)}
        return cls(**kw)


@dataclass(frozen=True)
class SSVIParams(_Params):
    rho_0: float
    rho_inf: float
    rho_scale: float
    eta: float
    gamma: float


@dataclass(frozen=True)
class SVIThetaParams(_Params):
    beta: float
    gamma_b: float
    s: float
    gamma_s: float
    mu: float
    rho_0: float
    rho_inf: float
    rho_scale: float

    @classmethod
    def from_ssvi(cls, p: SSVIParams) -> "SVIThetaParams":
        """Exact embedding of an SSVI surface (constant rho)."""
        rho = p.rho_inf
        return cls(p.times, p.theta, p.eta / 2, 1 - p.gamma, np.sqrt(1 - rho**2) / p.eta, p.gamma, 0.0, p.rho_0, rho, p.rho_scale)


class ThetaSurface:
    """Base class: theta(T) clock and the (k, T) interface. Subclasses define `_slice`."""

    kind = ""
    params_cls = _Params

    def __init__(self, params):
        p = params
        if np.any(np.diff(np.concatenate([[0.0], p.times])) <= 0) or np.any(np.diff(np.concatenate([[0.0], p.theta])) <= 0):
            raise ValueError("times and theta must be positive and strictly increasing")
        self.params = p
        self._pchip = PchipInterpolator(np.concatenate([[0.0], p.times]), np.concatenate([[0.0], p.theta]))
        self._dpchip = self._pchip.derivative()
        self._t_last, self._th_last = float(p.times[-1]), float(p.theta[-1])
        self._slope_last = float(self._dpchip(self._t_last))
        if self._slope_last <= 0:
            # PCHIP's end slope is 0 when the last secant is much smaller than the previous one: use the secant
            t, th = np.concatenate([[0.0], p.times]), np.concatenate([[0.0], p.theta])
            self._slope_last = float((th[-1] - th[-2]) / (t[-1] - t[-2]))

    def theta(self, T) -> np.ndarray:
        T = np.clip(_arr(T), 0.0, None)
        inside = self._pchip(np.minimum(T, self._t_last))
        return np.where(T > self._t_last, self._th_last + self._slope_last * (T - self._t_last), inside)

    def dtheta_dT(self, T) -> np.ndarray:
        T = np.clip(_arr(T), 0.0, None)
        return np.where(T > self._t_last, self._slope_last, self._dpchip(np.minimum(T, self._t_last)))

    def rho(self, th) -> np.ndarray:
        p = self.params
        return p.rho_inf + (p.rho_0 - p.rho_inf) * np.exp(-_arr(th) / p.rho_scale)

    def drho(self, th) -> np.ndarray:
        p = self.params
        return -(p.rho_0 - p.rho_inf) / p.rho_scale * np.exp(-_arr(th) / p.rho_scale)

    def _slice(self, k, th) -> tuple[np.ndarray, ...]:
        """(w, dw/dk, d2w/dk2, dw/dtheta) at fixed k."""
        raise NotImplementedError

    # True: after the last pillar the slice shape is frozen and w grows by theta(T) - theta_last, uniformly in k
    frozen_after_last = False

    def slice_theta(self, T) -> np.ndarray:
        """theta at which the slice shape is read: theta(T), capped at the last pillar if frozen."""
        th = self.theta(T)
        return np.minimum(th, self._th_last) if self.frozen_after_last else th

    def total_variance(self, k, T) -> np.ndarray:
        return self.derivatives(k, T)[0]

    def implied_vol(self, k, T) -> np.ndarray:
        T = np.maximum(_arr(T), T_FLOOR)
        return np.sqrt(self.total_variance(k, T) / T)

    def derivatives(self, k, T) -> tuple[np.ndarray, ...]:
        """(w, dw/dk, d2w/dk2, dw/dT), analytic; dw/dT at fixed k."""
        th = self.theta(T)
        ths = np.minimum(th, self._th_last) if self.frozen_after_last else th
        w, w_k, w_kk, w_th = self._slice(_arr(k), ths)
        if self.frozen_after_last:
            w, w_th = w + (th - ths), np.where(th > ths, 1.0, w_th)
        return w, w_k, w_kk, self.dtheta_dT(T) * w_th

    def durrleman_g(self, k, T) -> np.ndarray:
        w, w_k, w_kk, _ = self.derivatives(k, T)
        return durrleman_g(_arr(k), w, w_k, w_kk)

    def wing_slopes(self, th) -> tuple[np.ndarray, np.ndarray]:
        """Asymptotic |dw/dk| for k -> -inf and k -> +inf."""
        raise NotImplementedError

    def to_dict(self) -> dict:
        return {"kind": self.kind, **self.params.to_dict()}


class SSVISurface(ThetaSurface):
    kind = "ssvi"
    params_cls = SSVIParams

    def __init__(self, params: SSVIParams):
        if not 0.0 < params.gamma <= 0.5:
            raise ValueError("gamma must be in (0, 1/2]")
        super().__init__(params)

    def psi(self, th) -> np.ndarray:
        p = self.params
        th = _arr(th)
        return p.eta * th ** (1.0 - p.gamma) * (1.0 + th) ** (p.gamma - 1.0)

    def dpsi(self, th) -> np.ndarray:
        th = _arr(th)
        return (1.0 - self.params.gamma) * self.psi(th) / (th * (1.0 + th))

    def _slice(self, k, th):
        rho, psi, drho, dpsi = self.rho(th), self.psi(th), self.drho(th), self.dpsi(th)
        R = np.sqrt(psi**2 * k**2 + 2.0 * rho * psi * th * k + th**2)
        w = 0.5 * (th + rho * psi * k + R)
        w_k = 0.5 * (rho * psi + psi * (psi * k + rho * th) / R)
        w_kk = 0.5 * psi**2 * th**2 * (1.0 - rho**2) / R**3
        d_rp = drho * psi + rho * dpsi
        w_th = 0.5 * (1.0 + d_rp * k + (psi * dpsi * k**2 + (d_rp * th + rho * psi) * k + th) / R)
        return w, w_k, w_kk, w_th

    def wing_slopes(self, th):
        rho, psi = self.rho(th), self.psi(th)
        return 0.5 * psi * (1.0 - rho), 0.5 * psi * (1.0 + rho)


class SVIThetaSurface(ThetaSurface):
    kind = "svi_theta"
    params_cls = SVIThetaParams
    frozen_after_last = True

    def raw(self, th) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
        """Raw SVI (a, b, rho, m, sigma) and their theta-derivatives: b = beta u^gamma_b with u = theta / (1 + theta),
        sigma = s theta^gamma_s (1 + theta)^(1 - gamma_s), m = (mu - rho / sqrt(1 - rho^2)) sigma, a such that w(0) = theta."""
        p = self.params
        th = _arr(th)
        u = th / (1.0 + th)
        b = p.beta * u**p.gamma_b
        db = p.gamma_b * b / (th * (1.0 + th))
        sig = p.s * th**p.gamma_s * (1.0 + th) ** (1.0 - p.gamma_s)
        dsig = sig * (p.gamma_s + th) / (th * (1.0 + th))
        rho, drho = self.rho(th), self.drho(th)
        c = p.mu - rho / np.sqrt(1.0 - rho**2)
        dc = -drho / (1.0 - rho**2) ** 1.5
        m, dm = c * sig, dc * sig + c * dsig
        S0 = np.sqrt(m**2 + sig**2)
        dS0 = (m * dm + sig * dsig) / S0
        a = th - b * (S0 - rho * m)
        da = 1.0 - db * (S0 - rho * m) - b * (dS0 - drho * m - rho * dm)
        return (a, b, rho, m, sig), (da, db, drho, dm, dsig)

    def _slice(self, k, th):
        (a, b, rho, m, sig), (da, db, drho, dm, dsig) = self.raw(th)
        x = k - m
        S = np.sqrt(x**2 + sig**2)
        w = a + b * (rho * x + S)
        w_k = b * (rho + x / S)
        w_kk = b * sig**2 / S**3
        w_th = da + db * (rho * x + S) + b * (drho * x - rho * dm + (-x * dm + sig * dsig) / S)
        return w, w_k, w_kk, w_th

    def wing_slopes(self, th):
        (_, b, rho, _, _), _ = self.raw(th)
        return b * (1.0 - rho), b * (1.0 + rho)


SURFACES: dict[str, type[ThetaSurface]] = {cls.kind: cls for cls in (SSVISurface, SVIThetaSurface)}


def surface_from_dict(d: dict) -> ThetaSurface:
    cls = SURFACES[d["kind"]]
    return cls(cls.params_cls.from_dict(d))


def arbitrage_check(surface: ThetaSurface, k=None, T=None) -> dict:
    """Calendar (dw/dT >= 0 at fixed k), butterfly (g >= 0) and w > 0 on a dense (k, T) grid.

    The increment of w along T on the grid is a derivative-free cross-check of calendar.
    """
    k = np.linspace(-1.5, 0.7, 441) if k is None else _arr(k)
    T = np.linspace(0.02, 9.2, 919) if T is None else _arr(T)
    KK, TT = np.meshgrid(k, T)
    w, w_k, w_kk, w_T = surface.derivatives(KK, TT)
    g = durrleman_g(KK, w, w_k, w_kk)
    dw_grid = np.diff(w, axis=0)
    left, right = surface.wing_slopes(surface.slice_theta(T))
    return {
        "k_range": [float(k.min()), float(k.max())],
        "T_range": [float(T.min()), float(T.max())],
        "n_points": int(KK.size),
        "min_dw_dT": float(w_T.min()),
        "n_calendar_violations": int((w_T < 0).sum()),
        "min_w_increment_along_T_grid": float(dw_grid.min()),
        "min_durrleman_g": float(g.min()),
        "n_butterfly_violations": int((g < 0).sum()),
        "min_total_variance": float(w.min()),
        "max_wing_slope": float(max(left.max(), right.max())),
        "wing_slopes_nondecreasing_in_T": bool((np.diff(left) >= -1e-14).all() and (np.diff(right) >= -1e-14).all()),
        "passed": bool(
            (w_T >= 0).all()
            and (g >= 0).all()
            and (dw_grid >= 0).all()
            and (w > 0).all()
            and max(left.max(), right.max()) <= LEE_BOUND
        ),
    }


@dataclass(frozen=True)
class FitResult:
    surface: ThetaSurface
    model: str
    weighting: str
    success: bool
    message: str
    n_quotes: int
    rmse_vol: float  # unweighted, all quotes, vol units
    weighted_rmse_vol: float
    max_abs_err_vol: float
    penalty: float  # sum of squared penalty residuals at the optimum (0 = no constraint binding)
    cost: float  # least-squares objective at the optimum
    per_expiry: list[dict]
    nfev: int = 0  # objective evaluations, Jacobian evaluations excluded

    def summary(self) -> dict:
        return {
            "model": self.model,
            "weighting": self.weighting,
            "optimizer_success": self.success,
            "optimizer_message": self.message,
            "optimizer_nfev": self.nfev,
            "n_quotes": self.n_quotes,
            "rmse_vol_points_unweighted": 100 * self.rmse_vol,
            "rmse_vol_points_weighted": 100 * self.weighted_rmse_vol,
            "max_abs_error_vol_points": 100 * self.max_abs_err_vol,
            "penalty_at_optimum": self.penalty,
            "objective": self.cost,
            "per_expiry": self.per_expiry,
        }


# Dense on the local vol table (k in [-3.5, 2.5]), plus sparse far-wing points so that dw/dT >= 0 holds past k = 2.5
PENALTY_K = np.concatenate([[-10.0, -8.0, -6.0, -5.0, -4.25], np.linspace(-3.5, 2.5, 121), [2.75, 3.0, 3.25, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0]])
BUMP_SHAPE_ANCHOR = 0.01  # ridge on the shape parameters in bump refits
RHO_SCALE_MIN = 0.01  # theta scale of the rho(theta) transition; smaller values are not identified
WEIGHTING = "vol residuals; each expiry carries the same total weight (1/sqrt(n_quotes of the expiry) per quote)"


def _initial_theta(q: VolQuotes) -> np.ndarray:
    th = []
    for T in q.expiries:
        m = q.T == T
        order = np.argsort(q.k[m])
        th.append(np.interp(0.0, q.k[m][order], q.total_variance[m][order]))
    th = np.maximum.accumulate(np.asarray(th))
    return th + 1e-6 * np.arange(1, th.size + 1)


# shape parameters per model: (name, lower, upper); eta is fitted as a fraction of eta_max
_SHAPE = {
    "ssvi": [("rho_inf", -0.999, 0.999), ("eta_frac", 1e-4, 1.0), ("gamma", 0.01, 0.5)],
    "essvi": [
        ("rho_0", -0.999, 0.999),
        ("rho_inf", -0.999, 0.999),
        ("log_rho_scale", np.log(RHO_SCALE_MIN), np.log(10.0)),
        ("eta_frac", 1e-4, 1.0),
        ("gamma", 0.01, 0.5),
    ],
    "svi_theta": [
        ("beta", 1e-3, 10.0),
        ("gamma_b", 0.05, 1.5),
        ("s", 1e-3, 20.0),
        ("gamma_s", 0.05, 1.5),
        ("mu", -3.0, 3.0),
        ("rho_0", -0.999, 0.999),
        ("rho_inf", -0.999, 0.999),
        ("log_rho_scale", np.log(RHO_SCALE_MIN), np.log(10.0)),
    ],
}


def _build(model: str, times: np.ndarray, x: np.ndarray) -> ThetaSurface:
    n = times.size
    theta = np.cumsum(np.exp(x[:n]))
    v = dict(zip([name for name, *_ in _SHAPE[model]], x[n:]))
    if model == "svi_theta":
        p = SVIThetaParams(
            times, theta, v["beta"], v["gamma_b"], v["s"], v["gamma_s"], v["mu"],
            v["rho_0"], v["rho_inf"], float(np.exp(v["log_rho_scale"])),
        )
        return SVIThetaSurface(p)
    rho_0 = v["rho_inf"] if model == "ssvi" else v["rho_0"]
    scale = 1.0 if model == "ssvi" else float(np.exp(v["log_rho_scale"]))
    eta = v["eta_frac"] * eta_max(max(abs(rho_0), abs(v["rho_inf"])), v["gamma"])
    return SSVISurface(SSVIParams(times, theta, float(rho_0), float(v["rho_inf"]), scale, float(eta), float(v["gamma"])))


def _pack(model: str, surface: ThetaSurface) -> np.ndarray:
    p = surface.params
    inc = np.log(np.diff(np.concatenate([[0.0], p.theta])))
    v = {f.name: getattr(p, f.name) for f in fields(p) if f.name not in ("times", "theta")}
    v["log_rho_scale"] = np.log(p.rho_scale)
    if model != "svi_theta":
        v["eta_frac"] = p.eta / eta_max(max(abs(p.rho_0), abs(p.rho_inf)), p.gamma)
    return np.concatenate([inc, [v[name] for name, *_ in _SHAPE[model]]])


def _penalty_theta_grid(surface: ThetaSurface, T_max: float) -> np.ndarray:
    """Slice thetas where the penalties apply: pillars, midpoints, short maturities, and up to theta(T_max) unless frozen."""
    th = surface.params.theta
    mids = np.sqrt(th[1:] * th[:-1])
    below = th[0] * np.array([0.02, 0.1, 0.3, 0.6])
    above = [] if surface.frozen_after_last else np.linspace(th[-1], float(surface.theta(T_max)), 4)[1:]
    return np.sort(np.concatenate([below, th, mids, above]))


def _penalties(surface: ThetaSurface, k: np.ndarray, T_max: float) -> np.ndarray:
    th = _penalty_theta_grid(surface, T_max)
    KK, TH = np.meshgrid(k, th)
    w, w_k, w_kk, w_th = surface._slice(KK, TH)
    g = durrleman_g(KK, np.maximum(w, 1e-12), w_k, w_kk)
    if surface.frozen_after_last:  # last slice shifted up by theta(T) - theta_last
        wl, wl_k, wl_kk, _ = surface._slice(k, th[-1])
        c = np.linspace(0.0, float(surface.theta(T_max)) - th[-1], 4)[1:, None]
        g = np.concatenate([g, durrleman_g(k, wl + c, wl_k, wl_kk)])
    left, right = surface.wing_slopes(th)
    parts = [
        np.maximum(1e-4 - g, 0.0).ravel(),  # butterfly, small safety margin
        np.maximum(1e-4 - w_th, 0.0).ravel(),  # calendar, small safety margin (dw/dtheta is O(1) near the money)
        np.maximum(1e-6 - w, 0.0).ravel(),
        np.maximum(-np.diff(left), 0.0),  # wing slopes nondecreasing in theta
        np.maximum(-np.diff(right), 0.0),
        np.maximum(np.maximum(left, right) - 0.99 * LEE_BOUND, 0.0),
    ]
    return np.concatenate(parts)


def fit_surface(
    quotes: VolQuotes,
    model: str = "ssvi",
    init: ThetaSurface | None = None,
    penalty_weight: float = 10.0,
    penalty_k: np.ndarray | None = None,
    T_max: float = 10.0,
    max_nfev: int = 5000,
    shape_anchor: float = 0.0,
    tol: float = 1e-8,
) -> FitResult:
    """Least squares on implied vols (see WEIGHTING) plus no-arbitrage penalties on PENALTY_K ("essvi", "svi_theta").
    `success` is False when `max_nfev` is reached. `shape_anchor` > 0 adds a ridge towards `init` on the shape
    parameters, since the svi_theta objective has nearly flat directions.
    """
    if model not in _SHAPE:
        raise ValueError(f"model must be one of {list(_SHAPE)}")
    times = quotes.expiries
    idx = np.searchsorted(times, quotes.T)
    wts = 1.0 / np.sqrt(np.bincount(idx, minlength=times.size)[idx])
    k_pen = PENALTY_K if penalty_k is None else _arr(penalty_k)

    if init is None:
        init = SSVISurface(SSVIParams(times, _initial_theta(quotes), -0.6, -0.6, 0.05, 0.8 * eta_max(0.6, 0.45), 0.45))
    if init.params.times.shape != times.shape or np.any(init.params.times != times):
        raise ValueError("init pillars differ from the quote expiries")
    if model == "svi_theta" and isinstance(init, SSVISurface):
        init = SVIThetaSurface(SVIThetaParams.from_ssvi(init.params))
    x0 = _pack(model, init)
    n = times.size
    lb = np.concatenate([np.full(n, -30.0), [lo for _, lo, _ in _SHAPE[model]]])
    ub = np.concatenate([np.full(n, 5.0), [hi for _, _, hi in _SHAPE[model]]])
    x0 = np.clip(x0, lb + 1e-9, ub - 1e-9)

    shape0 = x0[n:].copy()

    def residuals(x):
        s = _build(model, times, x)
        r = wts * (np.sqrt(np.maximum(s.total_variance(quotes.k, quotes.T), 1e-12) / quotes.T) - quotes.iv)
        parts = [r]
        if model != "ssvi":
            parts.append(penalty_weight * _penalties(s, k_pen, T_max))
        if shape_anchor > 0.0:
            parts.append(shape_anchor * (x[n:] - shape0))
        return np.concatenate(parts) if len(parts) > 1 else r

    sol = least_squares(residuals, x0, bounds=(lb, ub), x_scale="jac", max_nfev=max_nfev, ftol=tol, xtol=tol, gtol=tol)
    surf = _build(model, times, sol.x)
    err = surf.implied_vol(quotes.k, quotes.T) - quotes.iv
    pen = 0.0 if model == "ssvi" else float(np.sum((penalty_weight * _penalties(surf, k_pen, T_max)) ** 2))
    per = []
    for i, T in enumerate(times):
        m = idx == i
        per.append(
            {
                "T": float(T),
                "n_quotes": int(m.sum()),
                "rmse_vol_points": float(100 * np.sqrt(np.mean(err[m] ** 2))),
                "max_abs_error_vol_points": float(100 * np.abs(err[m]).max()),
                "k_range": [float(quotes.k[m].min()), float(quotes.k[m].max())],
            }
        )
    return FitResult(
        surface=surf,
        model=model,
        weighting=WEIGHTING,
        success=bool(sol.success),
        message=str(sol.message),
        n_quotes=quotes.n,
        rmse_vol=float(np.sqrt(np.mean(err**2))),
        weighted_rmse_vol=float(np.sqrt(np.sum((wts * err) ** 2) / np.sum(wts**2))),
        max_abs_err_vol=float(np.abs(err).max()),
        penalty=pen,
        cost=float(sol.cost),
        per_expiry=per,
        nfev=int(sol.nfev),
    )


def fit_free_slices(quotes: VolQuotes) -> list[dict]:
    """One SSVI slice (theta, rho, psi) per expiry with no term-structure link: the best any eSSVI surface can do per expiry."""
    out = []
    for T in quotes.expiries:
        m = quotes.T == T
        k, iv = quotes.k[m], quotes.iv[m]
        order = np.argsort(k)
        th0 = np.interp(0.0, k[order], quotes.total_variance[m][order])

        def res(p):
            R = np.sqrt(p[2] ** 2 * k**2 + 2 * p[1] * p[2] * p[0] * k + p[0] ** 2)
            return np.sqrt(0.5 * (p[0] + p[1] * p[2] * k + R) / T) - iv

        sol = least_squares(res, [th0, -0.6, 1.1 * np.sqrt(th0)], bounds=([1e-8, -0.999, 1e-8], [5.0, 0.999, 4.0]))
        out.append(
            {
                "T": float(T),
                "theta": float(sol.x[0]),
                "rho": float(sol.x[1]),
                "psi": float(sol.x[2]),
                "rmse_vol_points": float(100 * np.sqrt(np.mean(sol.fun**2))),
                "max_abs_error_vol_points": float(100 * np.abs(sol.fun).max()),
            }
        )
    return out


def svi_theta_starts(ssvi: SSVISurface) -> list[SVIThetaSurface]:
    """Multi-start set for "svi_theta": the exact SSVI embedding, then vertex shifts and correlations."""
    emb = SVIThetaParams.from_ssvi(ssvi.params)
    starts = [SVIThetaSurface(emb)]
    for mu in (-0.3, 0.0, 0.3):
        for rho in (-0.15, -0.4):
            starts.append(SVIThetaSurface(replace(emb, mu=mu, rho_0=rho, rho_inf=rho, rho_scale=0.1)))
    return starts


def fit_multistart(quotes: VolQuotes, model: str, inits: Sequence[ThetaSurface]) -> tuple[FitResult, list[float]]:
    """Best fit (lowest objective) over several starting surfaces; also returns every objective."""
    fits = [fit_surface(quotes, model, init=s) for s in inits]
    costs = [f.cost for f in fits]
    return fits[int(np.argmin(costs))], costs
