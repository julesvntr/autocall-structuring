"""Discount and forward curves implied by put-call parity on Eurex settlements.

- Per expiry, C - P = DF (F - K) is regressed on K over near-the-money strikes quoted on both sides: slope = -DF,
  intercept = DF F.
- ln DF and ln F are linear in T between pillars (DF(0) = 1, F(0) = spot), last segment extrapolated; a snapshot
  stores only the log-linear forward curve.
- Seasonal option (`SeasonalCarry`): on (t_{i-1}, t_i] the carry follows a clock C(T) instead of T,
  ln F(T) = ln F_loglinear(T) - s_i [C(T) - C(t_{i-1}) - w (C(t_i) - C(t_{i-1}))], w = (T - t_{i-1}) / (t_i - t_{i-1}).
- Rates and dividend yields are continuously compounded, T in years ACT/365.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from autocall.market.eurex import EurexData, OptionChain


@dataclass(frozen=True)
class ParityFit:
    T: float
    df: float
    fwd: float
    n_strikes: int
    k_min: float
    k_max: float
    rms_residual: float  # index points
    max_abs_residual: float
    se_df: float
    se_fwd: float


PARITY_BAND = 0.10  # |ln(K/S)| <= PARITY_BAND * max(1, sqrt(T)): near-the-money strikes for the parity regression
PARITY_MIN_STRIKES = 6


def parity_regression(
    chain: OptionChain, spot: float, band: float = PARITY_BAND, min_strikes: int = PARITY_MIN_STRIKES
) -> ParityFit:
    """OLS of C - P on K over both-sided strikes with |ln(K/S)| <= band * max(1, sqrt(T)).

    The band is widened until at least `min_strikes` strikes are used.
    """
    ok = chain.both_sides
    K_all, y_all = chain.strikes[ok], (chain.call - chain.put)[ok]
    if K_all.size < 3:
        raise ValueError(f"expiry {chain.expiry}: fewer than 3 strikes quoted on both sides")
    m = np.abs(np.log(K_all / spot))
    h = band * max(1.0, np.sqrt(chain.T))
    while (m <= h).sum() < min(min_strikes, K_all.size):
        h *= 1.25
    sel = m <= h
    K, y = K_all[sel], y_all[sel]
    X = np.column_stack([np.ones_like(K), K])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    dof = max(K.size - 2, 1)
    cov = (resid @ resid / dof) * np.linalg.inv(X.T @ X)
    df = -coef[1]
    fwd = coef[0] / df
    # delta method for F = -a / b
    grad = np.array([-1.0 / coef[1], coef[0] / coef[1] ** 2])
    return ParityFit(
        T=chain.T,
        df=float(df),
        fwd=float(fwd),
        n_strikes=int(K.size),
        k_min=float(K.min()),
        k_max=float(K.max()),
        rms_residual=float(np.sqrt(np.mean(resid**2))),
        max_abs_residual=float(np.abs(resid).max()),
        se_df=float(np.sqrt(cov[1, 1])),
        se_fwd=float(np.sqrt(grad @ cov @ grad)),
    )


def _loglinear(times: np.ndarray, log_values: np.ndarray, log_v0: float, T) -> np.ndarray:
    """Linear interpolation of log values with node (0, log_v0); last segment extrapolated; T <= 0 -> node 0."""
    t = np.concatenate([[0.0], times])
    y = np.concatenate([[log_v0], log_values])
    T = np.maximum(np.asarray(T, dtype=float), 0.0)
    out = np.interp(T, t, y)
    slope = (y[-1] - y[-2]) / (t[-1] - t[-2])
    return np.where(T > t[-1], y[-1] + slope * (T - t[-1]), out)


@dataclass(frozen=True)
class DiscountCurve:
    times: np.ndarray  # pillars, strictly increasing, > 0
    dfs: np.ndarray

    def __call__(self, T) -> np.ndarray:
        return np.exp(_loglinear(self.times, np.log(self.dfs), 0.0, T))

    def zero_rate(self, T) -> np.ndarray:
        """Continuously compounded zero rate; T -> 0 gives the first segment's forward rate."""
        T = np.asarray(T, dtype=float)
        Te = np.maximum(T, 1e-8)
        return -np.log(self(Te)) / Te

    def shifted(self, rate_shift: float) -> "DiscountCurve":
        """Parallel shift of zero rates: DF(T) exp(-d T) (exact under log-linear interpolation)."""
        return replace(self, dfs=self.dfs * np.exp(-rate_shift * self.times))


@dataclass(frozen=True)
class SeasonalCarry:
    """Cumulative clock that places the carry between forward pillars.

    `times` (years, non-decreasing) and `values` are the knots of C(T): linear between knots, right-continuous, so a
    repeated time is a jump (a dividend on its ex-date). `scale` holds one log carry per unit of clock for each pillar
    interval (t_{i-1}, t_i]; None means 1 everywhere.
    """

    times: np.ndarray
    values: np.ndarray
    scale: np.ndarray | None = None

    def __post_init__(self) -> None:
        t = np.asarray(self.times, dtype=float)
        v = np.asarray(self.values, dtype=float)
        if t.ndim != 1 or t.size == 0 or t.shape != v.shape:
            raise ValueError("clock knots: times and values must be 1-d arrays of the same non-zero length")
        if not (np.isfinite(t).all() and np.isfinite(v).all()):
            raise ValueError("clock knots must be finite")
        if (np.diff(t) < 0.0).any():
            raise ValueError("clock knot times must be non-decreasing (a repeated time is a jump)")
        object.__setattr__(self, "times", t)
        object.__setattr__(self, "values", v)
        if self.scale is not None:
            s = np.asarray(self.scale, dtype=float)
            if s.ndim != 1 or not np.isfinite(s).all():
                raise ValueError("scale must be a finite 1-d array, one entry per pillar interval")
            object.__setattr__(self, "scale", s)

    def clock(self, T) -> np.ndarray:
        """C(T), constant before the first and after the last knot."""
        T = np.asarray(T, dtype=float)
        t, v = self.times, self.values
        i = np.searchsorted(t, T, side="right") - 1  # last knot at or before T (the later of a repeated time)
        lo = np.clip(i, 0, t.size - 1)
        hi = np.minimum(lo + 1, t.size - 1)
        span = t[hi] - t[lo]
        frac = np.where(span > 0.0, (T - t[lo]) / np.where(span > 0.0, span, 1.0), 0.0)
        return np.where(i < 0, v[0], v[lo] + frac * (v[hi] - v[lo]))

    def log_correction(self, pillars: np.ndarray, T) -> np.ndarray:
        """s_i [C(T) - C(t_{i-1}) - w (C(t_i) - C(t_{i-1}))] on (t_{i-1}, t_i]; 0 for T <= 0 and beyond the last pillar.

        Subtracted from the log-linear ln F; exactly 0.0 at every pillar.
        """
        T = np.asarray(T, dtype=float)
        nodes = np.concatenate([[0.0], np.asarray(pillars, dtype=float)])
        n_int = nodes.size - 1
        scale = np.ones(n_int) if self.scale is None else self.scale
        if scale.shape != (n_int,):
            raise ValueError(f"scale has {scale.size} entries for {n_int} pillar intervals")
        k = np.searchsorted(nodes, T, side="left")  # T in (nodes[k-1], nodes[k]]
        inside = (k >= 1) & (k <= n_int)
        kk = np.clip(k, 1, n_int)
        a, b = nodes[kk - 1], nodes[kk]
        w = (T - a) / (b - a)
        ca, cb = self.clock(a), self.clock(b)
        corr = scale[kk - 1] * ((self.clock(T) - ca) - w * (cb - ca))
        return np.where(inside, corr, 0.0)


@dataclass(frozen=True)
class ForwardCurve:
    """Forward F(T) through the parity pillars: log-linear between them, or placed by a `SeasonalCarry`."""

    spot: float
    times: np.ndarray
    fwds: np.ndarray
    seasonal: SeasonalCarry | None = None  # None: ln F linear in T between pillars

    def __post_init__(self) -> None:
        s = self.seasonal
        if s is not None and s.scale is not None and s.scale.shape != np.shape(self.times):
            raise ValueError(f"seasonal scale has {s.scale.size} entries for {np.size(self.times)} pillar intervals")

    def __call__(self, T) -> np.ndarray:
        if self.seasonal is None:
            return self.spot * np.exp(_loglinear(self.times, np.log(self.fwds / self.spot), 0.0, T))
        log_fwd = _loglinear(self.times, np.log(self.fwds / self.spot), 0.0, T)
        return self.spot * np.exp(log_fwd - self.seasonal.log_correction(self.times, T))

    def shifted(self, log_shift_rate: float) -> "ForwardCurve":
        """F(T) exp(d T) (exact under log-linear interpolation, and under the seasonal option: the shift is linear in T)."""
        return replace(self, fwds=self.fwds * np.exp(log_shift_rate * self.times))


def implied_div_yield(discount: DiscountCurve, forward: ForwardCurve, T) -> np.ndarray:
    """Continuous dividend yield q(T) = r(T) - ln(F(T)/S) / T (repo and dividends together)."""
    T = np.maximum(np.asarray(T, dtype=float), 1e-8)
    return discount.zero_rate(T) - np.log(forward(T) / forward.spot) / T


def build_curves(data: EurexData, band: float = PARITY_BAND) -> tuple[DiscountCurve, ForwardCurve, list[ParityFit]]:
    fits = [parity_regression(c, data.spot, band) for c in data.chains]
    times = np.array([f.T for f in fits])
    if np.any(np.diff(times) <= 0):
        raise ValueError("expiries must be strictly increasing")
    discount = DiscountCurve(times, np.array([f.df for f in fits]))
    forward = ForwardCurve(data.spot, times, np.array([f.fwd for f in fits]))
    return discount, forward, fits
