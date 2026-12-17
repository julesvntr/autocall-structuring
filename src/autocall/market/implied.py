"""Black-76 on the forward and implied-vol quotes from Eurex settlements.

- Black-76: C = DF [F N(d1) - K N(d2)], P = DF [K N(-d2) - F N(-d1)], d1,2 = (ln(F/K) +/- s^2/2) / s, s = sigma sqrt(T).
- Only out-of-the-money quotes enter the surface: puts for K < F, calls for K >= F.
- `QuoteFilter` drops settlements under `min_premium` index points (the tick is 0.1) and keeps log-moneyness
  k = ln(K/F) inside [-put_band sqrt(T), call_band sqrt(T)], clipped to [k_floor, k_cap], at least +/- `min_band`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import ndtr

from autocall.market.curves import DiscountCurve, ForwardCurve
from autocall.market.eurex import EurexData

_SQRT2PI = np.sqrt(2.0 * np.pi)

FloatOrArray = float | np.ndarray
BoolOrArray = bool | np.ndarray


def _d12(F, K, T, sigma):
    s = np.asarray(sigma, dtype=float) * np.sqrt(np.asarray(T, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.log(np.asarray(F, dtype=float) / np.asarray(K, dtype=float)) / s + 0.5 * s
    return d1, d1 - s


def black76_price(F, K, T, sigma, df: FloatOrArray = 1.0, is_call: BoolOrArray = True) -> np.ndarray:
    d1, d2 = _d12(F, K, T, sigma)
    call = df * (F * ndtr(d1) - K * ndtr(d2))
    put = df * (K * ndtr(-d2) - F * ndtr(-d1))
    return np.where(is_call, call, put)


def black76_vega(F, K, T, sigma, df: FloatOrArray = 1.0) -> np.ndarray:
    """dPrice/dsigma (per unit of vol, not per vol point); same for calls and puts."""
    d1, _ = _d12(F, K, T, sigma)
    return df * F * np.exp(-0.5 * d1 * d1) / _SQRT2PI * np.sqrt(T)


def black76_digital(F, K, T, sigma, df: FloatOrArray = 1.0, is_call: BoolOrArray = True) -> np.ndarray:
    """Cash-or-nothing paying 1 if F_T > K (call) or F_T < K (put), flat-vol (no skew term)."""
    _, d2 = _d12(F, K, T, sigma)
    return df * np.where(is_call, ndtr(d2), ndtr(-d2))


def implied_vol(price, F, K, T, df: FloatOrArray = 1.0, is_call: BoolOrArray = True, tol=1e-12, max_iter=100) -> np.ndarray:
    """Black-76 implied vol by safeguarded Newton (bisection fallback) in the bracket [1e-6, 10], vectorised.

    NaN where the price is outside the no-arbitrage bounds or its root lies outside the bracket.
    """
    price, F, K, T, df, is_call = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (price, F, K, T, df)), np.asarray(is_call, dtype=bool)
    )
    intrinsic = df * np.where(is_call, np.maximum(F - K, 0.0), np.maximum(K - F, 0.0))
    upper = df * np.where(is_call, F, K)
    valid = (price > intrinsic) & (price < upper) & (T > 0)
    lo, hi = np.full(price.shape, 1e-6), np.full(price.shape, 10.0)
    sig = np.full(price.shape, 0.2)
    for _ in range(max_iter):
        f = black76_price(F, K, T, sig, df, is_call) - price
        lo = np.where(f < 0, sig, lo)
        hi = np.where(f > 0, sig, hi)
        done = (np.abs(f) <= tol * np.maximum(price, 1e-300)) | (hi - lo < 1e-14)
        if np.all(done | ~valid):
            break
        v = black76_vega(F, K, T, sig, df)
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = sig - f / v
        bad = ~np.isfinite(newton) | (newton <= lo) | (newton >= hi)
        sig = np.where(done, sig, np.where(bad, 0.5 * (lo + hi), newton))
    inside = (price <= black76_price(F, K, T, 10.0, df, is_call)) & (price >= black76_price(F, K, T, 1e-6, df, is_call))
    return np.where(valid & inside, sig, np.nan)


@dataclass(frozen=True)
class QuoteFilter:
    """Filters on the quotes used in the fit."""

    min_premium: float = 1.0  # index points (10 ticks)
    put_band: float = 0.8
    call_band: float = 0.5
    min_band: float = 0.10  # band never narrower than +/- 0.10 (short expiries)
    k_floor: float = -1.5  # never deeper than 22% of the forward
    k_cap: float = 0.7  # never above 201% of the forward

    def bounds(self, T) -> tuple[np.ndarray, np.ndarray]:
        sq = np.sqrt(np.asarray(T, dtype=float))
        lo = np.maximum(np.minimum(-self.put_band * sq, -self.min_band), self.k_floor)
        hi = np.minimum(np.maximum(self.call_band * sq, self.min_band), self.k_cap)
        return lo, hi

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class VolQuotes:
    """Filtered out-of-the-money implied-vol quotes, flat arrays sorted by (T, K)."""

    T: np.ndarray
    K: np.ndarray
    k: np.ndarray  # ln(K / F(T)), F from parity at the pillar
    iv: np.ndarray
    price: np.ndarray  # settlement, index points (Black-76 value of iv on bumped snapshots)
    is_call: np.ndarray

    @property
    def n(self) -> int:
        return int(self.T.size)

    @property
    def expiries(self) -> np.ndarray:
        return np.unique(self.T)

    @property
    def total_variance(self) -> np.ndarray:
        return self.iv**2 * self.T

    def repriced(self, K, k, iv, F, DF) -> "VolQuotes":
        """Same expiries, new strikes, moneyness and vols on bumped curves F(T), DF(T).

        `price` becomes the Black-76 value (a model price, no longer a settlement).
        """
        iv = np.asarray(iv, dtype=float)
        if np.any(iv <= 0):
            raise ValueError("vol shift makes some implied vols non-positive")
        K, F = np.asarray(K, dtype=float), np.asarray(F, dtype=float)
        is_call = K >= F
        price = black76_price(F, K, self.T, iv, DF, is_call)
        return VolQuotes(self.T, K, np.asarray(k, dtype=float), iv, price, is_call)

    def to_dict(self) -> dict:
        return {
            "T": self.T.tolist(),
            "K": self.K.tolist(),
            "k": self.k.tolist(),
            "iv": self.iv.tolist(),
            "price": self.price.tolist(),
            "is_call": self.is_call.astype(int).tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "VolQuotes":
        a = {key: np.asarray(d[key], dtype=float) for key in ("T", "K", "k", "iv", "price")}
        return cls(**a, is_call=np.asarray(d["is_call"], dtype=bool))


def build_quotes(
    data: EurexData,
    discount: DiscountCurve,
    forward: ForwardCurve,
    filt: QuoteFilter = QuoteFilter(),
) -> tuple[VolQuotes, dict]:
    """Implied vols of the OTM settlements that pass `filt`; also returns per-filter drop counts."""
    cols = {key: [] for key in ("T", "K", "k", "iv", "price", "is_call")}
    stats = {"otm_candidates": 0, "below_min_premium": 0, "outside_band": 0, "no_implied_vol": 0}
    for ch in data.chains:
        F, DF = float(forward(ch.T)), float(discount(ch.T))
        is_call = ch.strikes >= F
        price = np.where(is_call, ch.call, ch.put)
        k = np.log(ch.strikes / F)
        quoted = np.isfinite(price)
        stats["otm_candidates"] += int(quoted.sum())
        cheap = quoted & (price < filt.min_premium)
        lo, hi = filt.bounds(ch.T)
        out = quoted & ~cheap & ((k < lo) | (k > hi))
        keep = quoted & ~cheap & ~out
        iv = implied_vol(price[keep], F, ch.strikes[keep], ch.T, DF, is_call[keep])
        good = np.isfinite(iv)
        stats["below_min_premium"] += int(cheap.sum())
        stats["outside_band"] += int(out.sum())
        stats["no_implied_vol"] += int((~good).sum())
        cols["T"].append(np.full(good.sum(), ch.T))
        cols["K"].append(ch.strikes[keep][good])
        cols["k"].append(k[keep][good])
        cols["iv"].append(iv[good])
        cols["price"].append(price[keep][good])
        cols["is_call"].append(is_call[keep][good])
    q = VolQuotes(**{key: np.concatenate(v) for key, v in cols.items()})
    stats["used"] = q.n
    return q, stats
