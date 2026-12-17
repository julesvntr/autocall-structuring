"""Dupire local volatility from an implied total-variance surface.

- State: k = ln(S_t / F(t)), deterministic rates and dividends, so
      sigma_LV^2(k, t) = (dw/dT) / g(k),
      g = 1 - (k / w) dw/dk + 1/4 (-1/4 - 1/w + k^2 / w^2) (dw/dk)^2 + 1/2 d2w/dk2,
  with analytic derivatives from the surface and dw/dT at fixed k. g is Durrleman's butterfly function.
- For t < t_min the local vol is frozen at t_min. It is clipped to [floor, cap]; g <= 0 maps to the cap and
  dw/dT <= 0 to the floor (`LocalVolSettings`).
- `LocalVolTable` stores sigma_LV on a uniform (t, k) grid, linear in t then in k; k is clamped to the grid edges.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class LocalVolSettings:
    t_min: float = 1.0 / 52.0  # years (one week): below it the local vol is frozen
    floor: float = 0.03
    cap: float = 1.50
    k_min: float = -3.5  # table range in k = ln(S / F)
    k_max: float = 2.5
    n_k: int = 1201  # dk = 0.005
    t_max: float = 10.0
    dt: float = 1.0 / 208.0  # years (a quarter of a week), table step in t

    def k_grid(self) -> np.ndarray:
        return np.linspace(self.k_min, self.k_max, self.n_k)

    def t_grid(self) -> np.ndarray:
        n = int(round(self.t_max / self.dt))
        return np.arange(n + 1) * self.dt

    def to_dict(self) -> dict:
        return asdict(self)


def dupire_components(surface, k, t) -> tuple[np.ndarray, np.ndarray]:
    """(dw/dT, g) at (k, t), no clipping, no t floor."""
    k = np.asarray(k, dtype=float)
    w, w_k, w_kk, w_T = surface.derivatives(k, t)
    g = 1.0 - k / w * w_k + 0.25 * (-0.25 - 1.0 / w + k**2 / w**2) * w_k**2 + 0.5 * w_kk
    return w_T, g


def _clip(w_T, g, floor, cap):
    with np.errstate(divide="ignore", invalid="ignore"):
        var = np.where(g > 0, w_T / g, np.inf)
    var = np.where(w_T > 0, var, 0.0)
    return np.sqrt(np.clip(var, floor**2, cap**2))


class LocalVol:
    """Exact Dupire local vol of a surface; `__call__` uses the table once built."""

    def __init__(self, surface, settings: LocalVolSettings = LocalVolSettings()):
        self.surface = surface
        self.settings = settings
        self.table: LocalVolTable | None = None

    def exact(self, k, t) -> np.ndarray:
        """sigma_LV(k, t), k and t broadcast; t floored at t_min; clipped to [floor, cap]."""
        s = self.settings
        t = np.maximum(np.asarray(t, dtype=float), s.t_min)
        w_T, g = dupire_components(self.surface, k, t)
        return _clip(w_T, g, s.floor, s.cap)

    def binding(self, k, t) -> dict:
        """How often floor, cap, g <= 0 or dw/dT <= 0 bind at the given points (t floored)."""
        s = self.settings
        w_T, g = dupire_components(self.surface, k, np.maximum(np.asarray(t, dtype=float), s.t_min))
        with np.errstate(divide="ignore", invalid="ignore"):
            var = np.where((g > 0) & (w_T > 0), w_T / g, np.nan)
        n = int(np.broadcast(np.asarray(k), np.asarray(t)).size)
        return {
            "n_points": n,
            "n_floor": int(((var < s.floor**2) | (w_T <= 0)).sum()),
            "n_cap": int(((var > s.cap**2) | (g <= 0)).sum()),
            "n_nonpositive_g": int((g <= 0).sum()),
            "n_nonpositive_dw_dT": int((w_T <= 0).sum()),
            "min_unclipped_vol": float(np.sqrt(np.nanmin(var))),
            "max_unclipped_vol": float(np.sqrt(np.nanmax(var))),
        }

    def tabulate(self) -> "LocalVolTable":
        s = self.settings
        k, t = s.k_grid(), s.t_grid()
        self.table = LocalVolTable(k, t, self.exact(k[None, :], t[:, None]))
        return self.table

    def __call__(self, k, t: float) -> np.ndarray:
        if self.table is None:
            return self.exact(k, t)
        return self.table(k, t)


class LocalVolTable:
    """sigma_LV on a uniform (t, k) grid; linear in t, then linear in k, k clamped to the grid."""

    def __init__(self, k_grid: np.ndarray, t_grid: np.ndarray, values: np.ndarray):
        dk = np.diff(k_grid)
        if not np.allclose(dk, dk[0], rtol=1e-9, atol=0.0):
            raise ValueError("k grid must be uniform")
        self.k_grid, self.t_grid, self.values = k_grid, t_grid, values
        self._k0, self._inv_dk, self._umax = float(k_grid[0]), 1.0 / float(dk[0]), k_grid.size - 1 - 1e-9
        self._cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    def row(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Local vols on the k grid at time t (linear in t) and their increments."""
        t = float(t)
        r = self._cache.get(t)
        if r is None:
            tg = self.t_grid
            tc = min(max(t, tg[0]), tg[-1])
            j = min(int(np.searchsorted(tg, tc, side="right")) - 1, tg.size - 2)
            lam = (tc - tg[j]) / (tg[j + 1] - tg[j])
            v = (1.0 - lam) * self.values[j] + lam * self.values[j + 1]
            r = (v, np.diff(v))
            if len(self._cache) >= 1024:  # about 20 MB at the default grid
                self._cache.clear()
            self._cache[t] = r
        return r

    def __call__(self, k, t: float) -> np.ndarray:
        """Vectorised in k, scalar t; does not modify k."""
        v, dv = self.row(t)
        u = np.clip((np.asarray(k, dtype=float) - self._k0) * self._inv_dk, 0.0, self._umax)
        i = u.astype(np.intp)
        return v[i] + (u - i) * dv[i]


def tabulation_error(lv: LocalVol, n_k: int = 900, n_t: int = 400, region: str = "all") -> dict:
    """Table vs exact local vol at random points off the grid nodes (fixed seed).

    region "all": the whole table; "likely": |k + 0.5 v t| <= 4 sqrt(v t), v the ATM implied variance at t.
    """
    table = lv.table if lv.table is not None else lv.tabulate()
    s = lv.settings
    rng = np.random.default_rng(12345)
    k = rng.uniform(s.k_min, s.k_max, n_k)
    t = rng.uniform(s.t_min, s.t_max, n_t)
    KK, TT = np.meshgrid(k, t)
    exact = lv.exact(KK, TT)
    tab = np.stack([table(k, ti) for ti in t])
    mask = np.ones_like(KK, dtype=bool)
    if region == "likely":
        v = lv.surface.implied_vol(0.0, TT) ** 2
        mask = np.abs(KK + 0.5 * v * TT) <= 4.0 * np.sqrt(v * TT)
    err = (tab - exact)[mask]
    return {
        "region": region,
        "n_points": int(mask.sum()),
        "max_abs_error_vol_points": float(100 * np.abs(err).max()),
        "rmse_vol_points": float(100 * np.sqrt(np.mean(err**2))),
        "max_rel_error": float(np.abs(err / exact[mask]).max()),
    }
