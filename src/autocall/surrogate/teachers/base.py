"""The `Teacher` interface, designs, Monte Carlo legs, path diagnostics and the network for any teacher.

Product as in `autocall.surrogate.data`: worst-of 3 assets sharing every parameter, annual observations, price(c) = A + c K.
A teacher's sampler gives the worst-of performance at the annual dates,

    sampler(x, n_obs, n_paths, generator, antithetic=True) -> (n_points, n_paths, n_obs),

x the (n_points, d) raw features in column order, each point with its own paths, E[S_a(t)] = S_a(0) exp((r - q) t).
Antithetic: first half of the paths from Z, second from -Z; jump counts and regime paths are shared by the halves.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import torch
from scipy.stats import qmc

from autocall.surrogate.data import AUTOCALL_TRIGGER, COUPON_BARRIER, FEATURES, N_ASSETS, Domain
from autocall.surrogate.model import Architecture, SurrogateMLP
from autocall.surrogate.payoff import cashflow_components, discounted_legs

TRANSFORMS = ("identity", "sqrt_one_minus")  # sqrt_one_minus: f = sqrt(1 - x), for correlations
REQUIRED_FEATURES = ("rate", "div", "barrier")
MATURITY_NAME = "maturity"  # integer number of annual observations, always the last column
BS_FEATURES = FEATURES  # column order of the Black-Scholes rows given to `Teacher.bs_limit`
PAYOFF_RULES: Mapping[str, Any] = MappingProxyType({"coupon_barrier": COUPON_BARRIER, "autocall_trigger": AUTOCALL_TRIGGER, "memory": True})
LEG_KEYS = ("A", "K", "var_A", "var_K", "cov_AK")
CORRELATION_LIMITS = (-1.0 / (N_ASSETS - 1), 1.0)  # equal pairwise correlations keeping the matrix positive semi-definite
# Keys of model.json written by `save_teacher_model`; metadata cannot reuse them.
MODEL_KEYS = ("architecture", "input_normalisation", "output_standardisation", "teacher", "features", "transforms", "domain", "scheme")


@dataclass(frozen=True)
class Feature:
    """One column of a teacher's parameter rows: [lo, hi] is the domain (test box, input normalisation), [hard_lo, hard_hi]
    where the model is valid, which a widened training box never leaves. transform "sqrt_one_minus" needs hard_hi <= 1;
    integer marks the maturity, never widened.
    """

    name: str
    lo: float
    hi: float
    hard_lo: float = -math.inf
    hard_hi: float = math.inf
    transform: str = "identity"
    integer: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a feature needs a name")
        if self.transform not in TRANSFORMS:
            raise ValueError(f"feature {self.name!r}: unknown transform {self.transform!r} (known: {TRANSFORMS})")
        if not (math.isfinite(self.lo) and math.isfinite(self.hi) and self.lo < self.hi):
            raise ValueError(f"feature {self.name!r}: the domain needs finite lo < hi, got [{self.lo}, {self.hi}]")
        if not (self.hard_lo <= self.lo and self.hi <= self.hard_hi):
            raise ValueError(f"feature {self.name!r}: the domain [{self.lo}, {self.hi}] leaves the hard limits [{self.hard_lo}, {self.hard_hi}]")
        if self.integer and (self.lo != round(self.lo) or self.hi != round(self.hi)):
            raise ValueError(f"feature {self.name!r}: an integer feature needs whole-number bounds, got [{self.lo}, {self.hi}]")
        if self.transform == "sqrt_one_minus" and self.hard_hi > 1.0:
            raise ValueError(f"feature {self.name!r}: sqrt_one_minus needs hard_hi <= 1 (sqrt(1 - x) is clamped to zero above)")


@dataclass(frozen=True, eq=False)
class Teacher:
    """A Monte Carlo model of the worst-of family: columns, sampler, scheme and stated assumptions.
    features: "rate", "div" and "barrier" in every teacher, the integer "maturity" last. bs_limit maps rows in the
    Black-Scholes column order (`BS_FEATURES`) to rows of this teacher with the Black-Scholes law.
    """

    name: str
    label: str
    features: tuple[Feature, ...]
    sampler: Callable[..., torch.Tensor]
    scheme: Mapping[str, object]
    assumptions: tuple[str, ...]
    bs_limit: Callable[[np.ndarray], np.ndarray]

    def __post_init__(self) -> None:
        if isinstance(self.assumptions, str):
            raise TypeError("assumptions must be a sequence of strings, not one string")
        object.__setattr__(self, "features", tuple(self.features))
        object.__setattr__(self, "assumptions", tuple(self.assumptions))
        object.__setattr__(self, "scheme", MappingProxyType(dict(self.scheme)))
        if not self.name:
            raise ValueError("a teacher needs a name")
        if not self.features or not all(isinstance(f, Feature) for f in self.features):
            raise TypeError(f"teacher {self.name!r}: features must be a non-empty sequence of Feature")
        names = self.names
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"teacher {self.name!r}: duplicate feature names {duplicates}")
        missing = [n for n in REQUIRED_FEATURES if n not in names]
        if missing:
            raise ValueError(f"teacher {self.name!r}: missing the features {missing}")
        last = self.features[-1]
        if last.name != MATURITY_NAME or not last.integer:
            raise ValueError(f"teacher {self.name!r}: {MATURITY_NAME!r} must be the last feature and an integer one")
        if last.lo < 1:
            raise ValueError(f"teacher {self.name!r}: the maturity is at least one annual observation")
        others = [f.name for f in self.features[:-1] if f.integer]
        if others:
            raise ValueError(f"teacher {self.name!r}: only {MATURITY_NAME!r} is an integer feature, got {others}")
        if not isinstance(self.scheme.get("kind"), str):
            raise ValueError(f"teacher {self.name!r}: the scheme needs a 'kind' (exact, qe, log_euler)")
        if not callable(self.sampler) or not callable(self.bs_limit):
            raise TypeError(f"teacher {self.name!r}: sampler and bs_limit must be callable")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.features)

    @property
    def dim(self) -> int:
        return len(self.features)

    @property
    def lo(self) -> np.ndarray:
        return np.array([f.lo for f in self.features], dtype=float)

    @property
    def hi(self) -> np.ndarray:
        return np.array([f.hi for f in self.features], dtype=float)

    def column(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError:
            raise ValueError(f"teacher {self.name!r} has no feature {name!r} (features: {self.names})") from None

    def columns(self, x, *names: str) -> tuple:
        return tuple(x[:, self.column(n)] for n in names)

    def rows(self, **columns) -> np.ndarray:
        missing = [n for n in self.names if n not in columns]
        unknown = [n for n in columns if n not in self.names]
        if missing or unknown:
            raise ValueError(f"teacher {self.name!r}: rows need exactly the features {self.names} (missing {missing}, unknown {unknown})")
        cols = np.broadcast_arrays(*(np.atleast_1d(np.asarray(columns[n], dtype=float)) for n in self.names))
        return np.stack(cols, axis=1)

    def box(self, widen: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """(lo, hi) of the domain with each non-integer range moved out by widen x width per side, within the hard limits."""
        lo, hi = self.lo, self.hi
        d = widen * (hi - lo)
        d[np.array([f.integer for f in self.features], dtype=bool)] = 0.0
        lo = np.maximum(lo - d, np.array([f.hard_lo for f in self.features], dtype=float))
        hi = np.minimum(hi + d, np.array([f.hard_hi for f in self.features], dtype=float))
        if not np.all(lo < hi):
            raise ValueError(f"teacher {self.name!r}: the box resized by {widen} is empty")
        return lo, hi

    def box_dict(self, widen: float = 0.0) -> dict[str, list]:
        lo, hi = self.box(widen)
        return {f.name: [int(a), int(b)] if f.integer else [float(a), float(b)] for f, a, b in zip(self.features, lo, hi)}

    def contains(self, x: np.ndarray, widen: float = 0.0) -> np.ndarray:
        lo, hi = self.box(widen)
        x = _rows(self, x)
        return ((x >= lo) & (x <= hi)).all(axis=1)

    def with_scheme(self, **overrides) -> "Teacher":
        """The same teacher with scheme settings (steps_per_year) overridden, passed to the sampler and recorded in `scheme`."""
        if not overrides:
            return self
        return replace(self, sampler=partial(self.sampler, **overrides), scheme={**self.scheme, **overrides})

    def as_dict(self) -> dict:
        """JSON-safe description for the metrics; an infinite hard limit is written None."""
        finite = lambda v: float(v) if math.isfinite(v) else None  # noqa: E731
        return {
            "name": self.name,
            "label": self.label,
            "features": list(self.names),
            "transforms": {f.name: f.transform for f in self.features},
            "domain": self.box_dict(),
            "hard_limits": {f.name: [finite(f.hard_lo), finite(f.hard_hi)] for f in self.features},
            "integer_features": [f.name for f in self.features if f.integer],
            "scheme": dict(self.scheme),
            "assumptions": list(self.assumptions),
        }


# Columns shared by every teacher, with the Black-Scholes domain.
_FAMILY = Domain()
RATE = Feature("rate", *_FAMILY.rate)
DIV = Feature("div", *_FAMILY.div)
BARRIER = Feature("barrier", *_FAMILY.barrier)  # fraction of the initial level
MATURITY = Feature(MATURITY_NAME, *_FAMILY.maturity, integer=True)


def correlation_feature(name: str, lo: float = _FAMILY.rho[0], hi: float = _FAMILY.rho[1]) -> Feature:
    return Feature(name, lo, hi, hard_lo=CORRELATION_LIMITS[0], hard_hi=CORRELATION_LIMITS[1], transform="sqrt_one_minus")


def bs_columns(bs_rows: np.ndarray) -> dict[str, np.ndarray]:
    rows = np.atleast_2d(np.asarray(bs_rows, dtype=float))
    if rows.shape[1] != len(BS_FEATURES):
        raise ValueError(f"Black-Scholes rows have the {len(BS_FEATURES)} columns {BS_FEATURES}, got shape {rows.shape}")
    return dict(zip(BS_FEATURES, rows.T))


def _rows(teacher: Teacher, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != teacher.dim:
        raise ValueError(f"teacher {teacher.name!r}: rows must be (n, {teacher.dim}) in the order {teacher.names}, got shape {x.shape}")
    return x


def _check_paths(n_paths: int) -> None:
    if n_paths % 2 or n_paths < 4:
        raise ValueError("n_paths must be even (antithetic) and at least 4 (variance of the pair averages)")


def design(teacher: Teacher, n: int, seed: int, widen: float = 0.0) -> np.ndarray:
    """(n, d) scrambled Sobol design over `teacher.box(widen)`, one dimension per feature."""
    lo, hi = teacher.box(widen)
    u = qmc.Sobol(d=teacher.dim, scramble=True, seed=seed).random(n)
    x = lo + u * (hi - lo)
    t_lo, t_hi = lo[-1], hi[-1]
    x[:, -1] = t_lo + np.minimum(np.floor(u[:, -1] * (t_hi - t_lo + 1)), t_hi - t_lo)
    return x


def boundary_mask(teacher: Teacher, x: np.ndarray, frac: float = 0.10) -> np.ndarray:
    """True where any input lies within `frac` of its range width from an edge of the domain (T = lo and T = hi included)."""
    lo, hi = teacher.lo, teacher.hi
    d = frac * (hi - lo)
    x = _rows(teacher, x)
    return ((x <= lo + d) | (x >= hi - d)).any(axis=1)


def _worst_paths(teacher: Teacher, x: torch.Tensor, n_paths: int, generator: torch.Generator, antithetic: bool):
    """Returns (worst, maturity, barrier, rate): worst is (n_points, n_paths, n_obs) with n_obs the longest maturity; the others are (n_points, 1), maturity int64."""
    if x.ndim != 2 or x.shape[1] != teacher.dim:
        raise ValueError(f"teacher {teacher.name!r}: rows must be (n_points, {teacher.dim}) in the order {teacher.names}, got shape {tuple(x.shape)}")
    maturity, barrier, rate = teacher.columns(x, MATURITY_NAME, "barrier", "rate")
    mat = maturity.round().to(torch.int64)
    n_obs = int(mat.max().item())
    worst = teacher.sampler(x, n_obs, n_paths, generator, antithetic)
    if tuple(worst.shape) != (x.shape[0], n_paths, n_obs):
        raise ValueError(f"teacher {teacher.name!r}: the sampler returned shape {tuple(worst.shape)}, expected {(x.shape[0], n_paths, n_obs)}")
    return worst, mat[:, None], barrier[:, None], rate[:, None]


def path_legs(teacher: Teacher, x: torch.Tensor, n_paths: int, generator: torch.Generator, antithetic: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-path legs (a, k), each (n_points, n_paths); the path value at coupon rate c is a + c k."""
    worst, mat, barrier, rate = _worst_paths(teacher, x, n_paths, generator, antithetic)
    return discounted_legs(worst, mat, barrier, rate, **PAYOFF_RULES)


def training_labels(
    teacher: Teacher,
    x: np.ndarray,
    paths_per_point: int,
    seed: int,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    paths_per_chunk: int = 2_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-point averages of the legs over a few antithetic paths (Huge and Savine), y (n, 2) = [A_hat, K_hat].
    Also their variance (n, 2) from the antithetic pair spread; all paths from one generator seeded with `seed`.
    """
    _check_paths(paths_per_point)
    x = _rows(teacher, x)
    g = torch.Generator(device=device).manual_seed(seed)
    n = x.shape[0]
    y = np.empty((n, 2))
    var = np.empty((n, 2))
    chunk = max(1, paths_per_chunk // paths_per_point)
    for s in range(0, n, chunk):
        xt = torch.as_tensor(x[s : s + chunk], dtype=dtype, device=device)
        a, k = path_legs(teacher, xt, paths_per_point, g)
        legs = torch.stack([a, k], dim=-1)
        half = paths_per_point // 2
        pairs = (0.5 * (legs[:, :half] + legs[:, half:])).cpu().double()
        y[s : s + chunk] = pairs.mean(dim=1).cpu().numpy()
        var[s : s + chunk] = (pairs.var(dim=1, correction=1) / half).cpu().numpy()
    return y, var


def _pair_chunks(n_paths: int, paths_per_chunk: int) -> Iterator[int]:
    half = n_paths // 2
    sub = max(2, min(n_paths, paths_per_chunk) // 2 * 2)
    done = 0
    while done < half:
        m = min(sub // 2, half - done)
        yield m
        done += m


def _leg_pair_sums(a: torch.Tensor, k: torch.Tensor, m: int) -> torch.Tensor:
    """Sums over the m antithetic pairs of pa, pk, pa^2, pk^2, pa pk (pair averages of the legs), float64 (5,)."""
    pa = (0.5 * (a[0, :m] + a[0, m:])).cpu().double()
    pk = (0.5 * (k[0, :m] + k[0, m:])).cpu().double()
    return torch.stack([pa.sum(), pk.sum(), (pa * pa).sum(), (pk * pk).sum(), (pa * pk).sum()])


def _leg_estimates(sums: torch.Tensor, half: int) -> tuple[float, float, float, float, float]:
    """`LEG_KEYS` values from the sums of `_leg_pair_sums` over `half` pairs. Variances are floored at zero, since for a
    constant leg S2 - h m^2 is a rounding residue of either sign; a NaN stays a NaN.
    """
    sa, sk, saa, skk, sak = sums.tolist()
    ma, mk = sa / half, sk / half
    var_a = (saa - half * ma * ma) / (half - 1) / half
    var_k = (skk - half * mk * mk) / (half - 1) / half
    return ma, mk, 0.0 if var_a < 0.0 else var_a, 0.0 if var_k < 0.0 else var_k, (sak - half * ma * mk) / (half - 1) / half


def mc_legs(
    teacher: Teacher,
    x: np.ndarray,
    n_paths: int,
    seed: int,
    device: str = "cpu",
    dtype: torch.dtype = torch.float64,
    paths_per_chunk: int = 1_000_000,
) -> dict[str, np.ndarray]:
    """Antithetic MC legs per row of x, point j on its own generator seeded with seed + j; A, K, var_A, var_K, cov_AK of
    the mean estimators, Var(A + c K) = var_A + c^2 var_K + 2 c cov_AK, variances floored at zero. Paths in `dtype` on
    `device` (float32 on MPS), pair averages summed in float64 on the CPU.
    """
    _check_paths(n_paths)
    x = _rows(teacher, x)
    n = x.shape[0]
    out = {key: np.empty(n) for key in LEG_KEYS}
    half = n_paths // 2
    for j in range(n):
        g = torch.Generator(device=device).manual_seed(seed + j)
        xt = torch.as_tensor(x[j : j + 1], dtype=dtype, device=device)
        sums = torch.zeros(5, dtype=torch.float64)
        for m in _pair_chunks(n_paths, paths_per_chunk):
            a, k = path_legs(teacher, xt, 2 * m, g)
            sums += _leg_pair_sums(a, k, m)
        for key, value in zip(LEG_KEYS, _leg_estimates(sums, half)):
            out[key][j] = value
    return out


def _add_pairs(sums: torch.Tensor, q: torch.Tensor, m: int) -> torch.Tensor:
    """Add to sums (2, c) the sums of the pair averages of q (2m, c) and of their squares; returns the pair averages."""
    p = (0.5 * (q[:m] + q[m:])).cpu().double()
    sums[0] += p.sum(dim=0)
    sums[1] += (p * p).sum(dim=0)
    return p


def _pair_estimate(sums: torch.Tensor, half: int) -> tuple[np.ndarray, np.ndarray]:
    mean = sums[0] / half
    var = torch.clamp(sums[1] - half * mean * mean, min=0.0) / (half - 1) / half
    return mean.numpy(), torch.sqrt(var).numpy()


def path_diagnostics(
    teacher: Teacher,
    x: np.ndarray,
    n_paths: int,
    seed: int,
    device: str = "cpu",
    dtype: torch.dtype = torch.float64,
    paths_per_chunk: int = 1_000_000,
    cdf_levels=None,
) -> dict:
    """Where the note ends and what the tail does, per row of x, on the paths of `mc_legs`; `<key>_se` is the error of `<key>`.
    worst_given_knock_in: mean worst-of at maturity on knock-in paths, NaN when none; its delta-method error is NaN under
    two knock-in pairs and too small while few paths knock in. cdf: P(worst-of at maturity < level) over all paths.
    end_probability: a list of n arrays, one per row and as long as its maturity, P(the note ends at observation i), the
    last entry being maturity; each sums to one.
    """
    _check_paths(n_paths)
    x = _rows(teacher, x)
    n = x.shape[0]
    half = n_paths // 2
    levels = np.empty(0) if cdf_levels is None else np.atleast_1d(np.asarray(cdf_levels, dtype=float))
    lv = torch.as_tensor(levels, dtype=dtype, device=device)
    maturities = np.rint(x[:, teacher.column(MATURITY_NAME)]).astype(int)

    names = ("knock_in_probability", "worst_given_knock_in", "expected_life_years")
    out: dict = {"end_probability": [], "end_probability_se": []}
    out.update({key: np.empty(n) for name in names for key in (name, f"{name}_se")})
    if cdf_levels is not None:
        out.update({"cdf_levels": levels, "cdf": np.empty((n, levels.size)), "cdf_se": np.empty((n, levels.size))})
    out.update({key: np.empty(n) for key in LEG_KEYS})

    for j in range(n):
        g = torch.Generator(device=device).manual_seed(seed + j)
        xt = torch.as_tensor(x[j : j + 1], dtype=dtype, device=device)
        n_obs = int(maturities[j])
        leg_sums = torch.zeros(5, dtype=torch.float64)
        end_sums = torch.zeros((2, n_obs), dtype=torch.float64)
        core_sums = torch.zeros((2, 3), dtype=torch.float64)  # knock-in, worst-of on knock-in, life
        cdf_sums = torch.zeros((2, levels.size), dtype=torch.float64)
        cross = 0.0  # over the pairs, (knock-in average) x (worst-of on knock-in average)
        knock_in_pairs = 0
        for m in _pair_chunks(n_paths, paths_per_chunk):
            worst, mat, barrier, rate = _worst_paths(teacher, xt, 2 * m, g, True)
            leg_sums += _leg_pair_sums(*discounted_legs(worst, mat, barrier, rate, **PAYOFF_RULES), m)
            _, _, end_obs = cashflow_components(worst, mat, barrier, **PAYOFF_RULES)
            end, final = end_obs[0], worst[0, :, n_obs - 1]
            knock_in = (end == n_obs - 1) & (final < barrier[0, 0].to(final.dtype))
            _add_pairs(end_sums, (end[:, None] == torch.arange(n_obs, device=end.device)).to(final.dtype), m)
            core = torch.stack([knock_in.to(final.dtype), torch.where(knock_in, final, 0.0), (end + 1).to(final.dtype)], dim=1)
            p = _add_pairs(core_sums, core, m)
            cross += float((p[:, 0] * p[:, 1]).sum())
            knock_in_pairs += int((p[:, 0] > 0.0).sum())
            if levels.size:
                _add_pairs(cdf_sums, (final[:, None] < lv).to(final.dtype), m)

        for key, value in zip(LEG_KEYS, _leg_estimates(leg_sums, half)):
            out[key][j] = value
        mean, se = _pair_estimate(end_sums, half)
        out["end_probability"].append(mean)
        out["end_probability_se"].append(se)
        mean, se = _pair_estimate(core_sums, half)
        out["knock_in_probability"][j], out["knock_in_probability_se"][j] = mean[0], se[0]
        out["expected_life_years"][j], out["expected_life_years_se"][j] = mean[2], se[2]
        s_ki, s_perf = float(core_sums[0, 0]), float(core_sums[0, 1])
        ratio = ratio_se = math.nan
        if s_ki > 0.0:
            ratio = s_perf / s_ki
        if knock_in_pairs >= 2:  # delta method on the pair residuals u - ratio * v
            resid = max(float(core_sums[1, 1]) - 2.0 * ratio * cross + ratio * ratio * float(core_sums[1, 0]), 0.0)
            ratio_se = math.sqrt(resid / (half - 1) / half) / mean[0]
        out["worst_given_knock_in"][j], out["worst_given_knock_in_se"][j] = ratio, ratio_se
        if cdf_levels is not None:
            out["cdf"][j], out["cdf_se"][j] = _pair_estimate(cdf_sums, half)
    return out


def jump_compensator(mu_j, sigma_j) -> torch.Tensor:
    """kappa_J = exp(mu_j + sigma_j^2 / 2) - 1 for a log jump J ~ N(mu_j, sigma_j^2); the drift gives up lam kappa_J per year."""
    if not isinstance(mu_j, torch.Tensor) and not isinstance(sigma_j, torch.Tensor):
        mu_j, sigma_j = torch.as_tensor(mu_j, dtype=torch.float64), torch.as_tensor(sigma_j, dtype=torch.float64)
    return torch.expm1(mu_j + 0.5 * sigma_j * sigma_j)


def sample_jump_counts(lam: torch.Tensor, n_base: int, n_obs: int, generator: torch.Generator) -> torch.Tensor:
    """Poisson(lam) jump counts per year, (n_points, n_base, n_obs); lam is (n_points,), per year, >= 0.

    With antithetic sampling the caller reuses the same counts for the -Z half.
    """
    if lam.ndim != 1:
        raise ValueError(f"lam must be (n_points,), got shape {tuple(lam.shape)}")
    if not bool(((lam >= 0) & torch.isfinite(lam)).all()):
        raise ValueError("jump intensities must be finite and non-negative")
    rates = lam.reshape(-1, 1, 1).expand(lam.shape[0], n_base, n_obs)
    return torch.poisson(rates, generator=generator)


class TeacherMLP(SurrogateMLP):
    """`SurrogateMLP` for any teacher: raw parameters (n, d) in the teacher's column order -> [A, K].
    "sqrt_one_minus" columns become sqrt(max(1 - x, 0)), then every column maps affinely to [-1, 1] over the domain.
    teacher: a `Teacher` or its `as_dict` mapping; `arch.n_inputs` is replaced by the number of features.
    """

    # buffers, declared for the type checker
    x_lo: torch.Tensor
    x_hi: torch.Tensor
    f_lo: torch.Tensor
    f_hi: torch.Tensor
    y_mean: torch.Tensor
    y_std: torch.Tensor
    sqrt_mask: torch.Tensor

    def __init__(self, teacher: Teacher | Mapping[str, Any], y_mean, y_std, arch: Architecture = Architecture()):
        if not isinstance(teacher, (Teacher, Mapping)):
            raise TypeError("teacher must be a Teacher or a mapping laid out as Teacher.as_dict()")
        spec: Mapping[str, Any] = teacher.as_dict() if isinstance(teacher, Teacher) else teacher
        names = tuple(spec["features"])
        transforms = tuple(spec["transforms"][n] for n in names)
        unknown = sorted(set(transforms) - set(TRANSFORMS))
        if unknown:
            raise ValueError(f"unknown transforms {unknown} (known: {TRANSFORMS})")
        domain = {n: list(spec["domain"][n]) for n in names}
        super().__init__([domain[n][0] for n in names], [domain[n][1] for n in names], y_mean, y_std, replace(arch, n_inputs=len(names)))
        self.teacher_name = str(spec["name"])
        self.feature_names = names
        self.transforms = transforms
        self.domain = domain
        self.scheme = dict(spec["scheme"])
        # not persistent: the state dict keeps the keys of SurrogateMLP
        self.register_buffer("sqrt_mask", torch.tensor([t == "sqrt_one_minus" for t in transforms]), persistent=False)
        self.has_sqrt = "sqrt_one_minus" in transforms
        f = self.network_features(torch.stack([self.x_lo, self.x_hi]))
        self.f_lo, self.f_hi = f.amin(dim=0), f.amax(dim=0)
        if not bool((self.f_hi > self.f_lo).all()):
            raise ValueError("a feature has a degenerate range after its transform: the input normalisation is undefined")

    def network_features(self, x: torch.Tensor) -> torch.Tensor:
        if not self.has_sqrt:
            return x
        m = self.sqrt_mask
        # the inner `where` keeps the other columns out of the square root so that their gradient stays finite
        return torch.where(m, torch.sqrt(torch.clamp(1.0 - torch.where(m, x, 0.0), min=0.0)), x)

    def normalise(self, x: torch.Tensor) -> torch.Tensor:
        return 2.0 * (self.network_features(x) - self.f_lo) / (self.f_hi - self.f_lo) - 1.0


def save_teacher_model(model: TeacherMLP, directory: Path, metadata: dict) -> tuple[Path, Path]:
    """Weights to model.pt; architecture, normalisation, teacher description and metadata to model.json, enough to rebuild
    the model without importing the teacher. `metadata` must not use the keys of `MODEL_KEYS`.
    """
    clash = sorted(set(metadata) & set(MODEL_KEYS))
    if clash:
        raise ValueError(f"metadata must not redefine the model keys {clash}")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pt, js = directory / "model.pt", directory / "model.json"
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, pt)
    info = {
        "architecture": asdict(model.arch),
        "input_normalisation": {
            "formula": "f = x with each sqrt_one_minus feature replaced by sqrt(max(1 - x, 0)); z = 2 (f - f_lo) / (f_hi - f_lo) - 1",
            "x_lo": model.x_lo.tolist(),
            "x_hi": model.x_hi.tolist(),
            "f_lo": model.f_lo.tolist(),
            "f_hi": model.f_hi.tolist(),
        },
        "output_standardisation": {
            "formula": "[A, K] = net(z) * y_std + y_mean",
            "y_mean": model.y_mean.tolist(),
            "y_std": model.y_std.tolist(),
        },
        "teacher": model.teacher_name,
        "features": list(model.feature_names),
        "transforms": dict(zip(model.feature_names, model.transforms)),
        "domain": model.domain,
        "scheme": model.scheme,
        **metadata,
    }
    js.write_text(json.dumps(info, indent=2, sort_keys=True, default=float) + "\n")
    return pt, js


def load_teacher_model(directory: Path, device: str = "cpu") -> tuple[TeacherMLP, dict]:
    directory = Path(directory)
    info = json.loads((directory / "model.json").read_text())
    spec = {"name": info["teacher"], **{k: info[k] for k in ("features", "transforms", "domain", "scheme")}}
    model = TeacherMLP(
        spec,
        info["output_standardisation"]["y_mean"],
        info["output_standardisation"]["y_std"],
        Architecture(**info["architecture"]),
    )
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval(), info
