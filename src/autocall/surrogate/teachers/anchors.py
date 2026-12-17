"""Scenarios of the comparison across teachers and the rules that map a Black-Scholes point to each teacher.

- A scenario is (sigma_BS, rho_BS, rate, div, barrier, maturity T); the parameters that make a model what it is
  (jumps, variance dynamics, elasticity, regimes) are inputs, `ModelParameters`.
- `match` maps a level s (a volatility) to a teacher's features in closed form; rate, div, barrier and T are copied.
  The maps equalise the expected realised variance per year at s^2 (not for cev) and the realised correlation at rho_BS.
- Rules for the level (`RULES`): "variance" (s = sigma_BS; cev: log-contract variance sigma_BS^2) and "atm" (ATM-forward
  implied vol at T equals sigma_BS). Levels without a closed form are solved on common random numbers.
- A rule that cannot be met takes the nearest valid value and records a sentence in `Anchor.breaches`.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from types import MappingProxyType, ModuleType

import numpy as np
import torch
from scipy.optimize import brentq

from autocall.market.implied import black76_vega, implied_vol
from autocall.surrogate.data import N_ASSETS
from autocall.surrogate.teachers import TEACHER_NAMES, get_teacher
from autocall.surrogate.teachers.base import BS_FEATURES, CORRELATION_LIMITS, MATURITY_NAME, REQUIRED_FEATURES, Teacher
from autocall.surrogate.teachers.bs import SIGMA_FLOOR

# One input moves at a time, away from the edges of the shared ranges and inside the volatility
# range of every teacher.
BASE_POINT = {"sigma": 0.25, "rho": 0.5, "rate": 0.02, "div": 0.025, "barrier": 0.60, "maturity": 5}
BARRIER_LOW, BARRIER_HIGH = 0.50, 0.70
MATURITY_SHORT, MATURITY_LONG = 3, 7
SIGMA_HIGH = 0.30  # the "atm" levels of the tail models sit above sigma_BS and must stay inside every box
SCENARIOS = (
    ("base", dict(BASE_POINT)),
    ("barrier_low", {**BASE_POINT, "barrier": BARRIER_LOW}),
    ("barrier_high", {**BASE_POINT, "barrier": BARRIER_HIGH}),
    ("maturity_short", {**BASE_POINT, "maturity": MATURITY_SHORT}),
    ("maturity_long", {**BASE_POINT, "maturity": MATURITY_LONG}),
    ("vol_high", {**BASE_POINT, "sigma": SIGMA_HIGH}),
)

# A volatility below the floor (a jump variance above s^2) is a breach; the anchor takes the floor.
VOLATILITY_FLOOR = SIGMA_FLOOR
# A correlation this close to a limit of `CORRELATION_LIMITS` is on it.
ROUNDING = 1e-12

ANCHORS_KEY = "anchors"
ANCHORS_HINT = "run scripts/run_teacher_anchors.py to write results/metrics/teacher_anchors.json"

FEATURE_NAMES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "bs": BS_FEATURES,
    "merton": ("sigma", "rho", *REQUIRED_FEATURES, "lam", "mu_j", "sigma_j", MATURITY_NAME),
    "heston": ("vol0", "rho", *REQUIRED_FEATURES, "vol_inf", "kappa", "nu", "rho_sv", MATURITY_NAME),
    "bates": ("vol0", "rho", *REQUIRED_FEATURES, "vol_inf", "kappa", "nu", "rho_sv", "lam", "mu_j", "sigma_j", MATURITY_NAME),
    "cev": ("sigma", "rho", *REQUIRED_FEATURES, "beta", MATURITY_NAME),
    "regime": ("sigma", "rho", *REQUIRED_FEATURES, "vol_ratio", "rho_crisis", "crisis_share", "crisis_months", MATURITY_NAME),
})

# Teachers whose realised correlation has no closed form, with the feature that holds their shock correlation.
_SHOCK_FEATURE: Mapping[str, str] = MappingProxyType({"cev": "rho"})

# All are features of the teacher except rho_sv_index (leverage of the index fit, from which
# rho_sv of a stock is built) and rho_gap (crisis minus calm correlation).
PARAMETER_NAMES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "merton": ("lam", "mu_j", "sigma_j"),
    "heston": ("kappa", "nu", "rho_sv_index"),
    "bates": ("kappa", "nu", "rho_sv_index", "lam", "mu_j", "sigma_j"),
    "cev": ("beta",),
    "regime": ("crisis_share", "crisis_months", "vol_ratio", "rho_gap"),
})

# (lower bound, whether it is excluded, upper bound); the upper bound is always excluded. A value
# outside is an error; a value outside a teacher's domain is reported by `build_anchors`.
# mu_j, beta and rho_gap take any finite value.
PARAMETER_BOUNDS: Mapping[str, tuple[float, bool, float]] = MappingProxyType({
    "lam": (0.0, False, math.inf),
    "sigma_j": (0.0, False, math.inf),
    "kappa": (0.0, True, math.inf),
    "nu": (0.0, False, math.inf),
    "rho_sv_index": (-1.0, True, 1.0),  # the map divides by 1 - c rho_sv_index^2
    "crisis_share": (0.0, False, 1.0),
    "crisis_months": (1.0, False, math.inf),  # a spell lasts one month at least
    "vol_ratio": (0.0, True, math.inf),
})


@dataclass(frozen=True)
class ModelParameters:
    """Inputs of the maps, one group per teacher, {parameter name: value} with exactly the names of `PARAMETER_NAMES`.
    heston: nu = xi / sqrt(theta), rho_sv_index the index-variance correlation; bates takes the heston and merton
    parameters. A regime needs p01 = crisis_share / (crisis_months (1 - crisis_share)) <= 1.
    """

    merton: Mapping[str, float]
    heston: Mapping[str, float]
    bates: Mapping[str, float]
    cev: Mapping[str, float]
    regime: Mapping[str, float]

    def __post_init__(self) -> None:
        for group, names in PARAMETER_NAMES.items():
            values = getattr(self, group)
            if not isinstance(values, Mapping):
                raise TypeError(f"{group}: expected a mapping with the keys {names}, got {type(values).__name__}")
            missing = [n for n in names if n not in values]
            unknown = [n for n in values if n not in names]
            if missing or unknown:
                raise ValueError(f"{group}: the parameters are exactly {names} (missing {missing}, unknown {unknown})")
            clean = {n: _parameter_value(group, n, values[n]) for n in names}
            for name, value in clean.items():
                _check_parameter(group, name, value)
            object.__setattr__(self, group, MappingProxyType(clean))
        share, months = self.regime["crisis_share"], self.regime["crisis_months"]
        p01 = share / (months * (1.0 - share))
        if p01 > 1.0:
            raise ValueError(
                f"regime: crisis_share = {share:g} and crisis_months = {months:g} are no chain: the probability of entering a crisis from the calm state, "
                f"p01 = crisis_share / (crisis_months (1 - crisis_share)) = {p01:.3g}, is above 1 (a crisis share that large cannot be made of spells that short)"
            )

    def to_dict(self) -> dict[str, dict[str, float]]:
        """{group: {parameter: value}}, plain and JSON-ready."""
        return {group: dict(getattr(self, group)) for group in PARAMETER_NAMES}

    @classmethod
    def from_dict(cls, data: Mapping[str, Mapping[str, float]]) -> "ModelParameters":
        """Inverse of `to_dict`; ValueError unless the groups are exactly those of `PARAMETER_NAMES`."""
        if not isinstance(data, Mapping):
            raise TypeError(f"expected a mapping with the groups {tuple(PARAMETER_NAMES)}, got {type(data).__name__}")
        missing = [g for g in PARAMETER_NAMES if g not in data]
        unknown = [g for g in data if g not in PARAMETER_NAMES]
        if missing or unknown:
            raise ValueError(f"the groups are exactly {tuple(PARAMETER_NAMES)} (missing {missing}, unknown {unknown})")
        return cls(**{group: data[group] for group in PARAMETER_NAMES})


def _parameter_value(group: str, name: str, value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except OverflowError:
        raise ValueError(f"{group}.{name} is not a finite number: an integer beyond the range of a float") from None


def _check_parameter(group: str, name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{group}.{name} = {value} is not a finite number")
    if name in PARAMETER_BOUNDS:
        lo, lo_excluded, hi = PARAMETER_BOUNDS[name]
        if value < lo or (lo_excluded and value == lo) or value >= hi:
            raise ValueError(f"{group}.{name} = {value:g} must lie in {'(' if lo_excluded else '['}{lo:g}, {hi:g})")


# Round values for quick runs and tests, fitted to nothing. Each is strictly inside the domain of its teacher.
ILLUSTRATIVE_PARAMETERS = ModelParameters(
    merton={"lam": 0.3, "mu_j": -0.20, "sigma_j": 0.15},
    heston={"kappa": 1.5, "nu": 2.0, "rho_sv_index": -0.7},
    bates={"kappa": 1.5, "nu": 1.5, "rho_sv_index": -0.7, "lam": 0.3, "mu_j": -0.10, "sigma_j": 0.10},
    cev={"beta": -0.5},
    regime={"crisis_share": 0.20, "crisis_months": 6.0, "vol_ratio": 2.0, "rho_gap": 0.20},
)

RULE_NAMES = ("variance", "atm")
SCENARIO_KEYS: Mapping[str, str] = MappingProxyType({"variance": "scenarios", "atm": "scenarios_atm"})

_CORRELATION_RULE = (
    " Under this rule as under the other, the realised correlation of every teacher is rho_BS: in closed form for bs, merton, heston, bates and regime, and "
    "for cev through its shock correlation, solved within the Monte Carlo error each anchor publishes (correlation_solve)."
)
RULES: Mapping[str, str] = MappingProxyType({
    "variance": "Equal average variance (primary rule, key scenarios): s = sigma_BS for bs, merton, heston, bates and regime; for cev, whose average variance has "
    "no closed form, s solves log-contract variance -2 E[ln(S_T / F_T)] / T = sigma_BS^2 at the maturity T of the scenario, which is the exact expected "
    "realised variance of its scheme." + _CORRELATION_RULE,
    "atm": "Equal at-the-money volatility (key scenarios_atm): for every teacher s solves single-asset at-the-money-forward Black implied volatility at the "
    "maturity of the scenario = sigma_BS (bs: s = sigma_BS in closed form)." + _CORRELATION_RULE,
})

MATCHING_RULES = (
    "Each scenario is a Black-Scholes point (sigma_BS, rho_BS, rate, dividend yield, barrier, maturity T). A teacher takes it through a closed-form map g(s) "
    "from a level s, a volatility, to its features, its other parameters as given; rate, dividend yield, barrier and maturity are copied. The map of cev "
    "takes a second input, its shock correlation: the correlation of its Brownian motions.",
    "What the maps equalise: the expected realised variance of the log-price per year, a jump J counted as J^2, is s^2 (not for cev, whose variance has no "
    "closed form), and the realised correlation over the life of the note, expected realised covariance of two assets over the expected realised variance "
    "of one, is rho_BS for every teacher: in closed form for bs, merton, heston, bates and regime, through a solved shock correlation for cev (see its map). "
    "Below, J2 = lam (mu_j^2 + sigma_j^2) is the jump variance and M = lam mu_j^2 the squared mean jump, variance the assets share because the jump dates "
    "are common.",
    "bs: sigma = s; rho = rho_BS.",
    "merton: diffusive variance sigma^2 = s^2 - J2; correlation of the Gaussian shocks rho = (rho_BS s^2 - M) / (s^2 - M).",
    "heston: vol0 = vol_inf = s; with c = rho_BS the correlation of two asset Brownian motions, rho_sv = rho_sv_index sqrt(c) and residual correlation "
    "rho = c (1 - rho_sv_index^2) / (1 - c rho_sv_index^2).",
    "bates: vol0^2 = vol_inf^2 = s^2 - J2; c = (rho_BS s^2 - M) / (s^2 - M); rho_sv and rho as for heston with this c, at which the sampler also correlates "
    "the jump sizes.",
    "cev: sigma = s, the local volatility at the forward; rho = the shock correlation, the correlation of its Brownian motions, which is the instantaneous "
    "correlation of the returns. Unless the elasticity is one, two assets at different levels have different local volatilities, so the realised covariance, "
    "rho times the sum over the steps of sigma_a sigma_b, is closer to zero than rho times the realised variance, the sum of sigma_a^2. The shock "
    "correlation is therefore solved, between rho_BS and 1, so that the realised correlation measured on the paths of the sampler is rho_BS; at rho_BS = 0 "
    "and at rho_BS = 1 it is rho_BS in closed form.",
    "regime: with p the crisis share, g the volatility ratio, d the correlation gap (crisis minus calm) and w = p g^2 / (1 - p + p g^2) the share of the "
    "variance spent in crisis: calm volatility sigma = s / sqrt(1 - p + p g^2), rho = rho_BS - d w and rho_crisis = rho_BS + d (1 - w).",
    "Leverage of heston and bates (assumption): the variance factor is correlated with the stocks only through their common market factor, so the leverage of "
    "a stock is the fitted index leverage rho_sv_index times sqrt(c); the mean reversion and the normalised vol of vol are those of the index fit.",
    "Two rules fix the level s and the comparison is run under both: rules.variance (anchors under the key scenarios) and rules.atm (key scenarios_atm).",
    "A level without a closed form is solved by Monte Carlo on the teacher's own sampler: the same random numbers at every evaluation, a bracketing root "
    "finder, a standard error by the delta method (level_se). Every anchor records its level and the single-asset smile measured at the maturity on the same "
    "kind of sample (smile): at-the-money-forward implied volatility, implied volatility at the strike equal to the barrier times the forward, log-contract "
    "variance, each with its standard error. The log-contract variance is the expected realised variance for a teacher without jumps only.",
    "A shock correlation is solved like a level, by Monte Carlo on the recursion of the teacher's own sampler with a seed of its own "
    "(monte_carlo.correlation_seeds): the same random numbers at every evaluation, a bracketing root finder from rho_BS to 1, a standard error by the delta "
    "method. The statistic is the realised correlation: the mean over the paths of the realised covariance of two assets over the mean of the realised "
    "variance of one, both summed over the steps of the maturity, with the standard error of a ratio of means. For one scenario and one rule the solves "
    "follow one another: the level at the shock correlation rho_BS, the shock correlation at that level, the level again at the solved shock correlation. "
    "The level rule then holds on the sample of the anchor, and the correlation rule within the Monte Carlo error of the realised correlation measured at "
    "the final features. correlation_solve records, for a teacher that solves its correlation, the shock correlation and its standard error "
    "(shock_correlation, shock_correlation_se), the number of evaluations of the root finder (evaluations) and that measure with its standard error "
    "(realised_correlation, realised_correlation_se); it is null for a teacher whose correlation is a closed form. The measure is read on the random "
    "numbers the shock correlation was solved on: when the rule is met it sits on rho_BS up to what the tolerance of the root finder and the move of "
    "the level between its two solves are worth, so its distance to rho_BS is no check of the rule. Its standard error is the error of the rule: on "
    "paths no solve has seen, the realised correlation of the anchor is rho_BS within that error and the error of those paths.",
    "derived recomputes from the features the closed forms of what the maps equalise: average_variance (jumps counted as J^2; none for cev), correlation "
    "(of the Gaussian shocks; for cev the shock correlation) and return_correlation (realised: rho_BS at an anchor without breach; none for cev, whose "
    "realised correlation has no closed form and is measured under correlation_solve).",
    "A rule that cannot be met (jump variance above s^2, correlation outside its valid range, c below zero, no level or no shock correlation in the bracket "
    "of the root finder) is not clipped silently: the nearest valid value is used and the breach is written with the anchor. inside_domain compares the "
    "anchor with the domain of its teacher.",
)

@dataclass(frozen=True)
class Anchor:
    """A teacher's point for one scenario, and one sentence per rule that could not be met."""

    features: dict[str, float]
    breaches: tuple[str, ...] = ()


def _scenario_point(bs_point: object) -> dict[str, float]:
    if not isinstance(bs_point, Mapping):
        raise ValueError(f"a scenario is a mapping with the keys {BS_FEATURES}, got {type(bs_point).__name__}")
    missing = [n for n in BS_FEATURES if n not in bs_point]
    unknown = [n for n in bs_point if n not in BS_FEATURES]
    if missing or unknown:
        raise ValueError(f"a scenario has exactly the keys {BS_FEATURES} (missing {missing}, unknown {unknown})")
    point: dict[str, float] = {}
    for n in BS_FEATURES:
        try:
            point[n] = float(bs_point[n])
        except (TypeError, ValueError):
            raise ValueError(f"a scenario holds numbers, got {dict(bs_point)}") from None
        except OverflowError:
            raise ValueError(f"a scenario holds finite numbers, got an integer beyond the range of a float for {n!r}") from None
    if not all(math.isfinite(v) for v in point.values()):
        raise ValueError(f"a scenario holds finite numbers, got {dict(bs_point)}")
    if point["sigma"] < VOLATILITY_FLOOR:
        raise ValueError(f"the volatility of a scenario is at least {VOLATILITY_FLOOR:g}, got {point['sigma']:g}")
    lo, hi = CORRELATION_LIMITS
    if not lo <= point["rho"] <= hi:
        raise ValueError(f"the correlation of a scenario lies in [{lo:g}, {hi:g}] (equal pairwise correlation of {N_ASSETS} assets), got {point['rho']:g}")
    maturity = point[MATURITY_NAME]
    if maturity != round(maturity) or maturity < 1:
        raise ValueError(f"the maturity of a scenario is a whole number of years, at least one, got {maturity:g}")
    return {**point, MATURITY_NAME: int(maturity)}


def _check_level(level: object) -> float:
    try:
        value = float(level)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"a level is a volatility, got {level!r}") from None
    except OverflowError:
        raise ValueError("a level is a finite volatility, got an integer beyond the range of a float") from None
    if not math.isfinite(value) or value < VOLATILITY_FLOOR:
        raise ValueError(f"a level is a finite volatility of at least {VOLATILITY_FLOOR:g}, got {value:g}")
    return value


def _jump_variance(p: Mapping[str, float]) -> float:
    """J2 = lam E[J^2]: expected realised variance per year of the jumps."""
    return p["lam"] * (p["mu_j"] ** 2 + p["sigma_j"] ** 2)


def _shared_variance(p: Mapping[str, float]) -> float:
    """M = lam mu_j^2: variance per year the assets share because the jump dates are common."""
    return p["lam"] * p["mu_j"] ** 2


def _check_shock_correlation(teacher_name: str, shock_correlation: object) -> float:
    if teacher_name not in _SHOCK_FEATURE:
        raise ValueError(f"{teacher_name}: the correlation of this teacher is a closed form of the scenario, its map takes no shock correlation (only {tuple(_SHOCK_FEATURE)} do), got {shock_correlation!r}")
    try:
        value = float(shock_correlation)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"a shock correlation is a correlation, got {shock_correlation!r}") from None
    except OverflowError:
        raise ValueError("a shock correlation is a finite correlation, got an integer beyond the range of a float") from None
    lo, hi = CORRELATION_LIMITS
    if not (math.isfinite(value) and lo <= value <= hi):
        raise ValueError(f"a shock correlation is a finite correlation in [{lo:g}, {hi:g}] (equal pairwise correlation of {N_ASSETS} assets), got {value:g}")
    return value


def match(teacher_name: str, bs_point: Mapping[str, float], params: ModelParameters, level: float | None = None, shock_correlation: float | None = None) -> Anchor:
    """g(s): the features of `teacher_name` at level s (None: sigma_BS) for the scenario `bs_point`, by closed forms.
    shock_correlation is the cev feature rho (None: rho_BS), None for the other teachers. A volatility below
    `VOLATILITY_FLOOR`, a correlation outside `CORRELATION_LIMITS` or c < 0 takes the nearest valid value and adds a breach.
    """
    if teacher_name not in TEACHER_NAMES:
        raise ValueError(f"unknown teacher {teacher_name!r}: expected one of {TEACHER_NAMES}")
    if not isinstance(params, ModelParameters):
        raise TypeError(f"params must be a ModelParameters, got {type(params).__name__}")
    point = _scenario_point(bs_point)
    rho_bs = point["rho"]
    s = point["sigma"] if level is None else _check_level(level)
    shock = None if shock_correlation is None else _check_shock_correlation(teacher_name, shock_correlation)
    breaches: list[str] = []

    def floored(name: str, volatility: float, why: str) -> float:
        if volatility >= VOLATILITY_FLOOR:
            return volatility
        breaches.append(f"{teacher_name}: {why}; {name} is set to {VOLATILITY_FLOOR:g} and the average variance is above s^2")
        return VOLATILITY_FLOOR

    def diffusive(name: str, p: Mapping[str, float]) -> tuple[float, float]:
        """(volatility whose variance is s^2 less the jump variance, expected realised variance of the anchor)."""
        jump = _jump_variance(p)
        variance = s * s - jump
        why = (
            f"s^2 = {s * s:.3g} less the jump variance lam (mu_j^2 + sigma_j^2) = {jump:.3g} leaves a diffusive variance "
            f"of {variance:.3g}, which no volatility of at least {VOLATILITY_FLOOR:g} has"
        )
        volatility = floored(name, math.sqrt(variance) if variance > 0.0 else 0.0, why)
        return volatility, s * s if volatility > VOLATILITY_FLOOR else volatility * volatility + jump

    def gaussian_correlation(p: Mapping[str, float], total: float) -> float:
        """Correlation of the Gaussian shocks giving realised correlation rho_BS: (rho_BS V - M) / (V - M), V the realised variance."""
        shared = _shared_variance(p)
        return rho_bs - (1.0 - rho_bs) * shared / (total - shared)

    def correlation(name: str, value: float) -> float:
        lo, hi = CORRELATION_LIMITS
        used = min(max(value, lo), hi)
        if abs(used - value) > ROUNDING:
            breaches.append(
                f"{teacher_name}: the rule gives {name} = {value:.3g}, outside the valid range [{lo:.3g}, {hi:.3g}] of an equal pairwise "
                f"correlation of {N_ASSETS} assets; {name} is set to {used:.3g} and the realised correlation is no longer rho_BS"
            )
        return used

    def leverage(p: Mapping[str, float], c: float) -> dict[str, float]:
        """rho_sv and the residual correlation rho when the asset Brownian motions have pairwise correlation c."""
        if c < -ROUNDING:
            breaches.append(
                f"{teacher_name}: the rule gives the correlation of the asset Brownian motions c = {c:.3g}, below zero, where the leverage "
                f"rho_sv_index sqrt(c) is not defined; c = 0 is used (rho_sv = 0 and rho = 0) and the realised correlation is no longer rho_BS"
            )
        c = min(max(c, 0.0), CORRELATION_LIMITS[1])
        index = p["rho_sv_index"]
        return {"rho_sv": index * math.sqrt(c), "rho": c * (1.0 - index * index) / (1.0 - c * index * index)}

    values: dict[str, float] = {**point, "sigma": s}
    if teacher_name == "merton":
        p = params.merton
        sigma, total = diffusive("sigma", p)
        values.update(p, sigma=sigma, rho=correlation("rho", gaussian_correlation(p, total)))
    elif teacher_name == "heston":
        p = params.heston
        values.update(p, vol0=s, vol_inf=s, **leverage(p, rho_bs))
    elif teacher_name == "bates":
        p = params.bates
        vol, total = diffusive("vol0 = vol_inf", p)
        values.update(p, vol0=vol, vol_inf=vol, **leverage(p, gaussian_correlation(p, total)))
    elif teacher_name == "cev":
        values.update(params.cev)
        if shock is not None:
            values[_SHOCK_FEATURE[teacher_name]] = shock
    elif teacher_name == "regime":
        p = params.regime
        share, ratio, gap = p["crisis_share"], p["vol_ratio"], p["rho_gap"]
        scale = 1.0 - share + share * ratio**2
        weight = share * ratio**2 / scale
        calm = s / math.sqrt(scale)
        values.update(
            p,
            sigma=floored("sigma", calm, f"the calm volatility s / sqrt(1 - p + p g^2) = {calm:.3g} is below {VOLATILITY_FLOOR:g}"),
            rho=correlation("rho", rho_bs - gap * weight),
            rho_crisis=correlation("rho_crisis", rho_bs + gap * (1.0 - weight)),
        )
    return Anchor({name: values[name] for name in FEATURE_NAMES[teacher_name]}, tuple(breaches))


_DERIVED_KEYS = ("average_variance", "correlation", "return_correlation")
_NO_CLOSED_FORM: Mapping[str, tuple[str, ...]] = MappingProxyType({"cev": ("average_variance", "return_correlation")})


def derived(teacher_name: str, features: Mapping[str, float]) -> dict[str, float | None]:
    """Closed forms of what the maps equalise, from a feature row of `teacher_name` (None where cev has none).
    average_variance: realised variance of the log-price per year, a jump J counted as J^2. return_correlation: realised
    covariance of two assets over the variance of one, above the shock correlation where jump dates are common.
    """
    if teacher_name not in TEACHER_NAMES:
        raise ValueError(f"unknown teacher {teacher_name!r}: expected one of {TEACHER_NAMES}")
    missing = [n for n in FEATURE_NAMES[teacher_name] if n not in features]
    if missing:
        raise ValueError(f"{teacher_name}: the features lack {missing} (expected {FEATURE_NAMES[teacher_name]})")
    f = {n: float(features[n]) for n in FEATURE_NAMES[teacher_name]}

    if teacher_name == "cev":
        return {"average_variance": None, "correlation": f["rho"], "return_correlation": None}
    shared = 0.0
    if teacher_name in ("heston", "bates"):
        horizon = f["kappa"] * f[MATURITY_NAME]
        memory = -math.expm1(-horizon) / horizon if horizon > 0.0 else 1.0  # mean weight of v0 in E[v_t] over the maturity
        theta = f["vol_inf"] ** 2
        variance = theta + (f["vol0"] ** 2 - theta) * memory
        rho = f["rho_sv"] ** 2 + (1.0 - f["rho_sv"] ** 2) * f["rho"]
    elif teacher_name == "regime":
        share, ratio = f["crisis_share"], f["vol_ratio"]
        scale = 1.0 - share + share * ratio**2
        weight = share * ratio**2 / scale
        variance = f["sigma"] ** 2 * scale
        rho = (1.0 - weight) * f["rho"] + weight * f["rho_crisis"]
    else:
        variance = f["sigma"] ** 2
        rho = f["rho"]
    if teacher_name in ("merton", "bates"):
        variance += _jump_variance(f)
        shared = _shared_variance(f)
    return {
        "average_variance": variance,
        "correlation": rho,
        "return_correlation": rho + (1.0 - rho) * shared / variance if shared else rho,
    }


def feature_row(teacher: Teacher | str, features: Mapping[str, float]) -> np.ndarray:
    """One anchor as a float row (d,) in the column order of `teacher` (a `Teacher` or its name); features in any order."""
    if isinstance(teacher, str):
        teacher = get_teacher(teacher)
    rows = teacher.rows(**features)
    if rows.shape[0] != 1:
        raise ValueError(f"teacher {teacher.name!r}: an anchor has one value per feature, got {rows.shape[0]} rows")
    return rows[0]


# Antithetic paths per evaluation. ANCHOR_PATHS keeps the standard error of a solved level well
# below 0.05 volatility points; QUICK_ANCHOR_PATHS is too rough to quote.
ANCHOR_PATHS = 2_000_000
QUICK_ANCHOR_PATHS = 20_000
# With two pairs the regression on the control variate leaves no residual, so a solved level
# would report a zero error.
MIN_PATHS = 64
ANCHOR_SEED = 20261118  # in a block, teacher number i of `TEACHER_NAMES` draws from seed + i
PATHS_PER_CHUNK = 50_000  # part of the layout of the random numbers
SMILE_KEYS = ("atm_vol", "atm_vol_se", "barrier_vol", "barrier_vol_se", "log_contract_variance", "log_contract_variance_se")
ATM_STRIKE = 1.0

_PACKAGE = __name__.rpartition(".")[0]


def _check_sizes(n_paths: object, seed: object) -> tuple[int, int]:
    paths, seed_ = operator.index(n_paths), operator.index(seed)  # type: ignore[arg-type]
    if paths % 2 or paths < MIN_PATHS:
        raise ValueError(f"n_paths must be even (antithetic) and at least {MIN_PATHS} (the standard errors are asymptotic: they need that many paths to mean anything), got {paths}")
    return paths, seed_


def _check_sample(teacher_name: str, n_paths: object, seed: object, paths_per_chunk: object) -> tuple[int, int, int]:
    if teacher_name not in TEACHER_NAMES:
        raise ValueError(f"unknown teacher {teacher_name!r}: expected one of {TEACHER_NAMES}")
    paths, seed_ = _check_sizes(n_paths, seed)
    chunk = operator.index(paths_per_chunk)  # type: ignore[arg-type]
    if chunk < 2:
        raise ValueError(f"paths_per_chunk must be at least 2 (one antithetic pair), got {chunk}")
    return paths, seed_, chunk


def _sampled_row(teacher_name: str, features: Mapping[str, float]) -> tuple[ModuleType, torch.Tensor, float]:
    """(module of the teacher, its feature row as a float64 (1, d) tensor, maturity in years).

    The row is taken with rate = div = 0: no carry, the performance is S_T / F_T.
    """
    module = import_module(f"{_PACKAGE}.{teacher_name}")
    row = module.TEACHER.rows(**{**features, "rate": 0.0, "div": 0.0})
    if row.shape[0] != 1 or not np.isfinite(row).all():
        raise ValueError(f"teacher {teacher_name!r}: a feature row has one finite value per feature, got {dict(features)}")
    years = float(features[MATURITY_NAME])
    if years != round(years) or years < 1:
        raise ValueError(f"the maturity is a whole number of years, at least one, got {years:g}")
    return module, torch.as_tensor(row, dtype=torch.float64), years


@dataclass(frozen=True)
class _Measure:
    """Statistics of one sample at one feature row: each a (value, standard error), None where undefined."""

    atm: tuple[float | None, float | None]
    barriers: Mapping[float, tuple[float | None, float | None]]
    log_contract: tuple[float, float]

    def smile(self, barrier: float) -> dict[str, float | None]:
        return dict(zip(SMILE_KEYS, (*self.atm, *self.barriers[float(barrier)], *self.log_contract)))


def _measure(teacher_name: str, features: Mapping[str, float], barriers: Sequence[float], n_paths: int, seed: int, paths_per_chunk: int) -> _Measure:
    n_paths, seed, chunk = _check_sample(teacher_name, n_paths, seed, paths_per_chunk)
    module, x, years = _sampled_row(teacher_name, features)
    n_obs = int(years)
    strikes = (ATM_STRIKE, *(float(b) for b in barriers))
    if not all(math.isfinite(k) and k > 0.0 for k in strikes):
        raise ValueError(f"a barrier is a positive fraction of the forward, got {list(barriers)}")

    generator = torch.Generator().manual_seed(seed)
    half = n_paths // 2
    # sums over the antithetic pairs of each quantity, its square and its product with the first one;
    # quantities: forward - 1, ln(S_T / F_T), then one put per strike, each averaged over the assets
    sums = np.zeros((3, 2 + len(strikes)))
    done = 0
    while done < half:
        m = min(max(chunk // 2, 1), half - done)
        perf = module.sample_assets(x, n_obs, 2 * m, generator)
        if tuple(perf.shape) != (N_ASSETS, 1, 2 * m, n_obs):
            raise ValueError(f"teacher {teacher_name!r}: sample_assets returned shape {tuple(perf.shape)}, expected {(N_ASSETS, 1, 2 * m, n_obs)}")
        final = perf[:, 0, :, -1]  # the three assets are identically distributed, not independent
        columns = [final.mean(dim=0) - 1.0, torch.log(final).mean(dim=0), *(torch.clamp(k - final, min=0.0).mean(dim=0) for k in strikes)]
        pairs = [0.5 * (column[:m] + column[m:]) for column in columns]
        for i, pair in enumerate(pairs):
            sums[0, i] += float(pair.sum())
            sums[1, i] += float((pair * pair).sum())
            sums[2, i] += float((pair * pairs[0]).sum())
        done += m
    if not np.isfinite(sums).all():
        raise FloatingPointError(f"teacher {teacher_name!r}: non-finite performance at the feature row {dict(features)}")

    mean = sums[0] / half
    variance = np.maximum(sums[1] - half * mean * mean, 0.0) / (half - 1)
    covariance = (sums[2] - half * mean * mean[0]) / (half - 1)
    # control variate: E[S_T / F_T] = 1 in every sampler; the standard error is that of the regression residual
    if variance[0] > 0.0:
        value = mean - covariance / variance[0] * mean[0]
        residual = np.maximum(variance - covariance * covariance / variance[0], 0.0)
    else:
        value, residual = mean, variance
    se = np.sqrt(residual / half)

    def implied(i: int, strike: float) -> tuple[float | None, float | None]:
        """Black implied volatility of the put of column i and its standard error (price error over vega), None if undefined."""
        vol = float(implied_vol(value[i], 1.0, strike, years, 1.0, False))
        if not math.isfinite(vol):
            return None, None
        vega = float(black76_vega(1.0, strike, years, vol))
        return vol, float(se[i]) / vega if vega > 0.0 else None

    vols = [implied(2 + j, strike) for j, strike in enumerate(strikes)]
    return _Measure(
        atm=vols[0],
        barriers=MappingProxyType(dict(zip(strikes[1:], vols[1:]))),
        log_contract=(-2.0 * float(value[1]) / years, 2.0 * float(se[1]) / years),
    )


def smile_statistics(teacher_name: str, features: Mapping[str, float], n_paths: int, seed: int, *, paths_per_chunk: int = PATHS_PER_CHUNK) -> dict[str, float | None]:
    """Single-asset smile of `teacher_name` at the maturity T of `features`, on `n_paths` antithetic paths seeded with `seed`.
    rate = div = 0, so X = S_T / F_T: atm_vol and barrier_vol are the Black vols of puts struck at 1 and `barrier`;
    log_contract_variance = -2 E[ln X] / T, the realised variance per year with each jump J counted as 2 (exp(J) - 1 - J)
    instead of J^2. X - 1 is a control variate; the `_se` keys are delta-method errors, too small on a small sample. A vol is
    None without a Black vol.
    """
    if "barrier" not in features:
        raise ValueError(f"teacher {teacher_name!r}: the features lack 'barrier'")
    barrier = float(features["barrier"])
    return _measure(teacher_name, features, (barrier,), n_paths, seed, paths_per_chunk).smile(barrier)


def has_closed_form_correlation(teacher_name: str) -> bool:
    """True when the realised correlation is a closed form of the features (`derived`): every teacher but cev."""
    if teacher_name not in TEACHER_NAMES:
        raise ValueError(f"unknown teacher {teacher_name!r}: expected one of {TEACHER_NAMES}")
    return teacher_name not in _SHOCK_FEATURE


def realised_correlation(teacher_name: str, features: Mapping[str, float], n_paths: int, seed: int, *, paths_per_chunk: int = PATHS_PER_CHUNK) -> tuple[float, float]:
    """(realised correlation of `teacher_name` over [0, T], standard error): realised covariance of two assets over the
    realised variance of one. Closed form with error 0.0 except for cev, measured by `realised_moments` on `n_paths`
    antithetic paths seeded with `seed`; the sums are taken on covariance - rho x variance to avoid cancellation.
    """
    closed = has_closed_form_correlation(teacher_name)
    n_paths, seed, chunk = _check_sample(teacher_name, n_paths, seed, paths_per_chunk)
    if closed:
        return float(derived(teacher_name, features)["return_correlation"]), 0.0  # type: ignore[arg-type]
    module, x, years = _sampled_row(teacher_name, features)
    n_obs = int(years)
    rho = float(features[_SHOCK_FEATURE[teacher_name]])
    generator = torch.Generator().manual_seed(seed)
    half = n_paths // 2
    sums = np.zeros(5)
    done = 0
    while done < half:
        m = min(max(chunk // 2, 1), half - done)
        moments = module.realised_moments(x, n_obs, 2 * m, generator)
        if len(moments) != 2 or any(tuple(part.shape) != (1, 2 * m) for part in moments):
            raise ValueError(f"teacher {teacher_name!r}: realised_moments must return the variance and the covariance, each of shape {(1, 2 * m)}")
        variance, covariance = (0.5 * (part[0, :m] + part[0, m:]) for part in moments)
        shortfall = covariance - rho * variance
        sums += [float(variance.sum()), float(shortfall.sum()), float((variance * variance).sum()), float((shortfall * shortfall).sum()), float((variance * shortfall).sum())]
        done += m
    if not np.isfinite(sums).all() or sums[0] <= 0.0:
        raise FloatingPointError(f"teacher {teacher_name!r}: non-finite realised moments, or a realised variance that is not positive, at the feature row {dict(features)}")
    shift = float(sums[1] / sums[0])
    # delta method for a ratio of means: pair values of covariance - ratio x variance = shortfall - shift x variance
    residual = max(float(sums[3] - 2.0 * shift * sums[4] + shift * shift * sums[2]), 0.0) / (half - 1)
    return rho + shift, math.sqrt(residual / half) / float(sums[0] / half)


LEVEL_BRACKET = (0.5, 2.0)  # in units of sigma_BS
LEVEL_XTOL = 1e-7  # absolute, volatility as a fraction
LEVEL_RTOL = 4.0 * float(np.finfo(float).eps)  # the smallest brentq takes
BRACKET_POWER = 1.5  # first step is level x (target / statistic)^BRACKET_POWER: overshoots when the statistic is about proportional to the level
SLOPE_MIN_STEP = 0.25 * LEVEL_XTOL  # minimum level distance for the finite-difference slope
SLOPE_STEP = 1e-4  # relative step of the extra evaluation when no other level was evaluated
MAX_SOLVER_ITERATIONS = 100


@dataclass(frozen=True)
class LevelSearch:
    """Outcome of `find_level` and `find_shock_correlation` (where the level is a shock correlation).
    level: the solution, or the bracket end nearest to the target when `met` is False; gap: statistic minus target there;
    slope: finite difference of the statistic at the solution (None when not met).
    """

    level: float
    slope: float | None
    evaluations: int
    met: bool
    gap: float


def find_level(statistic: Callable[[float], float], target: float, start: float, lo: float, hi: float) -> LevelSearch:
    """The level s of [lo, hi] with statistic(s) = target by Brent's method; statistic deterministic (common random numbers).
    Tries `start`, then start x (target / statistic(start))^`BRACKET_POWER`, then lo and hi, and runs Brent on the first
    pair that brackets the target; without one `met` is False and the end with the smaller gap is returned.
    """
    target, start, lo, hi = float(target), float(start), float(lo), float(hi)
    if not (0.0 < lo <= start <= hi and math.isfinite(hi) and target > 0.0 and math.isfinite(target)):
        raise ValueError(f"find_level needs 0 < lo <= start <= hi and a positive target, got lo = {lo:g}, start = {start:g}, hi = {hi:g}, target = {target:g}")
    gaps: dict[float, float] = {}

    def gap(level: float) -> float:
        level = float(level)
        if level not in gaps:
            value = float(statistic(level))
            if not math.isfinite(value):
                raise ValueError(f"the statistic is not a finite number at the level {level:g}")
            gaps[level] = value - target
        return gaps[level]

    first = gap(start) + target
    far, other = (hi, lo) if first < target else (lo, hi)
    step = min(max(start * (target / first) ** BRACKET_POWER, lo), hi) if first > 0.0 else far
    level = None
    for a, b in ((start, step), (step, far), (other, start)):
        gap_a, gap_b = gap(a), gap(b)
        if gap_a == 0.0 or gap_b == 0.0:
            level = a if gap_a == 0.0 else b
        elif (gap_a < 0.0) != (gap_b < 0.0):
            level = float(brentq(gap, min(a, b), max(a, b), xtol=LEVEL_XTOL, rtol=LEVEL_RTOL, maxiter=MAX_SOLVER_ITERATIONS))
        if level is not None:
            break
    if level is None:
        level = far if abs(gap(far)) <= abs(gap(other)) else other
        return LevelSearch(level, None, len(gaps), False, gaps[level])

    distance, near = min(((abs(x - level), x) for x in gaps if abs(x - level) >= SLOPE_MIN_STEP), default=(0.0, level))
    if distance == 0.0:
        near = level * (1.0 + SLOPE_STEP) if level * (1.0 + SLOPE_STEP) <= hi else level * (1.0 - SLOPE_STEP)
        gap(near)
    return LevelSearch(level, (gaps[near] - gaps[level]) / (near - level), len(gaps), True, gaps[level])


@dataclass(frozen=True)
class LevelSolve:
    """The level of a teacher under a rule, for one scenario.
    level_se: standard error of the statistic over the absolute slope; 0.0 for a closed form, None when the rule could
    not be met or the statistic is flat. evaluations: 0 for a closed form.
    """

    level: float
    level_se: float | None
    evaluations: int
    breaches: tuple[str, ...] = ()


# (key of the statistic, its name in a sentence), in volatility units.
_RULE_STATISTICS = {"variance": ("log_contract", "square root of the log-contract variance"), "atm": ("atm", "at-the-money implied volatility")}


def has_closed_form_level(teacher_name: str, rule: str) -> bool:
    """True when the level is sigma_BS in closed form: bs under both rules, every teacher but cev under "variance"."""
    if teacher_name not in TEACHER_NAMES:
        raise ValueError(f"unknown teacher {teacher_name!r}: expected one of {TEACHER_NAMES}")
    if rule not in RULE_NAMES:
        raise ValueError(f"unknown rule {rule!r}: expected one of {RULE_NAMES}")
    return teacher_name == "bs" or (rule == "variance" and teacher_name != "cev")


class _Sample:
    """One teacher on one sample for one (sigma_BS, rho_BS, maturity): statistics at any level and shock correlation, cached."""

    def __init__(self, teacher_name: str, point: Mapping[str, float], params: ModelParameters, barriers: Sequence[float], n_paths: int, seed: int):
        self.teacher_name = teacher_name
        self.point = dict(point)
        self.params = params
        self.barriers = tuple(float(b) for b in barriers)
        self.n_paths, self.seed = n_paths, seed
        self._measures: dict[tuple[float, float | None], _Measure] = {}

    def at(self, level: float, shock_correlation: float | None = None) -> _Measure:
        if shock_correlation is None and self.teacher_name in _SHOCK_FEATURE:
            shock_correlation = self.point["rho"]
        key = (float(level), None if shock_correlation is None else float(shock_correlation))
        if key not in self._measures:
            features = match(self.teacher_name, self.point, self.params, *key).features
            self._measures[key] = _measure(self.teacher_name, features, self.barriers, self.n_paths, self.seed, PATHS_PER_CHUNK)
        return self._measures[key]

    def statistic(self, level: float, rule: str, shock_correlation: float | None = None) -> tuple[float, float]:
        key, name = _RULE_STATISTICS[rule]
        value, se = getattr(self.at(level, shock_correlation), key)
        if key == "log_contract":  # solved as a volatility: square root, delta-method standard error
            value, se = (math.sqrt(value), se / (2.0 * math.sqrt(value))) if value > 0.0 else (None, None)
        if value is None or se is None:
            raise ValueError(f"{self.teacher_name}: the {name} cannot be measured at the level {level:g} with {self.n_paths} paths")
        return value, se

    def solve(self, rule: str, shock_correlation: float | None = None) -> LevelSolve:
        sigma_bs = self.point["sigma"]
        if has_closed_form_level(self.teacher_name, rule):
            return LevelSolve(sigma_bs, 0.0, 0)
        lo, hi = (edge * sigma_bs for edge in LEVEL_BRACKET)
        search = find_level(lambda level: self.statistic(level, rule, shock_correlation)[0], sigma_bs, sigma_bs, lo, hi)
        if not search.met:
            side = "below" if search.gap < 0.0 else "above"
            sentence = (
                f"{self.teacher_name}: rule {rule!r}: the {_RULE_STATISTICS[rule][1]} stays {side} sigma_BS = {sigma_bs:.3g} at every level tried between "
                f"{lo:.3g} and {hi:.3g} ({LEVEL_BRACKET[0]:g} to {LEVEL_BRACKET[1]:g} times sigma_BS); the level is set to {search.level:.3g}, the end of "
                f"that bracket where it is nearest, and the rule is not met"
            )
            return LevelSolve(search.level, None, search.evaluations, (sentence,))
        se = self.statistic(search.level, rule, shock_correlation)[1]
        slope = search.slope
        return LevelSolve(search.level, se / abs(slope) if slope else None, search.evaluations)


def solve_level(
    teacher_name: str,
    bs_point: Mapping[str, float],
    params: ModelParameters,
    rule: str,
    *,
    n_paths: int,
    seed: int = ANCHOR_SEED,
    shock_correlation: float | None = None,
) -> LevelSolve:
    """The level s of `teacher_name` under `rule` for `bs_point`: closed form where there is one, else the root of
    statistic(g(s)) = sigma_BS over `LEVEL_BRACKET` x sigma_BS (ATM vol for "atm", square root of the log-contract variance
    for "variance") on `n_paths` paths and the same `seed` throughout. No root in the bracket is a breach. `shock_correlation`
    is the cev input of `match`.
    """
    if not isinstance(params, ModelParameters):
        raise TypeError(f"params must be a ModelParameters, got {type(params).__name__}")
    has_closed_form_level(teacher_name, rule)
    point = _scenario_point(bs_point)
    n_paths, seed = _check_sizes(n_paths, seed)
    if shock_correlation is not None:
        shock_correlation = _check_shock_correlation(teacher_name, shock_correlation)
    return _Sample(teacher_name, point, params, (point["barrier"],), n_paths, seed).solve(rule, shock_correlation)


CORRELATION_BRACKET = ("rho_bs", CORRELATION_LIMITS[1])  # from the scenario correlation to one underlying
# The search stops on a value whose realised correlation is within this of rho_BS, or on a bracket
# that narrow; the two agree where the slope is about one. Near rho_BS = 1 the slope is steeper.
CORRELATION_XTOL = 1e-7
CORRELATION_SLOPE_MIN_STEP = 0.25 * CORRELATION_XTOL
CORRELATION_SLOPE_STEP = 1e-4
CORRELATION_SEED_OFFSET = 100  # block seed of teacher i is seed + CORRELATION_SEED_OFFSET + i, a seed no level solve uses
CORRELATION_SEED = ANCHOR_SEED + CORRELATION_SEED_OFFSET
CORRELATION_SOLVE_KEYS = ("shock_correlation", "shock_correlation_se", "evaluations", "realised_correlation", "realised_correlation_se")


def find_shock_correlation(statistic: Callable[[float], float], target: float, hi: float = CORRELATION_LIMITS[1]) -> LevelSearch:
    """The shock correlation rho of [target, hi] with statistic(rho) = target (rho_BS), by Brent's method as `find_level`.
    Stops on a value within `CORRELATION_XTOL` of the target. Without a change of sign `met` is False and the nearer end
    is returned, which happens for a negative target when the local volatilities differ.
    """
    target, hi = float(target), float(hi)
    lo = target
    if not (CORRELATION_LIMITS[0] <= lo < hi <= CORRELATION_LIMITS[1]):
        raise ValueError(f"find_shock_correlation needs {CORRELATION_LIMITS[0]:g} <= target < hi <= {CORRELATION_LIMITS[1]:g}, got target = {target:g}, hi = {hi:g}")
    gaps: dict[float, float] = {}

    def gap(rho: float) -> float:
        rho = float(rho)
        if rho not in gaps:
            value = float(statistic(rho))
            if not math.isfinite(value):
                raise ValueError(f"the statistic is not a finite number at the shock correlation {rho:g}")
            gaps[rho] = value - target
        return gaps[rho]

    def crossing(rho: float) -> float:
        return 0.0 if abs(gap(rho)) <= CORRELATION_XTOL else gaps[float(rho)]

    first = gap(lo) + target
    step = min(lo * (target / first) ** BRACKET_POWER, hi) if 0.0 < first < target else hi
    rho = lo if crossing(lo) == 0.0 else None
    for a, b in ((lo, step), (step, hi)):
        if rho is not None or a == b:
            continue
        if crossing(b) == 0.0:
            rho = b
        elif (crossing(a) < 0.0) != (crossing(b) < 0.0):
            rho = float(brentq(crossing, a, b, xtol=CORRELATION_XTOL, rtol=LEVEL_RTOL, maxiter=MAX_SOLVER_ITERATIONS))
    if rho is None:
        rho = lo if abs(gap(lo)) <= abs(gap(hi)) else hi
        return LevelSearch(rho, None, len(gaps), False, gaps[rho])

    distance, near = min(((abs(x - rho), x) for x in gaps if abs(x - rho) >= CORRELATION_SLOPE_MIN_STEP), default=(0.0, rho))
    if distance == 0.0:
        delta = min(CORRELATION_SLOPE_STEP, hi - lo)
        near = rho + delta if rho + delta <= hi else max(rho - delta, lo)
        gap(near)
    return LevelSearch(rho, (gaps[near] - gap(rho)) / (near - rho), len(gaps), True, gaps[rho])


@dataclass(frozen=True)
class CorrelationSolve:
    """The shock correlation of a teacher at one level, for one scenario: the correlation of the Gaussian shocks (cev: of
    its Brownian motions). Standard errors as in `LevelSolve`; realised_correlation is measured at the solution on the
    sample of the solve (0.0 error for a closed form).
    """

    shock_correlation: float
    shock_correlation_se: float | None
    evaluations: int
    realised_correlation: float
    realised_correlation_se: float
    breaches: tuple[str, ...] = ()


def _solve_shock_correlation(teacher_name: str, point: Mapping[str, float], params: ModelParameters, level: float, n_paths: int, seed: int) -> CorrelationSolve:
    rho_bs = point["rho"]
    if has_closed_form_correlation(teacher_name):
        values = derived(teacher_name, match(teacher_name, point, params, level).features)
        return CorrelationSolve(float(values["correlation"]), 0.0, 0, float(values["return_correlation"]), 0.0)  # type: ignore[arg-type]
    hi = CORRELATION_BRACKET[1]
    if rho_bs in (0.0, hi):  # independent Brownian motions or one underlying: realised correlation = shock correlation
        return CorrelationSolve(rho_bs, 0.0, 0, rho_bs, 0.0)
    measures: dict[float, tuple[float, float]] = {}

    def measure(rho: float) -> tuple[float, float]:
        if rho not in measures:
            measures[rho] = realised_correlation(teacher_name, match(teacher_name, point, params, level, rho).features, n_paths, seed)
        return measures[rho]

    search = find_shock_correlation(lambda rho: measure(rho)[0], rho_bs, hi)
    value, se = measure(search.level)
    if not search.met:
        side = "below" if search.gap < 0.0 else "above"
        sentence = (
            f"{teacher_name}: the realised correlation stays {side} rho_BS = {rho_bs:.3g} at every shock correlation tried between {rho_bs:.3g} and "
            f"{hi:.3g}; the shock correlation is set to {search.level:.3g}, the end of that bracket where it is nearest, and the realised correlation "
            f"is not rho_BS"
        )
        return CorrelationSolve(search.level, None, search.evaluations, value, se, (sentence,))
    slope = search.slope
    return CorrelationSolve(search.level, se / abs(slope) if slope else None, search.evaluations, value, se)


def solve_shock_correlation(
    teacher_name: str,
    bs_point: Mapping[str, float],
    params: ModelParameters,
    level: float | None,
    *,
    n_paths: int,
    seed: int = CORRELATION_SEED,
) -> CorrelationSolve:
    """The shock correlation of `teacher_name` at level s (None: sigma_BS) giving realised correlation rho_BS.
    Closed form for every teacher but cev and for rho_BS = 0 or 1; cev solves `realised_correlation` = rho_BS over
    [rho_BS, 1] on `n_paths` paths and the same `seed` throughout. No root (negative rho_BS) is a breach.
    """
    if not isinstance(params, ModelParameters):
        raise TypeError(f"params must be a ModelParameters, got {type(params).__name__}")
    has_closed_form_correlation(teacher_name)
    point = _scenario_point(bs_point)
    s = point["sigma"] if level is None else _check_level(level)
    n_paths, seed = _check_sizes(n_paths, seed)
    return _solve_shock_correlation(teacher_name, point, params, s, n_paths, seed)


def build_anchors(
    params: ModelParameters,
    scenarios: Iterable[tuple[str, Mapping[str, float]]] = SCENARIOS,
    *,
    teachers: Mapping[str, Teacher] | None = None,
    n_paths: int,
    seed: int = ANCHOR_SEED,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """JSON-ready anchors of every teacher of `TEACHER_NAMES` on every scenario, under both rules, `n_paths` per evaluation.
    cev takes three solves per (sigma, rho, maturity) and rule: level, shock correlation at that level, level again. Its
    realised correlation is measured on the solve's own seed, so realised_correlation_se, not the distance to rho_BS, is
    the error of the rule. Teacher i draws from `seed` + i for levels and `seed` + `CORRELATION_SEED_OFFSET` + i otherwise.
    `teachers` replaces `get_teacher(name)` for the domain only (a revised box): the paths always come from the teacher's module.
    """
    if not isinstance(params, ModelParameters):
        raise TypeError(f"params must be a ModelParameters, got {type(params).__name__}")
    points = [(name, _scenario_point(point)) for name, point in scenarios]
    names = [name for name, _ in points]
    if not points or len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
        raise ValueError(f"scenarios need distinct, non-empty names, got {names}")
    given = dict(teachers or {})
    unknown = [n for n in given if n not in TEACHER_NAMES]
    if unknown:
        raise ValueError(f"unknown teachers {unknown}: expected names among {TEACHER_NAMES}")
    misnamed = [n for n, teacher in given.items() if not isinstance(teacher, Teacher) or teacher.name != n]
    if misnamed:
        raise ValueError(f"teachers must map a name to the Teacher of that name, not so for {misnamed}")
    n_paths, seed = _check_sizes(n_paths, seed)
    resolved = {name: given[name] if name in given else get_teacher(name) for name in TEACHER_NAMES}
    for teacher_name, teacher in resolved.items():  # fail before sampling if a teacher's columns differ from its map
        feature_row(teacher, match(teacher_name, points[0][1], params).features)

    groups: dict[tuple[float, float, int], list[int]] = {}  # scenarios that share their solves, by (sigma, rho, maturity)
    for i, (_, point) in enumerate(points):
        groups.setdefault((point["sigma"], point["rho"], point[MATURITY_NAME]), []).append(i)
    entries: dict[str, list[dict]] = {rule: [{} for _ in points] for rule in RULE_NAMES}
    seeds = {name: seed + i for i, name in enumerate(TEACHER_NAMES)}
    correlation_seeds = {name: seed + CORRELATION_SEED_OFFSET + i for i, name in enumerate(TEACHER_NAMES) if not has_closed_form_correlation(name)}
    for teacher_name, teacher in resolved.items():
        lo, hi = teacher.box()
        for (sigma, rho, maturity), members in groups.items():
            barriers = tuple(dict.fromkeys(points[i][1]["barrier"] for i in members))
            first = points[members[0]][1]
            sample = _Sample(teacher_name, first, params, barriers, n_paths, seeds[teacher_name])
            levels = []
            for rule in RULE_NAMES:
                solve = sample.solve(rule)
                shock, correlation, solved = None, None, ""
                if teacher_name in correlation_seeds:
                    found = _solve_shock_correlation(teacher_name, first, params, solve.level, n_paths, correlation_seeds[teacher_name])
                    shock = found.shock_correlation
                    solve = sample.solve(rule, shock)
                    realised = (found.realised_correlation, found.realised_correlation_se)
                    if found.evaluations:  # measured at the final features, whose level differs from the one solved at
                        realised = realised_correlation(teacher_name, match(teacher_name, first, params, solve.level, shock).features, n_paths, correlation_seeds[teacher_name])
                    correlation = (found, dict(zip(CORRELATION_SOLVE_KEYS, (shock, found.shock_correlation_se, found.evaluations, *realised))))
                    solved = f", shock correlation {shock:.4f} in {found.evaluations} evaluations"
                measure = sample.at(solve.level, shock)
                levels.append(f"{solve.level:.4f} ({rule}, {solve.evaluations} evaluations{solved})")
                for i in members:
                    point = points[i][1]
                    anchor = match(teacher_name, point, params, solve.level, shock)
                    row = feature_row(teacher, anchor.features)
                    outside = [n for n, value, a, b in zip(teacher.names, row, lo, hi) if not a <= value <= b]
                    entries[rule][i][teacher_name] = {
                        "features": {n: anchor.features[n] for n in teacher.names},
                        "breaches": [*anchor.breaches, *solve.breaches, *(correlation[0].breaches if correlation else ())],
                        "inside_domain": not outside,
                        "outside_domain": outside,
                        "derived": derived(teacher_name, anchor.features),
                        "level": solve.level,
                        "level_se": solve.level_se,
                        "level_evaluations": solve.evaluations,
                        "smile": measure.smile(point["barrier"]),
                        "correlation_solve": dict(correlation[1]) if correlation else None,
                    }
            if progress is not None:
                progress(f"anchors: {teacher_name}, sigma {sigma:g}, rho {rho:g}, maturity {maturity}: level " + ", ".join(levels))
    block: dict = {
        "matching_rules": list(MATCHING_RULES),
        "rules": dict(RULES),
        "parameters": params.to_dict(),
        "parameters_are_illustrative": params == ILLUSTRATIVE_PARAMETERS,
        "monte_carlo": {
            "paths": n_paths,
            "seed": seed,
            "seeds": seeds,
            "device": "cpu",
            "dtype": "float64",
            "antithetic": True,
            "paths_per_chunk": PATHS_PER_CHUNK,
            "level_bracket": list(LEVEL_BRACKET),
            "level_tolerance": LEVEL_XTOL,
            "correlation_seeds": correlation_seeds,
            "correlation_bracket": list(CORRELATION_BRACKET),
            "correlation_tolerance": CORRELATION_XTOL,
        },
    }
    for rule in RULE_NAMES:
        block[SCENARIO_KEYS[rule]] = [{"name": name, "bs": dict(point), "teachers": entries[rule][i]} for i, (name, point) in enumerate(points)]
    return block


def _is_number(value: object) -> bool:
    """True for a finite int or float; a bool is not a number here."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _is_whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_sentences(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(s, str) for s in value)


def anchors_from_metrics(doc: Mapping) -> dict:
    """The block of `build_anchors` read from a loaded teacher_anchors.json, under `ANCHORS_KEY`.
    ValueError when it is absent or not laid out as `build_anchors` writes it; outside_domain is optional in an entry.
    """

    def malformed(reason: str) -> ValueError:
        return ValueError(f"no usable {ANCHORS_KEY!r} block in the teacher anchors metrics ({reason}): {ANCHORS_HINT}")

    if not isinstance(doc, Mapping) or ANCHORS_KEY not in doc:
        raise malformed("the key is absent")
    block = doc[ANCHORS_KEY]
    if not isinstance(block, dict):
        raise malformed("not an object")
    if not _is_sentences(block.get("matching_rules")) or not block["matching_rules"]:
        raise malformed("matching_rules must be a list of sentences, one at least")
    rules = block.get("rules")
    if not isinstance(rules, Mapping) or set(rules) != set(RULE_NAMES) or not all(isinstance(s, str) for s in rules.values()):
        raise malformed(f"rules must give one sentence for each of the rules {RULE_NAMES}: a file of the first build, which has one rule, is out of date")
    try:
        ModelParameters.from_dict(block.get("parameters"))  # type: ignore[arg-type]
    except (TypeError, ValueError) as err:
        raise malformed(f"parameters: {err}") from None
    if not isinstance(block.get("parameters_are_illustrative"), bool):
        raise malformed("parameters_are_illustrative must be true or false")
    monte_carlo = block.get("monte_carlo")
    if not isinstance(monte_carlo, Mapping):
        raise malformed("monte_carlo is not an object")
    if not _is_whole(monte_carlo.get("paths")) or monte_carlo["paths"] < MIN_PATHS or monte_carlo["paths"] % 2 or not _is_whole(monte_carlo.get("seed")):
        raise malformed(f"monte_carlo must give an even whole number of paths, at least {MIN_PATHS}, and a whole seed")
    seeds = monte_carlo.get("seeds")
    if not isinstance(seeds, Mapping) or not all(_is_whole(seeds.get(name)) for name in TEACHER_NAMES):
        raise malformed(f"monte_carlo.seeds must give a whole seed for each of the teachers {TEACHER_NAMES}")
    if not all(isinstance(monte_carlo.get(key), str) for key in ("device", "dtype")) or not isinstance(monte_carlo.get("antithetic"), bool):
        raise malformed("monte_carlo must name its device and dtype and say whether the paths are antithetic")
    if not _is_whole(monte_carlo.get("paths_per_chunk")) or monte_carlo["paths_per_chunk"] < 2:
        raise malformed("monte_carlo.paths_per_chunk must be a whole number of paths, at least 2")
    bracket = monte_carlo.get("level_bracket")
    if not isinstance(bracket, list) or len(bracket) != 2 or not all(_is_number(edge) for edge in bracket) or not 0.0 < bracket[0] < bracket[1]:
        raise malformed("monte_carlo.level_bracket must give the two edges of the bracket of a solved level, positive numbers in increasing order")
    if not _is_number(monte_carlo.get("level_tolerance")) or monte_carlo["level_tolerance"] <= 0.0:
        raise malformed("monte_carlo.level_tolerance must be a positive number")
    stale = "a file written before the shock correlation of cev was solved is out of date"
    solving = tuple(_SHOCK_FEATURE)
    correlation_seeds = monte_carlo.get("correlation_seeds")
    if not isinstance(correlation_seeds, Mapping) or not all(_is_whole(correlation_seeds.get(name)) for name in solving):
        raise malformed(f"monte_carlo.correlation_seeds must give a whole seed for each of the teachers that solve their correlation, {solving}: {stale}")
    ends = monte_carlo.get("correlation_bracket")
    if not isinstance(ends, list) or len(ends) != 2 or ends[0] != CORRELATION_BRACKET[0] or not _is_number(ends[1]) or not CORRELATION_LIMITS[0] < ends[1] <= CORRELATION_LIMITS[1]:
        raise malformed(f"monte_carlo.correlation_bracket must give the two ends of the bracket of a solved shock correlation, {CORRELATION_BRACKET[0]!r} then a correlation: {stale}")
    if not _is_number(monte_carlo.get("correlation_tolerance")) or monte_carlo["correlation_tolerance"] <= 0.0:
        raise malformed(f"monte_carlo.correlation_tolerance must be a positive number: {stale}")

    listed: dict[str, list] = {}
    for rule in RULE_NAMES:
        key = SCENARIO_KEYS[rule]
        scenarios = block.get(key)
        if not isinstance(scenarios, list) or not scenarios:
            raise malformed(f"{key} must be a non-empty list")
        seen: set[str] = set()
        listed[rule] = []
        for i, scenario in enumerate(scenarios):
            where = f"{key}[{i}]"
            if not isinstance(scenario, Mapping):
                raise malformed(f"{where} is not an object")
            name = scenario.get("name")
            if not isinstance(name, str) or not name or name in seen:
                raise malformed(f"{where}.name must be a non-empty string, distinct from the other names")
            seen.add(name)
            try:
                listed[rule].append((name, _scenario_point(scenario.get("bs"))))
            except ValueError as err:
                raise malformed(f"{where}.bs: {err}") from None
            entries = scenario.get("teachers")
            if not isinstance(entries, Mapping):
                raise malformed(f"{where}.teachers is not an object")
            missing = [n for n in TEACHER_NAMES if n not in entries]
            if missing:
                raise malformed(f"{where}.teachers lacks {missing}")
            for teacher_name in TEACHER_NAMES:
                reason = _entry_defect(teacher_name, entries[teacher_name])
                if reason:
                    raise malformed(f"{where}.teachers.{teacher_name}{reason}")
    first, second = (listed[rule] for rule in RULE_NAMES)
    if first != second:
        raise malformed(f"{SCENARIO_KEYS[RULE_NAMES[0]]} and {SCENARIO_KEYS[RULE_NAMES[1]]} must hold the same scenarios (names and Black-Scholes points) in the same order")
    return block


def _entry_defect(teacher_name: str, entry: object) -> str | None:
    """What is wrong with one teacher entry, as the end of a sentence that starts with its place; None if fine."""
    if not isinstance(entry, Mapping):
        return " is not an object"
    features = entry.get("features")
    expected = FEATURE_NAMES[teacher_name]
    if not isinstance(features, Mapping) or set(features) != set(expected) or not all(_is_number(v) for v in features.values()):
        return f".features must give one finite number for each of {expected}"
    if features[MATURITY_NAME] != round(features[MATURITY_NAME]) or features[MATURITY_NAME] < 1:
        return f".features.{MATURITY_NAME} must be a whole number of years, at least one"
    if not _is_sentences(entry.get("breaches")):
        return ".breaches must be a list of sentences"
    if not isinstance(entry.get("inside_domain"), bool):
        return ".inside_domain must be true or false"
    if "outside_domain" in entry:
        outside = entry["outside_domain"]
        if not isinstance(outside, list) or not all(isinstance(name, str) and name in expected for name in outside) or len(set(outside)) != len(outside):
            return f".outside_domain must be a list of features of the teacher, each named once among {expected}"
        if entry["inside_domain"] is bool(outside):
            return ".outside_domain must be empty when inside_domain is true and name one feature at least when it is false"
    values = entry.get("derived")
    if not isinstance(values, Mapping):
        return ".derived is not an object"
    without = _NO_CLOSED_FORM.get(teacher_name, ())
    if not all(key in values and (values[key] is None if key in without else _is_number(values[key])) for key in _DERIVED_KEYS):
        stale = ": a file that holds a number there is out of date" if any(values.get(key) is not None for key in without) else ""
        return (
            f".derived must give average_variance, correlation and return_correlation, each a number but those without a closed form, which are null "
            f"(for {teacher_name}: {', '.join(without) or 'none'}){stale}"
        )
    if not _is_number(entry.get("level")) or entry["level"] <= 0.0:
        return ".level must be a positive number: a file of the first build, which has no level, is out of date"
    if not (entry.get("level_se") is None or (_is_number(entry["level_se"]) and entry["level_se"] >= 0.0)) or "level_se" not in entry:
        return ".level_se must be a non-negative number or null"
    if not _is_whole(entry.get("level_evaluations")) or entry["level_evaluations"] < 0:
        return ".level_evaluations must be a whole number"
    smile = entry.get("smile")
    if not isinstance(smile, Mapping) or not all(key in smile and (smile[key] is None or _is_number(smile[key])) for key in SMILE_KEYS):
        return f".smile must give a number or null for each of {SMILE_KEYS}"
    if "correlation_solve" not in entry:
        return ".correlation_solve is absent: a file written before the shock correlation of cev was solved is out of date"
    solve = entry["correlation_solve"]
    if teacher_name not in _SHOCK_FEATURE:
        return None if solve is None else ".correlation_solve must be null: the correlation of this teacher is a closed form (derived.return_correlation)"
    if not isinstance(solve, Mapping) or set(solve) != set(CORRELATION_SOLVE_KEYS):
        return f".correlation_solve must give exactly {CORRELATION_SOLVE_KEYS}: this teacher solves its correlation"
    shock, shock_se, evaluations, realised, realised_se = (solve[key] for key in CORRELATION_SOLVE_KEYS)
    if not _is_number(shock) or not CORRELATION_LIMITS[0] <= shock <= CORRELATION_LIMITS[1]:
        return f".correlation_solve.shock_correlation must be a correlation in [{CORRELATION_LIMITS[0]:g}, {CORRELATION_LIMITS[1]:g}]"
    if not (shock_se is None or (_is_number(shock_se) and shock_se >= 0.0)):
        return ".correlation_solve.shock_correlation_se must be a non-negative number or null"
    if not _is_whole(evaluations) or evaluations < 0:
        return ".correlation_solve.evaluations must be a whole number"
    # a measure: on a limit it carries the rounding of its sums, of either sign
    if not _is_number(realised) or not CORRELATION_LIMITS[0] - ROUNDING <= realised <= CORRELATION_LIMITS[1] + ROUNDING:
        return f".correlation_solve.realised_correlation must be a correlation in [{CORRELATION_LIMITS[0]:g}, {CORRELATION_LIMITS[1]:g}]"
    if not _is_number(realised_se) or realised_se < 0.0:
        return ".correlation_solve.realised_correlation_se must be a non-negative number"
    if features[_SHOCK_FEATURE[teacher_name]] != shock:
        return f".correlation_solve.shock_correlation must be the feature {_SHOCK_FEATURE[teacher_name]} of the entry"
    return None
