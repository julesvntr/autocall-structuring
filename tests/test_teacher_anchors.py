"""Tests of `autocall.surrogate.teachers.anchors`: scenarios, closed-form maps, sample statistics, level and shock-correlation solves.

The maps g(s) are checked through `derived`, from the definition of each model written out in the tests, and on the samplers,
whose log-returns must show the variance and covariance the maps announce. cev has no closed form for its realised
correlation: its map takes the correlation of its Brownian motions as a second input, solved so that the realised correlation
measured on its paths is rho_BS. Statistics and solves are checked on analytic statistics, on the Black-Scholes teacher and on one
block of `build_anchors`. Monte Carlo comparisons use fixed seeds and tolerances in standard errors.
"""

import ast
import copy
import dataclasses
import inspect
import json
import math
import re
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
from conftest import assert_json_close
import torch
from scipy.stats import poisson

from autocall.product import mc_estimate
from autocall.results import METRICS
from autocall.surrogate.data import N_ASSETS
from autocall.surrogate.simulate import equicorrelate
from autocall.surrogate.teachers import (
    BARRIER,
    BS_FEATURES,
    CORRELATION_LIMITS,
    DIV,
    MATURITY,
    RATE,
    REQUIRED_FEATURES,
    TEACHER_NAMES,
    anchors,
    boundary_mask,
    bs,
    design,
    get_teacher,
    mc_legs,
)
from autocall.surrogate.teachers.anchors import (
    ANCHOR_PATHS,
    ANCHOR_SEED,
    ANCHORS_HINT,
    ANCHORS_KEY,
    BARRIER_HIGH,
    BARRIER_LOW,
    BASE_POINT,
    CORRELATION_BRACKET,
    CORRELATION_SEED,
    CORRELATION_SEED_OFFSET,
    CORRELATION_SLOPE_MIN_STEP,
    CORRELATION_SLOPE_STEP,
    CORRELATION_SOLVE_KEYS,
    CORRELATION_XTOL,
    FEATURE_NAMES,
    ILLUSTRATIVE_PARAMETERS,
    LEVEL_BRACKET,
    LEVEL_XTOL,
    MATCHING_RULES,
    MATURITY_LONG,
    MATURITY_SHORT,
    MIN_PATHS,
    PARAMETER_BOUNDS,
    PARAMETER_NAMES,
    PATHS_PER_CHUNK,
    QUICK_ANCHOR_PATHS,
    ROUNDING,
    RULE_NAMES,
    RULES,
    SCENARIO_KEYS,
    SCENARIOS,
    SIGMA_HIGH,
    SLOPE_MIN_STEP,
    SLOPE_STEP,
    SMILE_KEYS,
    VOLATILITY_FLOOR,
    Anchor,
    CorrelationSolve,
    LevelSearch,
    LevelSolve,
    ModelParameters,
    anchors_from_metrics,
    build_anchors,
    derived,
    feature_row,
    find_level,
    find_shock_correlation,
    has_closed_form_correlation,
    has_closed_form_level,
    match,
    realised_correlation,
    smile_statistics,
    solve_level,
    solve_shock_correlation,
)

BS = get_teacher("bs")
MODEL_NAMES = tuple(n for n in TEACHER_NAMES if n != "bs")  # the teachers that live in a module of their own
CLOSED_CORRELATION = tuple(n for n in TEACHER_NAMES if n != "cev")  # the teachers whose realised correlation is a closed form of their features
N_SE = 5.0  # tolerance of a Monte Carlo comparison, in standard errors
# The realised correlation an anchor records is read on the random numbers its shock correlation was solved on, so its distance to rho_BS is what the
# level moved between its two solves, not sample noise; it is no check of the correlation rule (other paths are: `OTHER_SEED`). This bounds it, in
# standard errors of that measure, at several times what the blocks show.
IN_SAMPLE_SE = 0.5
SWEEP_SEED = 5  # Sobol design of Black-Scholes points for the sweeps
SWEEP_POINTS = 256
LEVEL_FACTORS = (None, 0.8, 1.3)  # levels of the sweeps, in units of sigma_BS; None is the default of `match`, sigma_BS itself
SAMPLE_SEED = 20261118  # paths of the sampling tests
SAMPLE_PATHS = 400_000
OTHER_SEED = ANCHOR_SEED + 1000  # a seed no teacher of the block draws from, for a level or for a correlation
# Paths per evaluation of the shared block: below the quick modes, because a cev anchor takes three solves. Enough for
# comparisons in standard errors, too few for a result.
BLOCK_PATHS = 6_000
TINY_PATHS = 2_000  # paths of the builds that are repeated: enough for a solve, far too few for a result
DISPERSION_SEEDS = 64  # independent samples whose spread is compared with the standard errors they report
DISPERSION_PATHS = 4_000
HUGE = 10**400  # an integer JSON can hold and a float cannot: `float` and `math.isfinite` raise OverflowError on it
SMALLEST_SAMPLE_SEEDS = 400  # independent samples of `MIN_PATHS` paths whose spread is compared with the standard errors they report

# A second, different set of parameters: the maps are not tuned to the illustrative values.
OTHER_PARAMETERS = ModelParameters(
    merton={"lam": 0.9, "mu_j": -0.05, "sigma_j": 0.20},
    heston={"kappa": 0.7, "nu": 3.5, "rho_sv_index": -0.3},
    bates={"kappa": 3.0, "nu": 0.5, "rho_sv_index": 0.4, "lam": 0.1, "mu_j": -0.30, "sigma_j": 0.05},
    cev={"beta": 0.4},
    regime={"crisis_share": 0.05, "crisis_months": 3.0, "vol_ratio": 2.8, "rho_gap": -0.10},
)
PARAMETER_SETS = pytest.mark.parametrize("params", [ILLUSTRATIVE_PARAMETERS, OTHER_PARAMETERS], ids=["illustrative", "other"])


def _with(params: ModelParameters, **groups) -> ModelParameters:
    return ModelParameters.from_dict({**params.to_dict(), **groups})


def _sweep() -> list[dict]:
    """The scenarios, then a Sobol design of Black-Scholes points over the whole Black-Scholes domain."""
    return [point for _, point in SCENARIOS] + [dict(zip(BS_FEATURES, row.tolist())) for row in design(BS, SWEEP_POINTS, SWEEP_SEED)]


def _long_numbers(sentences) -> list[str]:
    """Numbers of four digits or more written in `sentences`: the rule scripts/train_teachers.py applies to the sentences it publishes (`long_numbers`)."""
    return [token for sentence in sentences for token in re.findall(r"\d[\d,.]*\d|\d", sentence) if len(re.sub(r"\D", "", token).lstrip("0")) >= 4]


def _jump_terms(p) -> tuple[float, float]:
    """(J2, M) of the maps: jump variance lam (mu_j^2 + sigma_j^2) and squared mean jump lam mu_j^2."""
    return p["lam"] * (p["mu_j"] ** 2 + p["sigma_j"] ** 2), p["lam"] * p["mu_j"] ** 2


# Scenarios


def test_scenarios_are_the_base_point_and_five_one_input_variants_inside_the_bs_domain():
    assert [name for name, _ in SCENARIOS] == ["base", "barrier_low", "barrier_high", "maturity_short", "maturity_long", "vol_high"]
    assert tuple(BASE_POINT) == BS_FEATURES
    points = dict(SCENARIOS)
    assert points["base"] == BASE_POINT and points["base"] is not BASE_POINT  # a copy: editing a scenario leaves the base point alone
    moved = {name: {k: v for k, v in point.items() if v != BASE_POINT[k]} for name, point in SCENARIOS}
    assert moved == {
        "base": {},
        "barrier_low": {"barrier": BARRIER_LOW},
        "barrier_high": {"barrier": BARRIER_HIGH},
        "maturity_short": {"maturity": MATURITY_SHORT},
        "maturity_long": {"maturity": MATURITY_LONG},
        "vol_high": {"sigma": SIGMA_HIGH},
    }
    assert BARRIER_LOW < BASE_POINT["barrier"] < BARRIER_HIGH
    assert MATURITY_SHORT < BASE_POINT["maturity"] < MATURITY_LONG and all(isinstance(p["maturity"], int) for p in points.values())
    assert SIGMA_HIGH == 0.30 > BASE_POINT["sigma"]  # the choice of the design: five points above the base volatility

    x = np.stack([feature_row(BS, point) for _, point in SCENARIOS])
    assert x.shape == (len(SCENARIOS), BS.dim) and x.dtype == float
    assert BS.contains(x).all() and not boundary_mask(BS, x).any()
    for feature in (RATE, DIV, BARRIER, MATURITY):  # the columns every teacher shares
        assert all(feature.lo < point[feature.name] < feature.hi for point in points.values()), feature.name

    legs = mc_legs(BS, x, 256, 1)
    assert all(np.isfinite(legs[key]).all() and legs[key].shape == (len(SCENARIOS),) for key in ("A", "K"))


def test_base_point_is_the_base_point_of_the_published_surrogate():
    path = METRICS / "surrogate.json"
    if not path.exists():
        pytest.skip("results/metrics/surrogate.json not generated (run scripts/train_surrogate.py)")
    assert json.loads(path.read_text())["extrapolation"]["base_point"] == BASE_POINT


# Model parameters


def test_model_parameters_round_trip_and_are_read_only():
    assert tuple(f.name for f in dataclasses.fields(ModelParameters)) == tuple(PARAMETER_NAMES) == MODEL_NAMES
    # every parameter is a column of its teacher, but the index leverage and the correlation gap: the maps build columns from them
    built = {"heston": {"rho_sv_index"}, "bates": {"rho_sv_index"}, "regime": {"rho_gap"}}
    for name in MODEL_NAMES:
        assert set(PARAMETER_NAMES[name]) - set(FEATURE_NAMES[name]) == built.get(name, set())
    assert all("rho_sv" in FEATURE_NAMES[name] and "rho_sv" not in PARAMETER_NAMES[name] for name in ("heston", "bates"))
    assert set(PARAMETER_NAMES["bates"]) == set(PARAMETER_NAMES["heston"]) | set(PARAMETER_NAMES["merton"])
    assert set(PARAMETER_BOUNDS) <= {n for names in PARAMETER_NAMES.values() for n in names}

    p = ILLUSTRATIVE_PARAMETERS
    d = p.to_dict()
    assert tuple(d) == tuple(PARAMETER_NAMES) and all(tuple(d[g]) == PARAMETER_NAMES[g] for g in d)
    assert json.loads(json.dumps(d, allow_nan=False)) == d
    assert ModelParameters.from_dict(d) == p and ModelParameters(**d) == p and p != OTHER_PARAMETERS
    assert OTHER_PARAMETERS == ModelParameters.from_dict(json.loads(json.dumps(OTHER_PARAMETERS.to_dict())))

    d["merton"]["lam"] = 9.0  # `to_dict` gives copies
    assert p.merton["lam"] != 9.0
    with pytest.raises(TypeError):
        p.merton["lam"] = 9.0  # read-only group
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.merton = {}

    q = _with(p, cev={"beta": 1}, merton={"sigma_j": np.float32(0.25), "mu_j": 0, "lam": np.int64(1)})  # any order, any number type
    assert q.cev == {"beta": 1.0} and tuple(q.merton) == PARAMETER_NAMES["merton"]
    assert all(type(v) is float for g in PARAMETER_NAMES for v in getattr(q, g).values())

    # the lower bounds that are included: a model without jumps, without vol of vol, without crisis
    edge = _with(
        p,
        merton={"lam": 0.0, "mu_j": 0.3, "sigma_j": 0.0},
        heston={"kappa": 1e-6, "nu": 0.0, "rho_sv_index": 0.999},
        regime={"crisis_share": 0.0, "crisis_months": 1.0, "vol_ratio": 0.5, "rho_gap": -1.5},
    )
    assert edge.merton["lam"] == 0.0 and edge.heston["nu"] == 0.0 and edge.regime["crisis_months"] == 1.0


def test_model_parameters_reject_what_is_not_a_model():
    good = ILLUSTRATIVE_PARAMETERS.to_dict()
    for group, changes, message in (
        ("merton", {"lam": -0.1}, r"merton\.lam = -0\.1 must lie in \[0, inf\)"),
        ("bates", {"sigma_j": -0.01}, r"bates\.sigma_j"),
        ("heston", {"rho_sv_index": -1.0}, r"heston\.rho_sv_index = -1 must lie in \(-1, 1\)"),
        ("bates", {"rho_sv_index": 1.0}, r"bates\.rho_sv_index"),
        ("heston", {"kappa": 0.0}, r"heston\.kappa = 0 must lie in \(0, inf\)"),
        ("heston", {"nu": -1.0}, r"heston\.nu"),
        ("regime", {"crisis_share": 1.0}, r"regime\.crisis_share = 1 must lie in \[0, 1\)"),
        ("regime", {"crisis_share": -0.1}, r"regime\.crisis_share"),
        ("regime", {"crisis_months": 0.5}, r"regime\.crisis_months = 0\.5 must lie in \[1, inf\)"),
        ("regime", {"vol_ratio": 0.0}, r"regime\.vol_ratio"),
        ("cev", {"beta": math.nan}, r"cev\.beta = nan is not a finite number"),
        ("regime", {"rho_gap": math.inf}, r"regime\.rho_gap = inf is not a finite number"),
        ("merton", {"mu_j": -math.inf}, r"merton\.mu_j"),
        ("heston", {"theta": 0.04}, r"heston: .*unknown \['theta'\]"),
    ):
        with pytest.raises(ValueError, match=message):
            ModelParameters.from_dict({**good, group: {**good[group], **changes}})
    with pytest.raises(ValueError, match=r"merton: .*missing \['sigma_j'\]"):
        ModelParameters.from_dict({**good, "merton": {"lam": 0.5, "mu_j": -0.1}})
    # the fitted leverage is the index one, and says so under its own name
    renamed = {k: v for k, v in good["heston"].items() if k != "rho_sv_index"} | {"rho_sv": good["heston"]["rho_sv_index"]}
    with pytest.raises(ValueError, match=r"heston: .*missing \['rho_sv_index'\], unknown \['rho_sv'\]"):
        ModelParameters.from_dict({**good, "heston": renamed})
    with pytest.raises(ValueError, match=r"missing \['cev'\]"):
        ModelParameters.from_dict({g: v for g, v in good.items() if g != "cev"})
    with pytest.raises(ValueError, match=r"unknown \['sabr'\]"):
        ModelParameters.from_dict({**good, "sabr": {"beta": 0.5}})
    for bad in ({**good, "merton": [0.5, -0.15, 0.10]}, [good]):
        with pytest.raises(TypeError, match="mapping"):
            ModelParameters.from_dict(bad)
    # an integer beyond the range of a float is no finite number: the same error as any other, not an OverflowError
    for group, name in (("merton", "lam"), ("heston", "rho_sv_index"), ("cev", "beta"), ("regime", "rho_gap")):
        with pytest.raises(ValueError, match=rf"{group}\.{name} is not a finite number: an integer beyond the range of a float"):
            ModelParameters.from_dict({**good, group: {**good[group], name: HUGE}})


def test_regime_parameters_that_make_no_chain_are_rejected_as_the_sampler_rejects_them():
    """crisis_share and crisis_months are each valid alone, not always together.

    The chain needs p01 = crisis_share / (crisis_months (1 - crisis_share)), the probability of entering a crisis from the calm state,
    to be one at most: a large share cannot be made of short spells. The parameters and the regime sampler refuse the same pairs.
    """
    regime = import_module("autocall.surrogate.teachers.regime")
    good = ILLUSTRATIVE_PARAMETERS.to_dict()

    def given(share: float, months: float) -> dict:
        return {**good, "regime": {**good["regime"], "crisis_share": share, "crisis_months": months}}

    with pytest.raises(ValueError, match=r"regime: crisis_share = 0\.6 and crisis_months = 1\.2 are no chain: .*p01 = .* = 1\.25, is above 1"):
        ModelParameters.from_dict(given(0.6, 1.2))
    alternating = ModelParameters.from_dict(given(0.5, 1.0))  # p01 = 1 exactly: every calm month is followed by a crisis, a chain still
    assert alternating.regime["crisis_share"] == 0.5 and alternating.regime["crisis_months"] == 1.0
    assert match("regime", BASE_POINT, alternating).breaches == ()

    chains = others = 0
    for share in np.linspace(0.0, 0.95, 39):
        for months in (1.0, 1.05, 1.25, 1.5, 2.0, 4.0, 12.0, 40.0):
            try:
                regime.transition_probabilities(share, months)
            except ValueError:
                others += 1
                with pytest.raises(ValueError, match="are no chain"):
                    ModelParameters.from_dict(given(share, months))
            else:
                chains += 1
                assert ModelParameters.from_dict(given(share, months)).regime["crisis_months"] == months
    assert chains > 100 and others > 50  # both sides of the frontier
    with pytest.raises(ValueError):  # what the sampler says of the pair the parameters now stop
        regime.transition_probabilities(0.6, 1.2)


def test_illustrative_parameters_are_strictly_inside_the_domain_of_their_teacher():
    for name in MODEL_NAMES:
        teacher = get_teacher(name)
        for parameter, value in getattr(ILLUSTRATIVE_PARAMETERS, name).items():
            if parameter == "rho_gap":  # not a column: the two correlations it gives are checked on the anchors
                continue
            feature = teacher.features[teacher.column("rho_sv" if parameter == "rho_sv_index" else parameter)]  # the stock leverage is no larger than the index one
            assert feature.lo < value < feature.hi, (name, parameter)
            assert value == round(value, 2), (name, parameter)


# Closed-form maps


@pytest.mark.parametrize("level", [None, 0.31], ids=["at_sigma_bs", "at_another_level"])
def test_maps_written_out_on_the_base_point(level):
    rho = BASE_POINT["rho"]
    s = BASE_POINT["sigma"] if level is None else level
    copied = {k: BASE_POINT[k] for k in (*REQUIRED_FEATURES, "maturity")}
    p = ILLUSTRATIVE_PARAMETERS
    anchor = {name: match(name, BASE_POINT, p, level) for name in TEACHER_NAMES}
    assert all(isinstance(a, Anchor) and a.breaches == () for a in anchor.values())
    assert all(tuple(anchor[name].features) == FEATURE_NAMES[name] for name in TEACHER_NAMES)

    assert anchor["bs"].features == {**BASE_POINT, "sigma": s} and anchor["bs"].features is not BASE_POINT
    jumps = dict(p.merton)
    j2, m = _jump_terms(jumps)
    assert anchor["merton"].features == pytest.approx({"sigma": math.sqrt(s**2 - j2), "rho": (rho * s**2 - m) / (s**2 - m), **copied, **jumps}, rel=1e-12)

    def leverage(c: float, index: float) -> dict:
        return {"rho_sv": index * math.sqrt(c), "rho": c * (1.0 - index**2) / (1.0 - c * index**2)}

    given = {k: p.heston[k] for k in ("kappa", "nu")}
    assert anchor["heston"].features == pytest.approx({"vol0": s, "vol_inf": s, **leverage(rho, p.heston["rho_sv_index"]), **copied, **given}, rel=1e-12)
    assert anchor["heston"].features["vol0"] == anchor["heston"].features["vol_inf"] == s  # exactly: no square root in between
    given = {k: v for k, v in p.bates.items() if k != "rho_sv_index"}
    j2, m = _jump_terms(p.bates)
    vol, c = math.sqrt(s**2 - j2), (rho * s**2 - m) / (s**2 - m)
    assert anchor["bates"].features == pytest.approx({"vol0": vol, "vol_inf": vol, **leverage(c, p.bates["rho_sv_index"]), **copied, **given}, rel=1e-12)
    assert anchor["cev"].features == {"sigma": s, "rho": rho, **copied, **p.cev}  # without a shock correlation: rho_BS
    assert match("cev", BASE_POINT, p, level, 0.5731).features == {"sigma": s, "rho": 0.5731, **copied, **p.cev}  # with one: the correlation of its Brownian motions
    share, ratio, gap = (p.regime[k] for k in ("crisis_share", "vol_ratio", "rho_gap"))
    weight = share * ratio**2 / (1.0 - share + share * ratio**2)
    assert anchor["regime"].features == pytest.approx({
        "sigma": s / math.sqrt(1.0 - share + share * ratio**2),
        "rho": rho - gap * weight,
        "rho_crisis": rho + gap * (1.0 - weight),
        "vol_ratio": ratio,
        "crisis_share": share,
        "crisis_months": p.regime["crisis_months"],
        **copied,
    }, rel=1e-12)
    assert anchor["regime"].features["rho_crisis"] - anchor["regime"].features["rho"] == pytest.approx(gap)

    if level is None:  # the default level is sigma_BS: the same anchors as with the level written out
        assert all(match(name, BASE_POINT, p, BASE_POINT["sigma"]) == anchor[name] for name in TEACHER_NAMES)


@PARAMETER_SETS
@pytest.mark.parametrize("name", TEACHER_NAMES)
def test_each_map_gives_the_realised_variance_and_correlation_it_announces(name, params):
    group = {} if name == "bs" else getattr(params, name)
    met = total = 0
    for i, point in enumerate(_sweep()):
        for factor in LEVEL_FACTORS:
            s = point["sigma"] if factor is None else factor * point["sigma"]
            anchor = match(name, point, params, None if factor is None else s)
            f = anchor.features
            total += 1
            assert tuple(f) == FEATURE_NAMES[name]
            assert all(f[k] == point[k] for k in (*REQUIRED_FEATURES, "maturity")) and isinstance(f["maturity"], int)
            assert all(f[k] == v for k, v in group.items() if k in f)
            assert all(type(v) is float for k, v in f.items() if k != "maturity")
            # whatever happens, a valid point of the model
            assert all(CORRELATION_LIMITS[0] <= f[k] <= CORRELATION_LIMITS[1] for k in ("rho", "rho_crisis") if k in f)
            assert all(f[k] >= VOLATILITY_FLOOR for k in ("sigma", "vol0", "vol_inf") if k in f)
            if "rho_sv" in f:  # a stock has at most the leverage of the index, of the same sign; its residual correlation is one of positively linked assets
                assert abs(f["rho_sv"]) <= abs(group["rho_sv_index"]) and f["rho_sv"] * group["rho_sv_index"] >= 0.0 and 0.0 <= f["rho"] <= 1.0

            d = derived(name, f)
            assert list(d) == ["average_variance", "correlation", "return_correlation"] and all(math.isfinite(v) for v in d.values() if v is not None)
            # a local volatility has no closed form for its realised variance nor for its realised correlation; every other leaf is a number
            assert [key for key, v in d.items() if v is None] == (["average_variance", "return_correlation"] if name == "cev" else [])
            same_variance = name == "cev" or d["average_variance"] == pytest.approx(s**2, rel=1e-12)
            if name == "cev":  # what its map gives without a shock correlation: Brownian motions correlated at rho_BS; the realised correlation is solved, not announced
                same_correlation = d["correlation"] == point["rho"]
            else:
                same_correlation = d["return_correlation"] == pytest.approx(point["rho"], abs=1e-12)
            if anchor.breaches:
                assert i >= len(SCENARIOS) or factor is not None, "a map fails on a scenario at the level sigma_BS"
                assert all(b.startswith(f"{name}: ") for b in anchor.breaches) and not _long_numbers(anchor.breaches)
                assert not (same_variance and same_correlation)  # a breach changes the variance or the correlation of the anchor
            else:
                met += 1
                assert same_variance and same_correlation
            if name in ("merton", "bates") and group["lam"] * group["mu_j"] ** 2 > 0.0 and d["correlation"] < 1.0:
                assert d["correlation"] < d["return_correlation"] < 1.0  # common jump dates move the assets together: the Gaussian shocks are less correlated than the returns
            elif name != "cev":
                assert d["return_correlation"] == d["correlation"]
    assert met > 0.5 * total
    if name in ("bs", "cev", "heston"):
        assert met == total  # no jump to pay for, no correlation below zero in the sweep: these maps cannot fail there


def test_maps_give_back_the_black_scholes_point_at_the_black_scholes_limit_of_each_teacher():
    """No jump, no leverage, elasticity one, two identical regimes: every anchor is the scenario at the level s, exactly."""
    limit = ModelParameters(
        merton={"lam": 0.0, "mu_j": -0.15, "sigma_j": 0.10},
        heston={"kappa": 1.5, "nu": 0.0, "rho_sv_index": 0.0},
        bates={"kappa": 1.5, "nu": 0.0, "rho_sv_index": 0.0, "lam": 0.0, "mu_j": -0.15, "sigma_j": 0.10},
        cev={"beta": 1.0},
        regime={"crisis_share": 0.20, "crisis_months": 6.0, "vol_ratio": 1.0, "rho_gap": 0.0},
    )
    for point in _sweep():
        for level in (None, 1.25 * point["sigma"]):
            s = point["sigma"] if level is None else level
            for name in TEACHER_NAMES:
                anchor = match(name, point, limit, level)
                f = anchor.features
                assert anchor.breaches == ()
                assert all(f[k] == s for k in ("sigma", "vol0", "vol_inf") if k in f), name
                assert all(f[k] == point["rho"] for k in ("rho", "rho_crisis") if k in f), name
                d = derived(name, f)
                assert d["correlation"] == pytest.approx(point["rho"], abs=1e-14)
                if name == "cev":  # `derived` does not single the limit out: it claims no closed form for a local volatility, elasticity one included
                    assert d["average_variance"] is None and d["return_correlation"] is None
                else:
                    assert d["return_correlation"] == d["correlation"] and d["average_variance"] == pytest.approx(s**2, rel=1e-14)


def test_shock_correlation_is_the_second_input_of_the_map_of_cev_and_of_no_other():
    p = ILLUSTRATIVE_PARAMETERS
    lo, hi = CORRELATION_LIMITS
    for level in (None, 0.31):
        plain = match("cev", BASE_POINT, p, level)
        for shock in (lo, -0.2, 0.0, 0.5731, hi, np.float32(0.25), 1):  # any correlation three assets can have, as any number type
            anchor = match("cev", BASE_POINT, p, level, shock)
            assert anchor.breaches == () and anchor.features == {**plain.features, "rho": float(shock)} and tuple(anchor.features) == FEATURE_NAMES["cev"]
            assert type(anchor.features["rho"]) is float
            # `derived` reads it as the correlation of the shocks and still claims no realised correlation
            assert derived("cev", anchor.features) == {"average_variance": None, "correlation": float(shock), "return_correlation": None}
        assert match("cev", BASE_POINT, p, level, BASE_POINT["rho"]) == plain == match("cev", BASE_POINT, p, level, shock_correlation=None)  # None is rho_BS
    # the correlation of the scenario then plays no part in the features: two scenarios, one anchor
    assert match("cev", {**BASE_POINT, "rho": 0.3}, p, None, 0.6) == match("cev", {**BASE_POINT, "rho": 0.9}, p, None, 0.6)

    for bad, message in (
        (math.nan, "a finite correlation in"),
        (math.inf, "a finite correlation in"),
        (lo - 1e-9, r"a finite correlation in \[-0\.5, 1\]"),
        (hi + 1e-9, r"a finite correlation in \[-0\.5, 1\]"),
        (HUGE, "a finite correlation, got an integer beyond the range of a float"),
        ("high", "a shock correlation is a correlation"),
        ([0.5], "a shock correlation is a correlation"),
    ):
        with pytest.raises(ValueError, match=message):
            match("cev", BASE_POINT, p, None, bad)
        with pytest.raises(ValueError, match=message):  # the solve of a level takes it as the map does
            solve_level("cev", BASE_POINT, p, "atm", n_paths=TINY_PATHS, shock_correlation=bad)

    # the five other teachers have their correlation in closed form: no second input, not even the value their own map gives
    for name in CLOSED_CORRELATION:
        assert has_closed_form_correlation(name) is True
        own = derived(name, match(name, BASE_POINT, p).features)["correlation"]
        for shock in (BASE_POINT["rho"], 0.0, own):
            with pytest.raises(ValueError, match=f"{name}: the correlation of this teacher is a closed form"):
                match(name, BASE_POINT, p, None, shock)
            for rule in RULE_NAMES:  # under "variance" the level is a closed form and nothing would have been evaluated: refused all the same
                with pytest.raises(ValueError, match=f"{name}: the correlation of this teacher is a closed form"):
                    solve_level(name, BASE_POINT, p, rule, n_paths=TINY_PATHS, shock_correlation=shock)
    assert has_closed_form_correlation("cev") is False
    with pytest.raises(ValueError, match="unknown teacher 'sabr'"):
        has_closed_form_correlation("sabr")
    assert tuple(inspect.signature(match).parameters) == ("teacher_name", "bs_point", "params", "level", "shock_correlation")
    assert inspect.signature(match).parameters["shock_correlation"].default is None and inspect.signature(solve_level).parameters["shock_correlation"].default is None


@PARAMETER_SETS
def test_bates_map_nests_the_heston_and_the_merton_maps(params):
    for _, point in SCENARIOS:
        for level in (None, 0.31):
            without_jumps = _with(params, bates={**params.heston, **params.merton, "lam": 0.0})
            heston, bates = match("heston", point, params, level).features, match("bates", point, without_jumps, level).features
            assert all(bates[k] == heston[k] for k in heston)  # the Heston anchor, column for column
            without_leverage = _with(params, bates={"kappa": 1.5, "nu": 0.0, "rho_sv_index": 0.0, **params.merton})
            merton, bates = match("merton", point, params, level), match("bates", point, without_leverage, level)
            assert merton.breaches == () and bates.breaches == () and merton.features["rho"] > 0.0
            assert bates.features["vol0"] == bates.features["vol_inf"] == merton.features["sigma"] and bates.features["rho"] == merton.features["rho"]  # the Merton anchor
            assert bates.features["rho_sv"] == 0.0
            assert derived("bates", bates.features) == pytest.approx(derived("merton", merton.features), rel=1e-14)


@PARAMETER_SETS
def test_jump_maps_hold_on_the_poisson_mixture_of_the_annual_log_return(params):
    """Merton and Bates from their definition: given n jumps in a year, each asset gains n mu_j plus a Gaussian of variance v + n sigma_j^2.

    The realised variance counts each jump J as J^2: its expectation is the Gaussian variance plus E[n] E[J^2], the variance of the annual
    log-return. The covariance of two assets is the shock correlation times the Gaussian part, plus the variance of the conditional mean, which they share.
    """
    n = np.arange(0, 120)
    for name in ("merton", "bates"):
        for _, point in SCENARIOS:
            for factor in LEVEL_FACTORS:
                s = point["sigma"] if factor is None else factor * point["sigma"]
                anchor = match(name, point, params, s)
                assert anchor.breaches == ()
                f = anchor.features
                weight = poisson.pmf(n, f["lam"])
                assert weight.sum() == pytest.approx(1.0, abs=1e-12)
                if name == "merton":
                    diffusive, shock_rho = f["sigma"] ** 2, f["rho"]
                else:  # variance started at its long-run mean stays there in expectation; the shocks have the correlation of the asset Brownian motions
                    assert f["vol0"] == f["vol_inf"]
                    diffusive, shock_rho = f["vol_inf"] ** 2, f["rho_sv"] ** 2 + (1.0 - f["rho_sv"] ** 2) * f["rho"]
                gaussian = weight @ (diffusive + n * f["sigma_j"] ** 2)  # mean conditional variance
                mean_jump = n * f["mu_j"]
                between = weight @ mean_jump**2 - (weight @ mean_jump) ** 2  # variance of the conditional mean: the same for every asset
                variance, covariance = gaussian + between, shock_rho * gaussian + between
                d = derived(name, f)
                assert variance == pytest.approx(s**2, rel=1e-10)
                assert variance == pytest.approx(d["average_variance"], rel=1e-10)
                assert covariance / variance == pytest.approx(point["rho"], abs=1e-10)
                assert covariance / variance == pytest.approx(d["return_correlation"], abs=1e-10) and shock_rho == pytest.approx(d["correlation"], abs=1e-12)
                assert between == pytest.approx(f["lam"] * f["mu_j"] ** 2, rel=1e-10) and shock_rho < point["rho"]  # the shocks leave room for the shared jumps


@PARAMETER_SETS
def test_leverage_transfer_holds_on_one_market_factor(params):
    """Heston and Bates from the transfer assumption, on independent normals (M, e_1, e_2, e_3, e_v).
    Asset motions W_a = sqrt(c) M + sqrt(1 - c) e_a (pairwise correlation c, one market factor M); variance motion W_v = rho_sv_index M + sqrt(1 - rho_sv_index^2) e_v.
    The features must be what this gives in the terms of the teacher, W_a = rho_sv W_v + sqrt(1 - rho_sv^2) B_a.
    """
    for name in ("heston", "bates"):
        index = getattr(params, name)["rho_sv_index"]
        j2, m = (0.0, 0.0) if name == "heston" else _jump_terms(getattr(params, name))
        seen = 0
        for point in _sweep():
            for factor in LEVEL_FACTORS:
                s = point["sigma"] if factor is None else factor * point["sigma"]
                anchor = match(name, point, params, s)
                if anchor.breaches:
                    continue
                seen += 1
                f = anchor.features
                c = (point["rho"] * s**2 - m) / (s**2 - m)  # rho_BS for heston
                loadings = np.zeros((N_ASSETS + 1, N_ASSETS + 2))  # rows W_1, W_2, W_3, W_v; columns M, e_1, e_2, e_3, e_v
                loadings[:N_ASSETS, 0] = math.sqrt(c)
                loadings[:N_ASSETS, 1 : N_ASSETS + 1] = math.sqrt(1.0 - c) * np.eye(N_ASSETS)
                loadings[N_ASSETS, 0], loadings[N_ASSETS, -1] = index, math.sqrt(1.0 - index**2)
                covariance = loadings @ loadings.T
                np.testing.assert_allclose(np.diag(covariance), 1.0, atol=1e-12, rtol=0)  # Brownian motions
                np.testing.assert_allclose(covariance[:N_ASSETS, N_ASSETS], f["rho_sv"], atol=1e-12, rtol=0)  # the leverage of each stock
                residual = (loadings[:N_ASSETS] - f["rho_sv"] * loadings[N_ASSETS]) / math.sqrt(1.0 - f["rho_sv"] ** 2)  # loadings of B_1, B_2, B_3
                np.testing.assert_allclose(residual @ loadings[N_ASSETS], 0.0, atol=1e-12, rtol=0)  # independent of the variance
                expected = np.full((N_ASSETS, N_ASSETS), f["rho"])
                np.fill_diagonal(expected, 1.0)
                np.testing.assert_allclose(residual @ residual.T, expected, atol=1e-12, rtol=0)
                assert 0.0 <= f["rho"] <= c + 1e-15  # what the variance factor does not explain: between nothing and all of c

                # and back: the construction of the sampler, residuals equicorrelated at the feature rho, gives the correlation c
                own = equicorrelate(torch.eye(N_ASSETS, dtype=torch.float64), torch.tensor(f["rho"], dtype=torch.float64)).numpy()  # B = own @ z
                sampler = np.column_stack([np.full(N_ASSETS, f["rho_sv"]), math.sqrt(1.0 - f["rho_sv"] ** 2) * own])  # on (W_v, z_1, z_2, z_3)
                target = np.full((N_ASSETS, N_ASSETS), c)
                np.fill_diagonal(target, 1.0)
                np.testing.assert_allclose(sampler @ sampler.T, target, atol=1e-12, rtol=0)
                assert derived(name, f)["correlation"] == pytest.approx(c, abs=1e-12)
        assert seen > SWEEP_POINTS


def test_leverage_transfer_at_the_ends_of_the_correlation_range():
    for name in ("heston", "bates"):
        index = getattr(ILLUSTRATIVE_PARAMETERS, name)["rho_sv_index"]
        # c = 1, one underlying: the stock is the index, with its leverage, and nothing is left over
        one = match(name, {**BASE_POINT, "rho": 1.0}, ILLUSTRATIVE_PARAMETERS)
        assert one.breaches == () and one.features["rho_sv"] == index and one.features["rho"] == 1.0
        # c = 0 (heston: rho_BS = 0): no market factor, so no leverage and no residual correlation
        free = match("heston", {**BASE_POINT, "rho": 0.0}, ILLUSTRATIVE_PARAMETERS)
        assert free.breaches == () and free.features["rho_sv"] == 0.0 and free.features["rho"] == 0.0
        # in between both rise with the correlation, the leverage as its square root
        previous = (0.0, 0.0)
        for rho_bs in (0.3, 0.5, 0.7, 0.9):
            f = match(name, {**BASE_POINT, "rho": rho_bs}, ILLUSTRATIVE_PARAMETERS).features
            assert abs(f["rho_sv"]) > previous[0] and f["rho"] > previous[1] and abs(f["rho_sv"]) < abs(index) and f["rho"] < rho_bs
            previous = (abs(f["rho_sv"]), f["rho"])
    quarter = match("heston", {**BASE_POINT, "rho": 0.25}, ILLUSTRATIVE_PARAMETERS).features
    assert quarter["rho_sv"] == pytest.approx(0.5 * ILLUSTRATIVE_PARAMETERS.heston["rho_sv_index"], rel=1e-14)


@PARAMETER_SETS
def test_regime_map_holds_on_the_stationary_law_of_the_monthly_chain(params):
    """Regime from its definition: a two-state monthly chain, Gaussian months with the volatility and the correlation of the state."""
    for _, point in SCENARIOS:
        for factor in LEVEL_FACTORS:
            s = point["sigma"] if factor is None else factor * point["sigma"]
            f = match("regime", point, params, s).features
            p11 = 1.0 - 1.0 / f["crisis_months"]
            p01 = f["crisis_share"] * (1.0 - p11) / (1.0 - f["crisis_share"])
            assert 0.0 <= p01 <= 1.0 and 0.0 <= p11 < 1.0
            chain = np.array([[1.0 - p01, p01], [1.0 - p11, p11]])  # rows: from calm, from crisis
            law = np.linalg.matrix_power(chain, 2**12)  # the law of the state after many months, whatever the start
            # twelve squarings, each doubling the error of the ones before it and adding its own rounding: a few 1e-12 in the worst case
            np.testing.assert_allclose(law, np.tile([1.0 - f["crisis_share"], f["crisis_share"]], (2, 1)), atol=1e-10, rtol=0)
            state_variance = np.array([f["sigma"] ** 2, (f["vol_ratio"] * f["sigma"]) ** 2])
            state_covariance = state_variance * np.array([f["rho"], f["rho_crisis"]])
            assert law[0] @ state_variance == pytest.approx(s**2, rel=1e-10)
            assert law[0] @ state_covariance == pytest.approx(point["rho"] * s**2, rel=1e-10)


def test_derived_follows_the_mean_reversion_and_has_no_average_variance_for_cev():
    f = {**match("heston", BASE_POINT, ILLUSTRATIVE_PARAMETERS).features, "vol0": 0.40, "vol_inf": 0.20}
    kappa, years = f["kappa"], f["maturity"]
    t = (np.arange(200_000) + 0.5) * years / 200_000  # midpoint rule on E[v_t] = theta + (v0 - theta) exp(-kappa t)
    expected = np.mean(f["vol_inf"] ** 2 + (f["vol0"] ** 2 - f["vol_inf"] ** 2) * np.exp(-kappa * t))
    assert f["vol_inf"] ** 2 < derived("heston", f)["average_variance"] < f["vol0"] ** 2
    assert derived("heston", f)["average_variance"] == pytest.approx(expected, rel=1e-9)
    jumps = dict(ILLUSTRATIVE_PARAMETERS.merton)
    assert derived("bates", {**f, **jumps})["average_variance"] == pytest.approx(expected + jumps["lam"] * (jumps["mu_j"] ** 2 + jumps["sigma_j"] ** 2), rel=1e-9)
    assert derived("heston", {**f, "kappa": 0.0})["average_variance"] == pytest.approx(f["vol0"] ** 2, rel=1e-12)  # no mean reversion: the variance stays at v0 in expectation

    # cev: the realised variance and the realised correlation depend on where the paths go, no closed form; the correlation is that of its Brownian motions
    cev = match("cev", BASE_POINT, ILLUSTRATIVE_PARAMETERS).features
    assert derived("cev", cev) == {"average_variance": None, "correlation": BASE_POINT["rho"], "return_correlation": None}
    assert json.dumps(derived("cev", cev), allow_nan=False)  # None, not NaN: strict JSON

    with pytest.raises(ValueError, match=r"heston: the features lack \['nu'\]"):
        derived("heston", {k: v for k, v in f.items() if k != "nu"})
    with pytest.raises(ValueError, match="unknown teacher"):
        derived("sabr", f)


# Breaches of the maps


def test_a_jump_variance_above_the_level_variance_is_reported_not_clipped_silently():
    crash = {"lam": 1.0, "mu_j": -0.10, "sigma_j": 0.30}  # jump variance above 0.25^2, most of it in the spread of the jumps
    params = _with(ILLUSTRATIVE_PARAMETERS, merton=crash, bates={**ILLUSTRATIVE_PARAMETERS.bates, **crash})
    jump_variance = crash["lam"] * (crash["mu_j"] ** 2 + crash["sigma_j"] ** 2)
    assert jump_variance > BASE_POINT["sigma"] ** 2
    for name, columns in (("merton", ("sigma",)), ("bates", ("vol0", "vol_inf"))):
        anchor = match(name, BASE_POINT, params)
        assert all(anchor.features[c] == VOLATILITY_FLOOR for c in columns)  # the nearest valid value
        assert len(anchor.breaches) == 1
        text = anchor.breaches[0]
        assert text.startswith(f"{name}: s^2 = ") and "jump variance" in text and "diffusive variance of -" in text and f"set to {VOLATILITY_FLOOR:g}" in text
        d = derived(name, anchor.features)
        assert d["average_variance"] == pytest.approx(VOLATILITY_FLOOR**2 + jump_variance) and d["average_variance"] > BASE_POINT["sigma"] ** 2
        assert all(anchor.features[k] == v for k, v in crash.items())  # the given parameters are kept as they are
        # the correlation is matched on the variance the anchor does have: the realised correlation is still rho_BS
        assert d["return_correlation"] == pytest.approx(BASE_POINT["rho"], abs=1e-12) and d["correlation"] < BASE_POINT["rho"]
        # a level with room for the jumps meets both
        assert match(name, BASE_POINT, params, 0.40).breaches == ()

    # a mean jump so large that the shocks would need a correlation no three assets have: the second breach, on top of the first
    deep = {"lam": 1.0, "mu_j": -0.40, "sigma_j": 0.25}
    anchor = match("merton", BASE_POINT, _with(ILLUSTRATIVE_PARAMETERS, merton=deep))
    assert len(anchor.breaches) == 2 and anchor.features["sigma"] == VOLATILITY_FLOOR and anchor.features["rho"] == CORRELATION_LIMITS[0]
    assert "rho is set to -0.5" in anchor.breaches[1] and derived("merton", anchor.features)["return_correlation"] > BASE_POINT["rho"]

    # just enough variance left: no breach, however small the volatility
    tight = _with(ILLUSTRATIVE_PARAMETERS, merton={"lam": 1.0, "mu_j": 0.0, "sigma_j": math.sqrt(BASE_POINT["sigma"] ** 2 - (2 * VOLATILITY_FLOOR) ** 2)})
    anchor = match("merton", BASE_POINT, tight)
    assert anchor.breaches == () and anchor.features["sigma"] == pytest.approx(2 * VOLATILITY_FLOOR, rel=1e-6)


def test_a_correlation_outside_its_valid_range_is_reported_not_clipped_silently():
    lo, hi = CORRELATION_LIMITS
    # merton: the shared squared mean jump is most of the variance, the shocks cannot undo it
    shared = _with(ILLUSTRATIVE_PARAMETERS, merton={"lam": 0.5, "mu_j": -0.30, "sigma_j": 0.05})
    j2, m = _jump_terms(shared.merton)
    asked = (BASE_POINT["rho"] * BASE_POINT["sigma"] ** 2 - m) / (BASE_POINT["sigma"] ** 2 - m)
    anchor = match("merton", BASE_POINT, shared)
    assert j2 < BASE_POINT["sigma"] ** 2 and asked < lo and anchor.features["rho"] == lo
    assert len(anchor.breaches) == 1 and anchor.breaches[0].startswith(f"merton: the rule gives rho = {asked:.3g}, outside the valid range [{lo:.3g}, {hi:.3g}]")
    assert f"rho is set to {lo:.3g}" in anchor.breaches[0]
    d = derived("merton", anchor.features)
    assert d["return_correlation"] > BASE_POINT["rho"] and d["average_variance"] == pytest.approx(BASE_POINT["sigma"] ** 2)

    # a negative correlation of the shocks that three assets can have is a valid point of merton: no breach (the domain is another question)
    mild = match("merton", BASE_POINT, _with(ILLUSTRATIVE_PARAMETERS, merton={"lam": 0.5, "mu_j": -0.26, "sigma_j": 0.05}))
    assert mild.breaches == () and lo < mild.features["rho"] < 0.0
    assert derived("merton", mild.features)["return_correlation"] == pytest.approx(BASE_POINT["rho"])

    # regime: a gap the scenario cannot hold, on each side
    wide = _with(ILLUSTRATIVE_PARAMETERS, regime={**ILLUSTRATIVE_PARAMETERS.regime, "rho_gap": 0.6})
    anchor = match("regime", {**BASE_POINT, "rho": 0.9}, wide)
    assert anchor.features["rho_crisis"] == hi and anchor.features["rho"] == pytest.approx(0.9 - 0.6 * 0.5)
    assert len(anchor.breaches) == 1 and "rho_crisis = 1.2, outside" in anchor.breaches[0] and "rho_crisis is set to 1 " in anchor.breaches[0]
    assert derived("regime", anchor.features)["correlation"] < 0.9
    anchor = match("regime", {**BASE_POINT, "rho": -0.4}, wide)
    assert anchor.features["rho"] == lo and anchor.features["rho_crisis"] == pytest.approx(-0.4 + 0.6 * 0.5)
    assert len(anchor.breaches) == 1 and anchor.breaches[0].startswith("regime: the rule gives rho = -0.7, outside")
    both = match("regime", {**BASE_POINT, "rho": 0.25}, _with(ILLUSTRATIVE_PARAMETERS, regime={**ILLUSTRATIVE_PARAMETERS.regime, "rho_gap": 1.6}))
    assert (both.features["rho"], both.features["rho_crisis"]) == (lo, hi) and len(both.breaches) == 2  # one sentence per value moved

    # rounding dust at a limit is not a breach: the value is the limit
    exact = _with(ILLUSTRATIVE_PARAMETERS, regime={**ILLUSTRATIVE_PARAMETERS.regime, "rho_gap": 0.2 * (1.0 + 1e-15)})
    anchor = match("regime", {**BASE_POINT, "rho": 0.9}, exact)
    assert anchor.breaches == () and anchor.features["rho_crisis"] == hi
    over = _with(ILLUSTRATIVE_PARAMETERS, regime={**ILLUSTRATIVE_PARAMETERS.regime, "rho_gap": 0.2 + 100 * ROUNDING})
    assert len(match("regime", {**BASE_POINT, "rho": 0.9}, over).breaches) == 1

    # scenarios at the limits themselves are met exactly
    for rho in (lo, 0.0, hi):
        for name in ("bs", "cev"):
            anchor = match(name, {**BASE_POINT, "rho": rho}, ILLUSTRATIVE_PARAMETERS)
            assert anchor.breaches == () and anchor.features["rho"] == rho
    assert match("merton", {**BASE_POINT, "rho": hi}, ILLUSTRATIVE_PARAMETERS).features["rho"] == hi  # one underlying stays one underlying


def test_an_asset_correlation_below_zero_is_reported_and_the_leverage_dropped():
    # heston: a scenario of negatively correlated assets has no common market factor to carry the leverage
    anchor = match("heston", {**BASE_POINT, "rho": -0.2}, ILLUSTRATIVE_PARAMETERS)
    assert anchor.features["rho_sv"] == 0.0 and anchor.features["rho"] == 0.0 and anchor.features["vol0"] == BASE_POINT["sigma"]
    assert len(anchor.breaches) == 1 and anchor.breaches[0].startswith("heston: the rule gives the correlation of the asset Brownian motions c = -0.2, below zero")
    assert "c = 0 is used" in anchor.breaches[0]
    d = derived("heston", anchor.features)
    assert d["return_correlation"] == 0.0 and d["average_variance"] == pytest.approx(BASE_POINT["sigma"] ** 2)

    # bates: the shared squared mean jump is more than rho_BS s^2
    params = _with(ILLUSTRATIVE_PARAMETERS, bates={**ILLUSTRATIVE_PARAMETERS.bates, "lam": 0.3, "mu_j": -0.40, "sigma_j": 0.05})
    j2, m = _jump_terms(params.bates)
    assert j2 < BASE_POINT["sigma"] ** 2 < m / BASE_POINT["rho"]
    anchor = match("bates", BASE_POINT, params)
    assert anchor.features["rho_sv"] == 0.0 and anchor.features["rho"] == 0.0 and len(anchor.breaches) == 1 and "below zero" in anchor.breaches[0]
    d = derived("bates", anchor.features)
    assert d["correlation"] == 0.0 and d["return_correlation"] == pytest.approx(m / BASE_POINT["sigma"] ** 2) and d["return_correlation"] > BASE_POINT["rho"]
    assert match("bates", BASE_POINT, params, 0.45).breaches == ()  # at a higher level the jumps are a smaller part: the rule is met

    # rounding dust below zero is zero, not a breach
    dust = match("heston", {**BASE_POINT, "rho": -1e-15}, ILLUSTRATIVE_PARAMETERS)
    assert dust.breaches == () and dust.features["rho"] == 0.0 and dust.features["rho_sv"] == 0.0


def test_match_rejects_what_is_not_a_scenario_a_level_or_a_teacher():
    p = ILLUSTRATIVE_PARAMETERS
    with pytest.raises(ValueError, match="unknown teacher 'sabr'"):
        match("sabr", BASE_POINT, p)
    with pytest.raises(TypeError, match="ModelParameters"):
        match("merton", BASE_POINT, p.to_dict())
    for point, message in (
        ({k: v for k, v in BASE_POINT.items() if k != "div"}, r"missing \['div'\]"),
        ({**BASE_POINT, "vol0": 0.2}, r"unknown \['vol0'\]"),
        ({**BASE_POINT, "sigma": 0.0}, "volatility of a scenario is at least"),
        ({**BASE_POINT, "sigma": -0.25}, "volatility of a scenario is at least"),
        ({**BASE_POINT, "rho": -0.6}, r"correlation of a scenario lies in \[-0\.5, 1\]"),
        ({**BASE_POINT, "rho": 1.01}, "correlation of a scenario"),
        ({**BASE_POINT, "maturity": 4.5}, "whole number of years"),
        ({**BASE_POINT, "maturity": 0}, "whole number of years"),
        ({**BASE_POINT, "barrier": math.nan}, "finite numbers"),
        ({**BASE_POINT, "rate": "2 %"}, "holds numbers"),
        ({**BASE_POINT, "div": None}, "holds numbers"),
        ({**BASE_POINT, "rate": HUGE}, "finite numbers, got an integer beyond the range of a float for 'rate'"),  # not an OverflowError
        ({**BASE_POINT, "maturity": HUGE}, "finite numbers, got an integer beyond the range of a float for 'maturity'"),
        (list(BASE_POINT.values()), "a scenario is a mapping"),
    ):
        for name in ("bs", "regime"):
            with pytest.raises(ValueError, match=message):
                match(name, point, p)
    for level, message in ((0.0, "at least"), (-0.2, "at least"), (0.5 * VOLATILITY_FLOOR, "at least"), (math.nan, "finite"), (math.inf, "finite"), (HUGE, "a finite volatility, got an integer beyond"), ("high", "a level is a volatility")):
        for name in ("bs", "cev"):
            with pytest.raises(ValueError, match=message):
                match(name, BASE_POINT, p, level)
    # numbers of any type are taken, the maturity as a whole number, the level as a float
    anchor = match("bs", {"sigma": np.float64(0.2), "rho": 0, "rate": np.float32(0.0), "div": 0, "barrier": 0.5, "maturity": 4.0}, p, np.float32(0.25))
    assert anchor.features == {"sigma": 0.25, "rho": 0.0, "rate": 0.0, "div": 0.0, "barrier": 0.5, "maturity": 4} and type(anchor.features["maturity"]) is int
    assert type(anchor.features["sigma"]) is float


def test_feature_row_orders_the_columns_by_the_teacher():
    regime = get_teacher("regime")
    features = match("regime", BASE_POINT, ILLUSTRATIVE_PARAMETERS).features
    by_name = {f.name: f for f in regime.features}
    order = ("crisis_months", "rate", "rho_crisis", "sigma", "barrier", "crisis_share", "rho", "div", "vol_ratio", "maturity")
    shuffled = dataclasses.replace(regime, features=tuple(by_name[n] for n in order))
    row = feature_row(shuffled, features)
    assert row.shape == (shuffled.dim,) and row.dtype == float
    assert row.tolist() == [float(features[n]) for n in order]
    assert not np.array_equal(row, feature_row(regime, features))  # another column order, another row
    assert np.array_equal(row, feature_row(shuffled, dict(reversed(features.items()))))

    assert feature_row("bs", BASE_POINT).tolist() == [float(BASE_POINT[n]) for n in BS_FEATURES]  # a teacher given by its name
    assert np.array_equal(feature_row("bs", BASE_POINT), feature_row(BS, BASE_POINT))

    with pytest.raises(ValueError, match=r"missing \['vol_ratio'\]"):
        feature_row(shuffled, {k: v for k, v in features.items() if k != "vol_ratio"})
    with pytest.raises(ValueError, match=r"unknown \['beta'\]"):
        feature_row(shuffled, {**features, "beta": 0.5})
    with pytest.raises(ValueError, match="one value per feature"):
        feature_row(shuffled, {**features, "sigma": [0.2, 0.3]})
    with pytest.raises(ValueError, match="unknown teacher"):
        feature_row("sabr", features)


# Sample statistics


def test_smile_statistics_of_the_black_scholes_teacher_are_the_constant_volatility():
    sigma = BASE_POINT["sigma"]
    smile = smile_statistics("bs", BASE_POINT, QUICK_ANCHOR_PATHS, SAMPLE_SEED)
    assert tuple(smile) == SMILE_KEYS and all(type(v) is float for v in smile.values())
    for key in ("atm_vol", "barrier_vol"):
        assert smile[f"{key}_se"] > 0.0 and abs(smile[key] - sigma) <= N_SE * smile[f"{key}_se"], key
    # ln(S_T / F_T) = -sigma^2 T / 2 + sigma W_T: the Brownian part cancels inside every antithetic pair, the log-contract variance is exact
    assert smile["log_contract_variance"] == pytest.approx(sigma**2, rel=1e-12)
    assert 0.0 <= smile["log_contract_variance_se"] <= 1e-9 * sigma**2

    # common random numbers: the same arguments give the same numbers; the carry and the order of the features play no part
    assert smile_statistics("bs", dict(reversed(BASE_POINT.items())), QUICK_ANCHOR_PATHS, SAMPLE_SEED) == smile
    assert smile_statistics("bs", {**BASE_POINT, "rate": -0.01, "div": 0.05}, QUICK_ANCHOR_PATHS, SAMPLE_SEED) == smile
    other = smile_statistics("bs", BASE_POINT, QUICK_ANCHOR_PATHS, SAMPLE_SEED + 1)
    assert other["atm_vol"] != smile["atm_vol"] and abs(other["atm_vol"] - smile["atm_vol"]) <= N_SE * math.hypot(other["atm_vol_se"], smile["atm_vol_se"])
    # the barrier moves its own strike only, on the same paths; the maturity is that of the row
    low = smile_statistics("bs", {**BASE_POINT, "barrier": BARRIER_LOW}, QUICK_ANCHOR_PATHS, SAMPLE_SEED)
    assert low["barrier_vol"] != smile["barrier_vol"] and {k: v for k, v in low.items() if "barrier" not in k} == {k: v for k, v in smile.items() if "barrier" not in k}
    assert smile_statistics("bs", {**BASE_POINT, "barrier": 1.0}, QUICK_ANCHOR_PATHS, SAMPLE_SEED)["barrier_vol"] == smile["atm_vol"]  # the strike at the forward
    short = smile_statistics("bs", {**BASE_POINT, "maturity": MATURITY_SHORT}, QUICK_ANCHOR_PATHS, SAMPLE_SEED)
    assert short["atm_vol"] != smile["atm_vol"] and abs(short["atm_vol"] - sigma) <= N_SE * short["atm_vol_se"]

    # the three assets of a path are all used: independent (correlation zero) they are worth three samples, identical (correlation
    # one) a single one, so the standard error of a volatility falls by about the square root of three
    apart, together = (smile_statistics("bs", {**BASE_POINT, "rho": rho}, QUICK_ANCHOR_PATHS, SAMPLE_SEED) for rho in (0.0, 1.0))
    assert together["atm_vol_se"] / apart["atm_vol_se"] == pytest.approx(math.sqrt(N_ASSETS), rel=0.1)
    assert smile["atm_vol_se"] < together["atm_vol_se"]

    # several chunks: other random numbers than one chunk (the chunk is part of their layout), the same statistics within noise
    assert PATHS_PER_CHUNK >= QUICK_ANCHOR_PATHS  # the block of the quick modes is simulated in one chunk
    chunked = smile_statistics("bs", BASE_POINT, QUICK_ANCHOR_PATHS, SAMPLE_SEED, paths_per_chunk=QUICK_ANCHOR_PATHS // 8 + 6)  # a last chunk shorter than the others
    assert chunked != smile and smile_statistics("bs", BASE_POINT, QUICK_ANCHOR_PATHS, SAMPLE_SEED, paths_per_chunk=QUICK_ANCHOR_PATHS // 8 + 6) == chunked
    for key in ("atm_vol", "barrier_vol"):
        assert abs(chunked[key] - sigma) <= N_SE * chunked[f"{key}_se"] and chunked[f"{key}_se"] == pytest.approx(smile[f"{key}_se"], rel=0.1)
    assert chunked["log_contract_variance"] == pytest.approx(sigma**2, rel=1e-12)


def test_smile_statistics_have_none_where_there_is_no_implied_volatility_and_reject_malformed_arguments():
    # a strike no path of a small sample reaches: no price, no implied volatility, and strict JSON all the same
    quiet = {**BASE_POINT, "sigma": 0.05, "barrier": 0.40, "maturity": 2}
    smile = smile_statistics("bs", quiet, 64, SAMPLE_SEED)
    assert smile["barrier_vol"] is None and smile["barrier_vol_se"] is None and smile["atm_vol"] > 0.0
    assert json.loads(json.dumps(smile, allow_nan=False)) == smile

    sizes = ((QUICK_ANCHOR_PATHS + 1, ValueError, "even"), (2, ValueError, f"at least {MIN_PATHS}"), (4, ValueError, f"at least {MIN_PATHS}"), (MIN_PATHS - 2, ValueError, f"at least {MIN_PATHS}"))
    for n_paths, error, message in (*sizes, (1000.0, TypeError, "integer"), ("many", TypeError, "integer")):
        with pytest.raises(error, match=message):
            smile_statistics("bs", BASE_POINT, n_paths, SAMPLE_SEED)
    with pytest.raises(TypeError, match="integer"):
        smile_statistics("bs", BASE_POINT, 64, 1.5)  # seeds are whole numbers
    with pytest.raises(ValueError, match="paths_per_chunk"):
        smile_statistics("bs", BASE_POINT, 64, SAMPLE_SEED, paths_per_chunk=1)
    with pytest.raises(ValueError, match="unknown teacher"):
        smile_statistics("sabr", BASE_POINT, 64, SAMPLE_SEED)
    with pytest.raises(ValueError, match=r"missing \['beta'\]"):
        smile_statistics("cev", BASE_POINT, 64, SAMPLE_SEED)  # the features of another teacher
    with pytest.raises(ValueError, match="lack 'barrier'"):
        smile_statistics("bs", {k: v for k, v in BASE_POINT.items() if k != "barrier"}, 64, SAMPLE_SEED)
    with pytest.raises(ValueError, match="whole number of years"):
        smile_statistics("bs", {**BASE_POINT, "maturity": 2.5}, 64, SAMPLE_SEED)
    with pytest.raises(ValueError, match="positive fraction of the forward"):
        smile_statistics("bs", {**BASE_POINT, "barrier": 0.0}, 64, SAMPLE_SEED)
    with pytest.raises(ValueError, match="one finite value per feature"):
        smile_statistics("bs", {**BASE_POINT, "sigma": [0.2, 0.3]}, 64, SAMPLE_SEED)


@pytest.mark.parametrize("name", ["bs", "merton", "regime"])
def test_standard_errors_of_the_smile_statistics_match_the_spread_over_independent_samples(name):
    """The reported standard errors against the standard deviation of the statistics over samples of other seeds.

    At a correlation of 0.9 the assets of a path are far from independent, and the merton jump counts and the regime chain are shared by the two paths of an
    antithetic pair: a standard error that took them as independent would miss by more than the tolerance. For bs the control variate removes about half of the
    standard error of a volatility. A standard deviation estimated on `DISPERSION_SEEDS` samples has a spread of about 9 %: the tolerance is three times that.
    """
    features = match(name, {**BASE_POINT, "rho": 0.9}, ILLUSTRATIVE_PARAMETERS).features
    samples = [smile_statistics(name, features, DISPERSION_PATHS, SAMPLE_SEED + i) for i in range(DISPERSION_SEEDS)]
    for key in ("atm_vol", "barrier_vol", "log_contract_variance")[: 2 if name == "bs" else 3]:  # bs: the log-contract variance has no noise
        values, errors = np.array([s[key] for s in samples]), np.array([s[f"{key}_se"] for s in samples])
        assert values.std(ddof=1) == pytest.approx(math.sqrt(np.mean(errors**2)), rel=0.27), key


def test_standard_errors_of_the_smallest_sample_are_positive_and_understate_by_a_bounded_amount():
    """The standard errors are asymptotic: at `MIN_PATHS`, the smallest sample accepted, they still have the right order of magnitude.

    Below `MIN_PATHS` a sample is refused: with two antithetic pairs the regression on the control variate goes through both points and every standard error is zero.
    At `MIN_PATHS` the spread of a volatility over independent samples is above the reported standard errors, since the error of the estimated regression coefficient is left out; the allowance is a factor 1.5.
    """
    samples = [smile_statistics("bs", BASE_POINT, MIN_PATHS, SAMPLE_SEED + i) for i in range(SMALLEST_SAMPLE_SEEDS)]
    for key in ("atm_vol", "barrier_vol"):
        values, errors = np.array([s[key] for s in samples]), np.array([s[f"{key}_se"] for s in samples])
        assert np.all(errors > 0.0), key  # positive: no zero from a regression without residual
        ratio = values.std(ddof=1) / math.sqrt(np.mean(errors**2))
        assert 0.9 < ratio < 1.5, (key, ratio)

    # a level solved on the smallest sample has a standard error; on a smaller one nothing is solved
    for name in ("heston", "regime"):
        solve = solve_level(name, BASE_POINT, ILLUSTRATIVE_PARAMETERS, "atm", n_paths=MIN_PATHS, seed=3)
        assert solve.breaches == () and solve.evaluations > 0 and solve.level_se is not None and solve.level_se > 0.0, name
        for n_paths in (4, MIN_PATHS - 2):
            with pytest.raises(ValueError, match=f"at least {MIN_PATHS}"):
                solve_level(name, BASE_POINT, ILLUSTRATIVE_PARAMETERS, "atm", n_paths=n_paths, seed=3)


# Sample statistics: the realised correlation


def _cev_realised(features: dict, n_paths: int, seed: int | torch.Generator, antithetic: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The log-Euler scheme of the cev teacher written out step by step, on the normals `cev.sample_assets` draws from the same seed.
    Returns per path the realised variance (sum of sigma_a^2 dt, mean of the three assets), the realised covariance (rho times the sum of sigma_a sigma_b dt, mean of the three pairs)
    and ln(S_a(T) / F(T)), shape (3, n_paths). Antithetic: the second half of the paths uses the opposite normals. seed: a seed, or a generator drawn on from where it stands.
    """
    cev = import_module("autocall.surrogate.teachers.cev")
    steps = cev.CEV_STEPS_PER_YEAR * int(features["maturity"])
    dt = 1.0 / cev.CEV_STEPS_PER_YEAR
    generator = seed if isinstance(seed, torch.Generator) else torch.Generator().manual_seed(seed)
    rho = torch.tensor([[features["rho"]]], dtype=torch.float64)
    x = np.zeros((N_ASSETS, n_paths))
    variance, covariance = np.zeros(n_paths), np.zeros(n_paths)
    for _ in range(steps):
        e = equicorrelate(torch.randn((N_ASSETS, 1, n_paths // 2 if antithetic else n_paths), generator=generator, dtype=torch.float64), rho)[:, 0].numpy()
        if antithetic:
            e = np.concatenate([e, -e], axis=1)
        vol = cev.local_vol(x, features["sigma"], features["beta"])
        variance += (vol**2).mean(axis=0) * dt
        covariance += features["rho"] * (vol[0] * vol[1] + vol[0] * vol[2] + vol[1] * vol[2]) / 3.0 * dt
        x += vol * math.sqrt(dt) * e - 0.5 * vol**2 * dt
    return variance, covariance, x


def test_realised_correlation_of_cev_is_the_ratio_of_the_mean_step_sums_of_its_scheme():
    """`realised_correlation` from its definition, on the scheme written out step by step with the normals of the sampler: one chunk, then several."""
    point = {**BASE_POINT, "maturity": MATURITY_SHORT}
    f = match("cev", point, ILLUSTRATIVE_PARAMETERS, 0.21, 0.57).features
    n, half = TINY_PATHS, TINY_PATHS // 2
    value, se = realised_correlation("cev", f, n, SAMPLE_SEED)
    assert type(value) is float and type(se) is float
    variance, covariance, _ = _cev_realised(f, n, SAMPLE_SEED, antithetic=True)
    pairs_v, pairs_c = (0.5 * (part[:half] + part[half:]) for part in (variance, covariance))  # the antithetic pair is the independent unit
    ratio = pairs_c.mean() / pairs_v.mean()  # expected realised covariance over expected realised variance
    assert value == pytest.approx(ratio, rel=1e-11)
    assert se == pytest.approx((pairs_c - ratio * pairs_v).std(ddof=1) / math.sqrt(half) / pairs_v.mean(), rel=1e-8)  # delta method for a ratio of means
    assert 0.0 < value < f["rho"] and f["rho"] - value > 10 * se  # below the correlation of the Brownian motions, by many standard errors
    # a standard error that took the paths as the independent units would be another number: the two paths of a pair are not independent
    assert se != pytest.approx((covariance - ratio * variance).std(ddof=1) / math.sqrt(n) / variance.mean(), rel=0.05)

    # common random numbers: the same arguments give the same numbers; the order of the features, the carry and the barrier play no part
    assert realised_correlation("cev", dict(reversed(f.items())), n, SAMPLE_SEED) == (value, se)
    assert realised_correlation("cev", {**f, "rate": -0.01, "div": 0.05, "barrier": BARRIER_LOW}, n, SAMPLE_SEED) == (value, se)
    other, other_se = realised_correlation("cev", f, n, SAMPLE_SEED + 1)
    assert other != value and abs(other - value) <= N_SE * math.hypot(se, other_se)
    # several chunks, the layout of a full run: each chunk draws its own paths from one generator, and the antithetic pairs of all the chunks make one
    # sample. The scheme written out chunk by chunk, the last chunk shorter than the others
    chunk = n // 8 + 6
    sizes = [chunk // 2] * (half // (chunk // 2)) + [half % (chunk // 2)]  # antithetic pairs of each chunk
    assert len(sizes) == 8 and 0 < sizes[-1] < sizes[0] and sum(sizes) == half and n < PATHS_PER_CHUNK  # eight chunks here, one by default at this size
    generator = torch.Generator().manual_seed(SAMPLE_SEED)
    chunks = [_cev_realised(f, 2 * m, generator, antithetic=True)[:2] for m in sizes]
    chunks_v, chunks_c = (np.concatenate([0.5 * (parts[k][:m] + parts[k][m:]) for parts, m in zip(chunks, sizes)]) for k in (0, 1))
    chunks_ratio = chunks_c.mean() / chunks_v.mean()
    chunked = realised_correlation("cev", f, n, SAMPLE_SEED, paths_per_chunk=chunk)
    assert chunked[0] == pytest.approx(chunks_ratio, rel=1e-11)
    assert chunked[1] == pytest.approx((chunks_c - chunks_ratio * chunks_v).std(ddof=1) / math.sqrt(half) / chunks_v.mean(), rel=1e-8)
    # other random numbers than one chunk (the chunk is part of their layout), the same statistic within noise
    assert chunked != (value, se) and realised_correlation("cev", f, n, SAMPLE_SEED, paths_per_chunk=chunk) == chunked
    assert abs(chunked[0] - value) <= N_SE * math.hypot(se, chunked[1]) and chunked[1] == pytest.approx(se, rel=0.2)
    # the maturity is that of the row, and the realised correlation falls with it: the paths have more time to part
    longer, longer_se = realised_correlation("cev", {**f, "maturity": MATURITY_LONG}, n, SAMPLE_SEED)
    assert value - longer > N_SE * math.hypot(se, longer_se)

    # the denominator is the realised variance the "variance" rule equalises: over T, the log-contract variance of the smile
    smile = smile_statistics("cev", f, n, SAMPLE_SEED + 2)
    mean_variance, variance_se = mc_estimate(pairs_v)
    assert abs(mean_variance / f["maturity"] - smile["log_contract_variance"]) <= N_SE * math.hypot(variance_se / f["maturity"], smile["log_contract_variance_se"])


def test_realised_correlation_is_a_closed_form_for_five_teachers_and_the_shock_correlation_itself_when_the_volatilities_never_differ(monkeypatch):
    p = ILLUSTRATIVE_PARAMETERS
    # cev at the elasticity one is Black-Scholes: the three volatilities are sigma on every path, the realised correlation is rho itself, of either sign
    flat = _with(p, cev={"beta": 1.0})
    for rho in (0.5, -0.3, CORRELATION_LIMITS[0], 0.0, 1.0):
        value, se = realised_correlation("cev", match("cev", {**BASE_POINT, "rho": rho, "maturity": 2}, flat).features, MIN_PATHS, 3)
        assert value == pytest.approx(rho, abs=1e-12) and 0.0 <= se <= 1e-12, rho
    # with a skew: still the shock correlation at one (one underlying) and at zero (no covariance at all)
    for rho in (1.0, 0.0):
        value, se = realised_correlation("cev", match("cev", {**BASE_POINT, "maturity": 2}, p, None, rho).features, MIN_PATHS, 3)
        assert value == pytest.approx(rho, abs=1e-12) and 0.0 <= se <= 1e-12, rho

    for arguments, error, message in (
        (("sabr", BASE_POINT, MIN_PATHS, 1), ValueError, "unknown teacher 'sabr'"),
        (("cev", BASE_POINT, MIN_PATHS, 1), ValueError, r"missing \['beta'\]"),  # the features of another teacher
        (("cev", match("cev", BASE_POINT, p).features, MIN_PATHS + 1, 1), ValueError, "even"),
        (("cev", match("cev", BASE_POINT, p).features, MIN_PATHS - 2, 1), ValueError, f"at least {MIN_PATHS}"),
        (("cev", match("cev", BASE_POINT, p).features, 1000.0, 1), TypeError, "integer"),
        (("cev", match("cev", BASE_POINT, p).features, MIN_PATHS, 1.5), TypeError, "integer"),
        (("cev", {**match("cev", BASE_POINT, p).features, "maturity": 2.5}, MIN_PATHS, 1), ValueError, "whole number of years"),
        (("cev", {**match("cev", BASE_POINT, p).features, "sigma": math.nan}, MIN_PATHS, 1), ValueError, "one finite value per feature"),
        (("bs", BASE_POINT, MIN_PATHS - 2, 1), ValueError, f"at least {MIN_PATHS}"),  # a closed form checks its sizes all the same
        (("merton", BASE_POINT, MIN_PATHS, 1), ValueError, "merton: the features lack"),
    ):
        with pytest.raises(error, match=message):
            realised_correlation(*arguments)
    with pytest.raises(ValueError, match="paths_per_chunk"):
        realised_correlation("cev", match("cev", BASE_POINT, p).features, MIN_PATHS, 1, paths_per_chunk=1)

    # the five other teachers: the return_correlation of `derived`, standard error zero, and nothing is sampled
    def no_sampling(*args, **kwargs):
        raise AssertionError("a closed form samples nothing")

    monkeypatch.setattr(anchors, "_sampled_row", no_sampling)
    for params in (p, OTHER_PARAMETERS):
        for name in CLOSED_CORRELATION:
            for point in (BASE_POINT, {**BASE_POINT, "rho": 0.9, "sigma": 0.4, "maturity": 7}):
                anchor = match(name, point, params)
                value, se = realised_correlation(name, anchor.features, MIN_PATHS, 1)
                assert (value, se) == (derived(name, anchor.features)["return_correlation"], 0.0) and type(value) is float and type(se) is float
                assert anchor.breaches != () or value == pytest.approx(point["rho"], abs=1e-12)  # what the maps equalise
    with pytest.raises(AssertionError, match="samples nothing"):  # the guard raises when sampling happens: cev goes through the sampler
        realised_correlation("cev", match("cev", BASE_POINT, p).features, MIN_PATHS, 1)


def test_realised_correlation_refuses_step_sums_that_are_no_sample(monkeypatch):
    """What the module of the teacher returns is checked before a ratio is taken of it: two parts, each one row of the paths asked, finite sums, a positive variance."""
    cev = import_module("autocall.surrogate.teachers.cev")
    f = match("cev", {**BASE_POINT, "maturity": 2}, ILLUSTRATIVE_PARAMETERS).features
    genuine = cev.realised_moments
    expected = realised_correlation("cev", f, MIN_PATHS, 3)

    def returning(edit):
        """`cev.realised_moments` with `edit` applied to copies of the two parts it returns."""

        def realised_moments(*args, **kwargs):
            variance, covariance = genuine(*args, **kwargs)
            return edit(variance.clone(), covariance.clone())

        return realised_moments

    def spoiled(part: torch.Tensor, value: float) -> torch.Tensor:
        part[0, 5] = value  # one path of the sample
        return part

    monkeypatch.setattr(cev, "realised_moments", returning(lambda v, c: (v, c)))
    assert realised_correlation("cev", f, MIN_PATHS, 3) == expected  # the statistic goes through the patched function, which by itself changes nothing

    not_finite = "teacher 'cev': non-finite realised moments, or a realised variance that is not positive, at the feature row"
    wrong_shape = rf"teacher 'cev': realised_moments must return the variance and the covariance, each of shape \(1, {MIN_PATHS}\)"
    for label, edit, error, message in (
        ("a variance that is not a number on one path", lambda v, c: (spoiled(v, math.nan), c), FloatingPointError, not_finite),
        ("an infinite variance on one path", lambda v, c: (spoiled(v, math.inf), c), FloatingPointError, not_finite),
        ("a covariance that is not a number on one path", lambda v, c: (v, spoiled(c, math.nan)), FloatingPointError, not_finite),
        ("no variance at all", lambda v, c: (0.0 * v, 0.0 * c), FloatingPointError, not_finite),  # a ratio of zeros is no correlation
        ("a negative variance", lambda v, c: (-v, c), FloatingPointError, not_finite),
        ("two paths short", lambda v, c: (v[:, :-2], c[:, :-2]), ValueError, wrong_shape),
        ("the covariance alone two paths short", lambda v, c: (v, c[:, :-2]), ValueError, wrong_shape),
        ("no row", lambda v, c: (v[0], c[0]), ValueError, wrong_shape),
        ("two rows", lambda v, c: (torch.cat([v, v]), torch.cat([c, c])), ValueError, wrong_shape),
        ("the variance alone", lambda v, c: (v,), ValueError, wrong_shape),
        ("three parts", lambda v, c: (v, c, v), ValueError, wrong_shape),
    ):
        monkeypatch.setattr(cev, "realised_moments", returning(edit))
        with pytest.raises(error, match=message):
            realised_correlation("cev", f, MIN_PATHS, 3)
            pytest.fail(f"a statistic was returned for {label}")


def test_standard_error_of_the_realised_correlation_matches_the_spread_over_independent_samples():
    """The reported standard error against the standard deviation of the statistic over samples of other seeds.

    A ratio of two means on antithetic pairs: a standard error that ignored the covariance of numerator and denominator, or took the paths of a pair as independent,
    would miss by more than the tolerance. A standard deviation estimated on `DISPERSION_SEEDS` samples has a spread of about 9 %: the tolerance is three times that.
    """
    f = match("cev", {**BASE_POINT, "maturity": 2}, ILLUSTRATIVE_PARAMETERS, 0.22, 0.56).features
    samples = np.array([realised_correlation("cev", f, TINY_PATHS, SAMPLE_SEED + i) for i in range(DISPERSION_SEEDS)])
    values, errors = samples[:, 0], samples[:, 1]
    assert np.all(errors > 0.0) and values.std(ddof=1) == pytest.approx(math.sqrt(np.mean(errors**2)), rel=0.27)
    assert abs(values.mean() - values[0]) <= N_SE * errors[0]


# Root finder of the level solves


def _recorded(function):
    """`function` with the list of the levels it was called at."""
    calls = []

    def statistic(level):
        calls.append(level)
        return function(level)

    return statistic, calls


def test_find_level_solves_a_rising_statistic_inside_its_bracket():
    target, lo, hi = 0.25, 0.125, 0.5
    cases = (
        ("proportional", lambda s: 0.93 * s, 0.25 / 0.93, lambda s: 0.93),
        ("jumps_added", lambda s: math.sqrt(s * s + 0.02), math.sqrt(0.0625 - 0.02), lambda s: s / math.sqrt(s * s + 0.02)),  # solution below the start
        ("jumps_removed", lambda s: math.sqrt(max(s * s - 0.03, 0.0)), math.sqrt(0.0625 + 0.03), lambda s: s / math.sqrt(s * s - 0.03)),  # flat near lo, solution above
        ("convex", lambda s: 4.5 * s**2.5, (0.25 / 4.5) ** 0.4, lambda s: 11.25 * s**1.5),  # elasticity above two: the first step overshoots
        ("slow", lambda s: 0.20 + 0.2 * (s - 0.25) + 0.02, 0.40, lambda s: 0.2),  # elasticity below the power of the first step: the end of the bracket closes it
    )
    for label, function, root, slope in cases:
        statistic, calls = _recorded(function)
        found = find_level(statistic, target, 0.25, lo, hi)
        assert isinstance(found, LevelSearch) and found.met, label
        assert abs(found.level - root) <= LEVEL_XTOL and abs(found.gap) <= 2.0 * LEVEL_XTOL * slope(root), label
        assert found.gap == function(found.level) - target
        assert found.slope == pytest.approx(slope(root), rel=1e-5), label
        assert found.evaluations == len(calls) == len(set(calls)) <= 12, label
        assert calls[0] == 0.25 and all(lo <= s <= hi for s in calls), label  # from the start, never outside the bracket
    statistic, calls = _recorded(lambda s: 0.93 * s)
    assert find_level(statistic, target, 0.25, lo, hi).evaluations <= 5  # a proportional statistic: start, step, and the root finder ends at once


def test_find_level_reads_the_slope_on_the_last_bracket_or_takes_one_more_evaluation():
    # the start is the solution: nothing else was evaluated, so one more level gives the slope
    statistic, calls = _recorded(lambda s: 1.5 * s - 0.125)
    found = find_level(statistic, 0.25, 0.25, 0.125, 0.5)
    assert found.met and found.level == 0.25 and found.gap == 0.0 and found.evaluations == 2
    assert calls == [0.25, 0.25 * (1.0 + SLOPE_STEP)] and found.slope == pytest.approx(1.5, rel=1e-9)
    found = find_level(lambda s: 1.5 * s - 0.5, 0.25, 0.5, 0.125, 0.5)  # at the top of the bracket the extra level is below
    assert found.met and found.level == 0.5 and found.slope == pytest.approx(1.5, rel=1e-9)

    # otherwise the slope is a difference with a level the root finder evaluated: no farther than its tolerance, no nearer than the rounding allows
    statistic, calls = _recorded(lambda s: math.sqrt(s * s + 0.02))
    found = find_level(statistic, 0.25, 0.25, 0.125, 0.5)
    nearest = min(abs(s - found.level) for s in calls if s != found.level)
    assert SLOPE_MIN_STEP <= nearest <= LEVEL_XTOL
    assert found.slope == pytest.approx(found.level / 0.25, rel=1e-5)


def test_find_level_finds_a_falling_statistic_and_reports_a_statistic_that_never_crosses():
    # a statistic that falls with the level: the search goes the wrong way first, then finds the crossing on the other side
    statistic, calls = _recorded(lambda s: 0.5 - s + 0.03)
    found = find_level(statistic, 0.25, 0.25, 0.125, 0.5)
    assert found.met and abs(found.level - 0.28) <= LEVEL_XTOL and found.slope == pytest.approx(-1.0, rel=1e-5)
    assert set(calls[:4]) >= {0.25, 0.125, 0.5} and all(0.125 <= s <= 0.5 for s in calls)

    # never crossing: both ends are evaluated and the nearer one is returned, with no slope
    for function, end, side in (
        (lambda s: 0.3 * s, 0.5, -1.0),  # below the target up to the top
        (lambda s: 0.4 + s, 0.125, 1.0),  # above it down to the bottom
        (lambda s: 0.30 + 0.0 * s, 0.125, 1.0),  # flat: no end is nearer than the other, the side the search went to is kept
        (lambda s: 0.26 + (s - 0.25) ** 2, 0.125, 1.0),  # not monotone, never crossing: the nearer end, not the nearest level tried
        (lambda s: 0.26 + 0.5 * (0.5 - s), 0.5, 1.0),  # falling and never crossing: the nearer end is not on the side the search went to
    ):
        statistic, calls = _recorded(function)
        found = find_level(statistic, 0.25, 0.25, 0.125, 0.5)
        assert not found.met and found.level == end and found.slope is None
        assert found.gap == function(end) - 0.25 and math.copysign(1.0, found.gap) == side
        assert found.evaluations == len(calls) == len(set(calls)) and {0.125, 0.25, 0.5} <= set(calls) and len(calls) <= 4

    with pytest.raises(ValueError, match="not a finite number at the level"):
        find_level(lambda s: math.nan, 0.25, 0.25, 0.125, 0.5)
    for arguments in ((0.25, 0.25, 0.3, 0.5), (0.25, 0.6, 0.125, 0.5), (0.25, 0.25, 0.0, 0.5), (-0.25, 0.25, 0.125, 0.5), (0.25, 0.25, 0.125, math.inf)):
        with pytest.raises(ValueError, match="find_level needs"):
            find_level(lambda s: s, *arguments)


# Root finder of the shock correlation solves


def test_find_shock_correlation_solves_a_statistic_short_of_its_target_inside_the_bracket():
    def cases(t: float):
        """(label, statistic, its solution for the target t, its slope there)."""
        closing = -2.0 + math.sqrt(4.0 + 5.0 * t)
        return (
            ("proportional", lambda r: 0.88 * r, t / 0.88, 0.88),  # the volatilities differ as much whatever the correlation
            ("closing", lambda r: r * (0.8 + 0.2 * r), closing, 0.8 + 0.4 * closing),  # they differ less as the assets move together, and not at all at one
            ("cubic", lambda r: r**3, t ** (1.0 / 3.0), 3.0 * t ** (2.0 / 3.0)),  # far below the target at the start: the first step is the top of the bracket
            ("slow", lambda r: t - 0.02 + 0.3 * (r - t), t + 0.02 / 0.3, 0.3),  # the first step falls short of the solution: the top of the bracket closes it
        )

    for target in (0.5, 0.3):
        for label, function, expected, rise in cases(target):
            statistic, calls = _recorded(function)
            found = find_shock_correlation(statistic, target)
            assert isinstance(found, LevelSearch) and found.met, (label, target)
            # the search stops on a value whose statistic is within the tolerance of the target, or on a bracket that narrow
            assert abs(found.gap) <= 2.0 * CORRELATION_XTOL * max(1.0, rise) and abs(found.level - expected) <= 2.0 * CORRELATION_XTOL * max(1.0, 1.0 / rise), (label, target)
            assert found.gap == function(found.level) - target  # the gap as it is, not rounded to zero
            assert found.slope == pytest.approx(rise, rel=1e-3), (label, target)
            assert found.evaluations == len(calls) == len(set(calls)) <= 10, (label, target)
            assert calls[0] == target and all(target <= r <= 1.0 for r in calls), (label, target)  # from rho_BS, never outside the bracket
    statistic, calls = _recorded(lambda r: 0.88 * r)
    assert find_shock_correlation(statistic, 0.5).evaluations <= 4  # a proportional statistic: start, step, and the root finder ends at once
    assert calls[1] == pytest.approx(0.5 * (1.0 / 0.88) ** 1.5, rel=1e-12)  # the first step: beyond the solution of a proportional statistic
    # an upper end below one is respected
    statistic, calls = _recorded(lambda r: 0.88 * r)
    found = find_shock_correlation(statistic, 0.5, 0.6)
    assert found.met and abs(found.level - 0.5 / 0.88) <= 2.0 * CORRELATION_XTOL and max(calls) <= 0.6


def test_find_shock_correlation_takes_the_start_when_the_statistic_is_the_shock_correlation_itself():
    """Elasticity one: the realised correlation is the shock correlation, up to a rounding of either sign. No search, whatever the sign of rho_BS."""
    for target in (0.5, 0.02, -0.3, CORRELATION_LIMITS[0]):
        for dust in (0.0, 3e-16, -3e-16):
            statistic, calls = _recorded(lambda r, dust=dust: r * (1.0 + dust))
            found = find_shock_correlation(statistic, target)
            assert found.met and found.level == target and found.evaluations == 2 and abs(found.gap) <= 1e-15, (target, dust)
            assert calls == [target, target + CORRELATION_SLOPE_STEP] and found.slope == pytest.approx(1.0, rel=1e-9)  # one more value, inside the bracket, for the slope
    # within the tolerance is on the target: a statistic that close at the start is a solution, one farther is not
    near = find_shock_correlation(lambda r: r - 0.5 * CORRELATION_XTOL, 0.5)
    assert near.met and near.level == 0.5 and near.gap == pytest.approx(-0.5 * CORRELATION_XTOL, rel=1e-6)
    far = find_shock_correlation(lambda r: r - 20.0 * CORRELATION_XTOL, 0.5)
    assert far.met and far.level > 0.5 and abs(far.level - (0.5 + 20.0 * CORRELATION_XTOL)) <= 2.0 * CORRELATION_XTOL
    # a bracket narrower than the step of the slope: the extra value is its upper end, never beyond
    statistic, calls = _recorded(lambda r: r)
    found = find_shock_correlation(statistic, 1.0 - 0.25 * CORRELATION_SLOPE_STEP)
    assert found.met and calls == [1.0 - 0.25 * CORRELATION_SLOPE_STEP, 1.0] and found.slope == pytest.approx(1.0, rel=1e-9)
    # a solution at the top of the bracket is a solution
    found = find_shock_correlation(lambda r: 0.2 + 0.3 * r**8, 0.5)
    assert found.met and found.level == 1.0 and found.gap == pytest.approx(0.0, abs=1e-15) and found.slope == pytest.approx(0.6 * (1.0 - 0.5**8), rel=1e-12)


def test_find_shock_correlation_reports_a_statistic_that_never_crosses():
    for function, target, end, side, evaluated in (
        (lambda r: 0.9 * r, -0.3, -0.3, 1.0, [-0.3, 1.0]),  # a negative rho_BS: rho times a ratio below one is above it over the whole bracket, nearest at the bottom
        (lambda r: 0.9 * r + 0.2, 0.5, 0.5, 1.0, [0.5, 1.0]),  # above a positive target from the start
        (lambda r: 0.4 * r, 0.5, 1.0, -1.0, [0.5, 1.0]),  # below it up to the top, where it is nearest: the first step is the top itself
        (lambda r: min(0.8 * r, 0.47), 0.5, 1.0, -1.0, [0.5, 0.5 * 1.25**1.5, 1.0]),  # below at the first step and at the top
        (lambda r: 0.3 + 0.0 * r, 0.5, 0.5, -1.0, [0.5, 1.0]),  # flat: no end is nearer than the other, the start is kept
    ):
        statistic, calls = _recorded(function)
        found = find_shock_correlation(statistic, target)
        assert not found.met and found.level == end and found.slope is None
        assert found.gap == function(end) - target and math.copysign(1.0, found.gap) == side
        assert found.evaluations == len(calls) and calls == pytest.approx(evaluated, rel=1e-12)

    with pytest.raises(ValueError, match="not a finite number at the shock correlation"):
        find_shock_correlation(lambda r: math.nan, 0.5)
    for arguments in ((1.0,), (0.5, 0.5), (0.5, 0.4), (0.5, 1.1), (-0.6,), (math.nan,), (0.5, math.inf)):
        with pytest.raises(ValueError, match="find_shock_correlation needs"):
            find_shock_correlation(lambda r: r, *arguments)
    assert inspect.signature(find_shock_correlation).parameters["hi"].default == CORRELATION_LIMITS[1] == CORRELATION_BRACKET[1]


# Block of the metrics


@pytest.fixture(scope="module")
def block() -> dict:
    """The anchors of the six teachers on the six scenarios under both rules, illustrative parameters, `BLOCK_PATHS` paths per evaluation."""
    return build_anchors(ILLUSTRATIVE_PARAMETERS, n_paths=BLOCK_PATHS)


def _entries(block: dict):
    """(rule, scenario, teacher name, entry) over the whole block."""
    for rule in RULE_NAMES:
        for scenario in block[SCENARIO_KEYS[rule]]:
            for name, entry in scenario["teachers"].items():
                yield rule, scenario, name, entry


def _shock(entry: dict) -> float | None:
    """The shock correlation of an entry of the block, as `match` and `solve_level` take it: None for a teacher whose correlation is a closed form."""
    solve = entry["correlation_solve"]
    return None if solve is None else solve["shock_correlation"]


def _statistic(rule: str, smile: dict) -> tuple[float, float]:
    """(statistic the rule solves, its standard error), in volatility units, from a smile."""
    if rule == "atm":
        return smile["atm_vol"], smile["atm_vol_se"]
    root = math.sqrt(smile["log_contract_variance"])
    return root, smile["log_contract_variance_se"] / (2.0 * root)


def test_block_of_build_anchors_is_json_ready_and_reads_back(block):
    text = json.dumps(block, allow_nan=False)  # plain types, no NaN
    assert json.loads(text) == block
    assert list(block) == ["matching_rules", "rules", "parameters", "parameters_are_illustrative", "monte_carlo", "scenarios", "scenarios_atm"]
    assert block["matching_rules"] == list(MATCHING_RULES) and block["rules"] == dict(RULES) and block["parameters"] == ILLUSTRATIVE_PARAMETERS.to_dict()
    assert block["parameters_are_illustrative"] is True
    assert block["monte_carlo"] == {
        "paths": BLOCK_PATHS,
        "seed": ANCHOR_SEED,
        "seeds": {name: ANCHOR_SEED + i for i, name in enumerate(TEACHER_NAMES)},
        "device": "cpu",
        "dtype": "float64",
        "antithetic": True,
        "paths_per_chunk": PATHS_PER_CHUNK,
        "level_bracket": list(LEVEL_BRACKET),
        "level_tolerance": LEVEL_XTOL,
        "correlation_seeds": {"cev": ANCHOR_SEED + CORRELATION_SEED_OFFSET + TEACHER_NAMES.index("cev")},  # one per teacher that solves its correlation
        "correlation_bracket": ["rho_bs", 1.0],  # from the correlation of the scenario, named, to one
        "correlation_tolerance": CORRELATION_XTOL,
    }
    assert list(block["monte_carlo"])[-3:] == ["correlation_seeds", "correlation_bracket", "correlation_tolerance"] and list(CORRELATION_BRACKET) == block["monte_carlo"]["correlation_bracket"]
    assert not set(block["monte_carlo"]["correlation_seeds"].values()) & set(block["monte_carlo"]["seeds"].values())  # a seed of its own: no level is solved on it
    assert tuple(SCENARIO_KEYS[rule] for rule in RULE_NAMES) == ("scenarios", "scenarios_atm")
    for first, second in zip(block["scenarios"], block["scenarios_atm"]):  # the two lists share no object: editing one leaves the other alone
        assert first["bs"] == second["bs"] and first["bs"] is not second["bs"]
        assert all(first["teachers"][name] is not second["teachers"][name] and first["teachers"][name]["smile"] is not second["teachers"][name]["smile"] for name in TEACHER_NAMES)
    solves = [entry["correlation_solve"] for _, _, name, entry in _entries(block) if name == "cev"]
    assert len({id(solve) for solve in solves}) == len(solves) == len(RULE_NAMES) * len(SCENARIOS)  # nor do the entries that share a solve

    for rule in RULE_NAMES:
        scenarios = block[SCENARIO_KEYS[rule]]
        assert [s["name"] for s in scenarios] == [name for name, _ in SCENARIOS]
        for scenario, (_, point) in zip(scenarios, SCENARIOS):
            assert list(scenario) == ["name", "bs", "teachers"]
            assert scenario["bs"] == point and scenario["bs"] is not point and type(scenario["bs"]["maturity"]) is int
            assert tuple(scenario["teachers"]) == TEACHER_NAMES
            for name, entry in scenario["teachers"].items():
                teacher = get_teacher(name)
                assert list(entry) == ["features", "breaches", "inside_domain", "outside_domain", "derived", "level", "level_se", "level_evaluations", "smile", "correlation_solve"]
                solve = entry["correlation_solve"]
                assert (solve is None) is has_closed_form_correlation(name) is (name != "cev")  # null exactly where the correlation is a closed form
                anchor = match(name, point, ILLUSTRATIVE_PARAMETERS, entry["level"], _shock(entry))
                assert entry["features"] == anchor.features and tuple(entry["features"]) == teacher.names  # g(level, shock correlation), in the column order of the teacher
                assert entry["derived"] == derived(name, anchor.features)
                assert tuple(entry["smile"]) == SMILE_KEYS and all(type(v) is float for v in entry["smile"].values())
                assert type(entry["level"]) is float and type(entry["level_se"]) is float and type(entry["level_evaluations"]) is int
                if solve is not None:
                    assert tuple(solve) == CORRELATION_SOLVE_KEYS == ("shock_correlation", "shock_correlation_se", "evaluations", "realised_correlation", "realised_correlation_se")
                    assert type(solve["evaluations"]) is int and all(type(v) is float for key, v in solve.items() if key != "evaluations")
                    assert solve["shock_correlation"] == entry["features"]["rho"] == entry["derived"]["correlation"]

    doc = {"generated_by": "scripts/run_teacher_anchors.py", ANCHORS_KEY: json.loads(text), "domain_check": {}}
    assert anchors_from_metrics(doc) is doc[ANCHORS_KEY] and anchors_from_metrics(doc) == block
    extended = copy.deepcopy(doc)  # further keys are left alone
    extended[ANCHORS_KEY]["note"] = "kept"
    extended[ANCHORS_KEY]["scenarios"][0]["teachers"]["cev"]["mc"] = {"A": 0.7}
    assert anchors_from_metrics(extended)["note"] == "kept"


def test_every_illustrative_anchor_of_both_rules_meets_its_rule_inside_the_domain_of_its_teacher(block):
    """What the quick modes rely on: each network is evaluated inside its domain, at anchors that mean what the rules say."""
    for rule, scenario, name, entry in _entries(block):
        label = (rule, scenario["name"], name)
        teacher = get_teacher(name)
        row = feature_row(teacher, entry["features"])[None, :]
        assert entry["breaches"] == [] and entry["inside_domain"] is True and entry["outside_domain"] == [], label
        assert teacher.contains(row)[0], label
        d = entry["derived"]
        if name == "cev":  # neither its realised variance nor its realised correlation has a closed form: the first is the level rule, the second is solved and measured
            solve = entry["correlation_solve"]
            assert d == {"average_variance": None, "correlation": solve["shock_correlation"], "return_correlation": None}, label
            assert scenario["bs"]["rho"] < solve["shock_correlation"] < 1.0 and solve["shock_correlation_se"] > 0.0 and 3 <= solve["evaluations"] <= 8, label
            # the realised correlation the anchor records, read on the random numbers of the solve: on rho_BS up to what the level moved between its
            # two solves (`IN_SAMPLE_SE`). Not a check of the correlation rule: other paths are
            assert solve["realised_correlation_se"] > 0.0, label
            assert abs(solve["realised_correlation"] - scenario["bs"]["rho"]) <= IN_SAMPLE_SE * solve["realised_correlation_se"] + CORRELATION_XTOL, label
        else:
            assert entry["correlation_solve"] is None, label
            assert d["return_correlation"] == pytest.approx(scenario["bs"]["rho"], abs=1e-12), label
            assert d["average_variance"] == pytest.approx(entry["level"] ** 2, rel=1e-12), label
        lo, hi = (edge * scenario["bs"]["sigma"] for edge in LEVEL_BRACKET)
        assert lo < entry["level"] < hi, label


def test_levels_in_closed_form_are_sigma_bs_and_the_others_are_solved(block):
    for rule, scenario, name, entry in _entries(block):
        label = (rule, scenario["name"], name)
        sigma_bs = scenario["bs"]["sigma"]
        closed = name == "bs" or (rule == "variance" and name != "cev")
        assert has_closed_form_level(name, rule) is closed
        if closed:
            assert entry["level"] == sigma_bs and entry["level_se"] == 0.0 and entry["level_evaluations"] == 0, label
        else:
            assert entry["level"] != sigma_bs and entry["level_se"] > 0.0 and 3 <= entry["level_evaluations"] <= 12, label
    # what the two rules do to the level, by teacher: the tail models need more variance for the same at-the-money volatility,
    # and the skewed local volatility needs less volatility at the forward for the same variance
    base = {rule: block[SCENARIO_KEYS[rule]][0]["teachers"] for rule in RULE_NAMES}
    for name in ("merton", "heston", "bates", "regime"):
        assert base["atm"][name]["level"] > BASE_POINT["sigma"] and base["atm"][name]["smile"]["atm_vol"] > base["variance"][name]["smile"]["atm_vol"]
    assert base["variance"]["cev"]["level"] < BASE_POINT["sigma"]
    with pytest.raises(ValueError, match="unknown rule 'vega'"):
        has_closed_form_level("cev", "vega")
    with pytest.raises(ValueError, match="unknown teacher"):
        has_closed_form_level("sabr", "atm")


def test_a_solved_level_puts_its_statistic_on_the_target_on_the_sample_of_the_solve(block):
    seeds = block["monte_carlo"]["seeds"]
    exact, stepping = ("bs", "merton", "regime"), ("base", "barrier_low")  # the samplers without time steps on every scenario, the others on two that share a solve
    solved = 0
    for rule, scenario, name, entry in _entries(block):
        label = (rule, scenario["name"], name)
        if name in exact or scenario["name"] in stepping:
            # the smile of an entry is `smile_statistics` of its features on the seed of its teacher: same paths, same numbers
            # (for cev the features hold its solved shock correlation: the level was solved again on that sample)
            assert smile_statistics(name, entry["features"], BLOCK_PATHS, seeds[name]) == entry["smile"], label
        if has_closed_form_level(name, rule):
            continue
        solved += 1
        value, se = _statistic(rule, entry["smile"])
        slope = se / entry["level_se"]  # the delta method, read backwards
        assert 0.3 < slope < 3.0, label  # a statistic about proportional to the level
        assert abs(value - scenario["bs"]["sigma"]) <= 2.0 * LEVEL_XTOL * slope, label  # the root finder stops within its tolerance on the level
    assert solved == len(SCENARIOS) * (len(MODEL_NAMES) + 1)  # the five models under "atm", cev under "variance"
    cev = block["scenarios"][0]["teachers"]["cev"]["smile"]
    assert cev["log_contract_variance"] == pytest.approx(BASE_POINT["sigma"] ** 2, abs=1e-6)  # the rule as it is written: a variance


def test_a_solved_level_puts_its_statistic_on_the_target_within_standard_errors_on_another_seed(block):
    """On other paths the statistic at the solved level misses the target by the noise of the two samples.

    The level carries the error of the sample it was solved on, worth the standard error of the statistic on that
    sample (delta method), and the new sample adds its own: the tolerance is `N_SE` times the root of the two squares.
    """
    groups = ("base", "maturity_short", "maturity_long", "vol_high")  # one scenario per solve: the barrier variants share the solve of the base
    for rule, scenario, name, entry in _entries(block):
        if has_closed_form_level(name, rule) or scenario["name"] not in groups:
            continue
        other = smile_statistics(name, entry["features"], BLOCK_PATHS, OTHER_SEED)
        (value, se), (_, se_solve) = _statistic(rule, other), _statistic(rule, entry["smile"])
        assert value != _statistic(rule, entry["smile"])[0]
        assert abs(value - scenario["bs"]["sigma"]) <= N_SE * math.hypot(se, se_solve), (rule, scenario["name"], name)


def test_standard_error_of_a_solved_level_is_that_of_its_statistic_over_the_slope(block):
    seeds = block["monte_carlo"]["seeds"]
    step = 1e-3  # relative: far above the rounding of a statistic, small against the curvature of the statistic in the level
    for rule in RULE_NAMES:
        scenario = block[SCENARIO_KEYS[rule]][0]
        for name, entry in scenario["teachers"].items():
            if has_closed_form_level(name, rule):
                continue
            level = entry["level"]
            up, down = (
                _statistic(rule, smile_statistics(name, match(name, scenario["bs"], ILLUSTRATIVE_PARAMETERS, level * (1.0 + side * step), _shock(entry)).features, BLOCK_PATHS, seeds[name]))[0]
                for side in (1.0, -1.0)
            )
            slope = (up - down) / (2.0 * step * level)  # central difference on the random numbers of the solve
            assert slope > 0.0
            assert entry["level_se"] == pytest.approx(_statistic(rule, entry["smile"])[1] / slope, rel=0.02), (rule, name)


def test_scenarios_that_share_volatility_correlation_and_maturity_share_their_solve(block):
    for rule in RULE_NAMES:
        by_name = {s["name"]: s["teachers"] for s in block[SCENARIO_KEYS[rule]]}
        for name in TEACHER_NAMES:
            base, low, high, short, high_vol = (by_name[s][name] for s in ("base", "barrier_low", "barrier_high", "maturity_short", "vol_high"))
            for variant, barrier in ((low, BARRIER_LOW), (high, BARRIER_HIGH)):
                assert all(variant[key] == base[key] for key in ("level", "level_se", "level_evaluations", "derived", "correlation_solve"))
                assert variant["features"] == {**base["features"], "barrier": barrier}
                same = [key for key in SMILE_KEYS if not key.startswith("barrier")]
                assert all(variant["smile"][key] == base["smile"][key] for key in same) and variant["smile"]["barrier_vol"] != base["smile"]["barrier_vol"]
            if not has_closed_form_level(name, rule):  # another maturity, another volatility: another solve
                assert short["level"] != base["level"] and high_vol["level"] != base["level"]
            if not has_closed_form_correlation(name):  # and another shock correlation: the paths part more over a longer life and at a higher volatility
                assert short["correlation_solve"]["shock_correlation"] < base["correlation_solve"]["shock_correlation"] < high_vol["correlation_solve"]["shock_correlation"]
            assert short["smile"]["atm_vol"] != base["smile"]["atm_vol"]
    # the two rules solve their own shock correlation, each at its own level: a higher level, a higher shock correlation
    base = {rule: block[SCENARIO_KEYS[rule]][0]["teachers"]["cev"] for rule in RULE_NAMES}
    assert base["atm"]["level"] > base["variance"]["level"] and base["atm"]["correlation_solve"]["shock_correlation"] > base["variance"]["correlation_solve"]["shock_correlation"]


def test_scenarios_of_different_correlation_do_not_share_a_solve():
    """Two scenarios that differ by their correlation only are solved apart: the level depends on rho_BS.

    The leverage the maps give a stock of heston and bates is rho_sv_index sqrt(c), c following rho_BS, so another correlation is another single-asset smile
    and, under the "atm" rule, another level. Each entry is the anchor of its own scenario at its own level; the shock correlation of cev is solved for the correlation of its scenario.
    """
    scenarios = [("low", {**BASE_POINT, "rho": 0.3}), ("high", {**BASE_POINT, "rho": 0.7})]
    lines: list[str] = []
    block = build_anchors(ILLUSTRATIVE_PARAMETERS, scenarios, n_paths=TINY_PATHS, progress=lines.append)
    assert len(lines) == len(scenarios) * len(TEACHER_NAMES) and sum("rho 0.3," in line for line in lines) == sum("rho 0.7," in line for line in lines) == len(TEACHER_NAMES)
    seeds, correlation_seeds = block["monte_carlo"]["seeds"], block["monte_carlo"]["correlation_seeds"]
    for s, (label, point) in enumerate(scenarios):
        alone = build_anchors(ILLUSTRATIVE_PARAMETERS, [(label, point)], n_paths=TINY_PATHS)
        for rule in RULE_NAMES:
            entries = block[SCENARIO_KEYS[rule]][s]["teachers"]
            assert entries == alone[SCENARIO_KEYS[rule]][0]["teachers"], (rule, label)  # nothing of the other scenario went into its solves
            for name, entry in entries.items():
                assert entry["features"] == match(name, point, ILLUSTRATIVE_PARAMETERS, entry["level"], _shock(entry)).features, (rule, label, name)
                assert smile_statistics(name, entry["features"], TINY_PATHS, seeds[name]) == entry["smile"], (rule, label, name)
            solve = entries["cev"]["correlation_solve"]  # and the realised correlation of its own features, on the seed of that statistic
            assert realised_correlation("cev", entries["cev"]["features"], TINY_PATHS, correlation_seeds["cev"]) == (solve["realised_correlation"], solve["realised_correlation_se"]), (rule, label)
            assert point["rho"] < solve["shock_correlation"] < 1.0 and abs(solve["realised_correlation"] - point["rho"]) <= IN_SAMPLE_SE * solve["realised_correlation_se"] + CORRELATION_XTOL, (rule, label)
    for rule in RULE_NAMES:
        low, high = (scenario["teachers"] for scenario in block[SCENARIO_KEYS[rule]])
        for name in TEACHER_NAMES:
            assert low[name]["smile"] != high[name]["smile"], (rule, name)  # other paths: the correlation of the three assets is in them
            assert (low[name]["level"] == high[name]["level"]) is has_closed_form_level(name, rule), (rule, name)  # a solved level follows its own sample
        for name in ("heston", "bates"):  # the correlation reaches the single-asset law of these two through the leverage
            assert abs(low[name]["features"]["rho_sv"]) < abs(high[name]["features"]["rho_sv"]), (rule, name)
        assert low["cev"]["correlation_solve"]["shock_correlation"] < high["cev"]["correlation_solve"]["shock_correlation"], rule


@pytest.mark.parametrize(("name", "scenario_name"), [("merton", "base"), ("regime", "vol_high"), ("cev", "maturity_short"), ("bs", "base")])
def test_solve_level_gives_the_level_of_the_block(block, name, scenario_name):
    seed = block["monte_carlo"]["seeds"][name]
    index = [s for s, _ in SCENARIOS].index(scenario_name)
    point = dict(SCENARIOS)[scenario_name]
    for rule in RULE_NAMES:
        entry = block[SCENARIO_KEYS[rule]][index]["teachers"][name]
        # the level of an entry is solved at its own shock correlation (cev: the solved one; the others have none)
        solve = solve_level(name, point, ILLUSTRATIVE_PARAMETERS, rule, n_paths=BLOCK_PATHS, seed=seed, shock_correlation=_shock(entry))
        assert isinstance(solve, LevelSolve) and solve.breaches == ()
        assert (solve.level, solve.level_se, solve.evaluations) == (entry["level"], entry["level_se"], entry["level_evaluations"])
    with pytest.raises(ValueError, match="unknown rule"):
        solve_level(name, point, ILLUSTRATIVE_PARAMETERS, "skew", n_paths=TINY_PATHS)
    with pytest.raises(TypeError, match="ModelParameters"):
        solve_level(name, point, ILLUSTRATIVE_PARAMETERS.to_dict(), "atm", n_paths=TINY_PATHS)
    with pytest.raises(ValueError, match="even"):
        solve_level(name, point, ILLUSTRATIVE_PARAMETERS, "atm", n_paths=TINY_PATHS + 1)


def test_the_three_solves_of_a_cev_anchor_are_reproduced_by_the_public_functions(block):
    """The sequence behind a cev entry: its level at the shock correlation rho_BS, its shock correlation at that level, its level again.

    The entry holds the second level, so its realised correlation misses rho_BS by what the level moved between the two
    solves, a small part of its standard error.
    """
    seed, correlation_seed = block["monte_carlo"]["seeds"]["cev"], block["monte_carlo"]["correlation_seeds"]["cev"]
    index = [name for name, _ in SCENARIOS].index("maturity_short")
    point = dict(SCENARIOS)["maturity_short"]
    for rule in RULE_NAMES:
        entry = block[SCENARIO_KEYS[rule]][index]["teachers"]["cev"]
        recorded = entry["correlation_solve"]
        first = solve_level("cev", point, ILLUSTRATIVE_PARAMETERS, rule, n_paths=BLOCK_PATHS, seed=seed)  # at the shock correlation rho_BS: the level of the map without a solve
        found = solve_shock_correlation("cev", point, ILLUSTRATIVE_PARAMETERS, first.level, n_paths=BLOCK_PATHS, seed=correlation_seed)
        assert isinstance(found, CorrelationSolve) and found.breaches == ()
        assert (found.shock_correlation, found.shock_correlation_se, found.evaluations) == (recorded["shock_correlation"], recorded["shock_correlation_se"], recorded["evaluations"])
        assert abs(found.realised_correlation - point["rho"]) <= 2.0 * CORRELATION_XTOL  # at the level it was solved at: on the target, within the tolerance of the root finder
        # the level again, at the solved shock correlation, is the level of the entry (the test above): another sample, so another level, within the noise of one
        assert first.level != entry["level"] and abs(first.level - entry["level"]) <= N_SE * math.hypot(first.level_se, entry["level_se"]), rule
        # the realised correlation of the entry: `realised_correlation` of its own features on the seed of the statistic
        assert realised_correlation("cev", entry["features"], BLOCK_PATHS, correlation_seed) == (recorded["realised_correlation"], recorded["realised_correlation_se"])
        assert recorded["realised_correlation"] != found.realised_correlation and abs(recorded["realised_correlation"] - found.realised_correlation) <= IN_SAMPLE_SE * recorded["realised_correlation_se"], rule


def test_block_is_deterministic_and_follows_its_seed():
    one = [("only", {**BASE_POINT, "maturity": MATURITY_SHORT})]
    lines: list[str] = []
    first = build_anchors(ILLUSTRATIVE_PARAMETERS, one, n_paths=TINY_PATHS, seed=7, progress=lines.append)
    assert first == build_anchors(ILLUSTRATIVE_PARAMETERS, one, n_paths=TINY_PATHS, seed=7)  # common random numbers: the same block
    assert first["monte_carlo"]["paths"] == TINY_PATHS and first["monte_carlo"]["seed"] == 7
    assert first["monte_carlo"]["seeds"] == {name: 7 + i for i, name in enumerate(TEACHER_NAMES)}
    assert first["monte_carlo"]["correlation_seeds"] == {"cev": 7 + CORRELATION_SEED_OFFSET + TEACHER_NAMES.index("cev")}  # and one for the correlation statistic of cev
    assert len(lines) == len(TEACHER_NAMES) and all(line.startswith(f"anchors: {name}, ") for line, name in zip(lines, TEACHER_NAMES))
    # a line says what was solved: the levels of both rules and, for cev, the shock correlation of each
    for line, name in zip(lines, TEACHER_NAMES):
        entries = [first[SCENARIO_KEYS[rule]][0]["teachers"][name] for rule in RULE_NAMES]
        assert all(f"{entry['level']:.4f} ({rule}, {entry['level_evaluations']} evaluations" in line for rule, entry in zip(RULE_NAMES, entries)), line
        if name == "cev":
            assert all(f"shock correlation {entry['correlation_solve']['shock_correlation']:.4f} in {entry['correlation_solve']['evaluations']} evaluations" in line for entry in entries), line
        else:
            assert "shock correlation" not in line

    other = build_anchors(ILLUSTRATIVE_PARAMETERS, one, n_paths=TINY_PATHS, seed=8)
    for rule in RULE_NAMES:
        for name in TEACHER_NAMES:
            a, b = (blk[SCENARIO_KEYS[rule]][0]["teachers"][name] for blk in (first, other))
            assert a["smile"] != b["smile"]  # other paths
            assert (a["level"] == b["level"]) is has_closed_form_level(name, rule)  # a solved level follows its sample, a closed form does not
            assert (a["correlation_solve"] == b["correlation_solve"]) is has_closed_form_correlation(name)  # nor does a solved shock correlation
            assert smile_statistics(name, a["features"], TINY_PATHS, 7 + TEACHER_NAMES.index(name)) == a["smile"]
    # one custom scenario, numbers of any type: the block holds plain floats and an integer maturity
    custom = build_anchors(OTHER_PARAMETERS, [("mine", {**BASE_POINT, "sigma": np.float64(0.30), "maturity": 3.0})], n_paths=np.int64(TINY_PATHS), seed=np.int64(7))
    assert custom["parameters_are_illustrative"] is False and [s["name"] for s in custom["scenarios"]] == ["mine"] == [s["name"] for s in custom["scenarios_atm"]]
    assert custom["scenarios"][0]["bs"] == {**BASE_POINT, "sigma": 0.30, "maturity": 3} and type(custom["monte_carlo"]["paths"]) is int
    assert json.loads(json.dumps(custom, allow_nan=False)) == custom


def test_a_level_no_bracket_holds_is_a_breach_with_the_nearest_end():
    lo, hi = (edge * BASE_POINT["sigma"] for edge in LEVEL_BRACKET)
    # merton: jumps worth more variance than any level of the bracket: the diffusion is at its floor everywhere, the at-the-money volatility far above sigma_BS
    crash = _with(ILLUSTRATIVE_PARAMETERS, merton={"lam": 0.5, "mu_j": -0.10, "sigma_j": 0.75})
    assert _jump_terms(crash.merton)[0] > hi**2
    solve = solve_level("merton", BASE_POINT, crash, "atm", n_paths=TINY_PATHS, seed=3)
    assert solve.level == lo and solve.level_se is None and solve.evaluations == 3  # the start and the two ends
    assert len(solve.breaches) == 1 and not _long_numbers(solve.breaches)
    assert solve.breaches[0].startswith("merton: rule 'atm': the at-the-money implied volatility stays above sigma_BS = 0.25 at every level tried between 0.125 and 0.5")
    assert "the level is set to 0.125" in solve.breaches[0] and "the rule is not met" in solve.breaches[0]
    assert solve_level("merton", BASE_POINT, crash, "variance", n_paths=TINY_PATHS, seed=3) == LevelSolve(BASE_POINT["sigma"], 0.0, 0)  # the closed form needs no bracket

    # cev: local volatility at its cap whatever the level: the volatility stays below a target above the cap (rule "atm");
    # and an elasticity so steep that the variance is above the target down to the lowest level (rule "variance")
    capped = solve_level("cev", {**BASE_POINT, "sigma": 2.5, "maturity": 2}, ILLUSTRATIVE_PARAMETERS, "atm", n_paths=TINY_PATHS, seed=3)
    assert capped.level == 2.5 * LEVEL_BRACKET[1] and capped.level_se is None and "stays below sigma_BS = 2.5" in capped.breaches[0]
    steep = _with(ILLUSTRATIVE_PARAMETERS, cev={"beta": -8.0})
    falling = solve_level("cev", {**BASE_POINT, "maturity": 2}, steep, "variance", n_paths=TINY_PATHS, seed=3)
    assert falling.level == lo and falling.level_se is None
    assert falling.breaches[0].startswith("cev: rule 'variance': the square root of the log-contract variance stays above sigma_BS = 0.25")

    # in the block: the breach of the map at that level, then that of the solve, strict JSON, and the block still reads back
    block = build_anchors(crash, [("only", {**BASE_POINT, "maturity": 2})], n_paths=TINY_PATHS, seed=3)
    entry = {rule: block[SCENARIO_KEYS[rule]][0]["teachers"]["merton"] for rule in RULE_NAMES}
    assert len(entry["variance"]["breaches"]) == 1 and entry["variance"]["level"] == BASE_POINT["sigma"] and entry["variance"]["level_se"] == 0.0
    assert len(entry["atm"]["breaches"]) == 2 and "jump variance" in entry["atm"]["breaches"][0] and "rule 'atm'" in entry["atm"]["breaches"][1]
    assert entry["atm"]["level"] == lo and entry["atm"]["level_se"] is None and entry["atm"]["level_evaluations"] == 3
    assert entry["atm"]["features"]["sigma"] == VOLATILITY_FLOOR and entry["atm"]["inside_domain"] is False and "sigma" in entry["atm"]["outside_domain"]
    assert entry["atm"]["smile"]["atm_vol"] > BASE_POINT["sigma"]  # the smile is that of the anchor used
    assert all(not block[SCENARIO_KEYS[rule]][0]["teachers"][name]["breaches"] for rule in RULE_NAMES for name in TEACHER_NAMES if name != "merton")
    assert anchors_from_metrics({ANCHORS_KEY: json.loads(json.dumps(block, allow_nan=False))}) == block


def test_solve_shock_correlation_is_a_closed_form_where_there_is_one(monkeypatch):
    def no_sampling(*args, **kwargs):
        raise AssertionError("a closed form samples nothing")

    monkeypatch.setattr(anchors, "realised_correlation", no_sampling)
    assert CORRELATION_SEED == ANCHOR_SEED + CORRELATION_SEED_OFFSET  # the default seed of the solve: none a level solve of a block on the default seed draws from
    for params in (ILLUSTRATIVE_PARAMETERS, OTHER_PARAMETERS):
        for level in (None, 0.31):
            # the five teachers whose map already gives the realised correlation rho_BS: what `derived` says of their anchor
            for name in CLOSED_CORRELATION:
                solve = solve_shock_correlation(name, BASE_POINT, params, level, n_paths=MIN_PATHS)
                d = derived(name, match(name, BASE_POINT, params, level).features)
                assert solve == CorrelationSolve(d["correlation"], 0.0, 0, d["return_correlation"], 0.0) and solve.breaches == ()
                assert solve.realised_correlation == pytest.approx(BASE_POINT["rho"], abs=1e-12)
            # cev at the two correlations where the local volatilities play no part: independent Brownian motions, one underlying
            for rho in (0.0, 1.0):
                assert solve_shock_correlation("cev", {**BASE_POINT, "rho": rho}, params, level, n_paths=MIN_PATHS) == CorrelationSolve(rho, 0.0, 0, rho, 0.0)
    with pytest.raises(AssertionError, match="samples nothing"):  # the guard raises when sampling happens: any other correlation of cev is sampled
        solve_shock_correlation("cev", BASE_POINT, ILLUSTRATIVE_PARAMETERS, None, n_paths=MIN_PATHS)
    with pytest.raises(dataclasses.FrozenInstanceError):
        solve_shock_correlation("bs", BASE_POINT, ILLUSTRATIVE_PARAMETERS, None, n_paths=MIN_PATHS).shock_correlation = 0.6

    p = ILLUSTRATIVE_PARAMETERS
    for arguments, kwargs, error, message in (
        (("sabr", BASE_POINT, p, None), {"n_paths": MIN_PATHS}, ValueError, "unknown teacher 'sabr'"),
        (("cev", BASE_POINT, p.to_dict(), None), {"n_paths": MIN_PATHS}, TypeError, "ModelParameters"),
        (("cev", {**BASE_POINT, "rho": 1.2}, p, None), {"n_paths": MIN_PATHS}, ValueError, "correlation of a scenario"),
        (("cev", BASE_POINT, p, 0.0), {"n_paths": MIN_PATHS}, ValueError, "a level is a finite volatility of at least"),
        (("cev", BASE_POINT, p, None), {"n_paths": MIN_PATHS + 1}, ValueError, "even"),
        (("bs", BASE_POINT, p, None), {"n_paths": MIN_PATHS - 2}, ValueError, f"at least {MIN_PATHS}"),  # a closed form checks its sizes all the same
        (("cev", BASE_POINT, p, None), {"n_paths": MIN_PATHS, "seed": 1.5}, TypeError, "integer"),
        (("cev", BASE_POINT, p, None), {}, TypeError, "n_paths"),  # no default size
    ):
        with pytest.raises(error, match=message):
            solve_shock_correlation(*arguments, **kwargs)
    parameters = inspect.signature(solve_shock_correlation).parameters
    assert tuple(parameters) == ("teacher_name", "bs_point", "params", "level", "n_paths", "seed")
    assert parameters["n_paths"].default is inspect.Parameter.empty and parameters["seed"].default == CORRELATION_SEED
    assert all(parameters[name].kind is inspect.Parameter.KEYWORD_ONLY for name in ("n_paths", "seed"))


def test_solve_shock_correlation_puts_the_realised_correlation_of_cev_on_rho_bs():
    p, level, seed = ILLUSTRATIVE_PARAMETERS, 0.21, 5
    point = {**BASE_POINT, "maturity": MATURITY_SHORT}
    rho_bs = point["rho"]
    solve = solve_shock_correlation("cev", point, p, level, n_paths=TINY_PATHS, seed=seed)
    assert isinstance(solve, CorrelationSolve) and solve.breaches == () and 3 <= solve.evaluations <= 8
    assert rho_bs < solve.shock_correlation < 1.0  # the Brownian motions are more correlated than the returns are over the life of the note
    features = match("cev", point, p, level, solve.shock_correlation).features
    # on the sample of the solve: `realised_correlation` of the anchor, on the target within the tolerance of the root finder
    assert realised_correlation("cev", features, TINY_PATHS, seed) == (solve.realised_correlation, solve.realised_correlation_se)
    assert abs(solve.realised_correlation - rho_bs) <= 2.0 * CORRELATION_XTOL and solve.realised_correlation_se > 0.0
    # without the solve the realised correlation of the anchor is below rho_BS by many standard errors: what the solve is for
    plain, plain_se = realised_correlation("cev", match("cev", point, p, level).features, TINY_PATHS, seed)
    assert rho_bs - plain > 10 * plain_se
    assert 0.95 < solve.shock_correlation / (rho_bs * rho_bs / plain) < 1.0  # a little below proportional: the volatilities part less as the Brownian motions move together

    # standard error by the delta method: that of the statistic over its slope, a central difference on the random numbers of the solve.
    # At rho_BS = 0.5 the slope is about one; between assets that are little correlated it is the ratio of the two correlations, well below one
    apart = {**BASE_POINT, "rho": 0.1}
    step = 1e-3
    for scenario, at, found, slopes in ((point, level, solve, (0.95, 1.1)), (apart, 0.25, solve_shock_correlation("cev", apart, p, 0.25, n_paths=TINY_PATHS, seed=seed), (0.7, 0.9))):
        up, down = (realised_correlation("cev", match("cev", scenario, p, at, found.shock_correlation + side * step).features, TINY_PATHS, seed)[0] for side in (1.0, -1.0))
        slope = (up - down) / (2.0 * step)
        assert slopes[0] < slope < slopes[1], (scenario["rho"], slope)
        assert found.breaches == () and found.shock_correlation_se == pytest.approx(found.realised_correlation_se / slope, rel=0.02), scenario["rho"]

    # the same arguments, the same solve; another seed, another one within the noise of the two; on other paths the anchor is on rho_BS within noise
    assert solve_shock_correlation("cev", point, p, level, n_paths=TINY_PATHS, seed=seed) == solve
    other = solve_shock_correlation("cev", point, p, level, n_paths=TINY_PATHS, seed=seed + 1)
    assert other.shock_correlation != solve.shock_correlation and abs(other.shock_correlation - solve.shock_correlation) <= N_SE * math.hypot(other.shock_correlation_se, solve.shock_correlation_se)
    value, se = realised_correlation("cev", features, TINY_PATHS, OTHER_SEED)
    assert value != solve.realised_correlation and abs(value - rho_bs) <= N_SE * math.hypot(se, solve.realised_correlation_se)
    # the level matters: a higher volatility at the forward parts the paths more, and asks for a higher shock correlation
    higher = solve_shock_correlation("cev", point, p, 1.5 * level, n_paths=TINY_PATHS, seed=seed)
    assert higher.shock_correlation - solve.shock_correlation > N_SE * math.hypot(higher.shock_correlation_se, solve.shock_correlation_se)
    # None is the level sigma_BS
    assert solve_shock_correlation("cev", point, p, None, n_paths=MIN_PATHS, seed=seed) == solve_shock_correlation("cev", point, p, point["sigma"], n_paths=MIN_PATHS, seed=seed)


def test_a_shock_correlation_whose_statistic_is_flat_has_no_standard_error_and_no_breach(monkeypatch):
    """The delta method divides the standard error of the statistic by its slope: a statistic that does not move with the shock correlation leaves none, and that is no breach."""
    rho_bs, flat_se = BASE_POINT["rho"], 2e-3
    calls = []

    def flat(teacher_name, features, n_paths, seed):
        calls.append((teacher_name, features["rho"], n_paths, seed))
        return rho_bs, flat_se  # on the target at every shock correlation

    monkeypatch.setattr(anchors, "realised_correlation", flat)
    solve = solve_shock_correlation("cev", BASE_POINT, ILLUSTRATIVE_PARAMETERS, 0.2, n_paths=MIN_PATHS, seed=3)
    assert solve == CorrelationSolve(rho_bs, None, 2, rho_bs, flat_se) and solve.breaches == ()  # the rule is met at the start; no slope, so no standard error
    assert calls == [("cev", rho_bs, MIN_PATHS, 3), ("cev", rho_bs + CORRELATION_SLOPE_STEP, MIN_PATHS, 3)]  # the start, then the value the slope is read on

    # in a block: no standard error of the shock correlation, no sentence, a level solved all the same, and the block reads back
    block = build_anchors(ILLUSTRATIVE_PARAMETERS, [("only", {**BASE_POINT, "maturity": 2})], n_paths=TINY_PATHS, seed=3)
    for rule in RULE_NAMES:
        entry = block[SCENARIO_KEYS[rule]][0]["teachers"]["cev"]
        assert entry["correlation_solve"] == dict(zip(CORRELATION_SOLVE_KEYS, (rho_bs, None, 2, rho_bs, flat_se))), rule
        assert entry["breaches"] == [] and entry["features"]["rho"] == rho_bs and entry["level_se"] > 0.0, rule
    assert anchors_from_metrics({ANCHORS_KEY: json.loads(json.dumps(block, allow_nan=False))}) == block


def test_a_shock_correlation_no_bracket_holds_is_a_breach_and_the_elasticity_one_needs_no_search():
    p = ILLUSTRATIVE_PARAMETERS
    negative = {**BASE_POINT, "rho": -0.2, "maturity": 2}
    # a negative rho_BS: the realised correlation is rho times a ratio below one, above rho_BS over the whole bracket [rho_BS, 1]
    solve = solve_shock_correlation("cev", negative, p, 0.2, n_paths=TINY_PATHS, seed=3)
    assert solve.shock_correlation == -0.2 and solve.shock_correlation_se is None and solve.evaluations == 2  # the two ends of the bracket
    assert len(solve.breaches) == 1 and not _long_numbers(solve.breaches)
    assert solve.breaches[0].startswith("cev: the realised correlation stays above rho_BS = -0.2 at every shock correlation tried between -0.2 and 1;")
    assert "the shock correlation is set to -0.2, the end of that bracket where it is nearest" in solve.breaches[0] and solve.breaches[0].endswith("the realised correlation is not rho_BS")
    assert -0.2 < solve.realised_correlation < 0.0 and solve.realised_correlation_se > 0.0  # what the anchor has: closer to zero than rho_BS
    assert (solve.realised_correlation, solve.realised_correlation_se) == realised_correlation("cev", match("cev", negative, p, 0.2).features, TINY_PATHS, 3)

    # the elasticity one is Black-Scholes: the start is the solution, whatever the sign of rho_BS; one more evaluation gives the slope, one
    flat = _with(p, cev={"beta": 1.0})
    for rho in (0.5, -0.2, CORRELATION_LIMITS[0]):
        solve = solve_shock_correlation("cev", {**negative, "rho": rho}, flat, 0.2, n_paths=TINY_PATHS, seed=3)
        assert solve.breaches == () and solve.shock_correlation == rho and solve.evaluations == 2, rho
        assert solve.realised_correlation == pytest.approx(rho, abs=1e-12) and 0.0 <= solve.shock_correlation_se <= 1e-12 and 0.0 <= solve.realised_correlation_se <= 1e-12, rho
    # a block at the lowest correlation three assets can share: the shock correlation is on the limit and the realised correlation, measured, is on
    # it up to the rounding of its sums, of either sign. Such a block reads back
    lowest = build_anchors(flat, [("lowest", {**negative, "rho": CORRELATION_LIMITS[0]})], n_paths=TINY_PATHS, seed=3)
    for rule in RULE_NAMES:
        recorded = lowest[SCENARIO_KEYS[rule]][0]["teachers"]["cev"]["correlation_solve"]
        assert recorded["shock_correlation"] == CORRELATION_LIMITS[0] and recorded["evaluations"] == 2, rule
        assert recorded["realised_correlation"] == pytest.approx(CORRELATION_LIMITS[0], abs=ROUNDING), rule
    assert anchors_from_metrics({ANCHORS_KEY: json.loads(json.dumps(lowest, allow_nan=False))}) == lowest

    # in the block: the shock correlation rho_BS, the breach after those of the map and of the level, strict JSON, and the block reads back
    capped_point = {**negative, "sigma": 2.5}  # a volatility above the cap of the local volatility: no level of the bracket meets either level rule
    block = build_anchors(p, [("negative", negative), ("apart", {**negative, "rho": 0.0}), ("one", {**negative, "rho": 1.0}), ("capped", capped_point)], n_paths=TINY_PATHS, seed=3)
    seeds, correlation_seeds = block["monte_carlo"]["seeds"], block["monte_carlo"]["correlation_seeds"]
    for rule in RULE_NAMES:
        entry, apart, one, capped = (scenario["teachers"]["cev"] for scenario in block[SCENARIO_KEYS[rule]])
        # two solves that cannot be met in one entry: the sentence of the level solve, then that of the correlation solve (the map of cev has none)
        level = solve_level("cev", capped_point, p, rule, n_paths=TINY_PATHS, seed=seeds["cev"])
        found = solve_shock_correlation("cev", capped_point, p, level.level, n_paths=TINY_PATHS, seed=correlation_seeds["cev"])
        assert len(level.breaches) == len(found.breaches) == 1 and capped["breaches"] == [*level.breaches, *found.breaches], rule
        assert capped["breaches"][0].startswith(f"cev: rule {rule!r}: ") and "stays below sigma_BS = 2.5" in capped["breaches"][0], rule
        assert capped["breaches"][1].startswith("cev: the realised correlation stays above rho_BS = -0.2"), rule
        assert capped["level"] == level.level == 2.5 * LEVEL_BRACKET[1] and capped["level_se"] is None and capped["correlation_solve"]["shock_correlation_se"] is None, rule
        recorded = entry["correlation_solve"]
        assert len(entry["breaches"]) == 1 and entry["breaches"][0].startswith("cev: the realised correlation stays above rho_BS = -0.2")
        assert recorded["shock_correlation"] == entry["features"]["rho"] == -0.2 and recorded["shock_correlation_se"] is None and recorded["evaluations"] == 2
        assert -0.2 < recorded["realised_correlation"] < 0.0 and recorded["realised_correlation_se"] > 0.0
        assert entry["inside_domain"] is False and entry["outside_domain"] == ["rho"]  # another question: the domain of cev starts at zero
        assert entry["level_se"] > 0.0  # the level rule is met all the same, on the sample of the anchor
        # closed forms: nothing to solve, nothing measured, and the level is the one of the map without a solve
        for closed, rho in ((apart, 0.0), (one, 1.0)):
            assert closed["breaches"] == [] and closed["correlation_solve"] == dict(zip(CORRELATION_SOLVE_KEYS, (rho, 0.0, 0, rho, 0.0))) and closed["features"]["rho"] == rho
            first = solve_level("cev", {**negative, "rho": rho}, p, rule, n_paths=TINY_PATHS, seed=block["monte_carlo"]["seeds"]["cev"])
            assert (first.level, first.level_se, first.evaluations) == (closed["level"], closed["level_se"], closed["level_evaluations"])
    assert anchors_from_metrics({ANCHORS_KEY: json.loads(json.dumps(block, allow_nan=False))}) == block


def test_inside_domain_is_another_question_than_the_validity_of_a_rule():
    one = [("only", {**BASE_POINT, "maturity": 2})]
    # kappa and beta above their ranges; a shared mean jump that asks the Merton shocks a negative correlation, valid for three assets but outside [0, 1]
    params = _with(ILLUSTRATIVE_PARAMETERS, heston={"kappa": 5.0, "nu": 2.0, "rho_sv_index": -0.7}, cev={"beta": 1.2}, merton={"lam": 0.4, "mu_j": -0.30, "sigma_j": 0.05})
    block = build_anchors(params, one, n_paths=TINY_PATHS)
    assert block["parameters_are_illustrative"] is False
    for rule in RULE_NAMES:
        entries = block[SCENARIO_KEYS[rule]][0]["teachers"]
        assert entries["heston"]["breaches"] == [] and entries["heston"]["inside_domain"] is False and entries["heston"]["outside_domain"] == ["kappa"]
        assert entries["cev"]["breaches"] == [] and entries["cev"]["inside_domain"] is False and entries["cev"]["outside_domain"] == ["beta"]
        for name in ("bs", "bates", "regime"):
            assert entries[name]["inside_domain"] is True and entries[name]["outside_domain"] == []
        for name, entry in entries.items():
            row = feature_row(get_teacher(name), entry["features"])[None, :]
            assert entry["inside_domain"] is bool(get_teacher(name).contains(row)[0])
    merton = block["scenarios"][0]["teachers"]["merton"]
    assert merton["breaches"] == [] and merton["features"]["rho"] < 0.0 and merton["outside_domain"] == ["rho"]
    assert merton["derived"]["return_correlation"] == pytest.approx(BASE_POINT["rho"])

    # a teacher given with its own domain is the one the anchors are compared with; the paths, and so the numbers, are those of its module
    heston = get_teacher("heston")
    wider = dataclasses.replace(heston, features=tuple(dataclasses.replace(f, hi=6.0) if f.name == "kappa" else f for f in heston.features))
    revised = build_anchors(params, one, teachers={"heston": wider}, n_paths=TINY_PATHS)
    for rule in RULE_NAMES:
        given, default = (b[SCENARIO_KEYS[rule]][0]["teachers"]["heston"] for b in (revised, block))
        assert given["inside_domain"] is True and given["outside_domain"] == []
        assert {k: v for k, v in given.items() if "domain" not in k} == {k: v for k, v in default.items() if "domain" not in k}
    # its column order is that of the entries
    shuffled = dataclasses.replace(heston, features=(*reversed(heston.features[:-1]), heston.features[-1]))
    entry = build_anchors(params, one, teachers={"heston": shuffled}, n_paths=TINY_PATHS)["scenarios_atm"][0]["teachers"]["heston"]
    assert tuple(entry["features"]) == shuffled.names != heston.names and entry["features"] == revised["scenarios_atm"][0]["teachers"]["heston"]["features"]


def test_build_anchors_rejects_malformed_arguments():
    p = ILLUSTRATIVE_PARAMETERS
    with pytest.raises(TypeError, match="ModelParameters"):
        build_anchors(p.to_dict(), n_paths=TINY_PATHS)
    for scenarios in ([], [("a", BASE_POINT), ("a", BASE_POINT)], [("", BASE_POINT)], [(1, BASE_POINT)]):
        with pytest.raises(ValueError, match="distinct, non-empty names"):
            build_anchors(p, scenarios, n_paths=TINY_PATHS)
    with pytest.raises(ValueError, match="volatility of a scenario"):
        build_anchors(p, [("flat", {**BASE_POINT, "sigma": 0.0})], n_paths=TINY_PATHS)
    with pytest.raises(ValueError, match=r"unknown teachers \['sabr'\]"):
        build_anchors(p, teachers={"sabr": BS}, n_paths=TINY_PATHS)
    for wrong in (get_teacher("merton"), BS.as_dict(), None):  # another teacher under the name, or no teacher at all
        with pytest.raises(ValueError, match=r"the Teacher of that name, not so for \['cev'\]"):
            build_anchors(p, teachers={"cev": wrong}, n_paths=TINY_PATHS)
    for n_paths, error, message in ((TINY_PATHS + 1, ValueError, "even"), (2, ValueError, f"at least {MIN_PATHS}"), (MIN_PATHS - 2, ValueError, f"at least {MIN_PATHS}"), (2000.5, TypeError, "integer")):
        with pytest.raises(error, match=message):
            build_anchors(p, n_paths=n_paths)
    with pytest.raises(TypeError, match="integer"):
        build_anchors(p, n_paths=TINY_PATHS, seed="7")
    # a teacher whose columns are not those of the map is an error
    cev = get_teacher("cev")
    renamed = dataclasses.replace(cev, features=tuple(dataclasses.replace(f, name="elasticity") if f.name == "beta" else f for f in cev.features))
    with pytest.raises(ValueError, match=r"missing \['elasticity'\], unknown \['beta'\]"):
        build_anchors(p, [("only", {**BASE_POINT, "maturity": 2})], teachers={"cev": renamed}, n_paths=TINY_PATHS)

    # the size has no default: a caller says whether it wants the full run or the quick one, and a forgotten size starts nothing
    for function in (build_anchors, solve_level):
        parameters = inspect.signature(function).parameters
        assert parameters["n_paths"].default is inspect.Parameter.empty and parameters["seed"].default == ANCHOR_SEED
        assert all(parameters[name].kind is inspect.Parameter.KEYWORD_ONLY for name in ("n_paths", "seed"))
    with pytest.raises(TypeError, match="n_paths"):
        build_anchors(p)
    with pytest.raises(TypeError, match="n_paths"):
        solve_level("cev", BASE_POINT, p, "atm")
    assert 100 * QUICK_ANCHOR_PATHS <= ANCHOR_PATHS and QUICK_ANCHOR_PATHS % 2 == 0 and ANCHOR_PATHS % 2 == 0  # two sizes, standard errors ten times apart or more
    assert MIN_PATHS == 64  # the choice of the module: thirty-two antithetic pairs
    assert 100 * MIN_PATHS <= QUICK_ANCHOR_PATHS and MIN_PATHS <= TINY_PATHS < BLOCK_PATHS <= QUICK_ANCHOR_PATHS  # the smallest sample accepted is far below every size in use


def test_anchors_from_metrics_names_what_is_missing_or_malformed(block):
    good = json.loads(json.dumps(block))

    def broken(edit) -> dict:
        changed = copy.deepcopy(good)
        edit(changed)
        return {ANCHORS_KEY: changed}

    def first(changed: dict, key: str = "scenarios") -> dict:
        return changed[key][0]["teachers"]

    def without_levels(changed: dict) -> None:
        """A block with one rule, no settings, entries without level or smile, and the leverage under `rho_sv`."""
        for key in ("rules", "monte_carlo", "scenarios_atm"):
            changed.pop(key)
        for group in ("heston", "bates"):
            changed["parameters"][group]["rho_sv"] = changed["parameters"][group].pop("rho_sv_index")
        for scenario in changed["scenarios"]:
            for entry in scenario["teachers"].values():
                for key in ("level", "level_se", "level_evaluations", "smile"):
                    entry.pop(key)

    def without_correlation_solve(changed: dict) -> None:
        """A block with no correlation settings, entries without correlation_solve, and cev at the shock correlation rho_BS."""
        for key in ("correlation_seeds", "correlation_bracket", "correlation_tolerance"):
            changed["monte_carlo"].pop(key)
        for key in SCENARIO_KEYS.values():
            for scenario in changed[key]:
                for name, entry in scenario["teachers"].items():
                    entry.pop("correlation_solve")
                    if name == "cev":
                        entry["features"]["rho"] = entry["derived"]["correlation"] = scenario["bs"]["rho"]

    def solve_of(changed: dict, name: str = "cev") -> dict:
        return first(changed)[name]["correlation_solve"]

    def shock_and_feature(changed: dict, value: float) -> None:
        """The shock correlation of the first cev entry moved together with the feature that repeats it."""
        solve_of(changed).update(shock_correlation=value)
        first(changed)["cev"]["features"].update(rho=value)

    out_of_date = "a file written before the shock correlation of cev was solved is out of date"
    cases = (
        ({}, "the key is absent"),
        ({"anchor": good}, "the key is absent"),
        ([good], "the key is absent"),
        ({ANCHORS_KEY: [good]}, "not an object"),
        ({ANCHORS_KEY: None}, "not an object"),
        (broken(lambda b: b.pop("matching_rules")), "matching_rules must be a list of sentences"),
        (broken(lambda b: b.update(matching_rules="equal variance")), "matching_rules must be a list of sentences"),
        (broken(lambda b: b.update(matching_rules=[])), "matching_rules must be a list of sentences, one at least"),
        (broken(without_levels), "rules must give one sentence for each of the rules .* a file of the first build, which has one rule, is out of date"),
        (broken(lambda b: b.pop("rules")), "rules must give one sentence"),
        (broken(lambda b: b["rules"].pop("atm")), "rules must give one sentence"),
        (broken(lambda b: b["rules"].update(variance=["equal variance"])), "rules must give one sentence"),
        (broken(lambda b: b.pop("parameters")), "parameters: expected a mapping"),
        (broken(lambda b: b["parameters"]["heston"].update(rho_sv=-0.7)), r"parameters: heston: .*unknown \['rho_sv'\]"),
        (broken(lambda b: b["parameters"]["merton"].update(lam=-1.0)), r"parameters: merton\.lam = -1 must lie in"),
        (broken(lambda b: b["parameters"]["merton"].update(lam=HUGE)), r"parameters: merton\.lam is not a finite number"),
        (broken(lambda b: b["parameters"]["regime"].update(crisis_share=0.6, crisis_months=1.2)), r"parameters: regime: crisis_share = 0\.6 and crisis_months = 1\.2 are no chain"),
        (broken(lambda b: b.update(parameters_are_illustrative="yes")), "parameters_are_illustrative must be true or false"),
        (broken(lambda b: b.pop("monte_carlo")), "monte_carlo is not an object"),
        (broken(lambda b: b["monte_carlo"].update(paths=1.5e6)), "monte_carlo must give an even whole number of paths, at least .*, and a whole seed"),
        (broken(lambda b: b["monte_carlo"].update(paths=MIN_PATHS - 2)), f"monte_carlo must give an even whole number of paths, at least {MIN_PATHS}"),
        (broken(lambda b: b["monte_carlo"].update(paths=QUICK_ANCHOR_PATHS + 1)), "monte_carlo must give an even whole number of paths"),
        (broken(lambda b: b["monte_carlo"].pop("seed")), "monte_carlo must give an even whole number of paths, at least .*, and a whole seed"),
        (broken(lambda b: b["monte_carlo"].pop("seeds")), r"monte_carlo\.seeds must give a whole seed for each of the teachers"),
        (broken(lambda b: b["monte_carlo"].update(seeds=[ANCHOR_SEED])), r"monte_carlo\.seeds must give a whole seed for each of the teachers"),
        (broken(lambda b: b["monte_carlo"]["seeds"].pop("cev")), r"monte_carlo\.seeds must give a whole seed for each of the teachers"),
        (broken(lambda b: b["monte_carlo"]["seeds"].update(regime=1.5)), r"monte_carlo\.seeds must give a whole seed for each of the teachers"),
        (broken(lambda b: b["monte_carlo"]["seeds"].update(bs=True)), r"monte_carlo\.seeds must give a whole seed for each of the teachers"),
        (broken(lambda b: b["monte_carlo"].update(antithetic=1)), "monte_carlo must name its device and dtype"),
        (broken(lambda b: b["monte_carlo"].pop("dtype")), "monte_carlo must name its device and dtype"),
        (broken(lambda b: b["monte_carlo"].pop("paths_per_chunk")), r"monte_carlo\.paths_per_chunk must be a whole number of paths, at least 2"),
        (broken(lambda b: b["monte_carlo"].update(paths_per_chunk=1)), r"monte_carlo\.paths_per_chunk must be a whole number of paths, at least 2"),
        (broken(lambda b: b["monte_carlo"].update(paths_per_chunk=5e4)), r"monte_carlo\.paths_per_chunk must be a whole number of paths, at least 2"),
        (broken(lambda b: b["monte_carlo"].pop("level_bracket")), r"monte_carlo\.level_bracket must give the two edges"),
        (broken(lambda b: b["monte_carlo"].update(level_bracket=[2.0, 0.5])), r"monte_carlo\.level_bracket must give the two edges"),
        (broken(lambda b: b["monte_carlo"].update(level_bracket=[0.5])), r"monte_carlo\.level_bracket must give the two edges"),
        (broken(lambda b: b["monte_carlo"].update(level_bracket=[0.0, HUGE])), r"monte_carlo\.level_bracket must give the two edges"),
        (broken(lambda b: b["monte_carlo"].update(level_bracket="wide")), r"monte_carlo\.level_bracket must give the two edges"),
        (broken(lambda b: b["monte_carlo"].pop("level_tolerance")), r"monte_carlo\.level_tolerance must be a positive number"),
        (broken(lambda b: b["monte_carlo"].update(level_tolerance=0.0)), r"monte_carlo\.level_tolerance must be a positive number"),
        # the settings of the correlation solve are required: a block without them is out of date
        (broken(without_correlation_solve), rf"monte_carlo\.correlation_seeds must give a whole seed for each of the teachers that solve their correlation, \('cev',\): {out_of_date}"),
        (broken(lambda b: b["monte_carlo"].pop("correlation_seeds")), rf"monte_carlo\.correlation_seeds must give a whole seed .*: {out_of_date}"),
        (broken(lambda b: b["monte_carlo"].update(correlation_seeds={})), r"monte_carlo\.correlation_seeds must give a whole seed"),
        (broken(lambda b: b["monte_carlo"].update(correlation_seeds=[ANCHOR_SEED])), r"monte_carlo\.correlation_seeds must give a whole seed"),
        (broken(lambda b: b["monte_carlo"]["correlation_seeds"].update(cev=1.5)), r"monte_carlo\.correlation_seeds must give a whole seed"),
        (broken(lambda b: b["monte_carlo"]["correlation_seeds"].update(cev=True)), r"monte_carlo\.correlation_seeds must give a whole seed"),
        (broken(lambda b: b["monte_carlo"].pop("correlation_bracket")), rf"monte_carlo\.correlation_bracket must give the two ends of the bracket of a solved shock correlation, 'rho_bs' then a correlation: {out_of_date}"),
        (broken(lambda b: b["monte_carlo"].update(correlation_bracket=[0.5, 1.0])), r"monte_carlo\.correlation_bracket must give the two ends"),  # the lower end is named: it is the correlation of each scenario
        (broken(lambda b: b["monte_carlo"].update(correlation_bracket=["rho_bs"])), r"monte_carlo\.correlation_bracket must give the two ends"),
        (broken(lambda b: b["monte_carlo"].update(correlation_bracket=["rho_bs", 1.5])), r"monte_carlo\.correlation_bracket must give the two ends"),
        (broken(lambda b: b["monte_carlo"].update(correlation_bracket=["rho_bs", CORRELATION_LIMITS[0]])), r"monte_carlo\.correlation_bracket must give the two ends"),  # an upper end above the lowest correlation a scenario can have
        (broken(lambda b: b["monte_carlo"].update(correlation_bracket=["rho_bs", HUGE])), r"monte_carlo\.correlation_bracket must give the two ends"),
        (broken(lambda b: b["monte_carlo"].update(correlation_bracket="rho_bs to 1")), r"monte_carlo\.correlation_bracket must give the two ends"),
        (broken(lambda b: b["monte_carlo"].pop("correlation_tolerance")), rf"monte_carlo\.correlation_tolerance must be a positive number: {out_of_date}"),
        (broken(lambda b: b["monte_carlo"].update(correlation_tolerance=0.0)), r"monte_carlo\.correlation_tolerance must be a positive number"),
        (broken(lambda b: b.pop("scenarios")), "scenarios must be a non-empty list"),
        (broken(lambda b: b.update(scenarios=[])), "scenarios must be a non-empty list"),
        (broken(lambda b: b.pop("scenarios_atm")), "scenarios_atm must be a non-empty list"),
        (broken(lambda b: b["scenarios"].append("base")), r"scenarios\[6\] is not an object"),
        (broken(lambda b: b["scenarios"][1].update(name="base")), r"scenarios\[1\]\.name must be a non-empty string, distinct"),
        (broken(lambda b: b["scenarios_atm"][3].pop("name")), r"scenarios_atm\[3\]\.name"),
        (broken(lambda b: b["scenarios"][0].pop("bs")), r"scenarios\[0\]\.bs: a scenario is a mapping"),
        (broken(lambda b: b["scenarios"][0]["bs"].pop("rho")), r"scenarios\[0\]\.bs: .*missing \['rho'\]"),
        (broken(lambda b: b["scenarios"][2]["bs"].update(sigma=None)), r"scenarios\[2\]\.bs: a scenario holds numbers"),
        (broken(lambda b: b["scenarios"][2]["bs"].update(sigma=HUGE)), r"scenarios\[2\]\.bs: a scenario holds finite numbers, got an integer beyond the range of a float for 'sigma'"),
        (broken(lambda b: b["scenarios"][4].update(teachers=[])), r"scenarios\[4\]\.teachers is not an object"),
        (broken(lambda b: b["scenarios_atm"][2]["teachers"].pop("cev")), r"scenarios_atm\[2\]\.teachers lacks \['cev'\]"),
        (broken(lambda b: first(b).update(heston=None)), r"scenarios\[0\]\.teachers\.heston is not an object"),
        (broken(lambda b: first(b)["heston"]["features"].pop("nu")), r"teachers\.heston\.features must give one finite number for each of"),
        (broken(lambda b: first(b)["cev"]["features"].update(elasticity=0.5)), r"teachers\.cev\.features"),
        (broken(lambda b: first(b)["merton"]["features"].update(sigma=None)), r"teachers\.merton\.features"),
        (broken(lambda b: first(b)["merton"]["features"].update(sigma=math.nan)), r"teachers\.merton\.features"),
        (broken(lambda b: first(b)["bs"]["features"].update(rho=True)), r"teachers\.bs\.features"),
        (broken(lambda b: first(b)["bs"]["features"].update(sigma=HUGE)), r"teachers\.bs\.features must give one finite number"),
        (broken(lambda b: first(b)["heston"]["features"].update(maturity=4.5)), r"teachers\.heston\.features\.maturity must be a whole number of years, at least one"),
        (broken(lambda b: first(b)["regime"]["features"].update(maturity=0)), r"teachers\.regime\.features\.maturity must be a whole number of years, at least one"),
        (broken(lambda b: first(b)["regime"].update(breaches="none")), r"teachers\.regime\.breaches must be a list of sentences"),
        (broken(lambda b: first(b)["bs"].update(inside_domain="yes")), r"teachers\.bs\.inside_domain must be true or false"),
        (broken(lambda b: first(b)["merton"].update(outside_domain=None)), r"teachers\.merton\.outside_domain must be a list of features of the teacher"),
        (broken(lambda b: first(b)["merton"].update(outside_domain="sigma")), r"teachers\.merton\.outside_domain must be a list of features of the teacher"),
        (broken(lambda b: first(b)["merton"].update(outside_domain=["beta"])), r"teachers\.merton\.outside_domain must be a list of features of the teacher"),  # a column of another teacher
        (broken(lambda b: first(b)["merton"].update(outside_domain=[3])), r"teachers\.merton\.outside_domain must be a list of features of the teacher"),
        (broken(lambda b: first(b)["merton"].update(inside_domain=False, outside_domain=["lam", "lam"])), r"teachers\.merton\.outside_domain must be a list of features of the teacher, each named once"),
        (broken(lambda b: first(b)["merton"].update(outside_domain=["lam"])), r"teachers\.merton\.outside_domain must be empty when inside_domain is true"),
        (broken(lambda b: first(b)["merton"].update(inside_domain=False)), r"teachers\.merton\.outside_domain must be empty when inside_domain is true and name one feature at least when it is false"),
        (broken(lambda b: first(b)["bates"].pop("derived")), r"teachers\.bates\.derived is not an object"),
        (broken(lambda b: first(b)["bates"]["derived"].update(average_variance="high")), r"teachers\.bates\.derived must give average_variance"),
        (broken(lambda b: first(b)["bates"]["derived"].pop("average_variance")), r"teachers\.bates\.derived must give average_variance"),  # an absent key is not a null
        (broken(lambda b: first(b)["bates"]["derived"].update(average_variance=None)), r"teachers\.bates\.derived must give average_variance, .*\(for bates: none\)\)"),
        (broken(lambda b: first(b)["bs"]["derived"].update(return_correlation=None)), r"teachers\.bs\.derived must give average_variance"),
        (broken(lambda b: first(b)["regime"]["derived"].update(correlation=HUGE)), r"teachers\.regime\.derived must give average_variance"),
        (broken(lambda b: first(b)["cev"]["derived"].pop("return_correlation")), r"teachers\.cev\.derived must give average_variance"),
        (broken(lambda b: first(b)["cev"]["derived"].pop("average_variance")), r"teachers\.cev\.derived must give average_variance"),
        (broken(lambda b: first(b)["cev"]["derived"].update(average_variance=0.0625)), r"teachers\.cev\.derived must give average_variance, .*\(for cev: average_variance, return_correlation\)"),
        # the instantaneous correlation written as the realised one: refused as out of date
        (broken(lambda b: first(b)["cev"]["derived"].update(return_correlation=0.5)), r"teachers\.cev\.derived must give .*\(for cev: average_variance, return_correlation\): a file that holds a number there is out of date"),
        (broken(lambda b: first(b)["cev"].pop("level")), r"scenarios\[0\]\.teachers\.cev\.level must be a positive number: a file of the first build"),
        (broken(lambda b: first(b, "scenarios_atm")["heston"].update(level=0.0)), r"scenarios_atm\[0\]\.teachers\.heston\.level must be a positive number"),
        (broken(lambda b: first(b, "scenarios_atm")["heston"].update(level=HUGE)), r"scenarios_atm\[0\]\.teachers\.heston\.level must be a positive number"),
        (broken(lambda b: first(b, "scenarios_atm")["heston"].update(level_se=-1e-4)), r"teachers\.heston\.level_se must be a non-negative number or null"),
        (broken(lambda b: first(b, "scenarios_atm")["heston"].update(level_se=HUGE)), r"teachers\.heston\.level_se must be a non-negative number or null"),
        (broken(lambda b: first(b, "scenarios_atm")["heston"].pop("level_se")), r"teachers\.heston\.level_se must be a non-negative number or null"),
        (broken(lambda b: first(b, "scenarios_atm")["merton"].update(level_evaluations=5.0)), r"teachers\.merton\.level_evaluations must be a whole number"),
        (broken(lambda b: first(b)["regime"].pop("smile")), r"teachers\.regime\.smile must give a number or null for each of"),
        (broken(lambda b: first(b)["regime"]["smile"].pop("barrier_vol_se")), r"teachers\.regime\.smile must give a number or null"),
        (broken(lambda b: first(b)["regime"]["smile"].update(atm_vol="flat")), r"teachers\.regime\.smile must give a number or null"),
        (broken(lambda b: first(b)["regime"]["smile"].update(atm_vol_se=HUGE)), r"teachers\.regime\.smile must give a number or null"),
        # correlation_solve: present in every entry, null exactly for the teachers whose correlation is a closed form
        (broken(lambda b: first(b)["cev"].pop("correlation_solve")), rf"scenarios\[0\]\.teachers\.cev\.correlation_solve is absent: {out_of_date}"),
        (broken(lambda b: first(b, "scenarios_atm")["bs"].pop("correlation_solve")), rf"scenarios_atm\[0\]\.teachers\.bs\.correlation_solve is absent: {out_of_date}"),
        (broken(lambda b: first(b)["cev"].update(correlation_solve=None)), r"teachers\.cev\.correlation_solve must give exactly \('shock_correlation', .*\): this teacher solves its correlation"),
        (broken(lambda b: first(b)["cev"].update(correlation_solve=0.56)), r"teachers\.cev\.correlation_solve must give exactly"),
        (broken(lambda b: first(b)["merton"].update(correlation_solve=dict(solve_of(b)))), r"teachers\.merton\.correlation_solve must be null: the correlation of this teacher is a closed form"),
        (broken(lambda b: first(b)["bs"].update(correlation_solve={})), r"teachers\.bs\.correlation_solve must be null"),
        (broken(lambda b: solve_of(b).pop("evaluations")), r"teachers\.cev\.correlation_solve must give exactly"),
        (broken(lambda b: solve_of(b).pop("realised_correlation_se")), r"teachers\.cev\.correlation_solve must give exactly"),
        (broken(lambda b: solve_of(b).update(level=0.19)), r"teachers\.cev\.correlation_solve must give exactly"),  # exactly: no sixth key
        (broken(lambda b: solve_of(b).update(shock_correlation=None)), r"correlation_solve\.shock_correlation must be a correlation in \[-0\.5, 1\]"),
        (broken(lambda b: solve_of(b).update(shock_correlation=1.5)), r"correlation_solve\.shock_correlation must be a correlation in \[-0\.5, 1\]"),
        (broken(lambda b: solve_of(b).update(shock_correlation=HUGE)), r"correlation_solve\.shock_correlation must be a correlation"),
        (broken(lambda b: shock_and_feature(b, -0.6)), r"correlation_solve\.shock_correlation must be a correlation in \[-0\.5, 1\]"),  # below the lowest equal pairwise correlation of three assets, though the feature repeats it
        (broken(lambda b: solve_of(b).update(shock_correlation_se=-1e-4)), r"correlation_solve\.shock_correlation_se must be a non-negative number or null"),
        (broken(lambda b: solve_of(b).update(shock_correlation_se="small")), r"correlation_solve\.shock_correlation_se must be a non-negative number or null"),
        (broken(lambda b: solve_of(b).update(evaluations=5.0)), r"correlation_solve\.evaluations must be a whole number"),
        (broken(lambda b: solve_of(b).update(evaluations=-1)), r"correlation_solve\.evaluations must be a whole number"),
        # a measured correlation is a correlation: within the limits of an equal pairwise correlation of three assets, on either side, up to the rounding of a measure
        (broken(lambda b: solve_of(b).update(realised_correlation=5.0)), r"correlation_solve\.realised_correlation must be a correlation in \[-0\.5, 1\]"),
        (broken(lambda b: solve_of(b).update(realised_correlation=-3.0)), r"correlation_solve\.realised_correlation must be a correlation in \[-0\.5, 1\]"),
        (broken(lambda b: solve_of(b).update(realised_correlation=CORRELATION_LIMITS[1] + 1e3 * ROUNDING)), r"correlation_solve\.realised_correlation must be a correlation"),
        (broken(lambda b: solve_of(b).update(realised_correlation=CORRELATION_LIMITS[0] - 1e3 * ROUNDING)), r"correlation_solve\.realised_correlation must be a correlation"),
        (broken(lambda b: solve_of(b).update(realised_correlation=None)), r"correlation_solve\.realised_correlation must be a correlation in \[-0\.5, 1\]"),
        (broken(lambda b: solve_of(b).update(realised_correlation=HUGE)), r"correlation_solve\.realised_correlation must be a correlation"),
        (broken(lambda b: solve_of(b).update(realised_correlation_se=None)), r"correlation_solve\.realised_correlation_se must be a non-negative number"),
        (broken(lambda b: solve_of(b).update(realised_correlation_se=-1e-4)), r"correlation_solve\.realised_correlation_se must be a non-negative number"),
        (broken(lambda b: solve_of(b).update(realised_correlation_se=HUGE)), r"correlation_solve\.realised_correlation_se must be a non-negative number"),
        # the features of the entry are those of its solve: the shock correlation is the rho of cev
        (broken(lambda b: solve_of(b).update(shock_correlation=0.6)), r"teachers\.cev\.correlation_solve\.shock_correlation must be the feature rho of the entry"),
        (broken(lambda b: first(b)["cev"]["features"].update(rho=b["scenarios"][0]["bs"]["rho"])), r"teachers\.cev\.correlation_solve\.shock_correlation must be the feature rho of the entry"),
        (broken(lambda b: b["scenarios_atm"].pop()), "scenarios and scenarios_atm must hold the same scenarios"),
        (broken(lambda b: b["scenarios_atm"].reverse()), "scenarios and scenarios_atm must hold the same scenarios"),
        (broken(lambda b: b["scenarios_atm"][5]["bs"].update(sigma=0.35)), "scenarios and scenarios_atm must hold the same scenarios"),
    )
    for doc, message in cases:
        with pytest.raises(ValueError, match=message) as err:
            anchors_from_metrics(doc)
        assert ANCHORS_HINT in str(err.value) and "scripts/run_teacher_anchors.py" in ANCHORS_HINT  # says what to run

    # what a breach of a solve leaves in the block is accepted: no standard error of the level, a volatility that could not be implied
    nulls = broken(lambda b: (first(b, "scenarios_atm")["cev"].update(level_se=None), first(b)["bs"]["smile"].update(barrier_vol=None, barrier_vol_se=None)))
    assert anchors_from_metrics(nulls) is nulls[ANCHORS_KEY]
    # and what a breach of a correlation solve, or a closed form of it, leaves: no standard error of the shock correlation; nothing evaluated
    unsolved = broken(lambda b: (solve_of(b).update(shock_correlation_se=None), first(b, "scenarios_atm")["cev"]["correlation_solve"].update(shock_correlation_se=0.0, evaluations=0, realised_correlation_se=0.0)))
    assert anchors_from_metrics(unsolved) is unsolved[ANCHORS_KEY]
    # a realised correlation measured at a limit carries the rounding of its sums, of either sign: that close to a limit it is on it
    for limit, side in zip(CORRELATION_LIMITS, (-1.0, 1.0)):
        rounded = broken(lambda b: solve_of(b).update(realised_correlation=limit + side * 0.5 * ROUNDING))
        assert anchors_from_metrics(rounded) is rounded[ANCHORS_KEY], limit
    # a further seed under correlation_seeds is left alone, like any further key
    assert anchors_from_metrics(broken(lambda b: b["monte_carlo"]["correlation_seeds"].update(sabr=1)))["monte_carlo"]["correlation_seeds"]["sabr"] == 1
    # entries without outside_domain are accepted: the key is optional for the reader. The comparisons of scripts/train_teachers.py carry it, and a
    # block rebuilt from them is read by the same function. Where the key is present it is checked (the cases above)
    copied = broken(lambda b: [entry.pop("outside_domain") for key in SCENARIO_KEYS.values() for scenario in b[key] for entry in scenario["teachers"].values()])
    assert anchors_from_metrics(copied) is copied[ANCHORS_KEY] and "outside_domain" not in first(copied[ANCHORS_KEY])["bs"]
    # an anchor outside its domain says where, and reads back
    moved = broken(lambda b: first(b)["merton"].update(inside_domain=False, outside_domain=["mu_j", "lam"]))
    assert anchors_from_metrics(moved) is moved[ANCHORS_KEY]
    # whole numbers of any size are whole numbers: nothing is converted to a float on the way
    assert anchors_from_metrics(broken(lambda b: b["monte_carlo"].update(seed=HUGE)))["monte_carlo"]["seed"] == HUGE


def test_anchors_of_the_metrics_file_are_those_of_the_maps():
    """The published block against the module: features from the recorded level and parameters, levels in closed form, statistics on their targets."""
    path = METRICS / "teacher_anchors.json"
    if not path.exists():
        pytest.skip("results/metrics/teacher_anchors.json not generated (run scripts/run_teacher_anchors.py)")
    try:
        block = anchors_from_metrics(json.loads(path.read_text()))
    except ValueError as err:
        pytest.skip(f"results/metrics/teacher_anchors.json is not laid out as build_anchors writes it now: {err}")
    params = ModelParameters.from_dict(block["parameters"])
    assert block["parameters_are_illustrative"] is (params == ILLUSTRATIVE_PARAMETERS)
    for rule, scenario, name, entry in _entries(block):
        label = (rule, scenario["name"], name)
        anchor = match(name, scenario["bs"], params, entry["level"], _shock(entry))
        assert_json_close({str(label): {"features": entry["features"], "derived": entry["derived"]}}, {str(label): {"features": dict(anchor.features), "derived": derived(name, anchor.features)}})
        assert entry["breaches"][: len(anchor.breaches)] == list(anchor.breaches), label
        solve = entry["correlation_solve"]
        correlation_breach = solve is not None and solve["shock_correlation_se"] is None  # no shock correlation in its bracket
        level_breach = len(entry["breaches"]) - len(anchor.breaches) - correlation_breach  # the breaches of the solves come after those of the map
        assert level_breach in (0, 1), label
        if has_closed_form_level(name, rule):
            assert entry["level"] == scenario["bs"]["sigma"] and entry["level_se"] == 0.0 and entry["level_evaluations"] == 0 and not level_breach, label
        elif level_breach:
            assert entry["level_se"] is None, label
        else:
            value, se = _statistic(rule, entry["smile"])
            assert entry["level_evaluations"] > 0 and abs(value - scenario["bs"]["sigma"]) <= 2.0 * LEVEL_XTOL * se / entry["level_se"], label
        if solve is not None and solve["evaluations"] and not correlation_breach:  # a solved shock correlation: the realised correlation recorded sits on rho_BS, read on the random numbers of the solve
            assert scenario["bs"]["rho"] <= solve["shock_correlation"] <= 1.0, label
            assert abs(solve["realised_correlation"] - scenario["bs"]["rho"]) <= IN_SAMPLE_SE * solve["realised_correlation_se"] + block["monte_carlo"]["correlation_tolerance"], label


def test_rule_sentences_and_module_conventions():
    assert isinstance(MATCHING_RULES, tuple) and all(isinstance(s, str) and s.endswith(".") for s in MATCHING_RULES)
    assert tuple(RULES) == RULE_NAMES == ("variance", "atm") and all(isinstance(s, str) and s.endswith(".") for s in RULES.values())
    assert dict(SCENARIO_KEYS) == {"variance": "scenarios", "atm": "scenarios_atm"}
    assert not _long_numbers([*MATCHING_RULES, *RULES.values()])  # the sentences are published under keys a site guard reads: no number of four digits or more
    for name in TEACHER_NAMES:  # every teacher has the sentence of its map
        assert any(s.startswith(f"{name}: ") for s in MATCHING_RULES), name
    assert any("not clipped silently" in s for s in MATCHING_RULES) and any("return_correlation" in s for s in MATCHING_RULES)
    assert any("rho_sv_index" in s and "assumption" in s for s in MATCHING_RULES) and any("without jumps only" in s for s in MATCHING_RULES)
    assert "log-contract variance" in RULES["variance"] and "cev" in RULES["variance"] and "at-the-money" in RULES["atm"]
    assert all(SCENARIO_KEYS[rule] in RULES[rule] for rule in RULE_NAMES)
    with pytest.raises(TypeError):
        RULES["skew"] = "equal skew"  # read-only
    # one correlation convention for the six teachers, said under both rules: rho_BS realised, in closed form for five, solved for cev
    assert all("the realised correlation of every teacher is rho_BS" in s and "in closed form for bs, merton, heston, bates and regime" in s and "correlation_solve" in s for s in RULES.values())
    cev_map = [s for s in MATCHING_RULES if s.startswith("cev: ")]
    assert len(cev_map) == 1 and all(words in cev_map[0] for words in ("shock correlation", "correlation of its Brownian motions", "solved, between rho_BS and 1", "in closed form"))
    assert any("monte_carlo.correlation_seeds" in s and "correlation_solve" in s and "delta" in s and "the level again at the solved shock correlation" in s for s in MATCHING_RULES)
    # the realised correlation an anchor records is said for what it is: read on the random numbers of the solve, its distance to rho_BS checks
    # nothing; its standard error is the error of the rule, the one other paths meet
    recording = [s for s in MATCHING_RULES if "correlation_solve records" in s]
    assert len(recording) == 1 and all(
        words in recording[0]
        for words in (
            "The measure is read on the random numbers the shock correlation was solved on",
            "when the rule is met it sits on rho_BS",
            "its distance to rho_BS is no check of the rule",
            "Its standard error is the error of the rule",
            "on paths no solve has seen",
        )
    )
    assert any("no level or no shock correlation in the bracket" in s for s in MATCHING_RULES)
    # nothing says that the correlation of cev is left unmatched or unmeasured: not the published sentences, not the module, not the teacher
    cev_teacher = get_teacher("cev")
    published = " ".join([*MATCHING_RULES, *RULES.values(), *cev_teacher.assumptions])
    sources = Path(anchors.__file__).read_text() + Path(import_module("autocall.surrogate.teachers.cev").__file__).read_text()
    for stale in ("not matched", "slightly lower", "do not measure", "nothing here measures", "it is not measured", "holds a correlation difference", "is a correlation difference", "not exactly that of the annual"):
        assert stale not in published and stale not in sources, stale
    assert VOLATILITY_FLOOR == bs.SIGMA_FLOOR and anchors.CORRELATION_LIMITS is CORRELATION_LIMITS
    assert LEVEL_BRACKET[0] < 1.0 < LEVEL_BRACKET[1] and 0.0 < SLOPE_MIN_STEP < LEVEL_XTOL < 1e-5
    assert CORRELATION_BRACKET == ("rho_bs", CORRELATION_LIMITS[1]) and 0.0 < CORRELATION_SLOPE_MIN_STEP < CORRELATION_XTOL < 1e-5 < CORRELATION_SLOPE_STEP < 1e-3
    assert CORRELATION_SEED_OFFSET >= len(TEACHER_NAMES) and OTHER_SEED not in range(ANCHOR_SEED, ANCHOR_SEED + CORRELATION_SEED_OFFSET + len(TEACHER_NAMES))  # a correlation seed is no level seed of its block
    assert CORRELATION_SOLVE_KEYS == tuple(f.name for f in dataclasses.fields(CorrelationSolve))[:-1] and dataclasses.fields(CorrelationSolve)[-1].name == "breaches"
    for name in TEACHER_NAMES:
        names = FEATURE_NAMES[name]
        assert len(set(names)) == len(names) and set(REQUIRED_FEATURES) < set(names) and names[-1] == "maturity" and "rho" in names
        assert set(names) == set(get_teacher(name).names)
    assert FEATURE_NAMES["bs"] == BS.names

    # no model module at import time: the teachers are reached inside the functions
    def top_level(node):
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                yield child
                yield from top_level(child)

    imported = set()
    for node in top_level(ast.parse(Path(anchors.__file__).read_text())):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imported |= {part for alias in node.names for part in alias.name.split(".")}
            imported |= set((getattr(node, "module", None) or "").split("."))
    assert "get_teacher" in imported and not imported & set(MODEL_NAMES)


# On the samplers


def _log_performances(name: str, features: dict, years: int = 1) -> np.ndarray:
    """ln(S_a(T) / S_a(0)) of the three assets at T = `years`, (3, SAMPLE_PATHS) independent paths of the sampler of `name` (no antithetic pairing)."""
    module = import_module(f"autocall.surrogate.teachers.{name}")
    x = torch.as_tensor(feature_row(module.TEACHER, features)[None, :])
    perf = module.sample_assets(x, years, SAMPLE_PATHS, torch.Generator().manual_seed(SAMPLE_SEED), antithetic=False)
    assert perf.shape == (N_ASSETS, 1, SAMPLE_PATHS, years)
    return torch.log(perf[:, 0, :, -1]).numpy()


def _variance_and_covariance(x: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    """(mean, standard error) of the variance of a row of x (3, n) and of the covariance of two rows, averaged over the assets and the pairs."""
    d = x - x.mean(axis=1, keepdims=True)
    return mc_estimate((d**2).mean(axis=0)), mc_estimate((d[0] * d[1] + d[0] * d[2] + d[1] * d[2]) / 3.0)


def test_merton_sampler_has_the_variance_and_the_correlation_announced(block):
    """Annual log-returns of the Merton sampler: for this model their variance is the expected realised variance and their correlation the realised one."""
    for rule in RULE_NAMES:
        entry = block[SCENARIO_KEYS[rule]][0]["teachers"]["merton"]
        target = entry["level"] ** 2
        (variance, variance_se), (covariance, covariance_se) = _variance_and_covariance(_log_performances("merton", entry["features"]))
        assert abs(variance - target) <= N_SE * variance_se, rule
        assert abs(covariance - BASE_POINT["rho"] * target) <= N_SE * covariance_se, rule
        # the correlation of the Gaussian shocks is not rho_BS: the jumps on common dates are worth many standard errors
        assert covariance - entry["features"]["rho"] * target > 10 * covariance_se, rule
        assert entry["derived"]["correlation"] == entry["features"]["rho"] < BASE_POINT["rho"]


@pytest.mark.parametrize("name", ["heston", "bates"])
def test_stochastic_volatility_samplers_have_the_realised_correlation_announced(block, name):
    """Half the variance of the log-ratio of two assets is the expected realised variance less the expected realised covariance.

    ln S_a - ln S_b holds only what the two assets do not share: the variance factor and the mean jumps on common dates cancel. What is left is a martingale whose expected
    square over a year is 2 (1 - c) times the expected variance of the Gaussian shocks, c their correlation, also in the QE scheme (exact mean variance at every step) and for the jump sizes.
    At an anchor (1 - c) (s^2 - M) = (1 - rho_BS) s^2, so the statistic reads rho_BS given the realised variance s^2.
    """
    for rule in RULE_NAMES:
        entry = block[SCENARIO_KEYS[rule]][0]["teachers"][name]
        f, s = entry["features"], entry["level"]
        y = _log_performances(name, f)
        ratios = np.stack([y[0] - y[1], y[0] - y[2], y[1] - y[2]])
        value, se = mc_estimate(0.5 * (ratios**2).mean(axis=0))
        assert abs(value - (1.0 - BASE_POINT["rho"]) * s**2) <= N_SE * se, rule
        # it tells the correlation of the asset Brownian motions from the residual correlation, the column of the teacher
        shocks = s**2 - _jump_terms(f)[1] if name == "bates" else s**2
        assert abs(value - (1.0 - f["rho"]) * shocks) > 50 * se and f["rho"] < BASE_POINT["rho"], rule
        assert f["rho_sv"] < 0.0 and entry["derived"]["return_correlation"] == pytest.approx(BASE_POINT["rho"], abs=1e-12)


def test_regime_sampler_has_the_variance_and_the_correlation_announced(block):
    for rule in RULE_NAMES:
        entry = block[SCENARIO_KEYS[rule]][0]["teachers"]["regime"]
        f = entry["features"]
        (variance, variance_se), (covariance, covariance_se) = _variance_and_covariance(_log_performances("regime", f))
        # The variance of a year is random, sigma^2 (1 + (g^2 - 1) c / 12) with c crisis months, and half of it is a drift common to
        # the assets: the log-returns carry Var(variance of the year) / 4 on top of the matched variance and covariance.
        share = f["crisis_share"]
        p11 = 1.0 - 1.0 / f["crisis_months"]
        p01 = share * (1.0 - p11) / (1.0 - share)
        lags = np.arange(1, 12)
        count_variance = share * (1.0 - share) * (12 + 2 * np.sum((12 - lags) * (p11 - p01) ** lags))  # stationary chain: Cov(I_m, I_m+k) = p (1 - p) (p11 - p01)^k
        convexity = (f["sigma"] ** 2 * (f["vol_ratio"] ** 2 - 1.0) / 12) ** 2 * count_variance / 4
        target = entry["level"] ** 2
        assert 0.0 < convexity < 0.01 * target
        assert abs(variance - (target + convexity)) <= N_SE * variance_se, rule
        assert abs(covariance - (BASE_POINT["rho"] * target + convexity)) <= N_SE * covariance_se, rule


def test_cev_sampler_has_the_realised_correlation_rho_bs_at_its_solved_shock_correlation_and_derived_claims_none(block):
    """The correlation rule of cev, on paths of another seed: at its anchors the realised correlation of the sampler is rho_BS.

    The realised covariance is rho times the sum over the steps of sigma_a sigma_b, below rho times the sum of sigma_a^2 whenever the two local volatilities differ:
    the shortfall depends on where the paths go, so there is no closed form and the anchors carry a solved rho. Measured on the scheme of `_cev_realised`
    (checked against the sampler), on paths that neither solve of the block has seen.
    """
    cev = import_module("autocall.surrogate.teachers.cev")
    n_paths = QUICK_ANCHOR_PATHS
    for rule in RULE_NAMES:
        scenario = block[SCENARIO_KEYS[rule]][0]
        entry = scenario["teachers"]["cev"]
        f, rho_bs, years, solve = entry["features"], scenario["bs"]["rho"], scenario["bs"]["maturity"], entry["correlation_solve"]
        assert f["rho"] == solve["shock_correlation"] == entry["derived"]["correlation"] > rho_bs and f["beta"] < 1.0  # the map: the correlation of the Brownian motions is the solved one
        assert entry["derived"]["return_correlation"] is None and entry["derived"]["average_variance"] is None, rule

        variance, covariance, y = _cev_realised(f, n_paths, SAMPLE_SEED)
        row = torch.as_tensor(feature_row(cev.TEACHER, f)[None, :])
        sampled = torch.log(cev.sample_assets(row, years, n_paths, torch.Generator().manual_seed(SAMPLE_SEED), antithetic=False)[:, 0, :, -1]).numpy()
        np.testing.assert_allclose(y, sampled - (f["rate"] - f["div"]) * years, rtol=0, atol=1e-10)  # the recursion is the sampler, path by path
        moments = cev.realised_moments(row, years, n_paths, torch.Generator().manual_seed(SAMPLE_SEED), antithetic=False)  # and its step sums are those of the module
        np.testing.assert_allclose(moments[0][0].numpy(), variance, rtol=1e-11)
        np.testing.assert_allclose(moments[1][0].numpy(), covariance, rtol=1e-9)

        assert np.all(covariance <= f["rho"] * variance * (1.0 + 1e-12))  # path by path, never above
        mean_variance, variance_se = mc_estimate(variance)
        smile = entry["smile"]  # the realised variance is what the log-contract variance of the entry measures
        assert abs(mean_variance / years - smile["log_contract_variance"]) <= N_SE * math.hypot(variance_se / years, smile["log_contract_variance_se"]), rule
        realised = covariance.mean() / mean_variance
        realised_se = mc_estimate(covariance - realised * variance)[1] / mean_variance  # delta method on a ratio of means
        # the correlation rule: rho_BS, within the noise of these paths and of the sample the shock correlation was solved on
        assert abs(realised - rho_bs) <= N_SE * math.hypot(realised_se, solve["realised_correlation_se"]), (rule, realised, realised_se)
        # and the check tells the two correlations apart: the Brownian motions are correlated above rho_BS by many standard errors
        assert f["rho"] - realised > 10 * realised_se, (rule, realised, realised_se)

    # at the Black-Scholes limit the three volatilities never differ and the same statistic is rho itself; `derived` does not single the limit out
    limit = {**block["scenarios"][0]["teachers"]["cev"]["features"], "beta": 1.0}
    variance, covariance, _ = _cev_realised(limit, 64, SAMPLE_SEED)
    np.testing.assert_allclose(covariance, limit["rho"] * variance, rtol=1e-12)
    np.testing.assert_allclose(variance, limit["sigma"] ** 2 * limit["maturity"], rtol=1e-12)
    assert derived("cev", limit) == {"average_variance": None, "correlation": limit["rho"], "return_correlation": None}
