"""Tests for the generic machinery of `autocall.surrogate.teachers`, against the Black-Scholes pipeline.

Monte Carlo comparisons are exact where the same paths are drawn (fixed seeds, same call order) and in
standard errors otherwise. The toy teacher is Black-Scholes behind shuffled columns, with a second correlation
column nothing prices, so it covers what the Black-Scholes teacher cannot: columns found by name, two
`sqrt_one_minus` features, hard limits and scheme settings.
"""

import ast
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from autocall.analysis.config import TARGET_PRICE
from autocall.product import mc_estimate
from autocall.surrogate import data as legacy
from autocall.surrogate import simulate, teachers
from autocall.surrogate.data import AUTOCALL_TRIGGER, COUPON_BARRIER, FEATURES, N_ASSETS, Domain, sobol_params
from autocall.surrogate.model import Architecture, SurrogateMLP
from autocall.surrogate.payoff import cashflow_components
from autocall.surrogate.teachers import (
    BARRIER,
    BS_FEATURES,
    CORRELATION_LIMITS,
    DIV,
    LEG_KEYS,
    MATURITY,
    MODEL_KEYS,
    RATE,
    TEACHER_NAMES,
    Feature,
    Teacher,
    TeacherMLP,
    boundary_mask,
    bs,
    bs_columns,
    correlation_feature,
    design,
    get_teacher,
    jump_compensator,
    load_teacher_model,
    mc_legs,
    path_diagnostics,
    path_legs,
    sample_jump_counts,
    save_teacher_model,
    training_labels,
)
from autocall.surrogate.train import TrainConfig, train_surrogate

BS = get_teacher("bs")
needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available on this machine")

TOY_CALLS: list[dict] = []  # scheme settings received by the toy sampler, one entry per call


def _toy_worst_of(x, n_obs, n_paths, generator, antithetic=True, **scheme):
    """Black-Scholes worst-of read from the toy's columns; draws the normals of the published sampler."""
    TOY_CALLS.append(scheme)
    sigma, rho, rate, div = TOY.columns(x, "sigma", "rho", "rate", "div")
    return simulate.sample_worst_of(sigma, rho, rate, div, n_obs, n_paths, generator, N_ASSETS, antithetic)


def _toy_bs_limit(bs_rows):
    cols = bs_columns(bs_rows)
    return TOY.rows(**cols, rho_crisis=cols["rho"])


TOY = Teacher(
    name="toy",
    label="Black-Scholes behind shuffled columns",
    features=(RATE, Feature("sigma", 0.10, 0.45, hard_lo=0.05), BARRIER, correlation_feature("rho"), correlation_feature("rho_crisis", 0.2, 0.9), DIV, MATURITY),
    sampler=_toy_worst_of,
    scheme={"kind": "exact"},
    assumptions=("test double: the second correlation is priced by no one",),
    bs_limit=_toy_bs_limit,
)

# Rows in the Black-Scholes order (sigma, rho, rate, div, barrier, maturity).
DIAG_POINTS = np.array([
    [0.25, 0.5, 0.02, 0.025, 0.60, 5.0],  # mid-domain note
    [0.40, 0.2, 0.00, 0.030, 0.70, 3.0],  # volatile and weakly correlated: frequent knock-in
    [0.10, 0.9, 0.01, 0.000, 0.40, 2.0],  # quiet and short: the barrier is out of reach
])


# Black-Scholes teacher against the functions of the Black-Scholes pipeline


def test_bs_box_design_and_boundary_reproduce_the_legacy_ones():
    d = Domain()
    assert BS.names == FEATURES == BS_FEATURES and BS.dim == len(FEATURES)
    assert np.array_equal(BS.lo, d.lo) and np.array_equal(BS.hi, d.hi)
    for widen in (0.0, 0.05, 0.25, 0.75, -0.02):  # at 0.75 the volatility floor and both correlation limits bind
        wide = d.resized(widen)
        lo, hi = BS.box(widen)
        assert np.array_equal(lo, wide.lo) and np.array_equal(hi, wide.hi), widen
        assert BS.box_dict(widen) == wide.as_dict()
    assert BS.as_dict()["domain"] == d.as_dict()

    assert np.array_equal(design(BS, 256, 5), sobol_params(256, 5))
    assert np.array_equal(design(BS, 256, 5, widen=0.05), sobol_params(256, 5, d.resized(0.05)))

    x = sobol_params(1024, 5)
    assert np.array_equal(boundary_mask(BS, x), legacy.boundary_mask(x))
    assert np.array_equal(boundary_mask(BS, x, 0.25), legacy.boundary_mask(x, d, 0.25))
    assert 0.0 < boundary_mask(BS, x).mean() < 1.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_bs_training_labels_equal_the_legacy_ones_exactly(dtype):
    x = sobol_params(64, 3, Domain().resized(0.05))
    for chunk in (2_000_000, 160):  # one chunk, then ten points per chunk: the generator is consumed in the same order
        y, var = training_labels(BS, x, 16, 7, dtype=dtype, paths_per_chunk=chunk)
        y_ref, var_ref = legacy.training_labels(x, 16, 7, dtype=dtype, paths_per_chunk=chunk)
        assert y.shape == var.shape == (64, 2)
        assert np.array_equal(y, y_ref) and np.array_equal(var, var_ref)
    y, var = training_labels(BS, x, 16, 7)
    y_ref, var_ref = legacy.training_labels(x, 16, 7)
    assert np.array_equal(y, y_ref) and np.array_equal(var, var_ref)


def test_bs_mc_legs_equal_the_legacy_ones_exactly():
    x = sobol_params(4, 0)
    for n_paths, chunk in ((4000, 1_000_000), (2500, 1000)):  # one chunk, then 500 + 500 + 250 pairs
        got = mc_legs(BS, x, n_paths, 100, paths_per_chunk=chunk)
        ref = legacy.mc_legs(x, n_paths, 100, paths_per_chunk=chunk)
        assert tuple(got) == tuple(ref) == LEG_KEYS
        for key in LEG_KEYS:
            assert np.array_equal(got[key], ref[key]), key
    for bad in (3, 2):  # odd, then too few pairs for a variance
        with pytest.raises(ValueError, match="n_paths"):
            mc_legs(BS, x, bad, 100)
    with pytest.raises(ValueError, match="rows must be"):
        mc_legs(BS, x[:, :5], 64, 100)


def test_variance_estimates_of_a_constant_leg_are_floored_at_zero():
    """Volatility at its floor and a forward above the trigger: every leg is the same number exp(-r) on every path,
    so S2 - h m^2 is a rounding residue of either sign. The generic functions return zero where the pipeline
    function is negative and its value elsewhere.
    """
    rate = 0.05 - 1e-4 * np.arange(24)
    x = BS.rows(sigma=bs.SIGMA_FLOOR, rho=0.5, rate=rate, div=0.0, barrier=0.6, maturity=3)
    for n_paths, chunk in ((2000, 1_000_000), (2500, 600)):  # one chunk, then 300 + 300 + 300 + 300 + 50 pairs
        got = mc_legs(BS, x, n_paths, 0, paths_per_chunk=chunk)
        ref = legacy.mc_legs(x, n_paths, 0, paths_per_chunk=chunk)
        d = path_diagnostics(BS, x, n_paths, 0, paths_per_chunk=chunk)
        assert all(np.array_equal(p, [1.0, 0.0, 0.0]) for p in d["end_probability"])
        for leg in ("A", "K"):
            np.testing.assert_allclose(got[leg], np.exp(-rate), rtol=1e-12, atol=0)
            assert np.array_equal(got[leg], ref[leg])
            assert np.all(got[f"var_{leg}"] >= 0.0)
            assert np.array_equal(got[f"var_{leg}"], np.maximum(ref[f"var_{leg}"], 0.0))
        assert np.array_equal(got["cov_AK"], ref["cov_AK"])
        for key in LEG_KEYS:
            assert np.array_equal(d[key], got[key]), key
    # the floor does not turn a NaN into a zero variance
    nan = mc_legs(BS, BS.rows(sigma=0.2, rho=0.5, rate=math.nan, div=0.0, barrier=0.6, maturity=3), 64, 0)
    assert all(np.isnan(nan[key][0]) for key in LEG_KEYS)


def test_bs_module_wraps_the_published_sampler():
    rows = sobol_params(8, 1)
    x = torch.as_tensor(rows)
    sigma, rho, rate, div = (x[:, FEATURES.index(n)] for n in ("sigma", "rho", "rate", "div"))

    def gen():
        return torch.Generator().manual_seed(4)

    assets = bs.sample_assets(x, 5, 64, gen())
    assert assets.shape == (N_ASSETS, 8, 64, 5) and assets.dtype == x.dtype
    assert torch.equal(assets, simulate.sample_basket(sigma, rho, rate, div, 5, 64, gen()))
    worst = bs.sample_worst_of(x, 5, 64, gen())
    assert worst.shape == (8, 64, 5)
    assert torch.equal(worst, assets.amin(dim=0)) and torch.equal(worst, simulate.sample_worst_of(sigma, rho, rate, div, 5, 64, gen()))
    assert bs.sample_assets(x, 5, 33, gen(), antithetic=False).shape == (N_ASSETS, 8, 33, 5)
    assert BS.sampler is bs.sample_worst_of and BS.bs_limit is bs.bs_limit

    limit = bs.bs_limit(rows)
    assert np.array_equal(limit, rows) and limit is not rows
    with pytest.raises(ValueError, match="even number of paths"):
        bs.sample_assets(x, 5, 63, gen())
    for sampler in (bs.sample_assets, bs.sample_worst_of):
        with pytest.raises(TypeError, match="no scheme setting"):
            sampler(x, 5, 64, gen(), steps_per_year=12)


# Feature and Teacher


def test_feature_validation():
    assert Feature("a", 0.0, 1.0).transform == "identity"
    for kwargs, match in (
        ({"lo": 1.0, "hi": 1.0}, "lo < hi"),
        ({"lo": 2.0, "hi": 1.0}, "lo < hi"),
        ({"lo": 0.0, "hi": math.inf}, "lo < hi"),
        ({"lo": 0.0, "hi": 1.0, "transform": "log"}, "unknown transform"),
        ({"lo": 0.0, "hi": 1.0, "hard_lo": 0.5}, "hard limits"),
        ({"lo": 0.0, "hi": 1.0, "hard_hi": 0.5}, "hard limits"),
        ({"lo": 0.5, "hi": 2.0, "integer": True}, "whole-number"),
        ({"lo": 0.0, "hi": 1.0, "transform": "sqrt_one_minus"}, "hard_hi <= 1"),
    ):
        with pytest.raises(ValueError, match=match):
            Feature("a", **kwargs)
    with pytest.raises(ValueError, match="needs a name"):
        Feature("", 0.0, 1.0)
    rho = correlation_feature("rho_crisis", 0.2, 0.9)
    assert (rho.lo, rho.hi, rho.transform) == (0.2, 0.9, "sqrt_one_minus")
    assert (rho.hard_lo, rho.hard_hi) == CORRELATION_LIMITS == (-1.0 / (N_ASSETS - 1), 1.0)
    d = Domain()
    assert [(f.name, f.lo, f.hi) for f in (RATE, DIV, BARRIER, MATURITY)] == [(n, *getattr(d, n)) for n in ("rate", "div", "barrier", "maturity")]
    assert MATURITY.integer and not (RATE.integer or DIV.integer or BARRIER.integer)


def _teacher(features, **changes) -> Teacher:
    kwargs = {"name": "t", "label": "T", "features": features, "sampler": _toy_worst_of, "scheme": {"kind": "exact"}, "assumptions": ("none",), "bs_limit": _toy_bs_limit}
    return Teacher(**{**kwargs, **changes})


def test_teacher_validation_and_column_lookup():
    sigma = Feature("sigma", 0.1, 0.4)
    t = _teacher([sigma, RATE, DIV, BARRIER, MATURITY])
    assert isinstance(t.features, tuple) and t.names == ("sigma", "rate", "div", "barrier", "maturity") and t.dim == 5
    assert t.column("barrier") == 3 and t.column("maturity") == t.dim - 1
    with pytest.raises(ValueError, match="no feature 'vol'"):
        t.column("vol")
    x = np.arange(10.0).reshape(2, 5)
    barrier, first = t.columns(x, "barrier", "sigma")
    assert np.array_equal(barrier, x[:, 3]) and np.array_equal(first, x[:, 0])
    with pytest.raises(TypeError):
        t.scheme["kind"] = "qe"

    for features, match in (
        ((RATE, RATE, DIV, BARRIER, MATURITY), "duplicate feature names"),
        ((sigma, RATE, DIV, MATURITY), "missing the features"),
        ((MATURITY, RATE, DIV, BARRIER), "last feature"),
        ((RATE, DIV, BARRIER, Feature("maturity", 2, 8)), "integer one"),
        ((RATE, DIV, BARRIER, Feature("maturity", 0, 8, integer=True)), "at least one annual observation"),
        ((RATE, DIV, BARRIER, Feature("steps", 1, 4, integer=True), MATURITY), "only 'maturity' is an integer feature"),
    ):
        with pytest.raises(ValueError, match=match):
            _teacher(features)
    with pytest.raises(ValueError, match="'kind'"):
        _teacher(t.features, scheme={"steps_per_year": 12})
    with pytest.raises(ValueError, match="needs a name"):
        _teacher(t.features, name="")
    for changes in ({"sampler": None}, {"bs_limit": "identity"}, {"assumptions": "one string"}, {"features": ("rate", "div")}, {"features": ()}):
        with pytest.raises(TypeError):
            _teacher(t.features, **changes)


def test_box_respects_the_hard_limits_and_never_widens_the_maturity():
    lo, hi = TOY.box()
    assert np.array_equal(lo, TOY.lo) and np.array_equal(hi, TOY.hi)
    assert TOY.box_dict()["maturity"] == [2, 8] and all(isinstance(v, int) for v in TOY.box_dict(0.3)["maturity"])

    lo, hi = (dict(zip(TOY.names, v)) for v in TOY.box(0.05))
    assert (lo["sigma"], hi["sigma"]) == pytest.approx((0.10 - 0.05 * 0.35, 0.45 + 0.05 * 0.35))
    assert (lo["rho"], hi["rho"]) == pytest.approx((-0.05, 1.0)) and hi["rho"] == 1.0
    assert (lo["rho_crisis"], hi["rho_crisis"]) == pytest.approx((0.2 - 0.05 * 0.7, 0.9 + 0.05 * 0.7))
    assert (lo["rate"], hi["rate"]) == pytest.approx((-0.01 - 0.05 * 0.06, 0.05 + 0.05 * 0.06))
    assert (lo["maturity"], hi["maturity"]) == (2.0, 8.0)

    lo, hi = (dict(zip(TOY.names, v)) for v in TOY.box(0.75))
    assert lo["sigma"] == 0.05 and hi["sigma"] == pytest.approx(0.45 + 0.75 * 0.35)  # the floor binds below, nothing above
    assert (lo["rho"], hi["rho"]) == CORRELATION_LIMITS  # both limits bind
    assert hi["rho_crisis"] == 1.0 and lo["rho_crisis"] == pytest.approx(0.2 - 0.75 * 0.7)  # one limit binds
    assert (lo["barrier"], hi["barrier"]) == pytest.approx((0.40 - 0.75 * 0.40, 0.80 + 0.75 * 0.40))  # no hard limit
    assert (lo["maturity"], hi["maturity"]) == (2.0, 8.0)
    with pytest.raises(ValueError, match="empty"):
        TOY.box(-0.6)

    x = design(TOY, 512, 9, widen=0.5)
    assert x.shape == (512, TOY.dim) and TOY.contains(x, widen=0.5).all()
    assert set(np.unique(x[:, -1])) == set(range(2, 9))
    inside = TOY.contains(x)
    assert 0 < inside.sum() < 512
    assert TOY.contains(design(TOY, 512, 9)).all()
    assert not np.array_equal(design(TOY, 512, 9), design(TOY, 512, 10))


def test_rows_and_description():
    x = TOY.rows(rate=0.02, sigma=[0.2, 0.3], barrier=0.6, rho=0.5, rho_crisis=0.7, div=0.0, maturity=5)
    assert x.shape == (2, TOY.dim) and x.dtype == float
    assert x[:, TOY.column("sigma")].tolist() == [0.2, 0.3] and x[:, TOY.column("rho_crisis")].tolist() == [0.7, 0.7] and x[:, -1].tolist() == [5.0, 5.0]
    with pytest.raises(ValueError, match="missing \\['div'\\]"):
        TOY.rows(rate=0.02, sigma=0.2, barrier=0.6, rho=0.5, rho_crisis=0.7, maturity=5)
    with pytest.raises(ValueError, match="unknown \\['vol'\\]"):
        TOY.rows(rate=0.02, sigma=0.2, barrier=0.6, rho=0.5, rho_crisis=0.7, div=0.0, maturity=5, vol=0.2)
    with pytest.raises(ValueError, match="Black-Scholes rows"):
        bs_columns(np.zeros((2, 5)))

    d = TOY.as_dict()
    assert json.loads(json.dumps(d, allow_nan=False)) == d
    assert d["name"] == "toy" and d["features"] == list(TOY.names) and d["integer_features"] == ["maturity"]
    assert d["transforms"]["rho_crisis"] == "sqrt_one_minus" and d["transforms"]["sigma"] == "identity"
    assert d["domain"] == TOY.box_dict() and d["domain"]["rho_crisis"] == [0.2, 0.9]
    assert d["hard_limits"]["rate"] == [None, None] and d["hard_limits"]["sigma"] == [0.05, None] and d["hard_limits"]["rho"] == list(CORRELATION_LIMITS)
    assert d["scheme"] == {"kind": "exact"} and d["assumptions"] == list(TOY.assumptions)
    d["scheme"]["kind"] = "changed"
    assert TOY.scheme["kind"] == "exact"


def test_generic_functions_find_the_columns_by_name():
    """The toy teacher holds the Black-Scholes columns in another order: same notes, same normals, same numbers."""
    x = sobol_params(8, 2)
    xt = TOY.bs_limit(x)
    assert xt.shape == (8, TOY.dim)
    for name in FEATURES:
        assert np.array_equal(xt[:, TOY.column(name)], x[:, FEATURES.index(name)])
    assert np.array_equal(xt[:, TOY.column("rho_crisis")], x[:, FEATURES.index("rho")])

    got, ref = mc_legs(TOY, xt, 2000, 31), legacy.mc_legs(x, 2000, 31)
    for key in LEG_KEYS:
        assert np.array_equal(got[key], ref[key]), key
    y, var = training_labels(TOY, xt, 16, 5)
    y_ref, var_ref = legacy.training_labels(x, 16, 5)
    assert np.array_equal(y, y_ref) and np.array_equal(var, var_ref)
    a, k = path_legs(TOY, torch.as_tensor(xt), 32, torch.Generator().manual_seed(1))
    a_ref, k_ref = legacy.path_legs(torch.as_tensor(x), 32, torch.Generator().manual_seed(1))
    assert a.shape == (8, 32) and torch.equal(a, a_ref) and torch.equal(k, k_ref)

    with pytest.raises(ValueError, match="rows must be"):
        path_legs(TOY, torch.as_tensor(x), 32, torch.Generator().manual_seed(1))  # six columns given to a seven-column teacher
    wrong_shape = replace(TOY, sampler=lambda x, n_obs, n_paths, generator, antithetic=True: torch.ones(N_ASSETS, x.shape[0], n_paths, n_obs))
    with pytest.raises(ValueError, match="the sampler returned shape"):
        path_legs(wrong_shape, torch.as_tensor(xt), 32, torch.Generator().manual_seed(1))


def test_with_scheme_passes_the_settings_to_the_sampler_and_records_them():
    fine = TOY.with_scheme(steps_per_year=7)
    assert dict(fine.scheme) == {"kind": "exact", "steps_per_year": 7} and dict(TOY.scheme) == {"kind": "exact"}
    assert TOY.with_scheme() is TOY and fine.features is TOY.features and fine.name == TOY.name
    x = TOY.bs_limit(sobol_params(2, 2))
    TOY_CALLS.clear()
    with_setting = mc_legs(fine, x, 64, 1)
    assert TOY_CALLS and all(call == {"steps_per_year": 7} for call in TOY_CALLS)
    TOY_CALLS.clear()
    without = mc_legs(TOY, x, 64, 1)
    assert TOY_CALLS and all(call == {} for call in TOY_CALLS)
    assert np.array_equal(with_setting["A"], without["A"])  # the toy sampler is exact: the setting changes nothing
    with pytest.raises(TypeError, match="no scheme setting"):
        mc_legs(BS.with_scheme(steps_per_year=4), sobol_params(2, 2), 64, 1)


# Network


def test_teacher_mlp_equals_surrogate_mlp_on_the_black_scholes_features():
    d = Domain()
    arch = Architecture(width=32, depth=2)
    torch.manual_seed(3)
    ref = SurrogateMLP(d.lo, d.hi, [0.8, 2.0], [0.1, 1.0], arch)
    model = TeacherMLP(BS, [0.8, 2.0], [0.1, 1.0], arch)
    assert isinstance(model, SurrogateMLP) and model.arch == arch
    assert list(model.state_dict()) == list(ref.state_dict())
    assert torch.equal(model.f_lo, ref.f_lo) and torch.equal(model.f_hi, ref.f_hi)
    model.load_state_dict(ref.state_dict())

    x = torch.as_tensor(design(BS, 64, 1, widen=0.05), dtype=torch.float32)
    coupon = torch.linspace(0.0, 0.2, 64)
    with torch.no_grad():
        y = ref(x)
        assert torch.equal(model.normalise(x), ref.normalise(x))
        assert torch.equal(model(x), y) and torch.equal(model(x[:1]), ref(x[:1]))
        assert torch.equal(model.net(model.normalise(x)), ref.net(ref.normalise(x)))
        assert torch.equal(model.standardise(y), ref.standardise(y))
        assert torch.equal(model.price(x, coupon), ref.price(x, coupon))
        assert torch.equal(model.coupon_for_price(x, TARGET_PRICE), ref.coupon_for_price(x, TARGET_PRICE))


def test_teacher_mlp_transforms_and_normalises_every_sqrt_one_minus_column():
    torch.manual_seed(5)
    model = TeacherMLP(TOY, [0.8, 2.0], [0.1, 1.0], Architecture(width=8, depth=1))
    assert model.arch.n_inputs == TOY.dim and model.net[0].in_features == TOY.dim
    assert model.feature_names == TOY.names and model.transforms == tuple(f.transform for f in TOY.features)
    sqrt_cols = [TOY.column("rho"), TOY.column("rho_crisis")]
    plain = [j for j in range(TOY.dim) if j not in sqrt_cols]
    assert model.sqrt_mask.nonzero().flatten().tolist() == sqrt_cols

    # domain corners: an identity column runs from -1 to +1, a sqrt(1 - x) column from +1 down to -1
    z = model.normalise(torch.as_tensor(np.stack([TOY.lo, TOY.hi]), dtype=torch.float32)).numpy()
    np.testing.assert_allclose(z[0, plain], -1.0, atol=1e-6)
    np.testing.assert_allclose(z[1, plain], 1.0, atol=1e-6)
    np.testing.assert_allclose(z[0, sqrt_cols], 1.0, atol=1e-6)
    np.testing.assert_allclose(z[1, sqrt_cols], -1.0, atol=1e-6)

    x = design(TOY, 256, 4)
    z = model.normalise(torch.as_tensor(x, dtype=torch.float32)).numpy()
    assert np.all(np.abs(z) <= 1.0 + 1e-6)
    for j in sqrt_cols:
        f_lo, f_hi = np.sqrt(1.0 - TOY.hi[j]), np.sqrt(1.0 - TOY.lo[j])
        np.testing.assert_allclose(z[:, j], 2.0 * (np.sqrt(1.0 - x[:, j]) - f_lo) / (f_hi - f_lo) - 1.0, atol=1e-5)
    for j in plain:
        np.testing.assert_allclose(z[:, j], 2.0 * (x[:, j] - TOY.lo[j]) / (TOY.hi[j] - TOY.lo[j]) - 1.0, atol=1e-5)
    above_one = torch.as_tensor(TOY.rows(rate=0.0, sigma=0.2, barrier=0.6, rho=1.2, rho_crisis=1.0, div=0.0, maturity=5), dtype=torch.float32)
    assert model.network_features(above_one)[0, sqrt_cols].tolist() == [0.0, 0.0]

    # autodiff reaches every input with a finite gradient, also where 1 - x is negative (rate, maturity ...)
    xt = torch.as_tensor(x[:16], dtype=torch.float32).requires_grad_(True)
    model.price(xt, torch.full((16,), 0.05)).sum().backward()
    assert torch.isfinite(xt.grad).all() and (xt.grad.abs() > 0).any(dim=0).all()

    # a saved description gives the same input side as the teacher itself
    twin = TeacherMLP(TOY.as_dict(), [0.8, 2.0], [0.1, 1.0], Architecture(width=8, depth=1))
    assert torch.equal(twin.f_lo, model.f_lo) and torch.equal(twin.f_hi, model.f_hi) and torch.equal(twin.sqrt_mask, model.sqrt_mask)
    bad = {**TOY.as_dict(), "transforms": {**TOY.as_dict()["transforms"], "sigma": "log"}}
    with pytest.raises(ValueError, match="unknown transforms"):
        TeacherMLP(bad, [0.8, 2.0], [0.1, 1.0])
    with pytest.raises(TypeError, match="Teacher.as_dict"):
        TeacherMLP(TOY.features, [0.8, 2.0], [0.1, 1.0])  # the features alone do not name the teacher or its scheme


def test_teacher_model_save_and_load_round_trip(tmp_path):
    torch.manual_seed(1)
    teacher = TOY.with_scheme(steps_per_year=7)
    model = TeacherMLP(teacher, [0.8, 2.0], [0.1, 1.0], Architecture(width=16, depth=2))
    metadata = {"training_box": teacher.box_dict(0.05), "seeds": {"train_design": 1}, "generated_by": "tests/test_teachers_core.py"}
    pt, js = save_teacher_model(model, tmp_path / "toy", metadata)
    assert (pt, js) == (tmp_path / "toy" / "model.pt", tmp_path / "toy" / "model.json")

    loaded, info = load_teacher_model(tmp_path / "toy")
    assert isinstance(loaded, TeacherMLP) and not loaded.training
    assert set(MODEL_KEYS) <= set(info) and json.loads(json.dumps(info, allow_nan=False)) == info
    assert info["teacher"] == "toy" and info["features"] == list(TOY.names) and info["domain"] == TOY.box_dict()
    assert info["transforms"] == {f.name: f.transform for f in TOY.features}
    assert info["scheme"] == {"kind": "exact", "steps_per_year": 7}
    assert info["architecture"] == {"n_inputs": TOY.dim, "width": 16, "depth": 2, "activation": "SiLU"}
    assert {k: info[k] for k in metadata} == metadata
    assert (loaded.teacher_name, loaded.feature_names, loaded.transforms) == (model.teacher_name, model.feature_names, model.transforms)
    assert loaded.scheme == model.scheme and loaded.domain == model.domain and loaded.arch == model.arch

    state, state_loaded = model.state_dict(), loaded.state_dict()
    assert list(state) == list(state_loaded) and all(torch.equal(state[k], state_loaded[k]) for k in state)
    x = torch.as_tensor(design(TOY, 32, 2), dtype=torch.float32)
    with torch.no_grad():
        assert torch.equal(loaded(x), model(x))

    with pytest.raises(ValueError, match="must not redefine the model keys \\['domain', 'teacher'\\]"):
        save_teacher_model(model, tmp_path / "clash", {"domain": {}, "teacher": "other", "note": "x"})
    assert not (tmp_path / "clash").exists()


def test_two_epoch_training_runs_on_a_toy_problem():
    x = design(TOY, 1024, 1, widen=0.05)
    y, var = training_labels(TOY, x, 16, 0)
    assert np.all(np.isfinite(y)) and np.all(var >= 0)
    torch.manual_seed(0)
    model = TeacherMLP(TOY, y.mean(axis=0), y.std(axis=0), Architecture(width=16, depth=2))
    fit = train_surrogate(model, x, y, TrainConfig(batch_size=128, max_epochs=2, stop_patience=5, max_seconds=60.0), "cpu")
    assert fit["epochs_run"] == 2 and fit["stop_reason"] == "max_epochs" and fit["n_train"] + fit["n_val"] == 1024
    loss = fit["history"]["train_loss"]
    assert np.all(np.isfinite(loss)) and np.all(np.isfinite(fit["history"]["val_loss"])) and loss[1] < loss[0]
    assert not model.training
    with torch.no_grad():
        out = model(torch.as_tensor(x[:32], dtype=torch.float32))
    assert out.shape == (32, 2) and torch.isfinite(out).all()


# Path diagnostics


def _point_paths(row: np.ndarray, n_paths: int, seed: int, chunk: int) -> torch.Tensor:
    """Worst-of paths (n_paths, T) of one Black-Scholes row, drawn chunk by chunk as `mc_legs` draws them.

    The halves of each chunk are regrouped to keep the antithetic layout [Z; -Z].
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.as_tensor(row[None])
    half, sub, first, second = n_paths // 2, max(2, min(n_paths, chunk) // 2 * 2), [], []
    done = 0
    while done < half:
        m = min(sub // 2, half - done)
        worst = BS.sampler(x, int(row[-1]), 2 * m, g)[0]
        first.append(worst[:m])
        second.append(worst[m:])
        done += m
    return torch.cat(first + second)


@pytest.mark.parametrize("chunk", [1_000_000, 12_000])  # one draw, then 6000 + 6000 + 6000 + 2000 pairs
def test_path_diagnostics_match_a_direct_count_on_the_same_paths(chunk):
    n_paths, seed = 40_000, 77
    levels = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    d = path_diagnostics(BS, DIAG_POINTS, n_paths, seed, paths_per_chunk=chunk, cdf_levels=levels)
    legs = mc_legs(BS, DIAG_POINTS, n_paths, seed, paths_per_chunk=chunk)
    for key in LEG_KEYS:
        assert np.array_equal(d[key], legs[key]), key
    assert np.array_equal(d["cdf_levels"], levels) and d["cdf"].shape == d["cdf_se"].shape == (3, levels.size)
    assert len(d["end_probability"]) == len(d["end_probability_se"]) == 3

    def same(got, ref):
        return got[0] == pytest.approx(ref[0], rel=1e-12, abs=1e-14) and got[1] == pytest.approx(ref[1], rel=1e-9, abs=1e-14)

    for j, row in enumerate(DIAG_POINTS):
        t_mat, barrier, rate = int(row[-1]), row[BS.column("barrier")], row[BS.column("rate")]
        worst = _point_paths(row, n_paths, seed + j, chunk)
        red, _, end = (v.numpy() for v in cashflow_components(
            worst, torch.tensor(t_mat), torch.tensor(barrier), coupon_barrier=COUPON_BARRIER, autocall_trigger=AUTOCALL_TRIGGER, memory=True))
        final = worst[:, -1].numpy()
        loss = red.sum(axis=1) < 1.0  # the payoff redeems less than par: only at maturity, below the barrier
        assert np.array_equal(loss, (end == t_mat - 1) & (final < barrier))

        p_end, se_end = d["end_probability"][j], d["end_probability_se"][j]
        assert p_end.shape == se_end.shape == (t_mat,) and abs(p_end.sum() - 1.0) < 1e-12
        for i in range(t_mat):
            assert same((p_end[i], se_end[i]), mc_estimate((end == i).astype(float), antithetic=True))
        assert same((d["knock_in_probability"][j], d["knock_in_probability_se"][j]), mc_estimate(loss.astype(float), antithetic=True))
        assert same((d["expected_life_years"][j], d["expected_life_years_se"][j]), mc_estimate(end + 1.0, antithetic=True))
        for i, level in enumerate(levels):
            assert same((d["cdf"][j, i], d["cdf_se"][j, i]), mc_estimate((final < level).astype(float), antithetic=True))

        if loss.any():  # ratio of means, delta method (autocall.analysis.pricing.ratio_estimate)
            p_loss = loss.mean()
            ratio = red[loss].sum(axis=1).mean()
            ratio_se = mc_estimate((np.where(loss, final, 0.0) - ratio * loss) / p_loss, antithetic=True)[1]
            assert same((d["worst_given_knock_in"][j], d["worst_given_knock_in_se"][j]), (ratio, ratio_se))
            assert ratio < barrier
        else:
            assert d["knock_in_probability"][j] == 0.0 and d["knock_in_probability_se"][j] == 0.0
            assert np.isnan(d["worst_given_knock_in"][j]) and np.isnan(d["worst_given_knock_in_se"][j])

        # the redemption leg is what these events say: par at the end date, less the shortfall on a knock-in
        df = np.exp(-rate * np.arange(1, t_mat + 1))
        shortfall = d["knock_in_probability"][j] * (1.0 - d["worst_given_knock_in"][j]) if loss.any() else 0.0
        assert d["A"][j] == pytest.approx(df @ p_end - df[-1] * shortfall, abs=1e-12)

        # standard errors: positive, and of the order of the binomial one (antithetic pairs move it by at most sqrt(2))
        probs = np.concatenate([p_end, [d["knock_in_probability"][j]], d["cdf"][j]])
        ses = np.concatenate([se_end, [d["knock_in_probability_se"][j]], d["cdf_se"][j]])
        open_ = (probs > 0.01) & (probs < 0.99)
        binomial = np.sqrt(probs[open_] * (1.0 - probs[open_]) / n_paths)
        assert open_.sum() >= 2 and np.all(ses[open_] > 0.3 * binomial) and np.all(ses[open_] < 1.45 * binomial)
        assert d["expected_life_years_se"][j] > 0 and 1.0 <= d["expected_life_years"][j] <= t_mat

        # the law of the worst-of at maturity: increasing in the level, and above the knock-in probability at the barrier
        assert np.all(np.diff(d["cdf"][j]) >= 0) and np.all((d["cdf"][j] >= 0) & (d["cdf"][j] <= 1))
        assert d["cdf"][j, np.argmin(np.abs(levels - barrier))] >= d["knock_in_probability"][j]

    assert d["knock_in_probability"][0] > 0 and d["knock_in_probability"][1] > 0 and d["knock_in_probability"][2] == 0.0


def test_path_diagnostics_standard_errors_match_the_spread_across_seeds():
    """Reported standard errors (antithetic pair averages, delta method for the conditional mean) against the
    spread of the estimates over independent seeds."""
    runs = [path_diagnostics(BS, DIAG_POINTS[:2], 20_000, 1000 + 2 * s, cdf_levels=[0.5, 0.8]) for s in range(80)]  # point j uses seed + j

    def ratio(estimates, ses):
        return np.var(estimates, axis=0, ddof=1) / np.mean(np.square(ses), axis=0)

    checks = {key: ratio([r[key] for r in runs], [r[f"{key}_se"] for r in runs]) for key in ("knock_in_probability", "worst_given_knock_in", "expected_life_years", "cdf")}
    checks["end_probability"] = ratio([[p[0] for p in r["end_probability"]] for r in runs], [[p[0] for p in r["end_probability_se"]] for r in runs])
    for key, value in checks.items():
        assert np.all((0.55 < value) & (value < 1.6)), (key, value)  # chi2(79)/79 has sd 0.16


def _scripted(*calls) -> Teacher:
    """The Black-Scholes teacher on prescribed paths: its sampler returns the given worst-of arrays (n_paths, n_obs), one per call."""
    queue = [torch.as_tensor(np.asarray(w, dtype=float)) for w in calls]
    return replace(BS, sampler=lambda x, n_obs, n_paths, generator, antithetic=True: queue.pop(0).to(x)[None])


def test_conditional_mean_given_knock_in_has_no_standard_error_from_a_single_pair():
    """When one antithetic pair holds every knock-in path, the delta-method residuals u - ratio * v are zero whatever
    the law: the sample does not measure the spread of the conditional mean, so its standard error is NaN, not zero."""
    row = BS.rows(sigma=0.2, rho=0.5, rate=0.02, div=0.0, barrier=0.6, maturity=2)

    def paths(n, finals):  # worst-of 0.9 at both dates (coupon, no call, no loss), except the final values given by path index
        worst = np.full((n, 2), 0.9)
        worst[list(finals), 1] = list(finals.values())
        return worst

    def conditional_mean(*calls, **options):
        d = path_diagnostics(_scripted(*calls), row, 16, 0, **options)
        return d["knock_in_probability"][0], d["worst_given_knock_in"][0], d["worst_given_knock_in_se"][0]

    # sixteen paths in one call: path i is the antithetic twin of path i + 8
    p, mean, se = conditional_mean(paths(16, {0: 0.5}))  # one knock-in path
    assert p == 1 / 16 and mean == pytest.approx(0.5) and np.isnan(se)
    p, mean, se = conditional_mean(paths(16, {0: 0.5, 8: 0.3}))  # two knock-in paths, twins: still one pair
    assert p == 2 / 16 and mean == pytest.approx(0.4) and np.isnan(se)
    two_pairs = math.sqrt(2 * 0.05**2 / 7 / 8) / (2 / 16)  # pair residuals +0.05 and -0.05 over eight pairs, knock-in probability 2/16
    p, mean, se = conditional_mean(paths(16, {0: 0.5, 9: 0.3}))  # two knock-in paths in two pairs: a spread to measure
    assert p == 2 / 16 and mean == pytest.approx(0.4) and se == pytest.approx(two_pairs, rel=1e-12)
    p, mean, se = conditional_mean(paths(16, {}))  # no knock-in: no conditional mean at all
    assert p == 0.0 and np.isnan(mean) and np.isnan(se)

    # the pairs are counted over the chunks: two calls of eight paths, path i with path i + 4
    chunked = {"paths_per_chunk": 8}
    p, mean, se = conditional_mean(paths(8, {0: 0.5}), paths(8, {5: 0.3}), **chunked)  # one knock-in pair in each chunk
    assert p == 2 / 16 and mean == pytest.approx(0.4) and se == pytest.approx(two_pairs, rel=1e-12)
    p, mean, se = conditional_mean(paths(8, {}), paths(8, {1: 0.5, 5: 0.3}), **chunked)  # twins in the second chunk
    assert p == 2 / 16 and mean == pytest.approx(0.4) and np.isnan(se)


def test_path_diagnostics_options_and_validation():
    d = path_diagnostics(BS, DIAG_POINTS[:1], 64, 0)
    assert not {"cdf", "cdf_se", "cdf_levels"} & set(d) and d["knock_in_probability"].shape == (1,)
    assert path_diagnostics(BS, DIAG_POINTS[:1], 64, 0, cdf_levels=0.6)["cdf"].shape == (1, 1)
    again = path_diagnostics(BS, DIAG_POINTS[:1], 64, 0)
    assert np.array_equal(d["end_probability"][0], again["end_probability"][0]) and np.array_equal(d["A"], again["A"])
    both = path_diagnostics(BS, DIAG_POINTS[:2], 64, 10)  # point j uses seed + j: the second row alone, seeded 11
    alone = path_diagnostics(BS, DIAG_POINTS[1:2], 64, 11)
    assert np.array_equal(alone["A"], both["A"][1:]) and np.array_equal(alone["end_probability"][0], both["end_probability"][1])
    assert not np.array_equal(path_diagnostics(BS, DIAG_POINTS[1:2], 64, 10)["A"], both["A"][1:])
    with pytest.raises(ValueError, match="n_paths"):
        path_diagnostics(BS, DIAG_POINTS, 63, 0)
    with pytest.raises(ValueError, match="rows must be"):
        path_diagnostics(BS, DIAG_POINTS[:, :4], 64, 0)


# Jump helpers


def test_jump_compensator_against_the_closed_form():
    mu = np.array([-0.40, -0.10, 0.0, 0.05])
    sig = np.array([0.02, 0.25, 0.0, 0.10])
    for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 1e-7)):
        kappa = jump_compensator(torch.tensor(mu, dtype=dtype), torch.tensor(sig, dtype=dtype))
        assert kappa.dtype == dtype and kappa.shape == (4,)
        np.testing.assert_allclose(kappa.double().numpy(), np.exp(mu + 0.5 * sig**2) - 1.0, atol=tol, rtol=0)
        assert kappa[2] == 0.0
    grid = jump_compensator(torch.tensor(mu)[:, None], torch.tensor(sig)[None, :])
    assert grid.shape == (4, 4)
    np.testing.assert_allclose(grid.numpy(), np.exp(mu[:, None] + 0.5 * sig[None, :] ** 2) - 1.0, atol=1e-12, rtol=0)
    assert jump_compensator(-0.1, 0.2).item() == pytest.approx(math.exp(-0.1 + 0.5 * 0.2**2) - 1.0, abs=1e-12)
    assert jump_compensator(torch.tensor([-0.1]), 0.2).item() == pytest.approx(math.exp(-0.1 + 0.5 * 0.2**2) - 1.0, abs=1e-7)
    # E[exp(J)] - 1 on a sample of J ~ N(mu, sigma^2)
    j = -0.2 + 0.3 * torch.randn(400_000, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    mean, se = mc_estimate(torch.expm1(j).numpy())
    assert abs(mean - jump_compensator(-0.2, 0.3).item()) < 4 * se


def test_jump_counts_are_poisson_shared_seed_and_zero_without_jumps():
    lam = torch.tensor([0.0, 0.3, 1.0, 2.5], dtype=torch.float64)
    n_base, n_obs = 50_000, 4
    counts = sample_jump_counts(lam, n_base, n_obs, torch.Generator().manual_seed(8))
    assert counts.shape == (4, n_base, n_obs) and counts.dtype == lam.dtype
    c = counts.numpy()
    assert not c[0].any()
    assert np.array_equal(c, np.rint(c)) and c.min() == 0.0
    n = n_base * n_obs
    rate = lam.numpy()[1:]
    assert np.all(np.abs(c[1:].mean(axis=(1, 2)) - rate) < 5 * np.sqrt(rate / n))
    # variance of a Poisson sample variance: (mu_4 - sigma^4) / n with mu_4 = lam + 3 lam^2
    assert np.all(np.abs(c[1:].var(axis=(1, 2), ddof=1) - rate) < 5 * np.sqrt((rate + 2 * rate**2) / n))
    for i in (1, 2, 3):  # one draw per path and per year, not one draw repeated
        assert abs(np.corrcoef(c[i, :, 0], c[i, :, 1])[0, 1]) < 5 / np.sqrt(n_base)
        assert abs(np.corrcoef(c[i, : n_base // 2].ravel(), c[i, n_base // 2 :].ravel())[0, 1]) < 5 / np.sqrt(n / 2)
    assert abs(np.corrcoef(c[2].ravel(), c[3].ravel())[0, 1]) < 5 / np.sqrt(n)

    again = sample_jump_counts(lam, n_base, n_obs, torch.Generator().manual_seed(8))
    assert torch.equal(counts, again)
    assert not torch.equal(counts, sample_jump_counts(lam, n_base, n_obs, torch.Generator().manual_seed(9)))
    single = sample_jump_counts(lam.float(), 16, 3, torch.Generator().manual_seed(8))
    assert single.dtype == torch.float32 and single.shape == (4, 16, 3)
    for bad in (torch.tensor([0.5, -0.1]), torch.tensor([math.nan]), torch.tensor([math.inf]), torch.tensor([[0.5]])):
        with pytest.raises(ValueError):
            sample_jump_counts(bad, 4, 2, torch.Generator().manual_seed(0))




def test_get_teacher_and_lazy_model_modules():
    assert TEACHER_NAMES == ("bs", "merton", "heston", "bates", "cev", "regime")
    assert get_teacher("bs") is bs.TEACHER is BS
    assert BS.name == "bs" and BS.label == "Black-Scholes" and dict(BS.scheme) == {"kind": "exact"}
    assert BS.assumptions and all(isinstance(a, str) and a for a in BS.assumptions)
    for name in ("nope", "BS", ""):
        with pytest.raises(ValueError, match="unknown teacher"):
            get_teacher(name)

    # the package imports no model module at import time: get_teacher loads them on demand
    def top_level(node):
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                yield child
                yield from top_level(child)

    imported = set()
    for node in top_level(ast.parse(Path(teachers.__file__).read_text())):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imported |= {part for alias in node.names for part in alias.name.split(".")}
            imported |= set((getattr(node, "module", None) or "").split("."))
    assert "base" in imported and not imported & set(TEACHER_NAMES)




@needs_mps
def test_generic_functions_run_in_float32_on_mps():
    x = design(BS, 4, 3)
    on_mps = {"device": "mps", "dtype": torch.float32, "paths_per_chunk": 8_000}  # 4000 + 4000 + 2000 pairs
    got = mc_legs(BS, x, 20_000, 5, **on_mps)
    ref = legacy.mc_legs(x, 20_000, 5, **on_mps)
    for key in LEG_KEYS:
        assert np.array_equal(got[key], ref[key]), key
    cpu = mc_legs(BS, x, 20_000, 5)  # float64 on the CPU: other random numbers, same law
    for leg in ("A", "K"):
        assert np.all(got[f"var_{leg}"] > 0)
        assert np.all(np.abs(got[leg] - cpu[leg]) <= 5 * np.sqrt(got[f"var_{leg}"] + cpu[f"var_{leg}"]))

    d = path_diagnostics(BS, x, 20_000, 5, cdf_levels=[0.5, 0.7], **on_mps)
    d_cpu = path_diagnostics(BS, x, 20_000, 5, cdf_levels=[0.5, 0.7])
    assert np.array_equal(d["A"], got["A"]) and np.array_equal(d["K"], got["K"])
    assert all(abs(p.sum() - 1.0) < 1e-12 for p in d["end_probability"]) and np.all(np.diff(d["cdf"], axis=1) >= 0)
    for key in ("knock_in_probability", "expected_life_years"):
        assert np.all(np.abs(d[key] - d_cpu[key]) <= 5 * np.hypot(d[f"{key}_se"], d_cpu[f"{key}_se"]))

    y, var = training_labels(BS, x, 64, 1, device="mps")
    y_ref, var_ref = legacy.training_labels(x, 64, 1, device="mps")
    assert np.array_equal(y, y_ref) and np.array_equal(var, var_ref)

    lam = torch.tensor([0.0, 0.5], device="mps")
    counts = sample_jump_counts(lam, 20_000, 3, torch.Generator(device="mps").manual_seed(0))
    assert counts.device.type == "mps" and counts.dtype == torch.float32 and counts.shape == (2, 20_000, 3)
    assert not counts[0].any() and abs(counts[1].mean().item() - 0.5) < 5 * math.sqrt(0.5 / 60_000)
    kappa = jump_compensator(torch.tensor([-0.1], device="mps"), torch.tensor([0.2], device="mps"))
    assert kappa.device.type == "mps" and kappa.item() == pytest.approx(math.exp(-0.1 + 0.5 * 0.2**2) - 1.0, abs=1e-6)

    torch.manual_seed(0)
    model = TeacherMLP(TOY, [0.8, 2.0], [0.1, 1.0], Architecture(width=16, depth=2))
    xt = torch.as_tensor(design(TOY, 16, 0), dtype=torch.float32)
    with torch.no_grad():
        on_cpu = model(xt)
        on_gpu = model.to("mps")(xt.to("mps"))
    assert on_gpu.device.type == "mps" and torch.allclose(on_gpu.cpu(), on_cpu, atol=1e-5)
