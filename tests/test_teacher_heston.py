"""Tests for the Heston and Bates teachers (`autocall.surrogate.teachers.heston`, `.bates`).

The torch QE-M step is compared with its numpy twin in `autocall.mc.slv` on identical float64 inputs. Monte Carlo
checks are in standard errors on antithetic pair averages with fixed seeds. Where the reference is the
continuous-time law (COS prices, cumulants) a stated allowance covers the discretisation error of the scheme.
The references share no code with the samplers.
"""

import json
import math
import re
from itertools import product

import numpy as np
import pytest
import torch

from autocall.market.heston import HestonParams, cumulants, put_prices
from autocall.mc import slv
from autocall.mc.engine import black_digital_put, black_put
from autocall.product import mc_estimate
from autocall.surrogate import data as legacy
from autocall.surrogate.data import N_ASSETS
from autocall.surrogate.teachers import (
    BARRIER,
    CORRELATION_LIMITS,
    DIV,
    MATURITY,
    RATE,
    bates,
    bs,
    design,
    get_teacher,
    heston,
    mc_legs,
    merton,
    training_labels,
)

HESTON, BATES = get_teacher("heston"), get_teacher("bates")
needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available on this machine")

N_SE = 4.0  # tolerance in standard errors; seeds are fixed
N_SE_WIDE = 5.0  # the same for the checks of what a call is made of: the length of a step, the points of a call, the correlations
# Discretisation allowances of the 16-step scheme against continuous-time references. A correlation of
# log-returns moves by (1 - correlation) times the relative error of their variance.
PUT_ALLOWANCE = 1e-4  # undiscounted put per unit of forward
MEAN_ALLOWANCE = 1e-4  # mean of a log-return
VARIANCE_ALLOWANCE = 2e-3  # variance of a log-return, relative
CORRELATION_TOLERANCE = 1e-2  # sample correlations of 200,000 paths
STRIKES = (0.6, 0.8, 1.0, 1.2)  # fractions of the forward: protection barrier, coupon barrier, autocall trigger, an in-the-money put

# Heston parameter sets: close to the Eurex fit (Feller ratio 2 kappa theta / xi^2 = 0.22) and a milder one (0.46).
# Both are below 2 / 3, above which the exponential branch is out of reach (xi^2 / theta <= 3 kappa), so both branches carry them.
# A third set, with a ratio above 1, runs the quadratic branch alone.
CALIBRATED_LIKE = HestonParams(kappa=1.2, theta=0.053, xi=0.76, rho=-0.7, v0=0.045)
MODERATE = HestonParams(kappa=2.0, theta=0.035, xi=0.55, rho=-0.75, v0=0.025)
HIGH_FELLER = HestonParams(kappa=1.5, theta=0.04, xi=0.28, rho=-0.6, v0=0.03)
COS_CASES = [(CALIBRATED_LIKE, 101), (MODERATE, 102), (HIGH_FELLER, 103)]  # parameters, seed
JUMPS = {"lam": 0.6, "mu_j": -0.15, "sigma_j": 0.10}  # mid-domain jumps of the Bates checks
CARRY = {"rate": 0.02, "div": 0.01, "barrier": 0.60}  # the columns every row needs; the barrier is not read by the samplers

# QE step cases: kappa, eps, rho, dt, largest leverage.
QE_CASES = [
    (1.2, 3.3, -0.7, 1 / 52, 0.4),  # both branches
    (0.5, 4.0, -0.9, 1 / 16, 0.45),  # corner of the domain at the teacher's step: mostly exponential
    (4.0, 0.3, -0.3, 1 / 16, 0.45),  # the exponential branch is out of reach
    (1.5, 1e-6, -0.5, 1 / 16, 0.45),  # vanishing vol of vol
    (2.0, 1.0, 0.4, 1 / 4, 0.45),  # positive correlation, correction defined everywhere
    (2.0, 2.57, -0.5, 1 / 16, 0.45),  # eps^2 = 3.3 kappa, just above the 3 kappa from which the exponential branch is in reach
    (2.0, 4.0, 0.9, 1.0, 3.0),  # positive correlation, a large step and leverage: the Gaussian fallback is in use
]
QE_CASE_IDS = ["both_branches", "low_feller", "quadratic_only", "tiny_vol_of_vol", "positive_rho", "near_threshold", "fallback"]


def gen(seed: int, device: str = "cpu") -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def t64(a) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a, dtype=float), dtype=torch.float64)


def variance_columns(p: HestonParams) -> dict:
    """The teacher's variance columns for Heston parameters in the form of `autocall.market.heston`."""
    return {"vol0": math.sqrt(p.v0), "vol_inf": math.sqrt(p.theta), "kappa": p.kappa, "nu": p.normalised_xi, "rho_sv": p.rho}


def forward(t: float) -> float:
    return math.exp((CARRY["rate"] - CARRY["div"]) * t)


def correlation_estimate(y_a: np.ndarray, y_b: np.ndarray) -> tuple[float, float]:
    """Sample correlation of two samples in the antithetic layout, and its standard error.

    Delta method: with z the standardised samples, the estimate moves as the mean of z_a z_b - r (z_a^2 + z_b^2) / 2;
    the standard error is that of this mean, on antithetic pair averages (no Gaussian assumption).
    """
    z_a, z_b = (y_a - y_a.mean()) / y_a.std(), (y_b - y_b.mean()) / y_b.std()
    r = float(np.mean(z_a * z_b))
    return r, mc_estimate(z_a * z_b - 0.5 * r * (z_a**2 + z_b**2), True)[1]


def qe_inputs(seed: int, lev_hi: float, n: int = 40_000):
    """States, leverages and normals of a QE step: a low-Feller spread of V, with zeros, tiny, unit and large values."""
    rng = np.random.default_rng(seed)
    v = np.concatenate([rng.gamma(0.22, 1.0 / 0.22, n), np.zeros(100), np.full(100, 1e-6), np.ones(100), rng.gamma(2.0, 5.0, 1000)])
    lev = lev_hi * (0.25 + 0.75 * rng.random(v.size))
    return v, lev, rng.standard_normal(v.size), rng.standard_normal((N_ASSETS, v.size))


def merton_put(strike: float, t: float, sigma: float, lam: float, mu_j: float, sigma_j: float, n_terms: int = 60) -> float:
    """Undiscounted put per unit of forward under Merton: Black prices given n jumps, weighted by the Poisson law of n."""
    kappa_j = math.expm1(mu_j + 0.5 * sigma_j**2)
    total = weight_sum = 0.0
    for n in range(n_terms):
        weight = math.exp(-lam * t + n * math.log(lam * t) - math.lgamma(n + 1))
        fwd = math.exp(-lam * kappa_j * t + n * (mu_j + 0.5 * sigma_j**2))
        total += weight * float(black_put(fwd, strike, t, math.sqrt(sigma**2 + n * sigma_j**2 / t)))
        weight_sum += weight
    assert abs(weight_sum - 1.0) < 1e-12
    return total


def numpy_worst_of(cols: dict, rho_b: float, n_years: int, n_paths: int, steps: int, seed: int) -> np.ndarray:
    """Worst-of performances S / F, (n_paths, n_years), assembled from the numpy QE functions: one variance step per path,
    three log steps on normals correlated by a Cholesky factor (no antithetic pairs)."""
    rng = np.random.default_rng(seed)
    c = slv.qe_step_constants(1.0 / steps, cols["kappa"], cols["nu"], cols["rho_sv"])
    chol = np.linalg.cholesky((1.0 - rho_b) * np.eye(N_ASSETS) + rho_b)
    v = np.full(n_paths, (cols["vol0"] / cols["vol_inf"]) ** 2)
    lev = np.full(n_paths, cols["vol_inf"])
    x = np.zeros((N_ASSETS, n_paths))
    out = np.empty((n_paths, n_years))
    for year in range(n_years):
        for _ in range(steps):
            z_v = rng.standard_normal(n_paths)
            z = chol @ rng.standard_normal((N_ASSETS, n_paths))
            q = slv.qe_variance_step(v, z_v, c)
            for a in range(N_ASSETS):
                x[a] += slv.qe_log_increment(v, q, lev, z[a], c)[0]
            v = q.v_next
        out[:, year] = np.exp(x).min(axis=0)
    return out


# QE-M step: the torch twin against the numpy functions


@pytest.mark.parametrize("case", QE_CASES, ids=QE_CASE_IDS)
def test_qe_step_equals_the_numpy_twin_on_identical_inputs(case):
    kappa, eps, rho, dt, lev_hi = case
    v, lev, z_v, z_x = qe_inputs(5, lev_hi)
    c_np = slv.qe_step_constants(dt, kappa, eps, rho)
    q_np = slv.qe_variance_step(v, z_v, c_np)
    c = heston.qe_step_constants(dt, t64([kappa]), t64([eps]), t64([rho]))
    q = heston.qe_variance_step(t64(v), t64(z_v), c)

    for key in ("e", "one_minus_e", "h2", "h4", "w"):
        assert getattr(c, key).item() == pytest.approx(c_np[key], rel=1e-12), key
    assert c.c1_unit.item() * eps**2 == pytest.approx(c_np["c1"], rel=1e-12) and c.c2_unit.item() * eps**2 == pytest.approx(c_np["c2"], rel=1e-12)
    assert c.alpha_eps.item() / eps == pytest.approx(c_np["alpha"], rel=1e-12)

    in_exp = np.zeros(v.size, dtype=bool)
    in_exp[q_np.exp_idx] = True
    assert c.exponential == bool(eps**2 > 2.0 * slv.PSI_C * kappa)
    if c.exponential:
        assert q.exponential is not None and q.hp is not None
        assert np.array_equal(q.exponential.numpy(), in_exp) and 0 < in_exp.sum() < v.size
        hp, m = q.hp.numpy()[in_exp], q.m.numpy()[in_exp]
        np.testing.assert_allclose(1.0 - 1.0 / hp, q_np.p, rtol=1e-11)
        np.testing.assert_allclose(1.0 / (m * hp), q_np.beta, rtol=1e-11)
    else:
        assert q.exponential is None and q.hp is None and not in_exp.any()
    assert q.v_next.min() >= 0.0
    np.testing.assert_allclose(q.v_next.numpy(), q_np.v_next, rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(q.d_unit.numpy() * eps, q_np.d, rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(q.m.numpy(), q_np.m, rtol=1e-12)
    np.testing.assert_allclose(q.s2_unit.numpy() * eps**2, q_np.s2, rtol=1e-12)
    np.testing.assert_allclose(q.a_unit.numpy()[~in_exp] * eps, q_np.a[~in_exp], rtol=1e-11)
    np.testing.assert_allclose(q.ab2_unit.numpy()[~in_exp] * eps**2, (q_np.a**2 * q_np.b2)[~in_exp], rtol=1e-11)

    dx, bad = heston.qe_log_increment(t64(v), q, t64(lev), t64(z_x), c)
    assert dx.shape == (N_ASSETS, v.size) and bad.shape == (v.size,) and bad.dtype == torch.bool
    for a in range(N_ASSETS):
        dx_np, n_bad = slv.qe_log_increment(v, q_np, lev, z_x[a], c_np)
        np.testing.assert_allclose(dx[a].numpy(), dx_np, rtol=1e-9, atol=1e-12)
        assert int(bad.sum()) == n_bad
        np.testing.assert_allclose(heston.qe_log_increment(t64(v), q, t64(lev), t64(z_x[a]), c)[0].numpy(), dx[a].numpy(), rtol=1e-12, atol=0)
    assert (int(bad.sum()) > 0) == (case is QE_CASES[-1])  # the fallback is exercised by the last case only


def test_exponential_branch_is_left_out_only_where_no_state_reaches_it():
    """psi decreases in V_n from eps^2 / (2 kappa) at V_n = 0, whatever the step: the flag of the constants is exact."""
    v = np.concatenate([[0.0], np.logspace(-12, 4, 400)])
    for kappa, eps, dt in product((0.05, 0.5, 1.2, 4.0), (0.3, 1.0, 3.3, 5.0), (1 / 252, 1 / 16, 1.0)):
        c = heston.qe_step_constants(dt, t64([kappa]), t64([eps]), t64([-0.5]))
        assert c.exponential == bool(eps**2 > 2.0 * 1.5 * kappa)
        hp = heston.qe_variance_step(t64(v), torch.zeros(v.size, dtype=torch.float64), c._replace(exponential=True)).hp
        assert hp is not None
        psi = 2.0 * hp.numpy() - 1.0
        assert psi[0] == pytest.approx(eps**2 / (2.0 * kappa), rel=1e-12) and np.all(np.diff(psi) <= 1e-12 * psi[:-1])

    # where the flag is off, computing the branch changes nothing: no element selects it
    for kappa, eps, rho, dt, lev_hi in (QE_CASES[2], QE_CASES[3], (2.0, math.sqrt(6.0) * (1.0 - 1e-3), -0.5, 1 / 16, 0.45)):
        v, lev, z_v, z_x = qe_inputs(6, lev_hi)
        c = heston.qe_step_constants(dt, t64([kappa]), t64([eps]), t64([rho]))
        assert not c.exponential
        q = heston.qe_variance_step(t64(v), t64(z_v), c)
        forced = c._replace(exponential=True)
        q_forced = heston.qe_variance_step(t64(v), t64(z_v), forced)
        assert q_forced.exponential is not None and not q_forced.exponential.any()
        assert torch.equal(q_forced.v_next, q.v_next) and torch.equal(q_forced.d_unit, q.d_unit)
        dx, bad = heston.qe_log_increment(t64(v), q, t64(lev), t64(z_x), c)
        dx_forced, bad_forced = heston.qe_log_increment(t64(v), q_forced, t64(lev), t64(z_x), forced)
        assert torch.equal(dx_forced, dx) and torch.equal(bad_forced, bad)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_exponential_flag_switches_at_the_threshold_of_the_design(dtype):
    """The flag of the constants turns on at eps^2 = 2 PSI_C kappa = 3 kappa: literal numbers, not the module's expression.
    Above it V_n = 0 selects the exponential branch: a flag left off there would use the quadratic draw and lose the conditional variance.
    Below it by more than the margin no state selects the branch; at the threshold itself the flag may be either, but never off with a state in the branch.
    """
    assert slv.PSI_C == 1.5
    cast = lambda a: torch.as_tensor(np.asarray(a, dtype=float), dtype=dtype)  # noqa: E731
    v = cast(np.concatenate([[0.0], np.logspace(-12, 2, 29)]))
    z = torch.zeros_like(v)
    ulp = float(torch.finfo(dtype).eps)
    offsets = (-0.5, -1e-2, -1e-3, -1e-5, -2.0 * ulp, -ulp, 0.0, ulp, 2.0 * ulp, 1e-5, 1e-3, 1e-2, 0.18, 1.0)
    for kappa, dt in product(np.linspace(0.05, 4.0, 24), (1 / 252, 1 / 16, 1.0)):
        for offset in offsets:
            c = heston.qe_step_constants(dt, cast([kappa]), cast([math.sqrt(3.0 * kappa) * (1.0 + offset)]), cast([-0.5]))
            in_branch = heston.qe_variance_step(v, z, c._replace(exponential=True)).exponential
            assert in_branch is not None
            if offset >= 1e-5:
                assert c.exponential and bool(in_branch[0]), (kappa, dt, offset)
            if offset <= -1e-3:
                assert not c.exponential, (kappa, dt, offset)
            assert c.exponential or not bool(in_branch.any()), (kappa, dt, offset)


@pytest.mark.parametrize("rho", [0.0, -0.7, 0.5])
def test_zero_vol_of_vol_is_a_regular_point_of_the_step(rho):
    """eps = 0: V_{n+1} = m exactly and X takes the Gaussian step that the scheme tends to as eps -> 0."""
    kappa, dt = 1.5, 1 / 16
    v, lev, z_v, z_x = qe_inputs(7, 0.45, n=5_000)
    c = heston.qe_step_constants(dt, t64([kappa]), t64([0.0]), t64([rho]))
    q = heston.qe_variance_step(t64(v), t64(z_v), c)
    dx, bad = heston.qe_log_increment(t64(v), q, t64(lev), t64(z_x[0]), c)
    e = math.exp(-kappa * dt)
    m = v * e + 1.0 - e
    assert not c.exponential and not bad.any() and torch.isfinite(dx).all()
    assert torch.equal(q.v_next, q.m) and np.allclose(q.m.numpy(), m, rtol=1e-12, atol=0.0)
    assert np.all(q.m.numpy()[v == 1.0] == 1.0)

    s2_unit = v * e * (1.0 - e) / kappa + (1.0 - e) ** 2 / (2.0 * kappa)
    load = rho * (1.0 + 0.5 * kappa * dt) * lev  # loading of X on the variance normal: A s -> load sqrt(s2_unit)
    var_x = dt * (1.0 - rho**2) * lev**2 * (slv.GAMMA1 * v + slv.GAMMA2 * m)
    limit = load * np.sqrt(s2_unit) * z_v - 0.5 * load**2 * s2_unit - 0.5 * var_x + np.sqrt(var_x) * z_x[0]
    # terms of order one cancel on some paths: what remains there is their absolute rounding, which the floor allows for
    np.testing.assert_allclose(dx.numpy(), limit, rtol=1e-12, atol=1e-13)
    if rho == 0.0:  # the step of `autocall.mc.slv._simulate` for a zero vol of vol: log-normal with variance dt L^2 (g1 V_n + g2 V_{n+1})
        var = dt * lev**2 * (slv.GAMMA1 * v + slv.GAMMA2 * m)
        np.testing.assert_allclose(dx.numpy(), -0.5 * var + np.sqrt(var) * z_x[0], rtol=1e-12, atol=1e-13)

    for tiny in (1e-9, 1e-25):  # continuity at zero, in both precisions (eps^2 underflows in float32)
        for dtype, tol in ((torch.float64, 1e-9), (torch.float32, 1e-5)):
            cast = lambda a: torch.as_tensor(np.asarray(a), dtype=dtype)  # noqa: E731
            steps = []
            for eps in (0.0, tiny):
                ce = heston.qe_step_constants(dt, cast([kappa]), cast([eps]), cast([rho]))
                qe = heston.qe_variance_step(cast(v), cast(z_v), ce)
                steps.append((qe.v_next, heston.qe_log_increment(cast(v), qe, cast(lev), cast(z_x[0]), ce)[0]))
            for at_zero, near in zip(*steps):
                assert torch.isfinite(near).all() and float((near - at_zero).abs().max()) <= tol * (1.0 + float(at_zero.abs().max()))


def test_far_tail_of_the_variance_normal_stays_finite():
    kappa, eps, dt = 0.5, 4.0, 1 / 16  # V_n = 0 is deep in the exponential branch
    z = np.array([-40.0, -8.0, 0.0, 3.0, 8.0, 12.0, 30.0, 37.0, 40.0, 1e3, np.inf])
    ref = slv.qe_variance_step(np.zeros(z.size), z, slv.qe_step_constants(dt, kappa, eps, -0.9)).v_next
    assert not np.isfinite(ref[-1])
    for dtype, reach, rtol in ((torch.float64, 37.0, 1e-12), (torch.float32, 12.0, 1e-5)):
        c = heston.qe_step_constants(dt, *(torch.tensor([p], dtype=dtype) for p in (kappa, eps, -0.9)))
        v_next = heston.qe_variance_step(torch.zeros(z.size, dtype=dtype), torch.as_tensor(z, dtype=dtype), c).v_next
        assert torch.isfinite(v_next).all() and v_next.min() >= 0.0 and bool((v_next.diff() >= 0.0).all())
        near = z <= reach  # where erfc does not underflow in the dtype the twin is matched
        np.testing.assert_allclose(v_next.double().numpy()[near], ref[near], rtol=rtol, atol=0.0)
        assert v_next[-1] == v_next[-2]


@pytest.mark.parametrize(
    ("kappa", "eps", "rho", "dt"),
    [(1.2, 3.3, -0.7, 1 / 16), (0.5, 4.0, -0.9, 1 / 16), (0.05, 5.0, -0.99, 1 / 16), (4.0, 0.3, -0.3, 1 / 16), (1.5, 0.0, -0.6, 1 / 16), (2.0, 1.0, 0.4, 1 / 4), (1.2, 3.3, -0.7, 1.0), (2.0, 2.57, -0.5, 1 / 16)],
)
def test_qe_step_is_a_martingale_by_quadrature(kappa, eps, rho, dt):
    """E[exp(X_{n+1} - X_n) | V_n] = 1 by integration over Z_V on a fine grid, Z_X integrated in closed form.

    Only the maps Z_V -> V_{n+1} and (Z_V, Z_X) -> X_{n+1} - X_n are used. V_n runs from zero (the atom of the exponential branch)
    to far above the long-run level; the last point sits just above the threshold of the exponential branch, where a missing
    branch would cost the states near zero their conditional variance.
    """
    z = torch.linspace(-12.0, 12.0, 120_001, dtype=torch.float64)
    weight = torch.exp(-0.5 * z * z) * ((z[1] - z[0]) / math.sqrt(2.0 * math.pi))  # trapezoid rule: the end weights are negligible
    c = heston.qe_step_constants(dt, t64([kappa]), t64([eps]), t64([rho]))
    for v0, lev in product((0.0, 0.02, 0.3, 1.0, 5.0, 25.0), (0.10, 0.45)):
        v = torch.full_like(z, v0)
        q = heston.qe_variance_step(v, z, c)
        at_zero, bad = heston.qe_log_increment(v, q, t64([lev]), torch.zeros_like(z), c)
        at_one, _ = heston.qe_log_increment(v, q, t64([lev]), torch.ones_like(z), c)
        mean_exp = float((weight * torch.exp(at_zero + 0.5 * (at_one - at_zero) ** 2)).sum())
        assert not bad.any() and mean_exp == pytest.approx(1.0, abs=1e-8), (v0, lev, mean_exp - 1.0)
        assert float((weight * q.v_next).sum()) == pytest.approx(float(q.m[0]), rel=1e-7)
        spread = float((weight * (q.v_next - q.m) ** 2).sum())
        assert spread == pytest.approx(eps**2 * float(q.s2_unit[0]), rel=1e-6, abs=1e-14)


# Teacher objects and the generic machinery


def test_teacher_columns_domains_and_hard_limits_follow_the_design():
    inf = math.inf
    free = lambda f: (f.lo, f.hi, -inf, inf)  # noqa: E731
    variance = {  # name: (lo, hi, hard_lo, hard_hi)
        "vol0": (0.10, 0.45, bs.SIGMA_FLOOR, inf),  # the design leaves the two volatilities without hard limit: they keep the positivity floor of the Black-Scholes one
        "rho": (0.0, 1.0, *CORRELATION_LIMITS),
        "rate": free(RATE),
        "div": free(DIV),
        "barrier": free(BARRIER),
        "vol_inf": (0.10, 0.45, bs.SIGMA_FLOOR, inf),
        "kappa": (0.5, 4.0, 0.05, inf),
        "nu": (0.0, 4.0, 0.0, inf),
        "rho_sv": (-0.9, 0.0, -0.99, 0.99),
    }
    jumps = {"lam": (0.0, 1.25, 0.0, inf), "mu_j": (-0.40, 0.0, -inf, inf), "sigma_j": (0.0, 0.25, 0.0, inf)}
    maturity = {"maturity": (2.0, 8.0, -inf, inf)}
    for teacher, spec in ((HESTON, {**variance, **maturity}), (BATES, {**variance, **jumps, **maturity})):
        assert teacher.names == tuple(spec) and teacher.dim == len(spec)
        for f in teacher.features:
            assert (f.lo, f.hi, f.hard_lo, f.hard_hi) == spec[f.name], f.name
            assert f.transform == ("sqrt_one_minus" if f.name == "rho" else "identity") and f.integer == (f.name == "maturity")
        assert all(shared in teacher.features for shared in (RATE, DIV, BARRIER, MATURITY))
        assert dict(teacher.scheme) == {"kind": "qe", "steps_per_year": heston.HESTON_STEPS_PER_YEAR, "psi_c": slv.PSI_C}
        assert teacher.assumptions and all(isinstance(a, str) and a for a in teacher.assumptions)
        assert not any(re.search(r"\d[\d.]{3,}", a) for a in teacher.assumptions)  # no long number in the assumptions
        json.dumps(teacher.as_dict())
    assert heston.HESTON_STEPS_PER_YEAR == 16 and heston.MODEL_COLUMNS == tuple(variance)[:2] + ("rate", "div") + tuple(variance)[5:]
    assert HESTON is heston.TEACHER and HESTON.name == "heston" and HESTON.sampler is heston.sample_worst_of and HESTON.bs_limit is heston.bs_limit
    assert BATES is bates.TEACHER and BATES.name == "bates" and BATES.sampler is bates.sample_worst_of and BATES.bs_limit is bates.bs_limit
    assert BATES.features[:9] == HESTON.features[:9] and set(heston.ASSUMPTIONS) < set(BATES.assumptions)
    # the jump columns of Bates are its own (their box is `jumps` above): the names, hard limits and transforms of the Merton ones, not the Merton features
    assert bates.JUMP_FEATURES == (bates.LAM, bates.MU_J, bates.SIGMA_J) == BATES.features[9:12]
    assert (bates.LAM_RANGE, bates.MU_J_RANGE, bates.SIGMA_J_RANGE) == ((0.0, 1.25), (-0.40, 0.0), (0.0, 0.25))
    for own, other in zip(bates.JUMP_FEATURES, merton.JUMP_FEATURES, strict=True):
        assert (own.name, own.hard_lo, own.hard_hi, own.transform, own.integer) == (other.name, other.hard_lo, other.hard_hi, other.transform, other.integer)
        assert own is not other, own.name
    assert (bates.BS_LAM, bates.BS_MU_J, bates.BS_SIGMA_J) == (0.0, -0.20, 0.125)  # no jump; the sizes, which then play no part, at the middle of their domains
    assert heston.asset_correlation(0.25, -0.6) == pytest.approx(0.36 + 0.64 * 0.25)
    assert heston.asset_correlation(np.array([0.0, 1.0]), 0.0).tolist() == [0.0, 1.0]


def test_bs_limit_rows_and_scheme_settings():
    rows = legacy.sobol_params(8, 4)
    h, b = HESTON.bs_limit(rows), BATES.bs_limit(rows)
    assert h.shape == (8, HESTON.dim) and b.shape == (8, BATES.dim) and HESTON.contains(h).all() and BATES.contains(b).all()
    for teacher, limit in ((HESTON, h), (BATES, b)):
        for name, bs_name in (("vol0", "sigma"), ("vol_inf", "sigma"), ("rho", "rho"), ("rate", "rate"), ("div", "div"), ("barrier", "barrier"), ("maturity", "maturity")):
            assert np.array_equal(limit[:, teacher.column(name)], rows[:, legacy.FEATURES.index(bs_name)]), name
        assert not limit[:, teacher.column("nu")].any() and not limit[:, teacher.column("rho_sv")].any()
    assert not b[:, BATES.column("lam")].any()

    # at the limit kappa plays no part: the paths do not depend on it, bit for bit
    other = h.copy()
    other[:, HESTON.column("kappa")] = heston.KAPPA.lo
    assert torch.equal(heston.sample_assets(torch.as_tensor(h), 3, 64, gen(1)), heston.sample_assets(torch.as_tensor(other), 3, 64, gen(1)))

    x = torch.as_tensor(design(HESTON, 4, 2))
    coarse = HESTON.with_scheme(steps_per_year=4)
    assert dict(coarse.scheme) == {**HESTON.scheme, "steps_per_year": 4}
    assert torch.equal(coarse.sampler(x, 2, 32, gen(3)), heston.sample_worst_of(x, 2, 32, gen(3), steps_per_year=4))
    assert not torch.equal(coarse.sampler(x, 2, 32, gen(3)), HESTON.sampler(x, 2, 32, gen(3)))
    xb = torch.as_tensor(design(BATES, 4, 2))
    assert torch.equal(BATES.with_scheme(steps_per_year=4).sampler(xb, 2, 32, gen(3)), bates.sample_worst_of(xb, 2, 32, gen(3), steps_per_year=4))
    for sampler, rows_ in ((heston.sample_assets, x), (heston.sample_worst_of, x), (bates.sample_assets, xb), (bates.sample_worst_of, xb)):
        with pytest.raises(TypeError):
            sampler(rows_, 2, 32, gen(3), psi_c=2.0)  # steps_per_year is the only scheme setting


def test_generic_design_and_labels_run_on_the_teachers():
    for teacher, seed in ((HESTON, 1), (BATES, 2)):
        x = design(teacher, 32, seed, widen=0.05)
        assert x.shape == (32, teacher.dim) and teacher.contains(x, widen=0.05).all()
        y, var = training_labels(teacher, x, 16, seed)
        assert y.shape == var.shape == (32, 2) and np.isfinite(y).all() and np.all(var >= 0.0)
        assert np.all(y[:, 0] > 0.0) and np.all(y[:, 1] >= 0.0)

        few = x[:3]  # sample-based labels are unbiased: against precise legs of other paths
        ref = mc_legs(teacher, few, 10_000, 100 + seed)
        label, label_var = training_labels(teacher, few, 2_000, seed)
        for col, leg in enumerate(("A", "K")):
            assert np.all(np.abs(label[:, col] - ref[leg]) <= N_SE * np.sqrt(label_var[:, col] + ref[f"var_{leg}"])), (teacher.name, leg)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_every_point_of_the_widened_boxes_is_a_valid_model(dtype):
    """A design and every corner of the model columns of the domain widened by 25 % (hard limits binding): finite, positive performances."""
    for teacher in (HESTON, BATES):
        lo, hi = teacher.box(0.25)
        model = [teacher.column(n) for n in teacher.names if n not in ("rate", "div", "barrier", "maturity")]
        corners = np.tile(0.5 * (lo + hi), (2 ** len(model), 1))
        for row, bits in enumerate(product((0, 1), repeat=len(model))):
            corners[row, model] = np.where(bits, hi[model], lo[model])
        corners[:, teacher.column("maturity")] = 3.0
        x = np.concatenate([design(teacher, 64, 9, widen=0.25), corners])
        assert teacher.contains(x, widen=0.25).all() and not teacher.contains(corners).any()
        perf = teacher.sampler(torch.as_tensor(x, dtype=dtype), 3, 32, gen(4))
        assert perf.dtype == dtype and perf.shape == (x.shape[0], 32, 3) and bool(torch.isfinite(perf).all()) and perf.min() > 0.0
    lo, hi = HESTON.box(0.25)
    rho, rho_sv = (np.array([lo[HESTON.column(n)], hi[HESTON.column(n)]]) for n in ("rho", "rho_sv"))
    corr = heston.asset_correlation(rho[:, None], rho_sv[None, :])  # the jump sizes of Bates are correlated at this level
    assert corr.min() >= CORRELATION_LIMITS[0] and corr.max() <= CORRELATION_LIMITS[1]


def test_input_validation():
    x = torch.as_tensor(design(HESTON, 4, 2))
    xb = torch.as_tensor(design(BATES, 4, 2))
    for sampler, rows in ((heston.sample_assets, x), (bates.sample_assets, xb)):
        with pytest.raises(ValueError, match="even number of paths"):
            sampler(rows, 2, 33, gen(0))
        assert sampler(rows, 2, 33, gen(0), antithetic=False).shape == (N_ASSETS, 4, 33, 2)
        with pytest.raises(ValueError, match="at least 1"):
            sampler(rows, 2, 32, gen(0), steps_per_year=0)
        with pytest.raises(ValueError, match="rows must be"):
            sampler(rows[:, :-1], 2, 32, gen(0))
    for name, value in (("kappa", 0.0), ("vol_inf", 0.0), ("vol0", -0.1), ("nu", -0.1), ("rho_sv", 1.0), ("rho_sv", -1.0), ("rho", 1.01), ("rho", -0.51), ("nu", math.nan)):
        bad = x.clone()
        bad[1, HESTON.column(name)] = value
        with pytest.raises(ValueError, match="Heston parameters out of range"):
            heston.sample_assets(bad, 2, 32, gen(0))
    for name, value in (("sigma_j", -0.01), ("mu_j", math.nan), ("lam", -0.1), ("kappa", -1.0)):
        bad = xb.clone()
        bad[1, BATES.column(name)] = value
        with pytest.raises(ValueError):
            bates.sample_assets(bad, 2, 32, gen(0))
    # jump sizes without a finite law: not a number, infinite, or a compensation lam kappa_J beyond the range of the dtype (the exponential of 800; of 90 or more in float32)
    sizes = (("sigma_j", -0.01), ("sigma_j", math.nan), ("sigma_j", math.inf), ("mu_j", math.nan), ("mu_j", math.inf), ("mu_j", -math.inf), ("sigma_j", 40.0), ("mu_j", 800.0))
    for (name, value), dtype in list(product(sizes, (torch.float64, torch.float32))) + [(("sigma_j", 14.0), torch.float32), (("mu_j", 90.0), torch.float32)]:
        bad = xb.to(dtype, copy=True)
        bad[1, BATES.column(name)] = value
        assert bad[1, BATES.column("lam")] > 0.0
        with pytest.raises(ValueError, match="jump sizes out of range"):
            bates.sample_assets(bad, 2, 32, gen(0))
    for name in ("sigma_j", "mu_j"):  # an infinite size is refused without a jump too, where nothing is compensated
        bad = xb.clone()
        bad[1, BATES.column("lam")], bad[1, BATES.column(name)] = 0.0, math.inf
        with pytest.raises(ValueError, match="jump sizes out of range"):
            bates.sample_assets(bad, 2, 32, gen(0))


def test_a_non_finite_result_is_an_error_not_a_returned_value():
    """Rows that pass the range checks and whose performances are not finite numbers: FloatingPointError, from both teachers.

    A rate or a dividend yield that is not a number or is infinite, and a carry beyond the range of the dtype (the
    exponential of 1000 in float64, of 100 in float32 from the second year on).
    """
    cases = (("rate", math.nan, torch.float64), ("div", math.inf, torch.float32), ("rate", 1000.0, torch.float64), ("div", -1000.0, torch.float64), ("rate", 50.0, torch.float32))
    for module, teacher in ((heston, HESTON), (bates, BATES)):
        x = torch.as_tensor(design(teacher, 4, 2))
        for name, value, dtype in cases:
            bad = x.to(dtype, copy=True)
            bad[1, teacher.column(name)] = value
            for sampler in (module.sample_assets, module.sample_worst_of):
                with pytest.raises(FloatingPointError, match="non-finite"):
                    sampler(bad, 3, 32, gen(0))
    bad = torch.as_tensor(design(HESTON, 4, 2))
    bad[1, HESTON.column("rate")] = math.nan
    with pytest.raises(FloatingPointError, match="non-finite"):
        heston.qe_branch_shares(bad, 3, 32, gen(0))


# Law of the Heston sampler


def test_each_asset_is_a_martingale_on_the_forward_down_to_low_feller_ratios():
    points = HESTON.rows(
        vol0=[0.21, 0.45, 0.10, 0.45, 0.30], rho=[0.5, 0.0, 1.0, -0.4, 0.3], rate=[0.02, 0.05, -0.01, 0.0, 0.03], div=[0.01, 0.0, 0.05, 0.02, 0.0], barrier=0.60,
        vol_inf=[0.23, 0.45, 0.45, 0.10, 0.20], kappa=[1.2, 0.5, 4.0, 0.5, 2.0], nu=[3.3, 4.0, 4.0, 4.0, 0.0], rho_sv=[-0.7, -0.9, -0.9, -0.9, -0.5], maturity=3,
    )  # Feller ratios 2 kappa / nu^2: 0.22, 0.06, 0.5, 0.06 (with V_0 = 20) and a deterministic variance
    perf = heston.sample_assets(torch.as_tensor(points), 3, 200_000, gen(11)).numpy()
    carry = points[:, HESTON.column("rate")] - points[:, HESTON.column("div")]
    for j in range(points.shape[0]):
        for i in range(3):
            for a in range(N_ASSETS):
                mean, se = mc_estimate(perf[a, j, :, i] * math.exp(-carry[j] * (i + 1)), True)
                assert abs(mean - 1.0) <= N_SE * se, (j, i, a, (mean - 1.0) / se)

    shares = heston.qe_branch_shares(torch.as_tensor(points), 3, 4_000, gen(12))
    assert set(shares) == {"exponential", "fallback"} and all(s.shape == (5,) and s.dtype == torch.float64 for s in shares.values())
    assert np.all(shares["exponential"].numpy()[:4] > 0.1) and shares["exponential"][4] == 0.0
    assert not shares["fallback"].any()


def test_branch_shares_are_a_recount_of_the_path_steps_of_each_branch():
    """`qe_branch_shares` against a count on the same draws: the variance normal is the first of the four of each step.

    Points: a low Feller ratio; out of reach of the exponential branch; a positive correlation, a leverage above 1 and V_0 = 25, where a
    year-long step leaves the martingale correction undefined on some path-steps (Gaussian fallback). One step a year and the published step count.
    """
    x = torch.as_tensor(HESTON.rows(vol0=[0.45, 0.20, 5.5], rho=0.3, rate=0.0, div=0.0, barrier=0.60, vol_inf=[0.45, 0.25, 1.1], kappa=[0.5, 4.0, 2.0], nu=[4.0, 1.0, 4.0], rho_sv=[-0.9, -0.5, 0.9], maturity=3))
    n_points, n_obs, n_paths = x.shape[0], 3, 2_000
    vol0, vol_inf, kappa, nu, rho_sv = (column.reshape(n_points, 1) for column in HESTON.columns(x, "vol0", "vol_inf", "kappa", "nu", "rho_sv"))
    for steps in (1, heston.HESTON_STEPS_PER_YEAR):
        shares = heston.qe_branch_shares(x, n_obs, n_paths, gen(171), steps_per_year=steps)
        draws = gen(171)
        c = heston.qe_step_constants(1.0 / steps, kappa, nu, rho_sv)
        v = ((vol0 / vol_inf) ** 2).expand(n_points, n_paths)
        counts = torch.zeros((2, n_points), dtype=torch.int64)
        for _ in range(n_obs * steps):
            z_v = torch.randn((N_ASSETS + 1, n_points, n_paths // 2), generator=draws, dtype=torch.float64)[0]
            q = heston.qe_variance_step(v, torch.cat([z_v, -z_v], dim=1), c)
            assert q.exponential is not None
            counts[0] += q.exponential.sum(dim=1)
            counts[1] += heston.qe_log_increment(v, q, vol_inf, torch.zeros_like(v), c)[1].sum(dim=1)
            v = q.v_next
        path_steps = n_paths * n_obs * steps
        assert torch.equal(shares["exponential"], counts[0].double() / path_steps) and torch.equal(shares["fallback"], counts[1].double() / path_steps), steps
        exponential, fallback = shares["exponential"].tolist(), shares["fallback"].tolist()
        assert 0.5 < exponential[0] <= 1.0 and exponential[1] == 0.0 and fallback[:2] == [0.0, 0.0]
        assert steps > 1 or 0.0 < fallback[2] <= 1.0  # year-long steps: the fallback is live at the third point


@pytest.mark.parametrize(("params", "seed"), COS_CASES, ids=[f"feller_{p.feller_ratio:.2f}" for p, _ in COS_CASES])
def test_single_asset_puts_match_the_cos_prices(params, seed):
    n_years = 3
    x = torch.as_tensor(HESTON.rows(**CARRY, rho=0.0, maturity=n_years, **variance_columns(params)))
    exponential_share = float(heston.qe_branch_shares(x, n_years, 2_000, gen(seed))["exponential"][0])
    assert (exponential_share > 0.1) == (params.feller_ratio < 2.0 / 3.0) and (exponential_share == 0.0) == (params.feller_ratio > 1.0)
    perf = heston.sample_assets(x, n_years, 300_000, gen(seed))[:, 0].numpy()
    for i in range(n_years):
        t = i + 1.0
        ref = put_prices(np.log(STRIKES), t, params)  # undiscounted, per unit of forward
        for strike, price in zip(STRIKES, ref):
            mean, se = mc_estimate(np.maximum(strike - perf[:, :, i] / forward(t), 0.0).mean(axis=0), True)
            assert abs(mean - price) <= N_SE * se + PUT_ALLOWANCE, (t, strike, mean, float(price), se)


def test_worst_of_matches_a_three_asset_assembly_of_the_numpy_scheme():
    """Common variance step and equicorrelated asset normals, against the same scheme assembled in numpy (Cholesky factor)."""
    cols, rho_b, n_years = variance_columns(CALIBRATED_LIKE), 0.4, 2
    x = torch.as_tensor(HESTON.rows(rate=0.0, div=0.0, barrier=0.60, rho=rho_b, maturity=n_years, **cols))
    worst = heston.sample_worst_of(x, n_years, 200_000, gen(21))[0].numpy()
    ref = numpy_worst_of(cols, rho_b, n_years, 200_000, heston.HESTON_STEPS_PER_YEAR, 22)
    for i in range(n_years):
        for label, f in [("mean", lambda w: w)] + [(f"P(< {k})", lambda w, k=k: (w < k).astype(float)) for k in STRIKES[:3]]:
            (mean, se), (mean_ref, se_ref) = mc_estimate(f(worst[:, i]), True), mc_estimate(f(ref[:, i]))
            assert abs(mean - mean_ref) <= N_SE * math.hypot(se, se_ref), (i, label, mean, mean_ref)
    assert np.mean(worst[:, 1] < STRIKES[0]) > 0.01


# Black-Scholes limit


def test_zero_vol_of_vol_at_the_long_run_variance_is_the_black_scholes_law():
    rows = np.array([[0.25, 0.5, 0.02, 0.025, 0.60, 2.0], [0.40, 0.0, -0.01, 0.050, 0.70, 2.0]])  # sigma, rho, rate, div, barrier, maturity
    perf = heston.sample_assets(torch.as_tensor(HESTON.bs_limit(rows)), 2, 200_000, gen(31)).numpy()
    for j, (sigma, rho, rate, div, _, _) in enumerate(rows):
        for i in range(2):
            t = i + 1.0
            fwd = math.exp((rate - div) * t)
            for strike in STRIKES:
                mean, se = mc_estimate(np.maximum(strike * fwd - perf[:, j, :, i], 0.0).mean(axis=0), True)
                assert abs(mean - black_put(fwd, strike * fwd, t, sigma)) <= N_SE * se, (j, t, strike, "put")
                mean, se = mc_estimate((perf[:, j, :, i] < strike * fwd).mean(axis=0), True)
                assert abs(mean - black_digital_put(fwd, strike * fwd, t, sigma)) <= N_SE * se, (j, t, strike, "digital")
        y = np.log(perf[:, j, :, 0])
        assert y.std(axis=1) == pytest.approx(sigma, rel=1e-2)
        assert np.corrcoef(y)[np.triu_indices(N_ASSETS, 1)] == pytest.approx(rho, abs=CORRELATION_TOLERANCE)


@pytest.mark.parametrize("steps", [1, 4, 64])
def test_steps_per_year_sets_the_step_length(steps):
    """At the Black-Scholes limit every step is exact, so the law does not depend on the grid: `steps` steps cover one year.

    Variance of the centred one- and two-year log-returns against sigma^2 t at step counts other than the published
    one, and the Bates sampler without jumps on the same grid, bit for bit (it hands the setting to the Heston part).
    """
    sigma, rate, div = 0.25, 0.02, 0.025
    rows = np.array([[sigma, 0.5, rate, div, 0.60, 2.0]])
    x = torch.as_tensor(HESTON.bs_limit(rows))
    y = torch.log(heston.sample_assets(x, 2, 100_000, gen(161), steps_per_year=steps))[:, 0].numpy()
    for i in range(2):
        t = i + 1.0
        for a in range(N_ASSETS):
            var, se = mc_estimate((y[a, :, i] - (rate - div - 0.5 * sigma**2) * t) ** 2, True)
            assert abs(var - sigma**2 * t) <= N_SE_WIDE * se, (steps, t, a, var, se)
    with_jump_columns = bates.sample_assets(torch.as_tensor(BATES.bs_limit(rows)), 2, 64, gen(162), steps_per_year=steps)
    assert torch.equal(with_jump_columns, heston.sample_assets(x, 2, 64, gen(162), steps_per_year=steps))


def test_bs_limit_worst_of_legs_match_the_published_black_scholes_sampler():
    rows = np.array([[0.25, 0.5, 0.02, 0.025, 0.60, 3.0], [0.40, 0.2, 0.00, 0.030, 0.70, 2.0]])
    ref = legacy.mc_legs(rows, 400_000, 41)
    for teacher in (HESTON, BATES):
        got = mc_legs(teacher, teacher.bs_limit(rows), 100_000, 42)
        for leg in ("A", "K"):
            assert np.all(np.abs(got[leg] - ref[leg]) <= N_SE * np.sqrt(got[f"var_{leg}"] + ref[f"var_{leg}"])), (teacher.name, leg)


# Dependence between the assets


@pytest.mark.parametrize(("rho_b", "rho_sv"), [(0.0, -0.6), (0.5, -0.8), (-0.3, 0.0)])
def test_annual_log_returns_have_the_correlation_of_the_model(rho_b, rho_sv):
    """Corr(Y_a, Y_b) = 1 - (1 - rho_sv^2) (1 - rho_B) w / Var(Y) for the one-year log-returns Y, w their expected integrated variance.

    Y_a - Y_b integrates sqrt(v) against sqrt(1 - rho_sv^2) (dB_a - dB_b): variance 2 (1 - rho_sv^2) (1 - rho_B) w, also 2 Var(Y) (1 - Corr).
    The Brownian correlation rho_sv^2 + (1 - rho_sv^2) rho_B equals it only where Var(Y) = w; with vol of vol and leverage the extra variance is common to the assets.
    """
    p = HestonParams(kappa=1.5, theta=0.25**2, xi=0.3 * 0.25, rho=rho_sv, v0=0.20**2)
    x = torch.as_tensor(HESTON.rows(**CARRY, rho=rho_b, maturity=1, **variance_columns(p)))
    y = torch.log(heston.sample_assets(x, 1, 200_000, gen(51)))[:, 0, :, 0].numpy()
    brownian = rho_sv**2 + (1.0 - rho_sv**2) * rho_b  # the variance factor is common, the residual parts are correlated at rho_B
    target = 1.0 - (1.0 - rho_sv**2) * (1.0 - rho_b) * float(p.integrated_variance(1.0)) / cumulants(1.0, p)[1]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        corr, se = correlation_estimate(y[a], y[b])
        # continuous-time reference: Var(Y) of the scheme is within the allowance of it, which moves the correlation by (1 - Corr) times as much
        assert abs(corr - target) <= N_SE_WIDE * se + (1.0 - target) * VARIANCE_ALLOWANCE, (a, b, corr, target, se)
    assert heston.asset_correlation(rho_b, rho_sv) == pytest.approx(brownian, abs=1e-15)
    assert brownian <= target < brownian + CORRELATION_TOLERANCE
    assert abs(target - rho_b) > 5 * CORRELATION_TOLERANCE or rho_sv == 0.0


def test_unit_residual_correlation_gives_three_identical_assets_and_the_lower_limit_is_valid():
    x = HESTON.rows(**CARRY, rho=[1.0, 1.0, CORRELATION_LIMITS[0]], maturity=2, **{k: [v, v, v] for k, v in variance_columns(CALIBRATED_LIKE).items()})
    x[1, HESTON.column("nu")] = 0.0
    perf = heston.sample_assets(torch.as_tensor(x), 2, 2_000, gen(61))
    assert torch.equal(perf[0, :2], perf[1, :2]) and torch.equal(perf[0, :2], perf[2, :2])
    assert not torch.equal(perf[0, 2], perf[1, 2]) and torch.isfinite(perf).all()
    xb = BATES.rows(**dict(zip(HESTON.names, x[:1].T)), **JUMPS)
    jumped = bates.sample_assets(torch.as_tensor(xb), 2, 2_000, gen(61))
    assert torch.equal(jumped[0], jumped[1]) and torch.equal(jumped[0], jumped[2])


# Bates


def test_bates_without_jumps_is_the_heston_sampler_bit_for_bit():
    xb = design(BATES, 8, 3, widen=0.05)
    xb[:, BATES.column("lam")] = 0.0
    xh = xb[:, [BATES.column(n) for n in HESTON.names]]
    far = xb.copy()
    far[0, BATES.column("sigma_j")], far[1, BATES.column("mu_j")], far[2, BATES.column("mu_j")] = 40.0, 800.0, -1e30
    for dtype in (torch.float64, torch.float32):
        expected = heston.sample_assets(torch.as_tensor(xh, dtype=dtype), 4, 64, gen(71))
        for rows in (xb, far):
            with_jump_columns = bates.sample_assets(torch.as_tensor(rows, dtype=dtype), 4, 64, gen(71))
            assert with_jump_columns.dtype == dtype and with_jump_columns.shape == (N_ASSETS, 8, 64, 4)
            assert torch.equal(with_jump_columns, expected)
    assert torch.equal(bates.sample_worst_of(torch.as_tensor(xb), 4, 64, gen(71)), heston.sample_worst_of(torch.as_tensor(xh), 4, 64, gen(71)))
    xb[:, BATES.column("lam")] = 0.5  # with jumps the same generator state gives other performances
    assert not torch.equal(bates.sample_assets(torch.as_tensor(xb), 4, 64, gen(71)), heston.sample_assets(torch.as_tensor(xh), 4, 64, gen(71)))


def test_bates_log_return_moments_and_martingale():
    """Mean and variance of ln(S_t / F_t): the Heston cumulants plus those of the compound Poisson sum, the drift giving up lam kappa_J."""
    n_years, p = 2, MODERATE
    x = torch.as_tensor(BATES.rows(**CARRY, rho=0.3, maturity=n_years, **variance_columns(p), **JUMPS))
    perf = bates.sample_assets(x, n_years, 400_000, gen(81))[:, 0].numpy()
    lam, mu_j, sigma_j = JUMPS["lam"], JUMPS["mu_j"], JUMPS["sigma_j"]
    kappa_j = math.expm1(mu_j + 0.5 * sigma_j**2)
    for i in range(n_years):
        t = i + 1.0
        c1, c2 = cumulants(t, p)
        mean_ref = c1 + lam * t * (mu_j - kappa_j)
        var_ref = c2 + lam * t * (mu_j**2 + sigma_j**2)
        for a in range(N_ASSETS):
            ratio = perf[a, :, i] / forward(t)
            mean, se = mc_estimate(ratio, True)
            assert abs(mean - 1.0) <= N_SE * se, (t, a, "martingale")
            mean, se = mc_estimate(np.log(ratio), True)
            assert abs(mean - mean_ref) <= N_SE * se + MEAN_ALLOWANCE, (t, a, mean, mean_ref, se)
            var, se = mc_estimate((np.log(ratio) - mean_ref) ** 2, True)
            assert abs(var - var_ref) <= N_SE * se + VARIANCE_ALLOWANCE * var_ref, (t, a, var, var_ref, se)
    assert lam * (mu_j**2 + sigma_j**2) > 0.2 * var_ref / n_years


def test_bates_without_stochastic_volatility_is_merton():
    """nu = 0 at the long-run variance: Black-Scholes plus the jumps, priced by the Poisson-weighted Black series."""
    sigma, rho_b, rho_sv = 0.18, 0.3, -0.6
    x = torch.as_tensor(BATES.rows(**CARRY, vol0=sigma, vol_inf=sigma, kappa=1.5, nu=0.0, rho=rho_b, rho_sv=rho_sv, maturity=2, **JUMPS))
    perf = bates.sample_assets(x, 2, 400_000, gen(91))[:, 0].numpy()
    for i in range(2):
        t = i + 1.0
        for strike in STRIKES:
            mean, se = mc_estimate(np.maximum(strike - perf[:, :, i] / forward(t), 0.0).mean(axis=0), True)
            # the diffusive variance of the scheme's Gaussian limit is sigma^2 t up to the allowance (exactly at rho_sv = 0)
            assert abs(mean - merton_put(strike, t, sigma, **JUMPS)) <= N_SE * se + PUT_ALLOWANCE, (t, strike)

    # one-year log-returns: common jump dates, jump sizes correlated at the asset correlation of the Brownian motions
    lam, mu_j, sigma_j = JUMPS["lam"], JUMPS["mu_j"], JUMPS["sigma_j"]
    corr = rho_sv**2 + (1.0 - rho_sv**2) * rho_b
    expected = (sigma**2 * corr + lam * (mu_j**2 + sigma_j**2 * corr)) / (sigma**2 + lam * (mu_j**2 + sigma_j**2))
    assert np.corrcoef(np.log(perf[:, :, 0]))[np.triu_indices(N_ASSETS, 1)] == pytest.approx(expected, abs=CORRELATION_TOLERANCE)
    independent_sizes = (sigma**2 * corr + lam * mu_j**2) / (sigma**2 + lam * (mu_j**2 + sigma_j**2))
    assert expected - independent_sizes > 2 * CORRELATION_TOLERANCE


# Layout: antithetic halves, common random numbers, dtypes and devices


def test_antithetic_halves_mirror_the_normals_and_share_the_jump_counts():
    n_years, half = 2, 2_000
    cols = dict(**CARRY, vol0=0.30, vol_inf=0.20, kappa=1.5, rho=0.3, rho_sv=-0.6, maturity=n_years)
    # nu = 0: the variance is deterministic and X is linear in the normals: the two halves add up to a constant
    xh = torch.as_tensor(HESTON.rows(**cols, nu=0.0))
    y = torch.log(heston.sample_assets(xh, n_years, 2 * half, gen(111)))[:, 0]
    pair_sum = y[:, :half] + y[:, half:]
    assert float((pair_sum - pair_sum[:, :1]).abs().max()) < 1e-12 and float(y[:, :half, 0].std()) > 0.1

    # Bates on the same generator state: the pair sums move by 2 (N mu_j - lam kappa_J t), N the jumps so far, shared by the halves
    xb = torch.as_tensor(BATES.rows(**cols, nu=0.0, **JUMPS))
    yb = torch.log(bates.sample_assets(xb, n_years, 2 * half, gen(111)))[:, 0]
    kappa_j = math.expm1(JUMPS["mu_j"] + 0.5 * JUMPS["sigma_j"] ** 2)
    years = torch.arange(1, n_years + 1, dtype=torch.float64)
    counts = (0.5 * (yb[:, :half] + yb[:, half:] - pair_sum) + JUMPS["lam"] * kappa_j * years) / JUMPS["mu_j"]
    assert float((counts - counts.round()).abs().max()) < 1e-9 and counts.min() > -0.5
    assert torch.equal(counts[0].round(), counts[1].round()) and torch.equal(counts[0].round(), counts[2].round())
    assert bool((counts[0].diff(dim=1) > -0.5).all())
    total = counts[0, :, -1].numpy()
    assert abs(total.mean() - JUMPS["lam"] * n_years) <= N_SE * math.sqrt(JUMPS["lam"] * n_years / half)
    assert float((yb[:, :half] - y[:, :half]).std()) > 0.05

    # with a vol of vol each half has its own variance path: mirrored normals, no exact identity
    y = torch.log(heston.sample_assets(torch.as_tensor(HESTON.rows(**cols, nu=2.0)), n_years, 2 * half, gen(112)))[0, 0, :, 0].numpy()
    assert -1.0 < np.corrcoef(y[:half], y[half:])[0, 1] < -0.5


def test_fixed_seed_and_shapes_give_common_random_numbers():
    for teacher, module in ((HESTON, heston), (BATES, bates)):
        x = torch.as_tensor(design(teacher, 8, 5))
        base = module.sample_assets(x, 3, 64, gen(121))
        assert torch.equal(base, module.sample_assets(x, 3, 64, gen(121)))
        assert not torch.equal(base, module.sample_assets(x, 3, 64, gen(122)))
        assert torch.equal(module.sample_worst_of(x, 3, 64, gen(121)), base.amin(dim=0))
        for name in teacher.names[:-1]:
            bumped = x.clone()
            j = teacher.column(name)
            bumped[:, j] += 1e-7 * (teacher.hi[j] - teacher.lo[j]) * torch.where(x[:, j] < 0.5 * (teacher.lo[j] + teacher.hi[j]), 1.0, -1.0)
            moved = float((torch.log(module.sample_assets(bumped, 3, 64, gen(121))) - torch.log(base)).abs().max())
            assert moved < 1e-4, (teacher.name, name, moved)
            assert moved > 0.0 or name == "barrier", (teacher.name, name)


# Two points apart in every column: the first with high volatilities, a negative carry and frequent large jumps, out of reach of the
# exponential branch; the second with low volatilities, a positive carry and rare small jumps, at a low Feller ratio.
POINT_A = {"vol0": 0.45, "rho": 0.8, "rate": -0.01, "div": 0.04, "barrier": 0.50, "vol_inf": 0.30, "kappa": 3.5, "nu": 1.0, "rho_sv": -0.2, "lam": 1.2, "mu_j": -0.35, "sigma_j": 0.22, "maturity": 2}
POINT_B = {"vol0": 0.12, "rho": 0.1, "rate": 0.05, "div": 0.00, "barrier": 0.70, "vol_inf": 0.25, "kappa": 0.6, "nu": 3.5, "rho_sv": -0.8, "lam": 0.2, "mu_j": -0.05, "sigma_j": 0.05, "maturity": 3}


def point_rows(teacher, *points: dict, dtype: torch.dtype = torch.float64, device: str = "cpu") -> torch.Tensor:
    """Rows of `teacher` for points given as dictionaries (the columns the teacher does not have are left out)."""
    return torch.as_tensor(teacher.rows(**{key: [p[key] for p in points] for key in teacher.names}), dtype=dtype, device=device)


def assert_a_row_does_not_depend_on_the_other_row(teacher, module, n_obs: int, n_paths: int, dtype: torch.dtype, device: str = "cpu") -> None:
    """Bit for bit, on one generator state: a row of a two-point call keeps its performances when the other row changes in every column, in either place.

    On the CPU torch.poisson takes as many uniforms as its counts ask for, so in the second place the row before keeps the intensity of the row compared
    (the Heston teacher does not read it). A call with the same row twice gives different places: they do not share their normals.
    """
    sample = lambda *points: module.sample_assets(point_rows(teacher, *points, dtype=dtype, device=device), n_obs, n_paths, gen(181, device))  # noqa: E731
    for own, other in ((POINT_A, POINT_B), (POINT_B, POINT_A)):
        alone = sample(own, own)
        assert torch.equal(sample(own, other)[:, 0], alone[:, 0]), (teacher.name, dtype, device, n_paths)
        assert torch.equal(sample({**other, "lam": own["lam"]}, own)[:, 1], alone[:, 1]), (teacher.name, dtype, device, n_paths)
        assert not torch.equal(alone[:, 0], alone[:, 1]), (teacher.name, dtype, device, n_paths)


@pytest.mark.parametrize("name", ["heston", "bates"])
def test_each_point_of_a_call_has_its_own_parameters_and_its_own_paths(name):
    """What a call returns for a point depends on its row and on its place in the call, never on the other rows.

    Bit for bit in both precisions, with two points, two base paths and two dates (no axis can stand in for another) and with more. Then on a large
    sample: two equal rows of one call have uncorrelated log-returns, and each row of a four-point call has the puts of a one-point call on another seed.
    """
    teacher, module = (HESTON, heston) if name == "heston" else (BATES, bates)
    for dtype, (n_obs, n_paths) in product((torch.float64, torch.float32), ((2, 4), (3, 64))):
        assert_a_row_does_not_depend_on_the_other_row(teacher, module, n_obs, n_paths, dtype)

    n = 100_000
    rows = lambda *points: point_rows(teacher, *points)  # noqa: E731
    perf = module.sample_assets(rows(POINT_A, POINT_A, POINT_B, POINT_B), 2, n, gen(182)).numpy()
    y = np.log(perf)
    for j, i, a, b in product((0, 2), range(2), range(N_ASSETS), range(N_ASSETS)):  # any asset of a row against any asset of its twin, at both dates
        corr = np.corrcoef(y[a, j, :, i], y[b, j + 1, :, i])[0, 1]
        assert abs(corr) <= N_SE_WIDE / math.sqrt(n / 2), (j, i, a, b, corr)

    def puts(p: np.ndarray) -> np.ndarray:
        """(3, n, 2) performances of one point -> means and standard errors (4, 2) of the puts struck at the initial level, on the first asset and on the worst of the three, at the two dates."""
        return np.array([mc_estimate(np.maximum(1.0 - level[:, i], 0.0), True) for level in (p[0], p.min(axis=0)) for i in range(2)])

    got = [puts(perf[:, j]) for j in range(4)]
    for first, point, seed in ((0, POINT_A, 183), (2, POINT_B, 184)):
        ref = puts(module.sample_assets(rows(point), 2, n, gen(seed)).numpy()[:, 0])
        for j in (first, first + 1):
            assert np.all(np.abs(got[j][:, 0] - ref[:, 0]) <= N_SE_WIDE * np.hypot(got[j][:, 1], ref[:, 1])), (j, got[j], ref)
    assert np.all(np.abs(got[0][:, 0] - got[2][:, 0]) > 10.0 * np.hypot(got[0][:, 1], got[2][:, 1]))


@pytest.fixture(scope="module")
def reference_legs():
    """Rows of the two teachers with a live vol of vol, and their float64 CPU legs (reference of the float32 and MPS checks)."""
    first, second = variance_columns(CALIBRATED_LIKE), variance_columns(MODERATE)
    xh = HESTON.rows(rate=[0.02, 0.0], div=[0.025, 0.03], barrier=[0.60, 0.70], rho=[0.5, 0.2], maturity=[3, 2], **{k: [first[k], second[k]] for k in first})
    xb = BATES.rows(**dict(zip(HESTON.names, xh.T)), **JUMPS)
    return {"heston": (HESTON, xh, mc_legs(HESTON, xh, 100_000, 131)), "bates": (BATES, xb, mc_legs(BATES, xb, 100_000, 132))}


def test_float32_runs_on_the_cpu_and_gives_the_float64_law(reference_legs):
    for teacher, x, ref in reference_legs.values():
        assert teacher.sampler(torch.as_tensor(x, dtype=torch.float32), 3, 64, gen(0)).dtype == torch.float32
        got = mc_legs(teacher, x, 100_000, 141, dtype=torch.float32)
        for leg in ("A", "K"):
            assert np.all(got[f"var_{leg}"] > 0.0)
            assert np.all(np.abs(got[leg] - ref[leg]) <= N_SE * np.sqrt(got[f"var_{leg}"] + ref[f"var_{leg}"])), (teacher.name, leg)


@needs_mps
def test_samplers_run_in_float32_on_mps(reference_legs):
    for teacher, x, ref in reference_legs.values():
        xt = torch.as_tensor(x, dtype=torch.float32, device="mps")
        worst = teacher.sampler(xt, 3, 64, gen(0, "mps"))
        assert worst.device.type == "mps" and worst.dtype == torch.float32 and worst.shape == (2, 64, 3) and bool(torch.isfinite(worst).all())
        assert torch.equal(worst, teacher.sampler(xt, 3, 64, gen(0, "mps")))
        got = mc_legs(teacher, x, 100_000, 151, device="mps", dtype=torch.float32)
        for leg in ("A", "K"):
            assert np.all(np.abs(got[leg] - ref[leg]) <= N_SE * np.sqrt(got[f"var_{leg}"] + ref[f"var_{leg}"])), (teacher.name, leg)

    # several points in one call, as the training labels are simulated on this device: each row has its own parameters and paths
    for teacher, module in ((HESTON, heston), (BATES, bates)):
        assert_a_row_does_not_depend_on_the_other_row(teacher, module, 3, 64, torch.float32, "mps")

    # one QE step on MPS against the CPU, same float32 inputs: both branches, the exponential one through erfc
    kappa, eps, rho, dt, lev_hi = QE_CASES[1]
    v, lev, z_v, z_x = (np.asarray(a, dtype=np.float32) for a in qe_inputs(8, lev_hi))
    out = {}
    for device in ("cpu", "mps"):
        on = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
        c = heston.qe_step_constants(dt, on([kappa]), on([eps]), on([rho]))
        q = heston.qe_variance_step(on(v), on(z_v), c)
        out[device] = (q.v_next.cpu(), heston.qe_log_increment(on(v), q, on(lev), on(z_x), c)[0].cpu())
    for on_cpu, on_mps in zip(out["cpu"], out["mps"]):
        assert bool(torch.isfinite(on_mps).all()) and torch.allclose(on_mps, on_cpu, rtol=1e-4, atol=1e-5)
