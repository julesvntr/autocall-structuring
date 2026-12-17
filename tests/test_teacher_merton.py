"""Tests of the Merton jump-diffusion teacher (`autocall.surrogate.teachers.merton`).

Monte Carlo comparisons are in standard errors on antithetic pair averages, with fixed seeds.
The references (Poisson-weighted Black series, closed-form moments of the annual log-returns,
one-factor quadrature for the worst-of) share no code with the sampler.
A row without a finite law must raise, never return a value that is not a number.
"""

import json
import math
import re
from itertools import combinations

import numpy as np
import pytest
import torch
from scipy.special import ndtr
from scipy.stats import poisson

from autocall.mc.engine import black_call, black_digital_put, black_put
from autocall.product import mc_estimate
from autocall.surrogate import data as legacy
from autocall.surrogate.data import N_ASSETS
from autocall.surrogate.teachers import (
    BARRIER,
    BS_FEATURES,
    CORRELATION_LIMITS,
    DIV,
    LEG_KEYS,
    MATURITY,
    RATE,
    bs,
    design,
    get_teacher,
    mc_legs,
    merton,
    path_diagnostics,
    training_labels,
)

MERTON = get_teacher("merton")
needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available on this machine")

N_SE = 4.0  # tolerance in standard errors
N_PATHS = 400_000
MIN_IN_THE_MONEY = 400  # below this many expected paths in the money the sample standard error is unreliable
STRIKES = (0.4, 0.6, 0.8, 1.0, 1.2)  # fractions of the initial level, protection barriers included
N_TERMS = 80  # the mass left out is checked where the series is summed
N_NODES = 200  # converged well below a standard error
PAIRS = tuple(combinations(range(N_ASSETS), 2))

# Rows by feature name; the maturity column is not read by the sampler.
CRASH = dict(sigma=0.15, rho=0.3, rate=0.02, div=0.01, barrier=0.60, lam=0.25, mu_j=-0.40, sigma_j=0.25, maturity=5)  # mid-domain jumps
RARE = dict(sigma=0.08, rho=0.5, rate=0.0, div=0.0, barrier=0.60, lam=0.05, mu_j=-0.80, sigma_j=0.25, maturity=5)  # quiet stocks, a rare and deep crash
WILD = dict(sigma=0.40, rho=0.0, rate=-0.01, div=0.05, barrier=0.60, lam=0.5, mu_j=-0.80, sigma_j=0.50, maturity=8)  # every jump setting at its most violent
FIXED = dict(sigma=0.20, rho=0.4, rate=0.03, div=0.0, barrier=0.60, lam=0.3, mu_j=-0.50, sigma_j=0.0, maturity=5)  # lower edge of sigma_j: every jump of the same size
# Rows in the Black-Scholes order (sigma, rho, rate, div, barrier, maturity).
BS_ROWS = np.array([
    [0.25, 0.5, 0.02, 0.025, 0.60, 5.0],  # mid-domain note
    [0.40, 0.0, -0.01, 0.050, 0.70, 8.0],  # volatile, independent assets, negative rate
    [0.10, 1.0, 0.05, 0.000, 0.40, 2.0],  # quiet, three identical assets
])


def _generator(seed: int, device: str = "cpu") -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def _assets(row, n_obs: int, n_paths: int, seed: int, dtype=torch.float64, device: str = "cpu", antithetic: bool = True) -> np.ndarray:
    """Performances (3, n_paths, n_obs) of one row (dict by feature name or array in column order), float64 numpy."""
    x = MERTON.rows(**row) if isinstance(row, dict) else np.atleast_2d(row)
    perf = merton.sample_assets(torch.as_tensor(x, dtype=dtype, device=device), n_obs, n_paths, _generator(seed, device), antithetic)
    assert perf.shape == (N_ASSETS, 1, n_paths, n_obs) and perf.dtype == dtype and perf.device.type == device
    return perf[:, 0].cpu().double().numpy()


def _z(values: np.ndarray, expected: float) -> float:
    """(Monte Carlo mean - expected) / standard error, for a sample laid out [paths from Z, paths from -Z]."""
    mean, se = mc_estimate(values, antithetic=True)
    return (mean - expected) / se


def _log_returns(perf: np.ndarray) -> np.ndarray:
    return np.diff(np.log(perf), axis=-1, prepend=0.0)


def _halves(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(even, odd) parts of a sample laid out [Z, -Z] along axis 1: half the sum and half the difference of each antithetic pair."""
    half = v.shape[1] // 2
    return 0.5 * (v[:, :half] + v[:, half:]), 0.5 * (v[:, :half] - v[:, half:])


def _assert_same_paths(got: torch.Tensor, ref: torch.Tensor) -> None:
    """Equal up to rounding: the two samplers add the same terms in another order."""
    assert got.shape == ref.shape and got.dtype == ref.dtype
    np.testing.assert_allclose(got.numpy(), ref.numpy(), rtol=1e-12, atol=0.0)


def _assert_independent_points(rows, seed: int, dtype=torch.float64, device: str = "cpu") -> None:
    """The points of one call share no random number.

    On the log-performance after four years: the half difference of a pair is the sum of its Gaussian shocks, the pair average
    carries its jump counts. Between two points the sample correlations are zero with standard error 1 / sqrt(number of base paths).
    """
    n_obs, n_paths = 4, 200_000
    x = torch.as_tensor(np.concatenate([MERTON.rows(**p) for p in rows]), dtype=dtype, device=device)
    final = np.log(merton.sample_assets(x, n_obs, n_paths, _generator(seed, device))[..., -1].cpu().double().numpy())
    parts = [_halves(final[:, j]) for j in range(len(rows))]  # per point: (pair averages, half differences), each (3, n_paths / 2)
    for i, j in combinations(range(len(rows)), 2):
        for what, u, v in zip(("jump counts", "normals"), parts[i], parts[j]):
            z = np.corrcoef(u, v)[:N_ASSETS, N_ASSETS:] * math.sqrt(n_paths // 2)
            assert np.abs(z).max() <= N_SE, (what, i, j, z.round(2))


def _drift(p: dict) -> float:
    """Deterministic part of an annual log-return: r - q - sigma^2 / 2 - lam kappa_J."""
    kappa = math.expm1(p["mu_j"] + 0.5 * p["sigma_j"] ** 2)
    return p["rate"] - p["div"] - 0.5 * p["sigma"] ** 2 - p["lam"] * kappa


def merton_series(closed_form, strike: float, t: float, p: dict) -> float:
    """Undiscounted single-asset value at date t (years) of the payoff priced by `closed_form`.

    Sum over the number n of jumps before t with Poisson(lam t) weights: given n, ln perf(t) is Gaussian with
    variance sigma^2 t + n sigma_j^2 and E[perf(t) | n] = exp((r - q - lam kappa_J) t) (1 + kappa_J)^n.
    """
    n = np.arange(N_TERMS)
    assert poisson.sf(N_TERMS - 1, p["lam"] * t) < 1e-15
    kappa = math.expm1(p["mu_j"] + 0.5 * p["sigma_j"] ** 2)
    fwd = np.exp((p["rate"] - p["div"] - p["lam"] * kappa) * t) * (1.0 + kappa) ** n
    vol = np.sqrt(p["sigma"] ** 2 + n * p["sigma_j"] ** 2 / t)
    return float(poisson.pmf(n, p["lam"] * t) @ closed_form(fwd, strike, t, vol))


def worst_of_cdf(level: float, mean, sd, rho) -> np.ndarray:
    """P(lowest of three log-performances < ln level), jointly Gaussian N(mean, sd^2), equal pairwise correlation rho in [0, 1).

    One-factor form: given the common factor f the three are independent, integrated over f by Gauss-Hermite.
    mean, sd and rho broadcast; the result has their shape.
    """
    f, w = np.polynomial.hermite_e.hermegauss(N_NODES)
    mean, sd, rho = (np.asarray(v, dtype=float)[..., None] for v in np.broadcast_arrays(mean, sd, rho))
    above = ndtr(-(math.log(level) - mean - sd * np.sqrt(rho) * f) / (sd * np.sqrt(1.0 - rho)))
    return 1.0 - above**3 @ (w / math.sqrt(2.0 * math.pi))


def merton_worst_of_cdf(level: float, t: float, p: dict) -> float:
    """P(worst-of performance at date t < level), mixing over the number n of jumps before t
    (Poisson(lam t) weights; given n the three log-performances are jointly Gaussian with correlation rho)."""
    n = np.arange(N_TERMS)
    assert poisson.sf(N_TERMS - 1, p["lam"] * t) < 1e-15
    sd = np.sqrt(p["sigma"] ** 2 * t + n * p["sigma_j"] ** 2)
    return float(poisson.pmf(n, p["lam"] * t) @ worst_of_cdf(level, _drift(p) * t + n * p["mu_j"], sd, p["rho"]))


# Teacher


def test_teacher_columns_domain_and_hard_limits_follow_the_design():
    assert get_teacher("merton") is merton.TEACHER is MERTON
    assert MERTON.name == "merton" and MERTON.label and dict(MERTON.scheme) == {"kind": "exact"}
    assert MERTON.names == ("sigma", "rho", "rate", "div", "barrier", "lam", "mu_j", "sigma_j", "maturity")
    assert MERTON.box_dict() == {
        "sigma": [0.08, 0.40], "rho": [0.0, 1.0], "rate": [-0.01, 0.05], "div": [0.0, 0.05], "barrier": [0.40, 0.80],
        "lam": [0.0, 0.5], "mu_j": [-0.80, 0.0], "sigma_j": [0.0, 0.50], "maturity": [2, 8],
    }
    assert (merton.SIGMA_RANGE, merton.LAM_RANGE, merton.MU_J_RANGE, merton.SIGMA_J_RANGE) == ((0.08, 0.40), (0.0, 0.5), (-0.80, 0.0), (0.0, 0.50))
    assert [MERTON.features[MERTON.column(n)] for n in ("rate", "div", "barrier", "maturity")] == [RATE, DIV, BARRIER, MATURITY]
    assert merton.JUMP_FEATURES == tuple(MERTON.features[MERTON.column(n)] for n in ("lam", "mu_j", "sigma_j"))

    d = MERTON.as_dict()
    assert json.loads(json.dumps(d, allow_nan=False)) == d
    assert d["transforms"] == {**dict.fromkeys(MERTON.names, "identity"), "rho": "sqrt_one_minus"} and d["integer_features"] == ["maturity"]
    limits = d["hard_limits"]
    assert limits["lam"] == [0.0, None] and limits["sigma_j"] == [0.0, None] and limits["rho"] == list(CORRELATION_LIMITS)
    assert limits["mu_j"] == [None, None] and limits["sigma"] == [0.0, None]
    assert MERTON.sampler is merton.sample_worst_of and MERTON.bs_limit is merton.bs_limit
    assert len(MERTON.assumptions) >= 4 and all(isinstance(a, str) and a for a in MERTON.assumptions)
    assert not any(re.search(r"\d{4}|\d\.\d{3}", a) for a in MERTON.assumptions)  # no long number: the site reads them as raw values

    # training box (5 % per side): the intensity and the jump volatility stay at zero, their lower edge, and the correlation stops at one; nothing else meets a limit
    lo, hi = (dict(zip(MERTON.names, v)) for v in MERTON.box(0.05))
    assert lo["lam"] == 0.0 and hi["lam"] == pytest.approx(0.525) and hi["rho"] == 1.0 and lo["rho"] == pytest.approx(-0.05)
    assert (lo["sigma"], hi["sigma"]) == pytest.approx((0.08 - 0.05 * 0.32, 0.40 + 0.05 * 0.32))
    assert lo["sigma_j"] == 0.0 and hi["sigma_j"] == pytest.approx(0.525)
    assert (lo["mu_j"], hi["mu_j"]) == pytest.approx((-0.84, 0.04)) and (lo["maturity"], hi["maturity"]) == (2.0, 8.0)
    # the widest box in use (25 %): the diffusive volatility stops at zero too, where the law is still defined
    lo, _ = (dict(zip(MERTON.names, v)) for v in MERTON.box(0.25))
    assert lo["sigma_j"] == 0.0 and lo["lam"] == 0.0 and 0.0 <= lo["sigma"] < 1e-12


def test_generic_design_and_labels_run_on_the_teacher():
    x = design(MERTON, 256, 11, widen=0.05)
    assert x.shape == (256, MERTON.dim) and MERTON.contains(x, widen=0.05).all() and not MERTON.contains(x).all()
    assert set(np.unique(x[:, -1])) == set(range(2, 9))
    y, var = training_labels(MERTON, x, 16, 5)
    assert y.shape == var.shape == (256, 2) and np.all(np.isfinite(y)) and np.all(var >= 0)
    assert np.all(y[:, 0] > 0) and np.all(y[:, 0] < 1.5) and np.all(y[:, 1] >= 0) and np.all(y[:, 1] <= 1.5 * x[:, -1])  # a redemption near par, at most T coupons
    again, _ = training_labels(MERTON, x, 16, 5)
    assert np.array_equal(y, again)

    # sample-based labels are unbiased: few-path averages against the precise legs, as for the published teacher
    ref = mc_legs(MERTON, x[:4], 100_000, 100)
    y, var = training_labels(MERTON, x[:4], 100_000, 7, dtype=torch.float64)
    for j, leg in enumerate(("A", "K")):
        assert np.all(np.abs(y[:, j] - ref[leg]) <= N_SE * np.sqrt(ref[f"var_{leg}"] + var[:, j]))


# Law


def test_each_asset_is_a_martingale_on_the_forward():
    rows = np.concatenate([MERTON.lo[None], MERTON.hi[None], MERTON.rows(**WILD), MERTON.rows(**RARE), MERTON.rows(**CRASH)])
    n_obs = int(MERTON.hi[-1])
    t = np.arange(1, n_obs + 1)
    for j, row in enumerate(rows):
        perf = _assets(row, n_obs, N_PATHS, 100 + j)
        carry = row[MERTON.column("rate")] - row[MERTON.column("div")]
        z = np.array([[_z(perf[a, :, i], math.exp(carry * t[i])) for i in range(n_obs)] for a in range(N_ASSETS)])
        assert np.abs(z).max() <= N_SE, (j, z.round(2))


def test_the_series_reference_is_consistent():
    """Put - call = K - exp((r - q) t) with jumps; plain Black without."""
    no_jump = {**CRASH, "lam": 0.0}
    black = float(black_put(math.exp((no_jump["rate"] - no_jump["div"]) * 3.0), 0.9, 3.0, no_jump["sigma"]))
    assert merton_series(black_put, 0.9, 3.0, no_jump) == pytest.approx(black, rel=1e-12)
    for p in (CRASH, RARE, WILD):
        for t in (1.0, 5.0):
            parity = merton_series(black_put, 0.9, t, p) - merton_series(black_call, 0.9, t, p)
            assert parity == pytest.approx(0.9 - math.exp((p["rate"] - p["div"]) * t), abs=1e-12)
            probs = [merton_series(black_digital_put, k, t, p) for k in STRIKES]
            assert all(0.0 < a < b < 1.0 for a, b in zip(probs, probs[1:]))


@pytest.mark.parametrize(("point", "seed"), [(CRASH, 201), (RARE, 202), (WILD, 203), (FIXED, 204)], ids=["crash", "rare", "wild", "fixed"])
def test_single_asset_prices_match_the_poisson_weighted_black_series(point, seed):
    perf = _assets(point, 5, N_PATHS, seed)
    compared = 0
    for t in (1, 3, 5):
        for strike in STRIKES:
            prob = merton_series(black_digital_put, strike, t, point)
            if prob * N_PATHS < MIN_IN_THE_MONEY:
                continue
            put = merton_series(black_put, strike, t, point)
            for a in range(N_ASSETS):
                s = perf[a, :, t - 1]
                z_put, z_digital = _z(np.maximum(strike - s, 0.0), put), _z((s < strike).astype(float), prob)
                assert abs(z_put) <= N_SE and abs(z_digital) <= N_SE, (t, strike, a, round(z_put, 2), round(z_digital, 2))
                compared += 1
    assert compared >= 30


def test_the_worst_of_reference_matches_a_direct_simulation():
    mean, sd = -0.05, 0.3
    for level in (0.6, 0.9):
        one = float(ndtr((math.log(level) - mean) / sd))
        assert worst_of_cdf(level, mean, sd, 0.0) == pytest.approx(1.0 - (1.0 - one) ** 3, abs=1e-12)
    n, rho = 1_000_000, 0.6
    corr = np.full((N_ASSETS, N_ASSETS), rho) + (1.0 - rho) * np.eye(N_ASSETS)
    x = mean + sd * np.random.default_rng(12).multivariate_normal(np.zeros(N_ASSETS), corr, size=n)
    for level in (0.6, 0.9):
        prob = float(worst_of_cdf(level, mean, sd, rho))
        assert abs((x.min(axis=1) < math.log(level)).mean() - prob) <= N_SE * math.sqrt(prob * (1.0 - prob) / n)
    assert worst_of_cdf(0.8, [mean, mean - 0.2], [sd, 2 * sd], [0.0, rho]).shape == (2,)


def test_worst_of_law_at_maturity_matches_the_one_factor_quadrature():
    points = ({**CRASH, "maturity": 5}, {**RARE, "maturity": 2}, {**WILD, "maturity": 8})
    levels = np.array(STRIKES[:4])
    d = path_diagnostics(MERTON, np.concatenate([MERTON.rows(**p) for p in points]), N_PATHS, 801, cdf_levels=levels)
    compared = 0
    for j, p in enumerate(points):
        for i, level in enumerate(levels):
            prob = merton_worst_of_cdf(level, p["maturity"], p)
            if prob * N_PATHS < MIN_IN_THE_MONEY:
                continue
            z = (d["cdf"][j, i] - prob) / d["cdf_se"][j, i]
            assert abs(z) <= N_SE, (j, level, round(z, 2))
            compared += 1
    assert compared >= 10


@pytest.mark.parametrize(("point", "seed"), [(CRASH, 211), (RARE, 212)], ids=["crash", "rare"])
def test_jumps_fatten_the_left_tail_at_equal_variance(point, seed):
    """One year out a fall below 60 % is more likely than under Black-Scholes at the same variance of the log-return, and the sample resolves the two laws."""
    total_vol = math.sqrt(point["sigma"] ** 2 + point["lam"] * (point["mu_j"] ** 2 + point["sigma_j"] ** 2))
    fwd = math.exp(point["rate"] - point["div"])
    black = float(black_digital_put(fwd, 0.6, 1.0, total_vol))
    assert merton_series(black_digital_put, 0.6, 1.0, point) > black
    assert merton_series(black_put, 0.6, 1.0, point) > float(black_put(fwd, 0.6, 1.0, total_vol))
    perf = _assets(point, 1, N_PATHS, seed)
    for a in range(N_ASSETS):
        assert _z((perf[a, :, 0] < 0.6).astype(float), black) > 10.0


# Black-Scholes limit


def test_without_jumps_the_paths_are_those_of_the_black_scholes_sampler():
    x = merton.bs_limit(BS_ROWS)
    assert x.shape == (len(BS_ROWS), MERTON.dim)
    for name in BS_FEATURES:
        assert np.array_equal(x[:, MERTON.column(name)], BS_ROWS[:, BS_FEATURES.index(name)])
    assert not x[:, MERTON.column("lam")].any()
    for name in ("mu_j", "sigma_j"):  # jump sizes inside their domain: they are switched off, not set to zero
        col = MERTON.column(name)
        assert np.all((x[:, col] > MERTON.lo[col]) & (x[:, col] < MERTON.hi[col]))

    got = merton.sample_assets(torch.as_tensor(x), 8, 2000, _generator(3))
    ref = bs.sample_assets(torch.as_tensor(BS_ROWS), 8, 2000, _generator(3))
    assert got.shape == (N_ASSETS, len(BS_ROWS), 2000, 8)
    _assert_same_paths(got, ref)
    _assert_same_paths(merton.sample_worst_of(torch.as_tensor(x), 8, 2000, _generator(3)), bs.sample_worst_of(torch.as_tensor(BS_ROWS), 8, 2000, _generator(3)))

    other = x.copy()
    other[:, MERTON.column("mu_j")], other[:, MERTON.column("sigma_j")] = MERTON.lo[MERTON.column("mu_j")], MERTON.hi[MERTON.column("sigma_j")]
    _assert_same_paths(merton.sample_assets(torch.as_tensor(other), 8, 2000, _generator(3)), ref)

    legs, ref_legs = mc_legs(MERTON, x, 20_000, 7), legacy.mc_legs(BS_ROWS, 20_000, 7)
    for key in LEG_KEYS:
        np.testing.assert_allclose(legs[key], ref_legs[key], rtol=1e-9, atol=1e-13, err_msg=key)


def test_without_jumps_the_law_is_black_scholes():
    x = merton.bs_limit(BS_ROWS)
    compared = 0
    for j, (sigma, _, rate, div, _, maturity) in enumerate(BS_ROWS):
        n_obs = int(maturity)
        perf = _assets(x[j], n_obs, N_PATHS, 300 + j)
        for t in sorted({1, 2, n_obs}):
            fwd = math.exp((rate - div) * t)
            for strike in STRIKES:
                prob = float(black_digital_put(fwd, strike, t, sigma))
                if prob * N_PATHS < MIN_IN_THE_MONEY:
                    continue
                put = float(black_put(fwd, strike, t, sigma))
                for a in range(N_ASSETS):
                    s = perf[a, :, t - 1]
                    z_put, z_digital = _z(np.maximum(strike - s, 0.0), put), _z((s < strike).astype(float), prob)
                    assert abs(z_put) <= N_SE and abs(z_digital) <= N_SE, (j, t, strike, a, round(z_put, 2), round(z_digital, 2))
                    compared += 1
    assert compared >= 60

    legs, ref = mc_legs(MERTON, x, 200_000, 310), legacy.mc_legs(BS_ROWS, 200_000, 320)
    for leg in ("A", "K"):
        z = (legs[leg] - ref[leg]) / np.sqrt(legs[f"var_{leg}"] + ref[f"var_{leg}"])
        assert np.all(np.abs(z) <= N_SE), (leg, z.round(2))


# Dependence


@pytest.mark.parametrize(("rho", "seed"), [(0.0, 401), (0.6, 402), (-0.2, 403)])
def test_annual_log_returns_have_the_closed_form_moments_and_correlation(rho, seed):
    """With x_a = drift + N mu_j + sqrt(sigma^2 + N sigma_j^2) e_a, N ~ Poisson(lam) common to the assets:

    E[x] = drift + lam mu_j, Var(x) = sigma^2 + lam (mu_j^2 + sigma_j^2), Cov(x_a, x_b) = rho (sigma^2 + lam sigma_j^2) + lam mu_j^2.
    Given N the correlation is rho; the common jump dates add lam mu_j^2 to the covariance.
    """
    p = {**CRASH, "rho": rho}
    d = _log_returns(_assets(p, 4, N_PATHS, seed)) - (_drift(p) + p["lam"] * p["mu_j"])  # centred with the exact mean, (3, n_paths, 4)
    var = p["sigma"] ** 2 + p["lam"] * (p["mu_j"] ** 2 + p["sigma_j"] ** 2)
    cov = rho * (p["sigma"] ** 2 + p["lam"] * p["sigma_j"] ** 2) + p["lam"] * p["mu_j"] ** 2
    corr = cov / var
    assert rho < corr < 1.0

    square = (d * d).mean(axis=-1)  # per path, averaged over the years (independent and identically distributed here)
    for a in range(N_ASSETS):
        assert abs(_z(d[a].mean(axis=-1), 0.0)) <= N_SE
        assert abs(_z(square[a], var)) <= N_SE
    for a, b in PAIRS:
        cross = (d[a] * d[b]).mean(axis=-1)
        assert abs(_z(cross, cov)) <= N_SE
        estimate = cross.mean() / math.sqrt(square[a].mean() * square[b].mean())
        # delta method: estimate - corr is, to first order, the mean of (cross - corr (square_a + square_b) / 2) / var
        _, se = mc_estimate((cross - 0.5 * corr * (square[a] + square[b])) / var, antithetic=True)
        assert abs(estimate - corr) <= N_SE * se, (a, b, estimate, corr, se)


def test_unit_correlation_gives_three_identical_assets_and_the_lower_limit_is_valid():
    perf = _assets({**WILD, "rho": 1.0}, 6, 2000, 5)
    np.testing.assert_allclose(perf[1], perf[0], rtol=1e-13)
    np.testing.assert_allclose(perf[2], perf[0], rtol=1e-13)
    assert np.ptp(np.log(perf[0, :, 0])) > 1.0  # the common path itself is not degenerate

    lowest = {**CRASH, "rho": CORRELATION_LIMITS[0]}  # rho = -1 / 2: the three Gaussian shocks sum to zero
    x = _log_returns(_assets(lowest, 6, 2000, 6))
    assert np.all(np.isfinite(x))
    even, odd = _halves(x)
    np.testing.assert_allclose(odd.sum(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(even[1], even[0], rtol=0, atol=1e-12)


# Layout


def test_antithetic_halves_share_the_jump_counts_and_flip_the_normals():
    p, n_obs = CRASH, 4
    x = _log_returns(_assets(p, n_obs, N_PATHS, 501))
    even, odd = _halves(x)
    counts = (even - _drift(p)) / p["mu_j"]
    n = np.rint(counts[0])
    assert np.abs(counts - n).max() < 1e-9  # whole numbers of jumps, the same for the three assets: jump dates are common
    assert n.min() == 0 and n.max() >= 3

    total = n.size
    for k in range(5):
        prob = poisson.pmf(k, p["lam"])
        assert abs((n == k).mean() - prob) <= N_SE * math.sqrt(prob * (1.0 - prob) / total), k
    assert abs(n.mean() - p["lam"]) <= N_SE * math.sqrt(p["lam"] / total)
    for i, j in combinations(range(n_obs), 2):  # one draw per year, not one draw repeated
        assert abs(np.corrcoef(n[:, i], n[:, j])[0, 1]) <= N_SE / math.sqrt(n.shape[0])

    e = odd / np.sqrt(p["sigma"] ** 2 + n * p["sigma_j"] ** 2)
    assert np.all(np.abs(e.mean(axis=(1, 2))) <= N_SE / math.sqrt(total))
    assert np.all(np.abs(e.var(axis=(1, 2)) - 1.0) <= N_SE * math.sqrt(2.0 / total))
    for jumped in (n == 0, n >= 2):  # with and without jumps in the year: the scale sqrt(sigma^2 + N sigma_j^2) is the right one
        assert jumped.sum() > 10_000
        assert np.all(np.abs(e[:, jumped].var(axis=1) - 1.0) <= N_SE * math.sqrt(2.0 / jumped.sum()))
        for a, b in PAIRS:
            assert abs(np.corrcoef(e[a][jumped], e[b][jumped])[0, 1] - p["rho"]) <= N_SE * (1.0 - p["rho"] ** 2) / math.sqrt(jumped.sum())
    for i, j in combinations(range(n_obs), 2):
        assert abs(np.corrcoef(e[0, :, i], e[0, :, j])[0, 1]) <= N_SE / math.sqrt(e.shape[1])
    assert abs(np.corrcoef(e[0].ravel(), n.ravel())[0, 1]) <= N_SE / math.sqrt(total)


def test_the_points_of_one_call_have_independent_paths():
    _assert_independent_points((CRASH, CRASH, WILD), 511)


def test_same_seed_and_shapes_give_common_random_numbers():
    x = torch.as_tensor(np.concatenate([MERTON.rows(**CRASH), MERTON.rows(**WILD)]))
    a = merton.sample_assets(x, 5, 64, _generator(9))
    assert torch.equal(a, merton.sample_assets(x, 5, 64, _generator(9)))
    assert not torch.equal(a, merton.sample_assets(x, 5, 64, _generator(10)))
    assert torch.equal(merton.sample_worst_of(x, 5, 64, _generator(9)), a.amin(dim=0))

    bumped = x.clone()
    bumped[:, MERTON.column("sigma")] += 0.01
    b = merton.sample_assets(bumped, 5, 64, _generator(9))
    even_a, _ = _halves(_log_returns(a[:, 0].numpy()))
    even_b, _ = _halves(_log_returns(b[:, 0].numpy()))
    np.testing.assert_allclose(even_b - even_a, _drift({**CRASH, "sigma": CRASH["sigma"] + 0.01}) - _drift(CRASH), atol=1e-12)
    assert 0.0 < torch.log(b / a).abs().max() < 0.2

    plain = merton.sample_assets(x, 5, 33, _generator(9), antithetic=False)
    assert plain.shape == (N_ASSETS, 2, 33, 5) and torch.isfinite(plain).all()
    _assert_same_paths(plain, merton.sample_assets(x, 5, 66, _generator(9))[:, :, :33])
    assert torch.equal(merton.sample_worst_of(x, 5, 33, _generator(9), antithetic=False), plain.amin(dim=0))
    with pytest.raises(ValueError, match="even number of paths"):
        merton.sample_assets(x, 5, 33, _generator(9))
    with pytest.raises(ValueError, match="rows must be"):
        merton.sample_assets(x[:, :6], 5, 64, _generator(9))
    with pytest.raises(ValueError, match="n_obs"):
        merton.sample_assets(x, 0, 64, _generator(9))
    for sampler in (merton.sample_assets, merton.sample_worst_of):
        with pytest.raises(TypeError, match="no scheme setting"):
            sampler(x, 5, 64, _generator(9), steps_per_year=12)
    with pytest.raises(TypeError, match="no scheme setting"):
        mc_legs(MERTON.with_scheme(steps_per_year=4), MERTON.rows(**CRASH), 64, 1)
    negative = x.clone()
    negative[0, MERTON.column("lam")] = -0.1
    with pytest.raises(ValueError, match="non-negative"):
        merton.sample_assets(negative, 5, 64, _generator(9))


def test_float32_runs_on_the_cpu_and_gives_the_float64_law():
    perf = _assets(CRASH, 5, 20_000, 601, dtype=torch.float32)
    assert np.all(np.isfinite(perf)) and np.all(perf > 0)
    x = np.concatenate([MERTON.rows(**CRASH), MERTON.rows(**WILD)])
    single = mc_legs(MERTON, x, 100_000, 610, dtype=torch.float32)
    double = mc_legs(MERTON, x, 100_000, 620)
    for leg in ("A", "K"):
        z = (single[leg] - double[leg]) / np.sqrt(single[f"var_{leg}"] + double[f"var_{leg}"])
        assert np.all(np.abs(z) <= N_SE), (leg, z.round(2))


@needs_mps
def test_runs_in_float32_on_mps():
    x = np.concatenate([MERTON.rows(**CRASH), MERTON.rows(**WILD), MERTON.lo[None], MERTON.hi[None]])
    worst = merton.sample_worst_of(torch.as_tensor(x, dtype=torch.float32, device="mps"), 8, 64, _generator(0, "mps"))
    assert worst.device.type == "mps" and worst.dtype == torch.float32 and worst.shape == (4, 64, 8)
    assert bool(torch.isfinite(worst).all()) and bool((worst > 0).all())

    perf = _assets(CRASH, 5, 200_000, 701, dtype=torch.float32, device="mps")  # martingale on the device's own random numbers
    carry = CRASH["rate"] - CRASH["div"]
    z = np.array([[_z(perf[a, :, i], math.exp(carry * (i + 1))) for i in range(5)] for a in range(N_ASSETS)])
    assert np.abs(z).max() <= N_SE, z.round(2)
    even, _ = _halves(_log_returns(perf))
    counts = (even - _drift(CRASH)) / CRASH["mu_j"]
    n = np.rint(counts[0])
    assert np.abs(counts - n).max() < 1e-3
    for k in range(4):
        prob = poisson.pmf(k, CRASH["lam"])
        assert abs((n == k).mean() - prob) <= N_SE * math.sqrt(prob * (1.0 - prob) / n.size), k

    on_mps = mc_legs(MERTON, x, 100_000, 710, device="mps", dtype=torch.float32)
    on_cpu = mc_legs(MERTON, x, 100_000, 720)
    for leg in ("A", "K"):
        z = (on_mps[leg] - on_cpu[leg]) / np.sqrt(on_mps[f"var_{leg}"] + on_cpu[f"var_{leg}"])
        assert np.all(np.abs(z) <= N_SE), (leg, z.round(2))

    # the four rows in one call, as the training labels are simulated (`mc_legs` takes the rows one at a time):
    # on the device too each point keeps its own parameters and its own random numbers
    y, var = training_labels(MERTON, x, 100_000, 730, device="mps", dtype=torch.float32, paths_per_chunk=len(x) * 100_000)
    for j, leg in enumerate(("A", "K")):
        z = (y[:, j] - on_cpu[leg]) / np.sqrt(var[:, j] + on_cpu[f"var_{leg}"])
        assert np.all(np.abs(z) <= N_SE), (leg, z.round(2))
    _assert_independent_points((CRASH, CRASH, WILD), 711, dtype=torch.float32, device="mps")


# Rows without a finite law

F64, F32 = torch.float64, torch.float32


def _rows_with(dtype: torch.dtype, **changes) -> torch.Tensor:
    """A 4-point design of the domain in `dtype` with columns of its second row replaced: one bad row among valid ones."""
    x = torch.as_tensor(design(MERTON, 4, 2), dtype=dtype)
    for name, value in changes.items():
        x[1, MERTON.column(name)] = value
    return x


def _cases(*cases) -> list:
    return [pytest.param(changes, dtype, id="-".join(f"{k}={v:g}" for k, v in changes.items()) + f"-{str(dtype).rpartition('.')[2]}") for changes, dtype in cases]


# Jump sizes the model has no finite law for. With jumps: a size that is not a finite number, or finite sizes whose compensator
# kappa_J = exp(mu_j + sigma_j^2 / 2) - 1 is beyond the range of the dtype (the exponential of 800 in both precisions, of 98 and of 90
# in single precision only). Without a jump nothing is compensated, but the year's jump part N mu_j + sqrt(N sigma_j^2) e has no value
# at N = 0 when mu_j or sigma_j^2 is infinite: a finite sigma_j of 1e200, or of 1e20 in single precision, has an infinite square.
REFUSED_SIZES = _cases(
    *[({name: value}, dtype) for name in ("mu_j", "sigma_j") for value in (math.nan, math.inf, -math.inf) for dtype in (F64, F32)],
    *[(changes, dtype) for changes in ({"sigma_j": 40.0}, {"mu_j": 800.0}) for dtype in (F64, F32)],
    ({"sigma_j": 14.0}, F32),
    ({"mu_j": 90.0}, F32),
    *[({"lam": 0.0, name: value}, dtype) for name in ("mu_j", "sigma_j") for value in (math.nan, math.inf, -math.inf) for dtype in (F64, F32)],
    ({"lam": 0.0, "sigma_j": 1e200}, F64),
    ({"lam": 0.0, "sigma_j": 1e20}, F32),
)


@pytest.mark.parametrize(("changes", "dtype"), REFUSED_SIZES)
def test_jump_sizes_without_a_finite_law_are_refused(changes, dtype):
    bad = _rows_with(dtype, **changes)
    assert bool(torch.isfinite(bad[[0, 2, 3]]).all()) and bool(bad[1, MERTON.column("lam")] > 0.0) == ("lam" not in changes)
    for sampler in (merton.sample_assets, merton.sample_worst_of):
        with pytest.raises(ValueError, match="jump sizes out of range"):
            sampler(bad, 3, 32, _generator(0))


def test_without_jumps_the_jump_sizes_play_no_part_even_beyond_the_range_of_the_compensator():
    """With lam = 0 nothing is compensated, so jump sizes whose kappa_J overflows in the dtype give the same paths
    as any other sizes, bit for bit. A compensation of 0 x infinity would make them not numbers."""
    x = design(MERTON, 8, 3, widen=0.05)
    x[:, MERTON.column("lam")] = 0.0
    far = x.copy()
    far[0, MERTON.column("sigma_j")], far[1, MERTON.column("mu_j")], far[2, MERTON.column("mu_j")] = 40.0, 800.0, -1e30
    for dtype in (F64, F32):
        expected = merton.sample_assets(torch.as_tensor(x, dtype=dtype), 4, 64, _generator(71))
        got = merton.sample_assets(torch.as_tensor(far, dtype=dtype), 4, 64, _generator(71))
        assert got.dtype == dtype and got.shape == (N_ASSETS, 8, 64, 4) and bool((expected > 0.0).all())
        assert torch.equal(got, expected)
    bs_rows = x[:, [MERTON.column(name) for name in BS_FEATURES]]
    _assert_same_paths(merton.sample_assets(torch.as_tensor(far), 4, 64, _generator(71)), bs.sample_assets(torch.as_tensor(bs_rows), 4, 64, _generator(71)))
    legs, ref = mc_legs(MERTON, far[:3], 2000, 7), mc_legs(MERTON, x[:3], 2000, 7)
    for key in LEG_KEYS:
        assert np.array_equal(legs[key], ref[key]) and np.all(np.isfinite(legs[key])), key


# Rows that pass the checks on the jump sizes and whose drift or performances are not finite numbers: a rate, a dividend yield or a
# volatility that is not a number or is infinite (a drift of minus infinity would otherwise pass as zero performances), a carry
# beyond the range of the dtype (the exponential of 1000 in double precision, of 100 in single precision from the second year on),
# a correlation outside its limits.
NON_FINITE = _cases(
    ({"rate": math.nan}, F64),
    ({"div": math.nan}, F32),
    ({"rate": math.inf}, F64),
    ({"div": -math.inf}, F32),
    ({"rate": -math.inf}, F64),
    ({"div": math.inf}, F32),
    ({"rate": 1000.0}, F64),
    ({"div": -1000.0}, F64),
    ({"rate": 50.0}, F32),
    ({"sigma": math.nan}, F64),
    ({"sigma": math.inf}, F32),
    ({"rho": 1.5}, F64),
    ({"rho": -0.6}, F32),
    ({"rho": math.nan}, F64),
)


@pytest.mark.parametrize(("changes", "dtype"), NON_FINITE)
def test_a_non_finite_result_is_an_error_not_a_returned_value(changes, dtype):
    bad = _rows_with(dtype, **changes)
    for sampler in (merton.sample_assets, merton.sample_worst_of):
        with pytest.raises(FloatingPointError, match="non-finite"):
            sampler(bad, 3, 32, _generator(0))


def test_the_generic_labels_and_legs_raise_on_a_row_without_a_finite_law():
    """Returned without an error these rows would give labels that look like numbers: jumps with an infinite compensation
    (zero performances), a carry of 1000 a year (infinite performances, discounted to zero)."""
    x = design(MERTON, 4, 2)
    sizes, carry = x.copy(), x.copy()
    sizes[1, MERTON.column("sigma_j")], carry[1, MERTON.column("rate")] = 40.0, 1000.0
    for rows, error, message in ((sizes, ValueError, "jump sizes out of range"), (carry, FloatingPointError, "non-finite")):
        with pytest.raises(error, match=message):
            training_labels(MERTON, rows, 16, 3)
        with pytest.raises(error, match=message):
            mc_legs(MERTON, rows[1:2], 64, 3)


def test_a_performance_below_the_range_of_the_dtype_is_returned_as_zero():
    """Zero is the rounded value of a performance of a valid row: a carry of -1000 a year, jumps whose compensation is
    finite and huge, jumps that leave next to nothing of a stock."""
    for dtype in (F64, F32):
        for changes, on_every_path in (({"rate": -1000.0}, True), ({"sigma_j": 5.0}, True), ({"mu_j": -1e30}, False)):
            perf = merton.sample_assets(_rows_with(dtype, **changes), 3, 64, _generator(0))
            assert bool(torch.isfinite(perf).all()) and bool((perf[:, [0, 2, 3]] > 0.0).all()), (changes, dtype)
            zero = perf[:, 1] == 0.0
            assert bool(zero.any()) and bool(zero.all()) == on_every_path, (changes, dtype)


@needs_mps
def test_rows_without_a_finite_law_are_errors_on_mps_too():
    cases = (
        ({"sigma_j": 14.0}, ValueError, "jump sizes out of range"),
        ({"lam": 0.0, "mu_j": math.inf}, ValueError, "jump sizes out of range"),
        ({"rate": 50.0}, FloatingPointError, "non-finite"),
        ({"div": math.inf}, FloatingPointError, "non-finite"),
    )
    for changes, error, message in cases:
        with pytest.raises(error, match=message):
            merton.sample_worst_of(_rows_with(F32, **changes).to("mps"), 3, 32, _generator(0, "mps"))
    far, near = (_rows_with(F32, lam=0.0, **sizes).to("mps") for sizes in ({"sigma_j": 40.0}, {}))
    perf = merton.sample_assets(far, 3, 32, _generator(0, "mps"))
    assert bool(torch.isfinite(perf).all()) and torch.equal(perf, merton.sample_assets(near, 3, 32, _generator(0, "mps")))
