"""Tests of the regime-switching teacher (`autocall.surrogate.teachers.regime`).

Monte Carlo comparisons are in standard errors on antithetic pair averages, with fixed seeds.
The references (exact law of the number of crisis months, mixture of Black prices, one-factor
quadrature for the worst-of) share no code with the sampler.
"""

import json
import math
import re
from itertools import combinations, product

import numpy as np
import pytest
import torch
from scipy.special import ndtr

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
    bs_columns,
    design,
    get_teacher,
    mc_legs,
    path_diagnostics,
    regime,
    training_labels,
)

REGIME = get_teacher("regime")
needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available on this machine")

N_SE = 4.0  # tolerance in standard errors
N_PATHS = 400_000
MIN_EXPECTED = 400  # below this many expected paths the sample standard error is unreliable
MAX_LOG_VARIANCE = 3.0  # beyond this Var(ln perf) the sample lacks the paths that make the mean
STRIKES = (0.4, 0.6, 0.8, 1.0, 1.2)  # fractions of the initial level, protection barriers included
MONTHS = 12
N_NODES = 200  # converged well below a standard error
PAIRS = tuple(combinations(range(N_ASSETS), 2))

# Rows by feature name; the maturity column is not read by the sampler.
PERSISTENT = dict(sigma=0.15, rho=0.3, rate=0.02, div=0.01, barrier=0.60, vol_ratio=3.0, rho_crisis=0.8, crisis_share=0.30, crisis_months=12.0, maturity=5)  # long crises
CHOPPY = dict(sigma=0.35, rho=0.0, rate=-0.01, div=0.05, barrier=0.60, vol_ratio=2.0, rho_crisis=1.0, crisis_share=0.50, crisis_months=1.5, maturity=5)  # spells so short that a crisis month makes the next one less likely
RARE = dict(sigma=0.08, rho=0.9, rate=0.05, div=0.0, barrier=0.60, vol_ratio=3.0, rho_crisis=0.2, crisis_share=0.02, crisis_months=18.0, maturity=5)  # quiet stocks, a rare and long crisis
UPPER = dict(zip(REGIME.names, REGIME.hi))  # upper corner of the domain: crisis volatility above 100 %, three identical assets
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
    x = REGIME.rows(**row) if isinstance(row, dict) else np.atleast_2d(row)
    perf = regime.sample_assets(torch.as_tensor(x, dtype=dtype, device=device), n_obs, n_paths, _generator(seed, device), antithetic)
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
    carries its crisis months. Between two points the sample correlations are zero with standard error 1 / sqrt(number of base paths).
    """
    n_obs, n_paths = 4, 200_000
    x = torch.as_tensor(np.concatenate([REGIME.rows(**p) for p in rows]), dtype=dtype, device=device)
    final = np.log(regime.sample_assets(x, n_obs, n_paths, _generator(seed, device))[..., -1].cpu().double().numpy())  # (3, n_points, n_paths)
    parts = [_halves(final[:, j]) for j in range(len(rows))]  # per point: (pair averages, half differences), each (3, n_paths / 2)
    for i, j in combinations(range(len(rows)), 2):
        for what, u, v in zip(("crisis months", "normals"), parts[i], parts[j]):
            z = np.corrcoef(u, v)[:N_ASSETS, N_ASSETS:] * math.sqrt(n_paths // 2)
            assert np.abs(z).max() <= N_SE, (what, i, j, z.round(2))


def _transition(p: dict) -> tuple[float, float]:
    """(p01, p11) as the design writes them: p11 = 1 - 1 / crisis_months, p01 = crisis_share (1 - p11) / (1 - crisis_share)."""
    p11 = 1.0 - 1.0 / p["crisis_months"]
    return p["crisis_share"] * (1.0 - p11) / (1.0 - p["crisis_share"]), p11


def _variances(p: dict) -> tuple[float, float]:
    """Annualised variances (calm, crisis)."""
    return p["sigma"] ** 2, (p["vol_ratio"] * p["sigma"]) ** 2


def crisis_count_law(n_months: int, p01: float, p11: float, share: float) -> np.ndarray:
    """P(c crisis months among the first n_months), c = 0..n_months, for the chain started from (1 - share, share).

    f[c, s] is the probability of c crisis months so far with the current month in state s (0 calm, 1 crisis).
    """
    f = np.zeros((n_months + 1, 2))
    f[0] = 1.0 - share, share
    for _ in range(n_months):
        g = np.zeros_like(f)
        g[:, 0] = f[:, 0] * (1.0 - p01) + f[:, 1] * (1.0 - p11)  # a calm month: the count stays
        g[1:, 1] = f[:-1, 0] * p01 + f[:-1, 1] * p11  # a crisis month: one more
        f = g
    return f.sum(axis=1)


def regime_mixture(closed_form, strike: float, t: int, p: dict) -> float:
    """Undiscounted single-asset value at date t (whole years) of the payoff priced by `closed_form`.

    Given c crisis months among the first 12 t, ln perf(t) is Gaussian with variance
    ((12 t - c) sigma_calm^2 + c sigma_crisis^2) / 12 and E[perf(t)] = exp((r - q) t).
    """
    law = crisis_count_law(MONTHS * t, *_transition(p), p["crisis_share"])
    c = np.arange(law.size)
    s0, s1 = _variances(p)
    vol = np.sqrt(((MONTHS * t - c) * s0 + c * s1) / MONTHS / t)
    return float(law @ closed_form(math.exp((p["rate"] - p["div"]) * t), strike, t, vol))


def worst_of_cdf(level: float, mean, sd, rho) -> np.ndarray:
    """P(lowest of three log-performances < ln level), jointly Gaussian N(mean, sd^2), equal pairwise correlation rho in [0, 1).

    One-factor form: given the common factor f the three are independent, integrated over f by Gauss-Hermite.
    mean, sd and rho broadcast; the result has their shape.
    """
    f, w = np.polynomial.hermite_e.hermegauss(N_NODES)
    mean, sd, rho = (np.asarray(v, dtype=float)[..., None] for v in np.broadcast_arrays(mean, sd, rho))
    above = ndtr(-(math.log(level) - mean - sd * np.sqrt(rho) * f) / (sd * np.sqrt(1.0 - rho)))
    return 1.0 - above**3 @ (w / math.sqrt(2.0 * math.pi))


def regime_worst_of_cdf(level: float, t: int, p: dict) -> float:
    """P(worst-of performance at date t < level), mixing over the number of crisis months.
    The correlation given c is the variance-weighted mix of rho and rho_crisis."""
    law = crisis_count_law(MONTHS * t, *_transition(p), p["crisis_share"])
    c = np.arange(law.size)
    s0, s1 = _variances(p)
    var = ((MONTHS * t - c) * s0 + c * s1) / MONTHS
    rho = ((MONTHS * t - c) * s0 * p["rho"] + c * s1 * p["rho_crisis"]) / (MONTHS * var)
    return float(law @ worst_of_cdf(level, (p["rate"] - p["div"]) * t - 0.5 * var, np.sqrt(var), rho))


def _assert_frequencies(values: np.ndarray, law: np.ndarray, what) -> None:
    n = values.size
    freq = np.bincount(values.astype(int), minlength=law.size) / n
    assert freq.size == law.size, what
    tested = law * n >= MIN_EXPECTED
    z = (freq - law)[tested] / np.sqrt(law[tested] * (1.0 - law[tested]) / n)
    assert tested.sum() >= 2 and np.abs(z).max() <= N_SE, (what, z.round(2))
    rest = law[~tested].sum()
    assert abs(freq[~tested].sum() - rest) <= N_SE * math.sqrt(rest / n) + 1.0 / n, what


# Teacher


def test_teacher_columns_domain_and_hard_limits_follow_the_design():
    assert get_teacher("regime") is regime.TEACHER is REGIME
    assert REGIME.name == "regime" and REGIME.label and dict(REGIME.scheme) == {"kind": "exact"}
    assert REGIME.names == ("sigma", "rho", "rate", "div", "barrier", "vol_ratio", "rho_crisis", "crisis_share", "crisis_months", "maturity")
    assert REGIME.box_dict() == {
        "sigma": [0.08, 0.35], "rho": [0.0, 1.0], "rate": [-0.01, 0.05], "div": [0.0, 0.05], "barrier": [0.40, 0.80],
        "vol_ratio": [1.0, 3.0], "rho_crisis": [0.0, 1.0], "crisis_share": [0.02, 0.50], "crisis_months": [1.5, 18.0], "maturity": [2, 8],
    }
    assert [REGIME.features[REGIME.column(n)] for n in ("rate", "div", "barrier", "maturity")] == [RATE, DIV, BARRIER, MATURITY]
    assert regime.MONTHS_PER_YEAR == MONTHS

    d = REGIME.as_dict()
    assert json.loads(json.dumps(d, allow_nan=False)) == d
    assert d["transforms"] == {**dict.fromkeys(REGIME.names, "identity"), "rho": "sqrt_one_minus", "rho_crisis": "sqrt_one_minus"}
    assert d["integer_features"] == ["maturity"]
    limits = d["hard_limits"]
    assert limits["vol_ratio"] == [1.0, None] and limits["crisis_share"] == [0.0, 0.55] and limits["crisis_months"] == [1.25, None]
    assert limits["rho"] == limits["rho_crisis"] == list(CORRELATION_LIMITS) and limits["sigma"] == [0.0, None]
    assert REGIME.sampler is regime.sample_worst_of and REGIME.bs_limit is regime.bs_limit
    assert len(REGIME.assumptions) >= 4 and all(isinstance(a, str) and a for a in REGIME.assumptions)
    assert not any(re.search(r"\d{4}|\d\.\d{3}", a) for a in REGIME.assumptions)  # no long number: the site reads them as raw values

    # training box (5 % per side): the volatility ratio stays at one, the correlations at one, and the chain columns
    # already stop at their lower hard limits (no negative share, no crisis shorter than the floor)
    lo, hi = (dict(zip(REGIME.names, v)) for v in REGIME.box(0.05))
    assert lo["vol_ratio"] == 1.0 and hi["vol_ratio"] == pytest.approx(3.1) and hi["rho"] == hi["rho_crisis"] == 1.0
    assert (lo["rho"], lo["rho_crisis"]) == pytest.approx((-0.05, -0.05))
    assert lo["crisis_share"] == 0.0 and hi["crisis_share"] == pytest.approx(0.50 + 0.05 * 0.48)
    assert lo["crisis_months"] == 1.25 and hi["crisis_months"] == pytest.approx(18.0 + 0.05 * 16.5)
    assert (lo["sigma"], hi["sigma"]) == pytest.approx((0.08 - 0.05 * 0.27, 0.35 + 0.05 * 0.27)) and (lo["maturity"], hi["maturity"]) == (2.0, 8.0)
    # the widest box in use (25 %): the share of the crises stops at its upper hard limit as well
    lo, hi = (dict(zip(REGIME.names, v)) for v in REGIME.box(0.25))
    assert (lo["crisis_share"], hi["crisis_share"]) == (0.0, 0.55) and lo["crisis_months"] == 1.25 and lo["sigma"] > 0.0


def test_generic_design_and_labels_run_on_the_teacher():
    x = design(REGIME, 256, 11, widen=0.05)
    assert x.shape == (256, REGIME.dim) and REGIME.contains(x, widen=0.05).all() and not REGIME.contains(x).all()
    assert set(np.unique(x[:, -1])) == set(range(2, 9))
    y, var = training_labels(REGIME, x, 16, 5)
    assert y.shape == var.shape == (256, 2) and np.all(np.isfinite(y)) and np.all(var >= 0)
    assert np.all(y[:, 0] > 0) and np.all(y[:, 0] < 1.5) and np.all(y[:, 1] >= 0) and np.all(y[:, 1] <= 1.5 * x[:, -1])  # a redemption near par, at most T coupons
    again, _ = training_labels(REGIME, x, 16, 5)
    assert np.array_equal(y, again)

    # sample-based labels are unbiased: few-path averages against the precise legs, as for the published teacher
    ref = mc_legs(REGIME, x[:4], 100_000, 100)
    y, var = training_labels(REGIME, x[:4], 100_000, 7, dtype=torch.float64)
    for j, leg in enumerate(("A", "K")):
        assert np.all(np.abs(y[:, j] - ref[leg]) <= N_SE * np.sqrt(ref[f"var_{leg}"] + var[:, j]))


# Chain


def test_transition_probabilities_parametrise_the_chain_by_share_and_length():
    share = np.array([0.02, 0.26, 0.50, 0.55, 0.0])
    months = np.array([1.5, 9.75, 18.0, 1.25, 6.0])
    p01, p11 = regime.transition_probabilities(share, months)
    np.testing.assert_allclose(p11, 1.0 - 1.0 / months, rtol=1e-15)
    np.testing.assert_allclose(p01, share * (1.0 - p11) / (1.0 - share), rtol=1e-12)
    assert np.all((p01 >= 0) & (p01 < 1) & (p11 > 0) & (p11 < 1))
    for s, m, a, b in zip(share, months, p01, p11):
        chain = np.array([[1.0 - a, a], [1.0 - b, b]])  # row: this month's state, column: next month's
        # 4096 = 2^12, twelve squarings: each doubles the error of the ones before it and adds its own rounding, a few 1e-12 in the worst case
        assert np.linalg.matrix_power(chain, 4096)[0, 1] == pytest.approx(s, abs=1e-10)
        spell = np.arange(1, 4000)  # a crisis lasts k months with probability p11^(k - 1) (1 - p11)
        assert spell @ (b ** (spell - 1) * (1.0 - b)) == pytest.approx(m, rel=1e-12)

    one = regime.transition_probabilities(0.3, 12.0)
    assert [float(v) for v in one] == pytest.approx([0.3 / (12.0 * 0.7), 1.0 - 1.0 / 12.0], rel=1e-15)
    for dtype in (torch.float32, torch.float64):
        t01, t11 = regime.transition_probabilities(torch.tensor(share, dtype=dtype), torch.tensor(months, dtype=dtype))
        assert t01.dtype == t11.dtype == dtype and t01.shape == t11.shape == (5,)
        np.testing.assert_allclose(t01.double().numpy(), p01, rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(t11.double().numpy(), p11, rtol=1e-6)

    # every point within the hard limits is a valid chain, their corner being the worst case
    x = design(REGIME, 4096, 3, widen=5.0)  # so wide that the hard limits of the two chain columns bind on both sides
    wide_share, wide_months = REGIME.columns(x, "crisis_share", "crisis_months")
    assert wide_share.min() < 0.01 and wide_share.max() > 0.54 and wide_months.min() < 1.3
    p01, p11 = regime.transition_probabilities(wide_share, wide_months)
    assert regime.MAX_P01 == pytest.approx(0.55 / (1.25 * 0.45), rel=1e-15) and 0.0 <= p01.min() and p01.max() <= regime.MAX_P01 < 1.0
    assert np.all((p11 > 0) & (p11 < 1))

    for bad_share, bad_months in ((0.60, 1.2), (0.30, 0.9), (-0.01, 6.0), (1.0, 6.0), (math.nan, 6.0), (0.3, math.nan)):
        with pytest.raises(ValueError, match="p01"):
            regime.transition_probabilities(bad_share, bad_months)
    with pytest.raises(ValueError, match="p01"):
        regime.transition_probabilities(torch.tensor([0.3, 0.6]), torch.tensor([12.0, 1.2]))


def test_the_count_law_reference_matches_a_full_enumeration():
    for p in (PERSISTENT, CHOPPY, RARE):
        p01, p11 = _transition(p)
        share, n_months = p["crisis_share"], 7
        step = np.array([[1.0 - p01, p01], [1.0 - p11, p11]])
        law = np.zeros(n_months + 1)
        for states in product((0, 1), repeat=n_months + 1):  # states[0] is the state before the first month
            prob = share if states[0] else 1.0 - share
            for before, after in zip(states, states[1:]):
                prob *= step[before, after]
            law[sum(states[1:])] += prob
        np.testing.assert_allclose(crisis_count_law(n_months, p01, p11, share), law, rtol=1e-12, atol=1e-16)
        year = crisis_count_law(MONTHS, p01, p11, share)
        assert year.sum() == pytest.approx(1.0, abs=1e-12) and year @ np.arange(MONTHS + 1) == pytest.approx(MONTHS * share, rel=1e-12)


def test_crisis_months_follow_the_exact_law_of_the_chain():
    points = (PERSISTENT, CHOPPY, RARE)
    share = torch.tensor([p["crisis_share"] for p in points] + [0.0], dtype=torch.float64)
    months = torch.tensor([p["crisis_months"] for p in points] + [6.0], dtype=torch.float64)
    n_base, n_obs = 200_000, 3
    counts = regime.sample_crisis_months(share, months, n_base, n_obs, _generator(21))
    assert counts.shape == (4, n_base, n_obs) and counts.dtype == torch.float64
    c = counts.numpy()
    assert np.array_equal(c, np.rint(c)) and c.min() == 0.0 and c.max() == MONTHS
    assert not c[3].any()
    for j, p in enumerate(points):
        p01, p11 = _transition(p)
        year_law = crisis_count_law(MONTHS, p01, p11, p["crisis_share"])
        for i in range(n_obs):
            _assert_frequencies(c[j, :, i], year_law, (j, i))
        _assert_frequencies(c[j].sum(axis=1), crisis_count_law(MONTHS * n_obs, p01, p11, p["crisis_share"]), (j, "total"))
        mean, se = mc_estimate(c[j].mean(axis=1) / MONTHS)
        assert abs(mean - p["crisis_share"]) <= N_SE * se
    assert np.corrcoef(c[0, :, 0], c[0, :, 1])[0, 1] > 0.1  # long crises straddle the year end
    assert abs(np.corrcoef(c[0, :, 0], c[1, :, 0])[0, 1]) <= N_SE / math.sqrt(n_base)

    assert torch.equal(counts, regime.sample_crisis_months(share, months, n_base, n_obs, _generator(21)))
    single = regime.sample_crisis_months(share.float(), months.float(), 16, 2, _generator(21))
    assert single.dtype == torch.float32 and single.shape == (4, 16, 2)
    with pytest.raises(ValueError, match="n_points"):
        regime.sample_crisis_months(share, months[:2], 16, 2, _generator(0))
    with pytest.raises(ValueError, match="p01"):
        regime.sample_crisis_months(torch.tensor([0.6]), torch.tensor([1.2]), 16, 2, _generator(0))


# Law


def test_each_asset_is_a_martingale_on_the_forward():
    rows = np.concatenate([REGIME.lo[None], REGIME.hi[None], REGIME.rows(**PERSISTENT), REGIME.rows(**CHOPPY), REGIME.rows(**RARE)])
    n_obs = int(REGIME.hi[-1])
    compared = 0
    for j, row in enumerate(rows):
        perf = _assets(row, n_obs, N_PATHS, 100 + j)
        carry = row[REGIME.column("rate")] - row[REGIME.column("div")]
        crisis_variance = (row[REGIME.column("sigma")] * row[REGIME.column("vol_ratio")]) ** 2
        dates = [t for t in range(1, n_obs + 1) if t * crisis_variance <= MAX_LOG_VARIANCE]
        assert dates and (j == 1 or len(dates) >= 6)  # only the upper corner, crisis volatility above 100 %, loses most dates
        z = np.array([[_z(perf[a, :, t - 1], math.exp(carry * t)) for t in dates] for a in range(N_ASSETS)])
        assert np.abs(z).max() <= N_SE, (j, z.round(2))
        compared += z.size
    assert compared >= 90


@pytest.mark.parametrize(("point", "seed"), [(PERSISTENT, 201), (CHOPPY, 202), (RARE, 203), (UPPER, 204)], ids=["persistent", "choppy", "rare", "upper"])
def test_single_asset_prices_match_the_exact_mixture(point, seed):
    perf = _assets(point, 5, N_PATHS, seed)
    compared = 0
    for t in (1, 2, 5):
        for strike in STRIKES:
            prob = regime_mixture(black_digital_put, strike, t, point)
            if prob * N_PATHS < MIN_EXPECTED:
                continue
            put = regime_mixture(black_put, strike, t, point)
            for a in range(N_ASSETS):
                s = perf[a, :, t - 1]
                z_put, z_digital = _z(np.maximum(strike - s, 0.0), put), _z((s < strike).astype(float), prob)
                assert abs(z_put) <= N_SE and abs(z_digital) <= N_SE, (t, strike, a, round(z_put, 2), round(z_digital, 2))
                compared += 1
    assert compared >= 24
    parity = regime_mixture(black_put, 0.9, 5, point) - regime_mixture(black_call, 0.9, 5, point)  # the reference is on the forward
    assert parity == pytest.approx(0.9 - math.exp((point["rate"] - point["div"]) * 5), abs=1e-12)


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
    points = ({**PERSISTENT, "maturity": 5}, {**RARE, "maturity": 2}, {**CHOPPY, "rho_crisis": 0.7, "maturity": 8})
    levels = np.array(STRIKES[:4])
    d = path_diagnostics(REGIME, np.concatenate([REGIME.rows(**p) for p in points]), N_PATHS, 801, cdf_levels=levels)
    compared = 0
    for j, p in enumerate(points):
        for i, level in enumerate(levels):
            prob = regime_worst_of_cdf(level, p["maturity"], p)
            if prob * N_PATHS < MIN_EXPECTED:
                continue
            z = (d["cdf"][j, i] - prob) / d["cdf_se"][j, i]
            assert abs(z) <= N_SE, (j, level, round(z, 2))
            compared += 1
    assert compared >= 9


@pytest.mark.parametrize(("point", "strike", "seed"), [(PERSISTENT, 0.6, 211), (RARE, 0.8, 212)], ids=["persistent", "rare"])
def test_long_crises_fatten_the_left_tail_at_equal_variance(point, strike, seed):
    """One year out a deep fall is more likely than under Black-Scholes at the same average variance, and the sample resolves the two laws."""
    s0, s1 = _variances(point)
    average_vol = math.sqrt(s0 + point["crisis_share"] * (s1 - s0))
    black = float(black_digital_put(math.exp(point["rate"] - point["div"]), strike, 1.0, average_vol))
    assert regime_mixture(black_digital_put, strike, 1, point) > black
    perf = _assets(point, 1, N_PATHS, seed)
    for a in range(N_ASSETS):
        assert _z((perf[a, :, 0] < strike).astype(float), black) > 10.0


# Black-Scholes limits


def test_identical_states_give_the_black_scholes_law():
    x = regime.bs_limit(BS_ROWS)
    assert x.shape == (len(BS_ROWS), REGIME.dim)
    for name in BS_FEATURES:
        assert np.array_equal(x[:, REGIME.column(name)], BS_ROWS[:, BS_FEATURES.index(name)])
    assert np.all(x[:, REGIME.column("vol_ratio")] == 1.0) and np.array_equal(x[:, REGIME.column("rho_crisis")], x[:, REGIME.column("rho")])
    for name in ("crisis_share", "crisis_months"):  # inside their domain: the chain is running, it just no longer matters
        col = REGIME.column(name)
        assert np.all((x[:, col] > REGIME.lo[col]) & (x[:, col] < REGIME.hi[col]))

    compared = 0
    for j, (sigma, _, rate, div, _, maturity) in enumerate(BS_ROWS):
        n_obs = int(maturity)
        perf = _assets(x[j], n_obs, N_PATHS, 300 + j)
        even, _ = _halves(_log_returns(perf))
        np.testing.assert_allclose(even, rate - div - 0.5 * sigma**2, rtol=0.0, atol=1e-12)  # the convexity term does not depend on the chain
        for t in sorted({1, 2, n_obs}):
            fwd = math.exp((rate - div) * t)
            for strike in STRIKES:
                prob = float(black_digital_put(fwd, strike, t, sigma))
                if prob * N_PATHS < MIN_EXPECTED:
                    continue
                put = float(black_put(fwd, strike, t, sigma))
                for a in range(N_ASSETS):
                    s = perf[a, :, t - 1]
                    z_put, z_digital = _z(np.maximum(strike - s, 0.0), put), _z((s < strike).astype(float), prob)
                    assert abs(z_put) <= N_SE and abs(z_digital) <= N_SE, (j, t, strike, a, round(z_put, 2), round(z_digital, 2))
                    compared += 1
    assert compared >= 60

    legs, ref = mc_legs(REGIME, x, 200_000, 310), legacy.mc_legs(BS_ROWS, 200_000, 320)
    for leg in ("A", "K"):
        z = (legs[leg] - ref[leg]) / np.sqrt(legs[f"var_{leg}"] + ref[f"var_{leg}"])
        assert np.all(np.abs(z) <= N_SE), (leg, z.round(2))


def test_without_crisis_the_paths_are_those_of_the_black_scholes_sampler():
    """With crisis_share = 0 the calm normals are drawn first, as the Black-Scholes sampler draws them."""
    x = REGIME.rows(**bs_columns(BS_ROWS), vol_ratio=2.5, rho_crisis=0.9, crisis_share=0.0, crisis_months=6.0)
    got = regime.sample_assets(torch.as_tensor(x), 8, 2000, _generator(3))
    ref = bs.sample_assets(torch.as_tensor(BS_ROWS), 8, 2000, _generator(3))
    assert got.shape == (N_ASSETS, len(BS_ROWS), 2000, 8)
    _assert_same_paths(got, ref)
    _assert_same_paths(regime.sample_worst_of(torch.as_tensor(x), 8, 2000, _generator(3)), bs.sample_worst_of(torch.as_tensor(BS_ROWS), 8, 2000, _generator(3)))

    legs, ref_legs = mc_legs(REGIME, x, 20_000, 7), legacy.mc_legs(BS_ROWS, 20_000, 7)  # same seeds: common random numbers
    for key in LEG_KEYS:
        np.testing.assert_allclose(legs[key], ref_legs[key], rtol=1e-9, atol=1e-13, err_msg=key)


# Dependence


@pytest.mark.parametrize(("point", "seed"), [(PERSISTENT, 401), (CHOPPY, 402), ({**PERSISTENT, "rho": -0.2, "rho_crisis": 0.5}, 403)], ids=["persistent", "choppy", "negative"])
def test_annual_log_returns_have_the_closed_form_moments_and_correlation(point, seed):
    """With x_a = (r - q) - var / 2 + g_a, var the variance of the year given its c crisis months:

    E[x] = (r - q) - E[var] / 2, Var(x) = Var(var) / 4 + E[var],
    Cov(x_a, x_b) = Var(var) / 4 + E[((12 - c) sigma_calm^2 rho + c sigma_crisis^2 rho_crisis) / 12].
    """
    s0, s1 = _variances(point)
    law = crisis_count_law(MONTHS, *_transition(point), point["crisis_share"])
    c = np.arange(MONTHS + 1)
    year_var = ((MONTHS - c) * s0 + c * s1) / MONTHS
    mean_var = law @ year_var
    convexity = 0.25 * (law @ year_var**2 - mean_var**2)
    var = convexity + mean_var
    cov = convexity + law @ (((MONTHS - c) * s0 * point["rho"] + c * s1 * point["rho_crisis"]) / MONTHS)
    corr = cov / var
    assert min(point["rho"], point["rho_crisis"]) < corr < 1.0

    d = _log_returns(_assets(point, 4, N_PATHS, seed)) - (point["rate"] - point["div"] - 0.5 * mean_var)  # centred with the exact mean
    square = (d * d).mean(axis=-1)  # per path, averaged over the years (same law every year, linked by the chain)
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


def test_unit_correlations_give_three_identical_assets():
    perf = _assets({**PERSISTENT, "rho": 1.0, "rho_crisis": 1.0}, 6, 2000, 5)
    np.testing.assert_allclose(perf[1], perf[0], rtol=1e-13)
    np.testing.assert_allclose(perf[2], perf[0], rtol=1e-13)
    assert np.ptp(np.log(perf[0, :, 0])) > 0.5

    # perfectly correlated in calm months only: the assets move as one in the years without a crisis month, and only in those
    p = {**PERSISTENT, "rho": 1.0}
    s0, s1 = _variances(p)
    x = _log_returns(_assets(p, 6, 2000, 6))
    even, _ = _halves(x)
    c = np.rint(MONTHS * (2.0 * (p["rate"] - p["div"] - even[0]) - s0) / (s1 - s0))  # crisis months of each year, read off the convexity term
    calm = np.concatenate([c, c]) == 0
    assert 0.2 < calm.mean() < 0.8
    np.testing.assert_allclose(x[1][calm], x[0][calm], rtol=0.0, atol=1e-12)
    assert np.abs(x[1] - x[0])[~calm].min() > 1e-9

    lowest = {**PERSISTENT, "rho": CORRELATION_LIMITS[0], "rho_crisis": CORRELATION_LIMITS[0]}  # -1 / 2 in both states: the Gaussian shocks sum to zero
    x = _log_returns(_assets(lowest, 6, 2000, 7))
    assert np.all(np.isfinite(x))
    np.testing.assert_allclose(_halves(x)[1].sum(axis=0), 0.0, atol=1e-12)


# Layout


def test_antithetic_halves_share_the_chain_and_flip_the_normals():
    p, n_obs = PERSISTENT, 3
    s0, s1 = _variances(p)
    even, odd = _halves(_log_returns(_assets(p, n_obs, N_PATHS, 501)))
    counts = MONTHS * (2.0 * (p["rate"] - p["div"] - even) - s0) / (s1 - s0)
    c = np.rint(counts[0])
    assert np.abs(counts - c).max() < 1e-8  # whole numbers of crisis months, the same for the three assets: the chain is common
    assert c.min() == 0 and c.max() == MONTHS
    p01, p11 = _transition(p)
    _assert_frequencies(c[:, 0], crisis_count_law(MONTHS, p01, p11, p["crisis_share"]), "first year")
    _assert_frequencies(c.sum(axis=1), crisis_count_law(MONTHS * n_obs, p01, p11, p["crisis_share"]), "total")

    e = odd / np.sqrt(((MONTHS - c) * s0 + c * s1) / MONTHS)
    total = c.size
    assert np.all(np.abs(e.mean(axis=(1, 2))) <= N_SE / math.sqrt(total))
    assert np.all(np.abs(e.var(axis=(1, 2)) - 1.0) <= N_SE * math.sqrt(2.0 / total))
    tested = 0
    for k in range(MONTHS + 1):  # given k crisis months: unit variance and the variance-weighted mix of the two correlations
        year = c == k
        if year.sum() < 10_000:
            continue
        rho_k = ((MONTHS - k) * s0 * p["rho"] + k * s1 * p["rho_crisis"]) / ((MONTHS - k) * s0 + k * s1)
        assert np.all(np.abs(e[:, year].var(axis=1) - 1.0) <= N_SE * math.sqrt(2.0 / year.sum())), k
        for a, b in PAIRS:
            assert abs(np.corrcoef(e[a][year], e[b][year])[0, 1] - rho_k) <= N_SE * (1.0 - rho_k**2) / math.sqrt(year.sum()), (k, a, b)
        tested += 1
    assert tested >= 8 and (c == 0).sum() >= 10_000 and (c == MONTHS).sum() >= 10_000
    for i, j in combinations(range(n_obs), 2):  # the chain links the variances of the years, not their normals
        assert abs(np.corrcoef(e[0, :, i], e[0, :, j])[0, 1]) <= N_SE / math.sqrt(e.shape[1])


def test_the_points_of_one_call_have_independent_paths():
    _assert_independent_points((PERSISTENT, PERSISTENT, CHOPPY), 511)


def test_same_seed_and_shapes_give_common_random_numbers():
    x = torch.as_tensor(np.concatenate([REGIME.rows(**PERSISTENT), REGIME.rows(**CHOPPY)]))
    a = regime.sample_assets(x, 5, 64, _generator(9))
    assert torch.equal(a, regime.sample_assets(x, 5, 64, _generator(9)))
    assert not torch.equal(a, regime.sample_assets(x, 5, 64, _generator(10)))
    assert torch.equal(regime.sample_worst_of(x, 5, 64, _generator(9)), a.amin(dim=0))

    bumped = x.clone()
    bumped[:, REGIME.column("sigma")] += 0.01
    b = regime.sample_assets(bumped, 5, 64, _generator(9))
    carry = PERSISTENT["rate"] - PERSISTENT["div"]
    even_a, _ = _halves(_log_returns(a[:, 0].numpy()))
    even_b, _ = _halves(_log_returns(b[:, 0].numpy()))
    np.testing.assert_allclose((carry - even_b) / (carry - even_a), ((PERSISTENT["sigma"] + 0.01) / PERSISTENT["sigma"]) ** 2, rtol=1e-9)
    assert 0.0 < torch.log(b / a).abs().max() < 0.5

    plain = regime.sample_assets(x, 5, 33, _generator(9), antithetic=False)
    assert plain.shape == (N_ASSETS, 2, 33, 5) and torch.isfinite(plain).all()
    _assert_same_paths(plain, regime.sample_assets(x, 5, 66, _generator(9))[:, :, :33])
    assert torch.equal(regime.sample_worst_of(x, 5, 33, _generator(9), antithetic=False), plain.amin(dim=0))
    with pytest.raises(ValueError, match="even number of paths"):
        regime.sample_assets(x, 5, 33, _generator(9))
    with pytest.raises(ValueError, match="rows must be"):
        regime.sample_assets(x[:, :6], 5, 64, _generator(9))
    with pytest.raises(ValueError, match="n_obs"):
        regime.sample_assets(x, 0, 64, _generator(9))
    for sampler in (regime.sample_assets, regime.sample_worst_of):
        with pytest.raises(TypeError, match="no scheme setting"):
            sampler(x, 5, 64, _generator(9), steps_per_year=12)
    with pytest.raises(TypeError, match="no scheme setting"):
        mc_legs(REGIME.with_scheme(steps_per_year=4), REGIME.rows(**PERSISTENT), 64, 1)
    invalid = x.clone()
    invalid[0, REGIME.column("crisis_share")], invalid[0, REGIME.column("crisis_months")] = 0.6, 1.2
    with pytest.raises(ValueError, match="p01"):
        regime.sample_assets(invalid, 5, 64, _generator(9))


def test_float32_runs_on_the_cpu_and_gives_the_float64_law():
    perf = _assets(PERSISTENT, 5, 20_000, 601, dtype=torch.float32)
    assert np.all(np.isfinite(perf)) and np.all(perf > 0)
    x = np.concatenate([REGIME.rows(**PERSISTENT), REGIME.rows(**CHOPPY)])
    single = mc_legs(REGIME, x, 100_000, 610, dtype=torch.float32)
    double = mc_legs(REGIME, x, 100_000, 620)
    for leg in ("A", "K"):
        z = (single[leg] - double[leg]) / np.sqrt(single[f"var_{leg}"] + double[f"var_{leg}"])
        assert np.all(np.abs(z) <= N_SE), (leg, z.round(2))


@needs_mps
def test_runs_in_float32_on_mps():
    x = np.concatenate([REGIME.rows(**PERSISTENT), REGIME.rows(**CHOPPY), REGIME.lo[None], REGIME.hi[None]])
    worst = regime.sample_worst_of(torch.as_tensor(x, dtype=torch.float32, device="mps"), 8, 64, _generator(0, "mps"))
    assert worst.device.type == "mps" and worst.dtype == torch.float32 and worst.shape == (4, 64, 8)
    assert bool(torch.isfinite(worst).all()) and bool((worst > 0).all())

    perf = _assets(PERSISTENT, 5, 200_000, 701, dtype=torch.float32, device="mps")  # martingale on the device's own random numbers
    carry = PERSISTENT["rate"] - PERSISTENT["div"]
    z = np.array([[_z(perf[a, :, i], math.exp(carry * (i + 1))) for i in range(5)] for a in range(N_ASSETS)])
    assert np.abs(z).max() <= N_SE, z.round(2)
    s0, s1 = _variances(PERSISTENT)
    even, _ = _halves(_log_returns(perf))
    counts = MONTHS * (2.0 * (carry - even) - s0) / (s1 - s0)
    c = np.rint(counts[0])
    assert np.abs(counts - c).max() < 1e-2
    p01, p11 = _transition(PERSISTENT)
    _assert_frequencies(c[:, 0], crisis_count_law(MONTHS, p01, p11, PERSISTENT["crisis_share"]), "first year")
    _assert_frequencies(c.sum(axis=1), crisis_count_law(MONTHS * 5, p01, p11, PERSISTENT["crisis_share"]), "total")

    on_mps = mc_legs(REGIME, x, 100_000, 710, device="mps", dtype=torch.float32)
    on_cpu = mc_legs(REGIME, x, 100_000, 720)
    for leg in ("A", "K"):
        z = (on_mps[leg] - on_cpu[leg]) / np.sqrt(on_mps[f"var_{leg}"] + on_cpu[f"var_{leg}"])
        assert np.all(np.abs(z) <= N_SE), (leg, z.round(2))

    # the four rows in one call, as the training labels are simulated (`mc_legs` takes the rows one at a time):
    # on the device too each point keeps its own parameters and its own random numbers
    y, var = training_labels(REGIME, x, 100_000, 730, device="mps", dtype=torch.float32, paths_per_chunk=len(x) * 100_000)
    for j, leg in enumerate(("A", "K")):
        z = (y[:, j] - on_cpu[leg]) / np.sqrt(var[:, j] + on_cpu[f"var_{leg}"])
        assert np.all(np.abs(z) <= N_SE), (leg, z.round(2))
    _assert_independent_points((PERSISTENT, PERSISTENT, CHOPPY), 711, dtype=torch.float32, device="mps")
