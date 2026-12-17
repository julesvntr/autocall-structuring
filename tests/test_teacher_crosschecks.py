"""Cross-checks of the teacher samplers against the pricing and history modules, and of the six teachers against one another.

Prices are undiscounted and per unit of forward: with X_t = S(t) / F(t), a put struck at K / F is E[(K / F - X_t)^+]
and a digital is P(X_t < K / F). Dates are whole years and volatilities are annual fractions. Monte Carlo tolerances
are in standard errors on antithetic pair averages; the QE scheme of Heston and Bates gets a stated discretisation allowance.
"""

import math

import numpy as np
import pytest
import torch

from autocall.analysis.regimes import MONTHS_PER_YEAR, crisis_month_distribution
from autocall.analysis.regimes import transition_probabilities as history_transition_probabilities
from autocall.market.heston import HestonParams, cumulants, put_prices
from autocall.market.implied import implied_vol
from autocall.market.jumps import BatesParams, MertonParams, bates_cumulants, bates_put_prices, merton_cumulants, merton_put_prices, merton_put_series
from autocall.market.jumps import jump_compensator as pricing_jump_compensator
from autocall.mc.engine import black_digital_put, black_put
from autocall.product import mc_estimate
from autocall.surrogate.data import N_ASSETS
from autocall.surrogate.teachers import BS_FEATURES, TEACHER_NAMES, Teacher, bates, bs, cev, design, get_teacher, heston, jump_compensator, mc_legs, merton, regime
from autocall.surrogate.teachers.anchors import (
    ILLUSTRATIVE_PARAMETERS,
    MIN_PATHS,
    QUICK_ANCHOR_PATHS,
    RULE_NAMES,
    SCENARIO_KEYS,
    SCENARIOS,
    build_anchors,
    derived,
    feature_row,
    has_closed_form_correlation,
    has_closed_form_level,
    realised_correlation,
    smile_statistics,
)

MODULES = {"bs": bs, "merton": merton, "heston": heston, "bates": bates, "cev": cev, "regime": regime}
BS, MERTON, HESTON, BATES, REGIME = (get_teacher(name) for name in ("bs", "merton", "heston", "bates", "regime"))

# Tolerance in standard errors; seeds are fixed. With several hundred comparisons, 4 standard errors would be
# exceeded about once in forty runs on fresh draws.
N_SE = 5.0
ROUNDING = 1e-12  # slack of the comparisons that carry no Monte Carlo noise (an antithetic pair that cancels exactly)
SEED = 20261118  # every run draws from SEED plus an offset of its own
MIN_EXPECTED = 400  # a strike or a count is compared where at least that many draws are expected on each side of it: below, the sample standard error is unreliable

YEARS = (1, 3, 5)  # dates of the price checks
STRIKES = (0.6, 0.8, 1.0, 1.2)  # fractions of the forward: protection barrier, coupon barrier, autocall trigger, an in-the-money put
DEEP_STRIKES = (0.4, *STRIKES)  # with the lowest protection barrier of the domains, for the laws with crashes
STRIKE_BUMP = 1e-4  # relative bump of the strike in the central difference that turns puts into a digital

EXACT_PATHS = 400_000  # antithetic paths per check of an exact sampler (Merton, regime)
QE_PATHS = 600_000  # per check of a QE sampler (Heston, Bates) against COS prices
LEG_PATHS = 200_000  # per point of a worst-of leg comparison
ANCHOR_PATHS = 100_000  # per anchor of the matching rules
# Paths per evaluation of the shared block of anchors: below the quick runs, because a cev anchor takes three solves
# (level, shock correlation, level again). The comparisons are in standard errors, so they hold at any size.
BLOCK_PATHS = 6_000
if not MIN_PATHS <= BLOCK_PATHS <= QUICK_ANCHOR_PATHS:
    raise ValueError("BLOCK_PATHS is meant to be a size `build_anchors` takes, at most the quick one")
LIMIT_CORRELATION_ROWS = 6  # Black-Scholes limit rows at which the realised correlation is measured (cev is sampled there)
SMILE_PATHS = 200_000  # per smile of `anchors.smile_statistics` compared with a closed form
SHAPE_PATHS = 16
N_CHAINS = 200_000

# Discretisation allowances of the QE scheme at its published step count against continuous-time references.
PUT_ALLOWANCE = 2e-4  # undiscounted put per unit of forward
DIGITAL_ALLOWANCE = 1e-3  # probability
VARIANCE_ALLOWANCE = 2e-3  # relative, on the variance of a log-return and on the average variance its mean reads
# The same, on an implied volatility of `anchors.smile_statistics`.
SMILE_VOL_ALLOWANCE = 1e-4  # implied volatility, as a fraction (a hundredth of a volatility point)

CARRY = {"rate": 0.02, "div": 0.01}  # a forward that is not flat; the reference prices are per unit of forward

# Merton parameters. The first set sits in the middle of the design domain. The second has the shape of a fit to a
# long-dated index skew: rare crashes whose sizes lie beyond that domain, within the hard limits.
MERTON_CRASHES = MertonParams(sigma=0.15, lam=0.5, mu_j=-0.15, sigma_j=0.10)
MERTON_FAT_LEFT = MertonParams(sigma=0.13, lam=0.07, mu_j=-0.70, sigma_j=0.40)
# Heston parameters close to the Eurex fit: negative spot-vol correlation, Feller ratio 0.22. The Bates set adds a
# jump every other year, of mean log size -0.15.
HESTON_INDEX = HestonParams(kappa=1.2, theta=0.053, xi=0.76, rho=-0.7, v0=0.045)
BATES_INDEX = BatesParams(HESTON_INDEX, lam=0.5, mu_j=-0.15, sigma_j=0.10)
# Regime chains. The first is of the kind a two-state fit of monthly equity returns gives: crises of several months,
# a third of the time. The second is the corner of the hard limits of the two chain columns, the most alternating
# chain a widened training box can hold, with the highest volatility ratio of the domain.
REGIME_PERSISTENT = {"sigma": 0.18, "vol_ratio": 1.7, "crisis_share": 0.30, "crisis_months": 8.5}
REGIME_ALTERNATING = {"sigma": 0.12, "vol_ratio": 3.0, "crisis_share": regime.CRISIS_SHARE_LIMITS[1], "crisis_months": regime.CRISIS_MONTHS_FLOOR}

# Black-Scholes rows (sigma, rho, rate, div, barrier, maturity) of the limit checks: volatilities every teacher holds.
LIMIT_ROWS = np.array([
    [0.25, 0.5, 0.02, 0.025, 0.60, 5.0],  # the base point of the published surrogate
    [0.30, 0.2, 0.00, 0.030, 0.70, 3.0],  # more volatile, less correlated, shorter
])
LIMIT_REFERENCE_PATHS = 400_000  # paths of the Black-Scholes legs every teacher is compared with
DESIGN_SEED = 7
DESIGN_POINTS = 8
DOMAIN_POINTS = 64  # points of each teacher's domain at which the average variance is recomputed
LIMIT_POINTS = 256  # Black-Scholes points mapped to each teacher's limit


def gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def variance_columns(p: HestonParams) -> dict:
    """The variance columns of the Heston and Bates teachers for parameters in the form of `autocall.market.heston`."""
    return {"vol0": math.sqrt(p.v0), "vol_inf": math.sqrt(p.theta), "kappa": p.kappa, "nu": p.normalised_xi, "rho_sv": p.rho}


def heston_params(f: dict) -> HestonParams:
    """The inverse map: `autocall.market.heston` parameters of a Heston or Bates feature row {name: value}."""
    return HestonParams(kappa=f["kappa"], theta=f["vol_inf"] ** 2, xi=f["nu"] * f["vol_inf"], rho=f["rho_sv"], v0=f["vol0"] ** 2)


def within_hard_limits(teacher: Teacher, rows: np.ndarray) -> bool:
    lo, hi = (np.array([getattr(f, side) for f in teacher.features]) for side in ("hard_lo", "hard_hi"))
    return bool(((rows >= lo) & (rows <= hi)).all())


def forward_ratios(name: str, row: np.ndarray, n_obs: int, n_paths: int, seed: int) -> np.ndarray:
    """X_a(t_i) = S_a(t_i) / F(t_i) for one feature row of the teacher `name`: float64, shape (3, n_paths, n_obs), t_i = 1..n_obs years."""
    teacher = get_teacher(name)
    row = np.atleast_2d(row)
    perf = MODULES[name].sample_assets(torch.as_tensor(row), n_obs, n_paths, gen(seed))
    assert perf.shape == (N_ASSETS, 1, n_paths, n_obs) and perf.dtype == torch.float64
    rate, div = teacher.columns(row, "rate", "div")
    return perf[:, 0].numpy() / np.exp((rate[0] - div[0]) * np.arange(1, n_obs + 1))


def single_asset(values: np.ndarray) -> tuple[float, float]:
    """Mean and standard error of a quantity sampled on the assets of one point, values (n_assets, n_paths).

    The assets share their law: averaged path by path, then over antithetic pairs (valid whatever their dependence).
    """
    return mc_estimate(values.mean(axis=0), antithetic=True)


def put(x: np.ndarray, strike: float) -> np.ndarray:
    return np.maximum(strike - x, 0.0)


def digital(x: np.ndarray, strike: float) -> np.ndarray:
    return (x < strike).astype(float)


def at_date(pricer, t: int, params):
    return lambda k: pricer(k, t, params)


def digitals_from_puts(put_pricer, strikes) -> np.ndarray:
    """P(X_t < K / F) at the given K / F, from a pricer k -> undiscounted puts per unit of forward at k = ln(K / F).

    Central difference of the put in its strike, with the relative bump `STRIKE_BUMP`.
    """
    strikes = np.asarray(strikes, dtype=float)
    up, down = put_pricer(np.log(strikes * (1.0 + STRIKE_BUMP))), put_pricer(np.log(strikes * (1.0 - STRIKE_BUMP)))
    return (up - down) / (2.0 * STRIKE_BUMP * strikes)


def compare_prices(x: np.ndarray, strikes, put_pricer, put_allowance: float = 0.0, digital_allowance: float = 0.0, label=()) -> int:
    """Sampled puts and digitals of X at one date, x (n_assets, n_paths), against a put pricer k -> prices at k = ln(K / F).

    The mean of X is compared with 1 first (X is on the forward: the calls follow by parity). A strike is compared
    where at least `MIN_EXPECTED` antithetic pairs are expected on each side of it. Returns the number of strikes compared.
    """
    mean, se = single_asset(x)
    assert abs(mean - 1.0) <= N_SE * se, (*label, "forward", mean, se)
    n_pairs = x.shape[1] // 2
    put_ref, digital_ref = put_pricer(np.log(np.asarray(strikes, dtype=float))), digitals_from_puts(put_pricer, strikes)
    compared = 0
    for strike, p_ref, d_ref in zip(strikes, put_ref, digital_ref):
        if min(d_ref, 1.0 - d_ref) * n_pairs < MIN_EXPECTED:
            continue
        for kind, payoff, ref, allowance in (("put", put, p_ref, put_allowance), ("digital", digital, d_ref, digital_allowance)):
            mean, se = single_asset(payoff(x, strike))
            assert se > 0.0 and abs(mean - ref) <= N_SE * se + allowance, (*label, kind, strike, mean, float(ref), se)
        compared += 1
    return compared


def assert_same_estimates(first: tuple[float, float], second: tuple[float, float], label=()) -> None:
    """Two independent Monte Carlo estimates (mean, standard error) of one quantity."""
    (mean_1, se_1), (mean_2, se_2) = first, second
    assert se_1 > 0.0 and se_2 > 0.0 and abs(mean_1 - mean_2) <= N_SE * math.hypot(se_1, se_2), (*label, mean_1, mean_2, se_1, se_2)


def assert_same_legs(got: dict, ref: dict, label=()) -> None:
    """Legs A and K of two independent Monte Carlo runs (outputs of `mc_legs`), point by point."""
    for leg in ("A", "K"):
        z = (got[leg] - ref[leg]) / np.sqrt(got[f"var_{leg}"] + ref[f"var_{leg}"])
        assert np.all(got[f"var_{leg}"] > 0.0) and np.all(np.abs(z) <= N_SE), (*label, leg, z.round(2))


def test_strike_derivative_of_a_put_is_the_digital():
    """The digital reference itself: on the Black closed forms, and the same from the two Merton pricers."""
    strikes, sigma = np.array(DEEP_STRIKES), 0.25

    def black_puts(k, t, vol):
        return black_put(1.0, np.exp(k), t, vol)

    for t in YEARS:
        np.testing.assert_allclose(digitals_from_puts(at_date(black_puts, t, sigma), strikes), black_digital_put(1.0, strikes, t, sigma), rtol=0.0, atol=1e-7)
        for p in (MERTON_CRASHES, MERTON_FAT_LEFT):
            series = digitals_from_puts(at_date(merton_put_series, t, p), strikes)
            assert np.all((series > 0.0) & (series < 1.0)) and np.all(np.diff(series) > 0.0)  # a distribution function
            np.testing.assert_allclose(digitals_from_puts(at_date(merton_put_prices, t, p), strikes), series, rtol=0.0, atol=1e-8)


def test_teacher_helpers_equal_their_twins_in_the_pricing_and_history_modules():
    mu_j, sigma_j = np.meshgrid(np.linspace(-1.0, 0.2, 13), np.linspace(0.0, 0.6, 7))
    ours = jump_compensator(torch.as_tensor(mu_j), torch.as_tensor(sigma_j)).numpy()
    np.testing.assert_allclose(ours, pricing_jump_compensator(mu_j, sigma_j), rtol=1e-12, atol=1e-16)
    assert ours.min() < -0.5 and ours.max() > 0.2  # from deep crashes to jumps up

    assert regime.MONTHS_PER_YEAR == MONTHS_PER_YEAR
    x = design(REGIME, LIMIT_POINTS, DESIGN_SEED, widen=0.25)  # the widest box in use
    share, months = REGIME.columns(x, "crisis_share", "crisis_months")
    share, months = np.append(share, regime.CRISIS_SHARE_LIMITS[1]), np.append(months, regime.CRISIS_MONTHS_FLOOR)  # and the corner of the hard limits
    p01, p11 = regime.transition_probabilities(share, months)
    twin = np.array([history_transition_probabilities(s, m) for s, m in zip(share, months)])
    np.testing.assert_allclose(p01, twin[:, 0], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(p11, twin[:, 1], rtol=1e-14, atol=0.0)
    assert twin[-1, 0] == pytest.approx(regime.MAX_P01, rel=1e-12) and twin[:, 0].max() == twin[-1, 0] < 1.0  # the corner is the worst case, and a chain
    for bad in ((0.60, 1.2), (0.30, 0.9), (-0.01, 6.0), (1.0, 6.0)):  # no such chain: both refuse
        for function in (regime.transition_probabilities, history_transition_probabilities):
            with pytest.raises(ValueError):
                function(*bad)


@pytest.mark.parametrize(("params", "offset"), [(MERTON_CRASHES, 1), (MERTON_FAT_LEFT, 2)], ids=["crashes", "fat_left_tail"])
def test_merton_sampler_prices_match_the_poisson_series_and_the_cos_prices(params, offset):
    row = MERTON.rows(**CARRY, rho=0.0, barrier=0.60, maturity=max(YEARS), **params.to_dict())
    assert within_hard_limits(MERTON, row)
    x = forward_ratios("merton", row, max(YEARS), EXACT_PATHS, SEED + offset)
    for pricer in (merton_put_series, merton_put_prices):
        compared = sum(compare_prices(x[:, :, t - 1], DEEP_STRIKES, at_date(pricer, t, params), label=(pricer.__name__, t)) for t in YEARS)
        assert compared >= len(YEARS) * len(DEEP_STRIKES) - 1  # all in reach of the sample, but for the lowest strike one year out without a deep crash


def test_bates_sampler_prices_match_the_cos_prices():
    p = BATES_INDEX
    assert p.heston.rho < 0.0 and p.heston.feller_ratio < 0.5 and p.mu_j < 0.0  # leverage, a variance that reaches zero, crashes
    row = BATES.rows(**CARRY, rho=0.0, barrier=0.60, maturity=max(YEARS), **variance_columns(p.heston), lam=p.lam, mu_j=p.mu_j, sigma_j=p.sigma_j)
    assert within_hard_limits(BATES, row)
    x = forward_ratios("bates", row, max(YEARS), QE_PATHS, SEED + 3)
    compared = sum(compare_prices(x[:, :, t - 1], STRIKES, at_date(bates_put_prices, t, p), PUT_ALLOWANCE, DIGITAL_ALLOWANCE, label=(t,)) for t in YEARS)
    assert compared == len(YEARS) * len(STRIKES)


def test_worst_of_three_identical_heston_assets_has_the_single_asset_cos_prices():
    """Residual correlation 1: the worst-of sampler returns one asset, priced by `autocall.market.heston.put_prices`."""
    row = HESTON.rows(**CARRY, rho=1.0, barrier=0.60, maturity=max(YEARS), **variance_columns(HESTON_INDEX))
    assert within_hard_limits(HESTON, row)
    assert heston_params(dict(zip(HESTON.names, row[0]))).to_array() == pytest.approx(HESTON_INDEX.to_array(), rel=1e-14)  # the two parameter forms map back
    worst = HESTON.sampler(torch.as_tensor(row), max(YEARS), QE_PATHS, gen(SEED + 4))
    assert worst.shape == (1, QE_PATHS, max(YEARS))
    x = worst.numpy() / np.exp((CARRY["rate"] - CARRY["div"]) * np.arange(1, max(YEARS) + 1))  # (1, n_paths, n_obs): one asset
    compared = sum(compare_prices(x[:, :, t - 1], STRIKES, at_date(put_prices, t, HESTON_INDEX), PUT_ALLOWANCE, DIGITAL_ALLOWANCE, label=(t,)) for t in YEARS)
    assert compared == len(YEARS) * len(STRIKES)


def test_bates_without_vol_of_vol_has_the_law_of_the_merton_sampler():
    """nu = 0 at the long-run variance: Black-Scholes plus the jumps, the shocks correlated as the asset Brownian motions.

    The Merton row with sigma and correlation rho_sv^2 + (1 - rho_sv^2) rho_B has the same law. kappa is at the bottom of
    its range: the QE step at nu = 0 has a relative error rho_sv^2 (kappa dt)^2 / 12 on the diffusive variance, far below a standard error.
    """
    sigma, rho_b, rho_sv, n_obs = 0.18, 0.25, -0.6, 3
    shared = dict(**CARRY, barrier=[0.60, 0.70], maturity=[n_obs, 2], lam=0.6, mu_j=-0.15, sigma_j=0.10)
    xb = BATES.rows(**shared, vol0=sigma, vol_inf=sigma, kappa=heston.KAPPA.lo, nu=0.0, rho=rho_b, rho_sv=rho_sv)
    xm = MERTON.rows(**shared, sigma=sigma, rho=heston.asset_correlation(rho_b, rho_sv))
    assert rho_sv**2 * (heston.KAPPA.lo / heston.HESTON_STEPS_PER_YEAR) ** 2 / 12.0 < 1e-4

    from_bates = forward_ratios("bates", xb[0], n_obs, EXACT_PATHS, SEED + 5)
    from_merton = forward_ratios("merton", xm[0], n_obs, EXACT_PATHS, SEED + 6)
    for t in range(1, n_obs + 1):
        for strike in STRIKES:
            for payoff in (put, digital):
                first, second = (single_asset(payoff(x[:, :, t - 1], strike)) for x in (from_bates, from_merton))
                assert_same_estimates(first, second, label=(t, strike, payoff.__name__))

    merton_legs = mc_legs(MERTON, xm, LEG_PATHS, SEED + 9)
    assert_same_legs(mc_legs(BATES, xb, LEG_PATHS, SEED + 7), merton_legs)
    # the comparison tells the two correlations apart: with rho_B in the Merton row (same seeds: common random numbers)
    # the redemption leg moves by many standard errors
    residual = mc_legs(MERTON, MERTON.rows(**shared, sigma=sigma, rho=rho_b), LEG_PATHS, SEED + 9)
    assert np.all(np.abs(residual["A"] - merton_legs["A"]) > 10.0 * np.sqrt(merton_legs["var_A"]))


def regime_put_mixture(k, t: int, f: dict) -> np.ndarray:
    """Undiscounted puts per unit of forward at k = ln(K / F), date t (whole years), under the regime model.

    Given c crisis months among the first 12 t, ln X_t is Gaussian with variance ((12 t - c) sigma^2 + c (vol_ratio sigma)^2) / 12
    and E[X_t] = 1: a mixture of Black puts over the law of c, for the chain started from its stationary law.
    """
    p01, p11 = history_transition_probabilities(f["crisis_share"], f["crisis_months"])
    law = crisis_month_distribution(MONTHS_PER_YEAR * t, p01, p11, f["crisis_share"])
    c = np.arange(law.size)
    variance = ((MONTHS_PER_YEAR * t - c) * f["sigma"] ** 2 + c * (f["vol_ratio"] * f["sigma"]) ** 2) / MONTHS_PER_YEAR
    return law @ black_put(1.0, np.exp(np.asarray(k, dtype=float)), t, np.sqrt(variance / t)[:, None])


@pytest.mark.parametrize(("point", "offset"), [(REGIME_PERSISTENT, 11), (REGIME_ALTERNATING, 12)], ids=["persistent", "alternating"])
def test_regime_sampler_prices_match_the_exact_mixture_of_the_history_module(point, offset):
    row = REGIME.rows(**CARRY, rho=0.0, rho_crisis=0.0, barrier=0.60, maturity=max(YEARS), **point)
    assert within_hard_limits(REGIME, row)
    x = forward_ratios("regime", row, max(YEARS), EXACT_PATHS, SEED + offset)
    compared = sum(compare_prices(x[:, :, t - 1], STRIKES, at_date(regime_put_mixture, t, point), label=(t,)) for t in YEARS)
    assert compared == len(YEARS) * len(STRIKES)


def test_crisis_months_of_the_regime_sampler_follow_the_law_of_the_history_module():
    points, n_obs = (REGIME_PERSISTENT, REGIME_ALTERNATING), 3
    share, months = (torch.tensor([p[key] for p in points], dtype=torch.float64) for key in ("crisis_share", "crisis_months"))
    counts = regime.sample_crisis_months(share, months, N_CHAINS, n_obs, gen(SEED + 13)).numpy()
    assert counts.shape == (len(points), N_CHAINS, n_obs)
    for j, p in enumerate(points):
        p01, p11 = history_transition_probabilities(p["crisis_share"], p["crisis_months"])
        samples = {"first year": counts[j, :, 0], "last year": counts[j, :, -1], "horizon": counts[j].sum(axis=1)}
        for what, values in samples.items():
            n_months = MONTHS_PER_YEAR * (n_obs if what == "horizon" else 1)
            law = crisis_month_distribution(n_months, p01, p11, p["crisis_share"])  # stationary start: every year has the law of the first
            frequency = np.bincount(values.astype(int), minlength=law.size) / N_CHAINS
            assert frequency.size == law.size, (j, what)
            tested = law * N_CHAINS >= MIN_EXPECTED
            z = (frequency - law)[tested] / np.sqrt(law[tested] * (1.0 - law[tested]) / N_CHAINS)
            assert tested.sum() >= 5 and np.abs(z).max() <= N_SE, (j, what, z.round(2))
            rest = law[~tested].sum()  # the counts too rare to test one by one, together
            assert abs(frequency[~tested].sum() - rest) <= N_SE * math.sqrt(rest / N_CHAINS) + 1.0 / N_CHAINS, (j, what)


@pytest.fixture(scope="module")
def bs_limit_reference() -> dict:
    """Legs of the Black-Scholes teacher at `LIMIT_ROWS`, on seeds no other check here uses."""
    return mc_legs(BS, LIMIT_ROWS, LIMIT_REFERENCE_PATHS, SEED + 50)


@pytest.mark.parametrize("name", TEACHER_NAMES)
def test_every_teacher_of_the_registry_samples_the_declared_shape(name):
    teacher = get_teacher(name)
    module = MODULES[name]
    assert isinstance(teacher, Teacher) and teacher is module.TEACHER and teacher.name == name and teacher.sampler is module.sample_worst_of
    x = design(teacher, DESIGN_POINTS, DESIGN_SEED)
    assert x.shape == (DESIGN_POINTS, teacher.dim) and teacher.contains(x).all()
    n_obs = int(x[:, teacher.column("maturity")].max())
    for dtype in (torch.float64, torch.float32):
        xt = torch.as_tensor(x, dtype=dtype)
        worst = teacher.sampler(xt, n_obs, SHAPE_PATHS, gen(SEED))
        assert worst.shape == (DESIGN_POINTS, SHAPE_PATHS, n_obs) and worst.dtype == dtype and worst.device.type == "cpu"
        assert bool(torch.isfinite(worst).all()) and bool((worst > 0.0).all())
        assert torch.equal(worst, teacher.sampler(xt, n_obs, SHAPE_PATHS, gen(SEED)))
        assets = module.sample_assets(xt, n_obs, SHAPE_PATHS, gen(SEED))
        assert assets.shape == (N_ASSETS, DESIGN_POINTS, SHAPE_PATHS, n_obs) and torch.equal(worst, assets.amin(dim=0))


@pytest.mark.parametrize("name", TEACHER_NAMES)
def test_black_scholes_limit_rows_lie_inside_the_domain_of_each_teacher(name):
    teacher = get_teacher(name)
    rows = design(BS, LIMIT_POINTS, DESIGN_SEED)  # over the whole Black-Scholes domain
    limit = teacher.bs_limit(rows)
    assert limit.shape == (LIMIT_POINTS, teacher.dim) and np.isfinite(limit).all()
    assert within_hard_limits(teacher, limit)
    for bs_name in ("rho", "rate", "div", "barrier", "maturity"):
        assert np.array_equal(limit[:, teacher.column(bs_name)], rows[:, BS_FEATURES.index(bs_name)]), bs_name
    # Inside the domain wherever the teacher's volatility range holds the Black-Scholes volatility (a teacher may
    # stop lower than Black-Scholes does).
    sigma = rows[:, BS_FEATURES.index("sigma")]
    volatility = teacher.features[teacher.column("sigma" if "sigma" in teacher.names else "vol0")]
    assert np.array_equal(limit[:, teacher.column(volatility.name)], sigma)
    held = (sigma >= volatility.lo) & (sigma <= volatility.hi)
    assert held.any() and np.array_equal(teacher.contains(limit), held)

    # what the matching rules compare is unchanged at the limit: the Black-Scholes variance and correlation
    for row, variance, rho in zip(limit, sigma**2, rows[:, BS_FEATURES.index("rho")]):
        d = derived(name, dict(zip(teacher.names, row)))
        assert d["correlation"] == pytest.approx(rho, abs=1e-12)
        if name == "cev":  # a local volatility has no closed-form realised variance or correlation
            assert d["average_variance"] is None and d["return_correlation"] is None
        else:
            assert d["average_variance"] == pytest.approx(variance, rel=1e-12) and d["return_correlation"] == pytest.approx(rho, abs=1e-12)
    # the realised correlation is the Black-Scholes one, closed form or measured on the sampler (cev: the volatilities are sigma on every path)
    assert has_closed_form_correlation(name) is (name != "cev")
    for row, rho in list(zip(limit, rows[:, BS_FEATURES.index("rho")]))[:LIMIT_CORRELATION_ROWS]:
        value, se = realised_correlation(name, dict(zip(teacher.names, row)), MIN_PATHS, SEED)
        assert value == pytest.approx(rho, abs=1e-12) and 0.0 <= se <= 1e-12, (name, rho)


@pytest.mark.parametrize("name", TEACHER_NAMES)
def test_legs_at_the_black_scholes_limit_match_the_black_scholes_teacher(name, bs_limit_reference):
    teacher = get_teacher(name)
    limit = teacher.bs_limit(LIMIT_ROWS)
    assert teacher.contains(limit).all()
    got = mc_legs(teacher, limit, LEG_PATHS, SEED + 100 * (1 + TEACHER_NAMES.index(name)))
    assert_same_legs(got, bs_limit_reference, label=(name,))


def log_return_cumulants(name: str, f: dict, years: int) -> tuple[float, float, float]:
    """(mean, variance, average variance per year) of ln(S_T / F_T), T = `years`, for the feature row f of `name`.

    Average variance is the expected realised variance per year, a jump J counted as J^2 (what the matching rules equalise).
    regime: given c crisis months of the horizon, ln(S_T / F_T) is N(-v_c / 2, v_c): mean -E[v_c] / 2, variance E[v_c] + Var(v_c) / 4.
    """
    if name == "bs":
        variance = f["sigma"] ** 2
        return -0.5 * variance * years, variance * years, variance
    if name == "merton":
        p = MertonParams(f["sigma"], f["lam"], f["mu_j"], f["sigma_j"])
        return (*merton_cumulants(years, p), p.total_variance)
    if name == "heston":
        p = heston_params(f)
        return (*cumulants(years, p), float(p.integrated_variance(years)) / years)
    if name == "bates":
        p = BatesParams(heston_params(f), f["lam"], f["mu_j"], f["sigma_j"])
        return (*bates_cumulants(years, p), float(p.heston.integrated_variance(years)) / years + p.jump_variance)
    if name == "regime":
        p01, p11 = history_transition_probabilities(f["crisis_share"], f["crisis_months"])
        law = crisis_month_distribution(MONTHS_PER_YEAR * years, p01, p11, f["crisis_share"])
        c = np.arange(law.size)
        horizon = ((MONTHS_PER_YEAR * years - c) * f["sigma"] ** 2 + c * (f["vol_ratio"] * f["sigma"]) ** 2) / MONTHS_PER_YEAR
        mean = float(law @ horizon)
        return -0.5 * mean, mean + 0.25 * float(law @ (horizon - mean) ** 2), mean / years
    raise ValueError(f"no closed form for the teacher {name!r}")


@pytest.mark.parametrize("name", [name for name in TEACHER_NAMES if name != "cev"])
def test_average_variance_of_the_anchors_module_is_the_one_of_the_pricing_modules(name):
    """`anchors.derived` against the pricing modules over the domain of each teacher, away from the anchors.

    cev has no closed form: `derived` gives None there and the log-contract variance of `smile_statistics` measures it.
    """
    teacher = get_teacher(name)
    for row in design(teacher, DOMAIN_POINTS, DESIGN_SEED):
        f = dict(zip(teacher.names, row))
        _, _, average_variance = log_return_cumulants(name, f, int(f["maturity"]))
        assert derived(name, f)["average_variance"] == pytest.approx(average_variance, rel=1e-12), f


@pytest.fixture(scope="module")
def anchor_block() -> dict:
    """The anchors of every teacher on every scenario under both level rules, with `BLOCK_PATHS` paths per evaluation."""
    return build_anchors(ILLUSTRATIVE_PARAMETERS, n_paths=BLOCK_PATHS)


@pytest.mark.parametrize("name", TEACHER_NAMES)
def test_anchors_lie_within_the_hard_limits_and_carry_the_variance_of_their_level(name, anchor_block):
    """Each anchor is a valid point of its teacher and its sampler has the variance the maps announce.

    The maps equalise the average variance, s^2 at level s, not the variance of the log-return over the maturity: the
    two differ for regime (convexity) and for heston, bates (leverage). cev has no closed form: its local volatility at
    the forward is the level and its realised correlation is rho_BS, while its Brownian motions are correlated above it.    """
    teacher = get_teacher(name)
    for rule in RULE_NAMES:
        scenarios = anchor_block[SCENARIO_KEYS[rule]]
        assert [s["name"] for s in scenarios] == [scenario for scenario, _ in SCENARIOS]
        entries = [s["teachers"][name] for s in scenarios]
        rows = np.stack([feature_row(teacher, e["features"]) for e in entries])
        years = [s["bs"]["maturity"] for s in scenarios]
        assert rows.shape == (len(SCENARIOS), teacher.dim) and within_hard_limits(teacher, rows)
        assert not any(e["breaches"] for e in entries)
        worst = teacher.sampler(torch.as_tensor(rows), max(years), SHAPE_PATHS, gen(SEED))
        assert worst.shape == (len(SCENARIOS), SHAPE_PATHS, max(years)) and bool(torch.isfinite(worst).all()) and bool((worst > 0.0).all())
        for s, e, t in zip(scenarios, entries, years):
            label = (name, rule, s["name"])
            assert (e["level"] == s["bs"]["sigma"]) is has_closed_form_level(name, rule), label
            if name == "cev":  # the local volatility at the forward is the level, the Brownian motions have the solved correlation
                solve = e["correlation_solve"]
                assert cev.local_vol(0.0, e["features"]["sigma"], e["features"]["beta"]) == e["level"], label
                assert e["derived"] == {"average_variance": None, "correlation": solve["shock_correlation"], "return_correlation": None}, label
                assert s["bs"]["rho"] < solve["shock_correlation"] == e["features"]["rho"] < 1.0, label
                continue
            assert e["correlation_solve"] is None, label  # a closed form for the other five: nothing is solved
            _, _, average_variance = log_return_cumulants(name, e["features"], t)
            assert average_variance == pytest.approx(e["level"] ** 2, rel=1e-12), label
            assert e["derived"]["average_variance"] == pytest.approx(average_variance, rel=1e-12), label

    scenarios = anchor_block[SCENARIO_KEYS["variance"]]
    entries = [s["teachers"][name] for s in scenarios]
    seed = SEED + 1000 * (1 + TEACHER_NAMES.index(name))
    if name == "cev":
        s, e = scenarios[0], entries[0]
        t = s["bs"]["maturity"]
        x = forward_ratios(name, feature_row(teacher, e["features"]), t, ANCHOR_PATHS, seed)[:, :, -1]
        mean, se = single_asset(np.log(x))
        noise = math.hypot(2.0 * se / t, e["smile"]["log_contract_variance_se"])  # this sample, and the one the level was solved on
        assert se > 0.0 and abs(-2.0 * mean / t - s["bs"]["sigma"] ** 2) <= N_SE * noise, (name, -2.0 * mean / t, noise)

        for r, rule in enumerate(RULE_NAMES):
            s, e = anchor_block[SCENARIO_KEYS[rule]][0], anchor_block[SCENARIO_KEYS[rule]][0]["teachers"][name]
            solve, rho_bs = e["correlation_solve"], s["bs"]["rho"]
            row = torch.as_tensor(feature_row(teacher, e["features"])[None, :])
            variance, covariance = (part[0].numpy() for part in cev.realised_moments(row, t, ANCHOR_PATHS, gen(seed + r)))  # (n_paths,) each, totals over the t years
            mean_variance, variance_se = mc_estimate(variance, antithetic=True)
            ratio = mc_estimate(covariance, antithetic=True)[0] / mean_variance  # expected realised covariance over expected realised variance
            ratio_se = mc_estimate(covariance - ratio * variance, antithetic=True)[1] / mean_variance  # delta method on a ratio of means
            assert ratio_se > 0.0 and abs(ratio - rho_bs) <= N_SE * math.hypot(ratio_se, solve["realised_correlation_se"]), (rule, ratio, ratio_se)
            assert solve["shock_correlation"] - ratio > 10.0 * ratio_se, rule  # the check tells the correlation of the Brownian motions from the realised one
            if rule == "variance":  # the paths of x above (same seed): the realised variance is the log contract
                both, both_se = mc_estimate(variance + 2.0 * np.log(x).mean(axis=0), antithetic=True)  # the Gaussian shocks of the steps: mean zero
                assert both_se > 0.0 and abs(both) <= N_SE * both_se, (both, both_se)
                assert abs(mean_variance / t - s["bs"]["sigma"] ** 2) <= N_SE * math.hypot(variance_se / t, e["smile"]["log_contract_variance_se"])
        return

    kept, models = [], set()  # one scenario per model: a barrier is no input of a sampler
    for j, e in enumerate(entries):
        model = tuple(value for key, value in e["features"].items() if key != "barrier")
        if model not in models:
            models.add(model)
            kept.append(j)
    assert len(kept) == len(SCENARIOS) - 2
    rows = np.stack([feature_row(teacher, entries[j]["features"]) for j in kept])
    years = [scenarios[j]["bs"]["maturity"] for j in kept]
    stepping = teacher.scheme["kind"] != "exact"
    perf = MODULES[name].sample_assets(torch.as_tensor(rows), max(years), ANCHOR_PATHS, gen(seed))
    assert perf.shape == (N_ASSETS, len(kept), ANCHOR_PATHS, max(years))
    for i, (j, t) in enumerate(zip(kept, years)):
        s, e = scenarios[j], entries[j]
        label = (name, s["name"])
        variance_bs = s["bs"]["sigma"] ** 2
        mean_ref, variance_ref, average_variance = log_return_cumulants(name, e["features"], t)
        assert average_variance == pytest.approx(variance_bs, rel=1e-12), label

        y = torch.log(perf[:, i, :, t - 1]).numpy() - (s["bs"]["rate"] - s["bs"]["div"]) * t  # ln(S_T / F_T), (3, n_paths)
        allowance = VARIANCE_ALLOWANCE if stepping else 0.0
        mean, se = single_asset(y)
        assert abs(mean - mean_ref) <= N_SE * se + 0.5 * allowance * variance_bs * t + ROUNDING, (*label, "mean", mean, mean_ref, se)
        variance, se = single_asset((y - mean_ref) ** 2)
        assert se > 0.0 and abs(variance - variance_ref) <= N_SE * se + allowance * variance_ref, (*label, "variance", variance, variance_ref, se)

        excess = variance_ref / (variance_bs * t) - 1.0  # variance of the log-return over the maturity, against Black-Scholes
        if name in ("bs", "merton"):
            assert abs(excess) <= ROUNDING, label  # the log-return over the maturity has the Black-Scholes variance itself
        else:
            assert excess > 0.0, label  # convexity (regime) and, the variance rising when the assets fall, leverage (heston, bates) add to it


def closed_form_smile(name: str, f: dict) -> tuple[float, float, float]:
    """(at-the-money volatility, volatility at the barrier strike, log-contract variance) at the maturity of the row f of `name`.

    Black implied volatilities of the puts struck at the forward and at barrier x forward, and -2 E[ln(S_T / F_T)] / T,
    from the closed forms: the Poisson series for merton, COS prices for heston and bates, `regime_put_mixture` for regime.
    """
    years = int(f["maturity"])
    if name == "bs":
        return f["sigma"], f["sigma"], f["sigma"] ** 2
    strikes = np.array([1.0, f["barrier"]])
    k = np.log(strikes)
    if name == "merton":
        puts = merton_put_series(k, years, MertonParams(f["sigma"], f["lam"], f["mu_j"], f["sigma_j"]))
    elif name == "heston":
        puts = put_prices(k, years, heston_params(f))
    elif name == "bates":
        puts = bates_put_prices(k, years, BatesParams(heston_params(f), f["lam"], f["mu_j"], f["sigma_j"]))
    elif name == "regime":
        puts = regime_put_mixture(k, years, f)
    else:
        raise ValueError(f"no closed form for the teacher {name!r}")
    vols = implied_vol(puts, 1.0, strikes, years, 1.0, False)
    assert np.isfinite(vols).all()
    return float(vols[0]), float(vols[1]), -2.0 * log_return_cumulants(name, f, years)[0] / years


@pytest.mark.parametrize("name", [name for name in TEACHER_NAMES if name != "cev"])
def test_smile_statistics_match_the_closed_forms_at_the_base_anchors(name, anchor_block):
    """`anchors.smile_statistics` against the closed forms at the base anchor of each level rule.

    The QE scheme of heston and bates gets `SMILE_VOL_ALLOWANCE` on a volatility and `VARIANCE_ALLOWANCE`, relative, on the variance.
    Under the "atm" rule the closed-form at-the-money volatility at the solved level is sigma_BS within the recorded standard error.
    """
    stepping = get_teacher(name).scheme["kind"] != "exact"
    vol_allowance = SMILE_VOL_ALLOWANCE if stepping else 0.0
    for r, rule in enumerate(RULE_NAMES):
        scenario = anchor_block[SCENARIO_KEYS[rule]][0]
        entry = scenario["teachers"][name]
        f = entry["features"]
        atm, barrier, variance = closed_form_smile(name, f)
        smile = smile_statistics(name, f, SMILE_PATHS, SEED + 2000 + 10 * TEACHER_NAMES.index(name) + r)
        for key, reference, allowance in (
            ("atm_vol", atm, vol_allowance),
            ("barrier_vol", barrier, vol_allowance),
            ("log_contract_variance", variance, VARIANCE_ALLOWANCE * variance if stepping else 0.0),
        ):
            value, se = smile[key], smile[f"{key}_se"]
            assert se > 0.0 or (name == "bs" and key == "log_contract_variance"), (name, rule, key)  # Black-Scholes: the antithetic pair cancels the noise of ln(S_T / F_T)
            assert abs(value - reference) <= N_SE * se + allowance + ROUNDING, (name, rule, key, value, reference, se)

        # the smile is not flat for the five models: the two strikes are told apart
        if name != "bs":
            assert abs(barrier - atm) > N_SE * math.hypot(smile["atm_vol_se"], smile["barrier_vol_se"]), (name, rule)
        if has_closed_form_level(name, rule):
            # at equal average variance the tail models have a lower at-the-money volatility than Black-Scholes
            assert atm < scenario["bs"]["sigma"] or name == "bs", (name, rule)
        else:
            # the level solved on the quick sample puts the closed-form volatility on the target, within the noise of that sample
            recorded = entry["smile"]
            assert recorded["atm_vol"] == pytest.approx(scenario["bs"]["sigma"], abs=1e-6), name
            assert abs(atm - scenario["bs"]["sigma"]) <= N_SE * recorded["atm_vol_se"] + vol_allowance + ROUNDING, (name, atm, recorded["atm_vol_se"])
