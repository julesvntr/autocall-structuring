"""Tests of the Merton and Bates characteristic functions, the generic COS pricer, the Poisson series and the calibrations (`autocall.market.jumps`)."""

import json

import numpy as np
import pytest
from scipy import integrate
from scipy.optimize import least_squares
from scipy.stats import norm, poisson

from autocall.market import jumps, load_market
from autocall.market.heston import L_COS, N_COS, HestonParams, cumulants, heston_cf, implied_vols, otm_prices, put_prices
from autocall.market.heston import default_starts as heston_default_starts
from autocall.market.implied import VolQuotes, black76_price, black76_vega, implied_vol
from autocall.market.jumps import (
    BATES_LOWER,
    BATES_NAMES,
    BATES_UPPER,
    IMPLIED_VOL_PRICE_FLOOR,
    MERTON_LOWER,
    MERTON_NAMES,
    MERTON_UPPER,
    MONEYNESS_BUCKETS,
    MONEYNESS_EDGES,
    BatesParams,
    FlatVolFit,
    MertonParams,
    bates_cf,
    bates_cumulants,
    bates_implied_vols,
    bates_otm_prices,
    bates_put_prices,
    bucket_rmse,
    calibrate_bates,
    calibrate_merton,
    cf_cumulants,
    cos_implied_vols,
    cos_otm_prices,
    cos_put_prices,
    default_bates_starts,
    default_merton_starts,
    flat_vol_fit,
    jump_cf_factor,
    jump_compensator,
    merton_cf,
    merton_cumulants,
    merton_implied_vols,
    merton_otm_prices,
    merton_put_prices,
    merton_put_series,
    model_implied_vols,
)
from autocall.product import mc_estimate
from autocall.results import DATA_PROCESSED

# FAT_LEFT has the shape of a Merton fit of a long-dated index skew: rare large crashes.
MODERATE = MertonParams(sigma=0.15, lam=0.5, mu_j=-0.10, sigma_j=0.10)
FREQUENT = MertonParams(sigma=0.10, lam=1.0, mu_j=-0.05, sigma_j=0.08)
FAT_LEFT = MertonParams(sigma=0.13, lam=0.07, mu_j=-0.70, sigma_j=0.40)
HESTON = HestonParams(kappa=1.5, theta=0.04, xi=0.5, rho=-0.6, v0=0.03)
LOW_FELLER = HestonParams(kappa=1.2, theta=0.053, xi=0.76, rho=-0.7, v0=0.045)  # close to the Eurex Heston fit
BATES = BatesParams(HESTON, lam=0.3, mu_j=-0.20, sigma_j=0.12)
BATES_HARD = BatesParams(HestonParams(kappa=0.6, theta=0.055, xi=0.9, rho=-0.75, v0=0.035), lam=1.0, mu_j=-0.10, sigma_j=0.0)  # low Feller ratio, one fixed-size jump a year
STRIKES = np.linspace(-1.2, 0.5, 18)  # k = ln(K / F)
MC_SEED = 20261118
MC_PATHS = 400_000
MARKET_FILE = DATA_PROCESSED / "market_20261023.json"  # fixed snapshot: the live test does not depend on the latest one


def lewis_put(cf, k: float) -> float:
    """Undiscounted put per unit of forward by the Lewis (2001) formula, adaptive quadrature (independent of COS and of the series)."""

    def f(u):
        return (np.exp(-1j * u * k) * cf(np.array([u - 0.5j]))[0]).real / (u * u + 0.25)

    integral, _ = integrate.quad(f, 0.0, np.inf, limit=5000, epsabs=1e-15, epsrel=1e-13)
    call = 1.0 - np.exp(0.5 * k) / np.pi * integral
    return call - 1.0 + np.exp(k)


def synthetic_quotes(model_iv, expiries, n_strikes: int) -> VolQuotes:
    """Quotes at k = linspace(-0.8, 0.5) sqrt(T) (the band of the quote filter) with implied vols model_iv(k, T)."""
    T_list, k_list, iv_list = [], [], []
    for T in expiries:
        k = np.linspace(-0.8, 0.5, n_strikes) * np.sqrt(T)
        T_list.append(np.full(k.size, T))
        k_list.append(k)
        iv_list.append(model_iv(k, T))
    T, k, iv = np.concatenate(T_list), np.concatenate(k_list), np.concatenate(iv_list)
    return VolQuotes(T=T, K=6000.0 * np.exp(k), k=k, iv=iv, price=np.zeros_like(k), is_call=k >= 0.0)


def objective(quotes: VolQuotes, model_otm) -> float:
    """0.5 x sum of squared (model - market) / vega over all quotes, recomputed outside the module."""
    market = black76_price(1.0, np.exp(quotes.k), quotes.T, quotes.iv, 1.0, quotes.k >= 0.0)
    vega = black76_vega(1.0, np.exp(quotes.k), quotes.T, quotes.iv, 1.0)
    model = np.concatenate([model_otm(quotes.k[quotes.T == T], float(T)) for T in quotes.expiries])
    return 0.5 * float(np.sum(((model - market) / vega) ** 2))


def series_otm(k: np.ndarray, T: float, p: MertonParams) -> np.ndarray:
    """Out-of-the-money Merton prices from the Poisson series: the put for k < 0, the call by parity for k >= 0."""
    put = merton_put_series(k, T, p)
    return np.where(k < 0.0, put, put + 1.0 - np.exp(k))


def otm_vols(otm: np.ndarray, k: np.ndarray, T: float) -> np.ndarray:
    """Black-76 implied vols of out-of-the-money prices per unit of forward."""
    return implied_vol(otm, 1.0, np.exp(k), T, 1.0, k >= 0.0)


def gaps_to_reference(quotes: VolQuotes, used, reference) -> tuple[list[float], list[float]]:
    """Per expiry, the largest gap between two out-of-the-money pricers on the quotes: in price, and in implied vol (vol points)."""
    price_gaps, vol_gaps = [], []
    for T in quotes.expiries:
        k = quotes.k[quotes.T == T]
        ours, ref = used(k, float(T)), reference(k, float(T))
        price_gaps.append(float(np.max(np.abs(ours - ref))))
        vol_gaps.append(float(np.max(100.0 * np.abs(otm_vols(ours, k, float(T)) - otm_vols(ref, k, float(T))))))
    return price_gaps, vol_gaps


def scipy_cut_message() -> str:
    """The message scipy gives a least squares stopped by its evaluation count."""
    cut = least_squares(lambda x: x - 1.0, np.array([0.0]), max_nfev=1)
    assert cut.status == 0 and not cut.success
    return str(cut.message)


# Parameters


def test_params_validation_and_derived_quantities():
    p = MertonParams(sigma=0.2, lam=0.4, mu_j=-0.3, sigma_j=0.1)
    assert p.compensator == pytest.approx(np.exp(-0.3 + 0.5 * 0.1**2) - 1.0, rel=1e-12)
    assert p.jump_variance == pytest.approx(0.4 * (0.3**2 + 0.1**2), rel=1e-14)
    assert p.total_variance == pytest.approx(0.2**2 + 0.4 * (0.3**2 + 0.1**2), rel=1e-14)
    assert MertonParams.from_array(p.to_array()) == p and MertonParams.from_dict(p.to_dict()) == p
    assert tuple(p.to_dict()) == MERTON_NAMES and p.to_array().tolist() == [0.2, 0.4, -0.3, 0.1]
    assert MertonParams(sigma=0.2, lam=0.0, mu_j=0.0, sigma_j=0.0).total_variance == pytest.approx(0.04)
    for bad in ({"sigma": 0.0}, {"lam": -0.1}, {"sigma_j": -0.1}, {"mu_j": float("nan")}, {"lam": float("nan")}):
        with pytest.raises(ValueError):
            MertonParams(**{**p.to_dict(), **bad})

    b = BatesParams(HESTON, lam=0.4, mu_j=-0.3, sigma_j=0.1)
    assert b.compensator == p.compensator and b.jump_variance == p.jump_variance
    assert tuple(b.to_dict()) == BATES_NAMES
    assert b.to_array().tolist() == [*HESTON.to_array().tolist(), 0.4, -0.3, 0.1]
    assert BatesParams.from_array(b.to_array()) == b and BatesParams.from_dict(b.to_dict()) == b
    with pytest.raises(ValueError):
        BatesParams(HESTON, lam=-0.1, mu_j=-0.3, sigma_j=0.1)
    with pytest.raises(TypeError):
        BatesParams(HESTON.to_dict(), lam=0.1, mu_j=-0.3, sigma_j=0.1)
    with pytest.raises(ValueError):
        BatesParams.from_array([-1.0, 0.04, 0.5, -0.6, 0.03, 0.1, -0.3, 0.1])


def test_jump_compensator_is_the_mean_relative_jump():
    mu_j, sigma_j = -0.3, 0.2
    mean_exp, _ = integrate.quad(lambda x: np.exp(x) * norm.pdf(x, mu_j, sigma_j), mu_j - 12 * sigma_j, mu_j + 12 * sigma_j, epsabs=1e-14, epsrel=1e-13)
    assert float(jump_compensator(mu_j, sigma_j)) == pytest.approx(mean_exp - 1.0, rel=1e-11)
    assert float(jump_compensator(-0.5 * sigma_j**2, sigma_j)) == pytest.approx(0.0, abs=1e-15)
    grid = jump_compensator(np.array([-0.3, 0.0]), np.array([0.2, 0.0]))
    assert grid.shape == (2,) and grid[1] == 0.0 and grid[0] == pytest.approx(mean_exp - 1.0, rel=1e-11)


# Characteristic functions and cumulants


@pytest.mark.parametrize("T", [0.25, 1.0, 5.0])
def test_characteristic_functions_are_martingale_cfs(T):
    u = np.linspace(0.0, 200.0, 401)
    for phi in (lambda v: merton_cf(v, T, MODERATE), lambda v: merton_cf(v, T, FAT_LEFT), lambda v: bates_cf(v, T, BATES), lambda v: bates_cf(v, T, BATES_HARD)):
        at = phi(np.array([0.0, -1j]))
        assert at[0] == pytest.approx(1.0, abs=1e-14)
        assert at[1] == pytest.approx(1.0, abs=1e-12)
        assert np.all(np.abs(phi(u)) <= 1.0 + 1e-12)
        assert np.allclose(phi(-u), np.conj(phi(u)), rtol=0.0, atol=1e-12)  # a real random variable


def test_jump_factor_is_the_compound_poisson_characteristic_function():
    T, lam, mu_j, sigma_j = 1.5, 0.8, -0.25, 0.15
    u = np.linspace(-40.0, 40.0, 161)
    n = np.arange(60)[:, None]
    direct = np.sum(poisson.pmf(n, lam * T) * np.exp(n * (1j * u * mu_j - 0.5 * sigma_j**2 * u * u)), axis=0)
    direct = direct * np.exp(-1j * u * lam * T * float(jump_compensator(mu_j, sigma_j)))
    assert np.max(np.abs(jump_cf_factor(u, T, lam, mu_j, sigma_j) - direct)) < 1e-12
    assert np.array_equal(jump_cf_factor(u, T, 0.0, mu_j, sigma_j), np.ones(u.size, dtype=complex))


def test_bates_without_jumps_is_heston_and_merton_is_its_deterministic_variance_limit():
    u = np.concatenate([np.linspace(-30.0, 30.0, 121), [0.3 - 0.5j, -1j]])
    for T in (0.5, 2.0):
        assert np.array_equal(bates_cf(u, T, BatesParams(HESTON, lam=0.0, mu_j=-0.3, sigma_j=0.2)), heston_cf(u, T, HESTON))
    merton = MertonParams(sigma=0.2, lam=0.4, mu_j=-0.15, sigma_j=0.10)
    T, errors = 1.5, []
    for xi in (1e-2, 1e-4, 1e-6, 0.0):  # v0 = theta = sigma^2: the variance stays at sigma^2 when xi = 0
        bates = BatesParams(HestonParams(kappa=1.3, theta=merton.sigma**2, xi=xi, rho=-0.5, v0=merton.sigma**2), merton.lam, merton.mu_j, merton.sigma_j)
        errors.append(np.max(np.abs(bates_cf(u, T, bates) - merton_cf(u, T, merton))))
    assert errors[0] > errors[1] > errors[2]  # O(xi) convergence
    assert errors[2] < 1e-5
    assert errors[3] < 1e-12
    no_xi = BatesParams(HestonParams(kappa=1.3, theta=merton.sigma**2, xi=0.0, rho=-0.5, v0=merton.sigma**2), merton.lam, merton.mu_j, merton.sigma_j)
    assert np.max(np.abs(bates_put_prices(STRIKES, T, no_xi) - merton_put_prices(STRIKES, T, merton))) < 1e-12


def test_cumulants_match_the_characteristic_functions():
    for p, T in ((MODERATE, 2.0), (FAT_LEFT, 0.5)):
        c1, c2 = merton_cumulants(T, p)
        assert c2 == pytest.approx(p.total_variance * T, rel=1e-14)
        n1, n2 = cf_cumulants(lambda u: merton_cf(u, T, p), step=1e-3)  # errors h^2 c3 / 6 and h^2 c4 / 12
        assert n1 == pytest.approx(c1, rel=1e-5) and n2 == pytest.approx(c2, rel=1e-5)
    for p, T in ((BATES, 2.0), (BATES_HARD, 0.5)):
        c1, c2 = bates_cumulants(T, p)
        h1, h2 = cumulants(T, p.heston)
        assert c1 == pytest.approx(h1 + p.lam * T * (p.mu_j - p.compensator), rel=1e-14)
        assert c2 == pytest.approx(h2 + p.jump_variance * T, rel=1e-14)
        n1, n2 = cf_cumulants(lambda u: bates_cf(u, T, p), step=1e-3)
        assert n1 == pytest.approx(c1, rel=1e-5) and n2 == pytest.approx(c2, rel=1e-4)
    assert bates_cumulants(2.0, BatesParams(HESTON, lam=0.0, mu_j=-0.3, sigma_j=0.2)) == cumulants(2.0, HESTON)


# Prices


@pytest.mark.parametrize(("p", "expiries", "tolerance"), [(MODERATE, (0.25, 1.0, 5.0), 1e-10), (FREQUENT, (0.25, 1.0, 5.0), 1e-10), (FAT_LEFT, (0.5, 1.0, 5.0), 1e-8)])
def test_cos_prices_match_the_poisson_series(p, expiries, tolerance):
    for T in expiries:
        series = merton_put_series(STRIKES, T, p)
        assert np.max(np.abs(merton_put_prices(STRIKES, T, p) - series)) < tolerance
        generic = cos_put_prices(lambda u: merton_cf(u, T, p), STRIKES, T)
        assert np.max(np.abs(generic - series)) < tolerance
        otm = np.where(STRIKES < 0.0, series, series + 1.0 - np.exp(STRIKES))
        assert np.allclose(merton_otm_prices(STRIKES, T, p), otm, rtol=0.0, atol=tolerance)


def test_out_of_the_money_side_switches_exactly_at_the_forward():
    """Put below the forward, call from k = 0 on: near the money the two differ by exp(k) - 1, far more than the tolerance."""
    k = np.array([-0.03, -1e-9, 0.0, 1e-9, 0.01, 0.03, 0.07])
    assert np.allclose(merton_otm_prices(k, 1.0, MODERATE), series_otm(k, 1.0, MODERATE), rtol=0.0, atol=1e-10)
    generic = cos_otm_prices(lambda u: merton_cf(u, 1.0, MODERATE), k, 1.0)
    assert np.allclose(generic, series_otm(k, 1.0, MODERATE), rtol=0.0, atol=1e-10)
    puts = merton_put_series(k, 1.0, MODERATE)
    assert np.all(np.abs(puts - series_otm(k, 1.0, MODERATE))[k > 0.0] > 1e-10)  # the call is not the put: the side matters above the forward


def test_documented_limits_of_the_default_expansion():
    # the range c1 +/- L sqrt(c2): at three months the crashes of FAT_LEFT reach beyond it
    k = np.linspace(-0.8, 0.4, 13)
    series = merton_put_series(k, 0.25, FAT_LEFT)
    default = np.max(np.abs(merton_put_prices(k, 0.25, FAT_LEFT) - series))
    refined = np.max(np.abs(merton_put_prices(k, 0.25, FAT_LEFT, n_terms=4 * N_COS, width=2.0 * L_COS) - series))
    assert refined < 1e-10
    assert 100.0 * refined < default < 1e-6
    # the term count: a diffusion of 3 % under jumps that carry nearly all the variance is narrower than N_COS terms resolve
    all_jumps = MertonParams(sigma=0.03, lam=1.0, mu_j=-1.0, sigma_j=0.6)
    series = merton_put_series(STRIKES, 1.0, all_jumps)
    default = np.max(np.abs(merton_put_prices(STRIKES, 1.0, all_jumps) - series))
    refined = np.max(np.abs(merton_put_prices(STRIKES, 1.0, all_jumps, n_terms=4 * N_COS) - series))
    assert refined < 1e-12
    assert 100.0 * refined < default < 1e-4


def test_series_and_cos_prices_match_lewis_quadrature():
    k = np.array([-1.2, -0.6, -0.2, 0.0, 0.2, 0.5])
    for T in (0.5, 5.0):
        ref = np.array([lewis_put(lambda u: merton_cf(u, T, FAT_LEFT), kk) for kk in k])
        assert np.max(np.abs(merton_put_series(k, T, FAT_LEFT) - ref)) < 1e-12
    for p, tolerance in ((BATES, 1e-10), (BATES_HARD, 1e-7)):  # the Heston part of BATES_HARD has a very fat left tail
        for T in (0.5, 2.0):
            ref = np.array([lewis_put(lambda u: bates_cf(u, T, p), kk) for kk in k])
            assert np.max(np.abs(bates_put_prices(k, T, p) - ref)) < tolerance
            assert np.allclose(bates_otm_prices(k, T, p), np.where(k < 0.0, ref, ref + 1.0 - np.exp(k)), rtol=0.0, atol=tolerance)


def test_series_matches_a_direct_simulation_of_the_merton_law():
    """Y_T = -(sigma^2/2 + lam kappa_J) T + sigma W_T + sum of N_T jumps, sampled exactly; every |z| <= 4."""
    rng = np.random.default_rng(MC_SEED)
    k = np.array([-0.7, -0.3, 0.0, 0.2])
    for p, T in ((FAT_LEFT, 1.0), (MODERATE, 2.0)):
        n_jumps = rng.poisson(p.lam * T, MC_PATHS)
        y = -(0.5 * p.sigma**2 + p.lam * p.compensator) * T + p.sigma * np.sqrt(T) * rng.standard_normal(MC_PATHS)
        y = y + n_jumps * p.mu_j + np.sqrt(n_jumps) * p.sigma_j * rng.standard_normal(MC_PATHS)
        forward = np.exp(y)
        mean, se = mc_estimate(forward)
        assert abs(mean - 1.0) <= 4.0 * se
        for kk, ref in zip(k, merton_put_series(k, T, p)):
            mean, se = mc_estimate(np.maximum(np.exp(kk) - forward, 0.0))
            assert abs(mean - ref) <= 4.0 * se, f"k={kk} T={T}: MC {mean:.6f} series {ref:.6f} ({(mean - ref) / se:+.2f} se)"


def test_series_without_jumps_is_black_and_refuses_a_short_sum():
    k, T = np.linspace(-0.6, 0.4, 6), 2.0
    no_jump = MertonParams(sigma=0.2, lam=0.0, mu_j=-0.3, sigma_j=0.2)
    black = black76_price(1.0, np.exp(k), T, 0.2, 1.0, False)
    assert np.allclose(merton_put_series(k, T, no_jump), black, rtol=1e-12, atol=0.0)
    assert np.max(np.abs(merton_put_prices(k, T, no_jump) - black)) < 1e-12
    assert np.allclose(merton_put_series(k, T, MODERATE, n_max=40), merton_put_series(k, T, MODERATE), rtol=1e-12, atol=0.0)
    with pytest.raises(ValueError, match="Poisson tail"):
        merton_put_series(k, T, MODERATE, n_max=3)
    for pricer in (merton_put_series, merton_put_prices):
        with pytest.raises(ValueError):
            pricer(k, 0.0, MODERATE)


def test_generic_cos_pricer_reproduces_the_heston_prices():
    k = np.linspace(-1.2, 0.5, 9)
    for p in (HESTON, LOW_FELLER):
        for T in (0.5, 1.0, 5.0):

            def cf(u, T=T, p=p):
                return heston_cf(u, T, p)

            ref = put_prices(k, T, p)
            assert np.array_equal(cos_put_prices(cf, k, T, cumulants=cumulants(T, p)), ref)
            assert np.max(np.abs(cos_put_prices(cf, k, T) - ref)) < 1e-12  # c1 from the characteristic function
            assert np.array_equal(cos_otm_prices(cf, k, T, cumulants=cumulants(T, p)), otm_prices(k, T, p))
            assert np.array_equal(cos_implied_vols(cf, k, T, cumulants=cumulants(T, p)), implied_vols(k, T, p), equal_nan=True)
            no_jump = BatesParams(p, lam=0.0, mu_j=-0.3, sigma_j=0.2)
            assert np.array_equal(bates_put_prices(k, T, no_jump), ref)
            assert np.array_equal(bates_implied_vols(k, T, no_jump), implied_vols(k, T, p), equal_nan=True)
    with pytest.raises(ValueError):
        cos_put_prices(lambda u: heston_cf(u, 1.0, HESTON), k, 0.0)


def test_implied_vols_are_flat_without_jumps_and_skewed_by_negative_jumps():
    k = np.linspace(-0.5, 0.4, 10)
    flat = merton_implied_vols(k, 1.0, MertonParams(sigma=0.2, lam=0.0, mu_j=-0.3, sigma_j=0.2))
    assert np.allclose(flat, 0.2, rtol=0.0, atol=1e-10)
    p = MertonParams(sigma=0.15, lam=0.3, mu_j=-0.25, sigma_j=0.10)
    iv = merton_implied_vols(k, 1.0, p)
    assert np.all(np.diff(iv) < 0.0)  # negative mean jump: downward skew
    assert np.all(iv > p.sigma)  # mean-one jumps raise every option price (Jensen)
    assert np.allclose(black76_price(1.0, np.exp(k), 1.0, iv, 1.0, k >= 0.0), merton_otm_prices(k, 1.0, p), rtol=1e-9, atol=1e-14)
    up = merton_implied_vols(k, 1.0, MertonParams(sigma=0.15, lam=0.3, mu_j=0.25, sigma_j=0.10))
    assert np.all(np.diff(up) > 0.0)  # and a positive one an upward skew
    heston_iv, bates_iv = implied_vols(k, 1.0, HESTON), bates_implied_vols(k, 1.0, BATES)
    assert np.all(bates_iv > heston_iv)
    assert bates_iv[0] - bates_iv[-1] > heston_iv[0] - heston_iv[-1]  # the jumps of BATES steepen the Heston skew


@pytest.mark.parametrize("T", [0.5, 1.0, 2.0])
def test_rounding_noise_is_not_inverted_into_an_implied_vol(T):
    """Black at a volatility of 3 %, three ways: the implied vol is 0.03 wherever there is one.
    Far from the money the true price is below the rounding error of the expansion, whose result is then noise of either sign: a positive one must not come back as a vol.
    """
    sigma, k = 0.03, np.linspace(-1.2, 0.8, 201)
    thin = MertonParams(sigma=sigma, lam=0.0, mu_j=0.0, sigma_j=0.0)
    flat_variance = BatesParams(HestonParams(kappa=1.0, theta=sigma**2, xi=0.0, rho=0.0, v0=sigma**2), lam=0.0, mu_j=0.0, sigma_j=0.0)

    def cf(u):
        return merton_cf(u, T, thin)

    variants = (
        (merton_otm_prices(k, T, thin), merton_implied_vols(k, T, thin)),
        (bates_otm_prices(k, T, flat_variance), bates_implied_vols(k, T, flat_variance)),
        (cos_otm_prices(cf, k, T), cos_implied_vols(cf, k, T)),
    )
    for price, iv in variants:
        has_vol = np.isfinite(iv)
        assert np.allclose(iv[has_vol], sigma, rtol=0.0, atol=1e-6)
        assert np.array_equal(has_vol, price >= IMPLIED_VOL_PRICE_FLOOR)
        assert has_vol.sum() >= 10 and np.any((price > 0.0) & ~has_vol)
    exact = series_otm(k, T, thin)[k < 0.0]
    assert np.all(np.isfinite(variants[0][1][k < 0.0][exact >= 10.0 * IMPLIED_VOL_PRICE_FLOOR]))


# Calibrations


def test_merton_calibration_recovers_known_parameters():
    truth = MertonParams(sigma=0.14, lam=0.3, mu_j=-0.25, sigma_j=0.15)
    quotes = synthetic_quotes(lambda k, T: merton_implied_vols(k, T, truth), (0.6, 1.0, 2.0, 4.0), 12)
    cal = calibrate_merton(quotes, t_min=0.5, t_max=6.0)
    assert cal.success
    assert cal.rmse_vol_points < 1e-6
    assert np.allclose(cal.params.to_array(), truth.to_array(), rtol=1e-5, atol=1e-6)
    assert len(cal.per_expiry) == 4 and cal.n_quotes == quotes.n and cal.t_range == (0.5, 6.0)
    assert cal.at_bounds == [] and cal.bounds == {name: [lo, hi] for name, lo, hi in zip(MERTON_NAMES, MERTON_LOWER, MERTON_UPPER)}
    assert len(cal.starts) == len(default_merton_starts(quotes)) == 3
    assert all(s["success"] and s["objective"] < 1e-12 for s in cal.starts)
    assert cal.pricing_check["max_abs_price_difference"] < 1e-10
    d = cal.to_dict()
    assert {"params", "jump_compensator", "jump_variance", "total_variance", "rmse_vol_points", "per_expiry", "n_quotes", "expiry_range_years", "objective", "bounds", "at_bounds", "pricing_check", "starts"} <= set(d)
    json.dumps(d, allow_nan=False)
    # the errors rebuilt from the fitted parameters are those of the calibration
    smile = model_implied_vols("merton", cal.params, quotes, 0.5, 6.0)
    rebuilt = bucket_rmse(smile.model_iv, smile.T, smile.k, smile.iv)
    assert rebuilt["overall"]["rmse_vol_points"] == cal.rmse_vol_points
    assert rebuilt["per_expiry"] == d["per_expiry"]


def test_merton_calibration_reports_a_binding_bound():
    truth = MertonParams(sigma=0.14, lam=0.3, mu_j=-0.25, sigma_j=0.15)
    quotes = synthetic_quotes(lambda k, T: merton_implied_vols(k, T, truth), (0.6, 1.5, 4.0), 9)
    upper = MERTON_UPPER.copy()
    upper[MERTON_NAMES.index("lam")] = 0.2  # below the true intensity
    start = MertonParams(sigma=0.15, lam=0.1, mu_j=-0.3, sigma_j=0.2)
    cal = calibrate_merton(quotes, starts=[start], bounds=(MERTON_LOWER, upper))
    assert cal.at_bounds == ["lam (upper)"] and cal.bounds["lam"] == [0.0, 0.2]
    assert cal.params.lam == pytest.approx(0.2, abs=1e-6)
    assert cal.rmse_vol_points > 1e-3
    assert cal.starts[0]["start"] == start.to_dict() and len(cal.starts) == 1
    assert cal.cost == pytest.approx(objective(quotes, lambda k, T: merton_otm_prices(k, T, cal.params)), rel=1e-10)
    assert cal.cost < objective(quotes, lambda k, T: merton_otm_prices(k, T, start))
    for bad in ((MERTON_LOWER[:3], MERTON_UPPER), (MERTON_UPPER, MERTON_LOWER)):
        with pytest.raises(ValueError, match="bounds"):
            calibrate_merton(quotes, bounds=bad)


def test_a_box_that_is_infinite_or_admits_invalid_parameters_is_refused_before_any_start_runs(monkeypatch):
    """A caller's box is finite and holds valid parameters only, edges included; the default boxes do.
    An infinite side has no width for `at_bounds` to be relative to and cannot be reported in strict JSON; an invalid corner would make the residual raise in the middle of a start, after the earlier starts were paid for.
    """
    quotes = synthetic_quotes(lambda k, T: bates_implied_vols(k, T, BATES), (0.5, 1.5, 4.0), 9)
    start = MertonParams(sigma=0.15, lam=0.2, mu_j=-0.2, sigma_j=0.2)

    def box(lower, upper, names, side, **edits):
        lo, hi = lower.copy(), upper.copy()
        for name, value in edits.items():
            (lo if side == "lower" else hi)[names.index(name)] = value
        return lo, hi

    explicit = calibrate_merton(quotes, starts=[start], bounds=(MERTON_LOWER, MERTON_UPPER))  # the default box, given by the caller
    assert explicit.to_dict() == calibrate_merton(quotes, starts=[start]).to_dict()
    for corner in (MERTON_LOWER, MERTON_UPPER):
        assert np.array_equal(MertonParams.from_array(corner).to_array(), corner)
    for corner in (BATES_LOWER, BATES_UPPER):
        assert np.array_equal(BatesParams.from_array(corner).to_array(), corner)

    def optimiser_ran(*args, **kwargs):
        pytest.fail("the optimiser ran on a box that should have been refused")

    monkeypatch.setattr(jumps, "least_squares", optimiser_ran)
    merton_cases = (
        ("upper", {"sigma": np.inf, "lam": np.inf}, "finite"),
        ("lower", {"mu_j": -np.inf}, "finite"),
        ("lower", {"sigma": -0.05}, "valid parameters"),  # a negative volatility inside the box
        ("lower", {"sigma": 0.0}, "valid parameters"),  # sigma = 0 on its edge
        ("lower", {"lam": -0.1}, "valid parameters"),
    )
    for side, edits, message in merton_cases:
        with pytest.raises(ValueError, match=message):
            calibrate_merton(quotes, starts=[start], bounds=box(MERTON_LOWER, MERTON_UPPER, MERTON_NAMES, side, **edits))
    bates_cases = (
        ("upper", {"lam": np.inf}, "finite"),
        ("upper", {"rho": 1.0}, "valid parameters"),  # rho = 1 on its edge
        ("lower", {"kappa": 0.0}, "valid parameters"),
        ("lower", {"sigma_j": -0.01}, "valid parameters"),
    )
    for side, edits, message in bates_cases:
        with pytest.raises(ValueError, match=message):
            calibrate_bates(quotes, starts=[BATES], bounds=box(BATES_LOWER, BATES_UPPER, BATES_NAMES, side, **edits))


def test_merton_multi_start_keeps_the_cheapest_run_with_its_own_flags(monkeypatch):
    """Starts cut after three evaluations end at three different costs: the result is the cheapest run, flags included."""
    truth = MertonParams(sigma=0.14, lam=0.3, mu_j=-0.25, sigma_j=0.15)
    quotes = synthetic_quotes(lambda k, T: merton_implied_vols(k, T, truth), (0.6, 1.5, 4.0), 9)
    monkeypatch.setattr(jumps, "MAX_NFEV", 3)
    far, near, off = MertonParams(0.30, 0.9, -0.05, 0.40), MertonParams(0.141, 0.31, -0.24, 0.15), MertonParams(0.20, 0.6, -0.5, 0.05)
    cal = calibrate_merton(quotes, starts=[far, near, off])
    costs = [row["objective"] for row in cal.starts]
    assert costs[0] > costs[2] > costs[1] > 0.0
    assert cal.cost == costs[1] and cal.params.to_dict() == cal.starts[1]["result"]
    assert [row["start"] for row in cal.starts] == [s.to_dict() for s in (far, near, off)]
    for row in cal.starts:  # the objective of a row is the stated one at the parameters of that row
        p = MertonParams.from_dict(row["result"])
        assert row["objective"] == pytest.approx(objective(quotes, lambda k, T, p=p: merton_otm_prices(k, T, p)), rel=1e-10)
    assert [(row["nfev"], row["success"]) for row in cal.starts] == [(3, False)] * 3
    assert cal.success is False and cal.message == scipy_cut_message()
    # a start already at the optimum converges at once beside a start that is cut: the flags are those of the run that is kept
    mixed = calibrate_merton(quotes, starts=[far, truth])
    assert [row["success"] for row in mixed.starts] == [False, True]
    assert mixed.success is True and mixed.message != cal.message and mixed.params.to_dict() == mixed.starts[1]["result"]


def test_bates_multi_start_keeps_the_cheapest_run_inside_the_callers_box(monkeypatch):
    quotes = synthetic_quotes(lambda k, T: bates_implied_vols(k, T, BATES), (0.5, 1.5, 4.0), 9)
    monkeypatch.setattr(jumps, "MAX_NFEV", 3)
    far = BatesParams(HestonParams(kappa=4.0, theta=0.09, xi=1.2, rho=-0.2, v0=0.08), lam=0.8, mu_j=-0.05, sigma_j=0.3)
    near = BatesParams(HestonParams(kappa=1.45, theta=0.041, xi=0.5, rho=-0.6, v0=0.03), lam=0.3, mu_j=-0.2, sigma_j=0.12)
    off = BatesParams(HestonParams(kappa=0.3, theta=0.02, xi=0.2, rho=-0.9, v0=0.02), lam=0.05, mu_j=-0.6, sigma_j=0.05)
    upper = BATES_UPPER.copy()
    upper[BATES_NAMES.index("lam")] = 0.4
    cal = calibrate_bates(quotes, starts=[far, near, off], bounds=(BATES_LOWER, upper))
    costs = [row["objective"] for row in cal.starts]
    assert costs[0] > costs[2] > costs[1] > 0.0
    assert cal.cost == costs[1] and cal.params.to_dict() == cal.starts[1]["result"]
    assert [row["start"] for row in cal.starts] == [s.to_dict() for s in (far, near, off)]
    for row in cal.starts:
        p = BatesParams.from_dict(row["result"])
        assert row["objective"] == pytest.approx(objective(quotes, lambda k, T, p=p: bates_otm_prices(k, T, p)), rel=1e-10)
    assert [(row["nfev"], row["success"]) for row in cal.starts] == [(3, False)] * 3
    assert cal.success is False and cal.message == scipy_cut_message()
    # the caller's box is the one reported and the one the runs stay in
    assert cal.bounds == {name: [lo, hi] for name, lo, hi in zip(BATES_NAMES, BATES_LOWER, upper)}
    assert all(row["result"]["lam"] <= 0.4 for row in cal.starts)
    mixed = calibrate_bates(quotes, starts=[far, BATES], bounds=(BATES_LOWER, upper))
    assert [row["success"] for row in mixed.starts] == [False, True]
    assert mixed.success is True and mixed.message != cal.message and mixed.params.to_dict() == mixed.starts[1]["result"]


def test_merton_pricing_check_is_the_largest_gap_to_the_series_over_the_expiries():
    """Quotes with a three-month expiry, where the default expansion is visibly off: the check reports that gap."""
    quotes = synthetic_quotes(lambda k, T: otm_vols(series_otm(k, T, FAT_LEFT), k, T), (0.25, 1.0, 3.0), 9)
    cal = calibrate_merton(quotes, t_min=0.2, starts=[FAT_LEFT])
    gaps, vol_gaps = gaps_to_reference(quotes, lambda k, T: merton_otm_prices(k, T, cal.params), lambda k, T: series_otm(k, T, cal.params))
    assert gaps[0] > 100.0 * gaps[1] and gaps[1] > gaps[2]
    assert vol_gaps[0] > 100.0 * vol_gaps[1] and vol_gaps[1] > vol_gaps[2]
    check = cal.pricing_check
    assert check["reference"] == "Poisson-weighted Black series"
    assert check["max_abs_price_difference"] == pytest.approx(max(gaps), rel=1e-9)
    assert check["max_abs_implied_vol_difference_vol_points"] == pytest.approx(max(vol_gaps), rel=1e-6)


def test_bates_pricing_check_is_the_largest_gap_to_the_refined_expansion_over_the_expiries():
    quotes = synthetic_quotes(lambda k, T: bates_implied_vols(k, T, BATES_HARD), (0.6, 2.0, 5.0), 9)
    cal = calibrate_bates(quotes, starts=[BATES_HARD])
    refined = (4 * N_COS, 2.0 * L_COS)  # four times the terms on twice the width
    gaps, vol_gaps = gaps_to_reference(quotes, lambda k, T: bates_otm_prices(k, T, cal.params), lambda k, T: bates_otm_prices(k, T, cal.params, *refined))
    assert gaps[2] > gaps[1] > gaps[0] > 0.0 and gaps[2] > 2.0 * gaps[0]
    assert vol_gaps[2] > vol_gaps[1] > vol_gaps[0] > 0.0
    check = cal.pricing_check
    assert check["reference"] == f"COS expansion with {refined[0]} terms and width {refined[1]:g}"
    assert check["max_abs_price_difference"] == pytest.approx(max(gaps), rel=1e-9)
    assert check["max_abs_implied_vol_difference_vol_points"] == pytest.approx(max(vol_gaps), rel=1e-6)


def test_windows_select_the_quotes_and_the_default_starts(monkeypatch):
    truth = MertonParams(sigma=0.14, lam=0.3, mu_j=-0.25, sigma_j=0.15)
    quotes = synthetic_quotes(lambda k, T: merton_implied_vols(k, T, truth), (0.3, 1.0, 2.0, 7.0), 7)
    window = (0.2, 2.5)
    cal = calibrate_merton(quotes, *window, starts=[truth])
    assert [row["T"] for row in cal.per_expiry] == [0.3, 1.0, 2.0] and cal.n_quotes == 21 and cal.t_range == window
    skew = synthetic_quotes(lambda k, T: 0.2 - 0.1 * k + 0.02 * T, (0.3, 1.0, 2.0, 7.0), 7)
    narrow, wide = flat_vol_fit(skew, *window), flat_vol_fit(skew, 0.2, 8.0)
    assert [row["T"] for row in narrow.per_expiry] == [0.3, 1.0, 2.0] and narrow.n_quotes == 21 and narrow.t_range == window
    assert wide.n_quotes == 28 and narrow.sigma != wide.sigma
    # the default starts are built on the selected expiries: with a cut at the first evaluation the rows show them as they are
    merton_starts, bates_starts = default_merton_starts(quotes, *window), default_bates_starts(quotes, *window)
    assert merton_starts != default_merton_starts(quotes) and bates_starts != default_bates_starts(quotes)  # the shortest selected expiry differs
    monkeypatch.setattr(jumps, "MAX_NFEV", 1)
    assert [row["start"] for row in calibrate_merton(quotes, *window).starts] == [s.to_dict() for s in merton_starts]
    bates = calibrate_bates(quotes, *window)
    assert [row["start"] for row in bates.starts] == [s.to_dict() for s in bates_starts]
    assert [row["T"] for row in bates.per_expiry] == [0.3, 1.0, 2.0] and bates.n_quotes == 21


def test_quotes_out_of_reach_of_the_model_are_counted_and_left_without_a_vol():
    """A box that keeps the model far below a 20 % smile: at the far strikes its price is rounding noise, not a vol error."""
    quotes = synthetic_quotes(lambda k, T: np.full(k.size, 0.2), (0.6, 1.5), 9)
    lower, upper = MERTON_LOWER.copy(), MERTON_UPPER.copy()
    upper[MERTON_NAMES.index("sigma")] = 0.04  # a fifth of the quoted volatility at most
    lower[MERTON_NAMES.index("mu_j")], upper[MERTON_NAMES.index("sigma_j")] = -1e-3, 1e-3
    cal = calibrate_merton(quotes, starts=[MertonParams(sigma=0.035, lam=0.5, mu_j=-5e-4, sigma_j=5e-4)], bounds=(lower, upper))
    assert cal.success and "sigma (upper)" in cal.at_bounds
    expected_rows, errors = [], []
    for T in quotes.expiries:
        k = quotes.k[quotes.T == T]
        exact = series_otm(k, float(T), cal.params)
        assert not np.any((exact > 1e-14) & (exact < 1e-10))  # no price near the floor: what has a vol does not depend on rounding
        priced = exact >= IMPLIED_VOL_PRICE_FLOOR
        assert 0 < priced.sum() < k.size
        expected_rows.append((float(T), int(k.size), int((~priced).sum())))
        errors.append(100.0 * (otm_vols(exact[priced], k[priced], float(T)) - 0.2))
        assert np.array_equal(np.isfinite(merton_implied_vols(k, float(T), cal.params)), priced)
    assert [(row["T"], row["n_quotes"], row["n_no_implied_vol"]) for row in cal.per_expiry] == expected_rows
    assert cal.n_quotes == quotes.n
    assert cal.rmse_vol_points == pytest.approx(float(np.sqrt(np.mean(np.concatenate(errors) ** 2))), rel=1e-6)
    # prices that agree to rounding give no vol gap: the gap is read where both prices have a vol
    assert cal.pricing_check["max_abs_price_difference"] < 1e-12 and cal.pricing_check["max_abs_implied_vol_difference_vol_points"] < 1e-3
    smile = model_implied_vols("merton", cal.params, quotes)
    overall = bucket_rmse(smile.model_iv, smile.T, smile.k, smile.iv)["overall"]
    assert (overall["n_quotes"], overall["n_no_implied_vol"]) == (quotes.n, sum(row[2] for row in expected_rows))
    assert overall["rmse_vol_points"] == cal.rmse_vol_points
    json.dumps(cal.to_dict(), allow_nan=False)


def test_at_bounds_tolerance_is_relative_to_the_width_of_each_range():
    lower, upper = np.array([0.0, 0.0]), np.array([1e-3, 100.0])
    # 5 % of a narrow range from its lower bound: inside; 0.005 % of a wide one: on the bound
    assert jumps._at_bounds(np.array([5e-5, 5e-3]), lower, upper, ("narrow", "wide")) == ["wide (lower)"]
    assert jumps._at_bounds(np.array([1e-3 - 5e-5, 100.0 - 5e-3]), lower, upper, ("narrow", "wide")) == ["wide (upper)"]


def test_bates_calibration_recovers_known_parameters():
    quotes = synthetic_quotes(lambda k, T: bates_implied_vols(k, T, BATES), (0.15, 0.5, 1.5, 4.0), 11)
    start = BatesParams(HestonParams(kappa=1.2, theta=0.045, xi=0.4, rho=-0.5, v0=0.035), lam=0.2, mu_j=-0.15, sigma_j=0.15)
    cal = calibrate_bates(quotes, t_min=0.1, t_max=6.0, starts=[start])
    assert cal.success
    assert cal.rmse_vol_points < 1e-6
    assert np.allclose(cal.params.to_array(), BATES.to_array(), rtol=1e-4, atol=1e-5)
    assert len(cal.per_expiry) == 4 and cal.n_quotes == quotes.n and cal.at_bounds == []
    assert cal.bounds == {name: [lo, hi] for name, lo, hi in zip(BATES_NAMES, BATES_LOWER, BATES_UPPER)}
    assert cal.pricing_check["max_abs_price_difference"] < 1e-9  # against the refined expansion at the optimum
    d = cal.to_dict()
    assert {"params", "feller_ratio", "normalised_xi", "jump_compensator", "jump_variance", "rmse_vol_points", "per_expiry", "bounds", "at_bounds", "pricing_check", "starts"} <= set(d)
    assert tuple(d["params"]) == BATES_NAMES
    json.dumps(d, allow_nan=False)
    smile = model_implied_vols("bates", cal.params, quotes, 0.1, 6.0)
    assert bucket_rmse(smile.model_iv, smile.T, smile.k, smile.iv)["overall"]["rmse_vol_points"] == cal.rmse_vol_points


def test_bates_calibration_of_heston_quotes_finds_no_jump():
    """Bates nests Heston on the edge of its box (lam = 0, or jumps of size zero): the fit goes there and says so."""
    quotes = synthetic_quotes(lambda k, T: implied_vols(k, T, HESTON), (0.6, 1.0, 2.0, 4.0), 11)
    start = BatesParams(HestonParams(kappa=1.2, theta=0.045, xi=0.4, rho=-0.5, v0=0.035), lam=0.1, mu_j=-0.1, sigma_j=0.1)
    cal = calibrate_bates(quotes, starts=[start])
    assert cal.success and cal.cost < 1e-12 and cal.rmse_vol_points < 1e-6
    assert cal.params.jump_variance < 1e-8
    assert np.allclose(cal.params.heston.to_array(), HESTON.to_array(), rtol=1e-5, atol=1e-6)
    assert cal.at_bounds and all(name.split()[0] in ("lam", "mu_j", "sigma_j") for name in cal.at_bounds)


def test_default_bates_starts_hold_the_heston_starts_with_small_jumps():
    quotes = synthetic_quotes(lambda k, T: implied_vols(k, T, HESTON), (0.6, 2.0), 7)
    starts = default_bates_starts(quotes)
    assert [s.heston for s in starts[:3]] == heston_default_starts(quotes)
    assert all(s.lam > 0.0 and s.jump_variance < 0.1 * s.heston.theta for s in starts[:3])  # small jumps
    assert len(starts) == 4 and starts[3].jump_variance > starts[0].jump_variance
    assert all(np.all(s.to_array() > BATES_LOWER) and np.all(s.to_array() < BATES_UPPER) for s in starts)
    assert all(np.all(s.to_array() > MERTON_LOWER) and np.all(s.to_array() < MERTON_UPPER) for s in default_merton_starts(quotes))


def test_calibrations_reject_an_empty_window():
    q = VolQuotes(T=np.array([0.1]), K=np.array([6000.0]), k=np.array([0.0]), iv=np.array([0.2]), price=np.array([1.0]), is_call=np.array([True]))
    for fit in (calibrate_merton, calibrate_bates, flat_vol_fit):
        with pytest.raises(ValueError):
            fit(q)
    with pytest.raises(ValueError):
        model_implied_vols("bs_flat", 0.2, q)


def test_flat_vol_fit_on_a_flat_and_on_a_skewed_smile():
    flat = flat_vol_fit(synthetic_quotes(lambda k, T: np.full(k.size, 0.2), (0.6, 1.0, 3.0), 9))
    assert isinstance(flat, FlatVolFit) and flat.success
    assert flat.sigma == pytest.approx(0.2, abs=1e-10) and flat.rmse_vol_points < 1e-8 and flat.cost < 1e-20
    assert flat.mean_quote_vol == pytest.approx(0.2, rel=1e-14) and flat.rmse_vol_points_at_mean_quote_vol < 1e-12

    quotes = synthetic_quotes(lambda k, T: 0.2 - 0.1 * k, (0.6, 1.0, 3.0), 9)
    fit = flat_vol_fit(quotes)
    assert fit.success and fit.n_quotes == quotes.n and len(fit.per_expiry) == 3
    assert quotes.iv.min() < fit.sigma < quotes.iv.max()
    for other in (fit.sigma - 0.005, fit.sigma + 0.005, fit.mean_quote_vol):
        assert fit.cost < objective(quotes, lambda k, T, s=other: black76_price(1.0, np.exp(k), T, s, 1.0, k >= 0.0))
    assert fit.cost == pytest.approx(objective(quotes, lambda k, T: black76_price(1.0, np.exp(k), T, fit.sigma, 1.0, k >= 0.0)), rel=1e-12)
    assert fit.rmse_vol_points == pytest.approx(100.0 * np.sqrt(np.mean((fit.sigma - quotes.iv) ** 2)), rel=1e-12)
    # the mean quote vol has the smallest RMSE; the objective penalises a far strike priced too high more than one priced too low
    assert fit.mean_quote_vol == pytest.approx(quotes.iv.mean(), rel=1e-14)
    assert fit.rmse_vol_points_at_mean_quote_vol == pytest.approx(100.0 * quotes.iv.std(), rel=1e-12)
    assert fit.sigma < fit.mean_quote_vol and fit.rmse_vol_points > fit.rmse_vol_points_at_mean_quote_vol
    d = fit.to_dict()
    assert d["params"] == {"sigma": fit.sigma} and {"rmse_vol_points", "mean_quote_vol", "rmse_vol_points_at_mean_quote_vol", "per_expiry", "objective"} <= set(d)
    json.dumps(d, allow_nan=False)


# Fit quality by moneyness


def test_bucket_rmse_on_a_hand_made_example():
    T = np.array([1.0, 1.0, 1.0, 1.0, 2.0, 2.0])
    k = np.array([-0.7, -0.3, 0.0, 0.3, -0.5, 0.1])
    iv = np.array([0.30, 0.25, 0.20, 0.18, 0.28, 0.19])
    model = iv + np.array([0.01, -0.02, 0.0, 0.03, 0.01, np.nan])
    out = bucket_rmse(model, T, k, iv)
    assert out["edges"] == list(MONEYNESS_EDGES) and [b["name"] for b in out["buckets"]] == list(MONEYNESS_BUCKETS)
    deep, left, centre, right = out["buckets"]
    assert (deep["k_min"], deep["k_max"], right["k_min"], right["k_max"]) == (None, -0.5, 0.1, None)
    assert [b["n_quotes"] for b in out["buckets"]] == [1, 2, 1, 2]
    assert [b["n_no_implied_vol"] for b in out["buckets"]] == [0, 0, 0, 1]
    assert deep["rmse_vol_points"] == pytest.approx(1.0) and deep["mean_error_vol_points"] == pytest.approx(1.0)
    assert left["rmse_vol_points"] == pytest.approx(np.sqrt(2.5)) and left["mean_error_vol_points"] == pytest.approx(-0.5) and left["max_abs_error_vol_points"] == pytest.approx(2.0)
    assert centre["rmse_vol_points"] == pytest.approx(0.0, abs=1e-12)
    assert right["rmse_vol_points"] == pytest.approx(3.0)
    assert out["overall"]["n_quotes"] == 6 and out["overall"]["n_no_implied_vol"] == 1
    assert out["overall"]["rmse_vol_points"] == pytest.approx(np.sqrt(3.0))
    assert [(r["T"], r["n_quotes"], r["n_no_implied_vol"]) for r in out["per_expiry"]] == [(1.0, 4, 0), (2.0, 2, 1)]
    assert out["per_expiry"][0]["rmse_vol_points"] == pytest.approx(np.sqrt(3.5)) and out["per_expiry"][1]["rmse_vol_points"] == pytest.approx(1.0)
    assert sum(b["n_quotes"] for b in out["buckets"]) == sum(r["n_quotes"] for r in out["per_expiry"]) == out["overall"]["n_quotes"]

    custom = bucket_rmse(model, T, k, iv, edges=(0.0, 5.0))  # no quote at k >= 5: the last bucket is empty
    assert [b["name"] for b in custom["buckets"]] == ["bucket_0", "bucket_1", "bucket_2"]
    assert [b["n_quotes"] for b in custom["buckets"]] == [3, 3, 0]
    assert custom["buckets"][2]["rmse_vol_points"] is None and custom["buckets"][2]["mean_error_vol_points"] is None
    named = bucket_rmse(model, T, k, iv, edges=(0.0,), names=("puts", "calls"))
    assert [(b["name"], b["n_quotes"]) for b in named["buckets"]] == [("puts", 3), ("calls", 3)]
    all_failed = bucket_rmse(np.full(6, np.nan), T, k, iv)
    assert all_failed["overall"]["rmse_vol_points"] is None and all_failed["overall"]["n_no_implied_vol"] == 6
    for result in (out, custom, all_failed):
        json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError):
        bucket_rmse(model[:5], T, k, iv)
    with pytest.raises(ValueError):
        bucket_rmse(model, T, k, iv, edges=(0.1, -0.1))
    with pytest.raises(ValueError):
        bucket_rmse(model, T, k, iv, names=("a", "b"))


def test_model_implied_vols_for_the_four_kinds():
    truth = MertonParams(sigma=0.14, lam=0.3, mu_j=-0.25, sigma_j=0.15)
    quotes = synthetic_quotes(lambda k, T: merton_implied_vols(k, T, truth), (0.3, 1.0, 2.0), 7)
    inside = quotes.T >= 0.5
    flat = model_implied_vols("bs_flat", 0.2, quotes)
    assert np.array_equal(flat.T, quotes.T[inside]) and np.array_equal(flat.k, quotes.k[inside]) and np.array_equal(flat.iv, quotes.iv[inside])
    assert np.array_equal(flat.model_iv, np.full(14, 0.2))
    fit = flat_vol_fit(quotes)
    assert np.array_equal(model_implied_vols("bs_flat", fit, quotes).model_iv, np.full(14, fit.sigma))
    assert model_implied_vols("bs_flat", 0.2, quotes, 0.1, 6.0).T.size == quotes.n

    merton = model_implied_vols("merton", truth, quotes)
    assert np.allclose(merton.model_iv, merton.iv, rtol=0.0, atol=1e-12)
    heston = model_implied_vols("heston", HESTON, quotes)
    expected = np.concatenate([implied_vols(quotes.k[quotes.T == T], T, HESTON) for T in (1.0, 2.0)])
    assert np.array_equal(heston.model_iv, expected)
    overall = bucket_rmse(heston.model_iv, heston.T, heston.k, heston.iv)["overall"]["rmse_vol_points"]
    assert overall == float(np.sqrt(np.nanmean((100.0 * (expected - quotes.iv[inside])) ** 2)))
    bates = model_implied_vols("bates", BatesParams(HESTON, lam=0.0, mu_j=-0.3, sigma_j=0.2), quotes)
    assert np.array_equal(bates.model_iv, heston.model_iv)
    assert np.all(model_implied_vols("bates", BATES, quotes).model_iv > heston.model_iv)

    with pytest.raises(ValueError, match="unknown model kind"):
        model_implied_vols("sabr", truth, quotes)
    with pytest.raises(ValueError):
        model_implied_vols("bs_flat", 0.0, quotes)
    for kind, wrong in (("bs_flat", truth), ("merton", HESTON), ("heston", truth), ("bates", HESTON)):
        with pytest.raises(TypeError):
            model_implied_vols(kind, wrong, quotes)
    assert np.array_equal(model_implied_vols("bs_flat", np.float32(0.25), quotes).model_iv, np.full(14, 0.25))


# Eurex quotes


@pytest.fixture(scope="module")
def eurex_quotes() -> VolQuotes:
    """Quotes of the 2026-10-23 snapshot; the test is skipped when the file is absent, unreadable or without quotes."""
    if not MARKET_FILE.exists():
        pytest.skip(f"{MARKET_FILE.name} is absent")
    try:
        market = load_market(MARKET_FILE)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        pytest.skip(f"{MARKET_FILE.name} does not load: {exc}")
    if market.quotes is None:
        pytest.skip(f"{MARKET_FILE.name} is a compact record without quotes")
    return market.quotes


def test_merton_fit_of_the_eurex_quotes_converges_and_beats_the_flat_fit(eurex_quotes):
    """One start (the rare-large-jump one) on the default window; orderings only, no fitted value is asserted."""
    flat = flat_vol_fit(eurex_quotes)
    cal = calibrate_merton(eurex_quotes, starts=[default_merton_starts(eurex_quotes)[-1]])
    assert flat.success and cal.success
    assert cal.n_quotes == flat.n_quotes > 0 and len(cal.per_expiry) == len(flat.per_expiry)
    assert cal.cost < flat.cost
    assert cal.rmse_vol_points <= flat.rmse_vol_points
    assert cal.rmse_vol_points <= flat.rmse_vol_points_at_mean_quote_vol
    assert cal.pricing_check["max_abs_price_difference"] < 1e-6
    assert np.all(cal.params.to_array() >= MERTON_LOWER) and np.all(cal.params.to_array() <= MERTON_UPPER)
    smile = model_implied_vols("merton", cal.params, eurex_quotes)
    by_bucket = bucket_rmse(smile.model_iv, smile.T, smile.k, smile.iv)
    assert by_bucket["overall"]["rmse_vol_points"] == cal.rmse_vol_points
    assert sum(b["n_quotes"] for b in by_bucket["buckets"]) == cal.n_quotes
    json.dumps(cal.to_dict(), allow_nan=False)
