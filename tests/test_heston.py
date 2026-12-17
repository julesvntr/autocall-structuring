"""Tests of the Heston characteristic function, the COS pricer and the calibration (`autocall.market.heston`)."""

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import ncx2

from autocall.market.heston import (
    HestonParams,
    calibrate_heston,
    call_prices,
    cumulants,
    heston_cf,
    implied_vols,
    otm_prices,
    put_prices,
)
from autocall.market.implied import VolQuotes, black76_price
from autocall.mc import black_call
from autocall.mc.slv import simulate_heston
from autocall.product import mc_estimate

CALIBRATED_LIKE = HestonParams(kappa=1.2, theta=0.053, xi=0.76, rho=-0.7, v0=0.045)  # close to the Eurex fit (Feller ratio 0.22)
MODERATE = HestonParams(kappa=2.0, theta=0.035, xi=0.55, rho=-0.75, v0=0.025)
# Heston fit of the 2026-10-23 Eurex surface, Feller ratio 0.2205
HESTON_EUREX = HestonParams(kappa=1.2002939388593072, theta=0.05315072799733683, xi=0.7606637230843962, rho=-0.6981864818747872, v0=0.04458021214076957)
CF_SEEDS = (20261101, 20261102, 20261103, 20261104, 20261105)
CF_PATHS = 1_000_000
CF_DATES = (1.0, 2.0)
CF_STRIKES = (0.8, 0.9, 1.0, 1.1, 1.2)


def lewis_put(k: float, T: float, p: HestonParams) -> float:
    """Undiscounted put per unit of forward by the Lewis (2001) formula, adaptive quadrature (independent of COS)."""

    def f(u):
        return (np.exp(-1j * u * k) * heston_cf(np.array([u - 0.5j]), T, p)[0]).real / (u * u + 0.25)

    integral, _ = integrate.quad(f, 0.0, np.inf, limit=5000, epsabs=1e-15, epsrel=1e-13)
    call = 1.0 - np.exp(0.5 * k) / np.pi * integral
    return call - 1.0 + np.exp(k)


def test_params_validation_and_feller_ratio():
    p = HestonParams(kappa=2.0, theta=0.04, xi=0.4, rho=-0.5, v0=0.03)
    assert p.feller_ratio == pytest.approx(2 * 2.0 * 0.04 / 0.16)
    assert p.normalised_xi == pytest.approx(0.4 / 0.2)
    assert HestonParams.from_array(p.to_array()) == p
    with pytest.raises(ValueError):
        HestonParams(kappa=1.0, theta=0.04, xi=0.4, rho=-1.0, v0=0.03)
    with pytest.raises(ValueError):
        HestonParams(kappa=-1.0, theta=0.04, xi=0.4, rho=0.0, v0=0.03)


@pytest.mark.parametrize("p", [CALIBRATED_LIKE, MODERATE])
@pytest.mark.parametrize("T", [0.5, 1.0, 5.0])
def test_characteristic_function_is_a_martingale_cf(p, T):
    phi = heston_cf(np.array([0.0, -1j]), T, p)
    assert phi[0] == pytest.approx(1.0, abs=1e-14)
    assert phi[1] == pytest.approx(1.0, abs=1e-12)
    u = np.linspace(0.0, 200.0, 401)
    assert np.all(np.abs(heston_cf(u, T, p)) <= 1.0 + 1e-12)
    c1, c2 = cumulants(T, p)
    assert c1 == pytest.approx(-0.5 * float(p.integrated_variance(T)))
    assert c2 > 0.0


@pytest.mark.parametrize("p", [CALIBRATED_LIKE, MODERATE])
@pytest.mark.parametrize("T", [0.5, 1.0, 5.0])
def test_cos_prices_match_lewis_quadrature(p, T):
    k = np.array([-1.2, -0.6, -0.2, 0.0, 0.2, 0.5])
    cos = put_prices(k, T, p)
    ref = np.array([lewis_put(kk, T, p) for kk in k])
    assert np.max(np.abs(cos - ref)) < 1e-8
    otm = otm_prices(k, T, p)
    assert np.allclose(otm, np.where(k < 0, ref, ref + 1.0 - np.exp(k)), atol=1e-8, rtol=0.0)


def test_reduces_to_black_as_vol_of_vol_vanishes():
    T = 2.0
    K = np.exp(np.linspace(-1.0, 0.6, 9))
    errors = []
    for xi in (1e-2, 1e-4, 1e-6, 0.0):
        p = HestonParams(kappa=1.2, theta=0.04, xi=xi, rho=-0.7, v0=0.025)
        sigma = np.sqrt(float(p.integrated_variance(T)) / T)
        errors.append(np.max(np.abs(call_prices(1.0, K, T, p) - black_call(1.0, K, T, sigma))))
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 1e-7
    assert errors[3] < 1e-12


def test_implied_vols_round_trip_and_skew():
    k = np.linspace(-0.5, 0.3, 9)
    iv = implied_vols(k, 1.0, CALIBRATED_LIKE)
    prices = black76_price(1.0, np.exp(k), 1.0, iv, 1.0, k >= 0.0)
    assert np.allclose(prices, otm_prices(k, 1.0, CALIBRATED_LIKE), rtol=1e-9, atol=1e-14)
    assert np.all(np.diff(iv[:5]) < 0.0)  # rho < 0: downward-sloping smile on the put side


def _cf_vs_mc(p: HestonParams, n_paths: int, seed: int, scheme: str, steps_per_year: int = 252) -> list[dict]:
    """Calls on the forward (F flat) at T in CF_DATES and K in CF_STRIKES: Monte Carlo against the COS price."""
    spot = 100.0

    def fwd(T):
        return np.full_like(np.asarray(T, dtype=float), spot)

    perf = simulate_heston(p, fwd, spot, np.array(CF_DATES), n_paths=n_paths, steps_per_year=steps_per_year, seed=seed, scheme=scheme)
    rows = []
    for i, T in enumerate(CF_DATES):
        ref = call_prices(1.0, np.array(CF_STRIKES), T, p)
        for j, strike in enumerate(CF_STRIKES):
            mean, se = mc_estimate(np.maximum(perf[:, i] - strike, 0.0), antithetic=True)
            rows.append({"T": T, "K": strike, "mc": mean, "se": se, "cf": float(ref[j]), "z": (mean - float(ref[j])) / se})
    return rows


def _pooled(runs: list[list[dict]]) -> list[dict]:
    """Per point: the z of the average over the seeds (independent runs of equal size)."""
    out = []
    for j, row in enumerate(runs[0]):
        means = [r[j]["mc"] for r in runs]
        se = float(np.sqrt(sum(r[j]["se"] ** 2 for r in runs))) / len(runs)
        out.append({"T": row["T"], "K": row["K"], "z": (float(np.mean(means)) - row["cf"]) / se})
    return out


def test_cf_prices_match_heston_qe_monte_carlo_at_one_million_paths_on_five_seeds(record_property):
    """Andersen QE-M against the COS prices on the Feller-0.22 fit of the Eurex surface: 1,000,000 antithetic paths, 252 steps a year, 5 seeds, calls at T in {1, 2}, K / F in {0.8, ..., 1.2}.
    Every per-seed |z| <= 3 and every pooled |z| <= 2; full-truncation Euler on the same seeds is reported only (its z are all positive, up to 2.61).
    """
    qe = [_cf_vs_mc(HESTON_EUREX, CF_PATHS, s, "qe") for s in CF_SEEDS]
    ft = [_cf_vs_mc(HESTON_EUREX, CF_PATHS, s, "full_truncation") for s in CF_SEEDS]
    qe_pooled, ft_pooled = _pooled(qe), _pooled(ft)
    report = {
        "qe_z_by_seed": [[round(r["z"], 2) for r in run] for run in qe],
        "qe_pooled_z": [round(r["z"], 2) for r in qe_pooled],
        "full_truncation_z_by_seed": [[round(r["z"], 2) for r in run] for run in ft],
        "full_truncation_pooled_z": [round(r["z"], 2) for r in ft_pooled],
        "points": [(r["T"], r["K"]) for r in qe_pooled],
    }
    for key, value in report.items():
        record_property(key, value)
        print(f"{key}: {value}")
    for run in qe:
        for r in run:
            assert abs(r["z"]) <= 3.0, f"QE T={r['T']} K={r['K']}: MC {r['mc']:.6f} CF {r['cf']:.6f} ({r['z']:+.2f} se)"
    for r in qe_pooled:
        assert abs(r["z"]) <= 2.0, f"QE pooled T={r['T']} K={r['K']}: {r['z']:+.2f} se"


def test_cf_prices_match_heston_qe_monte_carlo_on_a_moderate_parameter_set():
    """A Feller ratio above 1 (MODERATE): QE on 200,000 paths, one seed, every |z| <= 3."""
    for r in _cf_vs_mc(MODERATE, 200_000, 2026, "qe"):
        assert abs(r["z"]) <= 3.0, f"T={r['T']} K={r['K']}: MC {r['mc']:.6f} CF {r['cf']:.6f} ({r['z']:+.2f} se)"


def test_variance_moments_match_the_noncentral_chi_square_law():
    """v_T = c chi'^2(d, lambda), c = xi^2 (1 - e) / (4 kappa), d = 4 kappa theta / xi^2, lambda = v0 e / c (scipy.stats.ncx2)."""
    for p in (CALIBRATED_LIKE, MODERATE, HESTON_EUREX):
        T = np.array([0.0, 0.25, 1.0, 5.0, 30.0])
        mean, var = p.variance_moments(T)
        assert mean[0] == pytest.approx(p.v0, rel=1e-15) and var[0] == 0.0
        for t, m, v in zip(T[1:], mean[1:], var[1:]):
            e = np.exp(-p.kappa * t)
            c = p.xi**2 * (1.0 - e) / (4.0 * p.kappa)
            ref_mean, ref_var = ncx2.stats(4.0 * p.kappa * p.theta / p.xi**2, p.v0 * e / c, moments="mv")
            assert m == pytest.approx(c * float(ref_mean), rel=1e-12)
            assert v == pytest.approx(c * c * float(ref_var), rel=1e-12)
        assert mean[-1] == pytest.approx(p.theta, rel=1e-9) and var[-1] == pytest.approx(p.theta * p.xi**2 / (2.0 * p.kappa), rel=1e-9)


def test_calibration_recovers_known_parameters():
    truth = HestonParams(kappa=1.5, theta=0.05, xi=0.7, rho=-0.7, v0=0.04)
    T_list, k_list = [], []
    for T in (0.6, 1.0, 2.0, 3.0, 5.0):
        k = np.linspace(-0.8, 0.5, 14) * np.sqrt(T)
        T_list.append(np.full(k.size, T))
        k_list.append(k)
    T = np.concatenate(T_list)
    k = np.concatenate(k_list)
    iv = np.concatenate([implied_vols(kk, float(tt[0]), truth) for kk, tt in zip(k_list, T_list)])
    quotes = VolQuotes(T=T, K=6000.0 * np.exp(k), k=k, iv=iv, price=np.zeros_like(k), is_call=k >= 0.0)
    cal = calibrate_heston(quotes, t_min=0.5, t_max=6.0)
    assert cal.success
    assert cal.rmse_vol_points < 1e-3
    assert np.allclose(cal.params.to_array(), truth.to_array(), rtol=2e-3, atol=2e-4)
    assert len(cal.per_expiry) == 5 and cal.n_quotes == k.size
    d = cal.to_dict()
    assert {"params", "feller_ratio", "rmse_vol_points", "per_expiry"} <= set(d)


def test_calibration_rejects_an_empty_window():
    q = VolQuotes(T=np.array([0.1]), K=np.array([6000.0]), k=np.array([0.0]), iv=np.array([0.2]), price=np.array([1.0]), is_call=np.array([True]))
    with pytest.raises(ValueError):
        calibrate_heston(q)
