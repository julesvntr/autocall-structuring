import numpy as np
import pytest

from autocall.product import (
    AutocallSpec,
    cashflow_components,
    decompose_price,
    mc_estimate,
    path_values,
    solve_coupon,
    worst_of,
)

BASE = AutocallSpec()  # 5y, annual, trigger 100%, coupon barrier 80%, memory, protection 60%


def test_called_at_first_observation():
    cf = cashflow_components([[1.10, 1.2, 1.3, 1.4, 1.5]], BASE)
    assert cf.end_obs.tolist() == [0]
    assert cf.redemption[0].tolist() == [1, 0, 0, 0, 0]
    assert cf.coupon_units[0].tolist() == [1, 0, 0, 0, 0]


def test_memory_pays_missed_coupons_and_stops_after_call():
    cf = cashflow_components([[0.90, 0.70, 0.85, 1.05, 2.0]], BASE)
    assert cf.coupon_units[0].tolist() == [1, 0, 2, 1, 0]
    assert cf.redemption[0].tolist() == [0, 0, 0, 1, 0]
    assert cf.end_obs.tolist() == [3]


def test_no_memory_pays_single_period():
    cf = cashflow_components([[0.90, 0.70, 0.85, 1.05, 2.0]], BASE.with_(memory=False))
    assert cf.coupon_units[0].tolist() == [1, 0, 1, 1, 0]


def test_maturity_loss_below_protection():
    cf = cashflow_components([[0.9, 0.7, 0.6, 0.55, 0.45]], BASE)
    assert cf.redemption[0].tolist() == pytest.approx([0, 0, 0, 0, 0.45])
    assert cf.coupon_units[0].tolist() == [1, 0, 0, 0, 0]
    assert cf.end_obs.tolist() == [4]


def test_maturity_full_redemption_with_memory_catch_up():
    cf = cashflow_components([[0.9, 0.7, 0.6, 0.55, 0.95]], BASE)
    assert cf.redemption[0, -1] == 1.0
    assert cf.coupon_units[0].tolist() == [1, 0, 0, 0, 4]


def test_protection_barrier_is_inclusive():
    cf = cashflow_components([[0.5, 0.5, 0.5, 0.5, 0.60]], BASE)
    assert cf.redemption[0, -1] == 1.0


def test_step_down_triggers():
    spec = BASE.with_(trigger_step_down=0.05)
    assert spec.triggers()[:-1].tolist() == pytest.approx([1.00, 0.95, 0.90, 0.85])
    assert np.isinf(spec.triggers()[-1])
    cf = cashflow_components([[0.99, 0.96, 1.0, 1.0, 1.0]], spec)
    assert cf.end_obs.tolist() == [1]


def test_non_call_period_and_no_autocall():
    spec = BASE.with_(first_call_obs=3)
    assert np.isinf(spec.triggers()[:2]).all()
    cf = cashflow_components([[1.5, 1.5, 1.5, 1.5, 1.5]], spec)
    assert cf.end_obs.tolist() == [2]
    never = BASE.with_(autocall_trigger=np.inf)
    assert np.isinf(never.triggers()).all()


def test_price_is_affine_in_coupon_and_solver_is_exact():
    rng = np.random.default_rng(0)
    perf = np.exp(np.cumsum(rng.normal(-0.02, 0.2, size=(20_000, 5)), axis=1))
    df = np.exp(-0.03 * BASE.obs_times())
    dec = decompose_price(perf, BASE, df)
    for c in (0.0, 0.05, 0.12):
        assert path_values(perf, BASE, df, c).mean() == pytest.approx(dec.price(c), rel=1e-12)
    c_star = solve_coupon(perf, BASE, df, 0.98)
    assert path_values(perf, BASE, df, c_star).mean() == pytest.approx(0.98, abs=1e-12)


def test_worst_of_and_antithetic_estimate():
    perf_assets = np.array([[[1.0, 0.9]], [[0.8, 1.1]]])
    assert worst_of(perf_assets).tolist() == [[0.8, 0.9]]
    m, se = mc_estimate(np.array([1.0, 3.0, 3.0, 1.0]), antithetic=True)
    assert m == 2.0 and se == 0.0
