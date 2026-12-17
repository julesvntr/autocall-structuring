from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import assert_json_close
from scipy.special import ndtr

from autocall.analysis import sensitivity as sens
from autocall.analysis.config import BASE_SPEC
from autocall.market import load_market
from autocall.product import solve_coupon
from autocall.results import RESULTS

SMOKE_MC = {"n_paths": 2_000, "steps_per_year": 52, "seed": 7, "antithetic": True}
DAILY = 1.0 / sens.TRADING_DAYS


@pytest.fixture(scope="module")
def market():
    return load_market()


def by_id(variants):
    return {v.row_id: v for v in variants}


def changed(v: sens.Variant) -> set[str]:
    """Dimensions in which a variant differs from the base: spec fields, market shocks, funding, model."""
    out = {f for f in ("maturity_years", "obs_per_year", "autocall_trigger", "trigger_step_down", "first_call_obs", "coupon_barrier", "memory", "protection_barrier") if getattr(v.spec, f) != getattr(BASE_SPEC, f)}
    out |= {f for f in ("vol_shift", "rate_shift", "div_shift", "funding_spread") if getattr(v, f) != 0.0}
    if v.model != sens.LOCAL_VOL:
        out.add("model")
    return out


# Row builder


def test_index_rows_specs():
    variants = sens.build_index_variants()
    rows = by_id(variants)
    assert variants[0].is_base and variants[0].row_id == "base|none|base"
    for b in sens.PROTECTION_GRID:
        assert rows[f"protection_barrier|protection_barrier|{b}"].spec == BASE_SPEC.with_(protection_barrier=b)
    for b in sens.COUPON_BARRIER_GRID:
        assert rows[f"coupon_barrier|coupon_barrier|{b}"].spec == BASE_SPEC.with_(coupon_barrier=b)
    assert rows["memory|memory|off"].spec == BASE_SPEC.with_(memory=False)
    assert rows["memory|memory|on"].is_base
    # triggers come from the spec itself: 100/95/90/85 and 100/90/80/70, then no trigger at maturity
    for step, path in ((0.05, [1.0, 0.95, 0.90, 0.85]), (0.10, [1.0, 0.90, 0.80, 0.70])):
        trig = rows[f"autocall_trigger|trigger_step_down_per_year|{step}"].spec.triggers()
        assert trig[:-1] == pytest.approx(path) and np.isinf(trig[-1])
    assert rows["autocall_trigger|trigger_level|0.95"].spec.triggers()[:-1] == pytest.approx([0.95] * 4)
    assert rows["autocall_trigger|trigger_level|1.05"].spec.triggers()[:-1] == pytest.approx([1.05] * 4)
    # first call year 2 / 3 on annual observations: no call before
    assert np.isinf(rows["first_call|first_call_year|2"].spec.triggers()[:1]).all()
    assert np.isinf(rows["first_call|first_call_year|3"].spec.triggers()[:2]).all()
    assert rows["first_call|first_call_year|3"].spec.triggers()[2] == 1.0
    assert [rows[f"maturity|maturity_years|{m}"].spec.n_obs for m in sens.MATURITY_GRID] == list(sens.MATURITY_GRID)
    # frequency rows: quarterly keeps first call at 1 year in one family, at the first observation in the other
    q1 = rows["observation_frequency|obs_per_year|4"].spec
    q2 = rows["observation_frequency_early_call|obs_per_year|4"].spec
    assert (q1.obs_per_year, q1.first_call_obs, q1.n_obs) == (4, 4, 20)
    assert (q2.obs_per_year, q2.first_call_obs, q2.n_obs) == (4, 1, 20)
    assert q1.coupon_barrier == q2.coupon_barrier == 0.80 and q1.memory and q2.memory
    assert rows["observation_frequency|obs_per_year|1"].is_base
    # shocks and funding, in the units of the market layer
    assert rows["funding_spread|funding_spread_bp|50"].funding_spread == pytest.approx(0.005)
    assert rows["market_vol|implied_vol_shift_vp|-5"].vol_shift == pytest.approx(-0.05)
    assert rows["market_dividend|dividend_yield_shift_bp|50"].div_shift == pytest.approx(0.005)
    assert rows["market_rate|zero_rate_shift_bp|-100"].rate_shift == pytest.approx(-0.01)
    assert sorted(v.value for v in variants if v.family == "market_vol") == [-5, -2, 2, 5]


def test_every_row_is_a_one_at_a_time_change():
    two_fields = {"observation_frequency": {"obs_per_year", "first_call_obs"}, "observation_frequency_early_call": {"obs_per_year"}}
    variants = sens.build_index_variants()
    for v in variants:
        if v.is_base:
            assert not v.in_tornado
        elif v.family in two_fields:
            assert changed(v) == two_fields[v.family], v.row_id
            assert v.in_tornado
        else:
            assert len(changed(v)) == 1, (v.row_id, changed(v))
            assert v.in_tornado


def test_unique_row_ids_and_shared_computations():
    variants = sens.build_index_variants()
    ids = [v.row_id for v in variants]
    assert len(ids) == len(set(ids))
    base_keyed = [v for v in variants if v.key == variants[0].key]
    assert len(base_keyed) > 1  # base-valued rows of each family reuse the base computation


def test_basket_rows_inputs():
    stats = sens.RealisedStats(("A", "B", "C"), np.array([0.2, 0.3, 0.25]), sens.common_corr(3, 0.3), np.zeros(3), 100, "2021-01-01", "2026-01-01")
    idx = sens.RealisedStats(("X",), np.array([0.18]), np.ones((1, 1)), np.zeros(1), 100, "2021-01-01", "2026-01-01")
    variants = sens.build_basket_variants(BASE_SPEC, "X", stats, stats, idx, idx, 0.03, 0.02, 0.17)
    rows = by_id(variants)
    rho = [rows[f"worst_of_correlation|common_rho|{r}"] for r in sens.RHO_GRID]
    assert [v.value for v in rho] == list(sens.RHO_GRID)
    for v in rho:
        c = np.array(v.basket.corr)
        assert v.basket.sigmas == (0.2, 0.3, 0.25)  # vols held fixed along the curve
        assert np.allclose(c[~np.eye(3, dtype=bool)], v.value) and np.allclose(np.diag(c), 1.0)
        assert v.basket.rate == 0.03 and v.basket.div_yields == (0.02,) * 3
        assert v.model == sens.BS_BASKET and v.reference == "single_index_realised|window|last_5y"
    single = rows["single_index_realised|window|last_5y"]
    assert single.model == sens.BS_SINGLE and single.basket.sigmas == (0.18,)
    up, down = (rows[f"worst_of_dividend|stock_dividend_yield_shift_bp|{bp}"] for bp in (100, -100))
    assert up.basket.div_yields == pytest.approx((0.03,) * 3) and down.basket.div_yields == pytest.approx((0.01,) * 3)
    assert rows["model|flat_bs_market_curves_atm_vol_5y|0.17"].model == sens.FLAT_BS


def test_worst_of_dividend_brackets_exist_for_both_windows_with_their_own_ids():
    """The long window has its own +/-100 bp rows (the app and risk.json use it); the last_5y ids are unchanged."""
    five = sens.RealisedStats(("A", "B", "C"), np.array([0.2, 0.3, 0.25]), sens.common_corr(3, 0.3), np.zeros(3), 100, "2021-01-01", "2026-01-01")
    full = sens.RealisedStats(("A", "B", "C"), np.array([0.22, 0.28, 0.35]), sens.common_corr(3, 0.5), np.zeros(3), 6000, "2000-01-04", "2026-01-01")
    idx = sens.RealisedStats(("X",), np.array([0.18]), np.ones((1, 1)), np.zeros(1), 100, "2021-01-01", "2026-01-01")
    variants = sens.build_basket_variants(BASE_SPEC, "X", five, full, idx, idx, 0.03, 0.02, 0.17)
    rows = by_id(variants)
    assert len({v.row_id for v in variants}) == len(variants)
    for window, stats, label in (("last_5y", five, "worst_of_dividend"), ("full_sample", full, "worst_of_dividend_full_sample")):
        for bp in sens.BASKET_DIV_SHIFT_BP:
            v = rows[f"{label}|stock_dividend_yield_shift_bp|{bp}"]
            unshifted = rows[f"worst_of|window|{window}"]
            assert v.reference == unshifted.row_id and v.model == sens.BS_BASKET
            assert v.basket.sigmas == tuple(stats.vols) and np.allclose(np.array(v.basket.corr), stats.corr)  # the window's own inputs
            assert v.basket.div_yields == pytest.approx((0.02 + bp / 1e4,) * 3) and v.basket.rate == 0.03
            assert v.basket.name == f"{unshifted.basket.name}_q{bp:+d}bp" and v.key != unshifted.key
            assert changed(v) == {"model"} and v.label.startswith("Worst-of ") and f"{bp:+d} bp" in v.label
    last = [v.row_id for v in variants[-4:]]  # new rows come last: the indices of the other rows are stable
    assert last == [f"{f}|stock_dividend_yield_shift_bp|{bp}" for f in ("worst_of_dividend", "worst_of_dividend_full_sample") for bp in sens.BASKET_DIV_SHIFT_BP]


# Realised statistics


def test_realised_stats_known_values_on_a_deterministic_series():
    n, r = 400, 0.01
    rets = np.where(np.arange(n) % 2 == 0, r, -r)  # mean zero, sample std r sqrt(n / (n - 1))
    idx = pd.bdate_range("2020-01-01", periods=n + 1)
    prices = pd.DataFrame({"A": 100 * np.exp(np.concatenate([[0.0], np.cumsum(rets)])), "B": 50 * np.exp(np.concatenate([[0.0], -np.cumsum(rets)]))}, index=idx)
    st = sens.realised_stats(prices)
    expected = r * np.sqrt(n / (n - 1)) * np.sqrt(sens.TRADING_DAYS)
    assert st.vols == pytest.approx([expected, expected], rel=1e-9)
    assert st.corr[0, 1] == pytest.approx(-1.0) and st.corr[0, 0] == 1.0
    assert st.mean_log_returns == pytest.approx([0.0, 0.0], abs=1e-12)
    assert st.n_returns == n and st.first_return == idx[1].date().isoformat()


def test_realised_stats_recovers_simulated_vols_and_correlations():
    vols = np.array([0.15, 0.30, 0.45])
    corr = np.array([[1.0, 0.6, -0.2], [0.6, 1.0, 0.1], [-0.2, 0.1, 1.0]])
    n = 100_000
    z = np.random.default_rng(3).standard_normal((n, 3)) @ np.linalg.cholesky(corr).T
    logret = (0.05 - 0.5 * vols**2) * DAILY + vols * np.sqrt(DAILY) * z
    prices = pd.DataFrame(100 * np.exp(np.cumsum(logret, axis=0)), index=pd.bdate_range("1990-01-01", periods=n), columns=["A", "B", "C"])
    st = sens.realised_stats(prices)
    assert st.vols == pytest.approx(vols, rel=0.01)
    assert np.abs(st.corr - corr).max() < 0.015
    assert st.mean_pairwise_corr == pytest.approx(np.mean([0.6, -0.2, 0.1]), abs=0.01)
    assert st.mean_log_returns == pytest.approx(0.05 - 0.5 * vols**2, abs=0.10)  # sd of the annualised mean is vol * sqrt(252 / n) = 0.02 to 0.06


def test_realised_stats_never_read_a_close_after_the_valuation_date():
    """Point in time (an explicit --date D): closes after D already on disk are dropped before the returns and the window."""
    idx = pd.bdate_range("2019-01-01", "2026-10-27")
    rng = np.random.default_rng(5)
    s = pd.Series(100 * np.exp(np.cumsum(0.01 * rng.standard_normal(len(idx)))), index=idx)
    vd = pd.Timestamp("2026-10-23")
    known = s[s.index <= vd]
    pd.testing.assert_series_equal(sens.cut_at(s, vd), known)
    assert sens.cut_at(s, None) is s
    a, b = sens.realised_stats(s, until=vd), sens.realised_stats(known)
    assert repr(a.to_dict()) == repr(b.to_dict()) and a.last_return == "2026-10-23"  # repr: one series has a NaN mean pairwise correlation
    start = sens.window_start(known.index[-1], 5)
    assert repr(sens.realised_stats(s, start, until=vd).to_dict()) == repr(sens.realised_stats(known, start).to_dict())
    assert sens.realised_stats(s).last_return == "2026-10-27"  # without `until`: today's behaviour


def test_window_keeps_returns_after_the_cut_only():
    idx = pd.bdate_range("2015-01-01", "2026-10-23")
    rng = np.random.default_rng(1)
    s = pd.Series(100 * np.exp(np.cumsum(0.01 * rng.standard_normal(len(idx)))), index=idx)
    cut = sens.window_start(idx[-1], 5)
    assert cut == pd.Timestamp("2021-10-23")
    st = sens.realised_stats(s, cut)
    full = np.log(s).diff().dropna()
    kept = full[full.index > cut]
    assert st.n_returns == len(kept) and st.first_return == kept.index[0].date().isoformat() and st.last_return == "2026-10-23"
    assert st.vols[0] == pytest.approx(kept.std(ddof=1) * np.sqrt(sens.TRADING_DAYS))


def test_common_corr_is_a_correlation_matrix():
    for rho in sens.RHO_GRID:
        c = sens.common_corr(3, rho)
        assert np.allclose(c, c.T) and np.allclose(np.diag(c), 1.0)
        assert np.linalg.eigvalsh(c)[0] > -1e-12


def test_flat_rate_and_dividend_reprice_the_forward(market):
    r, q = sens.flat_rate_and_dividend(market, 5.0)
    assert 0.0 < r < 0.10 and -0.02 < q < 0.10
    assert market.spot * np.exp((r - q) * 5.0) == pytest.approx(float(market.fwd(5.0)), rel=1e-12)
    assert np.exp(-r * 5.0) == pytest.approx(float(market.df(5.0)), rel=1e-12)


# Statistics on hand-made paths


def test_note_statistics_on_a_hand_made_sample():
    # four paths: called at obs 1; called at obs 3; matured with a 50% loss; matured at 70% (no loss)
    perf = np.array(
        [
            [1.10, 1.1, 1.1, 1.1, 1.1],
            [0.90, 0.9, 1.0, 1.0, 1.0],
            [0.90, 0.9, 0.9, 0.9, 0.5],
            [0.90, 0.9, 0.9, 0.9, 0.7],
        ]
    )
    df = np.ones(5)
    stats, paths = sens.note_statistics(perf, BASE_SPEC, df, antithetic=False)
    assert stats["p_called_y1"] == pytest.approx(0.25)
    assert stats["p_called"] == pytest.approx(0.50)
    assert stats["p_loss"] == pytest.approx(0.25)
    assert stats["el_given_loss"] == pytest.approx(0.50)
    assert stats["expected_life"] == pytest.approx((1 + 3 + 5 + 5) / 4)
    assert stats["coupon"] == pytest.approx(solve_coupon(perf, BASE_SPEC, df, 0.98))
    assert stats["redemption_leg"] == pytest.approx(stats["pv_par"] - stats["put_pv"])
    assert stats["put_pv"] == pytest.approx(0.5 / 4)
    assert abs(paths.influence.mean()) < 1e-12


def test_p_called_y1_is_cumulative_for_frequent_observations():
    spec = BASE_SPEC.with_(obs_per_year=2, first_call_obs=1, maturity_years=2)  # observations at 0.5, 1, 1.5, 2
    perf = np.array([[1.1, 1.1, 1.1, 1.1], [0.9, 1.1, 1.1, 1.1], [0.9, 0.9, 1.1, 1.1], [0.9, 0.9, 0.9, 0.9]])
    stats, _ = sens.note_statistics(perf, spec, np.ones(4), antithetic=False)
    assert stats["p_called_y1"] == pytest.approx(0.5)  # called at 0.5y or 1y
    assert stats["p_called"] == pytest.approx(0.75)
    first_call_2 = BASE_SPEC.with_(first_call_obs=2, maturity_years=3)
    stats, _ = sens.note_statistics(np.array([[1.1, 0.9, 0.9], [1.1, 1.1, 1.1]]), first_call_2, np.ones(3), antithetic=False)
    assert stats["p_called_y1"] == 0.0 and stats["p_called"] == pytest.approx(0.5)


def test_surface_tail_probability_matches_the_lognormal_formula():
    sigma, T = 0.2, 5.0
    flat = SimpleNamespace(surface=SimpleNamespace(implied_vol=lambda k, t: np.full_like(np.asarray(k, dtype=float), sigma)))
    for x in (0.4, 0.8, 1.0):
        exact = float(ndtr((np.log(x) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))))
        assert sens.surface_tail_probability(flat, x, T) == pytest.approx(exact, abs=1e-5)


def test_market_cache_fits_each_shift_once():
    calls = []

    class Base:
        def bumped(self, **kw):
            calls.append(kw)
            return SimpleNamespace(shift=tuple(kw.values()))

    cache = sens.MarketCache(Base())
    assert cache.get() is cache.base
    a, b = cache.get(vol_shift=0.02), cache.get(vol_shift=0.02)
    assert a is b and len(calls) == 1 and calls[0]["sticky"] == "moneyness"


# Smoke runs (2k paths)


def smoke_variants() -> list[sens.Variant]:
    idx = {v.row_id: v for v in sens.build_index_variants()}
    stats = sens.RealisedStats(("A", "B", "C"), np.array([0.25, 0.30, 0.22]), sens.common_corr(3, 0.2), np.zeros(3), 100, "2021-01-01", "2026-01-01")
    one = sens.RealisedStats(("X",), np.array([0.18]), np.ones((1, 1)), np.zeros(1), 100, "2021-01-01", "2026-01-01")
    basket = {v.row_id: v for v in sens.build_basket_variants(BASE_SPEC, "X", stats, stats, one, one, 0.03, 0.02, 0.18)}
    ids = [
        "base|none|base",
        "protection_barrier|protection_barrier|0.5",
        "protection_barrier|protection_barrier|0.8",
        "coupon_barrier|coupon_barrier|0.6",
        "memory|memory|off",
        "funding_spread|funding_spread_bp|100",
        "maturity|maturity_years|3",
        "observation_frequency|obs_per_year|4",
        "protection_barrier|protection_barrier|0.6",
    ]
    return [idx[i] for i in ids] + [basket[i] for i in ("model|flat_bs_market_curves_atm_vol_5y|0.18", "single_index_realised|window|last_5y", "worst_of|window|last_5y", "worst_of_correlation|common_rho|0.0", "worst_of_correlation|common_rho|1.0")]


@pytest.fixture(scope="module")
def smoke(market):
    return sens.run_variants(smoke_variants(), sens.MarketCache(market), SMOKE_MC)


def test_smoke_csv_frame(smoke):
    frame = sens.to_frame(smoke)
    assert list(frame.columns) == sens.CSV_COLUMNS
    assert len(frame) == len(smoke_variants())
    assert (frame["n_paths"] == 2000).all() and (frame["seed"] == 7).all()
    assert np.isfinite(frame[["coupon", "coupon_se", "delta_vs_base_bp", "expected_life", "p_called_y1", "p_loss", "el_given_loss"]].to_numpy(dtype=float)).all()
    assert frame["delta_vs_base_bp"].iloc[0] == 0.0
    assert (frame["coupon_se"] > 0).all()
    assert frame["delta_vs_base_bp"].iloc[1] == pytest.approx((frame["coupon"].iloc[1] - frame["coupon"].iloc[0]) * 1e4)
    assert set(frame["model"]) == {"local_vol", "flat_bs", "bs_single", "bs_basket"}


def test_smoke_signs_hold_path_by_path(smoke):
    """With common random numbers these orderings hold for every sample, not only on average."""
    r = smoke.by_id
    base = r["base|none|base"].coupon
    assert r["protection_barrier|protection_barrier|0.5"].coupon < base < r["protection_barrier|protection_barrier|0.8"].coupon
    assert r["coupon_barrier|coupon_barrier|0.6"].coupon < base
    assert r["memory|memory|off"].coupon > base
    assert r["funding_spread|funding_spread_bp|100"].coupon > base
    assert r["protection_barrier|protection_barrier|0.6"].coupon == base  # base-valued row reuses the computation
    assert r["worst_of_correlation|common_rho|0.0"].coupon > r["worst_of_correlation|common_rho|1.0"].coupon
    assert r["worst_of|window|last_5y"].coupon > r["single_index_realised|window|last_5y"].coupon


def test_smoke_paired_se_is_tighter_than_independent_se(smoke):
    row = smoke.by_id["protection_barrier|protection_barrier|0.5"]
    assert 0 < row.delta_vs_base_se_bp < 0.5 * np.hypot(row.stats["coupon_se"], smoke.base.stats["coupon_se"]) * 1e4
    d, se = smoke.paired_delta("protection_barrier|protection_barrier|0.5", "base|none|base")
    assert d == pytest.approx(row.delta_vs_base_bp) and se == pytest.approx(row.delta_vs_base_se_bp)
    wo = smoke.by_id["worst_of|window|last_5y"]
    assert wo.delta_vs_reference_bp == pytest.approx((wo.coupon - smoke.by_id["single_index_realised|window|last_5y"].coupon) * 1e4)


def test_smoke_decomposition_identities(smoke):
    for row in smoke.rows:
        s = row.stats
        assert s["redemption_leg"] == pytest.approx(s["pv_par"] - s["put_pv"], abs=1e-12)
        assert s["redemption_leg"] + s["coupon"] * s["coupon_annuity"] == pytest.approx(0.98, abs=1e-12)
        assert 0.0 <= s["p_loss"] and s["p_called"] + s["p_loss"] <= 1.0 + 1e-12
        assert 0.0 < s["el_given_loss"] <= 1.0 or s["p_loss"] == 0.0


def test_smoke_price_at_base_coupon_explains_the_coupon_move(smoke):
    """coupon - base_coupon = -(value of the change at the base coupon) / annuity of the variant, exactly."""
    base = smoke.base
    for row in smoke.rows:
        d = row.decomposition_vs_base
        value, se = d["price_at_base_coupon"]
        assert value == pytest.approx(d["redemption"][0] + base.coupon * d["annuity"][0], abs=1e-12)
        assert row.delta_vs_base_bp == pytest.approx(-1e4 * value / row.stats["coupon_annuity"], abs=1e-9)
        assert se >= 0.0 and (se > 0.0 or row.variant.key == base.variant.key)
    # a lower protection barrier is worth something to the investor at the base coupon, so its coupon is lower
    assert smoke.by_id["protection_barrier|protection_barrier|0.5"].decomposition_vs_base["price_at_base_coupon"][0] > 0


def test_worst_of_matches_an_independent_numpy_pricer():
    """Plain-numpy worst-of valuation (own payoff loop, other random numbers) against the row builder."""
    sig, corr, r, q = np.array([0.25, 0.30, 0.22]), sens.common_corr(3, 0.25), 0.03, 0.02
    case = sens.BasketCase("t", ("A", "B", "C"), tuple(sig), tuple(map(tuple, corr)), r, (q,) * 3)
    mc = {"n_paths": 200_000, "steps_per_year": 52, "seed": 11, "antithetic": True}
    v = sens.Variant("worst_of", "window", "x", "t", BASE_SPEC, model=sens.BS_BASKET, basket=case)
    stats, _ = sens.evaluate(v, None, mc)

    rng = np.random.default_rng(99)
    n, T = 200_000, 5
    w = np.cumsum(rng.standard_normal((n, T, 3)) @ np.linalg.cholesky(corr).T, axis=1)
    t = np.arange(1, T + 1)[None, :, None]
    perf = np.exp((r - q - 0.5 * sig**2) * t + sig * w).min(axis=2)
    df = np.exp(-r * np.arange(1, T + 1))
    alive, missed, a, b = np.ones(n, bool), np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(T):
        pay = alive & (perf[:, i] >= 0.8)
        b += np.where(pay, 1 + missed, 0.0) * df[i]
        missed = np.where(pay, 0.0, missed + 1)
        if i < T - 1:
            called = alive & (perf[:, i] >= 1.0)
            a += called * df[i]
            alive &= ~called
        else:
            a += np.where(alive, np.where(perf[:, i] >= 0.6, 1.0, perf[:, i]), 0.0) * df[i]
    coupon = (0.98 - a.mean()) / b.mean()
    se_numpy = (-((a - a.mean()) + coupon * (b - b.mean())) / b.mean()).std(ddof=1) / np.sqrt(n)  # plain sample, no antithetics
    assert abs(stats["coupon"] - coupon) < 4 * np.hypot(stats["coupon_se"], se_numpy)


def test_published_csv_has_the_documented_columns():
    path = Path(RESULTS) / "tables" / "sensitivity.csv"
    if not path.exists():
        pytest.skip("run scripts/run_sensitivity.py first")
    frame = pd.read_csv(path)
    assert list(frame.columns) == sens.CSV_COLUMNS
    assert frame["variant"].iloc[0] == "base" and frame["delta_vs_base_bp"].iloc[0] == 0.0
    assert frame["n_paths"].nunique() == 1 and frame["seed"].nunique() == 1


# Basket inputs from the processed file


def _json_safe(obj):
    """Same normalisation as scripts/run_sensitivity.py `py`: NaN -> None, tuples -> lists (published JSON form)."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


@pytest.mark.raw_data("data/raw/yahoo/TTE.PA.json", "data/raw/yahoo/MC.PA.json", "data/raw/yahoo/SAN.PA.json")
def test_basket_inputs_from_the_processed_file_are_identical_to_the_legacy_ones():
    """Basket inputs read from data/processed/basket_closes.csv are bit-identical, up to the last date of the first Yahoo
    snapshot, to the realised vols, correlations, drifts and calendar counts computed from that snapshot's chart JSON. Skipped
    when data/processed/build_checks.json records a Yahoo revision of a basket ticker after the snapshot that touches its dates."""
    from autocall.analysis.config import BASKET
    from autocall.backtest.history import YAHOO_DIR, load_basket_history
    from autocall.data.store import recorded_revisions

    legacy, legacy_calendar = load_basket_history(list(BASKET), directory=YAHOO_DIR)
    last = legacy.index[-1].date()
    revised = [r for t in BASKET for r in recorded_revisions(t, recorded_after=last, revised_on_or_before=last)]
    if revised:  # holds only while the processed file has the snapshot's values (split, spin-off, correction)
        lines = "; ".join(f"{r['ticker']} {r['kind']} recorded {r['recorded_on']} ({r['rows_revised']} rows from {r['first_revised_date']})" for r in revised)
        pytest.skip(f"Yahoo revision recorded after the legacy snapshot ({last}) touches legacy dates: {lines}")
    full, calendar = load_basket_history(list(BASKET))
    processed = full.loc[: legacy.index[-1]]
    pd.testing.assert_frame_equal(processed, legacy, check_exact=True)
    for name, start in (("last_5y", sens.window_start(legacy.index[-1], 5)), ("full_sample", None)):
        assert sens.realised_stats(processed, start).to_dict() == sens.realised_stats(legacy, start).to_dict(), name
    if len(full) == len(processed):  # no newer session in the processed file: the calendar counts are the snapshot's
        assert calendar == legacy_calendar


def test_published_sensitivity_inputs_equal_those_of_the_processed_files():
    """The realised basket and index inputs that scripts/run_sensitivity.py computes from data/processed (basket windows,
    basket calendar counts, index windows) equal those published in results/metrics/sensitivity.json, as long as the
    processed files end where the published table did. Runs on a bare checkout (no data/raw)."""
    import json

    from autocall.analysis.config import BASKET
    from autocall.backtest.history import load_basket_history, load_sx5e_history

    path = Path(RESULTS) / "metrics" / "sensitivity.json"
    if not path.exists():
        pytest.skip(f"{path} absent: run scripts/run_sensitivity.py")
    published = json.loads(path.read_text())
    basket, calendar = load_basket_history(list(BASKET))
    sx5e = load_sx5e_history()
    published_last = published["basket"]["windows"]["last_5y"]["last_return_date"]
    if published_last != basket.index[-1].date().isoformat() or published["index_realised"]["last_5y"]["last_return_date"] != sx5e.index[-1].date().isoformat():
        pytest.skip(f"sensitivity.json was built on data ending {published_last}, the processed files end {basket.index[-1].date()} / {sx5e.index[-1].date()}: re-run scripts/run_sensitivity.py")
    full_start = basket.index[0]  # as scripts/run_sensitivity.py build_inputs
    windows = {"last_5y": sens.realised_stats(basket, sens.window_start(basket.index[-1], 5)), "full_sample": sens.realised_stats(basket)}
    index = {"last_5y": sens.realised_stats(sx5e, sens.window_start(sx5e.index[-1], 5)), "full_sample": sens.realised_stats(sx5e, full_start)}
    # freshly computed floats against the committed file: relative 1e-12, not bit equality (another libm may move the last bit)
    assert_json_close(published["basket"]["windows"], {k: _json_safe(v.to_dict()) for k, v in windows.items()})
    assert_json_close(published["basket"]["calendar"], _json_safe(calendar))
    assert_json_close(published["index_realised"], {k: _json_safe(v.to_dict()) for k, v in index.items()})


def test_assert_json_close_accepts_one_ulp_and_rejects_more():
    published = {
        "a": [0.1, 2.5e-7, 1234.5678, -0.3333333333333333, 0.0],
        "b": {"c": 0.7071067811865476, "n": 5, "s": "x", "flag": True, "none": None},
        "d": (1.5, 2.5),
    }

    def perturb(obj, steps):
        if isinstance(obj, dict):
            return {k: perturb(v, steps) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [perturb(v, steps) for v in obj]
        if isinstance(obj, float) and obj != 0.0:
            for _ in range(abs(steps)):
                obj = float(np.nextafter(obj, np.inf if steps > 0 else -np.inf))
        return obj

    assert_json_close(published, published)
    assert_json_close(perturb(published, 1), published)  # one ulp up on every float leaf
    assert_json_close(published, perturb(published, -1))  # and one ulp down, either argument order
    assert_json_close(perturb(published, 1000), published, rel=1e-12)  # 1000 ulp is about 2e-13 relative: still inside
    with pytest.raises(AssertionError, match=r"\$\.a\[2\]"):
        assert_json_close({**published, "a": [0.1, 2.5e-7, 1234.5678 * (1 + 1e-9), -0.3333333333333333, 0.0]}, published)
    assert_json_close({"x": 100.0}, {"x": 100.0 * (1 + 1e-9)}, rel=1e-6)  # the tolerance is an argument
    assert_json_close({"x": 0.0}, {"x": 1e-15}, abs_tol=1e-12)
    with pytest.raises(AssertionError):
        assert_json_close({"x": 0.0}, {"x": 1e-15})  # no absolute floor by default


def test_assert_json_close_is_exact_for_everything_but_floats():
    base = {"n": 5, "s": "x", "flag": True, "none": None, "xs": [1, 2]}
    assert_json_close(base, {**base, "xs": (1, 2), "n": np.int64(5)})  # tuple vs list, numpy integer
    assert_json_close({"nan": float("nan"), "inf": float("inf")}, {"nan": float("nan"), "inf": float("inf")})
    assert_json_close({"x": 5}, {"x": 5.0})  # an integer-valued float is the same number
    for other in (
        {**base, "n": 6},
        {**base, "s": "y"},
        {**base, "flag": 1},  # a bool is not an int
        {**base, "none": 0.0},
        {**base, "xs": [1, 2, 3]},
        {**base, "extra": 1},
        {k: v for k, v in base.items() if k != "s"},
        {**base, "s": 1.0},
    ):
        with pytest.raises(AssertionError):
            assert_json_close(base, other)
    with pytest.raises(AssertionError):
        assert_json_close({"x": float("nan")}, {"x": 1.0})
    with pytest.raises(AssertionError):
        assert_json_close({"x": float("inf")}, {"x": float("-inf")})


def test_the_window_text_is_read_from_the_data():
    root = Path(__file__).resolve().parents[1]
    source = (root / "scripts" / "run_sensitivity.py").read_text()
    assert "since 2000-01-03" not in source and "full.first_return" in source and "full.last_return" in source
    path = Path(RESULTS) / "metrics" / "sensitivity.json"
    if not path.exists():
        pytest.skip(f"{path} absent: run scripts/run_sensitivity.py")
    import json

    published = json.loads(path.read_text())
    window = published["basket"]["windows"]["full_sample"]
    text = next(a for a in published["assumptions"] if a.startswith("Windows:"))
    assert f"from {window['first_return_date']} to {window['last_return_date']}" in text and "since 2000-01-03" not in text
    ids = {r["id"] for r in published["rows"]}
    for family in ("worst_of_dividend", "worst_of_dividend_full_sample"):
        assert {f"{family}|stock_dividend_yield_shift_bp|{bp}" for bp in (-100, 100)} <= ids


def _run_sensitivity_script():
    import importlib
    import sys

    scripts = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    return importlib.import_module("run_sensitivity")


def test_headline_paths_relation_reads_seed_layout_and_grid():
    rs = _run_sensitivity_script()
    from autocall.analysis.config import REFERENCE_MC

    head = {**REFERENCE_MC, "n_paths": 10 * REFERENCE_MC["n_paths"]}
    assert rs.headline_paths_relation(head) == "nested"  # same seed, layout and grid: the base paths are the first batches
    assert rs.headline_paths_relation({**head, "steps_per_year": 52}) == "shared_streams"
    assert rs.headline_paths_relation({**head, "batch_size": 10_000}) == "shared_streams"
    assert rs.headline_paths_relation({**head, "n_paths": REFERENCE_MC["n_paths"] // 2}) == "shared_streams"
    assert rs.headline_paths_relation({**head, "seed": REFERENCE_MC["seed"] + 1}) == "independent"


def test_headline_comparison_nested_same_grid_and_other_grid(tmp_path, monkeypatch):
    """Synthetic pricing.json and validation.json."""
    import json

    from autocall.analysis.config import REFERENCE_MC

    rs = _run_sensitivity_script()
    monkeypatch.setattr(rs, "METRICS", tmp_path)
    base = SimpleNamespace(coupon=0.0673, stats={"coupon_se": 2.0e-4})
    head_mc = {**REFERENCE_MC, "n_paths": 10 * REFERENCE_MC["n_paths"]}
    pricing = {"valuation_date": "2026-10-23", "coupon_solved": 0.0672, "coupon_solved_stderr": 0.7e-4, "mc": head_mc}
    (tmp_path / "pricing.json").write_text(json.dumps(pricing))
    (tmp_path / "validation.json").write_text(json.dumps({"timestep_convergence": {"dt_extrapolation": {"coupon": {"slope_per_unit_dt": 0.01, "slope_stderr": 0.002}}}}))
    same = rs.headline_comparison(base, "2026-10-23")
    assert same["paths_relation"] == "nested" and same["same_grid"] is True
    assert same["base_minus_headline_se_bp"] == pytest.approx(1e4 * np.sqrt(2.0e-4**2 - 0.7e-4**2))
    assert "cancels" in same["timestep_bias"] and "base_minus_headline_net_of_timestep_bias_bp" not in same
    # another grid on the same seed: shared streams, quadrature SE flagged, the dt-fit gap between the grids removed
    (tmp_path / "pricing.json").write_text(json.dumps({**pricing, "mc": {**head_mc, "steps_per_year": 52}}))
    other = rs.headline_comparison(base, "2026-10-23")
    gap_dt = 1.0 / REFERENCE_MC["steps_per_year"] - 1.0 / 52
    assert other["paths_relation"] == "shared_streams" and "understated" in other["base_minus_headline_se_method"]
    assert other["timestep_bias_gap_bp"] == pytest.approx(0.01 * gap_dt * 1e4) and other["timestep_bias_gap_bp"] < 0
    assert other["base_minus_headline_net_of_timestep_bias_bp"] == pytest.approx(other["base_minus_headline_bp"] - other["timestep_bias_gap_bp"])
    # a pricing.json of another market is not compared
    assert "not compared" in rs.headline_comparison(base, "2026-10-16")["headline"]
