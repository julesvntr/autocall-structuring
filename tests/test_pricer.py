from types import SimpleNamespace

import numpy as np
import pytest

from autocall.analysis.config import BASE_SPEC, REFERENCE_MC
from autocall.analysis.pricer import (
    DEFAULT_BUMPS,
    GREEKS_RUNS,
    PricingSettings,
    atm_forward_vol,
    bump_plan,
    discount_factors,
    greeks,
    greeks_on_paths,
    mc_batch_kwargs,
    mc_steps_per_year,
    price,
    price_paths,
    simulate_perf,
    solve_coupon,
)
from autocall.mc import DEFAULT_BATCH_SIZE, simulate_black_scholes, simulate_local_vol
from autocall.product import mc_estimate, path_values

MC = {"n_paths": 40_000, "steps_per_year": 12, "seed": 7, "antithetic": True}
SPEC = BASE_SPEC.with_(coupon_rate=0.07)


class FlatMarket:
    """Stand-in for MarketSnapshot with flat rate, dividend yield and volatility."""

    def __init__(self, spot=100.0, rate=0.03, div=0.02, vol=0.20):
        self.spot, self.rate, self.div, self.vol = spot, rate, div, vol
        self.surface = SimpleNamespace(implied_vol=lambda k, T: np.full(np.shape(k), self.vol))

    def df(self, T):
        return np.exp(-self.rate * np.asarray(T, dtype=float))

    def fwd(self, T):
        return self.spot * np.exp((self.rate - self.div) * np.asarray(T, dtype=float))

    def local_vol(self, k, t):
        return np.full(np.shape(k), self.vol)

    def bumped(self, vol_shift=0.0, rate_shift=0.0, div_shift=0.0, sticky="moneyness"):
        return FlatMarket(self.spot, self.rate + rate_shift, self.div + div_shift, self.vol + vol_shift)


@pytest.fixture(scope="module")
def market() -> FlatMarket:
    return FlatMarket()


def test_discount_factors_without_spread_are_the_market_ones(market):
    t = SPEC.obs_times()
    np.testing.assert_allclose(discount_factors(market, SPEC), market.df(t), rtol=0, atol=0)
    np.testing.assert_allclose(discount_factors(market, SPEC), np.exp(-0.03 * t), rtol=1e-15)


def test_discount_factors_spread_is_continuous_and_on_discounting_only(market):
    t = SPEC.obs_times()
    s = 0.0050
    np.testing.assert_allclose(discount_factors(market, SPEC, s), np.exp(-(0.03 + s) * t), rtol=1e-12)
    assert np.all(np.diff(discount_factors(market, SPEC, s) / discount_factors(market, SPEC)) < 0.0)  # the wedge grows with t


def test_funding_spread_raises_the_solved_coupon(market):
    c0, _ = solve_coupon(market, SPEC, PricingSettings("flat_bs"), MC)
    c1, _ = solve_coupon(market, SPEC, PricingSettings("flat_bs", funding_spread=0.0050), MC)
    assert c1 > c0  # every cash flow is worth less, so a larger coupon restores the target price


@pytest.mark.parametrize("model", ["flat_bs", "local_vol"])
def test_spot_bump_scales_the_paths_and_keeps_the_strike(market, model):
    """y0 = 1 + h multiplies every performance by 1 + h (flat vol: no state dependence) on the same normals."""
    base = simulate_perf(market, SPEC, model, mc=MC)
    up = simulate_perf(market, SPEC, model, y0=1.01, mc=MC)
    np.testing.assert_allclose(up, 1.01 * base, rtol=1e-12)


def test_flat_bs_default_sigma_is_the_atm_forward_vol(market):
    T = float(SPEC.obs_times()[-1])
    assert atm_forward_vol(market, T) == pytest.approx(0.20)
    default = simulate_perf(market, SPEC, "flat_bs", mc=MC)
    explicit = simulate_perf(market, SPEC, "flat_bs", flat_sigma=0.20, mc=MC)
    np.testing.assert_array_equal(default, explicit)
    obs = SPEC.obs_times()
    direct = simulate_black_scholes(0.20, market.fwd, market.spot, obs, MC["n_paths"], seed=MC["seed"], antithetic=True)
    np.testing.assert_array_equal(default, direct)


def test_unknown_model_is_rejected(market):
    with pytest.raises(ValueError):
        simulate_perf(market, SPEC, "heston", mc=MC)


def test_local_vol_settings_without_steps_per_year_raise_instead_of_using_a_default_grid(market):
    """A local-vol setting must name its steps per year; the exact flat_bs sampler needs none."""
    no_steps = {k: v for k, v in MC.items() if k != "steps_per_year"}
    with pytest.raises(KeyError, match="steps_per_year"):
        simulate_perf(market, SPEC, "local_vol", mc=no_steps)
    with pytest.raises(KeyError, match="REFERENCE_MC"):
        price(market, SPEC, mc=no_steps)
    np.testing.assert_array_equal(simulate_perf(market, SPEC, "flat_bs", mc=no_steps), simulate_perf(market, SPEC, "flat_bs", mc=MC))
    assert mc_steps_per_year(MC) == MC["steps_per_year"] and mc_steps_per_year(REFERENCE_MC) == REFERENCE_MC["steps_per_year"]


def test_local_vol_runs_with_the_batch_size_its_setting_records(market):
    """The paths depend on (seed, n_paths, batch_size): a recorded batch size is passed to the engine, an absent one keeps the default."""
    obs = SPEC.obs_times()
    kw = dict(n_paths=MC["n_paths"], steps_per_year=MC["steps_per_year"], seed=MC["seed"], antithetic=MC["antithetic"])
    default = simulate_local_vol(market.local_vol, market.fwd, market.spot, obs, **kw)
    np.testing.assert_array_equal(simulate_perf(market, SPEC, "local_vol", mc=MC), default)
    np.testing.assert_array_equal(simulate_perf(market, SPEC, "local_vol", mc={**MC, "batch_size": DEFAULT_BATCH_SIZE}), default)
    small = simulate_perf(market, SPEC, "local_vol", mc={**MC, "batch_size": 6_000})
    np.testing.assert_array_equal(small, simulate_local_vol(market.local_vol, market.fwd, market.spot, obs, batch_size=6_000, **kw))
    assert not np.array_equal(small, default)
    assert mc_batch_kwargs(MC) == {} and mc_batch_kwargs({**MC, "batch_size": 6_000}) == {"batch_size": 6_000}


PRICE_KEYS = {
    "price", "stderr", "redemption_leg", "redemption_leg_stderr", "coupon_annuity", "coupon_annuity_stderr",
    "coupon_rate", "target_price", "coupon", "coupon_stderr", "end_probability", "expected_life_years",
    "n_paths", "antithetic", "model", "flat_sigma", "funding_spread", "discount_factors", "mc",
}  # fmt: skip


@pytest.mark.parametrize("model", ["flat_bs", "local_vol"])
def test_price_returns_keys_and_the_affine_identity(market, model):
    out = price(market, SPEC, PricingSettings(model), MC)
    assert PRICE_KEYS <= set(out)
    assert out["model"] == model and out["coupon_rate"] == SPEC.coupon_rate and out["n_paths"] == MC["n_paths"]
    assert out["flat_sigma"] == (pytest.approx(0.20) if model == "flat_bs" else None)
    assert out["price"] == pytest.approx(out["redemption_leg"] + SPEC.coupon_rate * out["coupon_annuity"], abs=1e-12)
    assert sum(out["end_probability"]) == pytest.approx(1.0, abs=1e-12)
    assert out["stderr"] > 0.0 and out["coupon_stderr"] > 0.0


def test_solved_coupon_prices_the_note_at_the_target_on_the_same_paths(market):
    settings = PricingSettings("flat_bs")
    out = price(market, SPEC, settings, MC)
    again = price(market, SPEC.with_(coupon_rate=out["coupon"]), settings, MC)
    assert again["price"] == pytest.approx(settings.target_price, abs=1e-12)
    # the price is affine in the coupon: the redemption leg is the value of a zero-coupon note
    zero = price(market, SPEC.with_(coupon_rate=0.0), settings, MC)
    assert zero["price"] == pytest.approx(out["redemption_leg"], abs=1e-12)


def test_price_paths_is_price_on_given_paths(market):
    settings = PricingSettings("local_vol", funding_spread=0.0025)
    perf = simulate_perf(market, SPEC, "local_vol", mc=MC)
    a, b = price(market, SPEC, settings, MC), price_paths(perf, market, SPEC, settings, MC)
    for key in ("price", "stderr", "coupon", "coupon_stderr", "redemption_leg", "coupon_annuity", "end_probability", "discount_factors"):
        assert a[key] == b[key], key


def test_constant_local_vol_prices_like_flat_black_scholes(market):
    """A flat local vol is Black-Scholes: the two models must agree within their (independent) standard errors."""
    lv, bs = price(market, SPEC, PricingSettings("local_vol"), MC), price(market, SPEC, PricingSettings("flat_bs"), MC)
    se = np.hypot(lv["coupon_stderr"], bs["coupon_stderr"])
    assert abs(lv["coupon"] - bs["coupon"]) < 4.0 * se


def test_funding_spread_is_reported_and_enters_the_discount_factors(market):
    out = price(market, SPEC, PricingSettings("flat_bs", funding_spread=0.0100), MC)
    assert out["funding_spread"] == 0.0100
    np.testing.assert_allclose(out["discount_factors"], discount_factors(market, SPEC, 0.0100), rtol=1e-15)


@pytest.mark.parametrize("model", ["flat_bs", "local_vol"])
def test_greeks_signs_on_a_flat_market(market, model):
    g = greeks(market, SPEC, PricingSettings(model), MC)
    z = lambda name, se: g[name] / g[se]
    assert z("delta_per_1pct_spot", "delta_stderr") > 5.0  # long the index through the coupons, short a put
    assert z("vega_per_vol_point", "vega_stderr") < -5.0  # short the down-and-in put
    assert z("dividend_per_10bp", "dividend_stderr") < -5.0  # lower forward, same discounting
    assert z("rho_per_10bp", "rho_stderr") < -5.0  # discounting outweighs the higher forward on this market
    assert np.isfinite(g["gamma_per_1pct_spot_squared"]) and g["gamma_stderr"] > 0.0
    assert g["bumps"] == DEFAULT_BUMPS and g["sticky"] == "moneyness" and g["model"] == model


def test_greeks_sticky_rule_only_touches_rate_and_dividend(market):
    """`sticky` goes to the rate and dividend bumps; delta, gamma, vega and the price are the same runs under both rules."""
    gm = greeks(market, SPEC, PricingSettings("local_vol"), MC)
    gs = greeks(market, SPEC, PricingSettings("local_vol"), MC, sticky="strike")
    assert gm["sticky"] == "moneyness" and gs["sticky"] == "strike"
    for key in ("price", "price_stderr", "delta_per_1pct_spot", "gamma_per_1pct_spot_squared", "vega_per_vol_point", "delta_stderr", "vega_stderr"):
        assert gs[key] == gm[key], key
    # the flat test market has no smile, so the rule cannot change rho or the dividend sensitivity either
    assert gs["rho_per_10bp"] == gm["rho_per_10bp"] and gs["dividend_per_10bp"] == gm["dividend_per_10bp"]


def test_greeks_price_is_the_pricer_price_and_scales_are_per_unit_of_notional(market):
    g = greeks(market, SPEC, PricingSettings("flat_bs"), MC)
    out = price(market, SPEC, PricingSettings("flat_bs"), MC)
    assert g["price"] == pytest.approx(out["price"], abs=1e-12)
    assert g["price_stderr"] == pytest.approx(out["stderr"], abs=1e-12)
    # delta is per 1% of spot: bounded by the notional moved by 1%, positive and below 1% for this note
    assert 0.0 < g["delta_per_1pct_spot"] < 0.01


def test_greeks_use_common_random_numbers(market):
    """With every bump at zero the bumped runs are the base run: all sensitivities are exactly 0 with 0 standard error."""
    zero = {"spot": 0.0, "vol": 0.0, "rate": 0.0, "div": 0.0}
    for model in ("flat_bs", "local_vol"):
        g = greeks(market, SPEC, PricingSettings(model), MC, bumps=zero)
        for name in ("delta_per_1pct_spot", "gamma_per_1pct_spot_squared", "vega_per_vol_point", "rho_per_10bp", "dividend_per_10bp"):
            assert g[name] == 0.0, (model, name)


def test_greeks_flat_bs_vega_is_the_flat_vol_derivative(market):
    """Parallel vol shift on a flat market: vega equals the finite difference of the price in sigma on the same paths."""
    g = greeks(market, SPEC, PricingSettings("flat_bs"), MC)
    up = price(market, SPEC, PricingSettings("flat_bs", flat_sigma=0.21), MC)["price"]
    dn = price(market, SPEC, PricingSettings("flat_bs", flat_sigma=0.19), MC)["price"]
    assert g["vega_per_vol_point"] == pytest.approx((up - dn) / 2.0, abs=1e-12)


def test_greeks_dividend_and_rate_on_a_flat_market_match_reconstructed_prices(market):
    g = greeks(market, SPEC, PricingSettings("flat_bs"), MC)

    def value(mkt):
        return price(mkt, SPEC, PricingSettings("flat_bs"), MC)["price"]

    div = (value(market.bumped(div_shift=0.0010)) - value(market.bumped(div_shift=-0.0010))) / 2.0
    rho = (value(market.bumped(rate_shift=0.0010)) - value(market.bumped(rate_shift=-0.0010))) / 2.0
    assert g["dividend_per_10bp"] == pytest.approx(div, abs=1e-12)
    assert g["rho_per_10bp"] == pytest.approx(rho, abs=1e-12)


def greeks_as_first_written(market, spec, settings=PricingSettings(), mc=MC, bumps=DEFAULT_BUMPS, sticky="moneyness") -> dict:
    """Direct implementation of `greeks`, the reference for the equality tests."""

    def paths_value(mkt, y0=1.0):
        perf = simulate_perf(mkt, spec, settings.model, settings.flat_sigma, y0=y0, mc=mc)
        return path_values(perf, spec, discount_factors(mkt, spec, settings.funding_spread))

    def pair_mean_se(v):
        return mc_estimate(v, mc["antithetic"])

    base = paths_value(market)
    h = bumps["spot"]
    up, down = paths_value(market, 1.0 + h), paths_value(market, 1.0 - h)
    delta, delta_se = pair_mean_se((up - down) / 2.0)
    gamma, gamma_se = pair_mean_se(up - 2.0 * base + down)

    def market_bump(**kw):
        plus = paths_value(market.bumped(**kw))
        minus = paths_value(market.bumped(**{k: -v for k, v in kw.items()}))
        return pair_mean_se((plus - minus) / 2.0)

    if settings.model == "flat_bs":
        sig = settings.flat_sigma if settings.flat_sigma is not None else atm_forward_vol(market, float(spec.obs_times()[-1]))

        def flat_value(s):
            perf = simulate_perf(market, spec, "flat_bs", s, mc=mc)
            return path_values(perf, spec, discount_factors(market, spec, settings.funding_spread))

        vega, vega_se = pair_mean_se((flat_value(sig + bumps["vol"]) - flat_value(sig - bumps["vol"])) / 2.0)
    else:
        vega, vega_se = market_bump(vol_shift=bumps["vol"])
    rho, rho_se = pair_mean_se(
        (paths_value(market.bumped(rate_shift=bumps["rate"], sticky=sticky)) - paths_value(market.bumped(rate_shift=-bumps["rate"], sticky=sticky))) / 2.0
    )
    div, div_se = pair_mean_se(
        (paths_value(market.bumped(div_shift=bumps["div"], sticky=sticky)) - paths_value(market.bumped(div_shift=-bumps["div"], sticky=sticky))) / 2.0
    )
    price_, price_se = pair_mean_se(base)
    return {
        "price": price_, "price_stderr": price_se, "delta_per_1pct_spot": delta, "delta_stderr": delta_se,
        "gamma_per_1pct_spot_squared": gamma, "gamma_stderr": gamma_se, "vega_per_vol_point": vega, "vega_stderr": vega_se,
        "rho_per_10bp": rho, "rho_stderr": rho_se, "dividend_per_10bp": div, "dividend_stderr": div_se,
        "bumps": dict(bumps), "sticky": sticky, "model": settings.model, "coupon_rate": spec.coupon_rate,
    }


def runs_of(market, spec, settings, mc=MC, bumps=DEFAULT_BUMPS, sticky="moneyness"):
    """The nine simulated runs and their discount factors, as read-only arrays."""
    plan = bump_plan(bumps, sticky)
    perfs, dfs = {}, {}
    for name, (kwargs, y0) in plan.items():
        mkt = market.bumped(**kwargs) if kwargs else market
        perfs[name] = simulate_perf(mkt, spec, settings.model, settings.flat_sigma, y0=y0, mc=mc)
        perfs[name].flags.writeable = False
        dfs[name] = discount_factors(mkt, spec, settings.funding_spread)
    return perfs, dfs


def test_bump_plan_lists_the_nine_runs_with_the_bumps_of_greeks():
    plan = bump_plan()
    assert tuple(plan) == GREEKS_RUNS and len(GREEKS_RUNS) == 9
    assert plan["base"] == ({}, 1.0)
    assert plan["spot_up"] == ({}, 1.0 + DEFAULT_BUMPS["spot"]) and plan["spot_down"] == ({}, 1.0 - DEFAULT_BUMPS["spot"])
    assert plan["vol_up"] == ({"vol_shift": 0.01}, 1.0) and plan["vol_down"] == ({"vol_shift": -0.01}, 1.0)
    assert plan["rate_up"] == ({"rate_shift": 0.001, "sticky": "moneyness"}, 1.0) and plan["rate_down"][0]["rate_shift"] == -0.001
    assert plan["div_up"][0] == {"div_shift": 0.001, "sticky": "moneyness"} and plan["div_down"][0]["div_shift"] == -0.001
    assert bump_plan(sticky="strike")["rate_up"][0]["sticky"] == "strike" and bump_plan(sticky="strike")["vol_up"][0] == {"vol_shift": 0.01}


@pytest.mark.parametrize(("model", "sticky", "funding"), [("local_vol", "moneyness", 0.0), ("local_vol", "strike", 0.0030), ("flat_bs", "moneyness", 0.0)])
def test_greeks_are_bit_identical_to_the_implementation_before_the_split(market, model, sticky, funding):
    settings = PricingSettings(model, funding_spread=funding)
    assert greeks(market, SPEC, settings, MC, sticky=sticky) == greeks_as_first_written(market, SPEC, settings, MC, sticky=sticky)


@pytest.mark.parametrize("model", ["local_vol", "flat_bs"])
def test_greeks_on_paths_reproduces_greeks_on_the_same_runs(market, model):
    settings = PricingSettings(model)
    perfs, dfs = runs_of(market, SPEC, settings)
    got = greeks_on_paths(perfs, dfs, SPEC, MC["antithetic"], DEFAULT_BUMPS, "moneyness", model)
    want = greeks(market, SPEC, settings, MC)
    assert got.keys() == want.keys()
    for key, value in want.items():
        assert got[key] == value, key


def test_greeks_on_paths_reprices_a_new_coupon_or_barrier_on_the_same_runs(market):
    """The point of the cache: the runs depend on the grid, not on the coupon, the barriers or the memory switch."""
    settings = PricingSettings("local_vol")
    perfs, dfs = runs_of(market, SPEC, settings)
    for changed in (SPEC.with_(coupon_rate=0.045), SPEC.with_(protection_barrier=0.5), SPEC.with_(memory=False, coupon_barrier=0.7)):
        got = greeks_on_paths(perfs, dfs, changed, True)
        assert got == greeks(market, changed, settings, MC)
        assert got["coupon_rate"] == changed.coupon_rate


def test_greeks_on_paths_needs_every_run_and_does_not_write_into_them(market):
    perfs, dfs = runs_of(market, SPEC, PricingSettings("local_vol"))
    with pytest.raises(KeyError):
        greeks_on_paths({k: v for k, v in perfs.items() if k != "div_down"}, dfs, SPEC)
    before = {k: v.copy() for k, v in perfs.items()}
    greeks_on_paths(perfs, dfs, SPEC)  # read-only arrays: a write would raise
    assert all(np.array_equal(perfs[k], before[k]) for k in perfs)


def test_greeks_on_paths_takes_the_antithetic_layout_into_account(market):
    perfs, dfs = runs_of(market, SPEC, PricingSettings("local_vol"))
    anti, plain = greeks_on_paths(perfs, dfs, SPEC, True), greeks_on_paths(perfs, dfs, SPEC, False)
    # the mean does not depend on the layout, up to the rounding of two summation orders
    assert anti["delta_per_1pct_spot"] == pytest.approx(plain["delta_per_1pct_spot"], rel=1e-12)
    assert anti["delta_stderr"] != plain["delta_stderr"]  # the standard error is computed on pair averages or on every path
