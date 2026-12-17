"""Hedge simulation (autocall.analysis.hedging, scripts/run_hedging.py): deterministic tests on synthetic inputs with fixed
seeds, and consistency checks of the published hedging.json."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autocall.analysis import hedging as Hd
from autocall.analysis.config import BASE_SPEC
from autocall.mc import simulate_black_scholes
from autocall.pde import PDEGrid, interp_cubic, price_pde
from autocall.product import AutocallSpec, cashflow_components
from autocall.results import METRICS

GRID = PDEGrid(nx=800, steps_per_year=100)  # coarse: fast and accurate enough for these checks
SPOT, SIGMA = 4000.0, 0.20
PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
PUT_SPEC = AutocallSpec(maturity_years=1, obs_per_year=1, autocall_trigger=np.inf, coupon_rate=0.0, coupon_barrier=100.0, memory=False, protection_barrier=1.0)


def flat_market(r: float = 0.03, q: float = 0.02, sigma: float = SIGMA) -> Hd.FlatProxyMarket:
    return Hd.FlatProxyMarket(spot=SPOT, sigma=sigma, q=q, rate_times=np.array([1.0, 5.0]), rates=np.array([r, r]))


def _run_hedging_script():
    """Import scripts/run_hedging.py as a module (its main() is not run)."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_hedging.py"
    spec = importlib.util.spec_from_file_location("_script_run_hedging", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bs_paths(spec: AutocallSpec, n: int, seed: int, mkt: Hd.FlatProxyMarket):
    times = np.arange(Hd.TRADING_DAYS_PER_YEAR * spec.maturity_years + 1) / Hd.TRADING_DAYS_PER_YEAR
    fwd, df = mkt.fwd(times), mkt.df(times)
    perf = simulate_black_scholes(mkt.sigma, mkt.fwd, mkt.spot, times[1:], n, seed=seed, antithetic=False)
    y = np.concatenate([np.ones((n, 1)), perf * mkt.spot / fwd[1:]], axis=1)
    return times, y, fwd, df


@pytest.fixture(scope="module")
def bs_note():
    """The 5-year note delta-hedged on exact Black-Scholes paths at a flat 20% vol (fixed seed)."""
    mkt = flat_market()
    spec = BASE_SPEC.with_(coupon_rate=0.07)
    grids = Hd.note_grids(mkt, spec, Hd.model_store_times(spec), coupon_rate=0.07, grid=GRID, local_vol=mkt.local_vol)
    times, y, fwd, df = _bs_paths(spec, 3000, 20261101, mkt)
    run = Hd.simulate_hedge(grids, spec, times, y, fwd, df, SPOT, vol=mkt.local_vol)
    return {"mkt": mkt, "spec": spec, "grids": grids, "times": times, "y": y, "fwd": fwd, "df": df, "run": run}


# Building blocks


def test_stencil_is_exact_on_cubics_and_extends_linearly_in_y_outside_the_grid():
    x = np.linspace(-1.0, 1.0, 41)
    h = x[1] - x[0]

    def f(z):
        return 0.3 - 0.5 * z + 0.7 * z**2 - 0.2 * z**3

    vals = np.column_stack([f(x), 2.0 * f(x)])
    xq = np.array([-0.83, -0.1, 0.0, 0.37, 0.91])
    v, dv, d2v = Hd.stencil(vals, x[0], h, xq, np.zeros(xq.size, dtype=int))
    np.testing.assert_allclose(v, f(xq), atol=1e-12)
    np.testing.assert_allclose(dv, -0.5 + 1.4 * xq - 0.6 * xq**2, atol=1e-10)
    np.testing.assert_allclose(d2v, 1.4 - 1.2 * xq, atol=1e-8)
    np.testing.assert_allclose(v, interp_cubic(x, vals[:, 0], xq), atol=1e-13)  # the weights of the PDE's interpolation
    np.testing.assert_allclose(Hd.stencil(vals, x[0], h, xq, np.ones(xq.size, dtype=int))[0], 2.0 * f(xq), atol=1e-12)  # column per path
    out = np.array([1.3, 1.6])
    vo, dvo, d2vo = Hd.stencil(vals, x[0], h, out, np.zeros(2, dtype=int))
    ve, dve, _ = Hd.stencil(vals, x[0], h, np.array([x[-2]]), np.zeros(1, dtype=int))
    slope = dve[0] / np.exp(x[-2])  # dN/dY at the edge
    np.testing.assert_allclose(vo, ve[0] + slope * (np.exp(out) - np.exp(x[-2])), rtol=1e-12)
    np.testing.assert_allclose(d2vo - dvo, 0.0, atol=1e-12)  # zero gamma beyond the grid


def test_memory_state_follows_the_product_coupon_units():
    rng = np.random.default_rng(3)
    perf = np.exp(rng.normal(0.0, 0.3, (4000, BASE_SPEC.n_obs)).cumsum(axis=1))
    comps = cashflow_components(perf, BASE_SPEC)
    m = Hd.memory_after(comps.coupon_units, BASE_SPEC)
    before = np.concatenate([np.zeros((perf.shape[0], 1), dtype=np.int64), m[:, :-1]], axis=1)
    paid = comps.coupon_units > 0
    assert paid.any() and (~paid).any() and (before[paid] > 0).any()
    np.testing.assert_array_equal(comps.coupon_units[paid], 1.0 + before[paid])  # a coupon pays the periods missed since the last one
    assert np.all(m[paid] == 0) and np.all(m[~paid] == before[~paid] + 1)
    no_memory = BASE_SPEC.with_(memory=False)
    assert not Hd.memory_after(cashflow_components(perf, no_memory).coupon_units, no_memory).any()


def test_rebalancing_schedule_restarts_at_each_observation():
    reb = Hd.rebalancing_schedule(30, np.array([12, 24]), 5)
    assert np.flatnonzero(reb).tolist() == [0, 5, 10, 12, 17, 22, 24, 29]
    assert Hd.rebalancing_schedule(10, np.array([10]), 1).all()
    with pytest.raises(ValueError):
        Hd.rebalancing_schedule(10, np.array([10]), 0)


def test_model_store_times_and_time_brackets_never_cross_an_observation_date():
    spec = AutocallSpec(maturity_years=2, obs_per_year=1)
    st = Hd.model_store_times(spec)
    assert st[0] == 0.0 and 1.0 in st and max(st) < 2.0
    assert all(k / 252 in st for k in range(252 - Hd.STORE_DAILY_BEFORE_OBS, 252))  # daily before the first observation
    mkt = flat_market()
    g = Hd.note_grids(mkt, spec, st, coupon_rate=0.05, grid=GRID, local_vol=mkt.local_vol)
    times = np.arange(2 * 252 + 1) / 252
    a, b, w = Hd.time_brackets(g, times)
    assert a[-1] == b[-1] == -1
    inner = slice(0, -1)
    assert np.all(g.times[a[inner]] <= times[inner] + 1e-12) and np.all(g.times[b[inner]] >= times[inner] - 1e-12)
    assert np.all((times[inner] < 1.0) == (g.times[b[inner]] < 1.0))  # the bracket is inside the observation interval
    assert np.all((w >= 0.0) & (w <= 1.0))
    sparse = Hd.note_grids(mkt, spec, [0.0, 0.5], coupon_rate=0.05, grid=GRID, local_vol=mkt.local_vol)
    with pytest.raises(ValueError, match="not bracketed"):
        Hd.time_brackets(sparse, np.array([0.0, 0.7, 1.2]))
    assert Hd.time_brackets(sparse, np.array([0.0, 0.7]), strict=False)[0].tolist() == [0, -2]


def test_weekly_store_interpolation_error_is_small_against_daily_grids():
    mkt = flat_market()
    spec = BASE_SPEC.with_(coupon_rate=0.07)
    days = np.arange(5 * 252) / 252
    weekly = Hd.note_grids(mkt, spec, Hd.model_store_times(spec), coupon_rate=0.07, grid=GRID, local_vol=mkt.local_vol)
    daily = Hd.note_grids(mkt, spec, days.tolist(), coupon_rate=0.07, grid=GRID, local_vol=mkt.local_vol)
    assert weekly.initial_value == pytest.approx(daily.initial_value, abs=1e-6)
    probe = days[[2, 103, 254, 400, 757, 1009, 1150]]  # 2 days after a weekly store time
    x = np.linspace(-0.6, 0.3, 50)
    errs, scale = [], []
    for t in probe:
        aw, bw, ww = Hd.time_brackets(weekly, np.array([t]))
        ad, bd, wd = Hd.time_brackets(daily, np.array([t]))
        cols = np.zeros(x.size, dtype=int)
        vw, dvw, _ = Hd.evaluate(weekly, int(aw[0]), int(bw[0]), float(ww[0]), x, cols)
        vd, dvd, _ = Hd.evaluate(daily, int(ad[0]), int(bd[0]), float(wd[0]), x, cols)
        errs.append(np.max(np.abs(np.r_[vw - vd, dvw - dvd])))
        scale.append(np.max(np.abs(dvd)))
    assert max(errs) < 2e-3 * max(scale)  # the time interpolation moves the delta by less than 0.2% of its size


def test_implied_dividend_yield_and_model_time_on_a_flat_market():
    assert Hd.implied_dividend_yield(flat_market(r=0.03, q=0.021), 5.0) == pytest.approx(0.021, abs=1e-12)
    launch = pd.Timestamp("2010-03-01")
    obs = pd.DatetimeIndex(["2011-03-01", "2012-03-01"])
    dates = pd.DatetimeIndex(["2010-03-01", "2010-09-01", "2011-03-01", "2011-09-01", "2012-03-01"])
    t = Hd.model_time(dates, launch, obs, np.array([1.0, 2.0, 3.0]))
    assert t[0] == 0.0 and t[2] == 1.0 and t[4] == 2.0 and 0.0 < t[1] < 1.0 < t[3] < 2.0
    with pytest.raises(ValueError):
        Hd.model_time(dates, launch, pd.DatetimeIndex(["2009-03-01"]), np.array([1.0]))


def test_dividend_points_are_measured_from_the_return_index_and_booked_on_their_step():
    dates = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
    s = pd.Series([100.0, 101.0, 99.0, 100.0], index=dates)
    g = [1000.0]
    for prev, cur, div in ((100.0, 101.0, 0.0), (101.0, 99.0, 2.0), (99.0, 100.0, 0.0)):
        g.append(g[-1] * (cur + div) / prev)
    points = Hd.dividend_points_series(s, pd.Series(g, index=dates))
    np.testing.assert_allclose(points.to_numpy(), [0.0, 2.0, 0.0], atol=1e-12)
    window = pd.DatetimeIndex(["2020-01-02", "2020-01-06", "2020-01-07"])  # 2020-01-03 is not a hedge date
    np.testing.assert_allclose(Hd.step_dividends(window, points), [2.0, 0.0], atol=1e-12)
    assert Hd.step_dividends(pd.DatetimeIndex(["2020-01-02", "2020-01-08"]), points) is None  # not covered: no carry
    assert Hd.step_dividends(window, None) is None


def test_cut_series_and_monthly_launches():
    idx = pd.DatetimeIndex(["2026-10-22", "2026-10-23", "2026-10-26"])
    assert Hd.cut_series(pd.Series([1.0, 2.0, 3.0], index=idx), "2026-10-23").index.max() == pd.Timestamp("2026-10-23")
    assert Hd.cut_series(None, "2026-10-23") is None
    proxy = pd.DataFrame({"complete": [False, True, True, True]}, index=pd.DatetimeIndex(["2010-01-04", "2010-01-05", "2010-01-29", "2010-02-01"]))
    assert Hd.monthly_launches(proxy).strftime("%Y-%m-%d").tolist() == ["2010-01-05", "2010-02-01"]


def test_summary_statistics_on_a_known_sample():
    v = np.random.default_rng(1).normal(0.0, 1.0, 40_000)
    s, se = Hd.std_se(v)
    assert s == pytest.approx(1.0, abs=0.02) and se == pytest.approx(1.0 / np.sqrt(2 * v.size), rel=0.05)
    q, qse = Hd.quantile_se(v, 0.05)
    assert q == pytest.approx(-1.645, abs=0.03) and 0.0 < qse < 0.03
    r, rse = Hd.ratio_se(np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 4.0, 6.0, 8.0]))
    assert r == 0.5 and rse == 0.0
    d = Hd.variance_difference(2.0 * v, v)
    assert d["value"] == pytest.approx(3.0 * np.var(v), rel=1e-9)


def _ar1(n: int, phi: float, seed: int) -> np.ndarray:
    e = np.random.default_rng(seed).normal(0.0, 1.0, n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def _hand_newey_west(x: list[float], lags: int) -> float:
    """Textbook Newey-West standard error of the mean, written out with loops (no matrix): sqrt((g0 + 2 sum w_l g_l) / n)."""
    n = len(x)
    m = sum(x) / n
    u = [v - m for v in x]
    gamma = [sum(u[t] * u[t - lag] for t in range(lag, n)) / n for lag in range(lags + 1)]
    s = gamma[0] + 2.0 * sum((1.0 - lag / (lags + 1.0)) * gamma[lag] for lag in range(1, lags + 1))
    return (s / n) ** 0.5


def test_newey_west_standard_error_of_the_mean_matches_a_hand_computation():
    # exact small case: x = (1, 2, 0, 1), u = (0, 1, -1, 0), gamma_0 = 0.5, gamma_1 = -0.25, gamma_2 = 0
    x = np.array([1.0, 2.0, 0.0, 1.0])
    assert Hd.newey_west_mean_se(x, lags=1) == (1.0, pytest.approx(0.25, abs=1e-15))  # (0.5 + 2 x 0.5 x -0.25) / 4 = 1 / 16
    assert Hd.newey_west_mean_se(x, lags=2)[1] == pytest.approx((1.0 / 24.0) ** 0.5, abs=1e-12)  # (0.5 - 2 x 2/3 x 0.25) / 4
    assert Hd.newey_west_mean_se(x, lags=0)[1] == pytest.approx(np.std(x) / 2.0, abs=1e-15)  # no lag: divisor n
    # a small AR(1) series (phi 0.7): the matrix form equals the loop form, and the overlap makes the error larger than the naive one
    y = _ar1(24, 0.7, 20261027)
    for lags in (1, 3, 6, 23, 40):
        assert Hd.newey_west_mean_se(y, lags=lags)[1] == pytest.approx(_hand_newey_west(list(y), lags), rel=1e-12)  # 40 > n - 1: lags beyond the sample add 0
    assert Hd.newey_west_mean_se(y, lags=6)[1] > Hd.mean_se(y)[1]
    # positions: launches with gaps keep their month distances (0, 1 and 5 apart: only the first two are within 2 lags)
    z = np.array([3.0, 1.0, -1.0])
    u = z - z.mean()
    hand = (u[0] ** 2 + u[1] ** 2 + u[2] ** 2 + 2.0 * (1.0 - 1.0 / 3.0) * u[0] * u[1]) / 9.0
    assert Hd.newey_west_mean_se(z, positions=np.array([0.0, 1.0, 5.0]), lags=2)[1] == pytest.approx(hand**0.5, rel=1e-14)
    with pytest.raises(ValueError):
        Hd.newey_west_mean_se(z, positions=np.array([0.0, 1.0]), lags=2)


def test_a_subset_mean_quotes_the_larger_of_its_hac_and_naive_errors():
    # ten consecutive monthly launches: every pair is inside 60 lags and the deviations sum to zero, so the HAC variance
    # collapses below the naive one and the naive error, itself a lower bound there, is quoted
    x = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 4.0])
    months = np.arange(10.0)
    clustered = Hd.subset_mean_se(x, months, lags=60)
    u = x - x.mean()
    w = np.clip(1.0 - np.abs(months[:, None] - months[None, :]) / 61.0, 0.0, None)
    assert clustered["hac_stderr"] == pytest.approx(float(np.sqrt(u @ w @ u)) / 10.0, rel=1e-12)
    assert clustered["naive_stderr"] == pytest.approx(float(np.std(x, ddof=1)) / np.sqrt(10.0), rel=1e-12)
    assert clustered["hac_stderr"] < clustered["naive_stderr"] and clustered["stderr"] == clustered["naive_stderr"]
    assert clustered["mean"] == pytest.approx(4.0, abs=1e-15) and clustered["span_months"] == 9
    # a positively autocorrelated run of consecutive months: the HAC error is the larger one and is quoted
    y = _ar1(60, 0.8, 11)
    spread = Hd.subset_mean_se(y, np.arange(60.0), lags=12)
    assert spread["stderr"] == spread["hac_stderr"] == Hd.newey_west_mean_se(y, lags=12)[1] and spread["hac_stderr"] > spread["naive_stderr"]
    with pytest.raises(ValueError):
        Hd.subset_mean_se(np.array([1.0]), np.array([0.0]))


def test_newey_west_weights_stay_positive_semi_definite_on_any_subset_of_months():
    rng = np.random.default_rng(7)
    months = np.sort(rng.choice(240, size=60, replace=False)).astype(float)
    eig = np.linalg.eigvalsh(Hd.bartlett_weights(months, 60))
    assert eig.min() > -1e-10
    assert np.all(Hd.month_positions(["2004-09-06", "2004-10-01", "2005-01-03"]) == np.array([0.0, 1.0, 4.0]))


def test_newey_west_ols_slope_matches_a_hand_computation_on_an_ar1_regression():
    x = _ar1(30, 0.8, 3)
    y = 2.0 + 1.5 * x + _ar1(30, 0.6, 4)
    out = Hd.newey_west_ols(y, x, lags=4)
    slope, intercept = np.polyfit(x, y, 1)
    assert out["slope"] == pytest.approx(slope, rel=1e-12) and out["intercept"] == pytest.approx(intercept, rel=1e-12)
    e = y - (out["intercept"] + out["slope"] * x)
    naive = float(np.sqrt(np.sum(e**2) / (len(y) - 2) / np.sum((x - x.mean()) ** 2)))  # the formula of run_hedging.py
    assert out["slope_naive_stderr"] == pytest.approx(naive, rel=1e-12)
    # hand sandwich with loops: Omega = sum_i sum_j w_|i-j| e_i e_j x_i x_j'
    n, lags = len(y), 4
    xs = [(1.0, float(v)) for v in x]
    omega = [[0.0, 0.0], [0.0, 0.0]]
    for i in range(n):
        for j in range(n):
            w = max(0.0, 1.0 - abs(i - j) / (lags + 1.0))
            for a in range(2):
                for b in range(2):
                    omega[a][b] += w * e[i] * e[j] * xs[i][a] * xs[j][b]
    sxx = [[sum(r[a] * r[b] for r in xs) for b in range(2)] for a in range(2)]
    det = sxx[0][0] * sxx[1][1] - sxx[0][1] * sxx[1][0]
    inv = [[sxx[1][1] / det, -sxx[0][1] / det], [-sxx[1][0] / det, sxx[0][0] / det]]
    v11 = sum(inv[1][a] * omega[a][b] * inv[b][1] for a in range(2) for b in range(2))
    assert out["slope_hac_stderr"] == pytest.approx(v11**0.5, rel=1e-10)


def test_the_slv_verdict_is_band_bp_quotable_alone():
    """band_bp.quotable and band_bp.rule decide the SLV verdict; leverage.repricing_check is not read."""
    run_hedging = _run_hedging_script()
    v1_passed_v2_not = {"leverage": {"repricing_check": {"passed": True}}, "band_bp": {"quotable": False, "rule": "repricing_check_v2", "reason": "eta 1.0 beyond tolerance"}}
    v = run_hedging.repricing_verdict(v1_passed_v2_not)
    assert v["quotable"] is False and v["rule"] == "repricing_check_v2" and v["source"] == "model_risk.json band_bp"
    assert "rule repricing_check_v2" in v["reading"] and "eta 1.0 beyond tolerance" in v["reading"]
    v1_failed_v2_quotable = {"leverage": {"repricing_check": {"passed": False}}, "band_bp": {"quotable": True, "rule": "repricing_check_v2"}}
    assert run_hedging.repricing_verdict(v1_failed_v2_quotable)["quotable"] is True
    assert run_hedging.repricing_verdict({})["quotable"] is None and "no band_bp.quotable" in run_hedging.repricing_verdict({})["reading"]
    src = (Path(__file__).resolve().parents[1] / "scripts" / "run_hedging.py").read_text()
    assert '"repricing_check")' not in src and "repricing_check.passed" not in src


# Hedge on exact Black-Scholes paths


def test_black_scholes_hedge_has_zero_mean_and_its_error_shrinks_with_the_rebalancing_interval(bs_note):
    run, spec = bs_note["run"], bs_note["spec"]
    blocks = {f: Hd.frequency_block(run, f, Hd.REBALANCING[f], spec) for f in run.names}
    for f, b in blocks.items():
        assert abs(b["pnl_mean_z"]) <= 2.0, f
        assert b["pnl_mean_within_2se_of_zero"] is True
        assert b["identity_max_abs_error_eur"] < 1e-6, f  # sum of daily P&L = premium - cash flows + hedge gains
    assert blocks["monthly"]["pnl_std_eur"] > blocks["weekly"]["pnl_std_eur"] > blocks["daily"]["pnl_std_eur"]
    for f, b in blocks.items():
        assert 0.4 < b["std_over_theory"] < 2.5, f  # same order of magnitude as discrete-hedging theory
    shares = [r["share"] for r in blocks["daily"]["variance"]["share_by_observation_year"]]
    assert sum(shares) == pytest.approx(1.0, abs=1e-12)  # the observation years partition the steps
    assert 0.0 < blocks["daily"]["variance"]["share_last_year_near_barrier"] < 1.0
    ends = blocks["daily"]["by_end_obs"]
    assert sum(r["n_paths"] for r in ends[: spec.n_obs]) == run.pnl["daily"].size
    assert ends[-1]["n_paths"] + ends[-2]["n_paths"] == ends[spec.n_obs - 1]["n_paths"]  # maturity split by capital loss


def test_discrete_hedging_theory_is_sharp_on_a_one_year_put():
    mkt = flat_market()
    g = Hd.note_grids(mkt, PUT_SPEC, Hd.model_store_times(PUT_SPEC), coupon_rate=0.0, grid=GRID, local_vol=mkt.local_vol)
    times, y, fwd, df = _bs_paths(PUT_SPEC, 4000, 7, mkt)
    run = Hd.simulate_hedge(g, PUT_SPEC, times, y, fwd, df, SPOT, vol=mkt.local_vol)
    for f in ("daily", "weekly"):
        b = Hd.frequency_block(run, f, Hd.REBALANCING[f], PUT_SPEC, with_variance=False)
        assert abs(b["pnl_mean_z"]) <= 2.0
        assert 0.9 < b["std_over_theory"] < 1.1, (f, b["std_over_theory"])


@pytest.mark.parametrize(("sigma_hedge", "sigma_paths"), [(0.25, 0.18), (0.18, 0.25)])
def test_hedge_at_the_wrong_vol_earns_the_price_gap_and_gamma_theta_carries_it(sigma_hedge, sigma_paths):
    """Sign and units of the P&L and of its gamma-theta term (the history decomposition): hedged at sigma_hedge on exact paths at
    sigma_paths, the hedge gains have zero mean whatever the vol, so E[P&L] = N0(sigma_hedge) - N0(sigma_paths); the gamma-theta
    0.5 Gamma_bank S^2 (r^2 - sigma_hedge^2 dt) must carry it (fixed seed: deterministic)."""
    spec = BASE_SPEC.with_(coupon_rate=0.07)
    hedge, paths = flat_market(sigma=sigma_hedge), flat_market(sigma=sigma_paths)
    grids = Hd.note_grids(hedge, spec, Hd.model_store_times(spec), coupon_rate=0.07, grid=GRID, local_vol=hedge.local_vol)
    v_paths = price_pde(paths, spec, grid=GRID, local_vol=paths.local_vol, coupon_rate=0.07).price
    times = np.arange(Hd.TRADING_DAYS_PER_YEAR * spec.maturity_years + 1) / Hd.TRADING_DAYS_PER_YEAR
    fwd, df = hedge.fwd(times), hedge.df(times)  # same rates and dividend yield in both worlds
    perf = simulate_black_scholes(sigma_paths, hedge.fwd, SPOT, times[1:], 4000, seed=13, antithetic=False)
    y = np.concatenate([np.ones((4000, 1)), perf * SPOT / fwd[1:]], axis=1)
    run = Hd.simulate_hedge(grids, spec, times, y, fwd, df, SPOT, vol=hedge.local_vol, rebalancing={"daily": 1})
    expected = grids.initial_value - v_paths
    mean, se = Hd.mean_se(run.pnl["daily"])
    assert abs(expected) > 10.0 * se  # the price gap is resolved
    assert np.sign(mean) == np.sign(expected) == (1.0 if sigma_paths > sigma_hedge else -1.0)  # the bank's book is long gamma here
    assert abs(mean - expected) <= 3.0 * se
    assert 0.9 < float(np.mean(run.gamma_theta)) / expected < 1.1
    assert abs(float(np.mean(run.pnl["daily"] - run.gamma_theta))) < 0.03 * abs(expected)


def test_hedge_is_reproducible_and_costs_enter_linearly(bs_note):
    b = bs_note
    again = Hd.simulate_hedge(b["grids"], b["spec"], b["times"], b["y"], b["fwd"], b["df"], SPOT, vol=b["mkt"].local_vol)
    for f in b["run"].names:
        assert np.array_equal(again.pnl[f], b["run"].pnl[f])
    paths = slice(0, 400)
    base = Hd.simulate_hedge(b["grids"], b["spec"], b["times"], b["y"][paths], b["fwd"], b["df"], SPOT)
    costly = Hd.simulate_hedge(b["grids"], b["spec"], b["times"], b["y"][paths], b["fwd"], b["df"], SPOT, cost_per_contract=1.5)
    for f in base.names:
        np.testing.assert_array_equal(costly.contracts_traded[f], base.contracts_traded[f])
        np.testing.assert_allclose(costly.pnl[f], base.pnl[f] - costly.costs[f], atol=1e-12)
        assert np.all(costly.costs[f] > 0.0) and np.all(base.costs[f] == 0.0)
    assert np.all(base.contracts_traded["daily"] > base.contracts_traded["monthly"])


def test_hedge_refuses_a_time_grid_without_the_observation_dates(bs_note):
    b = bs_note
    keep = np.delete(np.arange(b["times"].size), 252)  # the first observation date (t = 1) removed from the grid
    with pytest.raises(ValueError, match="observation"):
        Hd.simulate_hedge(b["grids"], b["spec"], b["times"][keep], b["y"][:5][:, keep], b["fwd"][keep], b["df"][keep], SPOT)
    with pytest.raises(ValueError, match="still alive"):
        cut = 300  # past the first observation: the paths that did not autocall are alive at the last time
        Hd.simulate_hedge(b["grids"], b["spec"], b["times"][:cut], b["y"][:50, :cut], b["fwd"][:cut], b["df"][:cut], SPOT)


# History


def _synthetic_closes(drift: float, seed: int, n_days: int = 252 * 6) -> pd.Series:
    dates = pd.bdate_range("2010-01-04", periods=n_days)
    r = np.random.default_rng(seed).normal(drift, 0.012, n_days)
    return pd.Series(3000.0 * np.exp(np.cumsum(r)), index=dates)


PROXY = {"sigma": 0.20, "q": 0.02, "r_1y": 0.010, "r_2y": 0.012, "r_3y": 0.014, "r_4y": 0.015, "r_5y": 0.016, "vol_source": "test", "q_source": "test"}


@pytest.mark.parametrize(("drift", "seed"), [(0.0015, 1), (-0.0006, 2)])
def test_history_launch_decomposes_exactly_and_is_reproducible(drift, seed):
    closes = _synthetic_closes(drift, seed)
    launch = closes.index[5]
    out = Hd.hedge_launch(closes, launch, PROXY, BASE_SPEC, 0.98, grid=GRID)
    assert out["initial_value"] == pytest.approx(0.98, abs=1e-12)  # the coupon solved for the target price
    assert out["carry_eur"] is None and out["dividends_realised"] is False
    assert out["pnl_eur"] == pytest.approx(out["gamma_theta_eur"] + out["residual_eur"], abs=1e-9)
    assert abs(out["identity_error_eur"]) < 1e-6
    assert (out["end_obs"] == 1) if drift > 0 else (out["end_obs"] == 5)
    assert out == Hd.hedge_launch(closes, launch, PROXY, BASE_SPEC, 0.98, grid=GRID)  # same launch, same numbers
    # realised dividends: the carry moves the P&L one for one and the decomposition still adds up
    zero = pd.Series(0.0, index=closes.index[1:])
    with_zero = Hd.hedge_launch(closes, launch, PROXY, BASE_SPEC, 0.98, dividend_points=zero, grid=GRID)
    assert with_zero["dividends_realised"] is True and with_zero["carry_eur"] < 0.0  # the long hedge misses the model's dividends
    assert with_zero["pnl_eur"] - out["pnl_eur"] == pytest.approx(with_zero["carry_eur"], rel=1e-9, abs=1e-6)
    assert with_zero["pnl_eur"] == pytest.approx(with_zero["gamma_theta_eur"] + with_zero["carry_eur"] + with_zero["residual_eur"], abs=1e-9)


def test_history_inputs_are_cut_at_the_valuation_date():
    if not (PROCESSED / "sx5e_history.csv").exists() or not (PROCESSED / "ecb_yield_curve.csv").exists():
        pytest.skip("processed SX5E or ECB file absent")
    run_hedging = _run_hedging_script()
    for date in ("2026-10-23", "2021-06-30"):
        inputs, points, _ = run_hedging.load_history_inputs(date)
        last = pd.Timestamp(date)
        for name in ("sx5e", "vstoxx", "zero_curve", "sx5t", "dividend_points"):
            s = getattr(inputs, name)
            assert s is None or s.index.max() <= last, name
        assert points is None or points.index.max() <= last


def test_history_reasons_are_counted_from_the_proxy_rows():
    run_hedging = _run_hedging_script()
    idx = pd.DatetimeIndex(["2001-01-02", "2001-01-03", "2001-02-01", "2005-01-03"])
    proxy = pd.DataFrame({"sigma": [0.2, np.nan, 0.2, 0.2], "q": [0.02, 0.02, np.nan, 0.02]}, index=idx)
    for col in run_hedging.H.rate_columns(BASE_SPEC):
        proxy[col] = [np.nan, np.nan, 0.03, 0.03]
    curve = pd.DataFrame({1.0: [0.03]}, index=pd.DatetimeIndex(["2004-09-06"]))
    text = run_hedging.missing_months_reason(proxy, pd.PeriodIndex(["2001-01", "2001-02"], freq="M"), curve, BASE_SPEC)
    assert "of their 3 candidate dates, 1 lack a VSTOXX vol, 2 lack an ECB curve, 1 lack a dividend yield" in text and "starts on 2004-09-06" in text
    assert run_hedging.missing_months_reason(proxy, pd.PeriodIndex([], freq="M"), curve, BASE_SPEC) is None
    frame = pd.DataFrame({"launch_date": ["2016-01-04", "2016-02-01", "2017-01-02"], "q_source": ["constant", "constant", "dividend_points"]})
    fb = run_hedging.dividend_fallback_block(frame, 0.0226, "2026-10-23")
    assert fb["n_launches"] == 2 and fb["launch_dates"] == ["2016-01-04", "2016-02-01"] and "2026-10-23 snapshot" in fb["reading"]
    assert run_hedging.history_assumptions({"computed": True, "dividend_yield_fallback": fb})[0].startswith("History dividend yield: 2 launch(es)")
    assert run_hedging.history_assumptions({"computed": False, "reason": "skipped"}) == []


def test_slv_expected_cost_is_the_price_gap_of_the_legs():
    run_hedging = _run_hedging_script()
    rng = np.random.default_rng(4)
    a_lv, k_lv = rng.normal(0.88, 0.1, 5000), rng.normal(1.55, 0.3, 5000)
    a_slv, k_slv = a_lv + rng.normal(0.004, 0.01, 5000), k_lv + rng.normal(0.01, 0.02, 5000)
    c_lv, _ = run_hedging._coupon_influence(a_lv, k_lv)
    c_slv, _ = run_hedging._coupon_influence(a_slv, k_slv)
    c = 0.067
    lhs = (a_lv.mean() - a_slv.mean()) + c * (k_lv.mean() - k_slv.mean())
    rhs = (c_slv - c_lv) * k_slv.mean() + (c - c_lv) * (k_lv.mean() - k_slv.mean())
    assert lhs == pytest.approx(rhs, abs=1e-12)


# Published metrics


def _risk_json(coupon: float = 0.067, spot: float = 6068.22, valuation_date: str = "2026-10-23") -> dict:
    """The keys of risk.json the FESX cross-check reads."""
    return {
        "market": {"valuation_date": valuation_date, "spot": spot},
        "coupon": {"value": coupon, "stderr": None, "source": "results/metrics/pricing.json: coupon_quoted"},
        "hedges_per_10m": {"delta": {"contracts": 96.2, "contracts_stderr": 0.9, "spot": spot}},
    }


@pytest.mark.parametrize(
    "risk, why",
    [
        (_risk_json(coupon=0.0675), "prices the note at the coupon 0.0675, this run at 0.067"),
        (_risk_json(spot=6000.0), "is at the spot 6000.0, this run at 6068.22"),
        ({k: v for k, v in _risk_json().items() if k != "coupon"}, "prices the note at the coupon None"),
        (_risk_json(valuation_date="2026-10-22"), "is on the market of 2026-10-22"),
    ],
)
def test_fesx_cross_check_refuses_risk_json_of_another_note(risk, why):
    """Same valuation date is not enough: risk.json at another coupon (pricing.json re-run on the date) or spot gives a reason, not
    a comparison of two different notes; the same note gives the block."""
    rh = _run_hedging_script()
    out = rh.fesx_vs_risk_json(risk, None, "2026-10-23", 0.067, 6068.22, 93.8)
    assert out["computed"] is False and why in out["reason"] and "pde_here" not in out
    same = rh.fesx_vs_risk_json(_risk_json(), None, "2026-10-23", 0.067, 6068.22, 93.8)
    assert same == {"risk_json_contracts": 96.2, "risk_json_contracts_stderr": 0.9, "pde_here": 93.8, "reading": same["reading"]} and "computed" not in same
    assert rh.fesx_vs_risk_json(None, "results/metrics/risk.json not found", "2026-10-23", 0.067, 6068.22, 93.8) == {"computed": False, "reason": "results/metrics/risk.json not found"}


def test_published_fesx_cross_check_compares_the_same_note():
    """A computed cross-check in hedging.json sits next to a risk.json of the same date, coupon and spot."""
    hpath, rpath = METRICS / "hedging.json", METRICS / "risk.json"
    if not (hpath.exists() and rpath.exists()):
        pytest.skip("results/metrics/hedging.json or risk.json missing")
    d, risk = json.loads(hpath.read_text()), json.loads(rpath.read_text())
    block = d["model_world"].get("initial_fesx_contracts_vs_risk_json") or {}
    if block.get("computed", True) is False or d["valuation_date"] != risk["market"]["valuation_date"]:
        pytest.skip(f"cross-check not computed or risk.json of another date ({block.get('reason')})")
    assert risk["coupon"]["value"] == d["settings"]["coupon"] and block["risk_json_contracts"] == risk["hedges_per_10m"]["delta"]["contracts"]


def test_published_hedging_metrics_are_consistent():
    path = METRICS / "hedging.json"
    if not path.exists():
        pytest.skip("results/metrics/hedging.json missing: run scripts/run_hedging.py")
    d = json.loads(path.read_text())
    for key in ("valuation_date", "settings", "assumptions", "generated_by"):
        assert d.get(key), key
    m = d["model_world"]
    if m.get("computed"):
        for f, b in m["by_frequency"].items():
            assert b["pnl_mean_within_2se_of_zero"] == (abs(b["pnl_mean_z"]) <= 2.0), f
            assert b["identity_max_abs_error_eur"] < 1e-3, f
            assert sum(r["n_paths"] for r in b["by_end_obs"] if r["end"].startswith("obs_")) == d["settings"]["n_paths"]
        assert m["std_decreases_monthly_weekly_daily"] == all(o["std_slower_eur"] > o["std_faster_eur"] for o in m["std_ordering"])
    s = d["slv_world"]
    if s.get("computed"):
        assert (s["status"] == "indicative") == bool(s["indicative_reasons"])
        assert all("model_risk.json" in r for r in s["indicative_reasons"])
        if "repricing_verdict" in s:  # optional block: some files carry the repricing verdict
            assert (s["status"] == "indicative") == (s["repricing_verdict"]["quotable"] is not True)
            assert s["repricing_verdict"]["source"] == "model_risk.json band_bp"
    else:
        assert s["reason"]
    h = d["history"]
    if h.get("computed"):
        rows = h["per_launch"]
        assert len(rows) == h["n_launches"] and h["first_launch"] == rows[0]["launch_date"]
        for r in rows:
            assert r["pnl_eur"] == pytest.approx(r["gamma_theta_eur"] + (r["carry_eur"] or 0.0) + r["residual_eur"], abs=1e-6), r["launch_date"]
        worst = sorted(rows, key=lambda r: r["pnl_eur"])[: len(h["worst_launches"])]
        assert [r["launch_date"] for r in h["worst_launches"]] == [r["launch_date"] for r in worst]
        assert "FLAT-VOL SIMPLIFICATION" in h["label"] and "docs/data_sources.md" in h["label"]
        assert all(r["launch_date"] <= d["valuation_date"] and r["end_date"] <= d["valuation_date"] for r in rows)
        vg = h["vol_gap"]
        assert vg["reading"].startswith(f"the hedged book {'gains' if vg['ols_slope_eur_per_vol_point'] > 0 else 'loses'} ")
        if "hac" in h:  # HAC standard errors, recomputed from the published launches to rounding
            hac, lags = h["hac"], h["hac"]["lags_months"]
            pnl = np.array([r["pnl_eur"] for r in rows])
            months = Hd.month_positions([r["launch_date"] for r in rows])
            assert lags == Hd.HAC_LAGS_MONTHS and h["pnl"]["stderr"] == pytest.approx(Hd.newey_west_mean_se(pnl, months, lags)[1], rel=1e-9)
            assert h["pnl"]["stderr"] == hac["pnl_mean_stderr"] and hac["pnl_mean_stderr_by_lags"][str(lags)] == pytest.approx(hac["pnl_mean_stderr"], rel=1e-12)
            assert h["pnl"]["z"] == pytest.approx(h["pnl"]["mean_eur"] / h["pnl"]["stderr"], rel=1e-12) and h["pnl"]["naive_stderr"] == hac["pnl_mean_naive_stderr"]
            assert vg["ols_slope_stderr"] == pytest.approx(Hd.newey_west_ols(pnl, np.array([r["vol_gap_vol_points"] for r in rows]), months, lags)["slope_hac_stderr"], rel=1e-9)
            for block in (h["decomposition"]["gamma_theta"], h["decomposition"]["residual"], *vg["binned"]):
                assert block["stderr"] > 0.0 and block["naive_stderr"] > 0.0
            assert "Newey-West HAC" in h["standard_errors"] and any("Newey-West HAC" in a for a in d["assumptions"])
            gaps = np.array([r["vol_gap_vol_points"] for r in rows])
            loss = np.array([bool(r["capital_loss"]) for r in rows])
            subsets = [((gaps >= b["vol_gap_from"]) & (gaps < b["vol_gap_to"]), b) for b in vg["binned"]]
            subsets += [(loss if k == "capital_loss" else ~loss, v) for k, v in h["by_capital_loss"].items() if "stderr" in v]
            for mask, block in subsets:
                if "hac_stderr" in block:  # subset rule: the larger of the subset's HAC and naive errors, both recomputed
                    assert block["hac_stderr"] == pytest.approx(Hd.newey_west_mean_se(pnl[mask], months[mask], lags)[1], rel=1e-9)
                    assert block["naive_stderr"] == pytest.approx(Hd.mean_se(pnl[mask])[1], rel=1e-9) and "subset_rule" in hac
                    assert block["stderr"] == max(block["hac_stderr"], block["naive_stderr"])
        if "dividend_yield_fallback" in h:  # optional block: not every file carries it
            fb = h["dividend_yield_fallback"]
            assert fb["launch_dates"] == [r["launch_date"] for r in rows if r["q_source"] == "constant"] and fb["n_launches"] == len(fb["launch_dates"])
            assert (fb["n_launches"] > 0) == any("history.dividend_yield_fallback" in a for a in d["assumptions"])
    else:
        assert h["reason"]
