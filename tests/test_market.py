import hashlib
import json
import shutil
import sys
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr

from autocall.data.store import today_utc
from autocall.market import MarketSnapshot, load_market
from autocall.market.curves import DiscountCurve, ForwardCurve, parity_regression
from autocall.market.eurex import (
    DEFAULT_VALUATION_DATE,
    RAW_DIR,
    SPOT_SOURCES,
    SX5E_HISTORY_FILE,
    OptionChain,
    latest_available_date,
    list_available_dates,
    listed_monthly_expiries,
    load_eurex,
    load_snapshot_dir,
    official_close,
    raw_dir_for,
)
from autocall.market.implied import black76_digital, black76_price, black76_vega, implied_vol
from autocall.market.localvol import LocalVol, LocalVolSettings, dupire_components
from autocall.market import snapshot as snapshot_module
from autocall.market.snapshot import (
    CALIBRATION_KEYS,
    COMPACT_KEYS,
    LATEST_POINTER_NAME,
    PROCESSED_PATH,
    RECORD_COMPACT,
    RECORD_FULL,
    Calibration,
    business_days_between,
    calibration_summary,
    fit_rmse_vol_points,
    list_processed_dates,
    list_record_kinds,
    load_record,
    plan_calibration_dates,
    processed_path,
    read_latest_pointer,
    record_kind,
    resolve_market_date,
    validate_record,
    write_compact_record,
    write_latest_pointer,
)
from autocall.market.ssvi import (
    SSVIParams,
    SSVISurface,
    SVIThetaParams,
    SVIThetaSurface,
    arbitrage_check,
    eta_max,
)

HAVE_RAW = (RAW_DIR / "overview.json").exists()
HAVE_MARKET = PROCESSED_PATH.exists() or HAVE_RAW
# Raw Eurex archive of the committed snapshot: git-ignored, and the Eurex API serves the last 21 business days only.
RAW_EUREX_OVERVIEW = f"data/raw/eurex/{DEFAULT_VALUATION_DATE:%Y%m%d}/overview.json"


@pytest.fixture(scope="module")
def snap() -> MarketSnapshot:
    """The committed snapshot (pinned to DEFAULT_VALUATION_DATE so that the fitted-snapshot tests stay reproducible)."""
    if not HAVE_MARKET:
        pytest.skip(f"neither {PROCESSED_PATH.name} (committed under data/processed) nor the raw Eurex archive {RAW_EUREX_OVERVIEW} exists")
    return load_market(DEFAULT_VALUATION_DATE)


# Black-76 and parity


def _synthetic_chain(df, F, T, rounding=None):
    K = np.arange(4000.0, 8001.0, 50.0)
    sig = 0.18 - 0.12 * np.log(K / F) + 0.1 * np.log(K / F) ** 2
    c = black76_price(F, K, T, sig, df, True)
    p = black76_price(F, K, T, sig, df, False)
    if rounding:
        c, p = np.round(c / rounding) * rounding, np.round(p / rounding) * rounding
    z = np.zeros_like(K)
    return OptionChain(date(2028, 12, 15), T, K, c, p, z, z)


def test_parity_recovers_known_df_and_forward():
    df, F, T = 0.9307, 6176.75, 2.148
    fit = parity_regression(_synthetic_chain(df, F, T), spot=6068.22)
    assert fit.df == pytest.approx(df, rel=1e-12)
    assert fit.fwd == pytest.approx(F, rel=1e-12)
    assert fit.max_abs_residual < 1e-8


def test_parity_with_tick_rounding_stays_close():
    df, F, T = 0.8406, 6427.43, 5.159
    fit = parity_regression(_synthetic_chain(df, F, T, rounding=0.1), spot=6068.22)
    assert abs(fit.df - df) < 5 * fit.se_df + 1e-6
    assert abs(fit.fwd - F) < 5 * fit.se_fwd + 1e-3
    assert fit.max_abs_residual <= 0.1  # two half-ticks


def test_implied_vol_round_trip():
    rng = np.random.default_rng(0)
    n = 4000
    F = rng.uniform(1000, 9000, n)
    K = F * np.exp(rng.uniform(-1.5, 0.8, n))
    T = rng.uniform(0.02, 10.0, n)
    sig = rng.uniform(0.05, 0.9, n)
    df = np.exp(-0.03 * T)
    otm = K >= F
    price = black76_price(F, K, T, sig, df, otm)
    ok = price > 1e-10 * F
    iv = implied_vol(price[ok], F[ok], K[ok], T[ok], df[ok], otm[ok])
    np.testing.assert_allclose(iv, sig[ok], rtol=0, atol=1e-10)
    # in the money: the vol information sits in the time value (= OTM price by parity)
    itm = black76_price(F, K, T, sig, df, ~otm)
    big = price > 1e-4 * F
    iv_itm = implied_vol(itm[big], F[big], K[big], T[big], df[big], ~otm[big])
    np.testing.assert_allclose(iv_itm, sig[big], rtol=0, atol=1e-7)
    # outside the no-arbitrage bounds: NaN
    bad = implied_vol(np.array([0.0, 2.0 * F[0]]), F[0], K[0], T[0], df[0], True)
    assert np.isnan(bad).all()


def test_implied_vol_is_nan_when_the_root_lies_outside_the_bracket():
    """A price inside the no-arbitrage bounds but above the Black-76 price at sigma = 10 (a deep in-the-money one-day call
    with more time value than any vol gives) or below the one at 1e-6 gives NaN, not the bracket edge; a price on the
    edge itself still inverts to it."""
    F, T, df = 6000.0, 1 / 365, 0.9999
    K = np.array([1000.0, 6000.0])
    at_top = black76_price(F, K[0], T, 10.0, df, True)
    at_bottom = black76_price(F, K[1], T, 1e-6, df, True)
    beyond = np.array([df * (F - K[0]) + 0.8, 0.5 * at_bottom])
    assert at_top < beyond[0] < df * F and 0.0 < beyond[1] < at_bottom  # inside the no-arbitrage bounds
    assert np.isnan(implied_vol(beyond, F, K, T, df, True)).all()
    np.testing.assert_allclose(implied_vol(np.array([at_top, at_bottom]), F, K, T, df, True), [10.0, 1e-6], rtol=1e-9)


def test_black76_parity_vega_and_digital():
    F, K, T, s, df = 6100.0, np.array([5000.0, 6100.0, 7000.0]), 1.5, 0.2, 0.95
    c, p = black76_price(F, K, T, s, df, True), black76_price(F, K, T, s, df, False)
    np.testing.assert_allclose(c - p, df * (F - K), atol=1e-9)
    h = 1e-5
    vega_fd = (black76_price(F, K, T, s + h, df) - black76_price(F, K, T, s - h, df)) / (2 * h)
    np.testing.assert_allclose(black76_vega(F, K, T, s, df), vega_fd, rtol=1e-7)
    dk = 1e-3
    dig_fd = -(black76_price(F, K + dk, T, s, df) - black76_price(F, K - dk, T, s, df)) / (2 * dk)
    np.testing.assert_allclose(black76_digital(F, K, T, s, df), dig_fd, rtol=1e-6)




def test_curves_interpolation_and_extrapolation():
    times = np.array([0.5, 1.0, 3.0])
    dfs = np.array([0.985, 0.97, 0.905])
    dc = DiscountCurve(times, dfs)
    assert float(dc(0.0)) == 1.0
    np.testing.assert_allclose(dc(times), dfs, rtol=1e-12)
    # log-linear between pillars and flat forward after the last one
    np.testing.assert_allclose(np.log(dc(2.0)), 0.5 * (np.log(dfs[1]) + np.log(dfs[2])), rtol=1e-12)
    f_last = (np.log(dfs[1]) - np.log(dfs[2])) / 2.0
    np.testing.assert_allclose(np.log(dc(3.0)) - np.log(dc(5.0)), 2.0 * f_last, rtol=1e-12)
    fc = ForwardCurve(6000.0, times, np.array([6010.0, 6030.0, 6100.0]))
    assert float(fc(0.0)) == 6000.0
    np.testing.assert_allclose(fc(times), [6010.0, 6030.0, 6100.0], rtol=1e-12)


# surfaces


def _ssvi(rho_0=-0.6, rho_inf=-0.6, scale=1.0, gamma=0.45):
    times = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
    theta = 0.18**2 * times * (1 + 0.02 * np.arange(5))
    eta = 0.8 * eta_max(max(abs(rho_0), abs(rho_inf)), gamma)
    return SSVISurface(SSVIParams(times, theta, rho_0, rho_inf, scale, eta, gamma))


def _svi_theta():
    times = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
    theta = 0.18**2 * times * (1 + 0.02 * np.arange(5))
    return SVIThetaSurface(SVIThetaParams(times, theta, 1.6, 0.58, 4.0, 0.55, -0.01, -0.25, -0.19, 0.03))


@pytest.mark.parametrize("make", [_ssvi, lambda: _ssvi(-0.7, -0.5, 0.03), _svi_theta])
def test_surface_derivatives_match_finite_differences(make):
    s = make()
    rng = np.random.default_rng(1)
    k = rng.uniform(-1.5, 0.7, 300)
    T = rng.uniform(0.03, 6.0, 300)  # includes extrapolation after the last pillar
    w, w_k, w_kk, w_T = s.derivatives(k, T)
    h = 1e-5
    np.testing.assert_allclose(w_k, (s.total_variance(k + h, T) - s.total_variance(k - h, T)) / (2 * h), rtol=1e-6, atol=1e-9)
    h = 1e-4
    w_kk_fd = (s.total_variance(k + h, T) - 2 * w + s.total_variance(k - h, T)) / h**2
    np.testing.assert_allclose(w_kk, w_kk_fd, rtol=1e-4, atol=1e-6)
    ht = 1e-6
    w_T_fd = (s.total_variance(k, T + ht) - s.total_variance(k, T - ht)) / (2 * ht)
    np.testing.assert_allclose(w_T, w_T_fd, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(s.total_variance(0.0, s.params.times), s.params.theta, rtol=1e-12)


def test_svi_theta_nests_ssvi_exactly():
    base = _ssvi()
    emb = SVIThetaSurface(SVIThetaParams.from_ssvi(base.params))
    k, T = np.linspace(-2, 1, 41), np.array([[0.05], [0.7], [3.0], [5.0]])  # up to the last pillar
    for a, b in zip(base.derivatives(k, T), emb.derivatives(k, T)):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)


def test_svi_theta_shape_is_frozen_after_last_pillar():
    s = _svi_theta()
    k, T_last = np.linspace(-3.0, 2.5, 56), float(s.params.times[-1])
    w_last = s.total_variance(k, T_last)
    for T in (T_last + 0.3, T_last + 4.0):
        w, w_k, w_kk, w_T = s.derivatives(k, T)
        np.testing.assert_allclose(w - w_last, s.theta(T) - s.params.theta[-1], rtol=1e-12)
        np.testing.assert_allclose(w_T, s.dtheta_dT(T), rtol=1e-12)  # parallel in k: calendar-free
        np.testing.assert_allclose(w_k, s.derivatives(k, T_last)[1], rtol=1e-12)


def test_ssvi_with_theorem_bounds_passes_arbitrage_check():
    assert arbitrage_check(_ssvi())["passed"]


def test_theta_extrapolation_stays_increasing_when_pchip_end_slope_is_zero():
    # last forward variance much smaller than the previous one: PCHIP's end slope is clipped to 0
    times = np.array([0.5, 1.0, 2.0, 3.0])
    theta = np.array([0.02, 0.04, 0.10, 0.101])
    s = SSVISurface(SSVIParams(times, theta, -0.6, -0.6, 1.0, 0.5, 0.45))
    assert s._dpchip(3.0) == 0.0
    np.testing.assert_allclose(s.dtheta_dT(4.0), (0.101 - 0.10) / 1.0, rtol=1e-12)
    assert np.all(np.diff(s.theta(np.linspace(0.0, 6.0, 601))) > 0)


# Dupire


class _Flat:
    def __init__(self, sigma):
        self.sigma = sigma

    def derivatives(self, k, T):
        k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
        w = self.sigma**2 * T
        return w, np.zeros_like(w), np.zeros_like(w), np.full_like(w, self.sigma**2)

    def implied_vol(self, k, T):
        return np.full(np.broadcast(np.asarray(k), np.asarray(T)).shape, self.sigma)


class _TermStructure(_Flat):
    """Skewless w(k, T) = a T + b T^2: forward variance a + 2 b T."""

    def __init__(self, a, b):
        self.a, self.b = a, b

    def derivatives(self, k, T):
        k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
        z = np.zeros_like(T)
        return self.a * T + self.b * T**2, z, z, self.a + 2 * self.b * T


def test_dupire_on_flat_surface_is_flat():
    lv = LocalVol(_Flat(0.23), LocalVolSettings(t_min=1e-4))
    k = np.linspace(-2.5, 1.2, 50)
    for t in (0.0, 0.3, 2.0, 7.0):
        np.testing.assert_allclose(lv.exact(k, t), 0.23, rtol=1e-14)
    lv.tabulate()
    np.testing.assert_allclose(lv(k, 1.234), 0.23, rtol=1e-13)


def test_dupire_skewless_term_structure_gives_forward_variance():
    a, b = 0.03, 0.002
    lv = LocalVol(_TermStructure(a, b), LocalVolSettings(t_min=1e-4))
    k = np.linspace(-1.0, 0.5, 7)
    for t in (0.25, 1.0, 4.0):
        np.testing.assert_allclose(lv.exact(k, t) ** 2, a + 2 * b * t, rtol=1e-13)


def _norm_call(k, w):
    sw = np.sqrt(w)
    d1 = -k / sw + 0.5 * sw
    return ndtr(d1) - np.exp(k) * ndtr(d1 - sw)


def test_dupire_matches_price_space_finite_differences(snap):
    """sigma^2 = 2 dc/dT / (d2c/dk2 - dc/dk) for the forward-normalised call c(k, T)."""
    s = snap.surface
    for t in (0.5, 1.0, 3.0, 5.0):
        k = np.linspace(-0.6, 0.3, 10) * np.sqrt(t)
        hk, ht = 1e-3, 1e-4
        c = lambda kk, tt: _norm_call(kk, s.total_variance(kk, tt))  # noqa: E731
        c_T = (c(k, t + ht) - c(k, t - ht)) / (2 * ht)
        c_k = (c(k + hk, t) - c(k - hk, t)) / (2 * hk)
        c_kk = (c(k + hk, t) - 2 * c(k, t) + c(k - hk, t)) / hk**2
        w_T, g = dupire_components(s, k, t)
        np.testing.assert_allclose(w_T / g, 2 * c_T / (c_kk - c_k), rtol=2e-4)


def test_local_vol_table_handles_t0_and_clamps(snap):
    k = np.linspace(-4.0, 2.0, 101)
    k_copy = k.copy()
    v0 = snap.local_vol(k, 0.0)
    assert np.array_equal(k, k_copy)
    assert np.isfinite(v0).all()
    lv = snap.local_vol_model
    np.testing.assert_allclose(v0, lv.table(k, lv.settings.t_min), rtol=1e-12)
    st = lv.settings
    assert (v0 >= st.floor).all() and (v0 <= st.cap).all()


def test_local_vol_table_close_to_exact_where_paths_go(snap):
    lv = snap.local_vol_model
    for t in (1 / 52, 0.5, 1.0, 2.0, 3.0, 5.0, 9.5):
        sd = float(snap.surface.implied_vol(0.0, t)) * np.sqrt(t)
        k = -0.5 * sd**2 + np.linspace(-4 * sd, 4 * sd, 997)  # 4 sd of ln(S/F) under the forward measure
        assert lv.settings.k_min <= k.min() and k.max() <= lv.settings.k_max
        assert np.max(np.abs(lv.table(k, t) - lv.exact(k, t))) < 1e-3  # 0.1 vol point


# fitted snapshot


def test_fitted_surface_passes_arbitrage_checks(snap):
    res = arbitrage_check(snap.surface)
    assert res["passed"], res
    st = snap.lv_settings  # the whole local vol table domain
    wide = arbitrage_check(snap.surface, k=np.linspace(st.k_min, st.k_max, 241), T=np.linspace(0.005, st.t_max, 400))
    assert wide["passed"], wide


def test_quotes_are_filtered_otm(snap):
    q, f = snap.quotes, snap.quote_filter
    F = snap.fwd(q.T)
    assert np.array_equal(q.is_call, q.K >= F)
    assert (q.price >= f.min_premium).all()
    lo, hi = f.bounds(q.T)
    assert ((q.k >= lo - 1e-12) & (q.k <= hi + 1e-12)).all()
    np.testing.assert_allclose(black76_price(F, q.K, q.T, q.iv, snap.df(q.T), q.is_call), q.price, atol=1e-7)


def test_json_round_trip(snap, tmp_path):
    path = snap.to_json(tmp_path / "m.json")
    back = MarketSnapshot.from_json(path)
    assert back.to_dict() == snap.to_dict()
    T = np.linspace(0.0, 9.5, 77)
    np.testing.assert_array_equal(back.df(T), snap.df(T))
    np.testing.assert_array_equal(back.fwd(T), snap.fwd(T))
    k = np.linspace(-1.5, 0.7, 23)
    np.testing.assert_array_equal(back.surface.implied_vol(k[:, None], T[1:]), snap.surface.implied_vol(k[:, None], T[1:]))
    for t in (0.0, 1.0, 4.9):
        np.testing.assert_array_equal(back.local_vol(k, t), snap.local_vol(k, t))


def test_rate_and_dividend_bumps(snap):
    T = np.linspace(0.0, 9.5, 50)
    d = 0.01
    r = snap.bumped(rate_shift=d)
    np.testing.assert_allclose(r.df(T), snap.df(T) * np.exp(-d * T), rtol=1e-12)
    np.testing.assert_allclose(r.fwd(T), snap.fwd(T) * np.exp(d * T), rtol=1e-12)
    assert r.surface is snap.surface  # sticky moneyness by default
    q = snap.bumped(div_shift=d)
    np.testing.assert_allclose(q.df(T), snap.df(T), rtol=0)
    np.testing.assert_allclose(q.fwd(T), snap.fwd(T) * np.exp(-d * T), rtol=1e-12)
    both = snap.bumped(rate_shift=d, div_shift=d)
    np.testing.assert_allclose(both.fwd(T), snap.fwd(T), rtol=1e-12)


def test_vol_bump_is_parallel_on_quotes_then_refit(snap):
    d = 0.01
    b = snap.bumped(vol_shift=d)
    np.testing.assert_allclose(b.quotes.iv, snap.quotes.iv + d, rtol=0, atol=1e-15)
    T = np.linspace(0.0, 9.5, 20)
    np.testing.assert_array_equal(b.df(T), snap.df(T))
    np.testing.assert_array_equal(b.fwd(T), snap.fwd(T))
    q = snap.quotes
    change = b.surface.implied_vol(q.k, q.T) - snap.surface.implied_vol(q.k, q.T)
    assert abs(change.mean() - d) < 2e-4
    assert np.abs(change - d).max() < 2e-3
    assert arbitrage_check(b.surface)["passed"]
    assert b.local_vol_model is not snap.local_vol_model
    assert b.refit is not None and b.refit.success
    # ATM vol of every pillar moves by about the shift
    base, new = snap.surface.params, b.surface.params
    np.testing.assert_allclose(np.sqrt(new.theta / new.times), np.sqrt(base.theta / base.times) + d, atol=2e-3)


def test_sticky_strike_rate_bump_keeps_vol_per_strike(snap):
    b = snap.bumped(rate_shift=0.01, sticky="strike")
    K = snap.spot * np.array([0.6, 0.8, 1.0, 1.2])
    for T in (1.0, 3.0, 5.0):
        np.testing.assert_allclose(b.implied_vol_strike(K, T), snap.implied_vol_strike(K, T), atol=1e-3)
    np.testing.assert_array_equal(b.quotes.K, snap.quotes.K)


@pytest.mark.parametrize("kw", [dict(rate_shift=0.01), dict(div_shift=-0.01, vol_shift=0.01), dict(rate_shift=0.01, sticky="strike")])
def test_bumped_quotes_stay_consistent_with_bumped_curves(snap, kw):
    b = snap.bumped(**kw)
    q = b.quotes
    F, DF = b.fwd(q.T), b.df(q.T)
    np.testing.assert_allclose(q.k, np.log(q.K / F), rtol=0, atol=1e-12)
    assert np.array_equal(q.is_call, q.K >= F)
    np.testing.assert_allclose(black76_price(F, q.K, q.T, q.iv, DF, q.is_call), q.price, rtol=1e-12)
    if kw.get("sticky", "moneyness") == "moneyness":
        np.testing.assert_array_equal(q.k, snap.quotes.k)


def test_to_json_stamps_written_at_and_the_file_path(snap, tmp_path):
    path = processed_path(snap.valuation_date, tmp_path)
    assert path.name == "market_20261023.json"
    before = datetime.now(timezone.utc)
    assert snap.to_json(path) == path and snap.path == path
    assert snap.written_at is not None and snap.written_at.tzinfo is not None
    assert before.replace(microsecond=0) <= snap.written_at <= datetime.now(timezone.utc)
    back = MarketSnapshot.from_json(path)
    assert back.path == path and back.written_at == snap.written_at
    assert "written_at" not in back.to_dict()  # file metadata, not snapshot content
    # a file without the stamp: the file's modification time is used
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps(snap.to_dict()))
    old = MarketSnapshot.from_json(legacy)
    assert old.written_at is not None and old.written_at.tzinfo is not None
    assert snap.bumped(rate_shift=0.01).path is None  # a bumped snapshot is not the file


# valuation dates, processed files, pointer


def _write_eurex_archive(root, dates: list[str], spot: float | None = 5000.0) -> None:
    """Synthetic Eurex archive: per date, overview.json and two expiries with a few strikes.
    `spot` > 0 is written with float noise (as the real files); 0.0 as is (Eurex's value on past business dates); None leaves the header without the field.
    """
    for d in dates:
        folder = root / d
        folder.mkdir(parents=True)
        header = {} if spot is None else {"underlyingClosingPrice": spot + 1e-10 if spot > 0 else spot}
        year = int(d[:4]) + 1
        # the overview lists the expiries on offer: the two monthlies, a weekly (ignored) and an already expired monthly
        rows = [{"date": f"{year}0319", "contractType": "M"}, {"date": f"{year}1217", "contractType": "M"}, {"date": f"{year}0312", "contractType": "W"}, {"date": "20200117", "contractType": "M"}]
        (folder / "overview.json").write_text(json.dumps({"header": header, "dataRows": rows}))
        for expiry, base in ((f"{year}0319", 300.0), (f"{year}1217", 500.0)):
            rows_c = [{"strike": 4500.0, "dSettle": base + 400, "openInterest": 10}, {"strike": 5000.0, "dSettle": base, "openInterest": 20}, {"strike": 5500.0, "dSettle": 0.0}]
            rows_p = [{"strike": 4500.0, "dSettle": base - 200, "openInterest": 5}, {"strike": 5000.0, "dSettle": base - 30}, {"strike": 5500.0, "dSettle": base + 400}]
            (folder / f"oesx_{expiry}.json").write_text(json.dumps({"dataRowsCall": rows_c, "dataRowsPut": rows_p}))


def test_synthetic_eurex_archive_lists_dates_and_loads_chains(tmp_path):
    archive = tmp_path / "eurex"
    _write_eurex_archive(archive, ["20260105", "20260112"])
    (archive / "notes").mkdir()  # not a date
    (archive / "20260101").mkdir()  # no overview.json, no oesx files: not a snapshot
    assert list_available_dates(archive) == [date(2026, 1, 5), date(2026, 1, 12)]
    assert latest_available_date(archive) == date(2026, 1, 12)
    assert list_available_dates(tmp_path / "absent") == []
    chains = load_snapshot_dir(date(2026, 1, 5), archive)
    assert [c.expiry.isoformat() for c in chains] == ["2027-03-19", "2027-12-17"]
    assert chains[0].T == pytest.approx((date(2027, 3, 19) - date(2026, 1, 5)).days / 365.0)
    assert chains[0].strikes.tolist() == [4500.0, 5000.0, 5500.0]
    assert np.isnan(chains[0].call[2]) and chains[0].put[2] == 700.0  # zero call settlement dropped, put kept
    assert chains[0].call_oi.tolist() == [10.0, 20.0, 0.0]
    # the same date through load_eurex, by date string, by folder (date read from the folder name), and the newest by default
    assert load_eurex(valuation_date="2026-01-05", archive=archive).spot == 5000.0
    assert load_eurex(raw_dir=archive / "20260112").valuation_date == date(2026, 1, 12)
    assert load_eurex(archive=archive).valuation_date == date(2026, 1, 12)
    assert raw_dir_for("2026-01-12", archive) == archive / "20260112"
    with pytest.raises(FileNotFoundError, match=r"2026-01-07.*archived dates: 2026-01-05, 2026-01-12"):
        load_snapshot_dir(date(2026, 1, 7), archive)
    with pytest.raises(FileNotFoundError):
        latest_available_date(tmp_path / "absent")
    (tmp_path / "nodate").mkdir()
    with pytest.raises(ValueError, match="YYYYMMDD"):
        load_eurex(raw_dir=tmp_path / "nodate")


def _write_history_csv(path, rows: list[tuple[str, float, str]]) -> None:
    path.write_text("date,close,source\n" + "".join(f"{d},{c},{s}\n" for d, c, s in rows))


def test_zero_header_spot_falls_back_to_the_official_close_or_raises(tmp_path):
    archive = tmp_path / "eurex"
    _write_eurex_archive(archive, ["20260105", "20260112"], spot=0.0)
    history = tmp_path / "sx5e_history.csv"
    _write_history_csv(history, [("2026-01-05", 5123.45, "yahoo"), ("2026-01-06", 5130.0, "stoxx_3m")])
    data = load_eurex(valuation_date="2026-01-05", archive=archive, history_path=history)
    assert data.spot == 5123.45 and data.spot_source == "sx5e_history" and data.spot_source in SPOT_SOURCES
    assert official_close("2026-01-05", history) == 5123.45 and official_close(date(2026, 1, 12), history) is None
    assert official_close("2026-01-05", tmp_path / "absent.csv") is None and official_close("2026-01-05", None) is None
    # not in the history: no spot and no silent zero
    with pytest.raises(ValueError, match=r"no spot for 2026-01-12.*underlyingClosingPrice 0\.0.*fetch_data\.py"):
        load_eurex(valuation_date="2026-01-12", archive=archive, history_path=history)
    with pytest.raises(ValueError, match="no spot for 2026-01-05"):
        load_eurex(valuation_date="2026-01-05", archive=archive, history_path=None)
    _write_eurex_archive(tmp_path / "nofield", ["20260105"], spot=None)
    assert load_eurex(valuation_date="2026-01-05", archive=tmp_path / "nofield", history_path=history).spot == 5123.45
    with pytest.raises(ValueError, match="underlyingClosingPrice None"):
        load_eurex(valuation_date="2026-01-05", archive=tmp_path / "nofield", history_path=None)
    # a broken history is a contract error, never a fallback to the zero header
    history.write_text("date,close,source\n2026-01-05,0.0,yahoo\n")
    with pytest.raises(ValueError, match="non-positive"):
        load_eurex(valuation_date="2026-01-05", archive=archive, history_path=history)
    # a positive header wins (rounded to the published two decimals) and the history is not read
    _write_eurex_archive(tmp_path / "eurex2", ["20260105"], spot=5000.0)
    good = load_eurex(valuation_date="2026-01-05", archive=tmp_path / "eurex2", history_path=history)
    assert good.spot == 5000.0 and good.spot_source == "eurex_overview"
    assert [c.expiry.isoformat() for c in load_snapshot_dir("2026-01-12", archive)] == ["2027-03-19", "2027-12-17"]


def test_partial_archive_is_refused(tmp_path):
    """A listed monthly expiry without a file, or with only zero settlements, means a partial fetch: never calibrated."""
    archive = tmp_path / "eurex"
    _write_eurex_archive(archive, ["20260105"])
    folder = archive / "20260105"
    assert listed_monthly_expiries(json.loads((folder / "overview.json").read_text())) == [date(2020, 1, 17), date(2027, 3, 19), date(2027, 12, 17)]
    assert len(load_eurex(valuation_date="2026-01-05", archive=archive).chains) == 2  # the expired 2020 listing needs no file
    (folder / "oesx_20271217.json").unlink()
    with pytest.raises(ValueError, match=r"incomplete Eurex archive for 2026-01-05.*lists 2 monthly expiries but 1 have no oesx file.*2027-12-17.*--as-of 20260105"):
        load_eurex(valuation_date="2026-01-05", archive=archive)
    # a file whose every settlement is zero counts as missing too
    (folder / "oesx_20271217.json").write_text(json.dumps({"dataRowsCall": [{"strike": 5000.0, "dSettle": 0.0}], "dataRowsPut": []}))
    with pytest.raises(ValueError, match="2027-12-17"):
        load_eurex(valuation_date="2026-01-05", archive=archive)
    # an overview without dataRows (older archives) cannot be checked and is accepted
    (folder / "overview.json").write_text(json.dumps({"header": {"underlyingClosingPrice": 5000.0}}))
    assert len(load_eurex(valuation_date="2026-01-05", archive=archive).chains) == 1


def test_plan_calibration_dates():
    a = [date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7)]
    assert plan_calibration_dates(a, []) == [date(2026, 1, 7)]
    assert plan_calibration_dates(a, [date(2026, 1, 7)]) == [date(2026, 1, 7)]  # default run recalibrates the newest
    assert plan_calibration_dates(a, [date(2026, 1, 7)], all_missing=True) == [date(2026, 1, 5), date(2026, 1, 6)]
    assert plan_calibration_dates(a, a, all_missing=True) == []  # idempotent: nothing missing, nothing redone
    assert plan_calibration_dates(a, a, "2026-01-06", all_missing=True) == [date(2026, 1, 6)]
    assert plan_calibration_dates(a, [date(2026, 1, 6)], date(2026, 1, 6)) == [date(2026, 1, 6)]
    assert plan_calibration_dates(a, [], date(2026, 1, 7), all_missing=True) == a
    with pytest.raises(ValueError, match="2026-01-08 is not archived.*2026-01-05, 2026-01-06, 2026-01-07"):
        plan_calibration_dates(a, [], date(2026, 1, 8))
    with pytest.raises(ValueError, match="no Eurex archive"):
        plan_calibration_dates([], [])


def test_resolve_market_date_explicit_pointer_and_newest_file(tmp_path, caplog):
    processed, archive = tmp_path / "processed", tmp_path / "eurex"
    processed.mkdir()
    # nothing anywhere
    with pytest.raises(FileNotFoundError, match="calibrate_market"):
        resolve_market_date(None, processed, archive)
    # raw archive only: its newest date (load_market would rebuild it)
    _write_eurex_archive(archive, ["20260105"])
    assert resolve_market_date(None, processed, archive) == date(2026, 1, 5)
    # processed files: newest by name, pointer and other files ignored
    for name in ("market_20260105.json", "market_20260112.json", "market_latest.json", "market_notes.json", "sx5e_history.csv"):
        (processed / name).write_text("{}")
    assert list_processed_dates(processed) == [date(2026, 1, 5), date(2026, 1, 12)]
    assert list_processed_dates(tmp_path / "absent") == []
    assert resolve_market_date(None, processed, archive) == date(2026, 1, 12)
    # a valid pointer wins over the newest file name
    (processed / LATEST_POINTER_NAME).write_text(json.dumps({"valuation_date": "2026-01-05", "file": "market_20260105.json", "written_at": "2026-01-05T18:00:00+00:00"}))
    assert resolve_market_date(None, processed, archive) == date(2026, 1, 5)
    # a pointer at a missing file or an unreadable pointer: back to the newest file name, with a logged warning
    caplog.set_level("WARNING", logger="autocall.market.snapshot")
    (processed / LATEST_POINTER_NAME).write_text(json.dumps({"valuation_date": "2026-01-19", "file": "market_20260119.json"}))
    assert resolve_market_date(None, processed, archive) == date(2026, 1, 12)
    assert "missing file market_20260119.json" in caplog.text
    (processed / LATEST_POINTER_NAME).write_text("not json")
    assert read_latest_pointer(processed) is None
    assert resolve_market_date(None, processed, archive) == date(2026, 1, 12)
    assert "unreadable" in caplog.text
    (processed / LATEST_POINTER_NAME).write_text(json.dumps({"valuation_date": "2026-01-12"}))  # no file key
    assert read_latest_pointer(processed) is None
    (processed / LATEST_POINTER_NAME).write_text(json.dumps({"valuation_date": "2026-01-12", "file": "market_20260105.json"}))  # inconsistent
    assert read_latest_pointer(processed) is None and "does not match" in caplog.text
    assert resolve_market_date(None, processed, archive) == date(2026, 1, 12)
    # explicit dates are taken as given, whatever exists
    assert resolve_market_date(date(2020, 1, 1), processed, archive) == date(2020, 1, 1)
    assert resolve_market_date("2020-01-01", processed, archive) == date(2020, 1, 1)
    assert resolve_market_date("20200101", processed, archive) == date(2020, 1, 1)


def test_latest_pointer_round_trip(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing file"):
        write_latest_pointer(date(2026, 1, 5), tmp_path)
    processed_path(date(2026, 1, 5), tmp_path).write_text("{}")
    path = write_latest_pointer("2026-01-05", tmp_path)
    assert path == tmp_path / LATEST_POINTER_NAME
    pointer = read_latest_pointer(tmp_path)
    assert pointer["valuation_date"] == "2026-01-05" and pointer["file"] == "market_20260105.json"
    written = datetime.fromisoformat(pointer["written_at"])
    assert written.tzinfo is not None and abs((datetime.now(timezone.utc) - written).total_seconds()) < 60
    assert set(pointer) == {"valuation_date", "file", "written_at"}
    assert read_latest_pointer(tmp_path / "absent") is None


def test_load_market_by_date_latest_pointer_and_missing_date_message(snap, tmp_path):
    processed, archive = tmp_path / "processed", tmp_path / "eurex"
    path = snap.to_json(processed_path(snap.valuation_date, processed))
    # explicit date (date, ISO string) and None without a pointer (newest file by name)
    for arg in (snap.valuation_date, snap.valuation_date.isoformat(), None):
        m = load_market(arg, processed_dir=processed, archive=archive)
        assert m.valuation_date == snap.valuation_date and m.path == path and m.written_at == snap.written_at
        assert m.to_dict() == snap.to_dict()
    # through the pointer
    write_latest_pointer(snap.valuation_date, processed)
    assert load_market(processed_dir=processed, archive=archive).path == path
    # a Path loads that file directly
    assert load_market(path).valuation_date == snap.valuation_date
    # a processed file whose content is another date's snapshot is refused, not relabelled
    misnamed = processed_path(date(2026, 10, 22), processed)
    misnamed.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="holds the snapshot of 2026-10-23, not of 2026-10-22"):
        load_market(date(2026, 10, 22), processed_dir=processed, archive=archive)
    misnamed.unlink()
    # a date with neither processed file nor raw data: the message names the date, what exists and the command to run
    missing = date(2026, 10, 22)
    with pytest.raises(FileNotFoundError) as err:
        load_market(missing, processed_dir=processed, archive=archive)
    msg = str(err.value)
    assert "no market snapshot for 2026-10-22" in msg
    assert "market_20261022.json" in msg and str(archive / "20261022") in msg
    assert "processed dates: 2026-10-23" in msg and "archived raw dates: none" in msg
    assert "calibrate_market.py --date 2026-10-22" in msg


def test_load_market_rebuilds_from_raw_when_processed_file_is_missing(monkeypatch, tmp_path):
    import autocall.market.snapshot as snapshot

    sentinel = object()
    calls = []

    def fake_calibrate(valuation_date, **kw):
        calls.append((valuation_date, kw.get("archive")))
        return type("Cal", (), {"snapshot": sentinel})()

    monkeypatch.setattr(snapshot, "calibrate", fake_calibrate)
    processed, archive = tmp_path / "processed", tmp_path / "eurex"
    _write_eurex_archive(archive, ["20260105"])
    assert snapshot.load_market(date(2026, 1, 5), processed_dir=processed, archive=archive) is sentinel
    assert snapshot.load_market(processed_dir=processed, archive=archive) is sentinel  # None: newest archived date
    assert calls == [(date(2026, 1, 5), archive)] * 2
    assert not processed_path(date(2026, 1, 5), processed).exists()  # the rebuild is not written
    with pytest.raises(FileNotFoundError, match="2026-01-06"):
        snapshot.load_market(date(2026, 1, 6), processed_dir=processed, archive=archive)


# freshness


def test_business_days_between_skips_weekends_and_target_closing_days():
    assert business_days_between(date(2026, 10, 23), date(2026, 10, 23)) == 0
    assert business_days_between(date(2026, 10, 23), date(2026, 10, 26)) == 1  # Friday -> Monday
    assert business_days_between(date(2026, 10, 23), date(2026, 11, 6)) == 10
    assert business_days_between(date(2026, 10, 23), date(2026, 11, 9)) == 11
    assert business_days_between(date(2026, 12, 24), date(2026, 12, 28)) == 1  # 25 Dec closed
    assert business_days_between(date(2026, 4, 2), date(2026, 4, 7)) == 1  # Good Friday 3 Apr and Easter Monday 6 Apr 2026 closed
    assert business_days_between(date(2026, 10, 26), date(2026, 10, 23)) == -1  # signed


def test_stale_helper_counts_business_days_from_the_valuation_date(snap):
    assert snap.valuation_date == date(2026, 10, 23)
    assert snap.age_business_days(as_of=date(2026, 10, 23)) == 0
    assert snap.age_business_days(as_of=date(2026, 10, 26)) == 1
    assert not snap.is_stale(as_of=date(2026, 11, 6))  # 10 business days: at the threshold, not beyond
    assert snap.is_stale(as_of=date(2026, 11, 9))
    assert snap.is_stale(threshold=0, as_of=date(2026, 10, 26))
    assert snap.bumped(rate_shift=0.01).is_stale(as_of=date(2026, 11, 9))  # keeps the valuation date
    assert isinstance(snap.is_stale(), bool) and snap.age_business_days() == business_days_between(snap.valuation_date, today_utc())  # UTC day of the data layer


# raw data


@pytest.mark.raw_data(RAW_EUREX_OVERVIEW)
def test_raw_eurex_loading_and_parity_residuals():
    data = load_eurex(valuation_date=DEFAULT_VALUATION_DATE)
    assert data.valuation_date == date(2026, 10, 23)
    assert data.spot == 6068.22
    assert len(data.chains) == 28
    assert date(2026, 10, 23) in list_available_dates()
    chains = load_snapshot_dir(DEFAULT_VALUATION_DATE)
    assert [c.expiry for c in chains] == [c.expiry for c in data.chains]
    for c in data.chains:
        assert (np.nan_to_num(c.call, nan=1.0) > 0).all() and (np.nan_to_num(c.put, nan=1.0) > 0).all()
        assert c.T == pytest.approx((c.expiry - date(2026, 10, 23)).days / 365.0)
        fit = parity_regression(c, data.spot)
        assert fit.rms_residual < 0.1 and 0.5 < fit.df < 1.0


@pytest.mark.raw_data(RAW_EUREX_OVERVIEW)
def test_every_archived_date_loads_with_a_positive_spot_equal_to_the_official_close():
    """Eurex leaves underlyingClosingPrice at 0.0 on past dates: every archived date must still get its official close."""
    dates = list_available_dates()
    assert DEFAULT_VALUATION_DATE in dates
    last_close = None
    if SX5E_HISTORY_FILE.exists():
        from autocall.backtest.history import read_processed_history

        last_close = read_processed_history(SX5E_HISTORY_FILE).index[-1].date()
    for d in dates:
        try:
            data = load_eurex(valuation_date=d)
        except ValueError as exc:
            # tolerated only for dates the processed history has not reached yet (fetch ran before the build)
            assert "no spot" in str(exc) and (last_close is None or d > last_close), (d, str(exc))
            continue
        assert data.spot > 0 and data.spot_source in SPOT_SOURCES
        close = official_close(d)
        if close is not None:
            assert abs(data.spot - close) <= 0.005, (d, data.spot, close, data.spot_source)
        # the parity-implied forward of the first expiry is within a few percent of the spot: the chains are those of `d`
        fit = parity_regression(data.chains[0], data.spot)
        assert abs(fit.fwd / data.spot - 1.0) < 0.03 and fit.rms_residual < 0.2, (d, fit)


# compact records and scripts/calibrate_market.py
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "scripts"))
import calibrate_market as cm  # noqa: E402  (scripts/ is not a package)

COMPACT_MAX_BYTES = 20_000


class _FitStub:
    """Just the fields `calibration_summary` reads from a FitResult."""

    rmse_vol, weighted_rmse_vol, max_abs_err_vol = 0.0012, 0.0011, 0.004


def _calibration_of(snap: MarketSnapshot, d: date, spot_source: str = "sx5e_history") -> Calibration:
    """The committed snapshot dressed as the calibration of date `d` (a stand-in for a 60-second calibration)."""
    return Calibration(replace(snap, valuation_date=d), {}, {"svi_theta": _FitStub()}, [], [], spot_source)


def _compact_block(snap: MarketSnapshot) -> dict:
    block = {k: None for k in CALIBRATION_KEYS}
    block.update(spot_source="sx5e_history", rmse_vol_points_unweighted=fit_rmse_vol_points(snap))
    return block


def test_compact_record_round_trip_rebuilds_the_local_vol_exactly(snap, tmp_path):
    path = replace(snap, calibration=_compact_block(snap)).to_json(tmp_path / "market_20261023.json", compact=True)
    assert path.stat().st_size <= COMPACT_MAX_BYTES
    raw = json.loads(path.read_text())
    assert "quotes" not in raw and raw["record_kind"] == RECORD_COMPACT and set(COMPACT_KEYS) <= set(raw) and record_kind(path) == RECORD_COMPACT
    back = MarketSnapshot.from_json(path)
    assert back.is_compact and back.quotes is None and back.valuation_date == snap.valuation_date and back.calibration == _compact_block(snap)
    T = np.linspace(0.0, 9.5, 77)
    np.testing.assert_array_equal(back.df(T), snap.df(T))
    np.testing.assert_array_equal(back.fwd(T), snap.fwd(T))
    k = np.linspace(-2.0, 1.0, 301)
    for t in (0.0, 0.02, 0.3, 1.0, 2.5, 4.9, 9.5):
        np.testing.assert_allclose(back.local_vol(k, t), snap.local_vol(k, t), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(back.surface.implied_vol(k[:, None], T[1:]), snap.surface.implied_vol(k[:, None], T[1:]))
    assert back.fingerprint() == snap.fingerprint() and back.to_dict()["record_kind"] == RECORD_COMPACT


def test_fingerprint_follows_what_prices_a_note(snap):
    assert snap.fingerprint() == snap.fingerprint() and len(snap.fingerprint()) == 64
    assert replace(snap, calibration={"x": 1}).fingerprint() == snap.fingerprint()  # diagnostics are not pricing inputs
    assert replace(snap, spot=snap.spot * 1.001).fingerprint() != snap.fingerprint()
    assert snap.bumped(rate_shift=0.001).fingerprint() != snap.fingerprint()
    assert replace(snap, lv_settings=replace(snap.lv_settings, t_min=1.0 / 365.0)).fingerprint() != snap.fingerprint()  # a t_min change is a new record
    assert replace(snap, valuation_date=date(2026, 10, 26)).fingerprint() != snap.fingerprint()


def test_a_snapshot_without_quotes_bumps_rates_and_dividends_but_not_vols(snap):
    compact = replace(snap, quotes=None, calibration=_compact_block(snap))
    full_rate = snap.bumped(rate_shift=0.01)
    rate = compact.bumped(rate_shift=0.01, div_shift=0.002)
    np.testing.assert_array_equal(rate.df(np.array([1.0, 5.0])), full_rate.df(np.array([1.0, 5.0])))
    assert rate.quotes is None and rate.is_compact
    with pytest.raises(ValueError, match="compact record"):
        compact.bumped(vol_shift=0.01)
    with pytest.raises(ValueError, match="compact record"):
        compact.bumped(rate_shift=0.01, sticky="strike")


def test_record_schema_is_checked_on_load(snap):
    good = replace(snap, calibration=_compact_block(snap)).to_dict(compact=True)
    assert validate_record(good) == RECORD_COMPACT and validate_record(snap.to_dict()) == RECORD_FULL
    MarketSnapshot.from_dict(good)
    for broken, match in (
        ({**good, "quotes": {}}, "no quotes"),
        ({k: v for k, v in good.items() if k != "calibration"}, "lacks"),
        ({**good, "calibration": {"spot_source": "sx5e_history"}}, "calibration block lacks"),
        ({**good, "record_kind": "other"}, "unknown"),
        ({k: v for k, v in snap.to_dict().items() if k != "quotes"}, "without a quotes block"),
    ):
        with pytest.raises(ValueError, match=match):
            validate_record(broken)
    # a quote-less snapshot serialises as a compact record whatever the flag, and is written only with its calibration block
    assert replace(snap, quotes=None).to_dict()["record_kind"] == RECORD_COMPACT
    with pytest.raises(ValueError, match="calibration block"):
        replace(snap, quotes=None).to_json(Path("/nonexistent/never_written.json"))


def test_load_market_and_load_record_read_both_kinds(snap, tmp_path):
    replace(snap).to_json(processed_path(date(2026, 10, 23), tmp_path))
    replace(snap, valuation_date=date(2026, 10, 21), calibration=_compact_block(snap)).to_json(processed_path(date(2026, 10, 21), tmp_path), compact=True)
    assert list_record_kinds(tmp_path) == {date(2026, 10, 21): RECORD_COMPACT, date(2026, 10, 23): RECORD_FULL}
    older = load_market(date(2026, 10, 21), processed_dir=tmp_path)
    assert older.is_compact and older.valuation_date == date(2026, 10, 21) and older.path == processed_path(date(2026, 10, 21), tmp_path)
    assert load_record("2026-10-23", tmp_path).quotes is not None and load_record(date(2026, 10, 21), tmp_path).quotes is None
    with pytest.raises(FileNotFoundError, match="no processed record"):
        load_record(date(2026, 10, 22), tmp_path)  # unlike load_market it never recalibrates
    processed_path(date(2026, 10, 20), tmp_path).write_text("{broken")
    assert list_record_kinds(tmp_path)[date(2026, 10, 20)] == "unreadable"
    wrong = processed_path(date(2026, 10, 19), tmp_path)
    shutil.copy(processed_path(date(2026, 10, 23), tmp_path), wrong)
    with pytest.raises(ValueError, match="misnamed"):
        load_record(date(2026, 10, 19), tmp_path)


def test_compact_record_is_a_pure_addition_for_the_pointer_and_the_newest_date(snap, tmp_path):
    for d in (date(2026, 10, 21), date(2026, 10, 23)):
        replace(snap, valuation_date=d, calibration=_compact_block(snap)).to_json(processed_path(d, tmp_path), compact=True)
    write_latest_pointer(date(2026, 10, 23), tmp_path)
    assert resolve_market_date(None, tmp_path) == date(2026, 10, 23) and list_processed_dates(tmp_path) == [date(2026, 10, 21), date(2026, 10, 23)]


def test_plan_calibration_dates_until_ignores_later_archives():
    a = [date(2026, 10, d) for d in (21, 22, 23, 26)]
    assert plan_calibration_dates(a, [a[1], a[2]], all_missing=True, until="2026-10-23") == [a[0]]
    assert plan_calibration_dates(a, [a[1], a[2]], all_missing=True) == [a[0], a[3]]
    assert plan_calibration_dates(a, a[:3], until=date(2026, 10, 23)) == [a[2]]  # default: the newest archived date up to --until
    assert plan_calibration_dates(a, [], None, True, "2026-10-22") == a[:2]
    with pytest.raises(ValueError, match="after --until"):
        plan_calibration_dates(a, [], "2026-10-26", until="2026-10-23")
    with pytest.raises(ValueError, match="up to --until"):
        plan_calibration_dates(a, [], until="2026-10-01")


@pytest.fixture
def calib_env(snap, tmp_path, monkeypatch):
    """scripts/calibrate_market.py on a temporary processed folder, a stand-in calibration, and recorders for what it must not do."""
    processed = tmp_path / "processed"
    processed.mkdir()
    for d in (date(2026, 10, 22), date(2026, 10, 23)):  # the two full snapshots, as committed
        replace(snap, valuation_date=d).to_json(processed_path(d, processed))  # a copy: the shared fixture keeps its own path and stamp
    write_latest_pointer(date(2026, 10, 23), processed)
    env = type("Env", (), {})()
    env.processed, env.calibrated, env.published, env.fail = processed, [], [], set()
    env.archived = [date(2026, 9, 28), date(2026, 10, 21), date(2026, 10, 22), date(2026, 10, 23), date(2026, 10, 26)]
    env.spot_source = "sx5e_history"

    def fake_calibrate(d):
        env.calibrated.append(d)
        if d in env.fail:
            raise ValueError(f"no spot for {d}")
        return _calibration_of(snap, d, env.spot_source)

    monkeypatch.setattr(cm, "PROCESSED_DIR", processed)
    monkeypatch.setattr(cm, "calibrate", fake_calibrate)
    monkeypatch.setattr(cm, "list_available_dates", lambda: env.archived)
    monkeypatch.setattr(cm, "write_metrics_and_figures", lambda cal, t: env.published.append(cal.snapshot.valuation_date))
    monkeypatch.setattr(snapshot_module, "arbitrage_check", lambda surface, **kw: {"passed": True})  # the real grid takes a second a date
    monkeypatch.setattr(cm, "arbitrage_check", lambda surface, **kw: {"passed": True})
    env.sha = lambda d: hashlib.sha256(processed_path(d, processed).read_bytes()).hexdigest()
    env.pointer = lambda: (processed / "market_latest.json").read_bytes()
    return env


def test_all_missing_until_writes_compact_records_for_the_older_dates_and_nothing_else(calib_env):
    env = calib_env
    frozen = {d: env.sha(d) for d in (date(2026, 10, 22), date(2026, 10, 23))}
    pointer = env.pointer()
    cm.main(["--all-missing", "--until", "2026-10-23"])
    assert env.calibrated == [date(2026, 9, 28), date(2026, 10, 21)]  # oldest first; 2026-10-26 is after --until
    kinds = list_record_kinds(env.processed)
    assert kinds == {date(2026, 9, 28): RECORD_COMPACT, date(2026, 10, 21): RECORD_COMPACT, date(2026, 10, 22): RECORD_FULL, date(2026, 10, 23): RECORD_FULL}
    assert env.pointer() == pointer and env.published == []  # no pointer, no metrics, no figures
    assert {d: env.sha(d) for d in frozen} == frozen  # the full snapshots are byte-identical
    for d in (date(2026, 9, 28), date(2026, 10, 21)):
        path = processed_path(d, env.processed)
        assert path.stat().st_size <= COMPACT_MAX_BYTES and load_record(d, env.processed).calibration["spot_source"] == "sx5e_history"
    cm.main(["--all-missing", "--until", "2026-10-23"])  # idempotent
    assert env.calibrated == [date(2026, 9, 28), date(2026, 10, 21)]


def test_without_until_the_newest_archived_date_is_published_and_the_others_stay_compact(calib_env):
    env = calib_env
    cm.main(["--all-missing"])
    assert env.calibrated == [date(2026, 9, 28), date(2026, 10, 21), date(2026, 10, 26)]
    assert list_record_kinds(env.processed)[date(2026, 10, 26)] == RECORD_FULL and list_record_kinds(env.processed)[date(2026, 10, 21)] == RECORD_COMPACT
    assert env.published == [date(2026, 10, 26)] and json.loads(env.pointer())["valuation_date"] == "2026-10-26"  # why --until exists


def test_the_compact_path_has_no_access_to_the_pointer_the_metrics_or_the_figures(calib_env, monkeypatch):
    env = calib_env

    def forbidden(*a, **k):
        raise AssertionError("the compact path reached the pointer, the metrics or the figures")

    for name in ("write_latest_pointer", "write_metrics_and_figures", "save_metrics", "save"):
        monkeypatch.setattr(cm, name, forbidden)
    cm.main(["--all-missing", "--until", "2026-10-23"])
    assert list_record_kinds(env.processed)[date(2026, 9, 28)] == RECORD_COMPACT
    import inspect

    source = inspect.getsource(cm.calibrate_compact)
    assert not any(name in source for name in ("write_latest_pointer", "write_metrics_and_figures", "save_metrics", "save"))


def test_a_failing_date_is_reported_and_skipped_with_exit_status(calib_env):
    env = calib_env
    env.fail = {date(2026, 9, 28)}
    with pytest.raises(SystemExit, match="2026-09-28"):
        cm.main(["--all-missing", "--until", "2026-10-23"])
    assert env.calibrated == [date(2026, 9, 28), date(2026, 10, 21)] and list_record_kinds(env.processed)[date(2026, 10, 21)] == RECORD_COMPACT
    assert date(2026, 9, 28) not in list_record_kinds(env.processed)  # nothing written for the date that failed


def test_recalibrate_archived_rewrites_the_compact_records_only(calib_env):
    env = calib_env
    cm.main(["--all-missing", "--until", "2026-10-23"])
    frozen = {d: env.sha(d) for d in (date(2026, 10, 22), date(2026, 10, 23))}
    before = {d: load_record(d, env.processed).calibration["spot_source"] for d in (date(2026, 9, 28), date(2026, 10, 21))}
    assert set(before.values()) == {"sx5e_history"}
    env.calibrated.clear()
    env.spot_source = "eurex_overview"  # what a recalibration would measure
    cm.main(["--recalibrate-archived", "--until", "2026-10-23"])
    assert env.calibrated == [date(2026, 9, 28), date(2026, 10, 21)]  # only the compact records, no default calibration of the newest date
    assert {load_record(d, env.processed).calibration["spot_source"] for d in before} == {"eurex_overview"}
    assert {d: env.sha(d) for d in frozen} == frozen and env.published == []
    # a record whose raw folder is gone is reported and kept
    env.calibrated.clear()
    env.fail = {date(2026, 10, 21)}
    kept = env.sha(date(2026, 10, 21))
    env.spot_source = "sx5e_history"
    with pytest.raises(SystemExit, match="2026-10-21"):
        cm.main(["--recalibrate-archived"])
    assert env.sha(date(2026, 10, 21)) == kept and load_record(date(2026, 9, 28), env.processed).calibration["spot_source"] == "sx5e_history"


def test_explicit_older_date_keeps_its_representation(calib_env):
    env = calib_env
    full_before = env.sha(date(2026, 10, 23))
    cm.main(["--date", "2026-10-22"])  # a full snapshot of an older date is rewritten as a full snapshot
    assert record_kind(processed_path(date(2026, 10, 22), env.processed)) == RECORD_FULL and env.published == [] and env.sha(date(2026, 10, 23)) == full_before
    cm.main(["--date", "2026-10-21"])  # no file yet: a compact record
    assert record_kind(processed_path(date(2026, 10, 21), env.processed)) == RECORD_COMPACT and env.published == []
    with pytest.raises(SystemExit, match="after --until"):
        cm.main(["--date", "2026-10-26", "--until", "2026-10-23"])


def test_the_newest_explicit_date_is_published_as_before(calib_env):
    env = calib_env
    cm.main(["--date", "2026-10-26"])
    assert env.published == [date(2026, 10, 26)] and record_kind(processed_path(date(2026, 10, 26), env.processed)) == RECORD_FULL
    assert json.loads(env.pointer())["valuation_date"] == "2026-10-26"


def test_an_unreadable_older_record_is_repaired_by_an_explicit_date(calib_env):
    env = calib_env
    broken = processed_path(date(2026, 10, 21), env.processed)
    broken.write_text("{truncated")
    processed_path(date(2026, 10, 20), env.processed).write_text("[1, 2]")  # JSON, but not a record
    kinds = list_record_kinds(env.processed)
    assert kinds[date(2026, 10, 21)] == "unreadable" and kinds[date(2026, 10, 20)] == "unreadable"
    assert snapshot_module.existing_record_kind(processed_path(date(2026, 10, 19), env.processed)) is None
    cm.main(["--date", "2026-10-21"])  # older than the pointer: rewritten as a compact record, nothing published
    assert record_kind(broken) == RECORD_COMPACT and env.published == [] and env.calibrated == [date(2026, 10, 21)]


def test_write_compact_record_never_replaces_a_full_snapshot(snap, tmp_path, monkeypatch):
    monkeypatch.setattr(snapshot_module, "arbitrage_check", lambda surface, **kw: {"passed": True})
    path = replace(snap).to_json(tmp_path / "market_20261023.json")
    before = path.read_bytes()
    with pytest.raises(FileExistsError, match="full snapshot"):
        write_compact_record(_calibration_of(snap, date(2026, 10, 23)), path)
    assert path.read_bytes() == before
    block = calibration_summary(_calibration_of(snap, date(2026, 10, 23)))
    assert set(block) == set(CALIBRATION_KEYS) and block["rmse_vol_points_unweighted"] == pytest.approx(0.12) and block["final_model"] == "svi_theta"
