import os
import threading
import time

import numpy as np
import pytest
from scipy import integrate, stats

import autocall.mc.engine as engine_module
from autocall.mc.engine import (
    WORKERS_ENV,
    build_time_grid,
    black_call,
    black_digital_call,
    black_digital_put,
    black_put,
    price_note,
    resolve_workers,
    simulate_black_scholes,
    simulate_bs_basket,
    simulate_local_vol,
)
from autocall.product import AutocallSpec, mc_estimate, path_values, worst_of

SPOT = 6068.22
RATE, DIV = 0.03, 0.02  # flat, continuously compounded (toy curve for the tests)
OBS = np.arange(1.0, 6.0)
N_SE = 4.0  # tolerance in standard errors; seeds are fixed, so a pass is reproducible


def fwd(T):
    return SPOT * np.exp((RATE - DIV) * np.asarray(T, dtype=float))


def disc(T):
    return np.exp(-RATE * np.asarray(T, dtype=float))


def flat_vol(sigma):
    return lambda k, t: np.full_like(k, sigma)


def skew_vol(k, t):
    """Toy skewed local vol: higher vol below the forward, clipped to [5%, 100%]."""
    return np.clip(0.20 - 0.15 * k, 0.05, 1.0)


def assert_close(values, expected, antithetic=True, n_se=N_SE):
    mean, se = mc_estimate(values, antithetic)
    assert se > 0.0
    assert abs(mean - expected) <= n_se * se, f"{mean:.6f} vs {expected:.6f}: {(mean - expected) / se:+.2f} se"


# Time grid


@pytest.mark.parametrize("steps_per_year", [4, 52, 252])
def test_time_grid_contains_every_observation_exactly(steps_per_year):
    obs = np.array([1 / 12, 0.25, 0.5, 1.0, 2.5, 5.0 - 1e-3, 5.0])
    grid, idx = build_time_grid(obs, steps_per_year)
    assert grid[0] == 0.0
    assert np.array_equal(grid[idx], obs)
    steps = np.diff(grid)
    assert np.all(steps > 0.0) and steps.max() <= 1 / steps_per_year + 1e-12


def test_time_grid_annual_observations_weekly_steps():
    grid, idx = build_time_grid(OBS, 52)
    assert grid.size == 5 * 52 + 1
    assert idx.tolist() == [52, 104, 156, 208, 260]
    assert np.allclose(np.diff(grid), 1 / 52)


def test_invalid_observation_times_rejected():
    for bad in ([], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [np.nan]):
        with pytest.raises(ValueError):
            build_time_grid(bad, 52)


# Local-vol engine


def test_forward_normalised_state_is_a_martingale_under_skewed_local_vol():
    # Y = S / F(t): E[Y_t] = 1 at every observation, i.e. E[perf_t] = F(t) / spot.
    perf = simulate_local_vol(skew_vol, fwd, SPOT, OBS, 200_000, steps_per_year=52, seed=11)
    y = perf * SPOT / fwd(OBS)
    for i in range(OBS.size):
        assert_close(y[:, i], 1.0)
    # Same property without antithetic pairs.
    perf = simulate_local_vol(skew_vol, fwd, SPOT, OBS, 200_000, steps_per_year=52, seed=12, antithetic=False)
    y = perf * SPOT / fwd(OBS)
    for i in range(OBS.size):
        assert_close(y[:, i], 1.0, antithetic=False)


def test_skewed_local_vol_is_not_trivially_flat():
    # Guard against a vacuous martingale test: the skew must move the left tail.
    flat = simulate_local_vol(flat_vol(0.20), fwd, SPOT, OBS, 100_000, seed=5)
    skew = simulate_local_vol(skew_vol, fwd, SPOT, OBS, 100_000, seed=5)
    assert np.mean(skew[:, -1] < 0.5) > 1.5 * np.mean(flat[:, -1] < 0.5)


@pytest.mark.parametrize("steps_per_year", [1, 52])
def test_constant_local_vol_reproduces_black_prices(steps_per_year):
    # Log-Euler is exact for a constant volatility: no time-discretisation error at any step count.
    sigma = 0.22
    perf = simulate_local_vol(flat_vol(sigma), fwd, SPOT, OBS, 300_000, steps_per_year=steps_per_year, seed=3)
    for i in (0, 2, 4):
        t, f_t, df_t = OBS[i], fwd(OBS[i]) / SPOT, disc(OBS[i])
        for strike in (0.9, 1.0, 1.1):
            assert_close(df_t * np.maximum(perf[:, i] - strike, 0.0), black_call(f_t, strike, t, sigma, df_t))
            assert_close(df_t * (perf[:, i] > strike), black_digital_call(f_t, strike, t, sigma, df_t))


def test_piecewise_time_dependent_vol_is_read_at_the_step_start():
    # sigma(t) constant on each grid step: the scheme is exact, and with antithetic pairs the pair
    # average of log Y_t is exactly -0.5 * integral of sigma^2, a noise-free check of the time argument.
    lv = lambda k, t: np.full_like(k, 0.15 if t < 1.0 else 0.30)
    obs = np.array([0.5, 1.0, 1.5, 2.0])
    perf = simulate_local_vol(lv, fwd, SPOT, obs, 20_000, steps_per_year=4, seed=3)
    y = perf * SPOT / fwd(obs)
    total_var = 0.15**2 * np.minimum(obs, 1.0) + 0.30**2 * np.maximum(obs - 1.0, 0.0)
    for i in range(obs.size):
        assert mc_estimate(np.log(y[:, i]), True)[0] == pytest.approx(-0.5 * total_var[i], abs=1e-12)
        vol = np.sqrt(total_var[i] / obs[i])
        assert_close(np.maximum(y[:, i] - 1.0, 0.0), black_call(1.0, 1.0, obs[i], vol))


def test_state_dependent_local_vol_matches_displaced_diffusion_closed_form():
    # dY = s (beta Y + 1 - beta) dW, i.e. local vol s (beta + (1 - beta) e^{-k}) in k = log Y: a skew with
    # closed-form prices, since beta Y + 1 - beta is log-normal with vol beta s. Checks that each half of
    # the antithetic layout carries its own state-dependent vol over many steps. P(Y < 0) under the exact
    # model is 1e-5 at 2y (the log scheme keeps Y > 0), and the cap at 200% binds only below Y = 5%.
    s, beta = 0.25, 0.6
    lv = lambda k, t: np.minimum(s * (beta + (1.0 - beta) * np.exp(-k)), 2.0)
    obs = np.array([0.5, 1.0, 2.0])
    # 252 steps/y: at 52 the O(dt) weak error on 6-month digitals (3e-4 to 6e-4, results/metrics/engine.json)
    # would use up 1 to 2 of the 4 standard errors allowed here.
    perf = simulate_local_vol(lv, fwd, SPOT, obs, 200_000, steps_per_year=252, seed=13)
    y = perf * SPOT / fwd(obs)
    for i, t in enumerate(obs):
        for strike in (0.7, 1.0, 1.3):
            shifted = beta * strike + 1.0 - beta
            assert_close(np.maximum(y[:, i] - strike, 0.0), black_call(1.0, shifted, t, beta * s) / beta)
            assert_close((y[:, i] > strike).astype(float), black_digital_call(1.0, shifted, t, beta * s))
    # Not vacuous: the 70% call is far from its flat-vol (ATM local vol) price.
    _, se = mc_estimate(np.maximum(y[:, -1] - 0.7, 0.0), True)
    assert abs(black_call(1.0, 0.7 * beta + 1 - beta, 2.0, beta * s) / beta - black_call(1.0, 0.7, 2.0, s)) > 10 * se


def test_constant_local_vol_matches_exact_black_scholes_sampling():
    sigma, n = 0.22, 300_000
    lv = simulate_local_vol(flat_vol(sigma), fwd, SPOT, OBS, n, steps_per_year=52, seed=7)
    bs = simulate_black_scholes(sigma, fwd, SPOT, OBS, n, seed=7)
    payoffs = (lambda p: np.maximum(p - 1.0, 0.0), lambda p: (p > 1.0).astype(float), lambda p: p**2)
    for i in range(OBS.size):
        for payoff in payoffs:
            (m1, s1), (m2, s2) = (mc_estimate(payoff(x[:, i]), True) for x in (lv, bs))
            assert abs(m1 - m2) <= N_SE * np.hypot(s1, s2)
        # E[log perf] is the same constant on every antithetic pair (the pair average is exact).
        exact = np.log(fwd(OBS[i]) / SPOT) - 0.5 * sigma**2 * OBS[i]
        for x in (lv, bs):
            assert mc_estimate(np.log(x[:, i]), True)[0] == pytest.approx(exact, abs=1e-12)


def test_antithetic_layout_second_half_mirrors_first_half():
    # Flat vol: log-performances of a pair sum to the drift term, -sigma^2 t, plus 2 log F/spot.
    sigma, n = 0.25, 10_000
    for perf in (
        simulate_local_vol(flat_vol(sigma), fwd, SPOT, OBS, n, steps_per_year=12, seed=1, batch_size=3_000),
        simulate_black_scholes(sigma, fwd, SPOT, OBS, n, seed=1),
    ):
        pair_sum = np.log(perf[: n // 2]) + np.log(perf[n // 2 :])
        assert np.allclose(pair_sum, 2 * np.log(fwd(OBS) / SPOT) - sigma**2 * OBS, atol=1e-12)


def test_antithetic_layout_holds_for_state_dependent_vol_at_first_step():
    # At the first step both halves start at the same point, hence share sigma: x1 + x2 = -sigma^2 dt.
    n, dt = 6_000, 1 / 52
    perf = simulate_local_vol(skew_vol, fwd, SPOT, [dt], n, steps_per_year=52, seed=2, batch_size=2_000)
    sigma0 = skew_vol(np.zeros(1), 0.0)[0]
    pair_sum = np.log(perf[: n // 2, 0]) + np.log(perf[n // 2 :, 0])
    assert np.allclose(pair_sum, 2 * np.log(fwd(dt) / SPOT) - sigma0**2 * dt, atol=1e-12)


def test_antithetic_pairs_reduce_the_variance_of_a_monotone_payoff():
    perf = simulate_black_scholes(0.2, fwd, SPOT, OBS, 100_000, seed=4)
    values = np.maximum(perf[:, 0] - 0.9, 0.0)  # in-the-money 1y call: close to linear in the normal draw
    _, se_paired = mc_estimate(values, antithetic=True)
    _, se_naive = mc_estimate(values, antithetic=False)
    assert se_paired < 0.8 * se_naive


def test_antithetic_requires_even_path_count():
    with pytest.raises(ValueError):
        simulate_local_vol(skew_vol, fwd, SPOT, OBS, 1_001, seed=0)
    with pytest.raises(ValueError):
        simulate_black_scholes(0.2, fwd, SPOT, OBS, 1_001, seed=0)
    assert simulate_local_vol(skew_vol, fwd, SPOT, OBS, 1_001, seed=0, antithetic=False).shape == (1_001, 5)


def test_same_seed_same_paths_and_other_seed_other_paths():
    args = (skew_vol, fwd, SPOT, OBS, 20_000)
    a = simulate_local_vol(*args, seed=9, batch_size=4_000)
    b = simulate_local_vol(*args, seed=9, batch_size=4_000)
    c = simulate_local_vol(*args, seed=10, batch_size=4_000)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    bs = lambda seed: simulate_black_scholes(0.2, fwd, SPOT, OBS, 1_000, seed=seed)
    assert np.array_equal(bs(9), bs(9)) and not np.array_equal(bs(9), bs(10))


def test_batch_size_changes_the_paths_but_not_their_distribution():
    # Documented behaviour: one stream per batch, so (seed, n_paths, batch_size) fixes the paths.
    args = (skew_vol, fwd, SPOT, OBS, 20_000)
    a = simulate_local_vol(*args, seed=9, batch_size=4_000)
    b = simulate_local_vol(*args, seed=9, batch_size=10_000)
    assert a.shape == b.shape == (20_000, 5)
    assert not np.array_equal(a, b)
    for perf in (a, b):  # both honour the martingale property
        for i in range(OBS.size):
            assert_close(perf[:, i] * SPOT / fwd(OBS[i]), 1.0)


def test_uneven_last_batch_and_single_batch_shapes():
    for n_paths, batch in ((10_000, 3_000), (10_000, 10_000), (10_000, 1_000_000), (2, 2), (10, 3)):
        perf = simulate_local_vol(skew_vol, fwd, SPOT, OBS, n_paths, steps_per_year=4, seed=0, batch_size=batch)
        assert perf.shape == (n_paths, 5) and np.isfinite(perf).all()


# Threaded batches


class LazySkewVol:
    """Skewed local vol whose table is built on the first call (as `MarketSnapshot.local_vol` does).

    The build sleeps, so a pool that did not build the table beforehand would run it several times.
    """

    def __init__(self):
        self.builds = 0
        self.table = None

    def __call__(self, k, t):
        if self.table is None:
            time.sleep(0.05)
            self.builds += 1
            self.table = skew_vol
        return self.table(k, t)


@pytest.mark.parametrize("antithetic", [True, False])
def test_batches_are_bit_identical_for_every_worker_count(antithetic):
    # 10,000 paths in batches of 3,000: four batches, the last one uneven; the local vol is built lazily.
    kw = dict(steps_per_year=12, seed=7, batch_size=3_000, antithetic=antithetic)
    serial = simulate_local_vol(skew_vol, fwd, SPOT, OBS, 10_000, workers=1, **kw)
    for workers in (1, 2, 3, 4, 16):
        lazy = LazySkewVol()
        perf = simulate_local_vol(lazy, fwd, SPOT, OBS, 10_000, workers=workers, **kw)
        assert np.array_equal(perf, serial), f"workers={workers}"
        assert lazy.builds == 1, f"workers={workers}: lazy table built {lazy.builds} times"


# Values from the serial engine, same arguments.
GOLDEN_FIRST = np.array(
    [
        [0.8700902083768134, 0.7050725649809366, 0.6261578874148298, 0.9733209194349433, 0.9058406493451541],
        [1.1513434153499982, 1.121083494978925, 1.4257211399446035, 1.3282041746698252, 1.2067000959281815],
        [1.3453886043960266, 1.2574333708695025, 1.5915610337349597, 1.4784565928814748, 1.8250473003111924],
    ]
)
GOLDEN_LAST = np.array(
    [
        [0.9408442407781105, 1.073377722158928, 1.3790202786286871, 0.9098676792911697, 0.8313396303795902],
        [1.1287728360029412, 1.2407935735218893, 1.8235805015652853, 2.2064263463809537, 2.3322364575255583],
        [1.114913931565839, 1.4009799046385554, 1.615913114902453, 1.7314338936827294, 1.9277525486135607],
    ]
)
GOLDEN_SUM = np.array([2019.5521602327042, 2039.7548091529766, 2059.207126571615, 2080.2559075573104, 2101.795981049615])


@pytest.mark.parametrize("workers", [1, 3])
def test_golden_paths_do_not_move(workers):
    # 2,000 antithetic paths, 52 steps per year, four batches (the last one uneven): an unintended change
    # of the scheme, the stream layout or the spawn order moves these values.
    perf = simulate_local_vol(
        skew_vol, fwd, SPOT, OBS, 2_000, steps_per_year=52, seed=20261023, batch_size=600, workers=workers
    )
    np.testing.assert_allclose(perf[:3], GOLDEN_FIRST, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(perf[-3:], GOLDEN_LAST, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(perf.sum(axis=0), GOLDEN_SUM, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("bad", [0, -1])
def test_workers_below_one_raises(bad):
    with pytest.raises(ValueError, match="workers"):
        simulate_local_vol(skew_vol, fwd, SPOT, OBS, 1_000, steps_per_year=4, workers=bad)
    with pytest.raises(ValueError, match="workers"):
        resolve_workers(bad)


def test_workers_default_comes_from_the_environment_then_the_cpu_count(monkeypatch):
    monkeypatch.delenv(WORKERS_ENV, raising=False)
    assert resolve_workers() == min(4, os.cpu_count() or 1)
    assert resolve_workers(3) == 3  # an explicit value wins over the environment
    monkeypatch.setenv(WORKERS_ENV, "7")
    assert resolve_workers() == 7 and resolve_workers(2) == 2
    monkeypatch.setenv(WORKERS_ENV, "")  # empty means not set
    assert resolve_workers() == min(4, os.cpu_count() or 1)
    for bad in ("0", "-2", "two", "1.5"):
        monkeypatch.setenv(WORKERS_ENV, bad)
        with pytest.raises(ValueError, match="AUTOCALL_MC_WORKERS|workers"):
            simulate_local_vol(skew_vol, fwd, SPOT, OBS, 1_000, steps_per_year=4)


def test_environment_one_worker_reproduces_the_serial_run_without_a_pool(monkeypatch):
    kw = dict(n_paths=10_000, steps_per_year=12, seed=7, batch_size=3_000)
    serial = simulate_local_vol(skew_vol, fwd, SPOT, OBS, workers=1, **kw)

    def no_pool(*args, **kwargs):
        raise AssertionError("a thread pool was built with a single worker")

    monkeypatch.setattr(engine_module, "ThreadPoolExecutor", no_pool)
    monkeypatch.setenv(WORKERS_ENV, "1")
    assert np.array_equal(simulate_local_vol(skew_vol, fwd, SPOT, OBS, **kw), serial)
    monkeypatch.undo()
    monkeypatch.setenv(WORKERS_ENV, "4")
    assert np.array_equal(simulate_local_vol(skew_vol, fwd, SPOT, OBS, **kw), serial)


def test_a_failing_local_vol_in_a_worker_thread_propagates():
    def failing(k, t):
        if t > 1.0:
            raise RuntimeError("local vol failed")
        return skew_vol(k, t)

    with pytest.raises(RuntimeError, match="local vol failed"):
        simulate_local_vol(failing, fwd, SPOT, OBS, 8_000, steps_per_year=4, batch_size=2_000, workers=4)


class BatchProbe:
    """Skewed local vol that counts the batches started, fails at the `fail_on`-th one and slows the `slow_on`-th (1-based).
    A batch's first call is the one at t = 0 with an array of its own size (the warm-up call has one point); every call
    sleeps, so a batch outlasts the cancellation of the queue.
    """

    def __init__(self, fail_on=None, error=RuntimeError, slow_on=None, sleep=0.003, slow_sleep=0.05):
        self.lock = threading.Lock()
        self.local = threading.local()
        self.starts = 0
        self.fail_on, self.error, self.slow_on, self.sleep, self.slow_sleep = fail_on, error, slow_on, sleep, slow_sleep

    def __call__(self, k, t):
        if np.size(k) > 1 and t == 0.0:
            with self.lock:
                self.starts += 1
                self.local.number = self.starts
            if self.local.number == self.fail_on:
                raise self.error("batch failed")
        slow = getattr(self.local, "number", None) == self.slow_on
        time.sleep(self.slow_sleep if slow else self.sleep)
        return skew_vol(k, t)


class Interrupt(BaseException):
    """Stands for a KeyboardInterrupt raised in a worker (pytest would stop the session on the real one)."""


def pool_threads() -> set[threading.Thread]:
    """Live worker threads of thread pools; compared before and after a run, so a pool another test left idle does not count."""
    return {th for th in threading.enumerate() if th.name.startswith("ThreadPoolExecutor")}


@pytest.mark.parametrize("error", [RuntimeError, Interrupt])
def test_a_failing_batch_cancels_the_batches_still_queued(error):
    # 40 batches of 1,000 antithetic pairs on 2 threads. The first batch started is slow (about 0.5 s), the second fails at
    # once: waiting for the batches in submission order, the calling thread would see the error only after the slow one, by
    # which time the other thread has run most of the queue (about 16 batches of 30 ms). The error must come at once.
    n_batches = 40
    kw = dict(steps_per_year=2, seed=7, batch_size=2_000, workers=2)
    n_paths = 2_000 * n_batches
    probe = BatchProbe(fail_on=2, error=error, slow_on=1)
    before = pool_threads()
    with pytest.raises(error, match="batch failed"):
        simulate_local_vol(probe, fwd, SPOT, OBS, n_paths, **kw)
    assert probe.starts <= 8, f"{probe.starts} of {n_batches} batches started although the second one failed"
    assert pool_threads() <= before, "the pool was left running"
    # the engine is unharmed: the same arguments give the serial result bit for bit
    clean = simulate_local_vol(BatchProbe(sleep=0.0), fwd, SPOT, OBS, n_paths, **kw)
    assert np.array_equal(clean, simulate_local_vol(skew_vol, fwd, SPOT, OBS, n_paths, **{**kw, "workers": 1}))


def test_without_a_failure_every_batch_runs_once():
    probe = BatchProbe(sleep=0.0)
    before = pool_threads()
    simulate_local_vol(probe, fwd, SPOT, OBS, 12_000, steps_per_year=4, seed=7, batch_size=2_000, workers=3)
    assert probe.starts == 6
    assert pool_threads() <= before


def test_the_static_export_list_of_the_mc_package_agrees_with_its_lazy_names():
    import autocall.mc as mc

    assert len(mc.__all__) == len(set(mc.__all__))
    assert set(mc._SLV_EXPORTS) <= set(mc.__all__)
    assert {"simulate_local_vol", "price_note", "DEFAULT_BATCH_SIZE"} <= set(mc.__all__)
    for name in mc.__all__:
        assert getattr(mc, name) is not None, name


def test_y0_bump_scales_flat_vol_paths_exactly_with_common_random_numbers():
    kw = dict(n_paths=20_000, steps_per_year=12, seed=3, batch_size=6_000)
    base = simulate_local_vol(flat_vol(0.2), fwd, SPOT, OBS, **kw)
    up = simulate_local_vol(flat_vol(0.2), fwd, SPOT, OBS, y0=1.01, **kw)
    assert np.allclose(up, 1.01 * base, rtol=1e-12)


def test_y0_bump_starts_local_vol_at_the_bumped_state_and_moves_the_mean_forward():
    seen = []

    def spy(k, t):
        seen.append((float(k.min()), float(k.max()), t))
        return skew_vol(k, t)

    simulate_local_vol(spy, fwd, SPOT, OBS, 1_000, steps_per_year=4, seed=0, y0=1.05)
    assert seen[0][2] == 0.0
    assert seen[0][0] == seen[0][1] == pytest.approx(np.log(1.05))
    # The volatility is read at the start of every step, at the grid time.
    assert [t for *_, t in seen] == build_time_grid(OBS, 4)[0][:-1].tolist()
    perf = simulate_local_vol(skew_vol, fwd, SPOT, OBS, 200_000, steps_per_year=52, seed=6, y0=1.05)
    for i in range(OBS.size):  # spot bump with the strike kept at the original fixing
        assert_close(perf[:, i], 1.05 * fwd(OBS[i]) / SPOT)


def test_common_random_numbers_across_vol_and_forward_bumps():
    # Same (seed, n_paths, batch_size): the normals are shared, so bumped runs differ only through the bump.
    kw = dict(n_paths=20_000, steps_per_year=12, seed=3, batch_size=6_000)
    s1, s2, t = 0.20, 0.21, OBS
    base = simulate_local_vol(flat_vol(s1), fwd, SPOT, OBS, **kw)
    vol_up = simulate_local_vol(flat_vol(s2), fwd, SPOT, OBS, **kw)
    w_term = (np.log(base) - np.log(fwd(t) / SPOT) + 0.5 * s1**2 * t) / s1  # recovered W_t, identical in both runs
    assert np.allclose(np.log(vol_up), np.log(fwd(t) / SPOT) - 0.5 * s2**2 * t + s2 * w_term, atol=1e-12)
    rate_up = simulate_local_vol(flat_vol(s1), lambda T: fwd(T) * np.exp(0.001 * np.asarray(T)), SPOT, OBS, **kw)
    assert np.allclose(rate_up, base * np.exp(0.001 * t), rtol=1e-12)


def test_local_vol_accepts_scalar_returning_callable_and_rejects_non_finite():
    perf = simulate_local_vol(lambda k, t: 0.2, fwd, SPOT, OBS, 1_000, steps_per_year=4, seed=0)
    assert perf.shape == (1_000, 5)
    with pytest.raises(FloatingPointError):
        simulate_local_vol(lambda k, t: np.full_like(k, np.nan), fwd, SPOT, OBS, 100, steps_per_year=4)
    for kwargs in (dict(y0=0.0), dict(batch_size=1)):
        with pytest.raises(ValueError):
            simulate_local_vol(skew_vol, fwd, SPOT, OBS, 100, **kwargs)


# Black-Scholes samplers


def test_black_scholes_sampler_reproduces_forward_and_black_prices():
    sigma = 0.25
    perf = simulate_black_scholes(sigma, fwd, SPOT, OBS, 300_000, seed=21)
    for i in range(OBS.size):
        t, f_t, df_t = OBS[i], fwd(OBS[i]) / SPOT, disc(OBS[i])
        assert_close(perf[:, i], f_t)
        assert_close(df_t * np.maximum(1.0 - perf[:, i], 0.0), black_put(f_t, 1.0, t, sigma, df_t))
        assert_close(df_t * (perf[:, i] < 0.8), black_digital_put(f_t, 0.8, t, sigma, df_t))


def test_basket_log_return_correlations_volatilities_and_forwards():
    sigmas = np.array([0.20, 0.30, 0.25])
    q = np.array([0.02, 0.04, 0.03])
    corr = np.array([[1.0, 0.6, 0.3], [0.6, 1.0, -0.2], [0.3, -0.2, 1.0]])
    n = 400_000
    perf = simulate_bs_basket(sigmas, corr, RATE, q, OBS, n, seed=5)
    assert perf.shape == (3, n, 5)
    logp = np.log(perf)
    # Second moments (correlation, std) are even in Z: an antithetic pair repeats them, so only n/2 draws count.
    n_eff = n // 2
    tol_corr = lambda rho: N_SE * (1.0 - rho**2) / np.sqrt(n_eff)  # asymptotic standard error of a correlation

    for i in (0, 4):  # correlation of the cumulative log-returns at dates 1 and 5 years
        est = np.corrcoef(logp[:, :, i])
        assert np.all(np.abs(est - corr) <= np.vectorize(tol_corr)(corr) + 1e-12)
    inc = np.diff(logp, axis=2, prepend=0.0)  # yearly increments are independent across dates
    for a, b in ((0, 0), (0, 1), (1, 2)):
        assert abs(np.corrcoef(inc[a, :, 1], inc[b, :, 3])[0, 1]) <= N_SE / np.sqrt(n_eff)
    for a in range(3):
        sd = logp[a, :, -1].std(ddof=1)
        assert abs(sd - sigmas[a] * np.sqrt(OBS[-1])) <= N_SE * sd / np.sqrt(2 * n_eff)  # asymptotic se of a std
        for i in range(OBS.size):  # forward of each asset under its own dividend yield
            assert_close(perf[a, :, i], np.exp((RATE - q[a]) * OBS[i]))


def test_basket_antithetic_layout_and_worst_of():
    sigmas, corr, n = np.array([0.2, 0.3]), np.array([[1.0, 0.5], [0.5, 1.0]]), 10_000
    perf = simulate_bs_basket(sigmas, corr, RATE, [0.02, 0.03], OBS, n, seed=1)
    two_drift = 2.0 * (RATE - np.array([0.02, 0.03]) - 0.5 * sigmas**2)[:, None] * OBS[None, :]  # (asset, obs)
    pair_sum = np.log(perf[:, : n // 2]) + np.log(perf[:, n // 2 :])
    assert np.allclose(pair_sum, two_drift[:, None, :], atol=1e-12)
    worst = worst_of(perf)
    assert worst.shape == (n, 5) and np.all(worst <= perf.min(axis=0) + 1e-15)


def test_basket_correlation_validation():
    args = ([0.2, 0.2, 0.2], None, RATE, 0.0, OBS, 100)
    not_psd = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
    with pytest.raises(ValueError, match="positive semi-definite"):
        simulate_bs_basket(args[0], not_psd, *args[2:])
    with pytest.raises(ValueError, match="symmetric"):
        simulate_bs_basket(args[0], np.array([[1, 0.5, 0], [0.4, 1, 0], [0, 0, 1.0]]), *args[2:])
    with pytest.raises(ValueError, match="symmetric"):  # no relative tolerance: Cholesky reads one triangle only
        simulate_bs_basket(args[0], np.array([[1, 0.5, 0], [0.500001, 1, 0], [0, 0, 1.0]]), *args[2:])
    with pytest.raises(ValueError, match="unit diagonal"):
        simulate_bs_basket(args[0], 0.9 * np.eye(3), *args[2:])
    with pytest.raises(ValueError):
        simulate_bs_basket(args[0], np.eye(2), *args[2:])
    # Perfect correlation is singular but valid: the two assets coincide.
    perf = simulate_bs_basket([0.2, 0.2], np.ones((2, 2)), RATE, 0.0, OBS, 100)
    assert np.allclose(perf[0], perf[1])


# Note pricing


def static_value(spec: AutocallSpec, sigma: float) -> float:
    """No autocall, no memory: zero-coupon + digital coupons - European down-and-in put, per unit of spot.
    The protection payoff is 1 - (1 - P) 1{P < b} = 1 - [(b - P)+ + (1 - b) 1{P < b}]: the holder is short a put struck at b plus (1 - b) digital puts at b.
    """
    t = spec.obs_times()
    f, df = fwd(t) / SPOT, disc(t)
    coupons = spec.period_coupon * np.sum(black_digital_call(f, spec.coupon_barrier, t, sigma, df))
    b = spec.protection_barrier
    put = black_put(f[-1], b, t[-1], sigma, df[-1])
    digital_put = black_digital_put(f[-1], b, t[-1], sigma, df[-1])
    short_put = put + (1.0 - b) * digital_put
    return float(df[-1] + coupons - short_put)


@pytest.mark.parametrize("obs_per_year", [1, 4])
def test_note_without_autocall_or_memory_matches_static_decomposition(obs_per_year):
    sigma = 0.25
    spec = AutocallSpec(obs_per_year=obs_per_year, autocall_trigger=np.inf, memory=False, coupon_rate=0.07)
    obs, df, n = spec.obs_times(), disc(spec.obs_times()), 400_000
    expected = static_value(spec, sigma)
    for perf in (
        simulate_black_scholes(sigma, fwd, SPOT, obs, n, seed=31),
        simulate_local_vol(flat_vol(sigma), fwd, SPOT, obs, n, steps_per_year=52, seed=32),
    ):
        res = price_note(perf, spec, df, antithetic=True)
        assert abs(res["price"] - expected) <= N_SE * res["stderr"], (res["price"], expected, res["stderr"])
        assert res["expected_life_years"] == spec.maturity_years  # never called
        assert res["end_probability"][-1] == 1.0


def test_static_decomposition_is_sensitive_to_its_ingredients():
    # The static value must move by far more than the Monte Carlo error if any ingredient is wrong.
    spec = AutocallSpec(autocall_trigger=np.inf, memory=False)
    base = static_value(spec, 0.25)
    assert abs(base - static_value(spec.with_(protection_barrier=0.55), 0.25)) > 0.005
    assert abs(base - static_value(spec.with_(coupon_barrier=0.7), 0.25)) > 0.005


def test_price_note_consistency_with_product_module():
    spec, df = AutocallSpec(), disc(OBS)
    perf = simulate_local_vol(skew_vol, fwd, SPOT, OBS, 40_000, steps_per_year=52, seed=8)
    res = price_note(perf, spec, df, antithetic=True, target_price=0.98)
    mean, se = mc_estimate(path_values(perf, spec, df), antithetic=True)
    assert res["price"] == pytest.approx(mean, rel=1e-12) and res["stderr"] == pytest.approx(se, rel=1e-12)
    assert res["price"] == pytest.approx(res["redemption_leg"] + spec.coupon_rate * res["coupon_annuity"], rel=1e-12)
    # The solved coupon reprices the note at the target on the same paths.
    repriced = price_note(perf, spec.with_(coupon_rate=res["coupon"]), df, antithetic=True)
    assert repriced["price"] == pytest.approx(0.98, abs=1e-12)
    assert sum(res["end_probability"]) == pytest.approx(1.0)
    assert 1.0 <= res["expected_life_years"] <= 5.0
    assert price_note(perf, spec, df, antithetic=True)["coupon"] is None
    assert "coupon_influence" not in res


def test_price_note_influence_gives_the_coupon_stderr_and_paired_differences():
    spec, df = AutocallSpec(), disc(OBS)
    perf = simulate_local_vol(skew_vol, fwd, SPOT, OBS, 40_000, steps_per_year=52, seed=8)
    res = price_note(perf, spec, df, antithetic=True, target_price=0.98, return_influence=True)
    infl = res["coupon_influence"]
    assert infl.shape == (perf.shape[0],) and mc_estimate(infl, antithetic=True)[0] == pytest.approx(0.0, abs=1e-12)
    assert mc_estimate(infl, antithetic=True)[1] == pytest.approx(res["coupon_stderr"], rel=1e-12)
    # the same paths at another target: the influence difference is a deterministic shift, so the paired SE is far below either SE
    other = price_note(perf, spec, df, antithetic=True, target_price=0.97, return_influence=True)
    assert mc_estimate(infl - other["coupon_influence"], antithetic=True)[1] < 0.2 * res["coupon_stderr"]
    with pytest.raises(ValueError, match="needs a target_price"):
        price_note(perf, spec, df, antithetic=True, return_influence=True)


def test_coupon_stderr_matches_dispersion_across_independent_runs():
    spec, df = AutocallSpec(), disc(OBS)
    coupons, stderrs = [], []
    for seed in range(40):
        perf = simulate_black_scholes(0.22, fwd, SPOT, OBS, 20_000, seed=100 + seed)
        res = price_note(perf, spec, df, antithetic=True, target_price=0.98)
        coupons.append(res["coupon"])
        stderrs.append(res["coupon_stderr"])
    # 40 runs: the empirical std is itself known to about 11%.
    assert np.std(coupons, ddof=1) == pytest.approx(np.mean(stderrs), rel=0.35)


def test_price_note_validation():
    spec = AutocallSpec()
    perf = simulate_black_scholes(0.2, fwd, SPOT, OBS, 1_000, seed=0)
    with pytest.raises(ValueError):
        price_note(perf, spec, np.ones(4), antithetic=True)
    with pytest.raises(ValueError):
        price_note(perf[:-1], spec, disc(OBS), antithetic=True)  # odd path count


# Analytic references


def test_black_references_against_numerical_integration():
    f, k, t, sigma, df = 1.07, 0.95, 3.0, 0.27, 0.91
    sd = sigma * np.sqrt(t)
    density = lambda x: stats.norm.pdf((np.log(x) + 0.5 * sd**2 - np.log(f)) / sd) / (x * sd)  # lognormal, mean f
    quad = lambda g, a, b: integrate.quad(lambda x: g(x) * density(x), a, b, limit=200)[0]
    assert black_call(f, k, t, sigma, df) == pytest.approx(df * quad(lambda x: x - k, k, np.inf), rel=1e-7)
    assert black_put(f, k, t, sigma, df) == pytest.approx(df * quad(lambda x: k - x, 0, k), rel=1e-7)
    assert black_digital_call(f, k, t, sigma, df) == pytest.approx(df * quad(lambda x: 1.0, k, np.inf), rel=1e-7)
    assert black_digital_put(f, k, t, sigma, df) == pytest.approx(df * quad(lambda x: 1.0, 0, k), rel=1e-7)


def test_black_put_call_parity_and_vectorisation():
    t = np.array([1.0, 2.0, 5.0])
    f, df = np.exp(0.01 * t), np.exp(-0.03 * t)
    call, put = black_call(f, 0.9, t, 0.2, df), black_put(f, 0.9, t, 0.2, df)
    assert call.shape == (3,)
    assert np.allclose(call - put, df * (f - 0.9))
    assert np.allclose(black_digital_call(f, 0.9, t, 0.2, df) + black_digital_put(f, 0.9, t, 0.2, df), df)
