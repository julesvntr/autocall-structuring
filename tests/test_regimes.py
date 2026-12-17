"""Tests of the historical statistics behind the regime teacher (`autocall.analysis.regimes`).

Known answers: chains simulated from known parameters (fixed seeds, tolerances in standard errors), enumeration of
every state path, hand-made price tables with exact statistics. The real basket serves the plumbing only: no number
of the real data is asserted here.
"""

import itertools
import json
import math
import re
import warnings
from dataclasses import replace
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from autocall.analysis import regimes as rg
from autocall.analysis.config import BASKET
from autocall.analysis.sensitivity import TRADING_DAYS, realised_stats
from autocall.backtest.history import BASKET_PROCESSED_FILE, load_basket_history

# A well-separated monthly chain in round numbers: per-month mean and standard deviation of the calm and of the crisis state, probability of entering a crisis and of staying in one.
TRUE_MEANS = np.array([0.010, -0.020])
TRUE_STDS = np.array([0.035, 0.105])
TRUE_P01, TRUE_P11 = 0.04, 0.85
N_MONTHS = 4000
RECOVERY_SEED = 2026
# Tolerance of the recovery, in standard errors of the estimators that would see the states. Hidden states inflate them, by up to 1.4 on this chain.
RECOVERY_Z = 6.0
WEAK_STDS = np.array([0.04, 0.07])  # a poorly separated chain: on a short sample its likelihood has several local maxima

PLAIN_JSON = (dict, list, str, int, float, bool, type(None))


def stationary_share(p01: float, p11: float) -> float:
    return p01 / (p01 + 1.0 - p11)


def simulate_states(n: int, p01: float, p11: float, start_share: float, rng: np.random.Generator) -> np.ndarray:
    """Crisis flags of n months; the state before the first month is crisis with probability start_share."""
    u = rng.random(n + 1)
    state = u[0] < start_share
    out = np.empty(n, dtype=bool)
    for t in range(n):
        state = u[t + 1] < (p11 if state else p01)
        out[t] = state
    return out


def simulate_hmm(n: int, seed: int, means=TRUE_MEANS, stds=TRUE_STDS, p01=TRUE_P01, p11=TRUE_P11) -> tuple[np.ndarray, np.ndarray]:
    """n monthly returns of the two-state chain started from its stationary law, and their true crisis flags."""
    rng = np.random.default_rng(seed)
    states = simulate_states(n, p01, p11, stationary_share(p01, p11), rng)
    k = states.astype(int)
    return means[k] + stds[k] * rng.standard_normal(n), states


def log_likelihood(y, means, stds, transition, initial) -> float:
    """Forward recursion in logarithms, without scaling: independent of the scaled recursion of the module."""
    log_b = -0.5 * ((y[:, None] - means) / stds) ** 2 - np.log(stds) - 0.5 * math.log(2.0 * math.pi)
    with np.errstate(divide="ignore"):
        log_p, alpha = np.log(transition), np.log(initial) + log_b[0]
    for t in range(1, len(y)):
        alpha = np.logaddexp(alpha[0] + log_p[0], alpha[1] + log_p[1]) + log_b[t]
    return float(np.logaddexp(alpha[0], alpha[1]))


def assert_plain_json(obj, path: str = "$") -> None:
    """Only dict, list, str, int, float, bool and None (no numpy scalar, no tuple), string keys, finite floats."""
    assert type(obj) in PLAIN_JSON, f"{path}: {type(obj).__name__}"
    if isinstance(obj, dict):
        for key, value in obj.items():
            assert type(key) is str, f"{path}: key {key!r}"
            assert_plain_json(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            assert_plain_json(value, f"{path}[{i}]")
    elif isinstance(obj, float):
        assert math.isfinite(obj), path


@pytest.fixture(scope="module")
def recovered():
    y, states = simulate_hmm(N_MONTHS, RECOVERY_SEED)
    months = pd.period_range("1700-01", periods=N_MONTHS, freq="M")
    return y, states, rg.fit_two_state_hmm(pd.Series(y, index=months))


# Hidden Markov model


def test_em_recovers_the_parameters_of_a_known_chain(recovered):
    _, states, fit = recovered
    counts = np.array([(~states).sum(), states.sum()])
    assert fit.converged and 0 < fit.n_iter < rg.DEFAULT_MAX_ITER and not fit.at_floor
    assert fit.stds[0] < fit.stds[1]
    np.testing.assert_array_less(np.abs(fit.means - TRUE_MEANS), RECOVERY_Z * TRUE_STDS / np.sqrt(counts))
    np.testing.assert_array_less(np.abs(fit.stds - TRUE_STDS), RECOVERY_Z * TRUE_STDS / np.sqrt(2 * counts))
    enter = np.array([TRUE_P01, TRUE_P11])  # probability that the next month is a crisis, from calm and from crisis
    np.testing.assert_array_less(np.abs(fit.transition[:, 1] - enter), RECOVERY_Z * np.sqrt(enter * (1.0 - enter) / counts))
    np.testing.assert_allclose(fit.transition.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(fit.initial.sum(), 1.0, atol=1e-12)

    # derived quantities: stationary law, mean lengths, annualisation
    np.testing.assert_allclose(fit.stationary @ fit.transition, fit.stationary, atol=1e-12)
    assert fit.crisis_share == pytest.approx(fit.stationary[1]) and fit.stationary.sum() == pytest.approx(1.0)
    assert fit.crisis_months == pytest.approx(1.0 / (1.0 - fit.p11)) and fit.calm_months == pytest.approx(1.0 / fit.p01)
    np.testing.assert_allclose(fit.annual_means, fit.means * rg.MONTHS_PER_YEAR)
    np.testing.assert_allclose(fit.annual_vols, fit.stds * math.sqrt(rg.MONTHS_PER_YEAR))
    assert fit.std_ratio == pytest.approx(fit.stds[1] / fit.stds[0])


def test_log_likelihood_never_decreases_and_is_the_one_of_the_returned_parameters(recovered):
    y, _, fit = recovered
    history = np.array(fit.log_likelihood_history)
    assert len(history) == fit.n_iter + 1 and history[-1] == fit.log_likelihood
    assert np.diff(history).min() > -1e-9  # EM: every iteration raises the likelihood (rounding aside)
    assert history[-1] - history[0] > 1.0  # and it had something to gain from the start
    # the last gain is the one that met the tolerance, the one before did not
    gains = np.diff(history)
    assert gains[-1] <= rg.DEFAULT_TOL * len(y) < gains[-2]
    # same value by a forward recursion in logarithms, at the returned parameters
    assert log_likelihood(y, fit.means, fit.stds, fit.transition, fit.initial) == pytest.approx(fit.log_likelihood, abs=1e-6)
    # a maximum: above the likelihood of the parameters that generated the data, from their stationary law
    share = stationary_share(TRUE_P01, TRUE_P11)
    truth = log_likelihood(y, TRUE_MEANS, TRUE_STDS, np.array([[1.0 - TRUE_P01, TRUE_P01], [1.0 - TRUE_P11, TRUE_P11]]), np.array([1.0 - share, share]))
    assert fit.log_likelihood > truth
    # every start ends at that maximum on this long, well-separated sample
    assert np.ptp(fit.start_log_likelihoods) < 10 * rg.DEFAULT_TOL * len(y) and not any(fit.start_at_floor)
    # the yardstick: one Gaussian state at the mean and standard deviation of the sample, far below on two-regime data
    one_state = float(np.sum(-0.5 * ((y - y.mean()) / y.std()) ** 2 - math.log(y.std()) - 0.5 * math.log(2.0 * math.pi)))
    assert fit.single_state_log_likelihood == pytest.approx(one_state, rel=1e-12)
    assert fit.log_likelihood - fit.single_state_log_likelihood > 0.1 * len(y)


def test_smoothed_probabilities_classify_most_months_right(recovered):
    y, states, fit = recovered
    assert fit.smoothed.shape == (len(y), 2) and fit.n_observations == len(y)
    assert fit.smoothed.min() >= 0.0 and fit.smoothed.max() <= 1.0
    np.testing.assert_allclose(fit.smoothed.sum(axis=1), 1.0, atol=1e-12)
    crisis = rg.classify_months(fit)
    assert crisis.dtype == bool and crisis.name == "crisis" and crisis.index.equals(fit.index)
    # the two densities overlap around zero, so no rule is always right; nine months in ten is well above the share of
    # the larger state (what a constant guess gets)
    assert (crisis.to_numpy() == states).mean() > 0.90 > max(states.mean(), 1.0 - states.mean())
    # a stricter threshold keeps fewer months
    assert rg.classify_months(fit, 0.9).sum() < crisis.sum() < rg.classify_months(fit, 0.1).sum()
    np.testing.assert_array_equal(rg.classify_months(fit, 0.9).to_numpy(), fit.smoothed[:, 1] > 0.9)
    for bad in (0.0, 1.0, 50.0):
        with pytest.raises(ValueError, match="threshold"):
            rg.classify_months(fit, bad)
    # a series without an index is labelled by position
    plain = rg.fit_two_state_hmm(y[:200], starts=rg.DEFAULT_STARTS[:1])
    assert plain.index is None and rg.classify_months(plain).index.equals(pd.RangeIndex(200))


@pytest.mark.parametrize("seed, max_iter", [(5, 3), (5, rg.DEFAULT_MAX_ITER), (6, rg.DEFAULT_MAX_ITER)])
def test_likelihood_and_smoothed_probabilities_match_the_enumeration_of_every_state_path(seed, max_iter):
    n = 14
    y, _ = simulate_hmm(n, seed)
    fit = rg.fit_two_state_hmm(y, max_iter=max_iter)  # converged or stopped early: the outputs describe the returned parameters
    assert fit.n_iter <= max_iter and (fit.converged or fit.n_iter == max_iter) and len(fit.log_likelihood_history) == fit.n_iter + 1
    density = np.exp(-0.5 * ((y[:, None] - fit.means) / fit.stds) ** 2) / (fit.stds * math.sqrt(2.0 * math.pi))
    paths = np.array(list(itertools.product((0, 1), repeat=n)))
    weight = fit.initial[paths[:, 0]] * density[np.arange(n), paths].prod(axis=1) * fit.transition[paths[:, :-1], paths[:, 1:]].prod(axis=1)
    assert math.log(weight.sum()) == pytest.approx(fit.log_likelihood, abs=1e-10)
    np.testing.assert_allclose(fit.smoothed[:, 1], (weight[:, None] * paths).sum(axis=0) / weight.sum(), atol=1e-12)


def test_one_em_iteration_is_the_closed_form_update_of_the_enumerated_posteriors():
    n = 14
    y, _ = simulate_hmm(n, 7)
    start = rg.DEFAULT_STARTS[3]  # a start with a gap between the two means
    means, stds, transition, initial = rg._start_parameters(start, y.mean(), y.std(), rg.MIN_STD_FRACTION * y.std())
    # posterior of every state path under the start, then the expected counts the M-step needs
    density = np.exp(-0.5 * ((y[:, None] - means) / stds) ** 2) / (stds * math.sqrt(2.0 * math.pi))
    paths = np.array(list(itertools.product((0, 1), repeat=n)))
    weight = initial[paths[:, 0]] * density[np.arange(n), paths].prod(axis=1) * transition[paths[:, :-1], paths[:, 1:]].prod(axis=1)
    posterior = weight / weight.sum()
    in_state = np.stack([posterior @ (paths == k) for k in (0, 1)], axis=1)
    moves = np.array([[posterior @ ((paths[:, :-1] == i) & (paths[:, 1:] == j)).sum(axis=1) for j in (0, 1)] for i in (0, 1)])
    new_means = in_state.T @ y / in_state.sum(axis=0)
    new_stds = np.sqrt((in_state * (y[:, None] - new_means) ** 2).sum(axis=0) / in_state.sum(axis=0))
    new_transition = moves / moves.sum(axis=1, keepdims=True)
    assert new_stds[0] < new_stds[1] and new_stds.min() > rg.MIN_STD_FRACTION * y.std()

    fit = rg.fit_two_state_hmm(y, starts=(start,), max_iter=1)
    assert fit.n_iter == 1 and not fit.converged
    np.testing.assert_allclose(fit.means, new_means, rtol=1e-12)
    np.testing.assert_allclose(fit.stds, new_stds, rtol=1e-12)
    np.testing.assert_allclose(fit.transition, new_transition, rtol=1e-12)
    np.testing.assert_allclose(fit.initial, in_state[0], rtol=1e-12)
    assert fit.log_likelihood_history[0] == pytest.approx(math.log(weight.sum()), abs=1e-10)


def test_the_fit_is_a_local_maximum_of_the_likelihood(recovered):
    y, states, fit = recovered
    counts = np.array([(~states).sum(), states.sum()])
    # Each parameter is moved by a tenth of the standard error it would have if the states were seen. Such a move
    # costs 0.1^2 / 2 of log-likelihood when they are, less when they are hidden (some information is lost): at least a
    # fifth of it is asked for, in both directions, which only a point with a zero gradient passes.
    move = 0.1
    steps = {
        "means": move * fit.stds / np.sqrt(counts),
        "stds": move * fit.stds / np.sqrt(2 * counts),
        "enter": move * np.sqrt(fit.transition[:, 1] * fit.transition[:, 0] / counts),
    }
    for name, step in steps.items():
        for state, sign in itertools.product((0, 1), (-1.0, 1.0)):
            means, stds, transition = fit.means.copy(), fit.stds.copy(), fit.transition.copy()
            if name == "enter":
                transition[state] += sign * step[state] * np.array([-1.0, 1.0])
            else:
                {"means": means, "stds": stds}[name][state] += sign * step[state]
            moved = log_likelihood(y, means, stds, transition, fit.initial)
            assert fit.log_likelihood - moved > 0.2 * 0.5 * move**2, (name, state, sign)


def test_a_date_no_state_explains_stops_the_recursion():
    # state 0 is certain and never left, and the second observation is a thousand of its standard deviations away
    stuck = rg._Parameters(np.array([0.0, 1.0]), np.array([1e-3, 1e-3]), np.eye(2), np.array([1.0, 0.0]))
    y = np.array([0.0, 1.0])
    with pytest.raises(FloatingPointError, match="observation 1"):
        rg._e_step(y, stuck)
    assert rg._run_em(y, stuck, 0.0, 10, 0.0) is None


def test_states_are_ordered_whatever_the_labels_of_the_start():
    y, _ = simulate_hmm(600, 7)
    start = rg.HmmStart(crisis_share=0.2, crisis_months=6.0, vol_ratio=2.0, mean_gap=1.0)
    # the same model with the two labels exchanged: the quiet state is its "crisis" (share 1 - 0.2, length 1 / p01,
    # inverse ratio, opposite gap)
    p01, _ = rg.transition_probabilities(start.crisis_share, start.crisis_months)
    mirror = rg.HmmStart(crisis_share=1.0 - start.crisis_share, crisis_months=1.0 / p01, vol_ratio=1.0 / start.vol_ratio, mean_gap=-start.mean_gap)
    a, b = rg.fit_two_state_hmm(y, starts=(start,)), rg.fit_two_state_hmm(y, starts=(mirror,))
    for fit in (a, b):
        assert fit.stds[0] < fit.stds[1] and fit.converged
    assert a.n_iter == b.n_iter and a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-9)
    for name in ("means", "stds", "transition", "initial", "smoothed"):
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=1e-8, atol=1e-10, err_msg=name)


def test_the_best_of_the_starts_is_returned():
    y, _ = simulate_hmm(40, 8, stds=WEAK_STDS)
    alone = [rg.fit_two_state_hmm(y, starts=(start,)) for start in rg.DEFAULT_STARTS]
    finals = [fit.log_likelihood for fit in alone]
    assert not any(fit.at_floor for fit in alone)
    assert max(finals) - min(finals) > 1.0  # the starts do not end at the same maximum: the choice matters
    winner = int(np.argmax(finals))
    best = rg.fit_two_state_hmm(y)
    assert best.start_index == winner and best.start == rg.DEFAULT_STARTS[winner]
    assert best.log_likelihood == finals[winner] and list(best.start_log_likelihoods) == finals
    assert best.start_at_floor == (False,) * len(rg.DEFAULT_STARTS)
    for name in ("means", "stds", "transition", "smoothed"):
        np.testing.assert_array_equal(getattr(best, name), getattr(alone[winner], name), err_msg=name)
    # the order of the starts changes the index of the winner, not the fit
    backwards = rg.fit_two_state_hmm(y, starts=rg.DEFAULT_STARTS[::-1])
    assert backwards.start == best.start and backwards.start_index == len(rg.DEFAULT_STARTS) - 1 - winner
    assert backwards.log_likelihood == best.log_likelihood


def test_the_floor_stops_a_state_collapsing_on_equal_observations():
    rng = np.random.default_rng(3)
    y = rng.standard_normal(60)
    y[20:32] = 3.0  # twelve equal months: a state devoted to them would have no variance, and an infinite likelihood
    fit = rg.fit_two_state_hmm(y)
    assert fit.std_floor == pytest.approx(rg.MIN_STD_FRACTION * y.std())
    assert fit.at_floor and all(fit.start_at_floor)  # every start collapses: the collapsed fit is returned, and says so
    assert fit.stds[0] == fit.std_floor < fit.stds[1]
    assert fit.means[0] == pytest.approx(3.0, abs=fit.std_floor) and (fit.smoothed[20:32, 0] > 0.99).all()
    assert math.isfinite(fit.log_likelihood) and np.isfinite(fit.smoothed).all()
    assert np.diff(fit.log_likelihood_history).min() > -1e-9
    assert_plain_json(fit.to_dict(with_history=True))


def test_a_fit_collapsed_on_an_outlier_is_ranked_below_the_regular_ones():
    y, _ = simulate_hmm(90, 2, stds=WEAK_STDS)
    fit = rg.fit_two_state_hmm(y)
    finals, collapsed = np.array(fit.start_log_likelihoods), np.array(fit.start_at_floor)
    assert collapsed.any() and not collapsed.all()
    assert finals[collapsed].max() > finals[~collapsed].max()
    assert not fit.at_floor and fit.log_likelihood == finals[~collapsed].max() and fit.stds[0] > fit.std_floor
    assert not collapsed[fit.start_index]
    # what a collapsed fit is: a state on the floor that holds the lowest month and nothing else
    spike = rg.fit_two_state_hmm(y, starts=(rg.DEFAULT_STARTS[int(np.argmax(collapsed))],))
    assert spike.at_floor and spike.stds[0] == spike.std_floor
    assert np.flatnonzero(spike.smoothed[:, 0] > 0.5).tolist() == [int(np.argmin(y))]


def test_state_weights_show_a_state_on_two_months_that_the_floor_does_not_catch():
    rng = np.random.default_rng(11)
    y = 0.05 * rng.standard_normal(60)
    y[17], y[41] = -0.300, -0.330  # two months far below the others and 0.03 apart: a state on them alone is wider than the floor
    fit = rg.fit_two_state_hmm(y)
    # by the rule of the floor this is a regular fit, from every start; its quiet state is the two months and the rest
    # of the sample is its "crisis"
    assert fit.converged and not fit.at_floor and not any(fit.start_at_floor) and fit.stds[0] > fit.std_floor
    assert np.flatnonzero(fit.smoothed[:, 0] > 0.5).tolist() == [17, 41] and fit.crisis_share > 0.9
    # the weights say what the floor does not: expected number of months in each state, calm then crisis
    weights = fit.state_weights
    np.testing.assert_allclose(weights, fit.smoothed.sum(axis=0), rtol=1e-12)
    assert weights.shape == (2,) and weights.sum() == pytest.approx(len(y), abs=1e-9)
    assert weights[0] == pytest.approx(2.0, abs=1e-3) and weights[1] == pytest.approx(58.0, abs=1e-3)
    out = fit.to_dict(with_smoothed=False)
    assert out["state_weights"] == {"calm": float(weights[0]), "crisis": float(weights[1])}
    assert_plain_json(out)
    # the same two months 0.002 apart are narrower than the floor: that state is caught
    y[41] = -0.302
    tight = rg.fit_two_state_hmm(y)
    assert tight.at_floor and all(tight.start_at_floor) and tight.state_weights[0] == pytest.approx(2.0, abs=1e-3)


def two_stretches(n_quiet: int, n_loud: int, seed: int, loud_first: bool = False) -> np.ndarray:
    """A quiet stretch and a loud one (monthly standard deviations 0.02 and 0.06): the regime of the second stretch lasts to the end."""
    rng = np.random.default_rng(seed)
    quiet, loud = 0.02 * rng.standard_normal(n_quiet), 0.06 * rng.standard_normal(n_loud)
    return np.r_[loud, quiet] if loud_first else np.r_[quiet, loud]


@pytest.mark.parametrize("loud_first", [False, True])
def test_a_state_the_series_never_shows_ending_is_never_left(loud_first):
    y = two_stretches(60, 100, 7, loud_first)
    fit = rg.fit_two_state_hmm(y)
    assert fit.converged and not fit.at_floor
    last = 0 if loud_first else 1  # the state of the second stretch: calm when the loud months come first
    # its exit probability is zero: not the small number at which EM, which only shrinks it, would stop on its tolerance
    np.testing.assert_array_equal(fit.transition[last], np.eye(2)[last])
    lengths = (fit.calm_months, fit.crisis_months)
    assert math.isinf(lengths[last]) and lengths[1 - last] == pytest.approx(1.0 / fit.transition[1 - last, last]) and lengths[1 - last] < len(y)
    assert fit.crisis_share == float(last) and fit.stationary.tolist() == np.eye(2)[last].tolist()
    out = fit.to_dict(with_smoothed=False)
    assert out["calm_months" if loud_first else "crisis_months"] is None and out["crisis_months" if loud_first else "calm_months"] == lengths[1 - last]
    assert out["stationary_shares"] == {"calm": 1.0 - last, "crisis": float(last)} and out["crisis_share"] == float(last)
    assert_plain_json(out)
    json.dumps(out, allow_nan=False)
    # the likelihood returned is the one of these parameters, it never went down on the way, and leaving that state at
    # any small rate would lower it: zero is where the series puts that probability
    assert log_likelihood(y, fit.means, fit.stds, fit.transition, fit.initial) == pytest.approx(fit.log_likelihood, abs=1e-8)
    assert len(fit.log_likelihood_history) == fit.n_iter + 1 and np.diff(fit.log_likelihood_history).min() > -1e-9
    for rate in (1e-6, 1e-3):
        leaving = fit.transition.copy()
        leaving[last] = (1.0 - rate) * np.eye(2)[last] + rate * np.eye(2)[1 - last]
        assert log_likelihood(y, fit.means, fit.stds, leaving, fit.initial) < fit.log_likelihood
    # such a fit has no crisis length or no crisis share to bootstrap, and the bootstrap says so
    assert not usable(fit)
    with pytest.raises(ValueError, match="longer than the series"):
        rg.bootstrap_two_state_hmm(fit, 4, 0)


def test_a_long_state_that_the_series_shows_ending_keeps_its_estimate():
    y = two_stretches(60, 100, 1)
    y[-4:] = 0.0  # four flat months at the end of the loud stretch: the crisis may be over, or not
    fit = rg.fit_two_state_hmm(y)
    assert fit.converged and not fit.at_floor
    # the fitted crisis lasts longer than the series on average, yet it is not "never left": the last month is about as
    # likely calm as not, and the exit probability is an estimate
    assert len(y) < fit.crisis_months < 10 * len(y) and 0.0 < fit.transition[1, 0] < 1.0 / len(y)
    assert 0.2 < fit.smoothed[-1, 1] < 0.8
    never_left = fit.transition.copy()
    never_left[1] = [0.0, 1.0]
    # with that probability at zero the series is less likely by about 0.14; a tenth of it is asked for
    assert log_likelihood(y, fit.means, fit.stds, never_left, fit.initial) < fit.log_likelihood - 0.014
    assert not usable(fit)  # the bootstrap leaves such a refit out all the same: a series does not measure a spell longer than itself


def test_boundary_points_are_tried_without_a_numerical_warning():
    # Loud months first, then quiet ones to the end of a long series: the calm state is never left. EM then also tries
    # the other first state, calm from the first month, hence calm for ever: a point where the crisis state is out of
    # reach at every date and the scaled recursions overflow.
    y = two_stretches(107, 215, 0, loud_first=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = rg.fit_two_state_hmm(y)
    assert fit.converged and fit.p01 == 0.0 and math.isinf(fit.calm_months) and fit.initial.argmax() == 1 and np.isfinite(fit.smoothed).all()
    point = rg._Parameters(fit.means, fit.stds, fit.transition, np.array([1.0, 0.0]))
    with np.errstate(over="ignore", invalid="ignore"):
        assert not np.isfinite(rg._e_step(y, point)[1]).all()  # premise: the plain recursions do not return probabilities there
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert rg._e_step_at_boundary(y, point) is None  # such a point is declined (None)
        regular = rg._e_step_at_boundary(y, rg._Parameters(fit.means, fit.stds, fit.transition, fit.initial))
    assert regular is not None and regular[0] == pytest.approx(fit.log_likelihood, abs=1e-9)
    np.testing.assert_allclose(regular[1], fit.smoothed, atol=1e-12)


def test_a_start_is_not_left_on_the_less_likely_first_state():
    # On this series plain EM from the fourth default start gives up the right first state early and stops on the other
    # one, a point that is not a maximum: the same parameters are more likely from the other first state.
    y, _ = simulate_hmm(120, 26, stds=WEAK_STDS)
    allowance = rg.DEFAULT_TOL * len(y) + 1e-9  # what a converged start may leave on the table: its tolerance, and rounding
    alone = [rg.fit_two_state_hmm(y, starts=(start,)) for start in rg.DEFAULT_STARTS]
    converged = [fit for fit in alone if fit.converged]  # the likelihood of this weakly separated sample is flat: a start can run out of iterations
    assert alone[3].converged and len(converged) >= 4
    for fit in converged:
        assert np.diff(fit.log_likelihood_history).min() > -1e-9 and len(fit.log_likelihood_history) == fit.n_iter + 1
        assert log_likelihood(y, fit.means, fit.stds, fit.transition, fit.initial) == pytest.approx(fit.log_likelihood, abs=1e-8)
        for first_state in np.eye(2):  # neither first state made certain is more likely than the law of the first state returned
            assert log_likelihood(y, fit.means, fit.stds, fit.transition, first_state) <= fit.log_likelihood + allowance
    # and that start ends at the highest of the likelihoods the starts reach, the one of the fit from all of them
    best = max(fit.log_likelihood for fit in alone)
    assert alone[3].log_likelihood == pytest.approx(best, abs=1e-6) and not alone[3].at_floor
    assert rg.fit_two_state_hmm(y).log_likelihood == best


@pytest.mark.parametrize(
    "series, message",
    [
        (np.full(60, 0.01), "constant"),
        (np.zeros(60), "constant"),
        (np.linspace(-0.05, 0.05, rg.MIN_OBSERVATIONS - 1), "too short"),
        (np.array([]), "too short"),
        (np.r_[np.linspace(-0.05, 0.05, 30), np.nan], "missing or infinite"),
        (np.r_[np.linspace(-0.05, 0.05, 30), np.inf], "missing or infinite"),
        (np.zeros((30, 2)), "one-dimensional"),
    ],
)
def test_a_degenerate_series_raises_a_clear_error(series, message):
    with pytest.raises(ValueError, match=message):
        rg.fit_two_state_hmm(series)


def test_bad_settings_and_starts_raise():
    y, _ = simulate_hmm(60, 1)
    with pytest.raises(ValueError, match="starts"):
        rg.fit_two_state_hmm(y, starts=())
    with pytest.raises(ValueError, match="starts"):
        rg.fit_two_state_hmm(y, starts=((0.2, 6.0, 2.0),))
    with pytest.raises(ValueError, match="max_iter"):
        rg.fit_two_state_hmm(y, max_iter=0)
    with pytest.raises(ValueError, match="tol"):
        rg.fit_two_state_hmm(y, tol=-1.0)
    assert rg.fit_two_state_hmm(y[: rg.MIN_OBSERVATIONS]).n_observations == rg.MIN_OBSERVATIONS
    for bad in (
        {"crisis_share": 0.0, "crisis_months": 6.0, "vol_ratio": 2.0},
        {"crisis_share": 1.0, "crisis_months": 6.0, "vol_ratio": 2.0},
        {"crisis_share": 0.2, "crisis_months": 0.5, "vol_ratio": 2.0},
        {"crisis_share": 0.2, "crisis_months": 6.0, "vol_ratio": 0.0},
        {"crisis_share": 0.9, "crisis_months": 1.5, "vol_ratio": 2.0},  # no chain: p01 would exceed one
        {"crisis_share": 0.5, "crisis_months": 6.0, "vol_ratio": 2.0, "mean_gap": 2.0},  # the gap alone is the whole variance
    ):
        with pytest.raises(ValueError):
            rg.HmmStart(**bad)
    # the default starts are valid, distinct, and every one is a moment-matched model of the sample
    assert len(set(rg.DEFAULT_STARTS)) == len(rg.DEFAULT_STARTS) >= 2
    for start in rg.DEFAULT_STARTS:
        means, stds, transition, initial = rg._start_parameters(start, 0.004, 0.05, 0.0)
        assert initial @ means == pytest.approx(0.004) and initial @ (stds**2 + (means - 0.004) ** 2) == pytest.approx(0.05**2)
        np.testing.assert_allclose(initial @ transition, initial, rtol=0, atol=1e-12)
        assert stds[1] / stds[0] == pytest.approx(start.vol_ratio) and (means[0] - means[1]) / 0.05 == pytest.approx(start.mean_gap)


def test_transition_probabilities_are_the_inverse_of_the_fit_properties(recovered):
    fit = recovered[2]
    assert rg.transition_probabilities(fit.crisis_share, fit.crisis_months) == pytest.approx((fit.p01, fit.p11), abs=1e-12)
    p01, p11 = rg.transition_probabilities(0.25, 4.0)
    assert p11 == 0.75 and p01 == pytest.approx(0.25 * 0.25 / 0.75)
    assert stationary_share(p01, p11) == pytest.approx(0.25)
    assert rg.transition_probabilities(0.0, 4.0) == (0.0, 0.75)
    for share, months in ((1.0, 4.0), (-0.1, 4.0), (0.3, 0.5), (0.9, 1.5)):
        with pytest.raises(ValueError):
            rg.transition_probabilities(share, months)

    # a calm state left after one month (p01 = 1) is a chain like another: the p01 recomputed from its share and its crisis
    # length lands a rounding error above or below one, and comes back as a probability
    for p11 in np.linspace(0.05, 0.999, 400):
        p01, back = rg.transition_probabilities(stationary_share(1.0, p11), 1.0 / (1.0 - p11))
        assert 1.0 - 1e-12 < p01 <= 1.0 and back == pytest.approx(p11, abs=1e-12), p11
    # beyond rounding there is no such chain. Crises of two months (p11 = 1 / 2) with p01 = 1 + excess: share = (1 + excess) / (1.5 + excess)
    assert rg.PROBABILITY_ROUNDING < 1e-9
    inside, beyond = 0.1 * rg.PROBABILITY_ROUNDING, 1e-9
    assert rg.transition_probabilities((1.0 + inside) / (1.5 + inside), 2.0) == (1.0, 0.5)
    with pytest.raises(ValueError, match="no two-state chain"):
        rg.transition_probabilities((1.0 + beyond) / (1.5 + beyond), 2.0)


def test_fit_to_dict_is_plain_json(recovered):
    _, _, fit = recovered
    full = fit.to_dict(with_history=True)
    assert_plain_json(full)
    json.dumps(full, allow_nan=False)
    assert full["states"] == ["calm", "crisis"] and full["n_observations"] == N_MONTHS
    assert (full["first_observation"], full["last_observation"]) == ("1700-01", str(fit.index[-1]))
    assert full["observations"][:2] == ["1700-01", "1700-02"] and len(full["smoothed_crisis_probability"]) == N_MONTHS
    assert full["std_monthly"] == {"calm": float(fit.stds[0]), "crisis": float(fit.stds[1])}
    assert full["vol_annualised"]["crisis"] == float(fit.annual_vols[1]) and full["mean_annualised"]["calm"] == float(fit.annual_means[0])
    assert full["transition_matrix"] == fit.transition.tolist() and (full["p01"], full["p11"]) == (fit.p01, fit.p11)
    assert full["stationary_shares"] == {"calm": float(fit.stationary[0]), "crisis": float(fit.stationary[1])}
    assert full["crisis_share"] == fit.crisis_share and full["crisis_months"] == fit.crisis_months
    assert full["log_likelihood_history"][-1] == full["log_likelihood"] and full["log_likelihood_history"][0] == full["log_likelihood_at_start"]
    assert full["log_likelihood_gain_over_single_state"] == pytest.approx(full["log_likelihood"] - full["log_likelihood_single_state"])
    assert full["start"] == rg.DEFAULT_STARTS[full["start_index"]].to_dict() and len(full["start_log_likelihoods"]) == len(rg.DEFAULT_STARTS)
    short = fit.to_dict(with_smoothed=False)
    assert set(full) - set(short) == {"observations", "smoothed_crisis_probability", "log_likelihood_history"}
    # a chain that never leaves the crisis state: undefined quantities are None, not NaN or inf
    stuck = replace(fit, transition=np.array([[1.0, 0.0], [0.0, 1.0]])).to_dict(with_smoothed=False)
    assert stuck["crisis_months"] is None and stuck["calm_months"] is None and stuck["stationary_shares"] == {"calm": None, "crisis": None}
    assert_plain_json(stuck)


def test_crisis_spells_are_the_maximal_runs_of_crisis_months(recovered):
    months = pd.period_range("2020-01", periods=12, freq="M")
    flags = np.zeros(12, dtype=bool)
    flags[[2, 3, 6, 10, 11]] = True
    crisis = pd.Series(flags, index=months)
    expected = [("2020-03", "2020-04"), ("2020-07", "2020-07"), ("2020-11", "2020-12")]
    assert rg.crisis_spells(crisis) == expected
    assert rg.crisis_spells(pd.Series(flags, index=months.to_timestamp(how="end").normalize())) == expected
    assert rg.crisis_spells(crisis.iloc[::-1]) == expected
    assert rg.crisis_spells(pd.Series(np.zeros(12, dtype=bool), index=months)) == []
    assert rg.crisis_spells(pd.Series(np.ones(12, dtype=bool), index=months)) == [("2020-01", "2020-12")]
    # a hole in the calendar ends a spell: nothing says the missing month was a crisis
    assert rg.crisis_spells(pd.Series(np.ones(11, dtype=bool), index=months.delete(5))) == [("2020-01", "2020-05"), ("2020-07", "2020-12")]
    assert rg.crisis_spells(pd.Series([True, True, False, True])) == [("0", "1"), ("3", "3")]

    # from a fit: the smoothed probabilities above the threshold, month by month
    fit = recovered[2]
    smoothed = np.column_stack([1.0 - np.array([0.1, 0.6, 0.7, 0.5, 0.2, 0.9]), [0.1, 0.6, 0.7, 0.5, 0.2, 0.9]])
    small = replace(fit, smoothed=smoothed, index=pd.period_range("2008-08", periods=6, freq="M"))
    assert rg.crisis_spells(rg.classify_months(small)) == [("2008-09", "2008-10"), ("2009-01", "2009-01")]  # 0.5 itself is not above 0.5
    assert rg.crisis_spells(rg.classify_months(small, 0.65)) == [("2008-10", "2008-10"), ("2009-01", "2009-01")]
    # and on the simulated chain: the spells hold exactly the months classified in crisis, in order, without overlap
    crisis = rg.classify_months(fit)
    spells = rg.crisis_spells(crisis)
    lengths = [pd.Period(last, "M").ordinal - pd.Period(first, "M").ordinal + 1 for first, last in spells]
    assert sum(lengths) == int(crisis.sum()) and min(lengths) >= 1
    assert all(prev_last < first for (_, prev_last), (first, _) in zip(spells, spells[1:]))


# Number of crisis months


def enumerated_law(n: int, p01: float, p11: float, start_share: float) -> np.ndarray:
    law = np.zeros(n + 1)
    for path in itertools.product((0, 1), repeat=n + 1):
        probability = start_share if path[0] else 1.0 - start_share
        for previous, current in zip(path, path[1:]):
            enter = p11 if previous else p01
            probability *= enter if current else 1.0 - enter
        law[sum(path[1:])] += probability
    return law


@pytest.mark.parametrize(
    "p01, p11, start_share",
    [(0.05, 0.85, 0.25), (0.05, 0.85, 0.0), (0.05, 0.85, 1.0), (0.30, 0.20, 0.5), (0.0, 0.9, 0.4), (0.2, 1.0, 0.1), (1.0, 0.0, 0.0)],
)
def test_crisis_month_distribution_equals_the_enumeration_of_the_paths(p01, p11, start_share):
    for n in (0, 1, 2, 8):
        law = rg.crisis_month_distribution(n, p01, p11, start_share)
        assert law.shape == (n + 1,) and law.min() >= 0.0 and law.sum() == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(law, enumerated_law(n, p01, p11, start_share), atol=1e-14)


def test_crisis_month_distribution_limits_and_bad_inputs():
    np.testing.assert_array_equal(rg.crisis_month_distribution(0, 0.1, 0.9, 0.3), [1.0])
    np.testing.assert_allclose(rg.crisis_month_distribution(6, 0.0, 0.9, 0.0), np.eye(7)[0])
    np.testing.assert_allclose(rg.crisis_month_distribution(6, 0.3, 1.0, 1.0), np.eye(7)[6])
    # no memory (p01 = p11 = p): a binomial law, whatever the start
    n, p = 12, 0.3
    binomial = [math.comb(n, c) * p**c * (1.0 - p) ** (n - c) for c in range(n + 1)]
    np.testing.assert_allclose(rg.crisis_month_distribution(n, p, p, 0.9), binomial, rtol=0, atol=1e-12)
    for args in ((-1, 0.1, 0.9, 0.3), (6, 1.2, 0.9, 0.3), (6, 0.1, -0.1, 0.3), (6, 0.1, 0.9, 1.5)):
        with pytest.raises(ValueError):
            rg.crisis_month_distribution(*args)
    with pytest.raises(TypeError):
        rg.crisis_month_distribution(6.5, 0.1, 0.9, 0.3)


@pytest.mark.parametrize("p01, p11", [(TRUE_P01, TRUE_P11), (0.054, 0.884), (0.30, 0.20)])
def test_crisis_month_distribution_moments_under_the_stationary_law(p01, p11):
    n = 60
    share = stationary_share(p01, p11)
    law = rg.crisis_month_distribution(n, p01, p11, share)
    counts = np.arange(n + 1)
    mean = law @ counts
    assert law.sum() == pytest.approx(1.0, abs=1e-12) and mean == pytest.approx(n * share, rel=1e-12)
    # variance of the time spent in a state of a stationary two-state chain: the autocorrelation of the indicator is
    # lam^k with lam = p11 - p01, so Var = v (n + 2 sum_{k<n} (n - k) lam^k) with v = share (1 - share)
    lam = p11 - p01
    variance = share * (1.0 - share) * (n + 2.0 * sum((n - k) * lam**k for k in range(1, n)))
    assert law @ (counts - mean) ** 2 == pytest.approx(variance, rel=1e-10)


def test_crisis_month_distribution_matches_a_simulated_chain():
    n, p01, p11, start_share, n_chains = 24, 0.08, 0.80, 0.9, 200_000  # two years, started mostly in crisis
    rng = np.random.default_rng(20261118)
    state = rng.random(n_chains) < start_share
    count = np.zeros(n_chains, dtype=np.int64)
    for _ in range(n):
        state = rng.random(n_chains) < np.where(state, p11, p01)
        count += state
    law = rg.crisis_month_distribution(n, p01, p11, start_share)
    frequency = np.bincount(count, minlength=n + 1) / n_chains
    stderr = np.sqrt(law * (1.0 - law) / n_chains)
    assert (np.abs(frequency - law) <= 4.0 * stderr + 1e-12).all()
    counts = np.arange(n + 1)
    mean = law @ counts
    assert abs(count.mean() - mean) <= 4.0 * math.sqrt(law @ (counts - mean) ** 2 / n_chains)
    # the start matters: a chain started in crisis spends more months there than one started from the stationary law
    assert mean > rg.crisis_month_distribution(n, p01, p11, stationary_share(p01, p11)) @ counts


# Monthly returns and regime statistics on hand-made tables

# Eight daily moves per month: three +-1 patterns with zero mean, orthogonal to one another (columns)
WALSH = np.array([[1, -1, 1, -1, 1, -1, 1, -1], [1, 1, -1, -1, 1, 1, -1, -1], [1, 1, 1, 1, -1, -1, -1, -1]], dtype=float).T
STOCK_SCALE = np.array([1.0, 2.0, 3.0])  # stock B moves twice as much as A, stock C three times
CALM_MOVE, CRISIS_MOVE = 0.004, 0.010  # daily log-move of stock A in a calm month, in a crisis month


def regime_table() -> pd.DataFrame:
    """Closes of three stocks over four months of eight returns each: January and March calm, February and April crisis.
    Calm months: three orthogonal patterns (correlations 0). Crisis months: A and B share one pattern (correlation 1), C mixes
    it equally with another one (correlation 1 / sqrt(2) with each)."""
    calm = CALM_MOVE * STOCK_SCALE * WALSH
    mixed = (WALSH[:, 0] + WALSH[:, 1]) / math.sqrt(2.0)
    crisis = CRISIS_MOVE * STOCK_SCALE * np.column_stack([WALSH[:, 0], WALSH[:, 0], mixed])
    returns = np.vstack([calm, crisis, calm, crisis])
    dates = pd.DatetimeIndex(["2023-12-29"]).append([pd.bdate_range(f"2024-{month:02d}-01", periods=8) for month in (1, 2, 3, 4)])
    closes = 100.0 * np.exp(np.vstack([np.zeros(3), np.cumsum(returns, axis=0)]))
    return pd.DataFrame(closes, index=dates, columns=["A", "B", "C"])


def test_monthly_basket_returns_sum_to_the_total_log_return():
    dates = pd.DatetimeIndex(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02", "2024-03-01"])
    prices = pd.DataFrame({"A": [100.0, 110.0, 121.0, 121.0, 100.0], "B": [50.0, 50.0, 25.0, 50.0, 50.0]}, index=dates)
    monthly = rg.monthly_basket_returns(prices)
    step = math.log(1.1)
    assert isinstance(monthly.index, pd.PeriodIndex) and [str(m) for m in monthly.index] == ["2024-01", "2024-02", "2024-03"]
    assert monthly.index.name == "month" and monthly.name == "basket_log_return"
    # January: A +10 %. February (the move over the month end belongs to it): A +10 %, B halves then doubles.
    # March: A back to 100. Each is the average over the two stocks.
    np.testing.assert_allclose(monthly.to_numpy(), [0.5 * step, 0.5 * step, -step], rtol=0, atol=1e-12)
    assert monthly.sum() == pytest.approx(0.0, abs=1e-12)

    # any table: the months sum to the average over the stocks of ln(last close / first close)
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2019-11-13", periods=400)
    table = pd.DataFrame(100.0 * np.exp(np.cumsum(0.02 * rng.standard_normal((400, 3)), axis=0)), index=days, columns=list("XYZ"))
    monthly = rg.monthly_basket_returns(table)
    assert monthly.sum() == pytest.approx(np.log(table.iloc[-1] / table.iloc[0]).mean(), abs=1e-12)
    assert len(monthly) == len(set(zip(days.year[1:], days.month[1:]))) and monthly.index.is_monotonic_increasing
    # rows in any order, and a date on which one stock has no close is not a common date: the return spans it
    holed = table.copy()
    holed.iloc[7, 1] = np.nan
    np.testing.assert_allclose(rg.monthly_basket_returns(holed.iloc[::-1]).to_numpy(), rg.monthly_basket_returns(table.drop(days[7])).to_numpy(), atol=1e-15)
    # a single stock is a basket of one
    alone = rg.monthly_basket_returns(table["X"])
    assert alone.sum() == pytest.approx(math.log(table["X"].iloc[-1] / table["X"].iloc[0]), abs=1e-12)

    for bad, message in (
        (table.reset_index(drop=True), "DatetimeIndex"),
        (table.assign(X=-table["X"]), "strictly positive"),
        (table.iloc[:1], "two common dates"),
        (pd.concat([table.iloc[:3], table.iloc[:3]]), "duplicated"),
    ):
        with pytest.raises(ValueError, match=message):
            rg.monthly_basket_returns(bad)


def test_regime_statistics_on_a_hand_made_table():
    prices = regime_table()
    crisis = pd.Series([False, True, False, True], index=pd.period_range("2024-01", periods=4, freq="M"))
    stats = rg.regime_statistics(prices, crisis)
    assert_plain_json(stats)
    # each regime holds two months of eight returns of zero mean: variance (ddof = 1) = 16 moves^2 / 15
    annual = math.sqrt(16.0 / 15.0) * math.sqrt(TRADING_DAYS)
    assert stats["names"] == ["A", "B", "C"] and (stats["first_return_date"], stats["last_return_date"]) == ("2024-01-01", "2024-04-10")
    for state, move in (("calm", CALM_MOVE), ("crisis", CRISIS_MOVE)):
        block = stats[state]
        assert (block["n_days"], block["n_months"]) == (16, 2)
        assert [block["vols"][name] for name in "ABC"] == pytest.approx(list(move * STOCK_SCALE * annual), rel=1e-9)
        assert block["mean_vol"] == pytest.approx(move * STOCK_SCALE.mean() * annual, rel=1e-9)
    root = 1.0 / math.sqrt(2.0)
    np.testing.assert_allclose(stats["calm"]["correlation"], np.eye(3), atol=1e-9)
    np.testing.assert_allclose(stats["crisis"]["correlation"], [[1.0, 1.0, root], [1.0, 1.0, root], [root, root, 1.0]], atol=1e-9)
    assert stats["calm"]["mean_pairwise_correlation"] == pytest.approx(0.0, abs=1e-9)
    assert stats["crisis"]["mean_pairwise_correlation"] == pytest.approx((1.0 + 2.0 * root) / 3.0, abs=1e-9)
    assert stats["vol_ratio"] == pytest.approx(CRISIS_MOVE / CALM_MOVE, rel=1e-9)
    assert stats["rho_gap"] == pytest.approx((1.0 + 2.0 * root) / 3.0, abs=1e-9)
    assert stats["share_of_days_in_crisis"] == 0.5 and stats["annualisation"] == f"sqrt({TRADING_DAYS})"
    # basket: orthogonal patterns add in variance in calm months; in crisis months A, B and half of C share one pattern
    assert stats["calm"]["basket_vol"] == pytest.approx(CALM_MOVE * math.sqrt((STOCK_SCALE**2).sum()) / 3.0 * annual, rel=1e-9)
    shared, other = STOCK_SCALE[0] + STOCK_SCALE[1] + STOCK_SCALE[2] * root, STOCK_SCALE[2] * root
    assert stats["crisis"]["basket_vol"] == pytest.approx(CRISIS_MOVE * math.hypot(shared, other) / 3.0 * annual, rel=1e-9)

    # the months can be given as dates, in any order; every month of the prices must be classified
    by_date = pd.Series(crisis.to_numpy(), index=crisis.index.to_timestamp(how="end").normalize())
    assert rg.regime_statistics(prices, by_date.iloc[::-1]) == stats
    with pytest.raises(ValueError, match="not classified"):
        rg.regime_statistics(prices, crisis.iloc[:3])
    with pytest.raises(ValueError, match="distinct months"):
        rg.regime_statistics(prices, pd.Series([True, False, True, False]))
    with pytest.raises(ValueError, match="crisis regime holds 0 daily returns"):
        rg.regime_statistics(prices, pd.Series(False, index=crisis.index))
    unknown = pd.Series([False, True, None, True], index=crisis.index, dtype=object)  # a month without a flag is not a crisis by default
    for call in (lambda: rg.regime_statistics(prices, unknown), lambda: rg.crisis_spells(unknown)):
        with pytest.raises(ValueError, match="missing flags"):
            call()
    # one stock: volatilities but no correlation
    single = rg.regime_statistics(prices["A"], crisis)
    assert single["rho_gap"] is None and single["calm"]["mean_pairwise_correlation"] is None
    assert single["vol_ratio"] == pytest.approx(CRISIS_MOVE / CALM_MOVE, rel=1e-9)
    assert_plain_json(single)


def test_regime_statistics_use_the_estimators_of_realised_stats():
    rng = np.random.default_rng(9)
    days = pd.bdate_range("2021-01-04", "2021-06-30")
    chol = np.linalg.cholesky(np.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.5], [0.3, 0.5, 1.0]]))
    moves = 0.015 * rng.standard_normal((len(days), 3)) @ chol.T
    prices = pd.DataFrame(100.0 * np.exp(np.cumsum(moves, axis=0)), index=days, columns=["TTE.PA", "MC.PA", "SAN.PA"])
    months = pd.period_range("2021-01", "2021-06", freq="M")
    crisis = pd.Series(months >= pd.Period("2021-05", "M"), index=months)  # the last two months: one block of dates per regime
    stats = rg.regime_statistics(prices, crisis)
    last_calm_day = days[days < "2021-05-01"][-1]
    reference = {"calm": realised_stats(prices, until=last_calm_day), "crisis": realised_stats(prices, start_after=last_calm_day)}
    for state, expected in reference.items():
        block = stats[state]
        assert block["n_days"] == expected.n_returns
        assert block["vols"] == pytest.approx(expected.to_dict()["vols"], rel=1e-12)
        np.testing.assert_allclose(block["correlation"], expected.corr, atol=1e-12)
        assert block["mean_pairwise_correlation"] == pytest.approx(expected.mean_pairwise_corr, abs=1e-12)
    assert stats["calm"]["n_months"] == 4 and stats["crisis"]["n_months"] == 2
    assert stats["calm"]["n_days"] + stats["crisis"]["n_days"] == len(days) - 1
    # the share of the days in crisis, on regimes of unequal sizes: two months of six (the share of calm days is the larger one)
    assert stats["share_of_days_in_crisis"] == pytest.approx(reference["crisis"].n_returns / (len(days) - 1), abs=1e-15)
    assert reference["crisis"].n_returns < reference["calm"].n_returns and stats["share_of_days_in_crisis"] < 0.5


# Tail statistics on hand-made tables

CRASH_ROWS = (10, 11, 40, 70)  # positions of the four crash days among the eighty returns
# Log-returns of A, B, C on the crash days. A and B: a common pattern (correlation 1); C: orthogonal to it (correlation 0).
# Days 1 and 2: every stock loses more than 5 %. Days 3 and 4: C's log-return is below -0.05 but its close is only
# 4.97 % below the previous one (ln 0.95 = -0.0513): not a joint fall.
CRASH_RETURNS = np.array([[-0.077, -0.068, -0.066], [-0.061, -0.060, -0.096], [-0.061, -0.060, -0.051], [-0.061, -0.060, -0.051]])


def tail_table() -> pd.DataFrame:
    """Eighty daily returns of three stocks: 76 ordinary days of uncorrelated +-1 % moves and four crash days."""
    block = 0.01 * np.array([[1, 1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, 1]], dtype=float)
    returns = np.empty((80, 3))
    is_crash = np.zeros(80, dtype=bool)
    is_crash[list(CRASH_ROWS)] = True
    returns[is_crash], returns[~is_crash] = CRASH_RETURNS, np.tile(block, (19, 1))
    closes = 100.0 * np.exp(np.vstack([np.zeros(3), np.cumsum(returns, axis=0)]))
    return pd.DataFrame(closes, index=pd.bdate_range("2024-01-01", periods=81), columns=["A", "B", "C"])


def test_tail_statistics_daily_blocks_on_a_hand_made_table():
    prices = tail_table()
    days = prices.index[1:]
    crash_days = [days[row].date().isoformat() for row in CRASH_ROWS]
    tails = rg.tail_statistics(prices)
    assert_plain_json(tails)
    json.dumps(tails, allow_nan=False)
    assert tails["names"] == ["A", "B", "C"] and tails["n_daily_returns"] == 80
    assert (tails["first_return_date"], tails["last_return_date"]) == (days[0].date().isoformat(), days[-1].date().isoformat())

    worst = tails["worst_daily_log_return"]
    for name, value, day in (("A", -0.077, crash_days[0]), ("B", -0.068, crash_days[0]), ("C", -0.096, crash_days[1])):
        assert worst[name]["log_return"] == pytest.approx(value, abs=1e-12) and worst[name]["date"] == day
        assert worst[name]["simple_return"] == pytest.approx(math.expm1(value), abs=1e-12)

    joint = tails["joint_falls"]
    assert joint["threshold"] == rg.JOINT_FALL_THRESHOLD and joint["n_days"] == 2 and joint["dates"] == crash_days[:2]
    assert (CRASH_RETURNS[2:] < -rg.JOINT_FALL_THRESHOLD).all()

    corr = tails["tail_correlation"]
    assert corr["tail_share"] == rg.TAIL_SHARE and (corr["n_tail_days"], corr["n_other_days"]) == (4, 76)
    basket = CRASH_RETURNS.mean(axis=1)
    assert basket.max() < corr["basket_return_cut"] < -0.01 / 3.0  # between the mildest crash day and the worst ordinary day
    measured, benchmark = corr["mean_pairwise_correlation"], corr["gaussian_benchmark"]
    assert measured["tail_days"] == pytest.approx(1.0 / 3.0, abs=1e-9)
    assert measured["other_days"] == pytest.approx(0.0, abs=1e-9)
    assert measured["all_days"] == pytest.approx(realised_stats(prices).mean_pairwise_corr, abs=1e-12)
    assert corr["excess_over_gaussian"] == {k: pytest.approx(measured[k] - benchmark[k]) for k in ("tail_days", "other_days")}

    # less than a year of closes: no complete window, nothing to report
    for years in rg.WINDOW_YEARS:
        block = tails["worst_of_windows"][f"{years}y"]
        assert block["n_windows"] == 0 and block["n_incomplete_windows_excluded"] == 81 and block["overlapping"] is False
        assert block["share_below_60pct"] is None and block["share_below_80pct"] is None and block["lowest_worst_of_performance"] is None


def test_tail_statistics_windows_on_a_hand_made_table():
    assert rg.WINDOW_YEARS == (1, 5) and rg.WORST_OF_LEVELS == (0.60, 0.80)  # the table below is built for these
    n = 97  # month starts over eight years: a window of k years ends exactly 12 k rows later
    dates = pd.date_range("2010-01-01", periods=n, freq="MS")
    row = np.arange(n)
    prices = pd.DataFrame(
        {
            "A": np.full(n, 100.0),
            "B": np.where(row < 30, 100.0, 50.0),  # halves at row 30: below both levels
            "C": np.where(row < 70, 100.0, 75.0),  # loses a quarter at row 70: below 80 %, not below 60 %
            "D": np.where(row < 45, 100.0, 80.0),  # ends at 80 % exactly: not below 80 %
        },
        index=dates,
    )
    tails = rg.tail_statistics(prices)
    assert_plain_json(tails)
    windows = tails["worst_of_windows"]
    assert windows["levels"] == [0.6, 0.8]
    span_years = (dates[-1] - dates[0]).days / rg.YEAR_DAYS

    one = windows["1y"]
    # 85 complete windows (rows 0..84). The worst-of is 50 % in the 12 windows that contain row 30 (starts 18..29),
    # 75 % in the 12 that contain row 70, 80 % exactly in the 12 that contain row 45, 100 % elsewhere.
    assert (one["years"], one["n_windows"], one["n_incomplete_windows_excluded"]) == (1, 85, 12)
    assert (one["n_below_60pct"], one["n_below_80pct"]) == (12, 24)
    assert one["share_below_60pct"] == pytest.approx(12 / 85) and one["share_below_80pct"] == pytest.approx(24 / 85)
    assert one["lowest_worst_of_performance"] == 0.5 and one["lowest_worst_of_start_date"] == dates[18].date().isoformat()
    assert (one["first_start_date"], one["last_start_date"], one["last_end_date"]) == ("2010-01-01", "2017-01-01", "2018-01-01")
    assert one["overlapping"] is True and one["effective_independent_windows"] == pytest.approx(span_years)

    five = windows["5y"]
    # 37 complete windows (rows 0..36): 50 % for the 30 that start before row 30, 75 % for the 7 others (all contain row 70)
    assert (five["years"], five["n_windows"], five["n_incomplete_windows_excluded"]) == (5, 37, 60)
    assert (five["n_below_60pct"], five["n_below_80pct"]) == (30, 37)
    assert five["share_below_60pct"] == pytest.approx(30 / 37) and five["share_below_80pct"] == 1.0
    assert five["lowest_worst_of_performance"] == 0.5 and five["lowest_worst_of_start_date"] == "2010-01-01"
    assert (five["first_start_date"], five["last_start_date"], five["last_end_date"]) == ("2010-01-01", "2013-01-01", "2018-01-01")
    assert five["overlapping"] is True and five["effective_independent_windows"] == pytest.approx(span_years / 5)

    # no day on which the four stocks fall together; the worst day of B is its halving
    assert tails["joint_falls"]["n_days"] == 0 and tails["joint_falls"]["dates"] == []
    assert tails["worst_daily_log_return"]["B"] == {"log_return": pytest.approx(math.log(0.5)), "simple_return": pytest.approx(-0.5), "date": dates[30].date().isoformat()}
    # stock A never moves: its correlations do not exist, and are None rather than NaN
    corr = tails["tail_correlation"]
    assert corr["mean_pairwise_correlation"] == {"tail_days": None, "other_days": None, "all_days": None}
    assert corr["gaussian_benchmark"] == {"tail_days": None, "other_days": None} == corr["excess_over_gaussian"]

    # windows that only touch at one date do not overlap
    yearly = prices.loc[dates[[0, 12, 24]]]
    block = rg.tail_statistics(yearly)["worst_of_windows"]["1y"]
    assert block["n_windows"] == 2 and block["overlapping"] is False and block["n_incomplete_windows_excluded"] == 1

    # an anniversary that is not a trading date (Sunday 3 January 2021): the window ends on the first date after it
    sparse = pd.DataFrame({"A": [100.0, 100.0, 70.0, 100.0]}, index=pd.DatetimeIndex(["2020-01-03", "2020-12-31", "2021-01-04", "2021-01-05"]))
    block = rg.tail_statistics(sparse)["worst_of_windows"]["1y"]
    assert (block["n_windows"], block["n_incomplete_windows_excluded"], block["last_end_date"]) == (1, 3, "2021-01-04")
    assert block["lowest_worst_of_performance"] == 0.7 and (block["n_below_60pct"], block["n_below_80pct"]) == (0, 1)


def test_tail_correlation_of_gaussian_returns_matches_its_benchmark():
    # closed form on two stocks of equal volatility: basket part of variance v (1 + rho), residual part 1 - rho, with v
    # the variance of a standard normal truncated to the lowest TAIL_SHARE (or to the rest)
    cut = NormalDist().inv_cdf(rg.TAIL_SHARE)
    below, above = NormalDist().pdf(cut) / rg.TAIL_SHARE, NormalDist().pdf(cut) / (1.0 - rg.TAIL_SHARE)
    v_tail, v_other = 1.0 - cut * below - below**2, 1.0 + cut * above - above**2
    for rho in (0.0, 0.4, 0.9):
        tail, other = rg._gaussian_selection_correlations(0.02**2 * np.array([[1.0, rho], [rho, 1.0]]), rg.TAIL_SHARE)
        assert tail == pytest.approx((v_tail * (1.0 + rho) - (1.0 - rho)) / (v_tail * (1.0 + rho) + (1.0 - rho)), abs=1e-12)
        assert other == pytest.approx((v_other * (1.0 + rho) - (1.0 - rho)) / (v_other * (1.0 + rho) + (1.0 - rho)), abs=1e-12)
        assert tail < other < rho  # selecting on the basket lowers both correlations, the one of the tail days most

    # Three stocks of unequal volatilities, by the regression of the returns on the basket return B: X = a B + E with
    # a = Cov(X, B) / Var(B) and E independent of B, hence Cov(X | B in S) = a a' Var(B | S) + Cov(E). The variance of a
    # standard normal on each side of the cut is integrated numerically here (the module uses the closed forms above).
    vols, corr = np.array([0.012, 0.020, 0.016]), np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])
    cov = corr * np.outer(vols, vols)
    weights = np.full(3, 1.0 / 3.0)
    basket_var = float(weights @ cov @ weights)
    loading = cov @ weights / basket_var
    residual = cov - np.outer(loading, loading) * basket_var
    by_regression = []
    for low, high in ((-12.0, cut), (cut, 12.0)):  # twelve standard deviations: the mass left out is nil
        z = np.linspace(low, high, 400_001)
        density = np.exp(-0.5 * z**2)
        mean = np.trapezoid(z * density, z) / np.trapezoid(density, z)
        truncated_var = np.trapezoid((z - mean) ** 2 * density, z) / np.trapezoid(density, z)
        conditional = np.outer(loading, loading) * basket_var * truncated_var + residual
        scale = np.sqrt(np.diag(conditional))
        by_regression.append(float(np.mean((conditional / np.outer(scale, scale))[np.triu_indices(3, 1)])))
    assert rg._gaussian_selection_correlations(cov, rg.TAIL_SHARE) == pytest.approx(by_regression, abs=1e-9)

    # simulated Gaussian returns of these three stocks
    rng = np.random.default_rng(11)
    n = 60_000
    moves = rng.multivariate_normal(np.zeros(3), cov, size=n)
    dates = pd.date_range("1800-01-01", periods=n + 1, freq="D")
    prices = pd.DataFrame(100.0 * np.exp(np.vstack([np.zeros(3), np.cumsum(moves, axis=0)])), index=dates, columns=["A", "B", "C"])
    block = rg.tail_statistics(prices)["tail_correlation"]
    measured, benchmark, excess = block["mean_pairwise_correlation"], block["gaussian_benchmark"], block["excess_over_gaussian"]
    assert block["n_tail_days"] == pytest.approx(rg.TAIL_SHARE * n, abs=1) and block["n_tail_days"] + block["n_other_days"] == n
    # the benchmark of the block is the function above on the sample covariance of the daily log-returns, and on nothing
    # else: not on their correlation matrix, which would do for stocks of equal volatility only
    sample_cov = np.cov(np.diff(np.log(prices.to_numpy()), axis=0), rowvar=False)
    assert [benchmark["tail_days"], benchmark["other_days"]] == pytest.approx(rg._gaussian_selection_correlations(sample_cov, rg.TAIL_SHARE), abs=1e-12)
    sample_sd = np.sqrt(np.diag(sample_cov))
    on_correlations = rg._gaussian_selection_correlations(sample_cov / np.outer(sample_sd, sample_sd), rg.TAIL_SHARE)
    assert abs(benchmark["tail_days"] - on_correlations[0]) > 1e-3  # premise of the line above: on this table the two matrices give different figures
    # Sanity check only: the measured figures sit near their benchmarks. A correlation estimated on m days has a standard
    # error below 1 / sqrt(m), so 4 / sqrt(m) is a loose bound: it does not tell the covariance from the correlation
    # matrix (the two assertions above do).
    whole = float(np.mean(corr[np.triu_indices(3, 1)]))
    for subset, m in (("tail_days", block["n_tail_days"]), ("other_days", block["n_other_days"])):
        assert abs(measured[subset] - benchmark[subset]) < 4.0 / math.sqrt(m)
        assert excess[subset] == pytest.approx(measured[subset] - benchmark[subset])
    assert abs(measured["all_days"] - whole) < 4.0 / math.sqrt(n)
    # the mechanical effect is large: the tail days sit far below the correlation of the whole sample
    assert benchmark["tail_days"] < benchmark["other_days"] < whole and whole - benchmark["tail_days"] > 10.0 / math.sqrt(block["n_tail_days"])


# Parametric bootstrap of the hidden Markov model

ONE_START = rg.DEFAULT_STARTS[:1]  # the bootstrap refits with the starts of the fit: one start keeps these tests fast
BLOCK_KEYS = {"estimate", "mean", "std", "q05", "q25", "q50", "q75", "q95"}
COUNT_KEYS = ("n_used", "n_not_converged", "n_at_floor", "n_absorbing")
# The statistical test: histories of the well-separated chain of the top of this file, fifty years each (about nineteen crises)
BOOT_MONTHS, BOOT_HISTORIES, BOOT_DRAWS = 600, 120, 120
BOOT_Z = 5.0  # standard errors allowed between two Monte Carlo estimates of the same quantity
# Allowance for the bootstrap of one fitted history against the spread of the estimates over the histories: standard deviation of log(bootstrap standard error / spread). The sampling error of a crisis length grows faster than the length itself, so its standard error is the least well known.
BOOT_PLUG_IN_LOG_SD = {"crisis_share": 0.20, "crisis_months": 0.45, "std_ratio": 0.20}


def usable(fit: rg.HmmFit) -> bool:
    """The draws the bootstrap keeps: converged, no state on the floor, no spell longer than the series."""
    return fit.converged and not fit.at_floor and max(fit.crisis_months, fit.calm_months) <= fit.n_observations


def transition_matrix(p01: float, p11: float) -> np.ndarray:
    return np.array([[1.0 - p01, p01], [1.0 - p11, p11]])


def test_bootstrap_series_follow_the_fitted_chain_from_its_stationary_law(recovered):
    # A model whose state is read off each observation (the state means are twenty standard deviations apart), short series
    # and many of them. Round numbers, inputs of the simulation. The fitted law of the first state stays the one of the
    # fixture, a point mass: the simulation must not start from it.
    means, stds, p01, p11 = np.array([10.0, -10.0]), np.array([0.5, 1.0]), 0.3, 0.6
    n_obs, n_draws = 12, 4000
    fit = replace(recovered[2], means=means, stds=stds, transition=transition_matrix(p01, p11), smoothed=np.full((n_obs, 2), 0.5))
    assert max(fit.initial) > 0.99
    series = rg._bootstrap_series(fit, n_draws, 11)
    assert series.shape == (n_draws, n_obs) and np.isfinite(series).all()
    crisis = series < 0.0

    # every month, the first one included, is in crisis with the stationary probability (the draws are independent)
    share = stationary_share(p01, p11)
    assert (np.abs(crisis.mean(axis=0) - share) < 5.0 * math.sqrt(share * (1.0 - share) / n_draws)).all()
    # transitions: frequency of a crisis next month after a calm month, and after a crisis month
    for before, enter in ((~crisis[:, :-1], p01), (crisis[:, :-1], p11)):
        after = crisis[:, 1:][before]
        assert abs(after.mean() - enter) < 5.0 * math.sqrt(enter * (1.0 - enter) / after.size)
    # observations: Gaussian around the mean of their state (mean, standard deviation, fourth moment of the standardised values)
    for k, in_state in enumerate((~crisis, crisis)):
        z = (series[in_state] - means[k]) / stds[k]
        assert abs(z.mean()) < 5.0 / math.sqrt(z.size) and abs(z.std() - 1.0) < 5.0 / math.sqrt(2 * z.size)
        assert abs((z**4).mean() - 3.0) < 5.0 * math.sqrt(96.0 / z.size)  # Var(Z^4) = 105 - 9 for a standard normal

    # a draw depends on the seed and on its position only: the first draws of a longer run are those of a shorter one
    np.testing.assert_array_equal(rg._bootstrap_series(fit, 5, 11), series[:5])
    assert len({row.tobytes() for row in series}) == n_draws
    assert not np.array_equal(rg._bootstrap_series(fit, 5, 12), series[:5])


def test_bootstrap_summarises_the_refits_of_its_simulated_series():
    n = 40  # a short history: many of its simulated histories hold no whole crisis, or nothing to tell two states apart
    options = {"starts": ONE_START, "max_iter": 200}
    fit = rg.fit_two_state_hmm(simulate_hmm(n, 1)[0], **options)
    assert usable(fit)
    n_draws, seed = 12, 1
    boot = rg.bootstrap_two_state_hmm(fit, n_draws, seed, **options)
    assert_plain_json(boot)
    json.dumps(boot, allow_nan=False)
    assert set(boot) == {"method", "seed", "n_observations", "n_draws", *COUNT_KEYS, "refit", *rg.BOOTSTRAP_STATISTICS}
    assert (boot["seed"], boot["n_observations"], boot["n_draws"]) == (seed, n, n_draws)
    assert boot["refit"] == {"n_starts": 1, "max_iter": 200, "tol": rg.DEFAULT_TOL}

    # the same draws, refitted here and sorted by the first reason that applies
    refits = [rg.fit_two_state_hmm(y, **options) for y in rg._bootstrap_series(fit, n_draws, seed)]
    not_converged = [r for r in refits if not r.converged]
    at_floor = [r for r in refits if r.converged and r.at_floor]
    absorbing = [r for r in refits if r.converged and not r.at_floor and max(r.crisis_months, r.calm_months) > n]
    used = [r for r in refits if usable(r)]
    assert [boot[key] for key in COUNT_KEYS] == [len(used), len(not_converged), len(at_floor), len(absorbing)]
    assert len(used) + len(not_converged) + len(at_floor) + len(absorbing) == n_draws
    # every reason occurs on this history, and half of the draws remain
    assert min(len(not_converged), len(at_floor), len(absorbing)) >= 1 and len(used) >= 4
    # what an absorbing refit is here: a state the simulated series never shows ending, which the fit never leaves (an
    # infinite mean length, not a number of months set by the tolerance of EM)
    assert all(math.isinf(max(r.crisis_months, r.calm_months)) for r in absorbing)

    for name in rg.BOOTSTRAP_STATISTICS:
        block = boot[name]
        values = np.sort([getattr(r, name) for r in used])
        assert set(block) == BLOCK_KEYS and block["estimate"] == getattr(fit, name)
        mean = values.sum() / len(values)
        assert block["mean"] == pytest.approx(mean, rel=1e-12)
        assert block["std"] == pytest.approx(math.sqrt(((values - mean) ** 2).sum() / (len(values) - 1)), rel=1e-12)
        for q in rg.BOOTSTRAP_QUANTILES:
            position = q * (len(values) - 1)
            low = int(position)
            assert block[f"q{round(100 * q):02d}"] == pytest.approx(values[low] + (position - low) * (values[low + 1] - values[low]), rel=1e-12)
    assert boot["crisis_months"]["q95"] <= n  # a draw that is used has no spell longer than the series


def test_bootstrap_counts_a_draw_left_out_once_and_refits_with_the_options_given(recovered, monkeypatch):
    fit = recovered[2]
    n = fit.n_observations
    floored = replace(fit, stds=np.array([fit.std_floor, fit.stds[1]]))
    never_left = replace(fit, transition=transition_matrix(0.10, 1.0))  # a crisis that never ends: infinite mean length
    refits = [
        replace(fit, transition=transition_matrix(0.10, 0.50), stds=np.array([0.02, 0.05])),  # used
        replace(fit, converged=False),
        floored,
        replace(floored, converged=False),  # not converged comes first
        never_left,
        replace(fit, transition=transition_matrix(0.30, 0.75), stds=np.array([0.02, 0.08])),  # used
        replace(never_left, converged=False),  # not converged comes first
        replace(never_left, stds=floored.stds),  # the floor comes before the chain
        replace(fit, transition=transition_matrix(0.10, 1.0 - 0.5 / n)),  # a crisis two series long on average
        replace(fit, transition=transition_matrix(0.0, 0.50)),  # a crisis never entered: the calm state never ends
        replace(fit, transition=transition_matrix(0.20, 1.0 - 2.0 / n), stds=np.array([0.02, 0.03])),  # used: a crisis half a series long
    ]
    calls = []

    def scripted(queue):
        """From now on each refit of the module returns the next fit of `queue`, whatever the series."""
        calls.clear()

        def fake_fit(y, **options):
            calls.append((y, options))
            return queue[len(calls) - 1]

        monkeypatch.setattr(rg, "fit_two_state_hmm", fake_fit)

    scripted(refits)
    boot = rg.bootstrap_two_state_hmm(fit, len(refits), 5, max_iter=77, tol=1e-8)
    assert [boot[key] for key in COUNT_KEYS] == [3, 3, 2, 3] and boot["n_draws"] == len(refits) == sum(boot[key] for key in COUNT_KEYS)
    # each refit ran on its own simulated series, of the length of the fitted one, under the options given
    assert len(calls) == len(refits) and all(y.shape == (n,) for y, _ in calls) and len({y.tobytes() for y, _ in calls}) == len(refits)
    assert all(options == {"starts": rg.DEFAULT_STARTS, "max_iter": 77, "tol": 1e-8} for _, options in calls)
    assert boot["refit"] == {"n_starts": len(rg.DEFAULT_STARTS), "max_iter": 77, "tol": 1e-8}
    # moments and quantiles of the three draws used
    expected = {
        "crisis_share": [stationary_share(0.10, 0.50), stationary_share(0.30, 0.75), stationary_share(0.20, 1.0 - 2.0 / n)],
        "crisis_months": [2.0, 4.0, n / 2.0],
        "std_ratio": [2.5, 4.0, 1.5],
    }
    for name, values in expected.items():
        block = boot[name]
        low, middle, high = sorted(values)
        assert block["estimate"] == getattr(fit, name)
        assert block["mean"] == pytest.approx(np.mean(values), rel=1e-9) and block["std"] == pytest.approx(np.std(values, ddof=1), rel=1e-9)
        assert block["q50"] == pytest.approx(middle, rel=1e-9)
        assert block["q05"] == pytest.approx(low + 0.1 * (middle - low), rel=1e-9) and block["q95"] == pytest.approx(high - 0.1 * (high - middle), rel=1e-9)

    # one draw used: a mean and quantiles, no standard error; none: nothing but the estimate, no NaN.
    scripted([refits[0], refits[1]])
    single = rg.bootstrap_two_state_hmm(fit, 2, 5)
    assert [single[key] for key in COUNT_KEYS] == [1, 1, 0, 0]
    assert single["crisis_months"] == {"estimate": fit.crisis_months, "mean": 2.0, "std": None, "q05": 2.0, "q25": 2.0, "q50": 2.0, "q75": 2.0, "q95": 2.0}
    scripted([refits[1], refits[2], refits[4]])
    empty = rg.bootstrap_two_state_hmm(fit, 3, 5)
    assert [empty[key] for key in COUNT_KEYS] == [0, 1, 1, 1]
    for name in rg.BOOTSTRAP_STATISTICS:
        assert empty[name] == {"estimate": getattr(fit, name), **dict.fromkeys(BLOCK_KEYS - {"estimate"})}
    for out in (boot, single, empty):
        assert_plain_json(out)
        json.dumps(out, allow_nan=False)


def test_bootstrap_depends_on_its_arguments_only():
    fit = rg.fit_two_state_hmm(simulate_hmm(60, 4)[0], starts=ONE_START)
    first = rg.bootstrap_two_state_hmm(fit, 6, 9, starts=ONE_START)
    saved = np.random.get_state()
    try:
        np.random.seed(1)
        before = np.random.get_state()
        again = rg.bootstrap_two_state_hmm(fit, np.int64(6), np.int64(9), starts=list(ONE_START))
        after = np.random.get_state()
    finally:
        np.random.set_state(saved)
    assert again == first and type(again["seed"]) is int and type(again["n_draws"]) is int
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    other = rg.bootstrap_two_state_hmm(fit, 6, 10, starts=ONE_START)
    assert all(other[name]["estimate"] == first[name]["estimate"] and other[name]["mean"] != first[name]["mean"] for name in rg.BOOTSTRAP_STATISTICS)
    # the sentence that goes with the numbers names its choices and quotes no long number (the site would read a raw value in it)
    method = first["method"]
    assert method == rg.BOOTSTRAP_METHOD and "stationary law" in method and all(key in method for key in COUNT_KEYS)
    assert not [token for token in re.findall(r"\d[\d,.]*\d|\d", method) if len(re.sub(r"\D", "", token).lstrip("0")) >= 4]


def test_bootstrap_standard_error_is_the_spread_of_the_estimates_over_independent_histories():
    names = rg.BOOTSTRAP_STATISTICS
    truth = {"crisis_share": stationary_share(TRUE_P01, TRUE_P11), "crisis_months": 1.0 / (1.0 - TRUE_P11), "std_ratio": TRUE_STDS[1] / TRUE_STDS[0]}
    fits = [rg.fit_two_state_hmm(simulate_hmm(BOOT_MONTHS, 3000 + i)[0], starts=ONE_START) for i in range(BOOT_HISTORIES)]
    assert all(usable(fit) for fit in fits)
    estimates = np.array([[getattr(fit, name) for name in names] for fit in fits])
    spread = estimates.std(axis=0, ddof=1)
    kurtosis = ((estimates - estimates.mean(axis=0)) ** 4).mean(axis=0) / estimates.var(axis=0) ** 2

    # The same law by two routes. The bootstrap of a fit that carries the true parameters draws histories of the true
    # chain with the simulator of the module; the histories above come from the simulator of this file. Two independent
    # samples: their means and their standard deviations agree within Monte Carlo error.
    at_truth = replace(fits[0], means=TRUE_MEANS, stds=TRUE_STDS, transition=transition_matrix(TRUE_P01, TRUE_P11))
    exact = rg.bootstrap_two_state_hmm(at_truth, BOOT_DRAWS, 31, starts=ONE_START)
    assert exact["n_used"] == BOOT_DRAWS
    for j, name in enumerate(names):
        block = exact[name]
        assert block["estimate"] == pytest.approx(truth[name], rel=1e-12)
        assert abs(block["mean"] - estimates[:, j].mean()) < BOOT_Z * math.sqrt(spread[j] ** 2 / BOOT_HISTORIES + block["std"] ** 2 / BOOT_DRAWS)
        # the logarithm of a standard deviation estimated on k draws has variance (kurtosis - 1) / (4 k)
        assert abs(math.log(block["std"] / spread[j])) < BOOT_Z * math.sqrt((kurtosis[j] - 1.0) / 4.0 * (1.0 / BOOT_HISTORIES + 1.0 / BOOT_DRAWS))

    # The use made of it: the bootstrap of one fitted history, run at the estimated parameters. Its standard errors are
    # those of a chain that is not quite the true one (BOOT_PLUG_IN_LOG_SD), and the truth lies within a few of them.
    plug_in = rg.bootstrap_two_state_hmm(fits[0], BOOT_DRAWS, 32, starts=ONE_START)
    assert plug_in["n_used"] == BOOT_DRAWS
    for j, name in enumerate(names):
        block = plug_in[name]
        assert block["estimate"] == getattr(fits[0], name)
        assert abs(math.log(block["std"] / spread[j])) < BOOT_Z * BOOT_PLUG_IN_LOG_SD[name]
        assert abs(block["estimate"] - truth[name]) < BOOT_Z * block["std"]


def test_bootstrap_refuses_what_it_cannot_bootstrap(recovered, monkeypatch):
    fit = recovered[2]
    monkeypatch.setattr(rg, "fit_two_state_hmm", lambda *args, **kwargs: pytest.fail("refused arguments must not reach a refit"))
    for n_draws in (0, 1, -3):
        with pytest.raises(ValueError, match="n_draws"):
            rg.bootstrap_two_state_hmm(fit, n_draws, 0)
    with pytest.raises(ValueError, match="seed"):
        rg.bootstrap_two_state_hmm(fit, 4, -1)
    for n_draws, seed in ((2.5, 0), ("ten", 0), (4, 1.5), (4, None)):
        with pytest.raises(TypeError):
            rg.bootstrap_two_state_hmm(fit, n_draws, seed)
    with pytest.raises(TypeError, match="HmmFit"):
        rg.bootstrap_two_state_hmm(fit.to_dict(), 4, 0)
    # settings that fit_two_state_hmm refuses
    for bad, message in (({"starts": ()}, "starts"), ({"starts": ((0.2, 6.0, 2.0),)}, "starts"), ({"max_iter": 0}, "max_iter"), ({"tol": -1.0}, "tol")):
        with pytest.raises(ValueError, match=message):
            rg.bootstrap_two_state_hmm(fit, 4, 0, **bad)
    # starts that are not those of the fit: another number of them, or another start where the winner was
    for others in (rg.DEFAULT_STARTS[:3], rg.DEFAULT_STARTS[1:] + rg.DEFAULT_STARTS[:1]):
        with pytest.raises(ValueError, match="not the ones the fit was made with"):
            rg.bootstrap_two_state_hmm(fit, 4, 0, starts=others)
    # a fit with nothing to bootstrap: a state never left, or left less than once a series on average
    n = fit.n_observations
    for p01, p11 in ((0.0, 1.0), (0.10, 1.0), (0.0, 0.50), (0.10, 1.0 - 0.5 / n), (0.5 / n, 0.50)):
        with pytest.raises(ValueError, match="longer than the series"):
            rg.bootstrap_two_state_hmm(replace(fit, transition=transition_matrix(p01, p11)), 4, 0)
    for broken in ({"stds": np.array([0.0, 0.1])}, {"means": np.array([np.nan, 0.0])}, {"transition": np.array([[0.9, 0.1], [np.inf, 0.5]])}):
        with pytest.raises(ValueError, match="finite"):
            rg.bootstrap_two_state_hmm(replace(fit, **broken), 4, 0)
    with pytest.raises(ValueError, match="observations"):
        rg.bootstrap_two_state_hmm(replace(fit, smoothed=fit.smoothed[: rg.MIN_OBSERVATIONS - 1]), 4, 0)


# The regime readings under the regime model itself

# A regime model in round numbers: three stocks of unequal volatilities,
# each 1.6 times more volatile in a crisis, with pairwise correlations that average 0.2 in calm months and 0.6 in a crisis.
CHECK_NAMES = ["A", "B", "C"]
CHECK_CALM_VOLS = np.array([0.18, 0.20, 0.22])  # annualised
CHECK_VOL_RATIO = 1.6
CHECK_CORRELATIONS = (
    np.array([[1.0, 0.1, 0.2], [0.1, 1.0, 0.3], [0.2, 0.3, 1.0]]),  # calm
    np.array([[1.0, 0.5, 0.6], [0.5, 1.0, 0.7], [0.6, 0.7, 1.0]]),  # crisis
)
CHECK_RHO = (0.2, 0.6)  # their mean off-diagonal entries
CHECK_P01, CHECK_P11 = 0.06, 0.85
CHECK_MONTHLY_MEANS = np.array([0.008, -0.009])  # of the basket, calm and crisis
CHECK_COUNTS = (*rg.REFIT_EXCLUSIONS, "n_regime_too_short")
READING_KEYS = {"mean", "mean_stderr", "std", "q05", "q25", "q50", "q75", "q95"}
CHECK_KEYS = {"method", "seed", "n_histories", "n_used", *CHECK_COUNTS, "calendar", "names", "chain", "inputs", "vol_ratio", "rho_gap", "months_classified_right", "true_regimes", "basket_ratio"}


def check_statistics() -> dict:
    """Hand-made readings in the layout of `regime_statistics`: only the keys the checks read."""
    blocks = {}
    for state, scale, corr, rho in zip(rg.STATES, (1.0, CHECK_VOL_RATIO), CHECK_CORRELATIONS, CHECK_RHO):
        blocks[state] = {"vols": dict(zip(CHECK_NAMES, (scale * CHECK_CALM_VOLS).tolist())), "correlation": corr.tolist(), "mean_pairwise_correlation": rho}
    return {"names": list(CHECK_NAMES), **blocks, "vol_ratio": CHECK_VOL_RATIO, "rho_gap": CHECK_RHO[1] - CHECK_RHO[0]}


def check_fit(template: rg.HmmFit) -> rg.HmmFit:
    """A fit that carries the chain and the monthly means of the model above (what the check reads in a fit)."""
    return replace(template, means=CHECK_MONTHLY_MEANS, transition=transition_matrix(CHECK_P01, CHECK_P11))


def test_daily_returns_per_month_is_the_calendar_of_the_monthly_returns():
    prices = regime_table()
    counts = rg.daily_returns_per_month(prices)
    assert counts.tolist() == [8, 8, 8, 8] and counts.index.equals(rg.monthly_basket_returns(prices).index)
    assert counts.index.name == "month" and counts.name == "n_daily_returns" and counts.dtype.kind == "i"
    # a return belongs to the month of its later close: the one over a month end goes to the new month
    dates = pd.DatetimeIndex(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02", "2024-03-01"])
    two = pd.DataFrame({"A": [100.0, 110.0, 121.0, 121.0, 100.0], "B": [50.0, 50.0, 25.0, 50.0, 50.0]}, index=dates)
    assert rg.daily_returns_per_month(two).tolist() == [1, 2, 1]
    assert [str(m) for m in rg.daily_returns_per_month(two).index] == ["2024-01", "2024-02", "2024-03"]
    # a date on which one stock has no close is not a common date: one return less in its month; a single stock is a table of one
    holed = two.copy()
    holed.iloc[2, 1] = np.nan
    assert rg.daily_returns_per_month(holed).tolist() == [1, 1, 1] and rg.daily_returns_per_month(two["A"]).tolist() == [1, 2, 1]
    assert int(rg.daily_returns_per_month(prices).sum()) == len(prices) - 1
    with pytest.raises(ValueError, match="DatetimeIndex"):
        rg.daily_returns_per_month(two.reset_index(drop=True))


def test_basket_ratio_check_sets_the_ratio_implied_by_the_readings_against_the_fit(recovered):
    fit = recovered[2]
    # A table on which the formula is exact: in each regime the three stocks share one volatility and one pairwise
    # correlation. Calm months: three orthogonal patterns (correlation 0). Crisis months: each stock is an equal mix of
    # its own pattern and of a fourth one, common to the three (correlation 1 / 2), and moves 2.5 times more.
    common = WALSH[:, 0] * WALSH[:, 1]  # orthogonal to the three patterns, zero mean
    assert np.allclose(common @ WALSH, 0.0) and common.sum() == 0.0
    calm = CALM_MOVE * WALSH
    crisis = CRISIS_MOVE * (WALSH + common[:, None]) / math.sqrt(2.0)
    returns = np.vstack([calm, crisis, calm, crisis])
    dates = pd.DatetimeIndex(["2023-12-29"]).append([pd.bdate_range(f"2024-{month:02d}-01", periods=8) for month in (1, 2, 3, 4)])
    prices = pd.DataFrame(100.0 * np.exp(np.vstack([np.zeros(3), np.cumsum(returns, axis=0)])), index=dates, columns=["A", "B", "C"])
    stats = rg.regime_statistics(prices, pd.Series([False, True, False, True], index=pd.period_range("2024-01", periods=4, freq="M")))
    assert stats["vol_ratio"] == pytest.approx(CRISIS_MOVE / CALM_MOVE, rel=1e-9)
    assert stats["calm"]["mean_pairwise_correlation"] == pytest.approx(0.0, abs=1e-9) and stats["crisis"]["mean_pairwise_correlation"] == pytest.approx(0.5, abs=1e-9)

    check = rg.basket_ratio_check(fit, stats)
    assert_plain_json(check)
    assert set(check) == {"implied_by_daily_readings", "hmm_std_ratio", "difference", "n_stocks", "definition"}
    # the ratio implied by the readings is the ratio of the basket volatilities, which the statistics hold: 2.5 x sqrt(2)
    assert check["implied_by_daily_readings"] == pytest.approx(stats["crisis"]["basket_vol"] / stats["calm"]["basket_vol"], rel=1e-9)
    assert check["implied_by_daily_readings"] == pytest.approx(CRISIS_MOVE / CALM_MOVE * math.sqrt(2.0), rel=1e-9)
    assert check["hmm_std_ratio"] == fit.std_ratio and check["difference"] == pytest.approx(check["implied_by_daily_readings"] - fit.std_ratio, abs=1e-12)
    assert check["n_stocks"] == 3 and check["definition"] == rg.BASKET_RATIO_DEFINITION
    # the same formula on other numbers of stocks, and where it has no value: a correlation that leaves the basket no variance
    assert rg._implied_basket_ratio(2.0, 0.0, 1.0, 5) == pytest.approx(2.0 * math.sqrt(5.0)) and rg._implied_basket_ratio(1.7, 0.3, 0.3, 4) == pytest.approx(1.7)
    assert rg._implied_basket_ratio(2.0, 0.5, -0.5, 3) == 0.0 and math.isnan(rg._implied_basket_ratio(2.0, -0.5, 0.5, 3))
    degenerate = {**stats, "calm": {**stats["calm"], "mean_pairwise_correlation": -0.5}}
    assert rg.basket_ratio_check(fit, degenerate)["implied_by_daily_readings"] is None and rg.basket_ratio_check(fit, degenerate)["difference"] is None
    assert_plain_json(rg.basket_ratio_check(fit, degenerate))
    # one stock is its own basket: the correlations play no part
    single = rg.basket_ratio_check(fit, rg.regime_statistics(prices["A"], pd.Series([False, True, False, True], index=pd.period_range("2024-01", periods=4, freq="M"))))
    assert single["implied_by_daily_readings"] == pytest.approx(CRISIS_MOVE / CALM_MOVE, rel=1e-9) and single["n_stocks"] == 1
    with pytest.raises(TypeError, match="HmmFit"):
        rg.basket_ratio_check(fit.to_dict(), stats)
    for missing in ({**stats, "vol_ratio": None}, {**stats, "crisis": {**stats["crisis"], "mean_pairwise_correlation": None}}):
        with pytest.raises(ValueError, match="no basket ratio"):
            rg.basket_ratio_check(fit, missing)


def test_simulated_histories_follow_the_regime_model(recovered):
    model = rg._daily_regime_model(check_fit(recovered[2]), check_statistics())
    assert model.names == CHECK_NAMES and (model.p01, model.p11) == (CHECK_P01, CHECK_P11)
    assert model.crisis_share == pytest.approx(stationary_share(CHECK_P01, CHECK_P11)) and model.vol_ratio == pytest.approx(CHECK_VOL_RATIO)
    np.testing.assert_allclose(model.rho, CHECK_RHO, atol=1e-12)
    daily_vols = [scale * CHECK_CALM_VOLS / math.sqrt(TRADING_DAYS) for scale in (1.0, CHECK_VOL_RATIO)]
    for k in (0, 1):  # the roots are square roots of the daily covariance matrices
        np.testing.assert_allclose(model.root[k] @ model.root[k].T, CHECK_CORRELATIONS[k] * np.outer(daily_vols[k], daily_vols[k]), rtol=1e-10)

    n_months, days = 3000, 20  # one long history: enough months and days for tight tolerances, no fit
    month_of_day = np.repeat(np.arange(n_months), days)
    closes, flags = rg._simulated_history(model, month_of_day, np.random.default_rng(5))
    assert closes.shape == (1 + n_months * days, 3) and flags.shape == (n_months,) and flags.dtype == bool
    assert (closes[0] == rg.SIMULATED_FIRST_CLOSE).all() and np.isfinite(closes).all() and (closes > 0.0).all()
    # the monthly chain: frequency of a crisis after a calm month, and after a crisis month
    for before, enter in ((~flags[:-1], CHECK_P01), (flags[:-1], CHECK_P11)):
        after = flags[1:][before]
        assert abs(after.mean() - enter) < 5.0 * math.sqrt(enter * (1.0 - enter) / after.size)
    # the daily log-returns of a month are those of its regime: drift, volatilities, correlations, and Gaussian tails
    moves = np.diff(np.log(closes), axis=0)
    in_crisis = flags[month_of_day]
    pairs = np.triu_indices(3, 1)
    for k, mask in enumerate((~in_crisis, in_crisis)):
        sample = moves[mask]
        m = len(sample)
        drift = CHECK_MONTHLY_MEANS[k] * rg.MONTHS_PER_YEAR / TRADING_DAYS
        assert (np.abs(sample.mean(axis=0) - drift) < 5.0 * daily_vols[k] / math.sqrt(m)).all()
        assert (np.abs(sample.std(axis=0, ddof=1) / daily_vols[k] - 1.0) < 5.0 / math.sqrt(2 * m)).all()
        expected = CHECK_CORRELATIONS[k][pairs]
        assert (np.abs(np.corrcoef(sample, rowvar=False)[pairs] - expected) < 5.0 * (1.0 - expected**2) / math.sqrt(m)).all()  # standard error of a correlation
        z = (sample - drift) / daily_vols[k]
        assert (np.abs((z**4).mean(axis=0) - 3.0) < 5.0 * math.sqrt(96.0 / m)).all()  # Var(Z^4) = 105 - 9 for a standard normal
    # days are independent: no correlation between a day of the basket and the next one inside a regime spell
    basket = moves.mean(axis=1)
    same_month = month_of_day[1:] == month_of_day[:-1]
    for mask in (~in_crisis, in_crisis):
        both = same_month & mask[1:]
        assert abs(np.corrcoef(basket[1:][both], basket[:-1][both])[0, 1]) < 5.0 / math.sqrt(both.sum())

    # the first month is drawn from the stationary law of the chain: many short histories, one generator for all
    rng = np.random.default_rng(6)
    first = np.array([rg._simulated_history(model, np.arange(rg.MIN_OBSERVATIONS), rng)[1][0] for _ in range(4000)])
    share = stationary_share(CHECK_P01, CHECK_P11)
    assert abs(first.mean() - share) < 5.0 * math.sqrt(share * (1.0 - share) / first.size)
    # order of the draws: the uniforms of the chain (one per month), then the normals of the days (one row per day)
    twin = np.random.default_rng(5)
    path = rg._chain_states(twin.random(n_months).tolist(), CHECK_P01, CHECK_P11, share)
    np.testing.assert_array_equal(flags, path)
    normals = twin.standard_normal((n_months * days, 3))
    expected_moves = np.where(in_crisis[:, None], CHECK_MONTHLY_MEANS[1] * rg.MONTHS_PER_YEAR / TRADING_DAYS + normals @ model.root[1], CHECK_MONTHLY_MEANS[0] * rg.MONTHS_PER_YEAR / TRADING_DAYS + normals @ model.root[0])
    np.testing.assert_allclose(moves, expected_moves, atol=1e-12)


def test_classification_bias_check_shows_the_attenuation_and_recovers_the_inputs_from_the_true_regimes(recovered):
    fit, stats = check_fit(recovered[2]), check_statistics()
    n_histories, n_months, days = 24, 240, 21
    out = rg.classification_bias_check(fit, stats, [days] * n_months, n_histories, 3)
    assert_plain_json(out)
    json.dumps(out, allow_nan=False)
    assert set(out) == CHECK_KEYS and out["method"] == rg.CLASSIFICATION_BIAS_METHOD and (out["seed"], out["n_histories"]) == (3, n_histories)
    assert out["calendar"] == {"n_months": n_months, "n_daily_returns": n_months * days} and out["names"] == CHECK_NAMES
    assert out["chain"] == {"p01": CHECK_P01, "p11": CHECK_P11, "crisis_share": pytest.approx(stationary_share(CHECK_P01, CHECK_P11))}
    # the inputs are known: the ratio and the gap of the readings given
    inputs = out["inputs"]
    assert inputs == {"vol_ratio": pytest.approx(CHECK_VOL_RATIO, rel=1e-12), "rho_gap": pytest.approx(CHECK_RHO[1] - CHECK_RHO[0], abs=1e-12)}
    n_used = out["n_used"]
    # most histories give a usable fit
    assert n_used + sum(out[key] for key in CHECK_COUNTS) == n_histories and n_used >= n_histories - 4
    assert out["true_regimes"]["n_used"] == n_used
    for name in ("vol_ratio", "rho_gap"):
        reading, control = out[name], out["true_regimes"][name]
        assert set(reading) == READING_KEYS == set(control)
        for block in (reading, control):
            assert block["mean_stderr"] == pytest.approx(block["std"] / math.sqrt(n_used), rel=1e-12)
            assert block["q05"] <= block["q25"] <= block["q50"] <= block["q75"] <= block["q95"]
        # control: on the true regimes of the same histories the statistics give the input back
        assert abs(control["mean"] - inputs[name]) < 5.0 * control["mean_stderr"]
        # the pipeline: on the months it classifies, the reading falls short of the input well beyond its Monte Carlo error
        assert inputs[name] - reading["mean"] > 5.0 * reading["mean_stderr"]
        assert reading["std"] > control["std"]
    # a classification that is right for most months, not for all: the source of the gap
    right = out["months_classified_right"]
    assert set(right) == READING_KEYS and 0.5 < right["mean"] < 1.0 and 0.0 <= right["q05"] <= right["q95"] <= 1.0
    # the cross-check on the same histories: the readings imply a basket ratio below the one of the model
    basket = out["basket_ratio"]
    assert set(basket) == {"input", "implied_by_readings", "hmm_std_ratio"}
    assert basket["input"] == pytest.approx(CHECK_VOL_RATIO * math.sqrt((1.0 + 2.0 * CHECK_RHO[1]) / (1.0 + 2.0 * CHECK_RHO[0])), rel=1e-12)
    assert set(basket["implied_by_readings"]) == READING_KEYS == set(basket["hmm_std_ratio"])
    assert basket["input"] - basket["implied_by_readings"]["mean"] > 5.0 * basket["implied_by_readings"]["mean_stderr"]
    assert basket["hmm_std_ratio"]["q05"] > 1.0


def test_classification_bias_check_depends_on_its_arguments_only(recovered, monkeypatch):
    fit, stats = check_fit(recovered[2]), check_statistics()
    calendar = [19, 23, 21, 20] * 15  # five years of months of unequal lengths
    first = rg.classification_bias_check(fit, stats, calendar, 3, 9)
    saved = np.random.get_state()
    try:
        np.random.seed(1)
        before = np.random.get_state()
        again = rg.classification_bias_check(fit, stats, pd.Series(calendar), np.int64(3), np.int64(9))
        after = np.random.get_state()
    finally:
        np.random.set_state(saved)
    assert again == first and type(again["seed"]) is int and type(again["n_histories"]) is int
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    assert first["calendar"] == {"n_months": 60, "n_daily_returns": sum(calendar)}
    other = rg.classification_bias_check(fit, stats, calendar, 3, 10)
    assert other["inputs"] == first["inputs"] and other["true_regimes"]["vol_ratio"]["mean"] != first["true_regimes"]["vol_ratio"]["mean"]

    # the pipeline is the one of the real data: the fit is handed the monthly basket returns of the history, on its months,
    # with the default starts and settings; and the first histories of a longer run are those of a shorter one
    seen = []
    real_fit = rg.fit_two_state_hmm

    def recording_fit(y, **options):
        seen.append((y.copy(), options))
        return real_fit(y, **options)

    monkeypatch.setattr(rg, "fit_two_state_hmm", recording_fit)
    assert rg.classification_bias_check(fit, stats, calendar, 2, 9)["n_histories"] == 2
    short = [y for y, _ in seen]
    seen.clear()
    assert rg.classification_bias_check(fit, stats, calendar, 3, 9) == first
    assert len(short) == 2 and len(seen) == 3 and all(options == {} for _, options in seen)
    for (y, _), expected in zip(seen, short):
        pd.testing.assert_series_equal(y, expected)
    for y, _ in seen:
        assert isinstance(y.index, pd.PeriodIndex) and len(y) == 60 and (np.diff(y.index.asi8) == 1).all() and np.isfinite(y.to_numpy()).all()
    assert len({y.to_numpy().tobytes() for y, _ in seen}) == 3

    # the sentence that goes with the numbers names its counts and quotes no long number
    method = first["method"]
    assert all(key in method for key in (*CHECK_COUNTS, "true_regimes", "mean_stderr", "stationary law"))
    assert not [token for token in re.findall(r"\d[\d,.]*\d|\d", method + rg.BASKET_RATIO_DEFINITION) if len(re.sub(r"\D", "", token).lstrip("0")) >= 4]


def test_classification_bias_check_counts_a_history_left_out_once(recovered, monkeypatch):
    fit, stats, template = check_fit(recovered[2]), check_statistics(), recovered[2]
    calendar = [2, 3] + [20] * 22  # two years of months: the first holds two daily returns, the second three
    n_months = len(calendar)

    def refit(crisis_months, p01=0.10, p11=0.50, **changes):
        """A scripted fit of a simulated history: `crisis_months` are the months it is sure are in crisis."""
        crisis = np.zeros(n_months)
        crisis[list(crisis_months)] = 1.0
        return replace(template, smoothed=np.column_stack([1.0 - crisis, crisis]), transition=transition_matrix(p01, p11), **changes)

    second_year = range(12, 24)
    floored = {"stds": np.array([template.std_floor, template.stds[1]])}
    queue = [
        refit(second_year),  # used
        refit(second_year, converged=False),
        refit(second_year, **floored),
        refit((), converged=False),  # not converged comes first
        refit(second_year, p11=1.0),  # a crisis that never ends
        refit(second_year, p11=1.0, **floored),  # the floor comes before the chain
        refit(()),  # no month in crisis: nothing to read in that regime
        refit((0,)),  # a crisis of two daily returns: not enough for a volatility and a correlation
        refit((1,)),  # three daily returns: enough (used)
        refit(range(1, n_months)),  # every month but the first in crisis: the calm regime holds two daily returns
        refit((), p01=0.0),  # a calm state never left comes before the regimes
        refit(second_year, p11=1.0 - 0.5 / n_months),  # a crisis two series long on average
    ]
    calls = []

    def scripted(fits):
        """From now on each fit of the module returns the next fit of `fits`, on the months of the series it is given."""
        calls.clear()

        def fake_fit(y, **options):
            calls.append((y, options))
            return replace(fits[len(calls) - 1], index=y.index)

        monkeypatch.setattr(rg, "fit_two_state_hmm", fake_fit)

    scripted(queue)
    out = rg.classification_bias_check(fit, stats, calendar, len(queue), 5)
    assert CHECK_COUNTS == rg.CLASSIFICATION_EXCLUSIONS == ("n_not_converged", "n_at_floor", "n_absorbing", "n_regime_too_short")
    assert (out["n_used"], *(out[key] for key in CHECK_COUNTS)) == (2, 2, 2, 3, 3) and out["n_histories"] == len(queue) == len(calls)
    assert all(len(y) == n_months and options == {} for y, options in calls)
    assert_plain_json(out)
    json.dumps(out, allow_nan=False)
    for block in (out["vol_ratio"], out["rho_gap"], out["months_classified_right"], out["basket_ratio"]["implied_by_readings"], out["basket_ratio"]["hmm_std_ratio"]):
        assert set(block) == READING_KEYS and all(value is not None for value in block.values())
    assert out["basket_ratio"]["hmm_std_ratio"]["mean"] == pytest.approx(template.std_ratio) and out["basket_ratio"]["hmm_std_ratio"]["std"] == pytest.approx(0.0, abs=1e-12)
    assert 0 <= out["true_regimes"]["n_used"] <= 2

    # one history used: means and quantiles, no spread; none: nothing but the inputs, no NaN.
    nothing = dict.fromkeys(READING_KEYS)
    scripted([queue[0], queue[1]])
    single = rg.classification_bias_check(fit, stats, calendar, 2, 5)
    assert (single["n_used"], single["n_not_converged"]) == (1, 1)
    assert single["vol_ratio"]["mean"] == single["vol_ratio"]["q05"] == single["vol_ratio"]["q95"] is not None
    assert single["vol_ratio"]["std"] is None and single["vol_ratio"]["mean_stderr"] is None
    scripted([queue[1], queue[2], queue[4], queue[6]])
    empty = rg.classification_bias_check(fit, stats, calendar, 4, 5)
    assert (empty["n_used"], *(empty[key] for key in CHECK_COUNTS)) == (0, 1, 1, 1, 1)
    assert empty["vol_ratio"] == empty["rho_gap"] == empty["months_classified_right"] == nothing
    assert empty["true_regimes"] == {"n_used": 0, "vol_ratio": nothing, "rho_gap": nothing}
    assert empty["basket_ratio"] == {"input": out["basket_ratio"]["input"], "implied_by_readings": nothing, "hmm_std_ratio": nothing}
    assert empty["inputs"] == out["inputs"]
    for result in (single, empty):
        assert_plain_json(result)
        json.dumps(result, allow_nan=False)


def test_reading_summary_carries_the_monte_carlo_error_of_its_mean():
    block = rg._reading_summary([1.0, 2.0, 4.0])
    assert list(block) == ["mean", "mean_stderr", "std", "q05", "q25", "q50", "q75", "q95"]
    std = math.sqrt(((1.0 - 7.0 / 3.0) ** 2 + (2.0 - 7.0 / 3.0) ** 2 + (4.0 - 7.0 / 3.0) ** 2) / 2.0)
    assert block["mean"] == pytest.approx(7.0 / 3.0) and block["std"] == pytest.approx(std) and block["mean_stderr"] == pytest.approx(std / math.sqrt(3.0))
    assert (block["q05"], block["q50"], block["q95"]) == pytest.approx((1.1, 2.0, 3.8))
    assert rg._reading_summary([2.5]) == {"mean": 2.5, "mean_stderr": None, "std": None, "q05": 2.5, "q25": 2.5, "q50": 2.5, "q75": 2.5, "q95": 2.5}
    assert rg._reading_summary([]) == dict.fromkeys(READING_KEYS)
    undefined = rg._reading_summary([1.0, float("nan")])  # a reading that does not exist is None in the block, not NaN
    assert undefined == dict.fromkeys(READING_KEYS)


def test_classification_bias_check_refuses_what_defines_no_model(recovered, monkeypatch):
    fit, stats = check_fit(recovered[2]), check_statistics()
    calendar = [21] * 24
    monkeypatch.setattr(rg, "fit_two_state_hmm", lambda *args, **kwargs: pytest.fail("refused arguments must not reach a fit"))
    with pytest.raises(TypeError, match="HmmFit"):
        rg.classification_bias_check(fit.to_dict(), stats, calendar, 4, 0)
    for n_histories in (0, 1, -3):
        with pytest.raises(ValueError, match="n_histories"):
            rg.classification_bias_check(fit, stats, calendar, n_histories, 0)
    with pytest.raises(ValueError, match="seed"):
        rg.classification_bias_check(fit, stats, calendar, 4, -1)
    for n_histories, seed in ((2.5, 0), ("ten", 0), (4, 1.5), (4, None)):
        with pytest.raises(TypeError):
            rg.classification_bias_check(fit, stats, calendar, n_histories, seed)
    # the calendar: too few months for a fit, a month without a return, a month longer than the simulated calendar holds
    for bad, message in (([21] * (rg.MIN_OBSERVATIONS - 1), "months"), ([], "months"), ([21] * 23 + [0], "between 1 and"), ([21] * 23 + [rg.MAX_DAYS_PER_MONTH + 1], "between 1 and")):
        with pytest.raises(ValueError, match=message):
            rg.classification_bias_check(fit, stats, bad, 4, 0)
    with pytest.raises(TypeError):
        rg.classification_bias_check(fit, stats, [21.5] * 24, 4, 0)
    assert rg.MAX_DAYS_PER_MONTH == 28 and rg.MIN_REGIME_RETURNS == 3  # the calendars of these tests are written for these
    # readings that define no model
    one_stock = {"names": ["A"], "calm": {"vols": {"A": 0.2}, "correlation": [[1.0]]}, "crisis": {"vols": {"A": 0.3}, "correlation": [[1.0]]}}
    no_correlation = {**stats, "crisis": {**stats["crisis"], "correlation": [[1.0, None, 0.5], [None, 1.0, 0.5], [0.5, 0.5, 1.0]]}}
    still = {**stats, "calm": {**stats["calm"], "vols": {**stats["calm"]["vols"], "B": 0.0}}}
    two_by_two = {**stats, "calm": {**stats["calm"], "correlation": [[1.0, 0.2], [0.2, 1.0]]}}
    impossible = {**stats, "calm": {**stats["calm"], "correlation": [[1.0, -0.9, -0.9], [-0.9, 1.0, -0.9], [-0.9, -0.9, 1.0]]}}
    for bad, message in ((one_stock, "one stock"), (no_correlation, "crisis readings"), (still, "calm readings"), (two_by_two, "calm readings"), (impossible, "calm correlation matrix is not one")):
        with pytest.raises(ValueError, match=message):
            rg.classification_bias_check(fit, bad, calendar, 4, 0)
    # a chain that does not visit both states, or state means that are not numbers
    for changes in ({"transition": transition_matrix(0.0, 0.5)}, {"transition": transition_matrix(0.1, 1.0)}, {"transition": np.eye(2)}, {"means": np.array([np.nan, 0.0])}):
        with pytest.raises(ValueError, match="visits both states"):
            rg.classification_bias_check(replace(fit, **changes), stats, calendar, 4, 0)


# Real basket (plumbing only)


@pytest.mark.skipif(not BASKET_PROCESSED_FILE.exists(), reason=f"{BASKET_PROCESSED_FILE} is absent: nothing to fit")
def test_real_basket_runs_end_to_end_and_serialises():
    prices, _ = load_basket_history(list(BASKET))
    monthly = rg.monthly_basket_returns(prices)
    assert monthly.sum() == pytest.approx(np.log(prices.iloc[-1] / prices.iloc[0]).mean(), abs=1e-10)
    assert monthly.index.is_monotonic_increasing and not monthly.index.has_duplicates

    fit = rg.fit_two_state_hmm(monthly)
    assert fit.converged
    assert fit.stds[1] > fit.stds[0] and fit.annual_vols[1] > fit.annual_vols[0]
    assert 0.0 < fit.crisis_share < 1.0 and fit.crisis_months >= 1.0
    assert rg.transition_probabilities(fit.crisis_share, fit.crisis_months) == pytest.approx((fit.p01, fit.p11), abs=1e-12)

    crisis = rg.classify_months(fit)
    spells = rg.crisis_spells(crisis)
    assert crisis.index.equals(monthly.index)
    assert sum(pd.Period(last, "M").ordinal - pd.Period(first, "M").ordinal + 1 for first, last in spells) == int(crisis.sum())

    stats = rg.regime_statistics(prices, crisis)
    assert stats["names"] == list(BASKET) and stats["calm"]["n_days"] + stats["crisis"]["n_days"] == len(prices) - 1
    assert stats["calm"]["n_months"] + stats["crisis"]["n_months"] == len(monthly) and stats["crisis"]["n_months"] == int(crisis.sum())

    tails = rg.tail_statistics(prices)
    assert tails["n_daily_returns"] == len(prices) - 1 and set(tails["worst_daily_log_return"]) == set(BASKET)
    for years in rg.WINDOW_YEARS:
        block = tails["worst_of_windows"][f"{years}y"]
        assert block["n_windows"] + block["n_incomplete_windows_excluded"] == len(prices) and block["overlapping"] is True

    for block in (fit.to_dict(with_history=True), stats, tails, {"spells": [list(s) for s in spells]}):
        assert_plain_json(block)
        json.dumps(block, allow_nan=False)


@pytest.mark.skipif(not BASKET_PROCESSED_FILE.exists(), reason=f"{BASKET_PROCESSED_FILE} is absent: nothing to fit")
def test_real_basket_bootstrap_runs_and_serialises():
    prices, _ = load_basket_history(list(BASKET))
    fit = rg.fit_two_state_hmm(rg.monthly_basket_returns(prices))
    boot = rg.bootstrap_two_state_hmm(fit, rg.MIN_BOOTSTRAP_DRAWS, 20261118)
    assert_plain_json(boot)
    json.dumps(boot, allow_nan=False)
    assert boot["n_observations"] == fit.n_observations and boot["n_draws"] == rg.MIN_BOOTSTRAP_DRAWS == sum(boot[key] for key in COUNT_KEYS)
    assert boot["refit"] == {"n_starts": len(rg.DEFAULT_STARTS), "max_iter": rg.DEFAULT_MAX_ITER, "tol": rg.DEFAULT_TOL}
    for name in rg.BOOTSTRAP_STATISTICS:
        assert set(boot[name]) == BLOCK_KEYS and boot[name]["estimate"] == getattr(fit, name)


@pytest.mark.skipif(not BASKET_PROCESSED_FILE.exists(), reason=f"{BASKET_PROCESSED_FILE} is absent: nothing to fit")
def test_real_basket_classification_check_runs_and_serialises():
    prices, _ = load_basket_history(list(BASKET))
    monthly = rg.monthly_basket_returns(prices)
    fit = rg.fit_two_state_hmm(monthly)
    stats = rg.regime_statistics(prices, rg.classify_months(fit))
    calendar = rg.daily_returns_per_month(prices)
    assert calendar.index.equals(monthly.index) and int(calendar.sum()) == len(prices) - 1 and calendar.max() <= rg.MAX_DAYS_PER_MONTH

    out = rg.classification_bias_check(fit, stats, calendar, rg.MIN_BOOTSTRAP_DRAWS, 20261118)
    assert_plain_json(out)
    json.dumps(out, allow_nan=False)
    assert set(out) == CHECK_KEYS and out["n_histories"] == rg.MIN_BOOTSTRAP_DRAWS == out["n_used"] + sum(out[key] for key in CHECK_COUNTS)
    assert out["calendar"] == {"n_months": len(monthly), "n_daily_returns": len(prices) - 1} and out["names"] == list(BASKET)
    # the inputs of the check are the two anchors read on the real data
    assert out["inputs"] == {"vol_ratio": pytest.approx(stats["vol_ratio"], rel=1e-12), "rho_gap": pytest.approx(stats["rho_gap"], abs=1e-12)}
    assert out["chain"] == {"p01": fit.p01, "p11": fit.p11, "crisis_share": fit.crisis_share}

    cross = rg.basket_ratio_check(fit, stats)
    assert_plain_json(cross)
    assert cross["hmm_std_ratio"] == fit.std_ratio and cross["n_stocks"] == len(BASKET) and cross["implied_by_daily_readings"] == pytest.approx(out["basket_ratio"]["input"], rel=1e-12)
