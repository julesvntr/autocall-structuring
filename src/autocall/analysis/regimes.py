"""Historical statistics behind the regime model: calm and crisis months of the real basket, and its tail events.

- Real-world estimates from daily split-adjusted closes on common trading dates, not a risk-neutral calibration.
- Log returns, dated by the later close; basket return = equal-weight average of the stocks, a month's = sum of its days.
- Annualisation: daily std (ddof 1) x sqrt(TRADING_DAYS); monthly mean x 12, monthly std x sqrt(12).
- Hidden Markov model: state 0 = calm, state 1 = crisis (larger std); transition[i, j] = P(state j next month | state i).
- Months classified from one basket return each carry errors: the volatility ratio is pulled towards one and the
  correlation gap towards zero.
- An undefined statistic is None: results go through `json.dumps(..., allow_nan=False)`.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import NamedTuple

import numpy as np
import pandas as pd

from autocall.analysis.sensitivity import TRADING_DAYS
from autocall.backtest.backtest import observation_positions
from autocall.product import AutocallSpec, worst_of

MONTHS_PER_YEAR = 12
STATES = ("calm", "crisis")  # state 0, state 1

# Hidden Markov model
MIN_OBSERVATIONS = 12  # one year of months
MIN_STD_FRACTION = 0.1  # floor of a state's std, as a fraction of the std of the sample
CONSTANT_TOL = 1e-12  # relative std below which a series counts as constant
DEFAULT_MAX_ITER = 2000
DEFAULT_TOL = 1e-10  # log-likelihood gain per observation below which a start has converged
CRISIS_THRESHOLD = 0.5
PROBABILITY_ROUNDING = 1e-12  # a probability may exceed one by rounding
HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)

# Regime and tail statistics
MIN_REGIME_RETURNS = 3  # daily returns a regime needs for a volatility and a correlation
JOINT_FALL_THRESHOLD = 0.05  # every stock closes more than this below its previous close
WINDOW_YEARS = (1, 5)  # calendar years
WORST_OF_LEVELS = (0.60, 0.80)  # protection and coupon barriers of the reference note
TAIL_SHARE = 0.05  # share of the worst basket days
YEAR_DAYS = 365.0  # ACT/365


def _number(x: float) -> float | None:
    value = float(x)
    return value if math.isfinite(value) else None


def _by_state(values) -> dict:
    return {state: _number(v) for state, v in zip(STATES, values)}


def _iso(day) -> str:
    return pd.Timestamp(day).date().isoformat()


def _labels(index: pd.Index) -> list[str]:
    if isinstance(index, pd.DatetimeIndex):
        return [d.date().isoformat() for d in index]
    return [str(v) for v in index]


def _month_periods(index: pd.Index) -> pd.PeriodIndex | None:
    if isinstance(index, pd.PeriodIndex):
        return index.asfreq("M")
    if isinstance(index, pd.DatetimeIndex):
        return index.to_period("M")
    return None


def _flags(crisis: pd.Series) -> np.ndarray:
    if crisis.isna().any():
        raise ValueError("crisis holds missing flags: classify every month")
    return crisis.to_numpy(dtype=bool)


def _clean_closes(prices: pd.DataFrame | pd.Series) -> pd.DataFrame:
    frame = prices.to_frame() if isinstance(prices, pd.Series) else prices
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("prices need a DatetimeIndex of trading dates")
    if frame.index.has_duplicates:
        raise ValueError("prices have duplicated dates")
    frame = frame.sort_index().dropna(how="any").astype(float)
    if frame.shape[1] == 0 or len(frame) < 2:
        raise ValueError("prices need at least one stock and two common dates")
    values = frame.to_numpy()
    if not (np.isfinite(values).all() and (values > 0.0).all()):
        raise ValueError("prices must be finite and strictly positive")
    return frame


def _log_returns(closes: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(np.diff(np.log(closes.to_numpy()), axis=0), index=closes.index[1:], columns=closes.columns)


def _daily_log_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame:
    return _log_returns(_clean_closes(prices))


def _months_of(dates: pd.Index) -> pd.PeriodIndex:
    return pd.DatetimeIndex(dates).to_period("M")


def _correlation(returns: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix of `returns` (n_days, n_stocks); NaN where a column does not move."""
    n_stocks = returns.shape[1]
    if len(returns) < 2:
        return np.full((n_stocks, n_stocks), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.atleast_2d(np.corrcoef(returns, rowvar=False))


def _mean_pairwise(corr: np.ndarray) -> float:
    n_stocks = corr.shape[0]
    return float(np.mean(corr[np.triu_indices(n_stocks, 1)])) if n_stocks > 1 else float("nan")


def monthly_basket_returns(prices: pd.DataFrame) -> pd.Series:
    """Monthly log-returns of the equal-weight basket, summed by calendar month.

    A return belongs to the month of its later close. First and last months can be incomplete.
    """
    returns = _daily_log_returns(prices)
    basket = returns.mean(axis=1)
    monthly = basket.groupby(_months_of(returns.index)).sum()
    monthly.index.name = "month"
    monthly.name = "basket_log_return"
    return monthly


# Two-state Gaussian hidden Markov model
def transition_probabilities(crisis_share: float, crisis_months: float) -> tuple[float, float]:
    """(p01, p11) of the monthly chain with stationary crisis share `crisis_share` and mean crisis length `crisis_months`.

    p11 = 1 - 1 / crisis_months and p01 = crisis_share (1 - p11) / (1 - crisis_share). Raises when no chain has both
    (p01 above one); a p01 above one by rounding only is returned as one.
    """
    share, months = float(crisis_share), float(crisis_months)
    if not 0.0 <= share < 1.0:
        raise ValueError(f"crisis_share must be in [0, 1), got {crisis_share}")
    if not months >= 1.0:
        raise ValueError(f"crisis_months is a mean number of months of at least one, got {crisis_months}")
    p11 = 1.0 - 1.0 / months
    p01 = share * (1.0 - p11) / (1.0 - share)
    if p01 > 1.0 + PROBABILITY_ROUNDING:
        raise ValueError(f"no two-state chain spends {share:.0%} of its months in crises of {months:g} months on average (p01 would be {p01:.3g})")
    return min(p01, 1.0), p11


@dataclass(frozen=True)
class HmmStart:
    """One starting point of the EM, free of the scale of the data.

    crisis_share, crisis_months: stationary share and mean length of a crisis; vol_ratio: crisis over calm std;
    mean_gap: calm mean minus crisis mean, in standard deviations of the sample.
    """

    crisis_share: float
    crisis_months: float
    vol_ratio: float
    mean_gap: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 < self.crisis_share < 1.0:
            raise ValueError(f"crisis_share must be strictly between 0 and 1, got {self.crisis_share}")
        if not self.vol_ratio > 0.0:
            raise ValueError(f"vol_ratio must be positive, got {self.vol_ratio}")
        transition_probabilities(self.crisis_share, self.crisis_months)
        if not self.crisis_share * (1.0 - self.crisis_share) * self.mean_gap**2 < 1.0:
            raise ValueError(f"mean_gap {self.mean_gap} alone exceeds the variance of the sample at crisis_share {self.crisis_share}")

    def to_dict(self) -> dict:
        return {k: float(v) for k, v in asdict(self).items()}


DEFAULT_STARTS = (
    HmmStart(crisis_share=0.20, crisis_months=6.0, vol_ratio=2.0),
    HmmStart(crisis_share=0.10, crisis_months=3.0, vol_ratio=3.0),
    HmmStart(crisis_share=0.35, crisis_months=12.0, vol_ratio=1.5),
    HmmStart(crisis_share=0.20, crisis_months=6.0, vol_ratio=2.0, mean_gap=1.0),
    HmmStart(crisis_share=0.10, crisis_months=2.0, vol_ratio=2.5, mean_gap=1.5),
    HmmStart(crisis_share=0.50, crisis_months=24.0, vol_ratio=1.25, mean_gap=0.5),
    HmmStart(crisis_share=0.15, crisis_months=1.5, vol_ratio=3.0),  # crises that barely persist: a fat-tailed mixture
)


@dataclass(frozen=True, eq=False)
class HmmFit:
    """Two-state Gaussian hidden Markov model fitted by EM; state 0 = calm, state 1 = crisis (larger std).

    means and stds are per observation; `annual_means` and `annual_vols` annualise them. `smoothed` are the
    probabilities given the whole series.
    """

    means: np.ndarray  # (2,)
    stds: np.ndarray  # (2,)
    transition: np.ndarray  # (2, 2), rows sum to one
    initial: np.ndarray  # (2,) law of the first state (a nuisance parameter)
    log_likelihood: float
    smoothed: np.ndarray  # (n, 2), rows sum to one
    n_iter: int  # steps of the winning start, boundary moves included
    converged: bool  # the winning start met the tolerance within max_iter steps
    start_index: int
    start: HmmStart
    log_likelihood_history: tuple[float, ...]
    start_log_likelihoods: tuple[float | None, ...]  # None: the recursion failed
    start_at_floor: tuple[bool | None, ...]
    std_floor: float
    single_state_log_likelihood: float  # one Gaussian state on the same series, the yardstick
    index: pd.Index | None = None

    @property
    def n_observations(self) -> int:
        return int(len(self.smoothed))

    @property
    def p01(self) -> float:
        return float(self.transition[0, 1])

    @property
    def p11(self) -> float:
        return float(self.transition[1, 1])

    @property
    def stationary(self) -> np.ndarray:
        leave_calm, leave_crisis = self.p01, float(self.transition[1, 0])
        total = leave_calm + leave_crisis
        return np.array([leave_crisis, leave_calm]) / total if total > 0.0 else np.full(2, np.nan)

    @property
    def crisis_share(self) -> float:
        return float(self.stationary[1])

    @property
    def crisis_months(self) -> float:
        """Mean length of a crisis, months: 1 / (1 - p11); inf when the crisis state is never left.

        `fit_two_state_hmm` sets p11 = 1 for a state the series never shows ending, so it reads inf here and None in `to_dict`.
        """
        return 1.0 / (1.0 - self.p11) if self.p11 < 1.0 else math.inf

    @property
    def calm_months(self) -> float:
        return 1.0 / self.p01 if self.p01 > 0.0 else math.inf

    @property
    def state_weights(self) -> np.ndarray:
        """Expected number of observations in each state (calm, crisis): the column sums of `smoothed`.

        A fit whose smaller weight is a handful of observations describes those observations, not a regime.
        """
        return self.smoothed.sum(axis=0)

    @property
    def annual_means(self) -> np.ndarray:
        return self.means * MONTHS_PER_YEAR

    @property
    def annual_vols(self) -> np.ndarray:
        return self.stds * math.sqrt(MONTHS_PER_YEAR)

    @property
    def std_ratio(self) -> float:
        return float(self.stds[1] / self.stds[0])

    @property
    def at_floor(self) -> bool:
        return bool(self.stds.min() <= self.std_floor)

    def to_dict(self, with_smoothed: bool = True, with_history: bool = False) -> dict:
        """JSON form (plain floats and lists, None where undefined), per-state values keyed "calm" and "crisis".

        `transition_matrix` has rows from calm, from crisis. `crisis_months` and `calm_months` are None for a state
        never left. Smoothed probabilities and the log-likelihood path only with `with_smoothed` and `with_history`.
        """
        labels = _labels(self.index) if self.index is not None else None
        out = {
            "states": list(STATES),
            "n_observations": self.n_observations,
            "first_observation": labels[0] if labels else None,
            "last_observation": labels[-1] if labels else None,
            "mean_monthly": _by_state(self.means),
            "std_monthly": _by_state(self.stds),
            "mean_annualised": _by_state(self.annual_means),
            "vol_annualised": _by_state(self.annual_vols),
            "annualisation": f"mean x {MONTHS_PER_YEAR}, standard deviation x sqrt({MONTHS_PER_YEAR})",
            "std_ratio": _number(self.std_ratio),
            "transition_matrix": [[float(v) for v in row] for row in self.transition],
            "p01": self.p01,
            "p11": self.p11,
            "initial_probabilities": _by_state(self.initial),
            "stationary_shares": _by_state(self.stationary),
            "state_weights": _by_state(self.state_weights),
            "crisis_share": _number(self.crisis_share),
            "crisis_months": _number(self.crisis_months),
            "calm_months": _number(self.calm_months),
            "log_likelihood": float(self.log_likelihood),
            "log_likelihood_at_start": float(self.log_likelihood_history[0]),
            "log_likelihood_single_state": float(self.single_state_log_likelihood),
            "log_likelihood_gain_over_single_state": float(self.log_likelihood - self.single_state_log_likelihood),
            "n_iter": int(self.n_iter),
            "converged": bool(self.converged),
            "start_index": int(self.start_index),
            "start": self.start.to_dict(),
            "start_log_likelihoods": [None if v is None else float(v) for v in self.start_log_likelihoods],
            "start_at_floor": [None if v is None else bool(v) for v in self.start_at_floor],
            "std_floor": float(self.std_floor),
            "at_floor": self.at_floor,
        }
        if with_smoothed:
            out["observations"] = labels
            out["smoothed_crisis_probability"] = [float(v) for v in self.smoothed[:, 1]]
        if with_history:
            out["log_likelihood_history"] = [float(v) for v in self.log_likelihood_history]
        return out


class _Parameters(NamedTuple):
    means: np.ndarray
    stds: np.ndarray
    transition: np.ndarray
    initial: np.ndarray


class _EmRun(NamedTuple):
    parameters: _Parameters
    log_likelihood: float
    smoothed: np.ndarray
    history: tuple[float, ...]
    converged: bool


def _start_parameters(start: HmmStart, mean: float, std: float, floor: float) -> _Parameters:
    share, gap = start.crisis_share, start.mean_gap
    calm_std = std * math.sqrt((1.0 - share * (1.0 - share) * gap**2) / (1.0 - share + share * start.vol_ratio**2))
    p01, p11 = transition_probabilities(share, start.crisis_months)
    return _Parameters(
        means=np.array([mean + share * gap * std, mean - (1.0 - share) * gap * std]),
        stds=np.maximum(np.array([calm_std, start.vol_ratio * calm_std]), floor),
        transition=np.array([[1.0 - p01, p01], [1.0 - p11, p11]]),
        initial=np.array([1.0 - share, share]),
    )


def _e_step(y: np.ndarray, parameters: _Parameters) -> tuple[float, np.ndarray, np.ndarray]:
    """Scaled forward-backward recursions -> log-likelihood, smoothed probabilities (n, 2), expected transition counts (2, 2).

    The larger density is taken out of each observation (`shift`, added back to the log-likelihood) so an outlier
    never underflows both. The loops run on plain floats, which is faster than numpy for two states.
    """
    means, stds, transition, initial = parameters
    z = (y[:, None] - means) / stds
    log_density = -0.5 * z * z - np.log(stds) - HALF_LOG_TWO_PI
    shift = log_density.max(axis=1)
    density = np.exp(log_density - shift[:, None])
    b0, b1 = density[:, 0].tolist(), density[:, 1].tolist()
    (p00, p01), (p10, p11) = transition.tolist()
    n = len(b0)

    f0, f1, scale = [0.0] * n, [0.0] * n, [0.0] * n
    a0, a1 = float(initial[0]) * b0[0], float(initial[1]) * b1[0]
    for t in range(n):
        if t:
            a0, a1 = (a0 * p00 + a1 * p10) * b0[t], (a0 * p01 + a1 * p11) * b1[t]
        c = a0 + a1
        if not c > 0.0:
            raise FloatingPointError(f"forward recursion: no state explains observation {t}")
        a0, a1 = a0 / c, a1 / c
        f0[t], f1[t], scale[t] = a0, a1, c

    g0, g1 = [1.0] * n, [1.0] * n
    h0 = h1 = 1.0
    for t in range(n - 2, -1, -1):
        w0, w1 = b0[t + 1] * h0 / scale[t + 1], b1[t + 1] * h1 / scale[t + 1]
        h0, h1 = p00 * w0 + p01 * w1, p10 * w0 + p11 * w1
        g0[t], g1[t] = h0, h1

    filtered, backward, scales = np.array([f0, f1]).T, np.array([g0, g1]).T, np.array(scale)
    smoothed = filtered * backward
    smoothed /= smoothed.sum(axis=1, keepdims=True)
    weights = density[1:] * backward[1:] / scales[1:, None]
    expected = transition * (filtered[:-1].T @ weights)  # sum over t of P(state_t = i, state_t+1 = j | y)
    return float(np.log(scales).sum() + shift.sum()), smoothed, expected


def _m_step(y: np.ndarray, smoothed: np.ndarray, expected: np.ndarray, previous: _Parameters, floor: float) -> _Parameters:
    """Closed-form maximiser of the expected complete log-likelihood under stds >= floor.

    A state without weight keeps its previous parameters.
    """
    weight = smoothed.sum(axis=0)
    seen = weight > 0.0
    safe = np.where(seen, weight, 1.0)
    means = np.where(seen, smoothed.T @ y / safe, previous.means)
    variance = (smoothed * (y[:, None] - means) ** 2).sum(axis=0) / safe
    stds = np.where(seen, np.maximum(np.sqrt(variance), floor), previous.stds)
    left = expected.sum(axis=1, keepdims=True)
    transition = np.where(left > 0.0, expected / np.where(left > 0.0, left, 1.0), previous.transition)
    return _Parameters(means, stds, transition, smoothed[0].copy())


def _e_step_at_boundary(y: np.ndarray, point: _Parameters) -> tuple[float, np.ndarray, np.ndarray] | None:
    """`_e_step` at a boundary point; None when the recursions fail there or are not finite.

    A state out of reach at every date has filtered probability zero but an unbounded backward variable, which
    overflows on a long series (zero times infinity).
    """
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            log_likelihood, smoothed, expected = _e_step(y, point)
    except FloatingPointError:
        return None
    if not (math.isfinite(log_likelihood) and np.isfinite(smoothed).all() and np.isfinite(expected).all()):
        return None
    return log_likelihood, smoothed, expected


def _boundary_move(y: np.ndarray, parameters: _Parameters, log_likelihood: float, gain_tol: float) -> tuple[_Parameters, float, np.ndarray, np.ndarray] | None:
    """A boundary point that EM cannot reach from `parameters` (EM never leaves a zero probability), or None.

    First, a state left less than once per series gets an exit probability of zero if the log-likelihood does not fall;
    else the first month goes to the state EM rates less likely if the log-likelihood gains more than `gain_tol`."""
    means, stds, transition, initial = parameters
    for state in (0, 1):
        leave = float(transition[state, 1 - state])
        if not (leave > 0.0 and 1.0 / leave > len(y)):
            continue
        never_left = transition.copy()
        never_left[state] = np.eye(2)[state]
        point = _Parameters(means, stds, never_left, initial)
        outcome = _e_step_at_boundary(y, point)
        if outcome is not None and (outcome[0] >= log_likelihood or transition[state, state] == 1.0):
            return (point, *outcome)
    point = _Parameters(means, stds, transition, np.eye(2)[int(np.argmin(initial))])
    outcome = _e_step_at_boundary(y, point)
    return (point, *outcome) if outcome is not None and outcome[0] > log_likelihood + gain_tol else None


def _run_em(y: np.ndarray, parameters: _Parameters, floor: float, max_iter: int, gain_tol: float) -> _EmRun | None:
    """EM from one start; None when the recursion fails on the start itself.

    When an iteration adds at most `gain_tol` the boundary moves are tried, each counting as a step. An iteration that
    lowers the log-likelihood by more than `gain_tol` is a numerical breakdown: the previous iterate is kept, not converged."""
    try:
        log_likelihood, smoothed, expected = _e_step(y, parameters)
    except FloatingPointError:
        return None
    history = [log_likelihood]
    converged = False
    while len(history) <= max_iter:
        candidate = _m_step(y, smoothed, expected, parameters, floor)
        try:
            new_log_likelihood, new_smoothed, new_expected = _e_step(y, candidate)
        except FloatingPointError:
            break
        gain = new_log_likelihood - log_likelihood
        if gain < -gain_tol:
            break
        parameters, log_likelihood, smoothed, expected = candidate, new_log_likelihood, new_smoothed, new_expected
        history.append(log_likelihood)
        if gain > gain_tol:
            continue
        move = _boundary_move(y, parameters, log_likelihood, gain_tol)
        if move is None:
            converged = True
            break
        if len(history) > max_iter:
            break
        parameters, log_likelihood, smoothed, expected = move
        history.append(log_likelihood)
    return _EmRun(parameters, log_likelihood, smoothed, tuple(history), converged)


def fit_two_state_hmm(y, starts: Sequence[HmmStart] = DEFAULT_STARTS, max_iter: int = DEFAULT_MAX_ITER, tol: float = DEFAULT_TOL) -> HmmFit:
    """Two-state Gaussian hidden Markov model of `y` by EM (Baum-Welch) from every start; the highest log-likelihood wins.

    `y`: one-dimensional series in time order (monthly basket log-returns). A state's std is floored at MIN_STD_FRACTION
    x the sample std (ddof 0), else the likelihood is unbounded, and a fit on that floor ranks below every other. The
    floor misses a narrow state on two or three observations: read `HmmFit.state_weights` on short or heavy-tailed series.
    A start stops when an iteration gains at most `tol` log-likelihood per observation and no boundary point is better,
    or after `max_iter` steps.
    """
    index = y.index if isinstance(y, pd.Series) else None
    values = np.asarray(y, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"the series must be one-dimensional, got shape {values.shape}")
    n = len(values)
    if n < MIN_OBSERVATIONS:
        raise ValueError(f"the series has {n} observations: too short, a two-state model needs at least {MIN_OBSERVATIONS}")
    if not np.isfinite(values).all():
        raise ValueError("the series holds missing or infinite values")
    mean, std = float(values.mean()), float(values.std())
    if not std > CONSTANT_TOL * float(np.abs(values).max()):
        raise ValueError("the series is constant: there are no two regimes to tell apart")
    starts = tuple(starts)
    if not starts or not all(isinstance(s, HmmStart) for s in starts):
        raise ValueError("starts must be a non-empty sequence of HmmStart")
    if max_iter < 1 or not tol >= 0.0:
        raise ValueError(f"max_iter must be at least 1 and tol non-negative, got {max_iter} and {tol}")

    floor = MIN_STD_FRACTION * std
    runs = [_run_em(values, _start_parameters(s, mean, std, floor), floor, int(max_iter), float(tol) * n) for s in starts]
    collapsed = [None if run is None else bool(run.parameters.stds.min() <= floor) for run in runs]
    finished = [(i, run) for i, run in enumerate(runs) if run is not None]
    if not finished:
        raise ValueError("the forward recursion failed on every start: no state explains some observation")
    regular = [(i, run) for i, run in finished if not collapsed[i]]
    best, run = max(regular or finished, key=lambda pair: pair[1].log_likelihood)  # max keeps the first of equal log-likelihoods
    means, stds, transition, initial = run.parameters
    order = [0, 1] if stds[0] <= stds[1] else [1, 0]  # calm first
    return HmmFit(
        means=means[order],
        stds=stds[order],
        transition=transition[np.ix_(order, order)],
        initial=initial[order],
        log_likelihood=run.log_likelihood,
        smoothed=run.smoothed[:, order],
        n_iter=len(run.history) - 1,
        converged=run.converged,
        start_index=best,
        start=starts[best],
        log_likelihood_history=run.history,
        start_log_likelihoods=tuple(None if r is None else r.log_likelihood for r in runs),
        start_at_floor=tuple(collapsed),
        std_floor=floor,
        single_state_log_likelihood=-0.5 * n * (2.0 * HALF_LOG_TWO_PI + 2.0 * math.log(std) + 1.0),  # at the mean and std of the sample
        index=index,
    )


def classify_months(fit: HmmFit, threshold: float = CRISIS_THRESHOLD) -> pd.Series:
    """Crisis flag per month: True where the smoothed probability of the crisis state exceeds `threshold`."""
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold is a probability strictly between 0 and 1, got {threshold}")
    index = fit.index if fit.index is not None else pd.RangeIndex(fit.n_observations)
    return pd.Series(fit.smoothed[:, 1] > threshold, index=index, name="crisis")


def crisis_spells(crisis: pd.Series) -> list[tuple[str, str]]:
    """Runs of consecutive crisis months as (first month, last month), "YYYY-MM". A hole in the history ends a run."""
    flags = crisis if crisis.index.is_monotonic_increasing else crisis.sort_index()
    values = _flags(flags)
    months = _month_periods(flags.index)
    if months is None:
        labels, ordinal = [str(v) for v in flags.index], np.arange(len(values))
    else:
        labels, ordinal = [str(m) for m in months], np.asarray(months.year) * MONTHS_PER_YEAR + np.asarray(months.month)
    spells: list[tuple[str, str]] = []
    first = None
    for t, flag in enumerate(values):
        if not flag:
            continue
        if first is None:
            first = t
        if t + 1 == len(values) or not values[t + 1] or ordinal[t + 1] - ordinal[t] > 1:
            spells.append((labels[first], labels[t]))
            first = None
    return spells


def _regime_block(returns: np.ndarray, names: list[str], n_months: int) -> dict:
    vols = returns.std(axis=0, ddof=1) * math.sqrt(TRADING_DAYS)
    corr = _correlation(returns)
    return {
        "n_days": int(len(returns)),
        "n_months": int(n_months),
        "vols": {name: float(v) for name, v in zip(names, vols)},
        "mean_vol": float(vols.mean()),
        "basket_vol": float(returns.mean(axis=1).std(ddof=1) * math.sqrt(TRADING_DAYS)),
        "correlation": [[_number(v) for v in row] for row in corr],
        "mean_pairwise_correlation": _number(_mean_pairwise(corr)),
    }


def regime_statistics(prices: pd.DataFrame, crisis: pd.Series) -> dict:
    """Per regime, annualised volatility of each stock and mean pairwise correlation of the daily log-returns.

    `crisis`: boolean Series on months; a day takes the regime of its month. `vol_ratio` is crisis over calm mean vol,
    `rho_gap` crisis minus calm mean correlation. With autocorrelated daily returns the levels differ from
    `HmmFit.annual_vols`: compare ratios."""
    returns = _daily_log_returns(prices)
    flag_months = _month_periods(crisis.index)
    if flag_months is None or flag_months.has_duplicates:
        raise ValueError("crisis must be indexed by distinct months (periods or dates)")
    months = _months_of(returns.index)
    position = flag_months.get_indexer(months)
    if (position < 0).any():
        absent = months[position < 0].unique()
        raise ValueError(f"{len(absent)} month(s) of the prices are not classified, from {absent[0]}: classify every month of the history")
    in_crisis = _flags(crisis)[position]
    values = returns.to_numpy()
    names = [str(c) for c in returns.columns]
    blocks = {}
    for state, mask in zip(STATES, (~in_crisis, in_crisis)):
        if int(mask.sum()) < MIN_REGIME_RETURNS:
            raise ValueError(f"the {state} regime holds {int(mask.sum())} daily returns, at least {MIN_REGIME_RETURNS} are needed")
        blocks[state] = _regime_block(values[mask], names, months[mask].nunique())
    calm, stressed = blocks["calm"], blocks["crisis"]
    rho_calm, rho_crisis = calm["mean_pairwise_correlation"], stressed["mean_pairwise_correlation"]
    return {
        "names": names,
        "first_return_date": _iso(returns.index[0]),
        "last_return_date": _iso(returns.index[-1]),
        **blocks,
        "vol_ratio": _number(stressed["mean_vol"] / calm["mean_vol"]) if calm["mean_vol"] > 0.0 else None,
        "rho_gap": None if rho_calm is None or rho_crisis is None else rho_crisis - rho_calm,
        "share_of_days_in_crisis": float(in_crisis.mean()),
        "annualisation": f"sqrt({TRADING_DAYS})",
        "definition": "daily log-returns on the common dates, each in the regime of its calendar month; standard deviation with ddof = 1, Pearson correlation",
    }


def crisis_month_distribution(n_months: int, p01: float, p11: float, start_share: float) -> np.ndarray:
    """Exact law of the number of crisis months among `n_months` of a two-state chain: p[c] = P(c crisis months).

    The state before the first month is crisis with probability `start_share`. Dynamic programme on (crisis months so
    far, current state). Length n_months + 1.
    """
    n = operator.index(n_months)
    if n < 0:
        raise ValueError(f"n_months must be non-negative, got {n_months}")
    for name, p in (("p01", p01), ("p11", p11), ("start_share", start_share)):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"{name} is a probability, got {p}")
    calm, crisis = np.zeros(n + 1), np.zeros(n + 1)
    calm[0], crisis[0] = 1.0 - start_share, start_share
    for _ in range(n):
        entering = calm * p01 + crisis * p11  # next month in crisis: one more crisis month
        calm = calm * (1.0 - p01) + crisis * (1.0 - p11)
        crisis = np.concatenate(([0.0], entering[:-1]))  # the dropped entry is zero: at most one crisis month per month elapsed
    return calm + crisis


# Tail statistics
def _level_key(level: float) -> str:
    return f"{round(100 * level)}pct"


def _window_block(prices: pd.DataFrame, years: int) -> dict:
    dates = pd.DatetimeIndex(prices.index)
    end = observation_positions(dates, dates, AutocallSpec(maturity_years=years, obs_per_year=1))[:, -1]
    complete = end < len(dates)
    start_pos, end_pos = np.flatnonzero(complete), end[complete]
    levels = prices.to_numpy().T  # (n_stocks, n_dates)
    worst = worst_of(levels[:, end_pos] / levels[:, start_pos])  # (n_windows,)
    n_windows = int(len(worst))
    block = {"years": int(years), "n_windows": n_windows, "n_incomplete_windows_excluded": int((~complete).sum())}
    if n_windows == 0:
        return {
            **block,
            "overlapping": False,
            "first_start_date": None,
            "last_start_date": None,
            "last_end_date": None,
            "effective_independent_windows": 0.0,
            **{f"share_below_{_level_key(level)}": None for level in WORST_OF_LEVELS},
            **{f"n_below_{_level_key(level)}": 0 for level in WORST_OF_LEVELS},
            "lowest_worst_of_performance": None,
            "lowest_worst_of_start_date": None,
        }
    first_start, last_start, last_end = dates[int(start_pos[0])], dates[int(start_pos[-1])], dates[int(end_pos[-1])]
    lowest = int(np.argmin(worst))
    return {
        **block,
        "overlapping": bool((start_pos[1:] < end_pos[:-1]).any()),  # a window starts before the previous one ends
        "first_start_date": _iso(first_start),
        "last_start_date": _iso(last_start),
        "last_end_date": _iso(last_end),
        "effective_independent_windows": float((last_end - first_start).days / YEAR_DAYS / years),
        **{f"share_below_{_level_key(level)}": float((worst < level).mean()) for level in WORST_OF_LEVELS},
        **{f"n_below_{_level_key(level)}": int((worst < level).sum()) for level in WORST_OF_LEVELS},
        "lowest_worst_of_performance": float(worst[lowest]),
        "lowest_worst_of_start_date": _iso(dates[int(start_pos[lowest])]),
    }


def _gaussian_selection_correlations(cov: np.ndarray, tail_share: float) -> tuple[float, float]:
    """Mean pairwise correlation of jointly Gaussian returns with covariance `cov`, on the days whose basket return is
    in its lowest `tail_share` and on the other days (population values).

    Selecting on the basket return shrinks the variance of the basket part (a truncated normal) and leaves the
    residuals alone: Cov(r | subset) = cov - (1 - v) c c' / var_b, c = Cov(r, b), v the truncated variance.
    """
    n_stocks = cov.shape[0]
    weights = np.full(n_stocks, 1.0 / n_stocks)
    loading = cov @ weights  # Cov(r, basket)
    basket_var = float(weights @ loading)
    a = NormalDist().inv_cdf(tail_share)
    below = NormalDist().pdf(a) / tail_share  # -E[Z | Z < a]
    above = NormalDist().pdf(a) / (1.0 - tail_share)  # E[Z | Z >= a]
    out = []
    for truncated_var in (1.0 - a * below - below**2, 1.0 + a * above - above**2):
        conditional = cov - (1.0 - truncated_var) * np.outer(loading, loading) / basket_var
        scale = np.sqrt(np.diag(conditional))
        out.append(_mean_pairwise(conditional / np.outer(scale, scale)))
    return out[0], out[1]


def tail_statistics(prices: pd.DataFrame) -> dict:
    """Tail events of the basket in its daily closes (one column per stock).

    The worst-of windows overlap: `effective_independent_windows` = span / horizon is the sample size that counts.
    Selecting the worst days lowers their correlation mechanically, so `excess_over_gaussian` compares with jointly
    Gaussian returns of the same covariance."""
    closes = _clean_closes(prices)
    returns = _log_returns(closes)
    names = [str(c) for c in returns.columns]
    values = returns.to_numpy()

    lowest = values.argmin(axis=0)
    worst_daily = {
        name: {"log_return": float(values[row, j]), "simple_return": float(math.expm1(values[row, j])), "date": _iso(returns.index[row])}
        for j, (name, row) in enumerate(zip(names, lowest))
    }
    joint = (np.expm1(values) < -JOINT_FALL_THRESHOLD).all(axis=1)

    basket = values.mean(axis=1)
    cut = float(np.quantile(basket, TAIL_SHARE))
    in_tail = basket <= cut
    rho_tail = _mean_pairwise(_correlation(values[in_tail]))
    rho_other = _mean_pairwise(_correlation(values[~in_tail]))
    rho_all = _mean_pairwise(_correlation(values))
    if len(names) > 1 and len(values) > 2 and (values.std(axis=0) > 0.0).all() and basket.std() > 0.0:
        gauss_tail, gauss_other = _gaussian_selection_correlations(np.cov(values, rowvar=False), TAIL_SHARE)
    else:  # a stock or the basket does not move: no benchmark
        gauss_tail = gauss_other = float("nan")

    return {
        "names": names,
        "n_daily_returns": int(len(values)),
        "first_return_date": _iso(returns.index[0]),
        "last_return_date": _iso(returns.index[-1]),
        "worst_daily_log_return": worst_daily,
        "joint_falls": {
            "threshold": JOINT_FALL_THRESHOLD,
            "definition": f"every stock closes more than {JOINT_FALL_THRESHOLD:.0%} below its previous close",
            "n_days": int(joint.sum()),
            "dates": [_iso(d) for d in returns.index[joint]],
        },
        "worst_of_windows": {
            "levels": [float(level) for level in WORST_OF_LEVELS],
            "definition": "one window per trading day, ending on the first trading date on or after the calendar anniversary; "
            "worst-of performance = lowest end close over start close among the stocks; price returns, dividends excluded",
            "overlapping_windows_note": "consecutive windows share almost all of their path: the shares are frequencies over "
            "effective_independent_windows independent windows at most, not probabilities estimated on n_windows draws",
            **{f"{years}y": _window_block(closes, years) for years in WINDOW_YEARS},
        },
        "tail_correlation": {
            "tail_share": TAIL_SHARE,
            "definition": f"tail days: equal-weight basket log-return at or below its {TAIL_SHARE:.0%} quantile; mean of the pairwise Pearson correlations of the daily log-returns",
            "basket_return_cut": cut,
            "n_tail_days": int(in_tail.sum()),
            "n_other_days": int((~in_tail).sum()),
            "mean_pairwise_correlation": {"tail_days": _number(rho_tail), "other_days": _number(rho_other), "all_days": _number(rho_all)},
            "gaussian_benchmark": {"tail_days": _number(gauss_tail), "other_days": _number(gauss_other)},
            "excess_over_gaussian": {"tail_days": _number(rho_tail - gauss_tail), "other_days": _number(rho_other - gauss_other)},
            "reading": "selecting days on the basket return truncates the common factor and lowers the correlation on both subsets, "
            "most on the tail days: compare each figure with its Gaussian benchmark, not the two subsets with each other",
        },
    }


# Parametric bootstrap of the hidden Markov model
BOOTSTRAP_STATISTICS = ("crisis_share", "crisis_months", "std_ratio")  # properties of HmmFit
BOOTSTRAP_QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)
MIN_BOOTSTRAP_DRAWS = 2  # a standard error needs two
REFIT_EXCLUSIONS = ("n_not_converged", "n_at_floor", "n_absorbing")  # in the order the reasons are tried
BOOTSTRAP_METHOD = (
    "parametric bootstrap of the two-state Gaussian hidden Markov model: each draw simulates a series of n_observations observations from the fitted "
    "transition matrix, state means and state standard deviations, the first state drawn from the stationary law of the fitted chain, and refits it by "
    "EM under the options of the original fit (refit), the more volatile state of each refit being its crisis state; a draw whose refit did not "
    "converge, has a state on the standard-deviation floor, or stays in a state for longer than the series on average (it has not seen that state "
    "end: its crisis length or share sits on the boundary of the parameters) is counted (n_not_converged, n_at_floor, n_absorbing: the first that "
    "applies) and left out; mean, std (ddof = 1: the bootstrap standard error) and quantiles (linear interpolation) are over the n_used other "
    "draws, hence conditional on a usable refit; estimate is the statistic of the original fit"
)


def _quantile_key(q: float) -> str:
    return f"q{round(100 * q):02d}"


def _absorbing(fit: HmmFit) -> bool:
    """True when the fitted chain stays in one of its states for longer than the series on average.

    A mean length above `n_observations` means a transition probability below 1 / n: no end of that state is
    expected in the series, so the likelihood peaks with the probability at zero.
    """
    return not max(fit.crisis_months, fit.calm_months) <= fit.n_observations


def _exclusion(refit: HmmFit) -> str | None:
    """Count under which a refit of a simulated series is left out, the first of REFIT_EXCLUSIONS that applies; None if usable."""
    if not refit.converged:
        return "n_not_converged"
    if refit.at_floor:
        return "n_at_floor"
    if _absorbing(refit):
        return "n_absorbing"
    return None


def _chain_states(uniforms: Sequence[float], p01: float, p11: float, start_share: float) -> np.ndarray:
    """Crisis flags of a two-state chain from one uniform draw per date; the first date is in crisis when its uniform is below `start_share`."""
    crisis = uniforms[0] < start_share
    path = [crisis]
    for u in uniforms[1:]:
        crisis = u < (p11 if crisis else p01)
        path.append(crisis)
    return np.array(path, dtype=bool)


def _bootstrap_series(fit: HmmFit, n_draws: int, seed: int) -> np.ndarray:
    """Series simulated from the fitted model, shape (n_draws, fit.n_observations).

    Row i has its own generator, the i-th child of `np.random.SeedSequence(seed)`, so it does not depend on `n_draws`.
    The first state follows the stationary law of the fitted chain.
    """
    n = fit.n_observations
    means, stds = np.asarray(fit.means, dtype=float), np.asarray(fit.stds, dtype=float)
    p01, p11, start_share = fit.p01, fit.p11, fit.crisis_share
    series = np.empty((n_draws, n))
    for row, child in zip(series, np.random.SeedSequence(seed).spawn(n_draws)):
        rng = np.random.default_rng(child)
        state = _chain_states(rng.random(n).tolist(), p01, p11, start_share).astype(np.intp)
        row[:] = means[state] + stds[state] * rng.standard_normal(n)
    return series


def _moments(values: np.ndarray) -> dict:
    keys = [_quantile_key(q) for q in BOOTSTRAP_QUANTILES]
    block: dict = {"mean": None, "std": None, **dict.fromkeys(keys)}
    if len(values) > 0:
        block["mean"] = _number(values.mean())
        block.update(zip(keys, (_number(q) for q in np.quantile(values, BOOTSTRAP_QUANTILES))))
    if len(values) > 1:
        block["std"] = _number(values.std(ddof=1))
    return block


def _draws_summary(estimate: float, values: np.ndarray) -> dict:
    return {"estimate": estimate, **_moments(values)}


def bootstrap_two_state_hmm(
    fit: HmmFit,
    n_draws: int,
    seed: int,
    starts: Sequence[HmmStart] = DEFAULT_STARTS,
    max_iter: int = DEFAULT_MAX_ITER,
    tol: float = DEFAULT_TOL,
) -> dict:
    """Parametric bootstrap of a fitted two-state model: sampling error of its crisis share, crisis length and std ratio.

    `starts`, `max_iter` and `tol` must be those of the original fit. Moments and quantiles are conditional on a usable
    refit; `crisis_months` is skewed to the right when p11 is near one, so read its quantiles beside its `std`."""
    if not isinstance(fit, HmmFit):
        raise TypeError(f"fit must be an HmmFit (the result of fit_two_state_hmm), got {type(fit).__name__}")
    draws, seed = operator.index(n_draws), operator.index(seed)
    if draws < MIN_BOOTSTRAP_DRAWS:
        raise ValueError(f"n_draws must be at least {MIN_BOOTSTRAP_DRAWS} (a standard error needs two draws), got {n_draws}")
    if seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed}")
    starts = tuple(starts)
    if not starts or not all(isinstance(s, HmmStart) for s in starts):
        raise ValueError("starts must be a non-empty sequence of HmmStart")
    if max_iter < 1 or not tol >= 0.0:
        raise ValueError(f"max_iter must be at least 1 and tol non-negative, got {max_iter} and {tol}")
    if len(starts) != len(fit.start_log_likelihoods) or not 0 <= fit.start_index < len(starts) or starts[fit.start_index] != fit.start:
        raise ValueError(
            f"starts are not the ones the fit was made with (it records {len(fit.start_log_likelihoods)} starts and {fit.start} "
            f"as the winner, at position {fit.start_index}): pass the starts given to fit_two_state_hmm"
        )
    n = fit.n_observations
    if n < MIN_OBSERVATIONS:
        raise ValueError(f"the fit holds {n} observations: fit_two_state_hmm needs at least {MIN_OBSERVATIONS} to refit a simulated series")
    parameters = np.concatenate([np.ravel(fit.means), np.ravel(fit.stds), np.ravel(fit.transition)]).astype(float)
    if not np.isfinite(parameters).all() or not (np.asarray(fit.stds, dtype=float) > 0.0).all():
        raise ValueError("the means, standard deviations and transition probabilities of the fit must be finite, the standard deviations positive")
    if _absorbing(fit):
        raise ValueError(
            f"the fitted chain stays in a state for longer than the series on average (crisis {fit.crisis_months:.4g} months, calm "
            f"{fit.calm_months:.4g}, series {n}): its crisis length or share sits on the boundary of the parameters, there is nothing to bootstrap"
        )
    estimates = {name: float(getattr(fit, name)) for name in BOOTSTRAP_STATISTICS}

    kept: list[list[float]] = []
    left_out = dict.fromkeys(REFIT_EXCLUSIONS, 0)
    for y in _bootstrap_series(fit, draws, seed):
        refit = fit_two_state_hmm(y, starts=starts, max_iter=max_iter, tol=tol)
        reason = _exclusion(refit)
        if reason is None:
            kept.append([float(getattr(refit, name)) for name in BOOTSTRAP_STATISTICS])
        else:
            left_out[reason] += 1
    table = np.array(kept, dtype=float).reshape(len(kept), len(BOOTSTRAP_STATISTICS))
    return {
        "method": BOOTSTRAP_METHOD,
        "seed": seed,
        "n_observations": n,
        "n_draws": draws,
        "n_used": len(kept),
        **left_out,
        "refit": {"n_starts": len(starts), "max_iter": int(max_iter), "tol": float(tol)},
        **{name: _draws_summary(estimates[name], table[:, j]) for j, name in enumerate(BOOTSTRAP_STATISTICS)},
    }


# The regime readings under the regime model itself
SIMULATED_FIRST_MONTH = "2000-01"  # arbitrary label: the calendar of a simulated history is a list of day counts
MAX_DAYS_PER_MONTH = 28  # a simulated month is laid on the first days of a calendar month
SIMULATED_FIRST_CLOSE = 100.0
COVARIANCE_TOL = 1e-10  # tolerated negative eigenvalue of a correlation matrix, as a fraction of the largest
CLASSIFICATION_EXCLUSIONS = (*REFIT_EXCLUSIONS, "n_regime_too_short")  # in the order the reasons are tried
CLASSIFICATION_BIAS_METHOD = (
    "check of the regime readings under the regime model itself: each history draws a monthly two-state chain from the transition matrix of the fit, "
    "its first month from the stationary law of that chain, then daily log-returns of the stocks that are Gaussian and independent from day to day, "
    "with in each regime the volatilities and the correlation matrix of the readings (statistics) and, for every stock, the mean monthly return of "
    "that state of the fit spread over the trading days, on the calendar given (days_per_month); the history goes through the pipeline of the real "
    "data (monthly basket returns, two-state fit by EM from the default starts, months classified at the default threshold, statistics per regime) "
    "and its vol_ratio and rho_gap are set against the inputs, the values of the readings, which the same statistics give back on the true regimes "
    "of the history (true_regimes: the control); a history is left out and counted under the first reason that applies: its fit did not converge "
    "(n_not_converged), has a state on the standard-deviation floor (n_at_floor), stays in a state for longer than the series on average "
    "(n_absorbing), or classifies too few days in one regime for a volatility and a correlation (n_regime_too_short); mean, std (ddof = 1: the "
    "spread of the reading of one history), mean_stderr (std over the square root of the number of histories used: the Monte Carlo error of mean) "
    "and quantiles (linear interpolation) are over the n_used other histories; basket_ratio compares, on the same histories, the basket volatility "
    "ratio implied by the readings with the standard-deviation ratio of the fit"
)
BASKET_RATIO_DEFINITION = (
    "implied_by_daily_readings = vol_ratio x sqrt((1 + (n - 1) rho_crisis) / (1 + (n - 1) rho_calm)): crisis over calm volatility of an equal-weight "
    "basket of n stocks that share one volatility and one pairwise correlation in each regime, from the vol_ratio and the mean pairwise "
    "correlations of the daily returns by regime; hmm_std_ratio: crisis over calm standard deviation of the monthly basket returns, a parameter of "
    "the fit that classified the months; difference: the first minus the second"
)


def daily_returns_per_month(prices: pd.DataFrame | pd.Series) -> pd.Series:
    """Number of daily log-returns in each calendar month of the closes (what `classification_bias_check` takes as `days_per_month`)."""
    returns = _daily_log_returns(prices)
    counts = returns.groupby(_months_of(returns.index)).size().astype(int)
    counts.index.name = "month"
    counts.name = "n_daily_returns"
    return counts


def _implied_basket_ratio(vol_ratio: float, rho_calm: float, rho_crisis: float, n_stocks: int) -> float:
    """Crisis over calm volatility of an equal-weight basket of n stocks sharing one volatility and one pairwise correlation per regime.

    The basket variance is sigma^2 (1 + (n - 1) rho) / n, hence vol_ratio x sqrt((1 + (n - 1) rho_crisis) / (1 + (n - 1) rho_calm)).
    """
    calm, crisis = 1.0 + (n_stocks - 1) * rho_calm, 1.0 + (n_stocks - 1) * rho_crisis
    return vol_ratio * math.sqrt(crisis / calm) if calm > 0.0 and crisis >= 0.0 else float("nan")


def basket_ratio_check(fit: HmmFit, statistics: dict) -> dict:
    """Two readings of how much more the equal-weight basket moves in a crisis than in calm months.

    `implied_by_daily_readings` comes from the daily regime readings, `hmm_std_ratio` from the monthly fit without
    classifying any month; for stocks that share one vol and one correlation per regime, with independent daily returns,
    both estimate the same number. `difference` is the first minus the second."""
    if not isinstance(fit, HmmFit):
        raise TypeError(f"fit must be an HmmFit (the result of fit_two_state_hmm), got {type(fit).__name__}")
    n_stocks = len(statistics["names"])
    vol_ratio = statistics["vol_ratio"]
    rho_calm, rho_crisis = (0.0, 0.0) if n_stocks == 1 else (statistics["calm"]["mean_pairwise_correlation"], statistics["crisis"]["mean_pairwise_correlation"])
    if vol_ratio is None or rho_calm is None or rho_crisis is None:
        raise ValueError("the statistics hold no vol_ratio or no mean pairwise correlation in a regime: there is no basket ratio to imply")
    implied = _implied_basket_ratio(float(vol_ratio), float(rho_calm), float(rho_crisis), n_stocks)
    return {
        "implied_by_daily_readings": _number(implied),
        "hmm_std_ratio": _number(fit.std_ratio),
        "difference": _number(implied - fit.std_ratio),
        "n_stocks": n_stocks,
        "definition": BASKET_RATIO_DEFINITION,
    }


class _DailyRegimeModel(NamedTuple):
    names: list[str]
    p01: float
    p11: float
    crisis_share: float
    drift: np.ndarray  # (2,)
    root: np.ndarray  # (2, n_stocks, n_stocks) symmetric square roots of the daily covariance matrices
    vol_ratio: float
    rho: np.ndarray


def _daily_regime_model(fit: HmmFit, statistics: dict) -> _DailyRegimeModel:
    """Chain of `fit` and, per regime, daily Gaussian returns with the volatilities and correlations of `statistics`.

    Daily covariance of a regime: correlations x products of volatilities / TRADING_DAYS; daily drift of every stock:
    the monthly mean of the state x MONTHS_PER_YEAR / TRADING_DAYS.
    """
    names = [str(name) for name in statistics["names"]]
    n_stocks = len(names)
    if n_stocks < 2:
        raise ValueError("the readings hold one stock: there is no correlation gap to check")
    means, share = np.asarray(fit.means, dtype=float), fit.crisis_share
    if not (np.isfinite(means).all() and 0.0 <= fit.p01 <= 1.0 and 0.0 <= fit.p11 <= 1.0 and 0.0 < share < 1.0):
        raise ValueError(f"the fit needs finite state means and a chain that visits both states (stationary crisis share {share}): there are no two regimes to simulate")
    vols, roots = [], []
    rho = np.empty(2)
    for k, state in enumerate(STATES):
        block = statistics[state]
        vol = np.array([block["vols"][name] for name in names], dtype=float)
        corr = np.array(block["correlation"], dtype=float)  # None (a correlation that does not exist) becomes NaN
        if corr.shape != (n_stocks, n_stocks) or not (np.isfinite(vol).all() and (vol > 0.0).all() and np.isfinite(corr).all()):
            raise ValueError(f"the {state} readings need a positive volatility per stock and a full correlation matrix of the {n_stocks} stocks")
        covariance = 0.5 * (corr + corr.T) * np.outer(vol, vol) / TRADING_DAYS
        eigenvalues, vectors = np.linalg.eigh(covariance)
        if eigenvalues.min() < -COVARIANCE_TOL * eigenvalues.max():
            raise ValueError(f"the {state} correlation matrix is not one (an eigenvalue of the covariance is negative)")
        roots.append((vectors * np.sqrt(np.clip(eigenvalues, 0.0, None))) @ vectors.T)  # the symmetric square root: unique
        vols.append(vol)
        rho[k] = _mean_pairwise(corr)
    return _DailyRegimeModel(
        names=names,
        p01=fit.p01,
        p11=fit.p11,
        crisis_share=share,
        drift=means * MONTHS_PER_YEAR / TRADING_DAYS,
        root=np.array(roots),
        vol_ratio=float(vols[1].mean() / vols[0].mean()),
        rho=rho,
    )


def _simulated_history(model: _DailyRegimeModel, month_of_day: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """One history of the model: closes (1 + n_days, n_stocks) and the crisis flag of each month.

    `month_of_day`: month position of each daily return, non-decreasing from zero. The generator gives the monthly
    chain uniforms (the first month from the stationary share), then the daily normals.
    """
    flags = _chain_states(rng.random(int(month_of_day[-1]) + 1).tolist(), model.p01, model.p11, model.crisis_share)
    in_crisis = flags[month_of_day]
    normals = rng.standard_normal((len(month_of_day), len(model.names)))
    moves = np.where(in_crisis[:, None], model.drift[1] + normals @ model.root[1], model.drift[0] + normals @ model.root[0])
    closes = SIMULATED_FIRST_CLOSE * np.exp(np.vstack([np.zeros(len(model.names)), np.cumsum(moves, axis=0)]))
    return closes, flags


def _reading_summary(values: Sequence[float]) -> dict:
    """{mean, mean_stderr, std, q05, ..., q95} of one reading over the histories used.

    A non-finite value leaves the whole block undefined instead of being dropped.
    """
    array = np.asarray(values, dtype=float)
    block = _moments(array if np.isfinite(array).all() else array[:0])
    std = block.pop("std")
    stderr = None if std is None else _number(std / math.sqrt(len(array)))
    return {"mean": block.pop("mean"), "mean_stderr": stderr, "std": std, **block}


def classification_bias_check(fit: HmmFit, statistics: dict, days_per_month: Sequence[int], n_histories: int, seed: int) -> dict:
    """Readings of `vol_ratio` and `rho_gap` on histories simulated from the fitted regime model, where the true values are known.

    A month put in the wrong class mixes the two groups. Each history has independent Gaussian daily returns and goes
    through the same steps as the real data; `mean` minus the input is the bias of the reading under the fitted model."""
    if not isinstance(fit, HmmFit):
        raise TypeError(f"fit must be an HmmFit (the result of fit_two_state_hmm), got {type(fit).__name__}")
    histories, seed = operator.index(n_histories), operator.index(seed)
    if histories < MIN_BOOTSTRAP_DRAWS:
        raise ValueError(f"n_histories must be at least {MIN_BOOTSTRAP_DRAWS} (a standard error needs two histories), got {n_histories}")
    if seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed}")
    counts = np.array([operator.index(count) for count in days_per_month], dtype=np.intp)
    n_months, n_days = len(counts), int(counts.sum())
    if n_months < MIN_OBSERVATIONS:
        raise ValueError(f"days_per_month holds {n_months} months: fit_two_state_hmm needs at least {MIN_OBSERVATIONS}")
    if counts.min() < 1 or counts.max() > MAX_DAYS_PER_MONTH:
        raise ValueError(f"every month of days_per_month needs between 1 and {MAX_DAYS_PER_MONTH} daily returns, got from {counts.min()} to {counts.max()}")
    model = _daily_regime_model(fit, statistics)
    n_stocks = len(model.names)

    # the returns of a month are laid on its first days; one close on the eve of the first month
    months = pd.period_range(SIMULATED_FIRST_MONTH, periods=n_months, freq="M")
    month_of_day = np.repeat(np.arange(n_months), counts)
    day_in_month = np.concatenate([np.arange(count) for count in counts])
    first_days = months.to_timestamp()
    return_dates = first_days[month_of_day] + pd.to_timedelta(day_in_month, unit="D")
    dates = pd.DatetimeIndex([first_days[0] - pd.Timedelta(days=1)]).append(return_dates)

    names = ("vol_ratio", "rho_gap", "right", "implied", "std_ratio")
    readings: dict[str, list[float]] = {name: [] for name in names}
    control: dict[str, list[float]] = {"vol_ratio": [], "rho_gap": []}
    left_out = dict.fromkeys(CLASSIFICATION_EXCLUSIONS, 0)
    for child in np.random.SeedSequence(seed).spawn(histories):
        closes, flags = _simulated_history(model, month_of_day, np.random.default_rng(child))
        prices = pd.DataFrame(closes, index=dates, columns=model.names)
        refit = fit_two_state_hmm(monthly_basket_returns(prices))
        crisis = classify_months(refit)
        reason = _exclusion(refit)
        if reason is None:
            crisis_days = int(counts[crisis.to_numpy()].sum())
            if min(crisis_days, n_days - crisis_days) < MIN_REGIME_RETURNS:
                reason = "n_regime_too_short"
        if reason is not None:
            left_out[reason] += 1
            continue
        read = regime_statistics(prices, crisis)
        vol_ratio, rho_gap = read["vol_ratio"], read["rho_gap"]
        rho_calm, rho_crisis = read["calm"]["mean_pairwise_correlation"], read["crisis"]["mean_pairwise_correlation"]
        undefined = vol_ratio is None or rho_gap is None  # a stock that does not move in a regime: not a Gaussian draw
        readings["vol_ratio"].append(float("nan") if vol_ratio is None else vol_ratio)
        readings["rho_gap"].append(float("nan") if rho_gap is None else rho_gap)
        readings["right"].append(float((crisis.to_numpy() == flags).mean()))
        readings["implied"].append(float("nan") if undefined else _implied_basket_ratio(vol_ratio, rho_calm, rho_crisis, n_stocks))
        readings["std_ratio"].append(refit.std_ratio)
        true_crisis_days = int(counts[flags].sum())
        if min(true_crisis_days, n_days - true_crisis_days) >= MIN_REGIME_RETURNS:
            true = regime_statistics(prices, pd.Series(flags, index=months))
            control["vol_ratio"].append(float("nan") if true["vol_ratio"] is None else true["vol_ratio"])
            control["rho_gap"].append(float("nan") if true["rho_gap"] is None else true["rho_gap"])
    return {
        "method": CLASSIFICATION_BIAS_METHOD,
        "seed": seed,
        "n_histories": histories,
        "n_used": len(readings["vol_ratio"]),
        **left_out,
        "calendar": {"n_months": n_months, "n_daily_returns": n_days},
        "names": model.names,
        "chain": {"p01": model.p01, "p11": model.p11, "crisis_share": model.crisis_share},
        "inputs": {"vol_ratio": model.vol_ratio, "rho_gap": float(model.rho[1] - model.rho[0])},
        "vol_ratio": _reading_summary(readings["vol_ratio"]),
        "rho_gap": _reading_summary(readings["rho_gap"]),
        "months_classified_right": _reading_summary(readings["right"]),
        "true_regimes": {"n_used": len(control["vol_ratio"]), "vol_ratio": _reading_summary(control["vol_ratio"]), "rho_gap": _reading_summary(control["rho_gap"])},
        "basket_ratio": {
            "input": _number(_implied_basket_ratio(model.vol_ratio, float(model.rho[0]), float(model.rho[1]), n_stocks)),
            "implied_by_readings": _reading_summary(readings["implied"]),
            "hmm_std_ratio": _reading_summary(readings["std_ratio"]),
        },
    }
