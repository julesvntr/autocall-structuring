"""Real-data anchors of the surrogate's teachers: what ties each model beyond Black-Scholes to data of the repository.

    uv run python scripts/run_teacher_anchors.py [--date YYYY-MM-DD]     # full run
    uv run python scripts/run_teacher_anchors.py --quick --output DIR    # smoke run, writes only under DIR

Writes results/metrics/teacher_anchors.json and results/figures/teachers_smile_fit.png (DIR/metrics and DIR/figures
with --output; a --quick run without --output writes to a temporary directory, never over the published file).
Run by hand, not part of the refresh; scripts/train_teachers.py reads its output.

Blocks of the metrics file:
- eurex_fit: flat Black-Scholes volatility, Merton and Bates fitted to the Eurex quotes the Heston fit selects; the Heston
  parameters are re-read from results/metrics/model_risk.json. Implied-vol RMSE in vol points overall, by log-moneyness
  bucket and by expiry; the recomputed Heston RMSE is compared with the published one; parameters on a bound are listed.
- cev_anchor: elasticity beta and local volatility at the forward of the single-asset cev teacher such that its five-year
  at-the-money implied volatility and 90-110 skew match the calibrated surface (calibration.json). Monte Carlo on common
  random numbers, a safeguarded secant in each unknown. The anchored smile is set against the surface from 40 % to 120 %
  of the forward where the surface is quoted at that maturity, with the shares of path-steps outside the window and at
  the cap of the local volatility.
- regimes: two-state hidden Markov model of the monthly returns of the basket of autocall.analysis.config.BASKET, its
  crisis spells, volatilities and correlations by regime, a parametric bootstrap (bootstrap), the regime readings on
  histories simulated from the model (classification_check) and the two readings of the basket volatility ratio
  (basket_ratio_check). The run stops before writing when the fit did not converge, has a state on its floor or never
  leaves a state. tail_statistics: tail events of the same closes.
- model_parameters, anchors: the parameters above as ModelParameters and the block of `build_anchors`: the feature row of
  every teacher on every comparison scenario under the two matching rules (anchors.scenarios: equal average variance;
  anchors.scenarios_atm: equal at-the-money volatility), each with its level and measured smile. The realised correlation
  of every teacher is that of the scenario, in closed form except for cev, whose shock correlation is solved like its
  level (correlation_solve, null for a closed form).
- domain_check, rule_breaches, anchors_on_hard_limits: under each rule, the anchors outside the domain of their teacher,
  those whose rule could not be met, and the columns on a hard limit (reported, never moved).

Conventions: volatilities and rates as fractions per year unless a key says vol_points (hundredths); k = ln(K / F) with
F the forward of the expiry; a Monte Carlo number has its standard error in a sibling key ending in _stderr (_se inside
the block of `build_anchors`); durations are under timings_seconds; the assumptions are in the key `assumptions`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import MaxNLocator

from autocall.analysis.config import BASKET
from autocall.analysis.regimes import (
    CRISIS_THRESHOLD,
    MIN_BOOTSTRAP_DRAWS,
    basket_ratio_check,
    bootstrap_two_state_hmm,
    classification_bias_check,
    classify_months,
    crisis_spells,
    daily_returns_per_month,
    fit_two_state_hmm,
    monthly_basket_returns,
    regime_statistics,
    tail_statistics,
)
from autocall.analysis.sensitivity import cut_at
from autocall.backtest.history import BASKET_PROCESSED_FILE, load_basket_history
from autocall.market import load_market
from autocall.market.heston import T_MAX_CALIBRATION, T_MIN_CALIBRATION, HestonParams
from autocall.market.heston import implied_vols as heston_implied_vols
from autocall.market.implied import black76_vega, implied_vol
from autocall.market.jumps import (
    BOUND_TOLERANCE,
    MODEL_KINDS,
    MONEYNESS_BUCKETS,
    MONEYNESS_EDGES,
    bates_implied_vols,
    bucket_rmse,
    calibrate_bates,
    calibrate_merton,
    default_bates_starts,
    default_merton_starts,
    flat_vol_fit,
    merton_implied_vols,
    model_implied_vols,
)
from autocall.plotting import GREEN, GREY, INDIGO, INK, ROSE, TWO_COL, plt
from autocall.results import METRICS, figure_path, file_sha256, save_metrics
from autocall.surrogate.data import N_ASSETS
from autocall.surrogate.teachers import cev, get_teacher
from autocall.surrogate.teachers.anchors import (
    ANCHOR_PATHS,
    ANCHOR_SEED,
    ANCHORS_KEY,
    BASE_POINT,
    QUICK_ANCHOR_PATHS,
    RULE_NAMES,
    SCENARIO_KEYS,
    ModelParameters,
    anchors_from_metrics,
    build_anchors,
)

GENERATED_BY = "scripts/run_teacher_anchors.py"
SECTION = "teacher_anchors"
FIGURE_NAME = "teachers_smile_fit.png"
MODEL_RISK_FILE = "model_risk.json"  # source of the Heston parameters
CALIBRATION_FILE = "calibration.json"  # publishes the skew the cev anchor targets

# The recomputed Heston RMSE reproduces the published one when they differ by at most this, in vol points.
HESTON_RMSE_TOLERANCE = 1e-9

# CEV anchor. Targets: the smile of the calibrated surface at CEV_MATURITY, at the money and across SKEW_MONEYNESS.
CEV_TEACHER = cev.TEACHER
CEV_STEPS_PER_YEAR = int(CEV_TEACHER.scheme["steps_per_year"])
CEV_MATURITY = 5  # years: maturity of the reference note and of the base scenario
SKEW_MONEYNESS = (0.90, 1.10)  # strikes K / F of the 90-110 skew
SKEW_DEFINITION = "sigma(K = 0.9 F(T)) - sigma(K = 1.1 F(T)) in vol points, forward moneyness"
# strikes K / F at which the anchored smile is compared with the surface, down to the lowest protection barrier of the teachers' domain
CEV_SMILE_MONEYNESS = (0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20)
CEV_VOL_TOLERANCE = 1e-7  # solver tolerance on the at-the-money vol and the skew (a fraction: 1e-5 vol point)
CEV_BETA_SEARCH = (-5.0, 1.0)  # search interval of the elasticity: from a skew far steeper than an index surface up to Black-Scholes
CEV_BETA_STEP = 0.1
CEV_SIGMA_STEP = 0.01  # relative
CEV_JACOBIAN_STEPS = {"sigma": 1e-3, "beta": 5e-2}  # central differences for the standard errors of (sigma, beta)
SOLVER_MAX_EVALUATIONS = 60
QUOTED_RANGE_RULE = (
    "a log-moneyness is quoted at the maturity when it lies within the quoted range, lowest to highest quoted strike, of both listed expiries that "
    "bracket the maturity (the last one at or before it and the first one at or after it; one expiry when the maturity is itself listed); a "
    "maturity before the first listed expiry or after the last one is not quoted at all"
)

if not {SKEW_MONEYNESS[0], 1.0, SKEW_MONEYNESS[1]} <= set(CEV_SMILE_MONEYNESS):
    raise ValueError("CEV_SMILE_MONEYNESS must hold the at-the-money strike and the two strikes of SKEW_MONEYNESS: the anchored smile is read on it")

# Seeds, all recorded in settings.seeds. cev_solve: the normals of the cev solve; cev_check: an independent check of it;
# regime_bootstrap and regime_classification: the simulated histories of the two regime checks (different seeds, so no shared chain);
# anchors: the seed of `build_anchors`, from which teacher number i draws at seed + i.
SEEDS = {"cev_solve": 20261118, "cev_check": 20261119, "regime_bootstrap": 20261118, "regime_classification": 20261119, "anchors": ANCHOR_SEED}

# Regime checks of a full run: each of the two stages takes about a minute.
BOOTSTRAP_DRAWS = 400
CLASSIFICATION_HISTORIES = 300
QUICK_CLASSIFICATION_HISTORIES = 4  # the structure of the block, no usable statistic
# Anchors of a quick run: fewer paths per evaluation than QUICK_ANCHOR_PATHS, to keep the smoke run short. The levels are too rough to be quoted.
SMOKE_ANCHOR_PATHS = 4_000
if not SMOKE_ANCHOR_PATHS <= QUICK_ANCHOR_PATHS:
    raise ValueError("SMOKE_ANCHOR_PATHS is meant to be at most the quick size of the anchors module")

# Figure: one panel per expiry, the one nearest to each of these maturities among those quoted into the deep left wing.
FIGURE_EXPIRY_TARGETS = (1.0, 3.0, 5.0)  # years
FIGURE_GRID_POINTS = 201
FIGURE_X_TICKS = 6

# the flat volatility is the reference line, dashed in ink
MODEL_STYLES = {"bs_flat": {"color": INK, "linestyle": "--"}, "merton": {"color": INDIGO}, "heston": {"color": ROSE}, "bates": {"color": GREEN}}
MODEL_LABELS = {"bs_flat": "BS flat vol", "merton": "Merton", "heston": "Heston", "bates": "Bates"}

T_START = time.perf_counter()


@dataclass(frozen=True)
class RunConfig:
    """Sizes of a run: what differs between the full and the quick mode."""

    merton_starts: int | None = None  # number of default starts used, in their order; None: all of them
    bates_starts: int | None = None
    cev_paths: int = 1_000_000  # antithetic paths per asset of one cev smile (three independent assets per simulation)
    anchor_paths: int = ANCHOR_PATHS  # antithetic paths per evaluation of `build_anchors`
    bootstrap_draws: int = BOOTSTRAP_DRAWS
    classification_histories: int = CLASSIFICATION_HISTORIES


QUICK = RunConfig(
    merton_starts=1,
    bates_starts=1,
    cev_paths=20_000,
    anchor_paths=SMOKE_ANCHOR_PATHS,
    bootstrap_draws=MIN_BOOTSTRAP_DRAWS,
    classification_histories=QUICK_CLASSIFICATION_HISTORIES,
)


class Outputs:
    """Repository locations by default; everything under `root` when one is given."""

    def __init__(self, root: Path | None):
        self.root = root

    def figure(self, name: str) -> Path:
        if self.root is None:
            return figure_path(name)
        (self.root / "figures").mkdir(parents=True, exist_ok=True)
        return self.root / "figures" / name

    def metrics(self, data: dict, inputs: dict[str, str]) -> Path:
        if self.root is None:
            return save_metrics(SECTION, data, inputs=inputs)
        path = self.root / "metrics" / f"{SECTION}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return path


def output_root(quick: bool, output: Path | None) -> Path | None:
    """Where a run writes: `output` when given, else None (the repository) for a full run and a temporary directory for a quick one."""
    if output is None and quick:
        return Path(tempfile.mkdtemp(prefix="teacher_anchors_quick_"))
    return output


def log(message: str) -> None:
    print(f"[{time.perf_counter() - T_START:6.1f}s] {message}", flush=True)


def _py(o):
    """JSON-safe copy: numpy scalars and arrays to Python, tuples to lists, non-finite floats to None."""
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_py(v) for v in o.tolist()]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


# Eurex fits


def read_heston_fit(metrics_dir: Path = METRICS) -> dict:
    """The `heston` block of model_risk.json with the valuation date of the file; SystemExit when it cannot be read."""
    path = Path(metrics_dir) / MODEL_RISK_FILE
    hint = "run `uv run python scripts/run_model_risk.py` first: the Heston parameters are re-read from that file, not refitted here"
    if not path.is_file():
        raise SystemExit(f"{path} is absent; {hint}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        block = doc["heston"]
        HestonParams(**block["params"])  # raises on a missing, unknown or invalid parameter
        return {
            "params": dict(block["params"]),
            "rmse_vol_points": float(block["rmse_vol_points"]),
            "n_quotes": int(block["n_quotes"]),
            "expiry_range_years": [float(t) for t in block["expiry_range_years"]],
            "valuation_date": str(doc["valuation_date"]),
            "path": path,
        }
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise SystemExit(f"{path} holds no usable Heston fit ({type(err).__name__}: {err}); {hint}") from None


def fit_errors(kind: str, params, quotes) -> tuple[dict, object]:
    """Implied-vol errors of one model on the selected quotes, in vol points: overall, by moneyness bucket, by expiry.

    Returns the block and the `ModelSmile` behind it. The selection is the one of the calibrations: out-of-the-money
    quotes with expiry in [T_MIN_CALIBRATION, T_MAX_CALIBRATION].
    """
    smile = model_implied_vols(kind, params, quotes, T_MIN_CALIBRATION, T_MAX_CALIBRATION)
    table = bucket_rmse(smile.model_iv, smile.T, smile.k, smile.iv)
    block = {"rmse_vol_points": table["overall"]["rmse_vol_points"], "n_quotes": table["overall"]["n_quotes"], "overall": table["overall"], "by_moneyness": table["buckets"], "per_expiry": table["per_expiry"]}
    return block, smile


def heston_reproduction(errors: dict, heston_doc: dict, valuation_date: str) -> dict:
    """Does the Heston RMSE recomputed here (`errors`, of `fit_errors`) reproduce the one model_risk.json published?

    within_tolerance: the two differ by at most HESTON_RMSE_TOLERANCE vol points. The `same_*` flags say whether the
    published fit used the same valuation date, number of quotes and expiry window; if not, no reproduction is expected.
    """
    difference = errors["rmse_vol_points"] - heston_doc["rmse_vol_points"]
    return {
        "recomputed_rmse_vol_points": errors["rmse_vol_points"],
        "model_risk_rmse_vol_points": heston_doc["rmse_vol_points"],
        "difference_vol_points": difference,
        "tolerance_vol_points": HESTON_RMSE_TOLERANCE,
        "within_tolerance": bool(abs(difference) <= HESTON_RMSE_TOLERANCE),
        "model_risk_valuation_date": heston_doc["valuation_date"],
        "same_valuation_date": heston_doc["valuation_date"] == valuation_date,
        "model_risk_n_quotes": heston_doc["n_quotes"],
        "same_n_quotes": heston_doc["n_quotes"] == errors["n_quotes"],
        "model_risk_expiry_range_years": heston_doc["expiry_range_years"],
        "same_expiry_window": heston_doc["expiry_range_years"] == [T_MIN_CALIBRATION, T_MAX_CALIBRATION],
    }


def eurex_fit(quotes, heston_doc: dict, valuation_date: str, cfg: RunConfig) -> tuple[dict, dict, dict]:
    """The four fits of the selected Eurex quotes -> (block, {kind: fitted parameters}, seconds per fit)."""
    seconds: dict[str, float] = {}
    fitted: dict[str, object] = {}
    blocks: dict[str, dict] = {}

    t = time.perf_counter()
    flat = flat_vol_fit(quotes, T_MIN_CALIBRATION, T_MAX_CALIBRATION)
    seconds["flat_fit"] = time.perf_counter() - t
    errors, smile = fit_errors("bs_flat", flat, quotes)
    fitted["bs_flat"] = flat.sigma
    blocks["bs_flat"] = {"params": {"sigma": flat.sigma}, **errors, "calibration": flat.to_dict(), "source": "autocall.market.jumps.flat_vol_fit on the selected quotes"}
    log(f"flat volatility {flat.sigma:.4f}: RMSE {errors['rmse_vol_points']:.3f} vol points on {errors['n_quotes']} quotes")

    t = time.perf_counter()
    merton = calibrate_merton(quotes, T_MIN_CALIBRATION, T_MAX_CALIBRATION, starts=default_merton_starts(quotes, T_MIN_CALIBRATION, T_MAX_CALIBRATION)[: cfg.merton_starts])
    seconds["merton_fit"] = time.perf_counter() - t
    errors, _ = fit_errors("merton", merton.params, quotes)
    fitted["merton"] = merton.params
    blocks["merton"] = {"params": merton.params.to_dict(), **errors, "calibration": merton.to_dict(), "source": "autocall.market.jumps.calibrate_merton on the selected quotes"}
    log(f"Merton fit in {seconds['merton_fit']:.1f}s: {merton.params}, RMSE {errors['rmse_vol_points']:.3f} vol points, at bounds {merton.at_bounds}")

    t = time.perf_counter()
    heston = HestonParams(**heston_doc["params"])
    errors, _ = fit_errors("heston", heston, quotes)
    seconds["heston_errors"] = time.perf_counter() - t
    reproduces = heston_reproduction(errors, heston_doc, valuation_date)
    fitted["heston"] = heston
    blocks["heston"] = {
        "params": heston.to_dict(),
        "normalised_xi": heston.normalised_xi,
        "feller_ratio": heston.feller_ratio,
        **errors,
        "reproduces_model_risk": reproduces,
        "source": f"results/metrics/{MODEL_RISK_FILE}: heston.params, re-read (not refitted); the errors are recomputed here",
    }
    log(f"Heston (re-read): RMSE {errors['rmse_vol_points']:.3f} vol points, difference to {MODEL_RISK_FILE} {reproduces['difference_vol_points']:+.2e}, reproduces {reproduces['within_tolerance']}")
    if not reproduces["within_tolerance"]:
        log(f"WARNING: the Heston parameters of {MODEL_RISK_FILE} (valuation date {heston_doc['valuation_date']}) do not reproduce their published RMSE on the quotes of {valuation_date}")

    t = time.perf_counter()
    bates = calibrate_bates(quotes, T_MIN_CALIBRATION, T_MAX_CALIBRATION, starts=default_bates_starts(quotes, T_MIN_CALIBRATION, T_MAX_CALIBRATION)[: cfg.bates_starts])
    seconds["bates_fit"] = time.perf_counter() - t
    errors, _ = fit_errors("bates", bates.params, quotes)
    fitted["bates"] = bates.params
    blocks["bates"] = {"params": bates.params.to_dict(), **errors, "calibration": bates.to_dict(), "source": "autocall.market.jumps.calibrate_bates on the selected quotes"}
    log(f"Bates fit in {seconds['bates_fit']:.1f}s: {bates.params}, RMSE {errors['rmse_vol_points']:.3f} vol points, at bounds {bates.at_bounds}")
    for kind, calibration in (("bs_flat", flat), ("merton", merton), ("bates", bates)):
        if not calibration.success:
            log(f"WARNING: the least squares of {kind} did not converge ({calibration.message}); its parameters are recorded as they are")
    for name in MONEYNESS_BUCKETS:
        log(f"RMSE in the {name} bucket (vol points): " + ", ".join(f"{kind} {row['rmse_vol_points']:.2f}" for kind in MODEL_KINDS for row in blocks[kind]["by_moneyness"] if row["name"] == name and row["rmse_vol_points"] is not None))

    expiries = np.unique(smile.T)
    block = {
        "models": list(MODEL_KINDS),
        "quotes": {
            "selection": "out-of-the-money quotes of the snapshot with expiry in expiry_window_years, the selection of autocall.market.heston.calibrate_heston",
            "expiry_window_years": [T_MIN_CALIBRATION, T_MAX_CALIBRATION],
            "n_quotes": int(smile.k.size),
            "n_expiries": int(expiries.size),
            "first_expiry_years": float(expiries[0]),
            "last_expiry_years": float(expiries[-1]),
            "min_log_moneyness": float(smile.k.min()),
            "max_log_moneyness": float(smile.k.max()),
        },
        "moneyness_edges": list(MONEYNESS_EDGES),
        "moneyness_buckets": list(MONEYNESS_BUCKETS),
        "moneyness_definition": "k = ln(K / F), F the forward of the expiry; bucket j holds the quotes with edges[j-1] <= k < edges[j], the first one k < edges[0], the last one k >= edges[-1]",
        "error_definition": "model minus market Black-76 implied volatility, in vol points; RMSE over the quotes whose model price inverts (n_no_implied_vol counts the others)",
        "rmse_vol_points": {kind: {"overall": blocks[kind]["rmse_vol_points"], **{row["name"]: row["rmse_vol_points"] for row in blocks[kind]["by_moneyness"]}} for kind in MODEL_KINDS},
        **blocks,
    }
    return block, fitted, seconds


# CEV anchor


def safeguarded_secant(f: Callable[[float], float], x0: float, x1: float, lo: float, hi: float, tol: float, max_evaluations: int = SOLVER_MAX_EVALUATIONS) -> tuple[float, float, list[tuple[float, float]]]:
    """A point x of [lo, hi] with |f(x)| <= tol: secant steps from x0, x1 clipped to [lo, hi], then Illinois false position once bracketed.

    Returns (x, f(x), every (x, f(x)) computed in order). ValueError when f is not finite, when the secant hits a bound
    without a sign change, or after max_evaluations."""
    if not (lo <= x0 <= hi and lo <= x1 <= hi) or x0 == x1:
        raise ValueError(f"the starting points must be distinct and inside [{lo:g}, {hi:g}], got {x0:g} and {x1:g}")
    evaluations: list[tuple[float, float]] = []

    def value(x: float) -> float:
        if len(evaluations) >= max_evaluations:
            raise ValueError(f"no root within {max_evaluations} evaluations (last points: {evaluations[-2:]})")
        fx = float(f(x))
        if not math.isfinite(fx):
            raise ValueError(f"the function is not finite at {x:g}")
        evaluations.append((float(x), fx))
        return fx

    a, fa = float(x0), value(x0)
    if abs(fa) <= tol:
        return a, fa, evaluations
    b, fb = float(x1), value(x1)
    while abs(fb) > tol and fa * fb > 0.0:  # one sign so far: secant, clipped to the interval
        if fb == fa:
            raise ValueError(f"the function has the same value at {a:g} and {b:g}: no secant step")
        c = min(max(b - fb * (b - a) / (fb - fa), lo), hi)
        if c in (a, b):
            raise ValueError(f"no sign change found in [{lo:g}, {hi:g}]: the function is {fb:.3g} at {b:g}")
        a, fa = b, fb
        b, fb = c, value(c)
    if abs(fb) <= tol:
        return b, fb, evaluations
    side = 0  # the end the last step replaced: +1 for b, -1 for a
    while True:  # fa fb < 0: the root is between a and b (`value` ends the loop when the evaluations are spent)
        c = (fa * b - fb * a) / (fa - fb)
        fc = value(c)
        if abs(fc) <= tol:
            return float(c), fc, evaluations
        if fc * fb > 0.0:  # c replaces b; a is kept, its value halved when kept twice in a row
            b, fb = c, fc
            if side == 1:
                fa *= 0.5
            side = 1
        else:  # c replaces a; b is kept
            a, fa = c, fc
            if side == -1:
                fb *= 0.5
            side = -1


def cev_row(sigma: float, beta: float) -> np.ndarray:
    """(1, 7) row of the cev teacher for the single-asset law: rho = 0, rate = 0, div = 0, maturity CEV_MATURITY.

    With rho = 0 the three assets are independent copies of one asset, and with rate and dividend yield at zero the
    performance is S_T / F_T itself. The barrier plays no part in the sampler.
    """
    return CEV_TEACHER.rows(sigma=sigma, rho=0.0, rate=0.0, div=0.0, barrier=BASE_POINT["barrier"], beta=beta, maturity=CEV_MATURITY)


def cev_implied_vols(sigma: float, beta: float, k, n_paths: int, seed: int, with_covariance: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
    """Black-76 implied vols of the single-asset cev teacher at k = ln(K / F), maturity CEV_MATURITY, by Monte Carlo.

    Same seed and n_paths: same normals for every (sigma, beta). Price at k: out-of-the-money payoff per unit of forward over
    the 3 n_paths / 2 antithetic pairs. Returns (iv (m,), cov (m, m)), cov by the delta method or None; NaN where no vol."""
    k = np.atleast_1d(np.asarray(k, dtype=float))
    generator = torch.Generator().manual_seed(seed)
    x = torch.as_tensor(cev_row(sigma, beta), dtype=torch.float64)
    perf = cev.sample_assets(x, CEV_MATURITY, n_paths, generator, steps_per_year=CEV_STEPS_PER_YEAR)[:, 0, :, -1].numpy()  # (3, n_paths): S_T / F_T
    half = n_paths // 2
    level = perf.reshape(N_ASSETS, 2, half)
    strikes, is_call = np.exp(k), k >= 0.0
    pairs = np.empty((N_ASSETS * half, k.size))  # pair averages of the payoffs: independent rows
    for j, (strike, call) in enumerate(zip(strikes, is_call)):
        payoff = np.maximum(level - strike, 0.0) if call else np.maximum(strike - level, 0.0)
        pairs[:, j] = payoff.mean(axis=1).ravel()
    price = np.array([pairs[:, j].mean() for j in range(k.size)])
    iv = implied_vol(price, 1.0, strikes, float(CEV_MATURITY), 1.0, is_call)
    if not with_covariance:
        return iv, None
    influence = (pairs - price) / black76_vega(1.0, strikes, float(CEV_MATURITY), iv, 1.0)
    n = influence.shape[0]
    return iv, influence.T @ influence / (n * (n - 1))


def atm_and_skew(iv: np.ndarray, cov: np.ndarray | None, i_put: int, i_atm: int, i_call: int) -> dict:
    """{"atm_vol": iv[i_atm], "skew": iv[i_put] - iv[i_call]} from the implied vols iv (m,), fractions (sign as in SKEW_DEFINITION).

    With cov (m, m): atm_var, skew_var = Var(put) + Var(call) - 2 Cov(put, call), atm_skew_cov = Cov(atm, put) - Cov(atm, call)."""
    out = {"atm_vol": float(iv[i_atm]), "skew": float(iv[i_put] - iv[i_call])}
    if cov is not None:
        var_skew = cov[i_put, i_put] + cov[i_call, i_call] - 2.0 * cov[i_put, i_call]
        out.update(atm_var=float(cov[i_atm, i_atm]), skew_var=float(var_skew), atm_skew_cov=float(cov[i_atm, i_put] - cov[i_atm, i_call]))
    return out


def quoted_range(quotes, maturity: float) -> dict:
    """Log-moneyness range quoted at `maturity` (years): the intersection of the ranges of the two listed expiries around it.

    The surface interpolates in time, so it rests on quotes only where both expiries hold some. Not bracketed, or ranges
    that do not meet: min and max are None. min_moneyness and max_moneyness give the same range as K / F."""
    expiry, k = np.asarray(quotes.T, dtype=float), np.asarray(quotes.k, dtype=float)
    listed = np.unique(expiry)
    before, after = listed[listed <= maturity], listed[listed >= maturity]
    bracket = sorted({float(before[-1]), float(after[0])}) if before.size and after.size else []
    rows = [{"expiry_years": T, "n_quotes": int((expiry == T).sum()), "min_log_moneyness": float(k[expiry == T].min()), "max_log_moneyness": float(k[expiry == T].max())} for T in bracket]
    lo = max((row["min_log_moneyness"] for row in rows), default=None)
    hi = min((row["max_log_moneyness"] for row in rows), default=None)
    if lo is not None and hi is not None and lo > hi:  # the quoted ranges of the two expiries do not meet
        lo = hi = None
    return {
        "rule": QUOTED_RANGE_RULE,
        "maturity_years": float(maturity),
        "bracketed": bool(rows),
        "expiries": rows,
        "min_log_moneyness": lo,
        "max_log_moneyness": hi,
        "min_moneyness": None if lo is None else math.exp(lo),
        "max_moneyness": None if hi is None else math.exp(hi),
    }


def unquoted_reason(k: float, quoted: dict) -> str | None:
    """Why the surface has no quoted volatility at the log-moneyness k for the range `quoted` (of `quoted_range`); None when it has one."""
    lo, hi = quoted["min_log_moneyness"], quoted["max_log_moneyness"]
    years = f"{quoted['maturity_years']:g} years"
    if lo is None or hi is None:
        if not quoted["bracketed"]:
            return f"no listed expiry on each side of {years}: the surface is extrapolated in time there"
        return f"the listed expiries around {years} share no quoted strike"
    if k < lo:
        return f"below the lowest strike quoted at the listed expiries around {years} (k = {k:.3f} against {lo:.3f}): the surface would be extrapolated"
    if k > hi:
        return f"above the highest strike quoted at the listed expiries around {years} (k = {k:.3f} against {hi:.3f}): the surface would be extrapolated"
    return None


def surface_targets(market) -> dict:
    """At-the-money implied vol and SKEW_MONEYNESS skew of the calibrated surface at CEV_MATURITY (fractions)."""

    def vol(k: float) -> float:
        return float(np.asarray(market.surface.implied_vol(k, float(CEV_MATURITY))))

    k_put, k_call = np.log(SKEW_MONEYNESS)
    return {"atm_vol": vol(0.0), "skew": vol(k_put) - vol(k_call)}


def calibration_check(targets: dict, valuation_date: str, metrics_dir: Path = METRICS) -> dict:
    """The targets against what calibration.json published for the same date: its five-year 90-110 skew and at-the-money vol.

    `available` is false when the file is absent, unreadable or of another valuation date.
    """
    path = Path(metrics_dir) / CALIBRATION_FILE
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        published_date = str(doc["valuation_date"])
        skew = float(doc["skew_90_110_vol_points"][f"{CEV_MATURITY}y"])
        atm = float(doc[f"vol_{CEV_MATURITY}y_by_fwd_moneyness"]["100%"])
    except (OSError, ValueError, KeyError, TypeError) as err:
        return {"available": False, "reason": f"{CALIBRATION_FILE}: {type(err).__name__}: {err}"}
    if published_date != valuation_date:
        return {"available": False, "reason": f"{CALIBRATION_FILE} is of {published_date}, not of {valuation_date}"}
    return {
        "available": True,
        "source": f"results/metrics/{CALIBRATION_FILE}: skew_90_110_vol_points.{CEV_MATURITY}y and vol_{CEV_MATURITY}y_by_fwd_moneyness.100%",
        "skew_vol_points": skew,
        "skew_difference_vol_points": 100.0 * targets["skew"] - skew,
        "atm_vol": atm,
        "atm_vol_difference": targets["atm_vol"] - atm,
    }


def solve_cev_anchor(market, n_paths: int) -> dict:
    """The `cev_anchor` block: (sigma, beta) of the single-asset cev teacher matched to the five-year ATM vol and skew of the surface.

    On one set of normals sigma(beta) solves the ATM vol, then beta solves the skew (`safeguarded_secant`); standard errors
    through the Jacobian, by central differences. ValueError when a target strike is not quoted or no beta gives the skew."""
    moneyness = np.array(CEV_SMILE_MONEYNESS)
    k_smile = np.log(moneyness)
    quoted = quoted_range(market.quotes, float(CEV_MATURITY))
    reasons = [unquoted_reason(float(k), quoted) for k in k_smile]
    i_put, i_atm, i_call = (int(np.flatnonzero(np.isclose(moneyness, m))[0]) for m in (SKEW_MONEYNESS[0], 1.0, SKEW_MONEYNESS[1]))
    for i in (i_put, i_atm, i_call):
        if reasons[i] is not None:
            raise ValueError(f"the surface holds no quoted volatility at {moneyness[i]:.0%} of the forward, a strike the anchor targets: {reasons[i]}")
    targets = surface_targets(market)
    k_solve = k_smile[[i_put, i_atm, i_call]]
    seed = SEEDS["cev_solve"]
    simulated: dict[tuple[float, float], np.ndarray] = {}

    def atm_skew(sigma: float, beta: float) -> np.ndarray:
        """(at-the-money vol, skew) of the cev smile on the solve's normals; one simulation per new point."""
        key = (float(sigma), float(beta))
        if key not in simulated:
            found = atm_and_skew(cev_implied_vols(sigma, beta, k_solve, n_paths, seed, with_covariance=False)[0], None, 0, 1, 2)
            simulated[key] = np.array([found["atm_vol"], found["skew"]])
        return simulated[key]

    sigma_lo, sigma_hi = cev.LOCAL_VOL_FLOOR, cev.LOCAL_VOL_CAP
    solved: dict[float, float] = {}  # beta -> sigma that gives the at-the-money target
    start = {"sigma": min(max(targets["atm_vol"], sigma_lo), sigma_hi)}

    def skew_gap(beta: float) -> float:
        first = start["sigma"]
        second = first * (1.0 + CEV_SIGMA_STEP) if first * (1.0 + CEV_SIGMA_STEP) <= sigma_hi else first * (1.0 - CEV_SIGMA_STEP)
        sigma, _, _ = safeguarded_secant(lambda s: atm_skew(s, beta)[0] - targets["atm_vol"], first, second, sigma_lo, sigma_hi, CEV_VOL_TOLERANCE)
        solved[float(beta)] = start["sigma"] = sigma
        return float(atm_skew(sigma, beta)[1]) - targets["skew"]

    # first guess: the smile of a CEV volatility to first order, sigma_imp(k) ~ sigma (1 + (beta - 1) k / 2)
    beta_lo, beta_hi = CEV_BETA_SEARCH
    guess = 1.0 - 2.0 * targets["skew"] / (targets["atm_vol"] * math.log(SKEW_MONEYNESS[1] / SKEW_MONEYNESS[0]))
    beta0 = min(max(guess, beta_lo), beta_hi - CEV_BETA_STEP)
    beta, _, beta_steps = safeguarded_secant(skew_gap, beta0, beta0 + CEV_BETA_STEP, beta_lo, beta_hi, CEV_VOL_TOLERANCE)
    sigma = solved[beta]
    n_solve = len(simulated)

    # Jacobian of (at-the-money vol, skew) in (sigma, beta), rows the two targets
    h_sigma, h_beta = CEV_JACOBIAN_STEPS["sigma"], CEV_JACOBIAN_STEPS["beta"]
    jacobian = np.column_stack([
        (atm_skew(sigma + h_sigma, beta) - atm_skew(sigma - h_sigma, beta)) / (2.0 * h_sigma),
        (atm_skew(sigma, beta + h_beta) - atm_skew(sigma, beta - h_beta)) / (2.0 * h_beta),
    ])

    # the anchored smile, on the solve's normals and on independent ones
    iv, cov = cev_implied_vols(sigma, beta, k_smile, n_paths, seed)
    achieved = atm_and_skew(iv, cov, i_put, i_atm, i_call)
    iv_check, cov_check = cev_implied_vols(sigma, beta, k_solve, n_paths, SEEDS["cev_check"])
    check = atm_and_skew(iv_check, cov_check, 0, 1, 2)
    try:  # Cov(sigma, beta) = J^-1 Cov(atm, skew) J^-T
        inverse = np.linalg.inv(jacobian)
        estimator_cov = np.array([[achieved["atm_var"], achieved["atm_skew_cov"]], [achieved["atm_skew_cov"], achieved["skew_var"]]])
        parameter_cov = inverse @ estimator_cov @ inverse.T
        sigma_stderr, beta_stderr = np.sqrt(np.diag(parameter_cov))
        sigma_beta_correlation = parameter_cov[0, 1] / (sigma_stderr * beta_stderr)
    except np.linalg.LinAlgError:
        sigma_stderr = beta_stderr = sigma_beta_correlation = float("nan")
    stderr = np.sqrt(np.diag(cov))
    row = torch.as_tensor(cev_row(sigma, beta), dtype=torch.float64)
    shares = {  # on the paths of the solve
        name: float(count(row, CEV_MATURITY, n_paths, torch.Generator().manual_seed(seed), steps_per_year=CEV_STEPS_PER_YEAR)[0])
        for name, count in (("window", cev.window_share), ("cap", cev.cap_share))
    }
    domain = CEV_TEACHER.box_dict()

    def smile_row(m: float, k: float, vol: float, vol_stderr: float, reason: str | None) -> dict:
        """One strike of the anchored smile; the surface is read only where it is quoted."""
        surface = float(np.asarray(market.surface.implied_vol(k, float(CEV_MATURITY)))) if reason is None else None
        return {
            "moneyness": float(m),
            "log_moneyness": float(k),
            "model_vol": float(vol),
            "model_vol_stderr": float(vol_stderr),
            "surface_quoted": reason is None,
            "surface_vol": surface,
            "reason": reason,
            "model_minus_surface_vol_points": None if surface is None else 100.0 * (float(vol) - surface),
        }

    def gap_block(found: dict, other: dict | None = None) -> dict:
        """Values of one sample against the targets; with `other`, the standard error of the gap counts both samples."""
        block = {
            "atm_vol": found["atm_vol"],
            "atm_vol_stderr": math.sqrt(found["atm_var"]),
            "atm_vol_minus_target": found["atm_vol"] - targets["atm_vol"],
            "skew_vol_points": 100.0 * found["skew"],
            "skew_vol_points_stderr": 100.0 * math.sqrt(found["skew_var"]),
            "skew_minus_target_vol_points": 100.0 * (found["skew"] - targets["skew"]),
            "atm_skew_correlation": found["atm_skew_cov"] / math.sqrt(found["atm_var"] * found["skew_var"]),
        }
        if other is not None:
            block["atm_vol_minus_target_stderr"] = math.sqrt(found["atm_var"] + other["atm_var"])
            block["skew_minus_target_vol_points_stderr"] = 100.0 * math.sqrt(found["skew_var"] + other["skew_var"])
        return block

    return {
        "maturity_years": CEV_MATURITY,
        "beta": beta,
        "beta_stderr": float(beta_stderr),
        "sigma": sigma,
        "sigma_stderr": float(sigma_stderr),
        "sigma_beta_correlation": float(sigma_beta_correlation),
        "sigma_meaning": "local volatility at the forward (the sigma column of the cev teacher) that goes with beta at the anchor; the scenarios of the comparison take beta only",
        "stderr_meaning": "Monte Carlo error only, delta method: Cov(sigma, beta) = J^-1 Cov(atm, skew) J^-T, J the Jacobian of (at-the-money vol, skew) in (sigma, beta) by central differences on the solve's normals",
        "targets": {
            "source": f"calibrated surface of the snapshot (market.surface.implied_vol) at T = {CEV_MATURITY} years",
            "atm_vol": targets["atm_vol"],
            "skew_vol_points": 100.0 * targets["skew"],
            "skew_moneyness": list(SKEW_MONEYNESS),
            "skew_definition": SKEW_DEFINITION,
            "calibration_json_check": calibration_check(targets, market.valuation_date.isoformat()),
        },
        "achieved": {**gap_block(achieved), "sample": "the normals of the solve (seed cev_solve): the targets are met within the solver tolerance by construction; the standard errors are those of the smile at the anchor"},
        "independent_check": {**gap_block(check, achieved), "seed": SEEDS["cev_check"], "sample": "other normals (seed cev_check), same point; the gap to the target carries the error of both samples"},
        "smile": [smile_row(m, k, v, se, reason) for m, k, v, se, reason in zip(moneyness, k_smile, iv, stderr, reasons)],
        "surface_quoted_range": quoted,
        "jacobian": {"rows": ["atm_vol", "skew"], "columns": ["sigma", "beta"], "values": jacobian, "steps": dict(CEV_JACOBIAN_STEPS)},
        "solver": {
            "method": "nested safeguarded secant on common random numbers: sigma for the at-the-money vol inside, beta for the skew outside",
            "tolerance_vol": CEV_VOL_TOLERANCE,
            "beta_search": list(CEV_BETA_SEARCH),
            "beta_first_guess": guess,
            "beta_steps": [{"beta": b, "sigma": solved[b], "skew_minus_target_vol_points": 100.0 * g} for b, g in beta_steps],
            "n_simulations_solve": n_solve,
            "n_simulations_total": len(simulated) + 2 + len(shares),
        },
        "monte_carlo": {
            "n_paths_per_asset": n_paths,
            "n_assets_pooled": N_ASSETS,
            "n_antithetic_pairs": N_ASSETS * (n_paths // 2),
            "antithetic": True,
            "steps_per_year": CEV_STEPS_PER_YEAR,
            "scheme": dict(CEV_TEACHER.scheme),
            "seed": seed,
            "dtype": "float64",
            "device": "cpu",
            "row": "rho = 0 (three independent assets), rate = 0 and div = 0 (the performance is S_T / F_T)",
        },
        "log_moneyness_window": cev.LOG_MONEYNESS_WINDOW,
        "window_share_of_path_steps": shares["window"],
        "cap_share_of_path_steps": shares["cap"],
        "shares_meaning": (
            "shares of the (asset, path, step) triples of the anchor over the maturity, read at the start of each step on the paths of the solve: "
            "window, the state ln(S / F) lies outside the log-moneyness window of the teacher, where its local volatility is frozen; cap, the local volatility is at its cap"
        ),
        "domain": {"beta": domain["beta"], "sigma": domain["sigma"]},
        "inside_domain": {"beta": bool(domain["beta"][0] <= beta <= domain["beta"][1]), "sigma": bool(domain["sigma"][0] <= sigma <= domain["sigma"][1])},
    }


# Regimes and tails of the real basket


def basket_closes(valuation_date) -> pd.DataFrame:
    """Daily closes of the basket up to the valuation date."""
    prices, _ = load_basket_history(list(BASKET))
    return cut_at(prices, valuation_date)


def require_usable_fit(fit) -> None:
    """SystemExit, saying why, when the two-state fit did not converge, has a state on its floor or never leaves a state.

    The crisis share and length of such a fit are an accident of the optimiser; a state never left has an infinite mean
    length (`HmmFit.crisis_months` or `calm_months`), which is not strict JSON."""
    if not fit.converged:
        raise SystemExit(
            "regimes: the two-state fit of the monthly basket returns did not converge within its iteration cap (hmm.converged is false): its crisis "
            "share and crisis length are where the iterations stopped, not estimates. Nothing is written; see autocall.analysis.regimes.fit_two_state_hmm."
        )
    if fit.at_floor:
        raise SystemExit(
            "regimes: every start of the two-state fit of the monthly basket returns ends with a state on the standard-deviation floor (hmm.at_floor "
            "is true): that state has collapsed on an outlier or on a few near-equal months, and its share and length describe those months, not a "
            "regime. Nothing is written; the history up to this valuation date gives no regime anchor (autocall.analysis.regimes.fit_two_state_hmm)."
        )
    never_left = [state for state, months in (("crisis", fit.crisis_months), ("calm", fit.calm_months)) if not math.isfinite(months)]
    if never_left:
        raise SystemExit(
            f"regimes: the two-state fit of the monthly basket returns never leaves its {' state nor its '.join(never_left)} state (no finite "
            f"{' and '.join(f'hmm.{state}_months' for state in never_left)}): the series does not show that state ending, so its mean length is infinite and "
            "the stationary crisis share is zero or one, or is not defined. Neither is an estimate the regime teacher can be anchored on. Nothing is "
            "written; the history up to this valuation date gives no regime anchor (autocall.analysis.regimes.fit_two_state_hmm)."
        )


def regimes_block(prices: pd.DataFrame, cfg: RunConfig) -> tuple[dict, dict, dict]:
    """The `regimes` block, the regime parameters of the teacher {crisis_share, crisis_months, vol_ratio, rho_gap} and the seconds of each stage.

    classification_check: the vol_ratio and rho_gap readings on histories simulated from the fit, where both are known;
    basket_ratio_check: the basket vol ratio the daily readings imply, beside the monthly ratio of the fit."""
    seconds: dict[str, float] = {}
    t = time.perf_counter()
    monthly = monthly_basket_returns(prices)
    fit = fit_two_state_hmm(monthly)
    require_usable_fit(fit)
    crisis = classify_months(fit)
    statistics = regime_statistics(prices, crisis)
    spells = [{"first_month": first, "last_month": last, "n_months": (pd.Period(last, "M") - pd.Period(first, "M")).n + 1} for first, last in crisis_spells(crisis)]
    n_crisis = int(crisis.sum())
    seconds["regimes"] = time.perf_counter() - t

    t = time.perf_counter()
    bootstrap = bootstrap_two_state_hmm(fit, cfg.bootstrap_draws, SEEDS["regime_bootstrap"])
    seconds["regime_bootstrap"] = time.perf_counter() - t
    log(f"regimes: bootstrap of {cfg.bootstrap_draws} draws in {seconds['regime_bootstrap']:.1f}s, {bootstrap['n_used']} usable refits")

    t = time.perf_counter()
    check = classification_bias_check(fit, statistics, daily_returns_per_month(prices), n_histories=cfg.classification_histories, seed=SEEDS["regime_classification"])
    cross = basket_ratio_check(fit, statistics)
    seconds["regime_classification_check"] = time.perf_counter() - t
    log(f"regimes: classification check on {cfg.classification_histories} simulated histories in {seconds['regime_classification_check']:.1f}s, {check['n_used']} used")

    parameters = {"crisis_share": fit.crisis_share, "crisis_months": fit.crisis_months, "vol_ratio": statistics["vol_ratio"], "rho_gap": statistics["rho_gap"]}
    block = {
        "basket": list(BASKET),
        "sample": {
            "first_date": prices.index[0].date().isoformat(),
            "last_date": prices.index[-1].date().isoformat(),
            "n_closes": int(len(prices)),
            "n_months": int(len(monthly)),
            "first_month": str(monthly.index[0]),
            "last_month": str(monthly.index[-1]),
            "source": "data/processed/basket_closes.csv (autocall.backtest.history.load_basket_history), closes up to the valuation date",
        },
        "hmm": fit.to_dict(with_smoothed=False),
        "classification": {
            "rule": "a month is in crisis when its smoothed crisis probability exceeds the threshold",
            "threshold": CRISIS_THRESHOLD,
            "n_crisis_months": n_crisis,
            "n_calm_months": int(len(crisis)) - n_crisis,
            "share_of_months_in_crisis": n_crisis / len(crisis),
            "n_spells": len(spells),
            "spells": spells,
        },
        "statistics": statistics,
        "bootstrap": bootstrap,
        "classification_check": check,
        "basket_ratio_check": cross,
        "teacher_parameters": {
            **parameters,
            "sources": {
                "crisis_share": "regimes.hmm.crisis_share: stationary share of the fitted monthly chain",
                "crisis_months": "regimes.hmm.crisis_months: mean length of a crisis of the fitted chain, 1 / (1 - p11)",
                "vol_ratio": "regimes.statistics.vol_ratio: mean volatility of the stocks in crisis over calm, daily returns of the classified months",
                "rho_gap": "regimes.statistics.rho_gap: mean pairwise correlation of the stocks in crisis minus calm, daily returns of the classified months",
            },
            "precision": {
                "crisis_share": "regimes.bootstrap.crisis_share: std is the bootstrap standard error, over the n_used usable refits of n_draws; quantiles beside it",
                "crisis_months": "regimes.bootstrap.crisis_months: read the quantiles beside its std, which a few simulated histories with very long crises carry (a right-skewed statistic)",
                "vol_ratio": "no standard error; attenuated under the model itself (regimes.classification_check.vol_ratio against .inputs.vol_ratio), no correction applied",
                "rho_gap": "no standard error; attenuated under the model itself (regimes.classification_check.rho_gap against .inputs.rho_gap), no correction applied",
            },
        },
    }
    return block, parameters, seconds


# Model parameters, anchors and their checks


def model_parameters(fitted: dict, cev_beta: float, regime: dict) -> ModelParameters:
    """The measured parameters in the terms of the matching rules; fitted maps "merton", "heston", "bates" to their params.

    For Heston and Bates nu = xi / sqrt(theta), the normalised vol of vol, and rho_sv_index is the fitted index-variance
    correlation. regime: {crisis_share, crisis_months, vol_ratio, rho_gap}."""
    merton, heston, bates = fitted["merton"], fitted["heston"], fitted["bates"]
    return ModelParameters(
        merton={"lam": merton.lam, "mu_j": merton.mu_j, "sigma_j": merton.sigma_j},
        heston={"kappa": heston.kappa, "nu": heston.normalised_xi, "rho_sv_index": heston.rho},
        bates={"kappa": bates.heston.kappa, "nu": bates.heston.normalised_xi, "rho_sv_index": bates.heston.rho, "lam": bates.lam, "mu_j": bates.mu_j, "sigma_j": bates.sigma_j},
        cev={"beta": cev_beta},
        regime=regime,
    )


PARAMETER_SOURCES = {
    "merton": "eurex_fit.merton.params: lam, mu_j, sigma_j of the Merton fit",
    "heston": "eurex_fit.heston.params (re-read from model_risk.json): kappa, nu = xi / sqrt(theta), rho_sv_index = rho, the fitted correlation between the index and its variance",
    "bates": "eurex_fit.bates.params: kappa, nu = xi / sqrt(theta), rho_sv_index = rho, the fitted correlation between the index and its variance, and the jump parameters lam, mu_j, sigma_j of the Bates fit",
    "cev": "cev_anchor.beta",
    "regime": "regimes.teacher_parameters: crisis_share and crisis_months of the fitted chain, vol_ratio and rho_gap of the daily returns by regime",
}


def _anchor_entries(block: dict):
    """(rule, scenario name, teacher name, entry) for every anchor of the block of `build_anchors`, rules, scenarios and teachers in their order."""
    for rule in RULE_NAMES:
        for scenario in block[SCENARIO_KEYS[rule]]:
            for name, entry in scenario["teachers"].items():
                yield rule, scenario["name"], name, entry


def domain_check(block: dict) -> list[dict]:
    """Anchors outside the domain of their teacher, under both rules: [{rule, scenario, teacher, outside: [{feature, value, domain}]}], empty when all are inside."""
    out = []
    for rule, scenario, name, entry in _anchor_entries(block):
        if entry["inside_domain"]:
            continue
        box = get_teacher(name).box_dict()
        out.append({"rule": rule, "scenario": scenario, "teacher": name, "outside": [{"feature": f, "value": entry["features"][f], "domain": box[f]} for f in entry["outside_domain"]]})
    return out


def rule_breaches(block: dict) -> list[dict]:
    """Anchors whose map, level rule or correlation rule could not be met (the nearest valid value was used), under both rules: [{rule, scenario, teacher, breaches}]."""
    return [{"rule": rule, "scenario": scenario, "teacher": name, "breaches": entry["breaches"]} for rule, scenario, name, entry in _anchor_entries(block) if entry["breaches"]]


def hard_limit_check(block: dict) -> list[dict]:
    """Anchor columns on a hard limit of their teacher (where the model stops being defined), one row per (teacher, column, side).

    On a limit: within BOUND_TOLERANCE times the domain width. n_anchors_total counts the teacher's anchors over scenarios
    and rules. Such an anchor can be inside the domain, so `domain_check` does not show it."""
    found: dict[tuple[str, str, str], list[float]] = {}
    limits: dict[tuple[str, str, str], float] = {}
    totals: dict[str, int] = {}
    for _, _, name, entry in _anchor_entries(block):
        totals[name] = totals.get(name, 0) + 1
        for feature in get_teacher(name).features:
            value = entry["features"][feature.name]
            tolerance = BOUND_TOLERANCE * (feature.hi - feature.lo)
            for side, limit, distance in (("lower", feature.hard_lo, value - feature.hard_lo), ("upper", feature.hard_hi, feature.hard_hi - value)):
                if math.isfinite(limit) and distance <= tolerance:
                    found.setdefault((name, feature.name, side), []).append(value)
                    limits[(name, feature.name, side)] = limit
    return [
        {"teacher": name, "feature": feature, "side": side, "hard_limit": limits[(name, feature, side)], "n_anchors": len(values), "n_anchors_total": totals[name], "value_min": min(values), "value_max": max(values)}
        for (name, feature, side), values in found.items()
    ]


def anchor_checks(block: dict) -> dict:
    """The three checks of the block of `build_anchors`, under the keys they have in the metrics: domain_check, rule_breaches, anchors_on_hard_limits."""
    return {"domain_check": domain_check(block), "rule_breaches": rule_breaches(block), "anchors_on_hard_limits": hard_limit_check(block)}


# Figure


def figure_expiries(smile) -> list[float]:
    """Selected expiries drawn: for each target of FIGURE_EXPIRY_TARGETS the nearest one quoted into the deep left wing.

    An expiry qualifies when its lowest quote is below MONEYNESS_EDGES[0] (so that the wing is visible); when none
    does, the nearest expiry of all. Duplicates are dropped.
    """
    expiries = np.unique(smile.T)
    deep = np.array([smile.k[smile.T == T].min() < MONEYNESS_EDGES[0] for T in expiries])
    pool = expiries[deep] if deep.any() else expiries
    chosen: list[float] = []
    for target in FIGURE_EXPIRY_TARGETS:
        T = float(pool[np.argmin(np.abs(pool - target))])
        if T not in chosen:
            chosen.append(T)
    return chosen


def model_smile(kind: str, params, k: np.ndarray, T: float) -> np.ndarray:
    """Implied vols of one fitted model at k = ln(K / F) and maturity T (the pricers of the fits)."""
    if kind == "bs_flat":
        return np.full(k.size, float(params))
    if kind == "merton":
        return merton_implied_vols(k, T, params)
    if kind == "heston":
        return heston_implied_vols(k, T, params)
    return bates_implied_vols(k, T, params)


def figure_smile_fit(smile, fitted: dict, path: Path) -> dict:
    """Market implied vols (points) and the four model smiles (lines) against log-moneyness, one panel per expiry.

    The strikes below the first moneyness edge are shaded. Returns what was drawn: the expiries and their quote counts.
    """
    expiries = figure_expiries(smile)
    edge = MONEYNESS_EDGES[0]
    fig, axes = plt.subplots(1, len(expiries), figsize=(TWO_COL[0], 2.6), sharey=True, squeeze=False)
    axes = axes[0]
    drawn = []
    for ax, T in zip(axes, expiries):
        quoted = smile.T == T
        k_quotes, iv_quotes = smile.k[quoted], smile.iv[quoted]
        pad = 0.03 * (k_quotes.max() - k_quotes.min())
        ax.set_xlim(k_quotes.min() - pad, k_quotes.max() + pad)
        if k_quotes.min() < edge:
            ax.axvspan(k_quotes.min() - pad, edge, color=GREY, alpha=0.12, linewidth=0, zorder=0)
        grid = np.linspace(k_quotes.min(), k_quotes.max(), FIGURE_GRID_POINTS)
        for kind in MODEL_KINDS:
            ax.plot(grid, 100.0 * model_smile(kind, fitted[kind], grid, T), label=MODEL_LABELS[kind], zorder=2, **MODEL_STYLES[kind])
        ax.scatter(k_quotes, 100.0 * iv_quotes, s=3, color=INK, linewidths=0, zorder=3, label="Eurex quotes")
        ax.set_title(f"$T$ = {T:.2f} y")
        ax.set_xlabel(r"Log-moneyness $k = \ln(K/F)$")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=FIGURE_X_TICKS))
        drawn.append({"expiry_years": T, "n_quotes": int(quoted.sum()), "min_log_moneyness": float(k_quotes.min()), "max_log_moneyness": float(k_quotes.max())})
    axes[0].set_ylabel("Black-76 implied vol (%)")
    widest = max(range(len(expiries)), key=lambda j: edge - axes[j].get_xlim()[0])
    if edge > axes[widest].get_xlim()[0]:  # the shaded wing is named once, in the panel where it is widest
        ax = axes[widest]
        ax.text(0.5 * (ax.get_xlim()[0] + edge), 0.03, f"$k < {edge:g}$", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles[-1:] + handles[:-1], labels[-1:] + labels[:-1], loc="upper right", handlelength=1.4, markerscale=2)  # the right wing of the shortest expiry is empty
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return {"file": FIGURE_NAME, "expiries": drawn, "expiry_targets_years": list(FIGURE_EXPIRY_TARGETS), "rule": "for each target, the nearest selected expiry quoted below the first moneyness edge"}


# Assumptions


def long_numbers(sentences: list[str]) -> list[str]:
    """Numbers of four digits or more written in `sentences`; a site guard reads such a number in an `assumptions` text as a raw value."""
    return [token for sentence in sentences for token in re.findall(r"\d[\d,.]*\d|\d", sentence) if len(re.sub(r"\D", "", token).lstrip("0")) >= 4]


def assumptions(eurex: dict, limits: list[dict]) -> list[str]:
    """What the anchors assume, in sentences (settings and results are named by their key, not quoted: no long number here).

    eurex: the `eurex_fit` block (read: the at_bounds of the two calibrations and the Heston reproduction check).
    limits: the rows of `hard_limit_check`. Both name what this run found on a bound or on a hard limit.
    """
    at_bounds = {kind: eurex[kind]["calibration"]["at_bounds"] for kind in ("merton", "bates")}
    on_bounds = "; ".join(f"{kind}: {', '.join(names)}" for kind, names in at_bounds.items() if names) or "none"
    on_limits = "; ".join(f"{row['teacher']}: {row['feature']} ({row['side']})" for row in limits) or "none"
    heston_check = eurex["heston"]["reproduces_model_risk"]
    return [
        "Index parameters for stylised stocks: the Merton, Heston and Bates parameters are fitted to Euro Stoxx 50 index options and used for three "
        "identical stylised stocks (the repository holds no single-stock option data). An index skew is steeper than a single-stock skew, and the "
        "correlation between the stocks is an input of the scenarios, not a calibrated quantity.",
        "Leverage transfer (heston, bates): the fitted correlation between the index and its variance (model_parameters.<model>.rho_sv_index) is not "
        "given to each stock as it stands. The variance factor, one for the three stocks, is taken to be correlated with them only through their "
        "common market factor (assumption): a stock whose Brownian motion has the pairwise correlation c with another one carries the leverage "
        "rho_sv_index sqrt(c), smaller in size than the index leverage. The mean reversion and the normalised vol of vol are those of the index fit "
        "(anchors.matching_rules).",
        "Eurex fits: the quotes are those the Heston fit selects (out-of-the-money, expiries within settings.fit_window_years), the objective is the "
        "one of autocall.market.heston.calibrate_heston (price residual over the Black-76 vega, bounded least squares, fixed starts, best start kept) "
        "and the RMSE is in vol points on exact implied vols. A price cannot fall below zero, so the objective is the implied-vol error to first order "
        "only: the flat volatility it selects is not the mean quote vol (eurex_fit.bs_flat.calibration.mean_quote_vol), the constant with the smallest "
        "RMSE in vol points; the RMSE of both is recorded.",
        "Bounds of the jump parameters: the Merton and Bates fits keep the default boxes of autocall.market.jumps "
        "(eurex_fit.<model>.calibration.bounds), which are assumptions, not data. at_bounds lists the fitted parameters that end within the bound "
        "tolerance of a bound: such a parameter is set by the assumption, not by the quotes. The expiries of the window, none of them short, identify "
        "the jump block of the Bates model weakly once the variance is stochastic: read its jump parameters with "
        "eurex_fit.bates.calibration.at_bounds and .starts.",
        "Cap of one jump a year: the upper bound of the jump intensity, one jump a year on average, is an assumption. Jumps are meant as rare events; "
        "more frequent ones add up, over expiries of six months and more, to a second diffusion that the quotes cannot tell from the first, so the "
        "least squares can run the intensity to that cap.",
        f"On a bound or a limit in this run: fitted parameters on a calibration bound: {on_bounds}; columns of the anchors on a hard limit of their "
        f"teacher (anchors_on_hard_limits): {on_limits}. A jump standard deviation of zero, the hard lower limit of that column, means jumps of one "
        "size. An anchor on a hard limit that is also an edge of the domain counts as inside the domain.",
        "The Heston parameters are re-read from model_risk.json, not refitted: eurex_fit.heston.reproduces_model_risk compares the RMSE recomputed here "
        f"with the published one (within tolerance: {'yes' if heston_check['within_tolerance'] else 'NO'}; same valuation date: {'yes' if heston_check['same_valuation_date'] else 'NO'}).",
        "CEV window: the local volatility of the cev teacher has the constant-elasticity form only for a level between half and double the forward "
        "(cev_anchor.log_moneyness_window); outside, it keeps its value on the edge, the flat extrapolation of a tabulated local volatility beyond its "
        "grid. The elasticity describes the skew around the forward and says nothing of the volatility far from it. "
        "cev_anchor.window_share_of_path_steps is the share of the simulated time spent outside the window at the anchor, and "
        "cev_anchor.cap_share_of_path_steps the share at the cap of the local volatility, a guard that does not bind inside the domain.",
        f"CEV anchor: one elasticity for every maturity and strike, anchored on three points of one maturity ({CEV_MATURITY} years: at the money, and the "
        f"strikes at {SKEW_MONEYNESS[0]:.0%} and {SKEW_MONEYNESS[1]:.0%} of the forward that define the skew). Away from them the model extrapolates: "
        f"cev_anchor.smile shows the gap to the surface from {CEV_SMILE_MONEYNESS[0]:.0%} to {CEV_SMILE_MONEYNESS[-1]:.0%} of the forward, at the strikes "
        "where the surface is quoted at that maturity (cev_anchor.surface_quoted_range; elsewhere surface_vol is null, with the reason). The anchor is "
        "that of the teacher as simulated (log-Euler on its own time grid, cev_anchor.monte_carlo.steps_per_year): it carries the discretisation error "
        "of that grid, which the standard errors do not measure.",
        "CEV anchor, Monte Carlo: the three assets of a row with zero correlation are pooled as independent copies of one asset; the solve runs on one "
        "set of normals (common random numbers), so the targets are met exactly on that sample and the standard errors of beta and sigma are Monte "
        "Carlo errors by the delta method (cev_anchor.stderr_meaning); cev_anchor.independent_check repeats the smile on other normals.",
        "Regimes: historical (real-world) estimates from the daily closes of the three basket stocks, used under the pricing measure with the drift "
        "replaced by the rate minus the dividend yield: regime risk is not priced. Two states with Gaussian monthly returns of the equal-weight "
        "basket; a month is wholly calm or wholly in crisis. The crisis share and the crisis length come from the fitted chain, the volatility ratio "
        "and the correlation gap from the daily returns of the stocks in the months of each regime. A fit that did not converge, has a state on "
        "its standard-deviation floor or has a state it never leaves (a mean length that is not finite) stops the run: it is never written as an "
        "anchor.",
        "Regimes, bootstrap error: the crisis share, the mean crisis length and the ratio of monthly standard deviations of the fitted chain carry a "
        "parametric-bootstrap error (regimes.bootstrap: std is the standard error, over the n_used usable refits of n_draws; the fitted model is taken "
        "for the truth). The mean crisis length, one over the probability of leaving a crisis, is skewed to the right when that probability is small: "
        "a few simulated histories with very long crises carry its std, so read its quantiles beside it (regimes.bootstrap.crisis_months, q05 to q95). "
        "The sample is short for a two-state chain (regimes.sample.n_months months, regimes.classification.n_spells crisis spells), and the gain in "
        "log-likelihood over one Gaussian state (regimes.hmm.log_likelihood_gain_over_single_state) buys five more parameters: anchors of a stylised "
        "model, not forecasts.",
        "Regimes, volatility ratio and correlation gap: read from the daily returns of the months classified in each regime, they carry no standard "
        "error, and they are attenuated under the regime model itself: a month put in the wrong class mixes the two groups, which pulls the ratio "
        "towards one and the gap towards zero. regimes.classification_check measures it on histories simulated from the fitted chain and the "
        "readings: vol_ratio.mean and rho_gap.mean against inputs.vol_ratio and inputs.rho_gap, with true_regimes as the control without "
        "classification error and months_classified_right as the share of months in the right class. No correction is applied: the teacher takes "
        "the readings as they are (regimes.teacher_parameters). regimes.basket_ratio_check sets the basket volatility ratio the readings imply "
        "beside the monthly ratio of the fit. The check holds under two Gaussian regimes with daily returns independent from day to day, which "
        "the real returns are not: it sizes the error of the reading under the model, not on the data.",
        "Tail statistics: historical frequencies of price returns (dividends excluded) on overlapping windows; the number of independent windows is "
        "tail_statistics.worst_of_windows.<horizon>.effective_independent_windows. Conditional correlations are to be read against their Gaussian "
        "benchmark (tail_statistics.tail_correlation.reading).",
        "Two matching rules: each scenario takes a Black-Scholes point to every teacher through a closed-form map of a level, a volatility "
        "(anchors.matching_rules), and two rules fix that level: equal average variance (anchors.scenarios, the primary rule) and equal "
        "at-the-money volatility at the maturity (anchors.scenarios_atm). Two, because holding the average variance fixed does not hold the "
        "at-the-money volatility fixed: a teacher with a skew or a tail spreads the same variance unevenly over the strikes (smile.atm_vol and "
        "smile.barrier_vol of an anchor under the variance rule, against sigma_BS), so the size and even the sign of a gap to Black-Scholes depend "
        "on what is held fixed, and one convention alone would mislead. Every anchor records its level and its measured smile (level, level_se, smile).",
        "Correlation: under both rules the maps equalise the realised correlation over the life of the note, expected realised covariance of two "
        "stocks over the expected realised variance of one: at an anchor without breach it is rho_BS for every teacher (anchors.rules). Five "
        "teachers meet it in closed form (derived.return_correlation of an anchor). In the Merton and Bates teachers the jump dates are common to "
        "the three stocks, so the squared mean jump is variance they share and the correlation of the Gaussian shocks (derived.correlation) sits "
        "below the realised one. The cev teacher has no closed form (its derived.return_correlation is null): the correlation of its Brownian "
        "motions, its shock correlation, is the instantaneous correlation of the returns, and the realised correlation it gives is closer to zero "
        "as soon as the local volatilities of two stocks differ. Its shock correlation is therefore solved, like its level, so that the realised "
        "correlation measured on the paths of its sampler is rho_BS. correlation_solve of a cev anchor records the solved value with its standard "
        "error (shock_correlation, which is the feature rho and derived.correlation of the anchor, and shock_correlation_se) and the realised "
        "correlation measured at the final features with its standard error (realised_correlation, realised_correlation_se): the rule holds "
        "within that Monte Carlo error. correlation_solve is null for the five other teachers.",
        "Monte Carlo solves on common random numbers: a level without a closed form (cev under the variance rule, every teacher but Black-Scholes "
        "under the at-the-money rule) is solved on the teacher's own sampler, with the same random numbers at every evaluation (one seed per "
        "teacher, anchors.monte_carlo.seeds), by a bracketing root finder, on the CPU in double precision. Its standard error (level_se) is the "
        "delta method on that sample, and the smile of every anchor is measured on a sample of the same kind. The shock correlation of cev is "
        "solved the same way on the recursion of its sampler, with a seed of its own (anchors.monte_carlo.correlation_seeds) and between rho_BS "
        "and one (anchors.monte_carlo.correlation_bracket); its statistic is the mean realised covariance of two stocks over the mean realised "
        "variance of one, with the standard error of a ratio of means. For one scenario and one rule the three solves of cev follow one another: "
        "its level at the shock correlation rho_BS, its shock correlation at that level, its level again at the solved shock correlation. The "
        "level rule then holds on the sample of the anchor as for every teacher. A standard error is that of its own solve, the other input "
        "held: shock_correlation_se does not count the error of the level the shock correlation was solved at. The level of a time-stepping "
        "teacher and the shock correlation of cev carry the discretisation error of the scheme, which the standard errors do not measure.",
        "Domain check: an anchor outside the domain of its teacher is reported in domain_check, under the rule that gives it, and left where the "
        "data put it; a rule that cannot be met (a map, a level or a shock correlation) is reported in rule_breaches with the nearest valid value "
        "used, never a silent clip. A domain is revised (or an anchor constrained) before the networks are trained, and that decision is recorded "
        "with the training run.",
        "Point in time: quotes, surface and closes are those of the valuation date; closes dated later are not read.",
    ]


# Main


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--date", default=None, help="valuation date YYYY-MM-DD (default: the latest snapshot)")
    parser.add_argument("--quick", action="store_true", help="one start per calibration, few Monte Carlo paths and few simulated histories: a smoke run with the full structure")
    parser.add_argument("--output", type=Path, default=None, help="write everything under this directory (metrics/ and figures/)")
    args = parser.parse_args(argv)

    cfg = QUICK if args.quick else RunConfig()
    out = Outputs(output_root(args.quick, args.output))
    timings: dict[str, float] = {}

    # inputs first: a missing one stops the run before anything is computed
    market = load_market(args.date)
    valuation_date = market.valuation_date.isoformat()
    if market.quotes is None:
        raise SystemExit(f"the snapshot of {valuation_date} is a compact record without quotes: the fits need the full snapshot")
    heston_doc = read_heston_fit()
    try:
        prices = basket_closes(market.valuation_date)
    except (FileNotFoundError, ValueError) as err:
        raise SystemExit(f"basket closes: {err}") from None
    log(f"market {valuation_date}, {market.quotes.n} quotes, {len(prices)} basket closes, mode {'quick' if args.quick else 'full'}")

    eurex, fitted, fit_seconds = eurex_fit(market.quotes, heston_doc, valuation_date, cfg)
    timings.update(fit_seconds)

    t = time.perf_counter()
    try:
        cev_anchor = solve_cev_anchor(market, cfg.cev_paths)
    except ValueError as err:
        raise SystemExit(f"cev anchor: {err}") from None
    timings["cev_anchor"] = time.perf_counter() - t
    log(
        f"cev anchor in {timings['cev_anchor']:.1f}s: beta {cev_anchor['beta']:.4f} +/- {cev_anchor['beta_stderr']:.4f}, sigma {cev_anchor['sigma']:.4f} "
        f"({cev_anchor['solver']['n_simulations_solve']} simulations of {cfg.cev_paths} paths per asset), window share {cev_anchor['window_share_of_path_steps']:.4f}"
    )

    try:
        regimes, regime_parameters, regime_seconds = regimes_block(prices, cfg)
    except ValueError as err:
        raise SystemExit(f"regimes: {err}") from None
    timings.update(regime_seconds)
    log(f"regimes on {regimes['sample']['n_months']} months: {regimes['teacher_parameters']['crisis_share']:.3f} of the months in crisis, {regimes['classification']['n_spells']} spells")

    t = time.perf_counter()
    tails = tail_statistics(prices)
    timings["tail_statistics"] = time.perf_counter() - t

    t = time.perf_counter()
    try:
        parameters = model_parameters(fitted, cev_anchor["beta"], regime_parameters)
    except (TypeError, ValueError) as err:
        raise SystemExit(f"the measured parameters are not valid model parameters: {err}") from None
    log(f"anchors: {cfg.anchor_paths} antithetic paths per evaluation, rules {', '.join(RULE_NAMES)}")
    try:
        anchors = build_anchors(parameters, n_paths=cfg.anchor_paths, seed=SEEDS["anchors"], progress=log)
    except (ValueError, FloatingPointError) as err:
        raise SystemExit(f"anchors: {err}") from None
    checks = anchor_checks(anchors)
    outside, breaches, limits = checks["domain_check"], checks["rule_breaches"], checks["anchors_on_hard_limits"]
    timings["anchors"] = time.perf_counter() - t
    n_anchors = sum(len(scenario["teachers"]) for rule in RULE_NAMES for scenario in anchors[SCENARIO_KEYS[rule]])
    log(f"anchors in {timings['anchors']:.1f}s: {n_anchors} anchors, {len(outside)} outside the domain of their teacher, {len(breaches)} with a rule that could not be met")
    for row in outside:
        log(f"  outside: {row['rule']} / {row['scenario']} / {row['teacher']}: " + ", ".join(f"{o['feature']} = {o['value']:.4g} not in {o['domain']}" for o in row["outside"]))
    for row in breaches:
        log(f"  breach: {row['rule']} / {row['scenario']} / {row['teacher']}: " + " | ".join(row["breaches"]))
    for row in limits:
        log(f"  on a hard limit: {row['teacher']}.{row['feature']} ({row['side']} limit {row['hard_limit']:g}) in {row['n_anchors']} of {row['n_anchors_total']} anchors")

    texts = assumptions(eurex, limits)
    quoted = long_numbers(texts)
    if quoted:
        raise ValueError(f"an assumption quotes a long number {quoted}: name the key that holds it instead")

    t = time.perf_counter()
    smile = model_implied_vols("bs_flat", fitted["bs_flat"], market.quotes, T_MIN_CALIBRATION, T_MAX_CALIBRATION)
    figure = figure_smile_fit(smile, fitted, out.figure(FIGURE_NAME))
    timings["figure"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - T_START

    data = {
        "valuation_date": valuation_date,
        "generated_by": GENERATED_BY,
        "mode": "quick" if args.quick else "full",
        "assumptions": texts,
        "settings": {
            "fit_window_years": [T_MIN_CALIBRATION, T_MAX_CALIBRATION],
            "calibration_starts": {
                "merton": len(eurex["merton"]["calibration"]["starts"]),
                "bates": len(eurex["bates"]["calibration"]["starts"]),
                "rule": "every default start of autocall.market.jumps in a full run, the first one only in a quick run",
            },
            "heston_rmse_tolerance_vol_points": HESTON_RMSE_TOLERANCE,
            "cev": {
                "maturity_years": CEV_MATURITY,
                "skew_moneyness": list(SKEW_MONEYNESS),
                "smile_moneyness": list(CEV_SMILE_MONEYNESS),
                "n_paths_per_asset": cfg.cev_paths,
                "steps_per_year": CEV_STEPS_PER_YEAR,
                "log_moneyness_window": cev.LOG_MONEYNESS_WINDOW,
                "vol_tolerance": CEV_VOL_TOLERANCE,
                "beta_search": list(CEV_BETA_SEARCH),
                "beta_step": CEV_BETA_STEP,
                "sigma_step": CEV_SIGMA_STEP,
                "jacobian_steps": dict(CEV_JACOBIAN_STEPS),
                "solver_max_evaluations": SOLVER_MAX_EVALUATIONS,
            },
            "regimes": {
                "basket": list(BASKET),
                "crisis_threshold": CRISIS_THRESHOLD,
                "closes_cut_at_valuation_date": True,
                "bootstrap_draws": cfg.bootstrap_draws,
                "classification_histories": cfg.classification_histories,
            },
            "anchors": {"paths": cfg.anchor_paths, "seed": SEEDS["anchors"], "rules": list(RULE_NAMES), "scenario_keys": dict(SCENARIO_KEYS), "hard_limit_tolerance": BOUND_TOLERANCE},
            "seeds": dict(SEEDS),
            "figure": {"expiry_targets_years": list(FIGURE_EXPIRY_TARGETS), "grid_points": FIGURE_GRID_POINTS},
        },
        "eurex_fit": eurex,
        "cev_anchor": cev_anchor,
        "regimes": regimes,
        "tail_statistics": tails,
        "model_parameters": parameters.to_dict(),
        "model_parameter_sources": dict(PARAMETER_SOURCES),
        ANCHORS_KEY: anchors,
        **checks,
        "figure": figure,
        "timings_seconds": timings,
    }
    data = _py(data)
    anchors_from_metrics(data)  # validates the block scripts/train_teachers.py reads before anything is written
    json.dumps(data, allow_nan=False)
    inputs = {"market": market.fingerprint(), "model_risk": str(file_sha256(heston_doc["path"])), "basket_closes": str(file_sha256(BASKET_PROCESSED_FILE))}
    path = out.metrics(data, inputs)
    log(f"metrics -> {path}; figure -> {out.figure(FIGURE_NAME)}")
    return data


if __name__ == "__main__":
    main()
