"""Train and evaluate one network per teacher beyond Black-Scholes, then compare the six teachers on the same notes.

Teachers (autocall.surrogate.teachers): merton, heston, bates, cev and regime. Each gets the recipe of the published
Black-Scholes network (sizes, architecture and optimiser read from scripts/train_surrogate.py): training labels, MLP fit,
Monte Carlo test set, accuracy in bp inside and outside the domain, speed at equal precision, Black-Scholes limit and, for
the time-stepping teachers, convergence of the scheme. The comparison prices the scenarios of
autocall.surrogate.teachers.anchors under the six teachers, once per rule that fixes the level of an anchor: equal average
variance (key `comparison`, the primary rule) and equal at-the-money volatility (key `comparison_atm`).

    uv run python scripts/train_teachers.py                                 # full run: the five teachers, then the two comparisons
    uv run python scripts/train_teachers.py --quick --output DIR            # smoke run, writes only under DIR
    uv run python scripts/train_teachers.py --teachers cev --reuse-test-set # one teacher again, the four others re-read
    uv run python scripts/train_teachers.py --teachers none                 # comparisons, summary, figures and tables only

Writes results/surrogate/teachers/<name>/{model.pt, model.json, test_set.npz, block.json}, results/metrics/teachers.json,
results/figures/teachers_{accuracy,coupon_gap,tail}.png and results/tables/teachers_{summary,comparison}.csv (everything
under DIR with --output; a --quick run without --output writes to a temporary directory).

Inputs. A full run reads results/metrics/teacher_anchors.json (from scripts/run_teacher_anchors.py; it stops if the file is
absent or laid out differently) and, for the Black-Scholes row, results/metrics/surrogate.json and results/surrogate/model.pt.
A quick run reads none of them: it builds illustrative anchors with few paths, and its metrics say so.

`--teachers a,b` recomputes these teachers; the finished block of every other one is re-read from its block.json.
`--reuse-model` and `--reuse-test-set` load a saved model and a cached test set when they describe the teacher as it is
now (features, domain, scheme, sizes), and compute them otherwise. `--skip-comparison` leaves both comparisons out.
After an interruption, run again with `--reuse-model --reuse-test-set`: what was saved is loaded, the rest is computed.

Metrics conventions. Errors are network minus Monte Carlo in bp of notional (for K, bp of one unit of annual coupon rate;
coupons and their gaps in bp per annum). A Monte Carlo number has its standard error in a sibling key ending in `_se` or
`_se_bp`; two runs with different seeds add their errors in quadrature. An anchor may rest on solved inputs that are
Monte Carlo estimates (a level, and for cev a shock correlation): the sibling key ending in `_se_total` adds the error
they carry. Wall-clock durations sit under keys holding `seconds`. Seeds are explicit, one set per teacher (`BASE_SEEDS`).
Run by hand, not part of the refresh.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:  # sibling scripts are imported by name
    sys.path.insert(0, str(SCRIPTS))

import train_surrogate as published  # noqa: E402
from render_docs import ValueProblem, parse_path, resolve  # noqa: E402

from autocall.analysis.config import TARGET_PRICE  # noqa: E402
from autocall.plotting import GREEN, GREY, INDIGO, INK, OLIVE, ROSE, TWO_COL, WINE, ink_on, plt  # noqa: E402
from autocall.results import METRICS, RESULTS, figure_path, file_sha256, load_metrics, save_metrics  # noqa: E402
from autocall.surrogate.data import N_ASSETS  # noqa: E402
from autocall.surrogate.evaluate import BP, predict, summarise, test_errors, timed  # noqa: E402
from autocall.surrogate.model import Architecture, load_surrogate  # noqa: E402
from autocall.surrogate.payoff import discounted_legs  # noqa: E402
from autocall.surrogate.teachers import (  # noqa: E402
    LEG_KEYS,
    MATURITY_NAME,
    PAYOFF_RULES,
    TEACHER_NAMES,
    Teacher,
    TeacherMLP,
    boundary_mask,
    design,
    get_teacher,
    load_teacher_model,
    mc_legs,
    path_diagnostics,
    path_legs,
    save_teacher_model,
    training_labels,
)
from autocall.surrogate.teachers.anchors import (  # noqa: E402
    ANCHORS_HINT,
    CORRELATION_SOLVE_KEYS,
    ILLUSTRATIVE_PARAMETERS,
    QUICK_ANCHOR_PATHS,
    RULE_NAMES,
    SCENARIO_KEYS,
    SMILE_KEYS,
    ModelParameters,
    anchors_from_metrics,
    build_anchors,
    feature_row,
    match,
)
from autocall.surrogate.train import TrainConfig, pick_device, train_surrogate  # noqa: E402

GENERATED_BY = "scripts/train_teachers.py"
SECTION = "teachers"
ANCHORS_SECTION = "teacher_anchors"
REFERENCE_FILE = "surrogate.json"
BS_NAME = "bs"
NEW_TEACHERS = tuple(name for name in TEACHER_NAMES if name != BS_NAME)
RUN_ORDER = ("merton", "regime", "cev", "heston", "bates")  # cheapest simulation first: a failure of a late stage shows before the long runs
NO_TEACHER = "none"

# One comparison per rule that fixes the level of an anchor.
PRIMARY_RULE = "variance"  # its base anchor is the point of the per-teacher stages (timing point, first row of the scheme check)
COMPARISON_KEYS = {"variance": "comparison", "atm": "comparison_atm"}
COMPARISON_SEEDS = {"variance": "comparison_paths", "atm": "comparison_atm_paths"}
RULE_LABELS = {"variance": "equal average variance", "atm": "equal at-the-money volatility"}

# A solved level (no closed form) and the shock correlation of cev are Monte Carlo estimates with a standard error of their own.
# Each entry of a comparison is priced again with such an input moved down and up by the size below, on the random numbers of
# the entry; slope times standard error of the input is the error the input carries.
LEVEL_BUMP = 0.02  # relative: a solved level s is moved to s (1 - LEVEL_BUMP) and to s (1 + LEVEL_BUMP)
SHOCK_CORRELATION_BUMP = 0.01  # absolute
SOLVED_INPUT_BUMPS = {"level": {"relative": LEVEL_BUMP}, "shock_correlation": {"absolute": SHOCK_CORRELATION_BUMP}}
SIDES = {"down": -1.0, "up": 1.0}
# Finite difference behind a slope: between the two moved anchors, or, when a move is refused, between the anchor and the other one.
CENTRAL, FORWARD, BACKWARD, NO_DIFFERENCE = "central", "forward", "backward", "none"
MAP_TOLERANCE = 1e-9  # allows for rounding on another machine

PUBLISHED = published.RunConfig()
FIT_MAX_SECONDS = 3600.0  # wall-clock guard of one fit, far above its duration: the epoch count ends training
TIMING_COUPON = published.EXTRAP_COUPON
COUPON_RANGE = (0.0, 0.20)  # uniform per test point, as in the published run
BOUNDARY_FRACTION = 0.10  # a test point is a boundary point when an input lies within this share of its range from an edge
PATHS_PER_CHUNK = 1_000_000
PROGRESS_POINTS = 64
PROGRESS_SECONDS = 20.0
NESTED_CANDIDATES = 64  # Black-Scholes points drawn for the nested check; the first ones inside the teacher's domain are kept
SHARE_PATHS = 100_000  # paths behind the shares of path-steps in the special branches of a scheme (window, cap, exponential branch)
PREFLIGHT_PATHS = 64  # paths of the dry run of every anchor before the long stages
EXTRAPOLATION_ORDER = 2  # powers of 1 / n in the fit of a convergence table: limit + b / n + d / n^2, n the steps per year
TEST_SET_KEYS = frozenset({*(prefix + key for prefix in ("", "outside_") for key in ("x", "coupon", *LEG_KEYS)), "paths", "seconds", "outside_seconds", "device", "dtype", "scheme"})
BASE_SCENARIO = "base"
CDF_LEVELS = np.round(np.arange(0.05, 1.0001, 0.05), 2)  # worst-of performance levels of the tail figure

# Scheme check: the base anchor with these features moved to an edge of the domain ("lo" or "hi").
SCHEME_STRESS: Mapping[str, Mapping[str, Mapping[str, str]]] = {
    "heston": {
        "high_vol_of_vol": {"kappa": "lo", "nu": "hi", "rho_sv": "lo"},
        "variance_far_from_its_mean": {"vol0": "lo", "vol_inf": "hi", "kappa": "hi", "nu": "hi", "rho_sv": "lo"},
    },
    "bates": {
        "high_vol_of_vol": {"kappa": "lo", "nu": "hi", "rho_sv": "lo"},
        "variance_far_from_its_mean": {"vol0": "lo", "vol_inf": "hi", "kappa": "hi", "nu": "hi", "rho_sv": "lo"},
    },
    "cev": {
        "steep_skew": {"beta": "lo"},
        "steep_skew_high_vol": {"sigma": "hi", "beta": "lo"},
    },
}

# Seeds. A teacher uses these values plus SEED_STRIDE times its rank in TEACHER_NAMES.
# A Monte Carlo call seeds its point j with seed + j, so a role with offsets owns the range that starts at its value;
# the ranges do not overlap.
SEED_STRIDE = 1_000_000
BASE_SEEDS = {
    "train_design": 1,
    "fit": 3,
    "test_coupons": 4,
    "outside_design": 5,
    "outside_coupons": 6,
    "nested_design": 7,
    "train_paths": 100,  # maturity T uses seed + T
    "test_design": 2026,
    "test_paths": 10_000,  # point j uses seed + j
    "outside_paths": 20_000,  # point j uses seed + j
    "nested_paths": 30_000,  # point j uses seed + j
    "nested_bs_paths": 40_000,  # point j uses seed + j
    "speed_paths": 50_000,
    "scheme_paths": 60_000,  # stress point p and step count s use seed + SCHEME_SEED_STEP * p + s
    "comparison_paths": 70_000,  # scenario s uses seed + s
    "preflight_paths": 80_000,
    "comparison_atm_paths": 90_000,
}
SCHEME_SEED_STEP = 100

# Leaves of surrogate.json re-read for the reference row: name here -> key path.
REFERENCE_LEAVES = {
    "mode": "mode",
    "n_inputs": "architecture.n_inputs",
    "width": "architecture.width",
    "depth": "architecture.depth",
    "activation": "architecture.activation",
    "training_config": "training.config",
    "n_draws": "training.n_draws",
    "paths_per_draw": "training.paths_per_draw",
    "epochs_run": "training.epochs_run",
    "stop_reason": "training.stop_reason",
    "label_noise_se_A_bp": "training.label_noise_se.A_bp",
    "label_noise_se_K_bp": "training.label_noise_se.K_bp",
    "test_points": "test_set.n_points",
    "test_paths_per_point": "test_set.paths_per_point",
    "n_interior": "accuracy_bp.n_interior",
    "n_boundary": "accuracy_bp.n_boundary",
    "price_rmse_all_bp": "accuracy_bp.all.price.rmse",
    "price_rmse_interior_bp": "accuracy_bp.interior.price.rmse",
    "price_rmse_boundary_bp": "accuracy_bp.boundary.price.rmse",
    "price_rmse_noise_adjusted_all_bp": "accuracy_bp.all.price.rmse_noise_adjusted",
    "price_rmse_noise_adjusted_interior_bp": "accuracy_bp.interior.price.rmse_noise_adjusted",
    "price_rmse_noise_adjusted_boundary_bp": "accuracy_bp.boundary.price.rmse_noise_adjusted",
    "coupon_rmse_noise_adjusted_all_bp": "accuracy_bp.all.coupon_98.rmse_noise_adjusted",
    "mc_matched_paths": "speed.mc_matched_paths",
    "speedup_mc_matched_cpu_over_nn_single_cpu": "speed.speedup.mc_matched_cpu_over_nn_single_cpu",
    "base_point": "extrapolation.base_point",
    "base_point_mc_A": "extrapolation.points.base_point.mc_A",
    "base_point_mc_K": "extrapolation.points.base_point.mc_K",
    "base_point_A_se_bp": "extrapolation.points.base_point.A_se_bp",
    "base_point_K_se_bp": "extrapolation.points.base_point.K_se_bp",
}

# A teacher keeps its colour in every figure, Black-Scholes in ink; a rule keeps its marker.
TEACHER_COLORS = {"bs": INK, "merton": INDIGO, "heston": ROSE, "bates": GREEN, "cev": OLIVE, "regime": WINE}
TEACHER_SHORT = {"bs": "BS", "merton": "Merton", "heston": "Heston", "bates": "Bates", "cev": "CEV", "regime": "Regime switching"}
RULE_MARKERS = {"variance": "o", "atm": "s"}
SCENARIO_LABELS = {"base": "Base\ncase", "barrier_low": "Low\nbarrier", "barrier_high": "High\nbarrier", "maturity_short": "Short\nmaturity", "maturity_long": "Long\nmaturity", "vol_high": "High\nvol"}
ZONES = ("all", "interior", "boundary")
ERROR_BAR_SE = 2.0  # half-length of the error bars, in standard errors
FIGURES = ("teachers_accuracy.png", "teachers_coupon_gap.png", "teachers_tail.png")
TABLES = ("teachers_summary.csv", "teachers_comparison.csv")

if set(RUN_ORDER) != set(NEW_TEACHERS):
    raise RuntimeError(f"RUN_ORDER must list exactly the teachers {NEW_TEACHERS}")
if not (tuple(COMPARISON_KEYS) == tuple(COMPARISON_SEEDS) == tuple(RULE_LABELS) == tuple(RULE_NAMES) and PRIMARY_RULE == RULE_NAMES[0]):
    raise RuntimeError(f"the comparison needs one key, one seed and one label for each of the rules {RULE_NAMES} of the anchors module, the primary one first")

T_START = time.perf_counter()


@dataclass(frozen=True)
class RunConfig:
    """Sizes of a run. Where the published Black-Scholes run has the setting, the default is its value."""

    log2_draws: int = PUBLISHED.log2_draws
    paths_per_draw: int = PUBLISHED.paths_per_draw  # antithetic
    train_margin: float = PUBLISHED.train_margin  # training box = domain widened by this share of each range per side
    arch: Architecture = PUBLISHED.arch  # the input count follows the teacher
    train: TrainConfig = replace(PUBLISHED.train, max_seconds=FIT_MAX_SECONDS)
    n_test: int = PUBLISHED.n_test
    test_paths: int = PUBLISHED.test_paths  # antithetic, per test point, per outside point and per nested point
    n_outside: int = 128  # test points outside the domain
    outside_margin: float = 0.25  # share of each range, per side, by which the design for them widens the domain
    dtype_check_points: int = 4  # test points simulated again in float64 and in float32 on the same random numbers
    nested_points: int = 8
    scheme_paths: int = 4_000_000  # antithetic, per row and step count
    scheme_step_factors: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)  # multiples of the teacher's own step count
    comparison_paths: int = 4_000_000  # antithetic, per scenario and teacher of a comparison
    speed_repeats: int = PUBLISHED.speed_repeats
    max_matched_paths: int = published.MAX_MATCHED_PATHS
    device: str = field(default_factory=pick_device)
    # Antithetic paths per evaluation of the illustrative anchors a --quick run builds. A full run reads its anchors from the anchors file.
    quick_anchor_paths: int = QUICK_ANCHOR_PATHS


# Below the default of the anchors module: solving the levels and the shock correlation of cev (three solves in a row per anchor)
# would otherwise outweigh a run whose other sizes are tiny.
SMOKE_ANCHOR_PATHS = 500

# Tiny sizes on the CPU: a smoke run of every stage.
QUICK = RunConfig(
    log2_draws=published.QUICK.log2_draws,
    paths_per_draw=published.QUICK.paths_per_draw,
    arch=published.QUICK.arch,
    train=published.QUICK.train,
    n_test=128,
    test_paths=2048,
    n_outside=16,
    dtype_check_points=2,
    nested_points=2,
    scheme_paths=4096,
    scheme_step_factors=(1.0, 2.0),
    comparison_paths=2048,
    speed_repeats=published.QUICK.speed_repeats,
    max_matched_paths=8192,
    device="cpu",
    quick_anchor_paths=SMOKE_ANCHOR_PATHS,
)


class Outputs:
    """Repository locations by default; everything under `root` when one is given (as scripts/train_surrogate.py)."""

    def __init__(self, root: Path | None):
        self.root = root
        self.base = root if root is not None else RESULTS
        self.model_root = self.base / "surrogate" / "teachers"

    def teacher_dir(self, name: str) -> Path:
        return self.model_root / name

    def figure(self, name: str) -> Path:
        if self.root is None:
            return figure_path(name)
        (self.root / "figures").mkdir(parents=True, exist_ok=True)
        return self.root / "figures" / name

    def table(self, name: str) -> Path:
        (self.base / "tables").mkdir(parents=True, exist_ok=True)
        return self.base / "tables" / name

    def metrics_path(self) -> Path:
        return (METRICS if self.root is None else self.root / "metrics") / f"{SECTION}.json"

    def metrics(self, data: dict, inputs: Mapping[str, str] | None = None) -> Path:
        if self.root is None:
            return save_metrics(SECTION, data, inputs=inputs)
        path = self.metrics_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return path


def log(message: str) -> None:
    print(f"[{time.perf_counter() - T_START:7.1f}s] {message}", flush=True)


def jsonable(obj: Any) -> Any:
    """Plain JSON data: string keys, lists for arrays and tuples, None for a number that is not finite."""
    if isinstance(obj, Mapping):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"no JSON form for {type(obj).__name__}")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(data), indent=2, sort_keys=True, allow_nan=False) + "\n")


def copy_leaf(doc: object, path: str) -> tuple[object, str | None]:
    """(value at the key path `path` of `doc`, None), or (None, why it cannot be read)."""
    try:
        return resolve(doc, parse_path(path)[0]), None
    except ValueProblem as problem:
        return None, str(problem)


def teacher_seeds(name: str) -> dict[str, int]:
    return {role: seed + SEED_STRIDE * TEACHER_NAMES.index(name) for role, seed in BASE_SEEDS.items()}


def simulation_device(cfg: RunConfig) -> tuple[str, torch.dtype]:
    """Device and dtype of the precise Monte Carlo runs: float32 on MPS (pair sums stay in float64 on the CPU), float64 on the CPU."""
    return ("mps", torch.float32) if cfg.device == "mps" else ("cpu", torch.float64)


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def release_device_memory(cfg: RunConfig) -> None:
    """Give back the memory the MPS allocator keeps cached after a long stage."""
    if cfg.device == "mps":
        torch.mps.empty_cache()


def pair_chunks(n_paths: int, paths_per_chunk: int = PATHS_PER_CHUNK) -> Iterator[int]:
    """Numbers of antithetic pairs simulated per call for a run of n_paths paths."""
    half, per_call = n_paths // 2, max(1, paths_per_chunk // 2)
    done = 0
    while done < half:
        m = min(per_call, half - done)
        yield m
        done += m


class PairSums:
    """Means of per-path quantities and the covariance matrix of these means, from antithetic pair averages.

    `add(q, m)`: q (2m, width), first m paths from the normals Z, last m from -Z. The pair averages are summed in float64
    on the CPU, so a run may be cut into chunks and simulated in float32."""

    def __init__(self, width: int):
        self.pairs = 0
        self.total = torch.zeros(width, dtype=torch.float64)
        self.cross = torch.zeros((width, width), dtype=torch.float64)

    def add(self, q: torch.Tensor, m: int) -> None:
        p = (0.5 * (q[:m] + q[m:])).cpu().double()
        self.pairs += m
        self.total += p.sum(dim=0)
        self.cross += p.T @ p

    def estimate(self) -> tuple[np.ndarray, np.ndarray]:
        """(means (width,), covariance of the means (width, width))."""
        mean = self.total / self.pairs
        cov = (self.cross - self.pairs * torch.outer(mean, mean)) / (self.pairs - 1) / self.pairs
        return mean.numpy(), cov.numpy()


@contextmanager
def float64_draws():
    """Inside the block, torch.randn, torch.rand and torch.poisson draw in float64 and cast to the dtype asked.

    A float32 run then uses the random numbers of the float64 one, so their difference is the arithmetic alone.
    """
    randn, rand, poisson = torch.randn, torch.rand, torch.poisson

    def cast(draw: Callable) -> Callable:
        def wrapped(*args, dtype=None, **kwargs):
            out = draw(*args, dtype=torch.float64, **kwargs)
            return out if dtype is None else out.to(dtype)

        return wrapped

    def poisson64(rates: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        return poisson(rates.double(), generator=generator).to(rates.dtype)

    torch.randn, torch.rand, torch.poisson = cast(randn), cast(rand), poisson64
    try:
        yield
    finally:
        torch.randn, torch.rand, torch.poisson = randn, rand, poisson


def legs_in_batches(teacher: Teacher, x: np.ndarray, n_paths: int, seed: int, device: str, dtype: torch.dtype, what: str) -> dict[str, np.ndarray]:
    """`mc_legs` of the rows x, a few points per call so that a long run reports its progress; point j uses seed + j."""
    t0 = time.perf_counter()
    parts = []
    for start in range(0, x.shape[0], PROGRESS_POINTS):
        parts.append(mc_legs(teacher, x[start : start + PROGRESS_POINTS], n_paths, seed + start, device=device, dtype=dtype))
        done = min(start + PROGRESS_POINTS, x.shape[0])
        if time.perf_counter() - t0 > PROGRESS_SECONDS and done < x.shape[0]:
            log(f"{teacher.name}: {what}, {done} of {x.shape[0]} points")
    return {key: np.concatenate([part[key] for part in parts]) for key in LEG_KEYS}


def linear_variance(legs: Mapping, coupon, j: int | slice = slice(None)):
    """Variance of the estimator of A + c K at coupon rate c, floored at zero (legs: the output of `mc_legs`)."""
    return np.maximum(legs["var_A"][j] + coupon**2 * legs["var_K"][j] + 2.0 * coupon * legs["cov_AK"][j], 0.0)


def features_outside(teacher: Teacher, row: np.ndarray) -> list[str]:
    """Names of the features of the row (d,) outside the domain of `teacher` (its edges count as inside), in column order."""
    lo, hi = teacher.box()
    return [name for name, value, a, b in zip(teacher.names, row, lo, hi) if not a <= value <= b]


def total_key(se_key: str) -> str:
    """Key of the total standard error beside the Monte Carlo standard error `se_key`: its `_se` becomes `_se_total`.

    A_se -> A_se_total, coupon_gap_to_bs_se_bp -> coupon_gap_to_bs_se_total_bp: the unit stays last. ValueError for a key
    that does not end in `_se` or `_se_bp`."""
    head, found, unit = se_key.rpartition("_se")
    if not (head and found and unit in ("", "_bp")):
        raise ValueError(f"{se_key!r} is not the key of a standard error: it ends neither in '_se' nor in '_se_bp'")
    return f"{head}_se_total{unit}"


def draw_labels(teacher: Teacher, x: np.ndarray, cfg: RunConfig, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Labels of the rows x and the variance of each, from `training_labels` maturity by maturity (seed + T).

    A time-stepping teacher then does not step short notes to the longest maturity of a mixed batch.
    """
    maturity = x[:, teacher.column(MATURITY_NAME)]
    y, var = np.empty((x.shape[0], 2)), np.empty((x.shape[0], 2))
    t0 = time.perf_counter()
    for t in np.unique(maturity):
        rows = np.flatnonzero(maturity == t)
        y[rows], var[rows] = training_labels(teacher, x[rows], cfg.paths_per_draw, seed + int(t), device=cfg.device)
        if time.perf_counter() - t0 > PROGRESS_SECONDS:
            log(f"{teacher.name}: labels of maturity {int(t)} done")
    if not (np.isfinite(y).all() and np.isfinite(var).all()):
        raise FloatingPointError(f"teacher {teacher.name!r}: a training label is not finite")
    return y, var


def model_description(teacher: Teacher, cfg: RunConfig, mode: str) -> dict:
    """What a saved model must say, in the layout of model.json, to stand for the teacher as it is now."""
    return jsonable(
        {
            "teacher": teacher.name,
            "features": list(teacher.names),
            "transforms": {f.name: f.transform for f in teacher.features},
            "domain": teacher.box_dict(),
            "scheme": dict(teacher.scheme),
            "architecture": asdict(replace(cfg.arch, n_inputs=teacher.dim)),
            "mode": mode,
        }
    )


def stale_reason(saved: Mapping, expected: Mapping) -> str | None:
    """None when `saved` holds every value of `expected`; otherwise the keys that differ."""
    differing = [key for key, value in expected.items() if saved.get(key) != value]
    return f"it differs in: {', '.join(differing)}" if differing else None


def fit_model(teacher: Teacher, cfg: RunConfig, seeds: Mapping[str, int], directory: Path, mode: str) -> tuple[TeacherMLP, dict]:
    n_draws = 2**cfg.log2_draws
    t0 = time.perf_counter()
    x = design(teacher, n_draws, seeds["train_design"], widen=cfg.train_margin)
    y, var = draw_labels(teacher, x, cfg, seeds["train_paths"])
    label_seconds = time.perf_counter() - t0
    log(f"{teacher.name}: labels, {n_draws} draws x {cfg.paths_per_draw} paths on {cfg.device} in {label_seconds:.1f}s")

    y_mean, y_std = y.mean(axis=0), y.std(axis=0)
    train_cfg = replace(cfg.train, seed=seeds["fit"])
    torch.manual_seed(seeds["fit"])  # the weights are drawn when the model is built
    model = TeacherMLP(teacher, y_mean, y_std, cfg.arch)
    fit = train_surrogate(model, x, y, train_cfg, cfg.device)
    val_idx, hist = fit.pop("val_index"), fit.pop("history")
    best = fit["best_epoch"] - 1
    val_mse = np.array([hist["val_loss_A"][best], hist["val_loss_K"][best]])
    floor = (var[val_idx] / y_std**2).mean(axis=0)  # label-noise part of the validation MSE
    log(f"{teacher.name}: fit, {fit['epochs_run']} epochs ({fit['stop_reason']}), best {fit['best_epoch']}, {fit['train_seconds']:.0f}s")

    reference = asdict(PUBLISHED.train)
    training = {
        "n_draws": n_draws,
        "design": "scrambled Sobol over the training box, one dimension per feature, T = lowest maturity + floor(u x number of maturities)",
        "paths_per_draw": cfg.paths_per_draw,
        "antithetic_pairs_per_draw": cfg.paths_per_draw // 2,
        "label_dtype": "float32",
        "label_device": cfg.device,
        "label_batches": "one generator per maturity T, seeded train_paths + T: the draws of a maturity are simulated together, to that maturity",
        "label_seconds": label_seconds,
        "label_noise_se": {"A_bp": float(np.sqrt(var[:, 0].mean()) * BP), "K_bp": float(np.sqrt(var[:, 1].mean()) * BP)},
        "differential_labels": False,
        "loss": "MSE on standardised [A, K], equal weights",
        "optimizer": "Adam",
        "config": asdict(train_cfg),
        "config_changes_from_published_run": {k: {"published": reference[k], "here": v} for k, v in asdict(train_cfg).items() if reference[k] != v},
        "val_mse_standardised": {"A": float(val_mse[0]), "K": float(val_mse[1])},
        "val_label_noise_floor_standardised": {"A": float(floor[0]), "K": float(floor[1])},
        "val_note": "the validation labels are as noisy as the training ones: their MSE is read against the label-noise floor beside it, and the "
        "error of the network is measured on the high-accuracy test set instead",
        **fit,
    }
    save_teacher_model(
        model,
        directory,
        jsonable(
            {
                "label": teacher.label,
                "outputs": ["A (PV of redemption leg)", "K (PV of one unit of annual coupon rate)"],
                "training_box": teacher.box_dict(cfg.train_margin),
                "product": product_description(),
                "training": training,
                "val_loss_history": hist["val_loss"],
                "lr_history": hist["lr"],
                "seeds": dict(seeds),
                "generated_by": GENERATED_BY,
                "mode": mode,
            }
        ),
    )
    model = model.cpu().eval()
    release_device_memory(cfg)
    return model, jsonable(training)


def outside_design(teacher: Teacher, n: int, margin: float, seed: int) -> np.ndarray:
    """(n, d) points outside the domain: the first n of a scrambled Sobol design over the domain widened by `margin` per side."""
    size = 2 * n
    while True:
        x = design(teacher, size, seed, widen=margin)
        outside = x[~teacher.contains(x)]
        if outside.shape[0] >= n:
            return outside[:n]
        size *= 2  # a Sobol sequence extends: the points already drawn stay the first ones


def test_legs(test: Mapping, prefix: str = "") -> dict[str, np.ndarray]:
    return {key: test[prefix + key] for key in LEG_KEYS}


def build_test_sets(teacher: Teacher, cfg: RunConfig, seeds: Mapping[str, int], directory: Path, reuse: bool) -> tuple[dict, bool]:
    """Monte Carlo legs on the domain and outside it, cached in test_set.npz. Returns (arrays, whether the cache was used).

    The cache is used only when it holds the points that would be drawn now, with the same path count and scheme.
    """
    path = directory / "test_set.npz"
    x = design(teacher, cfg.n_test, seeds["test_design"])
    x_out = outside_design(teacher, cfg.n_outside, cfg.outside_margin, seeds["outside_design"])
    scheme = json.dumps(jsonable(dict(teacher.scheme)), sort_keys=True)
    if reuse and path.exists():
        with np.load(path) as archive:
            cached = {key: archive[key] for key in archive.files}
        expected = {"paths": np.array(cfg.test_paths), "scheme": np.array(scheme), "x": x, "outside_x": x_out}
        if all(key in cached and np.array_equal(cached[key], value) for key, value in expected.items()) and TEST_SET_KEYS <= set(cached):
            return cached, True
        log(f"{teacher.name}: the cached test set does not describe this run (points, paths or scheme): simulated again")

    device, dtype = simulation_device(cfg)
    t0 = time.perf_counter()
    mc = legs_in_batches(teacher, x, cfg.test_paths, seeds["test_paths"], device, dtype, "test set")
    seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    mc_out = legs_in_batches(teacher, x_out, cfg.test_paths, seeds["outside_paths"], device, dtype, "outside points")
    outside_seconds = time.perf_counter() - t0
    data = {
        "x": x,
        "coupon": np.random.default_rng(seeds["test_coupons"]).uniform(*COUPON_RANGE, cfg.n_test),
        **mc,
        "outside_x": x_out,
        "outside_coupon": np.random.default_rng(seeds["outside_coupons"]).uniform(*COUPON_RANGE, cfg.n_outside),
        **{f"outside_{key}": value for key, value in mc_out.items()},
        "paths": np.array(cfg.test_paths),
        "seconds": np.array(seconds),
        "outside_seconds": np.array(outside_seconds),
        "device": np.array(device),
        "dtype": np.array(dtype_name(dtype)),
        "scheme": np.array(scheme),
    }
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)
    release_device_memory(cfg)
    log(f"{teacher.name}: test set, {cfg.n_test} + {cfg.n_outside} points x {cfg.test_paths} paths on {device} in {seconds + outside_seconds:.0f}s")
    return data, False


def dtype_check(teacher: Teacher, cfg: RunConfig, seeds: Mapping[str, int], test: Mapping) -> dict:
    """What float32 arithmetic does to the test labels, and whether the device of the test set agrees with the CPU.

    The first test points, rounded to float32, are simulated on the CPU in float64 and in float32 on the same random
    numbers (`float64_draws`). A test set from another device is independent of them and compared in combined standard errors."""
    n = min(cfg.dtype_check_points, cfg.n_test)
    x32 = test["x"][:n].astype(np.float32).astype(np.float64)
    ref = mc_legs(teacher, x32, cfg.test_paths, seeds["test_paths"])
    with float64_draws():
        got = mc_legs(teacher, x32, cfg.test_paths, seeds["test_paths"], dtype=torch.float32)
    diff = {leg: (got[leg] - ref[leg]) * BP for leg in ("A", "K")}
    out = {
        "n_points": n,
        "paths_per_point": cfg.test_paths,
        "points": "the first test points, rounded to float32; float64 and float32 runs on the CPU with the same random numbers "
        "(drawn in float64, cast to float32), seeds of the test set",
        "A_float32_minus_float64_bp": diff["A"],
        "K_float32_minus_float64_bp": diff["K"],
        "max_abs_A_bp": float(np.abs(diff["A"]).max()),
        "max_abs_K_bp": float(np.abs(diff["K"]).max()),
        "label_se_A_bp": np.sqrt(ref["var_A"]) * BP,
        "label_se_K_bp": np.sqrt(ref["var_K"]) * BP,
    }
    device = str(test["device"])
    if device == "cpu":
        out["device_check"] = None
        out["device_check_note"] = "the test set was simulated on the CPU in float64: there is no other device to compare with"
    else:
        z = {leg: (test[leg][:n] - ref[leg]) / np.sqrt(test[f"var_{leg}"][:n] + ref[f"var_{leg}"]) for leg in ("A", "K")}
        out["device_check"] = {
            "device": device,
            "quantity": "test-set leg minus the float64 CPU leg at the same point, in combined standard errors (independent random numbers)",
            "A_z": z["A"],
            "K_z": z["K"],
            "max_abs_z": float(max(np.abs(z["A"]).max(), np.abs(z["K"]).max())),
        }
    return out


def zone_stats(errors: dict, mask: np.ndarray) -> dict | None:
    """Error statistics over the points of `mask`; None for an empty zone."""
    return summarise(errors, mask) if mask.any() else None


def accuracy(model: TeacherMLP, teacher: Teacher, cfg: RunConfig, test: Mapping) -> tuple[dict, dict]:
    """Errors of the network against the test labels, in bp: the whole domain, its interior, its boundary, and outside it."""
    x, x_out = test["x"], test["outside_x"]
    legs = test_legs(test)
    errs = test_errors(predict(model, x), legs, test["coupon"], TARGET_PRICE)
    boundary = boundary_mask(teacher, x, BOUNDARY_FRACTION)
    maturity = x[:, teacher.column(MATURITY_NAME)]
    by_maturity = {}
    for t in np.unique(maturity).astype(int):
        m = maturity == t
        by_maturity[str(t)] = {k: {"n": int(m.sum()), "rmse": s["rmse"], "rmse_noise_adjusted": s["rmse_noise_adjusted"]} for k, s in summarise(errs, m).items()}
    errs_out = test_errors(predict(model, x_out), test_legs(test, "outside_"), test["outside_coupon"], TARGET_PRICE)
    beyond = ~teacher.contains(x_out, cfg.train_margin)
    fair = (TARGET_PRICE - legs["A"]) / legs["K"]
    res = {
        "all": summarise(errs),
        "interior": zone_stats(errs, ~boundary),
        "boundary": zone_stats(errs, boundary),
        "n_interior": int((~boundary).sum()),
        "n_boundary": int(boundary.sum()),
        "boundary_rule": f"an input within {BOUNDARY_FRACTION:.0%} of its range from an edge of the domain (for the maturity: its two end values)",
        "by_maturity": by_maturity,
        "fair_coupon_mc_range": [float(fair.min()), float(fair.max())],
        "outside": summarise(errs_out),
        "outside_beyond_training_box": zone_stats(errs_out, beyond),
        "n_outside": int(x_out.shape[0]),
        "n_outside_beyond_training_box": int(beyond.sum()),
        "outside_rule": f"points of a scrambled Sobol design over the domain widened by {cfg.outside_margin:.0%} of each range per side (within the "
        "hard limits) that lie outside the domain; those beyond the training box were not seen in training at all",
    }
    return res, errs


def mc_price(teacher: Teacher, x: np.ndarray, n_paths: int, coupon: float, seed: int) -> float:
    """Price of the row x at `coupon` by the teacher's Monte Carlo on the CPU in float64, the pricer timed against the network."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    xt = torch.as_tensor(x, dtype=torch.float64)
    total, done = 0.0, 0
    while done < n_paths:
        m = min(PATHS_PER_CHUNK, n_paths - done)
        a, k = path_legs(teacher, xt, m, g)
        total += float((a + coupon * k).sum())
        done += m
    return total / n_paths


def speed(teacher: Teacher, model: TeacherMLP, cfg: RunConfig, seeds: Mapping[str, int], point: Mapping[str, float], accuracy_all: Mapping, price_se_bp: np.ndarray) -> dict:
    """Network against the teacher's Monte Carlo at equal precision, at the teacher's anchor of the base scenario (rule `PRIMARY_RULE`)."""
    rule = replace(PUBLISHED, test_paths=cfg.test_paths)
    n_match, capped = published.matched_paths(rule, accuracy_all["price"]["rmse_noise_adjusted"], price_se_bp)
    capped = capped or n_match > cfg.max_matched_paths
    n_match = max(4, min(n_match, cfg.max_matched_paths) // 2 * 2)
    x1 = feature_row(teacher, point)[None, :]
    reps, nn_reps = cfg.speed_repeats, max(20, 30 * cfg.speed_repeats)
    res: dict = {
        "timing_point": dict(point),
        "timing_point_source": f"the teacher's anchor of the base scenario under the rule {PRIMARY_RULE!r} ({COMPARISON_KEYS[PRIMARY_RULE]}.base_scenario)",
        "coupon": TIMING_COUPON,
        "timing_rule": "best (minimum) of N repeats after a warm-up call",
        "mc_repeats": reps,
        "nn_single_repeats": nn_reps,
        "load_average_1m_before": os.getloadavg()[0],
        "mc_matched_paths": n_match,
        "mc_matched_capped": bool(capped),
        "mc_matched_cap": min(cfg.max_matched_paths, published.MAX_MATCHED_PATHS),
        "mc_matched_rule": "test_paths x mean(test price SE^2) / (noise-adjusted price RMSE)^2, at most mc_matched_cap (scripts/train_surrogate.py: matched_paths)",
        "mc_dtype": "float64",
        "nn_dtype": "float32",
    }
    res["mc_matched_cpu_float64_seconds"] = timed(lambda: mc_price(teacher, x1, n_match, TIMING_COUPON, seeds["speed_paths"]), reps)
    leg = mc_legs(teacher, x1, n_match, seeds["speed_paths"])
    res["mc_matched_price_se_bp"] = float(np.sqrt(linear_variance(leg, TIMING_COUPON, 0)) * BP)
    model = model.cpu().eval()
    with torch.no_grad():
        x1t = torch.as_tensor(x1, dtype=torch.float32)
        c1 = torch.tensor([TIMING_COUPON], dtype=torch.float32)
        res["nn_single_cpu_seconds"] = timed(lambda: model.price(x1t, c1), nn_reps)
    res["speedup_mc_matched_cpu_over_nn_single_cpu"] = res["mc_matched_cpu_float64_seconds"] / res["nn_single_cpu_seconds"]
    res["load_average_1m_after"] = os.getloadavg()[0]
    res["hardware"] = published.hardware()
    return res


def nested_bs_check(teacher: Teacher, model: TeacherMLP, cfg: RunConfig, seeds: Mapping[str, int]) -> dict:
    """The teacher at its Black-Scholes limit against the Black-Scholes teacher, and the network against these legs.

    Points: the first of a Sobol design over the Black-Scholes domain whose image by `teacher.bs_limit` lies in the
    teacher's domain. The two runs use different seeds, so the difference is read in combined standard errors."""
    bs = get_teacher(BS_NAME)
    candidates = design(bs, NESTED_CANDIDATES, seeds["nested_design"])
    rows = teacher.bs_limit(candidates)
    inside = teacher.contains(rows)
    points, rows = candidates[inside][: cfg.nested_points], rows[inside][: cfg.nested_points]
    if points.shape[0] == 0:
        return {"n_points": 0, "note": "no Black-Scholes point drawn maps into the teacher's domain"}
    device, dtype = simulation_device(cfg)
    ref = mc_legs(bs, points, cfg.test_paths, seeds["nested_bs_paths"])
    got = mc_legs(teacher, rows, cfg.test_paths, seeds["nested_paths"], device=device, dtype=dtype)
    z = {leg: (got[leg] - ref[leg]) / np.sqrt(got[f"var_{leg}"] + ref[f"var_{leg}"]) for leg in ("A", "K")}
    errs = test_errors(predict(model, rows), ref, np.full(points.shape[0], TIMING_COUPON), TARGET_PRICE)
    return {
        "n_points": int(points.shape[0]),
        "paths_per_point": cfg.test_paths,
        "bs_points": points,
        "teacher_points": rows,
        "bs_features": list(bs.names),
        "teacher_device": device,
        "teacher_dtype": dtype_name(dtype),
        "bs_device": "cpu",
        "bs_dtype": "float64",
        "quantity": "teacher leg at its Black-Scholes limit minus the Black-Scholes leg, in combined standard errors (independent random numbers)",
        "A_z": z["A"],
        "K_z": z["K"],
        "max_abs_z": float(max(np.abs(z["A"]).max(), np.abs(z["K"]).max())),
        "A_difference_bp": (got["A"] - ref["A"]) * BP,
        "K_difference_bp": (got["K"] - ref["K"]) * BP,
        "network_error_bp": summarise(errs),
        "network_note": f"the teacher's network at these points against the Black-Scholes legs (price at a coupon of {TIMING_COUPON:.0%}); "
        "the Black-Scholes limit sits on an edge of the teacher's domain",
    }


def stress_rows(teacher: Teacher, base: Mapping[str, float]) -> dict[str, dict[str, float]]:
    """Rows of the scheme check by name: the base anchor, then the base anchor with features moved to an edge of the domain."""
    edges = {f.name: {"lo": f.lo, "hi": f.hi} for f in teacher.features}
    rows = {"base_anchor": dict(base)}
    for name, moves in SCHEME_STRESS.get(teacher.name, {}).items():
        rows[name] = {**base, **{feature: edges[feature][edge] for feature, edge in moves.items()}}
    return rows


def scheme_run(sample_assets: Callable, teacher: Teacher, row: np.ndarray, steps_per_year: int, n_paths: int, seed: int, device: str, dtype: torch.dtype) -> dict:
    """Single-asset European values and the legs of the note for one row and one step count, with standard errors.

    The digital P(perf < level) and the put E[max(level - perf, 0)] (undiscounted, per unit of the initial level) are averaged
    over the three assets of a path, at year 1 and at maturity; the legs use the worst of three."""
    maturity = int(round(row[teacher.column(MATURITY_NAME)]))
    levels = (float(row[teacher.column("barrier")]), PAYOFF_RULES["coupon_barrier"], PAYOFF_RULES["autocall_trigger"])
    dates = sorted({0, maturity - 1})  # year 1 and maturity
    g = torch.Generator(device=device).manual_seed(seed)
    xt = torch.as_tensor(row[None, :], dtype=dtype, device=device)
    lv = torch.as_tensor(levels, dtype=dtype, device=device)
    mat = torch.full((1, 1), maturity, dtype=torch.int64, device=device)
    barrier, rate = (xt[:, teacher.column(name)][:, None] for name in ("barrier", "rate"))
    n_cells = len(dates) * len(levels)
    sums = PairSums(2 * n_cells + 2)
    for m in pair_chunks(n_paths):
        perf = sample_assets(xt, maturity, 2 * m, g, True, steps_per_year=steps_per_year)  # (3, 1, 2m, maturity)
        at_dates = torch.stack([perf[:, 0, :, i] for i in dates], dim=-1)  # (3, 2m, n_dates)
        shortfall = lv - at_dates[..., None]  # (3, 2m, n_dates, n_levels)
        digital = (shortfall > 0).to(dtype).mean(dim=0).reshape(2 * m, n_cells)
        put = torch.clamp(shortfall, min=0.0).mean(dim=0).reshape(2 * m, n_cells)
        a, k = discounted_legs(perf.amin(dim=0), mat, barrier, rate, **PAYOFF_RULES)  # (1, 2m) each
        sums.add(torch.cat([digital, put, a.T, k.T], dim=1), m)
    mean, cov = sums.estimate()
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    shape = (len(dates), len(levels))
    a, k = mean[-2], mean[-1]
    coupon = (TARGET_PRICE - a) / k
    coupon_var = max(cov[-2, -2] + coupon**2 * cov[-1, -1] + 2.0 * coupon * cov[-2, -1], 0.0) / k**2  # delta method: dc = -(dA + c dK) / K
    return {
        "levels": list(levels),
        "dates_years": [i + 1 for i in dates],
        "digital": mean[:n_cells].reshape(shape),
        "digital_se": se[:n_cells].reshape(shape),
        "put": mean[n_cells : 2 * n_cells].reshape(shape),
        "put_se": se[n_cells : 2 * n_cells].reshape(shape),
        "A": float(a),
        "A_se": float(se[-2]),
        "K": float(k),
        "K_se": float(se[-1]),
        "fair_coupon": float(coupon),
        "fair_coupon_se": float(math.sqrt(coupon_var)),
    }


def scheme_shares(teacher: Teacher, row: np.ndarray, n_paths: int, seed: int, device: str, dtype: torch.dtype) -> dict[str, float]:
    """Shares of path-steps in the special branches of a scheme, at the teacher's own step count.

    cev: steps that start outside the log-moneyness window and steps where the volatility cap binds; heston and bates: steps
    in the exponential branch of QE and steps without the exact martingale correction. None measures the scheme error: a
    log-Euler step is exact where the vol is constant along it."""
    n_obs = int(round(row[teacher.column(MATURITY_NAME)]))
    xt = torch.as_tensor(row[None, :], dtype=dtype, device=device)
    steps = teacher.scheme.get("steps_per_year")
    if teacher.name == "cev":
        cev = import_module("autocall.surrogate.teachers.cev")
        counted = {"window_share": cev.window_share, "cap_share": cev.cap_share}  # each on its own generator with the same seed, so on the same paths
        return {key: float(share(xt, n_obs, n_paths, torch.Generator(device=device).manual_seed(seed), steps_per_year=steps)[0]) for key, share in counted.items()}
    if teacher.name in ("heston", "bates"):
        heston = import_module("autocall.surrogate.teachers.heston")
        columns = [teacher.column(name) for name in heston.TEACHER.names]
        shares = heston.qe_branch_shares(xt[:, columns], n_obs, n_paths, torch.Generator(device=device).manual_seed(seed), steps_per_year=steps)
        return {"exponential_branch_share": float(shares["exponential"][0]), "gaussian_fallback_share": float(shares["fallback"][0])}
    return {}


def scheme_limit(steps: Sequence[int], values: Sequence[float], errors: Sequence[float], default: int, finest: int) -> dict:
    """Fair coupon as the step goes to zero, from a convergence table, and the bias left at `default` and `finest` (bp per annum).

    Weighted least squares (weights 1 / se^2) of value = limit + c1 / n + c2 / n^2 + ... up to the power EXTRAPOLATION_ORDER,
    n the steps per year; chi2 says whether the rows follow it. Needs one row more than coefficients, each with a positive se."""
    n, y, se = (np.asarray(v, dtype=float) for v in (steps, values, errors))
    needed = EXTRAPOLATION_ORDER + 2  # coefficients plus one degree of freedom
    terms = " + ".join("c1 / n" if k == 1 else f"c{k} / n^{k}" for k in range(1, EXTRAPOLATION_ORDER + 1))
    model = f"fair coupon = limit + {terms}, n the steps per year; weighted least squares on the rows of the table (independent simulations, weights 1 / se^2)"
    if n.size < needed:
        return {"applies": False, "model": model, "reason": f"the fit needs {needed} step counts at least, the table has {n.size}"}
    if not (np.isfinite(y).all() and np.isfinite(se).all() and (se > 0.0).all()):
        return {"applies": False, "model": model, "reason": "a row of the table has no finite fair coupon with a positive standard error"}
    coarsest = n.min()
    powers = lambda m: np.array([(coarsest / m) ** k for k in range(EXTRAPOLATION_ORDER + 1)])  # noqa: E731
    design = np.stack([powers(m) for m in n]) / se[:, None]
    cov = np.linalg.inv(design.T @ design)  # covariance of the coefficients, rows independent
    coef = cov @ design.T @ (y / se)
    out: dict = {
        "applies": True,
        "model": model,
        "chi2": float(((design @ coef - y / se) ** 2).sum()),
        "degrees_of_freedom": int(n.size - (EXTRAPOLATION_ORDER + 1)),
        "limit": float(coef[0]),
        "limit_se": float(math.sqrt(cov[0, 0])),
    }
    for name, m in (("default", default), ("reference", finest)):
        weights = powers(float(m))
        weights[0] = 0.0  # fitted value at m steps per year minus the limit
        out[f"{name}_minus_limit_bp"] = float(weights @ coef) * BP
        out[f"{name}_minus_limit_se_bp"] = float(math.sqrt(max(weights @ cov @ weights, 0.0))) * BP
    return out


def scheme_check(teacher: Teacher, cfg: RunConfig, seeds: Mapping[str, int], base: Mapping[str, float]) -> dict:
    """Convergence of a time-stepping teacher over the steps per year: each step count against the finest.

    Rows: the base anchor under `PRIMARY_RULE` and the stress points `SCHEME_STRESS`. Runs are independent, so a difference
    carries both standard errors; the finest grid is a reference, not the limit (`scheme_limit` estimates its bias)."""
    default = teacher.scheme.get("steps_per_year")
    if not isinstance(default, (int, np.integer)):
        return {"applies": False, "reason": f"scheme {teacher.scheme['kind']!r}: sampled at the annual dates without time stepping, no discretisation error"}
    default = int(default)
    steps = sorted({max(1, int(round(factor * default))) for factor in cfg.scheme_step_factors} | {default})
    finest = steps[-1]
    device, dtype = simulation_device(cfg)
    sample_assets = import_module(f"autocall.surrogate.teachers.{teacher.name}").sample_assets
    share_paths = max(4, min(cfg.scheme_paths, SHARE_PATHS) // 2 * 2)
    points = []
    for p, (name, features) in enumerate(stress_rows(teacher, base).items()):
        row = feature_row(teacher, features)
        runs = {n: scheme_run(sample_assets, teacher, row, n, cfg.scheme_paths, seeds["scheme_paths"] + SCHEME_SEED_STEP * p + s, device, dtype) for s, n in enumerate(steps)}
        ref = runs[finest]
        table = []
        for n in steps:
            run = runs[n]
            entry = {"steps_per_year": n, "is_default": n == default, "is_reference": n == finest}
            for key in ("digital", "put"):
                entry[key], entry[f"{key}_se"] = run[key], run[f"{key}_se"]
                entry[f"{key}_minus_reference_bp"] = (run[key] - ref[key]) * BP
                entry[f"{key}_minus_reference_se_bp"] = np.hypot(run[f"{key}_se"], ref[f"{key}_se"]) * BP
            for key in ("A", "K", "fair_coupon"):
                entry[key], entry[f"{key}_se"] = run[key], run[f"{key}_se"]
                entry[f"{key}_minus_reference_bp"] = (run[key] - ref[key]) * BP
                entry[f"{key}_minus_reference_se_bp"] = math.hypot(run[f"{key}_se"], ref[f"{key}_se"]) * BP
            if n == finest:  # the reference against itself
                for key in ("digital", "put"):
                    entry[f"{key}_minus_reference_se_bp"] = np.zeros_like(run[key])
                for key in ("A", "K", "fair_coupon"):
                    entry[f"{key}_minus_reference_se_bp"] = 0.0
            table.append(entry)
        at_default = next(entry for entry in table if entry["is_default"])
        limit = scheme_limit(steps, [runs[n]["fair_coupon"] for n in steps], [runs[n]["fair_coupon_se"] for n in steps], default, finest)
        points.append(
            {
                "name": name,
                "features": dict(features),
                "inside_domain": bool(teacher.contains(row[None, :])[0]),
                "levels": ref["levels"],
                "dates_years": ref["dates_years"],
                "branch_shares_at_default": scheme_shares(teacher, row, share_paths, seeds["scheme_paths"] + SCHEME_SEED_STEP * p + len(steps), device, dtype),
                "rows": table,
                "default_minus_reference": {
                    "max_abs_digital_bp": float(np.abs(at_default["digital_minus_reference_bp"]).max()),
                    "max_abs_put_bp": float(np.abs(at_default["put_minus_reference_bp"]).max()),
                    "fair_coupon_bp": at_default["fair_coupon_minus_reference_bp"],
                    "fair_coupon_se_bp": at_default["fair_coupon_minus_reference_se_bp"],
                },
                "extrapolation": limit,
            }
        )
        kept = f"; the reference keeps {limit['reference_minus_limit_bp']:+.1f} +/- {limit['reference_minus_limit_se_bp']:.1f} bp of coupon by extrapolation" if limit["applies"] else ""
        log(f"{teacher.name}: scheme check, point {name!r} done{kept}")
    return {
        "applies": True,
        "kind": teacher.scheme["kind"],
        "default_steps_per_year": default,
        "steps_per_year": steps,
        "reference_steps_per_year": finest,
        "paths_per_run": cfg.scheme_paths,
        "device": device,
        "dtype": dtype_name(dtype),
        "payoffs": "digital = P(perf < level) and put = E[max(level - perf, 0)] of one asset (undiscounted, per unit of the initial level; mean of the "
        "three assets within a path), arrays indexed [date][level]; A, K and the fair coupon at the target price are those of the note on the worst of the three",
        "differences": "value minus the value on the finest grid (reference), in bp (probability, price per unit of notional, coupon per annum); "
        "independent simulations: the standard error is the root of the two squared errors",
        "stress_points": f"the teacher's anchor of the base scenario under the rule {PRIMARY_RULE!r}, then the same row with the named features on an edge of the domain",
        "branch_shares": "shares of the path-steps of the default grid in the special branches of the scheme. cev: window_share, steps that start outside the "
        "log-moneyness window, where the local volatility is frozen at its edge value, and cap_share, steps at which the cap binds (a guard); neither measures "
        "the discretisation error, which arises where the volatility moves within a step. heston, bates: exponential branch of the QE scheme, and steps "
        "without the exact martingale correction",
        "reference": "the finest grid is a reference, not the limit of the step going to zero. points[].extrapolation fits the fair coupons of the table "
        "(model and chi2 beside it) and gives reference_minus_limit_bp, the bias the reference itself keeps, and default_minus_limit_bp, the bias of the "
        "default grid against the limit. Where reference_minus_limit_bp is several standard errors from zero the reference is not converged, and "
        "default_minus_reference understates the bias of the default grid by that much",
        "points": points,
    }


def run_teacher(teacher: Teacher, cfg: RunConfig, out: Outputs, mode: str, base_point: Mapping[str, float], reuse_model: bool, reuse_test_set: bool) -> dict:
    """Every stage of one teacher; the finished block is written to its block.json and returned (plain JSON data)."""
    name, directory, seeds = teacher.name, out.teacher_dir(teacher.name), teacher_seeds(teacher.name)
    timings: dict = {}
    reused_stages: dict = {}
    t_all = time.perf_counter()

    t = time.perf_counter()
    model, training, reused_model = None, None, False
    if reuse_model and (directory / "model.pt").exists() and (directory / "model.json").exists():
        saved_model, info = load_teacher_model(directory)
        why = stale_reason(info, model_description(teacher, cfg, mode))
        if why is None:
            model, training, reused_model = saved_model, info["training"], True
            reused_stages["training_labels"], reused_stages["training_fit"] = training.get("label_seconds"), training.get("train_seconds")
        else:
            log(f"{name}: the saved model is not reused ({why}): trained again")
    if model is None or training is None:
        model, training = fit_model(teacher, cfg, seeds, directory, mode)
    timings["model_load" if reused_model else "training_stage"] = time.perf_counter() - t

    t = time.perf_counter()
    test, reused_test = build_test_sets(teacher, cfg, seeds, directory, reuse_test_set)
    if reused_test:
        timings["test_set_load"] = time.perf_counter() - t
        reused_stages["test_set_mc"] = float(test["seconds"]) + float(test["outside_seconds"])
    else:
        timings["test_set_mc"] = float(test["seconds"]) + float(test["outside_seconds"])

    t = time.perf_counter()
    check = dtype_check(teacher, cfg, seeds, test)
    timings["dtype_check"] = time.perf_counter() - t

    t = time.perf_counter()
    acc, errs = accuracy(model, teacher, cfg, test)
    timings["accuracy"] = time.perf_counter() - t
    log(f"{name}: accuracy (bp), " + ", ".join(f"{k} {v['rmse']:.2f} ({v['rmse_noise_adjusted']:.2f} noise-adjusted)" for k, v in acc["all"].items()))

    t = time.perf_counter()
    spd = speed(teacher, model, cfg, seeds, base_point, acc["all"], errs["price"][1])
    timings["speed"] = time.perf_counter() - t

    t = time.perf_counter()
    nested = nested_bs_check(teacher, model, cfg, seeds)
    timings["nested_bs_check"] = time.perf_counter() - t

    t = time.perf_counter()
    scheme = scheme_check(teacher, cfg, seeds, base_point)
    timings["scheme_check"] = time.perf_counter() - t

    timings["total"] = time.perf_counter() - t_all
    timings["reused_not_in_total"] = reused_stages
    block = {
        **teacher.as_dict(),
        "n_inputs": teacher.dim,
        "training_box": teacher.box_dict(cfg.train_margin),
        "architecture": {
            **asdict(model.arch),
            "n_parameters": int(sum(p.numel() for p in model.net.parameters())),
            "inputs": "the teacher's features in column order, each correlation replaced by sqrt(1 - x), every column mapped affinely to [-1, 1] over "
            "the domain; the maturity enters as a number",
            "outputs": "[A, K], standardised with the training label mean and sd",
        },
        "training": training,
        "reused_model": reused_model,
        "test_set": {
            "n_points": int(test["x"].shape[0]),
            "n_outside_points": int(test["outside_x"].shape[0]),
            "design": "scrambled Sobol over the domain (seed independent of training); the outside points are described in accuracy_bp.outside_rule",
            "paths_per_point": int(test["paths"]),
            "antithetic": True,
            "device": str(test["device"]),
            "dtype": str(test["dtype"]),
            "pair_sums": "float64 on the CPU",
            "seed": "seed + point index, independent across points",
            "coupon": f"uniform in [{COUPON_RANGE[0]:g}, {COUPON_RANGE[1]:g}] per point for the price error",
            "seconds": float(test["seconds"]),
            "outside_seconds": float(test["outside_seconds"]),
            "reused_cache": reused_test,
            "dtype_check": check,
        },
        "accuracy_bp": acc,
        "speed": spd,
        "nested_bs_check": nested,
        "scheme_check": scheme,
        "seeds": dict(seeds),
        "mode": mode,
        "generated_by": GENERATED_BY,
        "timings_seconds": timings,
    }
    block = jsonable(block)
    write_json(directory / "block.json", block)
    release_device_memory(cfg)
    log(f"{name}: block written ({timings['total']:.0f}s)")
    return block


def block_description(teacher: Teacher, mode: str) -> dict:
    """What a cached block must say to stand for the teacher as it is now."""
    return jsonable({"name": teacher.name, "features": list(teacher.names), "domain": teacher.box_dict(), "scheme": dict(teacher.scheme), "mode": mode, "generated_by": GENERATED_BY})


def cached_block(directory: Path, teacher: Teacher, mode: str) -> tuple[dict | None, str | None]:
    """(the block of block.json, None) when it describes the teacher as it is now, else (None, why not)."""
    path = directory / "block.json"
    try:
        block = json.loads(path.read_text())
    except OSError:
        return None, "no finished block (block.json absent): run the script for this teacher"
    except ValueError as err:
        return None, f"block.json is not valid JSON ({err})"
    why = stale_reason(block, block_description(teacher, mode)) if isinstance(block, dict) else "it is not a JSON object"
    return (block, None) if why is None else (None, f"block.json does not describe the teacher of this run ({why}): run the script for this teacher")


# Anchors


def load_anchors(quick: bool, cfg: RunConfig) -> tuple[dict, dict, dict[str, str]]:
    """(block of `build_anchors`, where it comes from, fingerprints for the provenance of the metrics).

    Quick mode builds the anchors from the illustrative parameters, with `cfg.quick_anchor_paths` paths per evaluation.
    Full mode reads results/metrics/teacher_anchors.json; SystemExit when the file is absent or laid out differently."""
    if quick:
        block = build_anchors(ILLUSTRATIVE_PARAMETERS, n_paths=cfg.quick_anchor_paths)
        source = {
            "kind": "illustrative",
            "file": None,
            "parameters_are_illustrative": True,
            "monte_carlo": dict(block["monte_carlo"]),
            "note": "autocall.surrogate.teachers.anchors.ILLUSTRATIVE_PARAMETERS: typed round values fitted to nothing, never to be quoted; the levels are "
            "solved here with the few paths of a quick run (monte_carlo.paths)",
        }
        return block, source, {}
    path = METRICS / f"{ANCHORS_SECTION}.json"
    try:
        doc = load_metrics(ANCHORS_SECTION)
        block = anchors_from_metrics(doc)
    except FileNotFoundError:
        raise SystemExit(f"{path} not found: {ANCHORS_HINT}, then run {GENERATED_BY} again (a --quick run needs no anchors file)") from None
    except ValueError as err:  # invalid JSON, or a block laid out differently
        raise SystemExit(f"{path}: {err}") from None
    sha = file_sha256(path)
    source = {
        "kind": "metrics file",
        "file": f"{ANCHORS_SECTION}.json",
        "sha256": sha,
        "generated_by": doc.get("generated_by"),
        "mode": doc.get("mode"),
        "valuation_date": doc.get("valuation_date"),
        "parameters_are_illustrative": bool(block.get("parameters_are_illustrative", False)),
        "monte_carlo": dict(block["monte_carlo"]),
    }
    if source["parameters_are_illustrative"] or source["mode"] == "quick":
        log(f"warning, {path.name} holds illustrative or quick-run anchors: the comparisons of this run are not to be quoted")
    return block, source, ({ANCHORS_SECTION: sha} if sha else {})


def base_scenario_name(anchors: Mapping) -> str:
    """Name of the scenario the per-teacher stages and the summary use: `BASE_SCENARIO` when present, else the first one."""
    names = [scenario["name"] for scenario in anchors[SCENARIO_KEYS[PRIMARY_RULE]]]
    return BASE_SCENARIO if BASE_SCENARIO in names else names[0]


def anchor_features(anchors: Mapping, scenario_name: str, teacher_name: str, rule: str = PRIMARY_RULE) -> dict[str, float]:
    scenario = next(s for s in anchors[SCENARIO_KEYS[rule]] if s["name"] == scenario_name)
    return dict(scenario["teachers"][teacher_name]["features"])


def anchor_breaches(anchors: Mapping) -> list[dict]:
    """The anchors whose rule could not be met, under either rule, as {"rule", "scenario", "teacher", "breaches": sentences}.

    The anchors module uses the nearest valid point there, and the comparison prices that point.
    """
    return [
        {"rule": rule, "scenario": scenario["name"], "teacher": name, "breaches": list(scenario["teachers"][name]["breaches"])}
        for rule in RULE_NAMES
        for scenario in anchors[SCENARIO_KEYS[rule]]
        for name in TEACHER_NAMES
        if scenario["teachers"][name]["breaches"]
    ]


def solved_inputs(given: Mapping) -> dict[str, tuple[float, float]]:
    """{input: (value, standard error)} of the inputs of an anchor (a teacher's entry) that are Monte Carlo estimates.

    "level" when level_se is positive (0 is a closed form, null a missed rule priced as given); "shock_correlation" when
    correlation_solve has one (cev only). Same order as the arguments of `match`."""
    found = {"level": (given["level"], given["level_se"])}
    solve = given["correlation_solve"]
    if solve is not None:
        found["shock_correlation"] = (solve["shock_correlation"], solve["shock_correlation_se"])
    return {key: (float(value), float(se)) for key, (value, se) in found.items() if se is not None and se > 0.0}


def input_moves(teacher: Teacher, bs_point: Mapping[str, float], params: ModelParameters, given: Mapping, settings: Mapping) -> dict[str, dict]:
    """Where each solved input of an anchor moves for the slopes of the comparison, by side "down" and "up", and the moves refused.

    A level s moves to s (1 -/+ LEVEL_BUMP), a shock correlation by -/+ SHOCK_CORRELATION_BUMP, and the moved anchor is
    `match` there. A side is refused when the input leaves the bracket of its solve, the map refuses it, the anchor leaves
    the hard limits, or its breach count changes (a kink of the map a finite difference must not cross). ValueError when
    the entry's features are not those the map gives at its recorded inputs."""
    inputs = solved_inputs(given)
    if not inputs:
        return {}
    name = teacher.name
    level = float(given["level"])
    shock = None if given["correlation_solve"] is None else float(given["correlation_solve"]["shock_correlation"])
    centre = match(name, bs_point, params, level, shock)
    differing = [n for n in teacher.names if not math.isclose(centre.features[n], given["features"][n], rel_tol=MAP_TOLERANCE, abs_tol=MAP_TOLERANCE)]
    if differing:
        raise ValueError(
            f"teacher {name!r}: the features {', '.join(differing)} of the anchor are not those its map gives at the recorded level"
            f"{'' if shock is None else ' and shock correlation'} with the parameters of the anchors: {ANCHORS_HINT}"
        )
    hard = [(f.hard_lo, f.hard_hi) for f in teacher.features]
    brackets = {
        "level": tuple(float(edge) * float(bs_point["sigma"]) for edge in settings["level_bracket"]),
        "shock_correlation": (float(bs_point["rho"]), float(settings["correlation_bracket"][1])),
    }
    plan: dict[str, dict] = {}
    for key, (value, se) in inputs.items():
        bump = LEVEL_BUMP * value if key == "level" else SHOCK_CORRELATION_BUMP
        lo, hi = brackets[key]
        move: dict = {"value": value, "se": se, "bump": bump, "values": {}, "rows": {}, "refused": {}}
        for side, sign in SIDES.items():
            moved = value + sign * bump
            move["values"][side] = moved
            if not lo <= moved <= hi:
                move["refused"][side] = f"{moved:.6g} leaves the bracket of the solve, [{lo:.6g}, {hi:.6g}]"
                continue
            try:
                anchor = match(name, bs_point, params, moved if key == "level" else level, shock if key == "level" else moved)
            except ValueError as err:
                move["refused"][side] = f"the map refuses {moved:.6g} ({err})"
                continue
            row = feature_row(teacher, anchor.features)
            beyond = [n for n, x, (a, b) in zip(teacher.names, row, hard) if not a <= x <= b]
            if beyond:
                move["refused"][side] = f"at {moved:.6g} the anchor leaves the hard limits of the teacher in {', '.join(beyond)}"
            elif len(anchor.breaches) != len(centre.breaches):
                move["refused"][side] = f"at {moved:.6g} the anchor has {len(anchor.breaches)} breach(es) of its map, the anchor itself {len(centre.breaches)}: the map is clipped in between"
            else:
                move["rows"][side] = row
        plan[key] = move
    return plan


def preflight(anchors: Mapping, cfg: RunConfig) -> list[dict]:
    """Simulate every anchor of both rules, every scheme-check row and every moved anchor with a few paths, so that a row a
    sampler refuses stops the run before the long stages; SystemExit lists every failure, on the CPU or the run's device.

    Returns the anchors outside the domain of their teacher as {"rule", "scenario", "teacher", "features": names outside}."""
    devices = {("cpu", torch.float64), simulation_device(cfg)}
    base = base_scenario_name(anchors)
    params = ModelParameters.from_dict(anchors["parameters"])
    failures, outside = [], []

    def dry_run(teacher: Teacher, row: np.ndarray) -> None:
        """`mc_legs` of the row on every device; FloatingPointError for legs that are not finite."""
        for device, dtype in sorted(devices, key=str):
            legs = mc_legs(teacher, row[None, :], PREFLIGHT_PATHS, teacher_seeds(teacher.name)["preflight_paths"], device=device, dtype=dtype)
            if not all(np.isfinite(legs[key]).all() for key in LEG_KEYS):
                raise FloatingPointError(f"legs that are not finite on {device}")

    refusals = (ValueError, ArithmeticError, RuntimeError, TypeError)
    for rule in RULE_NAMES:
        for scenario in anchors[SCENARIO_KEYS[rule]]:
            for name in TEACHER_NAMES:
                teacher, given = get_teacher(name), scenario["teachers"][name]
                where = f"rule {rule!r}, scenario {scenario['name']!r}, teacher {name!r}"
                rows = {"anchor": given["features"]}
                if rule == PRIMARY_RULE and scenario["name"] == base and name != BS_NAME:
                    rows.update({f"scheme check {key!r}": row for key, row in stress_rows(teacher, rows["anchor"]).items() if key != "base_anchor"})
                simulated = True
                for what, features in rows.items():
                    try:
                        row = feature_row(teacher, features)
                        dry_run(teacher, row)
                    except refusals as err:
                        failures.append(f"{where}, {what}: {type(err).__name__}: {err}")
                        simulated = simulated and what != "anchor"
                        continue
                    names = features_outside(teacher, row)
                    if what == "anchor" and names:
                        outside.append({"rule": rule, "scenario": scenario["name"], "teacher": name, "features": names})
                if not simulated:
                    continue
                try:
                    moves = input_moves(teacher, scenario["bs"], params, given, anchors["monte_carlo"])
                except refusals as err:
                    failures.append(f"{where}, moves of its solved inputs: {type(err).__name__}: {err}")
                    continue
                for key, move in moves.items():
                    for side, row in move["rows"].items():
                        try:
                            dry_run(teacher, row)
                        except refusals as err:
                            failures.append(f"{where}, anchor with its {key.replace('_', ' ')} moved {side}: {type(err).__name__}: {err}")
    if failures:
        raise SystemExit("the anchors cannot be simulated; nothing was computed:\n  " + "\n  ".join(failures))
    return outside


# Comparison across teachers


def load_networks(out: Outputs, cfg: RunConfig, mode: str, quick: bool) -> tuple[dict, dict[str, str]]:
    """({teacher name: its network}, {teacher name: why it has none}) for the six teachers.

    The five new teachers: the model saved under the output folder, when it describes the teacher as it is now.
    bs: the published network of results/surrogate, which a quick run does not read."""
    networks, missing = {}, {}
    for name in TEACHER_NAMES:
        if name == BS_NAME:
            directory = RESULTS / "surrogate"
            if quick:
                missing[name] = "a quick run does not read the published Black-Scholes network"
            elif not ((directory / "model.pt").exists() and (directory / "model.json").exists()):
                missing[name] = "results/surrogate/model.pt or model.json is absent: run scripts/train_surrogate.py"
            else:
                networks[name] = load_surrogate(directory)[0]
            continue
        directory = out.teacher_dir(name)
        if not ((directory / "model.pt").exists() and (directory / "model.json").exists()):
            missing[name] = "no trained model: run the script for this teacher"
            continue
        model, info = load_teacher_model(directory)
        why = stale_reason(info, model_description(get_teacher(name), cfg, mode))
        if why is None:
            networks[name] = model
        else:
            missing[name] = f"the saved model does not describe the teacher of this run ({why})"
    return networks, missing


DIAGNOSTICS = ("knock_in_probability", "worst_given_knock_in", "expected_life_years")  # each with its `_se`


def run_estimates(d: Mapping) -> dict[str, tuple[float, float]]:
    a, k = float(d["A"][0]), float(d["K"][0])
    coupon = (TARGET_PRICE - a) / k
    out = {
        "A": (a, math.sqrt(d["var_A"][0])),
        "K": (k, math.sqrt(d["var_K"][0])),
        "fair_coupon": (coupon, math.sqrt(linear_variance(d, coupon, 0)) / k),  # delta method: dc = -(dA + c dK) / K
    }
    out.update({key: (float(d[key][0]), float(d[f"{key}_se"][0])) for key in DIAGNOSTICS})
    return out


def run_values(d: Mapping, bs_coupon: float) -> dict[str, Any]:
    """The estimated quantities of one `path_diagnostics` row, without their errors: those of `run_estimates`,
    price_at_bs_coupon (A + c K at c = `bs_coupon`), end_probability by observation and, with the tail, worst_of_at_maturity
    (P(worst-of at maturity < level)). Loss given knock-in is one less worst_given_knock_in: opposite slope, same error."""
    values: dict[str, Any] = {key: value for key, (value, _) in run_estimates(d).items()}
    values["price_at_bs_coupon"] = values["A"] + bs_coupon * values["K"]
    values["end_probability"] = np.asarray(d["end_probability"][0], dtype=float)
    if "cdf" in d:
        values["worst_of_at_maturity"] = np.asarray(d["cdf"][0], dtype=float)
    return values


def input_slopes(moves: Mapping[str, Mapping], d: Mapping, bs_coupon: float, simulate: Callable[[np.ndarray], Mapping]) -> dict[str, dict]:
    """Slope of every quantity of `run_values` in each solved input, by finite difference on common random numbers:
    simulate(row) repeats the run d at a moved anchor. The difference is CENTRAL when both moves are taken, FORWARD or
    BACKWARD against the anchor itself when one is refused, NO_DIFFERENCE (slopes None) when both are; "between" holds the
    two input values it spans."""
    own = run_values(d, bs_coupon)
    out: dict[str, dict] = {}
    for key, move in moves.items():
        ends = {side: (move["values"][side], run_values(simulate(row), bs_coupon)) for side, row in move["rows"].items()}
        low, high = ends.get("down"), ends.get("up")
        difference = CENTRAL if low and high else FORWARD if high else BACKWARD if low else NO_DIFFERENCE
        low, high = low or (move["value"], own), high or (move["value"], own)  # a refused side: the anchor itself
        between, slopes = None, None
        if difference != NO_DIFFERENCE:
            between = [low[0], high[0]]
            slopes = {quantity: (high[1][quantity] - low[1][quantity]) / (high[0] - low[0]) for quantity in own}
        out[key] = {
            "value": move["value"],
            "se": move["se"],
            "bump": move["bump"],
            "difference": difference,
            "one_sided": difference in (FORWARD, BACKWARD),
            "between": between,
            "refused": dict(move["refused"]),
            "runs": len(ends),
            "slopes": slopes,
        }
    return out


def comparison_entry(teacher: Teacher, given: Mapping, row: np.ndarray, seed: int, d: Mapping, ref_d: Mapping, solved: Mapping[str, Mapping] | None = None) -> dict:
    """One teacher on one scenario: legs, fair coupon and diagnostics with standard errors, and their gaps to Black-Scholes;
    ref_d is the Black-Scholes run on the same scenario (d itself for Black-Scholes). A `_se` key is the Monte Carlo error;
    the `total_key` beside it adds in quadrature slope times se of each solved input (anchors and comparison use different
    seeds), equals it without a solved input, and is None when a slope is missing."""
    own, ref = run_estimates(d), run_estimates(ref_d)
    is_reference = d is ref_d
    solved = dict(solved or {})
    # what each solved input carries of each quantity; None for an input without a slope
    parts = {key: None if info["slopes"] is None else {quantity: np.abs(slope) * info["se"] for quantity, slope in info["slopes"].items()} for key, info in solved.items()}

    def gap(key: str, scale: float = 1.0) -> tuple[float, float]:
        """(value minus the Black-Scholes one, standard error of the difference of two independent estimates)."""
        if is_reference:
            return 0.0, 0.0
        return (own[key][0] - ref[key][0]) * scale, math.hypot(own[key][1], ref[key][1]) * scale

    def errors(se_key: str, se, quantity: str, scale: float = 1.0) -> dict:
        """The Monte Carlo standard error `se` under `se_key` and the total beside it; `quantity` names the slopes, `scale` converts their unit to that of se."""
        if not parts:
            total = se
        elif any(part is None for part in parts.values()):
            total = None
        else:
            root = np.sqrt(np.asarray(se, dtype=float) ** 2 + sum((scale * part[quantity]) ** 2 for part in parts.values()))
            total = float(root) if root.ndim == 0 else root
        return {se_key: se, total_key(se_key): total}

    c_bs = ref["fair_coupon"][0]
    price = own["A"][0] + c_bs * own["K"][0]
    price_var = float(linear_variance(d, c_bs, 0))  # Black-Scholes coupon taken as given
    carried = (own["K"][0] / ref["K"][0]) ** 2 * float(linear_variance(ref_d, c_bs, 0))  # error of the Black-Scholes coupon, carried by K
    outside = features_outside(teacher, row)
    entry: dict = {
        "label": teacher.label,
        "features": dict(given["features"]),
        "level": given["level"],
        "level_se": given["level_se"],
        "level_evaluations": given["level_evaluations"],
        "smile": dict(given["smile"]),
        "correlation_solve": None if given["correlation_solve"] is None else dict(given["correlation_solve"]),
        "breaches": list(given["breaches"]),
        "derived": dict(given["derived"]),
        "inside_domain": not outside,
        "outside_domain": outside,
        "is_reference": is_reference,
        "scheme": dict(teacher.scheme),
        "seed": seed,
        "solved_inputs": {
            key: {**{k: info[k] for k in ("value", "se", "bump", "difference", "one_sided", "between", "refused", "slopes")}, "se_parts": parts[key]} for key, info in solved.items()
        },
    }
    for key, (value, se) in own.items():
        entry[key] = value
        entry.update(errors(f"{key}_se", se, key))
    entry["cov_AK"] = float(d["cov_AK"][0])
    for key, name in (("A", "A"), ("K", "K"), ("fair_coupon", "coupon")):
        entry[f"{name}_gap_to_bs_bp"], gap_se = gap(key, BP)
        entry.update(errors(f"{name}_gap_to_bs_se_bp", gap_se, key, BP))
    entry["price_at_bs_coupon"] = price
    entry.update(errors("price_at_bs_coupon_se", math.sqrt(price_var), "price_at_bs_coupon"))
    entry["price_gap_to_bs_bp"] = 0.0 if is_reference else (price - TARGET_PRICE) * BP
    entry.update(errors("price_gap_to_bs_se_bp", 0.0 if is_reference else math.sqrt(price_var + carried) * BP, "price_at_bs_coupon", BP))
    for key in DIAGNOSTICS:
        entry[f"{key}_gap_to_bs"], gap_se = gap(key)
        entry.update(errors(f"{key}_gap_to_bs_se", gap_se, key))
    entry["loss_given_knock_in"] = 1.0 - own["worst_given_knock_in"][0]
    entry.update(errors("loss_given_knock_in_se", own["worst_given_knock_in"][1], "worst_given_knock_in"))
    entry["end_probability"] = d["end_probability"][0]
    entry.update(errors("end_probability_se", d["end_probability_se"][0], "end_probability"))
    if "cdf" in d:
        entry["worst_of_at_maturity"] = {"levels": d["cdf_levels"], "probability_below": d["cdf"][0], **errors("probability_below_se", d["cdf_se"][0], "worst_of_at_maturity")}
    return entry


def network_entry(model, row: np.ndarray, d: Mapping, coupon: float, inside_domain: bool) -> dict:
    """A network at one anchor against the legs of the comparison run `d`: prediction and errors in bp (price error at `coupon`)."""
    pred = predict(model, row[None, :])
    errors = test_errors(pred, {key: d[key] for key in LEG_KEYS}, np.array([coupon]), TARGET_PRICE)
    out = {"available": True, "inside_domain": inside_domain, "A": float(pred[0, 0]), "K": float(pred[0, 1]), "fair_coupon": float((TARGET_PRICE - pred[0, 0]) / pred[0, 1])}
    for key, name in (("A", "A"), ("K", "K"), ("price", "price"), ("coupon_98", "coupon")):
        out[f"{name}_error_bp"], out[f"{name}_error_se_bp"] = float(errors[key][0][0]), float(errors[key][1][0])
    return out


def comparison_header(anchors: Mapping, source: Mapping, rule: str) -> dict:
    """What a comparison says about its anchors, whether it ran or was skipped."""
    return {
        "rule": rule,
        "rule_statement": anchors["rules"][rule],
        "anchors_key": SCENARIO_KEYS[rule],
        "target_price": TARGET_PRICE,
        "anchors_source": dict(source),
        "matching_rules": list(anchors["matching_rules"]),
        "parameters": anchors.get("parameters"),
        "base_scenario": base_scenario_name(anchors),
        "solved_input_bumps": {key: dict(bump) for key, bump in SOLVED_INPUT_BUMPS.items()},
    }


def compare(cfg: RunConfig, anchors: Mapping, source: Mapping, networks: Mapping, no_network: Mapping[str, str], rule: str) -> dict:
    """Every scenario of the anchors of `rule` under the six teachers: legs, fair coupon, diagnostics, gaps to Black-Scholes, network.

    Each rule has its own seeds (`COMPARISON_SEEDS`). An anchor with solved inputs is simulated again at its moved anchors on
    the seed, paths, device and dtype of its own run, for the slopes behind the total standard errors."""
    device, dtype = simulation_device(cfg)
    header = comparison_header(anchors, source, rule)
    role = COMPARISON_SEEDS[rule]
    params = ModelParameters.from_dict(anchors["parameters"])
    t0 = time.perf_counter()
    scenarios, not_central = [], []
    moved_runs, moved_seconds = 0, 0.0
    for s, scenario in enumerate(anchors[SCENARIO_KEYS[rule]]):
        levels = CDF_LEVELS if scenario["name"] == header["base_scenario"] else None
        entries: dict = {}
        ref_d: Mapping = {}
        for name in TEACHER_NAMES:  # Black-Scholes first: the others are compared with it
            teacher = get_teacher(name)
            given = scenario["teachers"][name]
            row = feature_row(teacher, given["features"])
            seed = teacher_seeds(name)[role] + s

            def simulate(at: np.ndarray, teacher: Teacher = teacher, seed: int = seed, levels=levels) -> dict:
                """The run of this entry at the row `at`, on the same seed, paths, device, dtype and tail levels."""
                return path_diagnostics(teacher, at[None, :], cfg.comparison_paths, seed, device=device, dtype=dtype, cdf_levels=levels)

            d = simulate(row)
            if name == BS_NAME:
                ref_d = d
            bs_coupon = (TARGET_PRICE - float(ref_d["A"][0])) / float(ref_d["K"][0])
            t = time.perf_counter()
            solved = input_slopes(input_moves(teacher, scenario["bs"], params, given, anchors["monte_carlo"]), d, bs_coupon, simulate)
            moved_seconds += time.perf_counter() - t
            moved_runs += sum(info["runs"] for info in solved.values())
            for key, info in solved.items():
                if info["difference"] != CENTRAL:
                    not_central.append({"scenario": scenario["name"], "teacher": name, "input": key, "difference": info["difference"], "refused": dict(info["refused"])})
                    log(f"warning, comparison, rule {rule!r}, scenario {scenario['name']!r}, {name}: slope in the {key.replace('_', ' ')} by a {info['difference']} difference ({'; '.join(info['refused'].values())})")
            entry = comparison_entry(teacher, given, row, seed, d, ref_d, solved)
            if name in networks:
                entry["network"] = network_entry(networks[name], row, d, bs_coupon, entry["inside_domain"])
            else:
                entry["network"] = {"available": False, "reason": no_network.get(name, "no network")}
            entries[name] = entry
        scenarios.append({"name": scenario["name"], "bs": dict(scenario["bs"]), "teachers": entries})
        log(f"comparison, rule {rule!r}: scenario {scenario['name']!r} done")
    log(f"comparison, rule {rule!r}: {len(scenarios) * len(TEACHER_NAMES)} anchors and {moved_runs} moved anchors priced, {len(not_central)} slope(s) not by a central difference")
    return {
        "skipped": False,
        **header,
        "paths_per_run": cfg.comparison_paths,
        "antithetic": True,
        "device": device,
        "dtype": dtype_name(dtype),
        "seed_rule": f"the {role} seed of the teacher plus the index of the scenario: every run has its own random numbers, and no run of this rule "
        "shares its paths with a run of the other rule (the Black-Scholes anchor is the same point under both rules: its two runs are independent estimates). "
        "The runs at the moved anchors of an entry use the seed of the entry: common random numbers",
        "quantities": {
            "anchor": "features: the teacher's point for the scenario, read from the anchors of this rule. level: the volatility the closed-form map of the "
            "teacher starts from, with its standard error (0 for a closed form, null when the rule could not be met) and the number of evaluations of its solve "
            "(0 for a closed form). smile: single-asset smile of the anchor at the maturity, measured with the level (at-the-money-forward implied volatility, "
            "implied volatility at the strike equal to the barrier times the forward, log-contract variance, each with its standard error). correlation_solve: "
            "null for a teacher whose realised correlation is a closed form; for cev its shock correlation, the correlation of its Brownian motions, solved so "
            "that the realised correlation is the Black-Scholes one, with its standard error (null when no shock correlation of the bracket does it), the "
            "number of evaluations of the solve and the realised correlation measured at the anchor with its standard error. outside_domain: the features of "
            "the anchor outside the domain of the teacher, none when inside_domain is true",
            "legs": "A (PV of the redemption leg) and K (PV of one unit of annual coupon rate) per unit of notional; price(c) = A + c K",
            "fair_coupon": "coupon rate at which the price is target_price, (target_price - A) / K; standard error by the delta method",
            "standard_errors": "a key ending in _se or _se_bp is the Monte Carlo standard error of the run of the entry, the anchor taken as given. Beside "
            "each one, the key in which _se becomes _se_total (A_se_total, fair_coupon_se_total, coupon_gap_to_bs_se_total_bp) is the total standard error: "
            "the Monte Carlo error and, in quadrature, the error each solved input of the anchor carries (solved_inputs). The two are equal for an entry "
            "without a solved input, the Black-Scholes entry among them; the total is null when a slope could not be measured. The summary, the figures "
            "of the comparisons and the comparison table read the totals",
            "solved_inputs": "the inputs of the anchor that are Monte Carlo estimates with a standard error, by name: level (a solved level whose level_se is "
            "positive) and shock_correlation (that of correlation_solve, on the same terms); empty for an anchor in closed form. A solve that did not meet its "
            "rule has no standard error and is not there: its value is priced as given and the breach is listed. For each input the anchor is priced again "
            "with the input moved down and up by bump, the other input held at its solved value, on the seed, the paths, the device and the dtype of the "
            "entry (common random numbers); solved_input_bumps gives the size of a move, relative to the level or absolute on the correlation. value, se: "
            "the input and its standard error. bump: the size of a move, in the units of the input. difference: central, between the two moved anchors, or, "
            "when a move is refused (it leaves the bracket of the solve or the hard limits of the teacher, or the map is clipped on the way), forward or "
            "backward, between the anchor and the one moved anchor that is taken, and none when both moves are refused; one_sided: true for forward and backward; between: the two "
            "values of the input the difference is taken between; refused: why, by side (down, up). slopes: the difference of each estimated quantity over "
            "the difference of the input, per unit of the input (a volatility or a correlation, as fractions), under the names A, K, fair_coupon, "
            "price_at_bs_coupon (at the Black-Scholes coupon of the entry), knock_in_probability, worst_given_knock_in (loss_given_knock_in, its complement to "
            "one, has the opposite slope and the same part), expected_life_years, end_probability and, on the base scenario, worst_of_at_maturity (arrays for "
            "the last two). se_parts: the size of each slope times se, the error the input carries, in the units of the quantity (se_parts.fair_coupon is a "
            "coupon rate per annum). A total is the square root of the sum of the squared Monte Carlo error and of the squared parts of every solved input, the parts taken "
            "in bp where the key is in bp",
            "gaps_to_bs": "teacher minus the Black-Scholes teacher of the same scenario; independent Monte Carlo runs, so the standard error is the root "
            "of the two squared errors, and the total adds the parts of the solved inputs of the teacher (the Black-Scholes anchor has none); coupon gap in bp "
            "per annum, price and leg gaps in bp of notional; the Black-Scholes entry is zero by construction",
            "price_at_bs_coupon": "the teacher's price of the note that pays the Black-Scholes fair coupon; its standard error takes that coupon as given, "
            "while price_gap_to_bs (price minus target_price) also carries the error of the Black-Scholes coupon",
            "diagnostics": "end_probability[i]: the note ends at year i + 1; knock_in_probability: maturity reached below the protection barrier; "
            "worst_given_knock_in: mean worst-of performance redeemed on those paths, loss_given_knock_in its complement to one; expected_life_years",
            "worst_of_at_maturity": "base scenario only: probability that the worst-of performance at the maturity date is below each level, over all "
            "the paths (early redemptions included: the law of the model, not of the note)",
            "network": "the teacher's own network at the anchor: prediction, and error in bp against the precise legs of this run with their standard "
            "error (price error at the Black-Scholes fair coupon); for bs, the published network. Both are taken at the anchor as given: the error of a "
            "solved input plays no part",
        },
        "moved_runs": moved_runs,
        "differences_not_central": not_central,
        "scenarios": scenarios,
        "seconds": time.perf_counter() - t0,
        "seconds_of_moved_runs": moved_seconds,
    }


def skipped_comparison(anchors: Mapping, source: Mapping, rule: str, reason: str) -> dict:
    """The comparison of `rule` when it was left out: no scenario, and why."""
    return {"skipped": True, "reason": reason, **comparison_header(anchors, source, rule), "scenarios": []}


# Black-Scholes reference, summary


def read_reference(path: Path) -> dict:
    """Leaves of the published Black-Scholes metrics at `path`, each with the key it was read from; leaves None, with a reason, if the file cannot be read."""
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as err:
        return {"leaves": None, "reason": f"{path.name} could not be read ({type(err).__name__}): run scripts/train_surrogate.py", "sha256": None}
    leaves = {}
    for name, key in REFERENCE_LEAVES.items():
        value, problem = copy_leaf(doc, key)
        leaves[name] = {"value": value, "key": key} if problem is None else {"value": None, "key": key, "problem": problem}
    code = {"training_config": asdict(PUBLISHED.train), **{name: getattr(PUBLISHED.arch, name) for name in ("width", "depth", "activation")}}
    return {
        "leaves": leaves,
        "reason": None,
        "sha256": file_sha256(path),
        "generated_by": doc.get("generated_by"),
        "settings_of_the_script_match_the_file": {name: leaves[name]["value"] == value for name, value in code.items()},
    }


def reference_bs(quick: bool) -> dict:
    """The Black-Scholes row: the teacher as the code defines it, and the published numbers re-read from surrogate.json (full mode only)."""
    teacher = get_teacher(BS_NAME)
    out = {
        "teacher": {"name": teacher.name, "label": teacher.label, "n_inputs": teacher.dim, "features": list(teacher.names), "scheme": dict(teacher.scheme)},
        "file": REFERENCE_FILE,
        "note": "numbers of the published Black-Scholes network, re-read, not recomputed; its test set is float64 on the CPU and it has no 'outside' "
        "measurement (scripts/train_surrogate.py measures extrapolation along one input at a time instead)",
    }
    if quick:
        return {**out, "leaves": None, "reason": "a quick run reads no published metrics", "sha256": None}
    return {**out, **read_reference(METRICS / REFERENCE_FILE)}


def published_base_point_check(reference: Mapping, comparison: Mapping) -> dict:
    """The Black-Scholes entry of the base scenario against the Monte Carlo legs the published run recorded at its base point.

    Two independent runs of one pricer at one point (here on the device of this run, there in float64 on the CPU),
    compared in combined standard errors. Both arguments are plain JSON data."""
    leaves = reference["leaves"]
    if comparison["skipped"] or leaves is None:
        return {"applies": False, "reason": comparison.get("reason") if comparison["skipped"] else reference["reason"]}
    read = {name: leaves[name]["value"] for name in ("base_point", "base_point_mc_A", "base_point_mc_K", "base_point_A_se_bp", "base_point_K_se_bp")}
    scenario = next(s for s in comparison["scenarios"] if s["name"] == comparison["base_scenario"])
    if any(value is None for value in read.values()):
        return {"applies": False, "reason": f"{REFERENCE_FILE} does not hold the Monte Carlo legs of its base point"}
    if read["base_point"] != scenario["bs"]:
        return {"applies": False, "reason": "the base scenario of the comparison is not the base point of the published run"}
    entry = scenario["teachers"][BS_NAME]
    z = {leg: (entry[leg] - read[f"base_point_mc_{leg}"]) / math.hypot(entry[f"{leg}_se"], read[f"base_point_{leg}_se_bp"] / BP) for leg in ("A", "K")}
    return {
        "applies": True,
        "quantity": "Black-Scholes leg of the base scenario minus the leg the published run recorded at its base point, in combined standard errors "
        "(independent random numbers)",
        "A_z": z["A"],
        "K_z": z["K"],
        "max_abs_z": max(abs(z["A"]), abs(z["K"])),
    }


def summary_sources(doc: Mapping, name: str) -> tuple[dict[str, str], dict[str, str]]:
    """({cell: key path of the leaf it is copied from}, {cell: why it has no leaf}) for the summary row of one teacher."""
    sources, absent = {}, {}
    if name == BS_NAME:
        leaf = "reference_bs.leaves.{}.value".format
        sources.update(label="reference_bs.teacher.label", n_inputs="reference_bs.teacher.n_inputs", scheme_kind="reference_bs.teacher.scheme.kind")
        sources.update({f"price_rmse_noise_adjusted_{zone}_bp": leaf(f"price_rmse_noise_adjusted_{zone}_bp") for zone in ZONES})
        sources.update(n_interior=leaf("n_interior"), speedup_at_equal_precision=leaf("speedup_mc_matched_cpu_over_nn_single_cpu"), mc_matched_paths=leaf("mc_matched_paths"))
        absent["price_rmse_noise_adjusted_outside_bp"] = "the published Black-Scholes run has no test points outside the domain"
        scheme = doc["reference_bs"]["teacher"]["scheme"]
    else:
        block = f"teachers.{name}"
        sources.update(label=f"{block}.label", n_inputs=f"{block}.n_inputs", scheme_kind=f"{block}.scheme.kind")
        sources.update({f"price_rmse_noise_adjusted_{zone}_bp": f"{block}.accuracy_bp.{zone}.price.rmse_noise_adjusted" for zone in (*ZONES, "outside")})
        sources.update(
            n_interior=f"{block}.accuracy_bp.n_interior",
            speedup_at_equal_precision=f"{block}.speed.speedup_mc_matched_cpu_over_nn_single_cpu",
            mc_matched_paths=f"{block}.speed.mc_matched_paths",
        )
        scheme = doc["teachers"][name]["scheme"]
    if "steps_per_year" in scheme:
        sources["steps_per_year"] = ("reference_bs.teacher" if name == BS_NAME else f"teachers.{name}") + ".scheme.steps_per_year"
        check = f"teachers.{name}.scheme_check.points[name=\"base_anchor\"].default_minus_reference"
        sources.update(scheme_coupon_bias_base_bp=f"{check}.fair_coupon_bp", scheme_coupon_bias_base_se_bp=f"{check}.fair_coupon_se_bp")
    else:
        why = "exact sampling at the annual dates: no time step, no discretisation error"
        absent.update(steps_per_year=why, scheme_coupon_bias_base_bp=why, scheme_coupon_bias_base_se_bp=why)
    # the entry of the teacher in the base scenario of each rule's comparison; the standard errors of its estimates are the totals,
    # those of the anchor itself (smile, level) are the anchor's own
    entry = {rule: f"{key}.scenarios[name=\"{doc[key]['base_scenario']}\"].teachers.{name}" for rule, key in COMPARISON_KEYS.items()}
    sources.update(
        fair_coupon_base=f"{entry['variance']}.fair_coupon",
        fair_coupon_base_se=f"{entry['variance']}.{total_key('fair_coupon_se')}",
        coupon_gap_to_bs_base_bp=f"{entry['variance']}.coupon_gap_to_bs_bp",
        coupon_gap_to_bs_base_se_bp=f"{entry['variance']}.{total_key('coupon_gap_to_bs_se_bp')}",
        anchor_atm_vol_base=f"{entry['variance']}.smile.atm_vol",
        anchor_atm_vol_base_se=f"{entry['variance']}.smile.atm_vol_se",
        fair_coupon_base_atm_rule=f"{entry['atm']}.fair_coupon",
        fair_coupon_base_atm_rule_se=f"{entry['atm']}.{total_key('fair_coupon_se')}",
        coupon_gap_to_bs_base_atm_rule_bp=f"{entry['atm']}.coupon_gap_to_bs_bp",
        coupon_gap_to_bs_base_atm_rule_se_bp=f"{entry['atm']}.{total_key('coupon_gap_to_bs_se_bp')}",
        anchor_level_base_atm_rule=f"{entry['atm']}.level",
        anchor_level_base_atm_rule_se=f"{entry['atm']}.level_se",
        knock_in_probability_base=f"{entry['variance']}.knock_in_probability",
        knock_in_probability_base_se=f"{entry['variance']}.{total_key('knock_in_probability_se')}",
        loss_given_knock_in_base=f"{entry['variance']}.loss_given_knock_in",
        loss_given_knock_in_base_se=f"{entry['variance']}.{total_key('loss_given_knock_in_se')}",
    )
    return sources, absent


# Cells of a summary row. Those of the base scenario come from the comparison under the rule "variance" unless their name
# ends with atm_rule. anchor_atm_vol_base is the at-the-money volatility of the anchor under "variance",
# anchor_level_base_atm_rule the level of the anchor under "atm". The standard error of a fair coupon, a coupon gap, a
# knock-in probability or a loss given knock-in is the total one of its entry (key in _se_total).
SUMMARY_CELLS = (
    "label",
    "n_inputs",
    "scheme_kind",
    "steps_per_year",
    "price_rmse_noise_adjusted_all_bp",
    "price_rmse_noise_adjusted_interior_bp",
    "price_rmse_noise_adjusted_boundary_bp",
    "price_rmse_noise_adjusted_outside_bp",
    "n_interior",
    "speedup_at_equal_precision",
    "mc_matched_paths",
    "fair_coupon_base",
    "fair_coupon_base_se",
    "coupon_gap_to_bs_base_bp",
    "coupon_gap_to_bs_base_se_bp",
    "anchor_atm_vol_base",
    "anchor_atm_vol_base_se",
    "fair_coupon_base_atm_rule",
    "fair_coupon_base_atm_rule_se",
    "coupon_gap_to_bs_base_atm_rule_bp",
    "coupon_gap_to_bs_base_atm_rule_se_bp",
    "anchor_level_base_atm_rule",
    "anchor_level_base_atm_rule_se",
    "knock_in_probability_base",
    "knock_in_probability_base_se",
    "loss_given_knock_in_base",
    "loss_given_knock_in_base_se",
    "scheme_coupon_bias_base_bp",
    "scheme_coupon_bias_base_se_bp",
)


def summary_rows(doc: Mapping) -> list[dict]:
    """One row per teacher that has numbers, Black-Scholes first: each cell is copied from the leaf of `doc` that `sources` names.

    doc: the metrics as plain JSON data, without the summary. A cell without a readable leaf is None and `unavailable` says why.
    """
    rows = []
    for name in TEACHER_NAMES:
        if name != BS_NAME and name not in doc["teachers"]:
            continue
        sources, unavailable = summary_sources(doc, name)
        row: dict = {"teacher": name}
        for cell in SUMMARY_CELLS:
            if cell not in sources:
                row[cell] = None
                continue
            row[cell], problem = copy_leaf(doc, sources[cell])
            if row[cell] is None:
                skipped = [key for key in COMPARISON_KEYS.values() if sources[cell].startswith(key + ".") and doc[key]["skipped"]]
                if sources[cell].startswith("reference_bs.leaves") and doc["reference_bs"]["leaves"] is None:
                    problem = doc["reference_bs"]["reason"]
                elif skipped:
                    problem = doc[skipped[0]]["reason"]
                elif problem is None and "_se_total" in sources[cell]:
                    problem = (
                        "the total standard error is null: the slope of a solved input of the anchor could not be measured (differences_not_central of "
                        "the comparison), or the Monte Carlo error itself is not a number"
                    )
                unavailable[cell] = problem or "the leaf is null"
        row["sources"] = sources
        row["unavailable"] = unavailable
        rows.append(row)
    return rows


# Figures and tables


def _nan(value) -> float:
    return float("nan") if value is None else float(value)


def _tint(colour: str, share: float) -> tuple:
    """`colour` mixed with white, `share` of white."""
    return tuple(c + (1.0 - c) * share for c in to_rgb(colour))


def _price_rmse(doc: Mapping, name: str, zone: str) -> tuple[float, float]:
    """(noise-adjusted, plain) price RMSE in bp of one teacher on one zone; NaN where the metrics have no number."""
    if name == BS_NAME:
        leaves = doc["reference_bs"]["leaves"] or {}
        read = lambda leaf: _nan(leaves.get(leaf, {}).get("value"))  # noqa: E731
        return read(f"price_rmse_noise_adjusted_{zone}_bp"), read(f"price_rmse_{zone}_bp")
    stats = doc["teachers"][name]["accuracy_bp"].get(zone)
    return (float("nan"), float("nan")) if stats is None else (_nan(stats["price"]["rmse_noise_adjusted"]), _nan(stats["price"]["rmse"]))


def fig_accuracy(doc: Mapping, path: Path) -> bool:
    """Noise-adjusted price RMSE by teacher and zone: on the domain (left) and outside it (right). False when there is nothing to draw."""
    names = [row["teacher"] for row in doc["summary"] if np.isfinite(_price_rmse(doc, row["teacher"], "all")[0])]
    trained = [name for name in names if name != BS_NAME]
    if not trained:
        return False
    fig, (ax_in, ax_out) = plt.subplots(1, 2, figsize=(TWO_COL[0], 2.6), gridspec_kw={"width_ratios": [len(names) * 3 + 1, len(trained) * 2.6 + 1]})

    def bars(ax, teachers: list[str], zones: Mapping[str, tuple[str, float]]) -> None:
        width = 0.8 / len(zones)
        x = np.arange(len(teachers))
        heights = np.array([[_price_rmse(doc, name, zone)[0] for name in teachers] for zone in zones])
        tallest = int(np.nanargmax(np.nanmin(heights, axis=0)))  # the zone names go inside the bars of this teacher
        shift = (np.arange(len(zones)) - (len(zones) - 1) / 2) * width
        colours = [_tint(INDIGO, share) for _, share in zones.values()]
        for i, colour in enumerate(colours):
            ax.bar(x + shift[i], heights[i], width * 0.9, color=colour)
        for i, ((label, _), colour) in enumerate(zip(zones.values(), colours)):
            ax.text(x[tallest] + shift[i], 0.03 * ax.get_ylim()[1], label, rotation=90, ha="center", va="bottom", fontsize=7, color=ink_on(colour))
        ax.set_xticks(x, [TEACHER_SHORT[name].split()[0] for name in teachers])
        ax.tick_params(axis="x", which="both", length=0)
        ax.grid(False, axis="x")
        ax.set_ylabel("Price RMSE (bp)")

    # one shade per zone, darkest for all points, lighter the further the zone lies from the centre of the domain
    bars(ax_in, names, {"all": ("all", 0.0), "interior": ("interior", 0.2), "boundary": ("near an edge", 0.4)})
    bars(ax_out, trained, {"outside": ("all outside", 0.0), "outside_beyond_training_box": ("beyond the training box", 0.6)})
    ax_in.set_title("On the domain")
    ax_out.set_title("Outside the domain")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_coupon_gap(doc: Mapping, path: Path) -> bool:
    """Fair coupon minus the Black-Scholes one, by scenario, teacher and rule, with error bars of ERROR_BAR_SE total standard errors.

    False when the comparisons were skipped. A gap without a total standard error has no bar.
    """
    runs = {rule: {s["name"]: s for s in doc[key]["scenarios"]} for rule, key in COMPARISON_KEYS.items()}
    order = [s["name"] for s in doc[COMPARISON_KEYS[PRIMARY_RULE]]["scenarios"]]
    if not order or any(set(scenarios) != set(order) for scenarios in runs.values()):
        return False
    names = [name for name in TEACHER_NAMES if name != BS_NAME]
    fig, ax = plt.subplots(figsize=(TWO_COL[0], 3.0))
    slot = 0.8 / len(names)
    x = np.arange(len(order))
    for i, name in enumerate(names):
        for j, rule in enumerate(RULE_NAMES):
            at = x + (i - (len(names) - 1) / 2) * slot + (j - (len(RULE_NAMES) - 1) / 2) * 0.35 * slot  # the two rules side by side in the teacher's slot
            gap = np.array([_nan(runs[rule][s]["teachers"][name]["coupon_gap_to_bs_bp"]) for s in order])
            se = np.array([_nan(runs[rule][s]["teachers"][name][total_key("coupon_gap_to_bs_se_bp")]) for s in order])
            ax.errorbar(at, gap, yerr=ERROR_BAR_SE * se, linestyle="none", marker=RULE_MARKERS[rule], markersize=3.0, color=TEACHER_COLORS[name], elinewidth=0.6, capsize=0)
    ax.axhline(0.0, color=GREY, linewidth=0.6, zorder=1)
    ax.set_xticks(x, [SCENARIO_LABELS.get(s, s.replace("_", " ")) for s in order], linespacing="normal")  # font metrics, not glyph metrics: the lines line up across ticks
    ax.tick_params(axis="x", which="both", length=0)
    ax.grid(False, axis="x")
    ax.set_ylabel("Coupon minus BS (bp p.a.)")
    handles = [Patch(color=TEACHER_COLORS[name]) for name in names]
    handles += [plt.Line2D([], [], linestyle="none", marker=RULE_MARKERS[rule], markersize=3.5, color=INK) for rule in RULE_NAMES]
    labels = [TEACHER_SHORT[name] for name in names] + [RULE_LABELS[rule].capitalize() for rule in RULE_NAMES]
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_tail(doc: Mapping, path: Path) -> bool:
    """Left tail of the worst-of performance at maturity under each teacher, base scenario: one panel per rule.

    The error bars are ERROR_BAR_SE total standard errors. False when the comparisons were skipped.
    """
    panels = []
    for rule, key in COMPARISON_KEYS.items():
        scenario = next((s for s in doc[key]["scenarios"] if s["name"] == doc[key]["base_scenario"]), None)
        if scenario is None or any("worst_of_at_maturity" not in entry for entry in scenario["teachers"].values()):
            return False
        panels.append((rule, scenario))
    fig, axes = plt.subplots(1, len(panels), figsize=(TWO_COL[0], 3.0), sharey=True, squeeze=False)
    lowest = 1.0
    for ax, (rule, scenario) in zip(axes[0], panels):
        for name in TEACHER_NAMES:
            tail = scenario["teachers"][name]["worst_of_at_maturity"]
            level = 100.0 * np.array(tail["levels"], dtype=float)
            p = np.array([_nan(v) for v in tail["probability_below"]])
            totals = tail[total_key("probability_below_se")]  # None when a slope could not be measured: no bar
            se = np.full(p.shape, np.nan) if totals is None else np.array([_nan(v) for v in totals])
            seen = p > 0.0  # a level no path went below has no place on a log axis
            if not seen.any():
                continue
            lowest = min(lowest, float(p[seen].min()))
            ax.errorbar(level[seen], p[seen], yerr=ERROR_BAR_SE * se[seen], color=TEACHER_COLORS[name], linewidth=1.0, linestyle="--" if name == BS_NAME else "-",
                        elinewidth=0.6, capsize=0, label=TEACHER_SHORT[name], zorder=3 if name == BS_NAME else 2)
        barrier = 100.0 * float(scenario["bs"]["barrier"])
        ax.axvline(barrier, color=GREY, linewidth=0.6, linestyle=":")
        ax.text(barrier, 0.03, f"barrier {barrier:.0f}% ", transform=ax.get_xaxis_transform(), ha="right", va="bottom", fontsize=7)
        ax.set_title(RULE_LABELS[rule].capitalize())
        ax.set_xlabel("Worst-of at maturity (% of initial)")
    first, last = axes[0][0], axes[0][-1]
    first.set_yscale("log")
    first.set_ylim(0.5 * lowest, 1.5)  # an error bar that reaches zero runs to the bottom of the axis
    first.set_ylabel("Probability of ending below")
    curves = last.containers  # the lines alone in the legend, without their error bars
    fig.tight_layout()
    # in the empty corner right of the barrier line when it fits there, else outside the axes
    edge = last.transAxes.inverted().transform(last.transData.transform((barrier, 1.0)))[0]
    entries = ([c[0] for c in curves], [c.get_label() for c in curves])
    legend = last.legend(*entries, loc="lower left", bbox_to_anchor=(edge + 0.015, 0.06), handlelength=1.2, fontsize=7.5)
    fig.canvas.draw()
    if legend.get_window_extent().x1 > last.bbox.x1:
        legend.remove()
        last.legend(*entries, loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=1.2, fontsize=7.5)
        fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


# Columns of the comparison table after the rule, scenario and teacher: the anchor, then the entry (each standard error followed
# by its total), then the solved inputs, then the network.
ANCHOR_COLUMNS = ("level", "level_se")
CORRELATION_COLUMNS = tuple(key for key in CORRELATION_SOLVE_KEYS if key != "evaluations")  # empty cells for a teacher whose correlation is a closed form
ENTRY_COLUMNS = (
    "A",
    "A_se",
    "K",
    "K_se",
    "fair_coupon",
    "fair_coupon_se",
    "coupon_gap_to_bs_bp",
    "coupon_gap_to_bs_se_bp",
    "price_at_bs_coupon",
    "price_gap_to_bs_bp",
    "price_gap_to_bs_se_bp",
    "knock_in_probability",
    "knock_in_probability_se",
    "loss_given_knock_in",
    "loss_given_knock_in_se",
    "expected_life_years",
    "expected_life_years_se",
    "inside_domain",
)
COMPARISON_COLUMNS = tuple(column for key in ENTRY_COLUMNS for column in ((key, total_key(key)) if key.endswith(("_se", "_se_bp")) else (key,)))
# Per solved input of `SOLVED_INPUT_BUMPS` (its value and its standard error are columns of the anchor): the size of a move, the kind of
# difference behind the slope, and the slope and the error part of the fair coupon; empty cells where the input is not a solved one.
SOLVED_INPUT_COLUMNS = {"bump": "{}_bump", "difference": "{}_difference", "slope": "fair_coupon_slope_in_{}", "se_part": "fair_coupon_se_from_{}"}
NETWORK_COLUMNS = ("fair_coupon", "coupon_error_bp", "coupon_error_se_bp", "price_error_bp", "price_error_se_bp")


def solved_input_cells(entry: Mapping) -> dict:
    """The cells of the comparison table that describe the solved inputs of one entry, by column name (`SOLVED_INPUT_COLUMNS`)."""
    cells: dict = {}
    for key in SOLVED_INPUT_BUMPS:
        info = entry["solved_inputs"].get(key, {})
        slopes, parts = info.get("slopes") or {}, info.get("se_parts") or {}
        values = {"bump": info.get("bump"), "difference": info.get("difference"), "slope": slopes.get("fair_coupon"), "se_part": parts.get("fair_coupon")}
        cells.update({column.format(key): values[what] for what, column in SOLVED_INPUT_COLUMNS.items()})
    return cells


def write_tables(doc: Mapping, out: Outputs) -> list[str]:
    """The summary as a table, and the two comparisons in one table (one row per rule, scenario and teacher) unless they were skipped; returns the names written."""
    written = [TABLES[0]]
    pd.DataFrame([{"teacher": row["teacher"], **{cell: row[cell] for cell in SUMMARY_CELLS}} for row in doc["summary"]]).to_csv(out.table(TABLES[0]), index=False, float_format="%.10g")
    rows = []
    for rule, key in COMPARISON_KEYS.items():
        for scenario in doc[key]["scenarios"]:
            for name, entry in scenario["teachers"].items():
                network = entry["network"] if entry["network"]["available"] else {}
                rows.append(
                    {
                        "rule": rule,
                        "scenario": scenario["name"],
                        "teacher": name,
                        **{column: entry[column] for column in ANCHOR_COLUMNS},
                        **{column: (entry["correlation_solve"] or {}).get(column) for column in CORRELATION_COLUMNS},
                        **{column: entry["smile"][column] for column in SMILE_KEYS},
                        **{column: entry[column] for column in COMPARISON_COLUMNS},
                        "outside_domain": " ".join(entry["outside_domain"]),
                        **solved_input_cells(entry),
                        **{f"network_{column}": network.get(column) for column in NETWORK_COLUMNS},
                        "paths": doc[key]["paths_per_run"],
                        "seed": entry["seed"],
                    }
                )
    if rows:
        pd.DataFrame(rows).to_csv(out.table(TABLES[1]), index=False, float_format="%.10g")
        written.append(TABLES[1])
    return written


def product_description() -> dict:
    return {
        "underlying": f"worst-of {N_ASSETS} assets that share every parameter of the teacher (stylised family)",
        "model": "one of the teachers: see teachers.<name>.scheme and teachers.<name>.assumptions",
        "observations": "annual, t_i = 1..T",
        "autocall_trigger": PAYOFF_RULES["autocall_trigger"],
        "first_call_year": 1,
        "coupon_barrier": PAYOFF_RULES["coupon_barrier"],
        "memory": PAYOFF_RULES["memory"],
        "protection": "European barrier B observed at maturity; below it the investor receives the worst-of performance",
        "discounting": "DF_i = exp(-r t_i), no funding spread, no payment lag",
        "price": "A + c K per unit of notional; coupon for target P is (P - A) / K",
    }


def assumptions(cfg: RunConfig, quick: bool) -> list[str]:
    """What the numbers of the file assume, in sentences. Sizes are named by their key: no long number here."""
    return [
        "Stylised families: the three assets of a teacher share every parameter, and no teacher is calibrated stock by stock (the repository holds no "
        "single-stock option data). Each teacher's own assumptions are listed in teachers.<name>.assumptions.",
        "One network per teacher, with the architecture, the loss and the optimiser settings of the published Black-Scholes network; only the wall-clock "
        "guard and the seed differ (teachers.<name>.training.config_changes_from_published_run). No hyper-parameter search, no Greeks, no differential labels.",
        f"Training box = domain widened by {cfg.train_margin:.0%} of each range per side within the hard limits of the teacher; the integer maturity is not "
        "widened. Accuracy is reported on the domain, and apart on points outside it.",
        f"Training labels are sample averages over {cfg.paths_per_draw} antithetic paths per parameter draw (sample-based labels); the regression learns their "
        "conditional expectation. The draws are simulated maturity by maturity, each maturity with its own seed.",
        "Test labels are Monte Carlo estimates (test_set.paths_per_point antithetic paths), simulated in float32 on MPS with pair sums in float64 when MPS "
        "is available, in float64 on the CPU otherwise: the published Black-Scholes test set is float64 on the CPU. test_set.dtype_check measures what "
        "float32 arithmetic changes on the same random numbers.",
        "The noise-adjusted RMSE assumes test-label noise independent of the network error.",
        f"Boundary point: any input within {BOUNDARY_FRACTION:.0%} of its range from an edge of the domain; for the integer maturity, its two end values. "
        "The more inputs a teacher has, the fewer interior points its test set holds (accuracy_bp.n_interior).",
        f"Outside points: those of a design over the domain widened by {cfg.outside_margin:.0%} of each range per side that lie outside the domain. Some "
        "of them are inside the training box; accuracy_bp.outside_beyond_training_box keeps the others, where the network was never trained.",
        "Speed at equal precision: one price by the network on the CPU against the teacher's Monte Carlo on the CPU in float64, at the path count whose "
        "standard error equals the noise-adjusted price error of the network, at the teacher's anchor of the base scenario under the rule 'variance'. "
        "Wall-clock times on a shared machine.",
        "heston, bates and cev are time-stepping schemes: their prices carry a discretisation error that no standard error covers. scheme_check measures it "
        "against finer grids at the base anchor of the rule 'variance' and at stress points of the domain; labels, test sets and the comparisons use the "
        "teacher's own step count. The finest grid is a reference, not the limit: scheme_check.points[].extrapolation estimates the bias it keeps.",
        "Comparison: a scenario is a Black-Scholes point (volatility, correlation, rate, dividend yield, barrier, maturity). Each teacher takes it through a "
        "closed-form map from a level, a volatility, to its features (comparison.matching_rules). The map makes the expected realised variance per year the "
        "square of the level, a jump counted as its square, and the realised correlation, expected realised covariance of two assets over the expected "
        "realised variance of one, the Black-Scholes correlation. cev has a closed form for neither: its level is solved for the variance, and its shock "
        "correlation, the correlation of its Brownian motions, is solved so that the realised correlation measured on its own paths is the Black-Scholes "
        "correlation (correlation_solve of an entry, with that measure and its standard error).",
        "Two rules fix the level and the comparison is run under both, because the sign and the size of a gap to Black-Scholes depend on what is held fixed: a "
        "model with a smile does not have, in general, both the average variance and the at-the-money volatility of Black-Scholes. comparison holds the rule "
        "'variance' (equal average variance, the primary rule), comparison_atm the rule 'atm' (equal single-asset at-the-money-forward implied volatility at "
        "the maturity). One rule alone would mislead.",
        "What a level is: the volatility the map of a teacher starts from. Under the rule 'variance' it is the Black-Scholes volatility for every teacher but "
        "cev, whose level is solved so that its log-contract variance at the maturity is the Black-Scholes variance. Under the rule 'atm' it is solved for "
        "every teacher but bs. A solved level is a Monte Carlo estimate on the teacher's own sampler and has a standard error (level_se, beside the smile "
        "measured with it); so has the solved shock correlation of cev (correlation_solve.shock_correlation_se).",
        "Error of the solved inputs: a run of a comparison prices its anchor as given, so its Monte Carlo standard errors (keys in _se) leave out the error "
        "of a solved level and of a solved shock correlation. Each entry is therefore priced again with such an input moved down and up "
        "(solved_input_bumps), the other input held, on its own random numbers. The size of the slope of a quantity in the input, times the standard error "
        "of the input, is the error the input carries, and the keys in _se_total add these parts to the Monte Carlo error in quadrature, the anchors and the "
        "comparisons being simulated on different seeds (solved_inputs of an entry holds the slopes and the parts). The summary, the figures of the "
        "comparisons and the comparison table read the totals. The propagation is of first order: a slope is taken as exact and the errors of two inputs as "
        "independent. A move that would leave the bracket of the solve or the hard limits of the teacher, or cross a point where the map is clipped, is not "
        "taken: the slope is then one-sided or, when neither move can be taken, absent, and the entry then has no total; the comparison lists both cases "
        "(differences_not_central).",
        "Leverage of heston and bates in the comparisons (assumption): the variance factor is correlated with the stocks only through their common market "
        "factor, so the leverage of a stock is the leverage of the index fit times the square root of the correlation of two asset Brownian motions; the mean "
        "reversion and the normalised vol of vol are those of the index fit.",
        "The model parameters behind the anchors are inputs, with the assumptions of the anchors file (index-calibrated and historical estimates applied to "
        "stylised stocks). A rule an anchor cannot meet is not clipped silently: the nearest valid point is priced and the breach is listed "
        "(anchors_with_breaches)." + (" In this quick run the parameters are illustrative values that no data supports." if quick else ""),
        "A gap to Black-Scholes compares two independent Monte Carlo runs: the standard errors add in quadrature, and the total adds what the solved inputs "
        "of the teacher carry (the Black-Scholes anchor has none). It also contains the discretisation error of a time-stepping teacher (summary: "
        "scheme_coupon_bias_base_bp), which no standard error covers. The Black-Scholes anchor is the same point under both rules; each comparison "
        "simulates it with its own random numbers.",
        "Black-Scholes row of the summary: its accuracy and speed cells are re-read from the published surrogate metrics (reference_bs), not recomputed "
        "here; its base-scenario cells come from the comparisons of this run.",
    ]


def long_numbers(sentences: list[str]) -> list[str]:
    """Numbers of four digits or more written in `sentences`; the site guards read such a number in an `assumptions` text as a raw value."""
    return [token for sentence in sentences for token in re.findall(r"\d[\d,.]*\d|\d", sentence) if len(re.sub(r"\D", "", token).lstrip("0")) >= 4]


def parse_teachers(text: str, parser: argparse.ArgumentParser) -> list[str]:
    """The teachers named in --teachers, without repeats, in the order of the package."""
    names = [name.strip() for name in text.split(",") if name.strip()]
    if names == [NO_TEACHER]:
        return []
    unknown = [name for name in names if name not in NEW_TEACHERS]
    if unknown or not names:
        hint = f" ({BS_NAME!r} is the published network of scripts/train_surrogate.py, not trained here)" if BS_NAME in unknown else ""
        parser.error(f"--teachers takes names among {', '.join(NEW_TEACHERS)}, or {NO_TEACHER!r}; got {text!r}{hint}")
    return [name for name in NEW_TEACHERS if name in names]


def main(argv: list[str] | None = None, config: RunConfig | None = None) -> dict:
    """Run the script. `config` replaces the sizes of the mode (tests: a full-mode run on tiny sizes)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teachers", default=",".join(NEW_TEACHERS), help=f"comma-separated teachers to train and evaluate (default: all five); {NO_TEACHER!r} recomputes none")
    ap.add_argument("--quick", action="store_true", help="tiny sizes on the CPU and illustrative anchors: a smoke run of every stage")
    ap.add_argument("--output", type=Path, default=None, help="write everything under this directory")
    ap.add_argument("--reuse-model", action="store_true", help="load a saved model instead of training, when it describes the teacher of this run")
    ap.add_argument("--reuse-test-set", action="store_true", help="load a cached test set when it holds the points and the sizes of this run")
    ap.add_argument("--skip-comparison", action="store_true", help="leave the comparisons across teachers out (both rules)")
    args = ap.parse_args(argv)
    selected = parse_teachers(args.teachers, ap)

    cfg = config if config is not None else (QUICK if args.quick else RunConfig())
    mode = "quick" if args.quick else "full"
    if args.quick and args.output is None:
        args.output = Path(tempfile.mkdtemp(prefix="teachers_quick_"))
    out = Outputs(args.output)
    texts = assumptions(cfg, args.quick)
    quoted = long_numbers([*texts, *(sentence for name in NEW_TEACHERS for sentence in get_teacher(name).assumptions)])
    if quoted:  # checked before anything is computed
        raise ValueError(f"an assumption quotes a long number {quoted}: name the key that holds it instead")
    order = [name for name in RUN_ORDER if name in selected]
    log(f"{mode} run on {cfg.device}: teachers {', '.join(order) or 'none recomputed'}; comparisons {'left out' if args.skip_comparison else 'included'}")
    if mode == "full" and config is None and cfg.device != "mps":
        log("warning, MPS is not available: every simulation of this full run is on the CPU, which takes many hours")
    t_all = time.perf_counter()
    timings: dict = {"teachers": {}}

    t = time.perf_counter()
    anchors, anchors_source, inputs = load_anchors(args.quick, cfg)
    timings["anchors"] = time.perf_counter() - t
    base = base_scenario_name(anchors)
    t = time.perf_counter()
    outside_anchors = preflight(anchors, cfg)
    timings["preflight"] = time.perf_counter() - t
    breached_anchors = anchor_breaches(anchors)
    for rule in RULE_NAMES:
        for name in TEACHER_NAMES:
            found = [entry for entry in outside_anchors if entry["rule"] == rule and entry["teacher"] == name]
            for features in sorted({tuple(entry["features"]) for entry in found}):
                scenarios = [entry["scenario"] for entry in found if tuple(entry["features"]) == features]
                log(f"warning, {name}, rule {rule!r}: anchor outside the domain in {', '.join(features)} (scenarios {', '.join(scenarios)}); its network extrapolates there")
            breached = [entry["scenario"] for entry in breached_anchors if entry["rule"] == rule and entry["teacher"] == name]
            if breached:
                log(f"warning, {name}, rule {rule!r}: the rule is not met in the scenarios {', '.join(breached)} (anchors_with_breaches); the nearest valid point is priced")
    reference = reference_bs(args.quick)
    if reference.get("sha256"):
        inputs["surrogate"] = reference["sha256"]

    computed = {}
    for name in order:
        t = time.perf_counter()
        computed[name] = run_teacher(get_teacher(name), cfg, out, mode, anchor_features(anchors, base, name), args.reuse_model, args.reuse_test_set)
        timings["teachers"][name] = time.perf_counter() - t
    blocks, reread, absent = {}, [], {}
    for name in NEW_TEACHERS:
        if name in computed:
            blocks[name] = computed[name]
            continue
        block, why = cached_block(out.teacher_dir(name), get_teacher(name), mode)
        if block is None:
            absent[name] = why
            log(f"{name}: left out of the metrics, {why}")
        else:
            blocks[name] = block
            reread.append(name)

    t = time.perf_counter()
    if args.skip_comparison:
        comparisons = {rule: skipped_comparison(anchors, anchors_source, rule, "the comparisons were left out of this run (--skip-comparison)") for rule in RULE_NAMES}
    else:
        networks, no_network = load_networks(out, cfg, mode, args.quick)
        comparisons = {rule: compare(cfg, anchors, anchors_source, networks, no_network, rule) for rule in RULE_NAMES}
    timings["comparison"] = time.perf_counter() - t

    doc = jsonable(
        {
            "generated_by": GENERATED_BY,
            "mode": mode,
            "reference": "Huge and Savine (2020), Differential Machine Learning",
            "assumptions": texts,
            "product": product_description(),
            "config": asdict(cfg),
            "seeds": {"rule": "a teacher uses the base seeds plus stride times its rank in teacher_order", "base": BASE_SEEDS, "stride": SEED_STRIDE, "teacher_order": list(TEACHER_NAMES)},
            "reference_bs": reference,
            "teachers": blocks,
            "teachers_computed": order,
            "teachers_reread": reread,
            "teachers_absent": absent,
            "anchors_outside_domain": outside_anchors,
            "anchors_with_breaches": breached_anchors,
            **{COMPARISON_KEYS[rule]: comparison for rule, comparison in comparisons.items()},
            "hardware": published.hardware(),
        }
    )
    for key in COMPARISON_KEYS.values():
        doc[key]["published_base_point_check"] = jsonable(published_base_point_check(doc["reference_bs"], doc[key]))
    doc["summary"] = summary_rows(doc)

    t = time.perf_counter()
    drawn = {FIGURES[0]: fig_accuracy, FIGURES[1]: fig_coupon_gap, FIGURES[2]: fig_tail}
    doc["figures"] = [name for name, draw in drawn.items() if draw(doc, out.figure(name))]
    doc["tables"] = write_tables(doc, out)
    timings["figures_and_tables"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - t_all
    timings["note"] = (
        "wall-clock seconds of this invocation: 'anchors' is the time to build (quick run) or read (full run) the anchors, 'teachers' holds the time "
        "spent on each teacher computed now (its stages are in teachers.<name>.timings_seconds, which a re-read block keeps from the invocation that "
        "computed it), 'comparison' the two comparisons together (each holds its own seconds), 'total' the whole invocation"
    )
    doc["timings_seconds"] = jsonable(timings)
    path = out.metrics(doc, inputs)
    log(f"metrics -> {path} (total {timings['total']:.0f}s)")
    return doc


if __name__ == "__main__":
    main()
