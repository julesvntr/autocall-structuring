"""Tests for scripts/train_teachers.py: a quick run by subprocess and what it writes, pieces of the script in process, and the live metrics.

A quick run is hermetic (illustrative anchors at a smoke size, no published metrics read, CPU, fixed seeds). One quick
run by subprocess serves most tests (module fixture); a second, in process, recomputes a single teacher on the caches
of the first. The full-mode logic runs in process on tiny sizes in a temporary folder. Monte Carlo comparisons are in
standard errors. The live test reads results/metrics/teachers.json.
"""

import copy
import json
import math
import os
import subprocess
import sys
from dataclasses import asdict, replace
from importlib import import_module
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib.colors import to_hex

from autocall.analysis.config import TARGET_PRICE
from autocall.metrics_diff import excluded_key
from autocall.results import METRICS, file_sha256
from autocall.surrogate.evaluate import BP, predict, summarise
from autocall.surrogate.evaluate import test_errors as point_errors  # alias: not a pytest test
from autocall.surrogate.teachers import LEG_KEYS, PAYOFF_RULES, TEACHER_NAMES, boundary_mask, cev, design, get_teacher, load_teacher_model, mc_legs, path_diagnostics, training_labels
from autocall.surrogate.teachers.anchors import (
    ANCHOR_PATHS,
    ANCHORS_HINT,
    ANCHORS_KEY,
    CORRELATION_SOLVE_KEYS,
    ILLUSTRATIVE_PARAMETERS,
    LEVEL_BRACKET,
    MATCHING_RULES,
    QUICK_ANCHOR_PATHS,
    RULE_NAMES,
    RULES,
    SCENARIO_KEYS,
    SCENARIOS,
    SMILE_KEYS,
    ModelParameters,
    anchors_from_metrics,
    derived,
    feature_row,
    has_closed_form_correlation,
    has_closed_form_level,
    match,
    realised_correlation,
    smile_statistics,
    solve_level,
    solve_shock_correlation,
)
from conftest import assert_json_close

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import render_docs as rd  # noqa: E402
import site_guards as sg  # noqa: E402
import train_surrogate as published  # noqa: E402
import train_teachers as ts  # noqa: E402

SCRIPT = ROOT / "scripts" / "train_teachers.py"
FIVE = ("merton", "heston", "bates", "cev", "regime")  # the teachers the script trains
STEPPING = ("heston", "bates", "cev")
TIMEOUT = 300  # seconds: far above a quick run
Z_MAX = 5.0  # standard errors
SAME_DRAWS = 0.5  # float32 against float64 on the same random numbers: largest difference of a leg, in label standard errors
BLOCK_KEYS = {"label", "features", "domain", "training_box", "scheme", "training", "test_set", "accuracy_bp", "speed", "nested_bs_check", "scheme_check", "seeds"}
TOP_KEYS = {"generated_by", "mode", "assumptions", "product", "reference_bs", "teachers", "comparison", "comparison_atm", "summary", "timings_seconds"}
COMPARISONS = {"variance": "comparison", "atm": "comparison_atm"}  # rule -> key of its comparison
# Cells of the base scenario under each rule: the comparison of the rule "variance", then that of the rule "atm".
VARIANCE_CELLS = ("fair_coupon_base", "fair_coupon_base_se", "coupon_gap_to_bs_base_bp", "coupon_gap_to_bs_base_se_bp", "anchor_atm_vol_base", "anchor_atm_vol_base_se")
ATM_CELLS = ("fair_coupon_base_atm_rule", "fair_coupon_base_atm_rule_se", "coupon_gap_to_bs_base_atm_rule_bp", "coupon_gap_to_bs_base_atm_rule_se_bp", "anchor_level_base_atm_rule", "anchor_level_base_atm_rule_se")
# Cells every trained teacher must fill with a number once the comparisons have run.
REQUIRED_CELLS = (
    "n_inputs",
    "price_rmse_noise_adjusted_all_bp",
    "price_rmse_noise_adjusted_interior_bp",
    "price_rmse_noise_adjusted_boundary_bp",
    "price_rmse_noise_adjusted_outside_bp",
    "speedup_at_equal_precision",
    *VARIANCE_CELLS,
    *ATM_CELLS,
    "knock_in_probability_base",
    "knock_in_probability_base_se",
)
SCHEME_CELLS = ("steps_per_year", "scheme_coupon_bias_base_bp", "scheme_coupon_bias_base_se_bp")  # empty for an exact sampler
ANCHOR_ENTRY_KEYS = ("features", "breaches", "inside_domain", "outside_domain", "derived", "level", "level_se", "level_evaluations", "smile", "correlation_solve")  # what a comparison entry holds of its anchor: the whole entry of the anchors
# Error of the solved inputs: sizes of the moves, and for each Monte Carlo standard error of an entry the quantity whose slope it
# takes and the unit of the key against that of the slope.
LEVEL_BUMP, SHOCK_BUMP = 0.02, 0.01  # relative move of a solved level, absolute move of a solved shock correlation
SLOPE_NAMES = ("A", "K", "fair_coupon", "price_at_bs_coupon", "knock_in_probability", "worst_given_knock_in", "expected_life_years", "end_probability")
SOLVED_INPUT_KEYS = {"value", "se", "bump", "difference", "one_sided", "between", "refused", "slopes", "se_parts"}
ERROR_KEYS = {  # Monte Carlo standard error -> (its total, the quantity whose slope the total takes, unit of the key against that of the slope)
    "A_se": ("A_se_total", "A", 1.0),
    "K_se": ("K_se_total", "K", 1.0),
    "fair_coupon_se": ("fair_coupon_se_total", "fair_coupon", 1.0),
    "A_gap_to_bs_se_bp": ("A_gap_to_bs_se_total_bp", "A", BP),
    "K_gap_to_bs_se_bp": ("K_gap_to_bs_se_total_bp", "K", BP),
    "coupon_gap_to_bs_se_bp": ("coupon_gap_to_bs_se_total_bp", "fair_coupon", BP),
    "price_at_bs_coupon_se": ("price_at_bs_coupon_se_total", "price_at_bs_coupon", 1.0),
    "price_gap_to_bs_se_bp": ("price_gap_to_bs_se_total_bp", "price_at_bs_coupon", BP),
    "knock_in_probability_se": ("knock_in_probability_se_total", "knock_in_probability", 1.0),
    "knock_in_probability_gap_to_bs_se": ("knock_in_probability_gap_to_bs_se_total", "knock_in_probability", 1.0),
    "worst_given_knock_in_se": ("worst_given_knock_in_se_total", "worst_given_knock_in", 1.0),
    "worst_given_knock_in_gap_to_bs_se": ("worst_given_knock_in_gap_to_bs_se_total", "worst_given_knock_in", 1.0),
    "loss_given_knock_in_se": ("loss_given_knock_in_se_total", "worst_given_knock_in", 1.0),  # the complement to one of worst_given_knock_in: the same error
    "expected_life_years_se": ("expected_life_years_se_total", "expected_life_years", 1.0),
    "expected_life_years_gap_to_bs_se": ("expected_life_years_gap_to_bs_se_total", "expected_life_years", 1.0),
    "end_probability_se": ("end_probability_se_total", "end_probability", 1.0),
}
TAIL_ERROR = ("probability_below_se", "probability_below_se_total", "worst_of_at_maturity")  # the same, inside worst_of_at_maturity (base scenario)
# Tiny full-mode sizes for the runs in process.
TINY = replace(ts.QUICK, log2_draws=10, n_test=16, n_outside=8, comparison_paths=1024)
# A solved level meets its rule to the tolerance of the root finder (LEVEL_XTOL on the level; the statistic moves about one for one with it).
# Allowance on the statistic, as a volatility or a variance.
SOLVED_LEVEL = 1e-5
needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available on this machine")


def run_script(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, timeout=TIMEOUT, cwd=ROOT)


def load_strict(path: Path) -> dict:
    """The JSON file at `path`; fails on a NaN or Infinity token (the scripts write null instead)."""

    def refuse(token: str):
        raise AssertionError(f"{path} holds the token {token}")

    return json.loads(path.read_text(), parse_constant=refuse)


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def leaf(doc: dict, path: str):
    """The value at a key path written as scripts/render_docs.py writes them; None when the path leads nowhere."""
    try:
        return rd.resolve(doc, rd.parse_path(path)[0])
    except rd.ValueProblem:
        return None


def assert_rows_copy_their_leaves(doc: dict) -> None:
    """Every summary cell is the leaf of `doc` its row names (same file: exact equality), and an empty cell says why."""
    assert [row["teacher"] for row in doc["summary"]] == [name for name in TEACHER_NAMES if name == "bs" or name in doc["teachers"]]
    for row in doc["summary"]:
        assert set(row) == {"teacher", *ts.SUMMARY_CELLS, "sources", "unavailable"}, row["teacher"]
        assert set(row["sources"]) <= set(ts.SUMMARY_CELLS) and set(row["unavailable"]) <= set(ts.SUMMARY_CELLS)
        for cell in ts.SUMMARY_CELLS:
            where = f"{row['teacher']}.{cell}"
            if cell in row["sources"]:
                assert row[cell] == leaf(doc, row["sources"][cell]), where
            else:
                assert row[cell] is None, where
            assert (row[cell] is None) == (cell in row["unavailable"]), where
            assert row[cell] is None or isinstance(row[cell], str) or is_number(row[cell]), where


def price_se(entry: dict, coupon: float) -> float:
    """Standard error of A + c K at coupon rate c, from the errors and the covariance of the two legs of a comparison entry."""
    return math.sqrt(entry["A_se"] ** 2 + coupon**2 * entry["K_se"] ** 2 + 2 * coupon * entry["cov_AK"])


def walk(node, path=()):
    """(path, key, value) of every dict entry of a JSON tree."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield path, key, value
            yield from walk(value, (*path, key))
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from walk(value, (*path, i))


def base_entries(doc: dict) -> dict[str, dict]:
    """{rule: {teacher: its entry on the base scenario}} of the two comparisons of `doc`."""
    out = {}
    for rule, key in COMPARISONS.items():
        scenario = doc[key]["scenarios"][0]
        assert scenario["name"] == doc[key]["base_scenario"] == "base"
        out[rule] = scenario["teachers"]
    return out


def anchors_block(doc: dict) -> dict:
    """The anchors a run compared, rebuilt from its two comparisons in the layout of `build_anchors` (a copy that shares nothing with `doc`)."""
    first = doc[COMPARISONS[RULE_NAMES[0]]]
    block = {
        "matching_rules": first["matching_rules"],
        "rules": {rule: doc[key]["rule_statement"] for rule, key in COMPARISONS.items()},
        "parameters": first["parameters"],
        "parameters_are_illustrative": first["anchors_source"]["parameters_are_illustrative"],
        "monte_carlo": first["anchors_source"]["monte_carlo"],
    }
    for rule, key in COMPARISONS.items():
        block[SCENARIO_KEYS[rule]] = [
            {"name": scenario["name"], "bs": scenario["bs"], "teachers": {name: {k: entry[k] for k in ANCHOR_ENTRY_KEYS} for name, entry in scenario["teachers"].items()}} for scenario in doc[key]["scenarios"]
        ]
    return copy.deepcopy(block)


def solved_inputs_of(entry: dict) -> dict[str, tuple[float, float]]:
    """{input: (value, standard error)} of the inputs of an anchor that are Monte Carlo estimates with a standard error, read from the anchor's own keys."""
    found = {}
    if entry["level_se"]:
        found["level"] = (entry["level"], entry["level_se"])
    solve = entry["correlation_solve"]
    if solve and solve["shock_correlation_se"]:
        found["shock_correlation"] = (solve["shock_correlation"], solve["shock_correlation_se"])
    return found


def quadrature(se, parts: list):
    """Root of the squared Monte Carlo error and of the squared parts: a float, or a list for a list of errors."""
    total = np.sqrt(np.asarray(se, dtype=float) ** 2 + sum(np.asarray(part, dtype=float) ** 2 for part in parts))
    return float(total) if total.ndim == 0 else total.tolist()


def assert_error_layout(entry: dict, where: object) -> None:
    """One comparison entry (plain JSON data) holds its solved inputs and, beside every Monte Carlo standard error, the total their parts make.

    Each solved input publishes value, standard error, bump, kind of difference, slopes and parts (size of the slope times the standard error).
    A total is the quadrature of the Monte Carlo error and the parts, null without a slope; without a solved input it is the Monte Carlo error itself.
    """
    inputs = solved_inputs_of(entry)
    solved = entry["solved_inputs"]
    assert list(solved) == list(inputs), where
    tail = entry.get("worst_of_at_maturity")
    names = {*SLOPE_NAMES, *((TAIL_ERROR[2],) if tail else ())}
    for key, (value, se) in inputs.items():
        info = solved[key]
        assert set(info) == SOLVED_INPUT_KEYS and (info["value"], info["se"]) == (value, se) and se > 0, (where, key)
        assert info["bump"] == pytest.approx(LEVEL_BUMP * value if key == "level" else SHOCK_BUMP, rel=1e-12), (where, key)
        assert info["difference"] in ("central", "forward", "backward", "none") and info["one_sided"] is (info["difference"] in ("forward", "backward")), (where, key)
        expected = {"central": [value - info["bump"], value + info["bump"]], "forward": [value, value + info["bump"]], "backward": [value - info["bump"], value], "none": None}[info["difference"]]
        assert set(info["refused"]) == {"central": set(), "forward": {"down"}, "backward": {"up"}, "none": {"down", "up"}}[info["difference"]], (where, key)
        if info["difference"] == "none":
            assert info["between"] is None and info["slopes"] is None and info["se_parts"] is None, (where, key)
            continue
        assert info["between"] == pytest.approx(expected, rel=1e-12), (where, key)
        assert set(info["slopes"]) == set(info["se_parts"]) == names, (where, key)
        for name in names:
            assert info["se_parts"][name] == pytest.approx((np.abs(info["slopes"][name]) * se).tolist(), rel=1e-12, abs=0.0), (where, key, name)
    measured = all(info["slopes"] is not None for info in solved.values())
    errors = [(entry, *row) for row in ERROR_KEYS.items()] + ([(tail, TAIL_ERROR[0], TAIL_ERROR[1:])] if tail else [])
    for holder, se_key, (total_key, name, *scale) in errors:
        se, total = holder[se_key], holder[total_key]
        if not solved:
            assert total == se, (where, total_key)  # no solved input: the Monte Carlo error is the whole of it
        elif not measured:
            assert total is None, (where, total_key)
        elif se is None:
            assert total is None, (where, total_key)
        else:
            parts = [(np.asarray(info["se_parts"][name]) * (scale[0] if scale else 1.0)).tolist() for info in solved.values()]
            assert total == pytest.approx(quadrature(se, parts), rel=1e-12), (where, total_key)
            assert np.all(np.asarray(total) >= np.asarray(se)), (where, total_key)
    assert {key for key in entry if key.endswith(("_se", "_se_bp"))} == {*ERROR_KEYS, "level_se"}, where
    assert {key for key in entry if "_se_total" in key} == {total_key for total_key, *_ in ERROR_KEYS.values()}, where
    if tail:
        assert set(tail) == {"levels", "probability_below", *TAIL_ERROR[:2]}, where


@pytest.fixture(scope="module")
def quick(tmp_path_factory) -> tuple[Path, dict]:
    """One quick run of the five teachers and of the two comparisons, by subprocess: (output folder, the metrics it wrote)."""
    out = tmp_path_factory.mktemp("teachers_quick")
    proc = run_script("--quick", "--output", str(out))
    assert proc.returncode == 0, proc.stderr
    return out, load_strict(out / "metrics" / "teachers.json")


@pytest.fixture(scope="module")
def rerun(quick) -> dict:
    """A second quick run in the same folder, in process, on one teacher, with the model and the test set of the first: the metrics it wrote.

    Its anchors are those of the first run, replayed from its metrics instead of solved again. The call the script
    makes to build them is recorded and checked.
    """
    out, first = quick
    block = anchors_from_metrics({ANCHORS_KEY: anchors_block(first)})
    calls = []

    def replay(params, **settings):
        calls.append((params, settings))
        return copy.deepcopy(block)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ts, "build_anchors", replay)
        doc = ts.main(["--quick", "--output", str(out), "--teachers", "merton", "--reuse-model", "--reuse-test-set"])
    assert calls == [(ILLUSTRATIVE_PARAMETERS, {"n_paths": ts.SMOKE_ANCHOR_PATHS})]
    on_disk = load_strict(out / "metrics" / "teachers.json")
    assert doc == on_disk
    return on_disk


@pytest.fixture(scope="module")
def smoke_anchors() -> tuple[dict, dict, dict]:
    """What a quick run makes of its anchors, built here in process: (block, where it comes from, fingerprints for the provenance)."""
    return ts.load_anchors(True, ts.QUICK)


# Settings


def test_settings_repeat_the_published_black_scholes_run():
    assert ts.NEW_TEACHERS == FIVE and ts.GENERATED_BY == "scripts/train_teachers.py"
    cfg, ref = ts.RunConfig(), published.RunConfig()
    assert cfg.arch == ref.arch and (cfg.log2_draws, cfg.paths_per_draw, cfg.train_margin) == (ref.log2_draws, ref.paths_per_draw, ref.train_margin)
    assert (cfg.n_test, cfg.test_paths, cfg.speed_repeats) == (ref.n_test, ref.test_paths, ref.speed_repeats)
    changed = {k for k, v in asdict(cfg.train).items() if asdict(ref.train)[k] != v}
    assert changed == {"max_seconds"} and cfg.train.max_seconds > ref.train.max_seconds  # only the wall-clock guard is raised
    assert ts.QUICK.device == "cpu" and ts.QUICK.arch == published.QUICK.arch and ts.QUICK.train == published.QUICK.train
    assert ts.TIMING_COUPON == published.EXTRAP_COUPON and ts.TARGET_PRICE == TARGET_PRICE
    # seeds: one stride per teacher, larger than any base seed and its point offsets
    assert len(set(ts.BASE_SEEDS.values())) == len(ts.BASE_SEEDS) and max(ts.BASE_SEEDS.values()) + cfg.n_test < ts.SEED_STRIDE
    assert ts.teacher_seeds("bs") == ts.BASE_SEEDS and ts.teacher_seeds("regime")["fit"] == ts.BASE_SEEDS["fit"] + 5 * ts.SEED_STRIDE
    assert all(type(seed) is int for name in TEACHER_NAMES for seed in ts.teacher_seeds(name).values())  # torch.Generator.manual_seed refuses a numpy integer
    # a Monte Carlo call seeds its point j with seed + j: the seeds each role of paths may reach (offsets of the script, full sizes) form ranges
    # that do not overlap, within a teacher's stride. No run shares its paths with another, the comparisons of the two rules included
    reach = {
        "train_paths": 1 + get_teacher("bs").features[-1].hi,  # seed + T, up to the longest maturity
        "test_paths": cfg.n_test,
        "outside_paths": cfg.n_outside,
        "nested_paths": cfg.nested_points,
        "nested_bs_paths": cfg.nested_points,
        "speed_paths": 1,
        "scheme_paths": ts.SCHEME_SEED_STEP * max(len(points) for points in ts.SCHEME_STRESS.values()) + len(cfg.scheme_step_factors) + 2,  # SCHEME_SEED_STEP p + s, one more for the shares
        "comparison_paths": len(SCENARIOS),
        "preflight_paths": 1,
        "comparison_atm_paths": len(SCENARIOS),
    }
    assert set(reach) == {role for role in ts.BASE_SEEDS if role.endswith("_paths")} and len(cfg.scheme_step_factors) + 2 <= ts.SCHEME_SEED_STEP
    ranges = sorted((ts.BASE_SEEDS[role], ts.BASE_SEEDS[role] + count) for role, count in reach.items())
    assert all(end <= start for (_, end), (start, _) in zip(ranges, ranges[1:])) and ranges[-1][1] <= ts.SEED_STRIDE
    # one comparison per rule of the anchors module, each with its key in the metrics and its own seeds; the primary rule serves the per-teacher stages
    assert ts.COMPARISON_KEYS == COMPARISONS and tuple(ts.COMPARISON_KEYS) == RULE_NAMES and ts.PRIMARY_RULE == RULE_NAMES[0] == "variance"
    assert ts.COMPARISON_SEEDS == {"variance": "comparison_paths", "atm": "comparison_atm_paths"} and set(ts.RULE_LABELS) == set(RULE_NAMES)
    # the anchors a quick run builds: a smoke size in the smoke configuration, the small size of the anchors module by default, never the size of a full anchors run
    assert ts.QUICK.quick_anchor_paths == ts.SMOKE_ANCHOR_PATHS < cfg.quick_anchor_paths == QUICK_ANCHOR_PATHS < ANCHOR_PATHS and ts.SMOKE_ANCHOR_PATHS % 2 == 0
    # the stress points of the scheme check name features of their teacher, and only time-stepping teachers have some
    for name, points in ts.SCHEME_STRESS.items():
        teacher = get_teacher(name)
        assert "steps_per_year" in teacher.scheme and all(set(moves) <= set(teacher.names) and set(moves.values()) <= {"lo", "hi"} for moves in points.values())
    assert set(ts.SCHEME_STRESS) == {name for name in FIVE if "steps_per_year" in get_teacher(name).scheme} == set(STEPPING)


def test_teachers_argument():
    parser = ts.argparse.ArgumentParser()
    assert ts.parse_teachers("cev, merton,cev", parser) == ["merton", "cev"]
    assert ts.parse_teachers(",".join(FIVE), parser) == list(FIVE) and ts.parse_teachers("none", parser) == []
    for bad in ("bs", "merton,sabr", "", "none,cev"):
        with pytest.raises(SystemExit):
            ts.parse_teachers(bad, parser)


# The quick run


def test_quick_run_writes_the_artefacts_of_every_teacher(quick):
    out, _ = quick
    on_disk = load_strict(out / "metrics" / "teachers.json")
    for name in FIVE:
        teacher, directory = get_teacher(name), out / "surrogate" / "teachers" / name
        assert {p.name for p in directory.iterdir()} == {"model.pt", "model.json", "test_set.npz", "block.json"}
        model, info = load_teacher_model(directory)
        assert model.teacher_name == name and model.feature_names == teacher.names and info["mode"] == "quick" and info["generated_by"] == ts.GENERATED_BY
        assert info["seeds"] == ts.teacher_seeds(name) and info["training_box"] == teacher.box_dict(ts.QUICK.train_margin)
        history = info["val_loss_history"]
        assert len(history) == info["training"]["epochs_run"] and history[-1] < 0.7 * history[0]
        with torch.no_grad():
            legs = model(torch.as_tensor(design(teacher, 8, 1), dtype=torch.float32))
        assert legs.shape == (8, 2) and bool(torch.isfinite(legs).all())
        load_strict(directory / "model.json")
        assert load_strict(directory / "block.json") == on_disk["teachers"][name]

        with np.load(directory / "test_set.npz") as archive:
            test = {key: archive[key] for key in archive.files}
        assert set(test) == ts.TEST_SET_KEYS and int(test["paths"]) == ts.QUICK.test_paths and str(test["device"]) == "cpu" and str(test["dtype"]) == "float64"
        assert test["x"].shape == (ts.QUICK.n_test, teacher.dim) and test["outside_x"].shape == (ts.QUICK.n_outside, teacher.dim)
        assert np.array_equal(test["x"], design(teacher, ts.QUICK.n_test, ts.teacher_seeds(name)["test_design"])) and teacher.contains(test["x"]).all()
        assert not teacher.contains(test["outside_x"]).any() and teacher.contains(test["outside_x"], ts.QUICK.outside_margin).all()
        for prefix in ("", "outside_"):
            assert all(np.isfinite(test[prefix + key]).all() for key in LEG_KEYS) and (test[prefix + "var_A"] >= 0).all() and (test[prefix + "K"] > 0).all()
            assert ((test[prefix + "coupon"] >= ts.COUPON_RANGE[0]) & (test[prefix + "coupon"] <= ts.COUPON_RANGE[1])).all()
        # the cached legs are those of the public Monte Carlo with the recorded seed: point j uses seed + j
        j = 3
        again = mc_legs(teacher, test["x"][j : j + 1], ts.QUICK.test_paths, ts.teacher_seeds(name)["test_paths"] + j)
        assert all(again[key][0] == pytest.approx(test[key][j], rel=1e-12) for key in LEG_KEYS)
        again = mc_legs(teacher, test["outside_x"][j : j + 1], ts.QUICK.test_paths, ts.teacher_seeds(name)["outside_paths"] + j)
        assert all(again[key][0] == pytest.approx(test["outside_" + key][j], rel=1e-12) for key in LEG_KEYS)

        accuracy = on_disk["teachers"][name]["accuracy_bp"]
        errors = point_errors(predict(model, test["x"]), test, test["coupon"], TARGET_PRICE)
        boundary = boundary_mask(teacher, test["x"])
        assert (accuracy["n_interior"], accuracy["n_boundary"]) == (int((~boundary).sum()), int(boundary.sum()))
        for zone, mask in (("all", None), ("interior", ~boundary), ("boundary", boundary)):
            assert_json_close(accuracy[zone], summarise(errors, mask), rel=1e-9, abs_tol=1e-9)
        outside = {key: test["outside_" + key] for key in LEG_KEYS}
        errors = point_errors(predict(model, test["outside_x"]), outside, test["outside_coupon"], TARGET_PRICE)
        beyond = ~teacher.contains(test["outside_x"], ts.QUICK.train_margin)
        assert_json_close(accuracy["outside"], summarise(errors), rel=1e-9, abs_tol=1e-9)
        assert_json_close(accuracy["outside_beyond_training_box"], summarise(errors, beyond), rel=1e-9, abs_tol=1e-9)
        assert accuracy["n_outside_beyond_training_box"] == int(beyond.sum())
        seeds = ts.teacher_seeds(name)
        assert np.array_equal(test["coupon"], np.random.default_rng(seeds["test_coupons"]).uniform(*ts.COUPON_RANGE, ts.QUICK.n_test))
        assert np.array_equal(test["outside_coupon"], np.random.default_rng(seeds["outside_coupons"]).uniform(*ts.COUPON_RANGE, ts.QUICK.n_outside))

        errors = point_errors(predict(model, test["x"]), test, test["coupon"], TARGET_PRICE)
        matched, _ = published.matched_paths(ts.QUICK, accuracy["all"]["price"]["rmse_noise_adjusted"], errors["price"][1])
        assert on_disk["teachers"][name]["speed"]["mc_matched_paths"] == max(4, min(matched, ts.QUICK.max_matched_paths) // 2 * 2)

    for figure in ts.FIGURES:
        assert (out / "figures" / figure).stat().st_size > 10_000
    assert on_disk["figures"] == list(ts.FIGURES) and on_disk["tables"] == list(ts.TABLES)
    summary = pd.read_csv(out / "tables" / ts.TABLES[0])
    assert list(summary["teacher"]) == list(TEACHER_NAMES) and list(summary.columns) == ["teacher", *ts.SUMMARY_CELLS]
    for row, saved in zip(on_disk["summary"], summary.to_dict("records")):
        for cell in ("price_rmse_noise_adjusted_all_bp", "knock_in_probability_base", "steps_per_year", "coupon_gap_to_bs_base_atm_rule_bp", "anchor_level_base_atm_rule"):
            assert math.isnan(saved[cell]) if row[cell] is None else saved[cell] == pytest.approx(row[cell], rel=1e-9), (row["teacher"], cell)
    # the comparison table: one row per rule, scenario and teacher, the rule first, the level, the correlation solve and the smile of the anchor
    # beside the prices, each Monte Carlo standard error followed by its total, then the solved inputs
    comparison = pd.read_csv(out / "tables" / ts.TABLES[1])
    columns = list(comparison.columns)
    assert columns[:3] == ["rule", "scenario", "teacher"] and {"level", "level_se", *SMILE_KEYS, "fair_coupon", "coupon_gap_to_bs_bp", "seed"} <= set(columns)
    assert {"shock_correlation", "shock_correlation_se", "realised_correlation", "realised_correlation_se", "inside_domain", "outside_domain"} <= set(columns)
    for se_key in ("A_se", "K_se", "fair_coupon_se", "coupon_gap_to_bs_se_bp", "price_gap_to_bs_se_bp", "knock_in_probability_se", "loss_given_knock_in_se", "expected_life_years_se"):
        assert columns[columns.index(se_key) + 1] == ERROR_KEYS[se_key][0], se_key
    per_input = [f"{key}_bump" for key in ("level", "shock_correlation")] + [f"{key}_difference" for key in ("level", "shock_correlation")]
    per_input += [f"fair_coupon_{what}_{key}" for key in ("level", "shock_correlation") for what in ("slope_in", "se_from")]
    assert set(per_input) <= set(columns) and len(set(columns)) == len(columns)
    assert len(comparison) == len(RULE_NAMES) * len(SCENARIOS) * len(TEACHER_NAMES) and np.isfinite(comparison["fair_coupon"]).all()
    assert list(comparison["rule"].drop_duplicates()) == list(RULE_NAMES) and comparison["seed"].is_unique
    assert comparison["outside_domain"].isna().all() and comparison["inside_domain"].all()
    for rule, key in COMPARISONS.items():
        rows = comparison[comparison["rule"] == rule]
        assert list(rows["scenario"].drop_duplicates()) == [name for name, _ in SCENARIOS] and all(list(part["teacher"]) == list(TEACHER_NAMES) for _, part in rows.groupby("scenario"))
        for name in ("heston", "cev", "bs"):
            entry = on_disk[key]["scenarios"][-1]["teachers"][name]
            saved = rows[(rows["scenario"] == SCENARIOS[-1][0]) & (rows["teacher"] == name)].iloc[0]
            cells = {"level": entry["level"], "level_se": entry["level_se"], "atm_vol": entry["smile"]["atm_vol"], "fair_coupon": entry["fair_coupon"], "coupon_gap_to_bs_bp": entry["coupon_gap_to_bs_bp"]}
            cells.update({column: entry[column] for row in ERROR_KEYS.items() for column in (row[0], row[1][0]) if column in columns})
            cells.update({column: (entry["correlation_solve"] or {}).get(column) for column in CORRELATION_SOLVE_KEYS if column in columns})
            for input_name in ("level", "shock_correlation"):
                info = entry["solved_inputs"].get(input_name, {})
                cells.update({f"{input_name}_bump": info.get("bump"), f"{input_name}_difference": info.get("difference")})
                cells.update({f"fair_coupon_slope_in_{input_name}": (info.get("slopes") or {}).get("fair_coupon"), f"fair_coupon_se_from_{input_name}": (info.get("se_parts") or {}).get("fair_coupon")})
            for column, value in cells.items():
                where = (rule, name, column)
                if value is None:
                    assert pd.isna(saved[column]), where
                elif isinstance(value, str):
                    assert saved[column] == value, where
                else:
                    assert saved[column] == pytest.approx(value, rel=1e-9), where
            assert saved["seed"] == entry["seed"] and saved["paths"] == ts.QUICK.comparison_paths
            assert pd.isna(saved["shock_correlation"]) == (name != "cev") and pd.isna(saved["level_bump"]) == (not entry["level_se"]), (rule, name)


def test_quick_metrics_have_the_agreed_structure(quick):
    out, m = quick
    assert TOP_KEYS <= set(m) and m["generated_by"] == "scripts/train_teachers.py" and m["mode"] == "quick"
    assert m["teachers_computed"] == list(ts.RUN_ORDER) and m["teachers_reread"] == [] and m["teachers_absent"] == {} and set(m["teachers"]) == set(FIVE)
    assert m["config"]["n_test"] == ts.QUICK.n_test and m["config"]["device"] == "cpu" and m["product"]["coupon_barrier"] == PAYOFF_RULES["coupon_barrier"]
    assert m["config"]["quick_anchor_paths"] == ts.SMOKE_ANCHOR_PATHS and m["anchors_outside_domain"] == [] == m["anchors_with_breaches"]

    # sentences without a long number: the site guards would read one as a raw value (and the file holds none under a guarded key)
    assert m["assumptions"] and all(isinstance(s, str) and s for s in m["assumptions"]) and ts.long_numbers(m["assumptions"]) == []
    assert ts.long_numbers(["sizes such as 2,097,152 draws", "a 0.0625 variance", "256 paths, 25%"]) == ["2,097,152"]
    assert sg.raw_values(out / "metrics") == {}
    # the assumptions name the two rules and why, what a level is, the leverage transfer
    text = " ".join(m["assumptions"])
    assert all(phrase in text for phrase in ("comparison_atm", "what is held fixed", "What a level is", "level_se", "leverage of the index fit", "illustrative values"))
    # and the solved shock correlation of cev and the error of the solved inputs in the totals
    assert all(phrase in text for phrase in ("shock correlation", "correlation_solve", "Error of the solved inputs", "_se_total", "solved_inputs", "solved_input_bumps", "first order", "differences_not_central"))
    assert "is not in their standard errors" not in text and "instantaneous correlation of the returns" not in text
    assert "illustrative values" not in " ".join(ts.assumptions(ts.RunConfig(), False)) and ts.long_numbers(ts.assumptions(ts.RunConfig(), False)) == []

    # durations sit under keys holding "seconds"; the other keys the metrics diff leaves out are ratios of two times and machine loads
    left_out = {key for _, key, _ in walk(m) if excluded_key(key)}
    assert {"timings_seconds", "label_seconds", "train_seconds", "nn_single_cpu_seconds", "mc_matched_cpu_float64_seconds"} <= left_out
    assert all("seconds" in key or key.startswith(("speedup", "load_average")) for key in left_out), sorted(left_out)
    assert m["timings_seconds"]["total"] >= sum(m["timings_seconds"]["teachers"].values()) > 0 and m["timings_seconds"]["anchors"] > 0
    assert m["timings_seconds"]["comparison"] >= sum(m[key]["seconds"] for key in COMPARISONS.values()) > 0

    reference = m["reference_bs"]
    assert reference["leaves"] is None and "quick" in reference["reason"] and reference["teacher"]["n_inputs"] == get_teacher("bs").dim == 6

    seeds = [seed for name in FIVE for seed in m["teachers"][name]["seeds"].values()]
    assert len(set(seeds)) == len(seeds) == len(FIVE) * len(ts.BASE_SEEDS)

    for name in FIVE:
        teacher, block = get_teacher(name), m["teachers"][name]
        assert BLOCK_KEYS <= set(block), name
        assert block["label"] == teacher.label and block["features"] == list(teacher.names) and block["n_inputs"] == teacher.dim
        assert block["domain"] == teacher.box_dict() and block["training_box"] == teacher.box_dict(ts.QUICK.train_margin) and block["scheme"] == dict(teacher.scheme)
        assert block["seeds"] == ts.teacher_seeds(name) and block["mode"] == "quick" and block["architecture"]["n_inputs"] == teacher.dim
        assert block["assumptions"] == list(teacher.assumptions) and ts.long_numbers(block["assumptions"]) == []

        training = block["training"]
        assert training["config"] == {**asdict(ts.QUICK.train), "seed": ts.teacher_seeds(name)["fit"]} and training["n_draws"] == 2**ts.QUICK.log2_draws
        assert training["label_noise_se"]["A_bp"] > 0 and training["label_noise_se"]["K_bp"] > 0 and training["stop_reason"] in ("max_epochs", "early_stopping")
        assert set(training["config_changes_from_published_run"]) >= {"seed", "max_seconds"} and block["reused_model"] is False

        accuracy = block["accuracy_bp"]
        assert accuracy["n_interior"] + accuracy["n_boundary"] == ts.QUICK.n_test == accuracy["all"]["price"]["n"] and accuracy["n_interior"] > 0
        assert accuracy["n_outside"] == ts.QUICK.n_outside == accuracy["outside"]["price"]["n"] and 0 < accuracy["n_outside_beyond_training_box"] <= ts.QUICK.n_outside
        for zone in ("all", "interior", "boundary", "outside"):
            for quantity in ("A", "K", "price", "coupon_98"):
                stats = accuracy[zone][quantity]
                assert is_number(stats["rmse"]) and 0 <= stats["rmse_noise_adjusted"] <= stats["rmse"] and stats["rms_label_se"] > 0, (name, zone, quantity)
        assert set(accuracy["by_maturity"]) <= {str(t) for t in range(2, 9)} and sum(v["price"]["n"] for v in accuracy["by_maturity"].values()) == ts.QUICK.n_test

        test_set = block["test_set"]
        assert (test_set["n_points"], test_set["n_outside_points"], test_set["paths_per_point"]) == (ts.QUICK.n_test, ts.QUICK.n_outside, ts.QUICK.test_paths)
        assert test_set["reused_cache"] is False and test_set["seconds"] > 0 and test_set["device"] == "cpu"
        # same random numbers: the float32 effect is well below the Monte Carlo error (one path in a few thousand may still cross a
        # barrier on rounding), where independent normals would differ by about one and a half standard errors
        check = test_set["dtype_check"]
        assert check["n_points"] == ts.QUICK.dtype_check_points and check["device_check"] is None
        assert check["max_abs_A_bp"] < SAME_DRAWS * min(check["label_se_A_bp"]) and check["max_abs_K_bp"] < SAME_DRAWS * min(check["label_se_K_bp"])

        speed = block["speed"]
        assert set(speed["timing_point"]) == set(teacher.names) and speed["coupon"] == ts.TIMING_COUPON and speed["mc_matched_paths"] % 2 == 0
        assert 4 <= speed["mc_matched_paths"] <= ts.QUICK.max_matched_paths == speed["mc_matched_cap"] and speed["mc_matched_price_se_bp"] > 0
        assert speed["nn_single_cpu_seconds"] > 0 and speed["mc_matched_cpu_float64_seconds"] > 0
        assert speed["speedup_mc_matched_cpu_over_nn_single_cpu"] == pytest.approx(speed["mc_matched_cpu_float64_seconds"] / speed["nn_single_cpu_seconds"])

        nested = block["nested_bs_check"]
        assert nested["n_points"] == ts.QUICK.nested_points and len(nested["A_z"]) == len(nested["K_z"]) == nested["n_points"] and nested["max_abs_z"] < Z_MAX
        rows = np.array(nested["teacher_points"])
        assert rows.shape == (nested["n_points"], teacher.dim) and teacher.contains(rows).all() and np.allclose(rows, teacher.bs_limit(np.array(nested["bs_points"])))
        assert is_number(nested["network_error_bp"]["price"]["rmse"])
        got = mc_legs(teacher, rows, ts.QUICK.test_paths, block["seeds"]["nested_paths"])
        ref = mc_legs(get_teacher("bs"), np.array(nested["bs_points"]), ts.QUICK.test_paths, block["seeds"]["nested_bs_paths"])
        assert np.allclose(nested["A_difference_bp"], (got["A"] - ref["A"]) * BP, atol=1e-6) and np.any(np.abs(nested["A_difference_bp"]) > 1e-6)
        assert np.allclose(nested["K_z"], (got["K"] - ref["K"]) / np.sqrt(got["var_K"] + ref["var_K"]), atol=1e-9)

        scheme = block["scheme_check"]
        if name not in STEPPING:
            assert scheme["applies"] is False and scheme["reason"] and "steps_per_year" not in teacher.scheme
            continue
        default = teacher.scheme["steps_per_year"]
        assert scheme["applies"] is True and scheme["default_steps_per_year"] == default and scheme["paths_per_run"] == ts.QUICK.scheme_paths
        assert scheme["steps_per_year"] == sorted(round(f * default) for f in ts.QUICK.scheme_step_factors) and scheme["reference_steps_per_year"] == max(scheme["steps_per_year"])
        assert [p["name"] for p in scheme["points"]] == ["base_anchor", *ts.SCHEME_STRESS[name]]
        anchor = scheme["points"][0]["features"]
        edges = {f.name: {"lo": f.lo, "hi": f.hi} for f in teacher.features}
        for point in scheme["points"][1:]:
            moves = ts.SCHEME_STRESS[name][point["name"]]
            assert point["features"] == {**anchor, **{feature: edges[feature][edge] for feature, edge in moves.items()}} != anchor
        p, s = 1, len(scheme["steps_per_year"]) - 1  # a row of the table again, with the seed the script documents for it
        again = ts.scheme_run(
            import_module(f"autocall.surrogate.teachers.{name}").sample_assets,
            teacher,
            feature_row(teacher, scheme["points"][p]["features"]),
            scheme["steps_per_year"][s],
            ts.QUICK.scheme_paths,
            block["seeds"]["scheme_paths"] + ts.SCHEME_SEED_STEP * p + s,
            "cpu",
            torch.float64,
        )
        saved = scheme["points"][p]["rows"][s]
        assert np.allclose(again["digital"], saved["digital"], rtol=1e-12) and np.allclose(again["put_se"], saved["put_se"], rtol=1e-9)
        assert again["fair_coupon"] == pytest.approx(saved["fair_coupon"], rel=1e-12) and again["fair_coupon_se"] == pytest.approx(saved["fair_coupon_se"], rel=1e-9)
        shares = ts.scheme_shares(teacher, feature_row(teacher, scheme["points"][p]["features"]), ts.QUICK.scheme_paths, block["seeds"]["scheme_paths"] + ts.SCHEME_SEED_STEP * p + len(scheme["steps_per_year"]), "cpu", torch.float64)
        assert shares == pytest.approx(scheme["points"][p]["branch_shares_at_default"], rel=1e-12) and ts.QUICK.scheme_paths < ts.SHARE_PATHS
        assert scheme["reference"] and scheme["branch_shares"] and f"rule {ts.PRIMARY_RULE!r}" in scheme["stress_points"]
        for point in scheme["points"]:
            assert point["inside_domain"] is True and set(point["features"]) == set(teacher.names) and point["dates_years"] == [1, point["features"]["maturity"]]
            assert point["levels"] == [point["features"]["barrier"], PAYOFF_RULES["coupon_barrier"], PAYOFF_RULES["autocall_trigger"]]
            assert all(0.0 <= share <= 1.0 for share in point["branch_shares_at_default"].values()) and point["branch_shares_at_default"]
            assert [row["steps_per_year"] for row in point["rows"]] == scheme["steps_per_year"]
            assert [row["steps_per_year"] for row in point["rows"] if row["is_default"]] == [default]
            reference = [row for row in point["rows"] if row["is_reference"]]
            assert len(reference) == 1 and reference[0]["steps_per_year"] == scheme["reference_steps_per_year"]
            assert reference[0]["fair_coupon_minus_reference_bp"] == 0.0 == reference[0]["fair_coupon_minus_reference_se_bp"] and not np.any(reference[0]["digital_minus_reference_bp"])
            for row in point["rows"]:
                digital, put = np.array(row["digital"]), np.array(row["put"])
                assert digital.shape == put.shape == (2, 3) and (np.diff(digital, axis=1) >= 0).all() and (np.diff(put, axis=1) > 0).all()
                assert ((digital > 0) & (digital < 1)).all() and (np.array(row["digital_se"]) > 0).all() and (np.array(row["put_se"]) > 0).all()
                assert row["fair_coupon"] == pytest.approx((TARGET_PRICE - row["A"]) / row["K"]) and row["fair_coupon_se"] > 0
                if not row["is_reference"]:  # independent simulations: the two errors add in quadrature
                    assert row["fair_coupon_minus_reference_bp"] == pytest.approx((row["fair_coupon"] - reference[0]["fair_coupon"]) * BP)
                    assert row["fair_coupon_minus_reference_se_bp"] == pytest.approx(math.hypot(row["fair_coupon_se"], reference[0]["fair_coupon_se"]) * BP)
                    assert np.allclose(row["digital_minus_reference_bp"], (digital - np.array(reference[0]["digital"])) * BP)
                    assert np.allclose(row["put_minus_reference_se_bp"], np.hypot(row["put_se"], reference[0]["put_se"]) * BP)
            at_default = next(row for row in point["rows"] if row["is_default"])
            assert point["default_minus_reference"]["fair_coupon_bp"] == at_default["fair_coupon_minus_reference_bp"]
            # two step counts in a quick run: too few to extrapolate the table, and the point says so
            assert point["extrapolation"]["applies"] is False and "step counts" in point["extrapolation"]["reason"] and len(point["rows"]) < ts.EXTRAPOLATION_ORDER + 2
        if name == "cev":  # the cap is a guard that never binds in the domain; an asset spends most time outside the window at the steep, high-volatility corner
            shares = [point["branch_shares_at_default"] for point in scheme["points"]]
            assert all(set(share) == {"window_share", "cap_share"} and share["cap_share"] == 0.0 for share in shares)
            assert 0.0 < shares[0]["window_share"] < shares[2]["window_share"] and shares[1]["window_share"] < shares[2]["window_share"]
        else:
            assert all(set(point["branch_shares_at_default"]) == {"exponential_branch_share", "gaussian_fallback_share"} for point in scheme["points"])


def test_quick_summary_has_a_finite_row_per_teacher(quick):
    _, m = quick
    assert_rows_copy_their_leaves(m)
    rows = {row["teacher"]: row for row in m["summary"]}
    assert list(rows) == list(TEACHER_NAMES)
    base = base_entries(m)
    sigma = m["comparison"]["scenarios"][0]["bs"]["sigma"]
    for name in FIVE:
        teacher, row = get_teacher(name), rows[name]
        assert all(is_number(row[cell]) for cell in REQUIRED_CELLS), name
        assert row["n_inputs"] == teacher.dim and row["label"] == teacher.label and row["scheme_kind"] == teacher.scheme["kind"]
        assert row["price_rmse_noise_adjusted_all_bp"] >= 0 and row["speedup_at_equal_precision"] > 0 and row["coupon_gap_to_bs_base_se_bp"] > 0 and row["coupon_gap_to_bs_base_atm_rule_se_bp"] > 0
        assert 0 < row["knock_in_probability_base"] < 1 and 0 < row["loss_given_knock_in_base"] < 1
        # a cell is empty only where the teacher has no time step, and the row says so
        assert set(row["unavailable"]) == (set() if name in STEPPING else set(SCHEME_CELLS)), name
        assert (row["steps_per_year"] == teacher.scheme["steps_per_year"]) if name in STEPPING else (row["steps_per_year"] is None)
        # each cell against the leaf it stands for, read here without the row's own `sources`
        block, entry, entry_atm = m["teachers"][name], base["variance"][name], base["atm"][name]
        for zone in ("all", "interior", "boundary", "outside"):
            assert row[f"price_rmse_noise_adjusted_{zone}_bp"] == block["accuracy_bp"][zone]["price"]["rmse_noise_adjusted"], (name, zone)
        assert row["n_interior"] == block["accuracy_bp"]["n_interior"] and row["mc_matched_paths"] == block["speed"]["mc_matched_paths"]
        assert row["speedup_at_equal_precision"] == block["speed"]["speedup_mc_matched_cpu_over_nn_single_cpu"]
        # the base scenario under the rule "variance": coupon, gap, and the at-the-money volatility this rule lets move. The standard error of an
        # estimate of the comparison is the total one (Monte Carlo and solved inputs); that of the anchor's own smile is the anchor's
        assert tuple(row[cell] for cell in VARIANCE_CELLS) == (entry["fair_coupon"], entry["fair_coupon_se_total"], entry["coupon_gap_to_bs_bp"], entry["coupon_gap_to_bs_se_total_bp"], entry["smile"]["atm_vol"], entry["smile"]["atm_vol_se"])
        # the base scenario under the rule "atm": coupon, gap, and the level equal at-the-money volatility takes
        assert tuple(row[cell] for cell in ATM_CELLS) == (entry_atm["fair_coupon"], entry_atm["fair_coupon_se_total"], entry_atm["coupon_gap_to_bs_bp"], entry_atm["coupon_gap_to_bs_se_total_bp"], entry_atm["level"], entry_atm["level_se"])
        # the cells keep their names and say which key they read: the total standard error
        for cell, key in (("fair_coupon_base_se", "comparison"), ("coupon_gap_to_bs_base_se_bp", "comparison"), ("fair_coupon_base_atm_rule_se", "comparison_atm"), ("coupon_gap_to_bs_base_atm_rule_se_bp", "comparison_atm")):
            what = "coupon_gap_to_bs_se_total_bp" if "gap" in cell else "fair_coupon_se_total"
            assert row["sources"][cell] == f'{key}.scenarios[name="base"].teachers.{name}.{what}', (name, cell)
        assert row["sources"]["knock_in_probability_base_se"].endswith(".knock_in_probability_se_total") and row["sources"]["loss_given_knock_in_base_se"].endswith(".loss_given_knock_in_se_total")
        # under "atm" every level is solved: the total is above the Monte Carlo error. Under "variance" it is so for cev alone
        assert row["fair_coupon_base_atm_rule_se"] > entry_atm["fair_coupon_se"] and row["coupon_gap_to_bs_base_atm_rule_se_bp"] > entry_atm["coupon_gap_to_bs_se_bp"], name
        assert (row["fair_coupon_base_se"] > entry["fair_coupon_se"]) == (name == "cev") == (row["coupon_gap_to_bs_base_se_bp"] > entry["coupon_gap_to_bs_se_bp"]), name
        # what each rule does not hold fixed: the at-the-money volatility under "variance" (measured), the level under "atm" (solved, with a standard error)
        assert row["anchor_atm_vol_base"] != sigma != row["anchor_level_base_atm_rule"] and row["anchor_atm_vol_base_se"] > 0 and row["anchor_level_base_atm_rule_se"] > 0
        assert row["fair_coupon_base"] != row["fair_coupon_base_atm_rule"] and row["coupon_gap_to_bs_base_bp"] != row["coupon_gap_to_bs_base_atm_rule_bp"]
        assert (row["knock_in_probability_base"], row["knock_in_probability_base_se"]) == (entry["knock_in_probability"], entry["knock_in_probability_se_total"])
        assert (row["loss_given_knock_in_base"], row["loss_given_knock_in_base_se"]) == (entry["loss_given_knock_in"], entry["loss_given_knock_in_se_total"])
        # the per-teacher stages keep the base anchor of the rule "variance": timing point, first row of the scheme check
        assert block["speed"]["timing_point"] == entry["features"] != entry_atm["features"] and ts.PRIMARY_RULE in block["speed"]["timing_point_source"]
        if name in STEPPING:
            at_anchor = block["scheme_check"]["points"][0]
            assert at_anchor["name"] == "base_anchor" and at_anchor["features"] == entry["features"]
            assert (row["scheme_coupon_bias_base_bp"], row["scheme_coupon_bias_base_se_bp"]) == (at_anchor["default_minus_reference"]["fair_coupon_bp"], at_anchor["default_minus_reference"]["fair_coupon_se_bp"])
    bs = rows["bs"]  # the reference: no gap to itself under either rule, its published accuracy and speed are not read by a quick run
    assert bs["coupon_gap_to_bs_base_bp"] == 0.0 == bs["coupon_gap_to_bs_base_se_bp"] and bs["n_inputs"] == 6 and bs["scheme_kind"] == "exact"
    assert (bs["fair_coupon_base_se"], bs["fair_coupon_base_atm_rule_se"]) == (base["variance"]["bs"]["fair_coupon_se"], base["atm"]["bs"]["fair_coupon_se"]) and bs["fair_coupon_base_se"] > 0
    assert bs["coupon_gap_to_bs_base_atm_rule_bp"] == 0.0 == bs["coupon_gap_to_bs_base_atm_rule_se_bp"] and (bs["anchor_level_base_atm_rule"], bs["anchor_level_base_atm_rule_se"]) == (sigma, 0.0)
    assert bs["knock_in_probability_base"] == base["variance"]["bs"]["knock_in_probability"] and bs["fair_coupon_base"] == base["variance"]["bs"]["fair_coupon"]
    # the same Black-Scholes point under both rules, simulated twice on independent random numbers: two estimates of one coupon
    assert bs["fair_coupon_base_atm_rule"] == base["atm"]["bs"]["fair_coupon"] != bs["fair_coupon_base"]
    assert abs(bs["fair_coupon_base_atm_rule"] - bs["fair_coupon_base"]) < Z_MAX * math.hypot(bs["fair_coupon_base_se"], bs["fair_coupon_base_atm_rule_se"])
    assert abs(bs["anchor_atm_vol_base"] - sigma) < Z_MAX * bs["anchor_atm_vol_base_se"]
    for key in COMPARISONS.values():
        assert m[key]["published_base_point_check"] == {"applies": False, "reason": m["reference_bs"]["reason"]}
    unread = {cell for cell, why in bs["unavailable"].items() if "quick" in why}
    assert unread == {"price_rmse_noise_adjusted_all_bp", "price_rmse_noise_adjusted_interior_bp", "price_rmse_noise_adjusted_boundary_bp", "n_interior", "speedup_at_equal_precision", "mc_matched_paths"}
    assert set(bs["unavailable"]) == unread | set(SCHEME_CELLS) | {"price_rmse_noise_adjusted_outside_bp"}


def test_quick_comparisons_hold_every_scenario_and_teacher_under_both_rules(quick):
    _, m = quick
    seeds = []
    for rule, key in COMPARISONS.items():
        comparison = m[key]
        assert comparison["skipped"] is False and comparison["target_price"] == TARGET_PRICE and comparison["matching_rules"] == list(MATCHING_RULES)
        assert comparison["rule"] == rule and comparison["rule_statement"] == RULES[rule] and comparison["anchors_key"] == SCENARIO_KEYS[rule]
        source = comparison["anchors_source"]
        assert source["kind"] == "illustrative" and source["parameters_are_illustrative"] is True and source["monte_carlo"]["paths"] == ts.SMOKE_ANCHOR_PATHS
        assert comparison["parameters"] == ILLUSTRATIVE_PARAMETERS.to_dict() and comparison["base_scenario"] == "base" and comparison["paths_per_run"] == ts.QUICK.comparison_paths
        assert [(s["name"], s["bs"]) for s in comparison["scenarios"]] == [(name, dict(point)) for name, point in SCENARIOS]
        assert ts.COMPARISON_SEEDS[rule] in comparison["seed_rule"] and {"anchor", "gaps_to_bs", "network"} <= set(comparison["quantities"])
        # the error of the solved inputs: how far an input is moved, what the keys mean, and every slope a central difference at these anchors
        assert comparison["solved_input_bumps"] == {"level": {"relative": LEVEL_BUMP}, "shock_correlation": {"absolute": SHOCK_BUMP}} == ts.SOLVED_INPUT_BUMPS
        quantities = comparison["quantities"]
        assert all(phrase in quantities["standard_errors"] for phrase in ("_se_total", "coupon_gap_to_bs_se_total_bp", "solved_inputs", "null")) and "common random numbers" in comparison["seed_rule"]
        assert all(phrase in quantities["solved_inputs"] for phrase in (*SOLVED_INPUT_KEYS, "solved_input_bumps", "forward", "backward", "none", *SLOPE_NAMES, "worst_of_at_maturity"))
        assert "correlation_solve" in quantities["anchor"] and "outside_domain" in quantities["anchor"] and "as given: the error of a solved level is not" not in quantities["anchor"]
        assert comparison["differences_not_central"] == []
        solved_teachers = [name for name in TEACHER_NAMES if not has_closed_form_level(name, rule)]
        assert comparison["moved_runs"] == 2 * len(SCENARIOS) * (len(solved_teachers) + sum(not has_closed_form_correlation(name) for name in TEACHER_NAMES))
        assert 0 < comparison["seconds_of_moved_runs"] < comparison["seconds"]
        for s, scenario in enumerate(comparison["scenarios"]):
            assert set(scenario["teachers"]) == set(TEACHER_NAMES)
            sigma, bs = scenario["bs"]["sigma"], scenario["teachers"]["bs"]
            assert bs["is_reference"] is True and bs["price_at_bs_coupon"] == pytest.approx(TARGET_PRICE, abs=1e-12)
            assert all(bs[k] == 0.0 for k in bs if "_gap_to_bs" in k)
            assert bs["solved_inputs"] == {} and bs["correlation_solve"] is None and (bs["level"], bs["level_se"]) == (sigma, 0.0)
            assert all(bs[total] == bs[se_key] for se_key, (total, *_) in ERROR_KEYS.items()) and bs["fair_coupon_se_total"] == bs["fair_coupon_se"] > 0
            assert bs["network"] == {"available": False, "reason": bs["network"]["reason"]} and "quick" in bs["network"]["reason"]
            for name in TEACHER_NAMES:
                teacher, entry = get_teacher(name), scenario["teachers"][name]
                where = (rule, scenario["name"], name)
                # the anchor is the point the anchors module gives at the level and, for cev, at the shock correlation the entry records, with what makes it comparable
                solve = entry["correlation_solve"]
                shock = None if solve is None else solve["shock_correlation"]
                anchor = match(name, scenario["bs"], ILLUSTRATIVE_PARAMETERS, entry["level"], shock)
                assert entry["features"] == anchor.features and entry["breaches"] == list(anchor.breaches) == [] and entry["derived"] == derived(name, anchor.features), where
                assert entry["inside_domain"] is True and entry["outside_domain"] == [] and entry["label"] == teacher.label and set(entry["smile"]) == set(SMILE_KEYS) and set(ANCHOR_ENTRY_KEYS) <= set(entry)
                if has_closed_form_correlation(name):
                    assert solve is None, where
                else:  # cev: a shock correlation above the Black-Scholes one, at which the realised correlation measured at the anchor is the Black-Scholes one
                    rho = scenario["bs"]["rho"]
                    assert set(solve) == set(CORRELATION_SOLVE_KEYS) and rho < shock == entry["features"]["rho"] == entry["derived"]["correlation"] and solve["shock_correlation_se"] > 0 and solve["evaluations"] > 1, where
                    assert abs(solve["realised_correlation"] - rho) < Z_MAX * solve["realised_correlation_se"] and solve["realised_correlation_se"] > 0, where
                # the standard errors: the Monte Carlo ones and, beside each, the total with the parts of the solved inputs of this anchor
                assert_error_layout(entry, where)
                expected_inputs = ([] if has_closed_form_level(name, rule) else ["level"]) + ([] if has_closed_form_correlation(name) else ["shock_correlation"])
                assert list(entry["solved_inputs"]) == expected_inputs and all(info["difference"] == "central" for info in entry["solved_inputs"].values()), where
                assert (entry["fair_coupon_se_total"] > entry["fair_coupon_se"]) == bool(expected_inputs), where
                if has_closed_form_level(name, rule):
                    assert (entry["level"], entry["level_se"], entry["level_evaluations"]) == (sigma, 0.0, 0), where
                else:
                    assert entry["level"] != sigma and entry["level_se"] > 0 and entry["level_evaluations"] > 1, where
                # what the rule equalises, read on the anchor: the average variance, or the at-the-money volatility
                if rule == "atm" and name != "bs":
                    assert entry["smile"]["atm_vol"] == pytest.approx(sigma, abs=SOLVED_LEVEL), where
                elif name == "cev":
                    assert entry["smile"]["log_contract_variance"] == pytest.approx(sigma**2, abs=SOLVED_LEVEL) and entry["derived"]["average_variance"] is None
                else:
                    assert entry["derived"]["average_variance"] == pytest.approx(sigma**2, rel=1e-12) and entry["derived"]["return_correlation"] == pytest.approx(scenario["bs"]["rho"], rel=1e-12), where
                assert entry["seed"] == ts.teacher_seeds(name)[ts.COMPARISON_SEEDS[rule]] + s
                seeds.append(entry["seed"])
                assert entry["fair_coupon"] == pytest.approx((TARGET_PRICE - entry["A"]) / entry["K"]) and entry["A_se"] > 0 and entry["K_se"] > 0 and entry["fair_coupon_se"] > 0
                assert entry["fair_coupon_se"] == pytest.approx(price_se(entry, entry["fair_coupon"]) / entry["K"])  # delta method: dc = -(dA + c dK) / K
                assert sum(entry["end_probability"]) == pytest.approx(1.0) and len(entry["end_probability"]) == entry["features"]["maturity"]
                assert 0 < entry["knock_in_probability"] < entry["end_probability"][-1] and entry["loss_given_knock_in"] == pytest.approx(1 - entry["worst_given_knock_in"])
                assert entry["worst_given_knock_in"] < entry["features"]["barrier"] and 1 <= entry["expected_life_years"] <= entry["features"]["maturity"]
                assert ("worst_of_at_maturity" in entry) == (scenario["name"] == "base")
                if name == "bs":
                    continue
                assert entry["is_reference"] is False
                assert entry["coupon_gap_to_bs_bp"] == pytest.approx((entry["fair_coupon"] - bs["fair_coupon"]) * BP)
                assert entry["coupon_gap_to_bs_se_bp"] == pytest.approx(math.hypot(entry["fair_coupon_se"], bs["fair_coupon_se"]) * BP)
                assert entry["price_at_bs_coupon"] == pytest.approx(entry["A"] + bs["fair_coupon"] * entry["K"])
                assert entry["price_gap_to_bs_bp"] == pytest.approx((entry["price_at_bs_coupon"] - TARGET_PRICE) * BP, abs=1e-6)
                assert entry["price_at_bs_coupon_se"] == pytest.approx(price_se(entry, bs["fair_coupon"]))
                carried = entry["K"] / bs["K"] * price_se(bs, bs["fair_coupon"])
                assert entry["price_gap_to_bs_se_bp"] == pytest.approx(math.hypot(entry["price_at_bs_coupon_se"], carried) * BP) and carried > 0
                assert entry["knock_in_probability_gap_to_bs"] == pytest.approx(entry["knock_in_probability"] - bs["knock_in_probability"])
                # a dearer note (higher fair coupon) is worth less at the Black-Scholes coupon
                assert (entry["coupon_gap_to_bs_bp"] > 0) == (entry["price_gap_to_bs_bp"] < 0)
                network = entry["network"]
                assert network["available"] is True and network["inside_domain"] is True
                assert network["A_error_bp"] == pytest.approx((network["A"] - entry["A"]) * BP, abs=1e-3) and network["A_error_se_bp"] == pytest.approx(entry["A_se"] * BP)
                assert network["coupon_error_bp"] == pytest.approx((network["fair_coupon"] - entry["fair_coupon"]) * BP, abs=1e-3)
                assert network["price_error_bp"] == pytest.approx((network["A"] + bs["fair_coupon"] * network["K"] - entry["price_at_bs_coupon"]) * BP, abs=1e-3)

        base = comparison["scenarios"][0]["teachers"]
        for name in TEACHER_NAMES:
            tail = base[name]["worst_of_at_maturity"]
            assert tail["levels"] == pytest.approx(list(ts.CDF_LEVELS)) and (np.diff(tail["probability_below"]) >= 0).all() and 0 <= tail["probability_below"][0] and tail["probability_below"][-1] < 1
        for name in ("bs", "merton", "cev"):
            teacher, entry = get_teacher(name), base[name]
            legs = mc_legs(teacher, feature_row(teacher, entry["features"])[None, :], ts.QUICK.comparison_paths, entry["seed"])
            assert legs["A"][0] == pytest.approx(entry["A"], rel=1e-12) and legs["K"][0] == pytest.approx(entry["K"], rel=1e-12)
            assert math.sqrt(legs["var_A"][0]) == pytest.approx(entry["A_se"], rel=1e-9) and legs["cov_AK"][0] == pytest.approx(entry["cov_AK"], rel=1e-9)

    assert len(set(seeds)) == len(seeds) == len(RULE_NAMES) * len(SCENARIOS) * len(TEACHER_NAMES)
    by_rule = base_entries(m)
    for name in TEACHER_NAMES:  # the two rules give different anchors and different prices, except to Black-Scholes, whose two runs agree in standard errors
        first, second = by_rule["variance"][name], by_rule["atm"][name]
        assert (first["features"] == second["features"]) == (name == "bs") and first["A"] != second["A"], name
    first, second = by_rule["variance"]["bs"], by_rule["atm"]["bs"]
    assert all(abs(first[leg] - second[leg]) < Z_MAX * math.hypot(first[f"{leg}_se"], second[f"{leg}_se"]) for leg in ("A", "K"))


def test_quick_anchors_are_those_of_the_anchors_module(quick, smoke_anchors):
    """The anchors a comparison copies are those the anchors module builds, entry by entry, and the recorded sizes and seeds reproduce one from the metrics alone."""
    _, m = quick
    block = anchors_from_metrics({ANCHORS_KEY: anchors_block(m)})
    built = smoke_anchors[0]
    assert all(block[key] == built[key] for key in ("matching_rules", "rules", "parameters", "parameters_are_illustrative", "monte_carlo"))
    for key in SCENARIO_KEYS.values():
        expected = [{"name": s["name"], "bs": s["bs"], "teachers": {name: {k: entry[k] for k in ANCHOR_ENTRY_KEYS} for name, entry in s["teachers"].items()}} for s in built[key]]
        assert_json_close(block[key], expected, rel=1e-9)
    settings = block["monte_carlo"]
    assert settings["paths"] == ts.SMOKE_ANCHOR_PATHS and set(settings["seeds"]) == set(TEACHER_NAMES) and set(settings["correlation_seeds"]) == {"cev"}
    for rule, name, s in (("variance", "cev", 0), ("atm", "merton", 3)):
        scenario = block[SCENARIO_KEYS[rule]][s]
        entry = scenario["teachers"][name]
        shock = (entry["correlation_solve"] or {}).get("shock_correlation")
        solved = solve_level(name, scenario["bs"], ILLUSTRATIVE_PARAMETERS, rule, n_paths=settings["paths"], seed=settings["seeds"][name], shock_correlation=shock)
        assert solved.level == pytest.approx(entry["level"], abs=1e-9) and solved.level_se == pytest.approx(entry["level_se"], rel=1e-6) and solved.evaluations == entry["level_evaluations"], (rule, name)
        assert solved.breaches == ()
    # the correlation solve of cev, from what the metrics record: the level at the Black-Scholes correlation, then the shock correlation at that
    # level on its own seed; the realised correlation of the entry is measured at its final features
    scenario = block[SCENARIO_KEYS["atm"]][3]
    entry, solve = scenario["teachers"]["cev"], scenario["teachers"]["cev"]["correlation_solve"]
    first = solve_level("cev", scenario["bs"], ILLUSTRATIVE_PARAMETERS, "atm", n_paths=settings["paths"], seed=settings["seeds"]["cev"])
    found = solve_shock_correlation("cev", scenario["bs"], ILLUSTRATIVE_PARAMETERS, first.level, n_paths=settings["paths"], seed=settings["correlation_seeds"]["cev"])
    assert found.shock_correlation == pytest.approx(solve["shock_correlation"], abs=1e-9) and found.shock_correlation_se == pytest.approx(solve["shock_correlation_se"], rel=1e-6)
    assert found.evaluations == solve["evaluations"] and found.breaches == () and first.level != entry["level"]
    measured = realised_correlation("cev", entry["features"], settings["paths"], settings["correlation_seeds"]["cev"])
    assert measured == pytest.approx((solve["realised_correlation"], solve["realised_correlation_se"]), rel=1e-9)
    for rule, name, s in (("variance", "heston", 1), ("atm", "bates", 2)):
        entry = block[SCENARIO_KEYS[rule]][s]["teachers"][name]
        assert_json_close(smile_statistics(name, entry["features"], settings["paths"], settings["seeds"][name]), entry["smile"], rel=1e-9)


def bar_halves(ax, line) -> list[float]:
    """Half-lengths of the vertical error bars drawn with the markers `line` of an axes (the bars of its `errorbar` call), in data units; NaN where no bar is drawn."""
    container = next(c for c in ax.containers if c.lines[0] is line)
    (bars,) = container.lines[2]
    return [float(segment[1][1] - segment[0][1]) / 2.0 if len(segment) == 2 else math.nan for segment in bars.get_segments()]


def test_comparison_figures_show_both_rules(quick, tmp_path, monkeypatch):
    """The coupon-gap figure pairs, per teacher, the gaps of the two comparisons; the tail figure has one panel per rule. Both draw total standard errors."""
    _, m = quick
    drawn = []
    close = ts.plt.close
    monkeypatch.setattr(ts.plt, "close", drawn.append)  # keep the figures open to read what they draw
    try:
        assert ts.fig_coupon_gap(m, tmp_path / "gap.png") is True and ts.fig_tail(m, tmp_path / "tail.png") is True
        gap, tail = drawn
        (ax,) = gap.axes
        names = [name for name in TEACHER_NAMES if name != "bs"]
        # one line of markers per teacher and rule, on the scenarios in their order: its heights are the coupon gaps of that comparison
        marks = [line for line in ax.lines if line.get_marker() in ts.RULE_MARKERS.values() and len(line.get_ydata()) == len(SCENARIOS)]
        assert len(marks) == len(names) * len(RULE_NAMES)
        for name in names:
            own = {line.get_marker(): line for line in marks if to_hex(line.get_color()) == to_hex(ts.TEACHER_COLORS[name])}
            assert set(own) == set(ts.RULE_MARKERS.values()), name
            for rule in RULE_NAMES:
                line = own[ts.RULE_MARKERS[rule]]
                gaps = [scenario["teachers"][name]["coupon_gap_to_bs_bp"] for scenario in m[COMPARISONS[rule]]["scenarios"]]
                assert list(line.get_ydata()) == pytest.approx(gaps), (name, rule)
                # the error bars are the total standard errors of the gaps, not the Monte Carlo errors alone
                totals = [scenario["teachers"][name]["coupon_gap_to_bs_se_total_bp"] for scenario in m[COMPARISONS[rule]]["scenarios"]]
                plain = [scenario["teachers"][name]["coupon_gap_to_bs_se_bp"] for scenario in m[COMPARISONS[rule]]["scenarios"]]
                assert bar_halves(ax, line) == pytest.approx([ts.ERROR_BAR_SE * total for total in totals]), (name, rule)
                assert all(total > se for total, se in zip(totals, plain)) == (rule == "atm" or name == "cev"), (name, rule)
            apart = np.abs(np.subtract(*(own[ts.RULE_MARKERS[rule]].get_xdata() for rule in RULE_NAMES)))
            assert np.all((apart > 0) & (apart < 0.8 / len(names)))  # the pair of a teacher sits side by side in the slot of that teacher
        labels = [label.get_text().lower() for label in ax.get_legend().get_texts()]
        assert all(ts.RULE_LABELS[rule] in labels for rule in RULE_NAMES) and all(ts.TEACHER_SHORT[name].lower() in labels for name in names)
        assert "bp" in ax.get_ylabel() and ax.get_title() == ""
        assert [tick.get_text() for tick in ax.get_xticklabels()] == [ts.SCENARIO_LABELS[name] for name, _ in SCENARIOS]

        assert len(tail.axes) == len(RULE_NAMES)
        for panel, rule in zip(tail.axes, RULE_NAMES):
            assert panel.get_title().lower() == ts.RULE_LABELS[rule] and "%" in panel.get_xlabel() and panel.get_yscale() == "log"
            law = m[COMPARISONS[rule]]["scenarios"][0]["teachers"]["cev"]["worst_of_at_maturity"]
            below = law["probability_below"]
            curve = next(line for line in panel.lines if to_hex(line.get_color()) == to_hex(ts.TEACHER_COLORS["cev"]) and len(line.get_ydata()) > 2)
            assert list(curve.get_ydata()) == pytest.approx([p for p in below if p > 0])
            totals = [total for p, total in zip(below, law["probability_below_se_total"]) if p > 0]
            assert bar_halves(panel, curve) == pytest.approx([ts.ERROR_BAR_SE * total for total in totals]) and totals != [se for p, se in zip(below, law["probability_below_se"]) if p > 0]
        assert "probability" in tail.axes[0].get_ylabel().lower()
        assert tail.axes[0].get_ylim() == tail.axes[1].get_ylim()
        assert (tmp_path / "gap.png").stat().st_size > 10_000 and (tmp_path / "tail.png").stat().st_size > 10_000
    finally:
        for figure in drawn:
            close(figure)
    # nothing to draw without the comparisons: no file, and the caller is told
    skipped = {**m, **{key: {**m[key], "scenarios": []} for key in COMPARISONS.values()}}
    assert ts.fig_coupon_gap(skipped, tmp_path / "none.png") is False and ts.fig_tail(skipped, tmp_path / "none.png") is False and not (tmp_path / "none.png").exists()
    # an entry without a total (a slope that could not be measured) is drawn without an error bar
    holed = copy.deepcopy(m)
    for key in COMPARISONS.values():
        entry = holed[key]["scenarios"][0]["teachers"]["cev"]
        entry["coupon_gap_to_bs_se_total_bp"], entry["worst_of_at_maturity"]["probability_below_se_total"] = None, None
    assert ts.fig_coupon_gap(holed, tmp_path / "holed_gap.png") is True and ts.fig_tail(holed, tmp_path / "holed_tail.png") is True
    (ax,) = drawn[2].axes
    for line in (line for line in ax.lines if to_hex(line.get_color()) == to_hex(ts.TEACHER_COLORS["cev"]) and len(line.get_ydata()) == len(SCENARIOS)):
        halves = bar_halves(ax, line)
        assert len(halves) == len(SCENARIOS) and math.isnan(halves[0]) and all(half > 0 for half in halves[1:])
    for figure in drawn[2:]:
        close(figure)
    # and its summary cell is empty with the reason, the other cells of the row being as before
    rows, was = ({row["teacher"]: row for row in summary} for summary in (ts.summary_rows(holed), m["summary"]))
    for cell in ("coupon_gap_to_bs_base_se_bp", "coupon_gap_to_bs_base_atm_rule_se_bp"):
        assert rows["cev"][cell] is None and "differences_not_central" in rows["cev"]["unavailable"][cell], cell
    assert {cell: value for cell, value in rows["cev"].items() if cell not in ("unavailable", "coupon_gap_to_bs_base_se_bp", "coupon_gap_to_bs_base_atm_rule_se_bp")} == {
        cell: value for cell, value in was["cev"].items() if cell not in ("unavailable", "coupon_gap_to_bs_base_se_bp", "coupon_gap_to_bs_base_atm_rule_se_bp")
    }
    assert rows["merton"] == was["merton"]


def test_a_run_on_one_teacher_keeps_the_blocks_of_the_others(quick, rerun):
    out, first = quick
    assert rerun["teachers_computed"] == ["merton"] and rerun["teachers_reread"] == [name for name in FIVE if name != "merton"] and rerun["teachers_absent"] == {}
    for name in FIVE:
        if name != "merton":
            assert rerun["teachers"][name] == first["teachers"][name]
    was, now = first["teachers"]["merton"], rerun["teachers"]["merton"]
    assert now["reused_model"] is True and now["test_set"]["reused_cache"] is True and now["training"] == was["training"]
    assert_json_close(now["accuracy_bp"], was["accuracy_bp"], rel=1e-9)
    assert_json_close(now["test_set"]["dtype_check"], was["test_set"]["dtype_check"], rel=1e-9, abs_tol=1e-9)
    timings = now["timings_seconds"]
    assert {"model_load", "test_set_load"} <= set(timings) and not {"training_stage", "test_set_mc"} & set(timings)
    assert set(timings["reused_not_in_total"]) == {"training_labels", "training_fit", "test_set_mc"}
    assert timings["reused_not_in_total"]["test_set_mc"] == pytest.approx(was["timings_seconds"]["test_set_mc"])
    assert set(rerun["timings_seconds"]["teachers"]) == {"merton"}
    # the two comparisons and the summary are rebuilt for the six teachers, on the same anchors and the same seeds
    for key in COMPARISONS.values():
        assert rerun[key]["skipped"] is False and rerun[key]["anchors_source"] == first[key]["anchors_source"]
        assert_json_close([s["teachers"] for s in rerun[key]["scenarios"]], [s["teachers"] for s in first[key]["scenarios"]], rel=1e-9, abs_tol=1e-9)
    assert_rows_copy_their_leaves(rerun)
    assert [row["teacher"] for row in rerun["summary"]] == list(TEACHER_NAMES)
    assert load_strict(out / "surrogate" / "teachers" / "merton" / "block.json") == now


def test_caches_are_reused_only_when_they_describe_the_teacher_of_the_run(quick, tmp_path):
    out, m = quick
    teacher = get_teacher("cev")
    directory = out / "surrogate" / "teachers" / "cev"
    block, why = ts.cached_block(directory, teacher, "quick")
    assert why is None and block == load_strict(directory / "block.json") == m["teachers"]["cev"]
    block, why = ts.cached_block(directory, teacher, "full")
    assert block is None and "mode" in why
    finer = teacher.with_scheme(steps_per_year=2 * teacher.scheme["steps_per_year"])
    assert "scheme" in ts.cached_block(directory, finer, "quick")[1] and "absent" in ts.cached_block(tmp_path, teacher, "quick")[1]
    (tmp_path / "block.json").write_text("{not json")
    assert "not valid JSON" in ts.cached_block(tmp_path, teacher, "quick")[1]

    _, info = load_teacher_model(directory)
    assert ts.stale_reason(info, ts.model_description(teacher, ts.QUICK, "quick")) is None
    assert "scheme" in ts.stale_reason(info, ts.model_description(finer, ts.QUICK, "quick"))
    assert "architecture" in ts.stale_reason(info, ts.model_description(teacher, ts.RunConfig(), "quick"))
    assert "mode" in ts.stale_reason(info, ts.model_description(teacher, ts.QUICK, "full"))

    # the test set: the very points and sizes of the run, or it is simulated again
    seeds = ts.teacher_seeds("cev")
    small = replace(ts.QUICK, n_test=8, n_outside=4, test_paths=256)
    data, reused = ts.build_test_sets(teacher, small, seeds, tmp_path, reuse=True)
    assert reused is False and set(data) == ts.TEST_SET_KEYS
    again, reused = ts.build_test_sets(teacher, small, seeds, tmp_path, reuse=True)
    assert reused is True and all(np.array_equal(again[key], data[key]) for key in ts.TEST_SET_KEYS)
    assert ts.build_test_sets(teacher, small, seeds, tmp_path, reuse=False)[1] is False
    for changed in (replace(small, test_paths=512), replace(small, n_test=16), replace(small, outside_margin=0.5)):
        assert ts.build_test_sets(teacher, changed, seeds, tmp_path, reuse=True)[1] is False
        ts.build_test_sets(teacher, small, seeds, tmp_path, reuse=False)
    assert ts.build_test_sets(finer, small, seeds, tmp_path, reuse=True)[1] is False


# The error of the solved inputs


def priced(name: str, bs_point: dict, level: float, shock: float | None, n_paths: int, seed: int, bs_coupon: float, tail: bool) -> dict:
    """The quantities a comparison estimates at the anchor of `name` for the level and the shock correlation given, from one run of `path_diagnostics` on the CPU in float64."""
    teacher = get_teacher(name)
    row = feature_row(teacher, match(name, bs_point, ILLUSTRATIVE_PARAMETERS, level, shock).features)
    d = path_diagnostics(teacher, row[None, :], n_paths, seed, cdf_levels=ts.CDF_LEVELS if tail else None)
    a, k = float(d["A"][0]), float(d["K"][0])
    values = {"A": a, "K": k, "fair_coupon": (TARGET_PRICE - a) / k, "price_at_bs_coupon": a + bs_coupon * k, "end_probability": np.asarray(d["end_probability"][0])}
    values.update({key: float(d[key][0]) for key in ("knock_in_probability", "worst_given_knock_in", "expected_life_years")})
    if tail:
        values["worst_of_at_maturity"] = np.asarray(d["cdf"][0])
    return values


def test_totals_carry_the_error_of_the_solved_inputs(quick):
    """Entries of the quick run against slopes recomputed here: separate simulations at the moved anchors, then the totals.

    cev under "variance" on the base scenario has two solved inputs (level and shock correlation) and the tail of the worst-of; heston under "atm"
    has one (level). A moved anchor is the point `match` gives with one input moved and the other held, on the seed and path count the entry records.
    """
    _, m = quick
    for rule, s, name in (("variance", 0, "cev"), ("atm", 3, "heston")):
        comparison = m[COMPARISONS[rule]]
        scenario = comparison["scenarios"][s]
        entry, bs = scenario["teachers"][name], scenario["teachers"]["bs"]
        level, shock = entry["level"], (entry["correlation_solve"] or {}).get("shock_correlation")
        run = lambda level_, shock_: priced(name, scenario["bs"], level_, shock_, comparison["paths_per_run"], entry["seed"], bs["fair_coupon"], tail=s == 0)  # noqa: E731, B023
        own = run(level, shock)
        assert (own["A"], own["K"], own["knock_in_probability"]) == pytest.approx((entry["A"], entry["K"], entry["knock_in_probability"]), rel=1e-12)
        moves = {"level": (run(level * (1 - LEVEL_BUMP), shock), run(level * (1 + LEVEL_BUMP), shock), 2 * LEVEL_BUMP * level, entry["level_se"])}
        if shock is not None:
            moves["shock_correlation"] = (run(level, shock - SHOCK_BUMP), run(level, shock + SHOCK_BUMP), 2 * SHOCK_BUMP, entry["correlation_solve"]["shock_correlation_se"])
        assert list(entry["solved_inputs"]) == list(moves)
        parts = {}
        for key, (down, up, width, se) in moves.items():
            info = entry["solved_inputs"][key]
            assert info["difference"] == "central" and info["one_sided"] is False and info["refused"] == {} and info["se"] == se, (name, key)
            slopes = {quantity: (up[quantity] - down[quantity]) / width for quantity in own}
            assert set(info["slopes"]) == set(slopes), (name, key)
            for quantity, slope in slopes.items():
                assert info["slopes"][quantity] == pytest.approx(np.asarray(slope).tolist(), rel=1e-8, abs=1e-10), (name, key, quantity)
            parts[key] = {quantity: np.abs(slope) * se for quantity, slope in slopes.items()}
            assert info["se_parts"]["fair_coupon"] == pytest.approx(abs(slopes["fair_coupon"]) * se, rel=1e-8) and info["se_parts"]["fair_coupon"] > 0, (name, key)
        for se_key, (total_key, quantity, scale) in ERROR_KEYS.items():
            expected = quadrature(entry[se_key], [scale * part[quantity] for part in parts.values()])
            assert entry[total_key] == pytest.approx(expected, rel=1e-8), (name, total_key)
        if s == 0:
            law = entry["worst_of_at_maturity"]
            assert law["probability_below_se_total"] == pytest.approx(quadrature(law["probability_below_se"], [part["worst_of_at_maturity"] for part in parts.values()]), rel=1e-8)
        # in particular the fair coupon and its gap to Black-Scholes, which the summary, the figure and the table read
        carried = math.sqrt(sum(float(part["fair_coupon"]) ** 2 for part in parts.values()))
        assert entry["fair_coupon_se_total"] == pytest.approx(math.hypot(entry["fair_coupon_se"], carried), rel=1e-8) and carried > 0
        assert entry["coupon_gap_to_bs_se_total_bp"] == pytest.approx(math.hypot(entry["coupon_gap_to_bs_se_bp"], carried * BP), rel=1e-8)
        assert entry["coupon_gap_to_bs_se_bp"] == pytest.approx(math.hypot(entry["fair_coupon_se"], bs["fair_coupon_se"]) * BP)
        # a higher level is a dearer note under every teacher: the coupon rises with it, the price at a given coupon falls
        assert entry["solved_inputs"]["level"]["slopes"]["fair_coupon"] > 0 > entry["solved_inputs"]["level"]["slopes"]["price_at_bs_coupon"], name


def synthetic_run(sigma: float, rho: float, tail: bool = True) -> dict:
    """A stand-in for the output of `path_diagnostics` on one row: every quantity a smooth, known function of (sigma, rho), with round errors."""
    one = lambda value: np.array([value])  # noqa: E731
    d = {
        "A": one(0.9 - 0.5 * sigma + sigma**2 + 0.3 * rho),
        "K": one(3.0 - 2.0 * sigma + 0.1 * rho**2),
        "var_A": one(4e-6),
        "var_K": one(9e-6),
        "cov_AK": one(-1e-6),
        "knock_in_probability": one(0.2 + sigma + 0.5 * rho**2),
        "knock_in_probability_se": one(1e-3),
        "worst_given_knock_in": one(0.4 - 0.5 * sigma * rho),
        "worst_given_knock_in_se": one(2e-3),
        "expected_life_years": one(3.0 + sigma**2 - rho),
        "expected_life_years_se": one(3e-3),
        "end_probability": [np.array([0.5 - sigma**2, 0.5 + sigma**2])],
        "end_probability_se": [np.array([1e-3, 2e-3])],
    }
    if tail:
        d.update(cdf_levels=np.array([0.5, 1.0]), cdf=np.array([[0.1 + sigma * rho, 0.6 + rho**2]]), cdf_se=np.array([[1e-3, 2e-3]]))
    return d


def synthetic_values(sigma: float, rho: float, bs_coupon: float) -> dict:
    """The quantities of an entry at (sigma, rho), from `synthetic_run`, written here without the script."""
    d = synthetic_run(sigma, rho)
    a, k = d["A"][0], d["K"][0]
    values = {"A": a, "K": k, "fair_coupon": (TARGET_PRICE - a) / k, "price_at_bs_coupon": a + bs_coupon * k, "end_probability": d["end_probability"][0], "worst_of_at_maturity": d["cdf"][0]}
    values.update({key: d[key][0] for key in ("knock_in_probability", "worst_given_knock_in", "expected_life_years")})
    return values


def cev_given(bs_point: dict, level: float, shock: float, level_se: float | None = 2e-3, shock_se: float | None = 5e-4) -> dict:
    """An entry of the anchors for cev at the level and the shock correlation given, laid out as `build_anchors` writes it (the smile is not read here)."""
    anchor = match("cev", bs_point, ILLUSTRATIVE_PARAMETERS, level, shock)
    return {
        "features": dict(anchor.features),
        "breaches": [],
        "inside_domain": True,
        "outside_domain": [],
        "derived": derived("cev", anchor.features),
        "level": level,
        "level_se": level_se,
        "level_evaluations": 6,
        "smile": dict.fromkeys(SMILE_KEYS, 0.2),
        "correlation_solve": dict(zip(CORRELATION_SOLVE_KEYS, (shock, shock_se, 5, bs_point["rho"], 1e-3))),
    }


SETTINGS = {"level_bracket": list(LEVEL_BRACKET), "correlation_bracket": ["rho_bs", 1.0]}  # the brackets of the solves


def test_slopes_are_finite_differences_between_the_moved_anchors_and_one_sided_when_a_move_is_refused():
    """On runs that are known functions of the anchor, every slope and every total has a closed form: central, forward, backward, none."""
    teacher, bs_point, bs_coupon = get_teacher("cev"), dict(SCENARIOS[0][1]), 0.07
    sigma_bs, rho_bs = bs_point["sigma"], bs_point["rho"]
    simulate = lambda row: synthetic_run(row[teacher.column("sigma")], row[teacher.column("rho")])  # noqa: E731
    ref = synthetic_run(sigma_bs, rho_bs)
    cases = {
        (0.2, 0.56): {"level": "central", "shock_correlation": "central"},
        (0.2, rho_bs + 0.004): {"level": "central", "shock_correlation": "forward"},  # the move down leaves the bracket [rho_BS, 1]
        (0.2, 0.996): {"level": "central", "shock_correlation": "backward"},  # the move up leaves it, and the valid range of a correlation
        (LEVEL_BRACKET[0] * sigma_bs * 1.01, 0.56): {"level": "forward", "shock_correlation": "central"},  # the level within the bump of the lower end of its bracket
        (LEVEL_BRACKET[1] * sigma_bs * 0.99, 0.56): {"level": "backward", "shock_correlation": "central"},
    }
    assert sum(level > teacher.hi[teacher.column("sigma")] for level, _ in cases) == 1
    for (level, shock), expected in cases.items():
        given = cev_given(bs_point, level, shock)
        row = feature_row(teacher, given["features"])
        moves = ts.input_moves(teacher, bs_point, ILLUSTRATIVE_PARAMETERS, given, SETTINGS)
        calls = []
        solved = ts.input_slopes(moves, simulate(row), bs_coupon, lambda at: calls.append(at.copy()) or simulate(at))
        entry = ts.jsonable(ts.comparison_entry(teacher, given, row, 7, simulate(row), ref, solved))
        assert {key: info["difference"] for key, info in entry["solved_inputs"].items()} == expected, (level, shock)
        outside = [] if teacher.contains(row[None, :])[0] else ["sigma"]  # the level near the upper end of its bracket is above the volatility domain of cev
        assert entry["outside_domain"] == outside == (["sigma"] if level > teacher.hi[teacher.column("sigma")] else []) and entry["inside_domain"] is (not outside), (level, shock)
        assert len(calls) == sum(1 if kind in ("forward", "backward") else 2 for kind in expected.values())
        assert_error_layout(entry, (level, shock))
        centre = {"level": level, "shock_correlation": shock}
        bumps = {"level": LEVEL_BUMP * level, "shock_correlation": SHOCK_BUMP}
        parts = []
        for key, kind in expected.items():
            info = entry["solved_inputs"][key]
            low = centre[key] - (bumps[key] if kind in ("central", "backward") else 0.0)
            high = centre[key] + (bumps[key] if kind in ("central", "forward") else 0.0)
            at = lambda x: synthetic_values(**{**{"sigma": level, "rho": shock}, ("sigma" if key == "level" else "rho"): x}, bs_coupon=bs_coupon)  # noqa: E731, B023
            slopes = {quantity: (at(high)[quantity] - at(low)[quantity]) / (high - low) for quantity in at(low)}
            assert info["between"] == pytest.approx([low, high], rel=1e-12) and info["one_sided"] is (kind != "central"), (level, shock, key)
            assert set(info["refused"]) == {"central": set(), "forward": {"down"}, "backward": {"up"}}[kind] and all("bracket" in why for why in info["refused"].values()), (level, shock, key)
            for quantity, slope in slopes.items():
                assert info["slopes"][quantity] == pytest.approx(np.asarray(slope).tolist(), rel=1e-9, abs=1e-12), (level, shock, key, quantity)
            parts.append({quantity: np.abs(slope) * info["se"] for quantity, slope in slopes.items()})
            if key == "level":  # A is quadratic in sigma: the three differences give three different slopes, the central one being the derivative
                exact = -0.5 + 2.0 * level
                assert info["slopes"]["A"] == pytest.approx(exact + {"central": 0.0, "forward": bumps[key], "backward": -bumps[key]}[kind], rel=1e-9), (level, shock)
        for se_key, (total_key, quantity, scale) in ERROR_KEYS.items():
            assert entry[total_key] == pytest.approx(quadrature(entry[se_key], [scale * part[quantity] for part in parts]), rel=1e-9), (level, shock, total_key)
        assert entry["fair_coupon_se_total"] > entry["fair_coupon_se"] and entry["coupon_gap_to_bs_se_total_bp"] > entry["coupon_gap_to_bs_se_bp"] > 0
        # the price at the Black-Scholes coupon moves at that coupon held: slope of A plus the coupon times the slope of K
        slopes = entry["solved_inputs"]["level"]["slopes"]
        own_bs_coupon = (TARGET_PRICE - ref["A"][0]) / ref["K"][0]
        assert bs_coupon != pytest.approx(own_bs_coupon) and slopes["price_at_bs_coupon"] == pytest.approx(slopes["A"] + bs_coupon * slopes["K"], rel=1e-9)

    # both moves of an input refused: no difference, no slope, and no total anywhere in the entry (the Monte Carlo errors stay)
    given = cev_given(bs_point, 0.2, 0.56)
    row = feature_row(teacher, given["features"])
    narrow = {**SETTINGS, "level_bracket": [0.79, 0.81]}  # a bracket of the level narrower than its moves: [0.1975, 0.2025] around 0.2
    solved = ts.input_slopes(ts.input_moves(teacher, bs_point, ILLUSTRATIVE_PARAMETERS, given, narrow), simulate(row), bs_coupon, simulate)
    entry = ts.jsonable(ts.comparison_entry(teacher, given, row, 7, simulate(row), ref, solved))
    info = entry["solved_inputs"]["level"]
    assert (info["difference"], info["one_sided"], info["between"], info["slopes"], info["se_parts"]) == ("none", False, None, None, None) and set(info["refused"]) == {"down", "up"}
    assert entry["solved_inputs"]["shock_correlation"]["difference"] == "central" and entry["solved_inputs"]["shock_correlation"]["slopes"] is not None
    assert all(entry[total_key] is None for total_key, *_ in ERROR_KEYS.values()) and entry["worst_of_at_maturity"]["probability_below_se_total"] is None
    assert entry["fair_coupon_se"] > 0 and entry["coupon_gap_to_bs_se_bp"] > 0
    assert_error_layout(entry, "none")

    # an input without a standard error is not a solved input: a closed form (zero) and a solve that breached (null) are priced as given
    for level_se, shock_se, expected in ((0.0, 5e-4, ["shock_correlation"]), (None, 5e-4, ["shock_correlation"]), (2e-3, None, ["level"]), (2e-3, 0.0, ["level"]), (0.0, None, [])):
        given = cev_given(bs_point, 0.2, 0.56, level_se, shock_se)
        assert list(ts.solved_inputs(given)) == expected == list(ts.input_moves(teacher, bs_point, ILLUSTRATIVE_PARAMETERS, given, SETTINGS))
    plain = ts.jsonable(ts.comparison_entry(teacher, given, row, 7, simulate(row), ref, {}))
    assert plain["solved_inputs"] == {} and all(plain[total_key] == plain[se_key] for se_key, (total_key, *_) in ERROR_KEYS.items())
    assert plain == ts.jsonable(ts.comparison_entry(teacher, given, row, 7, simulate(row), ref))
    # the Black-Scholes entry: the reference of the gaps, zero by construction, and nothing solved
    bs_given = {**cev_given(bs_point, sigma_bs, rho_bs, 0.0, None), "features": dict(bs_point), "correlation_solve": None}
    assert ts.input_moves(get_teacher("bs"), bs_point, ILLUSTRATIVE_PARAMETERS, bs_given, SETTINGS) == {}
    reference = ts.jsonable(ts.comparison_entry(get_teacher("bs"), bs_given, feature_row("bs", bs_point), 7, ref, ref, {}))
    assert reference["is_reference"] is True and reference["solved_inputs"] == {} and all(reference[key] == 0.0 for key in reference if "_gap_to_bs" in key)
    assert all(reference[total_key] == reference[se_key] for se_key, (total_key, *_) in ERROR_KEYS.items()) and reference["A_se_total"] == pytest.approx(2e-3)

    # the names of the totals: _se becomes _se_total, the unit stays last
    assert {se_key: ts.total_key(se_key) for se_key in ERROR_KEYS} == {se_key: total for se_key, (total, *_) in ERROR_KEYS.items()}
    assert ts.total_key(TAIL_ERROR[0]) == TAIL_ERROR[1]
    for bad in ("fair_coupon", "seed", "_se", "A_se_total", "coupon_gap_to_bs_bp"):
        with pytest.raises(ValueError):
            ts.total_key(bad)


def test_a_move_is_refused_not_clipped():
    """A move that leaves the bracket of its solve or the hard limits of the teacher, that the map refuses or that crosses a clip of the map is refused with its reason."""
    cev_teacher, base = get_teacher("cev"), dict(SCENARIOS[0][1])
    given = cev_given(base, 0.2, 0.56)
    moves = ts.input_moves(cev_teacher, base, ILLUSTRATIVE_PARAMETERS, given, SETTINGS)
    assert list(moves) == ["level", "shock_correlation"] and all(move["refused"] == {} and list(move["rows"]) == ["down", "up"] for move in moves.values())
    assert (moves["level"]["value"], moves["level"]["se"], moves["level"]["bump"]) == (0.2, 2e-3, pytest.approx(LEVEL_BUMP * 0.2)) and moves["shock_correlation"]["bump"] == SHOCK_BUMP
    for side, sign in (("down", -1.0), ("up", 1.0)):
        assert moves["level"]["values"][side] == pytest.approx(0.2 * (1 + sign * LEVEL_BUMP)) and moves["shock_correlation"]["values"][side] == pytest.approx(0.56 + sign * SHOCK_BUMP)
        assert np.array_equal(moves["level"]["rows"][side], feature_row(cev_teacher, match("cev", base, ILLUSTRATIVE_PARAMETERS, moves["level"]["values"][side], 0.56).features))
        assert np.array_equal(moves["shock_correlation"]["rows"][side], feature_row(cev_teacher, match("cev", base, ILLUSTRATIVE_PARAMETERS, 0.2, moves["shock_correlation"]["values"][side]).features))
    # the hard limits of the teacher: the local volatility of cev at the forward has a cap, inside the bracket of a level for a volatile scenario
    high = {**base, "sigma": 1.2}
    cap = cev.LOCAL_VOL_CAP
    moves = ts.input_moves(cev_teacher, high, ILLUSTRATIVE_PARAMETERS, cev_given(high, 0.99 * cap, 0.56), SETTINGS)
    assert LEVEL_BRACKET[0] * 1.2 < 0.99 * cap * (1 + LEVEL_BUMP) < LEVEL_BRACKET[1] * 1.2 and cap < 0.99 * cap * (1 + LEVEL_BUMP)
    assert list(moves["level"]["rows"]) == ["down"] and "hard limits" in moves["level"]["refused"]["up"] and "sigma" in moves["level"]["refused"]["up"]
    # a clip of the map: merton with a jump variance close to the square of the level. Moved down, its diffusive volatility would hit the floor (a breach)
    jumpy = ModelParameters.from_dict({**ILLUSTRATIVE_PARAMETERS.to_dict(), "merton": {"lam": 1.0, "mu_j": -0.1, "sigma_j": 0.2}})
    jump_vol = math.sqrt(1.0 * (0.1**2 + 0.2**2))
    level = 1.01 * jump_vol
    anchor = match("merton", base, jumpy, level)
    assert anchor.breaches == () and len(match("merton", base, jumpy, level * (1 - LEVEL_BUMP)).breaches) == 1 and LEVEL_BRACKET[0] * base["sigma"] < level * (1 - LEVEL_BUMP)
    merton_given = {**cev_given(base, 0.3, 0.56), "features": dict(anchor.features), "derived": derived("merton", anchor.features), "level": level, "correlation_solve": None}
    moves = ts.input_moves(get_teacher("merton"), base, jumpy, merton_given, SETTINGS)
    assert list(moves) == ["level"] and list(moves["level"]["rows"]) == ["up"] and "clipped" in moves["level"]["refused"]["down"] and "1 breach" in moves["level"]["refused"]["down"]
    # an anchor that is itself on the clip moves along it: both of its neighbours carry its breach, and the difference is central
    floored = match("merton", base, jumpy, 0.9 * jump_vol)
    assert len(floored.breaches) == len(match("merton", base, jumpy, 0.9 * jump_vol * (1 + LEVEL_BUMP)).breaches) == len(match("merton", base, jumpy, 0.9 * jump_vol * (1 - LEVEL_BUMP)).breaches) == 1
    moves = ts.input_moves(get_teacher("merton"), base, jumpy, {**merton_given, "features": dict(floored.features), "level": 0.9 * jump_vol, "breaches": list(floored.breaches)}, SETTINGS)
    assert moves["level"]["refused"] == {} and list(moves["level"]["rows"]) == ["down", "up"]
    # the map itself refuses a level below the volatility floor (reached here through a bracket that lets it)
    low = {**base, "sigma": 0.0015}
    moves = ts.input_moves(get_teacher("heston"), low, ILLUSTRATIVE_PARAMETERS, {**merton_given, "features": dict(match("heston", low, ILLUSTRATIVE_PARAMETERS, 0.00101).features), "level": 0.00101}, SETTINGS)
    assert list(moves["level"]["rows"]) == ["up"] and "the map refuses" in moves["level"]["refused"]["down"]
    # an entry whose features are not those its map gives at its recorded inputs: the moves would be taken around another point
    for damage in ({"sigma": 0.21}, {"rho": 0.5}, {"beta": -0.4}):
        given = cev_given(base, 0.2, 0.56)
        given["features"].update(damage)
        with pytest.raises(ValueError) as stop:
            ts.input_moves(cev_teacher, base, ILLUSTRATIVE_PARAMETERS, given, SETTINGS)
        assert next(iter(damage)) in str(stop.value) and str(stop.value).endswith(ANCHORS_HINT)
    given = cev_given(base, 0.2, 0.56)
    given["features"]["sigma"] *= 1 + 1e-13  # the rounding of another machine is tolerated
    assert list(ts.input_moves(cev_teacher, base, ILLUSTRATIVE_PARAMETERS, given, SETTINGS)) == ["level", "shock_correlation"]


def test_a_refused_move_gives_a_one_sided_difference_in_a_comparison(smoke_anchors):
    """A comparison on a doctored anchor: the shock correlation of cev sits within its bump of the Black-Scholes correlation, so its move down is refused."""
    block = copy.deepcopy(smoke_anchors[0])
    for key in SCENARIO_KEYS.values():
        del block[key][1:]
    given = block["scenarios"][0]["teachers"]["cev"]
    rho_bs = block["scenarios"][0]["bs"]["rho"]
    shock = rho_bs + 0.4 * SHOCK_BUMP
    given["correlation_solve"]["shock_correlation"] = given["features"]["rho"] = given["derived"]["correlation"] = shock
    anchors_from_metrics({ANCHORS_KEY: block})
    assert ts.preflight(copy.deepcopy(block), TINY) == []
    comparison = ts.jsonable(ts.compare(TINY, block, {"kind": "test"}, {}, {}, "variance"))
    (listed,) = comparison["differences_not_central"]
    assert {key: listed[key] for key in ("scenario", "teacher", "input", "difference")} == {"scenario": "base", "teacher": "cev", "input": "shock_correlation", "difference": "forward"}
    assert set(listed["refused"]) == {"down"} and "bracket" in listed["refused"]["down"]
    assert comparison["moved_runs"] == 3
    entry, bs = comparison["scenarios"][0]["teachers"]["cev"], comparison["scenarios"][0]["teachers"]["bs"]
    assert_error_layout(entry, "one-sided")
    info = entry["solved_inputs"]["shock_correlation"]
    assert info["one_sided"] is True and info["between"] == pytest.approx([shock, shock + SHOCK_BUMP]) and entry["solved_inputs"]["level"]["difference"] == "central"
    # the slope: the moved anchor against the anchor itself, on the seed of the entry
    run = lambda shock_: priced("cev", block["scenarios"][0]["bs"], given["level"], shock_, TINY.comparison_paths, entry["seed"], bs["fair_coupon"], tail=True)  # noqa: E731
    own, up = run(shock), run(shock + SHOCK_BUMP)
    for quantity in own:
        assert info["slopes"][quantity] == pytest.approx(np.asarray((up[quantity] - own[quantity]) / SHOCK_BUMP).tolist(), rel=1e-8, abs=1e-10), quantity
    assert own["A"] == pytest.approx(entry["A"], rel=1e-12) and info["slopes"]["A"] != 0.0
    assert entry["fair_coupon_se_total"] == pytest.approx(quadrature(entry["fair_coupon_se"], [part["se_parts"]["fair_coupon"] for part in entry["solved_inputs"].values()]), rel=1e-12)


# Pieces of the script


def test_jsonable_writes_null_for_what_is_not_a_finite_number():
    raw = {1: np.float32(2.0), "nan": float("nan"), "inf": np.array([1.0, np.inf]), "pair": (1, np.int64(2)), "flag": np.bool_(True), "none": None, "path": Path("a") / "b"}
    plain = ts.jsonable(raw)
    assert plain == {"1": 2.0, "nan": None, "inf": [1.0, None], "pair": [1, 2], "flag": True, "none": None, "path": "a/b"}
    assert type(plain["flag"]) is bool and type(plain["pair"][1]) is int and json.loads(json.dumps(plain, allow_nan=False)) == plain
    with pytest.raises(TypeError):
        ts.jsonable({"tensor": torch.zeros(1)})
    doc = {"a": {"b": [{"name": "x", "v": 1.5}, {"name": "y", "v": None}]}}
    assert ts.copy_leaf(doc, 'a.b[name="x"].v') == (1.5, None) and ts.copy_leaf(doc, 'a.b[name="y"].v') == (None, None)
    value, problem = ts.copy_leaf(doc, "a.c.d")
    assert value is None and "'c'" in problem


def test_float64_draws_gives_a_float32_run_the_random_numbers_of_the_float64_one():
    randn, rand, poisson = torch.randn, torch.rand, torch.poisson
    generator = lambda: torch.Generator().manual_seed(7)  # noqa: E731
    rates = torch.tensor([0.0, 0.3, 1.2], dtype=torch.float32).repeat(2000)
    with ts.float64_draws():
        for draw in (torch.randn, torch.rand):
            low, high = draw((3, 500), generator=generator(), dtype=torch.float32), draw((3, 500), generator=generator(), dtype=torch.float64)
            assert low.dtype == torch.float32 and high.dtype == torch.float64 and torch.equal(low, high.to(torch.float32))
            assert torch.equal(high, (randn if draw is torch.randn else rand)((3, 500), generator=generator(), dtype=torch.float64))
        counts = torch.poisson(rates, generator=generator())
        assert counts.dtype == torch.float32 and torch.equal(counts.double(), poisson(rates.double(), generator=generator()))
    assert torch.randn is randn and torch.rand is rand and torch.poisson is poisson
    assert not torch.equal(randn((3, 500), generator=generator(), dtype=torch.float32), randn((3, 500), generator=generator(), dtype=torch.float64).float())  # why the block is needed
    with pytest.raises(RuntimeError), ts.float64_draws():
        raise RuntimeError("restored after an error as well")
    assert torch.randn is randn and torch.poisson is poisson


def test_pair_sums_give_the_means_and_their_covariance():
    rng = np.random.default_rng(3)
    q = rng.normal(size=(2000, 3)) @ np.array([[1.0, 0.4, 0.0], [0.0, 1.0, 0.3], [0.0, 0.0, 2.0]])
    sums = ts.PairSums(3)
    for start, m in ((0, 300), (600, 700)):
        sums.add(torch.as_tensor(q[start : start + 2 * m], dtype=torch.float32), m)
    pairs = np.concatenate([0.5 * (q[:300] + q[300:600]), 0.5 * (q[600:1300] + q[1300:2000])])
    mean, cov = sums.estimate()
    assert np.allclose(mean, pairs.mean(axis=0), atol=1e-6) and np.allclose(cov, np.cov(pairs, rowvar=False, ddof=1) / len(pairs), rtol=1e-4, atol=1e-9)
    assert list(ts.pair_chunks(10, 4)) == [2, 2, 1] and list(ts.pair_chunks(8, 100)) == [4] and sum(ts.pair_chunks(1_000_000)) == 500_000


def test_outside_points_come_from_the_wider_design_and_lie_outside_the_domain():
    for name in FIVE:
        teacher = get_teacher(name)
        points = ts.outside_design(teacher, 16, 0.25, 5)
        wider = design(teacher, 64, 5, widen=0.25)
        assert points.shape == (16, teacher.dim) and not teacher.contains(points).any() and teacher.contains(points, 0.25).all()
        assert np.array_equal(points, wider[~teacher.contains(wider)][:16])
        assert np.array_equal(ts.outside_design(teacher, 4, 0.25, 5), points[:4])


def test_labels_and_fit_of_a_teacher_do_not_depend_on_what_ran_before(tmp_path):
    teacher, seeds = get_teacher("regime"), ts.teacher_seeds("regime")
    x = design(teacher, 2**TINY.log2_draws, seeds["train_design"], widen=TINY.train_margin)
    y, var = ts.draw_labels(teacher, x, TINY, seeds["train_paths"])
    maturity = x[:, teacher.column("maturity")]
    for t in (2, 5, 8):  # one generator per maturity, seeded train_paths + T: the rows of a maturity are simulated to that maturity
        rows = np.flatnonzero(maturity == t)
        y_t, var_t = training_labels(teacher, x[rows], TINY.paths_per_draw, seeds["train_paths"] + t)
        assert rows.size > 0 and np.array_equal(y[rows], y_t) and np.array_equal(var[rows], var_t)
    assert np.isfinite(y).all() and (var >= 0).all()

    states = []
    for i in (1, 2):
        torch.manual_seed(i)
        torch.rand(i)
        model, training = ts.fit_model(teacher, TINY, seeds, tmp_path / str(i), "quick")
        states.append(model.state_dict())
    assert states[0].keys() == states[1].keys() and all(torch.equal(states[0][key], states[1][key]) for key in states[0])
    assert training["config"] == {**asdict(TINY.train), "seed": seeds["fit"]} and training["label_noise_se"]["A_bp"] == pytest.approx(math.sqrt(var[:, 0].mean()) * BP)
    saved, info = load_teacher_model(tmp_path / "2")
    assert all(torch.equal(saved.state_dict()[key], states[1][key]) for key in states[1]) and info["training"] == training


def test_scheme_run_prices_the_black_scholes_limit_in_closed_form():
    """At beta = 1 the cev teacher is Black-Scholes on any grid: digitals and puts have a closed form, the legs are those of the bs teacher."""
    sigma, rate, div, barrier, maturity, n_paths = 0.30, 0.02, 0.025, 0.60, 4, 40_000
    teacher = cev.TEACHER
    row = teacher.rows(sigma=sigma, rho=0.3, rate=rate, div=div, barrier=barrier, beta=cev.BS_BETA, maturity=maturity)[0]
    run = ts.scheme_run(cev.sample_assets, teacher, row, 2, n_paths, 11, "cpu", torch.float64)
    assert run["levels"] == [barrier, PAYOFF_RULES["coupon_barrier"], PAYOFF_RULES["autocall_trigger"]] and run["dates_years"] == [1, maturity]
    normal = NormalDist()
    for i, t in enumerate(run["dates_years"]):
        for j, level in enumerate(run["levels"]):
            sd, forward = sigma * math.sqrt(t), math.exp((rate - div) * t)
            d2 = (math.log(forward / level) - 0.5 * sd**2) / sd
            digital, put = normal.cdf(-d2), level * normal.cdf(-d2) - forward * normal.cdf(-d2 - sd)
            assert abs(run["digital"][i, j] - digital) < Z_MAX * run["digital_se"][i, j] and abs(run["put"][i, j] - put) < Z_MAX * run["put_se"][i, j]
            # the three assets are averaged within a path and the pairs are antithetic: never noisier than one asset on independent paths
            assert 0 < run["digital_se"][i, j] < 1.05 * math.sqrt(digital * (1 - digital) / n_paths)
    bs = mc_legs(get_teacher("bs"), np.array([[sigma, 0.3, rate, div, barrier, maturity]]), 200_000, 12)
    assert abs(run["A"] - bs["A"][0]) < Z_MAX * math.hypot(run["A_se"], math.sqrt(bs["var_A"][0])) and abs(run["K"] - bs["K"][0]) < Z_MAX * math.hypot(run["K_se"], math.sqrt(bs["var_K"][0]))
    assert run["fair_coupon"] == pytest.approx((TARGET_PRICE - run["A"]) / run["K"]) and run["fair_coupon_se"] > 0
    # the legs are those of the generic machinery on the same paths: one chunk, the seed and the draws of `mc_legs`
    same = mc_legs(teacher.with_scheme(steps_per_year=2), row[None, :], n_paths, 11)
    assert run["A"] == pytest.approx(same["A"][0], rel=1e-12) and run["A_se"] == pytest.approx(math.sqrt(same["var_A"][0]), rel=1e-9)
    assert run["K"] == pytest.approx(same["K"][0], rel=1e-12) and run["K_se"] == pytest.approx(math.sqrt(same["var_K"][0]), rel=1e-9)
    coupon_var = same["var_A"][0] + run["fair_coupon"] ** 2 * same["var_K"][0] + 2 * run["fair_coupon"] * same["cov_AK"][0]
    assert run["fair_coupon_se"] == pytest.approx(math.sqrt(coupon_var) / run["K"], rel=1e-9)
    assert ts.scheme_shares(get_teacher("merton"), get_teacher("merton").bs_limit(np.array([[sigma, 0.3, rate, div, barrier, maturity]]))[0], 2000, 1, "cpu", torch.float64) == {}

    # the shares of the cev scheme at its own step count. A constant volatility never meets the cap. The state at the start of a step is exactly
    # Gaussian, ln(S / F) ~ N(-sigma^2 t / 2, sigma^2 t), so the share of steps that start outside the window has a closed form
    n_share, steps = 20_000, cev.CEV_STEPS_PER_YEAR
    shares = ts.scheme_shares(teacher, row, n_share, 1, "cpu", torch.float64)
    outside = []
    for step in range(1, maturity * steps):
        sd, drift = sigma * math.sqrt(step / steps), -0.5 * sigma**2 * step / steps
        outside.append(normal.cdf((-cev.LOG_MONEYNESS_WINDOW - drift) / sd) + 1.0 - normal.cdf((cev.LOG_MONEYNESS_WINDOW - drift) / sd))
    expected = sum(outside) / (maturity * steps)
    # the share of a path lies in [0, 1], so its variance is at most p (1 - p); the antithetic pairs are the independent units (the three assets of one are not)
    bound = math.sqrt(expected * (1.0 - expected) / (n_share // 2))
    assert set(shares) == {"window_share", "cap_share"} and shares["cap_share"] == 0.0 and 0.05 < expected < 0.5
    assert abs(shares["window_share"] - expected) < Z_MAX * bound and Z_MAX * bound < 0.2 * expected
    again = cev.window_share(torch.as_tensor(row[None, :], dtype=torch.float64), maturity, n_share, torch.Generator().manual_seed(1), steps_per_year=steps)
    assert shares["window_share"] == pytest.approx(float(again[0]), rel=1e-12)


def test_scheme_limit_extrapolates_a_convergence_table():
    steps = [24, 48, 96, 192, 384]
    n = np.array(steps, dtype=float)
    limit, c1, c2 = 0.2, 0.9, -3.0
    exact = limit + c1 / n + c2 / n**2
    errors = np.array([4e-4, 3e-4, 3e-4, 2e-4, 2e-4])
    out = ts.scheme_limit(steps, exact, errors, 48, 384)
    assert out["applies"] is True and out["degrees_of_freedom"] == 2 and out["chi2"] == pytest.approx(0.0, abs=1e-12) and "limit" in out["model"]
    assert out["limit"] == pytest.approx(limit, abs=1e-12)
    assert out["default_minus_limit_bp"] == pytest.approx((c1 / 48 + c2 / 48**2) * BP, rel=1e-9) and out["reference_minus_limit_bp"] == pytest.approx((c1 / 384 + c2 / 384**2) * BP, rel=1e-9)
    # standard errors: those of weighted least squares, written here from the normal equations with the columns 1, 100 / n, (100 / n)^2
    columns = lambda m: np.array([1.0, 100.0 / m, (100.0 / m) ** 2])  # noqa: E731
    design = np.stack([columns(m) for m in n])
    cov = np.linalg.inv(design.T @ np.diag(1.0 / errors**2) @ design)
    at = lambda m: columns(m) * np.array([0.0, 1.0, 1.0])  # noqa: E731  the value at m steps per year minus the limit
    assert out["limit_se"] == pytest.approx(math.sqrt(cov[0, 0]), rel=1e-6)
    assert out["default_minus_limit_se_bp"] == pytest.approx(math.sqrt(at(48) @ cov @ at(48)) * BP, rel=1e-6) and out["reference_minus_limit_se_bp"] == pytest.approx(math.sqrt(at(384) @ cov @ at(384)) * BP, rel=1e-6)
    assert out["reference_minus_limit_se_bp"] < out["default_minus_limit_se_bp"]
    # noisy tables: the estimates scatter as their standard error says, and chi2 has the mean of its degrees of freedom
    rng = np.random.default_rng(5)
    fits = [ts.scheme_limit(steps, exact + errors * rng.standard_normal(n.size), errors, 48, 384) for _ in range(4000)]
    for key in ("limit", "reference_minus_limit_bp"):
        spread = np.std([fit[key] for fit in fits], ddof=1) / out[f"{key}_se" if key == "limit" else "reference_minus_limit_se_bp"]
        assert 0.9 < spread < 1.1, (key, spread)
    assert np.mean([fit["chi2"] for fit in fits]) == pytest.approx(2.0, abs=0.2)
    # a table too short for the model, or a row without an error, is not extrapolated, and says why
    short = ts.scheme_limit(steps[:3], exact[:3], errors[:3], 48, 96)
    assert short["applies"] is False and "step counts" in short["reason"] and "limit" not in short
    assert ts.scheme_limit(steps, exact, [0.0, *errors[1:]], 48, 384)["applies"] is False and ts.scheme_limit(steps, [float("nan"), *exact[1:]], errors, 48, 384)["applies"] is False


# Anchors: both rules


def test_a_quick_run_builds_its_anchors_at_the_size_of_its_configuration(smoke_anchors):
    block, source, inputs = smoke_anchors
    assert anchors_from_metrics({ANCHORS_KEY: block}) is block and inputs == {}
    assert block["parameters_are_illustrative"] is True and block["monte_carlo"]["paths"] == ts.SMOKE_ANCHOR_PATHS == source["monte_carlo"]["paths"]
    assert source["kind"] == "illustrative" and source["file"] is None and source["parameters_are_illustrative"] is True and "never to be quoted" in source["note"]
    # the size is that of the configuration of the run, whatever it is; nothing is built here: the call is recorded
    asked = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ts, "build_anchors", lambda params, **settings: asked.append((params, settings)) or copy.deepcopy(block))
        for paths in (QUICK_ANCHOR_PATHS, 123_456):
            ts.load_anchors(True, replace(ts.QUICK, quick_anchor_paths=paths))
    assert asked == [(ILLUSTRATIVE_PARAMETERS, {"n_paths": QUICK_ANCHOR_PATHS}), (ILLUSTRATIVE_PARAMETERS, {"n_paths": 123_456})]
    assert ts.base_scenario_name(block) == "base" and ts.base_scenario_name({"scenarios": [{"name": "other"}]}) == "other"
    for name in TEACHER_NAMES:
        by_rule = {rule: block[SCENARIO_KEYS[rule]][0]["teachers"][name]["features"] for rule in RULE_NAMES}
        assert ts.anchor_features(block, "base", name) == by_rule["variance"] and ts.anchor_features(block, "base", name, "atm") == by_rule["atm"]
        assert (by_rule["variance"] == by_rule["atm"]) == (name == "bs") and ts.anchor_features(block, "base", name) is not by_rule["variance"]
    assert ts.anchor_features(block, "vol_high", "bs")["sigma"] == dict(SCENARIOS)["vol_high"]["sigma"]


def test_dry_run_and_breaches_cover_the_anchors_of_both_rules(smoke_anchors):
    clean = smoke_anchors[0]
    # the dry run simulates every anchor of both rules, the scheme-check rows and the moved anchors the comparisons price: every row of `input_moves`
    rows = []
    legs = ts.mc_legs
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ts, "mc_legs", lambda teacher, x, *args, **kwargs: rows.append((teacher.name, x[0].tolist())) or legs(teacher, x, *args, **kwargs))
        assert ts.preflight(copy.deepcopy(clean), TINY) == [] and ts.anchor_breaches(clean) == []
    params, moved = ModelParameters.from_dict(clean["parameters"]), []
    for rule in RULE_NAMES:
        for scenario in clean[SCENARIO_KEYS[rule]]:
            for name in TEACHER_NAMES:
                moves = ts.input_moves(get_teacher(name), scenario["bs"], params, scenario["teachers"][name], clean["monte_carlo"])
                assert list(moves) == list(solved_inputs_of(scenario["teachers"][name])) and all(move["refused"] == {} for move in moves.values()), (rule, scenario["name"], name)
                moved += [(name, row.tolist()) for move in moves.values() for row in move["rows"].values()]
    stress = sum(len(points) for points in ts.SCHEME_STRESS.values())
    assert len(moved) == 2 * len(SCENARIOS) * 8 and all(row in rows for row in moved)  # solved inputs per scenario: two of cev under "variance"; four levels and two of cev under "atm"
    assert len(rows) == len(RULE_NAMES) * len(SCENARIOS) * len(TEACHER_NAMES) + stress + len(moved)

    def cut(*names: str) -> dict:
        """A copy of the block that keeps the named scenarios: what a failure needs to be told from its neighbours, in less time."""
        block = copy.deepcopy(clean)
        for key in SCENARIO_KEYS.values():
            block[key] = [scenario for scenario in block[key] if scenario["name"] in names]
        return block

    # an anchor a sampler refuses is found by the dry run, before the long stages, under whichever rule it sits
    for rule, key in (("variance", "scenarios"), ("atm", "scenarios_atm")):
        anchors = cut("base", "barrier_high")
        anchors[key][1]["teachers"]["regime"]["features"]["crisis_months"] = 0.5
        with pytest.raises(SystemExit) as stop:
            ts.preflight(anchors, TINY)
        assert f"rule {rule!r}" in str(stop.value) and "barrier_high" in str(stop.value) and "regime" in str(stop.value) and "ValueError" in str(stop.value)
        assert str(stop.value).count("\n") == 1
    # valid for the model, outside the domain: reported with its rule, not refused (anchors without a solved input: nothing else is read of them)
    anchors = cut("base", "maturity_long")
    anchors["scenarios"][0]["teachers"]["merton"]["features"]["lam"] = 0.9
    anchors["scenarios"][0]["teachers"]["merton"]["features"]["mu_j"] = -0.9
    anchors["scenarios_atm"][1]["teachers"]["bs"]["features"]["barrier"] = 0.9
    assert ts.preflight(anchors, TINY) == [
        {"rule": "variance", "scenario": "base", "teacher": "merton", "features": ["lam", "mu_j"]},
        {"rule": "atm", "scenario": "maturity_long", "teacher": "bs", "features": ["barrier"]},
    ]
    # an anchor with a solved input whose features are not those of its map: the moves of the comparison would be taken around another point
    for rule, key, name in (("variance", "scenarios", "cev"), ("atm", "scenarios_atm", "merton")):
        anchors = cut("base", "maturity_short")
        anchors[key][1]["teachers"][name]["features"]["sigma"] *= 1.05
        with pytest.raises(SystemExit) as stop:
            ts.preflight(anchors, TINY)
        message = str(stop.value)
        assert f"rule {rule!r}, scenario 'maturity_short', teacher {name!r}, moves of its solved inputs" in message and "sigma" in message and ANCHORS_HINT in message and message.count("\n") == 1
    # a moved anchor a sampler refuses stops the run like an anchor, and is named
    target = moved[0]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ts, "mc_legs", lambda teacher, x, *args, **kwargs: {key: np.full(1, np.nan) for key in LEG_KEYS} if (teacher.name, x[0].tolist()) == target else legs(teacher, x, *args, **kwargs))
        with pytest.raises(SystemExit) as stop:
            ts.preflight(cut("base"), TINY)
    assert "rule 'variance', scenario 'base', teacher 'cev', anchor with its level moved down: FloatingPointError" in str(stop.value) and str(stop.value).count("\n") == 1
    # a rule that could not be met is listed with its sentences, under its rule
    anchors = copy.deepcopy(clean)
    sentence = "bates: rule 'atm': no level of the bracket meets the rule"
    anchors["scenarios_atm"][5]["teachers"]["bates"]["breaches"] = [sentence]
    anchors["scenarios"][1]["teachers"]["merton"]["breaches"] = ["merton: first", "merton: second"]
    assert ts.anchor_breaches(anchors) == [
        {"rule": "variance", "scenario": "barrier_low", "teacher": "merton", "breaches": ["merton: first", "merton: second"]},
        {"rule": "atm", "scenario": "vol_high", "teacher": "bates", "breaches": [sentence]},
    ]


# Full mode, in process on tiny sizes


def planted_reference() -> dict:
    """A stand-in for results/metrics/surrogate.json: the settings of the published script where the script compares them, numbered leaves elsewhere."""
    doc: dict = {"generated_by": published.GENERATED_BY}
    settings = {"training.config": asdict(published.RunConfig().train), **{f"architecture.{k}": getattr(published.RunConfig().arch, k) for k in ("width", "depth", "activation")}, "mode": "full"}
    settings["extrapolation.base_point"] = dict(SCENARIOS[0][1])
    for i, key in enumerate(ts.REFERENCE_LEAVES.values()):
        node, *parts = doc, *key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = settings.get(key, 100.0 + i)
    return doc


@pytest.fixture
def full_inputs(tmp_path, monkeypatch, smoke_anchors) -> Path:
    """A results folder holding an anchors file and published Black-Scholes metrics, wired into the script in place of the repository's.

    The anchors file holds the illustrative anchors of both rules at the size of a quick run. A full run reads it:
    any attempt to build anchors fails the test.
    """
    metrics = tmp_path / "results" / "metrics"
    metrics.mkdir(parents=True)
    anchors = {"generated_by": "scripts/run_teacher_anchors.py", "mode": "full", ANCHORS_KEY: copy.deepcopy(smoke_anchors[0]), "model_parameters": ILLUSTRATIVE_PARAMETERS.to_dict()}
    (metrics / "teacher_anchors.json").write_text(json.dumps(anchors, allow_nan=False))
    (metrics / "surrogate.json").write_text(json.dumps(planted_reference()))

    def refuse(*args, **settings):
        raise AssertionError("a full run reads its anchors from the anchors file: it builds none")

    monkeypatch.setattr(ts, "build_anchors", refuse)
    monkeypatch.setattr(ts, "METRICS", metrics)
    monkeypatch.setattr(ts, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(ts, "load_metrics", lambda section: json.loads((metrics / f"{section}.json").read_text()))
    return tmp_path


def test_full_mode_stops_at_once_without_the_anchors_of_both_rules(full_inputs):
    path, out = full_inputs / "results" / "metrics" / "teacher_anchors.json", full_inputs / "out"
    good = json.loads(path.read_text())
    path.unlink()
    with pytest.raises(SystemExit) as stop:
        ts.main(["--output", str(out)], config=TINY)
    assert "teacher_anchors.json not found" in str(stop.value) and "scripts/run_teacher_anchors.py" in str(stop.value)
    assert not out.exists()
    path.write_text(json.dumps({"generated_by": "scripts/run_teacher_anchors.py"}))
    with pytest.raises(SystemExit) as stop:
        ts.main(["--output", str(out)], config=TINY)
    assert "scripts/run_teacher_anchors.py" in str(stop.value) and not out.exists()
    # a file with one rule and no level is refused, with the script to run, rather than compared under one rule only
    block = good[ANCHORS_KEY]
    first_build = {"matching_rules": block["matching_rules"], "parameters": block["parameters"], "parameters_are_illustrative": True}
    first_build["scenarios"] = [{**s, "teachers": {name: {k: e[k] for k in ("features", "breaches", "inside_domain", "derived")} for name, e in s["teachers"].items()}} for s in block["scenarios"]]
    path.write_text(json.dumps({**good, ANCHORS_KEY: first_build}))
    with pytest.raises(SystemExit) as stop:
        ts.main(["--output", str(out)], config=TINY)
    assert "first build" in str(stop.value) and str(stop.value).endswith(ANCHORS_HINT) and not out.exists()
    # the anchors of one rule without those of the other, or other scenarios under the two rules: refused as well
    # and so is a file whose entries hold no correlation solve
    for damage in (lambda b: b.pop("scenarios_atm"), lambda b: b["scenarios_atm"].pop(), lambda b: b["scenarios_atm"][0]["teachers"]["cev"].pop("level"), lambda b: b["scenarios"][0]["teachers"]["bs"].pop("correlation_solve")):
        broken = copy.deepcopy(block)
        damage(broken)
        path.write_text(json.dumps({**good, ANCHORS_KEY: broken}))
        with pytest.raises(SystemExit) as stop:
            ts.main(["--output", str(out)], config=TINY)
        assert str(stop.value).endswith(ANCHORS_HINT) and not out.exists()


def test_full_mode_reads_the_anchors_file_and_the_published_black_scholes_metrics(full_inputs):
    out, metrics = full_inputs / "out", full_inputs / "results" / "metrics"
    doc = ts.main(["--output", str(out), "--teachers", "merton"], config=TINY)
    assert doc == load_strict(out / "metrics" / "teachers.json") and doc["mode"] == "full" and doc["teachers_computed"] == ["merton"]
    assert set(doc["teachers_absent"]) == set(FIVE) - {"merton"} and all("block.json absent" in why for why in doc["teachers_absent"].values())
    planted_anchors = json.loads((metrics / "teacher_anchors.json").read_text())[ANCHORS_KEY]
    for rule, key in COMPARISONS.items():
        comparison, source = doc[key], doc[key]["anchors_source"]
        assert comparison["skipped"] is False and comparison["rule"] == rule and comparison["rule_statement"] == planted_anchors["rules"][rule]
        assert source["kind"] == "metrics file" and source["file"] == "teacher_anchors.json" and source["sha256"] == file_sha256(metrics / "teacher_anchors.json")
        assert source["parameters_are_illustrative"] is True and source["generated_by"] == "scripts/run_teacher_anchors.py" and source["mode"] == "full"
        assert source["monte_carlo"] == planted_anchors["monte_carlo"] and source["monte_carlo"]["paths"] == ts.SMOKE_ANCHOR_PATHS
        for scenario, given in zip(comparison["scenarios"], planted_anchors[SCENARIO_KEYS[rule]], strict=True):
            assert scenario["name"] == given["name"] and scenario["bs"] == given["bs"]
            for name in TEACHER_NAMES:
                assert {k: scenario["teachers"][name][k] for k in ANCHOR_ENTRY_KEYS} == {k: given["teachers"][name][k] for k in ANCHOR_ENTRY_KEYS}, (rule, scenario["name"], name)
    anchors_from_metrics({ANCHORS_KEY: anchors_block(doc)})
    assert doc["anchors_outside_domain"] == [] == doc["anchors_with_breaches"]

    reference, planted = doc["reference_bs"], planted_reference()
    assert reference["reason"] is None and reference["sha256"] == file_sha256(metrics / "surrogate.json") and set(reference["leaves"]) == set(ts.REFERENCE_LEAVES)
    for name, key in ts.REFERENCE_LEAVES.items():
        assert reference["leaves"][name] == {"value": leaf(planted, key), "key": key}, name
    assert reference["settings_of_the_script_match_the_file"] == {"training_config": True, "width": True, "depth": True, "activation": True}

    assert_rows_copy_their_leaves(doc)
    rows = {row["teacher"]: row for row in doc["summary"]}
    assert list(rows) == ["bs", "merton"]
    assert rows["bs"]["price_rmse_noise_adjusted_all_bp"] == leaf(planted, "accuracy_bp.all.price.rmse_noise_adjusted")
    for zone in ("interior", "boundary"):
        assert rows["bs"][f"price_rmse_noise_adjusted_{zone}_bp"] == leaf(planted, f"accuracy_bp.{zone}.price.rmse_noise_adjusted") != rows["bs"]["price_rmse_noise_adjusted_all_bp"]
    # the Black-Scholes legs of the base scenario, in each comparison, against those the published file records at its base point, in standard errors
    point = planted["extrapolation"]["points"]["base_point"]
    for key in COMPARISONS.values():
        check, entry = doc[key]["published_base_point_check"], doc[key]["scenarios"][0]["teachers"]["bs"]
        assert check["applies"] is True and check["A_z"] == pytest.approx((entry["A"] - point["mc_A"]) / math.hypot(entry["A_se"], point["A_se_bp"] / BP))
        assert check["K_z"] == pytest.approx((entry["K"] - point["mc_K"]) / math.hypot(entry["K_se"], point["K_se_bp"] / BP)) and check["max_abs_z"] == max(abs(check["A_z"]), abs(check["K_z"]))
    assert doc["comparison"]["published_base_point_check"] != doc["comparison_atm"]["published_base_point_check"]
    assert rows["bs"]["speedup_at_equal_precision"] == leaf(planted, "speed.speedup.mc_matched_cpu_over_nn_single_cpu")
    assert set(rows["bs"]["unavailable"]) == {*SCHEME_CELLS, "price_rmse_noise_adjusted_outside_bp"} and all(is_number(rows["merton"][cell]) for cell in REQUIRED_CELLS)
    for key in COMPARISONS.values():
        for scenario in doc[key]["scenarios"]:
            assert set(scenario["teachers"]) == set(TEACHER_NAMES)
            assert {name: entry["network"]["available"] for name, entry in scenario["teachers"].items()} == {name: name == "merton" for name in TEACHER_NAMES}
            assert "scripts/train_surrogate.py" in scenario["teachers"]["bs"]["network"]["reason"] and "no trained model" in scenario["teachers"]["cev"]["network"]["reason"]

    # a leaf the published file does not hold is null and says so; a file that cannot be read gives no leaf and a reason
    broken = planted_reference()
    del broken["accuracy_bp"]["interior"]
    broken["architecture"]["width"] += 1
    (metrics / "surrogate.json").write_text(json.dumps(broken))
    reread = ts.read_reference(metrics / "surrogate.json")
    assert reread["leaves"]["price_rmse_interior_bp"]["value"] is None and "interior" in reread["leaves"]["price_rmse_interior_bp"]["problem"]
    other_point = {"leaves": {**reread["leaves"], "base_point": {"value": {**SCENARIOS[0][1], "sigma": 0.3}}}, "reason": None}
    assert ts.published_base_point_check(other_point, doc["comparison"]) == {"applies": False, "reason": "the base scenario of the comparison is not the base point of the published run"}
    assert reread["settings_of_the_script_match_the_file"]["width"] is False and reread["leaves"]["n_draws"] == reference["leaves"]["n_draws"]
    missing = ts.read_reference(metrics / "absent.json")
    assert missing["leaves"] is None and "scripts/train_surrogate.py" in missing["reason"] and missing["sha256"] is None

    # without the comparisons: both are left out, the rows keep what the blocks hold and say why the rest is empty
    before = {key: doc[key] for key in COMPARISONS.values()}
    doc = ts.main(["--output", str(out), "--teachers", "none", "--skip-comparison"], config=TINY)
    assert doc["teachers_computed"] == [] and doc["teachers_reread"] == ["merton"]
    for rule, key in COMPARISONS.items():
        assert doc[key]["skipped"] is True and doc[key]["scenarios"] == [] and doc[key]["rule"] == rule and "--skip-comparison" in doc[key]["reason"]
        assert doc[key]["published_base_point_check"] == {"applies": False, "reason": doc[key]["reason"]}
        assert all(doc[key][k] == before[key][k] for k in ("rule_statement", "anchors_key", "anchors_source", "matching_rules", "parameters", "base_scenario", "target_price"))
    assert doc["figures"] == [ts.FIGURES[0]] and doc["tables"] == [ts.TABLES[0]]
    assert_rows_copy_their_leaves(doc)
    merton = doc["summary"][1]
    assert is_number(merton["price_rmse_noise_adjusted_all_bp"]) and all(merton[cell] is None and "--skip-comparison" in merton["unavailable"][cell] for cell in (*VARIANCE_CELLS, *ATM_CELLS))


@needs_mps
def test_full_mode_runs_on_mps(full_inputs):
    """What only the full run does: labels, fit and precise Monte Carlo in float32 on MPS, pair sums in float64 on the CPU."""
    out, path = full_inputs / "out", full_inputs / "results" / "metrics" / "teacher_anchors.json"
    anchors = json.loads(path.read_text())
    for key in SCENARIO_KEYS.values():
        del anchors[ANCHORS_KEY][key][1:]
    path.write_text(json.dumps(anchors, allow_nan=False))
    doc = ts.main(["--output", str(out), "--teachers", "cev"], config=replace(TINY, device="mps"))
    assert [[s["name"] for s in doc[key]["scenarios"]] for key in COMPARISONS.values()] == [["base"], ["base"]]
    block = load_strict(out / "surrogate" / "teachers" / "cev" / "block.json")
    assert doc["teachers"]["cev"] == block and block["training"]["label_device"] == "mps" and block["training"]["device"] == "mps"
    assert block["test_set"]["device"] == "mps" and block["test_set"]["dtype"] == "float32"
    check = block["test_set"]["dtype_check"]  # the float32 effect on the CPU, then MPS against the float64 CPU legs (independent normals)
    assert check["max_abs_A_bp"] < SAME_DRAWS * min(check["label_se_A_bp"]) and check["device_check"]["device"] == "mps" and check["device_check"]["max_abs_z"] < Z_MAX
    assert block["nested_bs_check"]["teacher_device"] == "mps" and block["nested_bs_check"]["max_abs_z"] < Z_MAX
    scheme = block["scheme_check"]
    assert scheme["device"] == "mps" and scheme["dtype"] == "float32"
    assert all(0 < point["branch_shares_at_default"]["window_share"] < 1 and point["branch_shares_at_default"]["cap_share"] == 0.0 for point in scheme["points"])
    assert_rows_copy_their_leaves(doc)
    assert all(is_number(doc["summary"][1][cell]) for cell in (*REQUIRED_CELLS, *SCHEME_CELLS))
    teacher = get_teacher("cev")
    for i, key in enumerate(COMPARISONS.values()):
        assert doc[key]["device"] == "mps" and doc[key]["dtype"] == "float32"
        # the moved anchors are simulated on the device of the entry: slopes on common random numbers, totals above the Monte Carlo errors
        for name, entry in doc[key]["scenarios"][0]["teachers"].items():
            assert_error_layout(entry, (key, name))
        moved = doc[key]["scenarios"][0]["teachers"]["cev"]
        assert list(moved["solved_inputs"]) == ["level", "shock_correlation"] and moved["fair_coupon_se_total"] > moved["fair_coupon_se"] and doc[key]["differences_not_central"] == []
        # the MPS legs of the comparison follow the law of the float64 CPU ones (other random numbers)
        entry = doc[key]["scenarios"][0]["teachers"]["cev"]
        cpu = mc_legs(teacher, feature_row(teacher, entry["features"])[None, :], 20_000, 99 + i)
        assert abs(entry["A"] - cpu["A"][0]) < Z_MAX * math.hypot(entry["A_se"], math.sqrt(cpu["var_A"][0]))
        assert abs(entry["K"] - cpu["K"][0]) < Z_MAX * math.hypot(entry["K_se"], math.sqrt(cpu["var_K"][0]))




@pytest.mark.skipif(os.environ.get("AUTOCALL_REFRESH_GATE") == "1", reason="the refresh does not regenerate teachers.json: not a fact of the date being refreshed")
def test_live_summary_rows_match_the_leaves_they_name():
    path = METRICS / "teachers.json"
    if not path.exists():
        pytest.skip("results/metrics/teachers.json absent: run scripts/train_teachers.py")
    doc = load_strict(path)
    assert doc["generated_by"] == ts.GENERATED_BY and doc["mode"] == "full" and TOP_KEYS <= set(doc)
    assert_rows_copy_their_leaves(doc)
    assert ts.long_numbers(doc["assumptions"]) == [] and all(BLOCK_KEYS <= set(block) for block in doc["teachers"].values())
    skipped = {doc[key]["skipped"] for key in COMPARISONS.values()}
    assert len(skipped) == 1
    if skipped == {False}:
        for rule, key in COMPARISONS.items():
            comparison, source = doc[key], doc[key]["anchors_source"]
            assert comparison["rule"] == rule and comparison["anchors_key"] == SCENARIO_KEYS[rule]
            assert source["kind"] == "metrics file" and source["parameters_are_illustrative"] is False and source["mode"] == "full"
            assert comparison["scenarios"] and all(set(scenario["teachers"]) == set(TEACHER_NAMES) for scenario in comparison["scenarios"])
            assert all(set(ANCHOR_ENTRY_KEYS) <= set(entry) for scenario in comparison["scenarios"] for entry in scenario["teachers"].values())
            # every entry carries the error of its solved inputs: the totals beside the Monte Carlo errors, and what is not a central difference is listed
            assert comparison["solved_input_bumps"] == ts.SOLVED_INPUT_BUMPS
            listed = {(item["scenario"], item["teacher"], item["input"]): item["difference"] for item in comparison["differences_not_central"]}
            for scenario in comparison["scenarios"]:
                for name, entry in scenario["teachers"].items():
                    assert_error_layout(entry, (rule, scenario["name"], name))
                    found = {(scenario["name"], name, key): info["difference"] for key, info in entry["solved_inputs"].items() if info["difference"] != "central"}
                    assert all(listed.get(place) == difference for place, difference in found.items()), (rule, scenario["name"], name)
            assert len(listed) == sum(info["difference"] != "central" for scenario in comparison["scenarios"] for entry in scenario["teachers"].values() for info in entry["solved_inputs"].values())
        first, second = (doc[key] for key in COMPARISONS.values())
        assert first["anchors_source"] == second["anchors_source"]
        assert [(s["name"], s["bs"]) for s in first["scenarios"]] == [(s["name"], s["bs"]) for s in second["scenarios"]]
        seeds = [entry["seed"] for comparison in (first, second) for scenario in comparison["scenarios"] for entry in scenario["teachers"].values()]
        assert len(set(seeds)) == len(seeds)
        anchors_from_metrics({ANCHORS_KEY: anchors_block(doc)})
    # the Black-Scholes leaves are those of the published surrogate metrics, when the file is still the one that was read
    reference, surrogate = doc["reference_bs"], METRICS / "surrogate.json"
    if reference["leaves"] is not None and surrogate.exists() and file_sha256(surrogate) == reference["sha256"]:
        published_doc = json.loads(surrogate.read_text())
        for name, entry in reference["leaves"].items():
            assert entry["value"] == leaf(published_doc, entry["key"]), name
