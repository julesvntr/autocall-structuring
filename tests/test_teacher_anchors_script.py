"""Tests of scripts/run_teacher_anchors.py: one quick run on a fixed snapshot, and the helpers of the script.

The quick run needs the full snapshot of MARKET_DATE (with its quotes), the basket closes and model_risk.json; without
one of them the tests that read the run are skipped. They check structure and internal consistency, never a fitted
value. The helper tests use made-up histories, smiles and quotes.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import subprocess
import sys
from collections import namedtuple
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from autocall.analysis.config import BASKET
from autocall.analysis.regimes import (
    BOOTSTRAP_STATISTICS,
    CLASSIFICATION_EXCLUSIONS,
    MIN_BOOTSTRAP_DRAWS,
    REFIT_EXCLUSIONS,
    bootstrap_two_state_hmm,
    classification_bias_check,
    classify_months,
    daily_returns_per_month,
    fit_two_state_hmm,
    monthly_basket_returns,
    regime_statistics,
)
from autocall.backtest.history import BASKET_PROCESSED_FILE
from autocall.market import load_market
from autocall.market.heston import HestonParams
from autocall.market.implied import black76_vega, implied_vol
from autocall.market.jumps import BOUND_TOLERANCE, MODEL_KINDS, MONEYNESS_BUCKETS, MONEYNESS_EDGES, BatesParams, MertonParams
from autocall.metrics_diff import excluded_key
from autocall.results import DATA_PROCESSED, METRICS, file_sha256
from autocall.surrogate.teachers import TEACHER_NAMES, get_teacher
from autocall.surrogate.teachers import cev as cev_teacher
from autocall.surrogate.teachers.anchors import (
    ANCHOR_PATHS,
    ANCHOR_SEED,
    BASE_POINT,
    CORRELATION_SOLVE_KEYS,
    ILLUSTRATIVE_PARAMETERS,
    QUICK_ANCHOR_PATHS,
    RULE_NAMES,
    SCENARIO_KEYS,
    SCENARIOS,
    SIGMA_HIGH,
    ModelParameters,
    anchors_from_metrics,
    build_anchors,
    has_closed_form_correlation,
    match,
    realised_correlation,
    smile_statistics,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_teacher_anchors.py"
sys.path.insert(0, str(ROOT / "scripts"))
import site_guards as sg  # noqa: E402

MARKET_DATE = "2026-10-23"  # fixed snapshot: the run does not depend on the latest one
MARKET_FILE = DATA_PROCESSED / "market_20261023.json"
MODEL_RISK_FILE = METRICS / "model_risk.json"
PUBLISHED_FILE = METRICS / "teacher_anchors.json"  # what a full run writes: a quick run must leave it alone
RUN_TIMEOUT = 600  # seconds: a guard against a hang, the run itself takes a fraction of a minute
N_SE = 5.0  # Monte Carlo comparisons, in standard errors
TINY_PATHS = 2_000  # antithetic paths of the anchor blocks built here: their structure, with levels too rough to mean anything
REQUIRED_KEYS = {
    "valuation_date", "generated_by", "mode", "assumptions", "settings", "timings_seconds", "eurex_fit", "cev_anchor", "regimes", "tail_statistics",
    "model_parameters", "model_parameter_sources", "anchors", "domain_check", "rule_breaches", "anchors_on_hard_limits", "figure",
}  # fmt: skip
STAGES = {"flat_fit", "merton_fit", "heston_errors", "bates_fit", "cev_anchor", "regimes", "regime_bootstrap", "regime_classification_check", "tail_statistics", "anchors", "figure"}
SEED_NAMES = {"cev_solve", "cev_check", "regime_bootstrap", "regime_classification", "anchors"}
REGIME_PARAMETERS = ("crisis_share", "crisis_months", "vol_ratio", "rho_gap")


def _load_script():
    spec = importlib.util.spec_from_file_location("run_teacher_anchors_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script():
    return _load_script()


def _reject_constant(name: str):
    raise ValueError(f"the metrics hold the non-JSON constant {name}")


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _long_numbers(sentences) -> list[str]:
    """Copy of `long_numbers` of scripts/train_teachers.py: the numbers of four digits or more that script refuses in an assumption."""
    return [token for sentence in sentences for token in re.findall(r"\d[\d,.]*\d|\d", sentence) if len(re.sub(r"\D", "", token).lstrip("0")) >= 4]


def _keys(node) -> set[str]:
    if isinstance(node, dict):
        return set(node).union(*(_keys(v) for v in node.values()))
    if isinstance(node, list):
        return set().union(*(_keys(v) for v in node))
    return set()


def _entries(block: dict):
    """(rule, scenario name, teacher name, entry) over a block of `build_anchors`, in the order it fills the block (a block read back from a file has sorted keys)."""
    for rule in RULE_NAMES:
        for scenario in block[SCENARIO_KEYS[rule]]:
            for name in TEACHER_NAMES:
                yield rule, scenario["name"], name, scenario["teachers"][name]


def _fingerprint(path: Path) -> str | None:
    return file_sha256(path) if path.exists() else None


@pytest.fixture(scope="module")
def quick_run(tmp_path_factory):
    """(output directory, metrics, snapshot) of one `run_teacher_anchors.py --quick` run, shared by the module."""
    for path in (MARKET_FILE, BASKET_PROCESSED_FILE, MODEL_RISK_FILE):
        if not path.exists():
            pytest.skip(f"{path.name} is absent")
    try:
        market = load_market(MARKET_FILE)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        pytest.skip(f"{MARKET_FILE.name} does not load: {exc}")
    if market.quotes is None:
        pytest.skip(f"{MARKET_FILE.name} is a compact record without quotes")
    out = tmp_path_factory.mktemp("teacher_anchors") / "run"
    published = _fingerprint(PUBLISHED_FILE)
    proc = subprocess.run([sys.executable, str(SCRIPT), "--quick", "--date", MARKET_DATE, "--output", str(out)], capture_output=True, text=True, timeout=RUN_TIMEOUT, cwd=ROOT)
    assert proc.returncode == 0, proc.stderr
    assert _fingerprint(PUBLISHED_FILE) == published  # the published anchors are not touched by a quick run
    text = (out / "metrics" / "teacher_anchors.json").read_text(encoding="utf-8")
    return out, json.loads(text, parse_constant=_reject_constant), market  # no NaN, no Infinity: a strict parser reads the file


def test_quick_run_writes_the_metrics_and_the_figure(quick_run):
    out, m, _ = quick_run
    assert REQUIRED_KEYS <= set(m)
    assert m["mode"] == "quick" and m["generated_by"] == "scripts/run_teacher_anchors.py" and m["valuation_date"] == MARKET_DATE
    assert m["assumptions"] and all(isinstance(s, str) and s for s in m["assumptions"])
    assert _long_numbers(m["assumptions"]) == []
    assert sg.raw_values(out / "metrics") == {}
    timings = m["timings_seconds"]
    assert set(timings) == STAGES | {"total"}
    assert all(_finite(v) and v >= 0.0 for v in timings.values())
    assert sum(v for k, v in timings.items() if k != "total") <= timings["total"]
    durations = {key for key in _keys(m) if excluded_key(key)}  # the keys the metrics diff leaves out as durations
    assert "timings_seconds" in durations and all(key.endswith("_seconds") for key in durations)
    settings = m["settings"]
    assert set(settings["seeds"]) == SEED_NAMES and settings["calibration_starts"]["merton"] == settings["calibration_starts"]["bates"] == 1
    assert settings["seeds"]["regime_bootstrap"] != settings["seeds"]["regime_classification"] and settings["seeds"]["anchors"] == ANCHOR_SEED
    assert settings["anchors"]["paths"] % 2 == 0 and 4 <= settings["anchors"]["paths"] <= QUICK_ANCHOR_PATHS < ANCHOR_PATHS and settings["anchors"]["rules"] == list(RULE_NAMES) and settings["anchors"]["scenario_keys"] == dict(SCENARIO_KEYS)
    assert settings["regimes"]["bootstrap_draws"] == MIN_BOOTSTRAP_DRAWS and settings["regimes"]["classification_histories"] >= 2
    assert (out / "figures" / "teachers_smile_fit.png").stat().st_size > 10_000
    assert m["figure"]["file"] == "teachers_smile_fit.png" and 1 <= len(m["figure"]["expiries"]) <= 3
    assert sorted(p.name for p in out.iterdir()) == ["figures", "metrics"]


def test_eurex_fit_block_reports_the_four_models_on_the_same_quotes(quick_run):
    fit = quick_run[1]["eurex_fit"]
    n_quotes = fit["quotes"]["n_quotes"]
    assert fit["models"] == list(MODEL_KINDS) and fit["moneyness_edges"] == list(MONEYNESS_EDGES) and fit["moneyness_buckets"] == list(MONEYNESS_BUCKETS)
    assert n_quotes > 0 and fit["quotes"]["n_expiries"] > 0
    lo, hi = fit["quotes"]["expiry_window_years"]
    assert lo <= fit["quotes"]["first_expiry_years"] <= fit["quotes"]["last_expiry_years"] <= hi
    for kind in MODEL_KINDS:
        block = fit[kind]
        assert block["params"] and all(_finite(v) for v in block["params"].values()), kind
        assert _finite(block["rmse_vol_points"]) and block["rmse_vol_points"] > 0.0, kind
        assert block["n_quotes"] == block["overall"]["n_quotes"] == n_quotes, kind
        assert [row["name"] for row in block["by_moneyness"]] == list(MONEYNESS_BUCKETS), kind
        assert sum(row["n_quotes"] for row in block["by_moneyness"]) == n_quotes, kind  # every quote is in one bucket
        assert sum(row["n_quotes"] for row in block["per_expiry"]) == n_quotes and len(block["per_expiry"]) == fit["quotes"]["n_expiries"], kind
        for row in (*block["by_moneyness"], *block["per_expiry"], block["overall"]):
            if row["n_quotes"] > row["n_no_implied_vol"]:
                assert _finite(row["rmse_vol_points"]) and row["rmse_vol_points"] > 0.0, (kind, row)
                assert abs(row["mean_error_vol_points"]) <= row["rmse_vol_points"] <= row["max_abs_error_vol_points"], (kind, row)
            else:  # no model vol in the row: no statistic
                assert row["rmse_vol_points"] is None, (kind, row)
        assert fit["rmse_vol_points"][kind] == {"overall": block["rmse_vol_points"], **{row["name"]: row["rmse_vol_points"] for row in block["by_moneyness"]}}
    for kind in ("bs_flat", "merton", "bates"):  # fitted here: the errors are those of the calibration, recomputed
        calibration = fit[kind]["calibration"]
        assert calibration["success"] and calibration["n_quotes"] == n_quotes, kind
        assert fit[kind]["rmse_vol_points"] == pytest.approx(calibration["rmse_vol_points"], rel=1e-12), kind
        assert fit[kind]["params"] == calibration["params"], kind
    assert len(fit["merton"]["calibration"]["starts"]) == len(fit["bates"]["calibration"]["starts"]) == 1
    assert "calibration" not in fit["heston"]  # re-read, not refitted
    # a fitted parameter on a bound is reported as such, and named in the assumptions
    for kind in ("merton", "bates"):
        calibration = fit[kind]["calibration"]
        assert isinstance(calibration["at_bounds"], list) and set(calibration["bounds"]) == set(calibration["params"])
        for label in calibration["at_bounds"]:
            name, side = label.split(" ")
            lower, upper = calibration["bounds"][name]
            distance = calibration["params"][name] - lower if side == "(lower)" else upper - calibration["params"][name]
            assert side in ("(lower)", "(upper)") and 0.0 <= distance <= BOUND_TOLERANCE * (upper - lower), (kind, label)
            assert f"{kind}: " in " ".join(quick_run[1]["assumptions"]) and label in " ".join(quick_run[1]["assumptions"])


def test_heston_parameters_are_those_of_model_risk_and_the_reproduction_check_is_recorded(quick_run):
    heston = quick_run[1]["eurex_fit"]["heston"]
    published = json.loads(MODEL_RISK_FILE.read_text(encoding="utf-8"))
    assert heston["params"] == published["heston"]["params"]
    check = heston["reproduces_model_risk"]
    assert {"recomputed_rmse_vol_points", "model_risk_rmse_vol_points", "difference_vol_points", "tolerance_vol_points", "within_tolerance", "same_valuation_date"} <= set(check)
    assert isinstance(check["within_tolerance"], bool) and isinstance(check["same_valuation_date"], bool)
    assert check["recomputed_rmse_vol_points"] == heston["rmse_vol_points"] and check["model_risk_rmse_vol_points"] == published["heston"]["rmse_vol_points"]
    assert check["difference_vol_points"] == pytest.approx(heston["rmse_vol_points"] - published["heston"]["rmse_vol_points"], abs=1e-15)
    assert check["within_tolerance"] == (abs(check["difference_vol_points"]) <= check["tolerance_vol_points"])
    assert check["same_valuation_date"] == (published["valuation_date"] == MARKET_DATE)
    if check["same_valuation_date"]:  # the parameters were fitted to these very quotes: the published RMSE is reproduced
        assert check["within_tolerance"] and check["same_n_quotes"] and check["same_expiry_window"]


def test_cev_anchor_meets_its_targets_and_carries_standard_errors(quick_run):
    _, m, market = quick_run
    anchor, settings = m["cev_anchor"], m["settings"]["cev"]
    tol = settings["vol_tolerance"]
    assert _finite(anchor["beta"]) and _finite(anchor["sigma"]) and anchor["sigma"] > 0.0
    assert _finite(anchor["beta_stderr"]) and _finite(anchor["sigma_stderr"]) and -1.0 <= anchor["sigma_beta_correlation"] <= 1.0
    _assert_delta_method(anchor)
    lo, hi = settings["beta_search"]
    assert lo <= anchor["beta"] <= hi
    targets, achieved, check = anchor["targets"], anchor["achieved"], anchor["independent_check"]
    assert targets["atm_vol"] > 0.0 and targets["skew_moneyness"] == settings["skew_moneyness"]
    # on the normals of the solve the targets are met to the solver tolerance (a fraction; the skew is written in vol points)
    assert abs(achieved["atm_vol"] - targets["atm_vol"]) <= 2.0 * tol and abs(achieved["skew_vol_points"] - targets["skew_vol_points"]) <= 200.0 * tol
    assert achieved["atm_vol_stderr"] > 0.0 and achieved["skew_vol_points_stderr"] > 0.0
    # on other normals they are met within the Monte Carlo error of the two samples
    assert abs(check["atm_vol_minus_target"]) <= N_SE * check["atm_vol_minus_target_stderr"]
    assert abs(check["skew_minus_target_vol_points"]) <= N_SE * check["skew_minus_target_vol_points_stderr"]
    assert check["seed"] == m["settings"]["seeds"]["cev_check"] != anchor["monte_carlo"]["seed"] == m["settings"]["seeds"]["cev_solve"]
    published = targets["calibration_json_check"]
    if published["available"]:  # same definition as calibration.json: the same numbers
        assert abs(published["skew_difference_vol_points"]) < 1e-9 and abs(published["atm_vol_difference"]) < 1e-12
    smile = anchor["smile"]
    assert [row["moneyness"] for row in smile] == settings["smile_moneyness"] == [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]  # the strikes asked for, below 60 % of the forward too
    assert all(row["log_moneyness"] == pytest.approx(math.log(row["moneyness"]), abs=1e-12) and row["model_vol"] > 0.0 and row["model_vol_stderr"] > 0.0 for row in smile)
    # the surface is read only where the two listed expiries around the maturity both hold quotes: the range, rebuilt here from the snapshot
    maturity = float(anchor["maturity_years"])
    expiry, k = np.asarray(market.quotes.T), np.asarray(market.quotes.k)
    around = [expiry[expiry <= maturity].max(), expiry[expiry >= maturity].min()]
    low, high = max(k[expiry == T].min() for T in around), min(k[expiry == T].max() for T in around)
    quoted = anchor["surface_quoted_range"]
    assert quoted["bracketed"] is True and quoted["maturity_years"] == maturity and [row["expiry_years"] for row in quoted["expiries"]] == sorted(set(map(float, around)))
    assert quoted["min_log_moneyness"] == low and quoted["max_log_moneyness"] == high and quoted["min_moneyness"] == pytest.approx(math.exp(low)) and quoted["max_moneyness"] == pytest.approx(math.exp(high))
    for row in smile:
        assert row["surface_quoted"] is bool(low <= row["log_moneyness"] <= high), row
        if row["surface_quoted"]:
            assert row["reason"] is None and row["surface_vol"] == pytest.approx(float(market.surface.implied_vol(row["log_moneyness"], maturity)), rel=1e-12)
            assert row["model_minus_surface_vol_points"] == pytest.approx(100.0 * (row["model_vol"] - row["surface_vol"]), abs=1e-12)
        else:  # outside the quoted range: no number, and the reason
            assert row["surface_vol"] is None and row["model_minus_surface_vol_points"] is None and isinstance(row["reason"], str) and row["reason"]
    at_the_money = next(row for row in smile if row["moneyness"] == 1.0)
    assert at_the_money["model_vol"] == achieved["atm_vol"] and at_the_money["model_vol_stderr"] == achieved["atm_vol_stderr"]
    # the surface column is the smile the targets were read on: same maturity, same strikes (the three targets are quoted, or there is no anchor)
    low_strike, high_strike = (next(row for row in smile if row["moneyness"] == m) for m in settings["skew_moneyness"])
    assert at_the_money["surface_quoted"] and low_strike["surface_quoted"] and high_strike["surface_quoted"]
    assert at_the_money["surface_vol"] == pytest.approx(targets["atm_vol"], rel=1e-12)
    assert 100.0 * (low_strike["surface_vol"] - high_strike["surface_vol"]) == pytest.approx(targets["skew_vol_points"], rel=1e-9)
    assert 100.0 * (low_strike["model_vol"] - high_strike["model_vol"]) == pytest.approx(achieved["skew_vol_points"], rel=1e-12)
    mc = anchor["monte_carlo"]
    cev = get_teacher("cev")
    assert mc["n_paths_per_asset"] == settings["n_paths_per_asset"] and mc["steps_per_year"] == settings["steps_per_year"] == cev.scheme["steps_per_year"] == cev_teacher.CEV_STEPS_PER_YEAR
    assert mc["scheme"] == dict(cev.scheme) and mc["n_antithetic_pairs"] == mc["n_assets_pooled"] * mc["n_paths_per_asset"] // 2
    steps = anchor["solver"]["beta_steps"]
    assert steps and steps[-1]["beta"] == anchor["beta"] and steps[-1]["sigma"] == anchor["sigma"] and abs(steps[-1]["skew_minus_target_vol_points"]) <= 100.0 * tol
    assert anchor["solver"]["n_simulations_solve"] >= len(steps) and anchor["solver"]["n_simulations_total"] > anchor["solver"]["n_simulations_solve"]
    # the window, and the time the anchor spends outside it and at the cap
    assert anchor["log_moneyness_window"] == settings["log_moneyness_window"] == cev_teacher.LOG_MONEYNESS_WINDOW
    assert 0.0 <= anchor["cap_share_of_path_steps"] <= 1.0 and 0.0 <= anchor["window_share_of_path_steps"] <= 1.0
    row = torch.as_tensor(cev.rows(sigma=anchor["sigma"], rho=0.0, rate=0.0, div=0.0, barrier=BASE_POINT["barrier"], beta=anchor["beta"], maturity=anchor["maturity_years"]), dtype=torch.float64)
    for name, share in (("window", cev_teacher.window_share), ("cap", cev_teacher.cap_share)):  # reproduced from the block alone
        again = share(row, anchor["maturity_years"], mc["n_paths_per_asset"], torch.Generator().manual_seed(mc["seed"]), steps_per_year=mc["steps_per_year"])
        assert anchor[f"{name}_share_of_path_steps"] == float(again[0]), name
    domain = cev.box_dict()
    assert anchor["domain"] == {"beta": domain["beta"], "sigma": domain["sigma"]}
    assert anchor["inside_domain"] == {name: domain[name][0] <= anchor[name] <= domain[name][1] for name in ("beta", "sigma")}


def test_regimes_and_tail_blocks_describe_the_closes_up_to_the_valuation_date(quick_run):
    m = quick_run[1]
    regimes, tails = m["regimes"], m["tail_statistics"]
    sample, hmm, classes, stats = regimes["sample"], regimes["hmm"], regimes["classification"], regimes["statistics"]
    assert sample["first_date"] < sample["last_date"] <= MARKET_DATE  # ISO dates: no close after the valuation date
    assert sample["n_months"] == hmm["n_observations"] == classes["n_crisis_months"] + classes["n_calm_months"]
    assert "smoothed_crisis_probability" not in hmm and "observations" not in hmm  # the per-month arrays stay out of the file
    assert hmm["converged"] is True and hmm["at_floor"] is False  # any other fit stops the run
    spells = classes["spells"]
    assert len(spells) == classes["n_spells"] and sum(s["n_months"] for s in spells) == classes["n_crisis_months"]
    assert all(s["first_month"] <= s["last_month"] and s["n_months"] >= 1 for s in spells)
    assert all(a["last_month"] < b["first_month"] for a, b in zip(spells, spells[1:]))
    assert classes["share_of_months_in_crisis"] == pytest.approx(classes["n_crisis_months"] / sample["n_months"])
    assert stats["names"] == regimes["basket"] == tails["names"] == m["settings"]["regimes"]["basket"]
    assert stats["calm"]["n_days"] + stats["crisis"]["n_days"] == tails["n_daily_returns"] == sample["n_closes"] - 1
    assert stats["calm"]["n_months"] == classes["n_calm_months"] and stats["crisis"]["n_months"] == classes["n_crisis_months"]
    assert stats["last_return_date"] == tails["last_return_date"] == sample["last_date"]
    parameters = regimes["teacher_parameters"]
    assert parameters["crisis_share"] == hmm["crisis_share"] and parameters["crisis_months"] == hmm["crisis_months"]
    assert parameters["vol_ratio"] == stats["vol_ratio"] and parameters["rho_gap"] == stats["rho_gap"]
    assert set(parameters["sources"]) == set(parameters["precision"]) == set(REGIME_PARAMETERS)
    assert {"worst_daily_log_return", "joint_falls", "worst_of_windows", "tail_correlation"} <= set(tails)


def test_regime_checks_are_those_of_the_fit_and_of_the_readings(quick_run):
    m = quick_run[1]
    regimes, settings = m["regimes"], m["settings"]
    hmm, stats = regimes["hmm"], regimes["statistics"]
    # bootstrap of the fitted chain: the estimates are those of the fit, every draw is used or counted under one reason
    boot = regimes["bootstrap"]
    assert boot["n_draws"] == settings["regimes"]["bootstrap_draws"] and boot["seed"] == settings["seeds"]["regime_bootstrap"] and boot["n_observations"] == hmm["n_observations"]
    assert boot["n_used"] + sum(boot[name] for name in REFIT_EXCLUSIONS) == boot["n_draws"] and 0 <= boot["n_used"] <= boot["n_draws"]
    assert {name: boot[name]["estimate"] for name in BOOTSTRAP_STATISTICS} == {"crisis_share": hmm["crisis_share"], "crisis_months": hmm["crisis_months"], "std_ratio": hmm["std_ratio"]}
    for name in BOOTSTRAP_STATISTICS:  # the quantiles and n_used are published beside the standard error
        assert {"estimate", "mean", "std", "q05", "q25", "q50", "q75", "q95"} <= set(boot[name]), name
        quantiles = [boot[name][key] for key in ("q05", "q25", "q50", "q75", "q95")]
        assert all(q is None for q in quantiles) if boot["n_used"] == 0 else quantiles == sorted(quantiles), name
    # readings on histories of the model itself: the inputs are the readings of the real data, on its calendar and with its chain
    check = regimes["classification_check"]
    assert check["n_histories"] == settings["regimes"]["classification_histories"] and check["seed"] == settings["seeds"]["regime_classification"]
    assert check["n_used"] + sum(check[name] for name in CLASSIFICATION_EXCLUSIONS) == check["n_histories"]
    assert check["inputs"]["vol_ratio"] == pytest.approx(stats["vol_ratio"], rel=1e-12) and check["inputs"]["rho_gap"] == pytest.approx(stats["rho_gap"], rel=1e-9)
    assert check["calendar"] == {"n_months": regimes["sample"]["n_months"], "n_daily_returns": m["tail_statistics"]["n_daily_returns"]}
    assert check["chain"] == {"p01": hmm["p01"], "p11": hmm["p11"], "crisis_share": hmm["crisis_share"]} and check["names"] == stats["names"]
    assert {"vol_ratio", "rho_gap", "months_classified_right", "true_regimes", "basket_ratio"} <= set(check)
    # the two readings of the basket ratio on the real data, side by side
    cross = regimes["basket_ratio_check"]
    n = cross["n_stocks"]
    implied = stats["vol_ratio"] * math.sqrt((1.0 + (n - 1) * stats["crisis"]["mean_pairwise_correlation"]) / (1.0 + (n - 1) * stats["calm"]["mean_pairwise_correlation"]))
    assert n == len(stats["names"]) and cross["implied_by_daily_readings"] == pytest.approx(implied, rel=1e-12) and cross["hmm_std_ratio"] == hmm["std_ratio"]
    assert cross["difference"] == pytest.approx(cross["implied_by_daily_readings"] - cross["hmm_std_ratio"], abs=1e-15)
    assert check["basket_ratio"]["input"] == pytest.approx(cross["implied_by_daily_readings"], rel=1e-9)  # the model simulated is the one the readings define
    # the assumptions say which estimates carry an error, that the two readings are attenuated, and that nothing is corrected
    text = " ".join(m["assumptions"])
    assert "regimes.bootstrap" in text and "regimes.classification_check" in text and "attenuated" in text and "No correction is applied" in text
    assert "carry no standard error" in text and "regimes.basket_ratio_check" in text


def test_anchors_block_is_the_contract_of_train_teachers_and_the_checks_match_it(quick_run):
    m = quick_run[1]
    block = anchors_from_metrics(m)  # what scripts/train_teachers.py reads
    assert block is m["anchors"] and block["parameters_are_illustrative"] is False
    parameters = ModelParameters.from_dict(m["model_parameters"])  # valid, and the ones the anchors were built from
    assert m["model_parameters"] == parameters.to_dict() == block["parameters"]
    for rule in RULE_NAMES:
        scenarios = block[SCENARIO_KEYS[rule]]
        assert [s["name"] for s in scenarios] == [name for name, _ in SCENARIOS] and [s["bs"] for s in scenarios] == [point for _, point in SCENARIOS]
        assert all(set(s["teachers"]) == set(TEACHER_NAMES) for s in scenarios)
    assert set(block["rules"]) == set(RULE_NAMES)
    monte_carlo = block["monte_carlo"]
    assert monte_carlo["paths"] == m["settings"]["anchors"]["paths"] and monte_carlo["seed"] == m["settings"]["seeds"]["anchors"] == m["settings"]["anchors"]["seed"]
    solving = [name for name in TEACHER_NAMES if not has_closed_form_correlation(name)]
    assert solving == ["cev"] and set(monte_carlo["correlation_seeds"]) == set(solving)
    assert not set(monte_carlo["correlation_seeds"].values()) & set(monte_carlo["seeds"].values())  # the realised correlation has seeds no level solve uses
    # every parameter is the measured one; the leverage is named as what it is, the one of the index fit
    fit, p = m["eurex_fit"], m["model_parameters"]
    assert p["merton"] == {name: fit["merton"]["params"][name] for name in ("lam", "mu_j", "sigma_j")}
    heston, bates = fit["heston"]["params"], fit["bates"]["params"]
    assert p["heston"] == {"kappa": heston["kappa"], "nu": pytest.approx(heston["xi"] / math.sqrt(heston["theta"]), rel=1e-12), "rho_sv_index": heston["rho"]}
    assert p["heston"]["nu"] == fit["heston"]["normalised_xi"]
    assert p["bates"] == {"kappa": bates["kappa"], "nu": pytest.approx(bates["xi"] / math.sqrt(bates["theta"]), rel=1e-12), "rho_sv_index": bates["rho"], **{name: bates[name] for name in ("lam", "mu_j", "sigma_j")}}
    assert p["cev"] == {"beta": m["cev_anchor"]["beta"]}
    assert p["regime"] == {name: m["regimes"]["teacher_parameters"][name] for name in REGIME_PARAMETERS}
    assert set(m["model_parameter_sources"]) == set(p) and all("rho_sv_index" in m["model_parameter_sources"][name] for name in ("heston", "bates"))
    # an anchor is reproduced from the file: the map at the recorded level and, where the correlation is solved, at the recorded shock
    # correlation; then the smile and the realised correlation on the recorded samples
    for rule in RULE_NAMES:
        base = block[SCENARIO_KEYS[rule]][0]
        for name, entry in base["teachers"].items():
            shock = None if entry["correlation_solve"] is None else entry["correlation_solve"]["shock_correlation"]
            assert match(name, base["bs"], parameters, entry["level"], shock).features == entry["features"], (rule, name)
        for name in ("bs", "merton", *solving):  # the two cheapest samplers, and the one whose correlation is solved
            assert smile_statistics(name, base["teachers"][name]["features"], monte_carlo["paths"], monte_carlo["seeds"][name]) == base["teachers"][name]["smile"], (rule, name)
        for name in solving:
            entry = base["teachers"][name]
            measured = realised_correlation(name, entry["features"], monte_carlo["paths"], monte_carlo["correlation_seeds"][name])
            assert measured == (entry["correlation_solve"]["realised_correlation"], entry["correlation_solve"]["realised_correlation_se"]), (rule, name)
    entries = {(rule, scenario, name): entry for rule, scenario, name, entry in _entries(block)}
    assert len(entries) == len(RULE_NAMES) * len(SCENARIOS) * len(TEACHER_NAMES)
    # correlation_solve, in every entry: null where the realised correlation is a closed form; elsewhere the solved shock correlation, which is
    # the correlation of the features, and the realised correlation measured at them, rho_BS within its Monte Carlo error when no rule is breached
    rho_bs = {name: point["rho"] for name, point in SCENARIOS}
    met = 0
    for (rule, scenario, name), entry in entries.items():
        solve = entry["correlation_solve"]
        if name not in solving:
            assert solve is None and _finite(entry["derived"]["return_correlation"]), (rule, scenario, name)
            continue
        assert set(solve) == set(CORRELATION_SOLVE_KEYS) and entry["derived"]["return_correlation"] is None, (rule, scenario, name)
        assert entry["features"]["rho"] == entry["derived"]["correlation"] == solve["shock_correlation"], (rule, scenario, name)
        assert rho_bs[scenario] <= solve["shock_correlation"] <= 1.0 and solve["evaluations"] >= 0 and solve["realised_correlation_se"] >= 0.0, (rule, scenario, name)
        if not entry["breaches"]:
            met += 1
            assert _finite(solve["shock_correlation_se"]) and abs(solve["realised_correlation"] - rho_bs[scenario]) <= N_SE * solve["realised_correlation_se"], (rule, scenario, name)
    assert met  # the comparison above was made: some anchor of a solved correlation has no breach
    # domain_check lists exactly the anchors build_anchors flags, under each rule, with the value and the domain of each feature outside
    flagged = [key for key, entry in entries.items() if not entry["inside_domain"]]
    assert isinstance(m["domain_check"], list) and [(row["rule"], row["scenario"], row["teacher"]) for row in m["domain_check"]] == flagged
    for row in m["domain_check"]:
        entry = entries[row["rule"], row["scenario"], row["teacher"]]
        box = get_teacher(row["teacher"]).box_dict()
        assert row["outside"] and [o["feature"] for o in row["outside"]] == entry["outside_domain"]
        for o in row["outside"]:
            assert o["value"] == entry["features"][o["feature"]] and o["domain"] == box[o["feature"]]
            assert not o["domain"][0] <= o["value"] <= o["domain"][1]
    breached = [key for key, entry in entries.items() if entry["breaches"]]
    assert [(row["rule"], row["scenario"], row["teacher"]) for row in m["rule_breaches"]] == breached
    assert all(row["breaches"] == entries[row["rule"], row["scenario"], row["teacher"]]["breaches"] for row in m["rule_breaches"])
    # anchors_on_hard_limits: every (teacher, column, side) that an anchor reaches, counted here again
    reached: dict[tuple[str, str, str], int] = {}
    for (_, _, name), entry in entries.items():
        for feature in get_teacher(name).features:
            width, value = feature.hi - feature.lo, entry["features"][feature.name]
            for side, distance in (("lower", value - feature.hard_lo), ("upper", feature.hard_hi - value)):
                if distance <= BOUND_TOLERANCE * width:
                    reached[name, feature.name, side] = reached.get((name, feature.name, side), 0) + 1
    assert {(row["teacher"], row["feature"], row["side"]): row["n_anchors"] for row in m["anchors_on_hard_limits"]} == reached
    assert all(row["n_anchors_total"] == len(RULE_NAMES) * len(SCENARIOS) and row["value_min"] <= row["value_max"] for row in m["anchors_on_hard_limits"])
    assert m["settings"]["anchors"]["hard_limit_tolerance"] == BOUND_TOLERANCE
    assert all(f"{row['teacher']}: {row['feature']} ({row['side']})" in " ".join(m["assumptions"]) for row in m["anchors_on_hard_limits"])


@pytest.mark.parametrize(
    "f, x0, x1, lo, hi, root",
    [
        (lambda x: x * x - 2.0, 1.0, 1.5, 0.0, 5.0, math.sqrt(2.0)),  # secant steps, then a bracket
        (lambda x: math.exp(x) - 3.0, -4.0, -3.9, -5.0, 5.0, math.log(3.0)),  # a first step clipped to the upper bound; false position keeps that end
        (lambda x: math.exp(x) - 3.0, 5.0, -3.9, -5.0, 5.0, math.log(3.0)),  # a bracket from the start; false position keeps the other end
        (lambda x: 1.0 / x - 2.0, 5.0, 4.0, 0.1, 10.0, 0.5),  # decreasing, a first step clipped to the lower bound
        (lambda x: math.tanh(20.0 * (x - 0.3)), 0.9, 0.8, 0.0, 1.0, 0.3),  # flat away from the root
        (lambda x: 3.0 * x - 1.5, 0.5, 0.6, 0.0, 1.0, 0.5),  # the first point is the root
    ],
)
def test_safeguarded_secant_finds_the_root(script, f, x0, x1, lo, hi, root):
    tol = 1e-12
    x, fx, evaluations = script.safeguarded_secant(f, x0, x1, lo, hi, tol)
    assert abs(fx) <= tol and fx == f(x) and lo <= x <= hi
    assert x == pytest.approx(root, abs=1e-9)
    assert evaluations[-1] == (x, fx) and evaluations[0] == (x0, f(x0)) and len(evaluations) <= script.SOLVER_MAX_EVALUATIONS
    assert all(lo <= point <= hi for point, _ in evaluations)


def test_safeguarded_secant_reports_what_it_cannot_solve(script):
    with pytest.raises(ValueError, match="no sign change"):
        script.safeguarded_secant(lambda x: x + 10.0, 0.5, 0.6, 0.0, 1.0, 1e-12)  # positive on the whole interval
    with pytest.raises(ValueError, match="same value"):
        script.safeguarded_secant(lambda x: 1.0, 0.5, 0.6, 0.0, 1.0, 1e-12)
    with pytest.raises(ValueError, match="distinct and inside"):
        script.safeguarded_secant(lambda x: x, 0.5, 0.5, 0.0, 1.0, 1e-12)
    with pytest.raises(ValueError, match="distinct and inside"):
        script.safeguarded_secant(lambda x: x, 0.5, 1.5, 0.0, 1.0, 1e-12)
    with pytest.raises(ValueError, match="not finite"):
        script.safeguarded_secant(lambda x: math.nan, 0.5, 0.6, 0.0, 1.0, 1e-12)
    with pytest.raises(ValueError, match="no root within 5 evaluations"):
        script.safeguarded_secant(lambda x: x**3, 2.0, 1.9, -1.0, 2.0, 1e-30, max_evaluations=5)


def test_atm_and_skew_read_the_vols_and_their_covariance(script):
    """Hand-made vols and covariance: the skew is low strike minus high strike, its variance counts the covariance once with a minus sign."""
    iv = np.array([0.30, 0.25, 0.21, 0.18])
    cov = 1e-6 * np.array([[9.0, 4.0, 2.0, 1.0], [4.0, 6.0, 3.0, 2.0], [2.0, 3.0, 5.0, 2.5], [1.0, 2.0, 2.5, 4.0]])
    assert script.atm_and_skew(iv, None, 0, 2, 3) == {"atm_vol": 0.21, "skew": pytest.approx(0.12)}
    found = script.atm_and_skew(iv, cov, 0, 2, 3)  # put at index 0, at the money at 2, call at 3
    assert found["atm_vol"] == 0.21 and found["skew"] == pytest.approx(0.30 - 0.18)
    assert found["atm_var"] == pytest.approx(5.0e-6)
    assert found["skew_var"] == pytest.approx((9.0 + 4.0 - 2.0 * 1.0) * 1e-6)
    assert found["atm_skew_cov"] == pytest.approx((2.0 - 2.5) * 1e-6)


def test_a_quick_run_without_an_output_directory_goes_to_a_temporary_one(script, tmp_path):
    """A smoke run never replaces the published anchors; a full run writes to the repository; a given directory is used as it is."""
    assert script.output_root(False, None) is None
    assert script.output_root(False, tmp_path) == tmp_path and script.output_root(True, tmp_path) == tmp_path
    temporary = script.output_root(True, None)
    try:
        assert temporary is not None and temporary.is_dir() and list(temporary.iterdir()) == []
        assert METRICS not in (temporary, *temporary.parents) and ROOT not in temporary.parents
        out = script.Outputs(temporary)
        assert out.figure("x.png") == temporary / "figures" / "x.png" and out.metrics({"a": 1.0}, {}) == temporary / "metrics" / "teacher_anchors.json"
        assert json.loads((temporary / "metrics" / "teacher_anchors.json").read_text()) == {"a": 1.0}
        with pytest.raises(ValueError):  # a NaN is refused
            out.metrics({"a": math.nan}, {})
    finally:
        for path in sorted(temporary.rglob("*"), reverse=True):
            path.rmdir() if path.is_dir() else path.unlink()
        temporary.rmdir()


def test_cev_implied_vols_are_the_flat_volatility_at_beta_one_and_skewed_below(script):
    k = np.log(np.array(script.CEV_SMILE_MONEYNESS))
    sigma, n_paths, seed = 0.20, 20_000, 7
    iv, cov = script.cev_implied_vols(sigma, 1.0, k, n_paths, seed)
    stderr = np.sqrt(np.diag(cov))
    assert iv.shape == k.shape and cov.shape == (k.size, k.size) and np.all(stderr > 0.0)
    assert np.all(np.abs(iv - sigma) <= N_SE * stderr)  # beta = 1 is Black-Scholes: every implied vol is sigma
    i_put, i_call = (script.CEV_SMILE_MONEYNESS.index(m) for m in script.SKEW_MONEYNESS)
    skew_stderr = math.sqrt(cov[i_put, i_put] + cov[i_call, i_call] - 2.0 * cov[i_put, i_call])
    assert abs(iv[i_put] - iv[i_call]) <= N_SE * skew_stderr
    assert skew_stderr < math.hypot(stderr[i_put], stderr[i_call])  # the two vols share their paths: their errors partly cancel in the skew
    # common random numbers: the same seed gives the same prices, with or without the covariance, whatever the other strikes
    # (the vols agree to the tolerance of the Black-76 inversion, far below any Monte Carlo error)
    again, none = script.cev_implied_vols(sigma, 1.0, k[[i_put, i_call]], n_paths, seed, with_covariance=False)
    assert none is None and np.allclose(again, iv[[i_put, i_call]], rtol=1e-9, atol=0.0)
    assert not np.allclose(script.cev_implied_vols(sigma, 1.0, k, n_paths, seed + 1, with_covariance=False)[0], iv, rtol=1e-6, atol=0.0)
    # an elasticity below one tilts the smile: vols fall with the strike, by more than the Monte Carlo error
    tilted, tilted_cov = script.cev_implied_vols(sigma, 0.0, k, n_paths, seed)
    assert np.all(np.diff(tilted) < 0.0)
    assert tilted[i_put] - tilted[i_call] > N_SE * math.sqrt(tilted_cov[i_put, i_put] + tilted_cov[i_call, i_call] - 2.0 * tilted_cov[i_put, i_call])
    # the row simulated: one asset's law (no correlation), performance per unit of forward (no rate, no dividend)
    row = script.cev_row(sigma, 0.0)
    cev = get_teacher("cev")
    expected = {"sigma": sigma, "rho": 0.0, "rate": 0.0, "div": 0.0, "barrier": script.BASE_POINT["barrier"], "beta": 0.0, "maturity": script.CEV_MATURITY}
    assert row.shape == (1, cev.dim) and dict(zip(cev.names, row[0].tolist())) == expected


def test_cev_implied_vols_are_the_pair_averages_of_the_paths_of_the_cev_sampler(script):
    """Prices, implied vols and their covariance rebuilt with other code from the paths the sampler returns."""
    sigma, beta, n_paths, seed = 0.25, -0.5, 6_000, 11
    k = np.log(np.array([0.8, 1.0, 1.2]))
    maturity = float(script.CEV_MATURITY)
    iv, cov = script.cev_implied_vols(sigma, beta, k, n_paths, seed)
    x = torch.as_tensor(script.cev_row(sigma, beta), dtype=torch.float64)
    perf = cev_teacher.sample_assets(x, script.CEV_MATURITY, n_paths, torch.Generator().manual_seed(seed), steps_per_year=script.CEV_STEPS_PER_YEAR)
    assert perf.shape == (3, 1, n_paths, script.CEV_MATURITY)
    level = perf[:, 0, :, -1].numpy()  # (3, n_paths) at maturity
    half = n_paths // 2

    def pair_averages(values: np.ndarray) -> np.ndarray:
        return (0.5 * (values[:, :half] + values[:, half:])).ravel()  # path i with its antithetic twin i + half, the three assets pooled

    forward = pair_averages(level)  # no rate, no dividend in the row: the performance is S_T / F_T, of mean one
    assert abs(forward.mean() - 1.0) <= N_SE * forward.std(ddof=1) / math.sqrt(forward.size)
    influence = []
    for j, log_strike in enumerate(k):
        strike, call = math.exp(log_strike), log_strike >= 0.0
        pairs = pair_averages(np.maximum(level - strike, 0.0) if call else np.maximum(strike - level, 0.0))
        vol = float(implied_vol(np.array([pairs.mean()]), 1.0, np.array([strike]), maturity, 1.0, np.array([call]))[0])
        vega = float(np.asarray(black76_vega(1.0, strike, maturity, vol, 1.0)))
        assert iv[j] == pytest.approx(vol, rel=1e-9)
        assert math.sqrt(cov[j, j]) == pytest.approx(pairs.std(ddof=1) / math.sqrt(pairs.size) / vega, rel=1e-9)  # delta method: price error over the vega
        influence.append((pairs - pairs.mean()) / vega)
    n = forward.size
    assert n == 3 * half and cov[0, 2] == pytest.approx(float(influence[0] @ influence[2]) / (n * (n - 1)), rel=1e-9)
    assert np.allclose(cov, cov.T, rtol=1e-12, atol=0.0)


def test_cev_implied_vol_standard_errors_are_calibrated(script):
    """At beta = 1 the truth is known (sigma, no skew): over many seeds the errors in standard-error units have unit variance."""
    k = np.log(np.array([script.SKEW_MONEYNESS[0], 1.0, script.SKEW_MONEYNESS[1]]))
    sigma, n_paths, n_seeds = 0.20, 2_000, 80
    z = np.empty((n_seeds, 2))
    for seed in range(n_seeds):
        iv, cov = script.cev_implied_vols(sigma, 1.0, k, n_paths, seed)
        z[seed] = (iv[1] - sigma) / math.sqrt(cov[1, 1]), (iv[0] - iv[2]) / math.sqrt(cov[0, 0] + cov[2, 2] - 2.0 * cov[0, 2])
    assert np.all(np.abs(z.mean(axis=0)) < N_SE / math.sqrt(n_seeds))  # at the money, skew: no bias
    ratio = z.var(axis=0, ddof=1)  # variance of the errors over the variance the standard errors announce
    assert np.all((ratio > 0.55) & (ratio < 1.6)), ratio  # the band for 80 seeds


class _ThreePointSmile:
    """Stand-in for a calibrated surface: the parabola in k through three implied vols, the same at every maturity."""

    def __init__(self, k, vols):
        self.coefficients = np.polyfit(k, vols, 2)

    def implied_vol(self, k, T):
        return np.polyval(self.coefficients, np.asarray(k, dtype=float))


class _GuardedSmile(_ThreePointSmile):
    """The same smile, which refuses to be read outside [lo, hi]: an anchor that extrapolates the surface fails here."""

    def __init__(self, k, vols, lo: float, hi: float):
        super().__init__(k, vols)
        self.lo, self.hi = lo, hi

    def implied_vol(self, k, T):
        k = np.asarray(k, dtype=float)
        assert np.all((k >= self.lo) & (k <= self.hi)), f"the surface was read at {k}, outside its quoted range"
        return super().implied_vol(k, T)


_Market = namedtuple("_Market", "surface valuation_date quotes")
_Quotes = namedtuple("_Quotes", "T k")


def _quotes(ranges: dict[float, tuple[float, float]], n: int = 5) -> _Quotes:
    """Stand-in for the quotes of a snapshot: n log-moneyness points evenly spread over [lo, hi] at each expiry (years)."""
    return _Quotes(T=np.concatenate([np.full(n, expiry) for expiry in ranges]), k=np.concatenate([np.linspace(lo, hi, n) for lo, hi in ranges.values()]))


WIDE_QUOTES = _quotes({4.0: (-1.5, 1.0), 6.0: (-1.5, 1.0)})  # every strike of the anchored smile is quoted around five years


def _assert_delta_method(anchor: dict) -> None:
    """The standard errors of (sigma, beta) are J^-1 Cov(atm, skew) J^-T, rebuilt from what the block records."""
    jacobian = np.array(anchor["jacobian"]["values"])
    achieved = anchor["achieved"]
    assert anchor["jacobian"]["rows"] == ["atm_vol", "skew"] and anchor["jacobian"]["columns"] == ["sigma", "beta"]
    stderr = np.array([achieved["atm_vol_stderr"], achieved["skew_vol_points_stderr"] / 100.0])  # both as fractions, the units of the Jacobian
    correlation = achieved["atm_skew_correlation"]
    assert -1.0 <= correlation <= 1.0
    estimator_cov = np.outer(stderr, stderr) * np.array([[1.0, correlation], [correlation, 1.0]])
    inverse = np.linalg.inv(jacobian)
    parameter_cov = inverse @ estimator_cov @ inverse.T
    assert anchor["sigma_stderr"] == pytest.approx(math.sqrt(parameter_cov[0, 0]), rel=1e-8) and anchor["sigma_stderr"] > 0.0
    assert anchor["beta_stderr"] == pytest.approx(math.sqrt(parameter_cov[1, 1]), rel=1e-8) and anchor["beta_stderr"] > 0.0
    assert anchor["sigma_beta_correlation"] == pytest.approx(parameter_cov[0, 1] / math.sqrt(parameter_cov[0, 0] * parameter_cov[1, 1]), abs=1e-8)


def test_cev_anchor_recovers_the_parameters_that_generated_its_targets(script):
    """Targets read on the solve's own normals at a known (sigma, beta): the nested solver must come back to that point."""
    sigma0, beta0, n_paths = 0.22, -0.4, 4_000  # inside the search interval
    k = np.log(np.array([script.SKEW_MONEYNESS[0], 1.0, script.SKEW_MONEYNESS[1]]))
    vols = script.cev_implied_vols(sigma0, beta0, k, n_paths, script.SEEDS["cev_solve"], with_covariance=False)[0]
    market = _Market(_ThreePointSmile(k, vols), date(2000, 1, 3), WIDE_QUOTES)  # a date no calibration.json has
    anchor = script.solve_cev_anchor(market, n_paths)
    assert anchor["sigma"] == pytest.approx(sigma0, abs=1e-6) and anchor["beta"] == pytest.approx(beta0, abs=1e-4)  # the solver tolerance over the slopes
    tol = script.CEV_VOL_TOLERANCE
    assert abs(anchor["achieved"]["atm_vol_minus_target"]) <= 2.0 * tol and abs(anchor["achieved"]["skew_minus_target_vol_points"]) <= 200.0 * tol
    assert anchor["targets"]["atm_vol"] == pytest.approx(vols[1], rel=1e-12) and anchor["targets"]["skew_vol_points"] == pytest.approx(100.0 * (vols[0] - vols[2]), rel=1e-9)
    assert anchor["targets"]["calibration_json_check"]["available"] is False
    assert anchor["monte_carlo"]["n_paths_per_asset"] == n_paths
    assert all(row["surface_quoted"] and row["reason"] is None for row in anchor["smile"])
    assert [row["surface_vol"] for row in anchor["smile"]] == pytest.approx(market.surface.implied_vol(np.log(np.array(script.CEV_SMILE_MONEYNESS)), 5.0).tolist(), rel=1e-12)
    # the independent check is on other normals: its values differ from the solve's by a Monte Carlo error, far above the solver tolerance
    check = anchor["independent_check"]
    assert 10.0 * tol < abs(check["atm_vol"] - anchor["achieved"]["atm_vol"]) <= N_SE * check["atm_vol_minus_target_stderr"]
    assert check["atm_vol_minus_target_stderr"] == pytest.approx(math.hypot(check["atm_vol_stderr"], anchor["achieved"]["atm_vol_stderr"]), rel=1e-12)
    assert check["skew_minus_target_vol_points_stderr"] == pytest.approx(math.hypot(check["skew_vol_points_stderr"], anchor["achieved"]["skew_vol_points_stderr"]), rel=1e-12)
    # the Jacobian the standard errors rest on: the at-the-money vol moves almost one for one with the local volatility at the
    # forward, and the skew falls as beta rises towards Black-Scholes
    (datm_dsigma, _), (_, dskew_dbeta) = anchor["jacobian"]["values"]
    assert 0.8 < datm_dsigma < 1.3 and dskew_dbeta < 0.0
    _assert_delta_method(anchor)
    assert anchor["solver"]["beta_steps"][-1]["beta"] == anchor["beta"] and anchor["solver"]["n_simulations_solve"] <= 2 * script.SOLVER_MAX_EVALUATIONS
    # the shares are those of the teacher at the anchor, on the paths of the solve: some time outside the window, none at the cap inside the domain
    row = torch.as_tensor(script.cev_row(anchor["sigma"], anchor["beta"]), dtype=torch.float64)
    window = cev_teacher.window_share(row, script.CEV_MATURITY, n_paths, torch.Generator().manual_seed(script.SEEDS["cev_solve"]), steps_per_year=script.CEV_STEPS_PER_YEAR)
    assert anchor["window_share_of_path_steps"] == float(window[0]) and 0.0 < anchor["window_share_of_path_steps"] < 1.0
    assert anchor["cap_share_of_path_steps"] == 0.0 and anchor["inside_domain"] == {"beta": True, "sigma": True}
    assert anchor["log_moneyness_window"] == cev_teacher.LOG_MONEYNESS_WINDOW


def test_cev_anchor_refuses_a_smile_no_elasticity_of_the_search_interval_gives(script):
    """A smile that rises with the strike needs beta above one, outside CEV_BETA_SEARCH: the solve raises instead of clipping the anchor."""
    k = np.log(np.array([script.SKEW_MONEYNESS[0], 1.0, script.SKEW_MONEYNESS[1]]))
    rising = _Market(_ThreePointSmile(k, np.array([0.18, 0.20, 0.22])), date(2000, 1, 3), WIDE_QUOTES)
    with pytest.raises(ValueError, match="no sign change"):
        script.solve_cev_anchor(rising, 2_000)


def test_quoted_range_is_what_the_expiries_around_the_maturity_both_quote(script):
    quotes = _quotes({1.0: (-0.3, 0.2), 4.2: (-1.4, 0.6), 5.2: (-0.9, 0.7), 6.1: (-0.1, 0.1)})
    found = script.quoted_range(quotes, 5.0)
    assert found["bracketed"] is True and found["maturity_years"] == 5.0 and found["rule"] == script.QUOTED_RANGE_RULE
    assert found["expiries"] == [
        {"expiry_years": 4.2, "n_quotes": 5, "min_log_moneyness": -1.4, "max_log_moneyness": 0.6},
        {"expiry_years": 5.2, "n_quotes": 5, "min_log_moneyness": -0.9, "max_log_moneyness": 0.7},
    ]
    assert (found["min_log_moneyness"], found["max_log_moneyness"]) == (-0.9, 0.6)  # what both hold: the higher of the two lows, the lower of the two highs
    assert found["min_moneyness"] == pytest.approx(math.exp(-0.9)) and found["max_moneyness"] == pytest.approx(math.exp(0.6))
    listed = script.quoted_range(quotes, 5.2)  # a listed maturity: that expiry alone
    assert [row["expiry_years"] for row in listed["expiries"]] == [5.2] and (listed["min_log_moneyness"], listed["max_log_moneyness"]) == (-0.9, 0.7)
    for maturity in (0.5, 7.0):  # before the first expiry, after the last one: the surface is extrapolated in time, nothing is quoted
        outside = script.quoted_range(quotes, maturity)
        assert outside["bracketed"] is False and outside["expiries"] == []
        assert outside["min_log_moneyness"] is outside["max_log_moneyness"] is outside["min_moneyness"] is outside["max_moneyness"] is None
        assert "extrapolated in time" in script.unquoted_reason(0.0, outside)
    apart = script.quoted_range(_quotes({4.0: (-0.5, -0.2), 6.0: (0.1, 0.4)}), 5.0)  # two expiries with no strike in common
    assert apart["bracketed"] is True and len(apart["expiries"]) == 2 and apart["min_log_moneyness"] is apart["max_log_moneyness"] is None
    assert "share no quoted strike" in script.unquoted_reason(0.0, apart)
    # the reason of a strike: none inside the range, edges included; which side otherwise
    assert script.unquoted_reason(-0.9, found) is script.unquoted_reason(0.0, found) is script.unquoted_reason(0.6, found) is None
    assert "below the lowest strike" in script.unquoted_reason(-0.95, found) and "above the highest strike" in script.unquoted_reason(0.65, found)


def test_cev_smile_reads_the_surface_only_where_it_is_quoted(script):
    """Quotes that stop short of the lowest and of the highest strike of the smile: those rows carry no surface volatility, and a reason."""
    sigma0, beta0, n_paths = 0.22, -0.4, 4_000
    k = np.log(np.array([script.SKEW_MONEYNESS[0], 1.0, script.SKEW_MONEYNESS[1]]))
    vols = script.cev_implied_vols(sigma0, beta0, k, n_paths, script.SEEDS["cev_solve"], with_covariance=False)[0]
    lo, hi = math.log(0.55), math.log(1.15)  # the strikes at 40 %, 50 % and 120 % of the forward lie outside
    surface = _GuardedSmile(k, vols, lo, hi)
    market = _Market(surface, date(2000, 1, 3), _quotes({4.5: (lo - 0.3, hi), 5.5: (lo, hi + 0.3)}))
    anchor = script.solve_cev_anchor(market, n_paths)  # the guarded surface was not read outside [lo, hi]
    assert (anchor["surface_quoted_range"]["min_log_moneyness"], anchor["surface_quoted_range"]["max_log_moneyness"]) == (lo, hi)
    rows = {row["moneyness"]: row for row in anchor["smile"]}
    assert list(rows) == list(script.CEV_SMILE_MONEYNESS)
    for moneyness, row in rows.items():
        assert row["model_vol"] > 0.0 and row["model_vol_stderr"] > 0.0
        if moneyness in (0.4, 0.5, 1.2):
            assert row["surface_quoted"] is False and row["surface_vol"] is None and row["model_minus_surface_vol_points"] is None
            assert ("below the lowest strike" if moneyness < 1.0 else "above the highest strike") in row["reason"]
        else:
            assert row["surface_quoted"] is True and row["reason"] is None
            assert row["surface_vol"] == pytest.approx(float(surface.implied_vol(math.log(moneyness), 5.0)), rel=1e-12)
            assert row["model_minus_surface_vol_points"] == pytest.approx(100.0 * (row["model_vol"] - row["surface_vol"]), abs=1e-12)
    json.dumps(script._py(anchor), allow_nan=False)
    # a target strike that is not quoted: no anchor, whatever the surface would return there
    narrow = _Market(surface, date(2000, 1, 3), _quotes({4.5: (math.log(0.95), hi), 5.5: (lo, hi)}))
    with pytest.raises(ValueError, match="no quoted volatility at 90% of the forward"):
        script.solve_cev_anchor(narrow, n_paths)
    with pytest.raises(ValueError, match="extrapolated in time"):
        script.solve_cev_anchor(_Market(surface, date(2000, 1, 3), _quotes({1.0: (lo, hi), 4.5: (lo, hi)})), n_paths)


def test_read_heston_fit_fails_clearly_without_a_usable_file(script, tmp_path):
    with pytest.raises(SystemExit, match=r"model_risk\.json is absent.*run_model_risk\.py"):
        script.read_heston_fit(tmp_path)
    (tmp_path / "model_risk.json").write_text(json.dumps({"valuation_date": MARKET_DATE, "heston": {"params": {"kappa": 1.0}}}))
    with pytest.raises(SystemExit, match="no usable Heston fit"):
        script.read_heston_fit(tmp_path)
    params = {"kappa": 1.5, "theta": 0.04, "xi": 0.5, "rho": -0.6, "v0": 0.03}
    (tmp_path / "model_risk.json").write_text(json.dumps({"valuation_date": MARKET_DATE, "heston": {"params": params, "rmse_vol_points": 0.5, "n_quotes": 10, "expiry_range_years": [0.5, 6.0]}}))
    doc = script.read_heston_fit(tmp_path)
    assert doc["params"] == params and doc["valuation_date"] == MARKET_DATE and doc["n_quotes"] == 10 and doc["path"] == tmp_path / "model_risk.json"


def test_heston_reproduction_says_whether_the_published_fit_is_one_of_these_quotes(script):
    """Made-up numbers: the check passes only when the recomputed RMSE is the published one, and says what the fit was made on."""
    tol = script.HESTON_RMSE_TOLERANCE
    window = [script.T_MIN_CALIBRATION, script.T_MAX_CALIBRATION]
    errors = {"rmse_vol_points": 0.75, "n_quotes": 100}
    published = {"rmse_vol_points": 0.75, "n_quotes": 100, "expiry_range_years": window, "valuation_date": MARKET_DATE}
    same = script.heston_reproduction(errors, published, MARKET_DATE)
    assert same["within_tolerance"] is True and same["same_valuation_date"] is True and same["same_n_quotes"] is True and same["same_expiry_window"] is True
    assert same["difference_vol_points"] == 0.0 and same["tolerance_vol_points"] == tol and same["model_risk_valuation_date"] == MARKET_DATE
    for shift in (0.5 * tol, -0.5 * tol):  # rounding of another machine: reproduced
        assert script.heston_reproduction({**errors, "rmse_vol_points": 0.75 + shift}, published, MARKET_DATE)["within_tolerance"] is True
    for shift in (1e-3, -1e-3):  # another fit: not reproduced, on either side
        moved = script.heston_reproduction({**errors, "rmse_vol_points": 0.75 + shift}, published, MARKET_DATE)
        assert moved["within_tolerance"] is False and moved["difference_vol_points"] == pytest.approx(shift, rel=1e-9)
        assert moved["recomputed_rmse_vol_points"] == 0.75 + shift and moved["model_risk_rmse_vol_points"] == 0.75
    other_date = script.heston_reproduction(errors, {**published, "valuation_date": "2026-10-22"}, MARKET_DATE)
    assert other_date["same_valuation_date"] is False and other_date["model_risk_valuation_date"] == "2026-10-22" and other_date["within_tolerance"] is True
    assert script.heston_reproduction({**errors, "n_quotes": 99}, published, MARKET_DATE)["same_n_quotes"] is False
    assert script.heston_reproduction(errors, {**published, "expiry_range_years": [window[0], window[1] + 1.0]}, MARKET_DATE)["same_expiry_window"] is False


def test_basket_closes_stop_at_the_valuation_date(script, monkeypatch):
    """Point in time: closes dated after the valuation date are not read."""
    dates = pd.bdate_range("2026-10-19", periods=8)  # a Monday: five closes up to Friday 23, three after
    frame = pd.DataFrame({ticker: np.linspace(100.0, 107.0, dates.size) for ticker in BASKET}, index=dates)
    asked = []
    monkeypatch.setattr(script, "load_basket_history", lambda tickers: (asked.append(tickers), (frame, {}))[1])
    closes = script.basket_closes(date(2026, 10, 23))
    assert asked == [list(BASKET)] and list(closes.columns) == list(BASKET)
    assert list(closes.index) == list(dates[:5]) and closes.index[-1] == pd.Timestamp("2026-10-23")
    assert len(script.basket_closes(date(2026, 12, 31))) == dates.size  # a later valuation date keeps them all


def _two_regime_closes(seed: int = 3, n_days: int = 5_200) -> pd.DataFrame:
    """Made-up daily closes of the basket over business days: each month wholly calm or wholly in crisis, Gaussian daily returns.

    A monthly chain decides the regime; a crisis month has a higher volatility and a higher correlation.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2001-01-01", periods=n_days)
    month = pd.factorize(dates.to_period("M"))[0]
    crisis = np.empty(month.max() + 1, dtype=bool)
    state = False
    for i in range(crisis.size):
        state = bool(rng.random() < (0.85 if state else 0.06))
        crisis[i] = state
    stressed = crisis[month]
    vol, rho = np.where(stressed, 0.45, 0.16) / math.sqrt(252.0), np.where(stressed, 0.7, 0.3)
    common, own = rng.standard_normal(n_days), rng.standard_normal((n_days, len(BASKET)))
    returns = vol[:, None] * (np.sqrt(rho)[:, None] * common[:, None] + np.sqrt(1.0 - rho)[:, None] * own)
    return pd.DataFrame(100.0 * np.exp(np.cumsum(returns, axis=0)), index=dates, columns=list(BASKET))


@pytest.fixture(scope="module")
def two_regime_closes():
    return _two_regime_closes()


def test_regimes_block_holds_the_bootstrap_and_the_classification_check_of_its_fit(script, two_regime_closes):
    """On a made-up history: the two checks are the functions of autocall.analysis.regimes called on the fit and the readings of the block."""
    cfg = replace(script.QUICK, bootstrap_draws=3, classification_histories=2)
    block, parameters, seconds = script.regimes_block(two_regime_closes, cfg)
    assert set(seconds) == {"regimes", "regime_bootstrap", "regime_classification_check"} and all(v >= 0.0 for v in seconds.values())
    assert {"hmm", "classification", "statistics", "bootstrap", "classification_check", "basket_ratio_check", "teacher_parameters"} <= set(block)
    assert block["hmm"]["converged"] is True and block["hmm"]["at_floor"] is False
    assert parameters == {name: block["teacher_parameters"][name] for name in REGIME_PARAMETERS}
    assert parameters == {"crisis_share": block["hmm"]["crisis_share"], "crisis_months": block["hmm"]["crisis_months"], "vol_ratio": block["statistics"]["vol_ratio"], "rho_gap": block["statistics"]["rho_gap"]}
    fit = fit_two_state_hmm(monthly_basket_returns(two_regime_closes))
    statistics = regime_statistics(two_regime_closes, classify_months(fit))
    assert block["statistics"] == statistics
    assert block["bootstrap"] == bootstrap_two_state_hmm(fit, 3, script.SEEDS["regime_bootstrap"])
    assert block["classification_check"] == classification_bias_check(fit, statistics, daily_returns_per_month(two_regime_closes), n_histories=2, seed=script.SEEDS["regime_classification"])
    assert block["bootstrap"]["n_draws"] == 3 and block["classification_check"]["n_histories"] == 2
    assert block["basket_ratio_check"]["hmm_std_ratio"] == fit.std_ratio and block["basket_ratio_check"]["n_stocks"] == len(BASKET)
    json.dumps(script._py(block), allow_nan=False)  # strict JSON


def test_a_fit_that_did_not_converge_or_sits_on_its_floor_stops_the_run(script, two_regime_closes, monkeypatch):
    """Such a fit is not written as an anchor: SystemExit with the reason, before anything is simulated from it."""
    fit = fit_two_state_hmm(monthly_basket_returns(two_regime_closes))
    assert fit.converged and not fit.at_floor
    assert script.require_usable_fit(fit) is None
    simulated = []
    monkeypatch.setattr(script, "bootstrap_two_state_hmm", lambda *args, **kwargs: simulated.append("bootstrap"))
    monkeypatch.setattr(script, "classification_bias_check", lambda *args, **kwargs: simulated.append("classification"))
    on_floor = replace(fit, std_floor=float(fit.stds.min()))  # the same fit with its quieter state on the floor
    assert on_floor.at_floor and on_floor.converged
    for bad, reason in ((replace(fit, converged=False), "did not converge"), (on_floor, "standard-deviation floor")):
        with pytest.raises(SystemExit, match=reason) as stop:
            script.require_usable_fit(bad)
        assert str(stop.value).startswith("regimes: ") and "Nothing is written" in str(stop.value)
        monkeypatch.setattr(script, "fit_two_state_hmm", lambda y, bad=bad: bad)
        with pytest.raises(SystemExit, match=reason):
            script.regimes_block(two_regime_closes, script.QUICK)
    assert simulated == []
    for stand_in, reason in ((SimpleNamespace(converged=False, at_floor=True), "did not converge"), (SimpleNamespace(converged=True, at_floor=True), "floor")):
        with pytest.raises(SystemExit, match=reason):  # the two flags are read first, in this order: nothing else of such a fit is looked at
            script.require_usable_fit(stand_in)


def _never_left(fit, *states: str):
    """`fit` with an exit probability of exactly zero for the named states ("crisis", "calm"): what `fit_two_state_hmm` returns for a state the series never shows ending."""
    transition = fit.transition.copy()
    for state in states:
        row = ("calm", "crisis").index(state)
        transition[row] = np.eye(2)[row]
    return replace(fit, transition=transition)


def test_a_fit_with_a_state_that_is_never_left_stops_the_run(script, two_regime_closes, monkeypatch):
    """Its mean length is infinite: no anchor of the regime teacher, and no strict JSON. SystemExit naming the state, before anything is simulated from it."""
    fit = fit_two_state_hmm(monthly_basket_returns(two_regime_closes))
    assert math.isfinite(fit.crisis_months) and math.isfinite(fit.calm_months) and script.require_usable_fit(fit) is None
    simulated = []
    monkeypatch.setattr(script, "bootstrap_two_state_hmm", lambda *args, **kwargs: simulated.append("bootstrap"))
    monkeypatch.setattr(script, "classification_bias_check", lambda *args, **kwargs: simulated.append("classification"))
    cases = (
        (("crisis",), "never leaves its crisis state", ["hmm.crisis_months"], ["hmm.calm_months"]),
        (("calm",), "never leaves its calm state", ["hmm.calm_months"], ["hmm.crisis_months"]),
        (("crisis", "calm"), "never leaves its crisis state nor its calm state", ["hmm.crisis_months and hmm.calm_months"], []),
    )
    for states, reason, named, not_named in cases:
        bad = _never_left(fit, *states)
        assert bad.converged and not bad.at_floor  # the two other conditions of the guard do not apply
        lengths = {"crisis": bad.crisis_months, "calm": bad.calm_months}
        assert {state for state, months in lengths.items() if months == math.inf} == set(states)
        assert all(bad.to_dict(with_smoothed=False)[f"{state}_months"] is None for state in states)  # what the metrics would have held
        with pytest.raises(SystemExit, match=reason) as stop:
            script.require_usable_fit(bad)
        message = str(stop.value)
        assert message.startswith("regimes: ") and "Nothing is written" in message and "mean length is infinite" in message
        assert all(key in message for key in named) and not any(key in message for key in not_named)
        monkeypatch.setattr(script, "fit_two_state_hmm", lambda y, bad=bad: bad)
        with pytest.raises(SystemExit, match=reason):
            script.regimes_block(two_regime_closes, script.QUICK)
    assert simulated == []
    # a length that is not a number is refused like an infinite one; a long but finite one is left to the bootstrap, which has its own rule
    with pytest.raises(SystemExit, match="never leaves its crisis state"):
        script.require_usable_fit(SimpleNamespace(converged=True, at_floor=False, crisis_months=math.nan, calm_months=12.0))
    assert script.require_usable_fit(SimpleNamespace(converged=True, at_floor=False, crisis_months=1e9, calm_months=12.0)) is None


def test_a_run_whose_regime_fit_never_leaves_a_state_writes_nothing(script, two_regime_closes, monkeypatch, tmp_path):
    """`main` with its first stages replaced by stand-ins: the refusal of the regime fit ends the run before the figure and the metrics."""
    bad = _never_left(fit_two_state_hmm(monthly_basket_returns(two_regime_closes)), "crisis")
    market = SimpleNamespace(valuation_date=date(2026, 10, 23), quotes=SimpleNamespace(n=0))
    cev_anchor = {"beta": -0.3, "beta_stderr": 0.01, "sigma": 0.2, "solver": {"n_simulations_solve": 1}, "window_share_of_path_steps": 0.0}  # what the log line reads
    reached = []
    monkeypatch.setattr(script, "load_market", lambda day: market)
    monkeypatch.setattr(script, "read_heston_fit", lambda: {})
    monkeypatch.setattr(script, "basket_closes", lambda day: two_regime_closes)
    monkeypatch.setattr(script, "eurex_fit", lambda *args: ({}, {}, {}))
    monkeypatch.setattr(script, "solve_cev_anchor", lambda *args: cev_anchor)
    monkeypatch.setattr(script, "fit_two_state_hmm", lambda y: bad)
    for later in ("tail_statistics", "build_anchors", "figure_smile_fit"):  # stages after the regimes: never reached
        monkeypatch.setattr(script, later, lambda *args, later=later, **kwargs: reached.append(later))
    with pytest.raises(SystemExit, match="regimes: .*never leaves its crisis state.*Nothing is written"):
        script.main(["--quick", "--date", MARKET_DATE, "--output", str(tmp_path)])
    assert reached == [] and list(tmp_path.iterdir()) == []


def test_model_parameters_name_the_index_leverage_and_normalise_the_vol_of_vol(script):
    """Made-up fits: the groups of ModelParameters, with nu = xi / sqrt(theta) and the fitted index correlation under rho_sv_index."""
    heston = HestonParams(kappa=1.5, theta=0.04, xi=0.5, rho=-0.6, v0=0.03)
    bates = BatesParams(heston=HestonParams(kappa=0.8, theta=0.09, xi=0.6, rho=-0.75, v0=0.05), lam=0.4, mu_j=-0.15, sigma_j=0.08)
    merton = MertonParams(sigma=0.15, lam=0.1, mu_j=-0.5, sigma_j=0.3)
    regime = {"crisis_share": 0.25, "crisis_months": 7.0, "vol_ratio": 1.8, "rho_gap": 0.15}
    parameters = script.model_parameters({"merton": merton, "heston": heston, "bates": bates}, -0.3, regime)
    assert isinstance(parameters, ModelParameters)
    assert parameters.to_dict() == {
        "merton": {"lam": 0.1, "mu_j": -0.5, "sigma_j": 0.3},
        "heston": {"kappa": 1.5, "nu": pytest.approx(0.5 / 0.2, rel=1e-12), "rho_sv_index": -0.6},
        "bates": {"kappa": 0.8, "nu": pytest.approx(0.6 / 0.3, rel=1e-12), "rho_sv_index": -0.75, "lam": 0.4, "mu_j": -0.15, "sigma_j": 0.08},
        "cev": {"beta": -0.3},
        "regime": regime,
    }
    assert set(script.PARAMETER_SOURCES) == set(parameters.to_dict()) and all("rho_sv_index" in script.PARAMETER_SOURCES[name] for name in ("heston", "bates"))
    # the leverage of a stock is what the map builds from it, not the index leverage itself
    stock = match("heston", BASE_POINT, parameters).features
    assert stock["rho_sv"] == pytest.approx(-0.6 * math.sqrt(BASE_POINT["rho"]), rel=1e-12) and stock["nu"] == parameters.heston["nu"]
    with pytest.raises(ValueError, match="crisis_months.*not a finite number"):  # the crisis length of a chain that never leaves its crisis is no parameter
        script.model_parameters({"merton": merton, "heston": heston, "bates": bates}, -0.3, {**regime, "crisis_months": math.inf})


def test_figure_expiries_are_the_nearest_ones_quoted_into_the_deep_left_wing(script):
    Smile = namedtuple("Smile", "T k")
    edge = MONEYNESS_EDGES[0]
    wide, narrow = np.array([edge - 0.2, 0.0, 0.2]), np.array([edge + 0.2, 0.0, 0.2])
    expiries = {0.9: wide, 1.0: narrow, 2.9: narrow, 3.4: wide, 5.2: wide}  # 1.0 and 2.9 are nearer to the targets but hold no wing quote
    smile = Smile(T=np.concatenate([np.full(k.size, T) for T, k in expiries.items()]), k=np.concatenate(list(expiries.values())))
    assert script.FIGURE_EXPIRY_TARGETS == (1.0, 3.0, 5.0)
    assert script.figure_expiries(smile) == [0.9, 3.4, 5.2]
    shallow = Smile(T=np.array([1.0, 1.0, 2.9, 2.9]), k=np.array([-0.1, 0.1, -0.1, 0.1]))  # no expiry reaches the wing: nearest of all, no duplicate
    assert script.figure_expiries(shallow) == [1.0, 2.9]


TWO_SCENARIOS = [("base", dict(BASE_POINT)), ("vol_high", {**BASE_POINT, "sigma": SIGMA_HIGH})]


def _illustrative_with(**groups) -> ModelParameters:
    """The illustrative parameters with some values of the named groups replaced."""
    illustrative = ILLUSTRATIVE_PARAMETERS.to_dict()
    return ModelParameters.from_dict({**illustrative, **{group: {**illustrative[group], **values} for group, values in groups.items()}})


@pytest.fixture(scope="module")
def illustrative_block():
    """The block of the illustrative parameters on two scenarios: every anchor inside its domain, away from every limit, no breach."""
    return build_anchors(ILLUSTRATIVE_PARAMETERS, TWO_SCENARIOS, n_paths=TINY_PATHS)


def test_domain_check_and_rule_breaches_list_what_build_anchors_flags_under_both_rules(script, illustrative_block):
    assert script.domain_check(illustrative_block) == [] and script.rule_breaches(illustrative_block) == []
    merton = get_teacher("merton")
    mu_j_lo = merton.box_dict()["mu_j"][0]
    # merton: a mean jump below the domain and nothing else, rare enough for the jump variance to stay below every sigma_BS^2;
    # bates: a jump variance above every sigma_BS^2, so the map cannot be met under the variance rule and no level of the bracket meets the other
    block = build_anchors(_illustrative_with(merton={"lam": 0.02, "mu_j": mu_j_lo - 0.1, "sigma_j": 0.10}, bates={"lam": 1.0, "mu_j": -0.4, "sigma_j": 0.25}), TWO_SCENARIOS, n_paths=TINY_PATHS)
    entries = {(rule, scenario, name): entry for rule, scenario, name, entry in _entries(block)}
    in_order = [(rule, name) for rule in RULE_NAMES for name, _ in TWO_SCENARIOS]  # the first rule first, then the scenarios in their order
    rows = script.domain_check(block)
    assert [(row["rule"], row["scenario"], row["teacher"]) for row in rows] == [key for key, entry in entries.items() if not entry["inside_domain"]]
    moved = [row for row in rows if row["teacher"] == "merton"]
    assert [(row["rule"], row["scenario"]) for row in moved] == in_order
    assert all(row["outside"] == [{"feature": "mu_j", "value": mu_j_lo - 0.1, "domain": merton.box_dict()["mu_j"]}] for row in moved)
    breached = script.rule_breaches(block)
    assert [(row["rule"], row["scenario"], row["teacher"]) for row in breached] == [(rule, name, "bates") for rule, name in in_order]
    assert all(row["breaches"] and row["breaches"] == entries[row["rule"], row["scenario"], row["teacher"]]["breaches"] for row in breached)
    assert all(any("rule 'atm'" in sentence for sentence in row["breaches"]) == (row["rule"] == "atm") for row in breached)  # the sentence of the level solve
    floored = [row for row in rows if row["teacher"] == "bates"]  # a breach puts the volatility on its floor, below the domain: reported there too, with its value
    assert [(row["rule"], row["scenario"]) for row in floored] == in_order and all("vol0" in [o["feature"] for o in row["outside"]] for row in floored)
    assert all(o["value"] == entries[row["rule"], row["scenario"], "bates"]["features"][o["feature"]] and o["domain"] == get_teacher("bates").box_dict()[o["feature"]] for row in floored for o in row["outside"])
    # the three checks under the keys of the metrics: here each one holds rows, and no two hold the same
    on_limits = script.hard_limit_check(block)
    assert script.anchor_checks(block) == {"domain_check": rows, "rule_breaches": breached, "anchors_on_hard_limits": on_limits}
    assert {(row["teacher"], row["feature"], row["side"]) for row in on_limits} == {("bates", "vol0", "lower"), ("bates", "vol_inf", "lower")}  # the floor a breach uses is their hard limit
    assert rows and breached and len({json.dumps(found, sort_keys=True) for found in (rows, breached, on_limits)}) == 3


def test_hard_limit_check_names_the_columns_an_anchor_puts_on_a_hard_limit(script, illustrative_block):
    assert script.hard_limit_check(illustrative_block) == []
    one = TWO_SCENARIOS[:1]
    total = len(RULE_NAMES) * len(one)
    merton, bates, regime = (get_teacher(name) for name in ("merton", "bates", "regime"))
    merton_sigma_j, bates_sigma_j, crisis_share = merton.features[merton.column("sigma_j")], bates.features[bates.column("sigma_j")], regime.features[regime.column("crisis_share")]
    assert merton.features[merton.column("lam")].hard_lo == merton_sigma_j.hard_lo == bates_sigma_j.hard_lo == 0.0 and math.isfinite(crisis_share.hard_hi)
    near = 0.5 * BOUND_TOLERANCE * (merton_sigma_j.hi - merton_sigma_j.lo)  # half the tolerance above the limit: on it
    away = 2.0 * BOUND_TOLERANCE * (bates_sigma_j.hi - bates_sigma_j.lo)  # twice the tolerance above the limit: not on it
    # merton without jumps, of a size a hair above one value; bates away from its limit; a crisis share at the top of where the regime chain is defined
    block = build_anchors(_illustrative_with(merton={"lam": 0.0, "sigma_j": near}, bates={"sigma_j": away}, regime={"crisis_share": crisis_share.hard_hi}), one, n_paths=TINY_PATHS)
    counts = {"n_anchors": total, "n_anchors_total": total}
    assert script.hard_limit_check(block) == [
        {"teacher": "merton", "feature": "lam", "side": "lower", "hard_limit": 0.0, **counts, "value_min": 0.0, "value_max": 0.0},
        {"teacher": "merton", "feature": "sigma_j", "side": "lower", "hard_limit": 0.0, **counts, "value_min": near, "value_max": near},
        {"teacher": "regime", "feature": "crisis_share", "side": "upper", "hard_limit": crisis_share.hard_hi, **counts, "value_min": crisis_share.hard_hi, "value_max": crisis_share.hard_hi},
    ]
    # a limit that is an edge of the domain does not show in the domain check: only the crisis share, above its domain, does
    assert {(row["teacher"], o["feature"]) for row in script.domain_check(block) for o in row["outside"]} == {("regime", "crisis_share")}


def test_rule_breaches_list_a_shock_correlation_that_cannot_be_solved(script):
    """A negative rho_BS has no solution in the bracket of cev: the breach of the correlation solve is listed like one of a map or of a level, and the block is still written."""
    negative = -0.2  # the realised correlation of cev is closer to zero than its shock correlation, so above rho_BS over the whole bracket
    block = build_anchors(ILLUSTRATIVE_PARAMETERS, [("negative_correlation", {**BASE_POINT, "rho": negative})], n_paths=TINY_PATHS)
    rows = {(row["rule"], row["teacher"]): row for row in script.rule_breaches(block)}
    assert script.anchor_checks(block)["rule_breaches"] == script.rule_breaches(block) and all(row["scenario"] == "negative_correlation" for row in rows.values())
    for rule in RULE_NAMES:
        entry = block[SCENARIO_KEYS[rule]][0]["teachers"]["cev"]
        solve = entry["correlation_solve"]
        assert solve["shock_correlation_se"] is None and solve["shock_correlation"] == entry["features"]["rho"] == negative  # the end of the bracket, with no standard error
        assert solve["realised_correlation"] - negative > N_SE * solve["realised_correlation_se"] > 0.0  # measured all the same: the rule is not met, and the entry shows by how much
        assert rows[rule, "cev"]["breaches"] == entry["breaches"] and len(entry["breaches"]) == 1 and "shock correlation" in entry["breaches"][0]
        assert (rule, "bs") not in rows and entry["level_se"] > 0.0  # the level of the same anchor is solved: the breach is the correlation's alone
    # what `main` does with the block before it writes: a JSON-safe copy, the contract of scripts/train_teachers.py, strict JSON
    written = script._py({"anchors": block})
    assert anchors_from_metrics(written)["scenarios"][0]["teachers"]["cev"]["correlation_solve"]["shock_correlation_se"] is None
    assert json.loads(json.dumps(written, allow_nan=False), parse_constant=_reject_constant) == written


def _eurex_stub(merton_at_bounds: list[str], bates_at_bounds: list[str], within: bool = True, same_date: bool = True) -> dict:
    """What `assumptions` reads of the eurex_fit block."""
    return {
        "merton": {"calibration": {"at_bounds": merton_at_bounds}},
        "bates": {"calibration": {"at_bounds": bates_at_bounds}},
        "heston": {"reproduces_model_risk": {"within_tolerance": within, "same_valuation_date": same_date}},
    }


def test_assumptions_cover_the_two_revisions_and_quote_no_long_number(script, illustrative_block):
    limits = [{"teacher": "bates", "feature": "sigma_j", "side": "lower", "hard_limit": 0.0, "n_anchors": 12, "n_anchors_total": 12, "value_min": 0.0, "value_max": 0.0}]
    texts = script.assumptions(_eurex_stub([], ["lam (upper)", "sigma_j (lower)"]), limits)
    assert all(isinstance(s, str) and s.endswith(".") for s in texts) and len(set(texts)) == len(texts)
    assert script.long_numbers(texts) == [] == _long_numbers(texts)  # the rule of scripts/train_teachers.py, in the script and as copied here
    text = " ".join(texts)
    topics = (
        "Index parameters for stylised stocks",  # index fits used for single stocks
        "Leverage transfer", "rho_sv_index sqrt(c)",  # the leverage of a stock from the index one
        "CEV window", "between half and double the forward", "cev_anchor.window_share_of_path_steps", "cev_anchor.cap_share_of_path_steps",
        "Bounds of the jump parameters", "at_bounds lists the fitted parameters", "set by the assumption, not by the quotes",
        "Cap of one jump a year",
        "Two matching rules", "anchors.scenarios_atm", "one convention alone would mislead",
        "Monte Carlo solves on common random numbers", "the same random numbers at every evaluation", "level_se",
        "Correlation: under both rules", "Its shock correlation is therefore solved", "the three solves of cev follow one another",  # the correlation rule of cev
        "regimes.bootstrap", "regimes.classification_check", "attenuated", "No correction is applied", "a state it never leaves",
        "domain_check", "rule_breaches",
    )  # fmt: skip
    assert [topic for topic in topics if topic not in text] == []
    # the correlation: one rule for the six teachers, and every key the two sentences point to is a key of the block of `build_anchors`
    correlation = next(s for s in texts if s.startswith("Correlation: "))
    solves = next(s for s in texts if s.startswith("Monte Carlo solves on common random numbers: "))
    assert "slightly lower" not in text and "it is rho_BS for every teacher" in correlation
    monte_carlo, anchors = illustrative_block["monte_carlo"], illustrative_block[SCENARIO_KEYS[RULE_NAMES[0]]][0]["teachers"]
    named = [key for key in CORRELATION_SOLVE_KEYS if key != "evaluations"]
    assert all(key in correlation and key in anchors["cev"]["correlation_solve"] for key in named) and "correlation_solve" in correlation
    assert all(f"anchors.monte_carlo.{key}" in solves and key in monte_carlo for key in ("seeds", "correlation_seeds", "correlation_bracket"))
    assert "shock_correlation_se" in solves and "anchors.rules" in correlation and set(illustrative_block["rules"]) == set(RULE_NAMES)
    # what the sentence says of the keys is what the block holds: a solve for cev alone, whose realised correlation has no closed form
    closed = [name for name in TEACHER_NAMES if has_closed_form_correlation(name)]
    assert len(closed) == 5 and "Five teachers meet it in closed form" in correlation and "null for the five other teachers" in correlation
    assert all(anchors[name]["correlation_solve"] is None and anchors[name]["derived"]["return_correlation"] is not None for name in closed)
    assert "its derived.return_correlation is null" in correlation and anchors["cev"]["derived"]["return_correlation"] is None
    assert anchors["cev"]["correlation_solve"]["shock_correlation"] == anchors["cev"]["features"]["rho"] == anchors["cev"]["derived"]["correlation"]
    assert "on a calibration bound: bates: lam (upper), sigma_j (lower);" in text and "(anchors_on_hard_limits): bates: sigma_j (lower)." in text
    clean = " ".join(script.assumptions(_eurex_stub([], [], within=False, same_date=False), []))
    assert "on a calibration bound: none;" in clean and "(anchors_on_hard_limits): none." in clean
    assert "within tolerance: yes; same valuation date: yes" in text and "within tolerance: NO; same valuation date: NO" in clean
    # the check itself: thousands separators, decimals and seeds are long numbers; percentages, exponents and day counts are not
    assert script.long_numbers(["a level of 6,700 points", "about 0.6931", "seed 20261118", "at 90% and 110%, 1e-07 wide, 252 days, 0.25"]) == ["6,700", "0.6931", "20261118"]


def test_script_settings_are_named_and_the_quick_ones_are_smaller(script):
    full, quick = script.RunConfig(), script.QUICK
    assert full.merton_starts is None and full.bates_starts is None and quick.merton_starts == quick.bates_starts == 1
    assert quick.cev_paths < full.cev_paths and quick.cev_paths % 2 == 0 and full.cev_paths % 2 == 0  # antithetic
    assert full.anchor_paths == ANCHOR_PATHS
    assert quick.anchor_paths == script.SMOKE_ANCHOR_PATHS <= QUICK_ANCHOR_PATHS < ANCHOR_PATHS and quick.anchor_paths % 2 == 0  # a smoke run passes less than its quick size
    assert quick.bootstrap_draws == MIN_BOOTSTRAP_DRAWS < full.bootstrap_draws == script.BOOTSTRAP_DRAWS
    assert MIN_BOOTSTRAP_DRAWS <= quick.classification_histories < full.classification_histories == script.CLASSIFICATION_HISTORIES
    assert script.CEV_STEPS_PER_YEAR == get_teacher("cev").scheme["steps_per_year"] == cev_teacher.CEV_STEPS_PER_YEAR  # read from the teacher
    assert script.CEV_SMILE_MONEYNESS == (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2) and set(script.SKEW_MONEYNESS) < set(script.CEV_SMILE_MONEYNESS)
    assert set(script.SEEDS) == SEED_NAMES and all(isinstance(seed, int) for seed in script.SEEDS.values())
    assert script.SEEDS["cev_solve"] != script.SEEDS["cev_check"] and script.SEEDS["regime_bootstrap"] != script.SEEDS["regime_classification"] and script.SEEDS["anchors"] == ANCHOR_SEED
    assert set(script.MODEL_STYLES) == set(script.MODEL_LABELS) == set(MODEL_KINDS)
    assert script.SECTION == "teacher_anchors" and script.FIGURE_NAME == "teachers_smile_fit.png"
