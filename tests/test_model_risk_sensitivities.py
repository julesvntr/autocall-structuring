"""Parameter sensitivities of scripts/run_model_risk.py: the job plan (build_jobs) and the entry of a bump that is not run.

A bump that leaves the HestonParams domain (rho in (-1, 1), kappa > 0) or the Heston calibration bounds (LOWER, UPPER)
is not run and never clipped. build_jobs leaves its job out and reports it, and parameter_sensitivity publishes the
entry with computed = false, the reason and null results. No simulation runs here.
"""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import autocall.plotting
from autocall.market.heston import LOWER, UPPER, HestonParams
from autocall.results import METRICS

MODEL_RISK = METRICS / "model_risk.json"  # follows AUTOCALL_RESULTS_DIR
# Heston fit of the 2026-10-23 Eurex surface, full precision (heston.params of model_risk.json)
TODAY = HestonParams(kappa=1.2002939388593072, theta=0.05315072799733683, xi=0.7606637230843962, rho=-0.6981864818747872, v0=0.04458021214076957)
NAMES = ("rho_plus_0.2", "rho_minus_0.2", "kappa_x0.5", "kappa_x2")
OTHER_LABELS = [
    "slv_1.0", "slv_0.75", "slv_0.5", "slv_0.25",
    "slv_0.5_rep1", "slv_0.5_rep2", "slv_1.0_rep1", "slv_1.0_rep2", "slv_1.0_scheme_check", "slv_grid", "heston", "slv_0.0",
]
IDENTIFIERS = ("name", "parameter", "bump", "mode", "eta")


@pytest.fixture(scope="module")
def rmr():
    """scripts/run_model_risk.py as a module (main() is not run)."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_model_risk.py"
    spec = importlib.util.spec_from_file_location("_script_run_model_risk", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def plan(rmr, hp: HestonParams):
    mc = dict(rmr.MODEL_RISK_MC)
    return rmr.build_jobs(hp, mc, {**mc, "steps_per_year": rmr.GRID_CHECK_STEPS})


def labels(jobs: list[dict]) -> list[str]:
    return [j["label"] for j in jobs]


def expected_labels(skipped: set[str]) -> list[str]:
    return OTHER_LABELS[:4] + [n for n in NAMES if n not in skipped] + OTHER_LABELS[4:]


def test_sensitivities_are_the_published_four(rmr):
    assert tuple(s[0] for s in rmr.SENSITIVITIES) == NAMES
    assert rmr.SENSITIVITIES[1] == ("rho_minus_0.2", "rho", -0.2, "add")


def test_todays_plan_runs_every_sensitivity_with_the_published_parameters(rmr):
    """rho -0.698: nothing skipped, the 16 post-fit jobs in the published order."""
    jobs, skipped = plan(rmr, TODAY)
    assert skipped == {}
    assert labels(jobs) == expected_labels(set())
    by_label = {j["label"]: j for j in jobs}
    base = TODAY.to_dict()
    assert all(by_label[lab]["heston"] == base for lab in OTHER_LABELS)
    # bumped parameters as published in parameter_sensitivity[*].heston_params, bit for bit
    assert by_label["rho_plus_0.2"]["heston"] == {**base, "rho": TODAY.rho + 0.2} and TODAY.rho + 0.2 == -0.49818648187478715
    assert by_label["rho_minus_0.2"]["heston"] == {**base, "rho": TODAY.rho - 0.2} and TODAY.rho - 0.2 == -0.8981864818747871
    assert by_label["kappa_x0.5"]["heston"] == {**base, "kappa": TODAY.kappa * 0.5}
    assert by_label["kappa_x2"]["heston"] == {**base, "kappa": TODAY.kappa * 2.0}
    for name in NAMES:
        job = by_label[name]
        assert job["eta"] == 1.0 and job["kind"] == "slv" and job["n_particles"] == rmr.N_PARTICLES and job["calibration_seed"] == rmr.CALIBRATION_SEED
        assert job["mc"] == rmr.MODEL_RISK_MC


@pytest.mark.parametrize(
    "rho, skipped_name, bumped_value, where",
    [
        (-0.85, "rho_minus_0.2", -0.85 - 0.2, "domain of HestonParams"),
        (-0.80, "rho_minus_0.2", -1.0, "domain of HestonParams"),  # -0.8 - 0.2 == -1.0 exactly: the boundary of the open interval
        (0.85, "rho_plus_0.2", 0.85 + 0.2, "domain of HestonParams"),
        (-0.7995, "rho_minus_0.2", -0.7995 - 0.2, "calibration bounds"),  # a valid HestonParams below LOWER (-0.999)
    ],
)
def test_a_bump_outside_is_skipped_and_every_other_job_is_unchanged(rmr, monkeypatch, rho, skipped_name, bumped_value, where):
    hp = replace(TODAY, rho=rho)
    jobs, skipped = plan(rmr, hp)
    assert set(skipped) == {skipped_name}
    assert skipped[skipped_name]["bumped_value"] == bumped_value
    reason = skipped[skipped_name]["reason"]
    assert where in reason and "not run" in reason and "never clipped" in reason
    assert labels(jobs) == expected_labels({skipped_name})
    # same plan as with that sensitivity removed from the list
    monkeypatch.setattr(rmr, "SENSITIVITIES", tuple(s for s in rmr.SENSITIVITIES if s[0] != skipped_name))
    jobs_without, skipped_without = plan(rmr, hp)
    assert skipped_without == {} and jobs == jobs_without
    for job in jobs:  # every job that runs has valid parameters inside the calibration bounds
        x = HestonParams(**job["heston"]).to_array()
        assert np.all(LOWER <= x) and np.all(x <= UPPER)


def test_the_bump_just_inside_the_bounds_runs(rmr):
    """rho -0.79: rho - 0.2 = -0.99, inside (-1, 1) and [-0.999, 0.999]: run, not clipped."""
    jobs, skipped = plan(rmr, replace(TODAY, rho=-0.79))
    assert skipped == {} and {j["label"]: j for j in jobs}["rho_minus_0.2"]["heston"]["rho"] == -0.79 - 0.2


@pytest.mark.parametrize("kappa, skipped_name", [(6.0, "kappa_x2"), (0.08, "kappa_x0.5")])
def test_a_kappa_bump_outside_the_calibration_bounds_is_skipped(rmr, kappa, skipped_name):
    jobs, skipped = plan(rmr, replace(TODAY, kappa=kappa))
    assert set(skipped) == {skipped_name} and "calibration bounds" in skipped[skipped_name]["reason"]
    assert labels(jobs) == expected_labels({skipped_name})


def test_build_jobs_never_raises_for_a_fit_inside_the_calibration_bounds(rmr):
    """Any fit the calibration can return (rho and kappa anywhere in [LOWER, UPPER]) gives a plan, never an exception."""
    for rho in (*np.linspace(LOWER[3], UPPER[3], 41), -0.8, 0.8, -0.7999999, 0.7999999):
        for kappa in (LOWER[0], 0.1, 1.2, 5.0, 5.0000001, UPPER[0]):
            hp = replace(TODAY, rho=float(rho), kappa=float(kappa))
            jobs, skipped = plan(rmr, hp)
            assert len(jobs) + len(skipped) == len(OTHER_LABELS) + len(NAMES)
            for name, p, b, mode in rmr.SENSITIVITIES:
                assert (name in skipped) is (rmr.bump_outside_reason(hp, p, b, mode) is not None)


def test_the_entry_of_a_skipped_bump_is_null_with_a_reason(rmr):
    hp = replace(TODAY, rho=-0.85)
    _, skipped = plan(rmr, hp)
    entry = rmr._py(rmr.skipped_sensitivity_entry("rho_minus_0.2", "rho", -0.2, "add", skipped["rho_minus_0.2"]))
    json.dumps(entry, allow_nan=False)  # a JSON record, no NaN
    assert {k: entry[k] for k in IDENTIFIERS} == {"name": "rho_minus_0.2", "parameter": "rho", "bump": -0.2, "mode": "additive", "eta": 1.0}
    assert entry["computed"] is False and entry["verdict"] == "not run"
    assert entry["bumped_value"] == -0.85 - 0.2 and "domain of HestonParams" in entry["reason"]
    assert set(entry) == {*IDENTIFIERS, *rmr.SENSITIVITY_RESULT_KEYS, "verdict", "computed", "bumped_value", "reason"}
    assert all(entry[k] is None for k in rmr.SENSITIVITY_RESULT_KEYS)


def test_the_skipped_entry_has_the_keys_of_a_published_entry(rmr):
    """Same keys as a computed entry of the published file, plus computed, bumped_value and reason."""
    if not MODEL_RISK.exists():
        pytest.skip("results/metrics/model_risk.json not generated (run scripts/run_model_risk.py)")
    computed = [s for s in json.loads(MODEL_RISK.read_text())["parameter_sensitivity"] if s.get("computed", True)]
    if not computed:
        pytest.skip("no computed sensitivity in the published file")
    entry = rmr.skipped_sensitivity_entry("rho_minus_0.2", "rho", -0.2, "add", {"bumped_value": -1.0, "reason": "test input"})
    assert set(entry) - {"computed", "bumped_value", "reason"} == set(computed[0])


def test_the_sensitivity_assumption_names_a_bump_not_run(rmr):
    """Every bump run: the published text, unchanged. A bump not run: one sentence names it, no gate verdict claimed for it."""
    plain = rmr.sensitivity_assumption({})
    assert plain.startswith("Parameter sensitivity: ") and "Not run" not in plain
    _, skipped = plan(rmr, replace(TODAY, rho=-0.85))
    text = rmr.sensitivity_assumption(skipped)
    assert text.startswith(plain) and "Not run on this date: rho_minus_0.2 " in text and "null results" in text
    if MODEL_RISK.exists():
        d = json.loads(MODEL_RISK.read_text())
        if all(s.get("computed", True) for s in d["parameter_sensitivity"]):
            assert plain in d["assumptions"]


def test_the_variance_scheme_assumption_quotes_the_feller_ratio_of_the_fit(rmr):
    """The Feller ratio in the variance-scheme clause is the fit's, to two decimals: 0.22 for this fit, 0.24 for a fit at 0.243."""
    assert TODAY.feller_ratio == pytest.approx(0.2205, abs=1e-4)
    text = rmr.variance_scheme_assumption(TODAY.feller_ratio)
    assert text.startswith("Variance scheme: Andersen's quadratic-exponential scheme") and text.endswith("biased at this Feller ratio (0.22), is kept in scheme_check.")
    other = rmr.variance_scheme_assumption(replace(TODAY, kappa=1.1 * TODAY.kappa).feller_ratio)
    assert "this Feller ratio (0.24)" in other and "(0.22)" not in other
    if MODEL_RISK.exists():
        d = json.loads(MODEL_RISK.read_text())
        assert rmr.variance_scheme_assumption(d["heston"]["feller_ratio"]) in d["assumptions"]


def test_the_figure_draws_a_skipped_sensitivity_as_a_tick_without_a_point(rmr, monkeypatch, tmp_path):
    """figure_coupon_vs_mixing on the published record with rho_minus_0.2 replaced by a skipped entry: no exception."""
    if not MODEL_RISK.exists():
        pytest.skip("results/metrics/model_risk.json not generated (run scripts/run_model_risk.py)")
    data = json.loads(MODEL_RISK.read_text())
    data["parameter_sensitivity"] = [
        rmr.skipped_sensitivity_entry(s["name"], s["parameter"], s["bump"], "add", {"bumped_value": -1.0, "reason": "test input"}) if s["name"] == "rho_minus_0.2" else s
        for s in data["parameter_sensitivity"]
    ]
    monkeypatch.setattr(autocall.plotting, "figure_path", lambda name: tmp_path / name)
    rmr.figure_coupon_vs_mixing(data)
    assert (tmp_path / "model_risk_coupon_vs_mixing.png").stat().st_size > 0
