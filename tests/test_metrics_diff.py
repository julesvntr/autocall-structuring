"""Tests of autocall.metrics_diff, scripts/diff_metrics.py and the provenance block of autocall.results.save_metrics.

Everything runs on temporary folders or on the committed results/history/20261023 archive, read only.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import autocall.results as results
from autocall import metrics_diff as md

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import diff_metrics  # noqa: E402  (scripts/ is not a package)

HISTORY_20261023 = REPO / "results" / "history" / "20261023"

# Keys of the committed metrics files that are durations, load averages or throughputs (DURATION_KEY_RE must leave them
# out) and keys that are not (it must keep them).
DURATION_KEYS = (
    "runtime_seconds",
    "script_runtime_seconds",
    "runtime_seconds_calibration",
    "runtime",
    "seconds",
    "grid_pricing_seconds",
    "simulate_seconds_median",
    "simulation_wall_seconds",
    "price_note_seconds",
    "train_seconds",
    "label_seconds",
    "calibration_seconds",
    "timings_seconds",
    "load_average",
    "load_average_1_5_15",
    "load_average_1_5_15_before",
    "load_average_1m_at_start",
    "load_average_at_end",
    "script_load_average_1_5_15_at_end",
    "calibration_load_average",
    "loadavg_before_1_5_15min",
    "eval_time_ms_per_call_400k_paths",
    "path_steps_per_second",
    "cpu_seconds_over_wall_seconds",
    "time_ratio_vs_one_worker",
    "speedup",
    "wall_time_s",
    "wall_time_solve_s",
    "nn_single_cpu_s",
    "mc_100k_cpu_float32_s",
    "mc_matched_mps_float32_s",
    "nn_batch10k_cpu_per_price_s",
    "timing",
    "timings",
    "budget_seconds",
    "refit_seconds",
)
# Not durations although they look like one: a fitted surface parameter (calibration.json fit.final_parameters.gamma_s),
# a coupon attribution in bp (pricing.json ...redemption_timing), a seed (surrogate.json seeds.speed_paths), the
# surrogate's `speed` block (it also holds mc_matched_paths and Monte Carlo standard errors), the inputs of a benchmark
# (speed.timing_point), the theta factor of a P&L explain (inlife.json ...time).
LOOKALIKE_KEPT_KEYS = ("gamma_s", "redemption_timing", "payment_timing", "speed_paths", "speed", "timing_point", "time", "mc_matched_paths", "mc_100k_price_se_bp", "end_time_years")
KEPT_KEYS = (
    *LOOKALIKE_KEPT_KEYS,
    "coupon_solved",
    "coupon_solved_stderr",
    "timestep_check",
    "timestep_bias",
    "timestep_convergence",
    "times",
    "times_years_from_strike",
    "model_time_years",
    "n_timesteps",
    "steps_per_year",
    "memory_state",
    "memory_value",
    "workers",
    "threads_used",
    "n_paths",
    "valuation_date",
    "expected_life_years",
    "delta_vs_base_paired_se_bp",
    "spot_source",
    "loads",
    "rates",
    "maturity_years",
    "stderr_target_bp",
    "max_abs_martingale_z",
)


def write_metrics(folder: Path, files: dict[str, dict]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (folder / name).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return folder


BASE = {
    "pricing.json": {
        "valuation_date": "2026-10-23",
        "mc": {"coupon_solved": 0.0700, "coupon_solved_stderr": 0.0001, "runtime_seconds": 230.4, "n_paths": 4_000_000},
        "grid": [{"coupon": 0.06, "stderr": 0.0002}, {"coupon": 0.07, "stderr": 0.0002}],
        "rows": [{"delta_vs_base_bp": 12.0, "delta_vs_base_paired_se_bp": 0.5}],
        "flags": {"arbitrage_passed": True},
        "provenance": {"generated_at": "2026-10-23T08:00:00+00:00", "git_commit": "a" * 40, "versions": {"numpy": "2.5.4"}},
    },
    "risk.json": {"vega": {"total": -1200.0}, "timings_seconds": {"total": 700.0}, "spot": 6068.22},
}


@pytest.mark.parametrize("key", DURATION_KEYS)
def test_the_duration_regex_leaves_out_durations_loads_and_throughputs(key):
    assert md.excluded_key(key), key
    assert md.excluded_key(key.upper()), key


@pytest.mark.parametrize("key", KEPT_KEYS)
def test_the_duration_regex_keeps_every_other_key(key):
    assert not md.excluded_key(key), key


def test_a_duration_key_hides_its_whole_subtree_and_is_counted():
    numeric, _, excluded = md.leaves({"runtime": {"seconds": 1.0, "load_average_1m_at_start": [1.0, 2.0]}, "x": 1, "provenance": {"n": 3}})
    assert set(numeric) == {("x",)} and excluded == 3  # the provenance block is not counted


def test_results_that_look_like_durations_are_compared(tmp_path):
    """A change of a fitted parameter, a coupon attribution or the matched path count is a change; the wall times beside them are not."""
    a = {
        "calibration.json": {"fit": {"final_parameters": {"gamma_s": 0.5442, "rho": -0.7}}},
        "pricing.json": {"attribution": {"redemption_timing": {"coupon_bp": -67.8, "stderr_bp": 0.12}}},
        "surrogate.json": {"speed": {"mc_matched_paths": 595792, "nn_single_cpu_s": 3.6e-5, "load_average_1m_after": 4.7}},
    }
    b = json.loads(json.dumps(a))
    b["calibration.json"]["fit"]["final_parameters"]["gamma_s"] = 0.55
    b["pricing.json"]["attribution"]["redemption_timing"]["coupon_bp"] = -67.5
    b["surrogate.json"]["speed"]["mc_matched_paths"] = 600000
    b["surrogate.json"]["speed"]["nn_single_cpu_s"] = 9.9e-5
    b["surrogate.json"]["speed"]["load_average_1m_after"] = 40.0
    d = md.diff_folders(write_metrics(tmp_path / "a", a), write_metrics(tmp_path / "b", b))
    by_path = {(c.file, c.path): c for c in d.changed}
    assert set(by_path) == {
        ("calibration.json", "fit.final_parameters.gamma_s"),
        ("pricing.json", "attribution.redemption_timing.coupon_bp"),
        ("surrogate.json", "speed.mc_matched_paths"),
    }
    assert by_path[("pricing.json", "attribution.redemption_timing.coupon_bp")].z == pytest.approx(0.3 / (0.12 * math.sqrt(2.0)))
    assert d.n_excluded == 4  # two wall times and two load averages, both sides


def test_a_unit_only_standard_error_serves_measured_quantities_only():
    """`error_bp` beside `stderr_bp` gets a z; a `tolerance_bp` beside the same `stderr_bp` does not."""
    row = {"error_bp": 1.0, "tolerance_bp": 5.0, "stderr_bp": 0.5, "delta_vs_base_bp": 3.0, "paired_se_bp": 0.25, "error": 0.1, "stderr": 0.02}
    assert md.sibling_stderr(row, "error_bp") == 0.5 and md.sibling_stderr(row, "tolerance_bp") is None
    assert md.sibling_stderr(row, "delta_vs_base_bp") == 0.25 and md.sibling_stderr(row, "error") == 0.02
    assert md.sibling_stderr({"error_vol_points": 0.3, "stderr_vol_points": 0.1}, "error_vol_points") == 0.1
    assert md.sibling_stderr({"delta_vs_base_bp": 3.0, "delta_vs_base_paired_se_bp": 0.4, "paired_se_bp": 9.0}, "delta_vs_base_bp") == 0.4


def test_the_committed_archive_compares_its_lookalike_result_leaves():
    if not (HISTORY_20261023 / "metrics").is_dir():
        pytest.skip("results/history/20261023 is not in this checkout")
    numeric = {}
    for name in ("calibration.json", "pricing.json", "surrogate.json"):
        leaves_of_file, _, _ = md.leaves(json.loads((HISTORY_20261023 / "metrics" / name).read_text()))
        numeric[name] = {md.render_path(p) for p in leaves_of_file}
    assert "fit.final_parameters.gamma_s" in numeric["calibration.json"]
    assert "flat_bs.skew_effect.attribution_of_the_coupon_difference.redemption_timing.coupon_bp" in numeric["pricing.json"]
    assert {"seeds.speed_paths", "speed.mc_matched_paths"} <= numeric["surrogate.json"]
    assert not any(p.endswith(("_cpu_s", "_mps_s")) or "load_average" in p for p in numeric["surrogate.json"])


def test_the_committed_archive_against_itself_has_no_change():
    if not (HISTORY_20261023 / "metrics").is_dir():
        pytest.skip("results/history/20261023 is not in this checkout")
    d = md.diff_folders(HISTORY_20261023, HISTORY_20261023 / "metrics")
    assert d.n_changes == 0 and d.n_compared > 10_000 and d.n_excluded > 0, d.summary()
    assert diff_metrics.main([str(HISTORY_20261023 / "metrics"), str(HISTORY_20261023 / "metrics")]) == diff_metrics.EXIT_SAME


def test_identical_folders_differing_only_in_durations_and_provenance_have_no_change(tmp_path):
    a = write_metrics(tmp_path / "a", BASE)
    other = json.loads(json.dumps(BASE))
    other["pricing.json"]["mc"]["runtime_seconds"] = 999.0
    other["pricing.json"]["provenance"] = {"generated_at": "2026-10-30T08:00:00+00:00", "git_commit": None, "versions": {"numpy": "9"}}
    other["risk.json"]["timings_seconds"]["total"] = 1.0
    b = write_metrics(tmp_path / "b", other)
    d = md.diff_folders(a, b)
    assert d.n_changes == 0 and d.n_compared == 11 and d.n_excluded == 4, d.summary()


def test_changes_carry_the_z_of_their_standard_errors(tmp_path):
    a = write_metrics(tmp_path / "a", BASE)
    other = json.loads(json.dumps(BASE))
    other["pricing.json"]["mc"]["coupon_solved"] = 0.0703  # 3 bp, stderr 1 bp on each side: z = 3 / sqrt(2)
    other["pricing.json"]["grid"][1]["coupon"] = 0.0701  # stderr 2 bp on both sides: z = 1 / sqrt(8)
    other["pricing.json"]["rows"][0]["delta_vs_base_bp"] = 13.0  # paired se 0.5 bp: z = 1 / sqrt(0.5)
    other["risk.json"]["spot"] = 6100.0  # no stderr, no z
    b = write_metrics(tmp_path / "b", other)
    d = md.diff_folders(a, b)
    by_path = {(c.file, c.path): c for c in d.changed}
    assert set(by_path) == {
        ("pricing.json", "mc.coupon_solved"),
        ("pricing.json", "grid[1].coupon"),
        ("pricing.json", "rows[0].delta_vs_base_bp"),
        ("risk.json", "spot"),
    }
    assert by_path[("pricing.json", "mc.coupon_solved")].z == pytest.approx(3.0 / math.sqrt(2.0))
    assert by_path[("pricing.json", "grid[1].coupon")].z == pytest.approx(1.0 / math.sqrt(8.0))
    assert by_path[("pricing.json", "rows[0].delta_vs_base_bp")].z == pytest.approx(1.0 / math.sqrt(0.5))
    spot = by_path[("risk.json", "spot")]
    assert spot.z is None and spot.delta == pytest.approx(31.78) and spot.relative == pytest.approx(31.78 / 6068.22)
    assert d.n_significant == 1 and d.ranked()[0].path == "mc.coupon_solved"
    assert d.per_file()["pricing.json"] == {"changed": 3, "with_stderr": 3, "abs_z_above_2": 1, "max_abs_z": pytest.approx(3.0 / math.sqrt(2.0))}
    assert md.diff_folders(a, b, rel_tol=0.1, files=["pricing.json"]).changed == []


def test_added_removed_and_type_changes_are_grouped_and_counted(tmp_path):
    a = write_metrics(tmp_path / "a", BASE)
    other = json.loads(json.dumps(BASE))
    del other["pricing.json"]["grid"][1]
    other["pricing.json"]["issuer"] = {"spread_bp": 40.0, "rows": [{"x": 1.0}, {"x": 2.0}]}
    other["pricing.json"]["mc"]["n_paths"] = None  # a missing source is a type change
    del other["risk.json"]
    other["pde.json"] = {"coupon": 0.07}
    b = write_metrics(tmp_path / "b", other)
    d = md.diff_folders(a, b)
    assert d.removed == {"pricing.json": {"grid[1]": ["coupon", "stderr"]}}
    assert d.added == {"pricing.json": {"issuer": ["spread_bp"], "issuer.rows[0]": ["x"], "issuer.rows[1]": ["x"]}}
    assert [(t.path, t.a, t.b) for t in d.type_changed] == [("mc.n_paths", 4_000_000, None)]
    assert d.files_added == ["pde.json"] and d.files_removed == ["risk.json"]
    assert d.n_changes == 2 + 3 + 1 + 2 and d.changed == []
    out = d.to_dict()
    json.dumps(out, allow_nan=False)
    assert out["summary"]["n_changes"] == 8 and out["excluded"]["provenance_block"] == "provenance"


def test_nan_equals_nan_and_infinities_serialise(tmp_path):
    a = write_metrics(tmp_path / "a", {"x.json": {"v": float("nan"), "w": 1.0}})
    b = write_metrics(tmp_path / "b", {"x.json": {"v": float("nan"), "w": float("inf")}})
    d = md.diff_folders(a, b)
    assert [c.path for c in d.changed] == ["w"]
    json.dumps(d.to_dict(), allow_nan=False)


def test_the_cli_exit_codes_and_json_output(tmp_path, capsys):
    a = write_metrics(tmp_path / "a" / "metrics", BASE)
    other = json.loads(json.dumps(BASE))
    other["pricing.json"]["mc"]["coupon_solved"] = 0.0703
    b = write_metrics(tmp_path / "b" / "metrics", other)
    assert diff_metrics.main([str(a), str(a)]) == diff_metrics.EXIT_SAME
    out_json = tmp_path / "diff.json"
    assert diff_metrics.main([str(tmp_path / "a"), str(tmp_path / "b"), "--json", str(out_json)]) == diff_metrics.EXIT_CHANGED
    text = capsys.readouterr().out
    assert "pricing.json:mc.coupon_solved: 0.07 -> 0.0703" in text and "z +2.12" in text
    assert json.loads(out_json.read_text())["summary"]["n_changed"] == 1
    assert diff_metrics.main([str(a / "pricing.json"), str(b / "pricing.json")]) == diff_metrics.EXIT_CHANGED
    assert diff_metrics.main([str(a), str(tmp_path / "missing")]) == diff_metrics.EXIT_UNREADABLE
    (b / "risk.json").write_text("{truncated")
    assert diff_metrics.main([str(a), str(b)]) == diff_metrics.EXIT_UNREADABLE


# Provenance
@pytest.fixture
def metrics_folder(tmp_path, monkeypatch) -> Path:
    folder = tmp_path / "metrics"
    monkeypatch.setattr(results, "METRICS", folder)
    return folder


def test_save_metrics_adds_a_provenance_block_and_leaves_the_data_alone(metrics_folder):
    data = {"valuation_date": "2026-10-23", "x": 1.5}
    path = results.save_metrics("unit", data, inputs={"market": "f" * 64})
    assert data == {"valuation_date": "2026-10-23", "x": 1.5}
    saved = json.loads(path.read_text())
    p = saved.pop("provenance")
    assert saved == data
    assert set(p) == {"generated_at", "git_commit", "code_dirty", "uv_lock_sha256", "versions", "inputs"}
    assert p["generated_at"].endswith("+00:00") and p["inputs"] == {"market": "f" * 64}
    assert set(p["versions"]) == {"python", "numpy", "scipy", "torch"} and p["versions"]["numpy"]
    if (REPO / "uv.lock").exists():
        assert p["uv_lock_sha256"] == results.file_sha256(REPO / "uv.lock") and len(p["uv_lock_sha256"]) == 64
    assert p["git_commit"] is None or len(p["git_commit"]) == 40
    assert p["code_dirty"] in (True, False, None)


def test_provenance_without_git_writes_null_and_never_raises(metrics_folder, monkeypatch, tmp_path):
    assert results.code_state(tmp_path) == {"git_commit": None, "code_dirty": None}

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(results.subprocess, "run", no_git)
    saved = json.loads(results.save_metrics("unit", {"x": 1}).read_text())
    assert saved["provenance"]["git_commit"] is None and saved["provenance"]["code_dirty"] is None and saved["x"] == 1

    def slow_git(*args, **kwargs):
        raise subprocess.TimeoutExpired("git", results.GIT_TIMEOUT_S)

    monkeypatch.setattr(results.subprocess, "run", slow_git)
    assert results.provenance()["git_commit"] is None


@pytest.fixture
def clone(tmp_path) -> Path:
    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("needs git and this repository's .git (absent in a copy of the tree, e.g. the refresh rehearsal)")
    dest = tmp_path / "clone"
    proc = subprocess.run(["git", "clone", "--quiet", "--no-hardlinks", str(REPO), str(dest)], capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        pytest.skip(f"git clone of the repository failed: {proc.stderr.strip()[:200]}")
    return dest


def test_code_dirty_follows_the_code_and_ignores_the_data(clone):
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=clone, capture_output=True, text=True, check=True).stdout.strip()
    assert results.code_state(clone) == {"git_commit": head, "code_dirty": False}
    for rel in ("data/processed/sx5e_history.csv", "results/metrics/pricing.json", "docs/note.md"):
        path = clone / rel
        if path.exists():
            path.write_text(path.read_text() + "\n")
    (clone / "results" / "metrics" / "new_section.json").write_text("{}\n")
    assert results.code_state(clone) == {"git_commit": head, "code_dirty": False}
    (clone / "src" / "autocall" / "untracked_module.py").write_text("X = 1\n")
    assert results.code_state(clone)["code_dirty"] is True
    (clone / "src" / "autocall" / "untracked_module.py").unlink()
    assert results.code_state(clone)["code_dirty"] is False
    lock = clone / "uv.lock"
    if lock.exists():
        lock.write_text(lock.read_text() + "\n")
        assert results.code_state(clone)["code_dirty"] is True
