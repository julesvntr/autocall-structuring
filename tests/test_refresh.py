"""Refresh orchestrator (scripts/refresh.py) and health check (scripts/health_check.py) on fakes.

Synthetic inputs only, no network. Fetch, build and check steps are replaced by fakes passed to `refresh.run(ctx, impls=...)`;
calibrate, docs and publish run on a temporary repository layout. Analysis scripts are fakes run as subprocesses where needed.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from autocall import refresh_contract, runlock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import health_check  # noqa: E402
import refresh  # noqa: E402
from refresh import Context, RefreshError  # noqa: E402

TODAY = date(2026, 10, 26)
VD = date(2026, 10, 23)
YEARS = refresh.YEARS


@pytest.fixture(autouse=True)
def no_machine_backup_or_ping(monkeypatch):
    """AUTOCALL_BACKUP_DIR and AUTOCALL_PING_URL describe the machine: a shell that sets them (an unplugged backup disk) must not change a verdict."""
    monkeypatch.delenv("AUTOCALL_BACKUP_DIR", raising=False)
    monkeypatch.delenv("AUTOCALL_PING_URL", raising=False)


# Synthetic metrics and a temporary repository
def calibration_metrics(vd: date = VD, rmse: float = 0.14, atm_5y: float = 0.1775, arbitrage: bool = True) -> dict:
    return {
        "valuation_date": vd.isoformat(),
        "spot": 6000.0,
        "fit": {"final_model": "svi_theta", "final_rmse_vol_points_unweighted": rmse},
        "arbitrage": {
            "spec_grid": {"svi_theta": {"passed": arbitrage}, "ssvi": {"passed": True}},
            "final_wide_grid": {"passed": arbitrage},
            "final_far_grid_k_-10_10": {"passed": True},
        },
        "zero_rate_by_year": {y: 0.03 + 0.001 * i for i, y in enumerate(YEARS)},
        "div_yield_by_year": {y: 0.025 for y in YEARS},
        "atm_fwd_vol_by_year": {**{y: 0.177 for y in YEARS}, "5y": atm_5y},
        "skew_90_110_vol_points": {"1y": 4.9, "5y": 2.2},
    }


def pricing_metrics(vd: date = VD, coupon: float = 0.0671) -> dict:
    return {
        "valuation_date": vd.isoformat(),
        "coupon_solved": coupon,
        "coupon_solved_stderr": 7e-5,
        "coupon_quoted": 0.067,
        "decomposition": {"expected_life_years": {"value": 2.17}, "maturity": {"p_capital_loss": {"value": 0.096}}},
    }


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


def digest(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


# One placeholder per staged metrics file the tests change, plus one template assertion.
README_TEMPLATE = (
    "<!-- target: README.md -->\n"
    "# Fake README\n"
    "Coupon {{pricing:coupon_quoted|pct:2}} p.a., snapshot of {{calibration:valuation_date|date:long}}.\n"
    "<!-- assert calibration:arbitrage.final_wide_grid.passed == true -->\n"
)


def write_template(repo: Path, name: str, text: str) -> None:
    path = repo / "docs" / "templates" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def readme(repo: Path) -> str:
    return (repo / "README.md").read_text(encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Calibrated snapshot of VD, live metrics and figures, no history, the renderer and an unrendered README template."""
    processed, metrics, figures = tmp_path / "data" / "processed", tmp_path / "results" / "metrics", tmp_path / "results" / "figures"
    write_json(processed / "market_20261023.json", {"valuation_date": VD.isoformat(), "schema_version": 1})
    write_json(processed / "market_latest.json", {"valuation_date": VD.isoformat(), "file": "market_20261023.json"})
    write_json(metrics / "calibration.json", calibration_metrics())
    write_json(metrics / "pricing.json", pricing_metrics())
    write_json(metrics / "engine.json", {"generated_by": "bench"})
    figures.mkdir(parents=True)
    (figures / "calib_smiles.png").write_bytes(b"\x89PNG fake")
    (tmp_path / "data" / "raw" / "eurex" / "20261023").mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    for name in refresh.ANALYSIS_SCRIPTS:
        (tmp_path / "scripts" / name).write_text("raise SystemExit('fake analysis script: never run by the tests')\n")
    shutil.copy2(ROOT / "scripts" / refresh.RENDERER, tmp_path / "scripts" / refresh.RENDERER)
    write_template(tmp_path, "README.md.tmpl", README_TEMPLATE)
    return tmp_path


def make_ctx(repo: Path, **kw) -> Context:
    defaults = dict(
        root=repo,
        results=repo / "results",
        processed=repo / "data" / "processed",
        raw=repo / "data" / "raw",
        python=sys.executable,
        today=TODAY,
        date=VD,
        skip_fetch=True,
        skip_analyses=True,
        skip_tests=True,
        argv=["--test"],
    )
    defaults.update(kw)
    return Context(**defaults)


def ok_step(name: str):
    def impl(ctx: Context) -> dict:
        if name == "fetch":
            ctx.sources = {s: {"status": "ok", "detail": "fake"} for s in refresh.SOURCES}
        return {"fake": name}

    return impl


FAKES = {"fetch": ok_step("fetch"), "build": ok_step("build"), "health": ok_step("health")}


def step_status(status: dict) -> dict[str, str]:
    return {s["name"]: s["status"] for s in status["steps"]}


def test_passing_run_archives_metrics_and_appends_one_timeseries_row(repo):
    ctx = make_ctx(repo, skip_fetch=False)
    status = refresh.run(ctx, FAKES)
    assert status["status"] == "ok" and status["reason"] is None and status["valuation_date"] == VD.isoformat()
    assert step_status(status) == {"fetch": "ok", "build": "ok", "health": "ok", "calibrate": "skipped", "analyses": "skipped", "checks": "ok", "docs": "ok", "publish": "ok"}
    assert readme(repo).splitlines()[1:] == ["# Fake README", "Coupon 6.70% p.a., snapshot of 23 October 2026."]
    publish = next(s for s in status["steps"] if s["name"] == "publish")["summary"]
    assert publish["docs"] == {"README.md": "written"} and "note_docx" not in publish
    hist = repo / "results" / "history" / "20261023"
    assert digest(hist / "metrics") == digest(repo / "results" / "metrics")
    assert not (hist / "figures").exists()  # no PNG copies in the history, a manifest of the figures instead
    manifest = json.loads((hist / refresh.FIGURES_MANIFEST).read_text())
    png = (repo / "results" / "figures" / "calib_smiles.png").read_bytes()
    assert manifest["files"] == [{"name": "calib_smiles.png", "sha256": hashlib.sha256(png).hexdigest(), "size_bytes": len(png)}]
    archived = json.loads((hist / "archived.json").read_text())
    assert archived["files"] == {"metrics": 3, "figures_in_manifest": 1} and archived["sources"]["eurex"]["status"] == "ok"
    assert archived["layout"] == list(refresh.HISTORY_LAYOUT) and refresh.history_complete(hist)
    ts = pd.read_csv(repo / "results" / "timeseries.csv", dtype=str)
    assert list(ts.columns) == list(refresh.TIMESERIES_COLUMNS) and len(ts) == 1
    r = ts.iloc[0]
    assert r["valuation_date"] == VD.isoformat() and float(r["coupon_solved"]) == 0.0671 and float(r["atm_fwd_vol_5y"]) == 0.1775
    assert r["arbitrage_passed"] == "True" and r["source_eurex"] == "ok" and float(r["spot"]) == 6000.0
    written = json.loads((repo / "results" / "refresh_status.json").read_text())
    assert written["status"] == "ok" and written["checks"]["post"]["calibration_rmse"]["passed"] is True
    assert written["checks"]["post"]["coupon_drift"]["detail"] == "no previous timeseries row"
    assert written["docs"]["status"] == "ok" and written["docs"]["written"] == {"README.md": "written"}
    assert not list((repo / "results").glob(".refresh-*"))


def test_failing_analysis_leaves_live_results_untouched_and_writes_failed_status(repo):
    before = digest(repo / "results" / "metrics")

    def broken_analyses(ctx: Context) -> dict:
        assert ctx.staging is not None and ctx.staging.exists()
        write_json(ctx.staging / "metrics" / "pricing.json", pricing_metrics(coupon=0.5))
        ctx.produced.add("analyses")
        raise RefreshError("run_pricing: exit code 1")

    status = refresh.run(make_ctx(repo, skip_analyses=False), {**FAKES, "analyses": broken_analyses})
    assert status["status"] == "failed" and status["reason"] == "analyses: run_pricing: exit code 1"
    assert step_status(status) == {"fetch": "ok", "build": "ok", "health": "ok", "calibrate": "skipped", "analyses": "failed"}
    assert digest(repo / "results" / "metrics") == before and not (repo / "README.md").exists()
    assert not (repo / "results" / "history").exists() and not (repo / "results" / "timeseries.csv").exists()
    assert not list((repo / "results").glob(".refresh-*"))
    written = json.loads((repo / "results" / "refresh_status.json").read_text())
    assert written["status"] == "failed" and "run_pricing" in written["reason"]


def test_failing_post_check_blocks_publication(repo):
    def bad_calibration(ctx: Context) -> dict:
        write_json(ctx.staging / "metrics" / "calibration.json", calibration_metrics(rmse=0.45))
        ctx.produced.add("calibrate")
        ctx.valuation_date = VD
        return {"fake": "calibrate"}

    status = refresh.run(make_ctx(repo), {**FAKES, "calibrate": bad_calibration})
    assert status["status"] == "failed" and status["reason"].startswith("checks: post-checks failed: calibration_rmse")
    live = json.loads((repo / "results" / "metrics" / "calibration.json").read_text())
    assert live["fit"]["final_rmse_vol_points_unweighted"] == 0.14  # the staged 0.45 never reached the live directory
    assert not (repo / "results" / "history").exists() and not (repo / "README.md").exists()


def test_publish_failure_after_the_checks_leaves_live_results_untouched(repo):
    """A schema the post-checks do not cover (no `decomposition`) fails publish before anything is moved."""
    before = digest(repo / "results" / "metrics")

    def analyses_without_decomposition(ctx: Context) -> dict:
        pricing = pricing_metrics()
        del pricing["decomposition"]
        write_json(ctx.staging / "metrics" / "pricing.json", pricing)
        ctx.produced.add("analyses")
        return {"fake": "analyses"}

    status = refresh.run(make_ctx(repo, skip_analyses=False), {**FAKES, "analyses": analyses_without_decomposition})
    assert status["status"] == "failed" and status["reason"].startswith("publish:") and "decomposition" in status["reason"]
    assert step_status(status)["docs"] == "ok"  # rendered in memory, never written: publish failed before the swap
    assert digest(repo / "results" / "metrics") == before and not (repo / "README.md").exists()
    assert not (repo / "results" / "history").exists() and not (repo / "results" / "timeseries.csv").exists()
    assert not (repo / "results" / "metrics.previous").exists() and not list((repo / "results").glob(".refresh-*"))


def test_unexpected_exception_is_a_failed_refresh_with_traceback(repo):
    def exploding(ctx: Context) -> dict:
        raise KeyError("coupon_solved")

    status = refresh.run(make_ctx(repo), {**FAKES, "build": exploding})
    assert status["status"] == "failed" and status["reason"] == "build: KeyError: 'coupon_solved'"
    assert "traceback" in status["steps"][-1] and "KeyError" in status["steps"][-1]["traceback"]


def test_second_run_on_the_same_date_is_up_to_date_and_re_archives_nothing(repo, capsys):
    first = refresh.run(make_ctx(repo), FAKES)
    assert first["status"] == "ok" and first["up_to_date"] is False
    hist = repo / "results" / "history" / "20261023"
    archived_before = (hist / "archived.json").read_text()
    ts_before = (repo / "results" / "timeseries.csv").read_text()
    capsys.readouterr()

    second = refresh.run(make_ctx(repo), FAKES)
    out = capsys.readouterr().out
    assert second["status"] == "ok" and second["up_to_date"] is True
    assert "up to date" in out
    assert step_status(second) == {"fetch": "ok", "build": "ok", "health": "ok", "calibrate": "skipped", "analyses": "skipped", "checks": "skipped", "docs": "skipped", "publish": "skipped"}
    assert (hist / "archived.json").read_text() == archived_before
    assert (repo / "results" / "timeseries.csv").read_text() == ts_before


def test_force_re_archives_and_replaces_the_row(repo):
    refresh.run(make_ctx(repo), FAKES)
    write_json(repo / "results" / "metrics" / "pricing.json", pricing_metrics(coupon=0.0680))
    status = refresh.run(make_ctx(repo, force=True), FAKES)
    assert status["status"] == "ok" and status["up_to_date"] is False
    ts = pd.read_csv(repo / "results" / "timeseries.csv", dtype=str)
    assert len(ts) == 1 and float(ts.iloc[0]["coupon_solved"]) == 0.0680
    hist = json.loads((repo / "results" / "history" / "20261023" / "metrics" / "pricing.json").read_text())
    assert hist["coupon_solved"] == 0.0680


def test_force_replaces_the_history_folder_whole_and_leaves_no_temporary_folder(repo):
    refresh.run(make_ctx(repo), FAKES)
    hist = repo / "results" / "history" / "20261023"
    stale = hist / "metrics" / "renamed_section.json"
    write_json(stale, {"left over": "from an earlier layout"})
    (repo / "results" / "metrics" / "engine.json").unlink()
    status = refresh.run(make_ctx(repo, force=True), FAKES)
    assert status["status"] == "ok"
    assert not stale.exists() and not (hist / "metrics" / "engine.json").exists()
    assert digest(hist / "metrics") == digest(repo / "results" / "metrics")
    assert json.loads((hist / "archived.json").read_text())["files"] == {"metrics": 2, "figures_in_manifest": 1}
    assert sorted(p.name for p in (repo / "results" / "history").iterdir()) == ["20261023"]


def test_new_date_appends_a_second_row_and_checks_drift_against_the_previous_one(repo):
    refresh.run(make_ctx(repo), FAKES)
    new_vd = date(2026, 10, 30)
    write_json(repo / "data" / "processed" / "market_20261030.json", {"valuation_date": new_vd.isoformat()})
    write_json(repo / "data" / "processed" / "market_latest.json", {"valuation_date": new_vd.isoformat(), "file": "market_20261030.json"})

    def fake_calibrate(ctx: Context) -> dict:
        ctx.valuation_date = new_vd
        write_json(ctx.staging / "metrics" / "calibration.json", calibration_metrics(new_vd, atm_5y=0.1800))
        ctx.produced.add("calibrate")
        return {"fake": "calibrate"}

    def fake_analyses(ctx: Context) -> dict:
        write_json(ctx.staging / "metrics" / "pricing.json", pricing_metrics(new_vd, coupon=0.0700))  # +29 bp, within 150 bp
        ctx.produced.add("analyses")
        return {"fake": "analyses"}

    status = refresh.run(make_ctx(repo, date=new_vd, skip_analyses=False), {**FAKES, "calibrate": fake_calibrate, "analyses": fake_analyses})
    assert status["status"] == "ok", status["reason"]
    drift = status["checks"]["post"]["coupon_drift"]
    assert drift["passed"] and drift["previous_valuation_date"] == VD.isoformat() and drift["difference_bp"] == pytest.approx(29.0)
    ts = pd.read_csv(repo / "results" / "timeseries.csv", dtype=str)
    assert ts["valuation_date"].tolist() == [VD.isoformat(), new_vd.isoformat()]
    assert json.loads((repo / "results" / "metrics" / "pricing.json").read_text())["coupon_solved"] == 0.0700
    assert (repo / "results" / "metrics" / "engine.json").exists()  # files not regenerated are carried over
    assert (repo / "results" / "history" / "20261030" / "metrics" / "pricing.json").exists()
    assert not (repo / "results" / "metrics.previous").exists()


def test_pointer_is_restored_when_a_later_step_fails(repo):
    pointer = repo / "data" / "processed" / "market_latest.json"
    before = pointer.read_bytes()

    def recalibrate(ctx: Context) -> dict:
        ctx.valuation_date = VD
        ctx.pointer_before = pointer.read_bytes()
        write_json(pointer, {"valuation_date": "2026-10-30", "file": "market_20261030.json"})
        ctx.produced.add("calibrate")
        return {"fake": "calibrate"}

    def failing_checks(ctx: Context) -> dict:
        raise RefreshError("tests red")

    status = refresh.run(make_ctx(repo), {**FAKES, "calibrate": recalibrate, "checks": failing_checks})
    assert status["status"] == "failed" and pointer.read_bytes() == before


def test_date_older_than_the_newest_snapshot_is_refused_before_anything_is_written(repo):
    """An older --date is refused before staging and without a status file, with or without --skip-analyses."""
    write_json(repo / "data" / "processed" / "market_20261030.json", {"valuation_date": "2026-10-30"})
    write_json(repo / "data" / "processed" / "market_latest.json", {"valuation_date": "2026-10-30", "file": "market_20261030.json"})
    before = {p.relative_to(repo): p.read_bytes() for p in repo.rglob("*") if p.is_file()}
    for skip in (False, True):
        status = refresh.run(make_ctx(repo, skip_analyses=skip), {**FAKES, "analyses": ok_step("analyses")})
        assert status["status"] == "failed" and status["refused"] and "older than the newest snapshot 2026-10-30" in status["reason"]
        assert "--skip-analyses" not in status["reason"]
    after = {p.relative_to(repo): p.read_bytes() for p in repo.rglob("*") if p.is_file()}
    assert after.pop(Path("results") / runlock.LOCK_NAME) == b""  # the run lock, created empty by the first run, never deleted
    assert after == before
    assert not (repo / "results" / "refresh_status.json").exists()


def test_older_date_refusal_names_a_newer_processed_file_the_pointer_does_not_name(repo):
    """A newer market_<date>.json left by an unpublished calibration refuses the date even when market_latest.json names --date."""
    write_json(repo / "data" / "processed" / "market_20261030.json", {"valuation_date": "2026-10-30"})
    reason = refresh.older_date_refusal(make_ctx(repo))
    assert reason is not None and "market_20261030.json exists while market_latest.json names 2026-10-23" in reason
    assert refresh.older_date_refusal(make_ctx(repo, date=date(2026, 10, 30))) is None


def test_only_runs_one_step_in_place_without_status_file(repo, capsys):
    status = refresh.run(make_ctx(repo, only="checks"))
    assert status["status"] == "ok" and step_status(status) == {"checks": "ok"}
    assert not (repo / "results" / "refresh_status.json").exists()
    assert "status file not written" in capsys.readouterr().out


def test_dry_run_prints_the_plan_and_writes_nothing(repo, capsys):
    before = {p.relative_to(repo): p.stat().st_mtime_ns for p in repo.rglob("*") if p.is_file()}
    status = refresh.run(make_ctx(repo, dry_run=True, skip_fetch=False, skip_analyses=False, skip_tests=False))
    out = capsys.readouterr().out
    assert status["status"] == "ok" and status["dry_run"] is True
    assert all(s["status"] == "planned" for s in status["steps"]) and [s["name"] for s in status["steps"]] == list(refresh.STEPS)
    for needle in ("fetch:", "network:", "calibrate:", "already calibrated: skip", "run_pricing.py", "RMSE < 0.3", "render_docs.py", "README.md.tmpl", "history/20261023", "dry run: nothing fetched, nothing written"):
        assert needle in out, needle
    after = {p.relative_to(repo): p.stat().st_mtime_ns for p in repo.rglob("*") if p.is_file()}
    assert after == before
    assert not (repo / "results" / "refresh_status.json").exists() and not list((repo / "results").glob(".refresh-*"))


def test_cli_exit_codes(repo, monkeypatch, capsys):
    """main() returns 0 for a dry run that writes nothing, 1 when a step fails."""
    monkeypatch.setattr(refresh, "ROOT", repo)
    monkeypatch.setattr(refresh, "RESULTS", repo / "results")
    monkeypatch.setattr(refresh, "DATA_PROCESSED", repo / "data" / "processed")
    monkeypatch.setattr(refresh, "DATA_RAW", repo / "data" / "raw")
    args = refresh.parse_args(["--dry-run", "--date", "2026-10-23", "--timeout-minutes", "5"])
    assert args.dry_run and args.date == VD and args.timeout_minutes == 5.0

    before = {p.relative_to(repo): p.stat().st_mtime_ns for p in repo.rglob("*") if p.is_file()}
    assert refresh.main(["--dry-run", "--skip-fetch", "--date", "2026-10-23"]) == 0
    assert "dry run: nothing fetched, nothing written" in capsys.readouterr().out
    assert {p.relative_to(repo): p.stat().st_mtime_ns for p in repo.rglob("*") if p.is_file()} == before

    (repo / "results" / "metrics" / "pricing.json").unlink()
    assert refresh.main(["--only", "checks", "--skip-tests", "--date", "2026-10-23"]) == 1
    assert "pricing.json" in capsys.readouterr().out
    assert not (repo / "results" / "refresh_status.json").exists()


# Docs step
def staged_pricing(coupon_quoted: float):
    """Fake analyses step: stages a pricing.json whose quoted coupon differs from the live one."""

    def analyses(ctx: Context) -> dict:
        write_json(ctx.staging / "metrics" / "pricing.json", {**pricing_metrics(), "coupon_quoted": coupon_quoted})
        ctx.produced.add("analyses")
        return {"fake": "analyses"}

    return analyses


def test_documents_are_rendered_from_the_staged_metrics(repo):
    (repo / "README.md").write_text("previous rendering\n")
    status = refresh.run(make_ctx(repo, skip_analyses=False), {**FAKES, "analyses": staged_pricing(0.068)})
    assert status["status"] == "ok", status["reason"]
    assert "Coupon 6.80% p.a." in readme(repo)  # the staged coupon, not the live 6.70%
    assert readme(repo).startswith("<!-- Generated by scripts/render_docs.py from docs/templates/README.md.tmpl")
    assert next(s for s in status["steps"] if s["name"] == "docs")["summary"] == {"rendered": ["README.md"], "changed": ["README.md"]}


def banner(shown: str, failed_on: date) -> str:
    return refresh.STALE_BANNER.format(shown=shown, failed_on=failed_on.isoformat())


FAILING_ASSERTION = "<!-- assert pricing:coupon_quoted|pct:2 == 6.70% -->\n"  # holds on the live metrics, not on the staged 6.80%


def test_a_failed_template_assertion_publishes_the_metrics_and_marks_the_documents_stale(repo):
    """A failing template assertion still publishes the metrics, the history and the timeseries row;
    the documents keep their text under a one-line stale banner."""
    write_template(repo, "README.md.tmpl", README_TEMPLATE + FAILING_ASSERTION)
    (repo / "README.md").write_text("previous rendering\n")
    status = refresh.run(make_ctx(repo, skip_analyses=False), {**FAKES, "analyses": staged_pricing(0.068)})
    assert status["status"] == "ok" and status["reason"] is None
    assert step_status(status)["docs"] == "stale" and step_status(status)["publish"] == "ok"
    assert json.loads((repo / "results" / "metrics" / "pricing.json").read_text())["coupon_quoted"] == 0.068
    assert refresh.history_complete(repo / "results" / "history" / "20261023")
    assert pd.read_csv(repo / "results" / "timeseries.csv", dtype=str)["valuation_date"].tolist() == [VD.isoformat()]
    # the banner names the live metrics' date from before the swap
    assert readme(repo) == banner("valuation date 2026-10-23", TODAY) + "\n\nprevious rendering\n"
    docs = status["docs"]
    assert docs["status"] == "stale" and docs["failed_on"] == TODAY.isoformat() and docs["written"] == {"README.md": "written"}
    assert docs["problems"] == ["docs/templates/README.md.tmpl:5: assertion failed: pricing:coupon_quoted|pct:2 renders '6.80%', expected '6.70%'"]
    assert docs["documents"]["README.md"] == {"banner": "added", "shows": "valuation date 2026-10-23"}
    assert docs["documents"]["docs/note.md"]["banner"].startswith("none") and not (repo / "docs" / "note.md").exists()
    written = json.loads((repo / "results" / "refresh_status.json").read_text())
    assert written["status"] == "ok" and written["docs"]["status"] == "stale" and written["docs"]["problems"] == docs["problems"]
    publish = next(s for s in status["steps"] if s["name"] == "publish")["summary"]
    assert "note_docx" not in publish
    assert not list((repo / "results").glob(".refresh-*"))


def test_a_stale_banner_is_replaced_not_stacked_and_a_successful_render_removes_it(repo):
    write_template(repo, "README.md.tmpl", README_TEMPLATE + FAILING_ASSERTION)
    (repo / "README.md").write_text("previous rendering\n")
    assert refresh.run(make_ctx(repo, skip_analyses=False), {**FAKES, "analyses": staged_pricing(0.068)})["docs"]["status"] == "stale"
    # a week later, same date, template still failing: one banner, the shown date kept, the failure date moved
    later = date(2026, 11, 2)
    status = refresh.run(make_ctx(repo, skip_analyses=False, force=True, today=later), {**FAKES, "analyses": staged_pricing(0.068)})
    assert status["status"] == "ok" and status["docs"]["status"] == "stale"
    assert readme(repo) == banner("valuation date 2026-10-23", later) + "\n\nprevious rendering\n"
    assert status["docs"]["documents"]["README.md"]["banner"].startswith("kept")
    write_template(repo, "README.md.tmpl", README_TEMPLATE)
    status = refresh.run(make_ctx(repo, skip_analyses=False, force=True, today=later), {**FAKES, "analyses": staged_pricing(0.068)})
    assert status["docs"]["status"] == "ok" and step_status(status)["docs"] == "ok"
    assert "Stale document" not in readme(repo) and "Coupon 6.80% p.a." in readme(repo)
    assert readme(repo).startswith("<!-- Generated by scripts/render_docs.py")


def test_an_up_to_date_run_still_reports_the_stale_documents(repo):
    """The banner stays on disk until a render succeeds: a run that renders nothing keeps saying so, with the problems."""
    write_template(repo, "README.md.tmpl", README_TEMPLATE + FAILING_ASSERTION)
    (repo / "README.md").write_text("previous rendering\n")
    first = refresh.run(make_ctx(repo, skip_analyses=False), {**FAKES, "analyses": staged_pricing(0.068)})
    second = refresh.run(make_ctx(repo), FAKES)
    assert second["status"] == "ok" and second["up_to_date"] is True and step_status(second)["docs"] == "skipped"
    docs = second["docs"]
    assert docs["status"] == "stale" and docs["problems"] == first["docs"]["problems"] and docs["failed_on"] == TODAY.isoformat()
    assert docs["documents"] == {"README.md": {"banner": "kept from an earlier refresh", "shows": "valuation date 2026-10-23"}}
    failed = refresh.run(make_ctx(repo, force=True), {**FAKES, "build": lambda ctx: (_ for _ in ()).throw(RefreshError("build broke"))})
    assert failed["status"] == "failed" and failed["docs"]["status"] == "stale"


def test_a_run_without_stale_documents_reports_them_unchanged_when_it_writes_none(repo):
    refresh.run(make_ctx(repo), FAKES)
    second = refresh.run(make_ctx(repo), FAKES)
    assert second["up_to_date"] is True and second["docs"] == {"status": "unchanged", "detail": "no document was written in this run"}


def test_a_missing_metrics_key_in_any_template_creates_no_document_and_publishes_the_metrics(repo):
    write_template(repo, "term_sheet.md.tmpl", "<!-- target: docs/term_sheet.md -->\nSurrogate {{surrogate:speedup|num:0}} times faster\n")
    status = refresh.run(make_ctx(repo), FAKES)
    assert status["status"] == "ok" and status["docs"]["status"] == "stale"
    assert any("docs/templates/term_sheet.md.tmpl:2" in p and "surrogate.json not found" in p for p in status["docs"]["problems"])
    assert not (repo / "README.md").exists() and not (repo / "docs" / "term_sheet.md").exists()
    assert status["docs"]["written"] == {} and refresh.history_complete(repo / "results" / "history" / "20261023")


def test_a_missing_renderer_fails_the_refresh(repo):
    (repo / "scripts" / refresh.RENDERER).unlink()
    before = digest(repo / "results" / "metrics")
    status = refresh.run(make_ctx(repo), FAKES)
    assert status["status"] == "failed" and status["reason"].startswith("docs:") and "render_docs.py not found" in status["reason"]
    assert digest(repo / "results" / "metrics") == before and not (repo / "results" / "history").exists()


def test_only_docs_with_a_render_error_fails_in_place(repo):
    write_template(repo, "README.md.tmpl", README_TEMPLATE + "<!-- assert pricing:coupon_quoted|pct:2 == 6.80% -->\n")
    (repo / "README.md").write_text("previous rendering\n")
    status = refresh.run(make_ctx(repo, only="docs"))
    assert status["status"] == "failed" and status["reason"].startswith("docs: render_docs: 1 problem(s)")
    assert readme(repo) == "previous rendering\n"


@pytest.mark.parametrize("text", ["previous rendering\n", "# Title\n\nBody\n", "", "> a quote that is not the banner\n"])
def test_stale_banner_helpers_round_trip(text):
    new, shown, had = refresh.with_stale_banner(text, "2026-10-23", TODAY)
    assert not had and shown == "valuation date 2026-10-23" and new.splitlines()[0] == banner(shown, TODAY)
    assert refresh.split_stale_banner(new) == (shown, text)
    again, shown2, had2 = refresh.with_stale_banner(new, "2026-10-30", date(2026, 11, 2))
    assert had2 and shown2 == shown and refresh.split_stale_banner(again) == (shown, text) and again.count("Stale document") == 1
    assert refresh.with_stale_banner(text, None, TODAY)[1] == "an earlier valuation date"
    assert re.search(r"\d", banner("valuation date 2026-10-23", TODAY).replace("2026-10-23", "").replace(TODAY.isoformat(), "")) is None


# The English banner, which every document other than the French sheet keeps.
ENGLISH_ONLY_BANNER_RE = re.compile(
    r"^> \*\*Stale document:\*\* it still shows the metrics of (?P<shown>.+?) because rendering it failed on (?P<failed_on>\d{4}-\d{2}-\d{2}); see results/refresh_status\.json \(docs\)\.$"
)
FICHE = "docs/fiche_produit.md"


def test_the_french_product_sheet_gets_a_french_stale_banner_and_the_english_one_is_unchanged():
    """RENDERED_DOCS_FR (the French retail sheet) get STALE_BANNER_FR; every other document keeps STALE_BANNER byte for byte,
    and STALE_BANNER_RE reads both."""
    assert set(refresh.RENDERED_DOCS_FR) <= set(refresh.RENDERED_DOCS) and FICHE in refresh.RENDERED_DOCS_FR
    new, shown, had = refresh.with_stale_banner("Texte\n", "2026-10-23", TODAY, FICHE)
    assert not had and shown == "la date de valorisation 2026-10-23" and refresh.split_stale_banner(new) == (shown, "Texte\n")
    assert new.splitlines()[0] == (
        "> **Document périmé :** il présente encore les métriques arrêtées à la date de valorisation 2026-10-23, car son rendu a échoué le "
        "2026-10-26 ; voir results/refresh_status.json (docs)."
    )
    m = refresh.STALE_BANNER_RE.match(new.splitlines()[0])
    assert m and m.group("fr") and (m.group("shown"), m.group("failed_on")) == (shown, TODAY.isoformat())
    assert refresh.with_stale_banner("Texte\n", None, TODAY, FICHE)[1] == "une date de valorisation antérieure"
    again, shown2, had2 = refresh.with_stale_banner(new, "2026-10-30", date(2026, 11, 2), FICHE)
    assert had2 and shown2 == shown and again.count("Document périmé") == 1 and refresh.split_stale_banner(again) == (shown, "Texte\n")
    # an English banner already on the sheet becomes French and keeps its date
    kept, shown3, had3 = refresh.with_stale_banner(banner("valuation date 2026-10-16", TODAY) + "\n\nTexte\n", "2026-10-23", date(2026, 11, 2), FICHE)
    assert had3 and shown3 == "la date de valorisation 2026-10-16" and kept.startswith("> **Document périmé :**") and "Stale document" not in kept
    # every other document: the English banner, whatever the target argument
    for target in (None, "README.md", "docs/note.md"):
        assert refresh.with_stale_banner("Texte\n", "2026-10-23", TODAY, target)[0] == banner("valuation date 2026-10-23", TODAY) + "\n\nTexte\n"
    lines = [banner(s, TODAY) for s in ("valuation date 2026-10-23", "an earlier valuation date", "x because y")]
    lines += ["> a quote that is not the banner", banner("valuation date 2026-10-23", TODAY).replace("; see", " ; voir"), new.splitlines()[0].replace(" ; voir", "; see")]
    for line in lines:
        a, b = ENGLISH_ONLY_BANNER_RE.match(line), refresh.STALE_BANNER_RE.match(line)
        assert (a is None) == (b is None), line
        assert a is None or ((a.group("shown"), a.group("failed_on")) == (b.group("shown"), b.group("failed_on")) and b.group("fr") is None), line


def test_a_stale_render_bannered_in_french_on_the_product_sheet_and_in_english_on_the_readme(repo):
    write_template(repo, "README.md.tmpl", README_TEMPLATE + FAILING_ASSERTION)
    write_template(repo, "fiche_produit.md.tmpl", f"<!-- target: {FICHE} -->\n# Fiche produit\nCoupon {{{{pricing:coupon_quoted|pct:2}}}} par an.\n")
    (repo / "README.md").write_text("previous rendering\n")
    (repo / FICHE).write_text("Fiche précédente\n", encoding="utf-8")
    status = refresh.run(make_ctx(repo, skip_analyses=False), {**FAKES, "analyses": staged_pricing(0.068)})
    assert status["status"] == "ok" and status["docs"]["status"] == "stale", status["reason"]
    assert readme(repo) == banner("valuation date 2026-10-23", TODAY) + "\n\nprevious rendering\n"
    fr = refresh.STALE_BANNER_FR.format(shown="la date de valorisation 2026-10-23", failed_on=TODAY.isoformat())
    assert (repo / FICHE).read_text(encoding="utf-8") == fr + "\n\nFiche précédente\n"
    # the status file stays in English (its readers print `shows` in English sentences); the banner on disk is French
    assert status["docs"]["documents"][FICHE] == {"banner": "added", "shows": "valuation date 2026-10-23"}
    assert refresh.stale_documents(repo) == {"README.md": "valuation date 2026-10-23", FICHE: "la date de valorisation 2026-10-23"}
    again = refresh.run(make_ctx(repo), FAKES)
    assert again["up_to_date"] is True and again["docs"]["documents"][FICHE] == {"banner": "kept from an earlier refresh", "shows": "valuation date 2026-10-23"}
    # health_check reads the banners on disk and prints `shown` in an English sentence: one date, in English, for both documents
    assert health_check.banners_on_disk(repo)[FICHE] == {"shown": "valuation date 2026-10-23", "failed_on": TODAY.isoformat()}
    row = health_check.docs_row(repo / "results", repo)
    assert not row["ok"] and row["warning"] and FICHE in row["detail"] and "still show the metrics of valuation date 2026-10-23 (rendering failed" in row["detail"]
    assert "la date de valorisation" not in row["detail"]


def test_a_template_target_outside_rendered_docs_fails_the_docs_step(repo):
    write_template(repo, "extra.md.tmpl", "<!-- target: docs/extra.md -->\nText\n")
    status = refresh.run(make_ctx(repo), FAKES)
    assert status["status"] == "failed" and "['docs/extra.md'] are not in RENDERED_DOCS" in status["reason"]
    assert not (repo / "README.md").exists() and not (repo / "docs" / "extra.md").exists()


def test_an_undeclared_target_fails_the_refresh_even_when_another_template_fails_to_render(repo):
    """The RENDERED_DOCS check reads the template headers before rendering: a render problem elsewhere cannot turn it into a stale banner."""
    write_template(repo, "README.md.tmpl", README_TEMPLATE + "<!-- assert pricing:coupon_quoted|pct:2 == 6.80% -->\n")
    write_template(repo, "extra.md.tmpl", "<!-- target: docs/extra.md -->\nText\n")
    (repo / "README.md").write_text("previous rendering\n")
    before = digest(repo / "results" / "metrics")
    status = refresh.run(make_ctx(repo), FAKES)
    assert status["status"] == "failed" and status["reason"].startswith("docs:") and "['docs/extra.md'] are not in RENDERED_DOCS" in status["reason"]
    assert readme(repo) == "previous rendering\n" and not (repo / "docs" / "extra.md").exists()
    assert digest(repo / "results" / "metrics") == before and not (repo / "results" / "history").exists()


def test_a_renderer_crash_publishes_the_metrics_and_marks_the_documents_stale(repo, monkeypatch):
    """An exception the renderer does not turn into a reported problem is a render failure like the others, recorded with its type."""
    real = refresh.load_renderer

    def crashing(ctx: Context):
        module = real(ctx)

        def render_all(root, metrics_dir):
            raise TypeError("unsupported operand type(s)")

        monkeypatch.setattr(module, "render_all", render_all)
        return module

    monkeypatch.setattr(refresh, "load_renderer", crashing)
    (repo / "README.md").write_text("previous rendering\n")
    status = refresh.run(make_ctx(repo), FAKES)
    assert status["status"] == "ok" and step_status(status)["docs"] == "stale" and refresh.history_complete(repo / "results" / "history" / "20261023")
    (problem,) = status["docs"]["problems"]
    assert problem.startswith("scripts/render_docs.py raised TypeError: unsupported operand type(s)")
    assert readme(repo) == banner("valuation date 2026-10-23", TODAY) + "\n\nprevious rendering\n"
    status = refresh.run(make_ctx(repo, only="docs"))  # in place, like make docs: a crash fails, the file is left as it is
    assert status["status"] == "failed" and "raised TypeError" in status["reason"] and readme(repo).startswith("> **Stale document:**")


def new_date_impls(vd: date, coupon: float, coupon_quoted: float) -> dict:
    """Fake fetch/build/health plus a calibration and analyses of a new valuation date `vd` (synthetic metrics)."""

    def calibrate(ctx: Context) -> dict:
        ctx.valuation_date = vd
        write_json(ctx.staging / "metrics" / "calibration.json", calibration_metrics(vd))
        ctx.produced.add("calibrate")
        return {"fake": "calibrate"}

    def analyses(ctx: Context) -> dict:
        write_json(ctx.staging / "metrics" / "pricing.json", {**pricing_metrics(vd, coupon=coupon), "coupon_quoted": coupon_quoted})
        ctx.produced.add("analyses")
        return {"fake": "analyses"}

    return {**FAKES, "calibrate": calibrate, "analyses": analyses}


def test_a_stale_banner_on_new_dates_names_the_metrics_its_text_was_rendered_from(repo):
    """Week 1 renders; weeks 2 and 3 break a template. The banner names week 1's date, the date of the text below it."""
    assert refresh.run(make_ctx(repo), FAKES)["docs"]["status"] == "ok"
    rendered = readme(repo)
    assert "Coupon 6.70% p.a., snapshot of 23 October 2026." in rendered
    write_template(repo, "README.md.tmpl", README_TEMPLATE + FAILING_ASSERTION)
    for vd, today in ((date(2026, 10, 30), date(2026, 11, 2)), (date(2026, 11, 6), date(2026, 11, 9))):
        write_json(repo / "data" / "processed" / f"market_{vd.strftime('%Y%m%d')}.json", {"valuation_date": vd.isoformat()})
        status = refresh.run(make_ctx(repo, date=vd, today=today, skip_analyses=False), new_date_impls(vd, coupon=0.0700, coupon_quoted=0.068))
        assert status["status"] == "ok" and status["valuation_date"] == vd.isoformat() and status["docs"]["status"] == "stale", status["reason"]
        assert json.loads((repo / "results" / "metrics" / "calibration.json").read_text())["valuation_date"] == vd.isoformat()
        assert refresh.history_complete(repo / "results" / "history" / vd.strftime("%Y%m%d"))
        assert readme(repo) == banner("valuation date 2026-10-23", today) + "\n\n" + rendered
        assert status["docs"]["documents"]["README.md"]["shows"] == "valuation date 2026-10-23"
    assert pd.read_csv(repo / "results" / "timeseries.csv", dtype=str)["valuation_date"].tolist() == ["2026-10-23", "2026-10-30", "2026-11-06"]


def test_a_changed_note_names_the_manual_docx_rebuild(repo):
    write_template(repo, "note.md.tmpl", "<!-- target: docs/note.md -->\nCoupon {{pricing:coupon_quoted|pct:2}}\n")
    publish = next(s for s in refresh.run(make_ctx(repo), FAKES)["steps"] if s["name"] == "publish")["summary"]
    assert publish["docs"] == {"README.md": "written", "docs/note.md": "written"} and publish["note_docx"] == refresh.NOTE_DOCX_HINT
    assert "make note" in refresh.NOTE_DOCX_HINT
    publish = next(s for s in refresh.run(make_ctx(repo, force=True), FAKES)["steps"] if s["name"] == "publish")["summary"]
    assert publish["docs"] == {"README.md": "unchanged", "docs/note.md": "unchanged"} and "note_docx" not in publish


def test_only_docs_renders_the_live_metrics_in_place(repo):
    status = refresh.run(make_ctx(repo, only="docs"))
    assert status["status"] == "ok" and step_status(status) == {"docs": "ok"}
    assert status["steps"][0]["summary"] == {"written": {"README.md": "written"}} and "Coupon 6.70% p.a." in readme(repo)
    assert not (repo / "results" / "refresh_status.json").exists()
    assert refresh.run(make_ctx(repo, only="docs"))["steps"][0]["summary"] == {"written": {"README.md": "unchanged"}}


def test_rendered_docs_match_the_repository_templates_and_the_workflow_commit_step():
    """RENDERED_DOCS is the list of the templates' targets, and the GitHub workflow commits every one of them."""
    import render_docs

    targets = {render_docs.HEADER_RE.match(t.read_text(encoding="utf-8").splitlines()[0]).group("target") for t in render_docs.find_templates(ROOT)}
    assert targets == set(refresh.RENDERED_DOCS)
    workflow = (ROOT / ".github" / "workflows" / "refresh.yml").read_text(encoding="utf-8")
    loop = re.search(r"for p in (.*?); do", workflow, re.DOTALL)
    assert loop is not None, "commit loop of the refresh workflow not found"
    assert set(refresh.RENDERED_DOCS) <= set(re.findall(r"[^\s\\\"]+", loop.group(1)))


def test_fast_tests_are_every_test_file_but_the_slow_ones(repo, monkeypatch):
    """SLOW_TESTS is empty (tests/test_app.py runs in the gate); the mechanism still excludes a listed file."""
    tests = repo / "tests"
    tests.mkdir()
    for name in ("test_a.py", "test_app.py", "test_new_module.py", "conftest.py"):
        (tests / name).write_text("")
    assert refresh.SLOW_TESTS == ()
    assert refresh.fast_tests(repo) == ["tests/test_a.py", "tests/test_app.py", "tests/test_new_module.py"]
    assert "tests/test_refresh.py" in refresh.fast_tests(ROOT) and "tests/test_app.py" in refresh.fast_tests(ROOT)
    monkeypatch.setattr(refresh, "SLOW_TESTS", ("tests/test_app.py",))
    assert refresh.fast_tests(repo) == ["tests/test_a.py", "tests/test_new_module.py"]


# Post-check rules
def prev(coupon: float, vol: float) -> dict:
    return {"valuation_date": "2026-10-16", "coupon_solved": str(coupon), "atm_fwd_vol_5y": str(vol)}


def test_post_checks_pass_on_clean_metrics_without_history():
    checks = refresh.post_checks(calibration_metrics(), pricing_metrics(), VD, None)
    assert {n for n, c in checks.items() if c["passed"]} == {"calibration_rmse", "arbitrage", "coupon_drift", "valuation_dates"}
    assert checks["calibration_rmse"]["value"] == 0.14 and checks["calibration_rmse"]["limit"] == 0.3


@pytest.mark.parametrize("rmse, expected", [(0.29, True), (0.3, False), (0.31, False)])
def test_rmse_limit_is_strict(rmse, expected):
    assert refresh.post_checks(calibration_metrics(rmse=rmse), pricing_metrics(), VD, None)["calibration_rmse"]["passed"] is expected


def test_arbitrage_requires_spec_and_wide_grids_of_the_final_model():
    cal = calibration_metrics()
    assert refresh.post_checks(cal, pricing_metrics(), VD, None)["arbitrage"]["passed"]
    cal["arbitrage"]["final_wide_grid"]["passed"] = False
    assert not refresh.post_checks(cal, pricing_metrics(), VD, None)["arbitrage"]["passed"]
    cal = calibration_metrics()
    cal["arbitrage"]["spec_grid"]["svi_theta"]["passed"] = False
    assert not refresh.post_checks(cal, pricing_metrics(), VD, None)["arbitrage"]["passed"]
    cal = calibration_metrics()
    cal["arbitrage"]["final_far_grid_k_-10_10"]["passed"] = False  # informational only
    assert refresh.post_checks(cal, pricing_metrics(), VD, None)["arbitrage"]["passed"]
    cal = calibration_metrics()
    del cal["arbitrage"]["spec_grid"]["svi_theta"]  # a missing grid never passes
    assert not refresh.post_checks(cal, pricing_metrics(), VD, None)["arbitrage"]["passed"]


@pytest.mark.parametrize(
    "coupon, prev_coupon, vol, prev_vol, expected",
    [
        (0.0671, 0.0660, 0.1775, 0.1750, True),  # +11 bp, vol +0.25 points
        (0.0821, 0.0671, 0.1775, 0.1775, True),  # exactly +150 bp
        (0.0822, 0.0671, 0.1775, 0.1775, False),  # +151 bp, vol unchanged: human review
        (0.0900, 0.0671, 0.2100, 0.1775, True),  # +229 bp but vol +3.25 points: explained
        (0.0900, 0.0671, 0.2075, 0.1775, False),  # +229 bp, vol +3.00 points: not more than 3, not explained
        (0.0500, 0.0671, 0.1400, 0.1775, True),  # -171 bp, vol -3.75 points: explained
    ],
)
def test_coupon_drift_rule(coupon, prev_coupon, vol, prev_vol, expected):
    checks = refresh.post_checks(calibration_metrics(atm_5y=vol), pricing_metrics(coupon=coupon), VD, prev(prev_coupon, prev_vol))
    c = checks["coupon_drift"]
    assert c["passed"] is expected
    assert c["difference_bp"] == pytest.approx(1e4 * (coupon - prev_coupon)) and c["atm_vol_5y_move_points"] == pytest.approx(100 * (vol - prev_vol))
    assert c["previous_valuation_date"] == "2026-10-16"


def test_missing_keys_fail_instead_of_defaulting():
    cal, pr = calibration_metrics(), pricing_metrics()
    del cal["fit"]["final_rmse_vol_points_unweighted"]
    del pr["coupon_solved"]
    checks = refresh.post_checks(cal, pr, VD, prev(0.067, 0.1775))
    assert not checks["calibration_rmse"]["passed"] and "missing" in checks["calibration_rmse"]["detail"]
    assert not checks["coupon_drift"]["passed"] and "missing" in checks["coupon_drift"]["detail"]
    checks = refresh.post_checks(calibration_metrics(), pricing_metrics(), VD, {"valuation_date": "2026-10-16"})
    assert not checks["coupon_drift"]["passed"]


def test_valuation_dates_must_all_match_the_refresh_date():
    others = {"validation": {"market": {"valuation_date": VD.isoformat()}}, "sensitivity": {"settings": {"valuation_date": VD.isoformat()}}, "risk": {"market": {"valuation_date": "2026-10-16"}}}
    checks = refresh.post_checks(calibration_metrics(), pricing_metrics(), VD, None, others)
    assert not checks["valuation_dates"]["passed"] and checks["valuation_dates"]["found"]["risk"] == "2026-10-16"
    others["risk"]["market"]["valuation_date"] = VD.isoformat()
    assert refresh.post_checks(calibration_metrics(), pricing_metrics(), VD, None, others)["valuation_dates"]["passed"]
    assert not refresh.post_checks(calibration_metrics(), pricing_metrics(), date(2026, 10, 30), None)["valuation_dates"]["passed"]


def test_valuation_dates_include_the_historical_terms_backtest():
    assert "backtest_historical_terms" in refresh.DATED_SECTIONS
    others = {"backtest_historical_terms": {"today": {"market_valuation_date": "2026-10-16"}}}
    checks = refresh.post_checks(calibration_metrics(), pricing_metrics(), VD, None, others)
    assert not checks["valuation_dates"]["passed"] and checks["valuation_dates"]["found"]["backtest_historical_terms"] == "2026-10-16"
    others["backtest_historical_terms"]["today"]["market_valuation_date"] = VD.isoformat()
    assert refresh.post_checks(calibration_metrics(), pricing_metrics(), VD, None, others)["valuation_dates"]["passed"]
    unavailable = {"backtest_historical_terms": {"today": {"market_valuation_date": None}}}  # no snapshot: never passes
    assert not refresh.post_checks(calibration_metrics(), pricing_metrics(), VD, None, unavailable)["valuation_dates"]["passed"]


# Analysis scripts
READ_PATTERNS = (r'load_metrics\("(\w+)"\)', r'read_metrics\("(\w+)"\)', r'load_json\("(\w+)\.json"\)', r'METRICS / "(\w+)\.json"')
STEM_NAMED_SCRIPTS = ("run_structuring.py", "run_pde.py", "run_market_history.py", "run_model_risk.py")
# Analysis script -> its metrics section.
AFTER_PRICING_SECTIONS = {
    "run_dividends.py": "dividends",
    "run_benchmark_terms.py": "benchmark",
    "run_client.py": "client",
    "run_priips.py": "priips",
    "run_inlife.py": "inlife",
    "run_hedging.py": "hedging",
}
# Worst runtimes in seconds on a 10-core M4 under heavy load. Each budget in ANALYSIS_TIMEOUT_S is at least twice these.
# Literals: never read from a regenerated metrics file.
BUDGET_FACTOR = 2.0
MEASURED_WORST_SECONDS = {
    "run_structuring.py": 64.0,
    "run_pde.py": 191.0,
    "run_market_history.py": 100.0,
    "run_model_risk.py": 2130.2,
    "run_dividends.py": 268.9,
    "run_benchmark_terms.py": 12.3,
    "run_client.py": 6.5,
    "run_priips.py": 8.6,
    "run_inlife.py": 179.0,
    "run_hedging.py": 242.0,
}
# Subprocesses bounded by --timeout-minutes only (no budget of their own), worst runtime in seconds: the earlier analyses
# under load, the pytest gate (1,409 s under heavy load) and calibrate (34 s, its only measurement).
MEASURED_WORST_DEFAULT_TIMEOUT_SECONDS = {
    "run_pricing.py": 229.6,
    "run_backtest.py": 10.5,
    "run_backtest_historical_terms.py": 107.1,
    "run_validation.py": 65.0,
    "run_sensitivity.py": 101.5,
    "run_risk.py": 496.0,
    "pytest gate": 1409.0,
    "calibrate": 34.4,
}
# Scripts registered by name and outputs only while being rewritten: their reads and figure names are not checked
# against their source.
REGISTERED_BY_NAME_ONLY: set[str] = set()


def metrics_producers() -> dict[str, str]:
    return {Path(o).stem: script for script, outs in refresh.ANALYSIS_OUTPUTS.items() for o in outs if o.startswith("metrics/")}


def test_analysis_scripts_run_after_the_scripts_whose_metrics_they_read():
    order = list(refresh.ANALYSIS_SCRIPTS)
    assert set(refresh.ANALYSIS_READS) == set(refresh.ANALYSIS_OUTPUTS) == set(order) and len(order) == len(set(order))
    assert "run_backtest_historical_terms.py" in order
    producers = metrics_producers()
    for script, reads in refresh.ANALYSIS_READS.items():
        for name in reads:
            if name in refresh.CALIBRATE_SECTIONS:
                continue  # written by the calibrate step, before every analysis
            before = order.index(producers[name]) < order.index(script)
            assert before != ((script, name) in refresh.ANALYSIS_CYCLES), (script, name)
    # the only documented exception: pricing reads backtest.json's coupon-independent end-of-life shares before it is
    # refreshed; the time-step comparison is written by run_validation.py, after run_pricing.py (no pricing <-> validation cycle)
    assert refresh.ANALYSIS_CYCLES == {("run_pricing.py", "backtest")}
    assert "validation" not in refresh.ANALYSIS_READS["run_pricing.py"] and "pricing" in refresh.ANALYSIS_READS["run_validation.py"]


def test_declared_reads_and_outputs_match_the_scripts_source():
    """A script that starts reading another metrics file must be re-ordered: this test names it."""
    for script in refresh.ANALYSIS_SCRIPTS:
        src = (ROOT / "scripts" / script).read_text()
        own = {Path(o).stem for o in refresh.ANALYSIS_OUTPUTS[script] if o.startswith("metrics/")}
        found = {m for pattern in READ_PATTERNS for m in re.findall(pattern, src)} - own
        if script not in REGISTERED_BY_NAME_ONLY:
            assert found == set(refresh.ANALYSIS_READS[script]), script
        for out in refresh.ANALYSIS_OUTPUTS[script]:
            if out.startswith("metrics/"):
                stem = Path(out).stem
                section = re.search(r'^SECTION = "(\w+)"', src, re.MULTILINE)  # run_market_history.py: save_metrics(SECTION, ...)
                assert f'save_metrics("{stem}"' in src or (section is not None and section.group(1) == stem and "save_metrics(SECTION" in src), (script, out)
            elif script not in REGISTERED_BY_NAME_ONLY:
                assert f'"{Path(out).name}"' in src, (script, out)


def test_structuring_pde_market_history_and_model_risk_are_registered_ordered_dated_and_bounded_in_time():
    """run_structuring.py, run_pde.py, run_market_history.py and run_model_risk.py run in every refresh."""
    order = list(refresh.ANALYSIS_SCRIPTS)
    for script in STEM_NAMED_SCRIPTS:
        stem = script.removeprefix("run_").removesuffix(".py")
        assert script in order and script in refresh.ANALYSIS_READS and f"metrics/{stem}.json" in refresh.ANALYSIS_OUTPUTS[script]
        assert stem in refresh.DATED_SECTIONS  # the post-check `valuation_dates` reads its top-level valuation_date
        assert 0 < refresh.ANALYSIS_TIMEOUT_S[script] < 240 * 60.0  # inside the deadline of both routes (launchd 240, GitHub 270)
    assert order.index("run_structuring.py") > order.index("run_sensitivity.py")
    assert order.index("run_pde.py") > max(order.index("run_risk.py"), order.index("run_validation.py"))
    assert refresh.ANALYSIS_READS["run_model_risk.py"] == () and order.index("run_model_risk.py") < order.index("run_hedging.py")
    assert refresh.ANALYSIS_READS["run_market_history.py"] == ("calibration",) and refresh.CALIBRATE_SECTIONS == ("calibration",)
    # a figure every one of them must write in a refresh
    assert "figures/pde_gamma_map.png" in refresh.ANALYSIS_OUTPUTS["run_pde.py"]
    assert "figures/market_history_coupon.png" in refresh.ANALYSIS_OUTPUTS["run_market_history.py"]


def test_the_analyses_that_follow_the_pricing_are_registered_ordered_dated_and_bounded_in_time():
    """These six scripts run in every refresh, each after the scripts whose metrics it reads."""
    order = list(refresh.ANALYSIS_SCRIPTS)
    for script, section in AFTER_PRICING_SECTIONS.items():
        assert script in order and script in refresh.ANALYSIS_READS and f"metrics/{section}.json" in refresh.ANALYSIS_OUTPUTS[script]
        assert any(o.startswith("figures/") for o in refresh.ANALYSIS_OUTPUTS[script]), script
        assert section in refresh.DATED_SECTIONS
        assert order.index(script) > order.index("run_pricing.py")  # every one of them quotes or values today's note
    after = {
        "run_hedging.py": ("run_pricing.py", "run_risk.py", "run_model_risk.py", "run_backtest_historical_terms.py"),
        "run_dividends.py": ("run_pricing.py", "run_sensitivity.py", "run_risk.py"),
        "run_client.py": ("run_pricing.py", "run_backtest.py"),
        "run_priips.py": ("run_pricing.py",),
        "run_benchmark_terms.py": ("run_pricing.py",),
        "run_inlife.py": ("run_pricing.py",),
    }
    for script, earlier in after.items():
        assert all(order.index(e) < order.index(script) for e in earlier), (script, earlier)
    assert set(refresh.ANALYSIS_READS["run_hedging.py"]) == {"pricing", "risk", "model_risk", "backtest_historical_terms"}
    assert order[-1] == "run_hedging.py"
    # the history figure is declared: a run without it fails instead of publishing the seeded figure of an earlier run
    assert "figures/hedging_history_pnl_vs_vol_gap.png" in refresh.ANALYSIS_OUTPUTS["run_hedging.py"]


def test_every_analysis_budget_is_at_least_twice_its_worst_measured_runtime():
    assert set(refresh.ANALYSIS_TIMEOUT_S) == set(MEASURED_WORST_SECONDS)
    for script, worst in MEASURED_WORST_SECONDS.items():
        assert refresh.ANALYSIS_TIMEOUT_S[script] >= BUDGET_FACTOR * worst, script
    assert refresh.MODEL_RISK_WORST_SECONDS >= MEASURED_WORST_SECONDS["run_model_risk.py"]
    # every analysis script is bounded either by its budget or by --timeout-minutes, and was measured
    assert set(refresh.ANALYSIS_SCRIPTS) <= set(MEASURED_WORST_SECONDS) | set(MEASURED_WORST_DEFAULT_TIMEOUT_SECONDS)
    assert not set(refresh.ANALYSIS_TIMEOUT_S) & set(MEASURED_WORST_DEFAULT_TIMEOUT_SECONDS)


def route_minutes(text: str, option: str) -> float | None:
    found = re.findall(rf"{re.escape(option)} (\d+(?:\.\d+)?)", text)
    return float(found[-1]) if found else None


def route_options(route: str) -> tuple[float, float]:
    """(--timeout-minutes, --deadline-minutes) of the refresh command of a route (comment lines skipped; a missing
    --timeout-minutes is the default of parse_args)."""
    text = (ROOT / route).read_text(encoding="utf-8")
    refresh_line = next(line for line in text.splitlines() if not line.lstrip().startswith("#") and "scripts/refresh.py" in line and "--deadline-minutes" in line)
    timeout_minutes = route_minutes(refresh_line, "--timeout-minutes") or refresh.parse_args([]).timeout_minutes
    deadline = route_minutes(refresh_line, "--deadline-minutes")
    assert deadline is not None, route
    return timeout_minutes, deadline


@pytest.mark.parametrize("route", ["ops/run_refresh.sh", ".github/workflows/refresh.yml"])
def test_the_model_risk_timeout_is_twice_its_worst_run_on_both_routes(route):
    """Effective timeout of run_model_risk.py on the launchd wrapper and the GitHub workflow: at least 2 x 2,130 s, the worst measured under load."""
    timeout_minutes, deadline = route_options(route)
    effective = refresh.effective_timeout_s(60.0 * timeout_minutes, "run_model_risk.py", deadline)
    assert effective >= BUDGET_FACTOR * 2130.2 and effective >= BUDGET_FACTOR * refresh.MODEL_RISK_WORST_SECONDS, (route, effective)
    for script in refresh.ANALYSIS_SCRIPTS:  # no script budget reaches the whole run's deadline
        assert refresh.script_timeout_s(60.0 * timeout_minutes, script) < 60.0 * deadline, (route, script)


@pytest.mark.parametrize("route", ["ops/run_refresh.sh", ".github/workflows/refresh.yml"])
def test_timeout_minutes_and_the_deadline_cover_twice_the_measured_runtimes_on_both_routes(route):
    """--timeout-minutes is at least twice the worst subprocess it bounds (the pytest gate, 1,409 s under load), and the deadline
    at least twice the sum of every worst measurement (about 5,660 s)."""
    timeout_minutes, deadline = route_options(route)
    assert 60.0 * timeout_minutes >= BUDGET_FACTOR * max(MEASURED_WORST_DEFAULT_TIMEOUT_SECONDS.values()), route
    total = sum(MEASURED_WORST_SECONDS.values()) + sum(MEASURED_WORST_DEFAULT_TIMEOUT_SECONDS.values())
    assert 60.0 * deadline >= BUDGET_FACTOR * total, (route, total)


@pytest.mark.skipif(os.environ.get(refresh.GATE_ENV) == "1", reason="wall-clock time read from a regenerated metrics file (gate)")
def test_the_model_risk_budget_covers_its_last_recorded_runtime():
    from autocall.results import METRICS

    path = METRICS / "model_risk.json"
    if not path.exists():
        pytest.skip("results/metrics/model_risk.json is not in this checkout")
    data = json.loads(path.read_text())
    times = [data.get("runtime_seconds"), (data.get("settings") or {}).get("first_run", {}).get("wall_seconds")]
    worst = max(float(t) for t in times if isinstance(t, (int, float)))
    assert refresh.ANALYSIS_TIMEOUT_S["run_model_risk.py"] >= BUDGET_FACTOR * worst, worst


@pytest.mark.parametrize("section", ["structuring", "pde", "market_history", "model_risk", *AFTER_PRICING_SECTIONS.values()])
def test_the_valuation_date_post_check_fails_on_any_stale_section(section):
    others = {section: {"valuation_date": VD.isoformat()}}
    assert refresh.post_checks(calibration_metrics(), pricing_metrics(), VD, None, others)["valuation_dates"]["passed"]
    others = {section: {"valuation_date": "2026-10-22"}}
    check = refresh.post_checks(calibration_metrics(), pricing_metrics(), VD, None, others)["valuation_dates"]
    assert not check["passed"] and section in check["detail"]


def test_provenance_stamps_are_not_business_dates_for_the_valuation_date_post_check():
    """benchmark.json records when the term sheets were retrieved and when each file was generated: the post-check reads the business date only."""
    stamped = {
        "valuation_date": VD.isoformat(),
        "generated_at": "2026-10-27T05:00:00+00:00",
        "provenance": {"generated_at": "2026-10-27T05:00:00+00:00"},
        "products": [{"retrieved_on": "2026-10-27"}],
        "retrieved_on": "2026-10-27",
    }
    others = {"benchmark": stamped, "client": {**stamped}, "priips": {**stamped}}
    assert refresh.post_checks(calibration_metrics(), pricing_metrics(), VD, None, others)["valuation_dates"]["passed"]
    check = refresh.post_checks(calibration_metrics(), pricing_metrics(), VD, None, {"benchmark": {**stamped, "valuation_date": "2026-10-27"}})["valuation_dates"]
    assert not check["passed"] and "benchmark" in check["detail"]


def test_a_script_budget_replaces_timeout_minutes_larger_or_smaller(repo, monkeypatch):
    """ANALYSIS_TIMEOUT_S applies to a script that has one, above or below --timeout-minutes; the deadline shortens both."""
    ctx = make_ctx(repo, timeout_s=60.0)
    seen: list[float] = []

    def fake_run(args, **kwargs):
        seen.append(kwargs["timeout"])
        return subprocess.CompletedProcess(args, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(refresh.subprocess, "run", fake_run)
    refresh.run_subprocess(ctx, ["x"], "larger", timeout_s=5400.0)
    refresh.run_subprocess(ctx, ["x"], "smaller", timeout_s=30.0)
    refresh.run_subprocess(ctx, ["x"], "default")
    assert seen == [5400.0, 30.0, 60.0]
    ctx.deadline, ctx.deadline_minutes = time.monotonic() + 1000.0, 20.0
    refresh.run_subprocess(ctx, ["x"], "deadline", timeout_s=5400.0)
    assert 900.0 < seen[-1] <= 1000.0  # what is left of --deadline-minutes
    assert refresh.script_timeout_s(2400.0, "run_model_risk.py") == 90 * 60.0 and refresh.script_timeout_s(2400.0, "run_pricing.py") == 2400.0
    assert refresh.effective_timeout_s(2400.0, "run_model_risk.py", 60.0) == 3600.0
    plan = refresh.step_analyses(make_ctx(repo, dry_run=True, skip_analyses=False, timeout_s=2400.0))
    assert plan["timeouts_minutes"]["run_model_risk.py"] == 90.0 and plan["timeouts_minutes"]["run_pricing.py"] == 40.0


def test_a_script_timeout_names_its_budget(repo):
    ctx = make_ctx(repo)
    with pytest.raises(RefreshError, match=r"timed out after 0 minutes \(ANALYSIS_TIMEOUT_S\)"):
        refresh.run_subprocess(ctx, [sys.executable, "-c", "import time; time.sleep(30)"], "slow", timeout_s=1.0)
    out = refresh.run_subprocess(ctx, [sys.executable, "-c", "print('quick')"], "quick", timeout_s=1e6)
    assert out["tail"].strip() == "quick"


FAKE_METRICS = {
    "pricing": pricing_metrics(),
    "backtest": {"generated_by": "fake"},
    "backtest_historical_terms": {"today": {"market_valuation_date": VD.isoformat()}},
    "validation": {"market": {"valuation_date": VD.isoformat()}},
    "sensitivity": {"settings": {"valuation_date": VD.isoformat()}},
    "risk": {"market": {"valuation_date": VD.isoformat()}},
    "structuring": {"valuation_date": VD.isoformat()},
    "pde": {"valuation_date": VD.isoformat()},
    "market_history": {"valuation_date": VD.isoformat()},
    "model_risk": {"valuation_date": VD.isoformat()},
    "dividends": {"valuation_date": VD.isoformat()},
    "benchmark": {"valuation_date": VD.isoformat(), "retrieved_on": "2026-10-27", "generated_at": "2026-10-27T05:00:00+00:00"},
    "client": {"valuation_date": VD.isoformat()},
    "priips": {"valuation_date": VD.isoformat()},
    "inlife": {"valuation_date": VD.isoformat(), "live_tracking": {"status": "unavailable", "reason": "fake"}},
    "hedging": {"valuation_date": VD.isoformat()},
}


def write_fake_analyses(repo: Path, skip: tuple[str, ...] = ()) -> None:
    """Analysis scripts that write their declared outputs into AUTOCALL_RESULTS_DIR, except those in `skip`."""
    for script, outputs in refresh.ANALYSIS_OUTPUTS.items():
        lines = ["import os", "from pathlib import Path", "base = Path(os.environ['AUTOCALL_RESULTS_DIR'])"]
        for out in outputs:
            if out in skip:
                continue
            lines.append(f"p = base / {out!r}; p.parent.mkdir(parents=True, exist_ok=True)")
            if out.startswith("metrics/"):
                lines.append(f"p.write_text({json.dumps(FAKE_METRICS[Path(out).stem])!r})")
            else:
                lines.append("p.write_bytes(b'fake output')")
        (repo / "scripts" / script).write_text("\n".join(lines) + "\n")


def test_analyses_run_in_order_and_their_outputs_are_staged_checked_and_published(repo):
    write_fake_analyses(repo)
    status = refresh.run(make_ctx(repo, skip_analyses=False), FAKES)
    assert status["status"] == "ok", status["reason"]
    analyses = next(s for s in status["steps"] if s["name"] == "analyses")
    assert list(analyses["summary"]) == list(refresh.ANALYSIS_SCRIPTS)
    assert "pricing_second_pass" not in status["checks"]
    assert list(status["checks"]["analyses_outputs"]) == list(refresh.ANALYSIS_SCRIPTS)
    hist = repo / "results" / "history" / "20261023"
    assert (repo / "results" / "metrics" / "backtest_historical_terms.json").exists()
    assert (hist / "metrics" / "backtest_historical_terms.json").exists()
    names = [f["name"] for f in json.loads((hist / refresh.FIGURES_MANIFEST).read_text())["files"]]
    assert [n for n in names if n.startswith("backtest_hist_")] == ["backtest_hist_coupon_series.png", "backtest_hist_coupon_vs_irr.png", "backtest_hist_irr_comparison.png"]
    assert not (hist / "figures").exists()
    assert status["checks"]["post"]["valuation_dates"]["found"]["backtest_historical_terms"] == VD.isoformat()
    for section in ("structuring", "pde", "market_history", "model_risk", *AFTER_PRICING_SECTIONS.values()):
        assert status["checks"]["post"]["valuation_dates"]["found"][section] == VD.isoformat()
        assert (hist / "metrics" / f"{section}.json").exists()
    assert {"hedging_history_pnl_vs_vol_gap.png", "inlife_price_path.png", "benchmark_margins.png", "priips_vev_runs.png"} <= set(names)


def inlife_live(strike: date = VD, coupon: float = 0.067, spot: float = 6068.22) -> dict:
    """inlife.json with an ok live block struck on `strike` at these terms (the fields run_inlife.py copies from the archive)."""
    mc = {"n_paths": 4000000, "steps_per_year": 252, "seed": 20261023, "antithetic": True}
    return {
        "valuation_date": VD.isoformat(),
        "live_tracking": {
            "status": "ok",
            "note": {"strike_date": strike.isoformat(), "coupon_rate": coupon, "strike_spot": spot, "coupon_source": f"results/history/{strike:%Y%m%d}/metrics/pricing.json: coupon_quoted"},
            "strike_date_check": {"mc_price_at_quoted": 0.98, "mc_stderr": 1e-4, "mc_settings": mc, "mc_source": f"results/history/{strike:%Y%m%d}/metrics/pricing.json"},
        },
    }


def pricing_with_quote(coupon_quoted: float = 0.067) -> dict:
    mc = {"n_paths": 4000000, "steps_per_year": 252, "seed": 20261023, "antithetic": True, "batch": 1}
    return {**pricing_metrics(), "coupon_quoted": coupon_quoted, "spot": 6068.22, "price_at_quoted": 0.98, "price_at_quoted_stderr": 1e-4, "mc": mc}


def test_the_inlife_strike_terms_must_be_those_the_run_publishes(tmp_path):
    """run_inlife.py reads the archived pricing.json of its strike date from outside the staging folder. When this run re-publishes
    that date, the quoted terms must be the staged ones, else the step fails naming the fields."""
    metrics = tmp_path / "metrics"
    write_json(metrics / "pricing.json", pricing_with_quote())
    write_json(metrics / "inlife.json", inlife_live())
    assert refresh.inlife_strike_terms_problem(metrics, VD) is None
    write_json(metrics / "pricing.json", pricing_with_quote(coupon_quoted=0.0675))  # the run re-quotes the strike date
    problem = refresh.inlife_strike_terms_problem(metrics, VD)
    assert problem is not None and "['coupon_quoted']" in problem and "results/history/20261023/metrics/pricing.json" in problem
    assert refresh.inlife_strike_terms_problem(metrics, NEW_VD) is None  # a later date: the strike-date archive is final
    write_json(metrics / "inlife.json", {"valuation_date": VD.isoformat(), "live_tracking": {"status": "unavailable", "reason": "no archive"}})
    assert refresh.inlife_strike_terms_problem(metrics, VD) is None  # quotes no term
    (metrics / "inlife.json").write_text("{not json")
    assert "unreadable" in refresh.inlife_strike_terms_problem(metrics, VD)


def test_a_refresh_fails_cleanly_when_inlife_quotes_terms_the_run_does_not_publish(repo):
    before = digest(repo / "results" / "metrics")
    FAKE_METRICS_BAD = {**FAKE_METRICS, "inlife": inlife_live(coupon=0.0672)}
    original = dict(FAKE_METRICS)
    FAKE_METRICS.update(FAKE_METRICS_BAD)
    try:
        write_fake_analyses(repo)
    finally:
        FAKE_METRICS.clear()
        FAKE_METRICS.update(original)
    status = refresh.run(make_ctx(repo, skip_analyses=False), FAKES)
    assert status["status"] == "failed" and status["reason"].startswith("analyses: run_inlife"), status["reason"]
    assert "coupon_quoted" in status["reason"]
    assert digest(repo / "results" / "metrics") == before and not (repo / "results" / "history").exists()


def test_a_script_that_exits_zero_without_its_outputs_fails_the_refresh(repo):
    before = digest(repo / "results" / "metrics")
    write_fake_analyses(repo, skip=("figures/backtest_hist_coupon_series.png",))
    status = refresh.run(make_ctx(repo, skip_analyses=False), FAKES)
    assert status["status"] == "failed" and status["reason"].startswith("analyses: run_backtest_historical_terms")
    assert "figures/backtest_hist_coupon_series.png" in status["reason"]
    assert digest(repo / "results" / "metrics") == before and not (repo / "results" / "history").exists()
    assert not list((repo / "results").glob(".refresh-*"))


def test_missing_outputs_ignores_files_older_than_the_script(tmp_path):
    import os
    import time as _time

    old = tmp_path / "metrics" / "risk.json"
    old.parent.mkdir()
    old.write_text("{}")
    os.utime(old, (_time.time() - 3600, _time.time() - 3600))  # a copy seeded into the staging directory
    assert refresh.missing_outputs(tmp_path, "run_risk.py", since=_time.time()) == ["metrics/risk.json"]
    old.write_text("{}")
    assert refresh.missing_outputs(tmp_path, "run_risk.py", since=_time.time() - 5) == []


# Local health: the basket file
def test_local_health_checks_the_basket_key_and_its_stalest_ticker(repo):
    assert "basket_closes" in refresh.RESULT_SERIES
    path = repo / "data" / "processed" / "basket_closes.csv"
    ctx = make_ctx(repo)
    path.write_text("date,ticker,close,source\n2026-10-22,A,1.0,yahoo\n2026-10-22,B,2.0,yahoo\n2026-10-23,A,1.1,yahoo\n2026-10-23,B,2.1,yahoo\n")
    check = refresh.local_health(ctx)["basket_closes"]
    assert check["passed"] and check["last_date"] == "2026-10-23", check  # two tickers on one date are not a duplicated key
    assert "all 2 tickers" in check["detail"] and "stalest" not in check["detail"]  # a tie names no laggard
    path.write_text("date,ticker,close,source\n2026-09-01,B,2.0,yahoo\n2026-10-23,A,1.1,yahoo\n")
    check = refresh.local_health(ctx)["basket_closes"]
    assert not check["passed"] and "stalest ticker B" in check["detail"] and check["last_date"] == "2026-09-01"
    path.write_text("date,ticker,close,source\n2026-10-23,A,1.1,yahoo\n2026-10-23,A,1.2,yahoo\n")
    check = refresh.local_health(ctx)["basket_closes"]
    assert not check["passed"] and "duplicated keys" in check["detail"]


def test_local_health_judges_monotonicity_on_the_file_order(repo):
    """read_series sorts by key: an unsorted file must still fail (the check is made on the rows as written)."""
    processed = repo / "data" / "processed"
    ctx = make_ctx(repo)
    (processed / "basket_closes.csv").write_text("date,ticker,close,source\n2026-10-23,A,1.1,yahoo\n2026-10-22,A,1.0,yahoo\n")
    (processed / "sx5e_history.csv").write_text("date,close,source\n2026-10-23,2.0,yahoo\n2026-10-22,1.0,yahoo\n")
    checks = refresh.local_health(ctx)
    for name in ("basket_closes", "sx5e_history"):
        assert not checks[name]["passed"] and "dates not monotone" in checks[name]["detail"], checks[name]
    (processed / "sx5e_history.csv").write_text("date,close,source\n2026-10-22,1.0,yahoo\n2026-10-23,2.0,yahoo\n")
    assert refresh.local_health(ctx)["sx5e_history"]["passed"]


def test_local_health_reports_the_data_quality_checks_as_noted_never_blocking(repo, monkeypatch):
    """quality_<name> entries reach refresh_status.json; a recent flag is noted, it never fails the health step."""
    from autocall.data import health as health_mod

    entries = {
        "vstoxx_spikes": {"passed": False, "informational": True, "detail": "3 suspected VSTOXX bad prints over the whole history; last 31 days: 2026-10-21 V6I6 one_day"},
        "vendor_revisions": {"passed": True, "informational": True, "detail": "0 vendor revisions recorded"},
    }
    seen = {}
    monkeypatch.setattr(health_mod, "data_quality_checks", lambda processed, today=None, **kw: seen.update(processed=processed, today=today) or entries)
    checks = refresh.local_health(make_ctx(repo, date=None))
    assert seen == {"processed": repo / "data" / "processed", "today": TODAY}  # a bare refresh: as of today
    ctx = make_ctx(repo)
    checks = refresh.local_health(ctx)
    assert seen == {"processed": ctx.processed, "today": VD}  # --date: as of the valuation date (point in time)
    assert checks["quality_vstoxx_spikes"]["informational"] and not checks["quality_vstoxx_spikes"]["passed"] and checks["quality_vendor_revisions"]["passed"]
    monkeypatch.setattr(refresh, "local_health", lambda ctx: {"sx5e_history": {"passed": True, "detail": "fresh"}, **{f"quality_{k}": v for k, v in entries.items()}})
    summary = refresh.step_health(ctx)
    assert "noted (not enforced): ['quality_vstoxx_spikes']" in summary["local"]
    assert ctx.checks["health"]["local"]["quality_vstoxx_spikes"]["detail"].startswith("3 suspected")


def test_status_file_names_a_runner_label_not_the_machine(repo, monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    assert refresh.runner_label() == "local"
    status = refresh.run(make_ctx(repo), FAKES)
    assert status["host"] == "local" and json.loads((repo / "results" / "refresh_status.json").read_text())["host"] == "local"
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert refresh.runner_label() == "github-actions"


def test_timeseries_row_reads_every_value_from_the_metrics():
    sources = {s: {"status": "ok"} for s in refresh.SOURCES}
    sources["yahoo"] = {"status": "skipped"}
    row = refresh.timeseries_row(calibration_metrics(), pricing_metrics(), sources, refresh.utc_now())
    assert set(row) == set(refresh.TIMESERIES_COLUMNS)
    assert row["zero_rate_3y"] == 0.032 and row["skew_90_110_1y"] == 4.9 and row["expected_life_years"] == 2.17 and row["p_capital_loss"] == 0.096
    assert row["arbitrage_passed"] is True and row["source_yahoo"] == "skipped" and row["calibration_rmse_vol_points"] == 0.14
    with pytest.raises(KeyError):
        refresh.timeseries_row({**calibration_metrics(), "spot": None, "zero_rate_by_year": {}}, pricing_metrics(), sources, refresh.utc_now())
    with pytest.raises(RefreshError):
        refresh.timeseries_row(calibration_metrics(), pricing_metrics(date(2026, 10, 30)), sources, refresh.utc_now())


def test_append_timeseries_is_idempotent_per_date_and_sorted(tmp_path):
    path = tmp_path / "timeseries.csv"
    sources = {s: {"status": "ok"} for s in refresh.SOURCES}
    row_b = refresh.timeseries_row(calibration_metrics(date(2026, 10, 30)), pricing_metrics(date(2026, 10, 30)), sources, refresh.utc_now())
    row_a = refresh.timeseries_row(calibration_metrics(), pricing_metrics(), sources, refresh.utc_now())
    assert refresh.append_timeseries(path, row_b) == "appended" and refresh.append_timeseries(path, row_a) == "appended"
    assert refresh.append_timeseries(path, row_a) == "already present"
    assert refresh.append_timeseries(path, row_a, replace=True) == "replaced"
    ts = refresh.read_timeseries(path)
    assert ts["valuation_date"].tolist() == ["2026-10-23", "2026-10-30"] and list(ts.columns) == list(refresh.TIMESERIES_COLUMNS)
    assert refresh.previous_row(path, date(2026, 10, 30))["valuation_date"] == "2026-10-23"
    assert refresh.previous_row(path, VD) is None
    path.write_text("valuation_date,coupon_solved\n2026-10-23,0.067\n")
    with pytest.raises(RefreshError):
        refresh.append_timeseries(path, row_a)


def test_health_check_table_and_exit_status(repo):
    processed, results = repo / "data" / "processed", repo / "results"
    for name in health_check.CONTRACTS:
        cols = health_check.CONTRACTS[name].columns
        row = {c: ("2026-10-23" if c in ("date", "maturity") else ("aaa" if c == "curve" else ("yahoo" if c == "source" else "1.0"))) for c in cols}
        (processed / f"{name}.csv").write_text(",".join(cols) + "\n" + ",".join(row[c] for c in cols) + "\n")
    checks = {"eurex": lambda: {"ok": True, "detail": "fresh", "last_date": "2026-10-23"}, "stoxx": lambda: {"ok": False, "detail": "HTTP 302 to login"}}

    report = health_check.collect(source_checks=checks, processed=processed, results=results, today=TODAY)
    names = {r["check"]: r for r in report["rows"]}
    assert not report["ok"]
    assert names["source stoxx"]["ok"] is False and names["source eurex"]["ok"] is True
    assert names["snapshot"]["ok"] is True and "1 business days old" in names["snapshot"]["detail"]
    assert names["refresh"]["ok"] is False and "never completed" in names["refresh"]["detail"]
    assert all(names[f"series {n}"]["ok"] for n in health_check.CONTRACTS)
    table = health_check.format_table(report)
    assert table.splitlines()[0].startswith("check") and "FAIL" in table and table.splitlines()[-1].startswith("overall: FAIL")

    refresh.run(make_ctx(repo), FAKES)
    report = health_check.collect(network=False, processed=processed, results=results, today=TODAY)
    assert report["ok"] and {r["check"] for r in report["rows"]} >= {"sources", "snapshot", "refresh"}
    stale = health_check.collect(network=False, processed=processed, results=results, today=max(date(2026, 11, 20), refresh.today_utc() + timedelta(days=11)))  # more than 10 days after the real-clock finished_at of refresh.run above
    names = {r["check"]: r for r in stale["rows"]}
    assert not stale["ok"] and not names["snapshot"]["ok"] and not names["refresh"]["ok"] and not names["series sx5e_history"]["ok"]
    (processed / "market_latest.json").unlink()
    assert not health_check.snapshot_row(processed, TODAY)["ok"]


# History layout, pytest gate, failed-run commit of the workflow
def test_a_history_folder_in_the_older_layout_is_not_published_and_is_rearchived(repo):
    """A history folder that holds PNG copies instead of a figures manifest is incomplete: the next run re-archives it."""
    refresh.run(make_ctx(repo), FAKES)
    hist = repo / "results" / "history" / "20261023"
    (hist / refresh.FIGURES_MANIFEST).unlink()
    (hist / refresh.ARCHIVE_RECORD).unlink()
    (hist / "figures").mkdir()
    (hist / "figures" / "calib_smiles.png").write_bytes(b"\x89PNG fake")
    assert not refresh.history_complete(hist) and not refresh.already_published(make_ctx(repo), VD)
    status = refresh.run(make_ctx(repo), FAKES)
    assert status["status"] == "ok" and status["up_to_date"] is False
    assert refresh.history_complete(hist) and not (hist / "figures").exists()
    manifest = json.loads((hist / refresh.FIGURES_MANIFEST).read_text())
    assert [f["name"] for f in manifest["files"]] == ["calib_smiles.png"]
    assert refresh.run(make_ctx(repo), FAKES)["up_to_date"] is True


def test_the_pytest_gate_adds_no_quiet_flag_to_the_addopts_one(repo, monkeypatch):
    calls, envs = [], []
    monkeypatch.setattr(
        refresh,
        "run_subprocess",
        lambda ctx, args, label, log_name=None, **kw: calls.append([str(a) for a in args]) or envs.append(kw.get("extra_env")) or {"returncode": 0, "seconds": 0.1, "tail": "2 passed in 0.10s"},
    )
    (repo / "tests").mkdir()
    (repo / "tests" / "test_a.py").write_text("")
    ctx = make_ctx(repo, skip_tests=False)
    ctx.valuation_date = VD
    assert refresh.step_checks(ctx)["tests"] == "ok"
    (args,) = calls
    assert args[1:4] == ["-m", "pytest", "tests/test_a.py"] and not any(re.fullmatch(r"-q+", a) for a in args)
    assert envs == [{refresh.GATE_ENV: "1"}] and refresh.GATE_ENV == "AUTOCALL_REFRESH_GATE"
    assert ctx.checks["post"]["tests"]["detail"] == "1 files green in 0.1s (2 passed in 0.10s)"


def test_the_pytest_gate_reports_the_failed_and_passed_counts_under_addopts_q(repo):
    """End to end: a project whose pyproject adds -q, one passing and one failing test; the failure detail keeps pytest's summary line."""
    (repo / "pyproject.toml").write_text('[tool.pytest.ini_options]\naddopts = "-q"\n')
    (repo / "tests").mkdir()
    (repo / "tests" / "test_gate.py").write_text("def test_passes():\n    assert True\n\n\ndef test_fails():\n    assert 1 == 2\n")
    ctx = make_ctx(repo, skip_tests=False)
    ctx.valuation_date = VD
    with pytest.raises(RefreshError, match="post-checks failed: tests: pytest: exit code 1"):
        refresh.step_checks(ctx)
    detail = ctx.checks["post"]["tests"]["detail"]
    assert re.search(r"\b1 failed, 1 passed\b", detail), detail


def failed_run_commit_script() -> str:
    """Shell body of the workflow step that commits data/processed after a failed run."""
    workflow = (ROOT / ".github" / "workflows" / "refresh.yml").read_text(encoding="utf-8")
    m = re.search(r"- name: Commit the processed data of a failed run\n(?P<body>.*?)\n\n      (?:#|- name:)", workflow, re.DOTALL)
    assert m is not None, "failed-run commit step of the refresh workflow not found"
    body = m.group("body")
    assert re.search(r"^        if: failure\(\) && steps\.refresh\.outcome == 'failure'$", body, re.MULTILINE)
    run = body.split("        run: |\n", 1)[1]
    return "\n".join(line[10:] for line in run.splitlines()) + "\n"


def test_the_workflow_commits_only_data_processed_after_a_failed_run():
    script = failed_run_commit_script()
    assert re.findall(r"git add [^\n]*", script) == ["git add -- data/processed", "git add -- results/refresh_failure.json"]
    assert "results/" not in script.replace("results/refresh_status.json", "").replace("results/refresh_failure.json", "")
    assert "git reset -q -- 'data/processed/market_*.json'" in script  # a snapshot of the failed calibration is never committed
    assert "for n in ('fetch', 'build', 'health')" in script and "git diff --cached --name-only | grep -v '^data/processed/'" in script
    workflow = (ROOT / ".github" / "workflows" / "refresh.yml").read_text(encoding="utf-8")
    assert re.search(r"- name: Refresh\n        id: refresh\n", workflow)
    assert refresh.REFRESH_FAILURE_FILE == "refresh_failure.json"


def test_the_workflow_warns_on_stale_documents_and_bounds_the_run_inside_the_job():
    workflow = (ROOT / ".github" / "workflows" / "refresh.yml").read_text(encoding="utf-8")
    assert "::warning title=stale documents::" in workflow and "docs.get('status') == 'stale'" in workflow
    job = int(re.search(r"timeout-minutes: (\d+)", workflow).group(1))
    deadline = float(re.search(r"--deadline-minutes (\d+)", workflow).group(1))
    per_script = float(re.search(r"--timeout-minutes (\d+)", workflow).group(1))
    assert per_script < deadline <= job - 20  # the failure steps still run when the deadline is reached
    for name in ("refresh.yml", "tests.yml"):
        text = (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
        assert 'UV_FROZEN: "1"' in text and re.search(r'version: "\d+\.\d+\.\d+"', text), name


FAILED_RUN_CASES = {
    # case: files the failed-run step commits (None: no commit)
    "calibrate failed": ["data/processed/build_checks.json", "data/processed/fexd_settlements.csv", "results/refresh_failure.json"],
    "docs failed": ["data/processed/build_checks.json", "data/processed/fexd_settlements.csv", "results/refresh_failure.json"],
    "health failed": ["results/refresh_failure.json"],  # the failure record alone: data/processed is not a complete merge
    "fetch failed": ["results/refresh_failure.json"],  # a source down: the most common failure stays visible after a pull
    "status not rewritten": None,
    "nothing new in processed": ["results/refresh_failure.json"],
}


@pytest.mark.skipif(shutil.which("git") is None or shutil.which("bash") is None, reason="git and bash are needed to run the workflow step")
@pytest.mark.parametrize("case", list(FAILED_RUN_CASES))
def test_the_failed_run_commit_step_runs_in_a_git_repository(tmp_path, case):
    """The step's shell, run in a throwaway git repository (push replaced by `true`): after a failed run that wrote its
    status it commits results/refresh_failure.json, and data/processed (never a market_<date>.json) only when fetch, build
    and health passed."""
    import os
    import subprocess

    expected = FAILED_RUN_CASES[case]
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}
    git = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, env=env, check=True, capture_output=True, text=True).stdout  # noqa: E731
    git("init", "-q")
    write_json(tmp_path / "data" / "processed" / "build_checks.json", {"revisions": []})
    write_json(tmp_path / "data" / "processed" / "market_latest.json", {"valuation_date": "2026-10-16", "file": "market_20261016.json"})
    write_json(tmp_path / "results" / "metrics" / "pricing.json", {"coupon_solved": 0.0671})
    write_json(tmp_path / "results" / "refresh_status.json", {"status": "ok", "started_at": "2026-10-19T06:30:00+00:00", "steps": []})
    git("add", "-A")
    git("commit", "-q", "-m", "initial")
    # the failed run: processed files merged, staged results never swapped in, but a stray change under results/ anyway
    if case != "nothing new in processed":
        write_json(tmp_path / "data" / "processed" / "build_checks.json", {"revisions": [{"date": "2026-10-26"}]})
        (tmp_path / "data" / "processed" / "fexd_settlements.csv").write_text("date,settlement\n2026-10-23,1.0\n")
    write_json(tmp_path / "data" / "processed" / "market_20261023.json", {"valuation_date": "2026-10-23"})
    if case == "calibrate failed":  # a pointer the run could not restore: never committed either
        write_json(tmp_path / "data" / "processed" / "market_latest.json", {"valuation_date": "2026-10-23", "file": "market_20261023.json"})
    write_json(tmp_path / "results" / "metrics" / "pricing.json", {"coupon_solved": 0.0999})
    failed_at = {"calibrate failed": "calibrate", "docs failed": "docs", "health failed": "health", "fetch failed": "fetch"}.get(case, "analyses")
    order = ["fetch", "build", "health", "calibrate", "analyses", "checks", "docs", "publish"]
    steps = [{"name": n, "status": "ok"} for n in order[: order.index(failed_at)]] + [{"name": failed_at, "status": "failed"}]
    if case != "status not rewritten":
        write_json(tmp_path / "results" / "refresh_status.json", {"status": "failed", "valuation_date": "2026-10-23", "started_at": "2026-10-26T06:30:00+00:00", "steps": steps})
        write_json(tmp_path / "results" / refresh.REFRESH_FAILURE_FILE, {"status": "failed", "failed_step": failed_at, "attempted_valuation_date": "2026-10-23"})
    script = failed_run_commit_script().replace("uv run python", f'"{sys.executable}"').replace("git push", "true")
    proc = subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    log = git("log", "--format=%s").splitlines()
    if expected is None:
        assert log == ["initial"], proc.stdout
        return
    what = "failure record only" if failed_at in ("fetch", "build", "health") else "processed data only"
    assert log[0] == f"refresh 2026-10-23: {what} (run failed at {failed_at})"
    assert sorted(git("show", "--name-only", "--format=", "HEAD").split()) == expected
    porcelain = git("status", "--porcelain")
    assert "results/metrics/pricing.json" in porcelain  # never committed from a failed run
    assert "data/processed/market_20261023.json" in porcelain  # the failed calibration's snapshot stays out of git
    if case == "calibrate failed":
        assert "data/processed/market_latest.json" in porcelain


def success_commit_script() -> str:
    """Shell body of the workflow step that commits the results of an ok run."""
    workflow = (ROOT / ".github" / "workflows" / "refresh.yml").read_text(encoding="utf-8")
    m = re.search(r"- name: Commit the refreshed data and results\n(?P<body>.*?)\n\n      (?:#|- name:)", workflow, re.DOTALL)
    assert m is not None, "commit step of the refresh workflow not found"
    run = m.group("body").split("        run: |\n", 1)[1]
    return "\n".join(line[10:] for line in run.splitlines()) + "\n"


@pytest.mark.skipif(shutil.which("git") is None or shutil.which("bash") is None, reason="git and bash are needed to run the workflow step")
@pytest.mark.parametrize("failure_record", [True, False])
def test_an_up_to_date_run_commits_only_the_deletion_of_the_failure_record(tmp_path, failure_record):
    """An ok run deletes results/refresh_failure.json; when it was up to date the step commits that deletion alone (else a
    `git pull` would keep showing the failure), and nothing at all without a failure record."""
    import os
    import subprocess

    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}
    git = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, env=env, check=True, capture_output=True, text=True).stdout  # noqa: E731
    git("init", "-q")
    write_json(tmp_path / "results" / "refresh_status.json", {"status": "failed", "valuation_date": "2026-10-23"})
    if failure_record:
        write_json(tmp_path / "results" / refresh.REFRESH_FAILURE_FILE, {"status": "failed", "failed_step": "fetch"})
    git("add", "-A")
    git("commit", "-q", "-m", "initial")
    # the ok, up-to-date run: status rewritten (never committed when up to date), failure record deleted
    write_json(tmp_path / "results" / "refresh_status.json", {"status": "ok", "valuation_date": "2026-10-23", "up_to_date": True})
    (tmp_path / "results" / refresh.REFRESH_FAILURE_FILE).unlink(missing_ok=True)
    script = success_commit_script().replace("uv run python", f'"{sys.executable}"').replace("git push", "true")
    proc = subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    log = git("log", "--format=%s").splitlines()
    if not failure_record:
        assert log == ["initial"] and "nothing to commit" in proc.stdout
        return
    assert log[0] == "refresh 2026-10-23: up to date, failure record cleared"
    assert git("show", "--name-status", "--format=", "HEAD").split() == ["D", "results/refresh_failure.json"]
    assert "results/refresh_status.json" in git("status", "--porcelain")


# Publish rollback, interrupts, startup repairs, retry slots, deadline
NEW_VD = date(2026, 10, 30)


def new_date_with_pointer(repo: Path) -> dict:
    """new_date_impls for NEW_VD whose calibration also moves market_latest.json, as calibrate_market.py does."""
    write_json(repo / "data" / "processed" / "market_20261030.json", {"valuation_date": NEW_VD.isoformat()})
    impls = new_date_impls(NEW_VD, coupon=0.0700, coupon_quoted=0.067)
    staged_calibrate = impls["calibrate"]
    pointer = repo / "data" / "processed" / "market_latest.json"

    def calibrate(ctx: Context) -> dict:
        ctx.pointer_before = pointer.read_bytes()
        write_json(pointer, {"valuation_date": NEW_VD.isoformat(), "file": "market_20261030.json"})
        return staged_calibrate(ctx)

    return {**impls, "calibrate": calibrate}


def published_state(repo: Path) -> dict:
    """Every byte a publish may change: live results, documents, history, timeseries, pointer."""
    paths = [p for p in (repo / "results").rglob("*") if p.is_file() and p.name not in (refresh.STATUS_FILE, refresh.REFRESH_FAILURE_FILE) and refresh.LOGS_DIR not in p.relative_to(repo / "results").parts[:1]]
    paths += [repo / "README.md", repo / "data" / "processed" / "market_latest.json"]
    return {str(p.relative_to(repo)): p.read_bytes() for p in paths if p.exists()}


def test_a_failure_after_the_swap_rolls_everything_back_and_a_rerun_of_the_same_date_publishes(repo, monkeypatch):
    """An OSError while archiving (after the swap and the documents) puts back the live results, the documents, the history
    and the pointer; the next run of the same date publishes normally."""
    assert refresh.run(make_ctx(repo), FAKES)["status"] == "ok"
    before = published_state(repo)
    original = refresh.archive_results

    def failing_archive(ctx, d, source, undo=None):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(refresh, "archive_results", failing_archive)
    status = refresh.run(make_ctx(repo, date=NEW_VD, today=date(2026, 11, 2), skip_analyses=False), new_date_with_pointer(repo))
    assert status["status"] == "failed" and status["reason"].startswith("publish: OSError")
    assert "the previous results, documents and history folder were restored" in status["reason"] and "INCOMPLETE" not in status["reason"]
    assert published_state(repo) == before
    assert not (repo / "results" / "metrics.previous").exists() and not list((repo / "results").glob(".refresh-*"))
    failure = json.loads((repo / "results" / refresh.REFRESH_FAILURE_FILE).read_text())
    assert failure["failed_step"] == "publish" and "OSError" in failure["reason"]
    monkeypatch.setattr(refresh, "archive_results", original)
    again = refresh.run(make_ctx(repo, date=NEW_VD, today=date(2026, 11, 2), skip_analyses=False), new_date_with_pointer(repo))
    assert again["status"] == "ok", again["reason"]
    assert pd.read_csv(repo / "results" / "timeseries.csv", dtype=str)["valuation_date"].tolist() == [VD.isoformat(), NEW_VD.isoformat()]
    assert json.loads((repo / "data" / "processed" / "market_latest.json").read_text())["valuation_date"] == NEW_VD.isoformat()
    assert not (repo / "results" / refresh.REFRESH_FAILURE_FILE).exists()


def test_an_interrupt_after_the_timeseries_was_replaced_restores_it_and_records_the_interrupt(repo, monkeypatch):
    assert refresh.run(make_ctx(repo), FAKES)["status"] == "ok"
    before = published_state(repo)
    original = refresh.append_timeseries

    def append_then_interrupt(path, row, replace=False, undo=None):
        original(path, row, replace=replace, undo=undo)
        assert NEW_VD.isoformat() in Path(path).read_text()  # the new row is on disk when the interrupt arrives
        raise KeyboardInterrupt

    monkeypatch.setattr(refresh, "append_timeseries", append_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        refresh.run(make_ctx(repo, date=NEW_VD, today=date(2026, 11, 2), skip_analyses=False), new_date_with_pointer(repo))
    assert published_state(repo) == before
    written = json.loads((repo / "results" / refresh.STATUS_FILE).read_text())
    assert written["status"] == "failed" and "interrupted (KeyboardInterrupt)" in written["reason"]
    assert not list((repo / "results").glob(".refresh-*"))


def test_append_timeseries_reports_replaced_and_its_undo_restores_the_previous_bytes(tmp_path):
    path = tmp_path / "timeseries.csv"
    row = refresh.timeseries_row(calibration_metrics(), pricing_metrics(), {s: {"status": "ok"} for s in refresh.SOURCES}, refresh.utc_now())
    assert refresh.append_timeseries(path, row) == "appended"
    before = path.read_bytes()
    undo = refresh.Rollback()
    assert refresh.append_timeseries(path, {**row, "coupon_solved": 0.07}, replace=True, undo=undo) == "replaced"
    assert path.read_bytes() != before
    assert undo.undo() == [] and path.read_bytes() == before
    fresh = tmp_path / "new" / "timeseries.csv"
    undo = refresh.Rollback()
    refresh.append_timeseries(fresh, row, undo=undo)
    undo.undo()
    assert not fresh.exists()


def test_startup_repairs_fix_what_a_killed_run_leaves(repo):
    results, processed = repo / "results", repo / "data" / "processed"
    (results / "figures").rename(results / "figures.previous")  # killed inside swap_in
    dead = results / ".refresh-20261026T063000Z-999999"  # staging of a dead process
    (dead / "metrics").mkdir(parents=True)
    tmp_hist = results / "history" / ".20261023.tmp-999999"
    tmp_hist.mkdir(parents=True)
    write_json(processed / "market_20261030.json", {"valuation_date": "2026-10-30"})
    write_json(processed / "market_latest.json", {"valuation_date": "2026-10-30", "file": "market_20261030.json"})  # killed after calibrate
    repairs = refresh.startup_repairs(make_ctx(repo))
    assert (results / "figures" / "calib_smiles.png").exists() and not (results / "figures.previous").exists()
    assert not dead.exists() and tmp_hist.exists()  # a temporary history folder is reported, never deleted
    assert json.loads((processed / "market_latest.json").read_text())["valuation_date"] == VD.isoformat()
    assert len(repairs) == 4 and any("pointer reset to 2026-10-23" in r for r in repairs) and any("left in place" in r for r in repairs)
    assert refresh.startup_repairs(make_ctx(repo)) == [f"results/history/{tmp_hist.name}: temporary folder of an interrupted archive, left in place (inspect and delete by hand)"]


# Publish journal: an interrupt or a kill at any rename of publish
class RenameTrap:
    """Counts the Path.rename and Path.replace calls made while `active` (the publish step, `impls`) and runs `action` just
    before the k-th one or, with `after`, just after it. `calls` names the target of each."""

    def __init__(self, k=None, after=False, action=None):
        self.k, self.after, self.action, self.active, self.calls = k, after, action, False, []

    def wrap(self, real):
        def op(path, target):
            if not self.active:
                return real(path, target)
            self.calls.append(Path(target).name)
            hit = len(self.calls) == self.k
            if hit and not self.after:
                self.action()
            out = real(path, target)
            if hit and self.after:
                self.action()
            return out

        return op

    def install(self, setattr_) -> None:
        setattr_(Path, "rename", self.wrap(Path.rename))
        setattr_(Path, "replace", self.wrap(Path.replace))

    def impls(self, impls: dict) -> dict:
        def publish(ctx: Context) -> dict:
            self.active = True
            try:
                return refresh.step_publish(ctx)
            finally:
                self.active = False

        return {**impls, "publish": publish}


def publish_scenario(repo: Path, scenario: str) -> tuple[Context, dict]:
    """The run that publishes over the refresh of VD: a new date (its calibration moves the pointer; new history folder, new
    timeseries row) or a --force rerun of VD (its history folder replaced, its timeseries row replaced, README rewritten)."""
    if scenario == "new date":
        return make_ctx(repo, date=NEW_VD, today=date(2026, 11, 2), skip_analyses=False), new_date_with_pointer(repo)
    return make_ctx(repo, force=True, skip_analyses=False), {**FAKES, "analyses": staged_pricing(0.068)}


def leftovers(repo: Path) -> list[str]:
    """Journal, `.previous` copies, temporary files and folders, staging folders: nothing a finished publish leaves."""
    found = [p for p in (repo / "results").rglob("*") if p.name.endswith((".previous", ".tmp")) or ".tmp-" in p.name or p.name.startswith(".refresh-")]
    return sorted(p.relative_to(repo).as_posix() for p in [*found, *repo.glob("*.tmp"), *(repo / "docs").glob("*.tmp")])


def pointer_date(repo: Path) -> str:
    return json.loads((repo / "data" / "processed" / "market_latest.json").read_text())["valuation_date"]


def without_pointer(state: dict) -> dict:
    """`published_state` without the pointer (startup_repairs rewrites it, with its own stamp) and the lock file (a killed
    holder leaves its record in it; liveness is the flock, not the record)."""
    return {k: v for k, v in state.items() if not k.endswith(("market_latest.json", runlock.LOCK_NAME))}


def assert_published(repo: Path, scenario: str, where: str) -> None:
    """The run of `scenario` published whole: live metrics, pointer, history folder, timeseries row and README agree."""
    results = repo / "results"
    ts = pd.read_csv(results / "timeseries.csv", dtype=str)
    if scenario == "new date":
        assert json.loads((results / "metrics" / "calibration.json").read_text())["valuation_date"] == NEW_VD.isoformat() == pointer_date(repo), where
        assert refresh.history_complete(results / "history" / "20261030") and ts["valuation_date"].tolist() == [VD.isoformat(), NEW_VD.isoformat()], where
        assert "snapshot of 30 October 2026" in readme(repo), where
    else:
        assert json.loads((results / "metrics" / "pricing.json").read_text())["coupon_quoted"] == 0.068, where
        assert json.loads((results / "history" / "20261023" / "metrics" / "pricing.json").read_text())["coupon_quoted"] == 0.068, where
        assert ts["coupon_quoted"].tolist() == ["0.068"] and "Coupon 6.80% p.a." in readme(repo), where


@pytest.mark.parametrize("scenario", ["new date", "force"])
def test_an_interrupt_before_or_after_any_rename_of_publish_restores_the_previous_state_whole(repo, tmp_path_factory, monkeypatch, scenario):
    """SIGTERM just before or just after each rename and each atomic replace of the publish step: the run fails and the live
    results, documents, history, timeseries and pointer are those of the previous refresh, byte for byte, with no journal,
    `.previous` copy, temporary file or staging folder left."""

    def sigterm() -> None:
        raise refresh.Interrupted("signal SIGTERM")

    assert refresh.run(make_ctx(repo), FAKES)["status"] == "ok"
    cases = tmp_path_factory.mktemp("cases")
    trap = RenameTrap(action=sigterm)
    trap.install(monkeypatch.setattr)
    shutil.copytree(repo, cases / "count")
    ctx, impls = publish_scenario(cases / "count", scenario)
    assert refresh.run(ctx, trap.impls(impls))["status"] == "ok"
    calls = list(trap.calls)
    assert calls[0] == calls[-1] == refresh.PUBLISH_JOURNAL and calls.count(refresh.PUBLISH_JOURNAL) == 2  # the journal first, the commit last
    assert {"metrics.previous", "figures.previous", "metrics", "figures", "README.md", "timeseries.csv"} <= set(calls)
    for k in range(1, len(calls) + 1):
        for after in (False, True):
            where = f"{scenario}: SIGTERM {'after' if after else 'before'} call {k} of {len(calls)} ({calls[k - 1]})"
            case = cases / f"{k}-{after}"
            shutil.copytree(repo, case)
            before = published_state(case)
            trap.k, trap.after, trap.calls = k, after, []
            ctx, impls = publish_scenario(case, scenario)
            with pytest.raises(refresh.Interrupted):
                refresh.run(ctx, trap.impls(impls))
            assert published_state(case) == before, where
            assert leftovers(case) == [], where
            written = json.loads((case / "results" / refresh.STATUS_FILE).read_text())
            assert written["status"] == "failed" and written["reason"] == "publish: interrupted (Interrupted: signal SIGTERM)", where


KILL_CHILD = (
    "import os, sys\n"
    "from pathlib import Path\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "import test_refresh as t\n"
    "repo, scenario, k, after = Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5] == 'after'\n"
    "trap = t.RenameTrap(k, after, lambda: os._exit(9))\n"  # no clean-up at all, like SIGKILL or a power cut
    "trap.install(setattr)\n"
    "ctx, impls = t.publish_scenario(repo, scenario)\n"
    "t.refresh.run(ctx, trap.impls(impls))\n"
    "sys.exit(3)\n"
)


@pytest.mark.parametrize("scenario", ["new date", "force"])
def test_a_run_killed_at_any_rename_of_publish_is_rolled_back_or_finished_by_the_next_startup(repo, tmp_path_factory, scenario):
    """A process killed (no clean-up) just before each rename or replace of publish, or just after the commit write, leaves
    results/.refresh-publish.json. The next run's startup repairs roll that publish back (previous state, pointer reset to the
    published date) or, if killed after the commit point, finish it. Either way nothing is left behind and the live metrics,
    the history folder and the timeseries row agree."""
    assert refresh.run(make_ctx(repo), FAKES)["status"] == "ok"
    cases = tmp_path_factory.mktemp("killed")
    trap = RenameTrap()
    with pytest.MonkeyPatch.context() as mp:
        trap.install(mp.setattr)
        shutil.copytree(repo, cases / "count")
        ctx, impls = publish_scenario(cases / "count", scenario)
        assert refresh.run(ctx, trap.impls(impls))["status"] == "ok"
    n = len(trap.calls)
    before = published_state(repo)
    for k, after in [*((k, False) for k in range(1, n + 1)), (n, True)]:
        where = f"{scenario}: killed {'after' if after else 'before'} call {k} of {n} ({trap.calls[k - 1]})"
        case = cases / f"{k}-{after}"
        shutil.copytree(repo, case)
        child = subprocess.run(
            [sys.executable, "-c", KILL_CHILD, str(ROOT / "tests"), str(case), scenario, str(k), "after" if after else "before"], capture_output=True, text=True, timeout=300
        )
        assert child.returncode == 9, (where, child.stdout[-1500:], child.stderr[-1500:])
        assert (case / "results" / refresh.PUBLISH_JOURNAL).exists() or k == 1, where  # killed before the first journal write: no journal yet
        repairs = refresh.startup_repairs(make_ctx(case))
        if after:
            assert any("had committed" in r for r in repairs), (where, repairs)
            assert_published(case, scenario, where)
        else:
            assert without_pointer(published_state(case)) == without_pointer(before) and pointer_date(case) == VD.isoformat(), (where, repairs)
        assert leftovers(case) == [], where
        assert health_check.consistency_row(case / "data" / "processed", case / "results")["ok"], where


def test_an_interrupt_during_the_clean_up_after_the_commit_point_leaves_an_ok_published_run(repo, monkeypatch):
    """SIGTERM while publish deletes its `.previous` copies (after the commit point): the run stays ok with the pointer on the
    published date, the status says what was interrupted, the interrupt is re-raised, and the next run's startup repairs finish
    the clean-up."""
    assert refresh.run(make_ctx(repo), FAKES)["status"] == "ok"
    real_rmtree = shutil.rmtree

    def rmtree(path, *args, **kwargs):
        if Path(path).name.endswith(".previous"):
            raise refresh.Interrupted("signal SIGTERM")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    with pytest.raises(refresh.Interrupted):
        refresh.run(*publish_scenario(repo, "new date"))
    monkeypatch.setattr(shutil, "rmtree", real_rmtree)
    results = repo / "results"
    written = json.loads((results / refresh.STATUS_FILE).read_text())
    assert written["status"] == "ok" and written["reason"] is None and written["valuation_date"] == NEW_VD.isoformat()
    assert written["interrupted_after_publish"].startswith("Interrupted: signal SIGTERM after publish committed")
    assert not (results / refresh.REFRESH_FAILURE_FILE).exists()
    assert_published(repo, "new date", "after the interrupt")
    assert health_check.consistency_row(repo / "data" / "processed", results)["ok"]
    assert (results / "metrics.previous").exists() and json.loads((results / refresh.PUBLISH_JOURNAL).read_text())["committed"] is True
    repairs = refresh.startup_repairs(make_ctx(repo))
    assert len(repairs) == 1 and "had committed" in repairs[0] and leftovers(repo) == []
    assert_published(repo, "new date", "after the repairs")


def test_a_publish_refuses_to_start_over_the_journal_of_a_killed_one(repo):
    """`--only publish` runs no startup repairs: over the journal of a publish killed earlier it moves nothing (writing a new
    journal would lose the only record of what to roll back)."""
    assert refresh.run(make_ctx(repo), FAKES)["status"] == "ok"
    write_json(repo / "results" / refresh.PUBLISH_JOURNAL, {"committed": False, "valuation_date": VD.isoformat()})
    before = published_state(repo)
    status = refresh.run(make_ctx(repo, only="publish", force=True))
    assert status["status"] == "failed" and f"results/{refresh.PUBLISH_JOURNAL} exists" in status["reason"] and "nothing moved" in status["reason"]
    assert published_state(repo) == before


def test_a_failure_of_the_start_is_a_failed_run_with_its_status_and_failure_record(repo, monkeypatch):
    """An exception in the startup repairs, or in the write of the "running" status, is a failed step "start"
    (status file and failure record written, nothing staged), not an exception out of `run`."""

    def broken_repairs(ctx: Context) -> list[str]:
        raise PermissionError(13, "Permission denied", "results/figures.previous")

    monkeypatch.setattr(refresh, "startup_repairs", broken_repairs)
    status = refresh.run(make_ctx(repo), FAKES)
    assert status["status"] == "failed" and status["reason"].startswith("start: PermissionError") and step_status(status) == {"start": "failed"}
    written = json.loads((repo / "results" / refresh.STATUS_FILE).read_text())
    assert written["status"] == "failed" and written["reason"] == status["reason"]
    assert json.loads((repo / "results" / refresh.REFRESH_FAILURE_FILE).read_text())["failed_step"] == "start"
    assert not list((repo / "results").glob(".refresh-*")) and not (repo / "results" / "history").exists()
    monkeypatch.undo()
    real_write_json, seen = refresh.write_json, []

    def running_status_write_fails(path, data):
        if Path(path).name == refresh.STATUS_FILE and not seen:
            seen.append(path)
            raise OSError(28, "No space left on device")
        real_write_json(path, data)

    monkeypatch.setattr(refresh, "write_json", running_status_write_fails)
    status = refresh.run(make_ctx(repo), FAKES)
    assert seen and status["status"] == "failed" and status["reason"] == "start: OSError: [Errno 28] No space left on device"
    assert json.loads((repo / "results" / refresh.STATUS_FILE).read_text())["reason"] == status["reason"]


def test_the_status_and_failure_records_name_repository_paths_never_absolute_ones(repo, monkeypatch):
    """The messages that name the staged metrics folder (a render crash, a post-check, publish) are repository-relative;
    refresh_status.json and refresh_failure.json carry no absolute path of the machine."""
    real = refresh.load_renderer

    def crashing(ctx: Context):
        module = real(ctx)
        monkeypatch.setattr(module, "render_all", lambda root, metrics_dir: (_ for _ in ()).throw(TypeError("unsupported operand type(s)")))
        return module

    monkeypatch.setattr(refresh, "load_renderer", crashing)
    status = refresh.run(make_ctx(repo), FAKES)
    (problem,) = status["docs"]["problems"]
    assert "(rendering from results/.refresh-" in problem and "/metrics; fix the renderer" in problem, problem
    monkeypatch.setattr(refresh, "load_renderer", real)

    def analyses_losing_pricing(ctx: Context) -> dict:
        (ctx.staging / "metrics" / "pricing.json").unlink()
        ctx.produced.add("analyses")
        return {"fake": "analyses"}

    status = refresh.run(make_ctx(repo, force=True, skip_analyses=False), {**FAKES, "analyses": analyses_losing_pricing})
    assert status["reason"].startswith("checks: post-checks: ['pricing.json'] missing in results/.refresh-"), status["reason"]
    for name in (refresh.STATUS_FILE, refresh.REFRESH_FAILURE_FILE):
        text = (repo / "results" / name).read_text()
        assert str(repo) not in text and str(repo.resolve()) not in text, name


def test_no_test_reads_the_live_metrics_folder_instead_of_the_one_the_gate_stages():
    """The gate runs pytest with AUTOCALL_RESULTS_DIR set to the staging folder; a test that checks a saved metrics file reads it
    through autocall.results.METRICS, which follows that variable, never the repository's own folder."""
    live = re.compile(r'ROOT\s*/\s*"results"\s*/\s*"metrics"')
    hits = [f"{p.name}:{i}" for p in sorted((ROOT / "tests").glob("test_*.py")) for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if live.search(line)]
    assert hits == []


def test_a_retry_slot_does_nothing_after_a_recent_ok_run(repo, capsys):
    assert refresh.run(make_ctx(repo), FAKES)["status"] == "ok"
    status_before = (repo / "results" / refresh.STATUS_FILE).read_bytes()
    capsys.readouterr()
    skipped = refresh.run(make_ctx(repo, skip_if_ok_within_days=5), FAKES)
    assert skipped["status"] == "ok" and "skipped" in skipped and "nothing to do" in capsys.readouterr().out
    assert (repo / "results" / refresh.STATUS_FILE).read_bytes() == status_before
    assert refresh.run(make_ctx(repo, skip_if_ok_within_days=0), FAKES)["up_to_date"] is True


def test_a_run_past_its_deadline_fails_cleanly(repo):
    status = refresh.run(make_ctx(repo, deadline_minutes=0), FAKES)
    assert status["status"] == "failed" and "deadline of 0 minutes reached before the fetch step" in status["reason"]
    assert json.loads((repo / "results" / refresh.STATUS_FILE).read_text())["status"] == "failed"
    assert not list((repo / "results").glob(".refresh-*"))


@pytest.mark.parametrize(
    "gap_days, drift, rate_move, expected",
    [
        (7, 0.0151, 0.0, False),  # one week: 150 bp
        (14, 0.0200, 0.0, True),  # two weeks: 150 x sqrt(2) = 212 bp
        (14, 0.0215, 0.0, False),
        (56, 0.0299, 0.0, True),  # eight weeks: 424 bp capped at 300
        (56, 0.0301, 0.0, False),
        (7, 0.0200, 0.0051, True),  # 5y zero rate +51 bp explains it
        (7, 0.0200, 0.0049, False),
    ],
)
def test_coupon_drift_limit_grows_with_the_gap_and_a_rate_move_explains_it(gap_days, drift, rate_move, expected):
    from datetime import timedelta

    cal = calibration_metrics()
    cal["zero_rate_by_year"]["5y"] = 0.03 + rate_move
    previous = {**prev(0.0671 - drift, 0.1775), "valuation_date": (VD - timedelta(days=gap_days)).isoformat(), "zero_rate_5y": "0.03", "div_yield_5y": "0.025"}
    c = refresh.post_checks(cal, pricing_metrics(coupon=0.0671), VD, previous)["coupon_drift"]
    assert c["passed"] is expected, c["detail"]
    assert c["limit_bp"] == pytest.approx(min(150.0 * max(1.0, gap_days / 7) ** 0.5, 300.0))


def test_a_reviewed_coupon_drift_is_accepted_for_its_date_only_and_recorded(repo):
    assert refresh.run(make_ctx(repo), FAKES)["status"] == "ok"
    write_json(repo / "data" / "processed" / "market_20261030.json", {"valuation_date": NEW_VD.isoformat()})
    impls = new_date_impls(NEW_VD, coupon=0.0900, coupon_quoted=0.067)  # +229 bp in one week, vol unchanged
    refused = refresh.run(make_ctx(repo, date=NEW_VD, skip_analyses=False), impls)
    assert refused["status"] == "failed" and "coupon_drift" in refused["reason"]
    other_day = refresh.run(make_ctx(repo, date=NEW_VD, skip_analyses=False, accept_coupon_drift=VD), impls)
    assert other_day["status"] == "failed"  # an --accept-coupon-drift value names one valuation date
    accepted = refresh.run(make_ctx(repo, date=NEW_VD, skip_analyses=False, accept_coupon_drift=NEW_VD), impls)
    assert accepted["status"] == "ok", accepted["reason"]
    assert accepted["accepted_checks"] == {"coupon_drift": "--accept-coupon-drift 2026-10-30"}
    archived = json.loads((repo / "results" / "history" / "20261030" / "archived.json").read_text())
    assert archived["accepted_checks"] == {"coupon_drift": "--accept-coupon-drift 2026-10-30"}


def test_only_docs_updates_the_docs_block_and_the_health_check_follows_the_documents(repo):
    """A stale render recorded by a refresh, then `--only docs` after the template is fixed: the status file's docs block says so,
    and health_check's docs row (built from the banners on disk) is ok again."""
    write_template(repo, "README.md.tmpl", README_TEMPLATE + FAILING_ASSERTION)
    (repo / "README.md").write_text("previous rendering\n")
    assert refresh.run(make_ctx(repo, skip_analyses=False), {**FAKES, "analyses": staged_pricing(0.068)})["docs"]["status"] == "stale"
    row = health_check.docs_row(repo / "results", repo)
    assert not row["ok"] and row["warning"] and "README.md" in row["detail"] and row["last_date"] == TODAY.isoformat()
    assert "assertion failed" in row["detail"]
    write_template(repo, "README.md.tmpl", README_TEMPLATE)
    status = refresh.run(make_ctx(repo, only="docs"))
    assert status["status"] == "ok" and "Stale document" not in readme(repo)
    docs = json.loads((repo / "results" / refresh.STATUS_FILE).read_text())["docs"]
    assert docs["status"] == "ok" and docs["updated_by"] == "--only docs" and docs["written"] == {"README.md": "written"}
    assert health_check.docs_row(repo / "results", repo)["ok"]
    running = json.loads((repo / "results" / refresh.STATUS_FILE).read_text())
    write_json(repo / "results" / refresh.STATUS_FILE, {**running, "status": "running"})
    assert refresh.update_status_docs(make_ctx(repo), {"status": "ok"}) is False


def test_health_check_rows_for_the_failure_record_a_running_refresh_and_consistency(repo, capsys, monkeypatch):
    from datetime import datetime, timedelta

    results, processed = repo / "results", repo / "data" / "processed"
    assert refresh.run(make_ctx(repo), FAKES)["status"] == "ok"
    status = json.loads((results / refresh.STATUS_FILE).read_text())
    now = datetime.fromisoformat(status["finished_at"])
    assert health_check.refresh_row(results, TODAY, 10, now)["ok"]
    # a failure committed by the GitHub route, newer than the status file: fails, first line of the reason only
    write_json(results / refresh.REFRESH_FAILURE_FILE, {"finished_at": "2099-01-01T00:00:00+00:00", "failed_step": "calibrate", "attempted_valuation_date": "2026-10-30", "reason": "boom\nTraceback line"})
    row = health_check.refresh_row(results, TODAY, 10, now)
    assert not row["ok"] and "failed at the calibrate step" in row["detail"] and "boom (+1 more lines)" in row["detail"] and "Traceback" not in row["detail"]
    (results / refresh.REFRESH_FAILURE_FILE).unlink()
    # a refresh under way is judged on the run before it, until it is RUNNING_STALE_HOURS old
    write_json(results / refresh.STATUS_FILE, {"status": "running", "started_at": status["finished_at"], "pid": 1, "previous_run": {k: status[k] for k in ("status", "valuation_date", "finished_at")}})
    row = health_check.refresh_row(results, TODAY, 10, now)
    assert row["ok"] and "a refresh is running" in row["detail"]
    row = health_check.refresh_row(results, TODAY, 10, now + timedelta(hours=refresh.RUNNING_STALE_HOURS + 1))
    assert not row["ok"] and "died without cleaning up" in row["detail"]
    write_json(results / refresh.STATUS_FILE, status)
    # consistency: the pointer must name the published calibration
    assert health_check.consistency_row(processed, results)["ok"]
    write_json(processed / "market_20261030.json", {"valuation_date": "2026-10-30"})
    write_json(processed / "market_latest.json", {"valuation_date": "2026-10-30", "file": "market_20261030.json"})
    row = health_check.consistency_row(processed, results)
    assert not row["ok"] and not row.get("warning") and "names 2026-10-30" in row["detail"]
    write_json(processed / "market_latest.json", {"valuation_date": VD.isoformat(), "file": "market_20261023.json"})
    write_json(results / refresh.STATUS_FILE, {**status, "valuation_date": "2026-10-16"})
    row = health_check.consistency_row(processed, results)
    assert not row["ok"] and row["warning"]
    # a warning alone: exit code 0 by default, N with --warnings-exit-code N; the table shows one line per row
    report = {"ok": True, "warnings": ["consistency"], "checked_at": "now", "rows": [health_check.row("x", False, "first\nsecond\nthird", warning=True)]}
    table = health_check.format_table(report)
    assert "first (+2 more lines)" in table and "second" not in table and "overall: ok, 1 warning (consistency)" in table
    monkeypatch.setattr(health_check, "collect", lambda **kw: report)
    assert health_check.main(["--no-network"]) == 0 and health_check.main(["--no-network", "--warnings-exit-code", "2"]) == 2
    capsys.readouterr()


def test_a_degraded_basket_ticker_does_not_fail_the_fetch_but_the_index_does(repo, monkeypatch):
    from autocall.data import ecb, eurex_api, stoxx_files, yahoo

    monkeypatch.setattr(eurex_api, "fetch_missing_days", lambda root: [])
    monkeypatch.setattr(stoxx_files, "fetch_frozen_if_missing", lambda root: False)
    monkeypatch.setattr(stoxx_files, "fetch", lambda root: {"h_3msx5e.txt": {"ok": True, "changed": True}})
    monkeypatch.setattr(ecb, "incremental_start", lambda processed: "2026-09-01")
    monkeypatch.setattr(ecb, "fetch", lambda start_period, root: {"yc_aaa.csv": {"ok": True, "changed": False}})
    monkeypatch.setattr(yahoo, "fetch_frozen_if_missing", lambda root: {"SX5T.Z": {"ok": True, "changed": False, "skipped": "frozen series"}})
    entries = {"^STOXX50E": {"ok": True, "changed": True}, "TTE.PA": {"ok": True}, "MC.PA": {"ok": True}, "SAN.PA": {"ok": False, "detail": "empty history"}}
    monkeypatch.setattr(yahoo, "fetch", lambda root: dict(entries))
    ctx = make_ctx(repo, skip_fetch=False)
    out = refresh.step_fetch(ctx)
    assert out["yahoo"]["status"] == "degraded" and out["yahoo"]["failed"] == ["SAN.PA"] and "kept from the processed files" in out["yahoo"]["detail"]
    assert out["eurex"]["detail"].startswith("0 business dates attempted, 0 with files written")
    entries["^STOXX50E"] = {"ok": False, "detail": "empty history"}
    with pytest.raises(RefreshError, match="yahoo"):
        refresh.step_fetch(make_ctx(repo, skip_fetch=False))


def test_subprocess_output_is_kept_in_the_run_log_folder(repo):
    write_fake_analyses(repo)
    status = refresh.run(make_ctx(repo, skip_analyses=False), FAKES)
    assert status["status"] == "ok", status["reason"]
    logs = repo / status["logs"]
    assert logs.parent == repo / "results" / refresh.LOGS_DIR and {p.stem for p in logs.glob("*.log")} >= {Path(s).stem for s in refresh.ANALYSIS_SCRIPTS}


# SIGTERM, concurrent runs, the consistency row during a run
def test_sigterm_through_main_records_the_interrupt_and_a_second_one_cannot_cut_the_clean_up(repo, monkeypatch):
    import signal

    for name, value in (("ROOT", repo), ("RESULTS", repo / "results"), ("DATA_PROCESSED", repo / "data" / "processed"), ("DATA_RAW", repo / "data" / "raw")):
        monkeypatch.setattr(refresh, name, value)
    handler_before = signal.getsignal(signal.SIGTERM)

    def fetch_then_sigterm(ctx: Context) -> dict:
        assert signal.getsignal(signal.SIGTERM) is refresh.raise_interrupted  # the handler is installed: a SIGTERM without it would kill pytest
        signal.raise_signal(signal.SIGTERM)  # launchd stopping the job
        raise AssertionError("SIGTERM did not interrupt the step")

    original = refresh.write_failure_record

    def second_sigterm_while_cleaning_up(ctx: Context, status: dict) -> None:
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
        signal.raise_signal(signal.SIGTERM)  # the forward of the wrapper, or a shutdown signalling every process
        original(ctx, status)

    monkeypatch.setitem(refresh.STEP_IMPLS, "fetch", fetch_then_sigterm)
    monkeypatch.setattr(refresh, "write_failure_record", second_sigterm_while_cleaning_up)
    assert refresh.main(["--skip-tests"]) == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) == handler_before
    status = json.loads((repo / "results" / refresh.STATUS_FILE).read_text())
    assert status["status"] == "failed" and status["reason"] == "fetch: interrupted (Interrupted: signal SIGTERM)"
    assert json.loads((repo / "results" / refresh.REFRESH_FAILURE_FILE).read_text())["failed_step"] == "fetch"
    assert not list((repo / "results").glob(".refresh-*"))


def test_a_status_from_github_keeps_the_pid_and_age_rule_where_no_lock_exists(repo):
    """The run lock decides for a status written on this machine (tests below); a status that comes from GitHub, or whose host
    is unknown, has no lock to probe: a live pid started less than RUNNING_STALE_HOURS ago refuses a full run."""
    import os
    from datetime import timedelta

    status_path = repo / "results" / refresh.STATUS_FILE
    write_json(status_path, {"status": "running", "host": "github-actions", "pid": os.getppid(), "started_at": refresh.utc_now().isoformat()})
    before = {p.relative_to(repo): p.read_bytes() for p in repo.rglob("*") if p.is_file()}
    status = refresh.run(make_ctx(repo), FAKES)
    assert status["status"] == "failed" and status["refused"] and "another refresh is running" in status["reason"]
    assert {p.relative_to(repo): p.read_bytes() for p in repo.rglob("*") if p.is_file()} == before
    assert refresh.run(make_ctx(repo, only="docs"))["status"] == "ok"  # --only looks at the lock alone, and it is free
    # older than RUNNING_STALE_HOURS, or a dead pid: a run killed without cleaning up, repaired by the next run
    old = refresh.utc_now() - timedelta(hours=refresh.RUNNING_STALE_HOURS + 1)
    write_json(status_path, {"status": "running", "host": "github-actions", "pid": os.getppid(), "started_at": old.isoformat()})
    assert refresh.run(make_ctx(repo), FAKES)["status"] == "ok"
    write_json(status_path, {"status": "running", "host": "github-actions", "pid": 99999999, "started_at": refresh.utc_now().isoformat()})
    assert refresh.run(make_ctx(repo, force=True), FAKES)["status"] == "ok"


def test_the_consistency_row_accepts_a_moved_pointer_while_a_refresh_is_running(repo):
    from datetime import datetime, timedelta, timezone

    results, processed = repo / "results", repo / "data" / "processed"
    assert refresh.run(make_ctx(repo), FAKES)["status"] == "ok"
    write_json(processed / "market_20261030.json", {"valuation_date": "2026-10-30"})
    write_json(processed / "market_latest.json", {"valuation_date": "2026-10-30", "file": "market_20261030.json"})
    started = datetime(2026, 11, 2, 6, 30, tzinfo=timezone.utc)
    write_json(results / refresh.STATUS_FILE, {"status": "running", "pid": 1, "started_at": started.isoformat()})
    row = health_check.consistency_row(processed, results, started + timedelta(minutes=95))  # the 09:00 health check, a slow run
    assert row["ok"] and "a refresh is running since" in row["detail"]
    row = health_check.consistency_row(processed, results, started + timedelta(hours=refresh.RUNNING_STALE_HOURS + 1))
    assert not row["ok"] and "names 2026-10-30" in row["detail"]


# Run lock
HOLDER_SCRIPT = (
    "import sys, time\n"
    "from autocall import runlock\n"
    "lock = runlock.RunLock(sys.argv[1], purpose='test holder').acquire()\n"
    "print('held', flush=True)\n"
    "time.sleep(600)\n"
)


@contextlib.contextmanager
def lock_holder(path: Path):
    """A separate process holding the run lock at `path`, like a refresh in another terminal; killed on exit."""
    proc = subprocess.Popen([sys.executable, "-c", HOLDER_SCRIPT, str(path)], stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "held", "the holder process never took the lock"
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdout.close()


def tree(repo: Path) -> dict[Path, bytes]:
    return {p.relative_to(repo): p.read_bytes() for p in repo.rglob("*") if p.is_file()}


def running_status(started: datetime, pid: int, host: str | None = "local") -> dict:
    return {"status": "running", "host": host, "pid": pid, "started_at": started.isoformat(), "valuation_date": None}


def test_a_suspended_holder_refuses_a_run_with_a_seven_hour_old_status_and_sigkill_frees_the_lock_at_once(repo, monkeypatch):
    """A laptop asleep (or a holder stopped with SIGSTOP) for more than 6 hours still holds its lock: a second run refuses,
    writing nothing. SIGKILL frees the lock at once, however recent the status: the next run repairs and goes on."""
    monkeypatch.delenv(runlock.HOLDER_ENV, raising=False)
    results = repo / "results"
    with lock_holder(results / runlock.LOCK_NAME) as holder:
        write_json(results / refresh.STATUS_FILE, running_status(refresh.utc_now() - timedelta(hours=7), holder.pid))
        dead_staging = results / f".refresh-20261026T063000Z-{holder.pid}"
        (dead_staging / "metrics").mkdir(parents=True)
        os.kill(holder.pid, signal.SIGSTOP)
        before = tree(repo)
        for ctx in (make_ctx(repo), make_ctx(repo, only="docs")):
            status = refresh.run(ctx, FAKES)
            assert status["status"] == "failed" and status["refused"] and status["reason"].startswith("start: ")
        assert "another refresh is running" in refresh.run(make_ctx(repo), FAKES)["reason"] and "lock held" in refresh.run(make_ctx(repo), FAKES)["reason"]
        assert tree(repo) == before  # nothing written, the holder's staging folder untouched
        os.kill(holder.pid, signal.SIGKILL)
        holder.wait()
        write_json(results / refresh.STATUS_FILE, running_status(refresh.utc_now(), holder.pid))  # a status minutes old: the lock decides
        status = refresh.run(make_ctx(repo), FAKES)
    assert status["status"] == "ok", status["reason"]
    assert any("staging folder of a dead run" in r for r in status["repairs"]) and not dead_staging.exists()
    assert not runlock.is_held(results / runlock.LOCK_NAME) and (results / runlock.LOCK_NAME).exists()  # released, never deleted


def test_running_elsewhere_judges_a_local_status_by_the_lock_not_by_its_age(repo):
    """Lock held by the run of the status (the lock record names its pid): alive, whatever its age. Lock held by another pid:
    the run of the status is dead and the lock is another writer's, which `run` may wait for."""
    ctx = make_ctx(repo)
    status_path = repo / "results" / refresh.STATUS_FILE
    for age_hours in (0, 7, 30):
        write_json(status_path, running_status(refresh.utc_now() - timedelta(hours=age_hours), os.getppid()))
        assert refresh.running_elsewhere(ctx) is None  # lock free: the run is dead, whatever its age and its pid
    with runlock.RunLock(repo / "results" / runlock.LOCK_NAME, "test").acquire():
        for age_hours in (0, 7, 30):
            write_json(status_path, running_status(refresh.utc_now() - timedelta(hours=age_hours), os.getpid()))
            why = refresh.running_elsewhere(ctx)
            assert why is not None and "another refresh is running" in why and "lock held" in why
            write_json(status_path, running_status(refresh.utc_now() - timedelta(hours=age_hours), 99999999))
            assert refresh.running_elsewhere(ctx) is None


def test_every_run_but_a_dry_run_takes_the_lock_and_a_refusal_exits_1(repo, monkeypatch, capsys):
    for name, value in (("ROOT", repo), ("RESULTS", repo / "results"), ("DATA_PROCESSED", repo / "data" / "processed"), ("DATA_RAW", repo / "data" / "raw")):
        monkeypatch.setattr(refresh, name, value)
    with runlock.RunLock(repo / "results" / runlock.LOCK_NAME, "another terminal").acquire():
        before = tree(repo)
        for ctx in (make_ctx(repo), make_ctx(repo, only="checks")):
            status = refresh.run(ctx, FAKES)
            assert status["refused"] and "another process holds the run lock results/.refresh.lock" in status["reason"] and "another terminal" in status["reason"]
        assert refresh.run(make_ctx(repo, dry_run=True))["status"] == "ok"  # a dry run writes nothing and takes nothing
        assert refresh.main(["--only", "docs"]) == 1 and "refused" in capsys.readouterr().out
        assert tree(repo) == before and not (repo / "results" / refresh.STATUS_FILE).exists()
    assert refresh.main(["--only", "docs"]) == 0


def test_the_lock_is_taken_before_the_status_file_held_for_the_whole_run_and_released_after_a_failure(repo, monkeypatch):
    monkeypatch.delenv(runlock.HOLDER_ENV, raising=False)
    lock = repo / "results" / runlock.LOCK_NAME
    held_at_write: list[bool] = []
    real_write_json = refresh.write_json

    def write_json_watching_the_lock(path, data):
        held_at_write.append(runlock.is_held(lock))
        real_write_json(path, data)

    monkeypatch.setattr(refresh, "write_json", write_json_watching_the_lock)
    held_in_step: list[bool] = []

    def failing_checks(ctx: Context) -> dict:
        held_in_step.append(runlock.is_held(lock))
        raise RefreshError("tests red")

    assert not lock.exists()
    status = refresh.run(make_ctx(repo), {**FAKES, "checks": failing_checks})
    assert status["status"] == "failed" and held_in_step == [True]
    assert held_at_write and all(held_at_write)  # the running status, the final status and the failure record: all under the lock
    assert lock.exists() and not runlock.is_held(lock)  # never deleted, released at the end
    assert not list((repo / "results").glob(".refresh-*"))
    assert runlock.HOLDER_ENV not in os.environ


def test_the_children_of_a_run_recognise_its_lock_instead_of_refusing(repo, monkeypatch):
    monkeypatch.delenv(runlock.HOLDER_ENV, raising=False)
    lock_path = repo / "results" / runlock.LOCK_NAME
    child = repo / "scripts" / "lock_child.py"
    child.write_text(
        "import sys\n"
        "from autocall import runlock\n"
        "try:\n"
        "    with runlock.hold(sys.argv[1]) as lock:\n"
        "        print('inherited' if lock is None else 'took the lock')\n"
        "except runlock.LockBusy as e:\n"
        "    print('refused: ' + str(e))\n"
        "    sys.exit(3)\n"
    )
    seen: dict = {}

    def fetch_with_children(ctx: Context) -> dict:
        ok_step("fetch")(ctx)
        seen["child"] = refresh.run_subprocess(ctx, [ctx.python, child, lock_path], "child")["tail"]
        seen["env"] = os.environ.get(runlock.HOLDER_ENV)
        bare = {k: v for k, v in os.environ.items() if k != runlock.HOLDER_ENV}  # a stranger: same lock, no holder variable
        seen["stranger"] = subprocess.run([sys.executable, str(child), str(lock_path)], env=bare, capture_output=True, text=True)
        return {"fake": "fetch"}

    status = refresh.run(make_ctx(repo), {**FAKES, "fetch": fetch_with_children})
    assert status["status"] == "ok", status["reason"]
    assert seen["child"] == "inherited" and seen["env"] == str(os.getpid())
    assert seen["stranger"].returncode == 3 and "refused" in seen["stranger"].stdout
    assert runlock.HOLDER_ENV not in os.environ  # the variable lives only as long as the run


def test_health_check_rates_a_seven_hour_running_status_by_the_lock(repo):
    """With the lock held a 7-hour-old status is a run alive (a laptop asleep); with the lock free it is a run that died, at once.
    The probe writes nothing. A status without a local host (GitHub) keeps the 6-hour rule."""
    results, processed = repo / "results", repo / "data" / "processed"
    assert refresh.run(make_ctx(repo), FAKES)["status"] == "ok"
    done = json.loads((results / refresh.STATUS_FILE).read_text())
    now = datetime.fromisoformat(done["finished_at"])
    previous = {k: done[k] for k in ("status", "valuation_date", "finished_at")}
    # the pid of the run that holds the lock below (this process), as a refresh writes it: its status and its lock record name
    # the same pid (a lock held by another pid is another writer's)
    running = {**running_status(now - timedelta(hours=7), os.getpid()), "previous_run": previous}
    write_json(results / refresh.STATUS_FILE, running)
    write_json(processed / "market_20261030.json", {"valuation_date": "2026-10-30"})
    write_json(processed / "market_latest.json", {"valuation_date": "2026-10-30", "file": "market_20261030.json"})
    lock = runlock.RunLock(results / runlock.LOCK_NAME, "test").acquire()
    try:
        before = tree(repo)
        row = health_check.refresh_row(results, TODAY, 10, now)
        assert row["ok"] and "a refresh is running, lock held" in row["detail"]
        row = health_check.consistency_row(processed, results, now)
        assert row["ok"] and "lock held" in row["detail"]
        assert tree(repo) == before
    finally:
        lock.release()
    row = health_check.refresh_row(results, TODAY, 10, now)
    assert not row["ok"] and "died without cleaning up" in row["detail"] and ".refresh.lock is free" in row["detail"]
    row = health_check.consistency_row(processed, results, now)
    assert not row["ok"] and "names 2026-10-30" in row["detail"]
    # no lock to probe on a status from GitHub: the age rule
    write_json(results / refresh.STATUS_FILE, {**running, "host": "github-actions"})
    assert health_check.refresh_row(results, TODAY, 10, now)["ok"] is False
    write_json(results / refresh.STATUS_FILE, {**running, "host": "github-actions", "started_at": (now - timedelta(hours=1)).isoformat()})
    assert health_check.refresh_row(results, TODAY, 10, now)["ok"] is True


SHORT_WRITER = (
    "import sys, time\n"
    "from autocall import runlock\n"
    "lock = runlock.RunLock(sys.argv[1], purpose='fetch_data.py fetch').acquire()\n"
    "print('held', flush=True)\n"
    "time.sleep(float(sys.argv[2]))\n"
)


@contextlib.contextmanager
def short_writer(path: Path, seconds: float):
    """A separate process holding the run lock for `seconds`, like the daily Eurex fetch of ops/run_health_check.sh."""
    proc = subprocess.Popen([sys.executable, "-c", SHORT_WRITER, str(path), str(seconds)], stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "held", "the writer process never took the lock"
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdout.close()


def test_a_full_run_waits_for_a_short_writer_with_lock_wait_and_refuses_another_refresh_at_once(repo, monkeypatch, capsys):
    """launchd starts the jobs missed while the Mac slept together at wake-up: the daily Eurex fetch (seconds under the lock)
    and the Monday slot. Without a wait the slot is refused and lost; with --lock-wait-minutes it starts once the fetch is
    done. --only never waits, a lock held past the wait refuses, and a refresh running is refused at once whatever the wait."""
    monkeypatch.delenv(runlock.HOLDER_ENV, raising=False)
    monkeypatch.setattr(refresh, "LOCK_POLL_S", 0.2)
    lock = repo / "results" / runlock.LOCK_NAME
    with short_writer(lock, 30):
        before = tree(repo)
        assert refresh.run(make_ctx(repo), FAKES)["refused"]
        assert refresh.run(make_ctx(repo, only="docs", lock_wait_s=60), FAKES)["refused"]
        t0 = time.monotonic()
        status = refresh.run(make_ctx(repo, lock_wait_s=1.0), FAKES)
        assert status["refused"] and "(waited" in status["reason"] and "fetch_data.py fetch" in status["reason"] and time.monotonic() - t0 >= 1.0
        assert tree(repo) == before
    capsys.readouterr()
    # held 3 s: the run finds the lock held (it announces its wait) even when a loaded machine delays it after the writer took the
    # lock; no wall-clock bound on the wait itself (the gate runs on a machine the refresh's Monte Carlo has just loaded)
    with short_writer(lock, 3.0):
        status = refresh.run(make_ctx(repo, lock_wait_s=60), FAKES)
    assert status["status"] == "ok", status["reason"]
    assert "waiting up to 1 minutes" in capsys.readouterr().out
    assert not runlock.is_held(lock)
    with lock_holder(lock) as holder:  # a refresh running (status running on this machine, lock held): refused at once
        write_json(repo / "results" / refresh.STATUS_FILE, running_status(refresh.utc_now(), holder.pid))
        status = refresh.run(make_ctx(repo, lock_wait_s=60), FAKES)
        # at once: no wait announced, none recorded (deterministic; no wall-clock bound)
        assert status["refused"] and "another refresh is running" in status["reason"] and "(waited" not in status["reason"]
        assert "waiting up to" not in capsys.readouterr().out
    assert refresh.parse_args([]).lock_wait_minutes == 0 and refresh.parse_args(["--lock-wait-minutes", "15"]).lock_wait_minutes == 15


def test_a_stale_running_status_does_not_make_a_short_writer_look_like_a_refresh_running(repo, monkeypatch, capsys):
    """The status of a refresh that died still says "running" while the daily Eurex fetch holds the lock: the slot waits for the
    fetch (--lock-wait-minutes), as with no status at all, instead of being refused as if a refresh were running;
    startup_repairs then cleans up after the dead run."""
    monkeypatch.delenv(runlock.HOLDER_ENV, raising=False)
    monkeypatch.setattr(refresh, "LOCK_POLL_S", 0.2)
    lock = repo / "results" / runlock.LOCK_NAME
    write_json(repo / "results" / refresh.STATUS_FILE, running_status(refresh.utc_now() - timedelta(minutes=50), 99999999))
    capsys.readouterr()
    with short_writer(lock, 3.0):
        status = refresh.run(make_ctx(repo, lock_wait_s=60), FAKES)
    assert status["status"] == "ok", status["reason"]
    assert "waiting up to 1 minutes" in capsys.readouterr().out and not runlock.is_held(lock)


def test_health_check_judges_a_stale_running_status_under_another_writers_lock_as_running_elsewhere_does(repo):
    """The rule of `running_elsewhere` in health_check's refresh row: a "running" status whose run died while another process
    holds the lock is a dead run, not a refresh running; the holder's own status is still alive."""
    results = repo / "results"
    now = refresh.utc_now()
    with runlock.RunLock(results / runlock.LOCK_NAME, "daily eurex fetch").acquire():
        write_json(results / refresh.STATUS_FILE, running_status(refresh.utc_now() - timedelta(minutes=50), 99999999))
        assert health_check.run_alive(results, json.loads((results / refresh.STATUS_FILE).read_text()), now) == (False, health_check.LOCK_OTHER)
        row = health_check.refresh_row(results, TODAY, 10, now)
        assert not row["ok"] and "died without cleaning up" in row["detail"] and f"is held by another writer (pid {os.getpid()})" in row["detail"]
        write_json(results / refresh.STATUS_FILE, running_status(refresh.utc_now() - timedelta(hours=30), os.getpid()))
        assert health_check.run_alive(results, json.loads((results / refresh.STATUS_FILE).read_text()), now) == (True, "lock held")


def test_the_subprocesses_of_a_run_never_see_the_backup_destination_or_the_ping_url(repo, monkeypatch):
    """The launchd plists name AUTOCALL_BACKUP_DIR: inherited by the pytest gate, an unplugged backup disk would fail the
    `backup` row the health-check tests compute, and with it the refresh. The run's subprocesses never get it."""
    monkeypatch.setenv("AUTOCALL_BACKUP_DIR", str(repo / "unplugged"))
    monkeypatch.setenv("AUTOCALL_PING_URL", "https://ping.test/never")
    code = "import os; print(os.environ.get('AUTOCALL_BACKUP_DIR'), os.environ.get('AUTOCALL_PING_URL'), os.environ.get('MPLBACKEND'))"
    out = refresh.run_subprocess(make_ctx(repo), [sys.executable, "-c", code], "env")
    assert out["tail"].strip() == "None None Agg"
    assert set(refresh.CHILD_ENV_DROPPED) == {"AUTOCALL_BACKUP_DIR", "AUTOCALL_PING_URL"}


# Contracts shared by refresh, health_check and the app
CONTRACT_NAMES = (
    "STATUS_FILE",
    "REFRESH_FAILURE_FILE",
    "RENDERED_DOCS",
    "RENDERED_DOCS_FR",
    "STALE_BANNER",
    "STALE_BANNER_FR",
    "STALE_BANNER_RE",
    "RUNNING_STALE_HOURS",
    "SHOWN_EN",
    "SHOWN_FR",
)


def test_each_contract_constant_is_assigned_once_in_src_and_scripts():
    """app/ is outside this search: the app imports these constants, and tests/test_app.py checks that it holds the same objects."""
    sources = [*sorted((ROOT / "src").rglob("*.py")), *sorted((ROOT / "scripts").glob("*.py"))]
    for name in CONTRACT_NAMES:
        assignment = re.compile(rf"^{name}\s*(?::[^=\n]+)?=(?!=)", re.MULTILINE)
        hits = [p.relative_to(ROOT).as_posix() for p in sources if assignment.search(p.read_text(encoding="utf-8"))]
        assert hits == ["src/autocall/refresh_contract.py"], f"{name} is assigned in {hits}"


def test_refresh_and_health_check_import_the_contract_instead_of_copying_it():
    assert refresh_contract.__doc__.startswith("Contracts shared by refresh, health_check and the app; change them here only")
    for name in CONTRACT_NAMES:
        assert getattr(refresh, name) is getattr(refresh_contract, name), name
    for name in ("STATUS_FILE", "REFRESH_FAILURE_FILE", "RENDERED_DOCS", "STALE_BANNER_RE", "RUNNING_STALE_HOURS", "shown_in_language"):
        assert getattr(health_check, name) is getattr(refresh_contract, name), name
    assert refresh.shown_in_language is refresh_contract.shown_in_language and refresh.shown_phrase is refresh_contract.shown_phrase
    source = (ROOT / "scripts" / "health_check.py").read_text(encoding="utf-8")
    assert "from refresh import" not in source and "import refresh\n" not in source  # no sys.path import of the refresh script for these names
    assert refresh_contract.STATUS_FILE == "refresh_status.json" and refresh_contract.REFRESH_FAILURE_FILE == "refresh_failure.json"
    assert refresh_contract.STALE_BANNER_RE.match(refresh_contract.STALE_BANNER.format(shown="valuation date 2026-10-22", failed_on="2026-10-26"))


def test_the_staleness_thresholds_of_the_snapshot_the_health_checks_and_the_refresh_are_equal():
    """snapshot.py (`is_stale`, the app banner), autocall.data.health (series and snapshot rows) and the refresh (health step)
    each judge '10 business days'; they are three constants, so one identity test keeps them one number."""
    from autocall.data import health
    from autocall.market import snapshot

    assert snapshot.STALE_THRESHOLD_BUSINESS_DAYS == health.STALE_AFTER_BUSINESS_DAYS == refresh.STALE_AFTER_BUSINESS_DAYS == health_check.STALE_AFTER_BUSINESS_DAYS


def test_the_lock_file_is_git_ignored_and_the_makefile_has_a_backup_target():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "results/.refresh.lock" in ignored
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert re.search(r"^backup:.*\n\tuv run --frozen python scripts/backup_raw.py backup$", makefile, re.MULTILINE)


# Gate with the app tests, archived-date calibration, point in time, changes.json
def seed_surrogate(repo: Path) -> dict[str, str]:
    """A fake results/surrogate (model.json, model.pt); returns the sha256 of each file."""
    folder = repo / "results" / "surrogate"
    folder.mkdir(parents=True)
    (folder / "model.json").write_text('{"fake": true}\n')
    (folder / "model.pt").write_bytes(b"fake weights")
    return digest(folder)


def test_staging_seeds_the_surrogate_read_only_and_swap_in_never_moves_it_back(repo):
    before = seed_surrogate(repo)
    ctx = make_ctx(repo)
    staging = ctx.staging = refresh.make_staging(ctx)
    try:
        assert refresh.SEEDED_READONLY == ("surrogate",) and "surrogate" not in refresh.STAGED_DIRS
        assert digest(staging / "surrogate") == before
        assert not os.access(staging / "surrogate" / "model.pt", os.W_OK)  # a staged child cannot rewrite the model
        assert sorted(refresh.swap_in(ctx)) == ["figures", "metrics"]
        assert digest(repo / "results" / "surrogate") == before and (staging / "surrogate" / "model.json").exists()
        assert not (repo / "results" / "surrogate.previous").exists()
    finally:
        shutil.rmtree(staging)  # read-only files in a writable folder: removable
    assert not staging.exists()


def test_the_gate_runs_with_the_gate_variable_the_staged_results_and_the_seeded_surrogate(repo):
    """End to end: the pytest gate sees AUTOCALL_REFRESH_GATE=1 and the staged results with the surrogate; the live model is
    untouched, never swapped, never archived."""
    before = seed_surrogate(repo)
    (repo / "tests").mkdir()
    (repo / "tests" / "test_gate_env.py").write_text(
        "import os\n"
        "from pathlib import Path\n\n\n"
        "def test_the_gate_environment():\n"
        "    assert os.environ.get('AUTOCALL_REFRESH_GATE') == '1'\n"
        "    staged = Path(os.environ['AUTOCALL_RESULTS_DIR'])\n"
        "    assert staged.name.startswith('.refresh-')\n"
        "    assert (staged / 'surrogate' / 'model.json').read_text() == '{\"fake\": true}\\n'\n"
    )
    status = refresh.run(make_ctx(repo, skip_tests=False), FAKES)
    assert status["status"] == "ok", status["reason"]
    assert status["checks"]["post"]["tests"]["files"] == ["tests/test_gate_env.py"] and "1 passed" in status["checks"]["post"]["tests"]["detail"]
    assert digest(repo / "results" / "surrogate") == before
    hist = repo / "results" / "history" / "20261023"
    assert sorted(p.name for p in hist.iterdir()) == ["archived.json", "figures_manifest.json", "metrics"]
    assert not (hist / "metrics" / "surrogate").exists() and not list((repo / "results").glob("surrogate.*"))
    assert not list((repo / "results").glob(".refresh-*"))


def test_a_staged_pricing_without_coupon_solved_fails_the_gate(repo):
    """The post-checks read the staged pricing.json: a file without coupon_solved fails the run and nothing is published."""
    before = digest(repo / "results" / "metrics")

    def analyses(ctx: Context) -> dict:
        staged = pricing_metrics()
        del staged["coupon_solved"]
        write_json(ctx.staging / "metrics" / "pricing.json", staged)
        ctx.produced.add("analyses")
        return {"fake": "analyses"}

    status = refresh.run(make_ctx(repo, skip_analyses=False), {**FAKES, "analyses": analyses})
    assert status["status"] == "failed" and status["reason"].startswith("checks: post-checks failed") and "coupon_solved" in status["reason"]
    assert digest(repo / "results" / "metrics") == before and not (repo / "results" / "history").exists()


# Archived-date calibration
FAKE_CALIBRATE_MARKET = """
import json, os, sys
from dataclasses import replace
from pathlib import Path

REPO, FAKE = Path({repo!r}), Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import calibrate_market as cm  # the real script: planning, publication, --report and the run lock; the calibration is a stand-in
from autocall.market import snapshot as snapshot_module
from autocall.market.eurex import list_available_dates
from autocall.market.snapshot import Calibration, MarketSnapshot
from autocall.results import save_metrics


class FitStub:
    rmse_vol, weighted_rmse_vol, max_abs_err_vol = 0.0012, 0.0011, 0.004


SNAP = MarketSnapshot.from_json(REPO / "data" / "processed" / "market_20261023.json")  # read only
FAILS = set(filter(None, os.environ.get("FAKE_CALIBRATION_FAILS", "").split(",")))
METRICS = json.loads((FAKE / "scripts" / "fake_calibration_metrics.json").read_text())


def calibrate(d):
    if d.isoformat() in FAILS:
        raise ValueError(f"no spot for {{d}}")
    return Calibration(replace(SNAP, valuation_date=d), {{}}, {{"svi_theta": FitStub()}}, [], [], "sx5e_history")


def publish(cal, t_cal):
    save_metrics("calibration", {{**METRICS, "valuation_date": cal.snapshot.valuation_date.isoformat()}})


cm.PROCESSED_DIR = FAKE / "data" / "processed"
cm.calibrate = calibrate
cm.list_available_dates = lambda: list_available_dates(FAKE / "data" / "raw" / "eurex")
cm.write_metrics_and_figures = publish
cm.arbitrage_check = snapshot_module.arbitrage_check = lambda surface, **kw: {{"passed": True}}
cm.lock_path = lambda: FAKE / "results" / ".refresh.lock"  # the refresh's own lock: recognised through AUTOCALL_RUNLOCK_HOLDER
cm.main(sys.argv[1:])
"""
ARCHIVE = (date(2026, 10, 26), date(2026, 10, 27), date(2026, 10, 28))
AFTER = date(2026, 10, 29)  # archived, but after --date: never processed


def fake_archive(repo: Path, dates) -> None:
    """Eurex folders that `list_available_dates` takes for snapshots (overview.json and an oesx file); their content is never read."""
    for d in dates:
        folder = repo / "data" / "raw" / "eurex" / d.strftime("%Y%m%d")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "overview.json").write_text("{}")
        (folder / "oesx_detail_20261218.json").write_text("{}")


def calibrate_market_repo(repo: Path) -> Path:
    if not (ROOT / "data" / "processed" / "market_20261023.json").exists():
        pytest.skip("needs the committed snapshot data/processed/market_20261023.json")
    (repo / "scripts" / "calibrate_market.py").write_text(FAKE_CALIBRATE_MARKET.format(repo=str(ROOT)))
    (repo / "scripts" / "fake_calibration_metrics.json").write_text(json.dumps(calibration_metrics()))
    fake_archive(repo, (*ARCHIVE, AFTER))
    return repo


def analyses_for(vd: date):
    def analyses(ctx: Context) -> dict:
        write_json(ctx.staging / "metrics" / "pricing.json", pricing_metrics(vd))
        ctx.produced.add("analyses")
        return {"fake": "analyses"}

    return analyses


def test_the_calibrate_step_records_every_archived_date_and_publishes_the_newest_only(repo, monkeypatch):
    """A fake 3-date archive (plus one date after --date): compact records for the two older dates, the full snapshot, the
    pointer and calibration.json for the newest only; the date after --date is never processed (point in time)."""
    from autocall.market.snapshot import RECORD_COMPACT, RECORD_FULL, list_record_kinds, read_latest_pointer

    monkeypatch.delenv("FAKE_CALIBRATION_FAILS", raising=False)
    calibrate_market_repo(repo)
    newest = ARCHIVE[-1]
    status = refresh.run(make_ctx(repo, date=newest, today=date(2026, 10, 30), skip_analyses=False), {**FAKES, "analyses": analyses_for(newest)})
    assert status["status"] == "ok", status["reason"]
    processed = repo / "data" / "processed"
    kinds = {d: k for d, k in list_record_kinds(processed).items() if d != VD}  # VD: the fixture's stand-in file
    assert kinds == {ARCHIVE[0]: RECORD_COMPACT, ARCHIVE[1]: RECORD_COMPACT, ARCHIVE[2]: RECORD_FULL}  # AFTER: no record
    assert read_latest_pointer(processed)["valuation_date"] == newest.isoformat()
    assert json.loads((repo / "results" / "metrics" / "calibration.json").read_text())["valuation_date"] == newest.isoformat()
    step = next(s for s in status["steps"] if s["name"] == "calibrate")["summary"]
    assert step["compact_records"] == [ARCHIVE[0].isoformat(), ARCHIVE[1].isoformat()] and step["published"] == newest.isoformat()
    assert "calibration_skipped_dates" not in status["checks"]


def test_a_failed_older_date_is_listed_and_skipped_and_a_failed_valuation_date_fails_the_run(repo, monkeypatch):
    from autocall.market.snapshot import RECORD_COMPACT, RECORD_FULL, list_record_kinds

    calibrate_market_repo(repo)
    newest = ARCHIVE[-1]
    monkeypatch.setenv("FAKE_CALIBRATION_FAILS", ARCHIVE[1].isoformat())
    status = refresh.run(make_ctx(repo, date=newest, today=date(2026, 10, 30), skip_analyses=False), {**FAKES, "analyses": analyses_for(newest)})
    assert status["status"] == "ok", status["reason"]
    skipped = status["checks"]["calibration_skipped_dates"]
    assert list(skipped) == [ARCHIVE[1].isoformat()] and "no spot" in skipped[ARCHIVE[1].isoformat()]
    written = json.loads((repo / "results" / refresh.STATUS_FILE).read_text())
    assert written["checks"]["calibration_skipped_dates"] == skipped
    kinds = list_record_kinds(repo / "data" / "processed")
    assert kinds[ARCHIVE[0]] == RECORD_COMPACT and kinds[newest] == RECORD_FULL and ARCHIVE[1] not in kinds
    # the valuation date itself failing fails the run (a new date, so that the step does not skip it as calibrated)
    fake_archive(repo, (date(2026, 10, 30),))
    monkeypatch.setenv("FAKE_CALIBRATION_FAILS", "2026-10-30")
    failed = refresh.run(make_ctx(repo, date=date(2026, 10, 30), today=date(2026, 11, 2), skip_analyses=False), {**FAKES, "analyses": analyses_for(date(2026, 10, 30))})
    assert failed["status"] == "failed" and failed["reason"].startswith("calibrate:") and "2026-10-30" in failed["reason"]
    assert json.loads((repo / "data" / "processed" / "market_latest.json").read_text())["valuation_date"] == newest.isoformat()


def test_an_already_calibrated_date_still_gets_its_older_archived_dates_recorded(repo, monkeypatch):
    from autocall.market.snapshot import RECORD_COMPACT, list_record_kinds

    monkeypatch.delenv("FAKE_CALIBRATION_FAILS", raising=False)
    calibrate_market_repo(repo)
    fake_archive(repo, (date(2026, 10, 21), date(2026, 10, 22)))  # older than VD, which is calibrated already
    ctx = make_ctx(repo)
    assert refresh.missing_archived_dates(ctx, VD) == [date(2026, 10, 21), date(2026, 10, 22)]
    status = refresh.run(ctx, FAKES)
    assert status["status"] == "ok", status["reason"]
    step = next(s for s in status["steps"] if s["name"] == "calibrate")
    assert step["status"] == "ok" and step["summary"]["valuation_date_already_calibrated"] is True
    kinds = list_record_kinds(repo / "data" / "processed")
    assert kinds[date(2026, 10, 21)] == kinds[date(2026, 10, 22)] == RECORD_COMPACT and date(2026, 10, 26) not in kinds  # after VD: untouched
    assert json.loads((repo / "data" / "processed" / "market_latest.json").read_text())["valuation_date"] == VD.isoformat()
    assert refresh.missing_archived_dates(make_ctx(repo), VD) == []


# Run lock in scripts/calibrate_market.py
def test_calibrate_market_refuses_while_another_process_holds_the_lock_and_runs_as_its_child(tmp_path, monkeypatch, capsys):
    import calibrate_market as cm

    assert cm.lock_path() == runlock.default_lock_path()  # on the repository's data/processed: the repository's lock
    monkeypatch.setattr(cm, "PROCESSED_DIR", tmp_path / "data" / "processed")
    assert cm.lock_path() == tmp_path / "data" / runlock.LOCK_NAME  # tests: beside the redirected folder
    lock = tmp_path / "results" / runlock.LOCK_NAME
    monkeypatch.setattr(cm, "lock_path", lambda: lock)
    ran: list = []
    monkeypatch.setattr(cm, "calibrate_under_lock", lambda args: ran.append(runlock.is_held(lock)))
    monkeypatch.delenv(runlock.HOLDER_ENV, raising=False)
    with lock_holder(lock) as holder:
        with pytest.raises(SystemExit) as exit_info:
            cm.main(["--all-missing"])
        assert exit_info.value.code == runlock.BUSY_EXIT_CODE and ran == []
        assert "refused" in capsys.readouterr().err
        monkeypatch.setenv(runlock.HOLDER_ENV, str(holder.pid))  # a child of the holder (a refresh)
        cm.main(["--all-missing"])
        assert ran == [True]
    monkeypatch.delenv(runlock.HOLDER_ENV)
    cm.main(["--all-missing"])
    assert ran == [True, True] and not runlock.is_held(lock)


def test_calibrate_market_writes_its_report_also_when_a_date_fails(tmp_path, monkeypatch):
    import calibrate_market as cm

    monkeypatch.setattr(cm, "lock_path", lambda: tmp_path / runlock.LOCK_NAME)
    monkeypatch.delenv(runlock.HOLDER_ENV, raising=False)
    monkeypatch.setattr(cm, "list_available_dates", lambda: [date(2026, 10, 21), date(2026, 10, 22)])
    monkeypatch.setattr(cm, "list_processed_dates", lambda processed: [])
    monkeypatch.setattr(cm, "is_newest", lambda d: d == date(2026, 10, 22))
    calls = []

    def calibrate_date(d, *, publish=None):
        calls.append((d, publish))
        if d == date(2026, 10, 21):
            raise ValueError("no spot")

    monkeypatch.setattr(cm, "calibrate_date", calibrate_date)
    report = tmp_path / "report.json"
    with pytest.raises(SystemExit, match="2026-10-21"):
        cm.main(["--all-missing", "--report", str(report)])
    assert calls == [(date(2026, 10, 21), False), (date(2026, 10, 22), True)]
    assert json.loads(report.read_text()) == {
        "planned": ["2026-10-21", "2026-10-22"],
        "calibrated": ["2026-10-22"],
        "failed": {"2026-10-21": "ValueError: no spot"},
        "published": "2026-10-22",
        "recalibrated": [],
    }
    assert "C4" not in vars(cm) and "C5" not in vars(cm)  # no unused palette constants


# Point in time (explicit --date)
def test_an_explicit_date_bounds_the_build_and_a_bare_refresh_keeps_todays_build(repo, monkeypatch):
    from autocall.data import build as build_mod

    path = repo / "data" / "processed" / "sx5e_dividend_points.csv"
    path.write_text("date,dividend_points\n2026-10-21,1400.0\n2026-10-27,1450.0\n")  # a row after --date already on disk
    built = "date,dividend_points\n2026-10-21,1400.0\n2026-10-22,1410.0\n2026-10-23,1420.0\n2026-10-26,1422.57\n2026-10-27,1451.0\n"
    seen: list = []

    def fake_build_all(series=None, root=None, processed=None, accept_revisions=()):
        seen.append(Path(processed))
        (Path(processed) / "sx5e_dividend_points.csv").write_text(built)
        (Path(processed) / "build_checks.json").write_text('{"revisions": []}\n')
        result = {"written": True, "appended": 3, "changed": 1, "rows_after": 5, "last_date": "2026-10-27"}
        return {"dividends": {"ok": True, "results": {"sx5e_dividend_points": result}, "info": {}}}

    monkeypatch.setattr(build_mod, "build_all", fake_build_all)
    summary = refresh.step_build(make_ctx(repo))
    assert seen[0] != repo / "data" / "processed"  # the builders ran on a temporary copy
    assert path.read_text() == "date,dividend_points\n2026-10-21,1400.0\n2026-10-22,1410.0\n2026-10-23,1420.0\n2026-10-27,1450.0\n"
    assert summary["point_in_time"] == "bounded by --date 2026-10-23: rows dated after it withheld {'sx5e_dividend_points': 1}"
    assert (repo / "data" / "processed" / "build_checks.json").read_text() == '{"revisions": []}\n'
    before = path.read_bytes()
    refresh.step_build(make_ctx(repo))
    assert path.read_bytes() == before
    summary = refresh.step_build(make_ctx(repo, date=None))  # a bare refresh: today's build, in place
    assert seen[-1] == repo / "data" / "processed" and path.read_text() == built and "point_in_time" not in summary


def revision(file: str, first: str, last: str) -> dict:
    return {"file": file, "ticker": "^STOXX50E", "recorded_on": "2026-10-27", "archive_date": "2026-10-27", "kind": "rows", "rows_on_disk": 100,
            "rows_revised": 1, "share": 0.01, "first_revised_date": first, "last_revised_date": last, "max_abs_relative_change": 0.001}


def test_a_bounded_build_never_copies_back_diagnostics_of_the_unbounded_series(repo, monkeypatch):
    """The builders run on every raw archive: their overlap diagnostics (sx5e_history_checks.json) cover rows after --date and
    stay as the last plain build left them; of the revisions they log (build_checks.json, append-only) only those whose rows
    all came back (dated --date or earlier) are kept."""
    from autocall.data import build as build_mod

    processed = repo / "data" / "processed"
    old_entry = revision("sx5e_history.csv", "2026-09-01", "2026-09-02")
    write_json(processed / "build_checks.json", {"description": "log", "revisions": [old_entry]})
    write_json(processed / "sx5e_history_checks.json", {"overlap_yahoo_vs_stoxx_3m": {"n_common_days": 60}})
    checks_before = (processed / "sx5e_history_checks.json").read_bytes()
    inside, after, straddling = (revision("sx5e_history.csv", "2026-10-20", "2026-10-23"), revision("sx5e_history.csv", "2026-10-26", "2026-10-26"),
                                 revision("vstoxx_term_structure.csv", "2026-10-22", "2026-10-26"))

    def fake_build_all(series=None, root=None, processed=None, accept_revisions=()):
        write_json(Path(processed) / "build_checks.json", {"description": "log", "revisions": [old_entry, inside, after, straddling]})
        write_json(Path(processed) / "sx5e_history_checks.json", {"overlap_yahoo_vs_stoxx_3m": {"n_common_days": 61, "last": "2026-10-26"}})
        return {}

    monkeypatch.setattr(build_mod, "build_all", fake_build_all)
    summary = refresh.step_build(make_ctx(repo))
    assert (processed / "sx5e_history_checks.json").read_bytes() == checks_before
    assert json.loads((processed / "build_checks.json").read_text())["revisions"] == [old_entry, inside]
    held = summary["point_in_time_diagnostics"]
    assert "sx5e_history_checks.json (computed on the unbounded series; kept as on disk)" in held
    assert "build_checks.json: 2 revision(s) of rows dated after 2026-10-23" in held and "vstoxx_term_structure.csv" in held
    assert refresh.bounded_revision_log(processed / "build_checks.json", processed / "build_checks.json", VD) == (None, [])
    summary = refresh.step_build(make_ctx(repo, date=None))  # a plain build copies nothing: it writes in place
    assert "point_in_time_diagnostics" not in summary


def test_an_explicit_date_judges_freshness_as_of_that_date(repo):
    (repo / "data" / "processed" / "sx5e_history.csv").write_text("date,close,source\n2026-10-22,1.0,yahoo\n2026-10-23,2.0,yahoo\n2026-10-27,3.0,yahoo\n")
    assert refresh.local_health(make_ctx(repo))["sx5e_history"]["last_date"] == "2026-10-23"  # rows after --date are not its data
    assert refresh.local_health(make_ctx(repo, date=None, today=date(2026, 10, 28)))["sx5e_history"]["last_date"] == "2026-10-27"
    old = refresh.local_health(make_ctx(repo, today=date(2026, 12, 18)))["sx5e_history"]
    assert old["passed"], old


def test_publish_writes_changes_json_against_the_previous_archived_date(repo):
    assert refresh.CHANGES_FILE in refresh.HISTORY_OPTIONAL and refresh.CHANGES_FILE not in refresh.HISTORY_LAYOUT
    first = refresh.run(make_ctx(repo), FAKES)
    hist_first = repo / "results" / "history" / "20261023"
    assert first["status"] == "ok" and not (hist_first / refresh.CHANGES_FILE).exists() and refresh.history_complete(hist_first)
    assert first["changes"] == "no history folder before 2026-10-23: changes.json not written"
    status = refresh.run(make_ctx(repo, date=NEW_VD, today=date(2026, 11, 2), skip_analyses=False), new_date_with_pointer(repo))
    assert status["status"] == "ok", status["reason"]
    hist = repo / "results" / "history" / "20261030"
    changes = json.loads((hist / refresh.CHANGES_FILE).read_text())
    assert changes["a"] == "results/history/20261023/metrics" and changes["b"] == "results/history/20261030/metrics"
    assert changes["previous_valuation_date"] == "2026-10-23" and changes["valuation_date"] == "2026-10-30"
    coupon = next(c for c in changes["changed"] if c["file"] == "pricing.json" and c["path"] == "coupon_solved")
    assert coupon["a"] == 0.0671 and coupon["b"] == 0.07 and coupon["z"] == pytest.approx((0.07 - 0.0671) / (7e-5 * 2**0.5))
    assert status["changes"].startswith("vs 2026-10-23: ") and "|z| > 2" in status["changes"]
    assert json.loads((repo / "results" / refresh.STATUS_FILE).read_text())["changes"] == status["changes"]
    archived = json.loads((hist / refresh.ARCHIVE_RECORD).read_text())
    assert archived["optional"] == [refresh.CHANGES_FILE] and archived["files"]["changes"] == changes["summary"]["n_changes"]
    assert refresh.history_complete(hist)


def test_a_diff_that_fails_never_blocks_the_publish(repo, monkeypatch):
    from autocall import metrics_diff

    assert refresh.run(make_ctx(repo), FAKES)["status"] == "ok"

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(metrics_diff, "diff_folders", broken)
    status = refresh.run(make_ctx(repo, date=NEW_VD, today=date(2026, 11, 2), skip_analyses=False), new_date_with_pointer(repo))
    assert status["status"] == "ok" and status["changes"].startswith("not computed (OSError: disk full)")
    assert not (repo / "results" / "history" / "20261030" / refresh.CHANGES_FILE).exists()


def test_the_committed_history_folder_stays_complete_without_changes_json():
    hist = ROOT / "results" / "history" / "20261023"
    if not hist.is_dir():
        pytest.skip("results/history/20261023 is not in this checkout")
    assert refresh.history_complete(hist)
