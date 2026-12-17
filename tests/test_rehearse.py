"""scripts/rehearse_refresh.py on a tiny fake tree: copy, rewind, two refreshes, diff, clean-up.

The subprocess steps (uv sync, root probe, refresh.py, render_docs.py) are stubbed. The real repository is only read
(git ls-files, git status) and must come out unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import rehearse_refresh as R  # noqa: E402

REWIND, REPLAY = date(2026, 10, 22), date(2026, 10, 23)
ORIGINAL_PRICING = {"valuation_date": "2026-10-23", "coupon_solved": 0.0671, "coupon_solved_stderr": 7e-5, "runtime_seconds": 12.0, "settings": {"n_paths": 4000000}}
TIMESERIES = 'valuation_date,refreshed_at,coupon_solved,source_eurex\n2026-10-22,2026-10-23T21:00:00+00:00,0.0669,"ok"\n2026-10-23,2026-10-26T21:50:18+00:00,0.0671,skipped\n'


def pointer(d: date) -> str:
    return json.dumps({"valuation_date": d.isoformat(), "file": f"market_{d:%Y%m%d}.json", "written_at": "2026-10-26T13:21:58+00:00"}, indent=1) + "\n"


@pytest.fixture
def fake(tmp_path) -> Path:
    """A repository-shaped tree: code, a secret that must not be copied, data/raw up to 2026-10-26, a published 2026-10-23."""
    repo = tmp_path / "fake_repo"
    files = {
        "scripts/refresh.py": "# stand-in\n",
        "scripts/render_docs.py": "# stand-in\n",
        "src/autocall/__init__.py": "",
        "pyproject.toml": "[project]\nname = 'fake'\n",
        ".env.local": "TOKEN=never-copied\n",
        "data/raw/eurex/20261022/settle.csv": "a\n",
        "data/raw/eurex/20261023/settle.csv": "b\n",
        "data/raw/eurex/20261026/settle.csv": "c\n",
        "data/processed/market_20261022.json": json.dumps({"valuation_date": "2026-10-22"}),
        "data/processed/market_20261023.json": json.dumps({"valuation_date": "2026-10-23"}),
        "data/processed/market_latest.json": pointer(REPLAY),
        "data/processed/sx5e_dividend_points.csv": "date,dividend_points\n2026-10-22,1420.0\n2026-10-23,1421.0\n2026-10-26,1422.57\n",
        "data/processed/sx5e_history.csv": "date,close,source\n2026-10-22,6050.0,stoxx_3m\n2026-10-23,6068.22,stoxx_3m\n",
        "results/timeseries.csv": TIMESERIES,
        "results/metrics/pricing.json": json.dumps(ORIGINAL_PRICING),
        "results/history/20261023/metrics/pricing.json": json.dumps(ORIGINAL_PRICING),
        "results/history/20261023/archived.json": "{}",
        "results/logs/20261026T000000Z/analyses.log": "old log\n",
        "results/.refresh.lock": "pid 1\n",
        "results/.refresh-20261026T000000Z-1/metrics/x.json": "{}",
    }
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    return repo


def listing(repo: Path) -> list[str]:
    """Stand-in for `git ls-files --cached --others --exclude-standard` on the fake tree (every file; the script filters)."""
    return sorted(str(p.relative_to(repo)) for p in repo.rglob("*") if p.is_file())


def snapshot(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


class FakeRunner:
    """Plays the subprocess steps inside the copy: records what each saw, writes what a refresh would publish."""

    def __init__(self, probe_root: Path | None = None, fail: str | None = None):
        self.calls: list[tuple[str, list[str], Path, dict[str, str]]] = []
        self.seen: dict[str, dict] = {}
        self.probe_root = probe_root
        self.fail = fail

    def __call__(self, name: str, argv: list[str], cwd: Path, env: dict[str, str], timeout_s: float | None) -> R.StepResult:
        self.calls.append((name, list(argv), cwd, dict(env)))
        out = ""
        processed, results = cwd / "data" / "processed", cwd / "results"
        if name == "sync":
            self.seen["sync"] = {
                "env_file": (cwd / ".env.local").exists(),
                "logs": (results / "logs").exists(),
                "lock": (results / ".refresh.lock").exists(),
                "staging": any(results.glob(".refresh-*")),
                "raw_26": (cwd / "data/raw/eurex/20261026/settle.csv").exists(),
                "marker": (cwd / R.COPY_MARKER).exists(),
            }
        elif name == "root_check":
            root = self.probe_root or cwd
            out = "a uv warning line\n" + json.dumps(
                {"package": str(root / "src/autocall/__init__.py"), "root": str(root), "results": str(root / "results"), "lock": str(root / "results/.refresh.lock"), "prefix": str(root / ".venv")}
            )
        elif name.startswith("refresh_"):
            d = date.fromisoformat(argv[argv.index("--date") + 1])
            self.seen[name] = {
                "markets": sorted(p.name for p in processed.glob("market_2*.json")),
                "pointer": json.loads((processed / "market_latest.json").read_text())["valuation_date"],
                "timeseries_dates": [line.split(",")[0] for line in (results / "timeseries.csv").read_text().splitlines()[1:]],
                "history": sorted(p.name for p in (results / "history").iterdir()),
            }
            if name != self.fail:  # what a published refresh leaves: the market file, the pointer, the history folder
                key = f"{d:%Y%m%d}"
                (processed / f"market_{key}.json").write_text(json.dumps({"valuation_date": d.isoformat()}))
                (processed / "market_latest.json").write_text(pointer(d))
                hist = results / "history" / key / "metrics"
                hist.mkdir(parents=True)
                replayed = {**ORIGINAL_PRICING, "valuation_date": d.isoformat(), "runtime_seconds": 99.0, "provenance": {"git_commit": None}}
                (hist / "pricing.json").write_text(json.dumps(replayed))
                (results / "metrics" / "pricing.json").write_text(json.dumps(replayed))
        rc = 1 if name == self.fail else 0
        return R.StepResult(name, list(argv), rc, 0.01, max_rss_bytes=1000, load_1m_before=1.0, load_1m_after=1.0, tail=out)


def run_fake(fake: Path, tmp_path: Path, runner: FakeRunner, **kw) -> dict:
    return R.rehearse(repo=fake, dest=tmp_path / "dest", report_path=tmp_path / "out" / "rehearsal.json", runner=runner, files=listing, say=lambda s: None, **kw)


def test_the_rehearsal_rewinds_the_copy_replays_two_dates_and_deletes_the_copy(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOCALL_RESULTS_DIR", str(fake / "results"))
    monkeypatch.setenv("AUTOCALL_RUNLOCK_HOLDER", "someone")
    monkeypatch.setenv("VIRTUAL_ENV", str(fake / ".venv"))
    monkeypatch.setenv("PATH", os.pathsep.join([str(fake / ".venv" / "bin"), os.environ.get("PATH", "")]))
    before = snapshot(fake)
    runner = FakeRunner()
    report = run_fake(fake, tmp_path, runner)

    assert report["ok"] and "refused" not in report
    assert [s["name"] for s in report["steps"]] == ["copy", "sync", "root_check", "rewind", "refresh_20261022", "refresh_20261023", "diff", "docs_check"]
    assert all(s["seconds"] >= 0.0 and s["load_1m_before"] is not None and s["load_1m_after"] is not None for s in report["steps"])
    calls = {name: argv for name, argv, _, _ in runner.calls}
    assert calls["sync"][-2:] == ["--frozen", "--offline"]
    assert calls["refresh_20261022"][-4:] == ["scripts/refresh.py", "--skip-fetch", "--date", "2026-10-22"]
    assert calls["refresh_20261023"][-4:] == ["scripts/refresh.py", "--skip-fetch", "--date", "2026-10-23"]  # never a bare refresh: raw 2026-10-26 exists
    assert calls["docs_check"][-2:] == ["scripts/render_docs.py", "--check"]
    copy = tmp_path / "dest" / R.COPY_NAME
    for _, _, cwd, env in runner.calls:
        assert cwd == copy.resolve()
        assert not {"AUTOCALL_RESULTS_DIR", "AUTOCALL_RUNLOCK_HOLDER", "VIRTUAL_ENV"} & set(env)
        assert str(fake / ".venv" / "bin") not in env["PATH"].split(os.pathsep)
    assert runner.seen["sync"] == {"env_file": False, "logs": False, "lock": False, "staging": False, "raw_26": True, "marker": True}
    assert runner.seen["refresh_20261022"] == {"markets": ["market_20261022.json"], "pointer": "2026-10-22", "timeseries_dates": ["2026-10-22"], "history": []}
    assert runner.seen["refresh_20261023"]["history"] == ["20261022"]
    rw = next(s for s in report["steps"] if s["name"] == "rewind")["detail"]
    assert rw["market_files_removed"] == ["market_20261023.json"] and rw["timeseries_rows_removed"] == 1 and rw["history_folders_moved_out"] == ["20261023"]
    assert rw["processed_series_rows_after_rewind_date"] == {"sx5e_dividend_points.csv": {"rows_after": 2, "dropped": 0}, "sx5e_history.csv": {"rows_after": 1, "dropped": 0}}
    # the comparison: durations and provenance ignored, nothing else moved
    diff = next(s for s in report["steps"] if s["name"] == "diff")["detail"]
    hist = diff["replayed_vs_original_history"]
    assert hist["compared"] and hist["summary"]["n_changes"] == 0 and hist["summary"]["n_compared"] == 3 and hist["summary"]["n_excluded_duration_leaves"] == 2
    assert diff["live_metrics_vs_as_copied"]["summary"]["n_changes"] == 0
    assert not copy.exists() and not (tmp_path / "dest" / "originals").exists() and report["copy_deleted"] is True
    assert json.loads((tmp_path / "out" / "rehearsal.json").read_text())["steps"] == report["steps"]
    assert snapshot(fake) == before


def test_truncate_series_drops_the_later_rows_of_the_processed_series_in_the_copy_only(fake, tmp_path):
    before = snapshot(fake)
    report = run_fake(fake, tmp_path, FakeRunner(), truncate_series=True, keep=True)
    rw = next(s for s in report["steps"] if s["name"] == "rewind")["detail"]
    assert rw["processed_series_rows_after_rewind_date"]["sx5e_dividend_points.csv"] == {"rows_after": 2, "dropped": 2}
    copy = tmp_path / "dest" / R.COPY_NAME
    assert (copy / "data/processed/sx5e_dividend_points.csv").read_text() == "date,dividend_points\n2026-10-22,1420.0\n"
    assert report["copy_deleted"] is False and copy.exists()  # --keep
    assert snapshot(fake) == before


def test_a_failed_refresh_stops_the_rehearsal_and_the_copy_is_still_deleted(fake, tmp_path):
    report = run_fake(fake, tmp_path, FakeRunner(fail="refresh_20261022"))
    assert not report["ok"] and [s["name"] for s in report["steps"]][-1] == "refresh_20261022"
    assert not (tmp_path / "dest" / R.COPY_NAME).exists() and (tmp_path / "out" / "rehearsal.json").exists()


def test_a_root_outside_the_copy_refuses_before_anything_runs_there(fake, tmp_path):
    runner = FakeRunner(probe_root=fake)  # the copy's environment would import the source tree: refused
    report = run_fake(fake, tmp_path, runner)
    assert "refused" in report and "root check" in report["refused"] and not report["ok"]
    assert [name for name, *_ in runner.calls] == ["sync", "root_check"]
    probe = report["steps"][-1]
    assert probe["name"] == "root_check" and probe["returncode"] == 2 and "not inside the copy" in probe["detail"]["refused"]
    assert not (tmp_path / "dest" / R.COPY_NAME).exists()


def git_status(repo: Path) -> str:
    return subprocess.run(["git", "--no-optional-locks", "-C", str(repo), "status", "--porcelain", "--untracked-files=all"], capture_output=True, text=True, check=True).stdout


def test_a_destination_inside_the_repository_is_refused_and_nothing_is_written(tmp_path):
    has_git = (ROOT / ".git").exists()
    reports_before = sorted((ROOT / "ops").glob("rehearsal_*.json"))
    status_before = git_status(ROOT) if has_git else None
    for dest in (ROOT / "rehearsal_destination", ROOT, ROOT / "results"):
        with pytest.raises(R.Refused, match="inside the repository"):
            R.rehearse(dest=dest, report_path=tmp_path / "never.json", runner=FakeRunner(), say=lambda s: None)
    if ROOT.name == R.COPY_NAME:  # the parent of the repository: its copy folder would be the repository itself
        with pytest.raises(R.Refused, match="already exists"):
            R.check_destination(ROOT.parent, ROOT)
    assert R.main(["--dest", str(ROOT / "rehearsal_destination"), "--report", str(tmp_path / "never.json")]) == 2
    if has_git:
        assert git_status(ROOT) == status_before
    assert not (ROOT / "rehearsal_destination").exists() and not (tmp_path / "never.json").exists()
    assert sorted((ROOT / "ops").glob("rehearsal_*.json")) == reports_before


def test_an_existing_copy_folder_is_refused_and_only_a_marked_copy_is_deleted(fake, tmp_path):
    (tmp_path / "dest" / R.COPY_NAME).mkdir(parents=True)
    with pytest.raises(R.Refused, match="already exists"):
        run_fake(fake, tmp_path, FakeRunner())
    unmarked = tmp_path / "unmarked"
    unmarked.mkdir()
    with pytest.raises(R.Refused, match="not a rehearsal copy"):
        R.delete_copy(unmarked, fake)
    with pytest.raises(R.Refused, match="not a rehearsal copy"):
        R.delete_copy(fake, fake)
    assert unmarked.exists() and fake.exists()


def test_the_default_report_goes_to_ops_with_the_run_date():
    assert R.default_report_path(Path("/r"), date(2026, 10, 27)) == Path("/r/ops/rehearsal_20261027.json")


def test_child_environment_drops_the_redirections_and_the_repository_venv(tmp_path):
    env = {"AUTOCALL_RESULTS_DIR": "x", "AUTOCALL_REFRESH_GATE": "1", "AUTOCALL_MC_WORKERS": "2", "VIRTUAL_ENV": "v", "PATH": os.pathsep.join([str(tmp_path / ".venv/bin"), "/usr/bin"])}
    out = R.child_env(tmp_path, env)
    assert out == {"AUTOCALL_MC_WORKERS": "2", "PATH": "/usr/bin"}


def test_the_git_listing_of_this_repository_is_read_only_and_holds_the_code():
    if not (ROOT / ".git").exists():
        pytest.skip("no .git (a copy of the working tree, as in the rehearsal itself)")
    files = R.working_tree_files(ROOT)
    assert "scripts/refresh.py" in files and "scripts/rehearse_refresh.py" in files
    assert not any(f.startswith(".venv/") or f.startswith("data/raw/") for f in files)
    assert R.skipped_source(".env") and R.skipped_source("app/.env.local") and R.skipped_source("data/raw/eurex/x.csv") and not R.skipped_source("scripts/refresh.py")


def test_filter_csv_rows_keeps_every_other_line_byte_for_byte(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text(TIMESERIES)
    assert R.filter_csv_rows(path, "valuation_date", lambda v: v <= "2026-10-22") == 1
    assert path.read_text() == TIMESERIES.splitlines(keepends=True)[0] + TIMESERIES.splitlines(keepends=True)[1]
    assert R.filter_csv_rows(path, "no_such_column", lambda v: False) == 0


TIME_SAMPLE = """        0.06 real         0.02 user         0.01 sys
            15155200  maximum resident set size
                   0  average shared memory size
             7193008  peak memory footprint
"""


def test_parse_time_output_reads_the_macos_format():
    assert R.parse_time_output(TIME_SAMPLE) == {"real_seconds": 0.06, "max_rss_bytes": 15155200, "peak_memory_footprint_bytes": 7193008}
    assert R.parse_time_output("") == {"real_seconds": None, "max_rss_bytes": None, "peak_memory_footprint_bytes": None}


GNU_TIME_SAMPLE = """\tCommand being timed: "python -c pass"
\tUser time (seconds): 0.02
\tSystem time (seconds): 0.01
\tPercent of CPU this job got: 96%
\tElapsed (wall clock) time (h:mm:ss or m:ss): 1:02:03
\tMaximum resident set size (kbytes): 14800
\tExit status: 0
"""


def test_parse_time_output_reads_the_gnu_format_and_converts_kilobytes_to_bytes():
    # GNU time prints h:mm:ss from one hour on and m:ss with hundredths below
    assert R.parse_time_output(GNU_TIME_SAMPLE) == {"real_seconds": 3723.0, "max_rss_bytes": 14800 * 1024, "peak_memory_footprint_bytes": None}
    assert R.parse_time_output(GNU_TIME_SAMPLE.replace("1:02:03", "0:00.06"))["real_seconds"] == 0.06


@pytest.mark.skipif(not Path(R.TIME_BIN).exists(), reason="no /usr/bin/time on this machine")
def test_run_timed_measures_rss_and_kills_the_process_group_on_timeout(tmp_path):
    step = R.run_timed("alloc", [sys.executable, "-c", "b = bytearray(64 * 2**20); print('done')"], tmp_path, dict(os.environ), 60.0, log_dir=tmp_path / "logs")
    assert step.ok and step.tail.strip().endswith("done") and step.max_rss_bytes is not None and step.max_rss_bytes > 64 * 2**20
    assert step.timed_by == R.TIMED_BY
    assert step.load_1m_before is not None and Path(step.log or "").read_text().strip().endswith("done")
    marker = tmp_path / "survivor"
    child = tmp_path / "child.py"
    child.write_text(f"import time\ntime.sleep(3)\nopen({str(marker)!r}, 'w').write('x')\n")
    parent = tmp_path / "parent.py"
    parent.write_text(f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, {str(child)!r}])\ntime.sleep(30)\n")
    slow = R.run_timed("slow", [sys.executable, str(parent)], tmp_path, dict(os.environ), 1.0)
    assert slow.returncode == R.TIMEOUT_EXIT and "timed out" in slow.tail
    time.sleep(4)
    assert not marker.exists()  # the grandchild went with the group
