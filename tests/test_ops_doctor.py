"""Tests of scripts/ops_doctor.py on a synthetic machine: a temporary home and repository, stubbed launchctl, plutil, tmutil, xattr, uv and git.

The one test that runs the doctor on the real machine stubs the four system commands.
"""
from __future__ import annotations

import hashlib
import json
import os
import plistlib
import sys
import io
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ops_doctor as od  # noqa: E402

NOW = datetime(2026, 11, 2, 9, 0, tzinfo=timezone.utc)
LAUNCHCTL_OK = """com.autocall.refresh = {
\tactive count = 0
\tstate = not running
\truns = 3
\tlast exit code = 0
}
"""


def plist_bytes(repo: Path, label: str, uv: str = "/home/u/.local/bin/uv") -> bytes:
    return plistlib.dumps(
        {
            "Label": label,
            "ProgramArguments": ["/bin/bash", str(repo / "ops" / ("run_refresh.sh" if label.endswith("refresh") else "run_health_check.sh"))],
            "WorkingDirectory": str(repo),
            "EnvironmentVariables": {"UV": uv, "UV_FROZEN": "1"},
        }
    )


class World:
    """A fake machine: files in tmp_path, commands answered by `answers` (first matching prefix wins) and recorded in `calls`."""

    def __init__(self, tmp_path: Path):
        self.home = tmp_path / "home"
        self.repo = self.home / "Projects" / "autocall-structuring"
        self.calls: list[list[str]] = []
        self.answers: dict[tuple[str, ...], od.Result] = {}
        self.disk = 80 * 1024**3
        (self.home / "Library" / "LaunchAgents").mkdir(parents=True)
        (self.home / "Library" / "Logs" / "autocall").mkdir(parents=True)
        (self.repo / "ops" / "launchd").mkdir(parents=True)
        (self.repo / ".github" / "workflows").mkdir(parents=True)
        (self.repo / "results").mkdir()
        (self.repo / ".python-version").write_text("3.13\n")
        for name in ("tests.yml", "refresh.yml"):
            (self.repo / ".github" / "workflows" / name).write_text('steps:\n  - uses: astral-sh/setup-uv@v10.3.2\n    with:\n      version: "0.11.7"\n')
        for label in od.LABELS:
            data = plist_bytes(self.repo, label)
            (self.repo / "ops" / "launchd" / f"{label}.plist").write_bytes(data)
            (self.home / "Library" / "LaunchAgents" / f"{label}.plist").write_bytes(data)
        self.set_status("ok", NOW.replace(day=30, month=10, hour=8))
        self.answer("launchctl", "print", stdout=LAUNCHCTL_OK)
        self.answer("plutil", stdout="OK")
        self.answer("tmutil", stdout="====================================================\nName          : Backup disk\nKind          : Local\n")
        self.answer("xattr", stdout="com.apple.provenance\n")
        self.answer("/home/u/.local/bin/uv", stdout="uv 0.11.7 (9d177269e 2026-04-15 aarch64-apple-darwin)\n")
        self.answer("git", stdout=self.git_date(date(2026, 6, 1)))
        self.answer(*self.git_status_prefix(), stdout="")  # nothing uncommitted
        dest = tmp_path / "backup"
        dest.mkdir()
        (dest / "MANIFEST.json").write_text(json.dumps({"schema": 1, "eurex": {"20261023": {}}, "frozen": {}, "updated_at": "2026-10-30T08:00:00+00:00"}))
        self.environ = {"AUTOCALL_BACKUP_DIR": str(dest)}

    @staticmethod
    def git_date(d: date) -> str:
        return f"{d.isoformat()}T10:00:00+01:00\n"

    def git_status_prefix(self) -> tuple[str, ...]:
        return ("git", "-C", str(self.repo), "--no-optional-locks", "status")

    def answer(self, *prefix: str, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.answers[prefix] = od.Result(returncode, stdout, stderr)

    def run(self, cmd: list[str]) -> od.Result:
        self.calls.append(list(cmd))
        for n in range(len(cmd), 0, -1):
            hit = self.answers.get(tuple(cmd[:n]))
            if hit is not None:
                return hit
        return od.Result(127, "", f"{cmd[0]}: command not found")

    def set_status(self, state: str, finished: datetime, **extra) -> None:
        body = {"status": state, "finished_at": finished.isoformat(), "valuation_date": "2026-10-23", **extra}
        (self.repo / "results" / "refresh_status.json").write_text(json.dumps(body))

    def context(self, now: datetime = NOW, **overrides) -> od.Context:
        kw = dict(repo=self.repo, home=self.home, uid=501, now=now, run=self.run, environ=self.environ, which=lambda name: "/home/u/.local/bin/uv", disk_free=lambda path: self.disk)
        kw.update(overrides)
        return od.Context(**kw)

    def rows(self, **kw) -> dict[str, od.Row]:
        return {r.name: r for r in od.collect(self.context(**kw))}


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def test_a_healthy_installation_has_no_warning_and_no_failure(world):
    rows = world.rows()
    assert {r.status for r in rows.values()} == {od.OK}, {n: (r.status, r.detail) for n, r in rows.items() if r.status != od.OK}
    assert set(rows) == {
        "plist refresh", "plist healthcheck", "agent refresh", "agent healthcheck", "plist paths", "uv", "logs", "repo location",
        "time machine", "backup", "last refresh", "disk", "maintenance uv.lock", "maintenance python", "uncommitted data",
    }
    assert od.main([], ctx=world.context(), out=io.StringIO()) == 0


# Agents, plist, xattr, uv.lock age, Python end of life


def test_an_agent_that_is_not_loaded_is_a_failure(world):
    world.answer("launchctl", "print", returncode=113, stderr="Could not find service \"com.autocall.refresh\" in domain for user gui: 501\n")
    rows = world.rows()
    assert rows["agent refresh"].status == od.FAIL and "not loaded" in rows["agent refresh"].detail
    assert od.main([], ctx=world.context(), out=io.StringIO()) == 1


def test_a_plist_that_is_not_installed_is_a_failure(world):
    (world.home / "Library" / "LaunchAgents" / "com.autocall.refresh.plist").unlink()
    assert world.rows()["plist refresh"].status == od.FAIL


def test_installed_plist_paths_that_differ_from_the_repository_are_a_failure(world):
    old = Path("/Users/someone/Desktop/old place/autocall-structuring")
    (world.home / "Library" / "LaunchAgents" / "com.autocall.refresh.plist").write_bytes(plist_bytes(old, "com.autocall.refresh"))
    rows = world.rows()
    assert rows["plist paths"].status == od.FAIL and "old place" in rows["plist paths"].detail
    assert rows["plist refresh"].status == od.WARN  # and the copy no longer matches ops/launchd


def test_repository_copies_with_an_old_path_are_only_a_warning_while_nothing_is_installed(world):
    for label in od.LABELS:
        (world.home / "Library" / "LaunchAgents" / f"{label}.plist").unlink()
        (world.repo / "ops" / "launchd" / f"{label}.plist").write_bytes(plist_bytes(Path("/old/path"), label))
    assert world.rows()["plist paths"].status == od.WARN


def test_a_parent_folder_with_kdrive_attributes_is_a_warning(world):
    parent = str(world.repo.parent)

    def xattr(cmd):
        names = "com.apple.provenance\ncom.infomaniak.drive.desktopclient.litesync.pinstate\n" if cmd[1] == parent else "com.apple.provenance\n"
        return od.Result(0, names, "")

    original = world.run
    world.run = lambda cmd: xattr(cmd) if cmd[0] == "xattr" else original(cmd)
    row = world.rows()["repo location"]
    assert row.status == od.WARN and "cloud-sync" in row.detail and "Projects" in row.detail


@pytest.mark.parametrize("folder", ["Desktop", "Documents", "Downloads"])
def test_a_repository_in_a_protected_folder_is_a_warning(world, folder):
    row = od.check_location(world.context(repo=world.home / folder / "work" / "autocall-structuring"))
    assert row.status == od.WARN and folder in row.detail


@pytest.mark.parametrize(
    ("last_commit", "status"),
    [
        (date(2025, 9, 1), od.WARN),  # 14 months before 2026-11-02
        (date(2025, 10, 1), od.WARN),  # 13 months and 1 day
        (date(2025, 11, 2), od.OK),  # exactly 12 months
        (date(2025, 10, 2), od.OK),  # exactly 13 months: not yet more than 13
        (date(2026, 10, 26), od.OK),
    ],
)
def test_uv_lock_older_than_thirteen_months_is_a_warning(world, last_commit, status):
    world.answer("git", stdout=world.git_date(last_commit))
    row = world.rows()["maintenance uv.lock"]
    assert row.status == status, row.detail
    if status == od.WARN:
        assert "yearly" in row.detail


def test_uv_lock_without_a_commit_or_without_git_is_a_warning(world):
    world.answer("git", stdout="")
    assert world.rows()["maintenance uv.lock"].status == od.WARN
    world.answers.pop(("git",))
    assert world.rows()["maintenance uv.lock"].status == od.WARN


@pytest.mark.parametrize(
    ("today", "status"),
    [
        (datetime(2028, 11, 1, tzinfo=timezone.utc), od.WARN),  # 11 months before 2029-10
        (datetime(2028, 10, 31, tzinfo=timezone.utc), od.OK),  # 12 months away
        (datetime(2026, 11, 2, tzinfo=timezone.utc), od.OK),
        (datetime(2029, 10, 15, tzinfo=timezone.utc), od.WARN),  # the month it ends
        (datetime(2029, 11, 1, tzinfo=timezone.utc), od.FAIL),  # past
    ],
)
def test_python_end_of_life_less_than_twelve_months_away_is_a_warning(world, today, status):
    world.answer("git", stdout=world.git_date(today.date()))
    row = world.rows(now=today)["maintenance python"]
    assert row.status == status, row.detail


def test_a_python_minor_without_an_end_of_life_date_is_a_warning(world):
    assert od.check_python_eol(world.context(python_minor="3.99")).status == od.WARN


def test_add_months_clamps_to_the_end_of_the_month():
    assert od.add_months(date(2026, 1, 31), 1) == date(2026, 2, 28)
    assert od.add_months(date(2025, 12, 15), 13) == date(2027, 1, 15)
    assert od.add_months(date(2024, 2, 29), 12) == date(2025, 2, 28)


# launchctl output


@pytest.mark.parametrize(
    ("output", "status"),
    [
        (LAUNCHCTL_OK, od.OK),
        ("state = running\nruns = 1\nlast exit code = (never exited)\n", od.OK),
        ("state = not running\nruns = 5\nlast exit code = 75\n", od.OK),  # the run lock was held: a quiet skip
        ("state = not running\nruns = 5\nlast exit code = 2\n", od.WARN),  # the health check's warnings
        ("state = not running\nruns = 5\nlast exit code = 1\n", od.FAIL),
        ("state = not running\nruns = 5\nlast exit code = 143\n", od.FAIL),
        ("state = waiting\nruns = 5\n", od.WARN),  # a field is missing
        ("no field this tool knows\n", od.WARN),  # an output of another macOS version: degraded, not a crash
        ("", od.WARN),
    ],
)
def test_launchctl_print_is_parsed_tolerantly(world, output, status):
    world.answer("launchctl", "print", stdout=output)
    assert world.rows()["agent refresh"].status == status


def test_parse_launchctl_print_reads_the_fields_it_knows():
    assert od.parse_launchctl_print(LAUNCHCTL_OK) == {"state": "not running", "runs": "3", "last_exit": "0"}
    assert od.parse_launchctl_print("last exit status = 78\n") == {"last_exit": "78"}


def test_launchctl_missing_degrades_to_a_warning(world):
    world.answers.pop(("launchctl", "print"))
    assert world.rows()["agent refresh"].status == od.WARN


def test_plutil_refusing_the_file_is_a_failure_and_a_missing_plutil_a_warning(world):
    world.answer("plutil", returncode=1, stdout="/x.plist: Unexpected character at line 1\n")
    assert world.rows()["plist refresh"].status == od.FAIL
    world.answers.pop(("plutil",))
    assert world.rows()["plist refresh"].status == od.WARN


# uv, logs, Time Machine, backup, refresh, disk


def test_uv_missing_wrong_version_or_unpinned(world):
    world.answer("/home/u/.local/bin/uv", stdout="uv 0.12.0 (abc 2026-11-01)\n")
    row = world.rows()["uv"]
    assert row.status == od.WARN and "0.11.7" in row.detail
    world.answer("/home/u/.local/bin/uv", returncode=127, stderr="not found")
    assert world.rows()["uv"].status == od.FAIL
    (world.home / "Library" / "LaunchAgents" / "com.autocall.refresh.plist").unlink()
    assert world.rows(which=lambda name: None)["uv"].status == od.FAIL
    (world.repo / ".github" / "workflows" / "refresh.yml").write_text('version: "0.11.9"\n')
    world.answer("/home/u/.local/bin/uv", stdout="uv 0.11.7 (x)\n")
    assert world.rows()["uv"].status == od.WARN  # the two workflows disagree


def test_logs_folder_sizes_and_a_privacy_refusal(world):
    folder = world.home / "Library" / "Logs" / "autocall"
    (folder / "refresh.out.log").write_text("ok\n" * 10)
    assert world.rows()["logs"].status == od.OK
    (folder / "refresh.err.log").write_text("bash: /Users/u/Desktop/x/ops/run_refresh.sh: Operation not permitted\n")
    row = world.rows()["logs"]
    assert row.status == od.FAIL and "refresh.err.log" in row.detail and "Operation not permitted" in row.detail
    (folder / "refresh.err.log").write_text("fine\n")
    (folder / "refresh.out.log").write_bytes(b"x" * (od.LOG_WARN_BYTES + 1))
    assert world.rows()["logs"].status == od.WARN


def test_a_missing_log_folder_fails_only_when_an_agent_is_installed(world):
    (world.home / "Library" / "Logs" / "autocall").rmdir()
    assert world.rows()["logs"].status == od.FAIL
    for label in od.LABELS:
        (world.home / "Library" / "LaunchAgents" / f"{label}.plist").unlink()
    assert world.rows()["logs"].status == od.WARN


def test_time_machine(world):
    world.answer("tmutil", stdout="No destinations configured.\n")
    assert world.rows()["time machine"].status == od.WARN
    world.answers.pop(("tmutil",))
    assert world.rows()["time machine"].status == od.WARN


def test_backup_rows(world, tmp_path):
    world.environ = {}
    assert world.rows()["backup"].status == od.WARN  # not set anywhere
    world.environ = {"AUTOCALL_BACKUP_DIR": str(tmp_path / "unplugged")}
    assert world.rows()["backup"].status == od.FAIL  # volume not mounted
    empty = tmp_path / "empty"
    empty.mkdir()
    world.environ = {"AUTOCALL_BACKUP_DIR": str(empty)}
    assert world.rows()["backup"].status == od.FAIL  # no manifest: never backed up
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "MANIFEST.json").write_text("{nope")
    world.environ = {"AUTOCALL_BACKUP_DIR": str(broken)}
    assert world.rows()["backup"].status == od.FAIL


def test_backup_destination_is_also_read_from_the_installed_refresh_plist(world, tmp_path):
    dest = Path(world.environ["AUTOCALL_BACKUP_DIR"])
    world.environ = {}
    data = plistlib.loads((world.home / "Library" / "LaunchAgents" / "com.autocall.refresh.plist").read_bytes())
    data["EnvironmentVariables"]["AUTOCALL_BACKUP_DIR"] = str(dest)
    (world.home / "Library" / "LaunchAgents" / "com.autocall.refresh.plist").write_bytes(plistlib.dumps(data))
    row = world.rows()["backup"]
    assert row.status == od.OK and "1 Eurex dates" in row.detail


def test_backup_manifest_missing_a_complete_old_date_is_a_failure(world):
    folder = world.repo / "data" / "raw" / "eurex" / "20261016"
    folder.mkdir(parents=True)
    import backup_raw

    original = backup_raw.complete_eurex_dates
    backup_raw.complete_eurex_dates = lambda raw: [date(2026, 10, 16), date(2026, 10, 23)]
    try:
        row = world.rows()["backup"]
    finally:
        backup_raw.complete_eurex_dates = original
    assert row.status == od.FAIL and "2026-10-16" in row.detail  # 10-23 is in the manifest


@pytest.mark.parametrize(
    ("state", "days_ago", "status"),
    [("ok", 3, od.OK), ("ok", 10, od.WARN), ("ok", 20, od.FAIL), ("failed", 1, od.FAIL), ("running", 0, od.WARN)],
)
def test_last_refresh(world, state, days_ago, status):
    world.set_status(state, NOW - timedelta(days=days_ago), reason="a step failed")
    assert world.rows()["last refresh"].status == status


def test_last_refresh_names_the_trigger_when_recorded_and_missing_file(world):
    world.set_status("ok", NOW, trigger="launchd")
    assert "trigger launchd" in world.rows()["last refresh"].detail
    (world.repo / "results" / "refresh_status.json").unlink()
    assert world.rows()["last refresh"].status == od.WARN


def test_disk_thresholds(world):
    world.disk = 1 * 1024**3
    assert world.rows()["disk"].status == od.FAIL
    world.disk = 5 * 1024**3
    assert world.rows()["disk"].status == od.WARN


# Uncommitted data/processed and results/history


def write_aged(world: World, rel: str, days: float) -> None:
    path = world.repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}")
    stamp = (NOW - timedelta(days=days)).timestamp()
    os.utime(path, (stamp, stamp))


def test_uncommitted_data_older_than_thirty_days_is_a_warning(world):
    write_aged(world, "results/history/20260925/metrics/pricing.json", 38)  # a history folder a launchd refresh left untracked
    write_aged(world, "data/processed/sx5t_history.csv", 3)  # rewritten by every refresh: its mtime is recent
    status = "?? results/history/20260925/metrics/pricing.json\0 M data/processed/sx5t_history.csv\0"
    world.answer(*world.git_status_prefix(), stdout=status)
    row = world.rows()["uncommitted data"]
    assert row.status == od.WARN and "2 uncommitted change(s)" in row.detail and "2026-09-25" in row.detail and "38 days ago" in row.detail
    assert "commits nothing" in row.detail and "section 9" in row.detail
    write_aged(world, "results/history/20260925/metrics/pricing.json", 20)
    row = world.rows()["uncommitted data"]
    assert row.status == od.OK and "2 uncommitted change(s)" in row.detail and "20 days ago" in row.detail
    status_cmd = [c for c in world.calls if c[:5] == list(world.git_status_prefix())][-1]
    assert status_cmd[-4:] == ["--", "data/processed", "results/history", "results/timeseries.csv"] and "-z" in status_cmd


def test_uncommitted_data_parses_renames_and_deletions_and_degrades_without_git(world):
    write_aged(world, "data/processed/market_20261023.json", 2)
    # a rename (its source path follows the entry) and a deletion (no file, so no date)
    world.answer(*world.git_status_prefix(), stdout="R  data/processed/market_20261023.json\0data/processed/market_old.json\0 D results/timeseries.csv\0")
    row = world.rows()["uncommitted data"]
    assert row.status == od.OK and "2 uncommitted change(s)" in row.detail and "2 days ago" in row.detail
    assert od.porcelain_paths("R  new name\0old name\0?? a b.json\0") == ["new name", "a b.json"]  # -z: never quoted
    world.answer(*world.git_status_prefix(), returncode=128, stderr="fatal: not a git repository\n")
    row = world.rows()["uncommitted data"]
    assert row.status == od.WARN and "not a git repository" in row.detail
    world.answers.pop(world.git_status_prefix())
    world.answers.pop(("git",))
    assert world.rows()["uncommitted data"].status == od.WARN  # git missing


# Read-only


def snapshot(folder: Path) -> dict[str, str]:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_the_doctor_only_asks_questions_and_writes_nothing(world, tmp_path):
    before = snapshot(tmp_path)
    od.collect(world.context())
    assert snapshot(tmp_path) == before
    allowed = {("launchctl", "print"), ("plutil", "-lint"), ("tmutil", "destinationinfo"), ("xattr",), ("/home/u/.local/bin/uv", "--version"), ("git", "-C")}
    for cmd in world.calls:
        assert any(tuple(cmd[: len(a)]) == a for a in allowed), cmd
        assert not {"bootstrap", "bootout", "kickstart", "load", "unload", "enable", "disable", "remove", "submit"} & set(cmd), cmd
    assert [c for c in world.calls if c[0] == "git"][0][3:5] == ["log", "-1"]


def test_json_output(world, capsys):
    assert od.main(["--json"], ctx=world.context()) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {r["status"] for r in rows} == {"OK"} and rows[0]["name"] == "plist refresh"


def test_table_output_lists_every_row_and_counts(world, capsys):
    world.answer("launchctl", "print", returncode=113, stderr="Could not find service")
    od.main([], ctx=world.context())
    out = capsys.readouterr().out
    assert "FAIL  agent refresh" in out and out.rstrip().endswith("failure(s)") and "2 failure(s)" in out


STUBBED_ON_THE_REAL_MACHINE = frozenset({"launchctl", "plutil", "tmutil", "xattr"})


def test_on_the_real_machine_the_doctor_answers_every_question_without_raising():
    # Real home, repository, git and uv; launchctl, plutil, tmutil and xattr are stubbed so that no test calls the scheduler.
    calls: list[list[str]] = []

    def runner(cmd: list[str]) -> od.Result:
        calls.append(list(cmd))
        if Path(cmd[0]).name in STUBBED_ON_THE_REAL_MACHINE:
            return od.Result(127, "", f"{cmd[0]}: stubbed in the test")
        return od.default_runner(cmd)

    rows = od.collect(od.Context(run=runner))
    assert len(rows) == 15 and all(r.status in (od.OK, od.WARN, od.FAIL) and r.detail for r in rows)
    assert any(c[0] == "launchctl" for c in calls)  # asked, and the stub answered: no real launchctl ran
