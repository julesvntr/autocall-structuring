"""Run safety of the unattended job: the run lock, the off-machine backup, the launchd wrappers and their optional ping.

Everything runs on temporary folders and stubs: the Keychain (SECURITY_CMD), the ping (CURL_CMD) and the network probe are
stubbed. The one exception reads the Eurex archive of this machine (marker `raw_data`) and writes its backup to a temporary folder.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import lzma
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from autocall import runlock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import backup_raw  # noqa: E402
import fetch_data  # noqa: E402
import health_check  # noqa: E402

TODAY = date(2026, 10, 26)
NOW = datetime(2026, 10, 26, 12, 0, tzinfo=timezone.utc)


def in_gate() -> bool:
    """True inside the weekly refresh gate, where wall-clock times are not asserted (the machine is loaded)."""
    return os.environ.get("AUTOCALL_REFRESH_GATE") == "1"


@pytest.fixture(autouse=True)
def no_inherited_lock(monkeypatch):
    """Inside a refresh the tests inherit AUTOCALL_RUNLOCK_HOLDER and AUTOCALL_BACKUP_DIR: neither may leak in."""
    monkeypatch.delenv(runlock.HOLDER_ENV, raising=False)
    monkeypatch.delenv(backup_raw.BACKUP_DIR_ENV, raising=False)


HOLDER_SCRIPT = (
    "import sys, time\n"
    "from autocall import runlock\n"
    "lock = runlock.RunLock(sys.argv[1], purpose='test holder').acquire()\n"
    "print('held', flush=True)\n"
    "time.sleep(600)\n"
)


@contextlib.contextmanager
def lock_holder(path: Path):
    """A separate process holding the run lock at `path`; killed on exit."""
    proc = subprocess.Popen([sys.executable, "-c", HOLDER_SCRIPT, str(path)], stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "held", "the holder process never took the lock"
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdout.close()


def sandbox(parent: Path, name: str) -> Path:
    path = parent / name
    path.mkdir()
    return path


def snapshot(folder: Path) -> dict[str, tuple[int, int]]:
    return {p.relative_to(folder).as_posix(): (p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(folder.rglob("*")) if p.is_file()}


# Run lock
def test_the_lock_is_exclusive_non_blocking_created_on_first_use_and_never_deleted(tmp_path):
    path = tmp_path / "results" / runlock.LOCK_NAME
    first = runlock.RunLock(path, "first").acquire()
    assert path.exists() and runlock.is_held(path) and first.held
    with pytest.raises(runlock.LockBusy) as busy:
        runlock.RunLock(path, "second").acquire(settle_s=0)
    assert busy.value.holder.pid == os.getpid() and busy.value.holder.purpose == "first" and "pid" in str(busy.value)
    with pytest.raises(RuntimeError):
        first.acquire()
    first.release()
    assert path.exists() and not runlock.is_held(path)  # released, never deleted, and the record is gone with the holder
    assert runlock.read_holder(path).pid is None
    with runlock.RunLock(path, "third"):
        assert runlock.is_held(path)
    assert not runlock.is_held(path)


def test_probing_writes_nothing_and_creates_nothing(tmp_path):
    path = tmp_path / "results" / runlock.LOCK_NAME
    assert runlock.is_held(path) is False and runlock.read_holder(path) is None
    assert not path.exists() and not path.parent.exists()
    with runlock.RunLock(path, "holder").acquire():
        before = (path.stat().st_mtime_ns, path.read_bytes())
        for _ in range(5):
            assert runlock.is_held(path) and runlock.read_holder(path).pid == os.getpid()
        assert (path.stat().st_mtime_ns, path.read_bytes()) == before


def test_the_default_lock_path_is_the_repository_one_even_when_results_are_redirected_to_a_staging_folder(tmp_path):
    out = subprocess.run(
        [sys.executable, "-c", "from autocall import runlock; print(runlock.default_lock_path())"],
        env={**os.environ, "AUTOCALL_RESULTS_DIR": str(tmp_path / "staging")},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert Path(out) == ROOT / "results" / ".refresh.lock"


def test_a_killed_holder_frees_the_lock_at_once_and_a_suspended_one_keeps_it(tmp_path):
    path = tmp_path / runlock.LOCK_NAME
    with lock_holder(path) as holder:
        os.kill(holder.pid, signal.SIGSTOP)
        time.sleep(0.2)
        assert runlock.is_held(path)  # asleep, not dead: still held
        with pytest.raises(runlock.LockBusy):
            runlock.RunLock(path).acquire()
        os.kill(holder.pid, signal.SIGKILL)
        holder.wait()
        assert not runlock.is_held(path)  # the kernel released it with the process
        runlock.RunLock(path).acquire().release()


def test_a_child_recognises_its_parents_lock_through_the_environment_and_a_stranger_is_refused(tmp_path):
    path = tmp_path / runlock.LOCK_NAME
    with lock_holder(path) as holder:
        env = {runlock.HOLDER_ENV: str(holder.pid)}
        assert runlock.inherited_holder(path, env).pid == holder.pid
        with runlock.hold(path, environ=env) as lock:
            assert lock is None  # no second lock: the parent's is the one
        for wrong in ({}, {runlock.HOLDER_ENV: str(holder.pid + 1)}, {runlock.HOLDER_ENV: str(os.getpid())}, {runlock.HOLDER_ENV: "nonsense"}):
            assert runlock.inherited_holder(path, wrong) is None
            with pytest.raises(runlock.LockBusy), runlock.hold(path, environ=wrong, settle_s=0):
                pytest.fail("a process that is not the holder's child took the lock")
        pid = holder.pid
    # the parent is gone: its pid in the environment is an orphan's, which takes the free lock like anyone
    assert runlock.inherited_holder(path, {runlock.HOLDER_ENV: str(pid)}) is None
    with runlock.hold(path, environ={runlock.HOLDER_ENV: str(pid)}) as lock:
        assert lock is not None and lock.held and runlock.is_held(path)
    assert not runlock.is_held(path)


def test_the_holder_itself_may_nest_hold(tmp_path):
    path = tmp_path / runlock.LOCK_NAME
    with runlock.RunLock(path, "outer").acquire():
        with runlock.hold(path, environ={runlock.HOLDER_ENV: str(os.getpid())}) as lock:
            assert lock is None


def test_python_m_autocall_runlock_reports_the_holder_and_writes_nothing(tmp_path):
    path = tmp_path / runlock.LOCK_NAME
    assert runlock.main([str(path)]) == 0 and not path.exists()
    with runlock.RunLock(path, "report").acquire():
        assert runlock.main([str(path)]) == 1


# fetch_data under the lock
@pytest.fixture
def lock_path(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "results" / runlock.LOCK_NAME
    monkeypatch.setattr(runlock, "default_lock_path", lambda: path)
    return path


def test_fetch_data_build_refuses_without_writing_during_a_refresh(tmp_path, lock_path, monkeypatch, capsys):
    calls: list[str] = []
    monkeypatch.setattr(fetch_data, "build_all", lambda *a, **k: calls.append("build") or {})
    monkeypatch.setattr(fetch_data.eurex_api, "fetch_missing_days", lambda *a, **k: calls.append("fetch") or [])
    with lock_holder(lock_path):
        before = snapshot(tmp_path)
        for argv in (["build"], ["fetch", "--source", "eurex"]):
            assert fetch_data.main(argv) == runlock.BUSY_EXIT_CODE == 75
            err = capsys.readouterr().err
            assert "refused" in err and "run lock" in err and "nothing was fetched or written" in err and "test holder" in err
        assert snapshot(tmp_path) == before
    assert calls == []
    assert fetch_data.main(["build"]) == 0 and calls == ["build"]


def test_fetch_data_holds_the_lock_while_it_runs_and_health_never_takes_it(tmp_path, lock_path, monkeypatch, capsys):
    held_during: list[bool] = []
    monkeypatch.setattr(fetch_data, "build_all", lambda *a, **k: held_during.append(runlock.is_held(lock_path)) or {})
    assert fetch_data.main(["build"]) == 0 and held_during == [True] and not runlock.is_held(lock_path)
    monkeypatch.setattr(fetch_data, "run_health_checks", lambda: {"ok": True, "sources": {}})
    monkeypatch.setattr(fetch_data, "format_table", lambda report: "table")
    with lock_holder(lock_path):
        assert fetch_data.main(["health"]) == 0  # read-only: a refresh running does not matter
    capsys.readouterr()


def test_the_children_of_a_refresh_are_not_refused_by_fetch_data(tmp_path, lock_path, monkeypatch, capsys):
    calls: list[str] = []
    monkeypatch.setattr(fetch_data, "build_all", lambda *a, **k: calls.append("build") or {})
    with lock_holder(lock_path) as holder:
        monkeypatch.setenv(runlock.HOLDER_ENV, str(holder.pid))  # what scripts/refresh.py exports to its subprocesses
        assert fetch_data.main(["build"]) == 0 and calls == ["build"]
        assert runlock.is_held(lock_path)  # still the parent's lock, untouched
    capsys.readouterr()


def test_fetch_data_says_when_an_archived_file_is_kept(monkeypatch, capsys):
    """A re-download that differs from the archived file is reported as kept, never as written."""
    monkeypatch.setattr(fetch_data.stoxx_files, "fetch_frozen_if_missing", lambda: False)
    entries = {
        "V2TX": {"ok": True, "changed": False, "bytes": 10, "kept_original": True, "refetched_sha256": "ab"},
        "V6I1": {"ok": True, "changed": True, "bytes": 12},
    }
    monkeypatch.setattr(fetch_data.stoxx_files, "fetch", lambda as_of: entries)
    assert fetch_data.cmd_fetch(SimpleNamespace(source="stoxx", as_of="20261026", full=False)) == 0
    out = capsys.readouterr().out
    assert "stoxx V2TX: ok, 10 bytes, kept as archived (the re-download differs; an archived file is never overwritten)" in out
    assert "stoxx V6I1: ok, 12 bytes, written" in out and "1 raw files written" in out


# backup_raw on temporary folders
EXPIRIES = ("20261120", "20261218")


def write_eurex_date(raw: Path, busdate: str, *, overview: bool = True, expiries: tuple[str, ...] = EXPIRIES, listed: tuple[str, ...] = EXPIRIES) -> Path:
    """data/raw/eurex/<busdate>/ as the fetch writes it: overview.json lists `listed`, one oesx file per entry of `expiries`."""
    folder = raw / "eurex" / busdate
    folder.mkdir(parents=True)
    if overview:
        rows = [{"date": e, "contractType": "M"} for e in listed] + [{"date": "20261030", "contractType": "E"}]
        (folder / "overview.json").write_text(json.dumps({"header": {"tradingDates": []}, "dataRows": rows}), encoding="utf-8")
    for e in expiries:
        (folder / f"oesx_{e}.json").write_text(json.dumps({"busdate": busdate, "expiry": e, "dataRowsCall": [[k, k * 0.37 + int(busdate[-2:])] for k in range(3000, 3040)]}), encoding="utf-8")
    (folder / "fexd_overview.json").write_text(json.dumps({"busdate": busdate, "dataRows": []}), encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps({"as_of": busdate, "files": {}}), encoding="utf-8")
    return folder


@pytest.fixture
def raw(tmp_path) -> Path:
    """A raw archive: three complete Eurex dates, one without overview.json, one missing a listed expiry file, and the frozen files."""
    raw = tmp_path / "machine" / "data" / "raw"
    for busdate in ("20261001", "20261002", "20261023"):
        write_eurex_date(raw, busdate)
    write_eurex_date(raw, "20261005", overview=False)
    write_eurex_date(raw, "20261006", expiries=EXPIRIES[:1])
    (raw / "stoxx").mkdir(parents=True)
    (raw / "stoxx" / "hbrbcpe.txt").write_text("Date;SX5E\n31.12.1986;775.00\n", encoding="utf-8")
    (raw / "stoxx" / "20261026").mkdir()
    (raw / "stoxx" / "20261026" / "h_v2tx.txt").write_text("not frozen", encoding="utf-8")  # full history at every fetch: not backed up
    (raw / "yahoo").mkdir()
    (raw / "yahoo" / "AIR.PA.json").write_text('{"chart": "legacy"}', encoding="utf-8")
    for busdate in ("20261026", "20261105"):
        (raw / "yahoo" / busdate).mkdir()
        (raw / "yahoo" / busdate / "SX5T.Z.csv").write_text(f"Date,Close\n2015-12-17,{busdate}\n", encoding="utf-8")
        (raw / "yahoo" / busdate / "SX5T.Z_meta.json").write_text('{"symbol": "SX5T.Z"}', encoding="utf-8")
    (raw / "yahoo" / "20261026" / "MC.PA.csv").write_text("Date,Close\n", encoding="utf-8")  # fetched again (period="max"): not backed up
    return raw


@pytest.fixture
def dest(tmp_path) -> Path:
    path = tmp_path / "backup_volume"
    path.mkdir()
    return path


FROZEN = {"stoxx/hbrbcpe.txt", "yahoo/AIR.PA.json", "yahoo/20261026/SX5T.Z.csv", "yahoo/20261026/SX5T.Z_meta.json"}


def test_backup_writes_one_archive_per_complete_date_and_a_second_backup_writes_nothing(raw, dest, tmp_path):
    report = backup_raw.run_backup(raw, dest, tmp_path / "no_repo", NOW, bundle=False)
    assert report.ok, report.errors
    manifest = json.loads((dest / backup_raw.MANIFEST_NAME).read_text())
    assert sorted(manifest["eurex"]) == ["20261001", "20261002", "20261023"]  # the two broken folders are skipped
    assert set(manifest["frozen"]) == FROZEN  # the first SX5T.Z archive only, no rolling file
    for key, entry in manifest["eurex"].items():
        archive = dest / "eurex" / key[:4] / f"{key}.tar.xz"
        assert entry["archive"] == f"eurex/{key[:4]}/{key}.tar.xz" and archive.is_file() and entry["sha256"] == backup_raw.sha256_file(archive)
        assert set(entry["files"]) == {"overview.json", "fexd_overview.json", "manifest.json", *(f"oesx_{e}.json" for e in EXPIRIES)}
        for name, info in entry["files"].items():
            assert info["sha256"] == backup_raw.sha256_file(raw / "eurex" / key / name)
    assert any("20261005" in n and "no overview.json" in n for n in report.notes)
    assert any("20261006" in n and "expiry file" in n for n in report.notes)
    assert not list(dest.rglob("*.tmp"))
    for rel in FROZEN:
        assert (dest / "frozen" / rel).read_bytes() == (raw / rel).read_bytes()
    before = snapshot(dest)
    second = backup_raw.run_backup(raw, dest, tmp_path / "no_repo", NOW + timedelta(days=1), bundle=False)
    assert second.ok and second.done == []
    assert snapshot(dest) == before  # not even the manifest


def test_a_new_date_adds_one_archive_and_the_existing_ones_are_never_rewritten(raw, dest, tmp_path):
    backup_raw.run_backup(raw, dest, tmp_path, NOW, bundle=False)
    old = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in dest.glob("eurex/*/*.tar.xz")}
    write_eurex_date(raw, "20261026")
    report = backup_raw.run_backup(raw, dest, tmp_path, NOW + timedelta(days=1), bundle=False)
    assert report.ok and len(report.done) == 2 and "20261026" in report.done[0]  # the new archive, then the manifest
    assert {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in old} == old
    assert sorted(json.loads((dest / backup_raw.MANIFEST_NAME).read_text())["eurex"]) == ["20261001", "20261002", "20261023", "20261026"]
    # a backed-up date whose overview is damaged on this machine (incomplete now): an error, the archive stays as it was
    (raw / "eurex" / "20261001" / "overview.json").write_text("{}", encoding="utf-8")
    damaged = backup_raw.run_backup(raw, dest, tmp_path, NOW + timedelta(days=2), bundle=False)
    assert not damaged.ok and any("20261001" in e and "incomplete on this machine now" in e and "restore" in e for e in damaged.errors)
    assert {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in old} == old and damaged.done == []


def test_a_file_fetched_later_into_a_backed_up_date_gets_a_new_archive_version_and_the_first_is_kept(raw, dest, tmp_path):
    """fetch_missing_days can add a product (FEXD, FESX) to a date folder that was already complete; the backup must carry it too."""
    assert backup_raw.run_backup(raw, dest, tmp_path, NOW, bundle=False).ok
    first = dest / "eurex" / "2026" / "20261001.tar.xz"
    kept = (first.stat().st_mtime_ns, first.read_bytes())
    folder = raw / "eurex" / "20261001"
    (folder / "fesx_overview.json").write_text('{"dataRows": [{"date": "20261218", "dSettle": 5500.0}]}', encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps({"as_of": "20261001", "files": {"fesx_overview.json": {}}}), encoding="utf-8")
    later = NOW + timedelta(days=1)
    report = backup_raw.run_backup(raw, dest, tmp_path, later, bundle=False)
    assert report.ok, report.errors
    assert any("20261001" in d and "20261001.v2.tar.xz" in d and "fesx_overview.json" in d and "manifest.json" in d for d in report.done)
    assert (first.stat().st_mtime_ns, first.read_bytes()) == kept  # the first archive is never rewritten
    entry = json.loads((dest / backup_raw.MANIFEST_NAME).read_text())["eurex"]["20261001"]
    assert entry["archive"] == "eurex/2026/20261001.v2.tar.xz" and entry["backed_up_at"] == later.isoformat()
    assert entry["files"]["fesx_overview.json"]["sha256"] == backup_raw.sha256_file(folder / "fesx_overview.json")
    assert [p["archive"] for p in entry["previous"]] == ["eurex/2026/20261001.tar.xz"] and "fesx_overview.json" not in entry["previous"][0]["files"]
    assert backup_raw.run_verify(dest, deep=True).ok
    restored = tmp_path / "restored"
    assert backup_raw.run_restore(dest, restored).ok
    assert {p.name: backup_raw.sha256_file(p) for p in (restored / "eurex" / "20261001").iterdir()} == {p.name: backup_raw.sha256_file(p) for p in folder.iterdir()}
    before = snapshot(dest)
    again = backup_raw.run_backup(raw, dest, tmp_path, later + timedelta(days=1), bundle=False)
    assert again.ok and again.done == [] and snapshot(dest) == before
    first.write_bytes(kept[1][:-3])  # an earlier version damaged in the destination: verify sees it
    assert not backup_raw.run_verify(dest).ok
    first.write_bytes(kept[1])
    (folder / "fexd_overview.json").unlink()  # a backed-up file lost on this machine: an error, no new version
    lost = backup_raw.run_backup(raw, dest, tmp_path, later + timedelta(days=2), bundle=False)
    assert not lost.ok and any("fexd_overview.json" in e and "missing on this machine" in e for e in lost.errors) and lost.done == []
    assert not (dest / "eurex" / "2026" / "20261001.v3.tar.xz").exists()


def test_an_archive_without_a_manifest_entry_is_adopted_when_it_matches_and_never_overwritten_when_it_does_not(raw, dest, tmp_path):
    backup_raw.run_backup(raw, dest, tmp_path, NOW, bundle=False)
    archive = dest / "eurex" / "2026" / "20261001.tar.xz"
    kept = archive.read_bytes()
    (dest / backup_raw.MANIFEST_NAME).unlink()  # a run that died between the archive and its manifest
    report = backup_raw.run_backup(raw, dest, tmp_path, NOW, bundle=False)
    assert report.ok and any("adopted" in n for n in report.notes) and archive.read_bytes() == kept
    (dest / backup_raw.MANIFEST_NAME).unlink()
    archive.write_bytes(b"not an archive")
    report = backup_raw.run_backup(raw, dest, tmp_path, NOW, bundle=False)
    assert not report.ok and any("20261001" in e for e in report.errors) and archive.read_bytes() == b"not an archive"


def test_a_frozen_file_that_changes_is_reported_and_its_first_copy_kept(raw, dest, tmp_path):
    backup_raw.run_backup(raw, dest, tmp_path, NOW, bundle=False)
    first = (dest / "frozen" / "stoxx" / "hbrbcpe.txt").read_bytes()
    (raw / "stoxx" / "hbrbcpe.txt").write_text("rewritten", encoding="utf-8")
    report = backup_raw.run_backup(raw, dest, tmp_path, NOW, bundle=False)
    assert not report.ok and any("stoxx/hbrbcpe.txt" in e and "changed" in e for e in report.errors)
    assert (dest / "frozen" / "stoxx" / "hbrbcpe.txt").read_bytes() == first


def test_verify_detects_one_changed_byte_and_deep_verify_reads_the_members(raw, dest, tmp_path):
    backup_raw.run_backup(raw, dest, tmp_path, NOW, bundle=False)
    assert backup_raw.run_verify(dest).ok and backup_raw.run_verify(dest, deep=True).ok
    archive = dest / "eurex" / "2026" / "20261002.tar.xz"
    original = archive.read_bytes()
    damaged = bytearray(original)
    damaged[len(damaged) // 2] ^= 0x01  # one bit of one byte
    archive.write_bytes(bytes(damaged))
    for deep in (False, True):
        report = backup_raw.run_verify(dest, deep=deep)
        assert not report.ok and any("20261002" in e and "sha256" in e for e in report.errors)
    archive.write_bytes(original)
    copy = dest / "frozen" / "yahoo" / "AIR.PA.json"
    copy.write_bytes(copy.read_bytes() + b" ")
    assert not backup_raw.run_verify(dest).ok
    copy.write_bytes(b'{"chart": "legacy"}')
    assert backup_raw.run_verify(dest).ok
    # a manifest whose per-file hash is wrong passes the archive check and fails the deep one
    path = dest / backup_raw.MANIFEST_NAME
    manifest = json.loads(path.read_text())
    manifest["eurex"]["20261023"]["files"]["overview.json"]["sha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    assert backup_raw.run_verify(dest).ok and not backup_raw.run_verify(dest, deep=True).ok


def test_restore_reproduces_every_sha256_and_never_overwrites_a_different_file(raw, dest, tmp_path):
    backup_raw.run_backup(raw, dest, tmp_path, NOW, bundle=False)
    target = tmp_path / "new_machine" / "data" / "raw"
    report = backup_raw.run_restore(dest, target)
    assert report.ok, report.errors
    expected = {p.relative_to(raw).as_posix(): backup_raw.sha256_file(p) for date_ in ("20261001", "20261002", "20261023") for p in (raw / "eurex" / date_).iterdir()}
    expected |= {rel: backup_raw.sha256_file(raw / rel) for rel in FROZEN}
    restored = {p.relative_to(target).as_posix(): backup_raw.sha256_file(p) for p in target.rglob("*") if p.is_file()}
    assert restored == expected  # every file, and nothing else (the two broken dates and the rolling files are not there)
    again = backup_raw.run_restore(dest, target)
    assert again.ok and again.done == []  # idempotent: identical files are left alone
    victim = target / "eurex" / "20261001" / "overview.json"
    victim.write_text("changed by hand", encoding="utf-8")
    conflict = backup_raw.run_restore(dest, target)
    assert not conflict.ok and any("not overwritten" in e for e in conflict.errors) and victim.read_text() == "changed by hand"
    damaged = dest / "eurex" / "2026" / "20261002.tar.xz"
    damaged.write_bytes(damaged.read_bytes()[:-5])
    assert not backup_raw.run_restore(dest, tmp_path / "elsewhere").ok  # a corrupted archive is refused, not half-restored


def test_without_a_destination_nothing_is_written_and_the_exit_code_is_1_with_a_clear_message(raw, tmp_path, capsys):
    before = snapshot(tmp_path)
    for argv in (["backup"], ["verify"], ["restore", "--to", str(tmp_path / "out")]):
        assert backup_raw.main(argv, raw=raw, repo=tmp_path, environ={}) == 1
        err = capsys.readouterr().err
        assert "AUTOCALL_BACKUP_DIR is not set" in err and "nothing was written" in err and "ops/README.md" in err
    assert backup_raw.main(["backup"], raw=raw, repo=tmp_path, environ={"AUTOCALL_BACKUP_DIR": "  "}) == 1
    assert snapshot(tmp_path) == before and not (tmp_path / "out").exists()


def test_a_destination_that_does_not_exist_is_an_error_and_is_never_created(raw, tmp_path, lock_path, capsys):
    missing = tmp_path / "Volumes" / "Backup" / "autocall"  # an unplugged disk
    assert backup_raw.main(["backup"], raw=raw, repo=tmp_path, environ={backup_raw.BACKUP_DIR_ENV: str(missing)}) == 1
    out = capsys.readouterr()
    assert "does not exist" in out.err and not missing.exists() and not missing.parent.exists()


def test_backup_goes_through_main_with_the_environment_and_prints_what_it_did(raw, dest, tmp_path, lock_path, capsys):
    argv = ["backup"]
    env = {backup_raw.BACKUP_DIR_ENV: str(dest)}
    assert backup_raw.main(argv, raw=raw, repo=tmp_path / "no_repo", environ=env) == 0
    out = capsys.readouterr().out
    assert "backup: eurex 20261001" in out and "backup: ok" in out
    assert backup_raw.main(["verify", "--deep"], raw=raw, environ=env) == 0
    assert "verify: ok" in capsys.readouterr().out
    assert backup_raw.main(["restore", "--to", str(tmp_path / "restored")], environ=env) == 0
    assert (tmp_path / "restored" / "eurex" / "20261023" / "overview.json").is_file()
    capsys.readouterr()


def test_backup_and_restore_refuse_while_a_refresh_holds_the_lock_but_verify_does_not(raw, dest, tmp_path, lock_path, capsys):
    env = {backup_raw.BACKUP_DIR_ENV: str(dest)}
    assert backup_raw.main(["backup"], raw=raw, repo=tmp_path, environ=env) == 0
    with lock_holder(lock_path):
        before = snapshot(tmp_path)
        assert backup_raw.main(["backup"], raw=raw, repo=tmp_path, environ=env) == runlock.BUSY_EXIT_CODE
        assert backup_raw.main(["restore", "--to", str(tmp_path / "out")], raw=raw, environ=env) == runlock.BUSY_EXIT_CODE
        assert "refused" in capsys.readouterr().err
        assert backup_raw.main(["verify"], raw=raw, environ=env) == 0
        assert snapshot(tmp_path) == before and not (tmp_path / "out").exists()


# backup_raw: rolling STOXX archives and the working tree
def add_rolling_stoxx(raw: Path) -> list[str]:
    """Two fetches of the STOXX 3-month files and a failed answer; returns the paths (relative to raw) that must be backed up."""
    out = []
    for fetch, first, last in (("20261026", "24.07.2026", "23.10.2026"), ("20270125", "26.10.2026", "22.01.2027")):
        folder = raw / "stoxx" / fetch
        folder.mkdir(parents=True, exist_ok=True)
        for name, symbol, level in (("h_3msx5e.txt", "SX5E", 6068.22), ("h_3msx5t.txt", "SX5T", 15095.99)):
            (folder / name).write_text(f"Date;Symbol;Indexvalue;\n{first};{symbol};{level};\n{last};{symbol};{level + 1};\n", encoding="utf-8")
            out.append(f"stoxx/{fetch}/{name}")
    (raw / "stoxx" / "20270125" / "h_3msx5e.txt.failed").write_text("<html>login</html>", encoding="utf-8")  # not data
    return sorted(out)


def write_worktree(repo: Path) -> list[str]:
    """The working tree a refresh leaves uncommitted, plus what the backup leaves out (staging folder, .tmp, .previous, PNG copies, results/metrics); returns the paths that must be backed up."""
    kept = {
        "data/processed/sx5t_history.csv": "date,close,source\n2026-10-22,15142.74,stoxx_3m\n2026-10-23,15095.99,stoxx_3m\n",
        "data/processed/market_20261023.json": '{"valuation_date": "2026-10-23"}',
        "data/processed/market_latest.json": '{"latest": "market_20261023.json"}',
        "results/history/20261016/metrics/pricing.json": '{"coupon_solved": 0.06}',
        "results/history/20261023/metrics/pricing.json": '{"coupon_solved": 0.06}',  # the same content: one object for both
        "results/history/20261023/archived.json": '{"valuation_date": "2026-10-23", "accepted_checks": []}',
        "results/timeseries.csv": "valuation_date,coupon_solved\n2026-10-23,0.0671511\n",
    }
    left_out = {
        "data/processed/sx5t_history.csv.tmp": "half-written",
        "results/history/.20261030.tmp-4242/metrics/pricing.json": "{}",
        "results/history/20261009.previous/metrics/pricing.json": "{}",
        "results/history/20261016/figures/payoff.png": "png",
        "results/metrics/pricing.json": '{"coupon_solved": 0.06}',
    }
    for rel, text in {**kept, **left_out}.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    return sorted(kept)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_the_rolling_stoxx_archives_and_the_working_tree_are_backed_up_verified_deep_and_restored(raw, dest, tmp_path):
    repo = raw.parents[1]
    rolling, worktree = add_rolling_stoxx(raw), write_worktree(repo)
    report = backup_raw.run_backup(raw, dest, repo, NOW, bundle=False)
    assert report.ok, report.errors
    manifest = json.loads((dest / backup_raw.MANIFEST_NAME).read_text())
    assert sorted(manifest["rolling"]) == rolling  # every fetch's 3-month files, not the failed answer nor h_v2tx.txt
    assert sorted(manifest["worktree"]) == worktree  # the staging folder, .tmp, .previous, figures/ and results/metrics are left out
    assert set(manifest["frozen"]) == FROZEN and sorted(manifest["eurex"]) == ["20261001", "20261002", "20261023"]  # unchanged
    for section, base in (("rolling", raw), ("worktree", repo)):
        for rel, entry in manifest[section].items():
            data = (base / rel).read_bytes()
            assert entry["sha256"] == sha(data) and entry["bytes"] == len(data) and entry["object"] == f"objects/{sha(data)[:2]}/{sha(data)}.xz"
            obj = dest / entry["object"]
            assert lzma.decompress(obj.read_bytes()) == data and entry["object_sha256"] == sha(obj.read_bytes()) and entry["object_bytes"] == obj.stat().st_size
            assert entry["backed_up_at"] == NOW.isoformat() and "previous" not in entry
    distinct = {e["sha256"] for section in ("rolling", "worktree") for e in manifest[section].values()}
    assert len(list((dest / "objects").rglob("*.xz"))) == len(distinct) == len(rolling) + len(worktree) - 1  # content addressed
    assert any(d.startswith(f"rolling: {len(rolling)} new and 0 changed") for d in report.done)
    assert any(d.startswith(f"worktree: {len(worktree)} new and 0 changed") for d in report.done)
    assert not list(dest.rglob("*.tmp"))
    assert backup_raw.run_verify(dest).ok and backup_raw.run_verify(dest, deep=True).ok
    before = snapshot(dest)
    second = backup_raw.run_backup(raw, dest, repo, NOW + timedelta(days=1), bundle=False)
    assert second.ok and second.done == [] and snapshot(dest) == before  # idempotent: not even the manifest is rewritten
    # the disk is lost: data/raw and the working tree come back from the backup alone
    new_raw, new_repo = tmp_path / "new_machine" / "data" / "raw", tmp_path / "new_worktree"
    restored = backup_raw.run_restore(dest, new_raw, worktree_to=new_repo)
    assert restored.ok, restored.errors
    assert {p.relative_to(new_repo).as_posix(): sha(p.read_bytes()) for p in new_repo.rglob("*") if p.is_file()} == {rel: sha((repo / rel).read_bytes()) for rel in worktree}
    for rel in rolling:
        assert (new_raw / rel).read_bytes() == (raw / rel).read_bytes()
    assert not (new_raw / "stoxx" / "20270125" / "h_3msx5e.txt.failed").exists()
    again = backup_raw.run_restore(dest, new_raw, worktree_to=new_repo)
    assert again.ok and again.done == []  # identical files are left alone
    only_raw = backup_raw.run_restore(dest, tmp_path / "raw_only")
    assert only_raw.ok and not any(d.startswith("worktree") for d in only_raw.done)  # `--to` alone restores no working-tree file


def test_a_changed_working_tree_file_gets_a_new_version_and_a_removed_one_is_kept_but_not_restored(raw, dest, tmp_path):
    repo = raw.parents[1]
    write_worktree(repo)
    assert backup_raw.run_backup(raw, dest, repo, NOW, bundle=False).ok
    first = json.loads((dest / backup_raw.MANIFEST_NAME).read_text())["worktree"]
    series = repo / "data" / "processed" / "sx5t_history.csv"
    old_bytes = series.read_bytes()
    series.write_bytes(old_bytes.replace(b"15095.99", b"15096.01"))  # a revision that keeps the size is still seen
    assert len(series.read_bytes()) == len(old_bytes)
    removed = repo / "results" / "history" / "20261023" / "archived.json"
    removed_bytes = removed.read_bytes()
    removed.unlink()  # removed on purpose (a history folder replaced by a smaller layout): not an error
    later = NOW + timedelta(days=1)
    report = backup_raw.run_backup(raw, dest, repo, later, bundle=False)
    assert report.ok, report.errors
    assert any(d.startswith("worktree: 0 new and 1 changed") and "sx5t_history.csv" in d and "previous" in d for d in report.done)
    assert any("no longer here" in n and "results/history/20261023/archived.json" in n for n in report.notes)
    manifest = json.loads((dest / backup_raw.MANIFEST_NAME).read_text())["worktree"]
    entry = manifest["data/processed/sx5t_history.csv"]
    assert entry["sha256"] == sha(series.read_bytes()) and entry["backed_up_at"] == later.isoformat()
    old = first["data/processed/sx5t_history.csv"]
    assert entry["previous"] == [old] and lzma.decompress((dest / old["object"]).read_bytes()) == old_bytes  # the first version stays
    assert manifest["results/history/20261023/archived.json"]["gone_since"] == later.isoformat()
    assert backup_raw.run_verify(dest, deep=True).ok
    target = tmp_path / "restored"
    restored = backup_raw.run_restore(dest, None, worktree_to=target)
    assert restored.ok and (target / "data" / "processed" / "sx5t_history.csv").read_bytes() == series.read_bytes()  # the newest
    assert not (target / "results" / "history" / "20261023" / "archived.json").exists()
    assert any("not restored" in n and "archived.json" in n for n in restored.notes)
    objects = sorted(p.name for p in (dest / "objects").rglob("*.xz"))
    removed.write_bytes(removed_bytes)  # back with the same content: current again, no new object
    back = backup_raw.run_backup(raw, dest, repo, later + timedelta(days=1), bundle=False)
    assert back.ok and any("back with the content" in n for n in back.notes)
    assert "gone_since" not in json.loads((dest / backup_raw.MANIFEST_NAME).read_text())["worktree"]["results/history/20261023/archived.json"]
    assert sorted(p.name for p in (dest / "objects").rglob("*.xz")) == objects


def test_a_rolling_stoxx_file_rewritten_gets_a_new_version_and_one_lost_is_an_error_until_restored(raw, dest, tmp_path):
    add_rolling_stoxx(raw)
    no_repo = tmp_path / "no_repo"
    assert backup_raw.run_backup(raw, dest, no_repo, NOW, bundle=False).ok
    path = raw / "stoxx" / "20261026" / "h_3msx5t.txt"
    first = path.read_bytes()
    path.write_bytes(first + b"26.10.2026;SX5T;15100.0;\n")  # a second fetch on the same day: write_raw rewrites the file
    report = backup_raw.run_backup(raw, dest, no_repo, NOW, bundle=False)
    assert report.ok and any(d.startswith("rolling: 0 new and 1 changed") for d in report.done)
    entry = json.loads((dest / backup_raw.MANIFEST_NAME).read_text())["rolling"]["stoxx/20261026/h_3msx5t.txt"]
    assert len(entry["previous"]) == 1 and lzma.decompress((dest / entry["previous"][0]["object"]).read_bytes()) == first
    newest = path.read_bytes()
    path.unlink()  # raw files are never deleted: a lost one is an error, as for an Eurex file
    lost = backup_raw.run_backup(raw, dest, no_repo, NOW + timedelta(days=1), bundle=False)
    assert not lost.ok and any("stoxx/20261026/h_3msx5t.txt" in e and "missing on this machine" in e and "restore --to" in e for e in lost.errors)
    assert backup_raw.run_restore(dest, raw).ok and path.read_bytes() == newest  # the newest version comes back
    assert backup_raw.run_backup(raw, dest, no_repo, NOW + timedelta(days=2), bundle=False).ok


def test_verify_detects_a_damaged_object_deep_verify_a_wrong_content_hash_and_restore_refuses_both(raw, dest, tmp_path):
    repo = raw.parents[1]
    write_worktree(repo)
    backup_raw.run_backup(raw, dest, repo, NOW, bundle=False)
    path = dest / backup_raw.MANIFEST_NAME
    manifest = json.loads(path.read_text())
    rel = "data/processed/sx5t_history.csv"
    obj = dest / manifest["worktree"][rel]["object"]
    original = obj.read_bytes()
    damaged = bytearray(original)
    damaged[len(damaged) // 2] ^= 0x01
    obj.write_bytes(bytes(damaged))
    for deep in (False, True):
        report = backup_raw.run_verify(dest, deep=deep)
        assert not report.ok and any(f"worktree {rel}" in e and "sha256" in e for e in report.errors)
    refused = backup_raw.run_restore(dest, None, worktree_to=tmp_path / "out")
    assert not refused.ok and not (tmp_path / "out" / rel).exists()  # a damaged object is never restored
    obj.write_bytes(original)
    assert backup_raw.run_verify(dest, deep=True).ok
    manifest["worktree"][rel]["sha256"] = "0" * 64  # the object is intact, the content hash recorded for it is not
    path.write_text(json.dumps(manifest))
    assert backup_raw.run_verify(dest).ok and not backup_raw.run_verify(dest, deep=True).ok
    assert not backup_raw.run_restore(dest, None, worktree_to=tmp_path / "out2").ok and not (tmp_path / "out2" / rel).exists()
    manifest = json.loads(path.read_text())
    manifest["worktree"][rel]["sha256"] = sha((repo / rel).read_bytes())
    manifest["worktree"]["../../escape.txt"] = manifest["worktree"][rel]  # a path out of the target is refused
    path.write_text(json.dumps(manifest))
    escape = backup_raw.run_restore(dest, None, worktree_to=tmp_path / "out3")
    assert not escape.ok and any("unexpected path" in e for e in escape.errors) and not (tmp_path / "escape.txt").exists()


def test_restore_worktree_to_never_overwrites_a_different_file_and_restore_needs_a_target(raw, dest, tmp_path, lock_path, capsys):
    repo = raw.parents[1]
    write_worktree(repo)
    env = {backup_raw.BACKUP_DIR_ENV: str(dest)}
    assert backup_raw.main(["backup"], raw=raw, repo=repo, environ=env) == 0
    out = capsys.readouterr().out
    assert "backup: worktree: 7 new and 0 changed" in out and "backup: ok" in out
    assert backup_raw.main(["verify", "--deep"], environ=env) == 0
    assert "objects decompressed" in capsys.readouterr().out
    clone = tmp_path / "clone"  # a fresh clone holds the committed, older version of a series
    (clone / "data" / "processed").mkdir(parents=True)
    (clone / "data" / "processed" / "sx5t_history.csv").write_text("the committed version", encoding="utf-8")
    assert backup_raw.main(["restore", "--worktree-to", str(clone)], environ=env) == 1
    assert "not overwritten" in capsys.readouterr().err
    assert (clone / "data" / "processed" / "sx5t_history.csv").read_text() == "the committed version"
    assert (clone / "results" / "timeseries.csv").read_bytes() == (repo / "results" / "timeseries.csv").read_bytes()  # the others are written
    assert not (clone / "eurex").exists()  # no --to: nothing of data/raw
    with pytest.raises(SystemExit) as exc:
        backup_raw.main(["restore"], environ=env)
    assert exc.value.code == 2 and "--worktree-to" in capsys.readouterr().err


def git_available() -> bool:
    return shutil.which("git") is not None


@pytest.mark.skipif(not git_available(), reason="git is needed to bundle a repository")
def test_the_repository_bundle_is_replaced_weekly_and_listed_by_a_deep_verify(raw, dest, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    for args in (["init", "-q"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "first"]):
        subprocess.run(["git", "-C", str(repo), *args], env=env, check=True, capture_output=True)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], env=env, check=True, capture_output=True, text=True).stdout.strip()
    first = backup_raw.run_backup(raw, dest, repo, NOW)
    assert first.ok, first.errors
    bundle = json.loads((dest / backup_raw.MANIFEST_NAME).read_text())["bundle"]
    assert bundle["head"] == head and bundle["sha256"] == backup_raw.sha256_file(dest / "repo.bundle") and bundle["created_at"] == NOW.isoformat()
    assert backup_raw.run_verify(dest, deep=True).ok
    kept = backup_raw.run_backup(raw, dest, repo, NOW + timedelta(days=6))
    assert kept.ok and kept.done == [] and json.loads((dest / backup_raw.MANIFEST_NAME).read_text())["bundle"]["created_at"] == NOW.isoformat()
    replaced_at = NOW + timedelta(days=8)
    replaced = backup_raw.run_backup(raw, dest, repo, replaced_at)
    assert replaced.ok and any(line.startswith("bundle:") for line in replaced.done)
    assert json.loads((dest / backup_raw.MANIFEST_NAME).read_text())["bundle"]["created_at"] == replaced_at.isoformat()
    assert not list(dest.glob("*.tmp"))
    # no repository, no bundle, no failure
    other = sandbox(tmp_path, "other")
    plain = backup_raw.run_backup(raw, other, tmp_path / "not_a_repo", NOW)
    assert plain.ok and any("not a git repository" in n for n in plain.notes) and not (other / "repo.bundle").exists()


@pytest.mark.raw_data("data/raw/eurex/20261023")
def test_the_archived_eurex_dates_of_this_machine_back_up_to_a_scratch_destination_fast_and_small(tmp_path):
    """Read-only on data/raw. Backs up the 20 newest complete dates plus the frozen files, seen through symbolic links, so the cost does not grow with the archive.

    The working tree is left out (`worktree=False`): its cost grows with results/history and the synthetic tests cover it.
    """
    real_raw = ROOT / "data" / "raw"
    dates = backup_raw.complete_eurex_dates(real_raw)[-20:]
    view = tmp_path / "raw_view"
    (view / "eurex").mkdir(parents=True)
    for d in dates:
        key = d.strftime("%Y%m%d")
        (view / "eurex" / key).symlink_to(real_raw / "eurex" / key, target_is_directory=True)
    for name in ("stoxx", "yahoo"):
        if (real_raw / name).is_dir():
            (view / name).symlink_to(real_raw / name, target_is_directory=True)
    scratch = tmp_path / "scratch_destination"
    scratch.mkdir()
    t0 = time.perf_counter()
    report = backup_raw.run_backup(view, scratch, ROOT, bundle=False, worktree=False)
    seconds = time.perf_counter() - t0
    size = sum(p.stat().st_size for p in (scratch / "eurex").rglob("*.tar.xz"))
    load = os.getloadavg()[0]
    assert report.ok, report.errors
    assert 1 <= len(dates) == len(list((scratch / "eurex").rglob("*.tar.xz"))) <= 20
    assert backup_raw.run_verify(scratch, deep=True).ok
    if in_gate():
        pytest.skip(
            f"refresh gate: the backup is checked (ok, {len(dates)} archives, verified); its time ({seconds:.1f} s, load average {load:.1f}) "
            f"and size ({size / 1e6:.2f} MB) are bounds of a quiet machine, not asserted after the refresh's Monte Carlo"
        )
    assert seconds < 10, f"{seconds:.1f} s for {len(dates)} dates and the frozen files (load average {load:.1f})"
    assert size < 1.5e6, f"{size / 1e6:.2f} MB for {len(dates)} dates"


# health_check row `backup`
def test_the_backup_row_warns_without_a_destination_and_reads_the_manifest_only(raw, dest, tmp_path):
    row = health_check.backup_row(raw, TODAY, environ={})
    assert row["check"] == "backup" and not row["ok"] and row.get("warning") and "AUTOCALL_BACKUP_DIR is not set" in row["detail"]
    env = {backup_raw.BACKUP_DIR_ENV: str(dest)}
    row = health_check.backup_row(raw, TODAY, environ=env)  # a destination with no manifest: the two old dates are due
    assert not row["ok"] and not row.get("warning") and "2 complete Eurex date(s) older than 7 days not backed up" in row["detail"] and "2026-10-01" in row["detail"]
    backup_raw.run_backup(raw, dest, tmp_path, NOW, bundle=False)
    row = health_check.backup_row(raw, TODAY, environ=env)
    assert row["ok"] and "3 Eurex dates" in row["detail"] and row["last_date"] == "2026-10-23"
    for archive in dest.glob("eurex/*/*.tar.xz"):  # the row never opens an archive
        archive.write_bytes(b"corrupt")
    assert health_check.backup_row(raw, TODAY, environ=env)["ok"]
    write_eurex_date(raw, "20261009")  # older than 7 days, not in the manifest
    row = health_check.backup_row(raw, TODAY, environ=env)
    assert not row["ok"] and "1 complete Eurex date(s)" in row["detail"] and "2026-10-09" in row["detail"]
    write_eurex_date(raw, "20261026")  # younger than 7 days: not due yet
    assert "1 complete Eurex date(s)" in health_check.backup_row(raw, TODAY, environ=env)["detail"]


def test_the_backup_row_fails_on_an_unreadable_destination_or_manifest(raw, dest, tmp_path):
    env = {backup_raw.BACKUP_DIR_ENV: str(tmp_path / "unplugged")}
    row = health_check.backup_row(raw, TODAY, environ=env)
    assert not row["ok"] and not row.get("warning") and "does not exist" in row["detail"]
    (dest / backup_raw.MANIFEST_NAME).write_text("{not json", encoding="utf-8")
    row = health_check.backup_row(raw, TODAY, environ={backup_raw.BACKUP_DIR_ENV: str(dest)})
    assert not row["ok"] and "unreadable" in row["detail"]


def test_a_backup_warning_does_not_fail_the_health_check_but_counts_as_a_warning(raw):
    row = health_check.backup_row(raw, TODAY, environ={})
    assert health_check.verdict(row) == "WARN"
    report = {"ok": True, "warnings": ["backup"], "checked_at": "now", "rows": [row]}
    assert "overall: ok, 1 warning (backup)" in health_check.format_table(report)


# launchd wrappers, run with stubs
needs_probe_curl = pytest.mark.skipif(shutil.which("bash") is None or not Path("/usr/bin/curl").exists(), reason="bash and /usr/bin/curl are needed to run the launchd wrappers (network probe)")
PING = "https://ping.test/0123-uuid"


def write_stub(path: Path, body: str) -> Path:
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(0o755)
    return path


def wrapper_env(tmp_path: Path, *, uv_body: str | None = None, curl_rc: int = 0, keychain: str | None = None, ping_file: tuple[str, int] | None = None, ping: str | None = None) -> dict:
    """Environment of a wrapper run: stubs for uv, the notifier, caffeinate, curl and security, a HOME inside `tmp_path`, no ping URL and no backup destination unless given."""
    calls = tmp_path / "calls.txt"
    write_stub(tmp_path / "uv", uv_body or f'echo "$*" >> "{calls}"\n')
    write_stub(tmp_path / "notify", f'echo "$2" >> "{tmp_path / "notes.txt"}"\n')
    write_stub(tmp_path / "caffeinate", f'echo "$*" >> "{tmp_path / "caffeinate.txt"}"\n')
    write_stub(tmp_path / "curl", f'echo "$*" >> "{tmp_path / "curl.txt"}"\nexit {curl_rc}\n')
    write_stub(tmp_path / "security", f'echo "$*" >> "{tmp_path / "security.txt"}"\n' + (f"echo '{keychain}'\nexit 0\n" if keychain else "exit 44\n"))
    (tmp_path / "home").mkdir(exist_ok=True)
    ping_path = tmp_path / "home" / "ping_url"
    if ping_file is not None:
        ping_path.write_text(ping_file[0] + "\n")
        ping_path.chmod(ping_file[1])
    env = {k: v for k, v in os.environ.items() if k not in ("AUTOCALL_PING_URL", "AUTOCALL_BACKUP_DIR", runlock.HOLDER_ENV)}
    env.update(
        HOME=str(tmp_path / "home"),
        UV=str(tmp_path / "uv"),
        NOTIFY_CMD=str(tmp_path / "notify"),
        CAFFEINATE_CMD=str(tmp_path / "caffeinate"),
        CURL_CMD=str(tmp_path / "curl"),
        SECURITY_CMD=str(tmp_path / "security"),
        PING_URL_FILE=str(ping_path),
        NETWORK_WAIT_SECONDS="0",
        NETWORK_PROBE_URL="http://127.0.0.1:9/",
    )
    if ping:
        env["AUTOCALL_PING_URL"] = ping
    return env


def stub_uv(tmp_path: Path, *, refresh_rc: int = 0, health_rc: int = 0, backup_rc: int = 0, fetch_rc: int = 0) -> str:
    return (
        f'echo "$*" >> "{tmp_path / "calls.txt"}"\n'
        "case \"$*\" in\n"
        f'  *refresh.py*) echo $$ > "{tmp_path / "refresh_pid.txt"}"; exit {refresh_rc};;\n'
        f"  *backup_raw.py*) exit {backup_rc};;\n"
        f"  *fetch_data.py*) exit {fetch_rc};;\n"
        f"  *health_check.py*) exit {health_rc};;\n"
        "esac\n"
    )


def run_wrapper(tmp_path: Path, name: str, *, refresh_rc: int = 0, health_rc: int = 0, backup_rc: int = 0, fetch_rc: int = 0, **env_kw) -> SimpleNamespace:
    """Run a copy of ops/<name> with the stubs of `wrapper_env` and a uv stub that exits with the given codes."""
    ops = tmp_path / "ops"
    ops.mkdir(exist_ok=True)
    shutil.copy2(ROOT / "ops" / name, ops / name)
    env = wrapper_env(tmp_path, uv_body=stub_uv(tmp_path, refresh_rc=refresh_rc, health_rc=health_rc, backup_rc=backup_rc, fetch_rc=fetch_rc), **env_kw)
    proc = subprocess.run(["bash", str(ops / name)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)

    def read(filename: str) -> list[str]:
        path = tmp_path / filename
        return path.read_text().splitlines() if path.exists() else []

    pid = read("refresh_pid.txt")
    return SimpleNamespace(
        rc=proc.returncode,
        out=proc.stdout + proc.stderr,
        calls=read("calls.txt"),
        notes=read("notes.txt"),
        caffeinate=read("caffeinate.txt"),
        curl=read("curl.txt"),
        security=read("security.txt"),
        refresh_pid=pid[0] if pid else None,
    )


REFRESH_CALL = "run --frozen python scripts/refresh.py --skip-if-ok-within-days 5 --deadline-minutes 240 --timeout-minutes 60 --lock-wait-minutes 15"
BACKUP_CALL = "run --frozen python scripts/backup_raw.py backup"
HEALTH_CALL = "run --frozen python scripts/health_check.py --no-network --warnings-exit-code 2"
FETCH_CALL = "run --frozen python scripts/fetch_data.py fetch --source eurex"


@needs_probe_curl
@pytest.mark.parametrize(
    "refresh_rc, health_rc, expected_rc, notified",
    [(0, 0, 0, None), (1, 1, 1, "Refresh failed (exit 1)"), (0, 2, 2, "Refresh ok with warnings"), (0, 1, 1, "Health check failed"), (143, 0, 143, "Refresh failed (exit 143)")],
)
def test_the_refresh_wrapper_backs_up_after_the_refresh_whatever_its_outcome_and_notifies_only_on_failure(tmp_path, refresh_rc, health_rc, expected_rc, notified):
    w = run_wrapper(tmp_path, "run_refresh.sh", refresh_rc=refresh_rc, health_rc=health_rc)
    assert w.rc == expected_rc
    assert w.calls == [REFRESH_CALL, BACKUP_CALL, HEALTH_CALL]  # the backup runs after a failed refresh too
    if notified is None:
        assert w.notes == []  # a successful run is silent
    else:
        assert len(w.notes) == 1 and notified in w.notes[0]
    assert w.curl == [] and w.security == ["find-generic-password -s autocall-ping -w"]  # no URL configured: looked up in the (stub) Keychain, no ping


@needs_probe_curl
def test_the_refresh_wrapper_keeps_the_mac_awake_for_the_pid_of_the_refresh(tmp_path):
    w = run_wrapper(tmp_path, "run_refresh.sh")
    assert w.refresh_pid is not None and w.caffeinate == [f"-i -w {w.refresh_pid}"]


@needs_probe_curl
@pytest.mark.parametrize(
    "refresh_rc, backup_rc, health_rc, expected_rc, notes",
    [(0, 1, 0, 0, ["Backup failed (exit 1"]), (1, 1, 1, 1, ["Backup failed (exit 1", "Refresh failed (exit 1)"]), (0, 2, 2, 2, ["Backup failed (exit 2", "Refresh ok with warnings"])],
)
def test_a_backup_failure_notifies_and_never_changes_the_exit_code(tmp_path, refresh_rc, backup_rc, health_rc, expected_rc, notes):
    w = run_wrapper(tmp_path, "run_refresh.sh", refresh_rc=refresh_rc, backup_rc=backup_rc, health_rc=health_rc)
    assert w.rc == expected_rc and w.calls == [REFRESH_CALL, BACKUP_CALL, HEALTH_CALL]
    assert len(w.notes) == len(notes) and all(expected in got for expected, got in zip(notes, w.notes, strict=True))


@needs_probe_curl
def test_a_backup_refused_by_the_run_lock_is_a_quiet_skip(tmp_path):
    """Exit 75 means another writer holds the lock; the next slot backs up."""
    w = run_wrapper(tmp_path, "run_refresh.sh", backup_rc=75)
    assert w.rc == 0 and w.calls == [REFRESH_CALL, BACKUP_CALL, HEALTH_CALL] and w.notes == [] and "backup skipped" in w.out


@needs_probe_curl
@pytest.mark.parametrize("refresh_rc, health_rc, suffix", [(0, 0, "0"), (0, 2, "2"), (1, 1, "1"), (0, 1, "1"), (143, 0, "143")])
def test_the_refresh_wrapper_pings_with_the_exit_code_as_suffix(tmp_path, refresh_rc, health_rc, suffix):
    w = run_wrapper(tmp_path, "run_refresh.sh", refresh_rc=refresh_rc, health_rc=health_rc, ping=PING + "/")  # a trailing slash is dropped
    assert w.curl == [f"-fsS -m 10 --retry 3 {PING}/{suffix}"]
    assert w.security == []  # the environment variable wins: no Keychain lookup


@needs_probe_curl
@pytest.mark.parametrize(
    "fetch_rc, health_rc, suffix",
    [(0, 0, "0"), (0, 2, "2"), (0, 1, "1"), (1, 0, "1"), (75, 0, "0")],
)
def test_the_daily_wrapper_pings_with_the_exit_code_as_suffix(tmp_path, fetch_rc, health_rc, suffix):
    w = run_wrapper(tmp_path, "run_health_check.sh", fetch_rc=fetch_rc, health_rc=health_rc, ping=PING)
    assert w.curl == [f"-fsS -m 10 --retry 3 {PING}/{suffix}"]


@needs_probe_curl
@pytest.mark.parametrize("name", ["run_refresh.sh", "run_health_check.sh"])
def test_no_ping_without_a_url_and_a_failed_ping_changes_nothing(tmp_path, name):
    quiet = run_wrapper(sandbox(tmp_path, "quiet"), name)
    assert quiet.rc == 0 and quiet.curl == [] and quiet.security == ["find-generic-password -s autocall-ping -w"]
    failing = run_wrapper(sandbox(tmp_path, "failing"), name, ping=PING, curl_rc=22)
    assert failing.rc == 0 and failing.curl == [f"-fsS -m 10 --retry 3 {PING}/0"]  # curl failed, the exit code did not move
    assert "ping: not delivered" in failing.out and PING not in failing.out  # the URL is never logged


@needs_probe_curl
@pytest.mark.parametrize("name", ["run_refresh.sh", "run_health_check.sh"])
def test_the_ping_url_comes_from_the_keychain_then_from_a_private_file(tmp_path, name):
    keychain = run_wrapper(sandbox(tmp_path, "keychain"), name, keychain="https://keychain.test/abc", ping_file=("https://file.test/def", 0o600))
    assert keychain.curl == ["-fsS -m 10 --retry 3 https://keychain.test/abc/0"] and keychain.security == ["find-generic-password -s autocall-ping -w"]
    private = run_wrapper(sandbox(tmp_path, "private"), name, ping_file=("https://file.test/def", 0o600))
    assert private.curl == ["-fsS -m 10 --retry 3 https://file.test/def/0"]
    open_file = run_wrapper(sandbox(tmp_path, "open"), name, ping_file=("https://file.test/def", 0o644))
    assert open_file.curl == [] and "can be read by others" in open_file.out and "https://file.test" not in open_file.out  # fails closed, without echoing the URL


@needs_probe_curl
def test_the_daily_wrapper_fetches_then_checks_and_a_fetch_failure_notifies_without_skipping_the_check(tmp_path):
    ok = run_wrapper(sandbox(tmp_path, "ok"), "run_health_check.sh")
    assert ok.rc == 0 and ok.calls == [FETCH_CALL, HEALTH_CALL] and ok.notes == []
    assert "no network after 0s: fetching anyway" in ok.out  # the network wait (probe on a closed port, no wait in tests)
    failed = run_wrapper(sandbox(tmp_path, "failed"), "run_health_check.sh", fetch_rc=1)
    assert failed.calls == [FETCH_CALL, HEALTH_CALL]
    assert failed.rc == 1 and len(failed.notes) == 1 and "Daily Eurex fetch failed (exit 1)" in failed.notes[0]
    both = run_wrapper(sandbox(tmp_path, "both"), "run_health_check.sh", fetch_rc=1, health_rc=2)
    assert both.calls == [FETCH_CALL, HEALTH_CALL] and both.rc == 2 and len(both.notes) == 2
    assert "Daily Eurex fetch failed" in both.notes[0] and "Health check: warnings (exit 2)" in both.notes[1]


@needs_probe_curl
def test_a_refresh_holding_the_lock_makes_the_daily_fetch_a_quiet_skip(tmp_path):
    w = run_wrapper(tmp_path, "run_health_check.sh", fetch_rc=75)
    assert w.rc == 0 and w.calls == [FETCH_CALL, HEALTH_CALL] and w.notes == [] and "daily fetch skipped" in w.out


@needs_probe_curl
@pytest.mark.parametrize("health_rc, notified", [(0, False), (1, True), (2, True)])
def test_the_daily_health_check_wrapper_notifies_only_on_a_non_zero_exit(tmp_path, health_rc, notified):
    w = run_wrapper(tmp_path, "run_health_check.sh", health_rc=health_rc)
    assert w.rc == health_rc and w.calls == [FETCH_CALL, HEALTH_CALL]
    assert bool(w.notes) is notified


@needs_probe_curl
@pytest.mark.skipif(
    in_gate(),
    reason="wall-clock liveness bounds (30 s for the stub to start and to stop, 5 s for the background caffeinate stub) on a machine "
    "the refresh's own Monte Carlo has just loaded; the wrapper does not depend on the staged results (run outside the gate)",
)
def test_the_refresh_wrapper_forwards_sigterm_to_the_refresh_and_reports_the_interrupt(tmp_path):
    """launchd sends SIGTERM to the wrapper only: it must reach the refresh, and the wrapper exits with the refresh's code after a notification and a best-effort backup, without the health check."""
    ops = tmp_path / "ops"
    ops.mkdir()
    shutil.copy2(ROOT / "ops" / "run_refresh.sh", ops / "run_refresh.sh")
    marker, calls = tmp_path / "marker.txt", tmp_path / "calls.txt"
    child = tmp_path / "child.py"
    child.write_text(
        "import signal, sys, time\n"
        f"marker = {str(marker)!r}\n"
        "def stop(signum, frame):\n"
        "    open(marker, 'w').write('SIGTERM')\n"
        "    sys.exit(143)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "open(marker, 'w').write('started')\n"
        "time.sleep(60)\n"
    )
    uv_body = f'echo "$*" >> "{calls}"\ncase "$*" in *refresh.py*) exec "{sys.executable}" "{child}";; esac\nexit 0\n'  # like uv run forwarding the signal to Python
    env = wrapper_env(tmp_path, uv_body=uv_body)
    proc = subprocess.Popen(["bash", str(ops / "run_refresh.sh")], cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 30
        while not (marker.exists() and marker.read_text() == "started"):
            assert proc.poll() is None and time.monotonic() < deadline, "the stub refresh never started"
            time.sleep(0.05)
        proc.send_signal(signal.SIGTERM)  # to the wrapper only, as launchd does
        out, _ = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 143 and marker.read_text() == "SIGTERM", out
    assert calls.read_text().splitlines() == [REFRESH_CALL, BACKUP_CALL]  # what the interrupted run had fetched is backed up; no health check
    lines = (tmp_path / "notes.txt").read_text().splitlines()
    assert len(lines) == 1 and "Refresh interrupted (exit 143)" in lines[0]
    deadline = time.monotonic() + 5
    while not (tmp_path / "caffeinate.txt").exists() and time.monotonic() < deadline:  # the stub runs in the background
        time.sleep(0.05)
    assert (tmp_path / "caffeinate.txt").read_text().splitlines()[0].startswith("-i -w ")


def test_the_launchd_agents_call_the_wrappers_frozen_with_retry_slots_and_logs_outside_the_repository():
    import plistlib

    refresh_plist = plistlib.loads((ROOT / "ops" / "launchd" / "com.autocall.refresh.plist").read_bytes())
    health_plist = plistlib.loads((ROOT / "ops" / "launchd" / "com.autocall.healthcheck.plist").read_bytes())
    assert refresh_plist["ProgramArguments"][-1].endswith("/ops/run_refresh.sh") and health_plist["ProgramArguments"][-1].endswith("/ops/run_health_check.sh")
    assert [s["Weekday"] for s in refresh_plist["StartCalendarInterval"]] == [1, 2, 3]
    for p in (refresh_plist, health_plist):
        assert p["EnvironmentVariables"]["UV_FROZEN"] == "1" and "/Library/Logs/autocall/" in p["StandardOutPath"] and not p["RunAtLoad"]
    for name in ("run_refresh.sh", "run_health_check.sh"):
        assert (ROOT / "ops" / name).stat().st_mode & 0o111, f"ops/{name} is not executable"
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "uv run python" not in makefile and "uv run pytest" not in makefile  # every target runs frozen


def test_the_refresh_agent_runs_at_normal_priority_with_nice_10_and_no_secret_is_in_the_plists():
    """ProcessType Background slows the local-vol benchmark 3 to 5 times, hence Standard with Nice 10 and LowPriorityIO."""
    import plistlib

    refresh_plist = plistlib.loads((ROOT / "ops" / "launchd" / "com.autocall.refresh.plist").read_bytes())
    health_plist = plistlib.loads((ROOT / "ops" / "launchd" / "com.autocall.healthcheck.plist").read_bytes())
    assert refresh_plist["ProcessType"] == "Standard" and refresh_plist["Nice"] == 10 and refresh_plist["LowPriorityIO"] is True
    for p in (refresh_plist, health_plist):
        assert not {k for k in p["EnvironmentVariables"] if "PING" in k or "BACKUP" in k}
    for path in [*(ROOT / "ops").glob("*.sh"), *(ROOT / "ops" / "launchd").glob("*.plist"), ROOT / "ops" / "README.md"]:
        text = path.read_text(encoding="utf-8")
        assert "hc-ping.com" not in text and "healthchecks.io/ping" not in text, f"{path.name} names a ping service URL"


# health_check row `eurex archive`
def archive_status_stub(**over):
    """An archive_status() result: 21 complete dates, no gap, a margin of 19 business days."""
    base = {
        "n_complete": 21,
        "first": "2026-09-28",
        "last": "2026-10-26",
        "gaps": [],
        "partial_dates": [],
        "margin_business_days": 19,
        "first_unarchived": "2026-10-27",
        "first_unarchived_leaves_api": "2026-11-24",  # 20 business days after 2026-10-27
    }
    return {**base, **over}


@pytest.mark.parametrize(
    "margin, ok, warning",
    [(19, True, False), (11, True, False), (10, False, True), (6, False, True), (5, False, False), (0, False, False), (-3, False, False)],
)
def test_the_eurex_archive_row_fails_at_five_business_days_of_margin_and_warns_at_ten(monkeypatch, margin, ok, warning):
    monkeypatch.setattr(health_check, "archive_status", lambda raw, today: archive_status_stub(margin_business_days=margin))
    r = health_check.eurex_archive_row(Path("unused"), TODAY)
    assert r["check"] == "eurex archive" and r["ok"] is ok and bool(r.get("warning")) is warning
    assert r["detail"].startswith(f"21 dates since 2026-09-28, newest 2026-10-26, margin {margin} business days")
    assert "the oldest unarchived session 2026-10-27 leaves the API on 2026-11-24 (with that evening's publication)" in r["detail"] and r["last_date"] == "2026-10-26"


def test_the_eurex_archive_row_fails_on_a_gap_whatever_the_margin_and_warns_on_an_empty_archive(monkeypatch, tmp_path):
    monkeypatch.setattr(health_check, "archive_status", lambda raw, today: archive_status_stub(gaps=["2026-10-20", "2026-10-22"], partial_dates=["2026-10-22"]))
    r = health_check.eurex_archive_row(Path("unused"), TODAY)
    assert not r["ok"] and not r.get("warning") and r["detail"].startswith("2 gap(s) between 2026-09-28 and 2026-10-26: 2026-10-20, 2026-10-22")
    assert "fetch_data.py fetch" in r["detail"] and "1 incomplete folder(s): 2026-10-22" in r["detail"]
    monkeypatch.setattr(health_check, "archive_status", lambda raw, today: archive_status_stub(margin_business_days=None, first_unarchived_leaves_api=None))
    r = health_check.eurex_archive_row(Path("unused"), TODAY)
    assert not r["ok"] and r.get("warning") and "margin unknown" in r["detail"]
    monkeypatch.undo()
    r = health_check.eurex_archive_row(tmp_path / "raw", TODAY)  # the real archive_status on a machine without an archive
    assert not r["ok"] and r.get("warning") and "nothing to judge" in r["detail"]


def test_the_eurex_archive_row_on_synthetic_archives(tmp_path):
    """The real archive_status on the OESX fixture archive of tests/test_data.py."""
    synthetic_archive = pytest.importorskip("test_data").synthetic_archive
    gap = tmp_path / "gap"
    synthetic_archive(gap, ["20261019", "20261021", "20261023"])
    r = health_check.eurex_archive_row(gap, date(2026, 10, 26))
    assert not r["ok"] and not r.get("warning") and "2 gap(s) between 2026-10-19 and 2026-10-23: 2026-10-20, 2026-10-22" in r["detail"]
    full = tmp_path / "full"
    synthetic_archive(full, ["20261022", "20261023"])
    verdicts = {}
    for today in (date(2026, 10, 27), date(2026, 11, 5), date(2026, 11, 6), date(2026, 11, 12), date(2026, 11, 13)):
        r = health_check.eurex_archive_row(full, today)
        margin = eurex_api_margin(full, today)
        verdicts[today.isoformat()] = (margin, r["ok"], bool(r.get("warning")))
        assert f"margin {margin} business days" in r["detail"] and "the oldest unarchived session 2026-10-26 leaves the API on 2026-11-23" in r["detail"]
    assert verdicts == {
        "2026-10-27": (18, True, False),
        "2026-11-05": (11, True, False),
        "2026-11-06": (10, False, True),
        "2026-11-12": (6, False, True),
        "2026-11-13": (5, False, False),
    }
    assert health_check.EUREX_ARCHIVE_FAIL_MARGIN == 5 and health_check.EUREX_ARCHIVE_WARN_MARGIN == 10


def eurex_api_margin(raw: Path, today: date) -> int | None:
    from autocall.data.eurex_api import archive_status

    return archive_status(raw, today)["margin_business_days"]


# Makefile
def make_recipe(target: str) -> list[str]:
    lines = (ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"{target}:"))
    recipe = []
    for line in lines[start + 1 :]:
        if not line.startswith("\t"):
            break
        recipe.append(line[1:])
    return recipe


def test_make_check_keeps_uv_offline_and_pyright_on_its_bundled_binary_without_the_pypi_probe():
    recipe = make_recipe("check")
    runs = [line for line in recipe if "uv run" in line]
    assert runs and all(line.startswith("UV_OFFLINE=1 ") and "uv run --frozen " in line for line in runs)
    pyright = next(line for line in runs if line.endswith("uv run --frozen pyright"))
    assert "PYRIGHT_PYTHON_IGNORE_WARNINGS=1" in pyright and "PYRIGHT_PYTHON_USE_BUNDLED_PYRIGHT=1" in pyright
    assert "PYRIGHT_PYTHON_FORCE_VERSION" not in pyright  # a forced version other than the wheel's is an npm install
    assert recipe[0].startswith("@command -v node >/dev/null ||") and "exit 2" in recipe[0]  # no nodeenv download


def test_pyright_python_under_the_make_check_environment_neither_probes_pypi_nor_installs_from_npm(monkeypatch):
    """With the variables of `make check`, the version warning never asks PyPI and the install step returns the bundled package without npm."""
    pyright_utils = pytest.importorskip("pyright._utils")
    from pyright import node, utils

    def no_network(*args, **kwargs):
        raise AssertionError(f"network or npm reached: {args!r}")

    monkeypatch.setenv("PYRIGHT_PYTHON_IGNORE_WARNINGS", "1")
    monkeypatch.setenv("PYRIGHT_PYTHON_USE_BUNDLED_PYRIGHT", "1")
    monkeypatch.delenv("PYRIGHT_PYTHON_FORCE_VERSION", raising=False)
    monkeypatch.delenv("PYRIGHT_PYTHON_PYLANCE_VERSION", raising=False)
    monkeypatch.setattr(pyright_utils, "get_latest_version", no_network)
    monkeypatch.setattr(utils.mureq, "get", no_network)
    monkeypatch.setattr(node, "run", no_network)
    assert pyright_utils._should_warn_version(args=(), quiet=None) is False
    path = pyright_utils.install_pyright((), quiet=None)
    assert path == Path(pyright_utils.__file__).parent / "dist" and (path / "package.json").exists()
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    pinned = lock.split('\nname = "pyright"\nversion = "', 1)[1].split('"', 1)[0]
    assert pyright_utils.__pyright_version__ == pinned


def test_make_note_pages_runs_the_word_script_on_the_note_and_the_script_never_saves():
    """The AppleScript opens Word, so only its text is checked."""
    recipe = make_recipe("note-pages")
    assert recipe == ['osascript ops/note_pages.applescript "$(CURDIR)/docs/Autocall_structuring_note.docx"']
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "note-pages" in makefile.split(".PHONY:", 1)[1].splitlines()[0].split()
    script = (ROOT / "ops" / "note_pages.applescript").read_text(encoding="utf-8")
    assert "property maxPages : 2" in script
    assert "open docFile read only true" in script and "compute statistics theDoc statistic statistic pages" in script
    assert script.count("close theDoc saving no") == 2  # on success and on a failed statistic
    assert "if nPages > maxPages then error" in script and "number 1" in script
    assert "is already open in Word" in script  # an open copy with unsaved edits is never closed
    code = [line for line in script.splitlines() if not line.lstrip().startswith("--")]
    assert not any(" save " in f" {line} " or "saving yes" in line for line in code)
