"""Rehearse the weekly refresh on a throwaway copy of the repository: rewind the copy one valuation date and replay it.

Usage:
  uv run python scripts/rehearse_refresh.py [--dest DIR] [--rewind-to 2026-10-22] [--replay 2026-10-23]
      [--report PATH] [--with-escalation] [--truncate-series] [--online-sync] [--keep] [--step-timeout-minutes N]

Every write goes into the copy, never into this repository, except the report (--report; default
ops/rehearsal_<run date YYYYMMDD>.json here). In order:

 1. copy: the working tree as git sees it (tracked files and untracked files that are not ignored, never a
    `.env*` file) and the git-ignored trees data/raw, data/processed and results (without results/logs,
    staging folders, `.previous` swap backups, `.tmp` files and the lock file) to DEST/autocall-structuring.
    DEST defaults to a new temporary folder. A DEST inside this repository, or a copy folder that already
    exists, is refused before anything is written. The copy has no .git, so provenance blocks record
    git_commit null.
 2. sync: `uv sync --frozen --offline` in the copy (its own .venv; --online-sync drops --offline).
 3. root check: in the copy's environment, the autocall package file, autocall.results.ROOT and RESULTS, the
    run-lock path and sys.prefix must all lie in the copy; otherwise nothing more runs.
 4. rewind (in the copy): market_*.json dated after --rewind-to removed, market_latest.json pointed at it,
    timeseries rows after it removed, results/history/<date> after it moved out of the copy (they are the
    originals of step 6). --truncate-series also drops the rows of data/processed/*.csv dated after it.
 5. refresh.py --skip-fetch --date REWIND_TO, then refresh.py --skip-fetch --date REPLAY. The second run names
    its date because a bare refresh would take the newest raw Eurex folder, past the date to replay.
 6. diff: the replayed results/history/<REPLAY>/metrics against the original folder, leaf by leaf
    (autocall.metrics_diff: durations and provenance ignored, z against Monte Carlo noise), and the copy's
    results/metrics after the replay against results/metrics as copied.
 7. docs: render_docs.py --check in the copy.
 8. escalation (--with-escalation): run_pricing.py --n-paths 16000000 in the copy.
 9. report, then the copy is deleted (--keep keeps it; full step logs stay in DEST/logs).

Each subprocess step runs under `/usr/bin/time` (`-l` on macOS, `-v` with GNU time on Linux): wall time and maximum
resident set size in bytes, with the 1-minute load average before and after. Read every timing with its load.

Exit codes: 0 every step passed, 1 a step failed (the report says which), 2 refused (destination or root check).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

from autocall.results import code_state

REPO = Path(__file__).resolve().parents[1]
COPY_NAME = "autocall-structuring"
COPY_MARKER = ".rehearsal-copy"  # the copy is deleted only if it holds this file
DEFAULT_REWIND_TO = date(2026, 10, 22)
DEFAULT_REPLAY = date(2026, 10, 23)
DATA_TREES = ("data/raw", "data/processed", "results")
RESULTS_SKIPPED_TOP = ("logs",)
CHILD_ENV_DROPPED = (
    "AUTOCALL_RESULTS_DIR",  # would point the copy at another results folder
    "AUTOCALL_RUNLOCK_HOLDER",  # the copy's refresh would think it already holds the lock
    "AUTOCALL_REFRESH_GATE",
    "AUTOCALL_BACKUP_DIR",
    "AUTOCALL_PING_URL",
    "VIRTUAL_ENV",  # the copy uses its own .venv
    "UV_PROJECT_ENVIRONMENT",
    "PYTHONPATH",
    "PYTHONHOME",
)
TIME_BIN = "/usr/bin/time"
# BSD time (macOS) reports the memory with -l, in bytes; GNU time (Linux) rejects -l and reports it with -v, in kilobytes.
TIME_FLAG = "-v" if sys.platform.startswith("linux") else "-l"
TIMED_BY = f"{TIME_BIN} {TIME_FLAG}"
TAIL_LINES = 40
TIMEOUT_EXIT = 124
ESCALATION_PATHS = 16_000_000
DEFAULT_STEP_TIMEOUT_MINUTES = 240.0
TOP_CHANGES = 20
ROOT_PROBE = (
    "import json, sys, autocall, autocall.results as r, autocall.runlock as l; "
    "print(json.dumps({'package': autocall.__file__, 'root': str(r.ROOT), 'results': str(r.RESULTS), "
    "'lock': str(l.default_lock_path()), 'prefix': sys.prefix}))"
)
MARKET_RE = re.compile(r"^market_(\d{8})\.json$")
HISTORY_RE = re.compile(r"^\d{8}$")


class Refused(Exception):
    """The rehearsal would write where it must not: destination inside the repository, existing copy, root check."""


@dataclass
class StepResult:
    name: str
    argv: list[str]
    returncode: int
    seconds: float
    max_rss_bytes: int | None = None
    peak_memory_footprint_bytes: int | None = None
    load_1m_before: float | None = None
    load_1m_after: float | None = None
    timed_by: str = TIMED_BY
    tail: str = ""
    log: str | None = None
    detail: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def to_dict(self) -> dict:
        return {**asdict(self), "ok": self.ok}


Runner = Callable[[str, list[str], Path, dict[str, str], float | None], StepResult]


def _clock_seconds(clock: str) -> float:
    """Seconds of a GNU time wall clock: h:mm:ss from one hour on, m:ss with hundredths below."""
    seconds = 0.0
    for part in clock.split(":"):
        seconds = 60.0 * seconds + float(part)
    return seconds


def parse_time_output(text: str) -> dict:
    """Wall time and memory from `/usr/bin/time -l` (macOS, bytes) or `/usr/bin/time -v` (GNU, kilobytes) output, the memory
    in bytes either way; None for what is missing (GNU time has no peak memory footprint)."""

    def grab(pattern: str, cast):
        m = re.search(pattern, text)
        return cast(m.group(1)) if m else None

    real = grab(r"([\d.]+)\s+real\b", float)
    rss = grab(r"(\d+)\s+maximum resident set size", int)
    if real is None:
        real = grab(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*([\d:.]+)", _clock_seconds)
    if rss is None:
        kilobytes = grab(r"Maximum resident set size \(kbytes\):\s*(\d+)", int)
        rss = None if kilobytes is None else 1024 * kilobytes
    return {
        "real_seconds": real,
        "max_rss_bytes": rss,
        "peak_memory_footprint_bytes": grab(r"(\d+)\s+peak memory footprint", int),
    }


def tail(text: str, n: int = TAIL_LINES) -> str:
    return "\n".join(text.rstrip().splitlines()[-n:])


def _text(x: str | bytes | None) -> str:
    if x is None:
        return ""
    return x.decode(errors="replace") if isinstance(x, bytes) else x


def run_timed(name: str, argv: list[str], cwd: Path, env: dict[str, str], timeout_s: float | None = None, log_dir: Path | None = None) -> StepResult:
    """Run `argv` in `cwd` under /usr/bin/time (when present) in its own process group; a timeout kills the whole group."""
    load_before = os.getloadavg()[0]
    timed = Path(TIME_BIN).exists()
    fd, time_name = tempfile.mkstemp(prefix="rehearsal-time-", suffix=".txt")
    os.close(fd)
    time_file = Path(time_name)
    full = [TIME_BIN, TIME_FLAG, "-o", str(time_file), *argv] if timed else list(argv)
    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(full, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    except OSError as e:
        time_file.unlink(missing_ok=True)
        return StepResult(name, list(argv), 127, time.perf_counter() - t0, load_1m_before=load_before, load_1m_after=os.getloadavg()[0], timed_by="not started", tail=str(e))
    try:
        out, _ = proc.communicate(timeout=timeout_s)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
        out = _text(out) + f"\n[rehearse_refresh] {name}: timed out after {timeout_s:.0f} s, process group killed"
        rc = TIMEOUT_EXIT
    seconds = time.perf_counter() - t0
    stats = parse_time_output(time_file.read_text()) if timed and time_file.exists() else {}
    time_file.unlink(missing_ok=True)
    log = None
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{name}.log"
        log_path.write_text(_text(out))
        log = str(log_path)
    return StepResult(
        name,
        list(argv),
        rc,
        seconds,
        max_rss_bytes=stats.get("max_rss_bytes"),
        peak_memory_footprint_bytes=stats.get("peak_memory_footprint_bytes"),
        load_1m_before=load_before,
        load_1m_after=os.getloadavg()[0],
        timed_by=TIMED_BY if timed else "wall clock only (no /usr/bin/time)",
        tail=tail(_text(out)),
        log=log,
    )


def in_process(name: str, fn: Callable[[], dict]) -> StepResult:
    """A step run in this process: wall time and load average, no RSS of its own."""
    load_before = os.getloadavg()[0]
    t0 = time.perf_counter()
    try:
        detail, rc, text = fn(), 0, ""
    except Refused:
        raise
    except Exception as e:  # noqa: BLE001 - recorded in the report, the rehearsal stops cleanly
        detail, rc, text = {}, 1, f"{type(e).__name__}: {e}"
    return StepResult(name, [], rc, time.perf_counter() - t0, load_1m_before=load_before, load_1m_after=os.getloadavg()[0], timed_by="in process", tail=text, detail=detail)


def is_within(path: Path, root: Path) -> bool:
    path, root = Path(path).resolve(), Path(root).resolve()
    return path == root or root in path.parents


def check_destination(dest: Path, repo: Path = REPO) -> Path:
    """The copy folder DEST/autocall-structuring, or Refused: DEST inside the repository, the copy existing (or holding the repository)."""
    if is_within(dest, repo):
        raise Refused(f"destination {dest} is inside the repository {repo}: the rehearsal never writes there (pick a folder outside it, or none for a temporary one)")
    copy = Path(dest).resolve() / COPY_NAME
    if copy.exists() or is_within(repo, copy):
        raise Refused(f"{copy} already exists: the rehearsal copies into a new folder only")
    return copy


def working_tree_files(repo: Path) -> list[str]:
    """Repository-relative files of the working tree as git sees it: tracked, plus untracked and not ignored (read-only git)."""
    out = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(repo), "ls-files", "-z", "--cached", "--others", "--exclude-standard"], capture_output=True, check=True
    )
    return sorted({n for n in out.stdout.decode().split("\0") if n})


def skipped_source(rel: str) -> bool:
    """Not copied from the git listing: a `.env*` file (secrets), .git, and the data trees (copied whole, below)."""
    parts = Path(rel).parts
    if any(p.startswith(".env") or p == ".git" for p in parts):
        return True
    return any(rel == t or rel.startswith(t + "/") for t in DATA_TREES)


def data_tree_ignore(tree: str) -> Callable[[str, list[str]], set[str]]:
    top = None

    def ignore(folder: str, names: list[str]) -> set[str]:
        nonlocal top
        if top is None:
            top = folder
        skip = {n for n in names if n.startswith(".refresh") or n.endswith(".previous") or n.endswith(".tmp") or ".tmp-" in n or n.startswith(".env")}
        if tree == "results" and folder == top:
            skip |= {n for n in names if n in RESULTS_SKIPPED_TOP}
        return skip

    return ignore


def copy_repository(repo: Path, copy: Path, files: Sequence[str]) -> dict:
    """Copy `files` (repository-relative) and DATA_TREES of `repo` into the new folder `copy`; symbolic links are followed."""
    copy.mkdir(parents=True)
    (copy / COPY_MARKER).write_text(f"rehearsal copy of {repo}, created {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n")
    n_files, missing, skipped = 0, [], 0
    for rel in files:
        if skipped_source(rel):
            skipped += 1
            continue
        src = repo / rel
        if not src.is_file():
            missing.append(rel)  # listed by git, deleted in the working tree
            continue
        dst = copy / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        n_files += 1
    trees = {}
    for tree in DATA_TREES:
        src = repo / tree
        if src.is_dir():
            shutil.copytree(src, copy / tree, symlinks=False, ignore=data_tree_ignore(tree), dirs_exist_ok=True)
            trees[tree] = sum(1 for p in (copy / tree).rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in copy.rglob("*") if p.is_file())
    return {"copy": str(copy), "n_listed_files_copied": n_files, "n_listed_skipped": skipped, "listed_but_missing": missing, "data_tree_files": trees, "bytes": size}


def delete_copy(copy: Path, repo: Path = REPO) -> bool:
    """Delete the rehearsal copy: only a folder holding COPY_MARKER, never the repository or a folder holding it."""
    if not copy.exists():
        return False
    if is_within(repo, copy) or is_within(copy, repo) or not (copy / COPY_MARKER).is_file():
        raise Refused(f"refusing to delete {copy}: not a rehearsal copy outside the repository")
    shutil.rmtree(copy)
    return True


def child_env(repo: Path = REPO, environ: dict[str, str] | None = None) -> dict[str, str]:
    """This environment without CHILD_ENV_DROPPED and without PATH entries inside the repository (its .venv/bin)."""
    env = dict(os.environ if environ is None else environ)
    for name in CHILD_ENV_DROPPED:
        env.pop(name, None)
    if "PATH" in env:
        env["PATH"] = os.pathsep.join(p for p in env["PATH"].split(os.pathsep) if p and not is_within(Path(p), repo))
    return env


def check_root(probe_output: str, copy: Path) -> dict:
    """Parse ROOT_PROBE's output (last line) and refuse unless every path lies in the copy."""
    lines = [line for line in probe_output.strip().splitlines() if line.strip().startswith("{")]
    if not lines:
        raise Refused(f"root check: no answer from the copy's environment ({tail(probe_output, 5)!r})")
    found = json.loads(lines[-1])
    outside = {k: v for k, v in found.items() if not is_within(Path(v), copy)}
    if outside:
        raise Refused(f"root check: {outside} not inside the copy {copy}: nothing was run there")
    return found


def _date8(s: str) -> date:
    return datetime.strptime(s, "%Y%m%d").date()


def filter_csv_rows(path: Path, column: str, keep: Callable[[str], bool]) -> int:
    """Drop the data rows of `path` whose `column` fails `keep`; every kept line byte for byte. Rows dropped."""
    text = path.read_text()
    lines = text.splitlines(keepends=True)
    if not lines:
        return 0
    header = next(csv.reader([lines[0]]))
    if column not in header:
        return 0
    i = header.index(column)
    kept, dropped = [lines[0]], 0
    for line in lines[1:]:
        if not line.strip():
            kept.append(line)
            continue
        row = next(csv.reader([line]))
        if len(row) > i and not keep(row[i]):
            dropped += 1
        else:
            kept.append(line)
    if dropped:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text("".join(kept))
        tmp.replace(path)
    return dropped


def rows_after(path: Path, column: str, d: date) -> int:
    try:
        with path.open(newline="") as fh:
            return sum(1 for row in csv.DictReader(fh) if (row.get(column) or "")[:10] > d.isoformat())
    except (OSError, csv.Error):
        return 0


def rewind(copy: Path, to: date, originals: Path, truncate_series: bool = False) -> dict:
    """Put the copy back to the state after the publication of `to`."""
    from autocall.market.snapshot import write_latest_pointer

    processed, results = copy / "data" / "processed", copy / "results"
    if not (processed / f"market_{to:%Y%m%d}.json").is_file():
        raise RuntimeError(f"no processed snapshot data/processed/market_{to:%Y%m%d}.json in the copy: nothing to rewind to")
    removed = []
    for f in sorted(processed.glob("market_*.json")):
        m = MARKET_RE.match(f.name)
        if m and _date8(m.group(1)) > to:
            f.unlink()
            removed.append(f.name)
    write_latest_pointer(to, processed)
    ts = results / "timeseries.csv"
    ts_dropped = filter_csv_rows(ts, "valuation_date", lambda v: v[:10] <= to.isoformat()) if ts.is_file() else 0
    moved = []
    history = results / "history"
    if history.is_dir():
        for d in sorted(history.iterdir()):
            if d.is_dir() and HISTORY_RE.match(d.name) and _date8(d.name) > to:
                target = originals / "history" / d.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(d), str(target))
                moved.append(d.name)
    series = {}
    for f in sorted(processed.glob("*.csv")):
        n = rows_after(f, "date", to)
        if n:
            series[f.name] = {"rows_after": n, "dropped": filter_csv_rows(f, "date", lambda v: v[:10] <= to.isoformat()) if truncate_series else 0}
    return {
        "rewound_to": to.isoformat(),
        "market_files_removed": removed,
        "pointer": json.loads((processed / "market_latest.json").read_text()),
        "timeseries_rows_removed": ts_dropped,
        "history_folders_moved_out": moved,
        "processed_series_rows_after_rewind_date": series,
        "series_truncated": truncate_series,
    }


def diff_record(a: Path, b: Path) -> dict:
    from autocall.metrics_diff import diff_folders

    if not a.is_dir() or not b.is_dir():
        return {"compared": False, "reason": f"missing: {', '.join(str(p) for p in (a, b) if not p.is_dir())}"}
    d = diff_folders(a, b)
    out = d.to_dict(top=TOP_CHANGES)
    return {"compared": True, "a": str(a), "b": str(b), "summary": out["summary"], "per_file": out["per_file"], "top_changes": out["changed"], "type_changed": out["type_changed"], "added": out["added"], "removed": out["removed"]}


def default_report_path(repo: Path = REPO, today: date | None = None) -> Path:
    today = today or datetime.now(timezone.utc).date()
    return repo / "ops" / f"rehearsal_{today:%Y%m%d}.json"


def rehearse(
    repo: Path = REPO,
    dest: Path | None = None,
    report_path: Path | None = None,
    rewind_to: date = DEFAULT_REWIND_TO,
    replay: date = DEFAULT_REPLAY,
    with_escalation: bool = False,
    truncate_series: bool = False,
    online_sync: bool = False,
    keep: bool = False,
    step_timeout_s: float | None = 60.0 * DEFAULT_STEP_TIMEOUT_MINUTES,
    runner: Runner | None = None,
    files: Callable[[Path], list[str]] = working_tree_files,
    today: date | None = None,
    say: Callable[[str], None] = print,
) -> dict:
    """Run the rehearsal and return the report dict (also written to `report_path`)."""
    repo = Path(repo).resolve()
    if replay <= rewind_to:
        raise Refused(f"--replay {replay} must come after --rewind-to {rewind_to}")
    if dest is None:
        base = Path(tempfile.gettempdir())
        check_destination(base / "autocall-rehearsal-probe", repo)  # TMPDIR itself must be outside the repository
        dest = Path(tempfile.mkdtemp(prefix="autocall-rehearsal-"))
    copy = check_destination(dest, repo)
    report_path = Path(report_path) if report_path is not None else default_report_path(repo, today)
    if is_within(report_path, copy):
        raise Refused(f"report {report_path} would be deleted with the copy")
    dest = Path(dest).resolve()
    originals, logs = dest / "originals", dest / "logs"
    env = child_env(repo)

    def run(name: str, argv: list[str]) -> StepResult:
        if runner is not None:
            return runner(name, argv, copy, env, step_timeout_s)
        return run_timed(name, argv, copy, env, step_timeout_s, log_dir=logs)

    uv = shutil.which("uv", path=env.get("PATH")) or "uv"
    started = datetime.now(timezone.utc)
    report: dict = {
        "rehearsal": "scripts/rehearse_refresh.py",
        "started_at": started.isoformat(timespec="seconds"),
        "repository": str(repo),
        "copy": str(copy),
        "rewind_to": rewind_to.isoformat(),
        "replay": replay.isoformat(),
        "with_escalation": with_escalation,
        "repository_code_state": code_state(repo),
        "load_average_1_5_15_at_start": list(os.getloadavg()),
        "steps": [],
    }
    steps: list[StepResult] = []

    def record(step: StepResult) -> bool:
        steps.append(step)
        report["steps"].append(step.to_dict())
        say(f"{step.name}: {'ok' if step.ok else f'FAILED ({step.returncode})'} in {step.seconds:.1f} s (load {step.load_1m_before:.1f} -> {step.load_1m_after:.1f})")
        return step.ok

    try:
        ok = record(in_process("copy", lambda: copy_repository(repo, copy, files(repo))))
        ok = ok and record(run("sync", [uv, "sync", "--frozen"] + ([] if online_sync else ["--offline"])))
        if ok:
            probe = run("root_check", [uv, "run", "--no-sync", "python", "-c", ROOT_PROBE])
            if probe.ok:
                try:
                    probe.detail = check_root(probe.tail, copy)
                except Refused as e:  # something points outside the copy: recorded, and nothing more runs
                    probe.returncode, probe.detail = 2, {"refused": str(e)}
                    record(probe)
                    raise
            ok = record(probe)
        if ok:
            live = originals / "metrics_as_copied"
            if (copy / "results" / "metrics").is_dir():
                shutil.copytree(copy / "results" / "metrics", live)
            ok = record(in_process("rewind", lambda: rewind(copy, rewind_to, originals, truncate_series)))
        refresh = [uv, "run", "--no-sync", "python", "scripts/refresh.py", "--skip-fetch", "--date"]
        ok = ok and record(run(f"refresh_{rewind_to:%Y%m%d}", refresh + [rewind_to.isoformat()]))
        ok = ok and record(run(f"refresh_{replay:%Y%m%d}", refresh + [replay.isoformat()]))
        if ok:
            key = f"{replay:%Y%m%d}"
            record(
                in_process(
                    "diff",
                    lambda: {
                        "replayed_vs_original_history": diff_record(originals / "history" / key / "metrics", copy / "results" / "history" / key / "metrics"),
                        "live_metrics_vs_as_copied": diff_record(originals / "metrics_as_copied", copy / "results" / "metrics"),
                    },
                )
            )
            record(run("docs_check", [uv, "run", "--no-sync", "python", "scripts/render_docs.py", "--check"]))
            if with_escalation:
                record(run("escalation", [uv, "run", "--no-sync", "python", "scripts/run_pricing.py", "--n-paths", str(ESCALATION_PATHS)]))
    except Refused as e:
        report["refused"] = str(e)
        say(f"refused: {e}")
    finally:
        report["ok"] = bool(steps) and all(s.ok for s in steps) and "refused" not in report
        report["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        report["load_average_1_5_15_at_end"] = list(os.getloadavg())
        report["logs"] = str(logs) if logs.is_dir() else None
        if keep:
            report["copy_deleted"] = False
        else:
            report["copy_deleted"] = delete_copy(copy, repo)
            shutil.rmtree(originals, ignore_errors=True)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
        report["report"] = str(report_path)
        say(f"wrote {report_path}" + ("" if keep else f"; deleted {copy}"))
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    doc = (__doc__ or "").splitlines() or [""]
    parser = argparse.ArgumentParser(description=doc[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog="\n".join(doc[1:]))
    parser.add_argument("--dest", type=Path, default=None, help="folder outside the repository that receives the copy (default: a new temporary folder)")
    parser.add_argument("--rewind-to", type=date.fromisoformat, default=DEFAULT_REWIND_TO, help=f"date the copy is rewound to (default {DEFAULT_REWIND_TO})")
    parser.add_argument("--replay", type=date.fromisoformat, default=DEFAULT_REPLAY, help=f"date replayed and compared (default {DEFAULT_REPLAY})")
    parser.add_argument("--report", type=Path, default=None, help="report path (default ops/rehearsal_<run date YYYYMMDD>.json in this repository)")
    parser.add_argument("--with-escalation", action="store_true", help=f"also run run_pricing.py --n-paths {ESCALATION_PATHS} in the copy")
    parser.add_argument("--truncate-series", action="store_true", help="also drop the rows of data/processed/*.csv dated after --rewind-to in the copy")
    parser.add_argument("--online-sync", action="store_true", help="let `uv sync --frozen` reach the network (default --offline: the uv cache only)")
    parser.add_argument("--keep", action="store_true", help="keep the copy (and the originals) after the run")
    parser.add_argument("--step-timeout-minutes", type=float, default=DEFAULT_STEP_TIMEOUT_MINUTES, help=f"timeout of each subprocess step (default {DEFAULT_STEP_TIMEOUT_MINUTES:g})")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = rehearse(
            dest=args.dest,
            report_path=args.report,
            rewind_to=args.rewind_to,
            replay=args.replay,
            with_escalation=args.with_escalation,
            truncate_series=args.truncate_series,
            online_sync=args.online_sync,
            keep=args.keep,
            step_timeout_s=60.0 * args.step_timeout_minutes,
        )
    except Refused as e:
        print(f"rehearse_refresh: refused: {e}", file=sys.stderr)
        return 2
    if "refused" in report:
        return 2
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
