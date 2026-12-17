"""Read-only check of the scheduler installation, the repository location and the maintenance dates (`make ops-doctor`).

Usage:
  uv run python scripts/ops_doctor.py [--json]

Prints one table, one row per question, and exits 1 when a row is FAIL (0 otherwise: WARN rows are advice, OK rows are fine):

  plist <label>        the launchd agent is installed in ~/Library/LaunchAgents, identical to ops/launchd/<label>.plist,
                       and `plutil -lint` accepts it (absent or invalid: FAIL; different: WARN, as expected when the installed
                       copy carries AUTOCALL_BACKUP_DIR)
  agent <label>        `launchctl print gui/<uid>/<label>`: loaded or not (not loaded: FAIL), its state, runs, last exit code
                       (non-zero other than 75 and 2: FAIL); a field that cannot be read makes the row WARN
  plist paths          the paths inside the installed plists (WorkingDirectory, the wrapper script) are the current location of
                       this repository (another path: FAIL; the copies under ops/launchd/ are judged when nothing is installed: WARN)
  uv                   the uv the agents use (the plist's UV, else PATH) exists and prints the version the workflows pin
  logs                 ~/Library/Logs/autocall exists, the size of each log, "Operation not permitted" in an .err.log (a macOS
                       privacy refusal of the repository: FAIL)
  repo location        WARN under ~/Desktop, ~/Documents or ~/Downloads (macOS privacy protection) or when a parent folder carries
                       kDrive, iCloud or other cloud-sync extended attributes
  time machine         `tmutil destinationinfo`: a destination is configured
  backup               the off-machine backup (scripts/backup_raw.py) from its MANIFEST.json, as scripts/health_check.py reads it
  last refresh         results/refresh_status.json: status, age, valuation date, trigger when recorded
  disk                 free space on the repository volume
  maintenance uv.lock  last commit of uv.lock more than 13 months ago: WARN
  maintenance python   end of life of the Python minor less than 12 months away: WARN
  uncommitted data     `git status` of data/processed, results/history and results/timeseries.csv (the launchd route commits
                       nothing): WARN when the oldest changed file was last written more than 30 days ago, a lower bound of
                       how long it has been uncommitted (a deleted file carries no date); git missing or failing: WARN

Read-only: the only launchctl call is `print`, nothing is written (git runs with --no-optional-locks) and the network is
not used. Tests inject the commands through `Context.run`.
"""

from __future__ import annotations

import argparse
import calendar
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))  # for backup_raw

OK, WARN, FAIL = "OK", "WARN", "FAIL"
LABELS = ("com.autocall.refresh", "com.autocall.healthcheck")
PROTECTED_FOLDERS = ("Desktop", "Documents", "Downloads")  # under $HOME: macOS asks for consent before a launchd job reads them
SYNC_MARKERS = ("kdrive", "infomaniak", "icloud", "cloudstorage", "fileprovider", "mobile documents", "dropbox", "onedrive", "google drive")
PYTHON_EOL = {"3.13": (2029, 10)}  # minor -> (year, month) of the end of security support (peps.python.org/pep-0719)
UV_LOCK_MAX_AGE_MONTHS = 13
PYTHON_EOL_WARN_MONTHS = 12
UNCOMMITTED_WARN_DAYS = 30  # well inside the three months a STOXX rolling file covers
UNCOMMITTED_PATHS = ("data/processed", "results/history", "results/timeseries.csv")  # what a refresh writes and git should hold
LOG_WARN_BYTES = 5 * 1024 * 1024
LOG_SCAN_BYTES = 256 * 1024
REFRESH_WARN_DAYS, REFRESH_FAIL_DAYS = 8, 15
DISK_WARN_BYTES, DISK_FAIL_BYTES = 10 * 1024**3, 2 * 1024**3
NOT_PERMITTED = "Operation not permitted"
LAUNCHD_EXIT_OK = {"0", "75", "(never exited)"}  # 75: another writer held the run lock, a quiet skip
LAUNCHD_EXIT_WARN = {"2"}  # the health check's "warnings" code


class Result(NamedTuple):
    returncode: int
    stdout: str
    stderr: str


Runner = Callable[[list[str]], Result]


def default_runner(cmd: list[str]) -> Result:
    """Run a command to completion (20 s at most); a missing program is return code 127, a timeout 124."""
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
    except FileNotFoundError:
        return Result(127, "", f"{cmd[0]}: command not found")
    except subprocess.TimeoutExpired:
        return Result(124, "", f"{cmd[0]}: timed out")
    return Result(done.returncode, done.stdout, done.stderr)


@dataclass
class Context:
    repo: Path = ROOT
    home: Path = field(default_factory=Path.home)
    uid: int = field(default_factory=os.getuid)
    now: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    run: Runner = default_runner
    environ: Mapping[str, str] = field(default_factory=lambda: dict(os.environ))
    which: Callable[[str], str | None] = shutil.which
    disk_free: Callable[[Path], int] = lambda path: shutil.disk_usage(path).free
    python_minor: str | None = None  # default: .python-version of the repository, else the running interpreter

    @property
    def today(self) -> date:
        return self.now.date()

    @property
    def agents_dir(self) -> Path:
        return self.home / "Library" / "LaunchAgents"

    @property
    def logs_dir(self) -> Path:
        return self.home / "Library" / "Logs" / "autocall"

    @property
    def results_dir(self) -> Path:
        value = self.environ.get("AUTOCALL_RESULTS_DIR", "")
        return Path(value) if value else self.repo / "results"


@dataclass(frozen=True)
class Row:
    name: str
    status: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return {"name": self.name, "status": self.status, "detail": self.detail}


def short(label: str) -> str:
    return label.rsplit(".", 1)[-1]


def first_line(text: str, limit: int = 160) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()[:limit]
    return ""


def repo_plist(ctx: Context, label: str) -> Path:
    return ctx.repo / "ops" / "launchd" / f"{label}.plist"


def installed_plist(ctx: Context, label: str) -> Path:
    return ctx.agents_dir / f"{label}.plist"


def check_plist(ctx: Context, label: str) -> Row:
    name = f"plist {short(label)}"
    path, source = installed_plist(ctx, label), repo_plist(ctx, label)
    if not path.exists():
        return Row(name, FAIL, f"not installed: {path} does not exist (the scheduler is inactive; ops/README.md, section 3 lists the install commands)")
    notes, status = [], OK
    lint = ctx.run(["plutil", "-lint", str(path)])
    if lint.returncode == 127:
        status, notes = WARN, ["plutil is not available: syntax not checked"]
    elif lint.returncode != 0:
        return Row(name, FAIL, f"plutil -lint refuses {path}: {first_line(lint.stdout + lint.stderr)}")
    try:
        same = path.read_bytes() == source.read_bytes()
    except OSError as e:
        return Row(name, WARN, f"installed, but the repository copy {source} cannot be read ({e.__class__.__name__}): identity not checked")
    if same:
        notes.append(f"identical to ops/launchd/{source.name}")
    else:
        status = WARN
        notes.append(f"differs from ops/launchd/{source.name} (expected if AUTOCALL_BACKUP_DIR is set in the installed copy; otherwise copy it again and reload)")
    return Row(name, status, "; ".join(notes))


def parse_launchctl_print(text: str) -> dict[str, str]:
    """state, runs and last exit code from `launchctl print` output; a field that is not there is left out."""
    out = {}
    for key, pattern in (("state", r"^\s*state = (.+?)\s*$"), ("runs", r"^\s*runs = (\d+)\s*$"), ("last_exit", r"^\s*last exit (?:code|status) = (.+?)\s*$")):
        m = re.search(pattern, text, re.MULTILINE)
        if m:
            out[key] = m.group(1)
    return out


def check_agent(ctx: Context, label: str) -> Row:
    name = f"agent {short(label)}"
    res = ctx.run(["launchctl", "print", f"gui/{ctx.uid}/{label}"])
    if res.returncode == 127:
        return Row(name, WARN, "launchctl is not available on this machine: agent state not checked")
    if res.returncode != 0:
        why = first_line(res.stderr or res.stdout) or f"exit code {res.returncode}"
        return Row(name, FAIL, f"not loaded in gui/{ctx.uid} ({why}); nothing starts it (ops/README.md, section 3: launchctl bootstrap)")
    fields = parse_launchctl_print(res.stdout)
    if not fields:
        return Row(name, WARN, "loaded, but the launchctl print output has no state, runs or last exit code that this tool can read")
    parts = [f"state {fields.get('state', '?')}", f"runs {fields.get('runs', '?')}", f"last exit code {fields.get('last_exit', '?')}"]
    last = fields.get("last_exit")
    missing = [k for k in ("state", "runs", "last_exit") if k not in fields]
    status = OK
    if last is not None and last not in LAUNCHD_EXIT_OK:
        status = WARN if last in LAUNCHD_EXIT_WARN else FAIL
    elif missing:
        status = WARN
        parts.append(f"unreadable: {', '.join(missing)}")
    return Row(name, status, ", ".join(parts))


def plist_paths(data: dict) -> dict[str, str]:
    """The repository paths a plist names: its WorkingDirectory and the script of ProgramArguments."""
    out = {}
    if isinstance(data.get("WorkingDirectory"), str):
        out["WorkingDirectory"] = data["WorkingDirectory"]
    args = data.get("ProgramArguments")
    if isinstance(args, list):
        for a in args:
            if isinstance(a, str) and a.endswith(".sh"):
                out["ProgramArguments"] = a
    return out


def check_plist_paths(ctx: Context) -> Row:
    expected = str(ctx.repo)
    judged, wrong, unreadable = [], [], []
    installed = [(label, installed_plist(ctx, label)) for label in LABELS if installed_plist(ctx, label).exists()]
    sources = installed or [(label, repo_plist(ctx, label)) for label in LABELS if repo_plist(ctx, label).exists()]
    for label, path in sources:
        try:
            data = plistlib.loads(path.read_bytes())
        except (OSError, plistlib.InvalidFileException, ValueError) as e:
            unreadable.append(f"{short(label)} ({e.__class__.__name__})")
            continue
        judged.append(short(label))
        for key, value in plist_paths(data).items():
            inside = value == expected or value.startswith(expected + "/")
            if not inside:
                wrong.append(f"{short(label)} {key}: {value}")
    where = "installed" if installed else "repository copy (nothing is installed)"
    if wrong:
        status = FAIL if installed else WARN
        fix = "rewrite the paths (sed command of ops/README.md, section 3), then bootout, copy and bootstrap again" if installed else "rewrite the paths before installing (ops/README.md, section 3)"
        return Row("plist paths", status, f"{where} plist(s) point away from {expected}: {'; '.join(wrong)}; {fix}")
    if unreadable and not judged:
        return Row("plist paths", WARN, f"cannot read {', '.join(unreadable)}")
    if not judged:
        return Row("plist paths", WARN, "no plist to read")
    return Row("plist paths", OK, f"{where} {', '.join(judged)}: all paths are under {expected}")


def workflow_uv_pins(ctx: Context) -> dict[str, str]:
    pins = {}
    for path in sorted((ctx.repo / ".github" / "workflows").glob("*.yml")):
        m = re.search(r'^\s*version:\s*"(\d+\.\d+\.\d+)"', path.read_text(encoding="utf-8"), re.MULTILINE)
        if m:
            pins[path.name] = m.group(1)
    return pins


def uv_command(ctx: Context) -> str | None:
    """The uv the agents run: `UV` of the installed refresh plist, else the first on PATH."""
    path = installed_plist(ctx, LABELS[0])
    if path.exists():
        try:
            env = plistlib.loads(path.read_bytes()).get("EnvironmentVariables", {})
            if isinstance(env, dict) and env.get("UV"):
                return str(env["UV"])
        except (OSError, plistlib.InvalidFileException, ValueError):
            pass
    return ctx.which("uv")


def check_uv(ctx: Context) -> Row:
    pins = workflow_uv_pins(ctx)
    distinct = sorted(set(pins.values()))
    if not distinct:
        return Row("uv", WARN, "no uv version is pinned in .github/workflows (setup-uv `version:`)")
    cmd = uv_command(ctx)
    if cmd is None:
        return Row("uv", FAIL, "uv is not on PATH and no installed plist names one (UV): the agents cannot run anything")
    res = ctx.run([cmd, "--version"])
    if res.returncode != 0:
        return Row("uv", FAIL, f"{cmd} --version failed: {first_line(res.stderr or res.stdout)}")
    m = re.search(r"uv (\d+\.\d+\.\d+)", res.stdout)
    if m is None:
        return Row("uv", WARN, f"{cmd} printed {first_line(res.stdout)!r}: version not readable")
    version = m.group(1)
    if len(distinct) > 1:
        return Row("uv", WARN, f"{cmd} is {version}; the workflows disagree among themselves: {pins}")
    if version != distinct[0]:
        return Row("uv", WARN, f"{cmd} is {version}, the workflows pin {distinct[0]} (ops/README.md, section 6: bump both together)")
    return Row("uv", OK, f"{cmd} is {version}, as pinned by the workflows")


def human_bytes(n: int) -> str:
    return f"{n / 1024:.0f} kB" if n < 1024**2 else f"{n / 1024**2:.1f} MB"


def check_logs(ctx: Context) -> Row:
    folder = ctx.logs_dir
    any_agent = any(installed_plist(ctx, label).exists() for label in LABELS)
    if not folder.is_dir():
        return Row("logs", FAIL if any_agent else WARN, f"{folder} does not exist: launchd does not create it, the first run would leave no trace (mkdir -p)")
    sizes, refused, big = {}, [], []
    for path in sorted(folder.glob("*.log")):
        try:
            sizes[path.name] = path.stat().st_size
            if path.name.endswith(".err.log"):
                with path.open("rb") as handle:
                    handle.seek(max(0, sizes[path.name] - LOG_SCAN_BYTES))
                    if NOT_PERMITTED.encode() in handle.read():
                        refused.append(path.name)
        except OSError:
            continue
        if sizes[path.name] > LOG_WARN_BYTES:
            big.append(path.name)
    listing = ", ".join(f"{n} {human_bytes(s)}" for n, s in sizes.items()) or "no log yet"
    if refused:
        return Row("logs", FAIL, f"'{NOT_PERMITTED}' in {', '.join(refused)}: macOS refused the job access to the repository; move it out of Desktop, Documents and Downloads (ops/README.md, section 3); {listing}")
    if big:
        return Row("logs", WARN, f"{', '.join(big)} above {human_bytes(LOG_WARN_BYTES)}: launchd only appends; truncate when convenient; {listing}")
    return Row("logs", OK, listing)


def parents_of(path: Path, stop: Path) -> list[Path]:
    """`path` and its parents up to (not including) `stop`, or to the root when `path` is not under `stop`."""
    out = []
    for p in [path, *path.parents]:
        if p == stop or p == p.parent:
            break
        out.append(p)
    return out


def check_location(ctx: Context) -> Row:
    problems = []
    try:
        relative = ctx.repo.relative_to(ctx.home)
    except ValueError:
        relative = None
    if relative is not None and relative.parts and relative.parts[0] in PROTECTED_FOLDERS:
        problems.append(f"under ~/{relative.parts[0]}, a folder macOS protects: a job started by launchd may be refused access ('{NOT_PERMITTED}')")
    lowered = str(ctx.repo).lower()
    for marker in ("library/cloudstorage", "mobile documents"):
        if marker in lowered:
            problems.append(f"inside a cloud-sync folder ({marker})")
    synced = []
    for parent in parents_of(ctx.repo, ctx.home):
        res = ctx.run(["xattr", str(parent)])
        if res.returncode != 0:
            continue
        names = [n.strip() for n in res.stdout.splitlines() if n.strip()]
        hits = [n for n in names if any(marker in n.lower() for marker in SYNC_MARKERS)]
        if hits:
            synced.append(f"{parent.name or parent} ({hits[0]})")
    if synced:
        problems.append(f"a parent folder carries cloud-sync attributes: {'; '.join(synced[:3])}; a synchronised folder can lock, evict or rewrite files while a refresh runs")
    if problems:
        return Row("repo location", WARN, f"{ctx.repo}: {'; '.join(problems)}. Move the repository to ~/Projects (ops/README.md, section 3)")
    return Row("repo location", OK, f"{ctx.repo}: outside the protected folders, no cloud-sync attribute on its parents")


def check_time_machine(ctx: Context) -> Row:
    res = ctx.run(["tmutil", "destinationinfo"])
    if res.returncode == 127:
        return Row("time machine", WARN, "tmutil is not available on this machine: not checked")
    text = res.stdout + res.stderr
    if "No destinations configured" in text:
        return Row("time machine", WARN, "no destination configured: nothing versions the working tree (the Eurex archive has its own copy, row backup)")
    if res.returncode != 0:
        return Row("time machine", WARN, f"tmutil destinationinfo failed: {first_line(text)}")
    names = re.findall(r"^Name\s*:\s*(.+?)\s*$", res.stdout, re.MULTILINE)
    return Row("time machine", OK, f"destination(s): {', '.join(names) if names else 'configured'}")


def configured_backup_env(ctx: Context) -> dict[str, str]:
    """AUTOCALL_BACKUP_DIR as the agents see it: this shell's value, else the one in the installed refresh plist."""
    env = dict(ctx.environ)
    if not env.get("AUTOCALL_BACKUP_DIR", "").strip():
        path = installed_plist(ctx, LABELS[0])
        if path.exists():
            try:
                value = plistlib.loads(path.read_bytes()).get("EnvironmentVariables", {}).get("AUTOCALL_BACKUP_DIR")
            except (OSError, plistlib.InvalidFileException, ValueError, AttributeError):
                value = None
            if value:
                env["AUTOCALL_BACKUP_DIR"] = str(value)
    return env


def check_backup(ctx: Context) -> Row:
    try:
        import backup_raw
    except Exception as e:  # noqa: BLE001
        return Row("backup", WARN, f"scripts/backup_raw.py cannot be imported ({e.__class__.__name__}): not checked")
    env = configured_backup_env(ctx)
    dest = backup_raw.destination(env)
    if dest is None:
        return Row(
            "backup", WARN,
            f"{backup_raw.BACKUP_DIR_ENV} is set neither in this shell nor in the installed refresh plist: nothing copies data/raw/eurex, the "
            "rolling STOXX files or the uncommitted data/processed and results/history off this machine (ops/README.md, section 9)",
        )
    if not dest.is_dir():
        return Row("backup", FAIL, f"destination {dest} does not exist (volume not mounted?)")
    manifest = backup_raw.read_manifest(dest)
    if isinstance(manifest, str):
        return Row("backup", FAIL, manifest)
    if manifest is None:
        return Row("backup", FAIL, f"no {backup_raw.MANIFEST_NAME} in {dest}: no backup was ever made (uv run python scripts/backup_raw.py backup)")
    backed = sorted(manifest.get("eurex", {}))
    try:
        due = [d for d in backup_raw.complete_eurex_dates(ctx.repo / "data" / "raw") if (ctx.today - d).days > backup_raw.BACKUP_DUE_DAYS]
    except Exception:  # noqa: BLE001
        due = []
    missing = [d for d in due if d.strftime("%Y%m%d") not in backed]
    newest = backed[-1] if backed else "none"
    if missing:
        return Row("backup", FAIL, f"{len(missing)} complete Eurex date(s) older than {backup_raw.BACKUP_DUE_DAYS} days are not in {backup_raw.MANIFEST_NAME} (oldest {missing[0].isoformat()}): uv run python scripts/backup_raw.py backup")
    updated = manifest.get("updated_at", "unknown")
    return Row("backup", OK, f"{len(backed)} Eurex dates in {backup_raw.MANIFEST_NAME} of {dest}, newest {newest}, updated {updated}")


def parse_instant(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def check_last_refresh(ctx: Context) -> Row:
    path = ctx.results_dir / "refresh_status.json"
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return Row("last refresh", WARN, f"{path} does not exist: no refresh has run here")
    except (OSError, ValueError) as e:
        return Row("last refresh", WARN, f"{path} is unreadable ({e.__class__.__name__})")
    state = status.get("status")
    finished = parse_instant(status.get("finished_at"))
    trigger = status.get("trigger")
    bits = [f"status {state}", f"valuation date {status.get('valuation_date')}", f"trigger {trigger}" if trigger else "trigger not recorded"]
    if state == "running":
        return Row("last refresh", WARN, "; ".join(bits) + " (see the run lock: python -m autocall.runlock)")
    if state != "ok" or finished is None:
        return Row("last refresh", FAIL, "; ".join(bits) + f"; reason: {status.get('reason') or 'none recorded'} (ops/README.md, section 4)")
    age = (ctx.now - finished).total_seconds() / 86400
    bits.insert(1, f"finished {finished.strftime('%Y-%m-%d %H:%MZ')} ({age:.1f} days ago)")
    detail = "; ".join(bits)
    if age > REFRESH_FAIL_DAYS:
        return Row("last refresh", FAIL, detail + f"; older than {REFRESH_FAIL_DAYS} days: the Eurex API serves only about 21 business days, dates start to be lost")
    if age > REFRESH_WARN_DAYS:
        return Row("last refresh", WARN, detail + "; the weekly slot (Monday, retries Tuesday and Wednesday) did not produce a newer ok run")
    return Row("last refresh", OK, detail)


def check_disk(ctx: Context) -> Row:
    try:
        free = ctx.disk_free(ctx.repo)
    except OSError as e:
        return Row("disk", WARN, f"free space unreadable ({e.__class__.__name__})")
    detail = f"{free / 1024**3:.1f} GB free on the volume of {ctx.repo}"
    if free < DISK_FAIL_BYTES:
        return Row("disk", FAIL, detail + f" (less than {DISK_FAIL_BYTES // 1024**3} GB: a refresh stages a copy of results/)")
    if free < DISK_WARN_BYTES:
        return Row("disk", WARN, detail + f" (less than {DISK_WARN_BYTES // 1024**3} GB)")
    return Row("disk", OK, detail)


def add_months(d: date, months: int) -> date:
    index = d.year * 12 + (d.month - 1) + months
    year, month = divmod(index, 12)
    return date(year, month + 1, min(d.day, calendar.monthrange(year, month + 1)[1]))


def check_uv_lock_age(ctx: Context) -> Row:
    res = ctx.run(["git", "-C", str(ctx.repo), "log", "-1", "--format=%cI", "--", "uv.lock"])
    if res.returncode == 127:
        return Row("maintenance uv.lock", WARN, "git is not available: last commit of uv.lock not read")
    stamp = res.stdout.strip()
    if res.returncode != 0 or not stamp:
        return Row("maintenance uv.lock", WARN, f"no commit of uv.lock can be read ({first_line(res.stderr) or 'not committed yet'}): the yearly bump (ops/README.md, section 6) cannot be dated")
    committed = parse_instant(stamp)
    if committed is None:
        return Row("maintenance uv.lock", WARN, f"git printed {stamp!r}: date not readable")
    due = add_months(committed.date(), UV_LOCK_MAX_AGE_MONTHS)
    detail = f"uv.lock last committed {committed.date().isoformat()}"
    if ctx.today > due:
        return Row("maintenance uv.lock", WARN, f"{detail}, more than {UV_LOCK_MAX_AGE_MONTHS} months ago: run the yearly dependency bump (ops/README.md, section 6)")
    return Row("maintenance uv.lock", OK, f"{detail}; the yearly bump is due after {due.isoformat()}")


def python_minor(ctx: Context) -> str:
    if ctx.python_minor:
        return ctx.python_minor
    try:
        text = (ctx.repo / ".python-version").read_text(encoding="utf-8").strip()
        m = re.match(r"(\d+\.\d+)", text)
        if m:
            return m.group(1)
    except OSError:
        pass
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def check_python_eol(ctx: Context) -> Row:
    minor = python_minor(ctx)
    eol = PYTHON_EOL.get(minor)
    if eol is None:
        return Row("maintenance python", WARN, f"Python {minor} has no end-of-life date in PYTHON_EOL of scripts/ops_doctor.py: add it")
    months_left = (eol[0] * 12 + eol[1]) - (ctx.today.year * 12 + ctx.today.month)
    detail = f"Python {minor} security support ends {eol[0]}-{eol[1]:02d}"
    if months_left < 0:
        return Row("maintenance python", FAIL, f"{detail}: already past; move to a newer minor (ops/README.md, section 6)")
    if months_left < PYTHON_EOL_WARN_MONTHS:
        return Row("maintenance python", WARN, f"{detail}, {months_left} month(s) away (less than {PYTHON_EOL_WARN_MONTHS}): plan the move to a newer minor (ops/README.md, section 6)")
    return Row("maintenance python", OK, f"{detail}, {months_left} months away")


def porcelain_paths(text: str) -> list[str]:
    """Paths of `git status --porcelain=v1 -z` output (relative to the repository root, never quoted): one per entry, the
    destination of a rename or copy (its source, the next NUL-separated field, is skipped)."""
    out: list[str] = []
    fields = text.split("\0")
    i = 0
    while i < len(fields):
        item = fields[i]
        i += 1
        if len(item) < 4:
            continue
        out.append(item[3:])
        if "R" in item[:2] or "C" in item[:2]:
            i += 1
    return out


def check_uncommitted(ctx: Context) -> Row:
    name = "uncommitted data"
    res = ctx.run(["git", "-C", str(ctx.repo), "--no-optional-locks", "status", "--porcelain=v1", "-z", "--untracked-files=all", "--", *UNCOMMITTED_PATHS])
    if res.returncode == 127:
        return Row(name, WARN, "git is not available: uncommitted changes of data/processed and results/history not read")
    if res.returncode != 0:
        return Row(name, WARN, f"git status failed ({first_line(res.stderr) or 'no message'}): uncommitted changes not read")
    paths = porcelain_paths(res.stdout)
    if not paths:
        return Row(name, OK, f"{', '.join(UNCOMMITTED_PATHS)}: nothing uncommitted")
    stamps = []
    for rel in paths:
        try:
            stamps.append((ctx.repo / rel).stat().st_mtime)
        except OSError:
            pass
    detail = f"{len(paths)} uncommitted change(s) under {', '.join(UNCOMMITTED_PATHS)}"
    if stamps:
        oldest = datetime.fromtimestamp(min(stamps), timezone.utc)
        age = (ctx.now - oldest).total_seconds() / 86400
        detail += f", the oldest written {oldest.date().isoformat()} ({age:.0f} days ago)"
        if age > UNCOMMITTED_WARN_DAYS:
            return Row(
                name, WARN,
                f"{detail}, more than {UNCOMMITTED_WARN_DAYS} days: the launchd route commits nothing; commit them by hand (ops/README.md, "
                "section 3). Until then only the off-machine backup holds them, once AUTOCALL_BACKUP_DIR is set (section 9)",
            )
    return Row(name, OK, detail + " (the launchd route commits nothing: commit by hand, ops/README.md section 3)")


def collect(ctx: Context) -> list[Row]:
    rows: list[Row] = []
    for label in LABELS:
        rows.append(check_plist(ctx, label))
    for label in LABELS:
        rows.append(check_agent(ctx, label))
    rows += [
        check_plist_paths(ctx),
        check_uv(ctx),
        check_logs(ctx),
        check_location(ctx),
        check_time_machine(ctx),
        check_backup(ctx),
        check_last_refresh(ctx),
        check_disk(ctx),
        check_uv_lock_age(ctx),
        check_python_eol(ctx),
        check_uncommitted(ctx),
    ]
    return rows


def format_table(rows: list[Row]) -> str:
    width = max(len(r.name) for r in rows)
    lines = [f"{r.status:<4}  {r.name:<{width}}  {r.detail}" for r in rows]
    counts = {s: sum(1 for r in rows if r.status == s) for s in (OK, WARN, FAIL)}
    lines.append(f"{counts[OK]} ok, {counts[WARN]} warning(s), {counts[FAIL]} failure(s)")
    return "\n".join(lines)


def main(argv: list[str] | None = None, ctx: Context | None = None, out=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="print the rows as JSON")
    args = parser.parse_args(argv)
    out = out or sys.stdout
    rows = collect(ctx or Context())
    if args.json:
        json.dump([r.as_dict() for r in rows], out, indent=2, ensure_ascii=False)
        out.write("\n")
    else:
        print(format_table(rows), file=out)
    return 1 if any(r.status == FAIL for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
