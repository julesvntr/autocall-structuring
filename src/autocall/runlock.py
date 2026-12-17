"""Run lock: one process at a time writes data/raw, data/processed and results/.

`results/.refresh.lock` carries an `flock(2)` exclusive lock that the kernel drops when the holder dies.
`hold` takes it without blocking and raises `LockBusy` when another process has it; `is_held` and `read_holder` only look.
The holder writes a JSON record (pid, start time, purpose, command) for the refusal messages. Children of a refresh
recognise the parent's lock through `AUTOCALL_RUNLOCK_HOLDER`. POSIX only.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import sys
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from autocall.results import ROOT

LOCK_NAME = ".refresh.lock"
HOLDER_ENV = "AUTOCALL_RUNLOCK_HOLDER"  # pid of the holder, exported to its children
BUSY_EXIT_CODE = 75  # EX_TEMPFAIL
SETTLE_S = 0.15  # a probe holds a shared lock for microseconds: retry that long before refusing

__all__ = [
    "BUSY_EXIT_CODE",
    "HOLDER_ENV",
    "LOCK_NAME",
    "Holder",
    "LockBusy",
    "RunLock",
    "default_lock_path",
    "hold",
    "inherited_holder",
    "is_held",
    "read_holder",
]


def default_lock_path() -> Path:
    """results/.refresh.lock of the repository, not of a staging folder."""
    return ROOT / "results" / LOCK_NAME


@dataclass(frozen=True)
class Holder:
    """What the holder wrote into the lock file; every field None when the record is empty or unreadable."""

    pid: int | None = None
    started_at: str | None = None
    purpose: str | None = None
    command: str | None = None

    def describe(self) -> str:
        if self.pid is None:
            return "a process that left no record"
        bits = [f"pid {self.pid}"]
        if self.started_at:
            bits.append(f"started {self.started_at}")
        if self.purpose:
            bits.append(self.purpose)
        return ", ".join(bits)


class LockBusy(RuntimeError):
    """The lock is held by another process; `holder` is its record (None when the file has none)."""

    def __init__(self, path: Path, holder: Holder | None) -> None:
        self.path, self.holder = Path(path), holder
        super().__init__(f"{path.name} is held by {holder.describe() if holder else 'a process that left no record'}")


def read_holder(path: Path | str | None = None) -> Holder | None:
    """The record in the lock file; None when the file does not exist. Writes nothing."""
    path = Path(path) if path is not None else default_lock_path()
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError):
        return Holder()
    try:
        data = json.loads(raw)
    except ValueError:
        return Holder()
    if not isinstance(data, dict):
        return Holder()
    pid = data.get("pid")
    return Holder(
        pid=pid if isinstance(pid, int) and not isinstance(pid, bool) else None,
        started_at=str(data["started_at"]) if data.get("started_at") else None,
        purpose=str(data["purpose"]) if data.get("purpose") else None,
        command=str(data["command"]) if data.get("command") else None,
    )


def is_held(path: Path | str | None = None) -> bool:
    """Whether some process holds the lock now; a missing file is not held. Opens read-only and creates nothing.
    An unreadable file raises OSError rather than reading as free."""
    path = Path(path) if path is not None else default_lock_path()
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def pid_alive(pid: int) -> bool:
    """Whether `pid` exists (signal 0); a process of another user counts as alive."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class RunLock:
    """The exclusive lock, non-blocking: `acquire` raises LockBusy, `release` frees it."""

    def __init__(self, path: Path | str | None = None, purpose: str = "") -> None:
        self.path = Path(path) if path is not None else default_lock_path()
        self.purpose = purpose
        self._file = None

    @property
    def held(self) -> bool:
        return self._file is not None

    def acquire(self, settle_s: float = SETTLE_S) -> RunLock:
        if self._file is not None:
            raise RuntimeError(f"{self.path} is already held by this object")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        f = os.fdopen(os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644), "r+b", buffering=0)  # no O_TRUNC: a failed attempt must not wipe the holder record
        deadline = time.monotonic() + settle_s
        try:
            while True:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise LockBusy(self.path, read_holder(self.path)) from None
                    time.sleep(0.03)
        except BaseException:
            f.close()
            raise
        self._file = f
        record = {
            "pid": os.getpid(),
            "started_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "purpose": self.purpose or None,
            "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]])[:300] if sys.argv and sys.argv[0] else None,
        }
        f.seek(0)
        f.truncate()
        f.write((json.dumps(record) + "\n").encode("utf-8"))
        return self

    def release(self) -> None:
        f, self._file = self._file, None
        if f is None:
            return
        try:
            f.seek(0)
            f.truncate()  # the record describes a live holder only
            fcntl.flock(f, fcntl.LOCK_UN)
        finally:
            f.close()

    def __enter__(self) -> RunLock:
        return self.acquire() if self._file is None else self

    def __exit__(self, *exc_info: object) -> None:
        self.release()


def inherited_holder(path: Path | str | None = None, environ: Mapping[str, str] | None = None) -> Holder | None:
    """The holder when `AUTOCALL_RUNLOCK_HOLDER` names the live process recorded in the lock file and the lock is held, else None."""
    env = os.environ if environ is None else environ
    try:
        pid = int(env.get(HOLDER_ENV, ""))
    except ValueError:
        return None
    path = Path(path) if path is not None else default_lock_path()
    holder = read_holder(path)
    if holder is None or holder.pid != pid or not pid_alive(pid):
        return None
    try:
        return holder if is_held(path) else None
    except OSError:
        return None


@contextlib.contextmanager
def hold(path: Path | str | None = None, purpose: str = "", *, environ: Mapping[str, str] | None = None, settle_s: float = SETTLE_S) -> Iterator[RunLock | None]:
    """Hold the lock for the block; yields None when a parent already holds it, raises LockBusy when another process does."""
    if inherited_holder(path, environ) is not None:
        yield None
        return
    lock = RunLock(path, purpose).acquire(settle_s)
    try:
        yield lock
    finally:
        lock.release()


def main(argv: list[str] | None = None) -> int:
    """`python -m autocall.runlock [PATH]`: exit 0 when free, 1 when held."""
    args = sys.argv[1:] if argv is None else argv
    path = Path(args[0]) if args else default_lock_path()
    if not is_held(path):
        print(f"{path}: free")
        return 0
    holder = read_holder(path)
    print(f"{path}: held by {holder.describe() if holder else 'a process that left no record'}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
