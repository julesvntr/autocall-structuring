"""Off-machine backup of what cannot be fetched again: the raw Eurex archives, the frozen and rolling raw files, the working tree.

Usage:
  AUTOCALL_BACKUP_DIR=/Volumes/Backup/autocall uv run python scripts/backup_raw.py backup  [--dest DIR]
  uv run python scripts/backup_raw.py verify [--deep]                                      [--dest DIR]
  uv run python scripts/backup_raw.py restore [--to DIR] [--worktree-to DIR]               [--dest DIR]

Why. The Eurex statistics API serves about 21 business dates, so `data/raw/eurex/<YYYYMMDD>/` is the only copy of a chain
once its date has left that window. The STOXX files `h_3msx5e.txt` and `h_3msx5t.txt` hold the last three months only,
and `h_3msx5t.txt` is the only free source of new SX5T closes. `data/raw/` is git-ignored and the repository has no
remote, so these are copied. So is the working-tree state git may not hold yet (data/processed, results/history,
results/timeseries.csv), since the launchd route commits nothing and `repo.bundle` holds committed content only. Series
that are fetched again in full (other STOXX files, Yahoo CSV, ECB) are not copied.

Destination. The folder named by `AUTOCALL_BACKUP_DIR` or `--dest`; it must already exist, so an unmounted volume is an
error and never a folder created on the internal disk. Without a destination the three commands write nothing, print why
and exit 1; `scripts/health_check.py` shows the same state as a warning (row `backup`).

Layout of the destination (paths relative to it):
  eurex/<YYYY>/<YYYYMMDD>.tar.xz   one archive per complete Eurex date (`eurex_api.oesx_snapshot_complete`), members
                                   `<YYYYMMDD>/<file>`; written to `.tmp`, read back, compared with the sources, renamed;
                                   never rewritten
  eurex/<YYYY>/<YYYYMMDD>.v<N>.tar.xz  a later version of a date whose folder gained or changed files after its backup:
                                   the whole folder again; earlier archives are kept and listed under `previous` in the
                                   manifest, `restore` uses the newest
  frozen/<path under data/raw>     plain copies of files frozen at the source (stoxx/hbrbcpe.txt, yahoo/*.json, the first
                                   SX5T.Z archive); never overwritten: a source that changes later is reported, the first
                                   copy is kept
  objects/<sha[:2]>/<sha256>.xz    one xz stream per distinct content of a rolling raw file or working-tree file, named by
                                   the sha256 of the uncompressed bytes (written once, shared by every path and version with
                                   that content). `xz -dc <object> > <file>` reads one by hand
  repo.bundle                      `git bundle create --all` of the repository (committed content only), replaced when older
                                   than 7 days
  MANIFEST.json                    sha256 and size of every archive, source file, frozen file, object and the bundle;
                                   rewritten atomically only when its content changes

Versioned files. Manifest sections `rolling` (every `stoxx/<YYYYMMDD>/h_3msx5e.txt` and `h_3msx5t.txt`, keyed by path under
data/raw) and `worktree` (every file under `data/processed/` and `results/history/`, plus `results/timeseries.csv`, keyed
by path under the repository; hidden files, `*.tmp`, `*.previous` and the PNG copies in `results/history/<date>/figures/`
are left out, as .gitignore does). An entry holds the file's sha256 and size, its `object`, `backed_up_at`, and `previous`
(earlier versions, oldest first). Every run hashes these files, so a same-size rewrite is seen; a file whose sha256
changed gets a new current entry and the old one moves to `previous`. A rolling file backed up and missing now is an
error; a working-tree file missing now is marked `gone_since`, reported, kept and not restored, and is current again if
it comes back.

`backup` is idempotent: a second run writes nothing. A Eurex folder without a complete snapshot is skipped and reported;
one backed up complete and incomplete now, or that lost a file, is an error and the backup keeps what it had. A folder
already backed up is compared with its manifest entry by file names and sizes only (no read). `verify` checks every file
against the manifest, earlier versions included; `--deep` also reads every archive member, decompresses every object and
lists the heads of the bundle. `restore --to DIR` rebuilds the `data/raw` layout under DIR (use `--to data/raw` on a new
machine); `restore --worktree-to DIR` rebuilds `data/processed/`, `results/history/` and `results/timeseries.csv` under
DIR (an empty folder; on a clone, copy it over the checkout afterwards). Both check every sha256 against the manifest and
never overwrite a different file. `backup` and `restore` take the run lock (autocall.runlock, non-blocking): while a
refresh holds it they exit 75 and write nothing. Exit code 1 on any failure or a missing destination.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import lzma
import os
import re
import subprocess
import sys
import tarfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from autocall import runlock
from autocall.data.eurex_api import oesx_snapshot_complete
from autocall.data.stoxx_files import FILES as STOXX_FILES
from autocall.results import DATA_RAW, ROOT

BACKUP_DIR_ENV = "AUTOCALL_BACKUP_DIR"
MANIFEST_NAME = "MANIFEST.json"
MANIFEST_SCHEMA = 1  # a manifest without the `rolling` and `worktree` sections reads as empty there
BUNDLE_NAME = "repo.bundle"
BUNDLE_MAX_AGE_DAYS = 7
BACKUP_DUE_DAYS = 7  # a complete Eurex date older than this must be in the manifest
EUREX_DIR = "eurex"
FROZEN_DIR = "frozen"
OBJECTS_DIR = "objects"
XZ_PRESET = 6  # lzma preset of the objects; an object is named by the sha256 of its content, not of its xz bytes
ROLLING_STOXX = (STOXX_FILES["SX5E_3M"], STOXX_FILES["SX5T_3M"])  # the last three months only
WORKTREE_DIRS = ("data/processed", "results/history")  # every file below, minus what worktree_files leaves out
WORKTREE_FILES = ("results/timeseries.csv",)
HISTORY_FIGURES = "figures"  # git-ignored PNG copies under results/history/<date>/
DONE_NAMES_SHOWN = 6  # paths named in a `done` line before the rest is counted
DATE_RE = re.compile(r"^\d{8}$")
GIT_TIMEOUT_S = 300


class BackupError(RuntimeError):
    """One thing could not be backed up, verified or restored (reported, the others go on)."""


@dataclass
class Report:
    done: list[str] = field(default_factory=list)  # what was written (backup, restore)
    notes: list[str] = field(default_factory=list)  # what was skipped or found, not a failure
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def destination(environ: Mapping[str, str] | None = None) -> Path | None:
    """The folder named by AUTOCALL_BACKUP_DIR, None when it is unset or empty."""
    value = (os.environ if environ is None else environ).get(BACKUP_DIR_ENV, "").strip()
    return Path(value).expanduser() if value else None


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def read_manifest(dest: Path | str) -> dict | None | str:
    """MANIFEST.json of `dest`: its dict; None when there is none yet; an error string when it cannot be read."""
    path = Path(dest) / MANIFEST_NAME
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return f"{path} is unreadable ({type(e).__name__}: {e}): move it aside and run backup again"
    if not isinstance(data, dict) or not isinstance(data.get("eurex", {}), dict):
        return f"{path} is not a backup manifest"
    return data


def write_manifest(dest: Path, manifest: dict, now: datetime) -> bool:
    """Write MANIFEST.json atomically when its content (`updated_at` apart) differs from the file; whether it wrote."""
    body = {k: v for k, v in manifest.items() if k != "updated_at"}
    path = dest / MANIFEST_NAME
    current = read_manifest(dest)
    if isinstance(current, dict) and {k: v for k, v in current.items() if k != "updated_at"} == json.loads(json.dumps(body)):
        return False
    out = {**body, "updated_at": now.isoformat()}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return True


def new_manifest(now: datetime) -> dict:
    return {"schema": MANIFEST_SCHEMA, "created_at": now.isoformat(), "eurex": {}, "frozen": {}, "rolling": {}, "worktree": {}}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe_file(path: Path) -> dict:
    return {"sha256": sha256_file(path), "bytes": path.stat().st_size}


def scan_eurex(raw: Path) -> tuple[list[date], list[tuple[str, str]]]:
    """(complete business dates, [(folder name, why not)]) under raw/eurex: a folder counts when `oesx_snapshot_complete`."""
    root = Path(raw) / EUREX_DIR
    complete: list[date] = []
    skipped: list[tuple[str, str]] = []
    for folder in sorted(root.iterdir()) if root.is_dir() else []:
        if not folder.is_dir() or not DATE_RE.match(folder.name):
            continue
        try:
            d = datetime.strptime(folder.name, "%Y%m%d").date()
        except ValueError:
            continue
        if oesx_snapshot_complete(folder):
            complete.append(d)
        else:
            skipped.append((folder.name, "no overview.json" if not (folder / "overview.json").is_file() else "an expiry file listed by overview.json is missing"))
    return complete, skipped


def complete_eurex_dates(raw: Path) -> list[date]:
    """Business dates of raw/eurex whose snapshot is complete, oldest first (what the manifest must hold)."""
    return scan_eurex(raw)[0]


def folder_contents(folder: Path) -> dict[str, bytes]:
    """{file name: bytes} of the regular files of an archive folder (hidden and `.tmp` files left out)."""
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".tmp")}


def describe_contents(contents: Mapping[str, bytes]) -> dict[str, dict]:
    return {name: {"sha256": sha256_bytes(data), "bytes": len(data)} for name, data in contents.items()}


def write_archive(busdate: str, contents: Mapping[str, bytes], mtimes: Mapping[str, float], out: Path) -> None:
    """tar.xz of `contents` with members `<busdate>/<name>`, sorted, with neutral owner and mode."""
    with tarfile.open(out, "w:xz") as tf:
        for name in sorted(contents):
            info = tarfile.TarInfo(f"{busdate}/{name}")
            info.size, info.mode, info.mtime = len(contents[name]), 0o644, int(mtimes.get(name, 0))
            tf.addfile(info, io.BytesIO(contents[name]))


def safe_member(name: str, busdate: str) -> str:
    """The file name of a member `<busdate>/<file>`; raises BackupError for any other shape (never extract a path from a tar)."""
    head, sep, tail = name.partition("/")
    if head != busdate or not sep or not tail or "/" in tail or tail in (".", "..") or "\\" in tail or "\x00" in tail:
        raise BackupError(f"unexpected archive member {name!r}")
    return tail


def read_archive(path: Path, busdate: str) -> dict[str, dict]:
    """{file name: {sha256, bytes}} of the regular members of an archive, read through the decompressor (so a corrupt xz stream
    raises)."""
    out: dict[str, dict] = {}
    try:
        with tarfile.open(path, "r:xz") as tf:
            for member in tf:
                if not member.isreg():
                    raise BackupError(f"unexpected non-file member {member.name!r}")
                data = tf.extractfile(member).read()  # type: ignore[union-attr]
                out[safe_member(member.name, busdate)] = {"sha256": sha256_bytes(data), "bytes": len(data)}
    except (tarfile.TarError, lzma.LZMAError, EOFError) as e:
        raise BackupError(f"{path.name} is not a readable tar.xz archive ({type(e).__name__}: {e})") from e
    return out


def extract_archive(path: Path, busdate: str) -> dict[str, bytes]:
    """{file name: bytes} of an archive's members (the caller writes them)."""
    out: dict[str, bytes] = {}
    try:
        with tarfile.open(path, "r:xz") as tf:
            for member in tf:
                if not member.isreg():
                    raise BackupError(f"unexpected non-file member {member.name!r}")
                out[safe_member(member.name, busdate)] = tf.extractfile(member).read()  # type: ignore[union-attr]
    except (tarfile.TarError, lzma.LZMAError, EOFError) as e:
        raise BackupError(f"{path.name} is not a readable tar.xz archive ({type(e).__name__}: {e})") from e
    return out


def archive_rel(key: str, version: int) -> str:
    """Path of the archive of Eurex date `key` in the destination: `<YYYYMMDD>.tar.xz` first, `<YYYYMMDD>.v<N>.tar.xz` later."""
    return f"{EUREX_DIR}/{key[:4]}/{key}.tar.xz" if version == 1 else f"{EUREX_DIR}/{key[:4]}/{key}.v{version}.tar.xz"


def folder_changes(folder: Path, recorded: Mapping[str, Mapping]) -> tuple[list[str], list[str], list[str]] | None:
    """(added, resized, gone) file names of a backed-up Eurex folder against the files its manifest entry records, None when
    the names and sizes agree. Stat only: nothing is read or hashed, so a backup over years of dates stays cheap."""
    sizes = {p.name: p.stat().st_size for p in Path(folder).iterdir() if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".tmp")}
    added = sorted(set(sizes) - set(recorded))
    gone = sorted(set(recorded) - set(sizes))
    resized = sorted(n for n in set(sizes) & set(recorded) if sizes[n] != recorded[n].get("bytes"))
    return (added, resized, gone) if added or resized or gone else None


def store_archive(folder: Path, key: str, rel: str, dest: Path, contents: Mapping[str, bytes], sources: Mapping, report: Report) -> None:
    """The tar.xz of `contents` at `dest/rel`: written to `.tmp`, read back and compared with `sources`, then renamed. An archive
    already there (a run that died before writing its manifest) is adopted when it matches, never overwritten when it does not."""
    final = dest / rel
    tmp = final.with_name(final.name + ".tmp")
    try:
        if final.exists():
            if read_archive(final, key) != sources:
                raise BackupError(f"{rel} exists in the destination with other content than the sources: not overwritten")
            report.notes.append(f"eurex {key}: {rel} already in the destination, adopted into the manifest")
            return
        final.parent.mkdir(parents=True, exist_ok=True)
        write_archive(key, contents, {n: (Path(folder) / n).stat().st_mtime for n in contents}, tmp)
        if read_archive(tmp, key) != sources:
            raise BackupError(f"{rel} read back differently from its sources")
        os.replace(tmp, final)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def safe_rel(rel: object) -> Path:
    """`rel` (a posix path read from the manifest) as a relative Path; raises BackupError for an absolute path or an empty, `.`
    or `..` part (never write or read outside the folder a path is joined to)."""
    parts = rel.split("/") if isinstance(rel, str) else []
    if not parts or any(p in ("", ".", "..") or "\\" in p or "\x00" in p for p in parts):
        raise BackupError(f"unexpected path {rel!r} in the manifest")
    return Path(*parts)


def object_rel(digest: str) -> str:
    return f"{OBJECTS_DIR}/{digest[:2]}/{digest}.xz"


def read_object(path: Path) -> bytes:
    """Content of an object (its xz stream decompressed); BackupError when it is not a readable xz stream."""
    try:
        return lzma.decompress(path.read_bytes(), format=lzma.FORMAT_XZ)
    except (lzma.LZMAError, EOFError) as e:
        raise BackupError(f"{path.name} is not a readable xz stream ({type(e).__name__}: {e})") from e


def store_object(dest: Path, data: bytes, digest: str, stored: dict[str, dict]) -> tuple[dict, bool]:
    """({object, object_sha256, object_bytes}, written) of the xz copy of `data` (sha256 `digest`): written to `.tmp`,
    decompressed back and compared, then renamed. An object already in the destination (the same content under another path or
    version, a run that died before its manifest) is used when it decompresses to `digest` and never overwritten when it does
    not. `stored` caches the objects this run has checked or written."""
    rel = object_rel(digest)
    if rel in stored:
        return stored[rel], False
    final = dest / rel
    written = False
    if final.exists():
        if sha256_bytes(read_object(final)) != digest:
            raise BackupError(f"{rel} exists in the destination with other content: not overwritten")
    else:
        final.parent.mkdir(parents=True, exist_ok=True)
        tmp = final.with_name(final.name + ".tmp")
        try:
            tmp.write_bytes(lzma.compress(data, format=lzma.FORMAT_XZ, preset=XZ_PRESET))
            if sha256_bytes(read_object(tmp)) != digest:
                raise BackupError(f"{rel} read back differently from its source")
            os.replace(tmp, final)
            written = True
        finally:
            tmp.unlink(missing_ok=True)
    stored[rel] = {"object": rel, "object_sha256": sha256_file(final), "object_bytes": final.stat().st_size}
    return stored[rel], written


def backup_eurex(raw: Path, dest: Path, manifest: dict, now: datetime, report: Report) -> None:
    """One immutable tar.xz per complete Eurex date missing from the manifest, and a new immutable version of a date whose
    folder gained or changed files since its backup (the earlier archives kept under `previous`). A backed-up date that is
    incomplete now, or lost a file, is an error: no archive is written for it, the backup keeps what it had."""
    entries = manifest.setdefault("eurex", {})
    complete, skipped = scan_eurex(raw)
    for name, why in skipped:
        if name in entries:
            report.errors.append(f"eurex {name}: backed up complete on {entries[name].get('backed_up_at')}, incomplete on this machine now ({why}): the backup keeps it, bring it back with `restore --to`")
        else:
            report.notes.append(f"eurex {name}: skipped, incomplete snapshot ({why})")
    written = 0
    for d in complete:
        key = d.strftime("%Y%m%d")
        folder = Path(raw) / EUREX_DIR / key
        old = entries.get(key)
        try:
            if old is None:
                version, why = 1, None
            else:
                change = folder_changes(folder, old.get("files", {}))
                if change is None:
                    continue
                added, resized, gone = change
                if gone:
                    raise BackupError(
                        f"{', '.join(gone)} backed up on {old.get('backed_up_at')} but missing on this machine now: the backup keeps "
                        "them (bring them back with `restore --to`); no new version is written while a file is missing"
                    )
                version = 2 + len(old.get("previous", []))
                why = f"{len(added)} file(s) added ({', '.join(added)})" if added else ""
                why += ("; " if why and resized else "") + (f"{len(resized)} changed ({', '.join(resized)})" if resized else "")
            rel = archive_rel(key, version)
            contents = folder_contents(folder)
            sources = describe_contents(contents)
            store_archive(folder, key, rel, dest, contents, sources, report)
            entry = {"archive": rel, **describe_file(dest / rel), "files": sources, "backed_up_at": now.isoformat()}
            if old is not None:
                entry["previous"] = [*old.get("previous", []), {k: v for k, v in old.items() if k != "previous"}]
            entries[key] = entry
            written += 1
            report.done.append(
                f"eurex {key}: {rel} ({entry['bytes']} bytes, {len(sources)} files)"
                + (f", version {version}: {why} since the backup of {old.get('backed_up_at')}, the earlier archive kept" if old is not None else "")
            )
        except (BackupError, OSError) as e:
            report.errors.append(f"eurex {key}: {e}")
    if not written:
        report.notes.append(f"eurex: {len(entries)} dates backed up, nothing new")


def frozen_files(raw: Path) -> list[str]:
    """Paths (posix, relative to raw) of the frozen raw files that exist: stoxx/hbrbcpe.txt, the Yahoo chart JSON
    (yahoo/*.json, top level) and the first (oldest) SX5T.Z archive with its meta file."""
    raw = Path(raw)
    out: list[str] = []
    if (raw / "stoxx" / "hbrbcpe.txt").is_file():
        out.append("stoxx/hbrbcpe.txt")
    if (raw / "yahoo").is_dir():
        out += [f"yahoo/{p.name}" for p in sorted((raw / "yahoo").glob("*.json"))]
        for folder in sorted(p for p in (raw / "yahoo").iterdir() if p.is_dir() and DATE_RE.match(p.name)):
            if (folder / "SX5T.Z.csv").is_file():
                out += [f"yahoo/{folder.name}/{n}" for n in ("SX5T.Z.csv", "SX5T.Z_meta.json") if (folder / n).is_file()]
                break
    return out


def backup_frozen(raw: Path, dest: Path, manifest: dict, now: datetime, report: Report) -> None:
    entries = manifest.setdefault("frozen", {})
    found = frozen_files(raw)
    copied = 0
    for rel in found:
        src = Path(raw) / rel
        copy = dest / FROZEN_DIR / rel
        try:
            digest = sha256_file(src)
            if rel in entries:
                if entries[rel]["sha256"] != digest:
                    raise BackupError("the source changed since it was backed up (a frozen file must not change): the first copy is kept")
                continue
            if copy.exists():
                if sha256_file(copy) != digest:
                    raise BackupError(f"{copy.relative_to(dest)} exists in the destination with other content: not overwritten")
                report.notes.append(f"frozen {rel}: copy already in the destination, adopted into the manifest")
            else:
                atomic_write_bytes(copy, src.read_bytes())
                if sha256_file(copy) != digest:
                    copy.unlink(missing_ok=True)
                    raise BackupError("the copy read back differently from the source")
            entries[rel] = {"copy": f"{FROZEN_DIR}/{rel}", "sha256": digest, "bytes": src.stat().st_size, "backed_up_at": now.isoformat()}
            copied += 1
            report.done.append(f"frozen {rel}: copied ({entries[rel]['bytes']} bytes)")
        except (BackupError, OSError) as e:
            report.errors.append(f"frozen {rel}: {e}")
    absent = [r for r in ("stoxx/hbrbcpe.txt",) if r not in found and r not in entries]
    for rel in absent:
        report.notes.append(f"frozen {rel}: not on this machine, nothing to copy (a bare checkout never has it)")
    if not copied:
        report.notes.append(f"frozen: {len(entries)} files backed up, nothing new")


def rolling_files(raw: Path) -> list[str]:
    """Paths (posix, relative to raw) of the archives of the STOXX rolling 3-month files, `stoxx/<YYYYMMDD>/h_3msx5e.txt` and
    `h_3msx5t.txt`, oldest folder first: each holds the three months before its fetch, so it cannot be fetched again once
    those dates leave the window (a failed answer, `<file>.failed`, is not data and is left out)."""
    root = Path(raw) / "stoxx"
    out: list[str] = []
    for folder in sorted(root.iterdir()) if root.is_dir() else []:
        if folder.is_dir() and DATE_RE.match(folder.name):
            out += [f"stoxx/{folder.name}/{name}" for name in ROLLING_STOXX if (folder / name).is_file()]
    return out


def in_worktree_scope(parts: Sequence[str]) -> bool:
    """Whether a path (its parts, relative to the repository) is copied with the working tree: not hidden, `*.tmp` or
    `*.previous` at any level, and not under `results/history/<date>/figures/` (git-ignored PNG copies)."""
    if any(p.startswith(".") or p.endswith(".tmp") or p.endswith(".previous") for p in parts):
        return False
    return not (tuple(parts[:2]) == ("results", "history") and len(parts) > 4 and parts[3] == HISTORY_FIGURES)


def worktree_files(repo: Path) -> list[str]:
    """Paths (posix, relative to `repo`) of the working-tree state that is neither fetched again nor rebuilt from the raw backup
    and the bundle: every file under data/processed and results/history, and results/timeseries.csv (`in_worktree_scope`)."""
    repo = Path(repo)
    out: list[str] = []
    for top in WORKTREE_DIRS:
        root = repo / top
        if root.is_dir():
            out += [p.relative_to(repo).as_posix() for p in root.rglob("*") if p.is_file() and in_worktree_scope(p.relative_to(repo).parts)]
    out += [rel for rel in WORKTREE_FILES if (repo / rel).is_file()]
    return sorted(out)


def backup_versioned(section: str, base: Path, rels: Sequence[str], dest: Path, manifest: dict, now: datetime, report: Report, *, missing_is_error: bool) -> None:
    """One object per new content of each file of `rels` (relative to `base`), one manifest entry per path in `section`.
    A changed file gets a new current entry and the old one moves to `previous`. A manifest path no longer under `base` is
    an error when `missing_is_error` (a raw file), else it is marked `gone_since` and is current again if the content
    comes back."""
    entries = manifest.setdefault(section, {})
    stored: dict[str, dict] = {}
    new: list[str] = []
    changed: list[str] = []
    objects_written = objects_bytes = 0
    for rel in rels:
        old = entries.get(rel)
        try:
            data = (Path(base) / rel).read_bytes()
            digest = sha256_bytes(data)
            if old is not None and old.get("sha256") == digest:
                if old.pop("gone_since", None) is not None:
                    report.notes.append(f"{section} {rel}: back with the content it had at its backup")
                continue
            obj, written = store_object(dest, data, digest, stored)
            objects_written += written
            objects_bytes += obj["object_bytes"] if written else 0
            entry = {"sha256": digest, "bytes": len(data), **obj, "backed_up_at": now.isoformat()}
            if old is not None:
                entry["previous"] = [*old.get("previous", []), {k: v for k, v in old.items() if k not in ("previous", "gone_since")}]
            entries[rel] = entry
            (changed if old is not None else new).append(rel)
        except (BackupError, OSError) as e:
            report.errors.append(f"{section} {rel}: {e}")
    if new or changed:
        names = [*new, *changed]
        shown = ", ".join(names[:DONE_NAMES_SHOWN]) + (f" and {len(names) - DONE_NAMES_SHOWN} more" if len(names) > DONE_NAMES_SHOWN else "")
        report.done.append(
            f"{section}: {len(new)} new and {len(changed)} changed file(s) recorded, {objects_written} object(s) written "
            f"({objects_bytes} bytes)" + (", the earlier versions kept under `previous`" if changed else "") + f": {shown}"
        )
    present = set(rels)
    gone_now: list[str] = []
    for rel in sorted(set(entries) - present):
        entry = entries[rel]
        if missing_is_error:
            report.errors.append(f"{section} {rel}: backed up on {entry.get('backed_up_at')} but missing on this machine now: the backup keeps it, bring it back with `restore --to`")
        elif "gone_since" not in entry:
            entry["gone_since"] = now.isoformat()
            gone_now.append(rel)
    if gone_now:
        report.notes.append(f"{section}: {len(gone_now)} backed-up path(s) no longer here, kept in the backup and not restored: {', '.join(gone_now[:DONE_NAMES_SHOWN])}" + (" ..." if len(gone_now) > DONE_NAMES_SHOWN else ""))
    if not new and not changed:
        gone = sum(1 for e in entries.values() if "gone_since" in e)
        report.notes.append(f"{section}: {len(entries)} files backed up, nothing new" + (f" ({gone} gone from this machine, kept)" if gone else ""))


def git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=GIT_TIMEOUT_S)


def backup_bundle(repo: Path, dest: Path, manifest: dict, now: datetime, report: Report, max_age_days: float = BUNDLE_MAX_AGE_DAYS) -> None:
    """`git bundle create --all` into the destination, replaced when older than `max_age_days` (read-only for the repository)."""
    entry = manifest.get("bundle")
    target = dest / BUNDLE_NAME
    if isinstance(entry, dict) and target.is_file():
        try:
            age = now - datetime.fromisoformat(entry["created_at"])
        except (KeyError, ValueError, TypeError):
            age = None
        if age is not None and age < timedelta(days=max_age_days):
            report.notes.append(f"bundle: made {entry['created_at']} ({age.total_seconds() / 86400:.1f} days ago), kept")
            return
    if not (Path(repo) / ".git").exists():
        report.notes.append(f"bundle: {repo} is not a git repository, skipped")
        return
    tmp = target.with_name(target.name + ".tmp")
    try:
        made = git(repo, "bundle", "create", str(tmp), "--all")
        if made.returncode != 0:
            raise BackupError(f"git bundle create failed: {(made.stderr or made.stdout).strip().splitlines()[-1] if (made.stderr or made.stdout).strip() else 'no message'}")
        head = git(repo, "rev-parse", "HEAD").stdout.strip() or None
        os.replace(tmp, target)
        manifest["bundle"] = {"path": BUNDLE_NAME, **describe_file(target), "head": head, "created_at": now.isoformat()}
        report.done.append(f"bundle: {BUNDLE_NAME} ({manifest['bundle']['bytes']} bytes, HEAD {head[:10] if head else 'none'})")
    except (BackupError, OSError, subprocess.SubprocessError) as e:
        tmp.unlink(missing_ok=True)
        report.errors.append(f"bundle: {e}")


def run_backup(raw: Path, dest: Path, repo: Path, now: datetime | None = None, bundle: bool = True, worktree: bool = True) -> Report:
    """Back up into `dest` (which must exist): the Eurex dates, the frozen and rolling raw files under `raw`, the working-tree
    files of `repo` (unless `worktree` is False) and its bundle (unless `bundle` is False); the manifest is written once at the
    end, only when something changed."""
    now = now or utc_now()
    report = Report()
    dest = Path(dest)
    if not dest.is_dir():
        report.errors.append(f"destination {dest} does not exist (volume not mounted?): nothing was written")
        return report
    manifest = read_manifest(dest)
    if isinstance(manifest, str):
        report.errors.append(manifest)
        return report
    manifest = manifest or new_manifest(now)
    backup_eurex(raw, dest, manifest, now, report)
    backup_frozen(raw, dest, manifest, now, report)
    backup_versioned("rolling", raw, rolling_files(raw), dest, manifest, now, report, missing_is_error=True)
    if worktree:
        backup_versioned("worktree", repo, worktree_files(repo), dest, manifest, now, report, missing_is_error=False)
    if bundle:
        backup_bundle(repo, dest, manifest, now, report)
    try:
        if write_manifest(dest, manifest, now):
            report.done.append(
                f"{MANIFEST_NAME}: {len(manifest.get('eurex', {}))} Eurex dates, {len(manifest.get('frozen', {}))} frozen files, "
                f"{len(manifest.get('rolling', {}))} rolling files, {len(manifest.get('worktree', {}))} working-tree files"
            )
    except OSError as e:
        report.errors.append(f"{MANIFEST_NAME} could not be written: {e}")
    return report


def check_file(path: Path, expected: Mapping, label: str, report: Report) -> bool:
    if not path.is_file():
        report.errors.append(f"{label}: {path} is missing")
        return False
    size = path.stat().st_size
    if size != expected.get("bytes"):
        report.errors.append(f"{label}: {path.name} is {size} bytes, the manifest says {expected.get('bytes')}")
        return False
    if sha256_file(path) != expected.get("sha256"):
        report.errors.append(f"{label}: {path.name} does not match its sha256 in the manifest (corrupted or modified)")
        return False
    return True


def verify_versioned(section: str, manifest: Mapping, dest: Path, deep: bool, report: Report) -> int:
    """Each object of `section` (current and earlier versions; an object shared by several entries once) against its size and
    sha256; `deep` also decompresses it and compares the sha256 and size of the content with the entry. Returns the number of
    objects whose size and sha256 match."""
    seen: dict[str, tuple] = {}
    checked = 0
    for rel, current in sorted(manifest.get(section, {}).items()):
        label = f"{section} {rel}"
        for entry in [*current.get("previous", []), current]:
            key = entry.get("object")
            expect = (entry.get("object_sha256"), entry.get("object_bytes"), entry.get("sha256"), entry.get("bytes"))
            if key in seen:
                if seen[key] != expect:
                    report.errors.append(f"{label}: {key} is recorded with another size or sha256 by another entry of the manifest")
                continue
            seen[key] = expect
            try:
                path = dest / safe_rel(key)
            except BackupError as e:
                report.errors.append(f"{label}: {e}")
                continue
            if not check_file(path, {"sha256": expect[0], "bytes": expect[1]}, label, report):
                continue
            checked += 1
            if deep:
                try:
                    data = read_object(path)
                except BackupError as e:
                    report.errors.append(f"{label}: {e}")
                    continue
                if len(data) != expect[3] or sha256_bytes(data) != expect[2]:
                    report.errors.append(f"{label}: {path.name} decompresses to other content than the manifest records")
    return checked


def run_verify(dest: Path, deep: bool = False) -> Report:
    """Every file of the manifest against its size and sha256, the earlier versions of an Eurex date and of a versioned file
    included; `deep` also reads every archive member (sha256 of each source file against the manifest, no extra or missing
    member), decompresses every object (sha256 and size of the content against its entry) and lists the heads of the bundle."""
    report = Report()
    dest = Path(dest)
    if not dest.is_dir():
        report.errors.append(f"destination {dest} does not exist (volume not mounted?)")
        return report
    manifest = read_manifest(dest)
    if manifest is None:
        report.errors.append(f"no {MANIFEST_NAME} in {dest}: nothing was backed up there yet")
        return report
    if isinstance(manifest, str):
        report.errors.append(manifest)
        return report
    checked = 0
    for key, current in sorted(manifest.get("eurex", {}).items()):
        for entry in [*current.get("previous", []), current]:
            path = dest / entry["archive"]
            if check_file(path, entry, f"eurex {key}", report):
                checked += 1
                if deep:
                    try:
                        if read_archive(path, key) != entry.get("files"):
                            report.errors.append(f"eurex {key}: the members of {path.name} differ from the files recorded in the manifest")
                    except BackupError as e:
                        report.errors.append(f"eurex {key}: {e}")
    for rel, entry in sorted(manifest.get("frozen", {}).items()):
        checked += check_file(dest / entry["copy"], entry, f"frozen {rel}", report)
    for section in ("rolling", "worktree"):
        checked += verify_versioned(section, manifest, dest, deep, report)
    bundle = manifest.get("bundle")
    if isinstance(bundle, dict):
        path = dest / bundle["path"]
        if check_file(path, bundle, "bundle", report):
            checked += 1
            if deep:
                heads = subprocess.run(["git", "bundle", "list-heads", str(path)], capture_output=True, text=True, timeout=GIT_TIMEOUT_S)
                if heads.returncode != 0:
                    report.errors.append(f"bundle: git bundle list-heads failed: {heads.stderr.strip()}")
                else:
                    report.notes.append(f"bundle: {len(heads.stdout.splitlines())} refs, HEAD {bundle.get('head')}")
    report.notes.append(f"{checked} files checked against {MANIFEST_NAME}" + (" (deep: archive members read, objects decompressed)" if deep else ""))
    return report


def place(path: Path, data: bytes, expected: Mapping, label: str, report: Report) -> None:
    """Write `data` to `path` unless a file is there: identical is left, different is a conflict (never overwritten)."""
    if sha256_bytes(data) != expected.get("sha256"):
        report.errors.append(f"{label}: content does not match its sha256 in the manifest, not written")
        return
    if path.exists():
        if path.is_file() and sha256_file(path) == expected["sha256"]:
            return
        report.errors.append(f"{label}: {path} exists with other content: not overwritten (restore into an empty folder)")
        return
    atomic_write_bytes(path, data)
    if sha256_file(path) != expected["sha256"]:
        path.unlink(missing_ok=True)
        report.errors.append(f"{label}: {path} read back differently after writing")
        return
    report.done.append(label)


def restore_versioned(section: str, manifest: Mapping, dest: Path, to: Path, report: Report) -> int:
    """The newest version of every path of `section` under `to`, from its object (size and sha256 of the object, then sha256 of
    the content, against the manifest); a path marked `gone_since` is left out and reported. Returns the number of paths."""
    files = 0
    gone: list[str] = []
    for rel, entry in sorted(manifest.get(section, {}).items()):
        if "gone_since" in entry:
            gone.append(rel)
            continue
        label = f"{section} {rel}"
        try:
            target, src = Path(to) / safe_rel(rel), dest / safe_rel(entry.get("object"))
        except BackupError as e:
            report.errors.append(f"{label}: {e}")
            continue
        if not check_file(src, {"sha256": entry.get("object_sha256"), "bytes": entry.get("object_bytes")}, label, report):
            continue
        try:
            data = read_object(src)
        except BackupError as e:
            report.errors.append(f"{label}: {e}")
            continue
        place(target, data, entry, label, report)
        files += 1
    if gone:
        report.notes.append(
            f"{section}: {len(gone)} path(s) gone from the machine before the last backup are not restored (their objects stay, "
            f"`xz -dc`): {', '.join(gone[:DONE_NAMES_SHOWN])}" + (" ..." if len(gone) > DONE_NAMES_SHOWN else "")
        )
    return files


def run_restore(dest: Path, to: Path | None, worktree_to: Path | None = None) -> Report:
    """Rebuild the `data/raw` layout under `to` and the working-tree files under `worktree_to` from the destination, every
    file checked against the manifest sha256; an identical file already there is left, a different one is an error. Each path
    comes from its newest version. Either target may be None, not both."""
    report = Report()
    dest = Path(dest)
    if to is None and worktree_to is None:
        report.errors.append("nothing to restore into: give --to (the data/raw layout), --worktree-to (data/processed, results/history, results/timeseries.csv) or both")
        return report
    if not dest.is_dir():
        report.errors.append(f"destination {dest} does not exist (volume not mounted?)")
        return report
    manifest = read_manifest(dest)
    if manifest is None:
        report.errors.append(f"no {MANIFEST_NAME} in {dest}: nothing to restore")
        return report
    if isinstance(manifest, str):
        report.errors.append(manifest)
        return report
    files = 0
    for key, entry in (sorted(manifest.get("eurex", {}).items()) if to is not None else ()):
        path = dest / entry["archive"]
        if not check_file(path, entry, f"eurex {key}", report):
            continue
        try:
            contents = extract_archive(path, key)
        except BackupError as e:
            report.errors.append(f"eurex {key}: {e}")
            continue
        if set(contents) != set(entry.get("files", {})):
            report.errors.append(f"eurex {key}: the members of {path.name} differ from the manifest, not restored")
            continue
        for name, data in sorted(contents.items()):
            place(Path(to) / EUREX_DIR / key / name, data, entry["files"][name], f"eurex {key}/{name}", report)
            files += 1
    for rel, entry in (sorted(manifest.get("frozen", {}).items()) if to is not None else ()):
        src = dest / entry["copy"]
        if not check_file(src, entry, f"frozen {rel}", report):
            continue
        place(Path(to) / rel, src.read_bytes(), entry, f"frozen {rel}", report)
        files += 1
    if to is not None:
        files += restore_versioned("rolling", manifest, dest, Path(to), report)
    if worktree_to is not None:
        files += restore_versioned("worktree", manifest, dest, Path(worktree_to), report)
    bundle = manifest.get("bundle")
    if isinstance(bundle, dict):
        report.notes.append(f"{BUNDLE_NAME} is not unpacked here: `git clone {dest / bundle['path']} <folder>` (ops/README.md, section 9)")
    report.notes.append(f"{files} files in the manifest, {len(report.done)} written, the others already present with the same sha256")
    return report


def emit(title: str, report: Report) -> int:
    for line in report.done:
        print(f"{title}: {line}")
    for line in report.notes:
        print(f"{title}: {line}")
    for line in report.errors:
        print(f"{title}: ERROR {line}", file=sys.stderr)
    print(f"{title}: {'ok' if report.ok else f'FAILED ({len(report.errors)} error(s))'}")
    return 0 if report.ok else 1


def main(argv: Sequence[str] | None = None, *, raw: Path | None = None, repo: Path | None = None, environ: Mapping[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog="\n".join(__doc__.splitlines()[1:]))
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_ in (
        ("backup", "archive every complete Eurex date, copy the frozen and rolling raw files and the working-tree state, bundle the repository"),
        ("verify", "check the destination against its manifest"),
        ("restore", "rebuild the data/raw layout (--to) and the working-tree state (--worktree-to) from the destination"),
    ):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--dest", help=f"destination folder (default: ${BACKUP_DIR_ENV}); it must exist")
        if name == "verify":
            p.add_argument("--deep", action="store_true", help="also read every archive member, decompress every object and list the heads of the bundle")
        if name == "restore":
            p.add_argument("--to", help="folder that receives the data/raw layout (data/raw on a new machine)")
            p.add_argument("--worktree-to", help="folder that receives data/processed/, results/history/ and results/timeseries.csv (an empty folder; ops/README.md, section 9)")
    args = parser.parse_args(argv)
    if args.command == "restore" and not (args.to or args.worktree_to):
        parser.error("restore needs --to, --worktree-to or both")
    dest = Path(args.dest).expanduser() if args.dest else destination(environ)
    if dest is None:
        print(
            f"{args.command}: {BACKUP_DIR_ENV} is not set and no --dest given: nothing was written and nothing is copied off this machine. "
            "Set it to an existing folder on another disk or volume (ops/README.md, section 9).",
            file=sys.stderr,
        )
        return 1
    if args.command == "verify":
        return emit("verify", run_verify(dest, deep=args.deep))
    try:
        with runlock.hold(purpose=f"backup_raw.py {args.command}", environ=environ):
            if args.command == "backup":
                return emit("backup", run_backup(raw if raw is not None else DATA_RAW, dest, repo if repo is not None else ROOT))
            return emit("restore", run_restore(dest, Path(args.to) if args.to else None, Path(args.worktree_to) if args.worktree_to else None))
    except runlock.LockBusy as e:
        print(
            f"{args.command}: refused, the run lock results/{runlock.LOCK_NAME} is held by {e.holder.describe() if e.holder else 'a process that left no record'} "
            "(a refresh is running); nothing was written. Run this again when it has finished.",
            file=sys.stderr,
        )
        return runlock.BUSY_EXIT_CODE


if __name__ == "__main__":
    sys.exit(main())
