"""Repository paths and the measured-results store.

Every number quoted in the README or the note comes from a file written by
`save_metrics`: one JSON file per section, so scripts never overwrite each other.
Each file gets a `provenance` block: UTC time, git commit, whether the code
differs from it (`code_dirty`, over CODE_PATHS only), sha256 of uv.lock, library
versions and optional input fingerprints. Without git the git fields are null.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
# AUTOCALL_RESULTS_DIR redirects every results path (default: results/).
RESULTS = Path(os.environ["AUTOCALL_RESULTS_DIR"]).resolve() if os.environ.get("AUTOCALL_RESULTS_DIR") else ROOT / "results"
METRICS = RESULTS / "metrics"
FIGURES = RESULTS / "figures"

PROVENANCE_KEY = "provenance"
# What `code_dirty` looks at; data/ and results/ change on every refresh and are left out.
CODE_PATHS = ("src", "scripts", "app", "pyproject.toml", "uv.lock")
PROVENANCE_PACKAGES = ("numpy", "scipy", "torch")  # versions read from metadata, torch is not imported
GIT_TIMEOUT_S = 10.0


def _git(args: list[str], root: Path) -> str | None:
    """stdout of `git --no-optional-locks <args>` run in `root`; None when git is missing, fails or times out."""
    try:
        proc = subprocess.run(
            ["git", "--no-optional-locks", *args], cwd=root, capture_output=True, text=True, timeout=GIT_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def code_state(root: Path | str = ROOT) -> dict[str, str | bool | None]:
    """HEAD commit and `code_dirty` (any change under CODE_PATHS, untracked included); both None when git cannot tell."""
    root = Path(root)
    top = _git(["rev-parse", "--show-toplevel"], root)
    if top is None or Path(top.strip()).resolve() != root.resolve():
        return {"git_commit": None, "code_dirty": None}
    commit = _git(["rev-parse", "--verify", "HEAD"], root)
    if commit is None or not commit.strip():
        return {"git_commit": None, "code_dirty": None}
    status = _git(["status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS], root)
    return {"git_commit": commit.strip(), "code_dirty": None if status is None else bool(status.strip())}


def file_sha256(path: Path | str) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


@functools.lru_cache(maxsize=1)
def library_versions() -> dict[str, str | None]:
    """Python and PROVENANCE_PACKAGES versions (None for a package that is not installed)."""
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in PROVENANCE_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def provenance(inputs: Mapping[str, str] | None = None, root: Path | str = ROOT) -> dict:
    return {
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        **code_state(root),
        "uv_lock_sha256": file_sha256(Path(root) / "uv.lock"),
        "versions": dict(library_versions()),
        "inputs": {str(k): str(v) for k, v in (inputs or {}).items()},
    }


def save_metrics(section: str, data: dict, *, inputs: Mapping[str, str] | None = None) -> Path:
    """Write results/metrics/<section>.json atomically, with a `provenance` block (replacing one already in `data`).
    `inputs`: fingerprints of what the numbers were computed from, kept under provenance.inputs.
    """
    METRICS.mkdir(parents=True, exist_ok=True)
    path = METRICS / f"{section}.json"
    tmp = path.with_suffix(".json.tmp")
    record = {**data, PROVENANCE_KEY: provenance(inputs)}
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True, default=float) + "\n")
    tmp.replace(path)
    return path


def load_metrics(section: str) -> dict:
    return json.loads((METRICS / f"{section}.json").read_text())


def figure_path(name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    return FIGURES / name
