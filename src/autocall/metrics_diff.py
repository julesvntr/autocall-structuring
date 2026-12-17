"""Leaf-by-leaf diff of the numeric leaves of two metrics folders (or two metrics files).

Leaves are addressed by path (`mc.coupon_solved`, `grid[3].coupon`); a numeric leaf that became a string, bool, null
or empty container is `type_changed`. The `provenance` block and keys matching DURATION_KEY_RE (wall times, throughputs)
are left out: they change between runs on the same code and data.

With a standard error in the same dict, z = (b - a) / sqrt(se_a^2 + se_b^2), understated for runs sharing their seeds.
Equality is exact unless `rel_tol` or `abs_tol` is given (math.isclose).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TypeGuard

from autocall.results import PROVENANCE_KEY

DURATION_KEY_RE = re.compile(
    r"(?:^|_)(?:runtime|runtimes|seconds|wall|elapsed|eval_time|load_average|loadavg|speedup|per_second)(?:_|$)"
    r"|^timings?(?:_seconds)?$"  # blocks of wall times; not redemption_timing, timing_point
    r"|^(?=.*(?:^|_)(?:time|wall|cpu|mps|gpu)(?:_|$)).*_m?s$"  # unit-suffixed durations: wall_time_s, nn_single_cpu_s; not gamma_s
    r"|^time_ratio",  # ratios of two wall times (time_ratio_vs_one_worker)
    re.IGNORECASE,
)
UNIT_SUFFIXES = ("bp", "pct_points", "vol_points", "pct", "eur", "pts", "points")
VALUE_KEYS = ("value", "price", "coupon", "mean", "estimate", "difference", "eur", "error")  # error in a plain `stderr` sibling
# Bases `<base>_<unit>` whose error may sit in a unit-only sibling (`stderr_bp`, `paired_se_bp`).
UNIT_VALUE_BASES = (*VALUE_KEYS, "delta_vs_base")
TOP_CHANGES_KEPT = 200  # changes.json keeps this many changes, largest |z| then |relative| first

Path_ = tuple  # a leaf path: dict keys (str) and list indexes (int)


def excluded_key(key: str) -> bool:
    return bool(DURATION_KEY_RE.search(key))


def is_number(x: object) -> TypeGuard[int | float]:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def render_path(path: Sequence) -> str:
    out = ""
    for part in path:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out


def stderr_candidates(key: str) -> list[str]:
    """Sibling keys that may hold the standard error of `key`, most specific first."""
    out = [f"{key}_stderr", f"{key}_se", f"{key}_stderr_paired", f"{key}_paired_stderr"]
    for unit in UNIT_SUFFIXES:
        if key.endswith("_" + unit):
            base = key[: -len(unit) - 1]
            out += [f"{base}_stderr_{unit}", f"{base}_se_{unit}", f"{base}_paired_se_{unit}", f"{base}_paired_stderr_{unit}"]
            if base in UNIT_VALUE_BASES:  # a difference to a base on common random numbers: its paired error first
                plain, paired = [f"stderr_{unit}", f"se_{unit}"], [f"paired_se_{unit}", f"paired_stderr_{unit}"]
                out += paired + plain if base in ("delta_vs_base", "difference") else plain + paired
    if key in VALUE_KEYS:
        out += ["stderr", "se", "paired_stderr", "paired_se"]
    return out


def sibling_stderr(parent: Mapping, key: str) -> float | None:
    for name in stderr_candidates(key):
        value = parent.get(name)
        if is_number(value) and math.isfinite(value) and value >= 0:
            return float(value)
    return None


@dataclass(frozen=True)
class Leaf:
    value: float
    stderr: float | None = None


def leaves(data: object, *, skip_provenance: bool = True) -> tuple[dict[Path_, Leaf], dict[Path_, object], int]:
    """(numeric leaves, non-numeric leaves incl. empty containers, count of numeric leaves excluded by DURATION_KEY_RE)."""
    numeric: dict[Path_, Leaf] = {}
    other: dict[Path_, object] = {}
    excluded = 0

    def walk(node: object, path: Path_, parent: Mapping | None, key: str | None) -> None:
        nonlocal excluded
        if isinstance(node, Mapping):
            if not node:
                other[path] = {}
            for k, v in node.items():
                k = str(k)
                if skip_provenance and not path and k == PROVENANCE_KEY:
                    continue
                if excluded_key(k):
                    excluded += sum(1 for _ in _numbers(v))
                    continue
                walk(v, path + (k,), node, k)
        elif isinstance(node, list):
            if not node:
                other[path] = []
            for i, v in enumerate(node):
                walk(v, path + (i,), None, None)
        elif is_number(node):
            se = sibling_stderr(parent, key) if parent is not None and key is not None else None
            numeric[path] = Leaf(node, se)  # type: ignore[arg-type]
        else:
            other[path] = node

    walk(data, (), None, None)
    return numeric, other, excluded


def _numbers(node: object) -> Iterator[object]:
    if isinstance(node, Mapping):
        for v in node.values():
            yield from _numbers(v)
    elif isinstance(node, list):
        for v in node:
            yield from _numbers(v)
    elif is_number(node):
        yield node


@dataclass(frozen=True)
class LeafChange:
    file: str
    path: str
    a: float
    b: float
    delta: float
    relative: float | None  # (b - a) / |a|, None when a is 0 or a side is not finite
    stderr_a: float | None
    stderr_b: float | None
    z: float | None


@dataclass(frozen=True)
class TypeChange:
    file: str
    path: str
    a: object
    b: object


@dataclass
class MetricsDiff:
    a: str
    b: str
    rel_tol: float = 0.0
    abs_tol: float = 0.0
    changed: list[LeafChange] = field(default_factory=list)
    type_changed: list[TypeChange] = field(default_factory=list)
    added: dict[str, dict[str, list[str]]] = field(default_factory=dict)  # file -> parent path -> leaf names, only in B
    removed: dict[str, dict[str, list[str]]] = field(default_factory=dict)  # file -> parent path -> leaf names, only in A
    files_added: list[str] = field(default_factory=list)
    files_removed: list[str] = field(default_factory=list)
    unreadable: dict[str, str] = field(default_factory=dict)  # file -> error (either side)
    n_compared: int = 0
    n_excluded: int = 0

    @property
    def n_added(self) -> int:
        return sum(len(v) for groups in self.added.values() for v in groups.values())

    @property
    def n_removed(self) -> int:
        return sum(len(v) for groups in self.removed.values() for v in groups.values())

    @property
    def n_changes(self) -> int:
        return (
            len(self.changed) + len(self.type_changed) + self.n_added + self.n_removed + len(self.files_added) + len(self.files_removed) + len(self.unreadable)
        )

    @property
    def n_significant(self) -> int:
        return sum(1 for c in self.changed if c.z is not None and abs(c.z) > 2.0)

    def ranked(self) -> list[LeafChange]:
        """Changed leaves, largest |z| first, then the ones without z by largest |relative| (then |delta|)."""

        def rank(c: LeafChange) -> tuple:
            z = abs(c.z) if c.z is not None and math.isfinite(c.z) else -1.0
            rel = abs(c.relative) if c.relative is not None and math.isfinite(c.relative) else -1.0
            return (-z, -rel, -abs(c.delta) if math.isfinite(c.delta) else 0.0, c.file, c.path)

        return sorted(self.changed, key=rank)

    def per_file(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for c in self.changed:
            f = out.setdefault(c.file, {"changed": 0, "with_stderr": 0, "abs_z_above_2": 0, "max_abs_z": None})
            f["changed"] += 1
            if c.z is not None and math.isfinite(c.z):
                f["with_stderr"] += 1
                f["abs_z_above_2"] += int(abs(c.z) > 2.0)
                f["max_abs_z"] = abs(c.z) if f["max_abs_z"] is None else max(f["max_abs_z"], abs(c.z))
        return out

    def summary(self) -> dict:
        return {
            "n_changes": self.n_changes,
            "n_changed": len(self.changed),
            "n_type_changed": len(self.type_changed),
            "n_added": self.n_added,
            "n_removed": self.n_removed,
            "n_files_added": len(self.files_added),
            "n_files_removed": len(self.files_removed),
            "n_unreadable": len(self.unreadable),
            "n_compared": self.n_compared,
            "n_excluded_duration_leaves": self.n_excluded,
            "n_abs_z_above_2": self.n_significant,
        }

    def to_dict(self, top: int | None = None) -> dict:
        """JSON-ready; `top` keeps that many changes (ranked), None keeps them all."""
        ranked = self.ranked()
        kept = ranked if top is None else ranked[:top]
        return {
            "a": self.a,
            "b": self.b,
            "tolerance": {"rel": self.rel_tol, "abs": self.abs_tol},
            "excluded": {"provenance_block": PROVENANCE_KEY, "duration_key_regex": DURATION_KEY_RE.pattern},
            "summary": self.summary(),
            "per_file": self.per_file(),
            "changed": [_jsonable(asdict(c)) for c in kept],
            "changed_truncated": len(kept) < len(ranked),
            "type_changed": [_jsonable(asdict(t)) for t in self.type_changed],
            "added": self.added,
            "removed": self.removed,
            "files_added": self.files_added,
            "files_removed": self.files_removed,
            "unreadable": self.unreadable,
        }


def _jsonable(x: object) -> object:
    """NaN and infinities as strings (strict JSON)."""
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_jsonable(v) for v in x]
    return x


def _equal(a: float, b: float, rel_tol: float, abs_tol: float) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if rel_tol == 0.0 and abs_tol == 0.0:
        return a == b
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


def _group(paths: list[Path_]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for p in sorted(paths, key=lambda q: tuple((0, x) if isinstance(x, int) else (1, x) for x in q)):
        parent, leaf = render_path(p[:-1]) or "(top level)", p[-1]
        groups.setdefault(parent, []).append(f"[{leaf}]" if isinstance(leaf, int) else str(leaf))
    return groups


def diff_trees(a: object, b: object, name: str, result: MetricsDiff) -> None:
    num_a, other_a, ex_a = leaves(a)
    num_b, other_b, ex_b = leaves(b)
    result.n_excluded += ex_a + ex_b
    added, removed = [], []
    for path, la in num_a.items():
        lb = num_b.get(path)
        if lb is None:
            if path in other_b:
                result.type_changed.append(TypeChange(name, render_path(path), la.value, other_b[path]))
            else:
                removed.append(path)
            continue
        result.n_compared += 1
        x, y = float(la.value), float(lb.value)
        if _equal(x, y, result.rel_tol, result.abs_tol):
            continue
        delta = y - x
        rel = delta / abs(x) if x != 0 and math.isfinite(x) and math.isfinite(y) else None
        ses = [s for s in (la.stderr, lb.stderr) if s is not None]
        se = math.sqrt(sum(s * s for s in ses)) if ses else None
        z = delta / se if se and math.isfinite(delta) else None
        result.changed.append(LeafChange(name, render_path(path), x, y, delta, rel, la.stderr, lb.stderr, z))
    for path, lb in num_b.items():
        if path in num_a:
            continue
        if path in other_a:
            result.type_changed.append(TypeChange(name, render_path(path), other_a[path], lb.value))
        else:
            added.append(path)
    if added:
        result.added[name] = _group(added)
    if removed:
        result.removed[name] = _group(removed)


def metrics_dir(path: Path | str) -> Path:
    """The folder itself, or its `metrics/` subfolder when there is one."""
    path = Path(path)
    return path / "metrics" if (path / "metrics").is_dir() else path


def _read(path: Path) -> object:
    return json.loads(path.read_text())


def diff_files(a: Path | str, b: Path | str, *, rel_tol: float = 0.0, abs_tol: float = 0.0) -> MetricsDiff:
    a, b = Path(a), Path(b)
    result = MetricsDiff(str(a), str(b), rel_tol, abs_tol)
    trees = []
    for side in (a, b):
        try:
            trees.append(_read(side))
        except (OSError, ValueError) as e:
            result.unreadable[str(side)] = f"{type(e).__name__}: {e}"
    if len(trees) == 2:
        diff_trees(trees[0], trees[1], b.name if a.name == b.name else f"{a.name} vs {b.name}", result)
    return result


def diff_folders(
    a: Path | str, b: Path | str, *, rel_tol: float = 0.0, abs_tol: float = 0.0, files: Sequence[str] | None = None
) -> MetricsDiff:
    """Diff of every `*.json` of two metrics folders, or of the named `files` only.
    A file on one side only goes to files_added / files_removed, its leaves are not compared."""
    da, db = metrics_dir(a), metrics_dir(b)
    result = MetricsDiff(str(da), str(db), rel_tol, abs_tol)
    for side in (da, db):
        if not side.is_dir():
            result.unreadable[str(side)] = "not a folder"
    if result.unreadable:
        return result
    names_a = {p.name for p in da.glob("*.json")}
    names_b = {p.name for p in db.glob("*.json")}
    if files is not None:
        wanted = set(files)
        names_a, names_b = names_a & wanted, names_b & wanted
    result.files_removed = sorted(names_a - names_b)
    result.files_added = sorted(names_b - names_a)
    for name in sorted(names_a & names_b):
        try:
            ta, tb = _read(da / name), _read(db / name)
        except (OSError, ValueError) as e:
            result.unreadable[name] = f"{type(e).__name__}: {e}"
            continue
        diff_trees(ta, tb, name, result)
    return result


def format_report(d: MetricsDiff, max_lines: int = 40) -> str:
    s = d.summary()
    lines = [
        f"A: {d.a}",
        f"B: {d.b}",
        (
            f"{s['n_changes']} change(s): {s['n_changed']} numeric leaves changed ({s['n_abs_z_above_2']} with |z| > 2), "
            f"{s['n_type_changed']} type change(s), +{s['n_added']} / -{s['n_removed']} leaves, "
            f"+{s['n_files_added']} / -{s['n_files_removed']} files, {s['n_unreadable']} unreadable; "
            f"{s['n_compared']} leaves compared, {s['n_excluded_duration_leaves']} duration leaves left out"
        ),
    ]
    for name, err in d.unreadable.items():
        lines.append(f"  unreadable {name}: {err}")
    for name in d.files_removed:
        lines.append(f"  file only in A: {name}")
    for name in d.files_added:
        lines.append(f"  file only in B: {name}")
    ranked = d.ranked()
    if ranked:
        lines.append(f"changed (largest |z| first, then |relative|; {min(len(ranked), max_lines)} of {len(ranked)}):")
        for c in ranked[:max_lines]:
            z = f"  z {c.z:+.2f}" if c.z is not None else ""
            rel = f" ({100 * c.relative:+.4g}%)" if c.relative is not None else ""
            lines.append(f"  {c.file}:{c.path}: {c.a!r} -> {c.b!r}, delta {c.delta:+.6g}{rel}{z}")
    for t in d.type_changed[:max_lines]:
        lines.append(f"  type change {t.file}:{t.path}: {t.a!r} -> {t.b!r}")
    for title, groups in (("only in B (added)", d.added), ("only in A (removed)", d.removed)):
        for name, by_parent in groups.items():
            for parent, keys in list(by_parent.items())[:max_lines]:
                shown = ", ".join(keys[:8]) + (f", ... ({len(keys)} leaves)" if len(keys) > 8 else "")
                lines.append(f"  {title} {name}:{parent}: {shown}")
    return "\n".join(lines)
