"""Allowlist of the site build: the only metrics paths the page renderer can read.

`site/allowlist.json` lists every metrics leaf the page may print, `{"<section>": ["<path>", ...]}`. `AllowlistedMetrics` hands the
renderer a pruned copy of each section with those leaves only, and the render fails (exit 2 of the build) rather than read anything else.

Path syntax: keys `[A-Za-z0-9_]+` separated by dots, `[i]` for a list index (negative counts from the end), `[*]` for every element
of a list. A path names a leaf. A container is refused, except an object whose values are all booleans, which is read whole
(`validation:checks`, so that a check added by a refresh is not filtered out).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from render_docs import ROOT, Metrics, ValueProblem
from site_guards import DENY_PATTERNS, deny_match

ALLOWLIST_FILE = ROOT / "site" / "allowlist.json"

KEY_RE = re.compile(r"[A-Za-z0-9_]+")
BRACKET_RE = re.compile(r"\[(?:(-?\d+)|(\*))\]")


def parse_allow_path(text: str) -> tuple[str | int | None, ...]:
    """A path as steps: a key is a `str`, an index an `int`, `[*]` is `None`. ValueError on any other syntax."""
    steps: list[str | int | None] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] == "[":
            m = BRACKET_RE.match(text, i)
            if not m:
                raise ValueError(f"bad bracket at position {i} of {text!r}: expected [int] or [*]")
            steps.append(None if m.group(2) else int(m.group(1)))
        else:
            if steps:
                if text[i] != ".":
                    raise ValueError(f"expected '.' or '[' at position {i} of {text!r}")
                i += 1
            m = KEY_RE.match(text, i)
            if not m:
                raise ValueError(f"expected a key [A-Za-z0-9_]+ at position {i} of {text!r}")
            steps.append(m.group())
        i = m.end()
    if not steps:
        raise ValueError(f"empty path {text!r}")
    return tuple(steps)


def _blank(doc: object) -> object:
    """The reduced copy of `doc` before any path is kept: an empty object, a list of as many None, or None for a leaf."""
    if isinstance(doc, dict):
        return {}
    if isinstance(doc, list):
        return [None] * len(doc)
    return None


def _keep(src: object, out: object, steps: Sequence[str | int | None], path: str) -> object:
    """`out`, the reduced copy of `src` (None while nothing of it is kept), with the leaves `steps` designate added."""
    if not steps:
        if isinstance(src, dict) and all(isinstance(v, bool) for v in src.values()):
            return dict(src)
        if isinstance(src, (dict, list)):
            raise ValueError(path)
        return src
    head, rest = steps[0], steps[1:]
    if isinstance(head, str):
        if not isinstance(src, dict) or head not in src:
            raise KeyError(path)
        out = {} if out is None else out
        out[head] = _keep(src[head], out.get(head), rest, path)
        return out
    if not isinstance(src, list) or (head is not None and not -len(src) <= head < len(src)):
        raise KeyError(path)
    out = [None] * len(src) if out is None else out
    for i in range(len(src)) if head is None else (head,):
        out[i] = _keep(src[i], out[i], rest, path)
    return out


def prune(doc: object, paths: Sequence[str]) -> object:
    """A new structure holding only the leaves of `doc` that `paths` list.

    Unlisted keys of an object are dropped; a list keeps its length and unlisted elements become None. KeyError(path) when a path
    does not resolve, ValueError(path) when it designates a container other than an object of booleans."""
    out = _blank(doc)
    for path in paths:
        out = _keep(doc, out, parse_allow_path(path), path)
    return out


def load_allowlist(path: Path = ALLOWLIST_FILE) -> dict[str, list[str]]:
    """The allowlist of `path`: metrics section (file name without `.json`) -> listed paths."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def allowlist_problems(allowlist: Mapping[str, Sequence[str]], deny: Sequence[str] = DENY_PATTERNS) -> list[str]:
    """Every listed path that a deny pattern covers, as "<section>:<path> (<pattern>)"; empty when the allowlist is clean."""
    problems = []
    for section, paths in allowlist.items():
        for path in paths:
            label = f"{section}:{path}"
            pattern = deny_match(label, deny)
            if pattern is not None:
                problems.append(f"{label} ({pattern})")
    return problems


class AllowlistedMetrics(Metrics):
    """Metrics whose sections are pruned to the allowlist before anyone reads them.

    A section not listed, a listed path that does not resolve and a listed container raise ValueProblem naming section and path.
    """

    def __init__(self, metrics_dir: Path, allowlist: Mapping[str, Sequence[str]]):
        super().__init__(metrics_dir)
        self.allowlist = {name: list(paths) for name, paths in allowlist.items()}
        self._pruned: dict[str, object] = {}

    def has_section(self, name: str) -> bool:
        return name in self.allowlist

    def section(self, name: str) -> object:
        if name not in self.allowlist:
            raise ValueProblem(f"section {name!r} is not in the site allowlist")
        if name not in self._pruned:
            paths = self.allowlist[name]
            for path in paths:
                try:
                    parse_allow_path(path)
                except ValueError as e:
                    raise ValueProblem(f"allowlisted key {name}:{path} is not a valid path ({e})") from e
            doc = super().section(name)
            try:
                self._pruned[name] = prune(doc, paths)
            except KeyError as e:
                raise ValueProblem(f"allowlisted key {name}:{e.args[0]} not found") from e
            except ValueError as e:
                raise ValueProblem(f"allowlisted key {name}:{e.args[0]} is a container") from e
            finally:
                self._cache.pop(name, None)  # only the pruned copy stays reachable
        return self._pruned[name]
