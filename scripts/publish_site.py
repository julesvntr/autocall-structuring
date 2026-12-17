"""Publish a built site/dist into a local clone of the public site repository, by whitelist.

Usage:
  uv run --frozen python scripts/publish_site.py --to CLONE --dry-run   # print the plan and the problems; write nothing
  uv run --frozen python scripts/publish_site.py --to CLONE             # print the plan, then apply it
  options: --dist DIR (default site/dist, the folder scripts/build_site.py writes)

CLONE is the root of a local clone of the public repository or, for an account site, its autocall/ subfolder. Only the paths of
build_site.PUBLISH_PATTERNS are ever copied into the clone, replaced there or deleted from it.

The plan prints one line per file: `+ path` (new in the clone), `~ path` (differs, replaced), `- path` (published path absent
from dist, deleted). Then the problems, each of which refuses the publication (exit 2, nothing written):

  - dist holds .draft, a file outside the whitelist, or an entry that is not a regular file;
  - CLONE is not a folder, lies inside the source repository, or is not the top of a git repository nor its autocall/ subfolder;
  - CLONE shares history with the source repository (same git directory, a root commit or any commit of the source);
  - the git user.email, or the effective author or committer e-mail, of CLONE does not end with @users.noreply.github.com;
  - CLONE holds a file outside the whitelist (a .DS_Store or ._ file included), a symlink, or another non-regular entry;
  - a file the plan deletes differs only by case from one it adds (on a case-insensitive disk the deletion would remove the copy).

A symlink is reported, never followed. The script never stages, commits or pushes: review the clone and do that by hand.

Exit codes: 0 published (or a clean dry run, or nothing to do); 2 a problem (every one is printed), an unreadable folder, or
a failure while applying, which leaves the clone partially applied: fix the cause and re-run (the plan is recomputed).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import build_site as bs

# The only address a published clone may commit with: GitHub's noreply form.
NOREPLY_SUFFIX = "@users.noreply.github.com"
# Subfolder of a clone that may receive the site instead of the clone's top.
SUBFOLDER = "autocall"
# `git var` resolves these as `git commit` does.
IDENTITIES = (("author", "GIT_AUTHOR_IDENT"), ("committer", "GIT_COMMITTER_IDENT"))
# `git var` fails on an identity without a name before it prints the e-mail, and an account with no full name (a CI runner)
# has none to fall back on. The check is on the e-mail alone, so this name is passed to the call when the environment sets none.
PLACEHOLDER_NAME = "unnamed"


class PartialApply(Exception):
    """apply_publish failed while writing: the clone holds part of the plan."""


@dataclass(frozen=True)
class PublishPlan:
    """What a publication would do, as '/'-separated paths relative to dist and to the clone, each list sorted.

    `add` is new in the clone, `change` differs from dist, `remove` is a published path of the clone that dist lacks.
    `problems` lists every reason to refuse; the three lists are empty when the dist or the clone could not be read.
    """

    add: list[str]
    change: list[str]
    remove: list[str]
    problems: list[str]


# Plan
def _git(path: Path, *args: str, stdin: str | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str] | None:
    """`git -C path <args>`, `stdin` fed to it, in `env` (default: this process's); None when git cannot be run at all."""
    try:
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, check=False, input=stdin, env=env)
    except OSError:
        return None


def _scan(folder: Path, *, skip_git: bool) -> tuple[list[str], dict[str, str]]:
    """The regular files under `folder` (relative '/'-separated paths, sorted) and the other entries that are not folders
    (relative path -> what it is). A symlink is reported and never entered. With `skip_git`, `.git` at the top is left out."""
    files: list[str] = []
    odd: dict[str, str] = {}
    pending = [folder]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                rel = Path(entry.path).relative_to(folder).as_posix()
                if skip_git and rel == ".git":
                    continue
                if entry.is_symlink():
                    odd[rel] = "a symlink"
                elif entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    files.append(rel)
                else:
                    odd[rel] = "not a regular file"
    return sorted(files), dict(sorted(odd.items()))


def _location_problems(clone: Path) -> list[str]:
    """Why `clone` cannot receive the site, checked before anything in it is read; empty when it can."""
    if not clone.is_dir():
        return [f"clone: {clone} is not a folder"]
    source = Path(bs.ROOT).resolve()
    if clone == source or source in clone.parents:
        return [f"clone: {clone} is inside the source repository {source}: the site is published from a separate clone, never from the source"]
    top = _git(clone, "rev-parse", "--show-toplevel")
    if top is None:
        return ["git not found: it cannot be run, so the clone cannot be checked"]
    if top.returncode != 0:
        return [f"clone: {clone} is not inside a git repository"]
    toplevel = Path(top.stdout.strip()).resolve()
    if clone not in (toplevel, toplevel / SUBFOLDER):
        return [f"clone: {clone} is neither the top of its git repository ({toplevel}) nor its {SUBFOLDER}/ subfolder"]
    return []


def _git_dir(path: Path) -> Path | None:
    """The common git directory of the repository holding `path` (shared by its worktrees), or None outside a repository."""
    done = _git(path, "rev-parse", "--git-common-dir")
    if done is None or done.returncode != 0 or not done.stdout.strip():
        return None
    return (path / done.stdout.strip()).resolve()


def _history_problems(clone: Path) -> list[str]:
    """Why `clone` shares history with the source repository bs.ROOT: the same git directory, a root commit of the source, or
    any commit of the clone that the source also holds (a shallow clone has no root commit but keeps the tip). The commit
    checks are skipped when the source is not a git repository or has no commit."""
    source = Path(bs.ROOT).resolve()
    problems = []
    common = _git_dir(clone)
    if common is not None and common == _git_dir(source):
        problems.append(f"clone: {clone} shares its git directory with the source repository ({common}), as a worktree of it does: its branches hold the private history")
    roots = _git(source, "rev-list", "--max-parents=0", "HEAD")
    if roots is not None and roots.returncode == 0:
        for sha in roots.stdout.split():
            found = _git(clone, "cat-file", "-e", f"{sha}^{{commit}}")
            if found is not None and found.returncode == 0:
                problems.append(f"clone: {clone} holds {sha[:12]}, a root commit of the source repository: it shares the private history (publish from a repository with a fresh history)")
                break
    if not any("root commit" in p for p in problems):
        shared = _shared_commit(clone, source)
        if shared is not None:
            problems.append(f"clone: shares commit {shared} with the source repository")
    return problems


def _shared_commit(clone: Path, source: Path) -> str | None:
    """The first commit reachable in `clone` that the source repository also holds, or None."""
    listed = _git(clone, "rev-list", "--all")
    if listed is None or listed.returncode != 0 or not listed.stdout.split():
        return None
    shas = listed.stdout.split()
    checked = _git(source, "cat-file", "--batch-check", stdin="\n".join(shas) + "\n")
    if checked is None or checked.returncode != 0:
        return None
    for sha, line in zip(shas, checked.stdout.splitlines(), strict=False):
        if not line.endswith(" missing"):
            return sha
    return None


def _email_problems(clone: Path) -> list[str]:
    done = _git(clone, "config", "user.email")
    email = done.stdout.strip() if done is not None and done.returncode == 0 else ""
    problems = []
    if not email.endswith(NOREPLY_SUFFIX):
        state = "is not a GitHub noreply address" if email else "is not set"
        problems.append(f"clone: git user.email {state}; it must end with {NOREPLY_SUFFIX} (set it in the clone) so that the first commit does not publish a personal address")
    for who, var in IDENTITIES:
        name_var = f"GIT_{who.upper()}_NAME"
        env = None if os.environ.get(name_var) else {**os.environ, name_var: PLACEHOLDER_NAME}
        done = _git(clone, "var", var, env=env)
        found = re.search(r"<([^<>]*)>", done.stdout) if done is not None and done.returncode == 0 else None
        effective = found.group(1).strip() if found else ""
        if effective.endswith(NOREPLY_SUFFIX) or (effective and effective == email):
            continue  # a noreply address passes; user.email itself is already reported above
        state = "is not a GitHub noreply address" if effective else "cannot be read"
        problems.append(f"clone: git {who} e-mail ({var}) {state}; it must end with {NOREPLY_SUFFIX} ({who}.email or GIT_{who.upper()}_EMAIL overrides user.email)")
    return problems


CASE_PROBLEM = "differs only by case from"


def _case_collisions(add: Sequence[str], remove: Sequence[str]) -> list[tuple[str, str]]:
    """(removed, added) for each path of `remove` equal under casefold() to a path of `add`: on APFS both name one file, and the
    deletion, which runs after the copies, would delete the copy."""
    added = {rel.casefold(): rel for rel in add}
    return [(rel, added[rel.casefold()]) for rel in remove if rel.casefold() in added]


def plan_publish(dist: Path, clone: Path) -> PublishPlan:
    """The plan to make the published paths of `clone` equal those of `dist`, and every problem that refuses it. Reads only."""
    dist, clone = Path(dist).resolve(), Path(clone).resolve()
    problems: list[str] = []

    dist_files: list[str] = []
    if dist.is_dir():
        dist_files, odd = _scan(dist, skip_git=False)
        problems += [f"dist: {rel} is {what}" for rel, what in odd.items()]
        for rel in dist_files:
            if rel == bs.DRAFT_MARKER:
                problems.append(f"dist: {rel} marks a draft build, which is never published")
            elif not bs.is_published(rel):
                problems.append(f"dist: {rel} is not a published path")
    else:
        problems.append(f"dist: {dist} is not a folder")

    clone_files: list[str] = []
    blocked = _location_problems(clone)
    problems += blocked
    if not blocked:
        problems += _history_problems(clone)
        problems += _email_problems(clone)
        clone_files, odd = _scan(clone, skip_git=True)
        problems += [f"clone: {rel} is {what}" for rel, what in odd.items()]
        problems += [f"clone: {rel} is not a published path: it would reach the public repository" for rel in clone_files if not bs.is_published(rel)]
    if blocked or not dist.is_dir():
        return PublishPlan([], [], [], problems)

    wanted = {rel for rel in dist_files if bs.is_published(rel)}
    present = {rel for rel in clone_files if bs.is_published(rel)}
    add = sorted(wanted - present)
    change = sorted(rel for rel in wanted & present if (dist / rel).read_bytes() != (clone / rel).read_bytes())
    remove = sorted(present - wanted)
    problems += [f"clone: {rel} is a folder, not a file" for rel in add if (clone / rel).is_dir()]
    problems += [f"clone: {removed} {CASE_PROBLEM} {added}, which dist adds: on a case-insensitive disk deleting it would delete the copy (rename or delete it in the clone by hand)" for removed, added in _case_collisions(add, remove)]
    return PublishPlan(add, change, remove, problems)


# Application
def _no_symlink(root: Path, rel: str) -> None:
    """ValueError when `root/rel`, or a folder on the way to it, is a symlink: a write would leave `root`."""
    path = root
    for part in rel.split("/"):
        path = path / part
        if path.is_symlink():
            raise ValueError(f"{rel}: {path} is a symlink, nothing written")


def apply_publish(plan: PublishPlan, dist: Path, clone: Path) -> None:
    """Copy the `add` and `change` files of `dist` into `clone`, then delete the `remove` files and the folders they leave empty.

    ValueError, with nothing written, when `plan.problems` is not empty, a path is outside the whitelist, a deletion collides by
    case with a copy, or a path goes through a symlink. PartialApply when a write or deletion fails; a new plan completes it."""
    if plan.problems:
        raise ValueError("publication refused:\n" + "\n".join(f"  {p}" for p in plan.problems))
    dist, clone = Path(dist).resolve(), Path(clone).resolve()
    copies = [*plan.add, *plan.change]
    outside = [rel for rel in (*copies, *plan.remove) if not bs.is_published(rel)]
    if outside:
        raise ValueError(f"not on the whitelist, nothing written: {', '.join(outside)}")
    collisions = _case_collisions(plan.add, plan.remove)
    if collisions:
        raise ValueError("nothing written: " + ", ".join(f"{removed} {CASE_PROBLEM} {added}" for removed, added in collisions))
    for rel in copies:
        _no_symlink(dist, rel)
        _no_symlink(clone, rel)
    for rel in plan.remove:
        _no_symlink(clone, rel)

    try:
        for rel in copies:
            target = clone / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dist / rel, target)
        for rel in plan.remove:
            (clone / rel).unlink(missing_ok=True)
            for parent in Path(rel).parents:
                if parent == Path("."):
                    break
                try:
                    (clone / parent).rmdir()
                except OSError:
                    break
    except OSError as e:
        raise PartialApply(str(e)) from e


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--to", type=Path, required=True, metavar="CLONE", help="local clone of the public site repository (its root, or its autocall/ subfolder)")
    parser.add_argument("--dist", type=Path, default=bs.DIST, help="built site (default: site/dist)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and the problems, write nothing")
    args = parser.parse_args(argv)
    try:
        plan = plan_publish(args.dist, args.to)
        for sign, paths in (("+", plan.add), ("~", plan.change), ("-", plan.remove)):
            for rel in paths:
                print(f"{sign} {rel}")
        if plan.problems:
            sys.stdout.flush()
            print(f"publish_site: {len(plan.problems)} problem(s), nothing written", file=sys.stderr)
            for problem in plan.problems:
                print(f"  {problem}", file=sys.stderr)
            return 2
        if not (plan.add or plan.change or plan.remove):
            print(f"up to date: {args.to}")
        elif args.dry_run:
            print("dry run: nothing written")
        else:
            apply_publish(plan, args.dist, args.to)
            print(f"published into {args.to}: {len(plan.add)} added, {len(plan.change)} changed, {len(plan.remove)} removed; nothing is staged, review it with git status")
    except PartialApply as e:
        sys.stdout.flush()
        print(f"publish_site: partially applied; re-run after fixing: {e}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as e:
        sys.stdout.flush()
        print(f"publish_site: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
