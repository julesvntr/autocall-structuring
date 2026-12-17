"""Tests of publication by whitelist (scripts/publish_site.py): a built dist is copied into a local clone of the public repository.

Dists and clones are built in `tmp_path` (a real `git init`, a local user.email, no remote, no network). The global and system
git configuration and the GIT_*/EMAIL identity variables are kept out of every test (`_isolated_git`). The publication never
stages, commits or pushes.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_site as bs  # noqa: E402
import publish_site as ps  # noqa: E402

NOREPLY = "123+x@users.noreply.github.com"
# A minimal dist that holds exactly one file per kind the whitelist knows.
DIST_FILES = {
    "index.html": b"<!doctype html><title>page</title>\n",
    "README.md": b"# readme\n",
    ".nojekyll": b"",
    "og.png": b"\x89PNG\r\n\x1a\n",
    "assets/site.css": b"body{margin:0}\n",
    "assets/favicon.svg": b"<svg xmlns='http://www.w3.org/2000/svg'/>\n",
    "assets/fonts/Inter-Regular.woff2": b"wOF2 regular",
    "assets/fonts/OFL.txt": b"licence\n",
}


def git(repo: Path, *args: str) -> str:
    """The trimmed standard output of `git -C repo <args>`; a failing command fails the test."""
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def write(folder: Path, rel: str, data: bytes = b"x") -> Path:
    path = folder / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.fixture(autouse=True)
def _isolated_git(monkeypatch):
    """Only the configuration of the repositories made here counts: no global or system file, no identity from the environment."""
    for var in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL", "EMAIL", "GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


@pytest.fixture
def dist(tmp_path):
    folder = tmp_path / "dist"
    for rel, data in DIST_FILES.items():
        write(folder, rel, data)
    return folder


@pytest.fixture
def clone(tmp_path):
    folder = tmp_path / "clone"
    folder.mkdir()
    git(folder, "init")
    git(folder, "config", "user.email", NOREPLY)
    return folder


def tree(folder: Path) -> dict[str, bytes]:
    """Every regular file under `folder` outside .git (relative path -> bytes)."""
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file() and ".git" not in p.relative_to(folder).parts}


@pytest.mark.parametrize(
    ("rel", "published"),
    [
        ("index.html", True),
        (".nojekyll", True),
        ("assets/fonts/Inter-Regular.woff2", True),
        ("assets/fonts/OFL.txt", True),
        ("assets/fonts/x/y.woff2", False),
        ("assets/x/Inter-Regular.woff2", False),
        ("sub/index.html", False),
        ("assets/site.css/extra", False),
        ("assets/site.js", False),
        ("../index.html", False),
        ("/index.html", False),
        (".DS_Store", False),
        ("assets/fonts/._Inter-Regular.woff2", False),
        ("assets/fonts/.x.woff2", False),
        ("._index.html", False),
    ],
)
def test_is_published_matches_segment_by_segment(rel, published):
    assert bs.is_published(rel) is published


# The plan and its application
def test_publish_copies_whitelisted_files_and_never_commits(dist, clone):
    plan = ps.plan_publish(dist, clone)
    assert plan.problems == [] and "index.html" in plan.add
    ps.apply_publish(plan, dist, clone)
    assert (clone / "index.html").read_bytes() == (dist / "index.html").read_bytes()
    assert git(clone, "rev-list", "--all") == ""


@pytest.mark.parametrize("bad", [".draft", "debug.log", "assets/notes.txt", "assets/site.js"])
def test_publish_refuses_drafts_and_unknown_files(dist, clone, bad):
    (dist / bad).parent.mkdir(parents=True, exist_ok=True)
    (dist / bad).write_text("x")
    assert ps.plan_publish(dist, clone).problems


def test_publish_refuses_a_clone_without_noreply_email(dist, clone):
    git(clone, "config", "user.email", "someone@example.com")
    assert any("noreply" in p for p in ps.plan_publish(dist, clone).problems)


@pytest.mark.parametrize("key, who", [("author.email", "author"), ("committer.email", "committer")])
def test_publish_refuses_a_personal_author_or_committer_email_that_overrides_user_email(dist, clone, key, who):
    git(clone, "config", key, "someone@example.com")
    problems = ps.plan_publish(dist, clone).problems
    assert len(problems) == 1 and f"git {who} e-mail" in problems[0] and "noreply" in problems[0]


def test_publish_reads_the_identity_from_the_environment_too(dist, clone, monkeypatch):
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "someone@example.com")
    assert any("git committer e-mail" in p for p in ps.plan_publish(dist, clone).problems)


def test_publish_reads_the_email_of_an_account_that_has_no_name(dist, clone):
    git(clone, "config", "user.name", "")  # as on a CI runner, whose account has no full name: git has no name to use
    assert subprocess.run(["git", "-C", str(clone), "var", "GIT_AUTHOR_IDENT"], capture_output=True, check=False).returncode != 0
    assert ps.plan_publish(dist, clone).problems == []
    git(clone, "config", "author.email", "someone@example.com")
    problems = ps.plan_publish(dist, clone).problems
    assert len(problems) == 1 and "git author e-mail" in problems[0] and "is not a GitHub noreply address" in problems[0]


@pytest.mark.parametrize("where", ["dist", "clone"])
def test_publish_refuses_an_appledouble_file(dist, clone, where):
    write(dist if where == "dist" else clone, "assets/fonts/._Inter-Regular.woff2", b"\x00\x05\x16\x07")
    problems = ps.plan_publish(dist, clone).problems
    assert any(p.startswith(f"{where}: assets/fonts/._Inter-Regular.woff2 is not a published path") for p in problems)


def test_publish_refuses_a_removal_that_differs_only_by_case_from_an_addition(dist, clone):
    write(clone, "assets/fonts/inter-regular.woff2", b"old")
    plan = ps.plan_publish(dist, clone)
    assert any("differs only by case" in p and "assets/fonts/inter-regular.woff2" in p for p in plan.problems)
    with pytest.raises(ValueError, match="differs only by case"):
        ps.apply_publish(plan, dist, clone)
    hand_made = ps.PublishPlan(add=["assets/fonts/Inter-Regular.woff2"], change=[], remove=["assets/fonts/inter-regular.woff2"], problems=[])
    with pytest.raises(ValueError, match="differs only by case"):
        ps.apply_publish(hand_made, dist, clone)
    assert (clone / "assets" / "fonts" / "inter-regular.woff2").read_bytes() == b"old"


def test_publish_refuses_a_ds_store_in_the_clone(dist, clone):
    (clone / ".DS_Store").write_bytes(b"\0")
    assert any(".DS_Store" in p for p in ps.plan_publish(dist, clone).problems)


def test_publish_into_a_subfolder_reads_git_at_the_top(dist, clone):
    sub = clone / "autocall"
    sub.mkdir()
    plan = ps.plan_publish(dist, sub)
    assert plan.problems == [] and "index.html" in plan.add


def test_source_never_commits_or_pushes():
    src = (ROOT / "scripts" / "publish_site.py").read_text(encoding="utf-8")
    assert not re.search(r"""["'](commit|push|add)["']""", src)


def test_a_draft_is_named_as_a_draft(dist, clone):
    write(dist, ".draft", b"")
    problems = ps.plan_publish(dist, clone).problems
    assert len(problems) == 1 and "draft build" in problems[0]


def test_the_plan_sorts_files_into_add_change_and_remove(dist, clone):
    write(clone, "index.html", b"old page")
    write(clone, "README.md", DIST_FILES["README.md"])
    write(clone, "assets/fonts/Old.woff2")
    plan = ps.plan_publish(dist, clone)
    assert plan.problems == []
    assert plan.change == ["index.html"]
    assert plan.remove == ["assets/fonts/Old.woff2"]
    assert plan.add == sorted(set(DIST_FILES) - {"index.html", "README.md"})


def test_apply_copies_changes_and_removes_byte_for_byte_and_is_then_idempotent(dist, clone):
    write(clone, "index.html", b"old page")
    write(clone, "assets/fonts/Old.woff2")
    ps.apply_publish(ps.plan_publish(dist, clone), dist, clone)
    assert tree(clone) == DIST_FILES
    assert ps.plan_publish(dist, clone) == ps.PublishPlan(add=[], change=[], remove=[], problems=[])


def test_apply_stages_nothing(dist, clone):
    ps.apply_publish(ps.plan_publish(dist, clone), dist, clone)
    assert git(clone, "ls-files") == "" and git(clone, "status", "--porcelain", "--untracked-files=no") == ""


def test_apply_prunes_the_folders_a_removal_empties_but_nothing_else(dist, clone):
    write(clone, "assets/fonts/Old.woff2")
    (clone / "empty").mkdir()
    ps.apply_publish(ps.plan_publish(dist, clone), dist, clone)
    assert not (clone / "assets" / "fonts" / "Old.woff2").exists()
    assert (clone / "empty").is_dir()

    for rel in ("assets/fonts/Inter-Regular.woff2", "assets/fonts/OFL.txt", "assets/site.css", "assets/favicon.svg"):
        (dist / rel).unlink()
    ps.apply_publish(ps.plan_publish(dist, clone), dist, clone)
    assert not (clone / "assets").exists()
    assert (clone / "index.html").is_file() and (clone / "empty").is_dir()


def test_apply_refuses_a_plan_with_problems_and_writes_nothing(dist, clone):
    write(clone, ".DS_Store")
    plan = ps.plan_publish(dist, clone)
    with pytest.raises(ValueError, match=r"\.DS_Store"):
        ps.apply_publish(plan, dist, clone)
    assert tree(clone) == {".DS_Store": b"x"}


@pytest.mark.parametrize("rel", [".git/config", "notes.txt", "../outside.html", "/etc/hosts", "assets/fonts/x/y.woff2"])
def test_apply_refuses_a_path_outside_the_whitelist(dist, clone, tmp_path, rel):
    write(clone, "notes.txt", b"mine")
    (tmp_path / "outside.html").write_bytes(b"mine")
    before = (clone / ".git" / "config").read_bytes()
    plan = ps.PublishPlan(add=[], change=[], remove=[rel], problems=[])
    with pytest.raises(ValueError, match="whitelist"):
        ps.apply_publish(plan, dist, clone)
    assert (clone / ".git" / "config").read_bytes() == before
    assert (clone / "notes.txt").read_bytes() == b"mine" and (tmp_path / "outside.html").read_bytes() == b"mine"


def test_apply_deletes_only_the_files_the_plan_names(dist, clone):
    write(clone, "README.md", b"kept")
    write(clone, "assets/fonts/Old.woff2")
    ps.apply_publish(ps.PublishPlan(add=[], change=[], remove=["assets/fonts/Old.woff2"], problems=[]), dist, clone)
    assert tree(clone) == {"README.md": b"kept"}


def test_apply_does_not_write_through_a_symlink(dist, clone, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (clone / "assets").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        ps.apply_publish(ps.PublishPlan(add=["assets/site.css"], change=[], remove=[], problems=[]), dist, clone)
    assert list(outside.iterdir()) == []


def test_publish_refuses_a_folder_that_is_not_a_git_repository(dist, tmp_path, monkeypatch):
    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    problems = ps.plan_publish(dist, plain).problems
    assert any("not inside a git repository" in p for p in problems)


def test_publish_refuses_a_missing_clone_and_a_missing_dist(dist, clone, tmp_path):
    assert any("not a folder" in p for p in ps.plan_publish(dist, tmp_path / "nowhere").problems)
    assert any("not a folder" in p for p in ps.plan_publish(tmp_path / "nowhere", clone).problems)


def test_publish_refuses_a_missing_git_binary_without_a_trace(dist, clone, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "no-bin"))
    problems = ps.plan_publish(dist, clone).problems
    assert any("git" in p and "not found" in p for p in problems)


def test_publish_refuses_a_folder_that_is_neither_the_top_nor_its_autocall_subfolder(dist, clone):
    (clone / "elsewhere").mkdir()
    assert any("autocall" in p for p in ps.plan_publish(dist, clone / "elsewhere").problems)


def test_publish_refuses_a_clone_inside_the_source_repository(dist, clone, monkeypatch):
    monkeypatch.setattr(bs, "ROOT", clone.parent)
    assert any("source repository" in p for p in ps.plan_publish(dist, clone).problems)


# A clone that shares the history of the source repository
@pytest.fixture
def source(tmp_path, monkeypatch):
    """A scratch private repository with one commit, standing for the source repository (bs.ROOT)."""
    folder = tmp_path / "source"
    folder.mkdir()
    git(folder, "init", "-q")
    git(folder, "config", "user.email", NOREPLY)
    git(folder, "config", "user.name", "Test")
    write(folder, "NOTES.md", b"private notes")
    git(folder, "add", "NOTES.md")
    git(folder, "commit", "-q", "-m", "private")
    monkeypatch.setattr(bs, "ROOT", folder)
    return folder


def emptied(folder: Path) -> Path:
    """`folder` with every tracked file removed from its work tree, as a clone emptied by `git rm -r .` would be."""
    git(folder, "rm", "-r", "-q", ".")
    return folder


def test_publish_refuses_a_linked_worktree_of_the_source(dist, source, tmp_path):
    git(source, "worktree", "add", "-q", str(tmp_path / "wt"))
    problems = ps.plan_publish(dist, emptied(tmp_path / "wt")).problems
    assert any("shares its git directory with the source repository" in p for p in problems)
    assert any("root commit of the source repository" in p for p in problems)


def test_publish_refuses_a_plain_clone_of_the_source(dist, source, tmp_path):
    subprocess.run(["git", "clone", "-q", str(source), str(tmp_path / "copy")], capture_output=True, check=True)
    copy = emptied(tmp_path / "copy")
    git(copy, "config", "user.email", NOREPLY)
    problems = ps.plan_publish(dist, copy).problems
    assert len(problems) == 1 and "root commit of the source repository" in problems[0]


def test_publish_accepts_a_fresh_repository_beside_the_source(dist, source, clone):
    assert ps.plan_publish(dist, clone).problems == []


def test_publish_refuses_a_shallow_clone_of_the_source_that_lacks_its_root_commit(dist, source, tmp_path):
    write(source, "data.csv", b"1,2")
    git(source, "add", "data.csv")
    git(source, "commit", "-q", "-m", "second")
    subprocess.run(["git", "clone", "-q", "--depth", "1", f"file://{source}", str(tmp_path / "shallow")], capture_output=True, check=True)
    shallow = emptied(tmp_path / "shallow")
    git(shallow, "config", "user.email", NOREPLY)
    head = git(shallow, "rev-parse", "HEAD")
    roots = git(source, "rev-list", "--max-parents=0", "HEAD").split()
    assert head != roots[0] and git(shallow, "rev-list", "--max-parents=0", "HEAD") == head  # the shallow clone really lacks the root
    assert ps.plan_publish(dist, shallow).problems == [f"clone: shares commit {head} with the source repository"]


def test_publish_accepts_a_fresh_repository_with_its_own_commit_beside_the_source(dist, source, clone):
    write(clone, "README.md", b"# fresh\n")
    git(clone, "config", "user.name", "Test")
    git(clone, "add", "README.md")
    git(clone, "commit", "-q", "-m", "fresh site")
    assert git(clone, "rev-list", "--all") != ""
    assert ps.plan_publish(dist, clone).problems == []


def test_a_clone_without_any_commit_shares_none(dist, source, clone):
    assert git(clone, "rev-list", "--all") == ""
    assert ps.plan_publish(dist, clone).problems == []


@pytest.mark.parametrize("state", ["no-commit", "not-a-repository"])
def test_the_history_check_skips_a_source_without_commits_or_without_git(dist, clone, tmp_path, monkeypatch, state):
    source = tmp_path / "bare-source"
    source.mkdir()
    if state == "no-commit":
        git(source, "init", "-q")
    else:
        monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    monkeypatch.setattr(bs, "ROOT", source)
    assert ps.plan_publish(dist, clone).problems == []


def test_publish_refuses_the_email_a_clone_inherits_from_the_global_configuration(dist, clone, tmp_path, monkeypatch):
    git(clone, "config", "--unset", "user.email")
    (tmp_path / "gitconfig").write_text("[user]\n\temail = someone@example.com\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    assert any("noreply" in p for p in ps.plan_publish(dist, clone).problems)


def test_publish_refuses_a_clone_with_no_email_at_all(dist, clone, monkeypatch):
    git(clone, "config", "--unset", "user.email")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    assert any("noreply" in p and "not set" in p for p in ps.plan_publish(dist, clone).problems)


@pytest.mark.parametrize("where", ["dist", "clone"])
@pytest.mark.parametrize(("name", "is_folder"), [("ln.html", False), ("ln", True)])
def test_publish_refuses_any_symlink_and_does_not_follow_it(dist, clone, tmp_path, where, name, is_folder):
    outside = tmp_path / "outside"
    outside.mkdir()
    write(outside, "secret.txt")
    folder = dist if where == "dist" else clone
    (folder / name).symlink_to(outside if is_folder else outside / "secret.txt", target_is_directory=is_folder)
    problems = ps.plan_publish(dist, clone).problems
    assert any(f"{where}: {name} is a symlink" in p for p in problems)
    assert not any("secret.txt" in p for p in problems)


def test_publish_refuses_a_symlink_standing_for_a_published_file(dist, clone, tmp_path):
    write(tmp_path / "outside", "page.html")
    (clone / "index.html").symlink_to(tmp_path / "outside" / "page.html")
    plan = ps.plan_publish(dist, clone)
    assert any("symlink" in p for p in plan.problems)
    with pytest.raises(ValueError):
        ps.apply_publish(plan, dist, clone)
    assert (tmp_path / "outside" / "page.html").read_bytes() == b"x"


def test_the_clone_walk_skips_only_the_git_entry_at_its_root(dist, clone):
    os.symlink("/", clone / ".git" / "link-inside-git")
    write(clone, "sub/.git", b"gitdir: elsewhere")
    problems = ps.plan_publish(dist, clone).problems
    assert len(problems) == 1 and "sub/.git" in problems[0]


def test_an_empty_folder_in_the_clone_is_not_a_problem(dist, clone):
    (clone / "empty" / "deeper").mkdir(parents=True)
    assert ps.plan_publish(dist, clone).problems == []


def test_a_folder_standing_where_a_file_goes_is_a_problem_not_a_trace(dist, clone):
    (clone / "index.html").mkdir()
    problems = ps.plan_publish(dist, clone).problems
    assert any("index.html" in p and "folder" in p for p in problems)


# Command line
def test_cli_dry_run_prints_the_plan_and_writes_nothing(dist, clone, capsys):
    write(clone, "README.md", b"old")
    write(clone, "assets/fonts/Old.woff2")
    assert ps.main(["--to", str(clone), "--dist", str(dist), "--dry-run"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "+ index.html" in lines and "~ README.md" in lines and "- assets/fonts/Old.woff2" in lines
    assert tree(clone) == {"README.md": b"old", "assets/fonts/Old.woff2": b"x"}


def test_cli_prints_the_plan_then_applies_it(dist, clone, capsys):
    assert ps.main(["--to", str(clone), "--dist", str(dist)]) == 0
    assert "+ index.html" in capsys.readouterr().out.splitlines()
    assert tree(clone) == DIST_FILES
    assert git(clone, "rev-list", "--all") == "" and git(clone, "ls-files") == ""


@pytest.mark.parametrize("dry_run", [[], ["--dry-run"]])
def test_cli_exits_2_and_names_the_problems_and_writes_nothing(dist, clone, capsys, dry_run):
    write(clone, ".DS_Store")
    assert ps.main(["--to", str(clone), "--dist", str(dist), *dry_run]) == 2
    captured = capsys.readouterr()
    assert ".DS_Store" in captured.err and "+ index.html" in captured.out.splitlines()
    assert tree(clone) == {".DS_Store": b"x"}


def test_cli_exits_2_on_a_draft_dist(dist, clone, capsys):
    write(dist, ".draft", b"")
    assert ps.main(["--to", str(clone), "--dist", str(dist)]) == 2
    assert "draft build" in capsys.readouterr().err
    assert tree(clone) == {}


def test_cli_flushes_the_plan_before_it_writes_the_problems(dist, clone, monkeypatch):
    events: list[str] = []

    class Out(io.StringIO):
        def flush(self):
            events.append("flush stdout")
            super().flush()

    class Err(io.StringIO):
        def write(self, text):
            events.append("stderr")
            return super().write(text)

    write(clone, ".DS_Store")
    monkeypatch.setattr(sys, "stdout", Out())
    monkeypatch.setattr(sys, "stderr", Err())
    assert ps.main(["--to", str(clone), "--dist", str(dist)]) == 2
    assert "flush stdout" in events and events.index("flush stdout") < events.index("stderr")


def test_cli_says_when_a_failure_leaves_the_publication_half_applied(dist, clone, capsys, monkeypatch):
    real_copy = shutil.copyfile
    calls = []

    def copy_then_fail(src, dst):
        calls.append(dst)
        if len(calls) == 2:
            raise OSError(28, "No space left on device")
        return real_copy(src, dst)

    monkeypatch.setattr(ps.shutil, "copyfile", copy_then_fail)
    assert ps.main(["--to", str(clone), "--dist", str(dist)]) == 2
    err = capsys.readouterr().err
    assert "partially applied; re-run after fixing" in err and "No space left on device" in err


def test_cli_requires_a_destination(dist):
    with pytest.raises(SystemExit) as excinfo:
        ps.main(["--dist", str(dist)])
    assert excinfo.value.code == 2


def test_cli_reads_the_dist_build_site_writes_by_default(dist, clone, capsys, monkeypatch):
    monkeypatch.setattr(bs, "DIST", dist)
    assert ps.main(["--to", str(clone), "--dry-run"]) == 0
    assert "+ index.html" in capsys.readouterr().out.splitlines()
