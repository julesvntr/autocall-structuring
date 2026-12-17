"""Static checks on the GitHub workflows and the Dependabot configuration, plus one network check of the action runtimes.

The files are read as text (no YAML library). The network test (marker `network`, `--run-network`) checks that every pinned
action declares a runtime newer than node20.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
USES = re.compile(r"^\s*(?:-\s+)?uses:\s*(?P<ref>\S+)", re.MULTILINE)
VERSION_TAG = re.compile(r"^v\d+(?:\.\d+){0,2}$")
FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
OLD_NODE = re.compile(r"^node(?:\d|1\d|20)$")  # node0 .. node20: anything below node24 that GitHub has dropped or will


def workflow_files() -> list[Path]:
    return sorted(WORKFLOWS.glob("*.yml"))


def uses_of(path: Path) -> list[str]:
    return [m.group("ref") for m in USES.finditer(path.read_text(encoding="utf-8"))]


def split_ref(ref: str) -> tuple[str, str | None]:
    name, _, version = ref.partition("@")
    return name, (version or None)


def test_the_three_workflows_exist():
    assert {p.name for p in workflow_files()} >= {"tests.yml", "refresh.yml", "sources-probe.yml"}


def test_every_action_carries_an_explicit_version():
    found = 0
    for path in workflow_files():
        for ref in uses_of(path):
            if ref.startswith("./"):
                continue
            found += 1
            name, version = split_ref(ref)
            assert version is not None, f"{path.name}: {ref} has no version"
            assert VERSION_TAG.match(version) or FULL_SHA.match(version), f"{path.name}: {ref} is pinned to {version!r}, not a release tag or a full SHA"
            assert version not in {"main", "master", "latest", "HEAD"}, f"{path.name}: {ref}"
    assert found >= 6  # checkout and setup-uv in three workflows, upload-artifact in two


def test_the_version_check_rejects_what_it_should():
    for bad in ("actions/checkout", "actions/checkout@main", "actions/checkout@v", "astral-sh/setup-uv@latest", "actions/upload-artifact@abc1234"):
        name, version = split_ref(bad)
        assert version is None or not (VERSION_TAG.match(version) or FULL_SHA.match(version)), bad
    for good in ("actions/checkout@v7", "astral-sh/setup-uv@v10.3.2", "x/y@" + "a" * 40):
        _, version = split_ref(good)
        assert version is not None and (VERSION_TAG.match(version) or FULL_SHA.match(version)), good


def test_each_action_has_one_version_across_the_workflows():
    versions: dict[str, set[str | None]] = {}
    for path in workflow_files():
        for ref in uses_of(path):
            name, version = split_ref(ref)
            versions.setdefault(name, set()).add(version)
    assert {"actions/checkout", "actions/upload-artifact", "astral-sh/setup-uv"} <= set(versions)
    for name, seen in versions.items():
        assert len(seen) == 1, f"{name} is pinned to {sorted(map(str, seen))}: move them together"


def test_every_workflow_that_installs_uv_pins_the_same_version_and_runs_frozen():
    pins = {}
    for path in workflow_files():
        text = path.read_text(encoding="utf-8")
        m = re.search(r'version: "(\d+\.\d+\.\d+)"', text)
        assert m is not None, f"{path.name}: no uv version pinned"
        pins[path.name] = m.group(1)
        assert 'UV_FROZEN: "1"' in text, f"{path.name}: a runner must never re-lock uv.lock"
    assert len(set(pins.values())) == 1, pins


def test_tests_workflow_runs_the_static_checks_before_pytest():
    text = (WORKFLOWS / "tests.yml").read_text(encoding="utf-8")
    check = "uv run --frozen ruff check src scripts app tests && uv run --frozen pyright"
    assert check in text
    assert text.index(check) < text.index("uv run pytest"), "the static checks must run before the tests"
    assert "ruff format" not in text


def test_the_sources_probe_is_manual_and_read_only():
    text = (WORKFLOWS / "sources-probe.yml").read_text(encoding="utf-8")
    on = re.search(r"^on:\n(?P<body>(?:[ \t]+.*\n|\n)+)", text, re.MULTILINE)
    assert on is not None
    triggers = re.findall(r"^[ \t]+([a-z_]+):", on.group("body"), re.MULTILINE)
    assert triggers == ["workflow_dispatch"], f"the probe must be started by a person only, found {triggers}"
    assert "permissions:\n  contents: read" in text  # it never pushes
    assert "uv sync --frozen --no-install-package torch" in text
    assert "uv run --no-sync python scripts/fetch_data.py health --json" in text
    assert "actions/upload-artifact@" in text and "if: always()" in text  # the report is kept when a source fails
    assert "git push" not in text and "git commit" not in text


def test_dependabot_moves_the_actions_monthly_in_one_group():
    text = (ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    assert re.search(r"^version: 2$", text, re.MULTILINE)
    assert re.search(r'package-ecosystem: "github-actions"', text)
    assert re.search(r'interval: "monthly"', text)
    assert re.search(r"^    groups:\n      [\w-]+:\n        patterns:\n          - \"\*\"", text, re.MULTILINE)
    # the Python packages are pinned by uv.lock and moved by hand: no other ecosystem is configured
    assert len(re.findall(r"package-ecosystem:", text)) == 1


def test_the_refresh_workflow_keeps_the_step_headers_that_the_refresh_tests_read():
    text = (WORKFLOWS / "refresh.yml").read_text(encoding="utf-8")
    assert "- name: Refresh\n        id: refresh\n" in text
    assert "- name: Commit the refreshed data and results\n" in text
    assert "- name: Commit the processed data of a failed run\n" in text


# Linux test script and Makefile targets


def test_the_linux_test_script_runs_the_ci_commands_in_the_pinned_uv_image():
    script_path = ROOT / "ops" / "run_tests_linux.sh"
    script = script_path.read_text(encoding="utf-8")
    pin = re.search(r'version: "(\d+\.\d+\.\d+)"', (WORKFLOWS / "tests.yml").read_text(encoding="utf-8")).group(1)
    assert f'UV_VERSION="{pin}"' in script, "the script and the workflows must pin the same uv"
    assert 'IMAGE="ghcr.io/astral-sh/uv:${UV_VERSION}-bookworm"' in script
    assert "--platform linux/amd64" in script
    assert 'git -C "$REPO" archive HEAD' in script  # a clean extraction, never the working tree
    assert 'uv sync --frozen && uv run pytest -o addopts="" -q -rs' in script  # the two commands of tests.yml
    assert os.access(script_path, os.X_OK)
    assert script.startswith("#!/bin/bash")


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash is needed to check the script syntax")
def test_the_linux_test_script_has_valid_shell_syntax():
    done = subprocess.run(["bash", "-n", str(ROOT / "ops" / "run_tests_linux.sh")], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


def test_makefile_targets_for_the_checks_exist_and_test_fast_is_an_alias():
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    phony = re.search(r"^\.PHONY:(.*)$", text, re.MULTILINE).group(1).split()
    for target in ("check", "test-linux", "ops-doctor", "rehearse", "diff-metrics", "test", "test-fast"):
        assert target in phony, target
        assert re.search(rf"^{re.escape(target)}:", text, re.MULTILINE), target
    assert re.search(r"^test-fast: test\b", text, re.MULTILINE), "the gate runs every test file: test-fast is test"
    assert "uv run --frozen ruff check src scripts app tests" in text and "uv run --frozen pyright" in text
    assert "ruff format" not in text.replace("never `ruff format`", "")
    for script in ("scripts/ops_doctor.py", "scripts/rehearse_refresh.py", "scripts/diff_metrics.py", "ops/run_tests_linux.sh"):
        assert script in text and (ROOT / script).exists(), script


@pytest.mark.skipif(shutil.which("make") is None, reason="make is needed to dry-run the targets")
def test_makefile_dry_run_expands_every_new_target():
    for target in ("check", "test-linux", "ops-doctor", "rehearse", "test-fast"):
        done = subprocess.run(["make", "-n", target], cwd=ROOT, capture_output=True, text=True, check=False)
        assert done.returncode == 0, (target, done.stderr)
        assert done.stdout.strip(), target


# Network


def runtime_of(action_yml: str) -> str | None:
    """`runs.using` of an action.yml (text), or None when it has none."""
    runs = re.search(r"^runs:\s*\n(?P<body>(?:[ \t]+.*\n?|\n)+)", action_yml, re.MULTILINE)
    if runs is None:
        return None
    using = re.search(r"^[ \t]+using:\s*['\"]?([\w.-]+)['\"]?", runs.group("body"), re.MULTILINE)
    return using.group(1) if using else None


def test_runtime_of_reads_the_quoting_styles_of_the_three_actions():
    assert runtime_of("name: x\nruns:\n  using: node24\n  main: dist/index.js\n") == "node24"
    assert runtime_of("runs:\n  using: 'node24'\n  main: 'dist/upload/index.js'\n") == "node24"
    assert runtime_of('runs:\n  using: "node20"\n  main: "dist/setup/index.js"\n') == "node20"
    assert runtime_of("runs:\n  using: composite\n  steps: []\n") == "composite"
    assert runtime_of("name: no runs block\n") is None
    assert OLD_NODE.match("node20") and OLD_NODE.match("node16") and not OLD_NODE.match("node24") and not OLD_NODE.match("composite")


@pytest.mark.network
@pytest.mark.skipif(os.environ.get("AUTOCALL_REFRESH_GATE") == "1", reason="live GitHub repositories: not a fact the refresh gate may depend on, even with AUTOCALL_NETWORK=1")
def test_no_pinned_action_declares_node20_or_older():
    from autocall.data.http import http_get

    refs = sorted({ref for path in workflow_files() for ref in uses_of(path) if not ref.startswith("./")})
    assert refs
    for ref in refs:
        name, version = split_ref(ref)
        assert version is not None
        owner_repo = "/".join(name.split("/")[:2])  # actions/foo/sub-path@v1 lives in actions/foo
        text = None
        for filename in ("action.yml", "action.yaml"):
            resp = http_get(f"https://raw.githubusercontent.com/{owner_repo}/{version}/{filename}")
            if resp.ok:
                text = resp.text
                break
        assert text is not None, f"{ref}: no action.yml at that version"
        using = runtime_of(text)
        assert using is not None, f"{ref}: no runs.using"
        assert not OLD_NODE.match(using), f"{ref} declares {using}, a runtime the runners no longer provide"
