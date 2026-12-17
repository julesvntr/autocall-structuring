#!/bin/bash
# Run the test path of .github/workflows/tests.yml on Linux x86_64 before trusting it (`make test-linux`).
#
# Every result of this project so far comes from macOS arm64; the GitHub runners are Linux x86_64 with the CPU build of torch
# ("+cpu" in uv.lock) and numpy's float64 functions can differ from the Mac in the last bit. This script answers "does the suite
# pass there" without a GitHub repository: it extracts `git archive HEAD` into a fresh temporary folder (so it never runs inside
# the working tree and sees committed files only: commit first, or it tests the previous commit) and runs the two commands of the
# workflow in the pinned uv image, as the workflow does, frozen:
#
#   uv sync --frozen && uv run pytest -o addopts="" -q -rs [extra pytest arguments]
#
# Needs Docker with a running daemon (Docker Desktop) and network access (the image, then the packages: several minutes the
# first time, the torch wheel alone is large). Nothing is written to the repository; the temporary folder is removed on exit.
# The uv version below is the one of the workflows (tests/test_workflows.py checks that they agree).
set -euo pipefail

UV_VERSION="0.11.7"
IMAGE="ghcr.io/astral-sh/uv:${UV_VERSION}-bookworm"
REPO="$(cd "$(dirname "$0")/.." && pwd)"

command -v docker >/dev/null 2>&1 || { echo "docker is not installed or not on PATH" >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "the docker daemon is not running (start Docker Desktop)" >&2; exit 1; }
command -v git >/dev/null 2>&1 || { echo "git is needed for git archive" >&2; exit 1; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/autocall-linux.XXXXXX")"
case "$WORK" in
  */autocall-linux.*) ;;
  *) echo "unexpected temporary folder: $WORK" >&2; exit 1 ;;
esac
trap 'rm -rf -- "$WORK"' EXIT

git -C "$REPO" archive HEAD | tar -x -C "$WORK"
echo "testing the commit $(git -C "$REPO" rev-parse --short HEAD) in $IMAGE (linux/amd64), extracted to $WORK"
if ! git -C "$REPO" diff --quiet HEAD -- 2>/dev/null; then
  echo "note: the working tree has uncommitted changes; they are not tested" >&2
fi

docker run --rm --platform linux/amd64 -e UV_FROZEN=1 -v "$WORK:/w" -w /w "$IMAGE" \
  sh -c 'uv sync --frozen && uv run pytest -o addopts="" -q -rs "$@"' sh "$@"
