# Shortcuts; every command runs Python through uv from the repository root, frozen: uv never re-locks uv.lock.
.PHONY: test test-fast check test-linux ops-doctor rehearse diff-metrics refresh dry-run health backup app docs note note-pages site

NODE ?= node

# No -q here: addopts in pyproject.toml already adds it, and a second -q drops the "N passed" summary line.
test:
	uv run --frozen pytest -rs

test-fast: test  # kept as an alias: the gate of scripts/refresh.py now runs every test file, so there is no faster subset to name

# Offline: UV_OFFLINE=1 keeps uv on the synced .venv (it fails instead of downloading), and pyright-python runs the pyright
# bundled in its pinned wheel (uv.lock) with the node on PATH; PYRIGHT_PYTHON_IGNORE_WARNINGS=1 skips its "new version" probe
# of PyPI. Without node on PATH pyright-python would download one through nodeenv, so the target stops first.
check:  # static checks, as tests.yml runs them: the curated ruff rules (lint only, never `ruff format`), then pyright on the numerical core
	@command -v node >/dev/null || { echo "make check: pyright needs node on PATH (pyright-python would otherwise download one)"; exit 2; }
	UV_OFFLINE=1 uv run --frozen ruff check src scripts app tests
	UV_OFFLINE=1 PYRIGHT_PYTHON_IGNORE_WARNINGS=1 PYRIGHT_PYTHON_USE_BUNDLED_PYRIGHT=1 uv run --frozen pyright

test-linux:  # tests.yml's test path on Linux x86_64 in Docker, from a clean `git archive HEAD` (needs Docker running; ops/run_tests_linux.sh)
	bash ops/run_tests_linux.sh

ops-doctor:  # read-only: launchd agents, paths, uv, logs, repo location, backup, maintenance dates (ops/README.md)
	uv run --frozen python scripts/ops_doctor.py

rehearse:  # replay the weekly refresh on a throwaway copy of the repository and diff it against the originals (scripts/rehearse_refresh.py --help)
	uv run --frozen python scripts/rehearse_refresh.py

diff-metrics:  # leaf-by-leaf diff of two metrics folders: make diff-metrics A=results/history/20261022 B=results/history/20261023 [ARGS="--file pricing.json"]
	@test -n "$(A)" -a -n "$(B)" || { echo "usage: make diff-metrics A=<metrics folder or file> B=<metrics folder or file> [ARGS=...]"; exit 2; }
	uv run --frozen python scripts/diff_metrics.py "$(A)" "$(B)" $(ARGS)

refresh:
	uv run --frozen python scripts/refresh.py

dry-run:
	uv run --frozen python scripts/refresh.py --dry-run

health:
	uv run --frozen python scripts/health_check.py

backup:  # off-machine copy of the Eurex archives, the frozen and rolling raw files, the working-tree state git may not hold yet (data/processed, results/history, results/timeseries.csv) and a git bundle of the commits; needs AUTOCALL_BACKUP_DIR (ops/README.md, section 9)
	uv run --frozen python scripts/backup_raw.py backup

app:
	uv run --frozen streamlit run app/streamlit_app.py --server.port 8766

docs:  # render every docs/templates/*.tmpl (README.md, docs/fiche_produit.md, docs/note.md, docs/results.md, docs/term_sheet.md) from results/metrics/*.json
	uv run --frozen python scripts/render_docs.py

# docx and jszip, pinned in docs/package.json and locked in docs/package-lock.json; docs/node_modules is git-ignored.
docs/node_modules: docs/package.json docs/package-lock.json
	npm ci --prefix docs
	touch docs/node_modules

note: docs docs/node_modules  # render, then lay docs/note.md out as docs/Autocall_structuring_note.docx
	$(NODE) docs/build_note.js

note-pages:  # Word opens docs/Autocall_structuring_note.docx read-only, counts its pages, closes it unsaved; exit 1 above 2 pages (macOS, Word)
	osascript ops/note_pages.applescript "$(CURDIR)/docs/Autocall_structuring_note.docx"

site:  # build the one-page site into site/dist from results/metrics (scripts/build_site.py; add ARGS=--draft without site/config.json)
	uv run --frozen python scripts/build_site.py $(ARGS)
