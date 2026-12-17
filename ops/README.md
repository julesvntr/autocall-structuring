# Operations: keeping the project current for years

Everything here is about `scripts/refresh.py` (the weekly refresh), `scripts/health_check.py`
(alerting), and the two schedulers that can run them. Neither scheduler is installed as of
2026-10-26: no launchd agent is loaded and no GitHub repository exists, so nothing refreshes the
data unless someone runs the refresh by hand (section 3 lists the activation commands; run one
route at a time). Design contract: `docs/design.md`, section "Living data". Source facts
and paid fallbacks: `docs/data_sources.md`.

Rule that every piece below enforces: a failed source or a failed check never produces a
number. The live results (`results/metrics`, `results/figures`, `results/tables`) change only
when every step and every check of a refresh passed; otherwise they stay as they were and the
app labels them stale.

## 1. What a refresh does

```
uv run python scripts/refresh.py                 # the weekly job
uv run python scripts/refresh.py --dry-run       # no network, no writes: prints the plan
uv run python scripts/refresh.py --skip-fetch    # offline: build, local checks, calibrate, analyses, publish
uv run python scripts/refresh.py --skip-fetch --skip-analyses --date 2026-10-23   # archive the current results
uv run python scripts/refresh.py --only health   # one step, in place, for debugging (no status file)
uv run python scripts/refresh.py --only docs     # re-render the documents in place from the live metrics (as make docs, plus the status file's docs block)
uv run python scripts/refresh.py --force         # re-run the analyses and re-archive an already published date
uv run python scripts/refresh.py --skip-if-ok-within-days 5   # retry slot: nothing to do after an ok run of < 5 days
uv run python scripts/refresh.py --deadline-minutes 240       # the current step fails cleanly past 240 minutes
uv run python scripts/refresh.py --accept-coupon-drift 2026-10-30   # a coupon drift reviewed by hand (section 8)
uv run python scripts/fetch_data.py build --accept-revision vstoxx_term_structure.csv   # a reviewed vendor revision (section 8)
make note                                        # by hand: lay docs/note.md out as the .docx (needs node), see "Documents" below
```

Steps, in order: `fetch` (every adapter of `autocall.data`; Eurex archives every offered
business date not yet on disk; Yahoo archives `^STOXX50E` and the worst-of stocks `TTE.PA`,
`MC.PA`, `SAN.PA`, and `SX5T.Z`, frozen since 2015, only when no archive of it exists; a stock or
`SX5T.Z` that Yahoo does not serve marks the source `degraded` and the run goes on with the
processed rows, section 5), `build` (raw archives -> `data/processed/*.csv`, append-only, the
worst-of basket `basket_closes.csv` included; a wholesale vendor revision of a file, a value
outside its plausibility bounds or a unit change of the values on disk (`UnitChangeError`) fails it,
section 8; with `--date D` no row dated after D is
added, section 11), `health` (live source checks unless
`--skip-fetch`, then offline checks: processed series monotone, unique on their key and at most
10 business days old, the basket judged by its stalest ticker, Yahoo vs STOXX 3-month overlap
within 0.05 %, newest Eurex archive recent; with `--date D` judged as of D on the rows dated D or
earlier), `calibrate` (newest archived Eurex date, or `--date`, through
`scripts/calibrate_market.py --all-missing --until D`: every archived Eurex date without a
processed record first, oldest first, as a compact record, then the valuation date, the only one
that publishes; an older date that fails is listed and skipped; skipped when the valuation date is
already calibrated and no archived date is missing, section 11),
`analyses` (in dependency order, each script once: `run_pricing.py`, `run_backtest.py`,
`run_backtest_historical_terms.py`, `run_validation.py`, `run_sensitivity.py`,
`run_structuring.py`, `run_risk.py`, `run_pde.py`, `run_market_history.py`, `run_dividends.py`,
`run_benchmark_terms.py`, `run_client.py`, `run_priips.py`, `run_inlife.py`, `run_model_risk.py`,
`run_hedging.py`, each a subprocess with a timeout: its own budget in `ANALYSIS_TIMEOUT_S` when it
has one, larger or smaller than `--timeout-minutes`, else `--timeout-minutes`, either one shortened
to what is left of `--deadline-minutes` (section 11, "Timeouts and measured durations"); about 49
minutes in all on the Apple M4 in the refresh of 2026-10-27, 29 of them in
`run_model_risk.py`, part of it at a high load (section 11); a script that exits 0 without writing every output declared in
`ANALYSIS_OUTPUTS` fails the step), `checks`
(calibration RMSE < 0.3 vol points, arbitrage grids passed, solved coupon within 150 bp of the
previous timeseries row for a gap of one week, the limit growing with the square root of the gap
in weeks up to 300 bp, unless the 5y ATM vol moved by more than 3 points or the 5y zero rate or
dividend yield by more than 50 bp (otherwise human review, section 8), every market-dependent
metrics file dated the valuation date (calibration, pricing and `DATED_SECTIONS`: validation,
sensitivity, risk, backtest_historical_terms, structuring, pde, market_history, dividends,
benchmark, client, priips, inlife, model_risk, hedging), every `tests/test_*.py` green,
`tests/test_app.py` included since 2026-10-27, with `AUTOCALL_REFRESH_GATE=1`, section 11), `docs`
(render `README.md`, `docs/fiche_produit.md`, `docs/note.md`, `docs/results.md` and `docs/term_sheet.md` from the staged metrics, in memory;
a render error leaves the documents stale instead of failing the refresh, see "Documents"
below), `publish` (build the timeseries row from the staged metrics first, so a metrics file
missing a key fails before anything moves; then move the staged results into place, write the
rendered or stale-bannered documents whose text changed, archive `results/metrics/*.json` and a
manifest of `results/figures/*.png` (file name, sha256, size in bytes; no PNG is copied) to
`results/history/<YYYYMMDD>/` by an atomic rename, with `changes.json` (the numeric changes
against the previous archived date, section 12), append the row to `results/timeseries.csv`,
write `results/refresh_status.json`).

Calibration and analyses write into a staging copy of `results/` (`results/.refresh-<timestamp>-<pid>/`,
through the `AUTOCALL_RESULTS_DIR` variable read by `autocall.results`). The staging copy
replaces the live directories by renames at the end of a successful run only, and the rendered
documents are written right after. On failure the staging copy is deleted, no document is
written, `data/processed/market_latest.json` is put back as it was before the calibration (so
the app keeps pricing the last good snapshot), and the status file says why. A failure inside
`publish`, after the staged results were moved into place (a full disk while archiving, an
interrupt), rolls back everything `publish` did: the previous `results/metrics`, `figures`,
`tables`, documents, history folder and timeseries file come back with the pointer, and the
next run of the same date publishes normally. Before its first rename `publish` writes the journal
`results/.refresh-publish.json` (`PUBLISH_JOURNAL`: the live directories it moves aside, the
previous bytes of the documents and of the timeseries file, the history folder it replaces or
creates); the rollback works from it, so an interrupt between any two renames is undone whole, and
a run killed in the middle (SIGKILL, a power cut: no clean-up at all) leaves it for the next run's
startup repairs, which roll that publish back. The journal rewritten as committed is the commit
point: past it the results are published, and an interrupt during the clean-up that follows (the
deletion of the `.previous` copies) leaves the run `ok`, its pointer on the published date, with
`interrupted_after_publish` in the status file and the exit code of the interrupt; the next full
run that is not skipped finishes the clean-up (a retry slot skipped by `--skip-if-ok-within-days`
stops before its startup repairs). Ctrl-C and SIGTERM (launchd stopping the job, a
shutdown) take the same path: the status file records the interrupt (exit code 130 or 143); a
second SIGTERM during the clean-up is ignored, and the launchd wrapper forwards the SIGTERM it
receives to the refresh (section 3). Every run but `--dry-run`, a full run and `--only STEP`, holds
the run lock `results/.refresh.lock` for the whole run (section 3, "The run lock, sleep and
priority") and refuses to start, writing nothing but the lock file itself (created empty on first use,
never deleted), while another process holds it (two runs would share `market_latest.json`); a full
run given `--lock-wait-minutes N`, as the launchd wrapper does, first waits up to N minutes for a
writer that is not a refresh (section 3, "Who takes it"). `--dry-run` writes nothing and is never refused.

Order of the analyses. `ANALYSIS_READS` in `scripts/refresh.py` lists the metrics each script
reads, and `tests/test_refresh.py` checks it against the scripts' source and the order against
it: backtest and historical-terms backtest after pricing (quoted coupon), validation after
pricing, sensitivity after validation (time-step bias) and backtest (historical frequencies),
risk after sensitivity; validation also reads the time-step cross-check of `pricing.json`.
One cycle remains (`ANALYSIS_CYCLES`): `run_pricing.py` quotes the coupon-independent
end-of-life shares of `backtest.json`, which `run_backtest.py` writes with the coupon of
`pricing.json`; pricing runs first and quotes the previous backtest's shares (they move only
when new launch dates mature, not with the coupon). The comparison of the 52- vs 252-step coupon
difference that `run_pricing.py` measures (`pricing.json:
timestep_check.pooled_difference_check_minus_headline_bp`) with the slope of the dt fit is
written by `run_validation.py`, which runs after pricing, to `validation.json:
timestep_convergence.pricing_check_comparison`. It is skipped (`compared: false`, its `reason`,
no number) when `pricing.json` describes another valuation date or spot, another surface or
another note, or shares seeds with the fit. `run_pricing.py` reads no other metrics file than
`backtest.json`, so every analysis script runs once per refresh.

Documents. The `docs` step loads `scripts/render_docs.py` and renders every
`docs/templates/*.tmpl` from the staged metrics: `README.md`, `docs/fiche_produit.md`, `docs/note.md`, `docs/results.md` and `docs/term_sheet.md`
(`RENDERED_DOCS` in `autocall.refresh_contract`, imported by `scripts/refresh.py`). A render error does not stop the refresh: a metrics
key a template quotes has gone (a renamed key) or holds a value of another kind, an assertion of
a template no longer holds (as of 2026-10-26 the template assertions check the product spec and
the configuration the prose names, never a result: maturity, observation frequency, first call,
trigger step-down, memory, protection barrier, model, the surrogate's inputs and product, the
static-replication spec, the reference of the worst-of dividend rows of `sensitivity.json`; the
result-dependent words, a check passed or failed, a sign, a count, are chosen by conditional
blocks), or the renderer raises on
the new metrics (recorded with the exception's type). The metrics, the
history folder and the timeseries row are published as usual, and every `RENDERED_DOCS` file
that exists keeps its previous text under one line at its top, with no number but two dates
(`STALE_BANNER` in `autocall.refresh_contract`):

```
> **Stale document:** it still shows the metrics of valuation date <previous date> because rendering it failed on <date>; see results/refresh_status.json (docs).
```

The documents written in French (`RENDERED_DOCS_FR`: `docs/fiche_produit.md`) get the same banner in
French (`STALE_BANNER_FR`), with the same two dates and the same pointer to the status file; the
banner reads `la date de valorisation <previous date>`, while `refresh_status.json` (docs, `shows`)
stays in English for every document:

```
> **Document périmé :** il présente encore les métriques arrêtées à la date de valorisation <previous date>, car son rendu a échoué le <date> ; voir results/refresh_status.json (docs).
```

It is a visible Markdown quote, not an HTML comment, because `docs/build_note.js` drops comments
from the `.docx`. The previous date is that of the live metrics before the swap; a document
already stale keeps the date it shows and gets the new failure date (one banner, never stacked);
a document that does not exist is not created. `refresh_status.json` stays `status: ok`, the
`docs` step is marked `stale` and the `docs` block lists every problem with its template file
and line (section 4). The next successful render rewrites the whole file, banner included. The
fix is in the template, or in the code that writes the metrics, never in a metrics file. Two
errors still fail the refresh before anything is published: a missing `scripts/render_docs.py`
and a template whose target is not in `RENDERED_DOCS` (read from the template headers before
rendering, so it fails even when another template also has a render problem); `--only docs`
fails in place on any render error (no banner) and, when it succeeds, rewrites the `docs` block
of an existing status file (`updated_by: --only docs`). Where a stale document shows: the banner
in the document, the `docs` block of the status file, the app's freshness banner
(`docs_status_text` in `app/sections.py`), the `docs` row of `scripts/health_check.py` (a
warning, `WARN`, read from the banners on disk, with the day the render failed and the first
line of the first problem), a `::warning::` annotation on the GitHub run, and on the launchd
route a local notification (the wrapper runs the health check with `--warnings-exit-code 2`,
section 3). A refresh with stale documents still exits 0: the GitHub job succeeds and commits
(no failure e-mail); on the next push, `tests.yml` fails
`tests/test_render_docs.py` (the documents on disk no longer match a render of the committed
metrics). `publish` writes the documents whose text changed (atomic renames) after
moving the staged results into place. The Word note
`docs/Autocall_structuring_note.docx` is not rebuilt by the refresh: it needs Node (`docx` and
`jszip`, pinned in `docs/package.json`). When `docs/note.md` changed, the publish summary says so
(`note_docx`); rebuild it by hand on the Mac with `make note` (`npm ci --prefix docs` the first
time, through the Makefile), check that it still fits two pages, and commit it. Until then the
`.docx` describes the previous refresh. A banner alone does not set `note_docx`. `make docs`, `scripts/render_docs.py` or
`scripts/refresh.py --only docs` re-render the documents in place from the live metrics, and
`uv run python scripts/render_docs.py --check` exits 1 when a document on disk is out of date
(also tested by `tests/test_render_docs.py`, which skips inside the refresh's own test gate
because the documents are only re-rendered after it).

Running twice on the same valuation date: the second run fetches, builds and checks the sources,
then stops after the calibrate step (skipped: the date is already calibrated) with "up to date"
and re-archives nothing. The surrogate network is never retrained by the refresh
(`scripts/train_surrogate.py` is a separate, manual job; the Monte Carlo analyses do not use it).

Scripts run by hand, never by the refresh. Besides `scripts/train_surrogate.py`, the teachers
beyond Black-Scholes (`docs/design.md`, `autocall.surrogate.teachers`) have two, run in this order:
`uv run python scripts/run_teacher_anchors.py`, which writes `teacher_anchors.json` and the figure
`teachers_smile_fit.png`, then `uv run python scripts/train_teachers.py`, which reads that file (a
full run stops at once without it) and writes `teachers.json`, the networks under
`results/surrogate/teachers/<name>/`, the figures `teachers_accuracy.png`,
`teachers_coupon_gap.png` and `teachers_tail.png`, and the tables `teachers_summary.csv` and
`teachers_comparison.csv`. Neither is in `ANALYSIS_SCRIPTS`. A refresh carries their metrics,
figures and tables through unchanged (the staging copy is seeded with the live `metrics`,
`figures` and `tables`) and archives the two metrics files as they are; it neither replaces nor
archives the networks (`SEEDED_READONLY`, section 11); and its `docs` step renders the documents
from the staged metrics, these two files included, so whatever `README.md` quotes of the teachers
is rendered again from them as they are. Their numbers therefore describe the valuation date of
the hand run (`valuation_date` of `teacher_anchors.json`; `teachers.json` records the one of the
anchors it read), which can be older than the date a refresh publishes: neither file is in
`DATED_SECTIONS`, so the post-check of the dated files does not read them. Their run times are
recorded in the metrics, not here: `timings_seconds` of each file (stage by stage for the
anchors; for the training, each teacher in `teachers.<name>.timings_seconds` and `seconds` in
each comparison).

## 2. Scheduler A: GitHub Actions (`.github/workflows/refresh.yml`)

Requirements, stated plainly:

- A repository on GitHub. None exists yet (the local repository has one commit, `5e894b2`, and no
  remote); the workflow is written but has never run. Push the repository, then trigger it once by hand
  (Actions -> refresh -> Run workflow) before relying on the schedule.
- The runners have no Apple MPS and modest CPUs: the analyses take longer than on the Mac
  (the job allows 300 minutes; the refresh gives each subprocess 60 minutes, `--timeout-minutes 60`,
  or its own budget (section 11), and itself a deadline of 270, so a run that does not fit fails cleanly, with its status, failure record and
  failed-run commit, instead of being killed at 300 minutes with none of them); the surrogate is
  not retrained there. uv is pinned (`version: "0.11.7"` of `setup-uv`) and every command runs
  frozen (`UV_FROZEN=1`), so a new uv release never re-locks `uv.lock` on a runner.
- `uv sync --frozen` on `ubuntu-latest` installs torch from the PyTorch CPU index
  (`[tool.uv.sources]` in `pyproject.toml`, marker `sys_platform == 'linux'`): `uv.lock` holds
  `torch 2.14.1+cpu` for Linux (x86_64 wheel 196 MB, Content-Length read on 2026-10-26) and
  `torch 2.14.1` from PyPI for macOS and Windows, with the same wheel hash as before the change.
  The CUDA stack of the PyPI Linux wheel (torch, nvidia-*, cuda-*, triton: 18 wheels, 3.0 GB
  for x86_64 by the sizes the previous `uv.lock` recorded) is no longer in the lock. `setup-uv`
  caches the wheels between runs. A Linux sync was resolved with
  `uv sync --frozen --dry-run --python-platform x86_64-manylinux_2_28` (64 packages, torch
  `2.14.1+cpu`, no nvidia or triton package); not installed on a runner yet.
- Before choosing this route, run `.github/workflows/sources-probe.yml` once by hand (Actions ->
  sources-probe -> Run workflow): it installs the environment without torch, runs
  `scripts/fetch_data.py health --json` from a GitHub runner and uploads the report, writing
  nothing else. It answers whether Eurex, STOXX, Yahoo and the ECB serve GitHub's IP ranges (the
  hypothesis of the table below); a failed run means one source did not answer.
- The runner starts from a bare checkout every week: `data/raw/` is git-ignored (licences) and
  is neither committed nor cached, `data/processed/` is committed. The `fetch` step downloads
  what the run needs. The Eurex statistics API lists about 21 business dates
  (`src/autocall/data/eurex_api.py`, `docs/data_sources.md`; the oldest listed date already
  answers empty), so a weekly run loses no settlement date, and only the processed files (FEXD
  settlements, calibrated snapshots `market_*.json`) carry the history beyond that window. A
  different fact: `data/raw/eurex/` on the Mac holds 20 archived dates, 2026-09-28 to
  2026-10-23 (counted on 2026-10-26), the dates the fetches run so far have kept. On a bare
  runner the fetch step archives every date the API serves (about 30 files each: the 2026-10-23
  archive holds 31), the slowest part of `fetch`.

What can and cannot run on a bare runner (verified on 2026-10-26 on a copy of the repository
without `data/raw/`, `.venv` or caches, unless marked "not run"):

| Piece | Bare checkout, no fetch (`tests.yml`) | Refresh runner, after its `fetch` step (`refresh.yml`) |
|---|---|---|
| `uv run pytest` | runs, the Streamlit tests included; skipped, as measured on a bare copy on 2026-10-26 (afternoon): 4 `network` tests and 9 raw-data tests, each with a reason naming the missing files (`-rs` lists them); no test needs `data/raw/` without skipping; the wall-clock bounds of `tests/test_app.py` are not asserted on a runner (`GITHUB_ACTIONS` set: shared cores) | the `checks` step runs every test file, `tests/test_app.py` included (section 11); the 6 raw-data tests that need a legacy Yahoo chart JSON file still skip (those files never exist on a runner); the 2 Eurex 2026-10-23 tests run only while the API serves that date, the ECB one only on the day its files were fetched (not run on a runner) |
| `fetch` (network) | not run | Eurex, STOXX (12 files + frozen `hbrbcpe.txt`), Yahoo (`^STOXX50E`, the 3 stocks, and `SX5T.Z`, which a bare runner never has archived), ECB; not run from GitHub's network yet: Yahoo and STOXX may refuse cloud IP ranges (hypothesis). A refused source fails the refresh at `fetch`, publishing and committing nothing, except Yahoo stocks and `SX5T.Z`: `degraded`, the committed processed rows are kept until the freshness checks fail (10 business days) |
| `build` | not needed (processed files committed) | every processed file, `basket_closes.csv` included, merged into the committed ones |
| `calibrate` | skipped (date already calibrated) or impossible (needs the raw Eurex chains of that date) | the newest Eurex date, from the chains fetched in the same run |
| `run_pricing.py`, `run_sensitivity.py`, `run_risk.py` | inputs load from `data/processed` and `results/metrics` (input stage checked on the copy; the full scripts not run there) | same inputs |
| `run_backtest_historical_terms.py` | runs (full run on the copy, reads `data/processed` only) | runs |
| `run_backtest.py` | stops before writing anything, naming `fetch_data.py fetch --source stoxx`: the splice validation needs `data/raw/stoxx/hbrbcpe.txt` and a Yahoo `^STOXX50E` archive | runs: on the copy with only those freshly fetched files (no legacy chart JSON) it wrote a `backtest.json` identical leaf for leaf to the one of this machine |
| `run_validation.py` | stops before writing anything: `main()` turns the `FileNotFoundError` of `eurex_for_market` into `SystemExit("error: ...")`, so the script prints one line naming `fetch_data.py fetch --source eurex --as-of <date>` and exits with code 1, without a traceback; it reads the raw Eurex chains of the market snapshot's own valuation date (`load_eurex(valuation_date=...)`), and `data/raw/` is absent (checked on 2026-10-26 by pointing `eurex_for_market` at an empty archive, results redirected to a scratch folder; re-checked the same evening after the pricing comparison moved into the script: one line, exit code 1, no file written) | runs on the date the run calibrated, whose chains the same run's `fetch` archived (not run on a runner) |
| `scripts/train_surrogate.py` | not part of the refresh | not part of the refresh |
| `scripts/run_teacher_anchors.py`, then `scripts/train_teachers.py` | not part of the refresh (run by hand, in that order: section 1, "Scripts run by hand") | not part of the refresh |

Schedule: Mondays 06:30 UTC (`cron: "30 6 * * 1"`) and manual (`workflow_dispatch`). Eurex
settlements of Friday are on the statistics endpoint by Monday morning (observed: Friday
2026-10-23 listed as the latest business date on Monday 2026-10-26), so a Monday run prices
Friday's close with Friday's spot from the STOXX 3-month file or Yahoo. The ECB publishes
Friday's curve on Monday at 12:00 CET, after this run: the ECB series lag one business day
until the next refresh (within the 10-business-day freshness limit); the calibration does not
use them (discounting is on the parity-implied curve), only the historical-terms proxy does.

On success (stale documents included, section 1, "Documents") the job commits, as
`github-actions[bot]`, with the message `refresh <valuation date>`: the whole `data/processed/`
folder minus what `.gitignore` drops (every processed CSV, `sx5e_history_checks.json`, the
vendor-revision log `build_checks.json`, which the first build creates with an empty `revisions`
list and later builds rewrite only when a vendor revision is appended, `market_*.json`,
`market_latest.json`), `results/metrics`, `results/figures`, `results/tables`,
`results/timeseries.csv`, `results/refresh_status.json`, the documents of `RENDERED_DOCS` (`README.md`, `docs/fiche_produit.md`, `docs/note.md`, `docs/results.md` and `docs/term_sheet.md`), and `results/history/<YYYYMMDD>` (metrics, figures
manifest, `archived.json`). The Word note is not
rebuilt on the runner (no Node step): after a refresh that changed `docs/note.md`, the committed
`.docx` lags it until `make note` is run by hand (section 1, "Documents"). Nothing
under `data/raw/` is ever committed (licences, `.gitignore`). Pushing needs
`permissions: contents: write`, which the workflow declares; a commit made with `GITHUB_TOKEN`
does not trigger the tests workflow again. If the default branch moved during the run (a push
made by hand), `git push` is rejected and the job fails: nothing is rebased automatically, so
results are never committed on top of code they were not computed with; re-run the workflow.
When the status says `up_to_date`, the step commits
nothing but the deletion of an earlier failure record (below), not even processed rows the build
step appended in that run (the next run's fetch re-reads the same windows).

A green run that left the documents stale or a Yahoo series degraded adds a `::warning::`
annotation to the run (step "Report stale documents and degraded sources") and still commits.

On failure the job uploads `results/refresh_status.json`, `results/refresh_failure.json` and
`results/logs/` (the full output of every subprocess of the run) as an artifact and fails, so
GitHub sends its failure e-mail to the repository owner (Settings -> Notifications -> Actions).
A failed run never commits `results/` nor the documents, with one exception:
`results/refresh_failure.json` (the failed step, the first line of its reason and the dates; no
result), which keeps the failure visible after a `git pull` (the `refresh` row of
`scripts/health_check.py` fails on it when it is newer than the status file, and the app reads
it); the next ok run deletes it and commits the deletion, even when it is up to date (message
`refresh <date>: up to date, failure record cleared`). The step "Commit the processed data of a
failed run" commits the failure record after every failed run that wrote
`results/refresh_status.json`, whatever step failed (message `refresh <date>: failure record only
(run failed at <step>)` when `fetch`, `build` or `health` failed: a source down at `fetch` is the
most likely failure). When its `fetch`, `build` and `health` steps are all `ok` (a later step
failed: `calibrate`, `analyses`, `checks`, `publish`, or `docs` on a missing renderer), it also
commits `data/processed/`, message `refresh <valuation date>: processed data only (run failed at
<step>)`, after checking that every staged path is under `data/processed/` or is the failure
record. Every
`data/processed/market_*.json` is left out of that commit: a snapshot written by the failed
calibration is never committed (the next run recalibrates it), and `market_latest.json`, which
`scripts/refresh.py` has put back to the last published date, stays the committed one, so
`load_market()`, the app and the published results are unchanged. The commit keeps the rows the
build merged (FEXD settlements, index closes, the basket, `build_checks.json`), which a later
run could not re-fetch once the dates leave the Eurex window. The OESX chains themselves are raw
data and never committed: a date whose calibration did not complete survives only if a later run
fetches it within the window. When the status file was not rewritten (install failure, killed
process), nothing is committed. `tests/test_refresh.py` runs that step's shell, and the up-to-date
branch of the success step, in a throwaway git repository (push replaced by `true`).

## 3. Scheduler B: launchd on a Mac (`ops/launchd/`)

Status on 2026-10-26: **not installed**. No `com.autocall.*` plist is in `~/Library/LaunchAgents`,
the repository has one local commit (`5e894b2`) and no remote, and the last `results/refresh_status.json` comes from
a manual `--skip-fetch` run (its four sources `skipped`). Until one of the two routes runs, every
Eurex date leaves the API window with the publication of the 20th business day after its session and is lost (section
8). The commands below are run by hand; nothing in the repository runs them.

Two user agents, both through a wrapper script of `ops/`:

- `com.autocall.refresh.plist` runs `ops/run_refresh.sh` on Mondays, Tuesdays and Wednesdays at
  07:30 local time. The wrapper waits for the network (at most 15 minutes: a slot missed while the
  Mac slept starts at wake-up, often before Wi-Fi is back), runs
  `uv run --frozen python scripts/refresh.py --skip-if-ok-within-days 5 --deadline-minutes 240 --timeout-minutes 60 --lock-wait-minutes 15`
  (Tuesday and Wednesday are retries that do nothing, writing no file, after an ok run of less
  than 5 days; `--lock-wait-minutes 15`: see "Who takes it" below) with
  `/usr/bin/caffeinate -i -w <pid of the refresh>` beside it, then
  `scripts/backup_raw.py backup` whatever the outcome of the refresh (section 9; its exit 75, the
  run lock held by another writer, is a quiet skip: the next slot backs up), then
  `scripts/health_check.py --no-network --warnings-exit-code 2`, and shows a
  local macOS notification (`osascript display notification`) only when one of them exits
  non-zero. A backup failure notifies and never changes the exit code of the wrapper, which stays the
  refresh's when it failed, else the health check's. Nothing is sent anywhere else, but for the
  optional ping (section 10). launchd stops a job (`bootout`, logout, shutdown) by
  sending SIGTERM to the wrapper alone; the wrapper runs the refresh in the background and forwards
  that signal to it (`uv run` passes it on to Python), so the refresh restores the pointer, deletes
  its staging folder and records the interrupt instead of being orphaned; the wrapper then notifies
  "Refresh interrupted", backs up what the interrupted run had already fetched (best effort: launchd
  allows about 20 seconds after a SIGTERM, and the backup only writes through renames) and exits with
  the refresh's code (143), without the health check.
- `com.autocall.healthcheck.plist` runs `ops/run_health_check.sh` every day at 09:00. It waits for
  the network like the refresh wrapper, at most 5 minutes (`NETWORK_WAIT_SECONDS`, 300), then runs
  anyway. First the daily Eurex fetch, `uv run --frozen python scripts/fetch_data.py fetch --source eurex` (no build),
  under the run lock: the API serves about 21 business dates, so each one is archived the day it
  appears instead of waiting for the weekly slot (a fetch with nothing new took 3 to 5 seconds when
  timed). Exit code 75 means a refresh or another writer holds the lock: nothing
  to do, no notification. Any other failure notifies, and the health check runs anyway. Then the
  health check alone, with a local notification on a non-zero exit. It reports what the refresh
  cannot report itself: a refresh that never started, a run killed without cleaning up (`running`
  with the lock free), no or a stale off-machine backup, stale documents, series older than 10
  business days. The wrapper exits with the health check's code when that is non-zero, else with a
  failed fetch's.

Both log to `~/Library/Logs/autocall/` (outside the repository, so a refused start still leaves a
trace; launchd appends, the folder must exist). Both set `UV_FROZEN=1`. launchd does not read the
shell profile: the paths are absolute and `PATH` is set in the plists. They are written for a home folder
`/Users/me` and the repository in `~/Projects/autocall-structuring`: rewrite them before installing.

The run lock, sleep and priority.

- Lock. `results/.refresh.lock` carries an `flock(2)` lock (`src/autocall/runlock.py`). The kernel
  keeps it while its holder lives, however long the holder sleeps or is suspended, and drops it the
  moment the holder dies (SIGKILL, power cut). Liveness is therefore the lock, not a pid and an age:
  `scripts/health_check.py` and `running_elsewhere` in `scripts/refresh.py` read a `running` status
  written on this machine (`host: local`) through the lock. Lock held: `running, lock held`, the run
  is alive whatever the age of its status (a laptop asleep for ten hours). Lock free with a
  `running` status: the run is dead, at once (the next full run repairs its leftovers, `repairs`).
  The 6-hour rule remains for a status that comes from GitHub, where no lock exists. Probing the lock
  opens the file read-only and takes a shared lock for an instant; it writes nothing, so the health
  check stays read-only. The file is created empty by the first run (before the status file),
  git-ignored and never deleted; the holder writes a one-line record into it (pid, start time,
  purpose) that the refusal messages quote. Who holds it: `uv run python -m autocall.runlock`
  (exit 0 free, 1 held) or `lsof results/.refresh.lock`.
- Who takes it. A full `scripts/refresh.py` run for its whole run, `--only STEP` too (a dry run
  neither takes it nor is refused), and non-blocking, refusing to start while it is held:
  `scripts/fetch_data.py fetch` and `build`, `scripts/backup_raw.py backup` and `restore`,
  `scripts/calibrate_market.py` (since 2026-10-27; the refresh's own calibrate step runs it as a child
  that inherits the refresh's lock through `AUTOCALL_RUNLOCK_HOLDER`). A refused
  `refresh.py` exits 1 (status `failed`, `refused`, reason `start: ...`, no status file written); a
  refused `fetch_data.py`, `backup_raw.py` or `calibrate_market.py` prints one line to stderr, writes
  nothing and exits 75.
  `fetch_data.py health`, `backup_raw.py verify` and `health_check.py` take nothing. One exception
  to "refuse at once": a full refresh started with `--lock-wait-minutes N` (the refresh wrapper
  passes 15) waits up to N minutes, writing nothing, while the lock is held by a writer that is not
  a refresh, then starts. launchd starts every job missed while the Mac slept at wake-up, so the
  Monday slot and the daily fetch (a few seconds under the lock) often start together; without the
  wait the slot would be refused and lost until the next retry slot (a test with a 3-second holder
  reproduced the refusal; the launchd behaviour itself is the documented one, not
  observed here). A refresh already running is refused at once, wait or not; `--only` never waits.
  "Already running" means a `running` status on this machine whose run holds the lock (the lock's
  record names the status's pid): a `running` status left by a refresh that died, while a short
  writer holds the lock, no longer counts as a refresh running, and the slot waits for that writer
  like any other (since 2026-10-30).
- Children of a run. The refresh runs `scripts/calibrate_market.py`, the analysis scripts and pytest
  as subprocesses; a subprocess does not inherit the lock descriptor and cannot take an flock its
  parent holds, so the refresh exports `AUTOCALL_RUNLOCK_HOLDER=<its pid>`. A script that takes the
  lock through `runlock.hold()` recognises it (the variable names the process the lock file names as
  its holder, alive, and the lock is really held) and goes on; any other process is refused. An
  orphan whose parent died finds the lock free and takes it. The app and a Python session writing
  under `data/` by hand do not take it: the lock is advisory. The subprocesses of a run never get
  `AUTOCALL_BACKUP_DIR` or `AUTOCALL_PING_URL` (`CHILD_ENV_DROPPED` in `scripts/refresh.py`): the
  pytest gate computes health-check rows, and an unplugged backup disk named in the plist would
  otherwise fail the gate and with it the refresh.
- Sleep. The refresh wrapper starts `/usr/bin/caffeinate -i -w <pid>` beside the refresh: the Mac
  does not go to idle sleep while the refresh runs, and `caffeinate` exits with it. It does not
  prevent the sleep caused by closing the lid, or a battery running out: a run suspended that way
  resumes when the Mac wakes and its lock stays held meanwhile, so neither the health check nor a
  second refresh mistakes it for a dead run. Not measured: what a multi-hour suspension does to the
  network connections of a fetch in progress (a failed fetch fails the run cleanly, and the next
  slot reruns it). Measured on 2026-10-27: the subprocess timeouts and the run's deadline are
  counted on clocks that stop while the Mac sleeps (`time.monotonic`, `time.perf_counter`), so a
  sleep does not use up a budget but stretches the wall time. The refresh of that day recorded
  3,384 s (`duration_seconds`) between a start and a finish 84 minutes apart: the Mac slept about
  27 minutes during `run_model_risk.py`. `--deadline-minutes` is therefore not a wall-clock bound
  across a sleep.
- Priority. The refresh agent runs with `ProcessType` Standard and `Nice` 10, `LowPriorityIO` kept
  (it was `Background`, which maps to `taskpolicy -b`). Measured once: the local-volatility
  benchmark takes 5.7 to 6.1 s at normal priority against 17.7 to 28.5 s under `taskpolicy -b`, so
  the Background class would stretch the refresh (about 49 minutes of analyses, section 11) by a comparable factor (an
  extrapolation from that one benchmark: the refresh itself was not timed under either class). **To be confirmed at
  activation**: Nice 10 still yields to whatever is running in the foreground, but a long
  refresh will compete with it for the CPUs; set `ProcessType` back to `Background` (and drop `Nice`)
  to trade the refresh's duration for a quiet Mac.

Before installing: macOS protects `~/Desktop` (privacy, TCC), and a job started by launchd may be
refused access to a repository there ("Operation not permitted" in the error log; hypothesis, not
tested). Move the repository first, then rewrite the paths of both plists:

```
mkdir -p ~/Projects
mv /path/to/autocall-structuring ~/Projects/autocall-structuring
cd ~/Projects/autocall-structuring
sed -i '' "s#/Users/me#$HOME#g" ops/launchd/com.autocall.refresh.plist ops/launchd/com.autocall.healthcheck.plist
uv sync --frozen --reinstall          # the environment's entry points hold absolute paths
uv run pytest -o addopts="" -q        # the suite still passes from the new place
```

Install, test, verify (by hand):

```
mkdir -p ~/Library/Logs/autocall
cp ops/launchd/com.autocall.refresh.plist ops/launchd/com.autocall.healthcheck.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.autocall.refresh.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.autocall.healthcheck.plist
launchctl kickstart -k gui/$(id -u)/com.autocall.healthcheck        # access test: should exit 0 or 2 within a minute
launchctl kickstart -k gui/$(id -u)/com.autocall.refresh            # wrapper test (see below)
make ops-doctor                                                     # read-only check of the installation (below)
```

`make ops-doctor` (`scripts/ops_doctor.py`) replaces the manual sequence of `plutil -lint`,
`launchctl print`, `grep "last exit"`, `tail` of the logs and a look at the status file. One row per
question: each installed plist identical to its copy under `ops/launchd/` and accepted by
`plutil -lint` (different: WARN, as expected once the installed copy carries `AUTOCALL_BACKUP_DIR`);
each agent loaded, with its state, runs and last exit code (non-zero other than 75 and 2: FAIL); the
paths inside the installed plists are this repository's; the uv the agents use exists and prints the
version the workflows pin; the log folder, the size of each log and any "Operation not permitted";
the repository location (WARN under `~/Desktop`, `~/Documents` or `~/Downloads`, or in a cloud-synced
folder); a Time Machine destination; the off-machine backup (section 9); the last refresh; free disk;
`uv.lock` last committed more than 13 months ago and the Python minor within 12 months of its end of
life (WARN, section 6); a change under `data/processed/`, `results/history/` or
`results/timeseries.csv` not committed and last written more than 30 days ago (WARN, `git status`
with `--no-optional-locks`: the mtime of the oldest changed file, a lower bound of its age). Exit 1
on a FAIL row, 0 otherwise; `--json` prints the whole table. It is strictly read-only: its only
`launchctl` call is `print`, it writes no file and uses no network. The test suite stubs
`launchctl`, `plutil`, `tmutil` and `xattr` (`tests/test_ops_doctor.py`): only `make ops-doctor`,
run by hand, calls them for real. Not yet run against an installed agent
(none is installed).

Within 5 days of an ok run the kickstarted refresh does nothing ("nothing to do" in the log): it
tests the access to the repository, the network wait, the backup and the health check, not a full refresh.
A full run from a terminal: `ops/run_refresh.sh --skip-if-ok-within-days 0` (about an hour: the
offline refresh of 2026-10-27 took 56 minutes, plus the fetch, section 11; the arguments are passed
on to `scripts/refresh.py`). After the first Monday slot, `make ops-doctor` again: the `agent`
rows show the last exit code, the `last refresh` row the status, age and valuation date of
`results/refresh_status.json`; after a scheduled run its sources must read `ok`, not `skipped` (the
`refresh` row of `scripts/health_check.py` notes a run that fetched nothing).

An error log saying "Operation not permitted" (the `logs` row of `make ops-doctor` fails on it) means
the access was refused: move the repository (above) and `kickstart` again. Granting Full Disk Access to `/bin/bash` would also lift it, but
for every shell script on the Mac: not recommended. Uninstall, or reload after editing a plist:

```
launchctl bootout gui/$(id -u)/com.autocall.refresh
launchctl bootout gui/$(id -u)/com.autocall.healthcheck
rm ~/Library/LaunchAgents/com.autocall.refresh.plist ~/Library/LaunchAgents/com.autocall.healthcheck.plist   # the installed copies only
```

A slot missed while the Mac was asleep starts when it wakes up; one missed while it was powered
off is retried by the next slot (Tuesday, then Wednesday), and a week with the Mac off on all
three loses no data (the Eurex API lists about 21 business dates; four missed weeks do lose
dates). Nothing is committed by this route: `git status` shows what a refresh changed, and the
commit is made by hand. Until then the off-machine backup (section 9) copies `data/processed/`,
`results/history/` and `results/timeseries.csv`, and `make ops-doctor` warns (row `uncommitted
data`) once the oldest uncommitted change there was written more than 30 days ago.

One route at a time. Both routes write the same files (`data/processed/*.csv`,
`results/timeseries.csv`, `results/history/<date>/`, `results/refresh_status.json`): running
both refreshes each date twice, and the next manual push conflicts with the bot's commit. As of
2026-10-26 launchd is the only route that can run (no GitHub repository). To switch to GitHub:
unload both agents (`launchctl bootout`, above), commit and push, run the workflow once by hand
(Actions -> refresh -> Run workflow) and read its duration before relying on the schedule
(section 8, row "GitHub Actions"); on the Mac, `git pull` before reading results. To switch back:
disable the workflow (Actions -> refresh -> Disable workflow, or `gh workflow disable refresh`),
`git pull`, then `launchctl bootstrap` both agents again.

## 4. Reading `results/refresh_status.json`

| Field | Meaning |
|---|---|
| `status` | `ok` or `failed` (`ok` also when the documents are stale: see `docs`); `running` while a run is under way, with `pid`, `detail` and `previous_run` (status, valuation date, finish time and reason of the run before): a `running` status with `results/.refresh.lock` free is a run killed without cleaning up (SIGKILL, power cut), which `scripts/health_check.py` fails at once and the next run repairs (`repairs`); with the lock held it is a run alive, whatever its age (section 3); only a status written by GitHub (`host: github-actions`) is judged by the 6-hour rule |
| `reason` | first failed step and its message (`null` when ok); an interrupt reads `<step>: interrupted (KeyboardInterrupt)` or `(Interrupted: signal SIGTERM)`. A failure of the start itself (the startup repairs, the write of the `running` status, the log folder) reads `start: <exception>`, with a failed step `start`, the status file and the failure record written. A run refused before writing anything (the run lock held by another process, a `--date` older than the newest snapshot) writes no status file and no file but the empty lock file: its reason is printed only (`start: ...`, `calibrate: ...`) and the exit code is 1 |
| `repairs` | what the run fixed before staging, left by a killed run (`startup_repairs`: a publish killed in the middle rolled back from `results/.refresh-publish.json`, or finished when the journal says it had committed; a `results/<dir>` renamed back from `<dir>.previous`, staging folders of dead processes deleted, a pointer naming another date than the published `calibration.json` reset); a `results/history/.<date>.tmp-<pid>` folder that no journal names is reported, never deleted. A rollback that fails stops the run at its start (`start: ...`, the journal kept) |
| `interrupted_after_publish` | present only when an interrupt (or an error) arrived after the commit point of `publish`: the run is `ok` and its results are published; the field says what interrupted it, and the next run's startup repairs finish the clean-up it cut short |
| `logs` | `results/logs/<run start>/`: the full output of every subprocess of the run (`calibrate_market.log`, one per analysis script, `pytest.log`; git-ignored, the newest 20 runs kept, older run folders deleted at the start of a run) |
| `accepted_checks` | post-checks a human accepted for this run (`--accept-coupon-drift`), also written to `archived.json` |
| `up_to_date` | `true` when the valuation date was already published and nothing was redone |
| `valuation_date` | Eurex business date the results describe |
| `started_at`, `finished_at`, `duration_seconds` | UTC |
| `steps` | one record per step (`fetch`, `build`, `health`, `calibrate`, `analyses`, `checks`, `docs`, `publish`): `status` (`ok`, `skipped`, `failed`, `planned` for a dry run, `stale` for a `docs` step whose rendering failed), `seconds`, `summary` or `detail` (failed steps carry the tail of the subprocess output or the renderer's problems with their template lines, unexpected exceptions a traceback). The `docs` summary lists the documents rendered and those that changed; the `publish` summary says which were `written` or `unchanged`, and carries `note_docx` when `docs/note.md` changed |
| `sources` | per source: `status` (`ok`, `degraded` for a Yahoo stock or `SX5T.Z` not served while `^STOXX50E` was, `failed`, `skipped`), what the fetch wrote (`eurex`: business dates attempted and those with files written), the live health detail and last date |
| `checks.health` | live source results and the offline checks (`local`), each with `passed` and `detail` |
| `checks.post` | `calibration_rmse`, `arbitrage`, `coupon_drift` (difference in bp, `limit_bp` for the `gap_days` to the previous row, the 5y ATM vol move in points and the 5y zero rate and dividend yield moves in bp, `explained_by`, previous row date, `accepted` when a human accepted it), `valuation_dates`, `tests` (files gated and pytest's own summary line) |
| `checks.analyses_outputs` | outputs checked per analysis script |
| `docs` | the documents after this run: `ok` (`rendered`, `changed`, `written`; `updated_by: --only docs` and `updated_at` after an in-place render), `stale` (rendering failed: `failed_on`, `problems` with template file and line, and per document its `banner` (`added`, `kept from an earlier refresh, failure date updated`, or none when the file does not exist) and the valuation date it still `shows`), or `unchanged` (nothing written, nothing stale). A run that renders nothing (up to date, or failed before `docs`) reads the banners on disk and carries the `problems` and `failed_on` of the run that left them |
| `command`, `host`, `python` | provenance; `host` is `local` or `github-actions`, never the machine name |

`results/refresh_failure.json` is written next to it by a failed run and deleted by the next ok
one: `status`, `failed_step`, the first line of `reason`, `started_at`, `finished_at` and the
`attempted_valuation_date`, no result. The GitHub route commits it on a failed run (section 2).

`uv run python scripts/health_check.py` prints one table (sources, snapshot age, every processed
series, the informational data-quality rows, the last refresh, the documents, the consistency of
the pointer with the published metrics; a multi-line detail shows its first line, `--json` keeps
it whole) and exits 1 on any failed row; a warning row (`WARN`: stale documents, a published
date that differs from the last ok status after a step run by hand, or no backup destination)
keeps 0 unless `--warnings-exit-code N`. `--no-network` keeps it offline. The `refresh` row fails
when the status file is missing, `failed`, older than 10 days, `running` with the run lock free
(section 3; for a status written by GitHub: `running` for more than 6 hours), or when
`results/refresh_failure.json` is newer than it; a `running` status with the lock held is judged on
the run before it, whatever its age (`running, lock held`); it notes a run that fetched nothing
(`--skip-fetch`). The `consistency` row fails when `market_latest.json` names another date than
`results/metrics/calibration.json` (the app would price a snapshot the metrics do not describe),
except while a refresh is running (lock held; for a GitHub status, `running` for less than 6 hours:
its calibration moves the pointer before its publish step, so the daily 09:00 check during a slow
Monday run stays quiet). The `backup` row (section 9) reads `MANIFEST.json` of the backup
destination only: it fails when a complete Eurex date older than 7 days is missing from it or the
destination cannot be read (an unplugged backup disk included: whether that case should warn
instead is an open choice, section 9), and warns when `AUTOCALL_BACKUP_DIR` is not set. The `eurex archive`
row (section 11) fails on a gap in the archived Eurex dates or when the oldest session not yet
archived leaves the API within 5 business days, and warns within 10.
The launchd wrappers turn its exit code into a local notification (section 3). `results/history/<YYYYMMDD>/` holds, for each published
refresh, `metrics/*.json`, `figures_manifest.json` (name, sha256 and size in bytes of every
`results/figures/*.png` of that refresh; the PNG files are not archived, they are regenerable from
the code and the committed data) and `archived.json` (layout, file counts, sources). A folder in
the older layout (a `figures/` copy, no manifest) does not count as published: the next run of
that date re-archives it. `results/timeseries.csv` holds one row per refresh
(columns documented in the docstring of `scripts/refresh.py`; rates and vols are decimals, skews
in vol points) and feeds the coupon history chart of the app's Market tab once it has two rows.

## 5. When a source breaks

The status file names the source (`fetch` step) or the check (`health` step). The processed
series stay as they were, the app shows the last good snapshot with a stale warning after 10
business days, and nothing is interpolated. Then:

| Source | Adapter | Expected failure signature | Replacement (details and prices in `docs/data_sources.md`) |
|---|---|---|---|
| Eurex website statistics (OESX settlements, FEXD, FESX) | `src/autocall/data/eurex_api.py` | overview without `tradingDates` or `dataRows`, HTTP 403/429, JSON replaced by HTML | Databento `XEUR.EOBI` statistics schema (settlements since 2025-03-10, from USD 199/month); Deutsche Boerse Marketplace / Canari (model-fitted, 2019+); OptionMetrics IvyDB Europe via WRDS (2002+, academic) |
| STOXX files (`h_v2tx`, `h_v6i*`, `h_3msx5e/t`, `h_sx5edd`) | `src/autocall/data/stoxx_files.py` | HTTP 302 to a login page, 403, or an unparsable body | STOXX historical-data licence (the only compliant route for SX5T and post-2016 SX5E); for VSTOXX, the Internet Archive holds `h_v2tx.txt` captures to 2026 but not the sub-indices |
| Yahoo `^STOXX50E`, `SX5T.Z`, `TTE.PA`, `MC.PA`, `SAN.PA` | `src/autocall/data/yahoo.py` | yfinance exception or empty history (rate limiting, symbol change). Only `^STOXX50E` fails the fetch (`yahoo.CRITICAL_SYMBOLS`); a stock or `SX5T.Z` not served marks `sources.yahoo.status: degraded`, the build keeps that stock's rows in `basket_closes.csv` as they are, and the `series basket_closes` check (its stalest ticker, 10 business days) fails the health step if the outage lasts; a stock with no row on disk either stops the basket build without writing. `SX5T.Z` (frozen since 2015-12-17) is fetched once, when no archive of it exists | indices: the official STOXX 3-month files already carry the recent closes, a licence or a paid index-data vendor for the long history; stocks: the committed `basket_closes.csv` keeps the history built so far, a Euronext end-of-day licence or a paid equity-data vendor to extend it |
| ECB `YC`, `EST` | `src/autocall/data/ecb.py` | HTTP 5xx, a title no longer saying "continuous compounding", an empty CSV | documented SDMX API, outages are short; Bundesbank BBSIS as a pre-2004 backfill |

A new adapter keeps the processed-file contract (`autocall.data.store.CONTRACTS`, and
`autocall.data.build.BASKET_CONTRACT` for the basket) and the
health function signature (`health(transport, today) -> {"ok", "detail", "last_date"}`), and
goes through `store.merge_series`, which refuses to shrink a file. Record the fixtures of the
new source under `tests/fixtures/data/` and mark live tests `network`.

## 6. Yearly dependency bump

Once a year (or when a security advisory arrives), on the Mac:

```
uv lock --upgrade                       # new resolution within pyproject.toml bounds
uv tree --frozen --depth 1                                                   # macOS: torch X
uv tree --frozen --depth 1 --python-platform x86_64-unknown-linux-gnu        # Linux: torch X+cpu
uv sync                                 # deliberate: UV_FROZEN must not be set for this one
uv run pytest                           # whole suite, including the Streamlit tests (addopts adds -q)
make check                              # ruff and pyright offline, as tests.yml runs them (needs node on PATH)
make test-linux                         # the tests.yml path on Linux x86_64 in Docker, from git archive HEAD
uv run python scripts/refresh.py --skip-fetch --skip-analyses --dry-run
uv run python scripts/refresh.py --force --skip-fetch     # re-run the analyses on the current snapshot
```

`uv.lock` holds two torch entries since 2026-10-26: PyPI for macOS and Windows, the PyTorch CPU
index (`https://download.pytorch.org/whl/cpu`, explicit, torch only) for Linux. The two `uv tree`
lines must show the same torch version; if the CPU index lags a new PyPI release, the forks can
differ: re-lock later or bound torch in `pyproject.toml`.

Compare the new `results/metrics/pricing.json` with `results/history/<that date>/metrics/pricing.json`
of the same valuation date (same seeds). When numpy and scipy did not change version, the solved
coupon must be identical to the last bit. When one of them changed, the random stream or the
numerics may have moved and the two estimates are then independent draws: with `SE` the
`coupon_solved_stderr` of either run, `z = (coupon_new - coupon_old) / (sqrt(2) x SE)` must satisfy
`|z| <= 2` (the old criterion, a difference within one SE, rejects a sound upgrade about one time in
two). Beyond, understand the difference before committing `uv.lock`:

```
uv run python -c "import json, math, sys; d = sys.argv[1]; a = json.load(open(f'results/history/{d}/metrics/pricing.json')); b = json.load(open('results/metrics/pricing.json')); se = max(a['coupon_solved_stderr'], b['coupon_solved_stderr']); z = (b['coupon_solved'] - a['coupon_solved']) / (math.sqrt(2) * se); print(f'difference {1e4 * (b[\"coupon_solved\"] - a[\"coupon_solved\"]):+.2f} bp, z = {z:+.2f}', 'identical' if a['coupon_solved'] == b['coupon_solved'] else '')" 20261023
```
 Python is pinned to 3.13 in
`.python-version` and `pyproject.toml`; moving to a new minor is a separate, deliberate change
(`uv python install`, update both files, re-run the above). GitHub-hosted actions are pinned in
the three workflows (`tests.yml`, `refresh.yml`, `sources-probe.yml`): `actions/checkout@v7`,
`astral-sh/setup-uv@v10.3.2` (an exact release) and `actions/upload-artifact@v7`. Dependabot
(`.github/dependabot.yml`, ecosystem `github-actions`) proposes their updates in one grouped pull
request a month once the repository is on GitHub; it moves the actions only. The uv version,
`version: "0.11.7"` of `setup-uv` in the three workflows and `UV_VERSION` in
`ops/run_tests_linux.sh` (`tests/test_workflows.py` checks that they agree; the Mac's
`uv --version` printed 0.11.7 on 2026-10-26), is reviewed by hand once a year; every scheduled
command runs frozen (`UV_FROZEN=1` in the workflows and the launchd plists, `uv run --frozen` in
the Makefile and the wrappers), so a newer uv cannot re-lock `uv.lock` by itself. After a uv
upgrade on the Mac, bump every pin in the same commit. `make ops-doctor` warns when `uv.lock` was
last committed more than 13 months ago and when the Python minor is within 12 months of its end of
life (`PYTHON_EOL` in `scripts/ops_doctor.py`).

## 7. Known limitations

- No GitHub repository yet: the Actions route is unverified end to end. The launchd route is
  written and its wrappers are tested with a stub `uv` (`tests/test_refresh.py`), but it is not
  installed (section 3).
- `scripts/run_validation.py` reads the raw Eurex chains of the snapshot's own valuation date
  (section 2): `validation.json` can be regenerated for a snapshot only while its raw chains are
  on disk, and a bare checkout never has them.
- The worst-of basket (`data/processed/basket_closes.csv`) is fetched and built by the data
  layer since 2026-10-26 (Yahoo `TTE.PA`, `MC.PA`, `SAN.PA`); `load_basket_history` reads it
  and nothing else, and raises with the fetch/build commands when it or a ticker is missing.
  Its contract is registered in `autocall.data.store.CONTRACTS` (`build.BASKET_CONTRACT` is that
  entry), so both the refresh's health step and `scripts/health_check.py` (row
  `series basket_closes`, judged by its stalest ticker) check it.
- The `checks` step runs every `tests/test_*.py` but `SLOW_TESTS` in `scripts/refresh.py`, empty
  since 2026-10-27 (`tests/test_app.py` runs in the gate, section 11); a new test file is gated
  without editing the refresh. A failing test stops the weekly refresh at `checks` (correctly) and
  publishes nothing (on GitHub the run still commits `data/processed/`, section 2);
  `--skip-tests` bypasses the gate.
- A template that no longer renders does not stop the refresh (section 1, "Documents"): the
  documents keep the text of the last successful render under a stale banner until a human
  fixes the template or the metrics code. As of 2026-10-26 the result-dependent wording of the
  templates is chosen by conditional blocks and the assertions check the product spec and configuration only
  (section 8, row "Document templates"), so a new valuation date alone is not expected to make
  the documents stale (not measured on a run); a renamed metrics key, a changed product spec or
  a value of a kind no block covers is. The app's freshness banner names stale documents, and
  the `docs` row of `scripts/health_check.py` raises a warning from the banners on disk.
- A run deletes its own staging folder `results/.refresh-<timestamp>-<pid>` and its own
  `results/*.previous` and `results/history/*.previous` at the end, whatever its outcome. What a
  run killed without cleaning up (SIGKILL, power cut) leaves is repaired by the next full run
  before it stages anything (`startup_repairs`): a publish killed in the middle is rolled back from
  its journal `results/.refresh-publish.json` (or, killed after its commit point, its clean-up is
  finished), staging folders whose process no longer exists are deleted, a `results/<dir>` missing
  while `results/<dir>.previous` exists is renamed back (left by a version without the journal),
  likewise a history folder, and a pointer naming another date than the published
  `calibration.json` is reset to it; a `results/history/.<date>.tmp-<pid>` folder that no journal
  names is only reported (`repairs` in the status file). `.gitignore` lists all of them (the journal
  under `results/.refresh-*`, with `results/history/*.previous`, `results/**/*.tmp` and
  `results/logs/`), so a crash leftover is never committed. It also lists
  `results/history/*/figures/`, the PNG copies of the older layout.
  `scripts/refresh.py --only publish` runs no startup repairs and refuses to start over a journal
  (nothing moved): a full run repairs it first.
- `.gitignore` also excludes secrets (`.env*`, `*.pem`, `*.key`, `credentials.json`,
  `.streamlit/secrets.toml`; `.streamlit/config.toml` stays tracked), the launchd logs of the
  older plist (`ops/logs/*.log`; `ops/logs/.gitkeep` stays tracked; the agents now log to
  `~/Library/Logs/autocall/`) and `docs/node_modules/`.

- The run lock is advisory (section 3): it stops the scripts that take it, not a process that does
  not. The app and a Python session writing under `data/` or `results/` are not stopped by it, and
  a refresh running during such a write is not stopped either (`scripts/calibrate_market.py` takes
  it since 2026-10-27, section 3). Nothing here checks that the destination of `AUTOCALL_BACKUP_DIR` is on another disk or
  another machine: that is a choice made when setting it, and the manifest only says what was copied.

## 8. Ten-year maintenance

`uv.lock` pins every package, so nothing changes by itself on the code side; what breaks is
outside: sources, the scheduler, the toolchain. Every failure but a render error stops the
refresh before `publish`, so the live results stay the last good ones and the app labels them
stale after 10 business days; a render error publishes the metrics and leaves the documents
stale (section 1, "Documents"). Two places reveal it: `results/refresh_status.json` (`status`, `reason`, and
`sources.<name>.status`; `results/refresh_failure.json` after a failed GitHub run) and
`uv run python scripts/health_check.py` (exit 1 on any failed row, a warning for stale
documents). Alerting: on the GitHub route the failure e-mail of the refresh job (stale documents
and degraded sources: a `::warning::` annotation on a green run, no e-mail); on the launchd
route the wrappers of section 3 show a local macOS notification when the refresh or the health
check exits non-zero, and the daily health-check agent catches a refresh that never ran. Both
are written, neither is installed as of 2026-10-26: until then nothing alerts and the health
check must be run by hand. Most likely first:

| What breaks | How it shows | Fix path |
|---|---|---|
| Document templates against new results or renamed keys (`docs/templates/*.tmpl`; as of 2026-10-26 the result-dependent words, such as the rows of `validation.json: vanilla_repricing_252.failed_inside_2sd` (rows inside the moneyness band of two standard deviations of the forward, `|ln(K/F)| <= 2 sigma_ATM sqrt(T)`, whose error exceeds max(3 SE, the 0.1 vol point equivalent)), the verdict and signs of `validation.json: timestep_convergence.pricing_check_comparison` or a validation check passed or failed, are chosen by conditional blocks, which `tests/test_render_docs.py` perturbs one at a time; the template assertions check the product spec and the configuration the prose names, never a result) | the refresh publishes the metrics, the history folder and the timeseries row; the `docs` step is `stale`, the documents of `RENDERED_DOCS` keep their previous text under the stale banner, and `refresh_status.json: docs.problems` names each problem with its template line (a key gone, a value of another kind, a product-spec assertion) or the renderer's exception | edit the template (or the code that writes the metrics), commit it, and re-render from the live metrics, which are already current: `make docs` (or `scripts/refresh.py --only docs`), which rewrites the documents whole and removes the banners. Not measured: how often a weekly refresh produces a value no conditional block covers; the data and the metrics no longer wait for the template |
| Missed weeks against the Eurex window (Mac off, Actions disabled, a failing refresh left unfixed) | `refresh` row of `health_check.py` fails 10 calendar days after the last run, or at once when the last run failed; `snapshot` row fails beyond 10 business days; dates missing from `data/raw/eurex/` and `fexd_settlements.csv` | the API lists about 21 business dates (the oldest already answers empty): run `scripts/refresh.py` (or at least `scripts/fetch_data.py fetch --source eurex`, which archives every offered date not yet on disk) within four weeks; the daily agent of section 3 does the latter every morning once installed, so the Mac can miss a weekly slot without losing a date as long as it is on once in four weeks. On the GitHub route a refresh that fails after its `fetch`, `build` and `health` steps still commits `data/processed/` (section 2), so the processed rows survive, but the raw OESX chains do not: a date whose calibration never wrote `market_<date>.json` is lost once it leaves the window, and a refresh failing at `fetch`, `build` or `health` four weeks running loses those dates exactly like a Mac left off; on the launchd route `data/raw/` and `data/processed/` keep what fetch and build wrote whatever the later steps did. Dates already out of the window are lost for good from the free source; Databento `XEUR.EOBI` backfills to 2025-03-10 (paid) |
| GitHub Actions itself (private repository) | no new `refresh <date>` commit; the Actions tab and the billing settings show the spent quota; the `refresh` row of `health_check.py` after a `git pull` | GitHub Free includes 2,000 Actions minutes a month for private repositories and blocks usage once they are spent when no payment method is on file (docs.github.com, "GitHub Actions billing", read 2026-10-26). The refresh duration on a runner has not been measured (the job allows 300 minutes; on the M4 the offline refresh takes about 56 minutes, section 11, and a runner is assumed 3 to 5 times slower, an estimate): read it from the first manual run before relying on the schedule; if it does not fit, set a budget, run the refresh on the Mac (section 3), or attach the Mac as a self-hosted runner (free). Scheduled runs can be delayed or dropped under load and run on the default branch only; in a public repository they are disabled after 60 days without activity (same docs, "Events that trigger workflows") |
| Eurex endpoint itself (undocumented: new URL, HTML instead of JSON, 403/429) | `fetch` step failed, `sources.eurex.status: failed`; `source eurex` row of `health_check.py` | adapter `src/autocall/data/eurex_api.py`; replacement sources in section 5 |
| STOXX file gating (302 to the login page, as the full-history `h_sx5e.txt` already does) | `fetch` failed with `sources.stoxx.status: failed`; `source stoxx` row; after 10 business days the `series` rows of `health_check.py` for `vstoxx_term_structure`, `sx5e_dividend_points` and `sx5t_history` fail too | `scripts/refresh.py` skips no STOXX file (only a Yahoo stock or `SX5T.Z` can be `degraded`, section 5): a permanently gated STOXX file blocks every refresh until code changes (licence and credentials in `stoxx_files.py`, or remove the gated series from the fetch and freshness gates and state it in `docs/data_sources.md`). The recent SX5E closes survive through Yahoo, but `autocall.data.build.build_sx5e_history` and the splice validation of `run_backtest.py` need the frozen `data/raw/stoxx/hbrbcpe.txt`: on the Mac the local copy stays, on a bare GitHub runner it is fetched in every run, so gating that file stops both there until they stop requiring it. The historical-terms backtest only uses launch dates whose five-year life is over, so a frozen VSTOXX or dividend-points series reaches it five years later |
| yfinance against a Yahoo change (rate limit, cookie or endpoint change, symbol rename) | `sources.yahoo.status: failed` when `^STOXX50E` is not served (yfinance exception or empty history), `degraded` for a stock or `SX5T.Z`; `source yahoo` row; a basket stock with no archive and no row in `basket_closes.csv` either stops the basket build without writing | `uv lock --upgrade-package yfinance`, then `uv run python scripts/fetch_data.py health` and `uv run pytest tests/test_data.py --run-network`. A history Yahoo re-adjusts after a split is guarded by `store.merge_series`: accepted automatically for a basket stock only as a whole-series replacement carrying every date on disk, by a human for `sx5e_history.csv` and `sx5t_history.csv` (`fetch_data.py build --accept-revision FILE`); otherwise `RevisionError`, nothing written, the build fails. Every revision is appended to `data/processed/build_checks.json` and shown by the informational `quality vendor_revisions` row of `health_check.py`: inspect before committing. A stock Yahoo stops serving leaves the source `degraded` (section 5) until the basket freshness check fails |
| ECB API change (base URL, SDMX format, series key, compounding wording) | `sources.ecb.status: failed`; `source ecb` row (the health check also fails if the series title stops saying "continuous compounding"; a switch of `OBS_VALUE` from percent to decimals fails the `build` step with `UnitChangeError`, the health check does not read `UNIT`); `CERTIFICATE_VERIFY_FAILED` if the certificate chain moves | `BASE_URL` and the keys in `src/autocall/data/ecb.py`; for TLS `uv lock --upgrade-package certifi` (declared in `pyproject.toml`); the Bundesbank BBSIS Svensson Bund curve as a replacement (no adapter yet, `docs/data_sources.md`) |
| Python, numpy, torch and the other locked packages | nothing until someone runs `uv lock --upgrade`; then the tests or the `checks` step of the next refresh fail, or the solved coupon moves beyond its standard error (section 6) | yearly bump of section 6. Python 3.13 receives security fixes until about October 2029 (PEP 719): move to a newer minor before then (`.python-version`, `requires-python`, re-lock, full re-run). uv is pinned in both workflows (`version: "0.11.7"`) and every scheduled command runs frozen (section 6) |
| macOS and launchd (OS upgrade, `uv` moved, privacy prompts) | `launchctl print gui/$(id -u)/com.autocall.refresh` shows the last exit code; `~/Library/Logs/autocall/refresh.err.log`; a notification of the daily health check; `refresh` row of `health_check.py` | the plists use absolute paths (`~/.local/bin/uv`, the repository): edit them after a move (`which uv`, the `sed` line of section 3), then `launchctl bootout` and `bootstrap` again. Hypothesis, not tested: macOS privacy protection of `~/Desktop` may deny a launchd job access to the repository ("Operation not permitted" in the error log, which lives outside the repository for that reason); section 3 moves the repository out of `~/Desktop` before installing. If the access is refused, neither agent can run, so no notification comes either: the first `kickstart` of section 3 is the test |
| A coupon drift the post-check cannot explain (`checks.post.coupon_drift` failed: the solved coupon moved by more than its limit, 150 bp x sqrt(weeks since the previous timeseries row) capped at 300 bp, while neither the 5y ATM vol moved by more than 3 points nor the 5y zero rate or dividend yield by more than 50 bp) | the refresh fails at `checks`, `reason` says "needs human review"; nothing is published, and every later run compares with the same previous row, so it fails again until reviewed | review: compare `results/refresh_status.json: checks.post.coupon_drift` (difference, limit, the moves) with the staged inputs of the run (`results/logs/<run start>/` holds the scripts' output) and the market (spot, rates, dividends of the new snapshot against the previous history folder); a drift explained by the market, or by a code change made on purpose, is accepted for that valuation date only: `uv run python scripts/refresh.py --accept-coupon-drift <valuation date>`, recorded in the status file (`accepted_checks`) and the history folder (`archived.json`). A drift explained by a bug is fixed in the code, never accepted |
| A wholesale vendor revision of a STOXX, ECB or Eurex file (more than 5 % and at least 10 rows of the file on disk revised: a unit or base change, a rebased series), or a value outside the plausibility bounds of its contract, or a unit change (values about 100 times or 1/100 of those on disk on the revised overlap or the new dates: ECB curve and ESTR, FEXD, dividend points, SX5T, SX5E) | the `build` step fails with `RevisionError` (naming the file and the command that accepts it), `PlausibilityError` (naming the column and the first bad rows) or `UnitChangeError` (naming the file, the column and the factor); nothing is written | compare the new raw archive (`data/raw/<source>/<date>/`) with the processed file. A genuine revision carrying the whole history: `uv run python scripts/fetch_data.py build --accept-revision <file name>` applies it and logs it with `accepted` in `build_checks.json`, then re-run the refresh. A unit change (a VSTOXX in decimals, a rate in percent or in decimals) is fixed in the adapter, never accepted (`--accept-revision` does not waive `UnitChangeError`); a bound too tight for a genuine market move is widened in `autocall.data.store.CONTRACTS` with the reason. The basket's whole-ticker replacements (splits) stay automatic |
| Disk on the Mac (`data/raw/` is never pruned) | `du -sh data/raw` | measured on 2026-10-26: one Eurex business date 0.84 MB (about 4.2 MB a week), the STOXX folder of a fetch 1.6 MB, the Yahoo folder 4.1 MB (`period="max"` re-downloads whole histories; one symbol less now that `SX5T.Z` is fetched once), the incremental ECB pulls about 0.07 MB (a full ECB pull, 16.4 MB, happens once): about 10 MB a week, 0.5 GB a year, 5 GB after ten years (an estimate from one week's folders, not a measured trend). Policy, opt-in and never run by the refresh: STOXX, Yahoo and ECB folders older than 90 days are superseded by newer full files and can be compressed by hand, manifest kept, e.g. `tar -czf data/raw/yahoo/20261026.tar.gz -C data/raw/yahoo 20261026`, check with `tar -tzf`, then delete the folder; Eurex folders hold the only copy of chains the API no longer serves: compress them the same way if needed, never delete them, and keep an off-machine copy (section 9: one tar.xz of about 0.04 MB per date, 0.91 MB for 21 dates, measured on 2026-10-27). `yahoo.latest_close_series` and the builders read the newest folders only |

Repository growth (rule of 2026-10-26, in
`archive_results`, `scripts/refresh.py`). Before the change each published refresh copied the 9
metrics files and the 31 figures into `results/history/<YYYYMMDD>/`: the 2026-10-23 folder holds
4.58 MB (0.96 MB of JSON in 10 files with `archived.json`, 3.62 MB of PNG), measured on
2026-10-26. Git stores a file once per distinct content, so a figure identical to the previous
week's, and the live copy in `results/figures/` of the same refresh, add nothing; PNG files
barely compress (3.42 MB under zlib against 0.19 MB for the JSON). Upper bound under the old
rule if every figure changes every week: about 3.6 MB of new objects per refresh, about 190 MB a
year, about 1.9 GB after ten years (GitHub recommends at most 10 GB of `.git` on disk,
docs.github.com "Repository limits", read 2026-10-26); the working tree, where every history
folder stays checked out, would reach about 2.4 GB after 520 refreshes. Rule since
2026-10-26: a history folder keeps `metrics/*.json`, `figures_manifest.json` (name,
sha256, size of each figure) and `archived.json`, and no PNG; the figures stay regenerable from
the code and the committed data. Under that rule the JSON bound is about 0.19 MB of new objects
and 0.96 MB of working tree per refresh, about 0.5 GB of working tree after 520 refreshes.
`results/history/20261023/` on the Mac is still in the older layout (31 PNG copies, no manifest):
the refresh treats it as not published and re-archives it on the next run of that date
(`uv run python scripts/refresh.py --skip-fetch --skip-analyses --date 2026-10-23`), and
`.gitignore` keeps its `figures/` out of git meanwhile.

## 9. Off-machine backup and restore

Why. `data/raw/eurex/<YYYYMMDD>/` is the only copy of an option chain once its date has left the
API window (about 21 business days), `data/raw/` is git-ignored (licences), and nothing else copies
it: `tmutil destinationinfo` printed `No destinations configured.` and `git remote` lists nothing
(both read on 2026-10-27). A disk failure or a lost laptop would cost every Eurex date archived so
far, the frozen files that cannot be fetched again, and the archives of the STOXX 3-month files
(`data/raw/stoxx/<YYYYMMDD>/h_3msx5e.txt`, `h_3msx5t.txt`): each holds the three months before its
fetch, so it cannot be fetched again once those dates leave the window, and since 2026-07-24
`h_3msx5t.txt` is the only free source of new SX5T closes (Yahoo `SX5T.Z` stops on 2015-12-17). The
processed series keep the official rows after they leave the window (`build.keep_official_rows`)
and `results/history/<date>/` keeps the metrics of each published date, but the launchd route
commits nothing (section 3) and `repo.bundle` holds committed content only: until a
commit, that state exists in the working tree alone. The backup therefore copies it too.

What is copied, by `uv run python scripts/backup_raw.py backup` (or `make backup`), into the
existing folder named by `AUTOCALL_BACKUP_DIR`:

| Path in the destination | Content |
|---|---|
| `eurex/<YYYY>/<YYYYMMDD>.tar.xz` | one archive per complete Eurex date (`overview.json` and every expiry file it lists, plus every other file of the folder: the FEXD and FESX overviews, the fetch manifest), written to `.tmp`, read back and compared with the sources, then renamed; never rewritten |
| `eurex/<YYYY>/<YYYYMMDD>.v<N>.tar.xz` | a later version of a date whose folder gained or changed files after its backup (the fetch adds a product it could not get the first time, and records it in the folder's `manifest.json`): the whole folder again, immutable too; the earlier archives stay and are listed under `previous` in the manifest; `restore` uses the newest |
| `frozen/<path under data/raw>` | plain copies of what is frozen at the source: `stoxx/hbrbcpe.txt`, the legacy Yahoo chart JSON (`yahoo/*.json`), the first `SX5T.Z` archive (`yahoo/<date>/SX5T.Z.csv` and its meta file); never overwritten (a source that changes later is reported, the first copy kept) |
| `objects/<sha[:2]>/<sha256>.xz` | one xz stream per distinct content of a rolling STOXX file (manifest section `rolling`) or a working-tree file (section `worktree`), named by the sha256 of the uncompressed bytes, so two paths or versions with the same content share one object; written to `.tmp`, decompressed back and compared, then renamed; never rewritten. `xz -dc <object> > <file>` reads one by hand |
| `repo.bundle` | `git bundle create --all` of the repository (committed content only), replaced when older than 7 days |
| `MANIFEST.json` | sha256 and size of every archive, of every source file inside it, of every frozen file, of every object and the file it holds, and of the bundle; rewritten, atomically, only when its content changes |

Source by source (docs/data_sources.md for the sources themselves):

| Files | In the backup | Why |
|---|---|---|
| `data/raw/eurex/<date>/` | every complete date, archives | the API serves about 21 business dates |
| `data/raw/stoxx/hbrbcpe.txt` | frozen copy | frozen at the source (1986-12-31 to 2016-10-04) |
| `data/raw/stoxx/<date>/h_3msx5e.txt`, `h_3msx5t.txt` | every fetch, versioned objects (`rolling`) | three months at each fetch: not fetched again once their dates leave the window |
| `data/raw/stoxx/<date>/h_v2tx.txt`, `h_v6i1.txt` .. `h_v6i8.txt`, `h_sx5edd.txt` | no | full history at every fetch (1999-01-04+, 2015-12-18+) while STOXX keeps its open files; if it closes them, the processed series below are the copy that remains |
| `data/raw/yahoo/*.json`, the first `SX5T.Z` archive | frozen copies | cannot be fetched again (the legacy chart JSON of the original snapshot; Yahoo serves `SX5T.Z` only to 2015-12-17) |
| `data/raw/yahoo/<date>/*.csv`, the first `SX5T.Z` archive apart | no | `period="max"`: the whole history at every fetch |
| `data/raw/ecb/<date>/` | no | documented SDMX API serving the whole history (yield curve 2004-09-06+, euro short-term rate 2019-10-01+) |
| `data/processed/**` | every file, versioned objects (`worktree`) | official 3-month rows kept beyond the window, calibrated snapshots, settlements: committed by hand only on the launchd route |
| `results/history/**`, `results/timeseries.csv` | every file, versioned objects (`worktree`) | the metrics of each published date and their time series: the same |

Left out of the working-tree copy, as `.gitignore` does: hidden files and folders (the staging
`results/history/.<date>.tmp-<pid>/`), `*.tmp`, `*.previous` and `results/history/<date>/figures/`
(PNG copies of the older layout). Not copied, because the bundle or a run gives them back:
`results/metrics/` (byte copies of `results/history/<newest date>/metrics/`, `archive_results` in
`scripts/refresh.py`; identical for 20261023 on 2026-10-29), `results/figures/`, `results/tables/`
and the rendered documents (as last committed; the analysis scripts and `scripts/render_docs.py`
write them again), `results/logs/`, `results/refresh_status.json`, the run lock.

Still lost with the disk: commits made after the newest `repo.bundle` (at most 7 days old);
uncommitted changes outside `data/processed/`, `results/history/` and `results/timeseries.csv`
(code, tests, documents, configuration); a version of a working-tree file replaced before the next
backup ran (the backup runs after every refresh slot, section 3); the installed launchd agents and
the Keychain item of the ping (sections 3 and 10).

A date folder without `overview.json`, or missing an expiry file the overview lists, is skipped and
reported; the next backup takes it once it is complete. A date already backed up is compared with
its manifest entry by file names and sizes (no file is read): a new or resized file gives a new
archive version, a file gone from `data/raw` (or a folder incomplete now) is an error that names it
(the backup keeps it: `restore`), and no version is written while a file is missing. A rewrite that
keeps every size is not seen. The rolling and working-tree files are read and hashed at every run
(a same-size revision of a series is seen): a file whose sha256 differs from its manifest entry
gets a new current entry and object, the earlier ones stay under `previous` (nothing is pruned). A
rolling file gone from `data/raw` is an error that names it (the backup keeps it: `restore --to`);
a working-tree file gone is marked `gone_since`, reported, kept, not restored, and current again if
it comes back. A second backup writes nothing. Measured on
2026-10-27 on a scratch destination (load average 7.4 on 10 CPUs): 21 dates, 17.15 MB of sources,
0.91 MB of archives (18.8 times smaller), 2.3 s for the archives and the ten frozen files (6.5 MB
copied), and 3.9 s with the bundle (7.8 MB) through `uv run`. Measured on 2026-10-29 on a scratch
destination (load average 2.9 on 10 CPUs), the working tree of this repository: 54 files (32 under
`data/processed/`, 21 under `results/history/`, `results/timeseries.csv`), 11.91 MB, gave 54
objects of 2.29 MB (5.2 times smaller) in 3.0 s; the second backup wrote nothing (0.01 s),
`verify --deep` took 0.1 s and `restore --worktree-to` an empty folder gave back every sha256. A
refresh that rewrites every processed series and adds a history folder writes at most about that
much again at today's sizes (an estimate from this measurement, not a measured refresh).

The destination. Set `AUTOCALL_BACKUP_DIR` to a folder that already exists on another disk or
volume (an external disk, a network share, a cloud-synced folder): a path that does not exist, an
unplugged disk, is an error and nothing is created. The scheduled jobs do not read your shell
profile: add `<key>AUTOCALL_BACKUP_DIR</key><string>/Volumes/...</string>` to the
`EnvironmentVariables` dictionary of both installed plists (`~/Library/LaunchAgents`, not the
copies in the repository, which name no path of yours), then `launchctl bootout` and `bootstrap`
them again (section 3). For `make backup` or a terminal, `export AUTOCALL_BACKUP_DIR=...`. The
destination holds licensed raw data (Eurex, STOXX, Yahoo) and the processed series: keep it
private.

Until it is set: `backup`, `verify` and `restore` write nothing, print why and exit 1; the refresh
wrapper notifies `Backup failed (exit 1)` after every slot, and the health check shows `WARN` on
the row `backup` (the daily wrapper notifies on it). That is deliberate: no copy is a gap, not a
configuration. Once set, the `backup` row fails when a complete Eurex date older than 7 days is
missing from `MANIFEST.json`, which it reads alone (it opens no archive). It does not judge the
`rolling` and `worktree` sections: their freshness shows in the `backup` output of each slot.

Open choice: the backup disk unplugged. Once `AUTOCALL_BACKUP_DIR` is set, a
destination that does not exist makes the `backup` row FAIL with "destination ... does not exist
(volume not mounted?)": the manifest lives on that disk, so nothing can be checked. Consequences as
written: the health check exits 1 every day the disk is away (the wrappers notify on 1 and on 2
alike, `--warnings-exit-code 2`), the agents' last exit code becomes 1, which `make ops-doctor`
reports as a failed agent, and `backup_raw.py backup` itself fails and notifies after every refresh
slot. The alternative is a WARN for a destination that is not mounted, keeping FAIL for a mounted
destination that misses a date: quieter for a laptop whose disk is plugged in once a week, but a
disk never plugged in again would only ever warn. Not changed here; `scripts/health_check.py`
(`backup_row`) is where either choice is made.

Commands:

```
uv run python scripts/backup_raw.py backup                  # new Eurex dates, frozen, rolling and working-tree files, the bundle
uv run python scripts/backup_raw.py verify                  # sizes and sha256 of every file against the manifest
uv run python scripts/backup_raw.py verify --deep           # also read every archive member, decompress every object, list the bundle's refs
uv run python scripts/backup_raw.py restore --to DIR        # the data/raw layout under DIR (Eurex, frozen, rolling STOXX), sha256 checked
uv run python scripts/backup_raw.py restore --worktree-to DIR   # data/processed/, results/history/, results/timeseries.csv under DIR
```

`backup` and `restore` take the run lock and exit 75 while a refresh holds it; `verify` does not.
`restore` leaves a file that is already there with the same sha256, and refuses (exit 1, nothing
overwritten) when it differs; `--to` and `--worktree-to` may be given together, one is required. A
rolling or working-tree file comes back in its newest version; an earlier one is read by hand from
its object (`previous` in `MANIFEST.json`, then `xz -dc`).

Runbook: restore `data/raw` (the folder was deleted, the disk was replaced, or a file is damaged).

```
export AUTOCALL_BACKUP_DIR=/path/to/the/backup
cd "<repository>"
uv run python scripts/backup_raw.py verify --deep           # the backup itself is intact
uv run python scripts/backup_raw.py restore --to data/raw   # missing files come back, identical ones stay
uv run python scripts/backup_raw.py backup                  # the manifest and the folders agree again
```

If `restore` reports a file that exists with another content, compare it with the backed-up copy
(`restore --to` an empty scratch folder) before deciding which is right; it never overwrites.

Runbook: a processed series or a history folder is damaged or deleted on this machine. Restore the
working-tree copy into an empty scratch folder, compare, and copy back only what you decide:

```
mkdir /tmp/autocall-worktree
uv run python scripts/backup_raw.py restore --worktree-to /tmp/autocall-worktree
diff -r /tmp/autocall-worktree/data/processed data/processed     # and results/history, results/timeseries.csv
```

Runbook: new Mac (repository and data lost together). Install `uv` and git, plug the backup disk in, then:

```
export AUTOCALL_BACKUP_DIR=/path/to/the/backup
git clone "$AUTOCALL_BACKUP_DIR/repo.bundle" ~/Projects/autocall-structuring
cd ~/Projects/autocall-structuring
uv sync --frozen
uv run python scripts/backup_raw.py verify --deep
uv run python scripts/backup_raw.py restore --to data/raw
mkdir /tmp/autocall-worktree                                # an empty folder: the clone holds the committed versions
uv run python scripts/backup_raw.py restore --worktree-to /tmp/autocall-worktree
cp -Rp /tmp/autocall-worktree/. .                           # the backed-up state over the committed one (merges, overwrites)
git status                                                  # what the backup held beyond the last commit
uv run pytest -o addopts="" -q                              # the suite on the restored tree
```

`restore --worktree-to` the clone itself would refuse every file that changed since the last
commit (it never overwrites), hence the scratch folder and the copy. `results/metrics/`, the
figures, the tables and the documents stay as last committed; the newest published metrics are in
`results/history/<newest date>/metrics/`. Then reinstall the launchd agents (section 3: paths,
`AUTOCALL_BACKUP_DIR` in both plists, the optional ping of section 10 in the Keychain). The bundle
holds what was committed when it was made (at most 7 days old, and commits made after it are not in
it); uncommitted work outside the working-tree copy is lost. Verified on 2026-10-27: a scratch
backup of this repository, `verify --deep`, `restore --to` an empty folder (681 files, no sha256
difference against `data/raw`) and `git clone` of that bundle (commit `5e894b2`, no `data/raw`).
Verified on 2026-10-29: the working-tree copy of this repository restored into an empty folder (54
files, every sha256 equal, measurement above), the rolling files of `data/raw/stoxx/20261026/`
restored by `restore --to`, and the merge of `cp -Rp <folder>/. .` on scratch folders (macOS `cp`:
a file of the folder overwrites the one in place, the other files in place stay). Not verified: the
runbook on a second Mac, the `cp` over a real clone, and a launchd job writing to an external
volume (the first `kickstart` of section 3 is the test; macOS may ask for access to removable
volumes).

## 10. Optional dead-man ping

The wrappers can report that they ran to a service that alerts when it stops hearing from them
(a dead-man switch such as healthchecks.io; no account or service is chosen here). It covers what
no local notification can: the Mac off, asleep for days, or the agents not loaded. Off by default.

- The URL is never in the repository, a plist or a log. `ops/run_refresh.sh` and
  `ops/run_health_check.sh` look for it in `AUTOCALL_PING_URL` (for a terminal test), then in the
  Keychain item `autocall-ping` (`/usr/bin/security find-generic-password -s autocall-ping -w`), then
  in the first line of `~/.config/autocall/ping_url`, which is ignored with a warning unless only
  its owner can read it (mode 600).
- To store it: `security add-generic-password -a "$USER" -s autocall-ping -U -w` (the last `-w`
  makes `security` prompt for the URL), or `mkdir -p ~/.config/autocall && umask 077 && cat >
  ~/.config/autocall/ping_url`, paste the URL, end with Ctrl-D, `chmod 600` it. Not tested against
  the real Keychain: the tests stub `security`, and a launchd job may meet a Keychain prompt on its
  first read.
- What is sent: one GET, `curl -fsS -m 10 --retry 3 <URL>/<exit code>`, at the end of each wrapper
  (`/0` success, `/2` warnings, any other number a failure, including the refresh's own code).
  No body, no header of ours, no file, no host name. A ping that fails prints one line and never
  changes the exit code; with no URL configured nothing is sent and the behaviour is unchanged.
- Both wrappers use the same URL, so the service sees a ping every morning from the daily agent
  and an extra one after each refresh slot: set its expected period to one day with a grace of a
  few hours. How a service reads a non-zero suffix differs; check the one you choose (not verified
  here against any service).
- The tests stub `curl` and `security` (`CURL_CMD`, `SECURITY_CMD`, like `NOTIFY_CMD`); no ping
  was sent to any service while writing this.

## 11. Test gate, archived-date calibration, point in time, Eurex archive line (2026-10-27)

**Test gate.** The `checks` step runs `python -m pytest` on every `tests/test_*.py` (`fast_tests`
in `scripts/refresh.py`; `SLOW_TESTS` is empty, the mechanism stays for a file that must leave the
gate) against the staging copy (`AUTOCALL_RESULTS_DIR`), with `AUTOCALL_REFRESH_GATE=1` added to
its environment (`GATE_ENV`). `tests/test_app.py` is part of it: the Streamlit AppTest file reads
`results/surrogate/` (the trained network), which `make_staging` copies into the staging folder
read-only (`SEEDED_READONLY`, files mode 0444): a staged script that rewrites one of its files in
place fails loudly (a write through a temporary file and a rename is not stopped: the folder itself
stays writable), and `swap_in` never moves the folder back, so whatever happens in the staging copy,
a refresh never replaces or archives the network of `scripts/train_surrogate.py`. A staged `pricing.json` without `coupon_solved` fails the run at the
post-checks of the same step, before anything is published.

Content of the gate: every `tests/test_*.py` (a new file is gated without editing the refresh). The
refresh of 2026-10-27 ran 35 files; `tests/test_render_products.py`, added the same day after it,
makes 36. Among the 35: `test_app`, `test_backtest`, `test_benchmark`, `test_charts`,
`test_client`, `test_data`, `test_data_quality`, `test_dividends`,
`test_doc_refs`, `test_engine`, `test_hedging`, `test_heston`, `test_historical_terms`,
`test_inlife`, `test_market`, `test_market_history`, `test_metrics_diff`, `test_ops`,
`test_ops_doctor`, `test_pde`, `test_pricer`, `test_pricing`, `test_priips`, `test_product`,
`test_refresh`, `test_rehearse`, `test_render_docs`, `test_risk`, `test_sensitivity`, `test_slv`,
`test_structuring`, `test_surrogate`, `test_validation`, `test_workflows`. The network tests skip
(no `--run-network`), `tests/test_render_docs.py` skips its comparison with the documents on disk
(they are re-rendered after the gate), and the files that read market-dependent metrics follow the
gate convention below.

Duration. On a quiet machine, in the refresh of 2026-10-27 (1-minute load 4 to 7, 10-core M4): the
whole gate, 35 files, 1,829 passed and 85 skipped in 462 s. Measured earlier the same day on a
loaded machine (a `make_staging` copy of the live results, surrogate seeded read-only, 1-minute load
118 to 170 from other jobs' Monte Carlo): `tests/test_app.py` alone 141 passed in 870 s, the whole gate
(34 files then) 1,735 passed, 83 skipped and 2 failed in 1,409 s (the two failures in files other jobs
were rewriting at that moment). `results/surrogate/model.pt` kept its sha256 and its read-only mode.
The pytest subprocess is bounded by the run's `--timeout-minutes` (default 40, both scheduled routes
pass 60), shortened to what is left of `--deadline-minutes`.

Gate safety (the `AUTOCALL_REFRESH_GATE` convention). Every test file runs every week, on a later
valuation date, against the staged metrics of that date. A test that asserts a wall-clock time, a statistical bound on regenerated
metrics (|z| <= 2, no fall beyond 2 paired standard errors) or a fact of one market (a sign, a grid
change under 0.05 bp, a value pinned on 2026-10-23) either skips when `AUTOCALL_REFRESH_GATE=1`,
with its reason, or checks consistency instead (`within_2se == (abs(z) <= 2)`, a count that
follows the axes of the file). `tests/conftest.py` removes `AUTOCALL_BACKUP_DIR` and
`AUTOCALL_PING_URL` for every test (machine settings the launchd jobs pass on) and never touches
`AUTOCALL_RESULTS_DIR`, `AUTOCALL_REFRESH_GATE`, `AUTOCALL_RUNLOCK_HOLDER`, `AUTOCALL_NETWORK` or
`AUTOCALL_MC_WORKERS`. `run_structuring.py` no longer stops a refresh when the quotes of a later
market end before the longest maturity of its grid (8 years): that maturity is dropped,
listed in `settings.maturities_dropped` with a null coupon and the reason; only a reference note
(5 years) beyond the quotes fails.

**Timeouts and measured durations.** Each analysis script gets its own budget when
`ANALYSIS_TIMEOUT_S` (`scripts/refresh.py`) lists it, larger or smaller than `--timeout-minutes`;
every other script, the calibrate step and the pytest gate get `--timeout-minutes` (default 40; the
launchd wrapper and `refresh.yml` pass 60); what is left of `--deadline-minutes` (240 on launchd, 270
on GitHub, whose job stops at 300) shortens both. Until 2026-10-27 the effective timeout was the
smaller of the budget and `--timeout-minutes`, so a budget above the default had no effect. Measured
in the refresh of 2026-10-27 (`--force --skip-fetch --date 2026-10-23 --timeout-minutes 90`, status
`ok`, 10-core M4; `refresh_status.json`, step seconds and the `analyses` summary), with the worst
figure measured elsewhere on a loaded machine. That run was not quiet throughout: the 1-minute load,
sampled every 30 s, stayed between 2 and 13 until the Mac went to sleep; after it woke, still inside
`run_model_risk.py`, it rose to between 75 and 174 for about six minutes and stayed above 10 for about
twelve (the cause was not identified); the pytest gate ran at 4 to 7. The `run_model_risk.py` figure,
and with it the `analyses` and whole-run totals, therefore include about twelve minutes at a high load.

| Step or script | Refresh of 2026-10-27, s | Worst measured, s | Timeout |
|---|---|---|---|
| `fetch` | skipped | not measured in a refresh | in process, no step timeout: 30 s per HTTP request, at most three attempts (`autocall.data.http`) |
| `build` | 1.2 | | in process, no step timeout |
| `health` | 0.6 | | in process, no step timeout |
| `calibrate` | skipped (already calibrated) | 34.4 (the published date, `calibration.json`); about 78 per archived date at load 3 | `--timeout-minutes` |
| `run_pricing.py` | 131.1 | 229.6 | `--timeout-minutes` |
| `run_backtest.py` | 10.5 | | `--timeout-minutes` |
| `run_backtest_historical_terms.py` | 100.0 | 107.1 | `--timeout-minutes` |
| `run_validation.py` | 45.8 | 65.0 | `--timeout-minutes` |
| `run_sensitivity.py` | 101.5 | | `--timeout-minutes` |
| `run_structuring.py` | 22.7 | 64 | 20 min |
| `run_risk.py` | 400.1 | 496 | `--timeout-minutes` |
| `run_pde.py` | 72.3 | 191 | 30 min |
| `run_market_history.py` | 3.9 (incremental) | about 100 for a full rebuild | 30 min |
| `run_dividends.py` | 34.0 | 268.9 | 30 min |
| `run_benchmark_terms.py` | 3.0 | 12.3 | 10 min |
| `run_client.py` | 4.0 | 6.5 | 10 min |
| `run_priips.py` | 4.5 | 8.6 | 10 min |
| `run_inlife.py` | 16.4 (incremental) | 179 | 30 min |
| `run_model_risk.py` | 1,762.9 | 2,130.2 | 90 min |
| `run_hedging.py` | 206.5 | 242 | 30 min |
| `analyses` (all scripts) | 2,919.3 | | |
| `checks` (pytest gate and post-checks) | 462.0 | 1,409 | `--timeout-minutes` |
| `docs`, `publish` | 0.1 each | | in process, no step timeout |
| whole run (`duration_seconds`) | 3,383.6 | | `--deadline-minutes`, checked before each step and each subprocess |

The whole run used 12,239 s of user CPU and at most 2.65 GB of resident memory (`/usr/bin/time` around
it). Each budget is at least 2 times the worst measurement of its script, and the deadline of each
route is more than 2 times the sum of the worst measurements, 5,656 s (`tests/test_refresh.py` holds
these worst figures, `MEASURED_WORST_SECONDS` and `MEASURED_WORST_DEFAULT_TIMEOUT_SECONDS`, and checks the
budgets, `--timeout-minutes` and both deadlines against them). The wall time of that run was 84 minutes because the Mac slept about 27 minutes during
`run_model_risk.py`, which the timeouts do not count (section 3, "Sleep"). Not measured on a GitHub
runner: at the assumed 3 to 5 times the M4's time, `run_model_risk.py` could exceed its 90-minute budget
and the whole run the 270-minute deadline.

Cost of `run_model_risk.py`. It is 60 % of the analyses' time on its own: a Heston calibration, the
particle leverage for every mixing fraction (`ETAS`) at `N_PARTICLES` particles, the SLV pricing passes
and both repricing gates, and the variants (parameter sensitivity, grid check, two calibration
replicates, the full-truncation scheme, forward skew), as jobs of a process pool of `--workers` processes
(default 6, `AUTOCALL_MC_WORKERS=1` inside each); the result does not depend on the worker count. It runs every week
although its inputs change only with the market; the refresh has no option to skip it. Lowering its
cost (fewer variants in the weekly run, or a monthly cadence) is a design choice not made here.

**Archived-date calibration.** The calibrate step runs `scripts/calibrate_market.py
[--date D] --all-missing --until D --report <tmp>.json`: every archived Eurex date up to D without a
`data/processed/market_<date>.json` is calibrated first, oldest first, as a compact record (no
quotes; what `run_market_history.py` and the in-life valuation read), then D as the full record,
which alone moves `market_latest.json` and writes `calibration.json` and the calibration figures.
An older date that fails is listed in the report, in `refresh_status.json: checks.calibration_skipped_dates`
and in the step summary (`skipped_dates`), and skipped; a failure of D fails the step and the run
(pointer restored). When D is already calibrated, the older missing dates are still calibrated
(`valuation_date_already_calibrated` in the summary); the step is skipped only when D is calibrated
and no archived date is missing. By hand: `uv run python scripts/calibrate_market.py --all-missing`
(it takes the run lock, section 3).

**Point in time (`--date D`).** With an explicit `--date D` no step adds data dated after D, and
the health and calibrate steps ignore it: the build merges the raw archives into a temporary copy
of `data/processed/` and brings back only the rows dated D or earlier (rows dated after D already
on disk stay, none is added; the summary's `point_in_time` line counts what was withheld), the
health checks are judged as of D on the rows dated D or earlier, and calibrate stops at D
(`--until D`). Rows dated after D that are already on disk are not read by the analyses either
(below), except by the two readers that do not cut; `scripts/rehearse_refresh.py --truncate-series`
removes them from its copy for a replay that does not even hold them. A bare refresh (no `--date`) keeps the behaviour of the newest archived date. Measured on 2026-10-27 on a temporary copy of
`data/processed/` with `--date 2026-10-23` (raw archive read-only, unchanged): 12 `fesx_settlements`
and 14 `fexd_settlements` rows dated 2026-10-26 withheld, no row dated 2026-10-23 or earlier revised,
3.9 s at a load average of 139 on 10 cores. Series on disk past their snapshot date as of
2026-10-27: `sx5e_dividend_points.csv` (one row dated 2026-10-26; the bounded build keeps it, it does
not delete history). Readers that drop rows after the valuation date (`docs/methodology.md`,
"Point-in-time inputs"): `autocall.market.dividends` (the dividend points and FEXD), the realised
vols and correlations of `run_sensitivity.py` and `run_risk.py` (`cut_at`, `realised_stats(until=...)`,
`realised_basket_inputs(until=...)`), the historical-terms proxy (`load_proxy_inputs(until=...)`: index,
VSTOXX, ECB curve, SX5T and dividend points), the history of `run_hedging.py` (`cut_series`),
`autocall.analysis.client`, `autocall.analysis.priips`, `autocall.analysis.benchmark` and
`autocall.analysis.inlife`. Not cut: `run_backtest.py` (the backtest runs every launch completed by the
last close on disk) and the calendar counts of the basket in `run_sensitivity.py`.

**Eurex archive line.** `scripts/health_check.py` row `eurex archive`, built on
`autocall.data.eurex_api.archive_status`: `N dates since <first>, newest <last>, margin M business
days; the oldest unarchived session <date> leaves the API on <date> (with that evening's publication)`.
It fails on a gap (a business
date between the first and the newest archived dates without a complete folder: refetch it while
it is offered) or when the margin is 5 business days or less, warns at 10 or less or when no
`overview.json` gives the window size, and warns without failing on a machine with no archive. As
of 2026-10-27: 21 dates since 2026-09-28, newest 2026-10-26, margin 19 business days, the session of
2026-10-27 leaves the API on 2026-11-24 (with that evening's publication).

## 12. Provenance and the metrics diff

Every metrics file written through `autocall.results.save_metrics` carries a `provenance` block:
`generated_at` (UTC), `git_commit` (HEAD), `code_dirty` (any change, staged, unstaged or untracked,
under `src`, `scripts`, `app`, `pyproject.toml` or `uv.lock`; `data/processed` and `results` move
on every refresh and do not count), `uv_lock_sha256`, `versions` (python, numpy, scipy, torch) and,
when the caller passes them, `inputs` (file fingerprints). Without git, outside the repository
(a copy, a tarball) or on any git error `git_commit` and `code_dirty` are null; it never raises.
The git calls are read-only (`--no-optional-locks`). Exceptions as of 2026-10-27: the files written
before the block existed and not regenerated since have none, `calibration.json` (the calibrate step
of the refresh of 2026-10-27 was skipped: the date was already calibrated), `engine.json`
(`scripts/bench_engine.py`, not run by the refresh) and `surrogate.json` (`scripts/train_surrogate.py`,
manual). The two other files written by hand, `teacher_anchors.json` (`scripts/run_teacher_anchors.py`)
and then `teachers.json` (`scripts/train_teachers.py`), are not exceptions: the published ones are
written through `save_metrics` and carry the block, with the fingerprints of what they read under
`inputs`; a refresh does not run these scripts and carries the two files through as they are, block
included (section 1, "Scripts run by hand"). Every file has `generated_by` and `assumptions`.

`uv run python scripts/diff_metrics.py A B` compares the numeric leaves of two metrics folders
(`results/metrics`, `results/history/<YYYYMMDD>`, or the `metrics/` folder inside them) or two
files, exactly by default (`--rel-tol`, `--abs-tol`); `--file NAME` restricts it, `--json OUT`
writes the whole diff. Left out: the `provenance` block and the duration keys matched by
`autocall.metrics_diff.DURATION_KEY_RE` on each key (runtime, seconds, timing blocks, wall,
elapsed, load averages, speed-ups, throughputs, and keys ending `_s` or `_ms` beside a time or
device word such as `wall_time_s` or `nn_single_cpu_s`; results that only look like durations,
`gamma_s`, `redemption_timing` or the surrogate's `speed` block, are compared), tested in
`tests/test_metrics_diff.py`. A changed leaf with a standard error beside it (`stderr`, `se`,
`<key>_stderr`, `<key>_se`, `stderr_bp` beside `error_bp`, paired variants) gets
z = change / sqrt(se_A^2 + se_B^2) (two runs on the same seeds are correlated: this z understates
the significance of a difference); added and
removed leaves are grouped by parent path; a number that became null or text is a type change.
Exit code 0 no change, 1 changes, 2 an input missing or unreadable. `publish` writes
`results/history/<YYYYMMDD>/changes.json` against the previous archived date (the summary and the
200 largest changes, |z| first; optional in the history layout, so a folder without it stays
complete) and one line in `refresh_status.json: changes`; a diff that fails never blocks the
publish. Example: `uv run python scripts/diff_metrics.py results/history/20261023 results/metrics`.

## 13. Rehearsal of a refresh

`uv run python scripts/rehearse_refresh.py` replays a refresh on a throwaway copy: the working
tree as git lists it (tracked and untracked files that are not ignored, never a `.env*` file) plus
`data/raw`, `data/processed` and `results` (without logs, staging folders and the lock) go to
`<dest>/autocall-structuring` (`--dest`, default a new temporary folder; a destination inside the
repository is refused, no `git worktree`); `uv sync --frozen --offline` builds the copy's own
environment, and a probe checks that `autocall.results.ROOT`, `RESULTS`, the run lock and
`sys.prefix` all point into the copy before anything runs there. The copy is then rewound to
`--rewind-to` (default 2026-10-22: later `market_*.json` removed, pointer moved, later timeseries
rows removed, later history folders moved out as the originals; `--truncate-series` also drops the
later rows of `data/processed/*.csv`), `refresh.py --skip-fetch --date 2026-10-22` and
`refresh.py --skip-fetch --date 2026-10-23` run in it (the second names its date: a bare refresh
would take the newest raw Eurex folder, 2026-10-26 on this machine), the replayed history folder is
compared leaf by leaf with the original (`autocall.metrics_diff`), and `render_docs.py --check`
runs in the copy. `--with-escalation` adds `run_pricing.py --n-paths 16000000` (estimate
1,300-1,500 s, about 1.9 GB RSS). Each subprocess step runs under `/usr/bin/time` (`-l` on macOS,
`-v` with GNU time on Linux): wall time, maximum resident set size and the load average before
and after go to the report,
`ops/rehearsal_<run date YYYYMMDD>.json` by default (`--report PATH`); full step logs stay in
`<dest>/logs`, and the copy is deleted at the end (`--keep` keeps it). Exit 0 when every step
passed, 1 when one failed, 2 when refused. Expect the length of two full refreshes, test gate
included: 1 h 41 min on the M4 in the rehearsal of 2026-10-29 (measured below); the copy, the `uv sync`
and the rewind take seconds.

Usage:

```
make rehearse                                                    # the defaults: rewind to 2026-10-22, replay 2026-10-23
uv run python scripts/rehearse_refresh.py --truncate-series      # also drop the later rows of data/processed/*.csv in the copy
uv run python scripts/rehearse_refresh.py --keep --dest DIR      # keep the copy under DIR/autocall-structuring to inspect it
uv run python scripts/rehearse_refresh.py --with-escalation      # add the 16M-path pricing run
uv run python scripts/rehearse_refresh.py --rewind-to D1 --replay D2 --step-timeout-minutes N
```

Reading the diff: `autocall.metrics_diff` ignores durations and the provenance block and scores
each numeric change of `results/history/<REPLAY>/metrics` against its Monte Carlo standard error. A
change well beyond its noise comes from code changed since the original was archived, from
an input the rewind kept (rows of `data/processed/*.csv` past the rewind date without
`--truncate-series`), or from a defect: read it before trusting the scheduler.

**Measured rehearsal (2026-10-29).** `make rehearse` with the defaults (no `--with-escalation`, no
`--truncate-series`), report `ops/rehearsal_20261029.json` (not in this copy of the repository: it records the paths of the machine it ran on), exit 0, every step ok. 10-core M4 on AC
power; the 30-second load sampler has no gap, so the Mac did not sleep; macOS background jobs
(Spotlight, media analysis, iCloud) were running beside it. The refreshes in the copy ran with the
CLI defaults (`--timeout-minutes 40`, no deadline). Whole rehearsal 6,078 s (12:57:34Z to
14:38:52Z), 1-minute load 3.6 at the start and 3.4 at the end.

| Rehearsal step | Seconds | Max RSS (`/usr/bin/time -l`) | 1-minute load during the step |
|---|---|---|---|
| `copy` (177 listed files; `data/raw` 710, `data/processed` 32, `results` 98 files; 71 MB) | 0.5 | in process | 3.6 |
| `sync` (`uv sync --frozen --offline`) | 0.7 | 0.06 GB | 3.6 |
| `root_check` | 0.1 | 0.03 GB | 3.6 |
| `rewind` | 2.3 | in process | 3.6 |
| `refresh_20261022` | 2,878.8 | 2.66 GB | 2.1 to 27.5 |
| `refresh_20261023` | 3,194.7 | 3.08 GB | 2.2 to 11.7 |
| `diff` | 0.5 | in process | 3.4 |
| `docs_check` | 0.1 | 0.04 GB | 3.4 |

The max RSS is that of the largest process of the step (getrusage of the children), not the sum over
processes. Inside each refresh (`refresh_status.json` of the copy, step seconds and the `analyses`
summary; load from the sampler, over the script's window):

| Step or script | 2026-10-22, s | 2026-10-23, s | Load, 22/10; 23/10 |
|---|---|---|---|
| `build` | 1.1 | 1.1 | |
| `health` | 1.7 | 0.8 | |
| `calibrate` (the full record of the replayed date) | 43.5 | 52.2 | 3.4-3.6; 2.2 |
| `run_pricing.py` | 117.1 | 126.0 | 3.6-7.3; 2.2-4.0 |
| `run_backtest.py` | 12.0 | 11.6 | |
| `run_backtest_historical_terms.py` | 99.9 | 97.7 | |
| `run_validation.py` | 46.1 | 43.8 | |
| `run_sensitivity.py` | 96.8 | 99.9 | |
| `run_structuring.py` | 23.6 | 24.2 | |
| `run_risk.py` | 341.1 | 401.6 | 3.5-4.7; 3.3-6.5 |
| `run_pde.py` | 66.1 | 72.8 | |
| `run_market_history.py` (incremental) | 2.1 | 5.0 | |
| `run_dividends.py` | 34.7 | 34.8 | |
| `run_benchmark_terms.py` | 4.4 | 4.1 | |
| `run_client.py` | 5.0 | 4.9 | |
| `run_priips.py` | 5.6 | 5.6 | |
| `run_inlife.py` (incremental) | 3.8 | 14.9 | |
| `run_model_risk.py` | 1,485.0 | 1,551.4 | 3.6-27.5; 3.5-11.7 |
| `run_hedging.py` | 190.9 | 190.0 | |
| `analyses` (all scripts) | 2,534.2 | 2,688.3 | |
| `checks` (pytest gate and post-checks) | 291.6 | 450.5 | 2.1-5.4; 2.6-4.8 |
| `docs`, `publish` | 0.0 each | 0.0, 0.3 | |
| whole run (`duration_seconds`) | 2,875.0 | 3,193.8 | |

The gate ran 1,628 passed and 381 skipped tests on 2026-10-22 (290.8 s), 1,841 passed and 168
skipped on 2026-10-23 (449.6 s). Of the 213 more skips on 2026-10-22, 144 are the whole of
`tests/test_app.py`, which skips when `autocall.market.snapshot.PROCESSED_PATH` (the processed file of
the default valuation date, 2026-10-23) is missing, as it is in the copy after the rewind; the gate log
does not print the other skip reasons. So the replay of 2026-10-22 does not test the app. Every figure
is inside the worst measurements of section 11 and far below its timeout: `run_model_risk.py`
1,551 s against its 5,400 s budget, the gate 450 s against the 2,400 s of `--timeout-minutes 40`,
`run_risk.py` 402 s against the same 2,400 s; no timeout was changed.

What the diff of that rehearsal found (replayed `results/history/20261023/metrics` against the
original): 46,412 numeric leaves compared, 1,304 duration leaves left out, 6 numeric changes, 77 numeric
leaves removed, none added, 0 with |z| > 2; `pricing.json` (the headline coupon and its standard error),
`calibration.json` and every other file but `inlife.json` and `market_history.json` have no change
beyond durations and provenance. 4 of the 5 rendered documents and 51 of the 52 figures are identical
to the published ones. The changes, all explained:

- `inlife.json` `live_tracking`: `unavailable` in the replay, `ok` in the original (the 77 removed
  numeric leaves: the live note, its row on the strike date, its summary, strike-date check and cache
  counters, and the `live_note` entries of `validation`). `autocall.analysis.inlife.read_strike_terms` reads the terms of the
  note struck on `LIVE_STRIKE_DATE` (2026-10-23) from `results/history/20261023/metrics/pricing.json`,
  which the rewind moved out and which only the publish of that same run writes; the original was
  written by the `--force` refresh of 2026-10-27 over an archive of the same date already present.
  So a first run on the strike date itself never tracks the note, and its sentence in `docs/results.md` then
  quotes the reason with the machine's temporary paths; `inlife_price_path.png` differs too. Every
  later date reads the archive, which is committed, so the weekly run is not affected. Not changed:
  reading the staged `pricing.json` when the strike date is the run's valuation date would make the
  replay reproduce the original.
- Cache counters of `inlife.json` (`retro_note.incremental`) and `market_history.json`
  (`incremental`): the replay computes the row of 2026-10-23 (its previous file is the replayed
  2026-10-22) where the original reused it (`rows_reused` 20 to 19, `explains_reused` and
  `moves_reused` 19 to 18, `explains_computed` and `moves_recomputed` 0 to 1, the anchor check on
  2026-10-22 instead of 2026-10-23, the `reason` text). The recomputed rows equal the original ones
  bit for bit.
- Strings: `previous_read_from` names the run's staging folder (both files), `risk.json`
  `generated_on` is the run date, and `calibration.json` gains a provenance block (the original
  predates it; its content is unchanged).

## 14. Tooling: Makefile targets and manual workflows

Every target runs Python through `uv run --frozen` from the repository root.

| Command | What it does |
|---|---|
| `make test` (`make test-fast`, an alias) | the whole suite, `pytest -rs` |
| `make check` | ruff (curated rules, lint only) and pyright on the numerical core, offline, as `tests.yml` runs them; stops when `node` is not on PATH (pyright-python would download one) |
| `make test-linux` | `ops/run_tests_linux.sh`: the test path of `tests.yml` on Linux x86_64 in the pinned uv Docker image, on a `git archive HEAD` extract in a temporary folder (committed files only, nothing written to the repository); needs Docker running and the network |
| `make ops-doctor` | `scripts/ops_doctor.py`, the read-only installation check of section 3 |
| `make health` | `scripts/health_check.py` (section 4) |
| `make refresh`, `make dry-run` | `scripts/refresh.py`, with or without `--dry-run` (section 1) |
| `make backup` | `scripts/backup_raw.py backup` to `AUTOCALL_BACKUP_DIR` (section 9) |
| `make rehearse` | `scripts/rehearse_refresh.py` with its defaults (section 13) |
| `make diff-metrics A=... B=...` | `scripts/diff_metrics.py A B` (section 12); options through `ARGS`, e.g. `ARGS="--file pricing.json"` or `ARGS="--json OUT"` |
| `make docs` | `scripts/render_docs.py`: re-renders every `docs/templates/*.tmpl` from `results/metrics`: `README.md`, `docs/fiche_produit.md`, `docs/note.md`, `docs/results.md` and `docs/term_sheet.md` (`RENDERED_DOCS`) |
| `make note` | `make docs`, then `docs/build_note.js` with node writes `docs/Autocall_structuring_note.docx` (`npm ci --prefix docs` runs first when `docs/node_modules` is missing or older than `docs/package*.json`) |
| `make note-pages` | `ops/note_pages.applescript`: Word opens the `.docx` read-only, counts its pages and closes it unsaved; exit 1 above two pages (macOS with Word) |
| `make app` | the Streamlit app on port 8766 |
| `make site` | `scripts/build_site.py`: builds the one-page site into site/dist from results/metrics and writes its private manifest to site/build (both git-ignored); exit 2, nothing written, when a guard fails; ARGS=--draft builds without site/config.json, ARGS=--check exits 1 when site/dist differs from a rebuild |

Workflows (`.github/workflows/`, none has run: no GitHub repository): `tests.yml` (lint, type check and
the suite on every push and pull request), `refresh.yml` (section 2), `sources-probe.yml` (manual, read-only
probe of the sources from a runner, section 2), plus `.github/dependabot.yml` (monthly grouped pull request
for the pinned actions, section 6).
