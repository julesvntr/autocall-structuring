"""Weekly refresh: fetch -> build -> health -> calibrate -> analyses -> checks -> docs -> publish.

Usage:
  uv run python scripts/refresh.py [--dry-run] [--skip-fetch] [--skip-analyses] [--skip-tests]
                                   [--only STEP] [--date YYYY-MM-DD] [--force] [--timeout-minutes N]
                                   [--deadline-minutes N] [--skip-if-ok-within-days N]
                                   [--accept-coupon-drift YYYY-MM-DD] [--lock-wait-minutes N]

Exit codes: 0 the run is ok, 1 it failed or was refused, 130 after Ctrl-C, 143 after SIGTERM (status written).

Steps, in order (`--only STEP` runs one of them in place, without staging or status file; `--only docs` also
rewrites the docs block of an existing status file):
  fetch      every source through the adapters of autocall.data. A failed source fails the refresh: nothing is
             interpolated or carried forward. One exception: a worst-of stock (or the one-off SX5T.Z download)
             that Yahoo does not serve marks the source "degraded" and the run goes on with the rows already in
             basket_closes.csv; the health step fails if the outage lasts past 10 business days.
  build      merge the raw archives into data/processed/*.csv (offline, idempotent). A vendor revision of more
             than 5% of a series' rows, or a value outside the bounds of its contract, fails it
             (`scripts/fetch_data.py build --accept-revision FILE` accepts a reviewed one). With an explicit
             --date D the build is bounded by D (`bounded_build`): only rows dated D or earlier come back, and
             rows after D already on disk stay untouched.
  health     live source checks (skipped with --skip-fetch) and local checks: processed series monotone, unique
             on their key and at most 10 business days old, Yahoo vs STOXX 3-month overlap within 0.05%, newest
             Eurex archive recent. The data-quality checks (keys quality_<name>) are informational, never blocking.
  calibrate  scripts/calibrate_market.py --date D --all-missing --until D in a subprocess, D being --date or the
             newest archived Eurex date. Older archived dates without a record get a compact record, D gets the
             full snapshot, the pointer, calibration.json and the figures. A date already calibrated is skipped.
             An older date that fails is listed in checks.calibration_skipped_dates; a failure of D fails the
             refresh. A --date older than the newest snapshot is refused before anything is staged, because
             calibrate_market.py writes the pointer and calibration.json for the newest snapshot only.
  analyses   ANALYSIS_SCRIPTS in dependency order (ANALYSIS_READS), each in a subprocess with a timeout
             (ANALYSIS_TIMEOUT_S or --timeout-minutes, cut to what is left of --deadline-minutes). Every output
             of ANALYSIS_OUTPUTS must be written by its script.
  checks     calibration RMSE < 0.3 vol points; arbitrage grids passed; coupon drift (`post_checks`): the solved
             coupon within 150 bp of the previous timeseries row for a one-week gap, the limit growing with the
             square root of the gap in weeks up to 300 bp, unless the 5y ATM vol moved by more than 3 points or
             the 5y zero rate or dividend yield by more than 50 bp (otherwise a human reviews it and
             `--accept-coupon-drift <valuation date>` accepts it); every market-dependent metrics file dated
             the valuation date; every tests/test_*.py green, run with AUTOCALL_REFRESH_GATE=1 against the
             staged metrics (--skip-tests skips them).
  docs       scripts/render_docs.py renders every docs/templates/*.tmpl (README.md, docs/fiche_produit.md,
             docs/note.md, docs/results.md, docs/term_sheet.md: RENDERED_DOCS) in memory
             from the staged metrics. A render error does not block the metrics: the documents keep their
             previous text under a one-line stale banner and refresh_status.json says
             {"status": "ok", "docs": {"status": "stale", "problems": [...]}}. A missing renderer or a target
             not in RENDERED_DOCS fails the refresh. The Word note is not rebuilt (`make note`, by hand).
  publish    build the timeseries row from the staged metrics and check results/timeseries.csv (a missing key or
             a column mismatch fails here, before anything moves), move the staged results into place, write the
             rendered documents whose text changed, archive results/metrics/*.json and a manifest of the figures
             (name, sha256, size; no PNG is copied) to results/history/<YYYYMMDD>/ with changes.json (the diff
             of the metrics against the previous archived date, optional), append the row to
             results/timeseries.csv. A failure after the move rolls everything back. results/.refresh-publish.json
             (PUBLISH_JOURNAL), written before the first rename, lets the next run do the same for a killed run.
             The journal rewritten as committed is the commit point: an interrupt after it leaves the run ok
             (status field interrupted_after_publish). Then results/refresh_status.json.

Staging: calibration and analyses write into results/.refresh-<timestamp>-<pid>/ (AUTOCALL_RESULTS_DIR), seeded
with a copy of the current metrics, figures and tables and a read-only copy of results/surrogate
(SEEDED_READONLY, never moved back or archived). Only a run whose checks all pass replaces results/metrics,
results/figures and results/tables (atomic renames) and writes the documents. On failure or interrupt the live
results and documents stay as they were, data/processed/market_latest.json is restored,
refresh_status.json records {"status": "failed", "reason": ...} and results/refresh_failure.json
(REFRESH_FAILURE_FILE: failed step and first line of the reason) is written for the GitHub route, to be deleted
by the next successful run. The status says {"status": "running", "pid"} while a run is under way.

Run lock: every run but --dry-run holds an flock on results/.refresh.lock (autocall.runlock) for the whole run
and refuses to start, writing nothing, while another process holds it. Liveness is the lock, not the pid or the
age of the status: a laptop asleep keeps its lock, a killed run frees it. Only a status from GitHub, where there
is no lock, falls back to RUNNING_STALE_HOURS. --lock-wait-minutes N (the launchd wrapper passes 15) waits up to
N minutes for a lock held by a short writer (the daily Eurex fetch, a backup); another refresh running is
refused at once. The holder exports AUTOCALL_RUNLOCK_HOLDER=<pid> so that its subprocesses recognise the lock;
AUTOCALL_BACKUP_DIR and AUTOCALL_PING_URL are kept out of their environment (CHILD_ENV_DROPPED).
Before staging, `startup_repairs` cleans up what a killed run leaves: an unfinished publish is rolled back from
its journal, a results/<dir> missing while results/<dir>.previous exists is renamed back, staging folders of
dead processes are deleted, a pointer naming another date than calibration.json is reset. A failure of these
repairs or of the "running" status write is a failed run at step "start". Subprocess logs go to
results/logs/<run start>/ (git-ignored, the newest LOG_RUNS_KEPT runs kept).

Idempotent: when results/history/<date>/ (HISTORY_LAYOUT) and the timeseries row of the valuation date already
exist, the run stops after the calibrate step and says "up to date". --force re-runs the analyses, re-archives
and replaces the row; a date already calibrated is never recalibrated. A history folder in an older layout (PNG
copies, no manifest) counts as incomplete and is re-archived by the next run of that date while it is the newest
snapshot; the folder of an older date stays as it is.

Timeseries row (results/timeseries.csv, one per refresh): valuation_date, refreshed_at (UTC), spot,
zero_rate_1y..5y and div_yield_1y..5y (continuously compounded decimals), atm_fwd_vol_1y..5y (decimals),
skew_90_110_1y and _5y (vol points), coupon_solved, coupon_solved_stderr, coupon_quoted (decimals p.a.),
expected_life_years, p_capital_loss, calibration_rmse_vol_points, arbitrage_passed, source_<name>
(ok | degraded | failed | skipped). Every value is read from the metrics JSON files.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from autocall import runlock
from autocall.refresh_contract import (
    REFRESH_FAILURE_FILE,
    RENDERED_DOCS,
    RENDERED_DOCS_FR,
    RUNNING_STALE_HOURS,
    SHOWN_EN,  # noqa: F401  (part of the contract this script shares; tests read it here)
    SHOWN_FR,  # noqa: F401
    STALE_BANNER,
    STALE_BANNER_FR,
    STALE_BANNER_RE,
    STATUS_FILE,
    shown_in_language,
    shown_phrase,
)
from autocall.results import DATA_PROCESSED, DATA_RAW, RESULTS, ROOT

STEPS = ("fetch", "build", "health", "calibrate", "analyses", "checks", "docs", "publish")
SOURCES = ("eurex", "stoxx", "yahoo", "ecb")
# Analyses in dependency order. ANALYSIS_READS lists the metrics each script reads. There is one cycle (ANALYSIS_CYCLES):
# run_pricing.py reads the coupon-independent end-of-life shares of backtest.json while run_backtest.py reads the coupon
# of pricing.json, so pricing runs first and quotes the previous backtest's shares. run_validation.py runs after
# run_pricing.py and reads its timestep_check, which keeps every script to one run per refresh. run_inlife.py reads the
# archived pricing.json of its strike date, not the staged one: `inlife_strike_terms_problem` fails the step when that
# archive is the one this run re-publishes and the two disagree.
ANALYSIS_SCRIPTS = (
    "run_pricing.py",
    "run_backtest.py",
    "run_backtest_historical_terms.py",
    "run_validation.py",
    "run_sensitivity.py",
    "run_structuring.py",
    "run_risk.py",
    "run_pde.py",
    "run_market_history.py",
    "run_dividends.py",
    "run_benchmark_terms.py",
    "run_client.py",
    "run_priips.py",
    "run_inlife.py",
    "run_model_risk.py",
    "run_hedging.py",
)
ANALYSIS_READS: dict[str, tuple[str, ...]] = {
    "run_pricing.py": ("backtest",),
    "run_backtest.py": ("pricing",),
    "run_backtest_historical_terms.py": ("pricing",),
    "run_validation.py": ("pricing",),
    "run_sensitivity.py": ("pricing", "validation", "backtest"),
    "run_structuring.py": ("pricing", "sensitivity"),
    "run_risk.py": ("pricing", "sensitivity"),
    "run_pde.py": ("calibration", "pricing", "risk", "validation"),
    "run_market_history.py": ("calibration",),
    "run_dividends.py": ("pricing", "sensitivity", "risk"),
    "run_benchmark_terms.py": (),
    "run_client.py": ("pricing",),
    "run_priips.py": ("pricing",),
    "run_inlife.py": (),
    "run_model_risk.py": (),
    "run_hedging.py": ("model_risk", "backtest_historical_terms", "pricing", "risk"),
}
CALIBRATE_SECTIONS = ("calibration",)  # metrics written by the calibrate step, before every analysis
ANALYSIS_CYCLES = {("run_pricing.py", "backtest")}  # (script, metrics read before they are refreshed)
# Outputs each script must write in a refresh (paths relative to the results directory; globs must match). The history
# figure of run_hedging.py is declared so that a run without it fails instead of publishing the seeded figure of an earlier run.
ANALYSIS_OUTPUTS: dict[str, tuple[str, ...]] = {
    "run_pricing.py": ("metrics/pricing.json",),
    "run_backtest.py": (
        "metrics/backtest.json",
        "figures/backtest_sx5e_history.png",
        "figures/backtest_life_distribution.png",
        "figures/backtest_irr_by_launch.png",
        "figures/backtest_worstof_vs_index.png",
    ),
    "run_backtest_historical_terms.py": (
        "metrics/backtest_historical_terms.json",
        "figures/backtest_hist_coupon_series.png",
        "figures/backtest_hist_irr_comparison.png",
        "figures/backtest_hist_coupon_vs_irr.png",
    ),
    "run_validation.py": ("metrics/validation.json",),
    "run_sensitivity.py": ("metrics/sensitivity.json", "tables/sensitivity.csv"),
    "run_structuring.py": ("metrics/structuring.json", "figures/structuring_heatmap_5y.png", "figures/structuring_maturity.png"),
    "run_risk.py": ("metrics/risk.json",),
    "run_pde.py": ("metrics/pde.json", "figures/pde_vs_mc_timestep.png", "figures/pde_gamma_map.png"),
    "run_market_history.py": ("metrics/market_history.json", "figures/market_history_coupon.png"),
    "run_dividends.py": ("metrics/dividends.json", "figures/dividends_term_structure.png", "figures/dividends_seasonal_profile.png"),
    "run_benchmark_terms.py": ("metrics/benchmark.json", "figures/benchmark_margins.png"),
    "run_client.py": ("metrics/client.json", "figures/client_payoff.png", "figures/client_irr_vs_index.png"),
    "run_priips.py": ("metrics/priips.json", "figures/priips_value_distribution.png", "figures/priips_vev_runs.png"),
    "run_inlife.py": ("metrics/inlife.json", "figures/inlife_price_path.png", "figures/inlife_pnl_explain.png"),
    "run_model_risk.py": ("metrics/model_risk.json", "figures/model_risk_coupon_vs_mixing.png", "figures/model_risk_forward_skew.png"),
    "run_hedging.py": ("metrics/hedging.json", "figures/hedging_pnl_distribution.png", "figures/hedging_history_pnl_vs_vol_gap.png"),
}
# Timeout of a script, seconds (`script_timeout_s`): a script listed here gets this budget, larger or smaller than
# --timeout-minutes, which stays the timeout of every other script, of the calibrate step and of the pytest gate. What is
# left of --deadline-minutes shortens both. Each budget is at least 2 times the slowest run seen (run_model_risk.py took
# 2,130 s under heavy load, so its 5,400 s is 2.5 times that). Not measured on a GitHub runner, probably slower than the M4.
MODEL_RISK_WORST_SECONDS = 2130.2  # worst wall time seen, under heavy load (model_risk.json settings.first_run.wall_seconds)
ANALYSIS_TIMEOUT_S: dict[str, float] = {
    "run_structuring.py": 20 * 60.0,
    "run_pde.py": 30 * 60.0,
    "run_market_history.py": 30 * 60.0,
    "run_dividends.py": 30 * 60.0,
    "run_benchmark_terms.py": 10 * 60.0,
    "run_client.py": 10 * 60.0,
    "run_priips.py": 10 * 60.0,
    "run_inlife.py": 30 * 60.0,
    "run_model_risk.py": 90 * 60.0,
    "run_hedging.py": 30 * 60.0,
}
# Metrics files that describe the market of the valuation date (post-check `valuation_dates`), besides calibration.json and
# pricing.json; backtest.json does not depend on the snapshot. The post-check reads the business date of each file, never a
# provenance stamp (generated_at, retrieved_on).
DATED_SECTIONS = (
    "validation",
    "sensitivity",
    "risk",
    "backtest_historical_terms",
    "structuring",
    "pde",
    "market_history",
    "dividends",
    "benchmark",
    "client",
    "priips",
    "inlife",
    "model_risk",
    "hedging",
)
# Test files the `checks` step skips. Empty: every tests/test_*.py is in the gate.
SLOW_TESTS: tuple[str, ...] = ()
STAGED_DIRS = ("metrics", "figures", "tables")
# Copied read-only into the staging folder for the tests of the gate (the app loads the trained surrogate from it); not
# moved back by swap_in, not archived.
SEEDED_READONLY = ("surrogate",)
# Exported to the pytest subprocess of the checks step: tests that assert a wall-clock time, a bound on a regenerated
# metrics file or a market-dependent fact skip under it, or check consistency instead.
GATE_ENV = "AUTOCALL_REFRESH_GATE"
# RENDERED_DOCS, STATUS_FILE, REFRESH_FAILURE_FILE and the stale banners are defined in autocall.refresh_contract.
RENDERER = "render_docs.py"
NOTE = "docs/note.md"
NOTE_DOCX_HINT = "docs/note.md changed: rebuild docs/Autocall_structuring_note.docx by hand with `make note` (needs node; the refresh never does)"
# A render that only removed the stale banner of the note leaves its text unchanged: the .docx needs a rebuild only if it
# was built while the banner was in docs/note.md.
NOTE_DOCX_CHECK_HINT = (
    "docs/note.md lost its stale banner, its text is otherwise unchanged: rebuild docs/Autocall_structuring_note.docx with "
    "`make note` only if it was built while the banner was there"
)
RESULT_SERIES = (
    "sx5e_history",
    "sx5t_history",
    "vstoxx_term_structure",
    "ecb_yield_curve",
    "ecb_estr",
    "sx5e_dividend_points",
    "fexd_settlements",
    "basket_closes",
)

# Post-check thresholds (docs/design.md). Screening thresholds, not measured sensitivities: they decide when a coupon move
# needs a human look.
RMSE_LIMIT_VOL_POINTS = 0.3
COUPON_DRIFT_LIMIT = 0.015  # 150 bp, decimal p.a., for a gap of one week (or less) to the previous timeseries row
COUPON_DRIFT_CAP = 0.03  # 300 bp: the limit grows with sqrt(gap in weeks), reaching this cap at four weeks
ATM_VOL_MOVE_EXPLAINS = 0.03  # decimal
RATE_MOVE_EXPLAINS = 0.005  # 50 bp move of the 5y zero rate (continuously compounded, decimal)
DIV_MOVE_EXPLAINS = 0.005  # 50 bp move of the 5y implied dividend yield (decimal)
OVERLAP_TOLERANCE = 0.0005  # Yahoo vs STOXX 3-month file, relative
STALE_AFTER_BUSINESS_DAYS = 10
YEARS = ("1y", "2y", "3y", "4y", "5y")

TIMESERIES_COLUMNS = (
    "valuation_date",
    "refreshed_at",
    "spot",
    *(f"zero_rate_{y}" for y in YEARS),
    *(f"div_yield_{y}" for y in YEARS),
    *(f"atm_fwd_vol_{y}" for y in YEARS),
    "skew_90_110_1y",
    "skew_90_110_5y",
    "coupon_solved",
    "coupon_solved_stderr",
    "coupon_quoted",
    "expected_life_years",
    "p_capital_loss",
    "calibration_rmse_vol_points",
    "arbitrage_passed",
    *(f"source_{s}" for s in SOURCES),
)

TIMESERIES_FILE = "timeseries.csv"
LOGS_DIR = "logs"  # results/logs/<run start>/<step>.log: full subprocess output (git-ignored)
LOG_RUNS_KEPT = 20  # newest run folders kept under results/logs
LOCK_POLL_S = 2.0  # a full run waiting for the run lock (--lock-wait-minutes) tries again this often
# Kept out of the environment of the run's subprocesses: the health-check rows the tests exercise read AUTOCALL_BACKUP_DIR,
# so an unplugged backup disk would fail the test gate and with it the refresh.
CHILD_ENV_DROPPED = ("AUTOCALL_BACKUP_DIR", "AUTOCALL_PING_URL")
HISTORY_DIR = "history"
# results/history/<YYYYMMDD>/ keeps metrics/*.json, a manifest of the figures (name, sha256, size; the PNG are regenerable
# from the code and the data, so not copied) and archived.json. A folder missing an entry (older layout, crash leftover) is
# incomplete: already_published says False and publish re-archives it.
FIGURES_MANIFEST = "figures_manifest.json"
ARCHIVE_RECORD = "archived.json"
HISTORY_LAYOUT = ("metrics/*.json", FIGURES_MANIFEST, ARCHIVE_RECORD)
# Optional entries of a history folder: written when they can be (changes.json needs an earlier archived date), not
# required by `history_complete`.
CHANGES_FILE = "changes.json"
HISTORY_OPTIONAL = (CHANGES_FILE,)
# What the publish step is about to change in results/ (`publish_journal`): the live directories it moves aside, the
# documents and the timeseries file with their previous bytes, the history folder. Written before the first rename,
# rewritten with "committed": true at the commit point, deleted once the step is over. A killed run leaves it and the next
# run's `startup_repairs` rolls the publish back (`undo_publish`) or finishes its clean-up (`finish_publish`). Git-ignored;
# not a staging folder (STAGING_RE).
PUBLISH_JOURNAL = ".refresh-publish.json"


class RefreshError(RuntimeError):
    """A step failed: the refresh stops, the live results stay untouched."""


class Interrupted(BaseException):
    """SIGTERM received (launchd stopping the job, a shutdown): raised in the main thread so that `run` cleans up."""


def raise_interrupted(signum, frame) -> None:  # noqa: ARG001 - signal handler signature
    """SIGTERM handler: the first signal raises Interrupted; later ones are ignored so that a second SIGTERM cannot cut the clean-up short."""
    signal.signal(signum, signal.SIG_IGN)
    raise Interrupted(f"signal {signal.Signals(signum).name}")


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def today_utc() -> date:
    """UTC calendar day: the convention of the adapters' archive folders and freshness checks (autocall.data.store)."""
    return utc_now().date()


def yyyymmdd(d: date) -> str:
    return d.strftime("%Y%m%d")


def fast_tests(root: Path) -> list[str]:
    """`tests/test_*.py` files run by the `checks` step, repository-relative, without SLOW_TESTS."""
    return [str(p.relative_to(root)) for p in sorted((Path(root) / "tests").glob("test_*.py")) if str(p.relative_to(root)) not in SLOW_TESTS]


# Context
@dataclass
class Context:
    root: Path = ROOT
    results: Path = RESULTS
    processed: Path = DATA_PROCESSED
    raw: Path = DATA_RAW
    python: str = sys.executable
    today: date = field(default_factory=today_utc)
    dry_run: bool = False
    skip_fetch: bool = False
    skip_analyses: bool = False
    skip_tests: bool = False
    force: bool = False
    date: date | None = None
    timeout_s: float = 2400.0
    deadline_minutes: float | None = None  # whole run (--deadline-minutes): beyond it the current step fails cleanly
    lock_wait_s: float = 0.0  # full run (--lock-wait-minutes): how long to wait for a run lock another writer holds
    skip_if_ok_within_days: float | None = None  # retry slots (--skip-if-ok-within-days): nothing to do after a recent ok run
    accept_coupon_drift: date | None = None  # --accept-coupon-drift: the valuation date whose coupon drift was reviewed
    only: str | None = None
    argv: list[str] = field(default_factory=list)
    staging: Path | None = None
    log_dir: Path | None = None
    deadline: float | None = None  # time.monotonic() value at which the run must stop
    valuation_date: date | None = None
    sources: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)
    produced: set = field(default_factory=set)  # steps that wrote into the staging directory
    pointer_before: bytes | None = None  # market_latest.json before this run's calibration; None once publish committed
    rendered_docs: list | None = None  # [(target, text)] rendered (or stale-bannered) by the docs step, written by publish
    docs: dict | None = None  # docs block of the status file ({"status": "ok" | "stale", ...})
    docs_written: dict | None = None  # {target: "written" | "unchanged"} once publish wrote the documents
    repairs: list = field(default_factory=list)
    changes: str | None = None  # one line on changes.json (publish), copied into the status file
    up_to_date: bool = False
    published: bool = False  # set at the commit point of publish: from then on the run is ok, whatever interrupts it
    interrupted_after_publish: BaseException | None = None  # an interrupt publish caught after its commit point
    messages: list = field(default_factory=list)

    @property
    def scripts(self) -> Path:
        return self.root / "scripts"

    @property
    def metrics_dir(self) -> Path:
        """Metrics being checked: the staged copy during a run, the live one otherwise."""
        return (self.staging or self.results) / "metrics"

    @property
    def status_path(self) -> Path:
        return self.results / STATUS_FILE

    @property
    def failure_path(self) -> Path:
        return self.results / REFRESH_FAILURE_FILE

    @property
    def timeseries_path(self) -> Path:
        return self.results / TIMESERIES_FILE

    def history_dir(self, d: date) -> Path:
        return self.results / HISTORY_DIR / yyyymmdd(d)

    def say(self, message: str) -> None:
        line = f"[refresh {datetime.now().strftime('%H:%M:%S')}] {message}"
        self.messages.append(line)
        print(line, flush=True)

    def pointer_path(self) -> Path:
        return self.processed / "market_latest.json"


def as_of(ctx: Context) -> date:
    """The day the data is judged on: --date when given (point in time), else today."""
    return ctx.date or ctx.today


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def write_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n")
    tmp.replace(path)


def tail(text: str, n: int = 30) -> str:
    lines = text.rstrip().splitlines()
    return "\n".join(lines[-n:])


# Subprocesses
def remaining_seconds(ctx: Context) -> float | None:
    """Seconds left before the run's deadline (--deadline-minutes), None without one."""
    return None if ctx.deadline is None else ctx.deadline - time.monotonic()


def check_deadline(ctx: Context, before: str) -> None:
    left = remaining_seconds(ctx)
    if left is not None and left <= 0:
        raise RefreshError(f"deadline of {ctx.deadline_minutes:g} minutes reached before {before} (--deadline-minutes): stopped cleanly, nothing published")


def _text(stream) -> str:
    return stream.decode(errors="replace") if isinstance(stream, bytes) else (stream or "")


def write_log(ctx: Context, log_name: str | None, output: str) -> Path | None:
    """Full output of a subprocess to results/logs/<run start>/<log_name>.log (full runs only); the path, or None."""
    if ctx.log_dir is None or not log_name:
        return None
    ctx.log_dir.mkdir(parents=True, exist_ok=True)
    path = ctx.log_dir / f"{log_name}.log"
    path.write_text(output)
    return path


def run_subprocess(
    ctx: Context, args: Sequence[str], label: str, log_name: str | None = None, *, timeout_s: float | None = None, extra_env: Mapping[str, str] | None = None
) -> dict:
    """Run `args` from the repository root with AUTOCALL_RESULTS_DIR set to staging and without CHILD_ENV_DROPPED; raises
    RefreshError on failure or timeout. The timeout is `timeout_s` (a script's ANALYSIS_TIMEOUT_S), else --timeout-minutes,
    cut to what is left of the deadline. The full output goes to `write_log`; the error and the summary keep its tail."""
    check_deadline(ctx, label)
    env = {**{k: v for k, v in os.environ.items() if k not in CHILD_ENV_DROPPED}, "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1", **(extra_env or {})}
    if ctx.staging is not None:
        env["AUTOCALL_RESULTS_DIR"] = str(ctx.staging)
    cap = ctx.timeout_s if timeout_s is None else float(timeout_s)
    left = remaining_seconds(ctx)
    timeout = cap if left is None else max(1.0, min(cap, left))
    by_deadline = left is not None and left < cap
    t0 = time.perf_counter()
    ctx.say(f"{label}: {' '.join(str(a) for a in args)}")
    try:
        proc = subprocess.run([str(a) for a in args], cwd=ctx.root, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        output = _text(e.stdout) + (("\n" + _text(e.stderr)) if e.stderr else "")
        log = write_log(ctx, log_name, output)
        why = (
            f"the run's deadline of {ctx.deadline_minutes:g} minutes (--deadline-minutes)"
            if by_deadline
            else (f"{cap / 60:.0f} minutes (--timeout-minutes)" if timeout_s is None else f"{cap / 60:.0f} minutes (ANALYSIS_TIMEOUT_S)")
        )
        raise RefreshError(f"{label}: timed out after {why}" + (f"; full output in {repo_path(ctx, log)}" if log else "") + f"\n{tail(output)}") from e
    seconds = time.perf_counter() - t0
    output = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    log = write_log(ctx, log_name, output)
    if proc.returncode != 0:
        raise RefreshError(f"{label}: exit code {proc.returncode} after {seconds:.0f}s" + (f"; full output in {repo_path(ctx, log)}" if log else "") + f"\n{tail(output)}")
    ctx.say(f"{label}: done in {seconds:.0f}s")
    return {"returncode": proc.returncode, "seconds": round(seconds, 1), "tail": tail(output, 8), **({"log": repo_path(ctx, log)} if log else {})}


def repo_path(ctx: Context, path: Path | None) -> str | None:
    """`path` relative to the repository root when inside it (status files never carry an absolute path), else as is."""
    if path is None:
        return None
    try:
        return Path(path).resolve().relative_to(Path(ctx.root).resolve()).as_posix()
    except ValueError:
        return str(path)


# fetch
def step_fetch(ctx: Context) -> dict:
    if ctx.skip_fetch:
        ctx.sources = {s: {"status": "skipped", "detail": "--skip-fetch"} for s in SOURCES}
        return {"skipped": "--skip-fetch"}
    if ctx.dry_run:
        from autocall.data.store import archive_dates

        archived = archive_dates("eurex", ctx.raw)
        return {
            "plan": "network: Eurex OESX+FEXD for every offered business date not archived; STOXX 12 files (and hbrbcpe.txt when missing); "
            "Yahoo ^STOXX50E and the worst-of stocks (SX5T.Z when no archive of it exists); ECB YC (aaa, all) and EST incremental",
            "eurex_archived_dates": len(archived),
            "eurex_newest_archived": archived[-1].isoformat() if archived else None,
        }
    from autocall.data import ecb, eurex_api, stoxx_files, yahoo

    out: dict[str, dict] = {}

    def record(name: str, entries: dict, critical: Sequence[str] | None = None) -> None:
        """Source status from its file entries: "failed" when an entry failed, or, with `critical`, when a critical entry
        failed ("degraded" when only non-critical entries did: the refresh goes on with the processed rows on disk)."""
        failed = [k for k, e in entries.items() if not e.get("ok")]
        written = sum(1 for e in entries.values() if e.get("changed"))
        blocking = failed if critical is None else [k for k in failed if k in critical]
        state = "failed" if blocking else ("degraded" if failed else "ok")
        detail = f"{len(entries)} files, {written} written"
        if state == "failed":
            detail = f"failed: {failed}"
        elif state == "degraded":
            detail += f"; not served, kept from the processed files (freshness checked by the health step): {failed}"
        out[name] = {"status": state, "detail": detail, "files_written": written, "failed": failed}

    try:
        reports = eurex_api.fetch_missing_days(root=ctx.raw)
        archived_now = [r for r in reports if r.business_date and r.files_written]
        out["eurex"] = {
            "status": "ok",
            "detail": f"{len(reports)} business dates attempted, {len(archived_now)} with files written ({sum(r.files_written for r in reports)} files)",
            "dates": [r.business_date.isoformat() for r in reports if r.business_date],
            "dates_written": [r.business_date.isoformat() for r in archived_now],
            "skipped_products": [f"{r.business_date}: {r.skipped}" for r in reports if r.skipped],
        }
    except Exception as e:  # noqa: BLE001 - recorded as the source's failure
        out["eurex"] = {"status": "failed", "detail": f"{type(e).__name__}: {e}"}
    try:
        if stoxx_files.fetch_frozen_if_missing(root=ctx.raw):
            ctx.say("stoxx: frozen hbrbcpe.txt downloaded")
        record("stoxx", stoxx_files.fetch(root=ctx.raw))
    except Exception as e:  # noqa: BLE001
        out["stoxx"] = {"status": "failed", "detail": f"{type(e).__name__}: {e}"}
    try:
        entries = yahoo.fetch(root=ctx.raw)
        entries.update(yahoo.fetch_frozen_if_missing(root=ctx.raw))  # SX5T.Z: once, when no archive of it exists
        record("yahoo", entries, critical=yahoo.CRITICAL_SYMBOLS)
    except Exception as e:  # noqa: BLE001
        out["yahoo"] = {"status": "failed", "detail": f"{type(e).__name__}: {e}"}
    try:
        start = ecb.incremental_start(ctx.processed)
        record("ecb", ecb.fetch(start_period=start, root=ctx.raw))
        out["ecb"]["start_period"] = start
    except Exception as e:  # noqa: BLE001
        out["ecb"] = {"status": "failed", "detail": f"{type(e).__name__}: {e}"}
    ctx.sources = out
    for name, r in out.items():
        ctx.say(f"fetch {name}: {r['status']} ({r['detail']})")
    failed = {k: v["detail"] for k, v in out.items() if v["status"] not in ("ok", "degraded")}
    if failed:
        raise RefreshError(f"sources failed: {failed}")
    return out


SOURCE_STATES = ("ok", "skipped", "degraded", "failed")  # in increasing order of severity


def worse_state(a: str | None, b: str | None) -> str | None:
    """The more severe of two source states (SOURCE_STATES order); an unknown state counts as failed."""
    rank = {s: i for i, s in enumerate(SOURCE_STATES)}
    if a is None or b is None:
        return a or b
    return a if rank.get(a, len(rank)) >= rank.get(b, len(rank)) else b


# build
def bounded_revision_log(live: Path, built: Path, until: date) -> tuple[dict | None, list[dict]]:
    """(log to write instead of `built`, entries withheld) for the revision log (build_checks.json) of a bounded build;
    (None, []) when nothing is withheld. The log is append-only and the build started from a copy of `live`, so the entries
    past the live ones are this build's: those whose revised rows are all dated `until` or earlier come back. A log whose live
    entries are not its prefix is withheld whole."""
    built_log = json.loads(Path(built).read_text())
    before = json.loads(Path(live).read_text()).get("revisions", []) if Path(live).exists() else []
    revisions = list(built_log.get("revisions", []))
    if revisions[: len(before)] != before:
        return {**built_log, "revisions": before}, revisions
    new = revisions[len(before) :]
    kept = [e for e in new if e.get("last_revised_date") is not None and str(e["last_revised_date"]) <= until.isoformat()]
    held = [e for e in new if e not in kept]
    return (None, []) if not held else ({**built_log, "revisions": before + kept}, held)


def bounded_build(ctx: Context, until: date) -> tuple[dict, dict[str, int], list[str]]:
    """`build_all` bounded by `until` (an explicit --date): (build report, {series: rows dated after `until` withheld},
    diagnostics withheld). Runs on a temporary copy of data/processed: only rows dated `until` or earlier come back, rows after
    it on disk stay, a series is rewritten only when its bytes change, unbounded diagnostics (sx5e_history_checks.json) are
    withheld and the revision log follows `bounded_revision_log`. The report's last dates can be after `until`."""
    from autocall.data.build import build_all
    from autocall.data.store import BUILD_CHECKS_FILE, CONTRACTS, read_series, write_json_if_changed, write_series

    withheld: dict[str, int] = {}
    diagnostics: list[str] = []
    cutoff = pd.Timestamp(until)
    with tempfile.TemporaryDirectory(prefix="autocall-build-") as tmp:
        work = Path(tmp) / "processed"
        shutil.copytree(ctx.processed, work, ignore=shutil.ignore_patterns("market_*.json", "*.tmp"))
        report = build_all(root=ctx.raw, processed=work)
        for name, contract in CONTRACTS.items():
            built = work / f"{name}.csv"
            if not built.exists() or "date" not in contract.key:
                continue
            live = ctx.processed / built.name
            frame = read_series(built, contract)
            keep = frame[frame["date"] <= cutoff]
            old_later = pd.DataFrame(columns=frame.columns)
            if live.exists():
                old = read_series(live, contract)
                old_later = old[old["date"] > cutoff]
            merged = pd.concat([keep, old_later], ignore_index=True) if len(old_later) else keep
            merged = merged.sort_values(list(contract.key), kind="mergesort").reset_index(drop=True)
            withheld[name] = int((frame["date"] > cutoff).sum()) - len(old_later)
            candidate = Path(tmp) / f"{name}.bounded.csv"
            write_series(candidate, merged, contract)
            if not live.exists() or candidate.read_bytes() != live.read_bytes():
                write_series(live, merged, contract)
        for extra in sorted(work.iterdir()):
            if not extra.is_file() or extra.stem in CONTRACTS or extra.name.endswith(".tmp"):
                continue
            live = ctx.processed / extra.name
            if live.exists() and live.read_bytes() == extra.read_bytes():
                continue
            if extra.name != BUILD_CHECKS_FILE:
                diagnostics.append(f"{extra.name} (computed on the unbounded series; kept as on disk)")
                continue
            log_data, held = bounded_revision_log(live, extra, until)
            if log_data is None:
                shutil.copyfile(extra, live)
                continue
            write_json_if_changed(live, log_data)
            diagnostics.append(
                f"{BUILD_CHECKS_FILE}: {len(held)} revision(s) of rows dated after {until.isoformat()} "
                + str(sorted({f"{e.get('file')} {e.get('ticker')}" for e in held}))
            )
    return report, withheld, diagnostics


def step_build(ctx: Context) -> dict:
    if ctx.dry_run:
        return {
            "plan": "offline: merge the raw archives into data/processed/*.csv, basket_closes.csv included (append, overwrite changed rows, never delete)"
            + (f"; bounded by --date {ctx.date.isoformat()}: no row dated after it is added" if ctx.date is not None else "")
        }
    from autocall.data.build import build_all

    withheld: dict[str, int] = {}
    diagnostics: list[str] = []
    if ctx.date is not None:
        report, withheld, diagnostics = bounded_build(ctx, ctx.date)
    else:
        report = build_all(root=ctx.raw, processed=ctx.processed)
    summary, failed = {}, {}
    for name, r in report.items():
        if not r["ok"]:
            failed[name] = r["error"]
            continue
        for key, m in r["results"].items():
            summary[key] = f"{'no change' if not m['written'] else f'+{m['appended']} rows, {m['changed']} changed'}; {m['rows_after']} rows to {m['last_date']}"
        if r["info"].get("degraded"):
            summary[f"{name}_degraded"] = f"no Yahoo archive for {r['info']['degraded']}: their rows on disk are kept (freshness checked by the health step)"
        if r["info"].get("revisions"):
            summary[f"{name}_revisions"] = f"{len(r['info']['revisions'])} vendor revision(s) logged in data/processed/build_checks.json"
    if ctx.date is not None:
        held = {k: v for k, v in withheld.items() if v}
        summary["point_in_time"] = f"bounded by --date {ctx.date.isoformat()}: " + (
            f"rows dated after it withheld {held}" if held else "no row dated after it to withhold"
        )
        if diagnostics:
            summary["point_in_time_diagnostics"] = "build diagnostics withheld: " + "; ".join(diagnostics)
    for key, s in summary.items():
        ctx.say(f"build {key}: {s}")
    if failed:
        raise RefreshError(f"build failed: {failed}")
    return summary


# health
def processed_contracts() -> dict:
    from autocall.data.store import CONTRACTS

    return dict(CONTRACTS)


def runner_label() -> str:
    """Neutral label of the machine class that ran the refresh (no host name in the status file)."""
    return "github-actions" if os.environ.get("GITHUB_ACTIONS") else "local"


def local_health(ctx: Context) -> dict:
    """Offline checks of data/processed and the Eurex archive, as of `as_of(ctx)`; each entry {"passed", "detail"}. A series
    passes when its dates are monotone in file order, its key is unique and its last date (that of its stalest ticker, curve
    or column) is at most STALE_AFTER_BUSINESS_DAYS old. Data-quality checks are informational (`quality_<name>`); the Eurex
    archive ignores folders dated after --date."""
    from autocall.data.health import data_quality_checks, freshness, series_last_date
    from autocall.data.store import archive_dates, read_series

    contracts = processed_contracts()
    checks: dict[str, dict] = {}
    for name in RESULT_SERIES:
        path = ctx.processed / f"{name}.csv"
        if not path.exists():
            checks[name] = {"passed": False, "detail": "missing (run fetch_data.py build)"}
            continue
        contract = contracts.get(name)
        try:
            frame = read_series(path, contract)
        except Exception as e:  # noqa: BLE001
            checks[name] = {"passed": False, "detail": f"unreadable: {type(e).__name__}: {e}"}
            continue
        file_dates = pd.to_datetime(pd.read_csv(path, usecols=["date"], dtype=str, keep_default_na=False)["date"], format="%Y-%m-%d")
        monotone = bool(file_dates.is_monotonic_increasing)  # on the key-sorted frame this could never fail
        key = list(contract.key) if contract is not None else [c for c in frame.columns if c in ("date", "curve", "tenor_years", "maturity")]
        unique = not bool(frame.duplicated(key).any())
        if ctx.date is not None:
            frame = frame[frame["date"] <= pd.Timestamp(ctx.date)]  # rows after --date (kept on disk) are not this run's data
            if frame.empty:
                checks[name] = {"passed": False, "detail": f"no row dated {ctx.date.isoformat()} or earlier"}
                continue
        last, stalest = series_last_date(frame)
        ok_fresh, detail = freshness(last, as_of(ctx), STALE_AFTER_BUSINESS_DAYS)
        checks[name] = {
            "passed": monotone and unique and ok_fresh,
            "detail": f"{len(frame)} rows, " + (f"{stalest}: " if stalest else "") + detail
            + ("" if monotone else "; dates not monotone") + ("" if unique else "; duplicated keys"),
            "last_date": last.isoformat(),
        }
    checks_path = ctx.processed / "sx5e_history_checks.json"
    if checks_path.exists():
        rep = read_json(checks_path)
        # Blocking: Yahoo against the official rolling 3-month file. Informational: Yahoo against the frozen 2007-2016 file,
        # where Yahoo carries a few bad prints that the official file overrides in the composed series.
        for key, blocking in (("overlap_yahoo_vs_stoxx_3m", True), ("overlap_yahoo_vs_stoxx_file", False)):
            ov = rep.get(key)
            if not ov:
                checks[key] = {"passed": False, "informational": not blocking, "detail": "overlap not measured"}
                continue
            above = int(ov.get("n_days_above_tolerance", 0))
            tol_ok = float(ov.get("tolerance", OVERLAP_TOLERANCE)) <= OVERLAP_TOLERANCE
            checks[key] = {
                "passed": above == 0 and tol_ok and ov.get("n_common_days", 0) > 0,
                "informational": not blocking,
                "detail": f"{ov.get('n_common_days')} common days, max relative difference {ov.get('max_relative_difference')}, {above} above {ov.get('tolerance')}"
                + ("" if blocking else "; official file takes precedence on those days, not enforced"),
            }
    else:
        checks["overlap_yahoo_vs_stoxx_3m"] = {"passed": False, "detail": f"{checks_path.name} missing (run the build step)"}
    archived = [d for d in archive_dates("eurex", ctx.raw) if ctx.date is None or d <= ctx.date]
    if archived:
        ok_fresh, detail = freshness(archived[-1], as_of(ctx), STALE_AFTER_BUSINESS_DAYS)
        checks["eurex_archive"] = {"passed": ok_fresh, "detail": f"{len(archived)} business dates, newest {detail}", "last_date": archived[-1].isoformat()}
    else:
        checks["eurex_archive"] = {"passed": False, "detail": "no Eurex archive under data/raw/eurex"}
    for name, entry in data_quality_checks(ctx.processed, today=as_of(ctx)).items():
        checks[f"quality_{name}"] = {**entry, "informational": True}
    return checks


def step_health(ctx: Context) -> dict:
    if ctx.dry_run:
        return {
            "plan": ("live source checks skipped (--skip-fetch); " if ctx.skip_fetch else "network: one request per source; ")
            + "offline: processed series monotone and recent, Yahoo vs STOXX overlap, Eurex archive recent; informational: data-quality checks (last 31 days)"
        }
    out: dict = {}
    if ctx.skip_fetch:
        out["sources"] = {"skipped": "--skip-fetch"}
    else:
        from autocall.data.health import run_health_checks

        report = run_health_checks(today=ctx.today)
        out["sources"] = report["sources"]
        for name, r in report["sources"].items():
            ctx.sources.setdefault(name, {})
            # a source the fetch marked degraded (or failed) keeps that state when its live check passes
            state = worse_state(ctx.sources[name].get("status"), "ok" if r["ok"] else "failed")
            ctx.sources[name].update({"status": state, "health": r["detail"], "last_date": r.get("last_date")})
            ctx.say(f"health {name}: {'ok' if r['ok'] else 'FAIL'} ({r['detail']})")
    local = local_health(ctx)
    out["local"] = local
    for name, c in local.items():
        verdict = "ok" if c["passed"] else ("noted" if c.get("informational") else "FAIL")
        ctx.say(f"health {name}: {verdict} ({c['detail']})")
    ctx.checks["health"] = out
    failed = [f"{n}: {r['detail']}" for n, r in out["sources"].items() if isinstance(r, dict) and "ok" in r and not r["ok"]]
    failed += [f"{n}: {c['detail']}" for n, c in local.items() if not c["passed"] and not c.get("informational")]
    if failed:
        raise RefreshError("health checks failed: " + "; ".join(failed))
    noted = [n for n, c in local.items() if not c["passed"]]  # informational checks that did not pass
    return {"sources": "skipped" if ctx.skip_fetch else "ok", "local": f"{len(local) - len(noted)} of {len(local)} checks passed" + (f", noted (not enforced): {noted}" if noted else "")}


# calibrate
def resolve_valuation_date(ctx: Context) -> date:
    """`--date`, else the newest archived Eurex business date."""
    from autocall.market.eurex import list_available_dates

    archived = list_available_dates(ctx.raw / "eurex")
    if ctx.date is not None:
        return ctx.date
    if not archived:
        raise RefreshError("no Eurex archive under data/raw/eurex: run the fetch step first")
    return archived[-1]


def already_calibrated(ctx: Context, d: date) -> bool:
    """Processed snapshot of `d` exists and the (staged) calibration.json describes it."""
    from autocall.market.snapshot import processed_path

    if not processed_path(d, ctx.processed).exists():
        return False
    cal = ctx.metrics_dir / "calibration.json"
    if not cal.exists():
        return False
    try:
        return read_json(cal).get("valuation_date") == d.isoformat()
    except (ValueError, OSError):
        return False


def latest_snapshot_date(ctx: Context) -> date | None:
    """Date `load_market()` would price (pointer, else newest processed file), None when there is none yet."""
    from autocall.market.snapshot import resolve_market_date

    try:
        return resolve_market_date(None, ctx.processed, ctx.raw / "eurex")
    except FileNotFoundError:
        return None


def newest_snapshot(ctx: Context) -> tuple[date | None, str]:
    """The newest snapshot as scripts/calibrate_market.py judges it (`is_newest`): the later of the date `load_market()`
    prices (pointer) and the newest data/processed/market_*.json; with the reason, for the refusal message."""
    from autocall.market.snapshot import list_processed_dates

    priced = latest_snapshot_date(ctx)
    files = list_processed_dates(ctx.processed)
    newest_file = files[-1] if files else None
    candidates = [d for d in (priced, newest_file) if d is not None]
    if not candidates:
        return None, "no snapshot yet"
    newest = max(candidates)
    if newest_file is not None and newest_file == newest and (priced is None or priced < newest_file):
        why = (
            f"data/processed/market_{yyyymmdd(newest_file)}.json exists while market_latest.json names "
            f"{priced.isoformat() if priced else 'nothing'} (a calibration that did not publish, or a file copied by hand)"
        )
    else:
        why = "market_latest.json names it"
    return newest, why


def older_date_refusal(ctx: Context, d: date | None = None) -> str | None:
    """Why `d` (default --date) cannot be refreshed, or None: a date older than the newest snapshot (`newest_snapshot`).

    calibrate_market.py writes calibration.json, the pointer and the figures for the newest snapshot only, so no run can publish an older date.
    """
    d = d or ctx.date
    if d is None:
        return None
    newest, why = newest_snapshot(ctx)
    if newest is None or d >= newest:
        return None
    if ctx.date is not None and d == ctx.date:
        what = f"--date {d.isoformat()}"
    else:  # no --date: the newest Eurex archive itself is older than a snapshot already on disk
        what = (
            f"the newest archived Eurex date {d.isoformat()} (no --date given; data/raw/eurex holds nothing newer: a checkout "
            "without the raw archives of the later dates, or archives removed by hand)"
        )
    return (
        f"{what} is older than the newest snapshot {newest.isoformat()} ({why}): scripts/calibrate_market.py "
        "writes calibration.json, market_latest.json and the figures for the newest snapshot only and the analyses price "
        "load_market(), so no run can publish an older date; refused before anything was staged or written"
    )


def missing_archived_dates(ctx: Context, d: date) -> list[date]:
    """Archived Eurex dates up to `d` (never after: point in time) without a processed record, ascending, `d` excluded."""
    from autocall.market.eurex import list_available_dates
    from autocall.market.snapshot import list_processed_dates

    processed = set(list_processed_dates(ctx.processed))
    return [a for a in list_available_dates(ctx.raw / "eurex") if a < d and a not in processed]


def read_calibration_report(path: Path) -> dict | None:
    try:
        report = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return report if isinstance(report, dict) else None


def step_calibrate(ctx: Context) -> dict:
    """scripts/calibrate_market.py --date D --all-missing --until D; when D is already calibrated, only the older archived dates without a record."""
    d = resolve_valuation_date(ctx)
    ctx.valuation_date = d
    refusal = older_date_refusal(ctx, d)
    if refusal:
        raise RefreshError(refusal)
    done = already_calibrated(ctx, d)
    missing = missing_archived_dates(ctx, d)
    if ctx.dry_run:
        older = f"; compact records for {len(missing)} older archived date(s) without one: {[m.isoformat() for m in missing]}" if missing else ""
        return {
            "valuation_date": d.isoformat(),
            "plan": ("already calibrated: skip" if done else f"subprocess calibrate_market.py --date {d.isoformat()} --all-missing --until {d.isoformat()} (about 1 minute a date), metrics and figures staged")
            + older,
        }
    if done and not missing:  # settlements are final: recalibrating the same date reproduces the same surface, --force does not redo it
        ctx.say(f"calibrate: {d.isoformat()} already calibrated (processed file and calibration.json agree), skipped")
        return {"valuation_date": d.isoformat(), "skipped": "already calibrated"}
    if ctx.pointer_path().exists():
        ctx.pointer_before = ctx.pointer_path().read_bytes()
    args = [ctx.python, ctx.scripts / "calibrate_market.py", *([] if done else ["--date", d.isoformat()]), "--all-missing", "--until", d.isoformat()]
    fd, report_name = tempfile.mkstemp(prefix="autocall-calibrate-", suffix=".json")
    os.close(fd)
    report_path = Path(report_name)
    report_path.unlink()  # calibrate_market.py writes it; an absent report means it never got that far
    try:
        try:
            out = run_subprocess(ctx, [*args, "--report", report_path], "calibrate", "calibrate_market")
        except RefreshError as e:
            report = read_calibration_report(report_path)
            failed = (report or {}).get("failed") or {}
            target_ok = report is not None and not report.get("error") and d.isoformat() not in failed and (done or d.isoformat() in (report.get("calibrated") or []))
            if not failed or not target_ok:
                raise
            out = {"returncode": 1, "tail": tail(str(e), 8)}  # only older dates failed: listed and skipped
        report = read_calibration_report(report_path) or {}
    finally:
        report_path.unlink(missing_ok=True)
    skipped = {k: v for k, v in (report.get("failed") or {}).items() if k != d.isoformat()}
    compact = [x for x in (report.get("calibrated") or []) if x != d.isoformat()]
    if skipped:
        ctx.checks["calibration_skipped_dates"] = skipped
        for k, v in skipped.items():
            ctx.say(f"calibrate: {k} FAILED and skipped (an older archived date; listed in refresh_status.json): {v}")
    if compact:
        ctx.say(f"calibrate: compact records written for {compact}")
    if not done:
        ctx.produced.add("calibrate")
    if not already_calibrated(ctx, d):
        raise RefreshError(f"calibrate_market.py finished but calibration.json does not describe {d.isoformat()}")
    result = {"valuation_date": d.isoformat(), **out, "compact_records": compact, "published": report.get("published")}
    if skipped:
        result["skipped_dates"] = skipped
    if done:
        result["valuation_date_already_calibrated"] = True
    return result


# analyses
def analysis_scripts(ctx: Context) -> list[Path]:
    return [ctx.scripts / name for name in ANALYSIS_SCRIPTS if (ctx.scripts / name).exists()]


def script_timeout_s(default_s: float, script: str) -> float:
    """Timeout of analysis `script` before the deadline shortens it: its ANALYSIS_TIMEOUT_S budget when it has one (larger
    or smaller than --timeout-minutes), else `default_s` (--timeout-minutes)."""
    return float(ANALYSIS_TIMEOUT_S.get(script, default_s))


def effective_timeout_s(default_s: float, script: str, deadline_minutes: float | None) -> float:
    """Longest a script can run in a run started with --timeout-minutes default_s / 60 and --deadline-minutes: its timeout,
    bounded by the whole deadline (the analyses start after fetch, build and calibrate, so this is an upper bound)."""
    t = script_timeout_s(default_s, script)
    return t if deadline_minutes is None else min(t, 60.0 * deadline_minutes)


INLIFE_STRIKE_FIELDS = ("valuation_date", "coupon_quoted", "spot", "price_at_quoted", "price_at_quoted_stderr", "mc")


def inlife_strike_terms_problem(metrics: Path, valuation_date: date) -> str | None:
    """None, or why the staged inlife.json cannot be published with the staged pricing.json. run_inlife.py values the note
    at the terms of the archived pricing.json of its strike date; when that date is this run's valuation date, publish
    replaces that archive, so a difference between the terms the block used (coupon, spot, Monte Carlo price and settings)
    and the staged pricing.json fails the step, naming the fields."""
    try:
        inlife = read_json(Path(metrics) / "inlife.json")
        pricing = read_json(Path(metrics) / "pricing.json")
    except (OSError, ValueError) as e:
        return f"inlife.json or pricing.json unreadable in the staged metrics ({type(e).__name__}: {e})"
    live = inlife.get("live_tracking") or {}
    if live.get("status") != "ok":
        return None
    note = live.get("note") or {}
    if note.get("strike_date") != valuation_date.isoformat():
        return None
    used = {"valuation_date": note.get("strike_date"), "coupon_quoted": note.get("coupon_rate"), "spot": note.get("strike_spot")}
    check = live.get("strike_date_check") or {}
    if "mc_price_at_quoted" in check:
        used |= {"price_at_quoted": check.get("mc_price_at_quoted"), "price_at_quoted_stderr": check.get("mc_stderr"), "mc": check.get("mc_settings")}
    staged = {k: pricing.get(k) for k in INLIFE_STRIKE_FIELDS}
    staged["mc"] = {k: (pricing.get("mc") or {}).get(k) for k in ("n_paths", "steps_per_year", "seed", "antithetic")}
    differ = sorted(k for k, v in used.items() if v != staged[k])
    if not differ:
        return None
    source = check.get("mc_source") or str(note.get("coupon_source", "")).split(":")[0] or "the archived pricing.json"
    return (
        f"run_inlife: the live note is struck on {valuation_date.isoformat()}, the date this run re-publishes, at the terms of {source}; "
        f"the staged pricing.json differs on {differ} (in-life block {[used[k] for k in differ]}, staged {[staged[k] for k in differ]}): "
        "publishing would archive terms the in-life block does not quote. Nothing published. Only a successful publish replaces "
        "that archive, so a new pricing of the strike date cannot go through a refresh until autocall.analysis.inlife reads the "
        "staged pricing.json of the strike date (history_roots); keep the pricing of the strike date unchanged meanwhile"
    )


def missing_outputs(base: Path, script: str, since: float) -> list[str]:
    """Declared outputs of `script` (ANALYSIS_OUTPUTS, relative to `base`) not written at or after `since` (epoch s).

    The staging copy is seeded with copy2 (old modification times), so an output the script did not
    rewrite keeps its old time and is reported here.
    """
    out = []
    for pattern in ANALYSIS_OUTPUTS.get(script, ()):
        files = sorted(Path(base).glob(pattern))
        if not files or not all(f.stat().st_mtime >= since - 1.0 for f in files):
            out.append(pattern)
    return out


def step_analyses(ctx: Context) -> dict:
    if ctx.skip_analyses:
        return {"skipped": "--skip-analyses"}
    scripts = analysis_scripts(ctx)
    if ctx.dry_run:
        return {
            "plan": f"subprocesses with AUTOCALL_RESULTS_DIR=<staging>, timeout {ctx.timeout_s / 60:.0f} min each unless ANALYSIS_TIMEOUT_S gives the script its own budget, each script once, in dependency order",
            "scripts": [p.name for p in scripts],
            "timeouts_minutes": {p.name: round(script_timeout_s(ctx.timeout_s, p.name) / 60, 1) for p in scripts},
        }
    out = {}
    base = ctx.staging or ctx.results
    for script in scripts:
        started = time.time()
        out[script.name] = run_subprocess(ctx, [ctx.python, script], script.stem, script.stem, timeout_s=ANALYSIS_TIMEOUT_S.get(script.name))
        ctx.produced.add("analyses")
        missing = missing_outputs(base, script.name, started)
        if missing:
            raise RefreshError(f"{script.stem}: exit code 0 but it did not write {missing} (ANALYSIS_OUTPUTS)")
        if script.name == "run_inlife.py" and ctx.valuation_date is not None:
            problem = inlife_strike_terms_problem(base / "metrics", ctx.valuation_date)
            if problem:
                raise RefreshError(problem)
    ctx.checks["analyses_outputs"] = {name: list(ANALYSIS_OUTPUTS.get(name, ())) for name in out}
    return {name: f"{r['seconds']}s" for name, r in out.items()}


# checks (post-checks)
def _get(d: dict, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def post_checks(
    calibration: dict,
    pricing: dict,
    valuation_date: date,
    previous_row: dict | None,
    other_sections: dict[str, dict] | None = None,
    *,
    rmse_limit: float = RMSE_LIMIT_VOL_POINTS,
    coupon_limit: float = COUPON_DRIFT_LIMIT,
    coupon_cap: float = COUPON_DRIFT_CAP,
    vol_move_explains: float = ATM_VOL_MOVE_EXPLAINS,
    rate_move_explains: float = RATE_MOVE_EXPLAINS,
    div_move_explains: float = DIV_MOVE_EXPLAINS,
) -> dict:
    """Pure post-check rules on metrics dicts; returns {name: {"passed", "detail", ...}}. A missing key fails (no default).

    coupon_drift: |coupon - previous row's coupon| <= min(coupon_limit x sqrt(max(1, gap in weeks)), coupon_cap), the gap
    being the calendar days between the two valuation dates / 7. Beyond that the drift passes only when a market move explains
    it: 5y ATM forward vol, 5y zero rate or 5y dividend yield beyond its threshold (the last two read from the previous row).
    Anything else needs human review (`--accept-coupon-drift`, applied by `step_checks`)."""
    checks: dict[str, dict] = {}

    rmse = _get(calibration, "fit", "final_rmse_vol_points_unweighted")
    checks["calibration_rmse"] = {
        "passed": isinstance(rmse, (int, float)) and rmse < rmse_limit,
        "value": rmse,
        "limit": rmse_limit,
        "detail": f"RMSE {rmse:.4f} vol points (limit {rmse_limit})" if isinstance(rmse, (int, float)) else "fit.final_rmse_vol_points_unweighted missing",
    }

    model = _get(calibration, "fit", "final_model")
    spec_passed = _get(calibration, "arbitrage", "spec_grid", model, "passed")
    wide_passed = _get(calibration, "arbitrage", "final_wide_grid", "passed")
    far_passed = _get(calibration, "arbitrage", "final_far_grid_k_-10_10", "passed")
    checks["arbitrage"] = {
        "passed": spec_passed is True and wide_passed is True,
        "spec_grid": spec_passed,
        "wide_grid": wide_passed,
        "far_grid_informational": far_passed,
        "detail": f"spec grid {spec_passed}, wide grid {wide_passed}, far grid {far_passed} (model {model})",
    }

    coupon = pricing.get("coupon_solved")
    vol5 = _get(calibration, "atm_fwd_vol_by_year", "5y")
    if not isinstance(coupon, (int, float)) or not isinstance(vol5, (int, float)):
        checks["coupon_drift"] = {"passed": False, "detail": "coupon_solved or atm_fwd_vol_by_year.5y missing"}
    elif previous_row is None:
        checks["coupon_drift"] = {"passed": True, "coupon": coupon, "detail": "no previous timeseries row"}
    else:
        try:
            prev_c, prev_v = float(previous_row["coupon_solved"]), float(previous_row["atm_fwd_vol_5y"])
        except (KeyError, TypeError, ValueError):
            checks["coupon_drift"] = {"passed": False, "detail": "previous row lacks coupon_solved or atm_fwd_vol_5y"}
        else:
            dc, dv = coupon - prev_c, vol5 - prev_v
            try:
                gap_days = (valuation_date - date.fromisoformat(str(previous_row.get("valuation_date")))).days
            except ValueError:
                gap_days = 7  # an unreadable previous date: the one-week limit
            gap_weeks = max(1.0, gap_days / 7.0)
            limit = min(coupon_limit * math.sqrt(gap_weeks), coupon_cap)
            within = abs(dc) <= limit
            moves = {"5y ATM vol": (dv, vol_move_explains, 100.0, "points")}
            for label, key, cal_key, threshold in (
                ("5y zero rate", "zero_rate_5y", "zero_rate_by_year", rate_move_explains),
                ("5y dividend yield", "div_yield_5y", "div_yield_by_year", div_move_explains),
            ):
                now = _get(calibration, cal_key, "5y")
                try:
                    before = float(previous_row[key])
                except (KeyError, TypeError, ValueError):
                    continue  # an older row without the column: that move cannot explain the drift
                if isinstance(now, (int, float)):
                    moves[label] = (now - before, threshold, 1e4, "bp")
            explained_by = [label for label, (move, threshold, _, _) in moves.items() if abs(move) > threshold]
            explained = bool(explained_by)
            checks["coupon_drift"] = {
                "passed": within or explained,
                "coupon": coupon,
                "previous_coupon": prev_c,
                "difference_bp": 1e4 * dc,
                "limit_bp": 1e4 * limit,
                "gap_days": gap_days,
                "atm_vol_5y_move_points": 100 * dv,
                **({"zero_rate_5y_move_bp": 1e4 * moves["5y zero rate"][0]} if "5y zero rate" in moves else {}),
                **({"div_yield_5y_move_bp": 1e4 * moves["5y dividend yield"][0]} if "5y dividend yield" in moves else {}),
                "explained_by": explained_by,
                "previous_valuation_date": previous_row.get("valuation_date"),
                "detail": (
                    f"coupon {1e4 * dc:+.0f} bp vs {previous_row.get('valuation_date')} ({gap_days} days earlier; limit {1e4 * limit:.0f} bp), "
                    + ", ".join(f"{label} {scale * move:+.2f} {unit}" for label, (move, _, scale, unit) in moves.items())
                    + ("" if within else (f" (explained by the move of the {', '.join(explained_by)})" if explained else " (needs human review)"))
                ),
            }

    dates = {"calibration": calibration.get("valuation_date"), "pricing": pricing.get("valuation_date")}
    for name, section in (other_sections or {}).items():
        dates[name] = (
            _get(section, "market", "valuation_date")
            or _get(section, "settings", "valuation_date")
            or _get(section, "today", "market_valuation_date")  # backtest_historical_terms.json
            or section.get("valuation_date")
        )
    expected = valuation_date.isoformat()
    wrong = {k: v for k, v in dates.items() if v != expected}
    checks["valuation_dates"] = {"passed": not wrong, "expected": expected, "found": dates, "detail": "all metrics dated " + expected if not wrong else f"not dated {expected}: {wrong}"}
    return checks


def read_timeseries(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=list(TIMESERIES_COLUMNS))
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def previous_row(path: Path, valuation_date: date) -> dict | None:
    """Last timeseries row strictly before `valuation_date`, as {column: str}."""
    ts = read_timeseries(path)
    if "valuation_date" not in ts.columns or len(ts) == 0:
        return None
    before = ts[ts["valuation_date"] < valuation_date.isoformat()].sort_values("valuation_date")
    return None if len(before) == 0 else before.iloc[-1].to_dict()


def step_checks(ctx: Context) -> dict:
    if ctx.valuation_date is None:
        ctx.valuation_date = resolve_valuation_date(ctx)
    if ctx.dry_run:
        return {
            "plan": f"RMSE < {RMSE_LIMIT_VOL_POINTS} vp; arbitrage grids; coupon within {1e4 * COUPON_DRIFT_LIMIT:.0f} bp x sqrt(weeks since the previous row) "
            f"(at most {1e4 * COUPON_DRIFT_CAP:.0f} bp) unless the 5y ATM vol moved > {100 * ATM_VOL_MOVE_EXPLAINS:.0f} points or the 5y rate or dividend yield > "
            f"{1e4 * RATE_MOVE_EXPLAINS:.0f} bp; metrics dated {ctx.valuation_date.isoformat()}; pytest on {len(fast_tests(ctx.root))} files"
            + (" (skipped: --skip-tests)" if ctx.skip_tests else ""),
        }
    mdir = ctx.metrics_dir
    missing = [n for n in ("calibration.json", "pricing.json") if not (mdir / n).exists()]
    if missing:
        raise RefreshError(f"post-checks: {missing} missing in {repo_path(ctx, mdir)}")
    calibration, pricing = read_json(mdir / "calibration.json"), read_json(mdir / "pricing.json")
    others = {n: read_json(mdir / f"{n}.json") for n in DATED_SECTIONS if (mdir / f"{n}.json").exists()}
    checks = post_checks(calibration, pricing, ctx.valuation_date, previous_row(ctx.timeseries_path, ctx.valuation_date), others)
    drift = checks.get("coupon_drift", {})
    if ctx.accept_coupon_drift is not None:
        if ctx.accept_coupon_drift != ctx.valuation_date:
            ctx.say(f"--accept-coupon-drift {ctx.accept_coupon_drift.isoformat()} ignored: this run checks {ctx.valuation_date.isoformat()}")
        elif not drift.get("passed") and "difference_bp" in drift:  # a reviewed drift; a missing key is not accepted
            drift.update(
                {
                    "passed": True,
                    "accepted": f"--accept-coupon-drift {ctx.accept_coupon_drift.isoformat()}",
                    "detail": drift["detail"] + f"; accepted by --accept-coupon-drift {ctx.accept_coupon_drift.isoformat()} (human review)",
                }
            )
    if ctx.skip_tests:
        checks["tests"] = {"passed": True, "skipped": True, "detail": "--skip-tests"}
    else:
        tests = fast_tests(ctx.root)
        try:
            # No -q: addopts in pyproject.toml already adds it, and a second -q drops the "N failed, M passed" line from the tail.
            out = run_subprocess(ctx, [ctx.python, "-m", "pytest", *tests, "-p", "no:cacheprovider"], "pytest", "pytest", extra_env={GATE_ENV: "1"})
            last = out["tail"].splitlines()[-1].strip() if out["tail"].strip() else ""
            checks["tests"] = {"passed": True, "detail": f"{len(tests)} files green in {out['seconds']}s" + (f" ({last.strip('= ')})" if last else ""), "files": tests}
        except RefreshError as e:
            checks["tests"] = {"passed": False, "detail": str(e), "files": tests}
    ctx.checks["post"] = checks
    for name, c in checks.items():
        ctx.say(f"check {name}: {'ok' if c['passed'] else 'FAIL'} ({c['detail'] if len(c['detail']) < 400 else tail(c['detail'], 6)})")
    failed = [f"{n}: {c['detail']}" for n, c in checks.items() if not c["passed"]]
    if failed:
        raise RefreshError("post-checks failed: " + " | ".join(failed))
    return {n: "ok" for n in checks}


# docs
def load_renderer(ctx: Context):
    """scripts/render_docs.py of `ctx.root` as a module (it is a script, not a package module)."""
    path = ctx.scripts / RENDERER
    if not path.is_file():
        raise RefreshError(f"{repo_path(ctx, path)} not found: the documents cannot be rendered")
    name = "_refresh_render_docs"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve their module through sys.modules while the file executes
    spec.loader.exec_module(module)
    return module


class RenderProblems(RefreshError):
    """The renderer reported problems (a missing metrics key, a failed or malformed template assertion); `problems` lists them."""

    def __init__(self, message: str, problems: Sequence[str]):
        super().__init__(message)
        self.problems = list(problems)


def undeclared_targets(targets: Sequence[str]) -> list[str]:
    return [t for t in targets if t not in RENDERED_DOCS]


def declared_header_targets(ctx: Context, renderer) -> list[str]:
    """Targets named by the header line of every template, read before rendering (a header the renderer cannot parse is
    left to it: it reports that as a render problem)."""
    targets = []
    for template in renderer.find_templates(ctx.root):
        try:
            first = template.read_text(encoding="utf-8").splitlines()[:1]
        except (OSError, UnicodeDecodeError):
            continue
        m = renderer.HEADER_RE.match(first[0]) if first else None
        if m:
            targets.append(Path(m.group("target")).as_posix())
    return targets


def undeclared_error(undeclared: Sequence[str]) -> RefreshError:
    return RefreshError(
        f"render_docs: targets {list(undeclared)} are not in RENDERED_DOCS: declare them in scripts/refresh.py and in the commit step of .github/workflows/refresh.yml"
    )


def render_documents(ctx: Context) -> list[tuple[str, str]]:
    """Every docs/templates/*.tmpl of `ctx.root` rendered in memory from `ctx.metrics_dir`: [(target, text)]; writes nothing.
    RenderProblems with every problem the renderer reports, or with the exception when it crashes. RefreshError when the
    renderer is missing or a target is outside RENDERED_DOCS (checked on the template headers first, so it stays a hard
    error when another template also fails)."""
    renderer = load_renderer(ctx)
    undeclared = undeclared_targets(declared_header_targets(ctx, renderer))
    if undeclared:
        raise undeclared_error(undeclared)
    try:
        rendered = renderer.render_all(ctx.root, ctx.metrics_dir)
    except renderer.RenderError as e:
        shown = e.problems[:10]
        more = f"; ... {len(e.problems) - len(shown)} more" if len(e.problems) > len(shown) else ""
        raise RenderProblems(
            f"render_docs: {len(e.problems)} problem(s) rendering docs/templates from {repo_path(ctx, ctx.metrics_dir)} (edit the template or the metrics code): "
            + "; ".join(shown) + more,
            e.problems,
        ) from e
    except Exception as e:  # noqa: BLE001 - a renderer crash is a render failure
        problem = f"scripts/{RENDERER} raised {type(e).__name__}: {e} (rendering from {repo_path(ctx, ctx.metrics_dir)}; fix the renderer or the metrics code)"
        raise RenderProblems(f"render_docs: {problem}", [problem]) from e
    targets = [r.target.as_posix() for r in rendered]
    undeclared = undeclared_targets(targets)
    if undeclared:
        raise undeclared_error(undeclared)
    return [(t, r.text) for t, r in zip(targets, rendered)]


class Rollback:
    """Undo log of the publish step: `undo()` runs the recorded actions in reverse order (a failure after the swap puts the
    previous results, documents and history folder back); `commit()` runs the clean-ups once everything succeeded."""

    def __init__(self) -> None:
        self.actions: list[tuple[str, Callable[[], None]]] = []
        self.cleanups: list[Callable[[], None]] = []

    def add(self, label: str, action: Callable[[], None]) -> None:
        self.actions.append((label, action))

    def on_commit(self, cleanup: Callable[[], None]) -> None:
        self.cleanups.append(cleanup)

    def undo(self) -> list[str]:
        """Every action, last first; the errors of those that failed (the others still run)."""
        errors = []
        for label, action in reversed(self.actions):
            try:
                action()
            except Exception as e:  # noqa: BLE001 - reported in the failure reason
                errors.append(f"{label}: {type(e).__name__}: {e}")
        self.actions.clear()
        return errors

    def commit(self) -> None:
        for cleanup in self.cleanups:
            cleanup()
        self.actions.clear()
        self.cleanups.clear()


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_documents(root: Path, docs: Sequence[tuple[str, str]], undo: Rollback | None = None) -> dict[str, str]:
    """Write each rendered document whose text differs from the file (atomic rename); {target: "written" | "unchanged"}.

    With `undo`, the previous text of every written document (or its absence) is recorded for rollback.
    """
    out: dict[str, str] = {}
    for target, text in docs:
        path = Path(root) / target
        previous = read_text_or_none(path) if path.is_file() else None
        if previous == text:
            out[target] = "unchanged"
            continue
        if undo is not None:
            undo.add(f"restore {target}", lambda path=path, previous=previous: path.unlink(missing_ok=True) if previous is None else _write_text_atomic(path, previous))
        _write_text_atomic(path, text)
        out[target] = "written"
    return out


def split_stale_banner(text: str) -> tuple[str | None, str]:
    """(`shown` of the stale banner on the first line, STALE_BANNER or STALE_BANNER_FR, text without that line and the blank line
    after it); (None, text) without one."""
    first, _, rest = text.partition("\n")
    m = STALE_BANNER_RE.match(first)
    if not m:
        return None, text
    return m.group("shown"), rest[1:] if rest.startswith("\n") else rest


def with_stale_banner(text: str, shown_valuation_date: str | None, failed_on: date, target: str | None = None) -> tuple[str, str, bool]:
    """`text` under a stale banner line: (new text, what the banner says it shows, whether a banner was already there).
    STALE_BANNER_FR for a target of RENDERED_DOCS_FR, else STALE_BANNER. An existing banner is replaced, not stacked, and
    keeps its date; otherwise it names `shown_valuation_date`, that of the live metrics the text was rendered from."""
    french = target in RENDERED_DOCS_FR
    previous, body = split_stale_banner(text)
    shown = shown_in_language(previous, french) if previous is not None else shown_phrase(shown_valuation_date, french)
    template = STALE_BANNER_FR if french else STALE_BANNER
    return template.format(shown=shown, failed_on=failed_on.isoformat()) + "\n\n" + body, shown, previous is not None


def stale_documents(root: Path) -> dict[str, str]:
    """{target: what its banner says it shows} for every RENDERED_DOCS file of `root` that starts with a stale banner (either language)."""
    out = {}
    for target in RENDERED_DOCS:
        path = Path(root) / target
        if path.is_file():
            shown, _ = split_stale_banner(path.read_text(encoding="utf-8"))
            if shown is not None:
                out[target] = shown
    return out


def live_valuation_date(ctx: Context) -> str | None:
    """Valuation date of the live (not staged) metrics: the metrics the documents on disk were rendered from."""
    for name in ("calibration.json", "pricing.json"):
        try:
            vd = read_json(ctx.results / "metrics" / name).get("valuation_date")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(vd, str) and vd:
            return vd
    return None


def stale_docs(ctx: Context, problems: Sequence[str]) -> dict:
    """Render failure of a refresh: each existing RENDERED_DOCS file keeps its text under a stale banner (written by publish).

    Returns the docs block of the status file: {"status": "stale", "problems", "failed_on", "documents"}, with `shows` in English. A document that does not exist yet is not created.
    """
    shown_vd = live_valuation_date(ctx)
    docs, documents = [], {}
    for target in RENDERED_DOCS:
        path = ctx.root / target
        if not path.is_file():
            documents[target] = {"banner": "none: the file does not exist, not created"}
            continue
        text, shown, had = with_stale_banner(path.read_text(encoding="utf-8"), shown_vd, ctx.today, target)
        docs.append((target, text))
        # the status file stays in English whatever the banner's language (its readers print `shows` in English sentences)
        documents[target] = {"banner": "kept from an earlier refresh, failure date updated" if had else "added", "shows": shown_in_language(shown, False)}
    ctx.rendered_docs = docs
    return {
        "status": "stale",
        "detail": "rendering failed: the metrics, the history and the timeseries row are published, the documents keep their previous text under a stale banner "
        "until a render succeeds (edit the template, or the code that writes the metrics, never a metrics file)",
        "failed_on": ctx.today.isoformat(),
        "problems": list(problems),
        "documents": documents,
    }


def step_docs(ctx: Context) -> dict:
    """Render the documents from the metrics being checked; publish writes them (`--only docs` writes them in place).
    A render error leaves the text under STALE_BANNER and the refresh goes on (`stale_docs`); with `--only docs` it fails,
    like `make docs`. A missing renderer or a target outside RENDERED_DOCS always fails."""
    if ctx.dry_run:
        templates = sorted(p.name for p in (ctx.root / "docs" / "templates").glob("*.tmpl"))
        return {
            "plan": f"scripts/{RENDERER} in memory on the staged metrics: {list(RENDERED_DOCS)}; publish writes the documents that changed; "
            "a render error keeps their previous text under a stale banner and publishes the metrics; a missing renderer or a target outside RENDERED_DOCS "
            "fails the refresh; the .docx of the note stays manual (make note)",
            "templates": templates,
        }
    try:
        docs = render_documents(ctx)
    except RenderProblems as e:
        if ctx.only == "docs":
            raise
        ctx.docs = stale_docs(ctx, e.problems)
        ctx.say(f"docs: STALE, {len(e.problems)} render problem(s), the documents keep their previous text under a stale banner (written by publish): {e}")
        return {"status": "stale", "n_problems": len(e.problems), "documents": ctx.docs["documents"]}
    if ctx.only == "docs":
        note_before = read_text_or_none(ctx.root / NOTE)
        written = write_documents(ctx.root, docs)
        for target, state in written.items():
            ctx.say(f"docs: {target} {state}")
        hint = note_docx_hint(note_before, dict(docs).get(NOTE)) if written.get(NOTE) == "written" else None
        if hint:
            ctx.say(f"docs: {hint}")
        block = {
            "status": "ok",
            "detail": "re-rendered in place from the live metrics by `scripts/refresh.py --only docs` (`make docs`) after the last refresh",
            "rendered": [t for t, _ in docs],
            "written": written,
            "updated_by": "--only docs",
            "updated_at": utc_now().isoformat(),
        }
        updated = update_status_docs(ctx, block)
        ctx.say(f"docs: {'docs block of ' + str(ctx.status_path) + ' updated' if updated else 'no status file to update'}")
        return {"written": written, **({"note_docx": hint} if hint else {})}
    ctx.rendered_docs = docs
    changed = [t for t, text in docs if not ((ctx.root / t).is_file() and (ctx.root / t).read_text(encoding="utf-8") == text)]
    ctx.docs = {"status": "ok", "rendered": [t for t, _ in docs], "changed": changed}
    ctx.say(f"docs: {len(docs)} documents rendered from {ctx.metrics_dir}; changed: {changed or 'none'} (written by publish)")
    return {"rendered": [t for t, _ in docs], "changed": changed}


def read_text_or_none(path: Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def note_docx_hint(before: str | None, after: str | None) -> str | None:
    """What the publish or `--only docs` summary says about the Word note when docs/note.md was rewritten from `before` to
    `after`: None when the text did not change, NOTE_DOCX_CHECK_HINT when the render only removed the stale banner (the text
    below it is the one rendered), NOTE_DOCX_HINT otherwise."""
    if after is None or before == after:
        return None
    if before is not None:
        shown, body = split_stale_banner(before)
        if shown is not None and body == after:
            return NOTE_DOCX_CHECK_HINT
    return NOTE_DOCX_HINT


def update_status_docs(ctx: Context, block: dict) -> bool:
    """Replace the docs block of an existing, readable results/refresh_status.json by `block` (the other fields kept).

    For `--only docs`. Nothing is written, and False is returned, without a status file, with an unreadable one or while a run is under way.
    """
    path = ctx.status_path
    try:
        status = read_json(path) if path.exists() else None
    except (OSError, ValueError):
        status = None
    if not isinstance(status, dict) or status.get("status") == "running":
        return False
    status["docs"] = block
    write_json(path, status)
    return True


def docs_status(ctx: Context, previous: dict | None) -> dict:
    """docs block of refresh_status.json, `shows` in English. After publish wrote the documents: the docs step's block with
    what was written. Otherwise the documents on disk: "stale" when some still carry a STALE_BANNER (with the problems of
    the previous status file, when it recorded them), else "unchanged"."""
    if ctx.docs is not None and ctx.docs_written is not None:
        return {**ctx.docs, "written": ctx.docs_written}
    banners = stale_documents(ctx.root)
    if not banners:
        return {"status": "unchanged", "detail": "no document was written in this run"}
    prev_docs = (previous or {}).get("docs") if isinstance(previous, dict) else None
    out = {
        "status": "stale",
        "detail": "no document was written in this run; these documents still carry the stale banner of an earlier refresh",
        "documents": {t: {"banner": "kept from an earlier refresh", "shows": shown_in_language(shown, False)} for t, shown in banners.items()},
    }
    if isinstance(prev_docs, dict) and prev_docs.get("status") == "stale":
        out["problems"] = prev_docs.get("problems", [])
        out["failed_on"] = prev_docs.get("failed_on")
    return out


# publish
def timeseries_row(calibration: dict, pricing: dict, sources: dict, refreshed_at: datetime) -> dict:
    """One results/timeseries.csv row from the metrics; a missing key raises (nothing is defaulted)."""
    model = calibration["fit"]["final_model"]
    arb = bool(calibration["arbitrage"]["spec_grid"][model]["passed"]) and bool(calibration["arbitrage"]["final_wide_grid"]["passed"])
    row = {
        "valuation_date": calibration["valuation_date"],
        "refreshed_at": refreshed_at.isoformat(timespec="seconds"),
        "spot": calibration["spot"],
        **{f"zero_rate_{y}": calibration["zero_rate_by_year"][y] for y in YEARS},
        **{f"div_yield_{y}": calibration["div_yield_by_year"][y] for y in YEARS},
        **{f"atm_fwd_vol_{y}": calibration["atm_fwd_vol_by_year"][y] for y in YEARS},
        "skew_90_110_1y": calibration["skew_90_110_vol_points"]["1y"],
        "skew_90_110_5y": calibration["skew_90_110_vol_points"]["5y"],
        "coupon_solved": pricing["coupon_solved"],
        "coupon_solved_stderr": pricing["coupon_solved_stderr"],
        "coupon_quoted": pricing["coupon_quoted"],
        "expected_life_years": pricing["decomposition"]["expected_life_years"]["value"],
        "p_capital_loss": pricing["decomposition"]["maturity"]["p_capital_loss"]["value"],
        "calibration_rmse_vol_points": calibration["fit"]["final_rmse_vol_points_unweighted"],
        "arbitrage_passed": arb,
        **{f"source_{s}": (sources.get(s) or {}).get("status", "unknown") for s in SOURCES},
    }
    if pricing["valuation_date"] != row["valuation_date"]:
        raise RefreshError(f"pricing.json is dated {pricing['valuation_date']}, calibration.json {row['valuation_date']}")
    return row


def check_timeseries(path: Path) -> pd.DataFrame:
    """results/timeseries.csv as read, after checking its columns are TIMESERIES_COLUMNS (raises RefreshError otherwise).

    Run by publish before anything moves, so that a file migrated by hand only halfway fails the run with nothing published.
    """
    path = Path(path)
    ts = read_timeseries(path)
    if list(ts.columns) != list(TIMESERIES_COLUMNS):
        raise RefreshError(f"{path.name} has columns {list(ts.columns)}, expected {list(TIMESERIES_COLUMNS)}: migrate the file by hand")
    return ts


def append_timeseries(path: Path, row: dict, replace: bool = False, undo: Rollback | None = None) -> str:
    """Append `row`, or replace the row of the same valuation_date when `replace`; "appended", "replaced" or "already present".

    With `undo`, the previous bytes of the file (or its absence) are recorded first for rollback.
    """
    path = Path(path)
    ts = check_timeseries(path)
    present = ts["valuation_date"] == row["valuation_date"]
    if present.any() and not replace:
        return "already present"
    state = "replaced" if present.any() else "appended"
    ts = ts[~present]
    new = pd.DataFrame([{k: row[k] for k in TIMESERIES_COLUMNS}]).astype(str)
    ts = pd.concat([ts, new], ignore_index=True).sort_values("valuation_date", kind="mergesort")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    tmp.write_text(ts.to_csv(index=False, lineterminator="\n"))
    if undo is not None:
        previous = path.read_bytes() if path.exists() else None

        def restore() -> None:
            if previous is None:
                path.unlink(missing_ok=True)
            else:
                back = path.with_suffix(".csv.tmp")
                back.write_bytes(previous)
                back.replace(path)

        undo.add(f"restore {path.name}", restore)
    tmp.replace(path)
    return state


def history_complete(hist: Path) -> bool:
    """`hist` (results/history/<YYYYMMDD>) holds every entry of HISTORY_LAYOUT and no figures/ copy (the older layout);
    the HISTORY_OPTIONAL entries (changes.json) are not required."""
    hist = Path(hist)
    metrics = hist / "metrics"
    return (
        metrics.is_dir()
        and any(metrics.glob("*.json"))
        and (hist / FIGURES_MANIFEST).is_file()
        and (hist / ARCHIVE_RECORD).is_file()
        and not (hist / "figures").exists()
    )


def already_published(ctx: Context, d: date) -> bool:
    """History folder of `d` complete in the current layout (`history_complete`) and the timeseries has its row."""
    if not history_complete(ctx.history_dir(d)):
        return False
    ts = read_timeseries(ctx.timeseries_path)
    return "valuation_date" in ts.columns and bool((ts["valuation_date"] == d.isoformat()).any())


def restore_dir(live: Path, old: Path, had_live: bool, staged: Path | None = None) -> None:
    """Put results/<dir> back as it was before `swap_in`, from any state an interrupt leaves between its renames (idempotent).
    Nothing to do when a live copy existed (`had_live`) and `old` (`<dir>.previous`) is gone. Otherwise a live copy is the
    staged one moved in: it goes back to `staged` when that slot is free (else is deleted), and `old`, when there is one,
    goes back into place."""
    if had_live and not old.exists():
        return
    if live.exists():
        if staged is not None and staged.parent.is_dir() and not staged.exists():
            live.rename(staged)
        else:
            shutil.rmtree(live)
    if had_live:
        old.rename(live)


def restore_history(hist: Path, old: Path, existed: bool, tmp: Path | None = None) -> None:
    """Put results/history/<YYYYMMDD> back as it was before `archive_results` (idempotent): its temporary folder `tmp` is
    deleted; `old` (`<YYYYMMDD>.previous`, there once the folder that `existed` was moved aside) goes back into place, or the
    folder this publish created is deleted."""
    if tmp is not None and tmp.exists():
        shutil.rmtree(tmp)
    if existed and not old.exists():
        return
    if hist.exists():
        shutil.rmtree(hist)
    if existed:
        old.rename(hist)


def restore_file(path: Path, previous: bytes | None) -> None:
    """`path` back to the bytes `previous` (None: it did not exist) through a temporary file and a rename, unless it already
    holds them; the temporary file of an interrupted write (`<name>.tmp`) is deleted."""
    tmp = path.with_name(path.name + ".tmp")
    if previous is None:
        path.unlink(missing_ok=True)
    elif not (path.is_file() and path.read_bytes() == previous):
        tmp.write_bytes(previous)
        tmp.replace(path)
    tmp.unlink(missing_ok=True)


def _journal_text(data: bytes) -> str:
    return data.decode("utf-8", "surrogateescape")  # any bytes survive the JSON round trip


def _journal_bytes(text: str | None) -> bytes | None:
    return None if text is None else text.encode("utf-8", "surrogateescape")


def publish_journal_path(ctx: Context) -> Path:
    return ctx.results / PUBLISH_JOURNAL


def publish_journal(ctx: Context, d: date, pairs: Sequence[tuple[Path, Path]], archiving: bool) -> dict:
    """The PUBLISH_JOURNAL of a publish of `d` about to move `pairs` (live, staged) and, when `archiving`, to write its history
    folder; read before anything moves: which live directories exist, the previous bytes of each document whose text
    changes and of the timeseries file (None: absent), whether the history folder exists."""
    documents = {}
    for target, text in ctx.rendered_docs or []:
        path = ctx.root / target
        if (read_text_or_none(path) if path.is_file() else None) != text:
            documents[target] = _journal_text(path.read_bytes()) if path.is_file() else None
    ts, hist = ctx.timeseries_path, ctx.history_dir(d)
    return {
        "pid": os.getpid(),
        "valuation_date": d.isoformat(),
        "written_at": utc_now().isoformat(),
        "committed": False,
        "dirs": {live.name: live.exists() for live, _ in pairs},
        "documents": documents,
        "timeseries": {"previous": _journal_text(ts.read_bytes()) if ts.exists() else None},
        "history": {"name": hist.name, "existed": hist.exists(), "tmp": f".{hist.name}.tmp-{os.getpid()}"} if archiving else None,
    }


def read_publish_journal(ctx: Context) -> dict | None:
    """results/PUBLISH_JOURNAL, None when absent; an unreadable one raises RefreshError."""
    path = publish_journal_path(ctx)
    if not path.exists():
        return None
    try:
        journal = read_json(path)
    except (OSError, ValueError) as e:
        journal = e
    if not isinstance(journal, dict):
        raise RefreshError(f"results/{PUBLISH_JOURNAL} cannot be read ({journal!r:.200}): a publish was killed and its journal is unusable; inspect results/ by hand")
    return journal


def undo_publish(ctx: Context, journal: dict, staging: Path | None = None, uncommit: bool = False) -> list[str]:
    """Roll back the publish that `journal` describes from the files alone (after a failure or interrupt, or in
    `startup_repairs` after a kill); returns the errors. With `uncommit` (the commit write may have landed) the journal is
    first rewritten as not committed, or deleted when that fails. Each restore is idempotent and runs even when another
    fails; the journal is deleted when nothing failed, else kept for the next run."""
    errors: list[str] = []

    def attempt(label: str, action: Callable[[], None]) -> bool:
        try:
            action()
            return True
        except Exception as e:  # noqa: BLE001 - reported in the failure reason
            errors.append(f"{label}: {type(e).__name__}: {e}")
            return False

    path = publish_journal_path(ctx)
    if uncommit and not attempt(f"results/{PUBLISH_JOURNAL} marked not committed", lambda: write_json(path, {**journal, "committed": False})):
        attempt(f"results/{PUBLISH_JOURNAL} deleted", lambda: path.unlink(missing_ok=True))
    ts = journal.get("timeseries")
    if isinstance(ts, dict):
        attempt(f"restore {TIMESERIES_FILE}", lambda: restore_file(ctx.timeseries_path, _journal_bytes(ts.get("previous"))))
    hist = journal.get("history")
    if isinstance(hist, dict):
        h = ctx.results / HISTORY_DIR / str(hist["name"])
        tmp = h.with_name(str(hist["tmp"])) if hist.get("tmp") else None
        attempt(f"results/{HISTORY_DIR}/{h.name} restored", lambda: restore_history(h, h.with_name(h.name + ".previous"), bool(hist.get("existed")), tmp))
    for target, previous in (journal.get("documents") or {}).items():
        attempt(f"restore {target}", lambda target=target, previous=previous: restore_file(ctx.root / target, _journal_bytes(previous)))
    for name, had_live in (journal.get("dirs") or {}).items():
        live = ctx.results / name
        staged = staging / name if staging is not None else None
        attempt(f"results/{name} put back", lambda live=live, had_live=had_live, staged=staged: restore_dir(live, live.with_name(live.name + ".previous"), bool(had_live), staged))
    if not errors:
        attempt(f"results/{PUBLISH_JOURNAL} deleted", lambda: path.unlink(missing_ok=True))
    return errors


def finish_publish(ctx: Context, journal: dict) -> None:
    """Clean-up of a committed publish (in the step, and in `startup_repairs` after a kill): the `.previous` copies it kept
    for a rollback are deleted (a live directory that is missing keeps its copy, which `startup_repairs` renames back), then
    the journal."""
    for name, had_live in (journal.get("dirs") or {}).items():
        live = ctx.results / name
        if had_live and live.exists():
            shutil.rmtree(live.with_name(live.name + ".previous"), ignore_errors=True)
    hist = journal.get("history")
    if isinstance(hist, dict) and hist.get("existed"):
        h = ctx.results / HISTORY_DIR / str(hist["name"])
        if h.exists():
            shutil.rmtree(h.with_name(h.name + ".previous"), ignore_errors=True)
    publish_journal_path(ctx).unlink(missing_ok=True)


def swap_in(ctx: Context, undo: Rollback | None = None) -> list[str]:
    """Replace results/{metrics,figures,tables} by the staged copies with renames; all or nothing. The live directories become
    `<name>.previous`, then the staged ones move in; each directory's `restore_dir` undo is recorded before its own rename. Without
    `undo` a failure is undone here and the `.previous` copies are deleted at once; with it they wait for `undo.commit()`
    or `undo.undo()`."""
    assert ctx.staging is not None
    pairs = [(ctx.results / name, ctx.staging / name) for name in STAGED_DIRS if (ctx.staging / name).exists()]
    log = Rollback() if undo is None else undo
    aside: list[Path] = []
    try:
        for live, staged in pairs:
            old = live.with_name(live.name + ".previous")
            had_live = live.exists()
            if had_live and old.exists():
                shutil.rmtree(old)
            log.add(f"results/{live.name} put back", lambda live=live, old=old, had_live=had_live, staged=staged: restore_dir(live, old, had_live, staged))
            if had_live:
                live.rename(old)
                aside.append(old)
        for live, staged in pairs:
            staged.rename(live)
    except BaseException:
        if undo is None:
            log.undo()
        raise

    def drop_previous() -> None:
        for old in aside:
            shutil.rmtree(old, ignore_errors=True)

    if undo is None:
        drop_previous()
    else:
        undo.on_commit(drop_previous)
    return [live.name for live, _ in pairs]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def figures_manifest(figures: Path) -> list[dict]:
    """[{"name", "sha256", "size_bytes"}] of every figures/*.png, sorted by name (empty when the folder is absent)."""
    figures = Path(figures)
    files = sorted(figures.glob("*.png")) if figures.is_dir() else []
    return [{"name": f.name, "sha256": sha256_file(f), "size_bytes": f.stat().st_size} for f in files]


def previous_archive(ctx: Context, d: date) -> Path | None:
    """The newest complete history folder dated before `d`, or None."""
    root = ctx.results / HISTORY_DIR
    if not root.is_dir():
        return None
    for folder in sorted(root.iterdir(), reverse=True):
        if re.fullmatch(r"\d{8}", folder.name) and folder.name < yyyymmdd(d) and history_complete(folder):
            return folder
    return None


def changes_record(ctx: Context, d: date, metrics: Path) -> tuple[dict | None, str]:
    """changes.json of the history folder of `d` (the metrics in `metrics` against the previous archived date, through
    autocall.metrics_diff, the TOP_CHANGES_KEPT largest changes kept) and its one-line summary; (None, why) when there is
    no earlier archived date or the diff fails (changes.json is optional, so the publish goes on)."""
    try:
        from autocall.metrics_diff import TOP_CHANGES_KEPT, diff_folders

        prev = previous_archive(ctx, d)
        if prev is None:
            return None, f"no history folder before {d.isoformat()}: changes.json not written"
        diff = diff_folders(prev / "metrics", metrics)
        record = diff.to_dict(top=TOP_CHANGES_KEPT)
        record.update(
            {
                "a": f"results/{HISTORY_DIR}/{prev.name}/metrics",
                "b": f"results/{HISTORY_DIR}/{yyyymmdd(d)}/metrics",
                "valuation_date": d.isoformat(),
                "previous_valuation_date": f"{prev.name[:4]}-{prev.name[4:6]}-{prev.name[6:]}",
                "kept": (
                    f"the {TOP_CHANGES_KEPT} largest changes (|z| first, then |relative|); every change: "
                    f"uv run python scripts/diff_metrics.py results/{HISTORY_DIR}/{prev.name} results/{HISTORY_DIR}/{yyyymmdd(d)}"
                ),
            }
        )
        sm = diff.summary()
        line = (
            f"vs {record['previous_valuation_date']}: {sm['n_changed']} numeric leaves changed ({sm['n_abs_z_above_2']} with |z| > 2 against Monte Carlo "
            f"noise), {sm['n_type_changed']} type change(s), +{sm['n_added']} / -{sm['n_removed']} leaves, +{sm['n_files_added']} / -{sm['n_files_removed']} files "
            f"({CHANGES_FILE})"
        )
        return record, line
    except Exception as e:  # noqa: BLE001 - changes.json is optional
        return None, f"not computed ({type(e).__name__}: {e}): changes.json not written"


def accepted_checks(ctx: Context) -> dict:
    """{check: how it was accepted} for the post-checks a human accepted in this run (`--accept-coupon-drift`)."""
    post = ctx.checks.get("post") or {}
    return {name: c["accepted"] for name, c in post.items() if isinstance(c, dict) and c.get("accepted")}


def archive_results(ctx: Context, d: date, source: Path, undo: Rollback | None = None) -> dict:
    """Archive `source` (the live results) to results/history/<YYYYMMDD>/ in the HISTORY_LAYOUT: metrics/*.json (not the
    SEEDED_READONLY folders), FIGURES_MANIFEST instead of the PNG, optional changes.json, archived.json with the accepted
    post-checks. Built next to the final folder and renamed in, so `already_published` cannot take a partial folder for a
    complete one. An existing folder is replaced whole; with `undo` it is kept as `<YYYYMMDD>.previous` until `undo.commit()`."""
    hist = ctx.history_dir(d)
    tmp = hist.with_name(f".{hist.name}.tmp-{os.getpid()}")
    old = hist.with_name(hist.name + ".previous")
    log = Rollback() if undo is None else undo
    if tmp.exists():
        shutil.rmtree(tmp)
    if old.exists():
        shutil.rmtree(old)
    existed = hist.exists()
    log.add(f"results/history/{hist.name} restored", lambda: restore_history(hist, old, existed, tmp))
    try:
        counts = _build_and_rename_archive(ctx, d, source, hist, tmp, old, existed)
    except BaseException:
        if undo is None:
            log.undo()
        raise
    if undo is None:
        shutil.rmtree(old, ignore_errors=True)
    else:
        undo.on_commit(lambda: shutil.rmtree(old, ignore_errors=True))
    return counts


def _build_and_rename_archive(ctx: Context, d: date, source: Path, hist: Path, tmp: Path, old: Path, existed: bool) -> dict:
    """The body of `archive_results`: `tmp` built in the HISTORY_LAYOUT, the existing folder renamed to `old`, `tmp` renamed
    into place; the file counts."""
    src, dst = Path(source) / "metrics", tmp / "metrics"
    dst.mkdir(parents=True, exist_ok=True)
    metrics = sorted(src.glob("*.json")) if src.exists() else []
    for f in metrics:
        shutil.copy2(f, dst / f.name)
    manifest = figures_manifest(Path(source) / "figures")
    write_json(
        tmp / FIGURES_MANIFEST,
        {
            "valuation_date": d.isoformat(),
            "source": "results/figures/*.png",
            "note": "fingerprints of the figures published with these metrics; the PNG are not archived (regenerable from the code and the committed data)",
            "files": manifest,
        },
    )
    counts = {"metrics": len(metrics), "figures_in_manifest": len(manifest)}
    changes, ctx.changes = changes_record(ctx, d, dst)
    if changes is not None:
        write_json(tmp / CHANGES_FILE, changes)
        counts["changes"] = changes["summary"]["n_changes"]
    record = {
        "valuation_date": d.isoformat(),
        "archived_at": utc_now().isoformat(),
        "layout": list(HISTORY_LAYOUT),
        "optional": [name for name in HISTORY_OPTIONAL if (tmp / name).exists()],
        "files": counts,
        "sources": ctx.sources,
    }
    accepted = accepted_checks(ctx)
    if accepted:
        record["accepted_checks"] = accepted
    write_json(tmp / ARCHIVE_RECORD, record)
    if existed:
        hist.rename(old)
    tmp.rename(hist)
    return counts


def step_publish(ctx: Context) -> dict:
    """Validate the staged metrics and the timeseries file, swap them in, write the documents, archive and append the row.
    Nothing moves before the row and results/timeseries.csv are checked. A failure or interrupt before the commit point
    (PUBLISH_JOURNAL rewritten with "committed": true) is undone from the journal (`undo_publish`); after it `ctx.published`
    is set, and an interrupt during `finish_publish` is recorded for `run_steps` to re-raise after the ok status."""
    if ctx.valuation_date is None:
        ctx.valuation_date = resolve_valuation_date(ctx)
    d = ctx.valuation_date
    if ctx.dry_run:
        return {
            "plan": f"move staged metrics/figures/tables into results/; write the rendered documents that changed (or their stale banners); "
            f"archive the metrics and a figures manifest (name, sha256, size; no PNG) to results/history/{yyyymmdd(d)}/; "
            f"append the {d.isoformat()} row to results/timeseries.csv; write results/refresh_status.json",
            "already_published": already_published(ctx, d),
        }
    out: dict = {"valuation_date": d.isoformat()}
    moving = ctx.staging is not None and bool(ctx.produced)
    mdir = ctx.metrics_dir if moving else ctx.results / "metrics"
    try:
        calibration, pricing = read_json(mdir / "calibration.json"), read_json(mdir / "pricing.json")
        if calibration.get("valuation_date") != d.isoformat():
            raise RefreshError(f"{repo_path(ctx, mdir / 'calibration.json')} is dated {calibration.get('valuation_date')}, not {d.isoformat()}")
        row = timeseries_row(calibration, pricing, ctx.sources, utc_now())
    except (KeyError, TypeError, ValueError, OSError) as e:
        raise RefreshError(f"cannot build the timeseries row from {repo_path(ctx, mdir)}: {type(e).__name__}: {e} (nothing moved, live results untouched)") from e
    try:
        check_timeseries(ctx.timeseries_path)
    except RefreshError as e:
        raise RefreshError(f"{e} (nothing moved, live results untouched)") from e
    note_before = read_text_or_none(ctx.root / NOTE)
    journal_file = publish_journal_path(ctx)
    if journal_file.exists():
        raise RefreshError(
            f"results/{PUBLISH_JOURNAL} exists: an earlier publish was killed before it finished; the startup repairs of a full run "
            "roll it back or finish it (nothing moved, live results untouched)"
        )
    hist = ctx.history_dir(d)
    archiving = ctx.force or not history_complete(hist)
    pairs = [(ctx.results / name, ctx.staging / name) for name in STAGED_DIRS if (ctx.staging / name).exists()] if moving else []
    for live, _ in pairs:  # copies kept by an earlier publish killed after its commit point: stale
        if live.exists() and live.with_name(live.name + ".previous").exists():
            shutil.rmtree(live.with_name(live.name + ".previous"))
    if archiving and hist.with_name(hist.name + ".previous").exists():
        shutil.rmtree(hist.with_name(hist.name + ".previous"))
    journal = publish_journal(ctx, d, pairs, archiving)
    try:
        write_json(journal_file, journal)
    except BaseException as e:  # nothing has moved: no journal may stay behind
        journal_file.unlink(missing_ok=True)
        journal_file.with_name(journal_file.name + ".tmp").unlink(missing_ok=True)
        if isinstance(e, Exception):
            raise RefreshError(f"cannot write results/{PUBLISH_JOURNAL}: {type(e).__name__}: {e} (nothing moved, live results untouched)") from e
        raise
    undo = Rollback()  # keeps the .previous copies of swap_in and archive_results
    pointer_before = ctx.pointer_before
    committing = committed = False
    try:
        if moving:
            out["moved"] = swap_in(ctx, undo)
            ctx.say(f"publish: moved {out['moved']} into {ctx.results}")
        # The documents follow the metrics they were rendered from (the staged copy, now live). A stale render
        # (ctx.docs["status"] == "stale") writes the previous texts under their banners: the .docx needs no rebuild.
        if ctx.rendered_docs is None:
            out["docs"] = "not rendered in this run (the docs step did not run)"
        else:
            stale = (ctx.docs or {}).get("status") == "stale"
            out["docs"] = ctx.docs_written = write_documents(ctx.root, ctx.rendered_docs, undo)
            ctx.say(f"publish: documents {out['docs']}" + (" (previous text under the stale banner: rendering failed, see the docs step)" if stale else ""))
            hint = None if stale or out["docs"].get(NOTE) != "written" else note_docx_hint(note_before, dict(ctx.rendered_docs).get(NOTE))
            if hint:
                out["note_docx"] = hint
                ctx.say(f"publish: {hint}")
        if not archiving:
            out["archive"] = "already archived"
        else:
            out["archive"] = archive_results(ctx, d, ctx.results, undo)
            ctx.say(f"publish: archived {out['archive']} to {ctx.history_dir(d)}")
        out["timeseries_row"] = append_timeseries(ctx.timeseries_path, row, replace=ctx.force, undo=undo)
        committing = True
        write_json(journal_file, {**journal, "committed": True})
        committed = ctx.published = True
        ctx.pointer_before = None  # the pointer now describes the published results
        ctx.say(f"publish: timeseries row {out['timeseries_row']} for {d.isoformat()}")
        finish_publish(ctx, journal)
    except BaseException as e:
        if not committed:  # an OSError, an unexpected error or an interrupt before the commit point: put the previous state back
            ctx.docs_written = None
            ctx.pointer_before = pointer_before
            errors = undo_publish(ctx, journal, ctx.staging, uncommit=committing)
            restored = "the previous results, documents and history folder were restored" + (f"; ROLLBACK INCOMPLETE: {errors}" if errors else "")
            ctx.say(f"publish: failed after the swap ({type(e).__name__}: {e}); {restored}")
            if isinstance(e, Exception):
                raise RefreshError(f"{type(e).__name__}: {e}; {restored}") from e
            raise
        ctx.pointer_before, ctx.published = None, True
        what = f"{type(e).__name__}{': ' + str(e) if str(e) else ''}"
        out["clean_up"] = f"not finished ({what} after the commit point): the next run's startup repairs finish it (results/{PUBLISH_JOURNAL}, committed)"
        ctx.say(f"publish: the results are published; {out['clean_up']}")
        if not isinstance(e, Exception):
            ctx.interrupted_after_publish = e
    out["row"] = row
    return out


# Runner
STEP_IMPLS: dict[str, Callable[[Context], dict]] = {
    "fetch": step_fetch,
    "build": step_build,
    "health": step_health,
    "calibrate": step_calibrate,
    "analyses": step_analyses,
    "checks": step_checks,
    "docs": step_docs,
    "publish": step_publish,
}


def make_staging(ctx: Context) -> Path:
    """results/.refresh-<timestamp>/ seeded with copies of the live metrics, figures and tables, and with read-only copies
    of the SEEDED_READONLY folders (results/surrogate: the app tests of the gate read it; `swap_in` never moves it back)."""
    staging = ctx.results / f".refresh-{utc_now().strftime('%Y%m%dT%H%M%SZ')}-{os.getpid()}"
    staging.mkdir(parents=True, exist_ok=False)
    for name in STAGED_DIRS:
        src = ctx.results / name
        if src.exists():
            shutil.copytree(src, staging / name)
    for name in SEEDED_READONLY:
        src = ctx.results / name
        if src.is_dir():
            shutil.copytree(src, staging / name)
            for f in (staging / name).rglob("*"):
                if f.is_file():
                    f.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # an in-place rewrite by a staged child fails loudly (a rename into the folder does not, and the folder is not moved back)
    return staging


def restore_pointer(ctx: Context) -> bool:
    """Put data/processed/market_latest.json back as it was before the calibrate step (failure path)."""
    if ctx.pointer_before is None:
        return False
    path = ctx.pointer_path()
    if path.exists() and path.read_bytes() == ctx.pointer_before:
        return False
    tmp = path.with_suffix(".json.tmp")
    tmp.write_bytes(ctx.pointer_before)
    tmp.replace(path)
    ctx.say(f"restored {path.name} to its content before the calibration")
    return True


def pid_alive(pid: int) -> bool:
    """Whether a process `pid` exists on this machine (signal 0); a process of another user counts as alive."""
    return runlock.pid_alive(pid)


STAGING_RE = re.compile(r"^\.refresh-\d{8}T\d{6}Z-(?P<pid>\d+)$")


def startup_repairs(ctx: Context) -> list[str]:
    """Repair what a killed run (SIGKILL, power cut) leaves, before this run stages anything; one line per repair or finding.
    Rolls back or finishes a publish from PUBLISH_JOURNAL (a rollback that fails raises RefreshError), renames a `.previous`
    copy back where its live folder is missing, deletes staging folders of dead processes and resets a pointer that
    disagrees with calibration.json. A
    results/history/.<YYYYMMDD>.tmp-<pid> folder that no journal names is reported and left in place."""
    out: list[str] = []
    journal = read_publish_journal(ctx)
    if journal is not None:
        what = f"results/{PUBLISH_JOURNAL}: the publish of {journal.get('valuation_date')} (pid {journal.get('pid')})"
        if journal.get("committed"):
            finish_publish(ctx, journal)
            out.append(f"{what} had committed when its run stopped (killed, or interrupted after its commit point): its clean-up finished (the previous copies deleted)")
        else:
            errors = undo_publish(ctx, journal)
            if errors:
                raise RefreshError(f"{what} was killed before its commit point and rolling it back failed: {errors}; repair results/ by hand (the journal is kept)")
            out.append(f"{what} was killed before its commit point: rolled back (the results, documents, history folder and timeseries of the previous refresh are back)")
    partial = publish_journal_path(ctx).with_name(PUBLISH_JOURNAL + ".tmp")
    if partial.exists():
        partial.unlink()
        out.append(f"results/{partial.name}: partial publish journal of a killed run, deleted")
    for name in STAGED_DIRS:
        live, old = ctx.results / name, ctx.results / f"{name}.previous"
        if not live.exists() and old.is_dir():
            old.rename(live)
            out.append(f"results/{name} was missing and results/{old.name} present (a run killed while swapping): renamed back")
    hist_root = ctx.results / HISTORY_DIR
    if hist_root.is_dir():
        for old in sorted(hist_root.glob("*.previous")):
            live = old.with_name(old.name[: -len(".previous")])
            if old.is_dir() and not live.exists():
                old.rename(live)
                out.append(f"results/history/{live.name} was missing and {old.name} present (a run killed while archiving): renamed back")
        for tmp in sorted(hist_root.glob(".*.tmp-*")):
            out.append(f"results/history/{tmp.name}: temporary folder of an interrupted archive, left in place (inspect and delete by hand)")
    for staging in sorted(ctx.results.glob(".refresh-*")) if ctx.results.is_dir() else []:
        m = STAGING_RE.match(staging.name)
        if m and staging.is_dir() and int(m.group("pid")) != os.getpid() and not pid_alive(int(m.group("pid"))):
            shutil.rmtree(staging, ignore_errors=True)
            out.append(f"results/{staging.name}: staging folder of a dead run (pid {m.group('pid')}) deleted")
    from autocall.market.snapshot import processed_path, read_latest_pointer, write_latest_pointer

    published = live_valuation_date(ctx)
    pointer = read_latest_pointer(ctx.processed) if ctx.pointer_path().exists() else None
    if published and pointer and pointer.get("valuation_date") != published:
        if processed_path(date.fromisoformat(published), ctx.processed).exists():
            write_latest_pointer(published, ctx.processed)
            out.append(
                f"market_latest.json named {pointer.get('valuation_date')} while the published calibration.json describes {published} "
                f"(a run killed after its calibration): pointer reset to {published}"
            )
        else:
            out.append(f"market_latest.json names {pointer.get('valuation_date')}, calibration.json {published}, and market_{published.replace('-', '')}.json is missing: left as is")
    for line in out:
        ctx.say(f"repair: {line}")
    return out


def prune_logs(ctx: Context, keep: int = LOG_RUNS_KEPT) -> list[str]:
    """Delete the oldest run folders of results/logs beyond the newest `keep` (names sort by run start); the names deleted."""
    root = ctx.results / LOGS_DIR
    if not root.is_dir():
        return []
    runs = sorted(p for p in root.iterdir() if p.is_dir())
    old = runs[: max(0, len(runs) - keep)]
    for p in old:
        shutil.rmtree(p, ignore_errors=True)
    return [p.name for p in old]


def recent_ok_run(ctx: Context, days: float) -> str | None:
    """Why a retry slot has nothing to do: the status file records an ok run that finished less than `days` ago; else None."""
    try:
        status = read_json(ctx.status_path) if ctx.status_path.exists() else None
        finished = datetime.fromisoformat(status["finished_at"]) if isinstance(status, dict) and status.get("finished_at") else None
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if not isinstance(status, dict) or status.get("status") != "ok" or finished is None:
        return None
    age = utc_now() - finished.astimezone(timezone.utc)
    if age > timedelta(days=days):
        return None
    return f"the last refresh finished ok at {status['finished_at']} ({age.total_seconds() / 86400:.1f} days ago, < {days:g}; valuation date {status.get('valuation_date')})"


def lock_path(ctx: Context) -> Path:
    """results/.refresh.lock of this context (anchored on `ctx.results`, whatever the staging folder)."""
    return ctx.results / runlock.LOCK_NAME


def running_elsewhere(ctx: Context) -> str | None:
    """Why a full run must not start: the status file says "running" and that run is alive, else None. A local status is
    judged by the run lock: held by the run of the status, alive whatever its age (a laptop asleep); free or held by another
    pid (a short writer after the run died), dead, and `run` treats the lock like any other writer's. A GitHub status, an
    unknown host or a lock file that cannot be probed falls back to RUNNING_STALE_HOURS and the pid check."""
    try:
        status = read_json(ctx.status_path) if ctx.status_path.exists() else None
    except (OSError, ValueError):
        return None
    if not isinstance(status, dict) or status.get("status") != "running":
        return None
    try:
        pid = int(status.get("pid"))
        started = datetime.fromisoformat(str(status.get("started_at"))).astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None
    age = utc_now() - started
    if status.get("host") == "local":
        try:
            held = runlock.is_held(lock_path(ctx))
        except OSError:
            held = None
        if held is not None:
            if not held:
                return None
            holder = runlock.read_holder(lock_path(ctx))
            if holder is not None and holder.pid is not None and holder.pid != pid:
                return None  # the run of the status died; the lock belongs to another writer, which `run` may wait for
            return (
                f"another refresh is running ({holder.describe() if holder else 'lock held'}; status running since {status.get('started_at')}, "
                f"{age.total_seconds() / 60:.0f} minutes ago, lock held): wait for it to finish (results/refresh_status.json)"
            )
    if pid == os.getpid() or not pid_alive(pid) or age > timedelta(hours=RUNNING_STALE_HOURS):
        return None
    return (
        f"another refresh is running (pid {pid}, started {status.get('started_at')}, {age.total_seconds() / 60:.0f} minutes ago): "
        "wait for it to finish (results/refresh_status.json)"
    )


def write_failure_record(ctx: Context, status: dict) -> None:
    """results/refresh_failure.json for a failed run (no result in it: step, first line of the reason, dates)."""
    failed = next((s["name"] for s in status["steps"] if s.get("status") == "failed"), None)
    reason = str(status.get("reason") or "")
    write_json(
        ctx.failure_path,
        {
            "status": "failed",
            "failed_step": failed,
            "reason": reason.strip().splitlines()[0][:300] if reason.strip() else None,
            "started_at": status["started_at"],
            "finished_at": status["finished_at"],
            "attempted_valuation_date": status.get("valuation_date"),
            "host": status.get("host"),
            "detail": "the last run of scripts/refresh.py failed; the full record is results/refresh_status.json of that run "
            "(not committed on the GitHub route); deleted by the next successful run",
        },
    )


def initial_status(ctx: Context, started: datetime) -> dict:
    return {
        "status": "running",
        "valuation_date": None,
        "started_at": started.isoformat(),
        "finished_at": None,
        "dry_run": ctx.dry_run,
        "command": ctx.argv,
        "host": runner_label(),  # "github-actions" or "local": no machine name in the status file
        "python": sys.version.split()[0],
        "steps": [],
        "sources": {},
        "checks": {},
    }


def lock_refusal(busy: runlock.LockBusy) -> str:
    """Why a run could not take the run lock (the holder's record: pid, start time, purpose)."""
    return (
        f"another process holds the run lock results/{runlock.LOCK_NAME} ({busy.holder.describe() if busy.holder else 'no record in the file'}): "
        "a refresh, a --only step, fetch_data.py or backup_raw.py is running; wait for it to finish (results/refresh_status.json)"
    )


def run(ctx: Context, impls: dict[str, Callable[[Context], dict]] | None = None) -> dict:
    """Hold the run lock (autocall.runlock, results/.refresh.lock) around `run_steps`; `--dry-run` takes nothing.
    The lock is taken before anything is written and released last. While another process holds it the run writes nothing
    and returns status "failed", `refused` true; a full run first waits up to `ctx.lock_wait_s` for a writer that is not a
    refresh (launchd starts missed jobs together at wake-up). Subprocesses see the pid in AUTOCALL_RUNLOCK_HOLDER."""
    if ctx.dry_run:
        return run_steps(ctx, impls)
    lock = runlock.RunLock(lock_path(ctx), purpose=f"refresh --only {ctx.only}" if ctx.only else "refresh")
    wait_until = time.monotonic() + (0.0 if ctx.only else max(0.0, ctx.lock_wait_s))
    waiting = False
    while True:
        busy = running_elsewhere(ctx) if not ctx.only else None
        if busy is not None:
            break
        try:
            lock.acquire()
            break
        except runlock.LockBusy as e:
            left = wait_until - time.monotonic()
            if left <= 0:
                busy = lock_refusal(e) + (f" (waited {ctx.lock_wait_s / 60:g} minutes)" if waiting else "")
                break
            if not waiting:
                ctx.say(f"the run lock is held by {e.holder.describe() if e.holder else 'a process that left no record'}: waiting up to {ctx.lock_wait_s / 60:g} minutes, nothing written meanwhile")
                waiting = True
            time.sleep(min(LOCK_POLL_S, left))
    if waiting and not busy:
        ctx.say("run lock taken")
    if busy:
        ctx.say(f"refused: {busy}; no file written")
        return {**initial_status(ctx, utc_now()), "status": "failed", "refused": True, "reason": f"start: {busy}", "finished_at": utc_now().isoformat()}
    holder_before = os.environ.get(runlock.HOLDER_ENV)
    os.environ[runlock.HOLDER_ENV] = str(os.getpid())
    try:
        return run_steps(ctx, impls)
    finally:
        if holder_before is None:
            os.environ.pop(runlock.HOLDER_ENV, None)
        else:
            os.environ[runlock.HOLDER_ENV] = holder_before
        lock.release()


def run_steps(ctx: Context, impls: dict[str, Callable[[Context], dict]] | None = None) -> dict:
    """Run the steps in order; returns the status dict (also written to results/refresh_status.json unless dry run or --only).
    Any failure or interrupt restores the pointer, deletes the staging folder and writes the failed status and
    results/refresh_failure.json; an interrupt is re-raised afterwards. Past the commit point of publish (`ctx.published`)
    the run is ok, and an interrupt is recorded under `interrupted_after_publish`."""
    impls = {**STEP_IMPLS, **(impls or {})}
    steps = [ctx.only] if ctx.only else list(STEPS)
    started = utc_now()
    t0 = time.perf_counter()
    if ctx.deadline_minutes is not None:
        ctx.deadline = time.monotonic() + 60.0 * ctx.deadline_minutes
    status = initial_status(ctx, started)
    full = not ctx.dry_run and not ctx.only
    if full and ctx.skip_if_ok_within_days is not None:
        recent = recent_ok_run(ctx, ctx.skip_if_ok_within_days)
        if recent:
            ctx.say(f"nothing to do: {recent} (--skip-if-ok-within-days: a retry slot only reruns a failed or missed refresh); no file written")
            return {**status, "status": "ok", "skipped": recent, "finished_at": utc_now().isoformat(), "up_to_date": True}
    refusal = older_date_refusal(ctx) if not ctx.only else None
    if refusal and not ctx.dry_run:
        ctx.say(f"refused: {refusal}; no file written")
        return {**status, "status": "failed", "refused": True, "reason": f"calibrate: {refusal}", "finished_at": utc_now().isoformat()}
    reason = None
    previous = None
    interrupt: BaseException | None = None
    after_publish: str | None = None

    def past_commit(e: BaseException) -> None:
        nonlocal interrupt, after_publish
        after_publish = f"{type(e).__name__}{': ' + str(e) if str(e) else ''} after publish committed: the results are published"
        if not isinstance(e, Exception):
            interrupt = e
        ctx.say(f"publish: {after_publish}")

    phase, t_phase = "start", time.perf_counter()
    try:
        if full:
            try:  # the docs block of the last run carries the render problems behind a stale banner still on disk
                previous = read_json(ctx.status_path) if ctx.status_path.exists() else None
            except (OSError, ValueError):
                previous = None
            ctx.repairs = startup_repairs(ctx)
            running = {**status, "pid": os.getpid(), "detail": "a refresh is under way (or died without cleaning up when this is hours old)"}
            if isinstance(previous, dict):
                running["previous_run"] = {k: previous.get(k) for k in ("status", "valuation_date", "finished_at", "reason")}
                if previous.get("docs") is not None:
                    running["docs"] = previous["docs"]
            write_json(ctx.status_path, running)
            pruned = prune_logs(ctx, LOG_RUNS_KEPT - 1)
            ctx.log_dir = ctx.results / LOGS_DIR / started.strftime("%Y%m%dT%H%M%SZ")
            if pruned:
                ctx.say(f"logs: deleted the oldest run folders {pruned} (results/logs keeps {LOG_RUNS_KEPT})")
        phase = "staging"
        if full:
            ctx.staging = make_staging(ctx)
            ctx.say(f"staging results in {ctx.staging}")
        for name in steps:
            t1 = time.perf_counter()
            try:
                if full:
                    check_deadline(ctx, f"the {name} step")
                summary = impls[name](ctx)
            except RefreshError as e:
                status["steps"].append({"name": name, "status": "failed", "seconds": round(time.perf_counter() - t1, 1), "detail": str(e)})
                reason = f"{name}: {e}"
                ctx.say(f"{name}: FAILED: {e}")
                break
            except Exception as e:  # noqa: BLE001 - an unexpected error is a failed refresh with its traceback
                status["steps"].append({"name": name, "status": "failed", "seconds": round(time.perf_counter() - t1, 1), "detail": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
                reason = f"{name}: {type(e).__name__}: {e}"
                ctx.say(f"{name}: FAILED: {type(e).__name__}: {e}")
                break
            except BaseException as e:  # KeyboardInterrupt, SystemExit, Interrupted (SIGTERM): clean up, record, re-raise
                if ctx.published:  # publish passed its commit point, then the interrupt arrived before the step returned
                    past_commit(e)
                    status["steps"].append({"name": name, "status": "ok", "seconds": round(time.perf_counter() - t1, 1), "detail": after_publish})
                    break
                what = f"interrupted ({type(e).__name__}{': ' + str(e) if str(e) else ''})"
                status["steps"].append({"name": name, "status": "failed", "seconds": round(time.perf_counter() - t1, 1), "detail": what})
                reason = f"{name}: {what}"
                interrupt = e
                ctx.say(f"{name}: {what}")
                break
            skipped = isinstance(summary, dict) and ("skipped" in summary or ("plan" in summary and ctx.dry_run))
            stale = name == "docs" and isinstance(summary, dict) and summary.get("status") == "stale"  # rendering failed, the refresh goes on
            label = "planned" if ctx.dry_run else ("skipped" if skipped else ("stale" if stale else "ok"))
            status["steps"].append({"name": name, "status": label, "seconds": round(time.perf_counter() - t1, 1), "summary": summary})
            if ctx.dry_run:
                ctx.say(f"{name}: {json.dumps(summary, default=str)}")
            if name == "calibrate" and ctx.valuation_date is not None and not ctx.force and not ctx.only and not ctx.dry_run and already_published(ctx, ctx.valuation_date):
                ctx.up_to_date = True
                ctx.say(f"up to date: results/history/{yyyymmdd(ctx.valuation_date)} and the timeseries row of {ctx.valuation_date.isoformat()} exist (--force to redo)")
                for later in steps[steps.index(name) + 1 :]:
                    status["steps"].append({"name": later, "status": "skipped", "seconds": 0.0, "summary": {"skipped": "up to date"}})
                break
    except BaseException as e:  # the start or make_staging failed or was interrupted: recorded like a failed step
        if ctx.published:  # past the commit point of publish (the bookkeeping of the last step interrupted): the run is ok
            past_commit(e)
        else:
            what = f"{type(e).__name__}: {e}"
            reason = reason or f"{phase}: {what}"
            if not isinstance(e, Exception):
                interrupt = e
            if phase == "start":
                failed = {"name": "start", "status": "failed", "seconds": round(time.perf_counter() - t_phase, 1), "detail": what}
                status["steps"].append({**failed, "traceback": traceback.format_exc()} if isinstance(e, Exception) else failed)
            ctx.say(f"{phase}: FAILED: {what}")
    finally:
        failed_after_calibration = reason is not None and ctx.pointer_before is not None
        if failed_after_calibration:
            restore_pointer(ctx)
        if ctx.staging is not None and ctx.staging.exists():
            shutil.rmtree(ctx.staging, ignore_errors=True)
    finished = utc_now()
    status.update(
        {
            "status": "failed" if reason else "ok",
            "reason": reason,
            "up_to_date": ctx.up_to_date,
            "valuation_date": ctx.valuation_date.isoformat() if ctx.valuation_date else None,
            "finished_at": finished.isoformat(),
            "duration_seconds": round(time.perf_counter() - t0, 1),
            "sources": ctx.sources,
            "checks": ctx.checks,
        }
    )
    if ctx.interrupted_after_publish is not None and after_publish is None:  # caught by publish during its clean-up
        past_commit(ctx.interrupted_after_publish)
    if after_publish is not None:
        status["interrupted_after_publish"] = after_publish + "; the next run's startup repairs finish any clean-up left"
    if ctx.repairs:
        status["repairs"] = ctx.repairs
    if ctx.changes is not None:
        status["changes"] = ctx.changes
    if ctx.log_dir is not None and ctx.log_dir.exists():
        status["logs"] = repo_path(ctx, ctx.log_dir)
    accepted = accepted_checks(ctx)
    if accepted:
        status["accepted_checks"] = accepted
    if ctx.dry_run:
        ctx.say("dry run: nothing fetched, nothing written")
    elif ctx.only:
        ctx.say(f"--only {ctx.only}: status file not written" + (" (docs block updated when the render succeeded)" if ctx.only == "docs" else ""))
    else:
        status["docs"] = docs_status(ctx, previous)
        try:
            write_json(ctx.status_path, status)
        finally:  # a status file that cannot be written (the cause of a failed start, say) still leaves the failure record
            if reason:
                write_failure_record(ctx, status)
        if not reason and ctx.failure_path.exists():
            ctx.failure_path.unlink()
        ctx.say(
            f"status {status['status']}" + (f": {reason}" if reason else (" (up to date)" if ctx.up_to_date else ""))
            + (f"; documents STALE ({', '.join(status['docs'].get('documents', {}))})" if status["docs"]["status"] == "stale" else "")
            + f"; written to {ctx.status_path}"
        )
    if interrupt is not None:
        raise interrupt
    return status


# CLI
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog="\n".join(__doc__.splitlines()[1:]))
    parser.add_argument("--dry-run", action="store_true", help="no network, no writes: print the plan")
    parser.add_argument("--skip-fetch", action="store_true", help="no network: skip the fetch step and the live source checks")
    parser.add_argument("--skip-analyses", action="store_true", help="do not re-run the analysis scripts")
    parser.add_argument("--skip-tests", action="store_true", help="do not run pytest in the checks step")
    parser.add_argument("--only", choices=STEPS, help="run one step in place (no staging, no status file; --only docs updates its docs block)")
    parser.add_argument("--date", type=date.fromisoformat, help="valuation date YYYY-MM-DD (default: newest archived Eurex date)")
    parser.add_argument("--force", action="store_true", help="re-run and re-archive a valuation date already published")
    parser.add_argument("--timeout-minutes", type=float, default=40.0, help="timeout of each subprocess (default 40)")
    parser.add_argument("--deadline-minutes", type=float, default=None, help="deadline of the whole run: beyond it the current step fails cleanly (status written, pointer restored)")
    parser.add_argument(
        "--skip-if-ok-within-days", type=float, default=None, metavar="N", help="retry slot: do nothing (exit 0, no file written) when the last refresh finished ok less than N days ago"
    )
    parser.add_argument(
        "--accept-coupon-drift", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD", help="accept a coupon drift reviewed by hand for that valuation date (recorded in the status file and the history folder)"
    )
    parser.add_argument(
        "--lock-wait-minutes",
        type=float,
        default=0.0,
        metavar="N",
        help="full run: wait up to N minutes for the run lock held by another writer (the daily Eurex fetch, a backup) instead of refusing at once (default 0; the launchd wrapper passes 15); another refresh running is refused at once",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry: exit 0 when the run is ok, 1 when it failed or was refused, 130 / 143 after Ctrl-C / SIGTERM (status written)."""
    args = parse_args(argv)
    ctx = Context(
        root=ROOT,  # module globals read at call time (tests point them at a temporary repository)
        results=RESULTS,
        processed=DATA_PROCESSED,
        raw=DATA_RAW,
        dry_run=args.dry_run,
        skip_fetch=args.skip_fetch,
        skip_analyses=args.skip_analyses,
        skip_tests=args.skip_tests,
        only=args.only,
        date=args.date,
        force=args.force,
        timeout_s=60.0 * args.timeout_minutes,
        deadline_minutes=args.deadline_minutes,
        skip_if_ok_within_days=args.skip_if_ok_within_days,
        accept_coupon_drift=args.accept_coupon_drift,
        lock_wait_s=60.0 * max(0.0, args.lock_wait_minutes),
        argv=list(sys.argv[1:] if argv is None else argv),
    )
    previous_handler = signal.signal(signal.SIGTERM, raise_interrupted)  # launchd and shutdowns stop a job with SIGTERM
    try:
        status = run(ctx)
    except Interrupted:
        return 128 + signal.SIGTERM
    except KeyboardInterrupt:
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
    return 0 if status["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
