"""Daily history of the solved coupon and of what moved it, from the processed market records.

Usage:
  uv run python scripts/run_market_history.py [--full] [--until YYYY-MM-DD] [--previous PATH]

Prices the base note on every processed record (full or compact, `data/processed/market_<YYYYMMDD>.json`) up to the
published valuation date (`market_latest.json`, or --until) on config.REFERENCE_MC and writes
results/metrics/market_history.json and results/figures/market_history_coupon.png. The method and the substitution order of the
moves are in the docstring of autocall.analysis.market_history.

Incremental: the previous results/metrics/market_history.json (or --previous) is reused for the dates whose record fingerprint
and Monte Carlo settings are unchanged, so a weekly run prices the new dates only. Anchor check first: the earlier end of the
first new move, and the newest stored date when the pricing source files changed, are simulated again and must reproduce their
stored coupon bit for bit, else everything is recomputed. --full recomputes everything. The metrics file records the cost
(`runtime_seconds`, `incremental.seconds`, load average at start and end); timings on a loaded machine are not comparable.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date
from pathlib import Path

import matplotlib.dates as mdates

from autocall.analysis.config import BASE_SPEC, REFERENCE_MC
from autocall.analysis.market_history import SE_BAND, build_history, read_drift_limit
from autocall.market.eurex import as_date
from autocall.data.store import repo_relative
from autocall.market.snapshot import resolve_market_date
from autocall.plotting import INDIGO, ROSE, plt
from autocall.results import METRICS, ROOT, figure_path, save_metrics

SCRIPT = "scripts/run_market_history.py"
SECTION = "market_history"
FIGURE = "market_history_coupon.png"
LIVE_METRICS = ROOT / "results" / "metrics"  # where the previous history lives when this run is staged elsewhere


def read_json(path: Path) -> dict | None:
    """The JSON file at `path`, or None when absent or unreadable (a stored history that cannot be read is not reused)."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def previous_history(explicit: Path | None) -> tuple[dict | None, str | None]:
    """(stored history, where it was read) from --previous, else the results folder of this run, else the live results folder.

    The second item is the repository-relative path of the published file, so that no home directory reaches a metrics file;
    --previous is named as given."""
    published = f"results/metrics/{SECTION}.json"
    candidates = [(Path(explicit), None)] if explicit else [(METRICS / f"{SECTION}.json", published), (LIVE_METRICS / f"{SECTION}.json", published)]
    for path, name in candidates:
        data = read_json(path)
        if data is not None:
            return data, name or repo_relative(path)
    return None, None


def plot_coupon(result: dict) -> Path:
    rows = result["rows"]
    d = [date.fromisoformat(r["valuation_date"]) for r in rows]
    c = [1e2 * r["coupon_solved"] for r in rows]
    se = [1e2 * r["coupon_solved_stderr"] for r in rows]
    vol = [1e2 * r["atm_fwd_vol_5y"] for r in rows]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(5.0, 3.8), sharex=True, layout="constrained")
    ax.fill_between(d, [x - SE_BAND * s for x, s in zip(c, se)], [x + SE_BAND * s for x, s in zip(c, se)], color=INDIGO, alpha=0.2, lw=0, label=f"$\\pm$ {SE_BAND:g} SE")
    ax.plot(d, c, color=INDIGO, marker="o", ms=2.5)
    ax.set_ylabel("Coupon (% p.a.)")
    ax.legend(loc="best")
    ax2.plot(d, vol, color=ROSE, marker="s", ms=2.5)
    ax2.set_ylabel("5y ATM vol (%)")
    ax2.set_xlabel("Valuation date")
    ax2.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=6))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    path = figure_path(FIGURE)
    fig.savefig(path)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="recompute every date and move (ignore the stored history)")
    parser.add_argument("--until", type=as_date, default=None, help="last valuation date (default: the date market_latest.json names)")
    parser.add_argument("--previous", type=Path, default=None, help="stored market_history.json to reuse (default: the one in the results folder)")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    load_start = os.getloadavg()
    until = args.until or resolve_market_date()
    previous, previous_from = (None, None) if args.full else previous_history(args.previous)
    calibration = read_json(METRICS / "calibration.json") or read_json(LIVE_METRICS / "calibration.json")
    result = build_history(
        until=until,
        spec=BASE_SPEC,
        mc=REFERENCE_MC,
        previous=previous,
        full=args.full,
        calibration_metrics=calibration,
        drift_limit=read_drift_limit(),
        progress=lambda message: print(message, flush=True),
    )
    result["incremental"]["previous_read_from"] = previous_from
    plot_coupon(result)
    result["figures"] = [FIGURE]
    result["runtime_seconds"] = time.perf_counter() - t0
    result["load_average_at_start"] = list(load_start)
    result["load_average_at_end"] = list(os.getloadavg())
    result["generated_by"] = SCRIPT
    path = save_metrics(SECTION, result)

    inc, summary = result["incremental"], result["summary"]
    print(
        f"{summary['n_dates']} dates {summary['first_date']}..{summary['last_date']}: coupon {1e2 * summary['coupon_min']['value']:.4f}% ({summary['coupon_min']['date']}) "
        f"to {1e2 * summary['coupon_max']['value']:.4f}% ({summary['coupon_max']['date']}); "
        f"{inc['mode']}: {len(inc['rows_recomputed'])} rows and {inc['moves_recomputed']} moves computed, {inc['rows_reused']} rows and {inc['moves_reused']} moves reused; "
        f"{result['runtime_seconds']:.1f}s, load average {result['load_average_at_end'][0]:.2f}"
    )
    for item in result["skipped_dates"]:
        print(f"skipped {item['date']}: {item['reason']}")
    print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
