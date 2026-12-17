"""In-life view of a note already sold: seasoned value, daily P&L explain, live tracking of the published note.

Usage:
  uv run python scripts/run_inlife.py [--full] [--until YYYY-MM-DD] [--previous PATH]

Writes results/metrics/inlife.json and results/figures/inlife_price_path.png, inlife_pnl_explain.png.
- retro_note: base terms struck at the first archived Eurex date, valued by the PDE on every later record, daily P&L explained.
- live_tracking: the reference note at its first published quote, valued on every record up to the published valuation date
  (or --until). Rows are reused from the previous inlife.json when their inputs did not change.
- validation: new-note identity, Monte Carlo check of the seasoned state, parallel-surface vega against the refit vega.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date
from pathlib import Path

import matplotlib.dates as mdates
from matplotlib.ticker import NullLocator
import numpy as np

from autocall.analysis.inlife import MC_Z_LIMIT, NOTIONAL, STATUS_OK, SUBSTITUTION_ORDER, build_inlife
from autocall.data.store import repo_relative
from autocall.market.eurex import as_date
from autocall.market.snapshot import resolve_market_date
from autocall.plotting import CYAN, GREEN, GREY, INDIGO, INK, ROSE, SAND, TEAL, plt
from autocall.results import METRICS, ROOT, figure_path, save_metrics

SCRIPT = "scripts/run_inlife.py"
SECTION = "inlife"
FIGURES = ("inlife_price_path.png", "inlife_pnl_explain.png")
LIVE_METRICS = ROOT / "results" / "metrics"  # previous file, when this run is staged elsewhere
STEP_COLOURS = (INDIGO, ROSE, GREEN, SAND, CYAN)  # in SUBSTITUTION_ORDER
UNEXPLAINED = (TEAL, GREY)


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def previous_file(explicit: Path | None) -> tuple[dict | None, str | None]:
    """(stored inlife.json, where it was read): --previous, else the results folder of this run, else the live one.

    The name returned is the published path results/metrics/inlife.json, also when the run is staged in a temporary
    results folder; --previous is named as given."""
    published = f"results/metrics/{SECTION}.json"
    candidates = [(Path(explicit), None)] if explicit else [(METRICS / f"{SECTION}.json", published), (LIVE_METRICS / f"{SECTION}.json", published)]
    for path, name in candidates:
        data = read_json(path)
        if data is not None:
            return data, name or repo_relative(path)
    return None, None


def _valued(block: dict) -> list[dict]:
    return [r for r in block.get("rows", []) if r["status"] == STATUS_OK]


def plot_price_path(result: dict) -> Path:
    retro, live = _valued(result["retro_note"]), _valued(result["live_tracking"])
    fig, axes = plt.subplots(3, 1, figsize=(5.5, 5.2), sharex=True, layout="constrained", gridspec_kw={"height_ratios": [1.4, 1.0, 1.0]})
    for label, rows, color, marker in (("retro note, PDE", retro, INDIGO, "o"), ("live note, PDE", live, ROSE, "D")):
        if not rows:
            continue
        d = [date.fromisoformat(r["valuation_date"]) for r in rows]
        style = {"color": color, "marker": marker, "ms": 2.5, "ls": "-" if len(rows) > 1 else "none"}
        axes[0].plot(d, [100 * r["price"] for r in rows], label=label, **style)
        axes[1].plot(d, [100 * r["spot_over_strike"] for r in rows], **style)
        axes[2].plot(d, [100 * r["p_call_next"] for r in rows], **style)
    offset = 0.3  # days, so the Monte Carlo point does not hide the PDE point of the same date
    mc = result["validation"].get("mc_check") or {}
    if mc.get("status") == STATUS_OK:
        axes[0].errorbar(
            [mdates.date2num(date.fromisoformat(mc["date"])) + offset], [100 * mc["mc_price"]], yerr=[100 * MC_Z_LIMIT * mc["mc_stderr"]], fmt="s", ms=3, color=INDIGO, mfc="none", elinewidth=0.6,
            label=f"retro note, MC $\\pm$ {MC_Z_LIMIT:g} SE",
        )
    check = result["live_tracking"].get("strike_date_check") or {}
    if check.get("status") == STATUS_OK:
        axes[0].errorbar(
            [mdates.date2num(date.fromisoformat(check["date"])) + offset], [100 * check["mc_price_at_quoted"]], yerr=[100 * MC_Z_LIMIT * check["mc_stderr"]], fmt="^", ms=3, color=ROSE, mfc="none", elinewidth=0.6,
            label=f"live note, quoted MC $\\pm$ {MC_Z_LIMIT:g} SE",
        )
    axes[0].set_ylabel("Note value (%)")
    axes[1].axhline(100.0, color=GREY, lw=0.6, ls=":")
    axes[1].text(0.5, 100.0, "call trigger", transform=axes[1].get_yaxis_transform(), color=GREY, fontsize=7, ha="center", va="top")
    axes[1].set_ylabel("Spot / strike (%)")
    axes[2].set_ylabel("Call prob., first obs. (%)")
    axes[2].set_xlabel("Valuation date")
    axes[2].xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=6))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.legend(loc="outside upper center", ncol=2)
    path = figure_path(FIGURES[0])
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_pnl_explain(result: dict) -> Path:
    explains = [("", e) for e in result["retro_note"].get("pnl_explain", [])] + [("live ", e) for e in result["live_tracking"].get("pnl_explain", [])]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True, layout="constrained", gridspec_kw={"height_ratios": [1.4, 1.0]})
    if not explains:
        for ax in axes:
            ax.text(0.5, 0.5, "no pair of valued dates yet", ha="center", va="center", transform=ax.transAxes, color=GREY)
    x = np.arange(len(explains))
    labels = [f"{tag}{date.fromisoformat(e['to']):%d %b}" for tag, e in explains]
    scale = 1e-3
    pos, neg = np.zeros(len(explains)), np.zeros(len(explains))
    for name, color in zip(SUBSTITUTION_ORDER, STEP_COLOURS):
        v = np.array([e["substitution_bank_eur_per_10m"][name] for _, e in explains]) * scale
        bottom = np.where(v >= 0, pos, neg)
        axes[0].bar(x, v, bottom=bottom, width=0.7, color=color, lw=0, label=name)
        pos, neg = pos + np.clip(v, 0, None), neg + np.clip(v, None, 0)
    actual = np.array([e["actual_bank_eur_per_10m"] for _, e in explains]) * scale
    if explains:
        w = 0.36
        u = np.array([e["unexplained_bank_eur_per_10m"] for _, e in explains]) * scale
        un = np.array([e["unexplained_net_of_model_dynamics_bank_eur_per_10m"] for _, e in explains]) * scale
        axes[1].bar(x - w / 2, u, width=w, color=UNEXPLAINED[0], lw=0, label="Greeks residual")
        axes[1].bar(x + w / 2, un, width=w, color=UNEXPLAINED[1], lw=0, label="net of spot-vol move")
        for ax in axes:
            ax.plot(x, actual, ls="none", marker="o", ms=3, color=INK, label="actual")
    for ax in axes:
        ax.axhline(0.0, color=GREY, lw=0.5)
    # one key for both panels, above them: "actual" is the same dot in each and the other colours do not repeat
    keys = {}
    for ax in axes:
        for handle, name in zip(*ax.get_legend_handles_labels()):
            keys.setdefault(name, handle)
    if keys:
        names = list(keys)
        rows = 2
        cols = -(-len(names) // rows)
        order = [names[r * cols + c] for c in range(cols) for r in range(rows) if r * cols + c < len(names)]  # legend fills by column
        fig.legend([keys[n] for n in order], order, loc="outside upper center", ncol=cols)
    axes[0].set_ylabel("P&L by step\n(kEUR per EUR 10m)")
    axes[1].set_ylabel("Unexplained\n(kEUR per EUR 10m)")
    axes[1].set_xlabel("P&L date")
    axes[1].set_xticks(x, labels, rotation=90)
    axes[1].xaxis.set_minor_locator(NullLocator())
    path = figure_path(FIGURES[1])
    fig.savefig(path)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="recompute every row, explain and check (ignore the stored file)")
    parser.add_argument("--until", type=as_date, default=None, help="last valuation date (default: the date market_latest.json names)")
    parser.add_argument("--previous", type=Path, default=None, help="stored inlife.json to reuse (default: the one in the results folder)")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    load_start = [round(x, 2) for x in os.getloadavg()]
    until = args.until or resolve_market_date()
    previous, previous_from = (None, None) if args.full else previous_file(args.previous)
    result = build_inlife(until, previous=previous, full=args.full, progress=lambda m: print(m, flush=True))
    result["previous_read_from"] = previous_from
    plot_price_path(result)
    plot_pnl_explain(result)
    result["figures"] = list(FIGURES)
    result["runtime_seconds"] = time.perf_counter() - t0
    result["load_average_at_start"] = load_start
    result["load_average_at_end"] = [round(x, 2) for x in os.getloadavg()]
    result["generated_by"] = SCRIPT
    path = save_metrics(SECTION, result)

    retro, live, val = result["retro_note"], result["live_tracking"], result["validation"]
    if retro["status"] == STATUS_OK:
        s = retro["summary"]
        print(
            f"retro note: coupon {100 * retro['note']['coupon_rate']:.4f}%, value {100 * s['price_first']:.3f}% -> {100 * s['price_last']:.3f}% "
            f"({s['first_date']} -> {s['last_date']}), bank P&L since strike EUR {s['bank_pnl_since_strike_eur_per_10m']:,.0f} per 10m; "
            f"Greek unexplained {100 * (s.get('unexplained_abs_share') or 0):.0f}% of sum |actual| ({100 * (s.get('unexplained_net_of_model_dynamics_abs_share') or 0):.0f}% net of the model's spot-vol move)"
        )
    else:
        print(f"retro note: {retro['status']}: {retro['reason']}")
    if live["status"] == STATUS_OK:
        c = live["strike_date_check"]
        extra = f"; strike-date check z {c['z']:+.2f}" if c and c.get("status") == STATUS_OK else ""
        print(f"live note: {len(live['rows'])} row(s), {len(live['pnl_explain'])} explain(s), {live['incremental']['rows_reused']} row(s) reused{extra}")
    else:
        print(f"live note: {live['status']}: {live['reason']}")
    mc = val.get("mc_check") or {}
    if mc.get("status") == STATUS_OK:
        print(f"MC check {mc['date']}: PDE {mc['pde_price']:.6f} MC {mc['mc_price']:.6f} (SE {mc['mc_stderr']:.6f}, z {mc['z']:+.2f})")
    vd = val.get("vega_definitions") or {}
    for label, item in (vd.get("items") or {}).items():
        if item.get("status") == STATUS_OK:
            print(f"vega {label}: parallel {-NOTIONAL * item['parallel_surface_per_vol_point']:,.0f} refit {-NOTIONAL * item['refit_per_vol_point']:,.0f} EUR per 10m (relative {100 * item['relative_difference']:+.2f}%)")
    print(f"{result['runtime_seconds']:.1f}s, load average {load_start[0]:.2f} -> {result['load_average_at_end'][0]:.2f}; wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
