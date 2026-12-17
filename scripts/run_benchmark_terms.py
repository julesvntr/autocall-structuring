"""Public term-sheet benchmark: real autocallables priced on the market record of their own pricing date, with their fees.

Usage: uv run python scripts/run_benchmark_terms.py

Reads the hand-entered provenance store data/reference/public_terms.json (url, sha256 and retrieval date of every
document; the documents themselves are not kept in the repository), checks each entry's starting value against the
SX5E close of its pricing date, prices the entries autocall.product can express on the processed market record of the
pricing date (data/processed/market_<YYYYMMDD>.json, never recalibrated here) and writes results/metrics/benchmark.json
and results/figures/benchmark_margins.png. The reference row (this project's note and its 2% margin) is priced on the
market snapshot of the run. No network access: the documents were read when the store was written.
"""

from __future__ import annotations

import os
import time
from datetime import date

import numpy as np

from autocall.analysis import benchmark as B
from autocall.analysis.client import input_fingerprints
from autocall.analysis.config import BASE_SPEC, REFERENCE_MC, TARGET_PRICE
from autocall.backtest import load_sx5e_history
from autocall.market import load_market
from autocall.market.snapshot import load_record
from autocall.plotting import INDIGO, INK, ROSE, TWO_COL, plt, save
from autocall.results import ROOT, save_metrics

GENERATED_BY = "scripts/run_benchmark_terms.py"
SE_BAND = 2.0  # error bars at 2 standard errors each side


def loadavg() -> list[float]:
    return [round(v, 2) for v in os.getloadavg()]


SHORT_ISSUER = {"bmo": "BMO", "barclays": "Barclays", "bofa": "BofA", "cibc": "CIBC", "db": "DB", "cic": "CIC"}


def short_label(entry: dict) -> str:
    """'BMO 3y, Oct 2026' from the id prefix, the maturity and the pricing date of an entry."""
    issuer = SHORT_ISSUER.get(entry["id"].split("_")[0], entry["issuer"].split(" (")[0])
    month = date.fromisoformat(entry["pricing_date"]).strftime("%b %Y")
    return f"{issuer} {entry['terms']['maturity_years']:g}y, {month}"


def fig_margins(m: dict, name: str) -> str:
    """Disclosed margin to the issue price per entry, then the disclosed coupon against the model coupon (2 SE)."""
    entries = {e["id"]: e for e in m["entries"]}
    rows = [r for r in m["fees"]["rows"] if r["implied_margin_disclosed"] is not None or (r["entry_costs"] or {}).get("ex_ante_entry_costs") is not None]
    vals = [100 * (r["implied_margin_disclosed"] if r["implied_margin_disclosed"] is not None else r["entry_costs"]["ex_ante_entry_costs"]) for r in rows]
    from_value = [r["implied_margin_disclosed"] is not None for r in rows]
    priced = [e for e in m["entries"] if e["status"] == "priced" and e["model"]["coupon_for_disclosed_value"] is not None]
    fig, axes = plt.subplots(1, 2, figsize=TWO_COL, gridspec_kw={"width_ratios": [1.5, 1.0]})
    ax = axes[0]
    y = np.arange(len(rows))
    # entry costs are another measure than a margin to the estimated value: same colour, hollow bar
    ax.barh(y, vals, color=["white" if not f else INDIGO for f in from_value], edgecolor=INDIGO, linewidth=0.8, height=0.6)
    for yi, v, f in zip(y, vals, from_value):
        ax.annotate(f"{v:.2f}%" if f else f"{v:.2f}% (entry costs)", (v, yi), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7)
    ref = 100 * m["reference"]["implied_margin"]
    ax.axvline(ref, color=INK, linewidth=0.8, linestyle="--")
    ax.annotate(f"this note {ref:.0f}%", (ref, -0.5), xytext=(-4, 0), textcoords="offset points", ha="right", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, [short_label(entries[r["id"]]) for r in rows])
    ax.tick_params(axis="y", which="minor", left=False, right=False)
    ax.set_ylim(len(rows) - 0.5, -0.9)
    ax.set_xlim(0, max(vals + [ref]) * 1.7)
    ax.set_xlabel("Margin (% of notional)")
    ax = axes[1]
    y2 = np.arange(len(priced))
    model = [100 * e["model"]["coupon_for_disclosed_value"]["value"] for e in priced]
    err = [100 * SE_BAND * e["model"]["coupon_for_disclosed_value"]["stderr"] for e in priced]
    disc = [100 * e["disclosed"]["coupon_rate"] for e in priced]
    ax.errorbar(model, y2, xerr=err, fmt="o", color=INDIGO, elinewidth=0.5)
    ax.plot(disc, y2, "D", color=ROSE, markersize=3.5)
    if priced:
        ax.annotate("model", (model[0], 0), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=7, color=INDIGO)
        ax.annotate("disclosed", (disc[0], 0), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=7, color=ROSE)
    ax.set_yticks(y2, [short_label(e) for e in priced])
    ax.tick_params(axis="y", which="minor", left=False, right=False)
    ax.set_ylim(len(priced) - 0.5, -0.9)
    lo, hi = min(model + disc), max(model + disc)
    ax.set_xlim(lo - 0.6, hi + 0.6)
    ax.set_xlabel("Coupon (% p.a.)")
    fig.tight_layout()
    save(fig, name)
    return f"results/figures/{name}"


def build_assumptions(m: dict) -> list[str]:
    s = m["settings"]
    return [
        "External facts come only from data/reference/public_terms.json, hand-entered from the documents named by url, with the sha256 of the document bytes and the retrieval date (sha256_source says which "
        "fetch the hash belongs to: sec.gov refuses requests without a contact e-mail in the User-Agent, so the four SEC hashes are those of a copy downloaded on 2026-10-26, the documents being re-read "
        "online on 2026-10-27). The documents are not kept in the repository.",
        "Each entry's payoff is mapped onto AutocallSpec: a call premium accruing per year and paid only on a call (or at maturity at or above the call level) is a memory coupon whose barrier is the 100% "
        "trigger; a threshold equal to the starting value with 1-to-1 downside is a protection barrier of 100%. Features the payoff cannot express are listed and the entry is not priced (no number).",
        f"Priced entries run on the processed market record of their pricing date (local vol, {s['mc']['n_paths']:,} antithetic paths, {s['mc']['steps_per_year']} steps a year, seed {s['mc']['seed']}), "
        "observations on exact anniversaries, payment on the observation date, discounting on the parity-implied EUR curve of that record with no issuer spread. The model value at the disclosed coupon "
        "and the coupon for the disclosed estimated value come from the same paths; standard errors are those of autocall.mc.price_note.",
        "The gap to the issuer's disclosed value is a finding, not a validation and not a calibration target: the US notes are USD-denominated on a EUR index (a quanto; the model has no quanto drift and "
        "no USD discounting), their estimated values use the issuer's internal funding rate (disclosed as below its conventional debt spreads), the issuer's model is not disclosed and the printed schedule "
        "differs from exact anniversaries (like_for_like.flags of each entry). The reference product's terms are not changed by it.",
        f"Fees: implied margin = issue price - disclosed estimated value; margin per year = that margin / the model's expected life (straight line, no discounting). The reference row is this project's "
        f"note at config.TARGET_PRICE {TARGET_PRICE} (a design choice, not a market quote) with its expected life on the snapshot of the run.",
        f"Starting values must equal the SX5E close of the pricing date (data/processed/sx5e_history.csv, cut at the valuation date) and the spot of the pricing-date record within "
        f"{s['starting_value_tolerance_index_points']} index points, or the entry fails.",
        "Timings are wall-clock on a machine shared with other processes, with os.getloadavg() (1, 5, 15 minutes) at start and end: indicative.",
    ]


def main() -> None:
    t0, load0 = time.perf_counter(), loadavg()
    market = load_market()
    vd = market.valuation_date
    store = B.load_public_terms()
    closes = load_sx5e_history()
    loader, asked = B.recording_loader(load_record)
    m = B.run_benchmark(store, closes, loader, vd, REFERENCE_MC, log=lambda s: print(s, flush=True))
    m["reference"] = B.reference_margin(market, BASE_SPEC, REFERENCE_MC, TARGET_PRICE)
    m["fees"]["reading"] = (
        "disclosed estimated values put the issuers' total margin to the issue price at "
        + ", ".join(f"{100 * r['implied_margin_disclosed']:.2f}%" for r in m["fees"]["rows"] if r["implied_margin_disclosed"] is not None)
        + f" against the reference note's {100 * m['reference']['implied_margin']:.0f}%; entry costs are a PRIIPs ex-ante figure, not an estimated value"
    )
    m["store"] = {"file": str(B.PUBLIC_TERMS_FILE.relative_to(ROOT)), "schema_version": store["schema_version"], "n_entries": len(store["entries"])}
    m["figures"] = [fig_margins(m, "benchmark_margins.png")]
    m["assumptions"] = build_assumptions(m)
    m["generated_by"] = GENERATED_BY
    m["runtime"] = {"seconds": time.perf_counter() - t0, "loadavg_1_5_15_at_start": load0, "loadavg_1_5_15_at_end": loadavg(), "note": "wall time on a shared machine: indicative"}
    path = save_metrics("benchmark", m, inputs=input_fingerprints(B.input_files(vd, asked)))
    for e in m["entries"]:
        line = f"{e['id']:36s} {e['status']}"
        if e["model"] is not None and e["model"]["coupon_for_disclosed_value"] is not None:
            cm = e["model"]["coupon_for_disclosed_value"]
            line += f": model coupon {100 * cm['value']:.2f}% (SE {1e4 * cm['stderr']:.1f} bp) vs disclosed {100 * e['disclosed']['coupon_rate']:.2f}%"
        print(line)
    print(f"wrote {path} in {m['runtime']['seconds']:.1f} s (load {load0} -> {m['runtime']['loadavg_1_5_15_at_end']})")


if __name__ == "__main__":
    main()
