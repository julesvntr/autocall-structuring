"""PRIIPs-type estimate of the reference note: Category 3 market risk measure (VaR, VEV, MRM class), credit risk measure, SRI and costs.

Usage: uv run python scripts/run_priips.py

Method and sources are in autocall.analysis.priips (Delegated Regulation (EU) 2017/653, Annex II and Annex VI). Reads the market snapshot, the SX5E
daily closes and results/metrics/pricing.json (the blocks that need it are null, with a reason, when it is absent or of another date: run
scripts/run_pricing.py first). Writes results/metrics/priips.json and results/figures/priips_{value_distribution,vev_runs}.png.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator

from autocall.analysis import priips as P
from autocall.analysis.config import BASE_SPEC, REFERENCE_MC
from autocall.backtest import load_sx5e_history
from autocall.market import load_market
from autocall.plotting import GREY, INDIGO, INK, ONE_COL, ROSE, plt, save
from autocall.results import load_metrics, save_metrics

N_RUNS = 100
N_SIMS = P.MIN_SIMULATIONS  # Annex II point 19 minimum per run
BASE_SEED = REFERENCE_MC["seed"]
SEEDS = [BASE_SEED + i for i in range(N_RUNS)]
CREDIT_QUALITY_STEP = 2  # hypothetical senior unsecured issuer, no ECAI assessment
RANK = "senior"

SE_BAND = 2.0


def read_metrics(name: str, attempts: int = 3) -> dict | None:
    """A metrics file of another script, or None when it is absent. A file caught mid-write (parse error) is read again."""
    for attempt in range(attempts):
        try:
            return load_metrics(name)
        except FileNotFoundError:
            return None
        except json.JSONDecodeError:
            if attempt == attempts - 1:
                raise
            time.sleep(1.0)
    return None


def save_figure(fig, name: str) -> str:
    save(fig, name)
    return f"results/figures/{name}"


def pct(v: float, digits: int = 2) -> str:
    return f"{v:.{digits}f}%"


def fig_value_distribution(mr: dict, samples: dict, name: str) -> str:
    """Empirical CDF of the discounted value at the RHP (log scale), with the VaR at 97.5 % and its 2 SE."""
    pooled = np.sort(np.concatenate([np.asarray(v) for v in samples["values"]]))
    x = np.linspace(0.0, max(1.25, float(pooled[-1]) + 0.02), 2500)
    cdf = np.searchsorted(pooled, x, side="right") / pooled.size
    fig, ax = plt.subplots(figsize=ONE_COL)
    tail = 100 * (1.0 - P.VAR_CONFIDENCE)
    ax.axhline(tail, color=GREY, linewidth=0.6, linestyle=":")
    ax.axvline(100.0, color=GREY, linewidth=0.6, linestyle=":")
    ax.step(100 * x, 100 * cdf, where="post", color=INDIGO)
    var = mr["var_price_space"]
    v, e = 100 * var["value"], 100 * SE_BAND * var["stderr"]
    ax.errorbar([v], [tail], xerr=[e], fmt="o", color=ROSE, elinewidth=0.5)
    ax.annotate(f"VaR {100 * P.VAR_CONFIDENCE:g}%: {pct(v)}", (v, tail), xytext=(4, -3), textcoords="offset points", ha="left", va="top", fontsize=7, color=ROSE)
    ax.annotate("invested", (100.0, 0.02), xycoords=ax.get_xaxis_transform(), xytext=(-3, 0), textcoords="offset points", ha="right", va="bottom", fontsize=7, color=GREY)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 100.0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax.set_xlim(0.0, 100 * x[-1])
    ax.set_xlabel("Value at RHP (% invested)")
    ax.set_ylabel("Share at or below (%)")
    return save_figure(fig, name)


def fig_vev_runs(mr: dict, name: str) -> str:
    """VEV of each run of the regulatory minimum size, the pooled VEV with 2 SE, and the MRM class it falls in."""
    v = 100 * np.array(mr["vev_by_run"])
    vev, se = 100 * mr["vev"], 100 * mr["vev_se"]
    fig, ax = plt.subplots(figsize=ONE_COL)
    width = max((v.max() - v.min()) / 15.0, 0.02)
    edges = np.arange(v.min() - width, v.max() + 2 * width, width)
    counts, _, _ = ax.hist(v, bins=edges, color=INDIGO, edgecolor="white", linewidth=0.3)
    top = counts.max()
    ax.errorbar([vev], [top * 1.1], xerr=[SE_BAND * se], fmt="D", color=ROSE, markersize=3.5, elinewidth=0.5)
    ax.annotate(f"pooled {pct(vev)}", (vev + SE_BAND * se, top * 1.1), xytext=(4, 0), textcoords="offset points", ha="left", va="center", fontsize=7, color=ROSE)
    view = (edges[0] - 2 * width, edges[-1] + 2 * width)
    bounds = [100 * b for b in P.MRM_BOUNDARIES]
    for b in bounds:
        if view[0] <= b <= view[1]:
            ax.axvline(b, color=GREY, linewidth=0.6, linestyle=":")
    # class of the pooled VEV, with its range in case no boundary is inside the view
    k = 1 + sum(vev >= b for b in bounds)
    lo_b, hi_b = (bounds[k - 2] if k > 1 else 0.0), (bounds[k - 1] if k <= len(bounds) else None)
    rng = f"{lo_b:g} to {hi_b:g}%" if hi_b is not None else f"above {lo_b:g}%"
    ax.text(0.03, 0.95, f"MRM class {k} ({rng})", transform=ax.transAxes, ha="left", va="top", fontsize=7, color=INK)
    ax.set_xlim(*view)
    ax.set_ylim(0, top * 1.35)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("VEV (% p.a.)")
    ax.set_ylabel(f"Runs (of {mr['n_runs']})")
    return save_figure(fig, name)


def build_assumptions(out: dict) -> list[str]:
    hw = out["history_window"]
    a = [
        f"Every number of this file is an {P.LABEL}: no manufacturer, no ECAI assessment, one model run on one date.",
        "Source text: Commission Delegated Regulation (EU) 2017/653 as read in the FCA Handbook copy of the UK onshored text (Annex II, Annex VI) on "
        f"{P.TEXT_RETRIEVED_ON}; the EU text as amended by Delegated Regulation (EU) 2021/2268 could not be retrieved (rts_reference), so a difference "
        "between the EU and UK wording of the points used is not excluded.",
        "Performance scenarios (Annex IV) are not implemented: no verified text (scenarios.reason).",
        f"Market risk: Category 3 (Annex II point 6), bootstrap of the daily SX5E log returns of the past {P.HISTORY_YEARS} years (price index, "
        "data/processed/sx5e_history.csv, rows after the valuation date ignored), corrected to the risk-neutral drift of the snapshot's parity-implied "
        "forward curve, discounted on the parity-implied discount curve (the project's risk-free curve; no issuer funding spread).",
        f"Monte Carlo: {N_RUNS} independent runs of {N_SIMS:,} simulations (the Annex II point 19 minimum), seeds {SEEDS[0]} to {SEEDS[-1]}; the headline "
        "VEV is that of the pooled runs, vev_se the batch-means standard error, vev_se_single_run the spread a single minimal run would show.",
        "The note is valued path by path with autocall.product (reference terms of config.BASE_SPEC, quoted coupon of pricing.json, cash flows paid on "
        "the observation dates).",
        f"Recommended holding period: the maturity ({out['rhp']['years']:g} years), a manufacturer's choice stated in rhp.choice.",
        f"Credit: credit quality step {CREDIT_QUALITY_STEP} assumed (hypothetical issuer), senior unsecured, no collateral; sri.by_credit_quality_step shows the SRI for every step.",
        "Costs: entry cost = issue price (par) minus the local-vol model value of pricing.json (Annex VI point 37), with no issuer credit or funding "
        "spread in the fair value (point 40(d) asks for the issuer credit risk: for a real issuer the entry cost would be larger); the reduction in yield covers that "
        "entry cost only, at the RHP, with the 3 % performance of Annex VI point 71(c) (whether the note is 'derivative-based' in the sense of 71(c) is an assumption).",
        "Interpretations where the text is silent: see interpretations (each one is a reading, not a quotation).",
        "Timings are wall-clock on a machine shared with other processes: indicative (runtime block, load averages).",
    ]
    if hw is not None:
        a.insert(4, f"History window {hw['first_close_date']} to {hw['last_close_date']}: {hw['n_returns']} daily returns, {hw['n_returns_spanning_missing_trading_days']} of which span a trading day missing from the processed file.")
    return a


def main() -> None:
    t0 = time.perf_counter()
    load_start = os.getloadavg()[0]
    market = load_market()
    prices = load_sx5e_history()
    pricing = read_metrics("pricing")
    out = P.run_priips(market, prices, pricing, BASE_SPEC, N_SIMS, SEEDS, CREDIT_QUALITY_STEP, RANK, keep_samples=True)
    mr = out["market_risk"]
    figures = []
    if mr is not None:
        samples = mr.pop("samples")
        figures = [fig_value_distribution(mr, samples, "priips_value_distribution.png"), fig_vev_runs(mr, "priips_vev_runs.png")]
    out["figures"] = figures
    out["settings"] = {
        "n_runs": N_RUNS,
        "n_sims_per_run": N_SIMS,
        "seeds": SEEDS,
        "min_simulations_annex_ii_point_19": P.MIN_SIMULATIONS,
        "var_confidence": P.VAR_CONFIDENCE,
        "var_quantile": "inverted empirical CDF: k-th smallest value, k = ceil((1 - confidence) n)",
        "history_years": P.HISTORY_YEARS,
        "rhp_years": float(BASE_SPEC.maturity_years),
        "credit_quality_step": CREDIT_QUALITY_STEP,
        "rank": RANK,
        "spec": {k: v for k, v in BASE_SPEC.__dict__.items() if k != "coupon_rate"},
        "random_numbers": "numpy default_rng(seed).integers per run, one (n_sims, N) block of int32 indices into the observed returns",
    }
    out["assumptions"] = build_assumptions(out)
    out["generated_by"] = "scripts/run_priips.py"
    out["script_runtime_seconds"] = time.perf_counter() - t0
    out["runtime"] = {"load_average_1m_at_start": load_start, "load_average_1m_at_end": os.getloadavg()[0], "cpu_count": os.cpu_count()}
    path = save_metrics("priips", out)

    print(f"valuation date {out['valuation_date']}; {P.LABEL}")
    if mr is None:
        print(f"market risk and SRI not computed: {out['unavailable_reason']}")
    else:
        print(
            f"VaR (price space) {100 * mr['var_price_space']['value']:.2f}% +- {100 * mr['var_price_space']['stderr']:.2f}%; T = {mr['holding_years_used']:g} y; "
            f"VEV {100 * mr['vev']:.3f}% +- {100 * mr['vev_se']:.3f}% (single run +- {100 * mr['vev_se_single_run']:.3f}%); MRM {mr['mrm_class']}; "
            f"near boundary {mr['near_boundary']['within_2se_of_boundary']} (z {mr['near_boundary']['z_to_nearest_boundary']:.1f} to {100 * mr['near_boundary']['nearest_boundary']:g}%)"
        )
        print(f"CRM {out['crm_assumption']['crm']} (credit quality step {CREDIT_QUALITY_STEP}); SRI {out['sri']['value']}; by step {out['sri']['by_credit_quality_step']}")
        print(f"linear forward check: VEV {100 * mr['linear_forward_check']['vev']['value']:.3f}% vs window vol {100 * mr['linear_forward_check']['window_annualised_volatility']:.3f}%")
    c = out["costs"]
    if c["entry_cost"] is None or c["riy_at_rhp"] is None:
        print(f"costs not computed: {c['reason']}")
    else:
        print(f"entry cost {100 * c['entry_cost']['value']:.3f}% +- {100 * c['entry_cost']['stderr']:.3f}%; RIY at RHP {100 * c['riy_at_rhp']['value']:.3f}% per year")
    print(f"wrote {path} in {out['script_runtime_seconds']:.1f} s (load average {out['runtime']['load_average_1m_at_start']:.1f} -> {out['runtime']['load_average_1m_at_end']:.1f})")


if __name__ == "__main__":
    main()
