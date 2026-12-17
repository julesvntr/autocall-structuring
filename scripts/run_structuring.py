"""Structuring grid: coupon against maturity, coupon barrier, protection barrier, step-down and memory; named families; reverse solve; margin axis.

Usage: uv run python scripts/run_structuring.py

Simulates the local-vol model once per observation frequency (annual and quarterly, out to 8 years) on config.REFERENCE_MC, prices every
grid point on the truncated paths (autocall.analysis.structuring) and writes results/metrics/structuring.json and
results/figures/structuring_{heatmap_5y,maturity}.png. Reads results/metrics/pricing.json (K, the PV of one unit of annual coupon, for the
margin axis) and results/metrics/sensitivity.json (cross-check only); both are optional and the numbers that depend on them are null, with
the reason, when they are absent or describe another valuation date. Run scripts/run_pricing.py and scripts/run_sensitivity.py first.
"""

from __future__ import annotations

import json
import time

import numpy as np
from matplotlib.patches import Rectangle

from autocall.analysis.config import BASE_SPEC, REFERENCE_MC, TARGET_PRICE
from autocall.analysis.structuring import run_structuring
from autocall.market import load_market
from autocall.plotting import CMAP, GREEN, INDIGO, INK, OLIVE, ONE_COL, ROSE, TWO_COL, WINE, ink_on, label_lines, plt, save
from autocall.results import load_metrics, save_metrics

SE_BAND = 2.0  # error bars are drawn at 2 standard errors
NOTE = 7.0  # font size of the annotations
FAMILY_STYLE = {
    "phoenix_memory": (INDIGO, "reference"),
    "phoenix_no_memory": (ROSE, "no memory"),
    "athena": (GREEN, "Athena"),
    "phoenix_stepdown_5pts": (WINE, "step-down 5 pts"),
    "quarterly_phoenix": (OLIVE, "quarterly"),
}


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


def pricing_reference(p: dict | None) -> dict | None:
    """K of the headline solve (pricing.json: legs_at_solved_coupon.coupon_annuity) with the valuation date it belongs to."""
    if p is None:
        return None
    k = (p.get("legs_at_solved_coupon") or {}).get("coupon_annuity")
    return {
        "valuation_date": p.get("valuation_date"),
        "coupon_annuity": k if isinstance(k, dict) and "value" in k and "stderr" in k else None,
        "source": "results/metrics/pricing.json: legs_at_solved_coupon.coupon_annuity",
    }


def fig_heatmap_5y(m: dict, name: str) -> str:
    """Coupon barrier x protection barrier at the reference maturity, memory on and flat trigger."""
    ref = m["reference_point"]
    pts = [g for g in m["grid"] if g["maturity_years"] == ref["maturity_years"] and g["trigger_step_down"] == ref["trigger_step_down"] and g["memory"] == ref["memory"]]
    cbs = sorted({g["coupon_barrier"] for g in pts})
    pbs = sorted({g["protection_barrier"] for g in pts})
    by = {(g["coupon_barrier"], g["protection_barrier"]): g for g in pts}
    c = 100 * np.array([[by[(cb, pb)]["coupon"] for pb in pbs] for cb in cbs])
    fig, ax = plt.subplots(figsize=ONE_COL, layout="constrained")
    im = ax.imshow(c, origin="lower", cmap=CMAP, aspect="auto")
    cell = im.cmap(im.norm(c))
    for i in range(len(cbs)):
        for j in range(len(pbs)):
            ax.text(j, i, f"{c[i, j]:.2f}", ha="center", va="center", fontsize=NOTE, color=ink_on(cell[i, j]))
    ri, rj = cbs.index(ref["coupon_barrier"]), pbs.index(ref["protection_barrier"])
    ax.add_patch(Rectangle((rj - 0.5, ri - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=1.0))
    ax.set_xticks(range(len(pbs)), [f"{100 * x:g}" for x in pbs])
    ax.set_yticks(range(len(cbs)), [f"{100 * x:g}" for x in cbs])
    ax.set_xlabel("Protection barrier (%)")
    ax.set_ylabel("Coupon barrier (%)")
    ax.grid(False)
    ax.minorticks_off()
    ax.tick_params(which="both", length=0)
    cb_ = fig.colorbar(im, ax=ax)
    cb_.set_label("Coupon (% p.a.)")
    cb_.minorticks_off()
    save(fig, name)
    return f"results/figures/{name}"


def fig_maturity(m: dict, name: str) -> str:
    """Coupon of each family against maturity (left) and its gap to the reference family at the same maturity (right)."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=TWO_COL, layout="constrained")
    names = list(m["families"])
    offsets = np.linspace(-0.08, 0.08, len(names))
    err = {"fmt": "none", "elinewidth": 0.5}
    for off, nm in zip(offsets, names):
        color, label = FAMILY_STYLE[nm]
        rows = m["families"][nm]["by_maturity"]
        x = np.array([r["maturity_years"] for r in rows]) + off
        y = 100 * np.array([r["coupon"] for r in rows])
        se = 100 * np.array([r["coupon_se"] for r in rows])
        ax.errorbar(x, y, yerr=SE_BAND * se, ecolor=color, **err)
        ax.plot(x, y, color=color, marker="o", label=label)
        if nm != "phoenix_memory":
            d = np.array([r["delta_vs_phoenix_memory_same_maturity_bp"] for r in rows])
            dse = np.array([r["delta_vs_phoenix_memory_same_maturity_paired_se_bp"] for r in rows])
            ax2.errorbar(x, d, yerr=SE_BAND * dse, ecolor=color, **err)
            ax2.plot(x, d, color=color, marker="o", label=label)
        else:
            ax2.plot(x, np.zeros_like(x), color=color, linewidth=0.8, label=label)  # the reference against itself
    for a in (ax, ax2):
        a.set_xticks(m["settings"]["axes"]["maturity_years"])
        a.minorticks_off()
        a.set_xlabel("Maturity (years)")
    mats = m["settings"]["axes"]["maturity_years"]
    for a in (ax, ax2):
        a.set_xlim(mats[0] - 0.3, mats[-1] + 0.35 * (mats[-1] - mats[0]))  # room for the family names at the line ends
        label_lines(a, pad=5.0, fontsize=NOTE)
    ax.set_ylabel("Coupon (% p.a.)")
    ax2.set_ylabel("Gap to reference (bp)")
    save(fig, name)
    return f"results/figures/{name}"


def build_assumptions(m: dict) -> list[str]:
    s, mc = m["settings"], m["settings"]["mc"]
    mg = m["margin"]
    k_text = (
        f"K = {mg['coupon_annuity_K']['value']:.4f} from {mg['coupon_annuity_K_source']}" if mg["coupon_annuity_K"] else f"K unavailable ({mg['coupon_annuity_K_unavailable_reason']})"
    )
    return [
        "Model: Dupire local volatility from the fitted svi_theta implied surface on the Eurex OESX settlement prices of the valuation date, simulated by log-Euler with "
        f"{mc['steps_per_year']} steps per year; discounting and forwards on the parity-implied curves, funding spread 0 (the model of pricing.json).",
        f"One simulation per observation frequency (annual and quarterly), out to {s['maturity_cap_years']} years, {mc['n_paths']:,} antithetic paths, seed {mc['seed']} (config.REFERENCE_MC). "
        "A note of maturity T is priced on the first T x obs_per_year observations of those paths, which is the T-year note itself: the engine draws its normals in time order, so the truncation is "
        "bit-identical to a T-year simulation (checks.sensitivity_crosscheck shows it against the independently simulated rows of sensitivity.json).",
        f"The grid stops at {s['maturity_cap_years']} years: the last quoted Eurex expiry is {s['last_eurex_expiry_years']:.2f} years out, and a longer note would rest on an extrapolated surface. Nothing beyond it is priced.",
        *(
            [
                f"Maturities {', '.join(str(d['maturity_years']) for d in s['maturities_dropped'])} years of the grid were dropped on this market (settings.maturities_dropped, coupon null): "
                "beyond its last quoted expiry; the grid of another valuation date may reach them."
            ]
            if s.get("maturities_dropped")
            else []
        ),
        f"Every grid point is the annual coupon that makes the note worth {100 * m['target_price']:g}% of notional in the model (a {100 * (1.0 - m['target_price']):g}% issuer margin to par, distribution included, a design choice); "
        "coupons are solved, not rounded to a 5 bp quote, and carry no fee, bid-offer, tax or issuer default beyond the optional funding spread of pricing.json.",
        "All points share the same random numbers, so the difference of two coupons has a paired standard error (per-path influence of each solved coupon) far below either standard error; "
        "the quarterly simulation uses the same seed and the same number of Euler steps per year as the annual one, so its paths at the annual dates are the annual paths to floating-point rounding of the time grid "
        f"(checks.quarterly_paths_vs_annual_paths_max_relative_difference = {m['checks']['quarterly_paths_vs_annual_paths_max_relative_difference']:.1e}) and its paired standard errors are small too.",
        "Families are settings of AutocallSpec, not new payoffs (the payoff is autocall.product only): phoenix_memory is the reference note; athena sets the coupon barrier to the 100% trigger with memory; "
        "phoenix_stepdown_5pts lowers the trigger by 5 points per observation after the first callable one; quarterly_phoenix observes quarterly with the first call at one year (as the quarterly row of sensitivity.json), "
        "a choice that isolates the frequency effect from an earlier call.",
        "delta_vs_base_bp is the coupon minus the coupon of the reference note (5 years, annual, coupon barrier 80%, memory, protection 60%); the family rows also carry the difference to the reference family at the same maturity.",
        "p_loss, el_given_loss, expected_life and p_called_y1 are those of sensitivity.json (capital loss at maturity, expected fraction lost given a loss, undiscounted, expected life in years, redemption within the first year).",
        "reverse_solve interpolates the solved coupon linearly between the two grid values that bracket the target, on the reference slices at each maturity, and gives null outside the grid. "
        "The coupon is convex in the coupon barrier, so the interpolation is biased: coupon_at_solution re-prices the note at the interpolated barrier on the same paths and interpolation_residual_bp is its distance to the target.",
        f"Margin: the note is issued at par and valued at the target in the model, so the issuer margin to par is 1 - target; one point of margin moves the coupon by 100 / K bp, {k_text}. "
        "margin_per_year_of_expected_life divides the margin by the expected life of the reference note on these paths.",
        "Standard errors use the antithetic pairs; the standard error of a solved coupon is the delta-method one of mc.price_note. Timings are wall-clock on a machine shared with other processes: indicative.",
    ]


def main() -> None:
    t0 = time.perf_counter()
    market = load_market()
    pricing, sensitivity = read_metrics("pricing"), read_metrics("sensitivity")
    m = run_structuring(market, REFERENCE_MC, TARGET_PRICE, pricing_reference=pricing_reference(pricing), sensitivity=sensitivity, log=lambda s: print(s, flush=True))
    m["figures"] = [fig_heatmap_5y(m, "structuring_heatmap_5y.png"), fig_maturity(m, "structuring_maturity.png")]
    m["assumptions"] = build_assumptions(m)
    m["generated_by"] = "scripts/run_structuring.py"
    m["script_runtime_seconds"] = time.perf_counter() - t0
    path = save_metrics("structuring", m)

    ref = m["reference_point"]
    print(f"valuation date {m['valuation_date']}; reference note {100 * ref['coupon']:.4f}% +- {1e4 * ref['coupon_se']:.2f} bp; {m['settings']['n_grid_points']} grid points")
    for name, f in m["families"].items():
        r5 = next(r for r in f["by_maturity"] if r["maturity_years"] == BASE_SPEC.maturity_years)
        print(f"  {name:24s} {BASE_SPEC.maturity_years}y {100 * r5['coupon']:.3f}% ({r5['delta_vs_base_bp']:+.1f} bp)")
    mg = m["margin"]
    print(f"margin: {mg['coupon_bp_per_margin_point']:.2f} bp of coupon per point" if mg["coupon_bp_per_margin_point"] is not None else f"margin: K unavailable ({mg['coupon_annuity_K_unavailable_reason']})")
    cross = m["checks"]["sensitivity_crosscheck"]
    print(f"sensitivity cross-check: {cross['n_identical']}/{cross['n_rows_matched']} rows identical" if cross["compared"] else f"sensitivity cross-check not run: {cross['reason']}")
    print(f"wrote {path} in {m['script_runtime_seconds']:.1f} s (load average {m['runtime']['load_average_1m_at_end']:.1f})")


if __name__ == "__main__":
    main()
