"""Headline pricing of the reference note: quoted coupon, decomposition, skew effect, Greeks, funding.

Usage: uv run python scripts/run_pricing.py [--n-paths N] [--max-paths N] [--steps-per-year N] [--skip-greeks]
(defaults: autocall.analysis.pricing.HEADLINE_MC and MAX_HEADLINE_PATHS, recorded in pricing.json under mc)

Prices BASE_SPEC under local vol on the calibrated market and solves the coupon for the target model value config.TARGET_PRICE
(issued at par). The path count is raised on the same seed while the coupon standard error misses its 1 bp target, up to
--max-paths; above that the file is published with mc.stderr_target_met false. The coupon is rounded down to 5 bp, and the solve
is repeated on the TIMESTEP_CHECK_STEPS grid unless it equals the headline grid. Writes results/metrics/pricing.json and
results/figures/pricing_*.png. Reads results/metrics/backtest.json, and data/processed/ecb_yield_curve.csv and ecb_estr.csv on
the valuation date for issuer_economics (null with the reason when the date is missing). The computations are in
autocall.analysis.pricing; this script adds the context, the assumptions and the figures.
"""

from __future__ import annotations

import argparse
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation

from autocall.analysis.config import BASE_SPEC, REFERENCE_MC
from autocall.analysis.pricer import DEFAULT_BUMPS
from autocall.analysis.pricing import (
    FUNDING_SPREADS,
    HEADLINE_MC,
    MAX_HEADLINE_PATHS,
    N_QUANTILE_BLOCKS,
    NOTIONAL_EUR,
    QUOTE_STEP_BP,
    ROUNDING_RESOLVED_Z,
    TIMESTEP_CHECK_STEPS,
    PricingRun,
    load_reference_rates,
    run_pricing,
)
from autocall.market import load_market
from autocall.plotting import GREEN, GREY, INDIGO, INK, ONE_COL, PATCH, ROSE, TWO_COL, plt, save
from autocall.results import load_metrics, save_metrics

SE_BAND = 2.0  # error bars and bands are drawn at 2 standard errors
NOTE = 7.0  # font size of the annotations
MINUS = "\u2212"
CPUINFO = Path("/proc/cpuinfo")  # CPU model name on Linux
SYSCTL = "/usr/sbin/sysctl"  # CPU brand on macOS, by its absolute path: not on the launchd job's PATH


def signed(x: float, fmt: str) -> str:
    """x with its sign, written with a true minus sign."""
    return format(x, fmt).replace("-", MINUS)


def fig_end_distribution(run: PricingRun, history: dict, name: str) -> str:
    a = run.arrays
    n = len(a["end_probability_lv"])
    x = np.arange(1, n + 1)
    w = 0.27
    sigma = 100 * run.metrics["flat_bs"]["variants"]["5y_atm_forward_vol"]["flat_sigma"]
    series = [
        ("Local vol", INDIGO, a["end_probability_lv"], a["loss_lv"]["value"], -w),
        (f"Black-Scholes, flat {sigma:.2f}%", ROSE, a["end_probability_bs"], a["loss_bs"]["value"], 0.0),
    ]
    fig, ax = plt.subplots(figsize=ONE_COL, layout="constrained")
    err = {"ecolor": INK, "elinewidth": 0.5, "capsize": 1.0}
    for label, color, probs, loss, off in series:
        v = 100 * np.array([p["value"] for p in probs])
        se = 100 * np.array([p["stderr"] for p in probs])
        ax.bar(x + off, v, width=w, color=color, label=label, yerr=SE_BAND * se, error_kw=err)
        ax.bar(x[-1] + off, 100 * loss, width=w, color=color, hatch="//////", hatchcolor="white", linewidth=0)
    hv = 100 * np.array(history["end_probability"])
    ax.bar(x + w, hv, width=w, color=GREEN, label="SX5E backtest")
    ax.bar(x[-1] + w, 100 * history["p_matured_capital_loss"], width=w, color=GREEN, hatch="//////", hatchcolor="white", linewidth=0)
    ax.set_xticks(x, [f"{int(t)}" for t in a["obs_times"]])
    ax.minorticks_off()
    ax.set_xlabel("Year the note ends")
    ax.set_ylabel("Probability (%)")
    ax.set_ylim(0, max(hv.max(), max(p["value"] for p in a["end_probability_lv"]) * 100) * 1.1)
    handles, _ = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor=GREY, hatch="//////", hatchcolor="white", linewidth=0, label="capital loss"))
    # three series and a hatch over five groups: a legend reads better than labels on the bars; white behind it hides the grid
    ax.legend(handles=handles, loc="upper right", fontsize=NOTE, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
    save(fig, name)
    return f"results/figures/{name}"


def fig_terminal_perf(run: PricingRun, metrics: dict, barrier: float, name: str) -> str:
    a = run.arrays
    perf = a["terminal_perf_alive"]
    n_alive, n_all = perf.size, a["n_paths"]
    mat = metrics["decomposition"]["maturity"]
    x_low = 100 * np.exp(mat["lowest_quoted_log_moneyness"]) * metrics["market_summary"]["forwards_at_observations"][-1] / metrics["spot"]
    width = 0.02
    edges = np.arange(0.0, 1.8 + width / 2, width)
    counts, _ = np.histogram(perf, bins=edges)
    pct = 100 * counts / n_alive
    p_loss_all = float((perf < barrier).sum() / n_all)
    # the binomial standard errors of the bins (at most a few hundredths of a point) would not show at this size
    fig, ax = plt.subplots(figsize=ONE_COL, layout="constrained")
    ax.axvspan(0, 100 * barrier, color=GREY, alpha=0.18, linewidth=0)
    ax.stairs(pct, 100 * edges, fill=True, color=INDIGO, linewidth=0)
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 1.12 * pct.max())
    ymax = ax.get_ylim()[1]
    ax.axvline(100 * barrier, color=INK, linewidth=0.8)
    ax.axvline(x_low, color=INK, linewidth=0.6, linestyle=":")
    ax.text(100 * barrier + 2, 0.97 * ymax, f"{100 * barrier:g}% barrier", color=INK, fontsize=NOTE, va="top")
    ax.text(x_low + 2, 0.97 * ymax, "lowest\nfitted strike", color=INK, fontsize=NOTE, va="top")
    ax.text(100 * barrier - 2, 0.62 * ymax, f"loss:\n{100 * p_loss_all:.2f}%\nof all notes", color=INK, fontsize=NOTE, ha="right", va="top")
    ax.grid(False)  # the three notes sit in the band, where grid lines would cross them
    ax.set_xlabel("Final level (% of initial)")
    ax.set_ylabel("Notes alive at maturity (%)")
    save(fig, name)
    return f"results/figures/{name}"


def fig_price_vs_coupon(run: PricingRun, metrics: dict, name: str) -> str:
    a = run.arrays
    g = 100 * a["coupon_grid"]
    c_lv = 100 * metrics["coupon_solved"]
    c_bs = 100 * metrics["flat_bs"]["variants"]["5y_atm_forward_vol"]["coupon_solved"]["value"]
    target = 100 * metrics["target_price"]
    fig, ax = plt.subplots(figsize=ONE_COL, layout="constrained")
    for key, color in (("lv", INDIGO), ("bs", ROSE)):
        y, se = 100 * a[f"price_{key}"], 100 * a[f"price_{key}_se"]
        ax.plot(g, y, color=color)
        ax.fill_between(g, y - SE_BAND * se, y + SE_BAND * se, color=color, alpha=0.25, linewidth=0)
    ymin = np.floor(min((100 * a["price_lv"]).min(), (100 * a["price_bs"]).min()) - 0.5)
    ymax = np.ceil(max((100 * a["price_lv"]).max(), (100 * a["price_bs"]).max()) + 0.5)
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(g[0], g[-1])
    ax.axhline(target, color=INK, linewidth=0.6, linestyle="--")
    ax.axhline(100.0, color=GREY, linewidth=0.6)
    for level, text, color, dy in ((target, f"{target:g}% target", INK, -3), (100.0, "par", GREY, 2)):
        ax.annotate(text, (1.0, level), xycoords=("axes fraction", "data"), xytext=(-4, dy), textcoords="offset points", color=color, fontsize=NOTE, ha="right", va="top" if dy < 0 else "bottom", bbox=PATCH)
    for c, color, off, ha in ((c_lv, INDIGO, 0.12, "left"), (c_bs, ROSE, -0.12, "right")):
        ax.plot([c], [target], marker="o", color=color, zorder=5)
        ax.vlines(c, ymin, target, color=color, linewidth=0.6, linestyle=":")
        ax.text(c + off, ymin + 0.4, f"{c:.2f}%", fontsize=NOTE, color=color, va="bottom", ha=ha)
    # the two lines are parallel and close: each label runs along its line, on the outer side, early in the grid where nothing else is drawn
    i = int(np.searchsorted(g, g[0] + 0.12 * (g[-1] - g[0])))
    upper = "bs" if a["price_bs"][i] >= a["price_lv"][i] else "lv"
    for key, color, label in (("lv", INDIGO, "local vol"), ("bs", ROSE, "flat Black-Scholes")):
        up = key == upper
        y = 100 * a[f"price_{key}"]
        angle = np.degrees(np.arctan((y[-1] - y[0]) / (g[-1] - g[0])))  # in data units: transform_rotates_text turns it into the drawn slope
        shift = ax.transData + ScaledTranslation(0, (2 if up else -2) / 72, fig.dpi_scale_trans)
        ax.text(g[i], y[i], label, color=color, fontsize=NOTE, ha="left", va="bottom" if up else "top", rotation=angle, rotation_mode="anchor", transform_rotates_text=True, transform=shift, bbox=PATCH)
    ax.set_xlabel("Coupon (% p.a.)")
    ax.set_ylabel("Note value (% of notional)")
    save(fig, name)
    return f"results/figures/{name}"


def fig_skew_effect(metrics: dict, name: str) -> str:
    fb = metrics["flat_bs"]
    sw = fb["coupon_vs_flat_vol"]
    sig = 100 * np.array([r["flat_sigma"] for r in sw])
    cv = 100 * np.array([r["coupon"]["value"] for r in sw])
    se = 100 * np.array([r["coupon"]["stderr"] for r in sw])
    lv, lv_se = 100 * metrics["coupon_solved"], 100 * metrics["coupon_solved_stderr"]
    implied = fb["implied_flat_vol_of_note"]
    # None: no flat vol of the range searched reproduces the local-vol coupon (implied_flat_vol_of_note.unavailable_reason)
    star = None if implied["flat_sigma"] is None else 100 * implied["flat_sigma"]
    atm = fb["variants"]["5y_atm_forward_vol"]
    atm_s, atm_c = 100 * atm["flat_sigma"], 100 * atm["coupon_solved"]["value"]
    # the sweep's range, widened only to hold the local-vol coupon and an implied flat vol found outside it
    ymin, ymax = np.floor(min(cv.min(), lv) - 0.3), np.ceil(max(cv.max(), lv) + 0.3)
    xmin, xmax = sig[0], sig[-1]
    if star is not None and not xmin <= star <= xmax:
        xmin, xmax = min(xmin, np.floor(star - 1.0)), max(xmax, np.ceil(star + 1.0))
    fig, ax = plt.subplots(figsize=ONE_COL, layout="constrained")
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(xmin, xmax)
    ax.plot(sig, cv, color=ROSE)
    ax.fill_between(sig, cv - SE_BAND * se, cv + SE_BAND * se, color=ROSE, alpha=0.25, linewidth=0)
    ax.axhline(lv, color=INDIGO)
    ax.axhspan(lv - SE_BAND * lv_se, lv + SE_BAND * lv_se, color=INDIGO, alpha=0.25, linewidth=0)
    k = int(0.75 * (len(sig) - 1))
    ax.text(sig[k] - 0.4, cv[k] + 0.2, "flat Black-Scholes", color=ROSE, fontsize=NOTE, ha="right", va="bottom", bbox=PATCH)
    ax.vlines(atm_s, ymin, atm_c, color=ROSE, linewidth=0.6, linestyle=":")
    ax.plot([atm_s], [atm_c], marker="o", color=ROSE, zorder=5)
    arrow = {"arrowstyle": "<->", "color": INK, "linewidth": 0.6, "shrinkA": 0, "shrinkB": 0}
    ax.annotate("", (atm_s, lv), (atm_s, atm_c), arrowprops=arrow)
    ax.text(atm_s - 0.3, 0.5 * (lv + atm_c), f"{signed(100 * (lv - atm_c), '+.0f')} bp\nof coupon", fontsize=NOTE, color=INK, ha="right", va="center")
    # one line at the foot of each dotted line, below the rising curve; the coupons are on the y axis and in the bp note
    ax.text(atm_s - 0.3, ymin + 0.15, f"ATM-forward vol {atm_s:.2f}%", fontsize=NOTE, color=ROSE, ha="right", va="bottom", bbox=PATCH)
    if star is not None:
        ax.text(xmax - 0.3, lv - 0.15, "local vol", color=INDIGO, fontsize=NOTE, ha="right", va="top", bbox=PATCH)
        ax.vlines(star, ymin, lv, color=INDIGO, linewidth=0.6, linestyle=":")
        ax.plot([star], [lv], marker="o", color=INDIGO, zorder=5)
        ax.annotate("", (star, lv + 0.45), (atm_s, lv + 0.45), arrowprops=arrow)
        ax.text(0.5 * (atm_s + star), lv + 0.6, f"{signed(star - atm_s, '+.2f')} vol points", fontsize=NOTE, color=INK, ha="center", va="bottom", bbox=PATCH)
        ax.text(star + 0.3, ymin + 0.15, f"implied flat vol {star:.2f}%", fontsize=NOTE, color=INDIGO, ha="left", va="bottom", bbox=PATCH)
    else:
        # placed in points from the local-vol line, on its roomier side: lv + 0.35 in data units can fall above ymax
        above = ymax - lv >= lv - ymin
        ax.annotate(
            f"no flat vol of the range searched\nreproduces the local-vol coupon {lv:.2f}%",
            (xmax - 0.3, lv),
            xytext=(0, 4 if above else -4),
            textcoords="offset points",
            fontsize=NOTE,
            color=INDIGO,
            ha="right",
            va="bottom" if above else "top",
        )
    ax.set_xlabel("Flat Black-Scholes vol (%)")
    ax.set_ylabel("Coupon (% p.a.)")
    save(fig, name)
    return f"results/figures/{name}"


def fig_issuer_waterfall(metrics: dict, name: str) -> str:
    """Par = risk-free value of the zero-spread note (the target) + credit premium paid in coupon + margin to par, per funding spread."""
    ie = metrics["issuer_economics"]
    rows = ie["rows"]
    target = 100 * ie["target_price"]
    ymin = target - 0.5
    fig, axes = plt.subplots(1, len(rows), figsize=TWO_COL, sharey=True, layout="constrained")
    err = {"ecolor": INK, "elinewidth": 0.5, "capsize": 1.5}
    for ax, r in zip(np.atleast_1d(axes), rows):
        prem, prem_se = 100 * r["investor_credit_premium"]["value"], 100 * r["investor_credit_premium"]["stderr"]
        value = target + prem
        margin_rf = 100 - value
        ax.bar(0, target - ymin, bottom=ymin, width=0.7, color=INDIGO)
        ax.bar(1, prem, bottom=target, width=0.7, color=ROSE, yerr=[[SE_BAND * prem_se], [SE_BAND * prem_se]], error_kw=err)
        ax.bar(2, margin_rf, bottom=value, width=0.7, color=GREEN)
        ax.axhline(100.0, color=INK, linewidth=0.6, linestyle="--")
        ax.text(0, target + 0.03, f"{target:.2f}", ha="center", va="bottom", fontsize=NOTE, color=INK)
        if 100.0 - value < 0.25:  # no room above the bar, under the par line: inside it, clear of the error bar
            ax.text(1, target + 0.5 * prem, f"+{prem:.2f}", ha="center", va="center", fontsize=NOTE, color="white")
        else:
            ax.text(1, value + 0.03, f"+{prem:.2f}", ha="center", va="bottom", fontsize=NOTE, color=INK)
        ax.text(2, 100.0 + 0.03, f"{margin_rf:.2f}", ha="center", va="bottom", fontsize=NOTE, color=INK)
        ax.set_title(f"spread {r['spread_bp']:g} bp, coupon {100 * r['coupon_solved']['value']:.2f}%", fontsize=NOTE)
        ax.set_xticks([0, 1, 2], ["value", "credit", "margin"])
        ax.set_xlim(-0.6, 2.6)
        ax.minorticks_off()
        ax.tick_params(axis="x", length=0)
        ax.grid(False, axis="x")
        ax.set_ylim(ymin, 100.35)
        ax.set_yticks(np.arange(np.ceil(ymin * 2) / 2, 100.0 + 1e-9, 0.5))
    first = np.atleast_1d(axes)[0]
    first.text(-0.55, 100.0 + 0.03, "par", ha="left", va="bottom", fontsize=NOTE, color=INK)
    first.set_ylabel("Value (% of notional)")
    save(fig, name)
    return f"results/figures/{name}"


def history_comparison() -> dict:
    """Historical end-of-life shares of the base-case backtest, read from backtest.json."""
    b = load_metrics("backtest")
    ci = b["scenarios"]["sx5e_base"]["coupon_independent"]
    ln = b["scenarios"]["sx5e_base"]["launches"]
    return {
        "source": "results/metrics/backtest.json: scenarios.sx5e_base.coupon_independent",
        "end_probability": ci["end_probability"],
        "p_matured_capital_loss": ci["p_matured_capital_loss"],
        "expected_life_years": ci["expected_life_years"],
        "n_launches": ln["n_launches"],
        "effective_independent_windows": ln["effective_independent_windows"],
        "caveat": "real-world outcomes of one overlapping-window sample, not risk-neutral probabilities: not a like-for-like check of the Monte Carlo",
    }


def timestep_assumption(m: dict) -> str:
    """Time-step assumption, generated from the metrics: the headline may or may not be on the config.REFERENCE_MC grid, and the
    cross-check grid may be coarser, finer or absent."""
    head, ref = int(m["mc"]["steps_per_year"]), int(REFERENCE_MC["steps_per_year"])
    if head == ref:
        grid = f"the headline runs on the {head} Euler steps per year of config.REFERENCE_MC"
    else:
        grid = f"the headline runs on {head} Euler steps per year, not on the {ref} of config.REFERENCE_MC (an off-reference grid: say so when quoting it)"
    g = m.get("greeks")
    if not g:
        greeks_text = ""
    elif int(g["mc"]["steps_per_year"]) == head:
        greeks_text = f" The Greeks run on the same {head}-step grid."
    else:
        g_steps = int(g["mc"]["steps_per_year"])
        greeks_text = (
            f" The Greeks run on {g_steps} steps per year{' (config.REFERENCE_MC)' if g_steps == ref else ''}, not on the {head}-step headline grid; "
            "a time-step bias common to the base and bumped runs largely cancels in the finite differences, which is not measured here."
        )
    ts = m.get("timestep_check")
    if ts:
        return (
            f"Time step: {grid}. The log-Euler time-step bias is not part of any standard error, so timestep_check repeats the headline solve "
            f"on {ts['check_steps_per_year']} steps per year. " + ts["reading"] + greeks_text
        )
    why = f" (the check grid, autocall.analysis.pricing.TIMESTEP_CHECK_STEPS = {TIMESTEP_CHECK_STEPS}, equals the headline grid)" if TIMESTEP_CHECK_STEPS == head else ""
    return (
        f"Time step: {grid}. No time-step cross-check was run in this file{why}, and the time-step bias is not part of any standard error; "
        "the dt -> 0 extrapolation of the coupon is in results/metrics/validation.json (timestep_convergence)." + greeks_text
    )


def rounding_assumption(m: dict) -> str:
    """Rounding clause: resolved or not at ROUNDING_RESOLVED_Z standard errors, on the headline seed and on the pooled estimate."""
    rs, se_bp = m["coupon_rounding_stability"], m["mc"]["coupon_stderr_bp"]
    z, thr = rs["z_to_nearest_boundary"], ROUNDING_RESOLVED_Z
    margin = f"{100 * (1.0 - m['target_price']):g}%"
    text = (
        f"Quoted coupon = solved coupon rounded down to the nearest {QUOTE_STEP_BP:g} bp, so that the margin to par is at least {margin} in the model. The solved coupon sits {rs['distance_above_quoted_bp']:.2f} bp above the quoted one and "
        f"{rs['distance_below_next_grid_point_bp']:.2f} bp below the next grid point with a standard error of {se_bp:.2f} bp ({z:.2f} standard errors to the nearest boundary): "
        + (
            f"the rounding is resolved at the {thr:g}-standard-error threshold on the headline seed"
            if z >= thr
            else f"the rounding is not resolved at the {thr:g}-standard-error threshold on the headline seed (another seed could print another coupon)"
        )
    )
    pooled = (m.get("timestep_check") or {}).get("pooled_coupon_solved_headline_grid") or {}
    prs = pooled.get("rounding_stability") or {}
    if prs and pooled.get("coupon_quoted") is not None:
        zp, q = prs["z_to_nearest_boundary"], pooled["coupon_quoted"]
        text += (
            f"; pooled over the {pooled['n_estimates']} independent estimates of timestep_check on the same {m['mc']['steps_per_year']}-step grid it is {100 * pooled['value']:.4f}% "
            f"+- {1e4 * pooled['stderr']:.2f} bp, {zp:.2f} standard errors from the nearest boundary ({'resolved' if zp >= thr else 'not resolved'} at {thr:g}), and prints "
            + (f"the same {100 * q:.2f}%" if q == m["coupon_quoted"] else f"{100 * q:.2f}%, NOT the quoted {100 * m['coupon_quoted']:.2f}%")
        )
    return text + (
        f". The log-Euler time-step bias of the grid is outside these standard errors (validation.json: timestep_convergence), and the margin of at least {margin} "
        "holds within the standard error of price_at_quoted, not with certainty."
    )


def mc_assumption(mc: dict) -> str:
    """Monte Carlo clause: path count, and whether the adaptive rule raised or capped it."""
    text = (
        f"Monte Carlo: {mc['n_paths']:,} paths ({mc['n_paths'] // 2:,} antithetic pairs), seed {mc['seed']}, one set of paths for the solve, the quoted price, the decomposition, the price-versus-coupon curve and the funding spreads. "
        "Standard errors use the antithetic pairs; the coupon standard error is the delta-method one of price_note (the two legs are estimated on the same paths)."
    )
    if mc.get("paths_escalated"):
        attempts = "; ".join(f"{e['n_paths']:,} paths, {e['coupon_stderr_bp']:.2f} bp" for e in mc["escalation"])
        text += (
            f" The path count was raised from the {mc['n_paths_requested']:,} requested because the coupon standard error exceeded the {mc['stderr_target_bp']:g} bp target "
            f"(mc.escalation: {attempts})."
        )
    if mc.get("stderr_target_met") is False:
        text += (
            f" The coupon standard error, {mc['coupon_stderr_bp']:.2f} bp, is ABOVE the {mc['stderr_target_bp']:g} bp target"
            + (f" at the {mc['max_paths']:,}-path cap" if mc.get("max_paths") is not None else "")
            + ": the file is published with stderr_target_met false; quote the coupon with its standard error."
        )
    return text


def issuer_assumption(m: dict) -> str:
    """Issuer-economics clause: which curves were available and what they stand for."""
    ie = m["issuer_economics"]
    missing = [c["curve"] for c in ie["discount_curve_choice"] if not c["available"]]
    text = (
        "Issuer economics: the funding-spread rows are re-discounted on the same paths (no new simulation), so every difference carries a paired standard error; the risk-free value of the note issued at the "
        "coupon solved for a spread is its value on the parity-implied curve, the risk-free proxy of this project, and the investor credit premium is that value minus the target. "
        "The ECB AAA and all-issuers curves are euro-area government curves, sovereign proxies for a risk-free curve and not a bank funding curve; the ESTR is an overnight anchor, there being no free ESTR term curve; "
        "curve spreads are read on the valuation date only."
    )
    if missing:
        text += f" Not available on this valuation date: {', '.join(missing)} (null, with the reason in discount_curve_choice and curve_spreads)."
    return text


def schedule_assumption(m: dict) -> str:
    """Term-sheet data clause: calendar, convention, payment lag and level rounding."""
    sch, lv = m["observation_schedule"], m["levels_in_index_points"]
    return (
        f"Term-sheet data: observation dates are the calendar anniversaries of the strike date ({sch['strike_date']}) moved to the following TARGET business day (weekends and the TARGET closing days of the data layer; "
        f"not the exchange calendar of the index); the model keeps t = k years exactly and pays on the observation date, so the payment lag is {sch['payment_lag_business_days']} business days here "
        f"(a real term sheet pays a few days later, not modelled). Barrier levels are the percentages of the strike-date close ({lv['spot']['points']:.2f} index points) rounded to the {lv['rounding']}; the model prices the percentages."
    )


def flat_vol_assumption(m: dict) -> str:
    """The implied-flat-vol clause; the bracket rule is added only when the sweep range did not bracket the coupon (bracket_widening)."""
    text = (
        "Implied flat vol of the note: Brent root of coupon_BS(sigma) = coupon_LV with the same seed for every sigma (common random numbers); its standard error is "
        "sqrt(se_LV^2 + se_BS^2) divided by the local slope of the Black-Scholes coupon in sigma."
    )
    star = ((m.get("flat_bs") or {}).get("implied_flat_vol_of_note")) or {}
    w = star.get("bracket_widening")
    if not w:
        return text
    lo, hi = w["hard_range"]
    text += (
        f" The sweep range [{w['sweep_range'][0]:g}, {w['sweep_range'][1]:g}] did not bracket the local-vol coupon: the bracket was widened geometrically "
        f"(factor {w['factor']:g} per step) within the hard range [{lo:g}, {hi:g}], a choice, not market data"
    )
    if star.get("flat_sigma") is None:
        return text + "; no flat vol of that range reproduces the coupon, so implied_flat_vol_of_note is null with its reason (unavailable_reason)."
    return text + f", and the root lies in [{w['bracket'][0]:g}, {w['bracket'][1]:g}]."


def machine_description() -> str:
    """The machine this run is timed on, for the timing clause: the CPU brand with its article on macOS ("an Apple M4"), else the OS
    and architecture, with the model name of /proc/cpuinfo when there is one. sysctl is called by its absolute path because the
    PATH of the launchd job has no /usr/sbin."""
    system, arch = platform.system() or "unidentified", platform.machine() or "unknown-architecture"
    if system == "Darwin":
        try:
            brand = subprocess.run([SYSCTL, "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            brand = ""
        if brand:
            return f"{'an' if brand[0].lower() in 'aeiou' else 'a'} {brand}"
    model = None
    if system == "Linux":
        try:
            lines = CPUINFO.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            lines = []
        names = [line.split(":", 1)[1].strip() for line in lines if line.startswith("model name") and ":" in line]
        model = names[0] if names and names[0] else None
    return f"a {system} {arch} machine" + (f" ({model})" if model else "")


def build_assumptions(m: dict, hist: dict) -> list[str]:
    mc, dec = m["mc"], m["decomposition"]["maturity"]
    x_low = dec.get("lowest_fitted_strike_over_initial_level")
    x_low_text = f", {100 * x_low:.1f}% of the initial level" if x_low is not None else ""
    spec = m["spec"]
    barrier, horizon = spec["protection_barrier"], spec["maturity_years"]
    if x_low is None:
        anchor = "Whether the protection barrier lies inside the fitted strikes is not recorded in this file."
    elif x_low < barrier:
        anchor = (
            f"The probability of a capital loss and the expected loss given loss are anchored by the fitted {horizon:g}y options: the {100 * barrier:g}% protection barrier lies above that strike, "
            "so the put and the digital at the barrier fix the probability of ending below it and the mean terminal level below it; the two figures also depend on the local-vol dynamics "
            "through the survival to maturity, and the extrapolation reaches them only through that path effect (second order)."
        )
    else:
        anchor = (
            f"The {100 * barrier:g}% protection barrier lies at or below that strike, so the probability of a capital loss and the expected loss given loss themselves rest on the extrapolated wing."
        )
    out = [
        "Model: Dupire local volatility from the fitted svi_theta implied surface on Eurex OESX settlement prices of the valuation date (treated as mid prices, see calibration.json), "
        f"simulated by log-Euler with {mc['steps_per_year']} steps per year; discounting and forwards on the parity-implied curves (not an OIS curve), funding spread 0 in the base case.",
        "Reference note: BASE_SPEC. Five years, annual observations, autocall trigger 100% from year 1, conditional coupon with memory, European protection barrier 60% at maturity. "
        "The 80% coupon barrier is a design choice (a conditional memory coupon needs a level and the product definition does not fix one). Cash flows are paid on the observation dates, no payment lag; "
        "no issuer default beyond the optional funding spread, no fees, no bid-offer, no tax.",
        f"The note is issued at par; the {100 * m['target_price']:g}% target is the model value at issue that the coupon is solved for (a {100 * (1.0 - m['target_price']):g}% issuer margin to par, "
        "distribution included), a design choice, not a market quote. The issuer margin at the quoted coupon is 1 - price_at_quoted.",
        rounding_assumption(m),
        mc_assumption(mc),
        timestep_assumption(m),
        "Flat Black-Scholes uses the same forward curve, the same discount factors and the same seed. The Black-Scholes sampler and the local-vol simulator draw their normals differently, "
        "so the two sets of paths are independent samples and the standard errors of differences between the two models add in quadrature. The flat vol is the implied vol at strike = forward "
        "read from the fitted surface at the maturity named in the key (5y or 1y).",
        flat_vol_assumption(m),
        "Attribution of the local-vol versus flat-vol coupon difference: exact algebraic identity c = (target - R) / B with R = D - S (D = PV of par paid at the end date, S = PV of the principal not repaid, "
        "the put as borne by the client). The standard errors of the put and timing terms ignore the second-order noise of the annuity in the denominator.",
        "The static view (zero-coupon bond plus coupon digitals minus a down-and-in put) is exact for the note held to maturity WITHOUT memory; with memory the catch-up of missed coupons is a "
        "path-dependent leg that no strip of European digitals replicates (its value is validation.json: static_replication.local_vol.memory), and the numeric check against Black-Scholes "
        "closed forms (no autocall, no memory) lives in the validation section. pv_di_put_if_never_called is the put leg on all paths, pv_principal_shortfall the same leg on the paths that survive to maturity.",
        f"Wing of the surface: the lowest strike of the {horizon:g}y expiry kept in the fit sits at k = ln(K/F) = {dec['lowest_quoted_log_moneyness']:.3f}{x_low_text} (calibration.json: quote_filter drops the "
        f"lower Eurex settlements), so below it the surface and the local vol are extrapolated, not unquoted: {100 * dec['p_terminal_below_lowest_quoted_strike']['value']:.1f}% of all paths end there "
        f"(terminal_distribution_vs_surface shows that the paths follow the extrapolated surface, to within {100 * m['terminal_distribution_vs_surface']['max_relative_difference']:.1f}% relative on the tail probabilities). "
        + anchor
        + " What the extrapolation does set is the split of the "
        "loss mass below that strike: the low quantiles of the final performance, the shares of loss paths ending below 10% or 30% of the initial level (sensitivity.json: tail_diagnostics) "
        "and floor-type payoffs (sensitivity.json: capped_loss_diagnostic). Set against the backtest's historical loss given loss these figures are a reading of Q against P "
        "(risk-neutral model against one realised history), not a test of the model.",
        f"Quantiles of the final performance: standard errors from {N_QUANTILE_BLOCKS} independent blocks of antithetic pairs (dispersion of the block quantiles divided by sqrt({N_QUANTILE_BLOCKS})).",
        "Greeks: central finite differences on common random numbers (same seed, number of paths and batch size), "
        f"{REFERENCE_MC['n_paths']:,} paths, bumps spot +-{100 * DEFAULT_BUMPS['spot']:g}% (strike kept at the original fixing), vol +-{100 * DEFAULT_BUMPS['vol']:g} vol point on every quoted implied vol with a refit of the surface "
        f"(ridge-regularised, slightly different fit from the base surface, see calibration.json), rate +-{1e4 * DEFAULT_BUMPS['rate']:g} bp on the continuously compounded zero rate (DF exp(-dT), F exp(+dT)), "
        f"dividend yield +-{1e4 * DEFAULT_BUMPS['div']:g} bp (F exp(-dT)). Sign convention: positive means the note gains when the risk factor rises. EUR amounts scale the per-unit figures linearly to a EUR {NOTIONAL_EUR:,.0f} notional.",
        "Rates and dividends are bumped with the surface sticky in moneyness by default (the smile moves with the forward) and sticky in strike (the quotes keep their strikes and vols, the surface is refitted) for the comparison.",
        f"Funding spread: continuously compounded, added to the discounting only, {', '.join(f'{1e4 * s:g}' for s in FUNDING_SPREADS)} bp, same paths for every spread; the standard error of a difference to the zero-spread coupon is paired.",
        f"The historical shares come from the SX5E backtest ({hist['n_launches']} launches, about {hist['effective_independent_windows']:.1f} independent windows): real-world outcomes of one history, "
        "not risk-neutral probabilities; the comparison shows orders of magnitude, not a test of the model.",
        f"Timings are wall-clock on {machine_description()} shared with other processes: indicative, and they vary from run to run.",
        issuer_assumption(m),
        schedule_assumption(m),
    ]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-paths", type=int, default=HEADLINE_MC["n_paths"], help="paths of the first attempt of the headline solve (default 4,000,000)")
    parser.add_argument(
        "--max-paths",
        type=int,
        default=MAX_HEADLINE_PATHS,
        help=f"cap of the adaptive path count (default {MAX_HEADLINE_PATHS:,}): the solve is repeated on the same seed with more paths while the coupon standard error exceeds its target; 0 keeps --n-paths",
    )
    parser.add_argument(
        "--steps-per-year",
        type=int,
        default=HEADLINE_MC["steps_per_year"],
        help=f"Euler steps per year of the headline solve (default {HEADLINE_MC['steps_per_year']}, autocall.analysis.pricing.HEADLINE_MC; {REFERENCE_MC['steps_per_year']} reproduces config.REFERENCE_MC)",
    )
    parser.add_argument("--skip-greeks", action="store_true", help="development only: leave the greeks block empty")
    args = parser.parse_args()

    t_start = time.perf_counter()
    market = load_market()
    mc = {**HEADLINE_MC, "n_paths": args.n_paths, "steps_per_year": args.steps_per_year}
    max_paths = args.max_paths if args.max_paths > 0 else None
    rates = load_reference_rates(market.valuation_date)
    run = run_pricing(market, BASE_SPEC, mc, REFERENCE_MC, include_greeks=not args.skip_greeks, log=lambda s: print(s, flush=True), max_paths=max_paths, reference_rates=rates)
    m = run.metrics
    if not m["mc"]["stderr_target_met"]:  # published with the flag rather than failing the refresh
        print(f"WARNING: coupon standard error {m['mc']['coupon_stderr_bp']:.2f} bp above the {m['mc']['stderr_target_bp']:g} bp target on {m['mc']['n_paths']:,} paths", flush=True)

    hist = history_comparison()
    m["history_comparison"] = hist
    m["figures"] = [
        fig_end_distribution(run, hist, "pricing_end_distribution.png"),
        fig_terminal_perf(run, m, BASE_SPEC.protection_barrier, "pricing_terminal_perf.png"),
        fig_price_vs_coupon(run, m, "pricing_price_vs_coupon.png"),
        fig_skew_effect(m, "pricing_skew_effect.png"),
        fig_issuer_waterfall(m, "pricing_issuer_waterfall.png"),
    ]
    m["assumptions"] = build_assumptions(m, hist)
    m["generated_by"] = "scripts/run_pricing.py"
    m["script_runtime_seconds"] = time.perf_counter() - t_start
    path = save_metrics("pricing", m)

    d = m["decomposition"]
    print(f"coupon solved {100 * m['coupon_solved']:.4f}% +- {1e4 * m['coupon_solved_stderr']:.2f} bp; quoted {100 * m['coupon_quoted']:.2f}%")
    print(f"price at quoted {100 * m['price_at_quoted']:.4f}% +- {100 * m['price_at_quoted_stderr']:.4f}%; margin {100 * m['issuer_margin_at_quoted']['value']:.3f}%")
    print(f"expected life {d['expected_life_years']['value']:.3f} y; p(loss) {100 * d['maturity']['p_capital_loss']['value']:.2f}%")
    for r in m["issuer_economics"]["rows"]:
        print(f"funding spread {r['spread_bp']:g} bp: coupon {100 * r['coupon_solved']['value']:.4f}%, risk-free value {100 * r['risk_free_value_at_coupon']['value']:.3f}% +- {100 * r['risk_free_value_at_coupon']['stderr']:.3f}%")
    for c in m["issuer_economics"]["discount_curve_choice"]:
        print(f"discount curve {c['curve']}: " + (f"{c['minus_base_bp']['value']:+.1f} +- {c['minus_base_bp']['stderr']:.1f} bp vs parity" if c["available"] else f"not available ({c['reason']})"))
    print(f"wrote {path} in {m['script_runtime_seconds']:.0f} s")


if __name__ == "__main__":
    main()
