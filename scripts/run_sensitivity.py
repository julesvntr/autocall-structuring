"""Coupon sensitivity table of the reference note.

Usage: uv run python scripts/run_sensitivity.py

Each row is the annual coupon that gives a variant of the reference note the target model value at issue
(config.TARGET_PRICE) on the calibrated market under local vol, with lifetime and loss statistics. All rows use
REFERENCE_MC with one seed (common random numbers).
Reads the processed market snapshot, data/processed/sx5e_history.csv and basket_closes.csv. Writes
results/tables/sensitivity.csv, results/metrics/sensitivity.json and results/figures/sensitivity_*.png.
"""

from __future__ import annotations

import json
import re
import time

import numpy as np
import pandas as pd
from scipy.special import ndtr

from autocall.analysis import sensitivity as sens
from autocall.analysis.config import BASE_SPEC, BASKET, REFERENCE_MC, TARGET_PRICE
from autocall.analysis.pricing import block_quantiles, lowest_quoted_moneyness
from autocall.analysis.pricer import atm_forward_vol, discount_factors, simulate_perf
from autocall.backtest.history import BASKET_PROCESSED_FILE, load_basket_history, load_sx5e_history
from autocall.market import load_market
from autocall.mc import DEFAULT_BATCH_SIZE, simulate_bs_basket
from autocall.product import cashflow_components, mc_estimate
from autocall.plotting import GREY, INDIGO, INK, ONE_COL, PATCH, ROSE, TWO_COL, label_lines, plt, save
from autocall.results import METRICS, RESULTS, save_metrics

SCRIPT = "scripts/run_sensitivity.py"
TABLE_PATH = RESULTS / "tables" / "sensitivity.csv"
HORIZON = float(BASE_SPEC.maturity_years)
FIGURE_NAMES = ["sensitivity_barriers.png", "sensitivity_correlation.png", "sensitivity_tornado.png", "sensitivity_frequency_maturity.png"]

SE_BARS = 2.0
NOTE = 7.0  # font size of the annotations
MINUS = "\u2212"


def build_inputs(market):
    """Realised statistics, flat rate and dividend yield, and the list of rows.

    Closes dated after the valuation date are dropped first, so a replay on an earlier date reads no later row.
    """
    vd = pd.Timestamp(market.valuation_date)
    basket, basket_calendar = load_basket_history(list(BASKET))
    basket = sens.cut_at(basket, vd)
    sx5e = sens.cut_at(load_sx5e_history(), vd)
    full_start = basket.index[0]  # first common close of the basket: returns are dated after it
    stats = {
        "stocks_5y": sens.realised_stats(basket, sens.window_start(basket.index[-1], 5), until=vd),
        "stocks_full": sens.realised_stats(basket, until=vd),
        "index_5y": sens.realised_stats(sx5e, sens.window_start(sx5e.index[-1], 5), until=vd),
        "index_full": sens.realised_stats(sx5e, full_start, until=vd),
    }
    rate, div = sens.flat_rate_and_dividend(market, HORIZON)
    implied_atm = atm_forward_vol(market, HORIZON)
    variants = sens.build_index_variants(BASE_SPEC) + sens.build_basket_variants(
        BASE_SPEC, "SX5E", stats["stocks_5y"], stats["stocks_full"], stats["index_5y"], stats["index_full"], rate, div, implied_atm
    )
    return variants, stats, rate, div, implied_atm, basket_calendar


def by_family(run: sens.SensitivityRun, family: str) -> list[sens.RowResult]:
    return [r for r in run.rows if r.variant.family == family]


def signed(x: float, fmt: str) -> str:
    return format(x, fmt).replace("-", MINUS)


def mark_base(ax, x: float, y: float, err: float = 0.0) -> None:
    """Ring the base point and write "base" under it, below the end of its error bar (err, half-width in data units)."""
    ax.plot([x], [y], marker="o", markersize=6, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=0.6, linestyle="none", zorder=5)
    ax.annotate("base", (x, y - err), xytext=(0, -5), textcoords="offset points", ha="center", va="top", fontsize=NOTE, color=INK, bbox=PATCH)


def scan_panel(ax, rows, xs, color, base_x, xlabel) -> None:
    y = np.array([100 * r.coupon for r in rows])
    err = np.array([SE_BARS * 100 * r.stats["coupon_se"] for r in rows])
    ax.errorbar(xs, y, yerr=err, color=color, marker="o", elinewidth=0.5)
    if base_x is not None:
        i = list(xs).index(base_x)
        mark_base(ax, xs[i], y[i], err[i])
    ax.set_xticks(xs, [f"{x:g}" for x in xs])
    ax.minorticks_off()
    ax.set_xlabel(xlabel)


def fig_barriers(run: sens.SensitivityRun, name: str) -> None:
    """Coupon against the protection barrier and the coupon barrier, on a common y-axis."""
    prot = by_family(run, "protection_barrier")
    cpn = by_family(run, "coupon_barrier")
    fig, axes = plt.subplots(1, 2, figsize=TWO_COL, sharey=True, layout="constrained")
    xs = [100 * r.variant.value for r in prot]
    scan_panel(axes[0], prot, xs, INDIGO, 100 * BASE_SPEC.protection_barrier, "Protection barrier (%)")
    top = axes[0].secondary_xaxis("top")
    top.set_xticks(xs, [f"{100 * r.stats['p_loss']:.1f}" for r in prot])
    top.minorticks_off()
    top.set_xlabel("P(capital loss) (%)")
    axes[0].tick_params(which="both", top=False)
    xs = [100 * r.variant.value for r in cpn]
    scan_panel(axes[1], cpn, xs, INDIGO, 100 * BASE_SPEC.coupon_barrier, "Coupon barrier (%)")
    axes[0].set_ylabel("Coupon (% p.a.)")
    save(fig, name)


def fig_correlation(run: sens.SensitivityRun, stats: dict, name: str) -> None:
    rows = by_family(run, "worst_of_correlation")
    rho = np.array([r.variant.value for r in rows], dtype=float)
    y = np.array([100 * r.coupon for r in rows])
    se = np.array([100 * r.stats["coupon_se"] for r in rows])
    single = run.by_id["single_index_realised|window|last_5y"]
    fig, ax = plt.subplots(figsize=ONE_COL, layout="constrained")
    ax.fill_between(rho, y - SE_BARS * se, y + SE_BARS * se, color=INDIGO, alpha=0.25, linewidth=0)
    ax.plot(rho, y, color=INDIGO, marker="o")
    s_c, s_se = 100 * single.coupon, 100 * single.stats["coupon_se"]
    ax.axhspan(s_c - SE_BARS * s_se, s_c + SE_BARS * s_se, color=ROSE, alpha=0.25, linewidth=0)
    ax.axhline(s_c, color=ROSE)
    b_c = 100 * run.base.coupon
    ax.axhline(b_c, color=INK, linewidth=0.8, linestyle="--")
    lo, hi = min(y.min(), b_c, s_c), max(y.max(), b_c, s_c)
    ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.06 * (hi - lo))
    ax.set_xlim(-0.03, 1.03)
    up, down = (b_c, s_c) if b_c >= s_c else (s_c, b_c)
    for level, text, colour in ((b_c, "SX5E, local vol (base)", INK), (s_c, f"SX5E, flat {100 * stats['index_5y'].vols[0]:.1f}% vol", ROSE)):
        ax.annotate(text, (1.0, level), xytext=(0, 2 if level == up else -2), textcoords="offset points", ha="right", va="bottom" if level == up else "top", fontsize=NOTE, color=colour, bbox=PATCH)
    for name_, key in (("last 5y", "stocks_5y"), ("2000-2026", "stocks_full")):
        r_hat = stats[key].mean_pairwise_corr
        ax.axvline(r_hat, color=GREY, linewidth=0.6, linestyle=":")
        ax.text(r_hat + 0.012, up + 0.1 * (hi - lo), f"realised\n{name_}: {r_hat:.2f}", fontsize=NOTE, color=GREY, ha="left", va="bottom", bbox=PATCH)
    ax.annotate("worst-of, 3 stocks", (0.7, np.interp(0.7, rho, y)), xytext=(4, 4), textcoords="offset points", ha="left", va="bottom", fontsize=NOTE, color=INDIGO, bbox=PATCH)
    ax.set_xlabel(r"Pairwise correlation $\rho$")
    ax.set_ylabel("Coupon (% p.a.)")
    save(fig, name)


def fig_tornado(run: sens.SensitivityRun, name: str) -> list[sens.RowResult]:
    rows = sorted((r for r in run.rows if r.variant.in_tornado), key=lambda r: abs(r.delta_vs_base_bp))
    d = np.array([r.delta_vs_base_bp for r in rows])
    se = np.array([r.delta_vs_base_se_bp for r in rows])
    n = len(rows)
    fig, ax = plt.subplots(figsize=(6.0, 0.14 * n + 0.6), layout="constrained")
    y = np.arange(n)
    ax.barh(y, d, height=0.7, color=INDIGO, zorder=2)
    ax.errorbar(d, y, xerr=SE_BARS * se, fmt="none", ecolor=INK, elinewidth=0.5, capsize=1.0, zorder=3)
    span = np.abs(d).max()
    for yi, di, sei in zip(y, d, se):
        off = SE_BARS * sei + 0.015 * span
        ax.text(di + (off if di >= 0 else -off), yi, signed(di, "+.0f" if abs(di) >= 10 else "+.1f"), va="center", ha="left" if di >= 0 else "right", fontsize=6.5, color=INK)
    ax.set_yticks(y, [re.sub(r"-(?=\d)", MINUS, r.variant.label) for r in rows], fontsize=7)  # "-5 vol pts" in the table, a true minus here
    ax.axvline(0, color=INK, linewidth=0.6, zorder=1)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(-1.15 * span, 1.15 * span)
    ax.set_xlabel(f"Coupon change vs base {100 * run.base.coupon:.2f}% (bp)")
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", which="both", length=0)
    ax.yaxis.set_minor_locator(plt.NullLocator())
    save(fig, name)
    return rows[::-1]


def fig_frequency_maturity(run: sens.SensitivityRun, name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=TWO_COL, sharey=True, layout="constrained")
    ax = axes[0]
    names = {1: "annual", 2: "semi-annual", 4: "quarterly"}
    first_year = by_family(run, "observation_frequency")
    early = by_family(run, "observation_frequency_early_call")
    pos = np.arange(len(first_year))
    for rows_, color, label in ((first_year, INDIGO, "first call at 1y"), ([first_year[0]] + early, ROSE, "callable from start")):
        y = np.array([100 * r.coupon for r in rows_])
        e = np.array([SE_BARS * 100 * r.stats["coupon_se"] for r in rows_])
        ax.errorbar(pos, y, yerr=e, fmt="none", ecolor=color, elinewidth=0.5)
        ax.plot(pos, y, color=color, marker="o", label=label)
    mark_base(ax, pos[0], 100 * first_year[0].coupon, SE_BARS * 100 * first_year[0].stats["coupon_se"])
    ax.set_xticks(pos, [names[r.variant.value] for r in first_year])
    ax.minorticks_off()
    ax.set_xlim(-0.3, len(pos) - 0.1)
    ax.set_xlabel("Observation frequency")
    ax.set_ylabel("Coupon (% p.a.)")
    label_lines(ax, pad=5.0, fontsize=NOTE)

    mat = by_family(run, "maturity")
    scan_panel(axes[1], mat, [r.variant.value for r in mat], INDIGO, BASE_SPEC.maturity_years, "Maturity (years)")
    save(fig, name)


def py(obj):
    if isinstance(obj, dict):
        return {str(k): py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [py(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return py(obj.tolist())
    if isinstance(obj, np.generic):
        return py(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def spec_dict(spec) -> dict:
    return {
        "maturity_years": spec.maturity_years,
        "obs_per_year": spec.obs_per_year,
        "autocall_trigger": spec.autocall_trigger,
        "trigger_step_down": spec.trigger_step_down,
        "first_call_obs": spec.first_call_obs,
        "coupon_barrier": spec.coupon_barrier,
        "memory": spec.memory,
        "protection_barrier": spec.protection_barrier,
        "triggers": [None if not np.isfinite(t) else float(t) for t in spec.triggers()],
    }


def row_json(r: sens.RowResult, mc: dict) -> dict:
    v, s = r.variant, r.stats
    out = {
        "id": v.row_id,
        "variant": v.family,
        "parameter": v.parameter,
        "value": v.value,
        "label": v.label,
        "model": v.model,
        "spec": spec_dict(v.spec),
        "shocks": {"vol_shift": v.vol_shift, "rate_shift": v.rate_shift, "div_shift": v.div_shift, "funding_spread": v.funding_spread},
        "n_paths": int(mc["n_paths"]),
        "seed": int(mc["seed"]),
        "steps_per_year": int(mc["steps_per_year"]) if v.model in (sens.LOCAL_VOL,) else None,
        "delta_vs_base_bp": r.delta_vs_base_bp,
        "delta_vs_base_paired_se_bp": r.delta_vs_base_se_bp,
        "decomposition_vs_base": {k: {"difference": d, "paired_se": se} for k, (d, se) in r.decomposition_vs_base.items()},
        "reference": v.reference,
        "delta_vs_reference_bp": r.delta_vs_reference_bp,
        "delta_vs_reference_paired_se_bp": r.delta_vs_reference_se_bp,
        "in_tornado": v.in_tornado,
        **s,
    }
    if v.basket is not None:
        out["basket"] = v.basket.to_dict()
    return out


def reference_grid_label(mc: dict = REFERENCE_MC) -> dict:
    """Grid label of a diagnostic block: REFERENCE_MC, which is not the headline grid of pricing.json."""
    return {
        "grid": "reference",
        "model": "local_vol",
        "n_paths": int(mc["n_paths"]),
        "steps_per_year": int(mc["steps_per_year"]),
        "seed": int(mc["seed"]),
        "antithetic": bool(mc["antithetic"]),
        "note": f"REFERENCE_MC grid ({int(mc['n_paths']):,} paths, {int(mc['steps_per_year'])} steps per year), not the headline grid of pricing.json: compare with pricing.json numbers only within both standard errors and the time-step bias of the grid",
    }


def share_of_loss_paths(event: np.ndarray, loss: np.ndarray, antithetic: bool) -> tuple[float, float]:
    """P(event | loss) as the ratio estimator mean(event & loss) / mean(loss), with its delta-method standard error."""
    num = (event & loss).astype(float)
    den = loss.astype(float)
    share = mc_estimate(num, antithetic)[0] / max(den.mean(), 1e-12)
    influence = (num - share * den) / max(den.mean(), 1e-12)
    return float(share), float(mc_estimate(influence, antithetic)[1])


def tail_diagnostics(market) -> dict:
    """Base-case loss paths and the check that the simulated left tail is the fitted surface's own."""
    perf = simulate_perf(market, BASE_SPEC, "local_vol", mc=REFERENCE_MC)
    cf = cashflow_components(perf, BASE_SPEC)
    last = BASE_SPEC.n_obs - 1
    final = perf[:, last]
    loss = (cf.end_obs == last) & (cf.redemption[:, last] < 1.0)
    anti = REFERENCE_MC["antithetic"]
    y_final = final * market.spot / float(market.fwd(HORIZON))
    grid = []
    for x in (0.6, 0.4, 0.2, 0.1, 0.05, 0.02):
        p_mc, p_se = mc_estimate((y_final < x).astype(float), anti)
        grid.append({"x_over_forward": x, "mc": p_mc, "mc_se": p_se, "surface": sens.surface_tail_probability(market, x, HORIZON), "implied_vol": float(np.asarray(market.surface.implied_vol(np.array([np.log(x)]), HORIZON))[0])})
    share_10, share_10_se = share_of_loss_paths(final < 0.10, loss, anti)
    share_30, share_30_se = share_of_loss_paths(final < 0.30, loss, anti)
    median, median_se = block_quantiles(final, loss, (0.5,), anti)
    out = {
        "mc": reference_grid_label(),
        "horizon_years": HORIZON,
        "tail_probability_vs_surface": grid,
        "loss_paths_share_below_10pct_of_initial": share_10,
        "loss_paths_share_below_10pct_of_initial_se": share_10_se,
        "loss_paths_share_below_30pct_of_initial": share_30,
        "loss_paths_share_below_30pct_of_initial_se": share_30_se,
        "loss_paths_median_final_perf": float(np.median(final[loss])),
        "loss_paths_median_final_perf_se": float(median_se[0]),
        "loss_paths_median_final_perf_se_method": "dispersion of the median over independent blocks of antithetic pairs (autocall.analysis.pricing.block_quantiles)",
    }
    assert abs(float(median[0]) - out["loss_paths_median_final_perf"]) < 1e-12
    return out


LOSS_CAP_FLOOR = 0.20  # performance floor of the capped-loss diagnostic (loss capped at 80% of notional)


def capped_loss_diagnostic(market) -> dict:
    """Coupon of the base note if the final performance were floored at 20%, to see how much of it rests on the deepest losses.

    The floor sits below every barrier, so only the maturity redemption of loss paths changes.
    """
    anti = REFERENCE_MC["antithetic"]
    perf = simulate_perf(market, BASE_SPEC, "local_vol", mc=REFERENCE_MC)
    df = discount_factors(market, BASE_SPEC)
    base_stats, base_paths = sens.note_statistics(perf, BASE_SPEC, df, anti)
    cap_stats, cap_paths = sens.note_statistics(np.maximum(perf, LOSS_CAP_FLOOR), BASE_SPEC, df, anti)
    return {
        "mc": reference_grid_label(),
        "performance_floor": LOSS_CAP_FLOOR,
        "coupon_uncapped": base_stats["coupon"],
        "coupon_capped": cap_stats["coupon"],
        "difference_bp": (cap_stats["coupon"] - base_stats["coupon"]) * 1e4,
        "difference_paired_se_bp": sens.paired_se(cap_paths.influence, base_paths.influence, anti) * 1e4,
        "el_given_loss_capped": cap_stats["el_given_loss"],
        "el_given_loss_uncapped": base_stats["el_given_loss"],
    }


def left_tail_assumption(market) -> str:
    """Left-tail caveat from the lowest strike of the 5y expiry kept in the fit, compared with the protection barrier."""
    k_low = lowest_quoted_moneyness(market, HORIZON)
    f_t = float(market.fwd(HORIZON))
    low_over_initial = f_t * float(np.exp(k_low)) / float(market.spot)
    barrier = float(BASE_SPEC.protection_barrier)
    anchored = barrier > low_over_initial
    return (
        f"Left-tail caveat: below the lowest strike of the {HORIZON:g}y expiry kept in the fit ({100 * np.exp(k_low):.1f}% of its forward, {100 * low_over_initial:.1f}% of the initial level; "
        "the calibration's quote filter, calibration.json: quote_filter, drops lower settlements) the surface is extrapolated, not fitted. "
        + (
            f"The protection barrier ({100 * barrier:.0f}% of the initial level) lies above that strike, so p_loss and el_given_loss are fixed to first order by the fitted put and digital "
            "at the barrier together with the probability of surviving to maturity; the extrapolated wing sets how the loss mass splits below the lowest fitted strike "
            "(tail_diagnostics shares and median, capped_loss_diagnostic), and moves p_loss and el_given_loss only through that second-order path effect. "
            if anchored
            else f"The protection barrier ({100 * barrier:.0f}% of the initial level) lies below that strike, so p_loss and el_given_loss themselves rest on the extrapolated wing. "
        )
        + "tail_diagnostics shows that the simulated tail probabilities equal the surface's own, so the tail is a property of the calibrated surface, not a simulation artefact."
    )


def basket_model_checks(stats: sens.RealisedStats, rate: float, div: float) -> dict:
    """Marginal laws of the simulated basket against the closed-form log-normal (mean and P(perf_T < 60%))."""
    mc = REFERENCE_MC
    obs = BASE_SPEC.obs_times()
    assets = simulate_bs_basket(stats.vols, stats.corr, rate, np.full(len(stats.names), div), obs, mc["n_paths"], mc["seed"], mc["antithetic"])
    out = {}
    for a, name in enumerate(stats.names):
        terminal = assets[a, :, -1]
        sig, T = float(stats.vols[a]), float(obs[-1])
        mean_mc, mean_se = mc_estimate(terminal, mc["antithetic"])
        p_mc, p_se = mc_estimate((terminal < BASE_SPEC.protection_barrier).astype(float), mc["antithetic"])
        p_exact = float(ndtr((np.log(BASE_SPEC.protection_barrier) - (rate - div - 0.5 * sig**2) * T) / (sig * np.sqrt(T))))
        out[name] = {
            "mean_terminal_mc": mean_mc,
            "mean_terminal_se": mean_se,
            "mean_terminal_exact": float(np.exp((rate - div) * T)),
            "p_below_protection_mc": p_mc,
            "p_below_protection_se": p_se,
            "p_below_protection_exact": p_exact,
        }
    return out


def drift_comparison(stats: sens.RealisedStats, rate: float, div: float) -> dict:
    """Realised annualised mean log return of each series against the log drift the Black-Scholes basket assumes."""
    return {
        n: {"realised_mean_log_return": float(m), "model_log_drift": float(rate - div - 0.5 * v**2)}
        for n, m, v in zip(stats.names, stats.mean_log_returns, stats.vols)
    }


def backtest_comparison(run: sens.SensitivityRun) -> dict | None:
    """Model probabilities against the historical frequencies of results/metrics/backtest.json (same terms; not like for like)."""
    path = METRICS / "backtest.json"
    if not path.exists():
        return None
    scen = json.loads(path.read_text())["scenarios"]
    pairs = [
        ("sx5e_base", "base|none|base"),
        ("worst_of_tte_mc_san", "worst_of|window|last_5y"),
        ("worst_of_tte_mc_san", "worst_of|window|full_sample"),
    ]
    out = []
    for key, rid in pairs:
        hist = scen[key]["coupon_independent"]
        m = run.by_id[rid].stats
        out.append(
            {
                "backtest_scenario": key,
                "model_row": rid,
                "historical": {
                    "called_at_first_callable_date": hist["called_at_first_callable_date"],
                    "p_called": hist["p_called"],
                    "p_matured_capital_loss": hist["p_matured_capital_loss"],
                    "expected_life_years": hist["expected_life_years"],
                    "loss_given_loss_mean": hist["loss_given_loss_mean"],
                },
                "model": {
                    "p_called_y1": m["p_called_y1"],
                    "p_called": m["p_called"],
                    "p_loss": m["p_loss"],
                    "expected_life": m["expected_life"],
                    "el_given_loss": m["el_given_loss"],
                },
            }
        )
    launches = scen["sx5e_base"].get("launches", {})
    n_eff, horizon = launches.get("effective_independent_windows"), launches.get("maturity_years")
    sample = (
        f"about {n_eff:.1f} independent {horizon:g}-year windows (backtest.json: scenarios.sx5e_base.launches.effective_independent_windows)"
        if n_eff is not None and horizon is not None
        else "a number of independent windows not recorded in backtest.json"
    )
    return {
        "note": f"Historical frequencies are real-world outcomes of one overlapping-window sample ({sample}, survivors only); the model rows are risk-neutral probabilities. They are shown side by side, not as a test of each other.",
        "effective_independent_windows": n_eff,
        "pairs": out,
    }


def explanations(run: sens.SensitivityRun) -> list[str]:
    """Plain-language readings of the measured numbers.

    At the base coupon c0 a change of terms is worth price_at_base_coupon = dA + c0 dB to the investor (dA: redemption leg,
    dB: coupon annuity); the re-solved coupon moves by -price_at_base_coupon / B_variant.
    """
    by, base = run.by_id, run.base
    c0 = base.coupon
    bs = base.stats

    def pieces(r: sens.RowResult) -> dict:
        d = r.decomposition_vs_base
        return {
            "par_and_put_bp": 1e4 * d["redemption"][0],  # dA = d pv_par - d put
            "pv_par_bp": 1e4 * d["pv_par"][0],
            "put_bp": 1e4 * d["put"][0],
            "coupons_bp": 1e4 * c0 * d["annuity"][0],  # c0 dB: coupon dates gained or lost, valued at the base coupon
            "value_bp": 1e4 * d["price_at_base_coupon"][0],
            "value_se_bp": 1e4 * d["price_at_base_coupon"][1],
            "implied_coupon_bp": -1e4 * d["price_at_base_coupon"][0] / r.stats["coupon_annuity"],
        }

    out = []
    for step in (0.05, 0.10):
        r = by[f"autocall_trigger|trigger_step_down_per_year|{step}"]
        p = pieces(r)
        out.append(
            f"Step-down {100 * step:g} pts/yr ({sens.trigger_path(r.variant.spec)}): coupon {r.delta_vs_base_bp:+.1f} bp (paired SE {r.delta_vs_base_se_bp:.1f}). "
            f"The lower triggers redeem the note at par in states where the index sits between the stepped trigger and 100%, so early redemption becomes more likely "
            f"({100 * r.stats['p_called']:.1f}% vs {100 * bs['p_called']:.1f}%), the expected life falls from {bs['expected_life']:.2f} to {r.stats['expected_life']:.2f} years and the capital-loss probability from "
            f"{100 * bs['p_loss']:.1f}% to {100 * r.stats['p_loss']:.1f}%. Valued at the base coupon {100 * c0:.3f}%, those extra redemptions are worth {p['par_and_put_bp']:+.1f} bp of notional to the investor "
            f"(par repaid earlier {p['pv_par_bp']:+.1f} bp, short down-and-in put cancelled more often {-p['put_bp']:+.1f} bp), while the coupon dates no longer paid are worth {p['coupons_bp']:+.1f} bp; "
            f"net {p['value_bp']:+.1f} bp (paired SE {p['value_se_bp']:.1f}): in those states the continuation value of the note is below par, so being called is a gain for the investor. "
            f"A feature worth {p['value_bp']:+.1f} bp at the old coupon is paid for with a lower coupon: {-p['value_bp']:+.1f} bp / annuity {r.stats['coupon_annuity']:.3f} = {p['implied_coupon_bp']:+.1f} bp, the move measured. "
            "The issuer's side reads the same way: it is long the put the investor is short, and the step-down cancels that put more often, which the issuer recovers through the lower coupon."
        )
    for lvl in (0.95, 1.05):
        r = by[f"autocall_trigger|trigger_level|{lvl}"]
        p = pieces(r)
        out.append(
            f"Flat trigger {100 * lvl:g}%: coupon {r.delta_vs_base_bp:+.1f} bp (paired SE {r.delta_vs_base_se_bp:.1f}); expected life {r.stats['expected_life']:.2f} years vs {bs['expected_life']:.2f}. "
            f"At the base coupon the change is worth {p['value_bp']:+.1f} bp of notional to the investor (par and put {p['par_and_put_bp']:+.1f} bp, coupon dates {p['coupons_bp']:+.1f} bp; paired SE {p['value_se_bp']:.1f}), "
            f"hence a coupon move of {p['implied_coupon_bp']:+.1f} bp ({r.delta_vs_base_bp / r.delta_vs_base_se_bp:+.1f} paired SE from zero). Around a 100% trigger the continuation value of the note "
            "at a call date is close to par, so the par-and-put leg and the coupon-dates leg largely offset: on the three levels measured the coupon is highest at the 100% trigger and lower on both sides."
        )
    r = by["first_call|first_call_year|2"]
    p = pieces(r)
    out.append(
        f"First call at year 2 (year 1 non-call, coupon still observed at year 1): coupon {r.delta_vs_base_bp:+.1f} bp (paired SE {r.delta_vs_base_se_bp:.1f}). "
        f"Keeping the {100 * bs['p_called_y1']:.1f}% of paths that are above the trigger at year 1 alive for another year adds coupon dates worth {p['coupons_bp']:+.1f} bp at the base coupon, "
        f"against {p['par_and_put_bp']:+.1f} bp from par repaid later and a larger put exposure (P(loss) {100 * bs['p_loss']:.1f}% to {100 * r.stats['p_loss']:.1f}%): net {p['value_bp']:+.1f} bp (paired SE {p['value_se_bp']:.1f}) to the investor, so the coupon falls."
    )
    return out


def headline_paths_relation(head_mc: dict, ref_mc: dict = REFERENCE_MC) -> str:
    """How the base-row paths (`ref_mc`) relate to the headline's (pricing.json mc): "nested", "shared_streams" or "independent".

    "nested": same seed, antithetic layout, batch size and grid, and no more paths; the engine spawns one stream per batch, so the
    base row's paths are the headline's first batches. "shared_streams": same seed otherwise. No batch_size: the engine default."""
    if head_mc.get("seed") != ref_mc.get("seed"):
        return "independent"
    same_layout = (
        bool(head_mc.get("antithetic")) == bool(ref_mc.get("antithetic"))
        and int(head_mc.get("batch_size", DEFAULT_BATCH_SIZE)) == int(ref_mc.get("batch_size", DEFAULT_BATCH_SIZE))
        and head_mc.get("steps_per_year") == ref_mc.get("steps_per_year")
    )
    return "nested" if same_layout and int(ref_mc["n_paths"]) <= int(head_mc.get("n_paths", 0)) else "shared_streams"


def headline_comparison(base: sens.RowResult, valuation_date: str) -> dict:
    """Base row (REFERENCE_MC) against the headline coupon of pricing.json; a pricing.json of another date is not compared.

    SE of the difference: sqrt(se_base^2 - se_headline^2) for nested paths (sub-sample minus full sample, approximate for
    coupons), else the quadrature sum, which overstates the noise when the seed is shared. On different Euler grids the
    difference also carries the time-step bias of validation.json's linear dt fit, slope x (dt_reference - dt_headline)."""
    pricing_path, validation_path = METRICS / "pricing.json", METRICS / "validation.json"
    if not pricing_path.exists():
        return {"headline": "pricing.json not found: not compared"}
    p = json.loads(pricing_path.read_text())
    if p.get("valuation_date") != valuation_date:
        return {"headline": f"pricing.json describes the market of {p.get('valuation_date')}, this table that of {valuation_date}: not compared"}
    try:
        head_c, head_se, head_mc = float(p["coupon_solved"]), float(p["coupon_solved_stderr"]), dict(p["mc"])
    except (KeyError, TypeError, ValueError) as exc:
        return {"headline": f"pricing.json without the expected keys ({exc!r}): not compared"}
    relation = headline_paths_relation(head_mc)
    se_b = float(base.stats["coupon_se"])
    d_bp = (base.coupon - head_c) * 1e4
    if relation == "nested":
        se_bp = float(np.sqrt(max(se_b**2 - head_se**2, 0.0))) * 1e4
        se_method = "nested paths: sqrt(se_base^2 - se_headline^2), the base sample being the first batches of the headline one"
    else:
        se_bp = float(np.hypot(se_b, head_se)) * 1e4
        se_method = (
            "independent paths (different seeds): standard errors in quadrature"
            if relation == "independent"
            else "same seed on other settings: the runs share random streams, so the quadrature sum overstates the noise and |z| is understated"
        )
    ref_steps, head_steps = int(REFERENCE_MC["steps_per_year"]), head_mc.get("steps_per_year")
    same_grid = head_steps == ref_steps
    paths_text = {
        "nested": "the base row's paths are the first batches of the headline's (same seed, antithetic layout, batch size and grid)",
        "shared_streams": "the two runs share random streams (same seed, other settings)",
        "independent": "the two runs draw independent paths (different seeds)",
    }[relation]
    reading = paths_text + (
        "; on the same grid both carry the same time-step bias, which cancels in the difference: the difference is Monte Carlo noise"
        if same_grid
        else "; on different grids the difference is Monte Carlo noise plus the time-step bias gap between the grids"
    )
    out = {
        "note": f"base row: {int(REFERENCE_MC['n_paths']):,} paths on {ref_steps} steps per year; headline: {int(head_mc.get('n_paths', 0)):,} paths on {head_steps} steps per year; {reading}",
        "reading": reading,
        "headline_coupon": head_c,
        "headline_coupon_se": head_se,
        "headline_mc": {k: head_mc.get(k) for k in ("n_paths", "steps_per_year", "seed")},
        "paths_relation": relation,
        "same_grid": bool(same_grid),
        "base_coupon": base.coupon,
        "base_coupon_se": se_b,
        "base_minus_headline_bp": d_bp,
        "base_minus_headline_se_bp": se_bp,
        "base_minus_headline_se_method": se_method,
        "z": d_bp / se_bp if se_bp > 0 else None,
    }
    if same_grid:
        out["timestep_bias"] = f"same grid ({ref_steps} steps per year): the time-step bias cancels in the difference, nothing to remove"
        return out
    if not validation_path.exists():
        out["timestep_bias"] = "validation.json not found: not compared"
        return out
    fit = json.loads(validation_path.read_text()).get("timestep_convergence", {}).get("dt_extrapolation", {}).get("coupon", {})
    slope, slope_se = fit.get("slope_per_unit_dt"), fit.get("slope_stderr")
    if slope is None or slope_se is None or not head_steps:
        out["timestep_bias"] = "validation.json without timestep_convergence.dt_extrapolation.coupon slope: not compared"
        return out
    gap_dt = 1.0 / ref_steps - 1.0 / float(head_steps)
    gap, gap_se = float(slope) * gap_dt * 1e4, abs(float(slope_se) * gap_dt) * 1e4
    resid, resid_se = d_bp - gap, float(np.hypot(se_bp, gap_se))
    out.update(
        timestep_bias_gap_bp=gap,
        timestep_bias_gap_se_bp=gap_se,
        timestep_bias_gap_method="validation.json timestep_convergence.dt_extrapolation.coupon: slope_per_unit_dt x (1/reference steps - 1/headline steps), linear weak error assumed",
        base_minus_headline_net_of_timestep_bias_bp=resid,
        base_minus_headline_net_of_timestep_bias_se_bp=resid_se,
        z_net_of_timestep_bias=resid / resid_se if resid_se > 0 else None,
    )
    return out


def market_bump_checks(markets: sens.MarketCache, variants) -> list[dict]:
    """What each shocked market actually is: realised shift of the 5y ATM-forward vol, forward and discount factor."""
    base = markets.base
    out = []
    seen = set()
    for v in variants:
        key = v.market_key
        if key == (0.0, 0.0, 0.0) or key in seen:
            continue
        seen.add(key)
        m = markets.get(*key)
        out.append(
            {
                "vol_shift_vp": 100 * key[0],
                "rate_shift_bp": 1e4 * key[1],
                "div_shift_bp": 1e4 * key[2],
                "atm_vol_5y_change_vp": 100 * (atm_forward_vol(m, HORIZON) - atm_forward_vol(base, HORIZON)),
                "fwd_5y_ratio": float(m.fwd(HORIZON) / base.fwd(HORIZON)),
                "df_5y_ratio": float(m.df(HORIZON) / base.df(HORIZON)),
                "refit_rmse_vol_points": None if m.refit is None else 100 * m.refit.rmse_vol,
            }
        )
    return out


def main() -> None:
    t_start = time.perf_counter()
    market = load_market()
    markets = sens.MarketCache(market)
    variants, stats, rate, div, implied_atm, basket_calendar = build_inputs(market)
    print(f"{len(variants)} rows, {len({v.key for v in variants})} distinct computations")
    run = sens.run_variants(variants, markets, REFERENCE_MC, TARGET_PRICE, log=print)

    frame = sens.to_frame(run)
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLE_PATH, index=False, float_format="%.10g")

    fig_barriers(run, FIGURE_NAMES[0])
    fig_correlation(run, stats, FIGURE_NAMES[1])
    tornado_rows = fig_tornado(run, FIGURE_NAMES[2])
    fig_frequency_maturity(run, FIGURE_NAMES[3])

    checks = sens.sanity_checks(run)
    base = run.base
    single5 = run.by_id["single_index_realised|window|last_5y"]
    singlef = run.by_id["single_index_realised|window|full_sample"]
    wo5 = run.by_id["worst_of|window|last_5y"]
    wof = run.by_id["worst_of|window|full_sample"]
    flat_curves = run.by_id[f"model|flat_bs_flat_curves_atm_vol_5y|{implied_atm}"]
    flat_market = run.by_id[f"model|flat_bs_market_curves_atm_vol_5y|{implied_atm}"]

    def like_for_like(w: sens.RowResult, s: sens.RowResult) -> dict:
        d, se = run.paired_delta(w.variant.row_id, s.variant.row_id)
        return {"worst_of_coupon": w.coupon, "worst_of_coupon_se": w.stats["coupon_se"], "single_index_coupon": s.coupon, "single_index_coupon_se": s.stats["coupon_se"], "difference_bp": d, "difference_paired_se_bp": se}

    idx5, idxf = stats["index_5y"], stats["index_full"]
    index_vol_gap = {
        "implied_atm_forward_vol_5y": implied_atm,
        "realised_vol_last_5y": float(idx5.vols[0]),
        "realised_vol_2000_2026": float(idxf.vols[0]),
        "implied_minus_realised_last_5y_vol_points": 100 * (implied_atm - float(idx5.vols[0])),
        "implied_minus_realised_2000_2026_vol_points": 100 * (implied_atm - float(idxf.vols[0])),
        "note": "implied = risk-neutral 5y ATM-forward vol of the fitted surface; realised = historical daily-return vol. The gap is the variance risk premium plus the sample choice.",
    }
    mc = REFERENCE_MC
    head = headline_comparison(base, market.valuation_date.isoformat())
    full = stats["stocks_full"]  # the window text below is built from the data
    full_years = int((pd.Timestamp(full.last_return) - pd.Timestamp(full.first_return)).days / 365.25)
    assumptions = [
        "BASKET VARIANTS USE HISTORICAL, NOT IMPLIED, INPUTS: volatilities and pairwise correlations are realised from daily log returns of the Yahoo closes (annualised with sqrt(252); Pearson correlation), over the last 5 years and, separately, over the full 2000-2026 sample. The snapshot has no single-stock options, so no implied volatility, skew or implied correlation exists for TotalEnergies, LVMH or Sanofi; the worst-of coupons are therefore indicative of the realised world, not market prices.",
        "The basket model is multi-asset Black-Scholes: constant volatility per stock, no skew, constant correlation. The index rows use local vol, which carries the index skew. Index versus worst-of is compared like for like only through the single-index note priced by the same flat Black-Scholes with the index's own realised vol (rows single_index_realised); the local-vol base coupon is shown as a separate reference line.",
        "Basket drift: flat rate = parity-implied 5y zero rate; dividend yield of every stock = the index's parity-implied 5y yield (ASSUMPTION, no single-stock data in the snapshot). Real single-stock yields differ; the effect is bracketed by the rows worst_of_dividend (last 5y window) and worst_of_dividend_full_sample (full-sample window), +/-100 bp on every stock in both. Basket and single-index cash flows are discounted at the same flat rate, so the discounted stock prices are martingales.",
        "Stock closes are split-adjusted and not dividend-adjusted (price-performance payoff). Spin-offs are not adjusted (Arkema from Total in 2006, EUROAPI from Sanofi in 2022): they appear as one-day drops in the returns and slightly inflate realised vol and correlation. The index series is the STOXX file then Yahoo (SIX calendar, which omits some euro-area trading days), so the 5y index window has fewer returns than the stock window.",
        f"Windows: 'last_5y' keeps the returns dated after (last close date - 5 calendar years); 'full_sample' keeps the returns of the basket's common dates from {full.first_return} to {full.last_return} (the index from the same start). A historical estimate over one window is one realisation: the standard error of a realised vol from n daily returns is about vol / sqrt(2 n), and correlations over 5 years differ markedly from the {full_years}-year values (both windows are reported).",
        f"Index rows: Dupire local vol of the calibrated market, {mc['steps_per_year']} Euler steps per year, Monte Carlo settings of REFERENCE_MC ({mc['n_paths']:,} paths, antithetic, seed {mc['seed']} for every row). The flat Black-Scholes model row uses the 5y ATM-forward implied vol on the market forward and discount curves.",
        "Common random numbers: every row of a model uses the same seed, so the paths of two rows are driven by the same normals. delta_vs_base_paired_se_bp is the standard error of the difference to the base coupon estimated from per-path influence functions of the solved coupons (valid whatever the dependence between the two samples); it is much smaller than coupon_se for rows close to the base. The flat Black-Scholes, single-index and basket rows draw their normals from the exact samplers, not from the local-vol sampler, so their paired SE against the local-vol base is essentially the independent one; among themselves (flat_bs vs bs_single, worst-of vs worst-of, single index vs single index) they do share normals and the paired SE is tight.",
        "delta_vs_base_bp is always the difference to the local-vol base row, also for the flat_bs, bs_single and bs_basket rows, where it mixes a model change with the change of terms or inputs; the like-for-like differences (worst-of minus single index under the same flat Black-Scholes, flat Black-Scholes minus local vol on the same curves) are in like_for_like and model_comparison, and in delta_vs_reference_bp of the rows.",
        f"The base coupon of this table is the REFERENCE_MC estimate ({mc['n_paths']:,} paths, {mc['steps_per_year']} steps per year) and differs from the headline coupon of pricing.json "
        + (
            f"({head['headline_mc']['n_paths']:,} paths, {head['headline_mc']['steps_per_year']} steps per year): {head['reading']}; headline_comparison gives the difference "
            "and its standard error."
            if "reading" in head
            else f"(not compared here: {head['headline']})."
        ),
        "Coupon standard errors (coupon_se) are by the delta method on the pair-averaged antithetic sample (autocall.mc.price_note formula, re-derived here and checked equal to it for every row). Standard errors of probabilities, expected life, expected loss given loss (ratio estimator) and of the price decomposition are in the JSON rows (suffix _se).",
        "p_called_y1 is the probability that the note has been redeemed early by its first anniversary (end time <= 1 year, before maturity): the probability of ending at year 1 for annual observations, a cumulative probability for semi-annual and quarterly ones. p_called is the probability of early redemption at any date. p_loss is the probability of a capital loss at maturity. el_given_loss is the expected fraction of the notional lost given a capital loss, undiscounted, coupons excluded. All are risk-neutral probabilities of the model, not real-world frequencies.",
        "Observation frequency rows: same annualised coupon definition (period coupon = annual rate / observations per year), trigger flat 100%, coupon barrier 80%, memory on, protection barrier 60% at maturity only. Two conventions are shown: first call kept at one year (isolates the frequency; family observation_frequency) and callable from the first observation, i.e. after 6 or 3 months (family observation_frequency_early_call). The spec leaves the first-call date open; the first is the one-at-a-time change.",
        "Trigger rows: step-down is in points per observation after the first callable one, so with annual observations 5 points per year gives 100/95/90/85 and 10 points gives 100/90/80/70. At the last observation the redemption follows the protection rule, not the trigger.",
        "Market shocks: parallel shift of the quoted implied vols followed by a surface refit (bumped market cached once per shift); the realised shift of the 5y ATM vol is in market_checks. Rate and dividend shifts keep the surface in k = ln(K/F) (STICKY MONEYNESS: the smile moves with the forward). A rate shift d changes DF by exp(-d T) and the forward by exp(+d T); a dividend shift d changes the forward by exp(-d T). All shifts are continuously compounded and apply to the whole curve.",
        f"Funding spread: DF_issuer(t) = DF(t) exp(-s t) applied to all cash flows; the target model value stays {100 * TARGET_PRICE:g}%, so a wider spread raises the coupon.",
        left_tail_assumption(market),
        "Coupon barrier 80% is an assumption of the reference product (a design choice: a conditional memory coupon needs a level). Prices are before any issuer default risk other than the funding-spread rows, "
        f"and the {100 * (1.0 - TARGET_PRICE):g}% issuer margin to par (target model value {100 * TARGET_PRICE:g}%, the note issued at par) is not split between structuring and distribution.",
        "Timings are wall-clock on a shared Apple M4 and are noisy; they are indicative only.",
    ]
    metrics = {
        "generated_by": SCRIPT,
        "assumptions": assumptions,
        "settings": {
            "target_price": TARGET_PRICE,
            "base_spec": spec_dict(BASE_SPEC),
            "mc": {"n_paths": mc["n_paths"], "steps_per_year": mc["steps_per_year"], "seed": mc["seed"], "antithetic": mc["antithetic"]},
            "models": {
                sens.LOCAL_VOL: f"Dupire local vol, calibrated surface, {mc['steps_per_year']} Euler steps per year (index rows)",
                sens.FLAT_BS: "flat Black-Scholes at the 5y ATM-forward implied vol on the market forward/discount curves",
                sens.BS_SINGLE: "one-asset Black-Scholes, flat rate and dividend yield, exact sampling at the observation dates (no time stepping)",
                sens.BS_BASKET: "multi-asset Black-Scholes worst-of, flat rate, flat dividend yields, constant vols and correlations, exact sampling at the observation dates (no time stepping)",
            },
            "valuation_date": market.valuation_date.isoformat(),
            "spot": market.spot,
            "error_bars_in_figures": f"+/-{SE_BARS:g} standard errors",
        },
        "base": row_json(base, mc),
        "rows": [row_json(r, mc) for r in run.rows],
        "tornado_order": [r.variant.row_id for r in tornado_rows],
        "basket": {
            "file": str(BASKET_PROCESSED_FILE.relative_to(BASKET_PROCESSED_FILE.parents[2])),
            "tickers": list(BASKET),
            "flat_rate_5y_parity_implied": rate,
            "dividend_yield_5y_index_implied": div,
            "annualisation": f"sqrt({sens.TRADING_DAYS})",
            "windows": {
                "last_5y": stats["stocks_5y"].to_dict(),
                "full_sample": stats["stocks_full"].to_dict(),
            },
            "rho_grid": list(sens.RHO_GRID),
            "rho_curve_vols": "5y realised vols held fixed",
            "calendar": basket_calendar,
        },
        "index_realised": {"last_5y": idx5.to_dict(), "full_sample": idxf.to_dict()},
        "index_vol_gap": index_vol_gap,
        "like_for_like": {
            "last_5y": like_for_like(wo5, single5),
            "full_sample": like_for_like(wof, singlef),
        },
        "model_comparison": {
            "local_vol_base_coupon": base.coupon,
            "flat_bs_market_curves_coupon": flat_market.coupon,
            "flat_bs_flat_curves_coupon": flat_curves.coupon,
            "skew_cost_bp": run.paired_delta(base.variant.row_id, flat_market.variant.row_id)[0],
            "skew_cost_paired_se_bp": run.paired_delta(base.variant.row_id, flat_market.variant.row_id)[1],
            "flat_curve_simplification_bp": run.paired_delta(flat_curves.variant.row_id, flat_market.variant.row_id)[0],
            "flat_curve_simplification_paired_se_bp": run.paired_delta(flat_curves.variant.row_id, flat_market.variant.row_id)[1],
            "realised_vs_implied_single_index_bp": run.paired_delta(single5.variant.row_id, flat_curves.variant.row_id)[0],
            "realised_vs_implied_single_index_paired_se_bp": run.paired_delta(single5.variant.row_id, flat_curves.variant.row_id)[1],
        },
        "headline_comparison": head,
        "sanity_checks": checks,
        "explanations": explanations(run),
        "tail_diagnostics": tail_diagnostics(market),
        "capped_loss_diagnostic": capped_loss_diagnostic(market),
        "basket_model_checks": basket_model_checks(stats["stocks_5y"], rate, div),
        "basket_drift_comparison": {"last_5y": drift_comparison(stats["stocks_5y"], rate, div), "full_sample": drift_comparison(stats["stocks_full"], rate, div)},
        "backtest_comparison": backtest_comparison(run),
        "market_checks": market_bump_checks(markets, variants),
        "figures": [f"results/figures/{n}" for n in FIGURE_NAMES],
        "table": "results/tables/sensitivity.csv",
        "runtime_seconds": {"rows": run.seconds, "total": time.perf_counter() - t_start, "note": "wall-clock on a shared machine, noisy"},
    }
    save_metrics("sensitivity", py(metrics))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    show = frame.copy()
    show["coupon"] = 100 * show["coupon"]
    show["coupon_se"] = 1e4 * show["coupon_se"]
    print(show.round(4).to_string())
    for c in checks:
        print(("PASS " if c["passed"] else "FAIL ") + c["name"] + ": " + c["expectation"])
    print(f"done in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
