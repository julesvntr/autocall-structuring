"""Matplotlib figures of the app, in the style and palette of autocall.plotting. Each function returns a Figure and keeps no pyplot state."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import colormaps, rc_context
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from autocall.plotting import CMAP_DIV, GREY, INDIGO, INK, PALETTE, ROSE, WINE, ink_on
from autocall.product import AutocallSpec, cashflow_components

# Wine is kept for losses and for the protection barrier.
SIZE = (6.4, 3.3)
SMALL = 8.5  # legends and cell text, in points
ERR = {"ecolor": INK, "elinewidth": 0.8, "capsize": 2}

# The app redraws its figures at every interaction. Minor ticks and mathtext tick labels double the drawing time of the
# shared style (about 300 ms a figure against 130), so axes are created without them here.
QUICK = {"xtick.minor.visible": False, "ytick.minor.visible": False, "axes.formatter.use_mathtext": False}


def _figure(size: tuple[float, float], ncols: int = 1, **kw):
    with rc_context(QUICK):
        fig = Figure(figsize=size, dpi=110)
        return fig, fig.subplots(1, ncols, **kw)


def _axes(size: tuple[float, float] = SIZE, bars: str | None = None):
    """One figure with one axes. `bars` names the axis that carries categories ("x" or "y"): no grid line across the bars."""
    fig, ax = _figure(size)
    if bars is not None:
        ax.grid(False, axis=bars)
    return fig, ax


def _legend(ax, **kw) -> None:
    ax.legend(fontsize=SMALL, loc="best", **kw)


def end_probability(obs_times, probs, ses=None, label: str = "Probability the note ends (%)", maturity_split=None) -> Figure:
    """Probability of ending at each observation; error bars are one standard error.

    `maturity_split` = (par, par_se, loss, loss_se) stacks the last bar into the share repaid at par and the share
    losing capital (wine, hatched), each with its own standard error."""
    t, p = np.asarray(obs_times, dtype=float), 100.0 * np.asarray(probs, dtype=float)
    fig, ax = _axes(bars="x")
    width = 0.7 * float(np.min(np.diff(t))) if len(t) > 1 else 0.5
    err = None if ses is None else 100.0 * np.asarray(ses, dtype=float)
    if maturity_split is None:
        ax.bar(t, p, width=width, color=INDIGO, yerr=err, error_kw=ERR)
    else:
        par, par_se, loss, loss_se = (100.0 * float(x) for x in maturity_split)
        ax.bar(t[:-1], p[:-1], width=width, color=INDIGO, yerr=None if err is None else err[:-1], error_kw=ERR)
        ax.bar(t[-1:], [par], width=width, color=INDIGO, yerr=[abs(par_se)], error_kw=ERR, label="Matured, capital repaid")
        ax.bar(t[-1:], [loss], bottom=[par], width=width, color=WINE, hatch="///", edgecolor="white", linewidth=0.0,
               yerr=[abs(loss_se)], error_kw=ERR, label="Matured below the protection barrier")
        _legend(ax)
    ax.set_xlabel("Observation date (years from issue)")
    ax.set_ylabel(label)
    ax.set_xticks(t if len(t) <= 12 else np.arange(1, int(np.ceil(t[-1])) + 1))
    fig.tight_layout()
    return fig


def terminal_histogram(final_perf, protection: float, coupon_barrier: float, low_perf: float | None = None) -> Figure:
    """Histogram of the final performance of the notes still alive at maturity, barriers marked.

    `low_perf` is S_T / S_0 of the lowest strike kept in the surface fit at the nearest listed expiry (None without a
    surface). The zone to its left is greyed: the local vol is extrapolated there, so the loss region depends on the model."""
    x = 100.0 * np.asarray(final_perf, dtype=float)
    hi = max(120.0, float(np.ceil(np.percentile(x, 99.5) / 10.0) * 10.0))
    fig, ax = _axes()
    ax.hist(x, bins=np.linspace(0.0, hi, 61), weights=np.full(x.size, 100.0 / x.size), color=INDIGO, alpha=0.85, linewidth=0)
    if low_perf is not None:
        low = 100.0 * float(low_perf)
        ax.axvspan(0.0, low, color=GREY, alpha=0.25, zorder=0, linewidth=0, label="Local vol extrapolated, not fitted to quotes")
        ax.axvline(low, color=INK, linewidth=0.9, linestyle=":", label=f"Lowest strike kept in the fit {low:.0f}%")
    ax.axvline(100.0 * protection, color=WINE, linewidth=1.2, label=f"Protection barrier {100 * protection:g}%")
    ax.axvline(100.0 * coupon_barrier, color=GREY, linewidth=1.0, linestyle="--", label=f"Coupon barrier {100 * coupon_barrier:g}%")
    ax.set_xlim(0.0, hi)
    ax.set_xlabel("Final performance of the underlying (% of initial level)")
    ax.set_ylabel("Share of notes alive at maturity (% per bin)")
    _legend(ax)
    fig.tight_layout()
    return fig


def maturity_cashflows(spec: AutocallSpec, coupon_rate: float, levels) -> dict:
    """Cash at maturity per unit of notional (principal plus coupons paid that day) for final performances `levels`.

    "paid": every earlier observation at the coupon barrier; "missed": every one far below it (with memory the coupons
    come with the last). NaN where that history cannot exist, e.g. a coupon barrier at or above the trigger."""
    x = np.asarray(levels, dtype=float)
    out = {"levels": x, "protection": spec.protection_barrier, "coupon_barrier": spec.coupon_barrier}
    for name, earlier in (("paid", spec.coupon_barrier), ("missed", -1.0)):
        perf = np.full((x.size, spec.n_obs), earlier)
        perf[:, -1] = x
        cf = cashflow_components(perf, spec)
        cash = cf.redemption[:, -1] + (coupon_rate / spec.obs_per_year) * cf.coupon_units[:, -1]
        out[name] = np.where(cf.end_obs == spec.n_obs - 1, cash, np.nan)
    return out


def payoff_at_maturity(spec: AutocallSpec, coupon_rate: float, levels=None) -> Figure:
    """Cash at maturity (% of notional) against the final performance, for a note that reaches maturity. Two curves show
    the memory effect (earlier coupons paid or missed); they coincide without memory. Built from `maturity_cashflows`."""
    x = np.linspace(0.0, 1.5, 301) if levels is None else np.asarray(levels, dtype=float)
    cash = maturity_cashflows(spec, coupon_rate, x)
    fig, ax = _axes()
    paid, missed = 100.0 * cash["paid"], 100.0 * cash["missed"]
    if spec.memory and np.isfinite(paid).any() and not np.allclose(paid, missed, equal_nan=True):
        ax.plot(100.0 * x, paid, color=INDIGO, linewidth=1.4, label="Earlier coupons were paid")
        ax.plot(100.0 * x, missed, color=ROSE, linewidth=1.4, linestyle="--", label="Earlier coupons were missed (memory pays them now)")
    else:
        ax.plot(100.0 * x, np.where(np.isnan(paid), missed, paid), color=INDIGO, linewidth=1.4, label="Principal and coupons paid on the last date")
    ax.axvline(100.0 * spec.protection_barrier, color=WINE, linewidth=1.0, label=f"Protection barrier {100 * spec.protection_barrier:g}%")
    ax.axvline(100.0 * spec.coupon_barrier, color=GREY, linewidth=1.0, linestyle=":", label=f"Coupon barrier {100 * spec.coupon_barrier:g}%")
    ax.set_xlim(0.0, 150.0)
    ax.set_xlabel("Final performance of the underlying (% of initial level)")
    ax.set_ylabel("Cash received at maturity (% of notional)")
    _legend(ax)
    fig.tight_layout()
    return fig


def fit_residuals(k, resid, bucket, bucket_labels) -> Figure:
    """Market implied vol minus fitted (vol points) against log-moneyness ln(K / F), one colour per maturity bucket."""
    k, resid, bucket = np.asarray(k, dtype=float), np.asarray(resid, dtype=float), np.asarray(bucket, dtype=int)
    fig, ax = _axes()
    for i, label in enumerate(bucket_labels):
        sel = bucket == i
        if sel.any():
            ax.scatter(k[sel], resid[sel], s=9, color=PALETTE[i % len(PALETTE)], alpha=0.8, linewidths=0, label=f"{label} ({int(sel.sum())} quotes)")
    ax.axhline(0.0, color=GREY, linewidth=0.8)
    ax.set_xlabel("Log-moneyness ln(K / F) of the quote")
    ax.set_ylabel("Market minus fitted implied vol (vol points)")
    _legend(ax)
    fig.tight_layout()
    return fig


def variant_deltas(labels, deltas_bp, ses_bp, paired) -> Figure:
    """Coupon of each variant minus the first (bp a year), error bar one standard error: paired (filled) when the variant
    shares the random numbers of the first, combined independent (hatched) otherwise."""
    d, s_ = np.asarray(deltas_bp, dtype=float), np.abs(np.asarray(ses_bp, dtype=float))
    paired = np.asarray(paired, dtype=bool)
    fig, ax = _axes((6.4, max(1.8, 0.55 * len(d) + 1.2)), bars="y")
    y = np.arange(len(d))
    for i in range(len(d)):
        ax.barh(y[i], d[i], xerr=s_[i], color=INDIGO if paired[i] else "white", edgecolor=INDIGO if paired[i] else GREY, hatch=None if paired[i] else "///",
                error_kw={**ERR, "capsize": 3}, height=0.6)
    ax.axvline(0.0, color=GREY, linewidth=0.8)
    ax.set_yticks(y, list(labels))
    ax.invert_yaxis()
    ax.set_xlabel("Coupon minus the first pin's (bp a year, error bar +/- 1 s.e.)")
    handles = [Patch(facecolor=INDIGO, label="paired s.e. (same random numbers)")]
    if not paired.all():
        handles.append(Patch(facecolor="white", edgecolor=GREY, hatch="///", label="independent s.e. (different grid or paths)"))
    _legend(ax, handles=handles)
    fig.tight_layout()
    return fig


def irr_by_launch(table: pd.DataFrame) -> Figure:
    """IRR of each launch date; launches ending with a capital loss are shaded."""
    fig, ax = _axes((6.8, 3.3))
    dates = table["launch_date"].to_numpy()
    ax.fill_between(
        dates, 0, 1, where=table["capital_loss"].to_numpy(), transform=ax.get_xaxis_transform(), step="mid",
        color=WINE, alpha=0.15, linewidth=0, label="Launches ending with a capital loss",
    )
    ax.plot(dates, 100.0 * table["irr"].to_numpy(), color=INDIGO, linewidth=1.0, label="IRR of the launch")
    ax.axhline(0.0, color=GREY, linewidth=0.8)
    ax.set_xlabel("Launch date")
    ax.set_ylabel("Investor IRR (% p.a., effective)")
    _legend(ax)
    fig.tight_layout()
    return fig


def smile(k_quotes, iv_quotes, k_fit, iv_fit, maturity: float, model: str) -> Figure:
    """Implied vol against K/F: Eurex quotes used in the fit and the fitted slice."""
    fig, ax = _axes()
    ax.plot(np.exp(k_fit), 100.0 * np.asarray(iv_fit), color=INK, linewidth=1.2, label=f"Fitted surface ({model})")
    ax.scatter(np.exp(k_quotes), 100.0 * np.asarray(iv_quotes), s=14, color=INDIGO, alpha=0.85, linewidths=0, label="Eurex quotes used in the fit")
    ax.set_xlabel(f"Strike / forward (K/F), expiry {maturity:.2f}y")
    ax.set_ylabel("Implied volatility (%)")
    _legend(ax)
    fig.tight_layout()
    return fig


def local_vol(curves: list[dict]) -> Figure:
    """Dupire local vol against S/F at several dates; dotted outside the strikes kept in the fit at the nearest expiry."""
    fig, ax = _axes()
    for c, color in zip(curves, (INDIGO, ROSE)):
        x, y = np.exp(c["k"]), 100.0 * np.asarray(c["sigma"])
        ax.plot(x, y, color=color, linewidth=1.1, linestyle=":", label=None)
        inside = c["inside"]
        ax.plot(np.where(inside, x, np.nan), np.where(inside, y, np.nan), color=color, linewidth=1.6, label=f"t = {c['t']:g}y")
    ax.set_xlabel("Index level / forward at the date (S_t / F(t))")
    ax.set_ylabel("Local volatility (%)")
    _legend(ax)
    fig.tight_layout()
    return fig


def coupon_vs_correlation(rho, coupon_network, mc_rho, mc_coupon, mc_se, rho_now: float | None = None) -> Figure:
    """Network coupon curve against the pairwise correlation, with Monte Carlo points (error bars: one standard error)."""
    fig, ax = _axes()
    ax.plot(rho, 100.0 * np.asarray(coupon_network), color=INDIGO, linewidth=1.4, label="Neural network")
    ax.errorbar(
        mc_rho, 100.0 * np.asarray(mc_coupon), yerr=100.0 * np.asarray(mc_se), fmt="o", color=INK, markersize=4,
        capsize=3, linewidth=0.8, label="Monte Carlo (+/- 1 standard error)",
    )
    if rho_now is not None:
        ax.axvline(rho_now, color=GREY, linewidth=0.9, linestyle="--", label="Current correlation")
    ax.set_xlabel("Pairwise correlation")
    ax.set_ylabel("Coupon for the target model value (% p.a.)")
    _legend(ax)
    fig.tight_layout()
    return fig


def coupon_history(dates, coupon, atm_vol_5y, coupon_se=None) -> Figure:
    """Solved coupon (left axis, error bar one standard error if `coupon_se` is given) and 5y ATM-forward implied vol (right axis)."""
    fig, ax = _axes((6.8, 3.3))
    d = pd.to_datetime(pd.Series(dates))
    y = 100.0 * np.asarray(coupon, dtype=float)
    if coupon_se is None:
        ax.plot(d, y, color=INDIGO, marker="o", markersize=4, linewidth=1.2, label="Solved coupon (% p.a., left axis)")
    else:
        ax.errorbar(
            d, y, yerr=100.0 * np.abs(np.asarray(coupon_se, dtype=float)), color=INDIGO, marker="o", markersize=4, linewidth=1.2,
            elinewidth=0.8, capsize=2, ecolor=INK, label="Solved coupon (% p.a., left axis; +/- 1 standard error)",
        )
    ax.set_xlabel("Valuation date of the refresh")
    ax.set_ylabel("Solved coupon (% p.a.)")
    # Each y axis keeps its ticks on its own side, and only the left one draws grid lines.
    ax.tick_params(axis="y", right=False)
    with rc_context(QUICK):
        ax2 = ax.twinx()
    ax2.plot(d, 100.0 * np.asarray(atm_vol_5y, dtype=float), color=ROSE, marker="s", markersize=4, linewidth=1.2, label="5y ATM-forward implied vol (%, right axis)")
    ax2.set_ylabel("5y ATM-forward implied vol (%)")
    ax2.tick_params(axis="y", left=False)
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=SMALL, loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


# Bank P&L: wine for a loss, indigo for a gain, white at zero.
PNL_CMAP = colormaps[CMAP_DIV].reversed()


def scenario_grid(spot_moves, vol_moves, unhedged, unhedged_se, hedged, hedged_se) -> Figure:
    """Bank P&L (EUR k per EUR 10m of notes) after an instant spot and parallel vol move, unhedged and delta-hedged with
    index futures, on one colour scale. Rows are vol moves, columns spot moves; each cell shows the P&L and, after '+/-',
    one standard error (paired path difference)."""
    spots, vols = np.asarray(spot_moves, dtype=float), np.asarray(vol_moves, dtype=float)
    panels = (("Unhedged", np.asarray(unhedged, dtype=float), np.asarray(unhedged_se, dtype=float)),
              ("Delta-hedged", np.asarray(hedged, dtype=float), np.asarray(hedged_se, dtype=float)))
    for _, v, s in panels:
        if v.shape != (vols.size, spots.size) or s.shape != v.shape:
            raise ValueError(f"grid must be {vols.size} vol moves x {spots.size} spot moves, got {v.shape} and {s.shape}")
    limit = max(float(np.nanmax(np.abs(v))) for _, v, _ in panels) / 1e3 or 1.0
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit)
    fig, axes = _figure((9.6, 3.6), 2, sharey=True)
    image = None
    for ax, (name, values, se) in zip(axes, panels):
        image = ax.imshow(values / 1e3, cmap=PNL_CMAP, norm=norm, origin="lower", aspect="auto")
        for i in range(vols.size):
            for j in range(spots.size):
                ink = ink_on(PNL_CMAP(norm(values[i, j] / 1e3)))
                ax.text(j, i, f"{values[i, j] / 1e3:+,.0f}\n+/-{se[i, j] / 1e3:,.0f}", ha="center", va="center", fontsize=SMALL - 1, color=ink)
        ax.set_xticks(range(spots.size), [f"{100 * s:+.0f}%" if s else "0%" for s in spots])
        ax.set_yticks(range(vols.size), [f"{v:+g}" if v else "0" for v in vols])
        ax.set_xlabel("Index move (%)")
        ax.set_title(name)
        # A table of cells: no grid line, no tick mark, no frame.
        ax.grid(False)
        ax.tick_params(length=0)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Parallel vol move (vol points)")
    with rc_context(QUICK):
        cbar = fig.colorbar(image, ax=list(axes), fraction=0.035, pad=0.02)
    cbar.set_label("Bank P&L (EUR k per EUR 10m)")
    return fig


def risk_profiles(levels, delta, delta_se, vega, vega_se) -> Figure:
    """Bank delta (per +1% index) and vega (per vol point) at inception against the index level of the repricing, EUR k per
    EUR 10m of notes; error bars are one standard error. 100% is the issue level."""
    x = 100.0 * np.asarray(levels, dtype=float)
    fig, axes = _figure((9.6, 3.3), 2)
    for ax, y, se, label in (
        (axes[0], delta, delta_se, "Bank delta (EUR k per +1% index)"),
        (axes[1], vega, vega_se, "Bank vega (EUR k per vol point)"),
    ):
        ax.errorbar(
            x, np.asarray(y, dtype=float) / 1e3, yerr=np.abs(np.asarray(se, dtype=float)) / 1e3, color=INDIGO, marker="o", markersize=4,
            linewidth=1.2, elinewidth=0.8, capsize=2, ecolor=INK,
        )
        ax.axvline(100.0, color=GREY, linewidth=0.9, linestyle="--")
        ax.axhline(0.0, color=GREY, linewidth=0.8)
        ax.set_xlabel("Index level repriced at (% of initial)")
        ax.set_ylabel(label)
    fig.tight_layout()
    return fig


def vega_buckets(labels, values, ses, flagged=None) -> Figure:
    """Bank vega per vol point by maturity bucket of the bumped quotes (EUR k per EUR 10m, error bar one standard error).
    `flagged` buckets are grey: the one beyond the last observation, whose vega comes from the surface refit."""
    v, s = np.asarray(values, dtype=float) / 1e3, np.abs(np.asarray(ses, dtype=float)) / 1e3
    flagged = np.zeros(v.size, dtype=bool) if flagged is None else np.asarray(flagged, dtype=bool)
    fig, ax = _axes(bars="x")
    ax.bar(range(v.size), v, color=[GREY if f else INDIGO for f in flagged], yerr=s, error_kw={**ERR, "capsize": 3})
    ax.axhline(0.0, color=GREY, linewidth=0.8)
    ax.set_xticks(range(v.size), list(labels))
    ax.set_xlabel("Maturity bucket of the quotes bumped (years)")
    ax.set_ylabel("Bank vega (EUR k per vol point)")
    fig.tight_layout()
    return fig
