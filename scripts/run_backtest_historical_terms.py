"""Historical-terms backtest: the reference note re-struck on every launch date with that date's market proxy.

Usage: uv run python scripts/run_backtest_historical_terms.py [--coupon 0.067] [--n-paths 200000]
       [--launch-start YYYY-MM-DD] [--bias-paths 4000000]

For each launch date the coupon is solved for the target model value at issue (config.TARGET_PRICE, par) under flat Black-Scholes
on the VSTOXX / ECB / realised-dividend proxy of that date (autocall.analysis.historical_terms). The realised SX5E path is then
run with that coupon and compared with today's fixed coupon, the one scripts/run_backtest.py replays on the past.

Default fixed coupon: `coupon_quoted` of results/metrics/pricing.json (fallback `coupon_solved`), else 0.08 recorded as a
placeholder. The script stops before any solve when pricing.json has another valuation date than the market snapshot.
Writes results/metrics/backtest_historical_terms.json and results/figures/backtest_hist_*.png.
"""

from __future__ import annotations

import argparse
import json
import time

import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from autocall.analysis import historical_terms as H
from autocall.analysis.config import BASE_SPEC, TARGET_PRICE
from autocall.market import load_market
from autocall.plotting import GREY, INDIGO, INK, ONE_COL, ROSE, TWO_COL, WINE, cloud_candidates, label_widest_band, place_text, plt, save
from autocall.product import AutocallSpec
from autocall.results import METRICS, save_metrics

SCRIPT = "scripts/run_backtest_historical_terms.py"
PLACEHOLDER_COUPON = 0.08
FIGURES = ["backtest_hist_coupon_series.png", "backtest_hist_irr_comparison.png", "backtest_hist_coupon_vs_irr.png"]
# Outcome colours: called, matured at 100%, matured with a loss.
OUTCOME_COLORS = (GREY, INDIGO, WINE)


# Inputs
def resolve_coupon(cli_value: float | None) -> tuple[float, str]:
    """Command line, else pricing.json, else a labelled placeholder (the rule of scripts/run_backtest.py)."""
    if cli_value is not None:
        return cli_value, "command line (--coupon)"
    path = METRICS / "pricing.json"
    if path.exists():
        pricing = json.loads(path.read_text())
        for key in ("coupon_quoted", "coupon_solved"):
            value = pricing.get(key)
            if isinstance(value, (int, float)) and np.isfinite(value) and value > 0:
                return float(value), f"results/metrics/pricing.json: {key}"
        return PLACEHOLDER_COUPON, "placeholder pending pricing (results/metrics/pricing.json has no positive coupon_quoted or coupon_solved)"
    return PLACEHOLDER_COUPON, "placeholder pending pricing"


def check_pricing_date(pricing: dict | None, market) -> None:
    """Stop when pricing.json (today's coupon and the local-vol side of the bias) has another valuation date than the snapshot.

    Without a snapshot or without pricing.json there is nothing to compare.
    """
    if pricing is None or market is None:
        return
    ours = market.valuation_date.isoformat()
    if pricing.get("valuation_date") != ours:
        raise SystemExit(
            f"error: results/metrics/pricing.json describes the market of {pricing.get('valuation_date')}, the market snapshot is of {ours}: "
            "re-run scripts/run_pricing.py on this snapshot first"
        )


def sx5t_gap_text(sx5t: pd.Series | None, min_days: int = 30) -> str:
    """Where the processed SX5T series is missing: its longest gap between dates (when above `min_days`), or the absent file."""
    if sx5t is None or len(sx5t.dropna()) < 2:
        return "no processed SX5T series"
    d = sx5t.dropna().index
    gaps = d[1:] - d[:-1]
    i = int(np.argmax(gaps))
    if gaps[i].days <= min_days:
        return f"no gap of more than {min_days} days in the processed file"
    return f"gap {(d[i] + pd.Timedelta(days=1)).date().isoformat()} to {(d[i + 1] - pd.Timedelta(days=1)).date().isoformat()} in the processed file"


def bias_direction_text(bias: dict) -> str:
    """End of the flat-vol-bias assumption: what the bias block measured today, and what it could not.

    Without pricing.json's local-vol coupons the net bias is not quantified; without a snapshot nothing is.
    """
    if not bias.get("available"):
        return f"(not quantified in this run: {bias['reason']})."
    eff, today = bias["effects_bp"], bias["today"]
    gap, vl = today["proxy_vol_minus_atm_forward_vol_2y_vol_points"], eff["vol_level_proxy_minus_atm_on_snapshot_curves"]
    ns, net, quoted = eff["no_skew_at_atm_vol"], eff["total_proxy_minus_local_vol_quoted"], bias["local_vol"]["coupon_quoted"]
    relation = H.effect_relation(vl, ns)
    if ns is None:
        push = "moves the coupon"
    elif relation is None:
        push = "neither adds to nor works against the no-skew effect (one of the two is zero)"
    else:
        push = {"works against": "pushes the other way", "adds to": "pushes the same way"}[relation]
    level = f"The VSTOXX level sits {'above' if gap > 0 else 'below' if gap < 0 else 'at'} the ATM vol ({gap:+.1f} vol points against the 2y ATM-forward vol today) and {push} ({vl:+.0f} bp"
    if ns is None or net is None:
        return (
            "(not measured against local vol in this run: results/metrics/pricing.json lacks the quoted or the solved local-vol coupon). "
            + level
            + f" on the market of {today['valuation_date']}); the net bias is not quantified."
        )
    return (
        f"(measured today: {ns:+.0f} bp at the 5y ATM-forward vol). "
        + level
        + f"); the full proxy applied to today's data gives {100 * bias['proxy_applied_to_today']['coupon']:.2f}% against the quoted {100 * quoted:.2f}%: net {net:+.0f} bp, "
        f"i.e. the proxy is biased {'HIGH' if net > 0 else 'LOW'} on the market of {today['valuation_date']}. That net bias is measured on this one date; its sign on past launch dates "
        "is unknown, because it depends on the gap between the VSTOXX level and the ATM vol of each day, which the free data do not show: the series is a proxy of the level "
        "and timing of historical terms, not a reconstruction of them."
    )


def spec_dict(spec: AutocallSpec) -> dict:
    return {
        "maturity_years": spec.maturity_years,
        "obs_per_year": spec.obs_per_year,
        "autocall_trigger": spec.autocall_trigger,
        "trigger_step_down": spec.trigger_step_down,
        "first_call_obs": spec.first_call_obs,
        "coupon_barrier": spec.coupon_barrier,
        "memory": spec.memory,
        "protection_barrier": spec.protection_barrier,
    }


def implied_dividend_yield(market, T: float) -> float:
    """Continuously compounded dividend yield implied by the snapshot's forward and discount curves at T."""
    r = -np.log(float(market.df(T))) / T
    return float(r - np.log(float(market.fwd(T)) / market.spot) / T)


# Figures
def shade_losses(ax, frame: pd.DataFrame, join_days: int = 90) -> list[list[pd.Timestamp]]:
    """One band per loss episode: runs of loss launch dates less than `join_days` apart are drawn as one band. Returns the bands."""
    flag = frame["capital_loss"].to_numpy(dtype=bool)
    edges = np.flatnonzero(np.diff(np.r_[0, flag.astype(int), 0]))
    bands: list[list[pd.Timestamp]] = []
    for i, j in zip(edges[::2], edges[1::2]):
        lo, hi = frame.index[i], frame.index[j - 1]
        if bands and (lo - bands[-1][1]).days < join_days:
            bands[-1][1] = hi
        else:
            bands.append([lo, hi])
    for lo, hi in bands:
        ax.axvspan(lo, hi, color=WINE, alpha=0.15, linewidth=0, zorder=0)
    return bands


def flag_runs(x: pd.DatetimeIndex, flag: np.ndarray) -> list[list[pd.Timestamp]]:
    """First and last date of each run of consecutive True in `flag`."""
    edges = np.flatnonzero(np.diff(np.r_[0, flag.astype(int), 0]))
    return [[x[i], x[j - 1]] for i, j in zip(edges[::2], edges[1::2])]


def axes_candidates(ax) -> list:
    """Spots on a grid of the axes, top left first."""
    return [(fx, fy, "left", "top", ax.transAxes) for fy in np.linspace(0.95, 0.15, 9) for fx in (0.02, 0.35, 0.68)]


def fig_coupon_series(frame: pd.DataFrame, spec: AutocallSpec, today_coupon: float) -> None:
    rate_col = H.rate_columns(spec)[-1]
    x = frame.index
    fig, axes = plt.subplots(3, 1, figsize=(TWO_COL[0], 5.0), sharex=True, gridspec_kw={"height_ratios": [1.4, 1, 1], "hspace": 0.08})
    for a in axes:
        a.set_xlim(x[0], x[-1])
        a.tick_params(axis="x", which="minor", bottom=False, top=False)

    ax = axes[0]
    loss_bands = shade_losses(ax, frame)
    ax.plot(x, 100 * frame["coupon"], color=INDIGO, linewidth=0.7)
    ax.axhline(100 * today_coupon, color=INK, linewidth=0.7, linestyle="--")
    ax.text(0.62, 0.72, "solved at launch", transform=ax.transAxes, fontsize=7, color=INDIGO)
    ax.annotate(f"today {100 * today_coupon:.2f}%", (0.43, 100 * today_coupon), xycoords=ax.get_yaxis_transform(), xytext=(0, -3), textcoords="offset points", va="top", fontsize=7, color=INK)
    ax.set_ylabel("Coupon (% p.a.)")
    label_widest_band(ax, loss_bands, "launches that\nended in a loss", WINE)

    ax = axes[1]
    ax.plot(x, 100 * frame["sigma"], color=INDIGO, linewidth=0.7)
    fallback = frame[frame["vol_source"] != "V6I8"]
    if len(fallback):  # dates where V6I8 was missing and a shorter sub-index was used
        ax.scatter(fallback.index, 100 * fallback["sigma"], s=3, color=INK, zorder=3, linewidths=0)
        place_text(ax, "dots: V6I8 not published,\nshorter VSTOXX tenor used", axes_candidates(ax), fontsize=6.5, color=INK, linespacing=1.0)
    ax.set_ylabel("Flat vol (%)")

    ax = axes[2]
    constant = (frame["q_source"] == "constant").to_numpy()
    if constant.any():
        ax.fill_between(x, 0, 1, where=constant, transform=ax.get_xaxis_transform(), color=GREY, alpha=0.25, linewidth=0)
    ax.plot(x, 100 * frame[rate_col], color=INDIGO, linewidth=0.7)
    ax.plot(x, 100 * frame["q"], color=ROSE, linewidth=0.7)
    ax.text(0.03, 0.3, f"{spec.maturity_years}y zero rate", transform=ax.transAxes, fontsize=7, color=INDIGO)
    ax.text(0.33, 0.86, "dividend yield", transform=ax.transAxes, fontsize=7, color=ROSE)
    ax.axhline(0, color=GREY, linewidth=0.5)
    ax.set_ylabel("Rate, yield (%)")
    if constant.any():
        label_widest_band(ax, flag_runs(x, constant), "yield held at\ntoday's implied", INK)
    save(fig, FIGURES[0])


def fig_irr_comparison(frame: pd.DataFrame, today_coupon: float) -> None:
    x = frame.index
    fig, ax = plt.subplots(figsize=ONE_COL)
    bands = shade_losses(ax, frame)
    ax.plot(x, 100 * frame["irr_fixed"], color=GREY, linewidth=0.7)
    ax.plot(x, 100 * frame["irr"], color=INDIGO, linewidth=0.7)
    ax.axhline(0, color=GREY, linewidth=0.5)
    ax.set_xlim(x[0], x[-1])
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.set_ylabel("IRR (% p.a.)")
    place_text(ax, "solved at launch", cloud_candidates(ax, x, 100 * frame["irr"].to_numpy()), fontsize=7, color=INDIGO)
    place_text(ax, f"fixed {100 * today_coupon:.2f}%", cloud_candidates(ax, x, 100 * frame["irr_fixed"].to_numpy()), fontsize=7, color=GREY)
    label_widest_band(ax, bands, "launches that\nended in a loss", WINE)
    save(fig, FIGURES[1])


def fig_coupon_vs_irr(frame: pd.DataFrame, today_coupon: float) -> None:
    fig, ax = plt.subplots(figsize=ONE_COL)
    groups = [
        (frame["called"], "called"),
        (~frame["called"] & ~frame["capital_loss"], "matured at 100%"),
        (frame["capital_loss"], "capital loss"),
    ]
    for (mask, label), color in zip(groups, OUTCOME_COLORS):
        d = frame[mask.to_numpy()]
        ax.scatter(100 * d["coupon"], 100 * d["irr"], s=1.5, color=color, linewidths=0, label=label, rasterized=True)
    lo, hi = 100 * frame["coupon"].min() - 0.5, 100 * frame["coupon"].max() + 0.5
    ax.plot([lo, hi], [lo, hi], color=INK, linewidth=0.6, linestyle=":")
    ax.axvline(100 * today_coupon, color=INK, linewidth=0.7, linestyle="--")
    ax.axhline(0, color=GREY, linewidth=0.5)
    ax.set_xlim(lo, hi)
    xd = lo + 0.7 * (hi - lo)
    angle = ax.transData.transform_angles(np.array([45.0]), np.array([[xd, xd]]))[0]
    ax.text(xd + 0.3, xd - 0.3, "IRR = coupon", rotation=angle, rotation_mode="anchor", ha="center", va="top", fontsize=7, color=INK)
    ax.text(100 * today_coupon + 0.2, 0.97, f"today {100 * today_coupon:.2f}%", transform=ax.get_xaxis_transform(), va="top", fontsize=7, color=INK)
    ax.set_xlabel("Coupon solved at launch (% p.a.)")
    ax.set_ylabel("IRR (% p.a.)")
    for (mask, label), color in reversed(list(zip(groups, OUTCOME_COLORS))):
        d = frame[mask.to_numpy()]
        if len(d):
            place_text(ax, label, cloud_candidates(ax, 100 * d["coupon"].to_numpy(), 100 * d["irr"].to_numpy()), fontsize=7, color=color)
    save(fig, FIGURES[2])


# Main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coupon", type=float, default=None, help="today's fixed coupon of the comparison (fraction of notional per year)")
    parser.add_argument("--n-paths", type=int, default=H.DEFAULT_N_PATHS, help="antithetic paths per launch-date solve")
    parser.add_argument("--launch-start", default=None, help="first launch date (default: where the VSTOXX and the ECB curve both exist)")
    parser.add_argument("--bias-paths", type=int, default=4_000_000, help="paths of the bias quantification on today's snapshot")
    args = parser.parse_args()
    t_start = time.perf_counter()

    coupon, coupon_source = resolve_coupon(args.coupon)
    spec = BASE_SPEC.with_(coupon_rate=coupon)
    pricing = json.loads((METRICS / "pricing.json").read_text()) if (METRICS / "pricing.json").exists() else None

    market = None
    market_error = None
    try:
        market = load_market()
    except (FileNotFoundError, ValueError) as e:  # no snapshot: the gap dates are excluded, the bias section is marked unavailable
        market_error = f"{type(e).__name__}: {e}"
    check_pricing_date(pricing, market)
    # every series is cut at the valuation date (the snapshot's, else pricing.json's); later rows are not read
    until = market.valuation_date if market is not None else (pricing or {}).get("valuation_date")
    inputs = H.load_proxy_inputs(until=until)
    horizon = float(spec.obs_times()[-1])
    fallback_q = implied_dividend_yield(market, horizon) if market is not None else None

    frame, info = H.run_historical_terms(inputs, spec, coupon, fallback_q, launch_start=args.launch_start, n_paths=args.n_paths, target_price=TARGET_PRICE, log=lambda s: print(s, flush=True))
    summary = H.summarize_historical_terms(frame, spec, coupon)

    if market is None:
        bias = {"available": False, "reason": f"no market snapshot ({market_error}); nothing computed"}
    else:
        today = pd.Timestamp(market.valuation_date)
        row = H.build_proxy_market(inputs, pd.DatetimeIndex([today]), spec, fallback_q).iloc[0]
        if not bool(row["complete"]):
            bias = {"available": False, "reason": f"proxy market incomplete on {today.date()} (vol {row['vol_source']}, dividend {row['q_source']}, curve {row['curve_date']})"}
        else:
            print("bias quantification on today's snapshot", flush=True)
            bias = {
                "available": True,
                "proxy_today": {"sigma": float(row["sigma"]), "vol_source": row["vol_source"], "q": float(row["q"]), "q_source": row["q_source"], "curve_date": pd.Timestamp(row["curve_date"]).date().isoformat(), **{c: float(row[c]) for c in H.rate_columns(spec)}},
                **H.bias_quantification(market, spec, float(row["sigma"]), row[H.rate_columns(spec)].to_numpy(dtype=float), float(row["q"]), pricing, n_paths=args.bias_paths, target_price=TARGET_PRICE),
            }

    summary["historical_coupon"].update(H.compare_with_proxy_today(frame, bias))
    hc, cv, dr = summary["historical_coupon"], summary["coupon_vs_irr"], summary["drivers"]
    srcs = info["dividend_source_counts"]
    rngs = info["dividend_source_ranges"]
    vol_counts = ", ".join(f"{k} {v}" for k, v in info["vol_source_counts"].items())
    div_counts = ", ".join(f"{k} {v} ({rngs[k]['first_launch']} to {rngs[k]['last_launch']})" for k, v in srcs.items())
    excluded_dates = pd.DatetimeIndex(info["excluded_dates"])
    n_excluded_christmas = int(((excluded_dates.month == 12) & excluded_dates.day.isin([24, 31])).sum())
    spikes = info["vol_spikes_rejected"]
    spike_text = "; ".join(f"{s['launch_date']}: {s['rejected']} rejected, {s['used']} used" for s in spikes) or "none in this window"
    tenor = info["vol_tenor_inconsistencies"]
    tenor_text = "; ".join(f"{ep['start']} to {ep['end']} ({ep['n_dates']} dates, mean gap {ep['mean_gap_vol_points']:+.1f} points)" for ep in tenor["episodes"]) or "none"
    high_coupon_years = [str(r["launch_year"]) for r in summary["by_launch_year"] if r["coupon_mean"] > hc["mean"] + (hc["std"] or 0.0)]
    fallback_q_text = f"today's implied dividend yield at {spec.maturity_years}y ({100 * fallback_q:.2f}%) as a flagged constant" if fallback_q is not None else "the launch date is excluded (no market snapshot to imply a dividend yield from)"
    assumptions = [
        f"Launch window {info['first_launch']} to {info['last_launch']}: it starts where the ECB AAA zero curve starts ({inputs.zero_curve.index[0].date().isoformat()}); the data layer provides no "
        "earlier risk-free curve (a Bundesbank or EONIA-based backfill would be needed for 1999-2004), so the earlier launches of the fixed-coupon backtest are not re-struck here. "
        f"Right-censoring as in autocall.backtest: {info['n_excluded_in_flight']} launches whose last observation falls after {info['last_data_date']} are excluded (first {info['first_excluded_launch']}); "
        f"{info['n_excluded_incomplete_proxy']} launch dates without a complete proxy are excluded ({info['excluded_no_vol']} with no VSTOXX row, of which {n_excluded_christmas} on 24 or 31 December).",
        f"Volatility proxy: the VSTOXX sub-index with the longest tenor published on the launch date, V6I8 (24 months), falling back to V6I6, V6I4, V2TX ({vol_counts}), used as one flat Black-Scholes vol for the "
        f"{spec.maturity_years}-year note: no skew and no term structure beyond 24 months (the free data hold no implied vol beyond 2 years and no strike dimension). VSTOXX is a model-free, variance-swap type "
        "volatility, so its level already embeds part of the skew; it is not an at-the-money vol.",
        f"Bad prints in the published sub-index files: a value is treated as not published when it is a one-day spike (it differs from both the previous and the next published value of the same sub-index by more than "
        f"{H.MAX_ONE_DAY_SPIKE_VOL_POINTS} vol points in the same direction while the 6-month sub-index, or the 30-day index for the 6-month one, moved by less than {H.MAX_REFERENCE_MOVE_VOL_POINTS} points on both sides); the fallback "
        f"chain then continues and the rejected value is recorded. {len(spikes)} launch dates affected: {spike_text}. The rule reads the following day's print, which a backtest may do and the live refresh cannot "
        f"(the last date of the file is used as published). Multi-day gaps of more than {tenor['tolerance_vol_points']:.0f} vol points between the 24-month and the 18-month sub-index cannot be told from a genuine term "
        f"structure with the free data and are used as published: {tenor['n_dates']} launch dates ({100 * tenor['share_of_launches']:.1f}%) in {len(tenor['episodes'])} episode(s): {tenor_text}.",
        f"Direction of the flat-vol bias: in theory, at a given at-the-money vol, no skew makes the {100 * spec.protection_barrier:g}% down-and-in put the investor is short cheaper, so the solved coupon is biased LOW relative to a skewed market "
        + bias_direction_text(bias),
        "Rate proxy: ECB AAA-rated euro area government Svensson zero curve (continuously compounded, Source: ECB statistics), linearly interpolated in tenor at the observation times, used both for discounting and for the forward; "
        "funding spread 0 as in the base case. An issuer funds above the AAA sovereign curve"
        + (
            f": today the AAA 5y zero is {bias['today']['proxy_minus_parity_zero_5y_bp']:+.0f} bp from the parity-implied 5y zero of the Eurex snapshot, and the rate and dividend proxies together move today's flat-vol coupon by "
            f"{bias['effects_bp']['rate_and_dividend_proxy_at_proxy_vol']:+.0f} bp."
            if bias.get("available")
            else "."
        )
        + f" Curve staleness in calendar days: {info['curve_staleness_counts']} (the last curve on or before the launch date, at most {H.MAX_CURVE_STALENESS_DAYS} days).",
        "Dividend proxy: trailing 12-month realised yield q = [ln(SX5T_d0 / SX5T_d1) - ln(SX5E_d0 / SX5E_d1)] / tau, with d0 the last common SX5E / SX5T date on or before the launch date and d1 the last common date "
        f"on or before d0 - 1 year (each within {H.MAX_ANNIVERSARY_GAP_DAYS} calendar days), tau = (d0 - d1) / 365; SX5T is the NET return index, so this yield is net of withholding tax (lower than the gross dividend). "
        f"Where SX5T is unavailable ({sx5t_gap_text(inputs.sx5t)}): q = (DP_d0 - DP_d1) / SX5E_d0 / tau from the STOXX cumulative dividend points (assumed gross; the file does not state the tax treatment). "
        f"Where neither applies: {fallback_q_text}. Sources used: {div_counts}. "
        "The switch from a net to a gross measure around 2016 is a discontinuity of the proxy. The dividend yield is treated as a continuous yield over the whole note (no seasonality, no term structure).",
        f"Coupon solve: flat Black-Scholes, exact log-normal sampling at the observation dates, {args.n_paths:,} antithetic paths per launch date, seed = YYYYMMDD of the launch date (reproducible date by date), "
        f"target price {TARGET_PRICE:.2f}; the solve is exact in the coupon (affine price). Monte Carlo standard error of the historical coupon: mean {hc['coupon_stderr_bp']['mean']:.1f} bp, max {hc['coupon_stderr_bp']['max']:.1f} bp. "
        "The historical coupon is the solved, unrounded coupon; today's comparison coupon is the quoted one (rounded down to 5 bp).",
        f"Today's fixed coupon {coupon:.4f} ({coupon_source}) is the one replayed by scripts/run_backtest.py; on the common launches the coupon-independent statistics (call, loss, life) are identical by construction.",
        "Observation dates, right-censoring and the IRR definition are those of autocall.backtest (first trading date on or after the calendar anniversary; cash flows paid on the observation date; effective annual rate, "
        "ACT/365, no fees, no issuer default, no tax); the payoff is autocall.product.cashflow_components, called once per launch with that launch's coupon.",
        f"Windows overlap: the {summary['launches']['n_launches']} launches span {summary['launches']['data_span_years']:.1f} years of data, about {summary['launches']['effective_independent_windows']:.1f} independent "
        f"{spec.maturity_years}-year windows; every statistic and correlation is descriptive of one history and carries no confidence interval. Launch years whose mean historical coupon exceeds the sample mean by more "
        f"than one standard deviation ({100 * (hc['mean'] + (hc['std'] or 0.0)):.2f}%): {', '.join(high_coupon_years) or 'none'} (see by_launch_year).",
        f"The historical coupon is what this model would have quoted for the reference structure at a {100 * TARGET_PRICE:g}% model value at issue on the proxy market of the day; it is not the coupon of notes actually issued then (different structures, issuers' funding "
        "and margins, skew and term structure of the day).",
        "monthly_series samples the first launch of each month for the metrics file; the figures draw every launch date.",
    ]

    metrics = {
        "generated_by": SCRIPT,
        "assumptions": assumptions,
        "spec": spec_dict(spec),
        "today": {
            "fixed_coupon": coupon,
            "fixed_coupon_source": coupon_source,
            "fixed_coupon_is_placeholder": coupon_source.startswith("placeholder"),
            "market_valuation_date": market.valuation_date.isoformat() if market is not None else None,
            "implied_dividend_yield_at_maturity": fallback_q,
        },
        "proxy_definitions": {
            "volatility": f"first available of {list(H.VOL_FALLBACK)} on the launch date (VSTOXX sub-indices, tenors in months {dict((k, H.VOL_TENOR_MONTHS[k]) for k in H.VOL_FALLBACK)}), vol points / 100, flat Black-Scholes vol; "
            "one-day spikes rejected (rule in launches.vol_spike_rule, dates in launches.vol_spikes_rejected)",
            "rate": f"ECB {H.ECB_CURVE.upper()} zero curve of the last ECB date on or before the launch date (<= {H.MAX_CURVE_STALENESS_DAYS} days), continuously compounded, linear in tenor at the observation times, flat beyond the published tenors",
            "dividend_yield": "sx5t_vs_sx5e: [ln(SX5T_d0/SX5T_d1) - ln(SX5E_d0/SX5E_d1)] / ((d0 - d1)/365); dividend_points: (DP_d0 - DP_d1) / SX5E_d0 / ((d0 - d1)/365); constant: today's implied yield at maturity (flagged)",
            "forward_and_discount": "F(T) = S exp((r(T) - q) T), DF(T) = exp(-r(T) T), funding spread 0",
            "seed": "int(YYYYMMDD) of the launch date",
        },
        "data_ranges_available": inputs.ranges(),
        "data_ranges_used": {
            "launches": {"first": info["first_launch"], "last": info["last_launch"], "n": info["n_launches"]},
            "sx5e_last_observation_date": summary["launches"]["last_maturity_date_used"],
            "vstoxx": {"first_launch": info["first_launch"], "last_launch": info["last_launch"], "columns_used": info["vol_source_counts"], "n_spikes_rejected": len(spikes)},
            "zero_curve": {"first_curve_date": frame["curve_date"].min().date().isoformat(), "last_curve_date": frame["curve_date"].max().date().isoformat(), "curve": H.ECB_CURVE},
            "dividend_sources": info["dividend_source_ranges"],
        },
        "launches": {**info, **summary["launches"]},
        "mc": {
            "n_paths": int(args.n_paths),
            "antithetic": True,
            "seed_rule": "int(YYYYMMDD) of the launch date",
            "target_price": TARGET_PRICE,
            "coupon_stderr_bp": hc["coupon_stderr_bp"],
            "wall_time_solve_s": info["wall_time_solve_s"],
        },
        "historical_coupon": hc,
        "coupon_independent": summary["coupon_independent"],
        "irr": summary["irr"],
        "by_launch_year": summary["by_launch_year"],
        "coupon_vs_irr": cv,
        "drivers": dr,
        "bias": bias,
        "monthly_series": H.monthly_series(frame, spec),
        "figures": [f"results/figures/{f}" for f in FIGURES],
        "wall_time_s": time.perf_counter() - t_start,
    }
    path = save_metrics("backtest_historical_terms", metrics)

    fig_coupon_series(frame, spec, coupon)
    fig_irr_comparison(frame, coupon)
    fig_coupon_vs_irr(frame, coupon)

    ih, ifx = summary["irr"]["historical_coupon"], summary["irr"]["fixed_today_coupon"]
    print(f"fixed coupon {coupon:.4f} ({coupon_source}); {info['n_launches']} launches {info['first_launch']} to {info['last_launch']}; solve {info['wall_time_solve_s']:.0f} s")
    print(f"historical coupon: mean {100 * hc['mean']:.2f}% min {100 * hc['min']:.2f}% ({hc['date_of_min']}) max {100 * hc['max']:.2f}% ({hc['date_of_max']}); share above today's local-vol quote {100 * hc['share_above_today']:.1f}%")
    if hc["share_above_proxy_today"] is not None:
        print(
            f"like for like (same proxy on today's market, {100 * hc['proxy_today_coupon']:.2f}%): share above {100 * hc['share_above_proxy_today']:.1f}%, "
            f"mean {hc['mean_minus_proxy_today_bp']:+.0f} bp (SE {hc['mean_minus_proxy_today_bp_stderr']:.1f}), median {hc['median_minus_proxy_today_bp']:+.0f} bp"
        )
    else:
        print(f"like for like: {hc['like_for_like_unavailable_reason']}")
    print(f"IRR historical coupon: mean {100 * ih['mean']:.2f}% median {100 * ih['median']:.2f}% p5 {100 * ih['p5']:.2f}% p95 {100 * ih['p95']:.2f}% negative {100 * ih['share_negative']:.1f}%")
    print(f"IRR fixed coupon:      mean {100 * ifx['mean']:.2f}% median {100 * ifx['median']:.2f}% p5 {100 * ifx['p5']:.2f}% p95 {100 * ifx['p95']:.2f}% negative {100 * ifx['share_negative']:.1f}%")
    print(f"corr(coupon, IRR hist) Pearson {cv['pearson_coupon_vs_irr_historical']:+.3f} Spearman {cv['spearman_coupon_vs_irr_historical']:+.3f}; corr(coupon, IRR fixed) {cv['pearson_coupon_vs_irr_fixed']:+.3f}")
    for line in cv["reading"]:
        print("  " + line)
    if bias.get("available"):
        for line in bias["statement"]:
            print("  " + line)
    else:
        print(f"bias: {bias['reason']}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
