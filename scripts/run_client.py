"""Client view of the reference note: scenario table, IRR under Q, note against the index and a bond over the same holding periods, breakeven.

Usage: uv run python scripts/run_client.py

Writes results/metrics/client.json and results/figures/client_{payoff,irr_vs_index}.png (autocall.analysis.client).
Inputs: the market snapshot (autocall.market.load_market); the quoted coupon of results/metrics/pricing.json, which must have
the same valuation date (run scripts/run_pricing.py first); the processed SX5E, SX5T and STOXX distribution-point files; and
data/processed/ecb_yield_curve.csv for the bond. Nothing dated after the valuation date is read. A missing total-return input
leaves vs_index.total_return null with the reason; a missing curve leaves vs_bond null.
"""

from __future__ import annotations

import json
import os
import time

import matplotlib.dates as mdates
import numpy as np

from autocall.analysis import client as C
from autocall.analysis.config import BASE_SPEC, REFERENCE_MC
from autocall.analysis.pricer import discount_factors, simulate_perf
from autocall.analysis.pricing import curve_zero_rate, load_reference_rates, lowest_quoted_moneyness, parity_zero_rate
from autocall.market import load_market
from autocall.plotting import GREY, INDIGO, INK, ROSE, TEAL, TWO_COL, label_lines, plt
from autocall.product import AutocallSpec, cashflow_components
from autocall.results import figure_path, load_metrics, save_metrics

GENERATED_BY = "scripts/run_client.py"


def loadavg() -> list[float]:
    return [round(v, 2) for v in os.getloadavg()]


def read_metrics(name: str, attempts: int = 3) -> dict | None:
    """A metrics file of another script, or None when absent; a file caught mid-write (parse error) is read again."""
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


def resolve_coupon(valuation_date: str) -> tuple[float, str]:
    """pricing.json's quoted coupon (fallback: solved) for this valuation date; SystemExit when absent or of another date."""
    p = read_metrics("pricing")
    if p is None:
        raise SystemExit("error: results/metrics/pricing.json not found: run scripts/run_pricing.py first (the client view uses the quoted coupon)")
    if p.get("valuation_date") != valuation_date:
        raise SystemExit(f"error: results/metrics/pricing.json is of {p.get('valuation_date')}, the market snapshot of {valuation_date}: re-run scripts/run_pricing.py on this snapshot first")
    for key in ("coupon_quoted", "coupon_solved"):
        v = p.get(key)
        if isinstance(v, (int, float)) and np.isfinite(v) and v > 0:
            return float(v), f"results/metrics/pricing.json: {key}"
    raise SystemExit("error: results/metrics/pricing.json has no positive coupon_quoted or coupon_solved")


def spec_terms(spec: AutocallSpec) -> dict:
    return {k: getattr(spec, k) for k in ("maturity_years", "obs_per_year", "autocall_trigger", "trigger_step_down", "first_call_obs", "coupon_barrier", "memory", "protection_barrier")}


# Figures
def payoff_curves(spec: AutocallSpec, coupon: float, x: np.ndarray) -> dict:
    """Amounts paid against the index level x: at maturity for two coupon histories, and at a call at each observation."""
    n = spec.n_obs
    out = {}
    for name, level in (("maturity_no_coupon_before", C.MISSED_COUPON_LEVEL), ("maturity_coupon_every_year", C.COUPON_ZONE_LEVEL)):
        perf = np.full((x.size, n), level)
        perf[:, -1] = x
        cf = cashflow_components(perf, spec).cashflows(spec, coupon)
        out[name] = cf[:, -1] if name == "maturity_coupon_every_year" else cf.sum(axis=1)
    for k in range(spec.first_call_obs, n):
        perf = np.full((x.size, n), C.MISSED_COUPON_LEVEL)  # no coupon before k: memory pays them at the call
        perf[:, k - 1 :] = x[:, None]
        comps = cashflow_components(perf, spec)
        out[f"call_{k}"] = comps.cashflows(spec, coupon)[:, :k].sum(axis=1)  # total received up to observation k
        out[f"call_{k}_called"] = comps.end_obs == k - 1
    return out


def ink_labels(texts: list) -> None:
    """Reference lines are drawn in GREY; their labels in INK, which reads at 7.5 pt."""
    for t in texts:
        t.set_color(INK)


def fig_payoff(spec: AutocallSpec, coupon: float, name: str) -> str:
    x = np.linspace(0.2, 1.6, 561)
    c = payoff_curves(spec, coupon, x)
    fig, axes = plt.subplots(1, 2, figsize=TWO_COL, layout="constrained")
    ax = axes[0]
    ax.plot(100 * x, 100 * x, color=GREY, ls="--", label="index")
    # below the coupon barrier both histories pay the same: the second curve starts at the barrier
    every, at_end = c["maturity_coupon_every_year"], c["maturity_no_coupon_before"]
    ax.plot(100 * x, 100 * every, color=INDIGO)
    above = x >= spec.coupon_barrier
    ax.plot(100 * x[above], 100 * at_end[above], color=ROSE)
    # labels end where their line starts, above the payoff and left of the barrier: the index line is still below there
    right = 100 * spec.coupon_barrier - 2
    ax.text(right, 100 * at_end[-1] + 1, "all coupons at maturity", color=ROSE, fontsize=7.5, ha="right", va="bottom")
    ax.text(right, 100 * every[-1] + 1, "coupons paid yearly", color=INDIGO, fontsize=7.5, ha="right", va="bottom")
    for lvl, lab, side in ((spec.protection_barrier, "protection", "right"), (spec.coupon_barrier, "coupon barrier", "left")):
        top = 100 * np.interp(lvl, x, every)
        ax.vlines(100 * lvl, 0, top, color=GREY, lw=0.6, ls=":")
        ax.text(100 * lvl + (1.5 if side == "left" else -1.5), 4, f"{lab} {lvl:.0%}", color=GREY, fontsize=7, ha=side)
    ax.set_xlabel("Index at maturity (% of initial)")
    ax.set_ylabel("Paid at maturity (% of notional)")
    ax.set_ylim(0, 165)
    ink_labels(label_lines(ax, at={"index": 148}, fontsize=7.5))
    ax = axes[1]
    ax.plot(100 * x, 100 * x, color=GREY, ls="--", label="index")
    for k in range(spec.first_call_obs, spec.n_obs):
        called = c[f"call_{k}_called"]
        ax.plot(100 * x[called], 100 * c[f"call_{k}"][called], color=INDIGO, label=f"year {k}")
    ax.axvline(100 * spec.autocall_trigger, color=GREY, lw=0.6, ls=":")
    ax.text(100 * spec.autocall_trigger + 1.5, 0.03, f"call trigger {spec.autocall_trigger:.0%}", transform=ax.get_xaxis_transform(), color=GREY, fontsize=7)
    ax.set_xlabel("Index at the observation (% of initial)")
    ax.set_ylabel("Total received if called (% of notional)")
    ax.set_xlim(60, 160)
    ax.set_ylim(50, 165)  # starting both axes at 60 puts the two first tick labels on top of each other
    texts = label_lines(ax, at={"index": 75, **{f"year {k}": 145 for k in range(spec.first_call_obs, spec.n_obs)}}, fontsize=7.5)
    ink_labels([t for t in texts if t.get_text() == "index"])
    fig.savefig(figure_path(name))
    plt.close(fig)
    return f"results/figures/{name}"


def fig_irr_vs_index(table, has_tr: bool, name: str) -> str:
    alt = "index_total_return_irr" if has_tr else "index_price_irr"
    alt_label = "Index total return" if has_tr else "Index price return"
    fig, axes = plt.subplots(1, 2, figsize=TWO_COL, layout="constrained")
    ax = axes[0]
    groups = [
        (table["called"], INDIGO, "called"),
        (~table["called"] & ~table["capital_loss"], TEAL, "matured at 100%"),
        (table["capital_loss"], ROSE, "capital loss"),
    ]
    for mask, color, label in groups:
        d = table[mask]
        ax.scatter(100 * d[alt], 100 * d["irr"], s=2, color=color, linewidths=0, label=label)
    # a few launches before strong rallies stretch the index axis to 70% a year; the note pays its flat coupon there
    lo = 100 * min(table[alt].min(), table["irr"].min())
    hi = 100 * float(table[alt].quantile(0.99))
    diagonal = np.linspace(lo, hi, 50)
    ax.plot(diagonal, diagonal, color=GREY, ls="--", label="y = x")
    ax.set_xlim(lo - 1, hi + 1)
    ax.set_xlabel(f"{alt_label} (% p.a.)")
    ax.set_ylabel("Note IRR (% p.a.)")
    ink_labels(label_lines(ax, at={"y = x": 0.7 * hi}, fontsize=7.5))
    ax = axes[1]
    diff = 1e2 * (table["irr"] - table[alt])
    for mask, color, label in groups:
        ax.scatter(table["launch_date"][mask], diff[mask], s=1.5, color=color, linewidths=0)
    ax.axhline(0, color=GREY, lw=0.5)
    # both panels colour the launches the same way: one key above them, clear of the points
    handles, names = axes[0].get_legend_handles_labels()
    keep = [i for i, n in enumerate(names) if n != "y = x"]
    fig.legend([handles[i] for i in keep], [names[i] for i in keep], loc="outside upper center", ncol=len(keep), markerscale=2.5, handletextpad=0.2)
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.set_xlabel("Launch date")
    ax.set_ylabel(f"IRR minus {'total' if has_tr else 'price'} return (% p.a.)")
    fig.savefig(figure_path(name))
    plt.close(fig)
    return f"results/figures/{name}"


def build_assumptions(m: dict) -> list[str]:
    s = m["settings"]
    vi, vb = m["vs_index"], m["vs_bond"]
    out = [
        f"Coupon {100 * s['coupon_rate']:.2f}% ({s['coupon_source']}), the reference terms of autocall.analysis.config.BASE_SPEC; every block uses this coupon. Cash flows come from autocall.product.cashflow_components and IRRs from "
        "autocall.backtest.irr: effective annual rate for an investor paying 100% at the start, no fees, no tax, no issuer default.",
        "scenario_table: archetypal deterministic paths, not probabilities. Called at k: index at "
        f"{C.COUPON_ZONE_LEVEL:.0%} before (coupon, no call) and {C.CALL_LEVEL:.0%} at k; after missed coupons: {C.MISSED_COUPON_LEVEL:.0%} before; maturity rows: flat paths at the stated level. "
        "Model times (years from the strike, observations on anniversaries, payment on the observation date). The index column is the price index held over the same period on the same path (no dividends).",
        f"irr_q is {C.RISK_NEUTRAL_LABEL}: IRRs of the local-vol paths of the snapshot ({s['mc']['n_paths']:,} antithetic paths, {s['mc']['steps_per_year']} steps a year, seed {s['mc']['seed']}). Under Q every asset "
        "earns the risk-free rate, so the mean IRR is not the return a client should expect, and averaging IRRs over notes of different lives is not a valuation. yield_spread_to_curve is the valuation-consistent "
        "reading: the constant spread over the discount curve at which the expected cash flows are worth the 100% paid (negative because the model value at the coupon is below par). mean_minus_zero_5y is "
        "descriptive, not a Q identity: the mean of the path IRRs rises with the coupon and is not pinned to the zero rate (at the coupon that makes the note worth par it lies above it), so a mean "
        "close to the zero rate is not a fair-value statement. Quantile standard errors "
        "come from 20 blocks of antithetic pairs. The lowest quantiles are set by paths that end below the lowest strike kept in the surface fit on the expiry nearest to 5 years "
        "(irr_q.left_wing.expiry_years; strike over the initial level with that expiry's forward), where the surface is extrapolated "
        "(irr_q.left_wing lists them): they are a property of the extrapolation, not of quoted options.",
        "vs_index: one launch per trading day on the calendar common to the SX5E price index and the chained total-return series of autocall.backtest.history (SX5T, the NET return index, up to its last date before "
        "the STOXX dividend file starts; SX5E price plus the STOXX distribution points, gross, after it; level continuous at the switch, return basis not). Launches whose scheduled window holds a calendar gap "
        "are dropped (vs_index.launches.n_excluded_discontinuity). The note IRR and the index returns use the same launch date, end date (call or maturity) and ACT/365 life: identical holding periods. "
        "The index is held to the note's end date; what a client does with the proceeds of an early call is not modelled. An IRR higher by more than "
        f"{C.IRR_TIE_TOLERANCE:g} a year counts as better; closer IRRs are ties (share_equal): a capital loss with no coupon ever paid pays exactly the price index, and only root-finder noise "
        "would separate the two.",
        f"One history with overlapping windows: {vi['launches']['n_launches']:,} launches are about {vi['launches']['effective_independent_windows']:.1f} independent windows of {BASE_SPEC.maturity_years} years; "
        "shares are descriptive, not probabilities. Today's coupon is replayed on every launch: a note actually issued in 1990, 2005 or 2015 would have carried the coupon of its own market (see "
        "results/metrics/backtest_historical_terms.json for re-struck coupons). SX5E values before 1998-02-26 are STOXX back-calculations.",
    ]
    if vb.get("computed"):
        out.append(
            f"vs_bond: a zero-coupon bond bought at launch on the ECB AAA zero curve of that day (sovereign proxy, continuously compounded as published) plus an issuer spread s in {list(s['issuer_spreads'])} "
            "(stated inputs, not measured; the same s for every date), yield exp(z + s) - 1. five_year_zero holds the bond of the note's scheduled maturity (the ex-ante alternative); holding_period_zero the zero that "
            "matures on the note's own end date (same holding period; its tenor is known only ex post). Launches without a curve row on their own date are dropped, never filled from a neighbouring date. "
            "Rates were far lower over most of the sample than on the valuation date while the coupon is today's, which flatters the note against the bond; the comparison carries no credit loss on either side."
        )
    else:
        out.append(f"vs_bond not computed: {vb.get('reason')}")
    out.append(
        "breakeven: the note's maturity payment above the coupon barrier is fixed, so the price index matches its IRR at P* = (1 + IRR)^T; below the protection barrier the note pays the index performance, "
        "so with no coupon received before it equals the price index (and trails the total-return index by the dividends), while with a coupon received every year it beats the price index at every "
        "final level below P*. Called at k: the note wins when the index's annualised total return over the k years is below the note's IRR."
    )
    out.append("Timings are wall-clock on a machine shared with other processes, with os.getloadavg() (1, 5, 15 minutes) at start and end: indicative.")
    return out


def main() -> None:
    t0, load0 = time.perf_counter(), loadavg()
    market = load_market()
    vd = market.valuation_date
    vd_iso = vd.isoformat()
    coupon, coupon_source = resolve_coupon(vd_iso)
    spec = BASE_SPEC.with_(coupon_rate=coupon)
    print(f"valuation date {vd_iso}, coupon {100 * coupon:.2f}% ({coupon_source})", flush=True)

    scenarios = C.scenario_table(spec, coupon)

    t_q = time.perf_counter()
    perf = simulate_perf(market, BASE_SPEC, "local_vol", mc=REFERENCE_MC)
    df = discount_factors(market, BASE_SPEC)
    z5 = parity_zero_rate(market, float(BASE_SPEC.maturity_years))
    wing, t_near = None, None
    if market.quotes is not None:  # a compact record keeps no quotes: the lowest fitted strike is then unknown
        t_mat = float(BASE_SPEC.maturity_years)
        expiries = np.asarray(market.quotes.T, dtype=float)
        t_near = float(expiries[np.argmin(np.abs(expiries - t_mat))])  # the expiry lowest_quoted_moneyness reads
        # k = ln(K / F(T)) on that expiry, so the strike level uses that expiry's own forward
        wing = float(market.fwd(t_near) * np.exp(lowest_quoted_moneyness(market, t_mat)) / market.spot)
    irr_q = C.irr_distribution(perf, BASE_SPEC, coupon, df, bool(REFERENCE_MC["antithetic"]), z5, lowest_fitted_level=wing)
    if wing is None:
        irr_q["left_wing_unavailable_reason"] = "the market record of this date is compact (no quotes): the lowest fitted strike is unknown"
    else:
        irr_q["left_wing"]["expiry_years"] = t_near
    rates = load_reference_rates(vd)
    aaa5 = curve_zero_rate(rates.get("aaa"), float(BASE_SPEC.maturity_years))
    irr_q["zero_rate_5y"]["source"] = "parity-implied discount curve of the snapshot (the curve the note is priced on)"
    irr_q["ecb_aaa_zero_rate_5y"] = (
        {"continuous": aaa5, "effective_annual": C.effective_annual(aaa5), "mean_minus": {"value": irr_q["mean"]["value"] - C.effective_annual(aaa5), "stderr": irr_q["mean"]["stderr"]}}
        if aaa5 is not None
        else {"continuous": None, "reason": (rates.get("aaa") or {}).get("reason", "ECB AAA curve unavailable")}
    )
    irr_q["seconds"] = time.perf_counter() - t_q
    print(f"irr_q: mean {100 * irr_q['mean']['value']:.3f}% (SE {1e4 * irr_q['mean']['stderr']:.2f} bp), p_negative {irr_q['p_negative']['value']:.4f}, spread to curve {irr_q['yield_spread_to_curve']['value_bp']:.1f} bp", flush=True)

    inputs = C.history_inputs(vd)
    vs_index, table = C.index_comparison(inputs, spec, coupon)
    vs_index["holding_period_rule"] = "note IRR and index returns over the same launch date, end date (call or maturity) and ACT/365 life of each backtest row"
    vs_index["reading"] = "one history with overlapping windows; today's coupon replayed on every launch; shares are descriptive, not probabilities"

    curve, curve_info = C.read_aaa_curve(vd)
    if curve is None:
        vs_bond = {"computed": False, "reason": curve_info["reason"]}
    else:
        vs_bond = {"computed": True, "curve": curve_info, **C.bond_comparison(table, curve, spec)}
        vs_bond["reading"] = "rates far lower than today over most launches while the coupon is today's: the share flatters the note; no credit loss on either side"

    be = C.breakeven(spec, coupon, float(market.spot))

    m = {
        "valuation_date": vd_iso,
        "settings": {
            "coupon_rate": coupon,
            "coupon_source": coupon_source,
            "spec": spec_terms(BASE_SPEC),
            "mc": {k: REFERENCE_MC[k] for k in ("n_paths", "steps_per_year", "seed", "antithetic")},
            "model": "local_vol",
            "q_quantiles": list(C.Q_QUANTILES),
            "issuer_spreads": list(C.ISSUER_SPREADS),
            "bond_tenor_years": C.BOND_TENOR_YEARS,
            "scenario_levels": {"call": C.CALL_LEVEL, "coupon_zone": C.COUPON_ZONE_LEVEL, "missed_coupon": C.MISSED_COUPON_LEVEL, "maturity_bands": C.MATURITY_BAND_LEVELS, "loss": list(C.LOSS_LEVELS)},
            "spot": float(market.spot),
        },
        "scenario_table": scenarios,
        "irr_q": irr_q,
        "vs_index": vs_index,
        "vs_bond": vs_bond,
        "breakeven": be,
    }
    m["figures"] = [fig_payoff(BASE_SPEC, coupon, "client_payoff.png"), fig_irr_vs_index(table, inputs["total_return"] is not None, "client_irr_vs_index.png")]
    m["assumptions"] = build_assumptions(m)
    m["generated_by"] = GENERATED_BY
    m["runtime"] = {"seconds": time.perf_counter() - t0, "loadavg_1_5_15_at_start": load0, "loadavg_1_5_15_at_end": loadavg(), "note": "wall time on a shared machine: indicative"}
    path = save_metrics("client", m, inputs=C.input_fingerprints(C.input_files(vd)))

    tr = vs_index["total_return"]
    print(f"vs_index: {vs_index['launches']['n_launches']} launches; note better than total return {tr['share_note_better']:.3f}, than price {vs_index['price_index']['share_note_better']:.3f}" if tr else "vs_index: total return unavailable")
    print(f"wrote {path} in {m['runtime']['seconds']:.1f} s (load {m['runtime']['loadavg_1_5_15_at_start']} -> {m['runtime']['loadavg_1_5_15_at_end']})")


if __name__ == "__main__":
    main()
