"""Layout of the app: sidebar, About, and one function per tab. Numbers come from `state`, figures from `charts`."""

from __future__ import annotations

import dataclasses
import math
import pickle
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import streamlit as st

import charts
import state
from autocall.analysis.config import BASE_SPEC, REFERENCE_MC, TARGET_PRICE
from autocall.analysis.pricer import DEFAULT_BUMPS, atm_forward_vol
from autocall.market import MarketSnapshot
from autocall.market.curves import implied_div_yield
from autocall.market.snapshot import STALE_THRESHOLD_BUSINESS_DAYS
from autocall.product import AutocallSpec
from autocall.refresh_contract import RUNNING_STALE_HOURS
from state import INDEX, WORSTOF, Basket, Inputs

FREQUENCIES = {1: "Annual", 2: "Semi-annual", 4: "Quarterly"}
PATH_OPTIONS = [50_000, 100_000, 200_000, 400_000]
COUPON_PUBLISHED = "Published quote (results/metrics/pricing.json)"
COUPON_RULE = "Solved, rounded down to 5 bp"
COUPON_CUSTOM = "Custom"
HEDGE_LABEL = "Bank hedge (FESX per 10m)"
MODE_KEY, MODE_SEEN_KEY = "coupon_mode", "coupon_reference_seen"  # session keys: coupon radio, "reference comparable last run"
NOTIONAL = state.NOTIONAL
TABS = ["Pricing", "Compare", "History", "Risk", "Market", "Surrogate"]
TAB_KEY = "main_tab"  # session key of the tab bar (keyed so that a button can open a tab)
SURROGATE_TAB = "Surrogate"
CURVE_TITLE = "Coupon against correlation"  # subheader of the Surrogate tab the correlation warning points to
WINDOW_KEY = "basket_window"
VOL_RANGE, CORR_RANGE = (5.0, 80.0), (0.0, 1.0)  # bounds of the worst-of inputs (vol in %)
RATE_RANGE, DIV_RANGE = (-1.0, 8.0), (0.0, 8.0)  # bounds of the worst-of rate and dividend yield (%)
# Session keys of the worst-of inputs, kept apart from the widgets so they survive a run that does not render them.
# VOL_SOURCE / CORR_SOURCE: window followed, or WINDOW_MANUAL once typed; RATE_TYPED / DIV_TYPED: typed, not the
# snapshot's 5y value; SAVED_KEY: last widget values.
VOL_SOURCE, CORR_SOURCE = "basket_vol_source", "basket_corr_source"
RATE_TYPED, DIV_TYPED = "basket_rate_typed", "basket_div_typed"
SAVED_KEY = "basket_saved"
TWO_SE = 2.0  # a Monte Carlo difference smaller than two standard errors is reported as not resolved


def pct(x: float, digits: int = 2) -> str:
    return f"{100.0 * x:.{digits}f}%"


def bp(x: float, digits: int = 1) -> str:
    return f"{1e4 * x:.{digits}f} bp"


def se_pt(x: float) -> str:
    """Standard error of a quantity in % of notional, in percentage points."""
    return f"{100.0 * x:.3f} pt"


def table(frame: pd.DataFrame, index: bool = False) -> None:
    st.table(frame if index else frame.reset_index(drop=True), hide_index=not index)


def underlying_labels(market: MarketSnapshot) -> dict:
    return {
        INDEX: f"Euro Stoxx 50 (local vol, calibrated {market.valuation_date.isoformat()})",
        WORSTOF: "Worst-of TotalEnergies / LVMH / Sanofi (Black-Scholes)",
    }


# Sidebar
def sidebar(market: MarketSnapshot, market_key: tuple | None = None) -> Inputs:
    """Product terms and Monte Carlo settings. Defaults of the index note: BASE_SPEC and TARGET_PRICE.

    `market_key` is the cache key of `market` (`state.LiveMarket.source`); None reads the live one.
    """
    sb = st.sidebar
    sb.header("Product terms")
    info = state.surrogate_info()
    trained = f"; the surrogate network is trained on {info['domain']['maturity'][0]:g} to {info['domain']['maturity'][1]:g} years" if info else ""
    labels = underlying_labels(market)
    underlying = sb.radio(
        "Underlying", [INDEX, WORSTOF], format_func=labels.get, key="underlying",
        help="Euro Stoxx 50: local-volatility model calibrated to Eurex option settlements. Worst-of: the weakest of TotalEnergies, LVMH and Sanofi "
        "under multi-asset Black-Scholes; there are no single-stock options in the data, so its volatilities and correlation are realised values.",
    )
    maturity = sb.slider(
        "Maturity (years)", 2, 9, BASE_SPEC.maturity_years, key="maturity",
        help=f"The snapshot has listed expiries up to {market.quotes.T.max():.1f} years{trained}.",
    )
    obs = sb.selectbox(
        "Observation frequency", list(FREQUENCIES), format_func=FREQUENCIES.get, index=list(FREQUENCIES).index(BASE_SPEC.obs_per_year), key="obs_per_year",
        help="How often the underlying is observed for early redemption and for the coupon. Quarterly observation gives more call and coupon dates over the same maturity.",
    )
    trigger = sb.slider(
        "Autocall trigger (% of initial)", 50, 130, round(100 * BASE_SPEC.autocall_trigger), key="trigger",
        help="At an observation date, if the underlying is at or above this level (% of its initial level) the note is repaid at par plus the coupon and ends.",
    )
    step_down = sb.number_input(
        "Trigger step-down per observation (points)", 0.0, 10.0, 100.0 * BASE_SPEC.trigger_step_down, 0.5, format="%.1f", key="step_down",
        help="Points by which the trigger falls at each observation after the first callable one. 0 keeps it flat; a falling trigger makes early redemption more likely.",
    )
    first_call = _noncall_widget(sb, maturity, obs)
    coupon_barrier = sb.slider(
        "Coupon barrier (% of initial)", 30, 100, round(100 * BASE_SPEC.coupon_barrier), key="coupon_barrier",
        help="The conditional coupon is paid at an observation date only if the underlying is at or above this level (% of its initial level).",
    )
    memory = sb.toggle(
        "Memory (missed coupons are paid later)", BASE_SPEC.memory, key="memory",
        help="With memory, coupons missed on earlier dates are paid together with the next coupon that is earned. It costs coupon rate: switch it off to see by how much.",
    )
    protection = sb.slider(
        "Protection barrier (% of initial, at maturity)", 30, 100, round(100 * BASE_SPEC.protection_barrier), key="protection",
        help="European barrier, observed at maturity only. At or above it the investor gets 100% back; below it the investor bears the underlying's loss one for one.",
    )
    target = sb.slider(
        "Target model value (% of notional)", 90.0, 100.0, round(100.0 * TARGET_PRICE, 1), 0.1, format="%.1f", key="target_price",
        help="The note is issued at par (100% of notional); the coupon is solved so that the model value equals this target. "
        "The gap between par and the model value is the issuer margin, distribution included.",
    )
    funding_bp = sb.number_input(
        "Issuer funding spread (bp)", 0, 300, 0, 5, key="funding_bp",
        help="Spread over the market curve at which the issuer discounts the note's cash flows (continuously compounded). 0 discounts on the market curve.",
    )
    n_paths = sb.select_slider(
        "Monte Carlo paths", PATH_OPTIONS, 100_000, format_func=lambda n: f"{n // 1000}k", key="n_paths",
        help="Paths of the live runs on this page. More paths narrow the standard error shown next to every Monte Carlo figure and slow the page down.",
    )
    seed = sb.number_input(
        "Seed", 0, 2**31 - 1, REFERENCE_MC["seed"], 1, key="seed",
        help="Random seed of the Monte Carlo. The same seed re-uses the same random numbers, so a changed barrier or coupon is priced on the same paths.",
    )

    basket = None
    if underlying == WORSTOF:
        basket = _basket_inputs(sb, market)

    spec = AutocallSpec(
        maturity_years=maturity,
        obs_per_year=obs,
        autocall_trigger=trigger / 100.0,
        trigger_step_down=step_down / 100.0,
        first_call_obs=first_call,
        coupon_rate=BASE_SPEC.coupon_rate,
        coupon_barrier=coupon_barrier / 100.0,
        memory=bool(memory),
        protection_barrier=protection / 100.0,
    )
    market_key = market_key if market_key is not None else state.market_source()
    return Inputs(underlying, spec, target / 100.0, funding_bp * 1e-4, int(n_paths), int(seed), basket, market_key)


NONCALL_KEY, NONCALL_SAVED_KEY, NONCALL_NOTE_KEY, NONCALL_GRID_KEY = "noncall_months", "noncall_months_saved", "noncall_months_note", "noncall_months_grid"
# Session keys: the slider, its last value, the note about an automatic move, and the (maturity, frequency) of that note.


def _forget_noncall_note() -> None:
    """Clears the note about an automatic move once the user picks a value."""
    st.session_state.pop(NONCALL_NOTE_KEY, None)


def _noncall_widget(sb, maturity: int, obs: int) -> int:
    """Non-call period slider in months, kept across a change of frequency or maturity (observation 19 is month 57 of a
    quarterly note and does not exist in an annual one), snapped to the nearest valid value. Returns the first callable
    observation. A 2-year annual note has a single value, shown as text.
    """
    ss, options, unit = st.session_state, state.noncall_options(maturity, obs), 12 // obs
    if ss.get(NONCALL_GRID_KEY) != (maturity, obs):
        ss.pop(NONCALL_NOTE_KEY, None)  # a note about an earlier move says nothing about this grid
        ss[NONCALL_GRID_KEY] = (maturity, obs)
    wanted = int(ss.get(NONCALL_KEY, ss.get(NONCALL_SAVED_KEY, state.noncall_months(BASE_SPEC))))
    months = state.snap_months(wanted, options)
    if months != wanted:
        ss[NONCALL_NOTE_KEY] = (
            f"The non-call period moved from {wanted} to {months} months: a {maturity}-year {FREQUENCIES[obs].lower()} note can first be called "
            f"after {options[0]} to {options[-1]} months, in steps of {unit}."
        )
    ss[NONCALL_KEY] = months  # set before the widget is created
    help_text = (
        f"Months before the first date on which the note can be called early: observation k falls {unit} x k months after issue, so {unit} months "
        f"means callable from the first observation. Kept when the frequency or the maturity changes, moved to the nearest valid value if needed."
    )
    if len(options) == 1:
        sb.markdown(f"**Non-call period (months):** {months}", help=help_text + " A note of this maturity and frequency has a single callable date before maturity.")
    else:
        months = sb.select_slider("Non-call period (months)", options, key=NONCALL_KEY, on_change=_forget_noncall_note, help=help_text)
    ss[NONCALL_SAVED_KEY] = months
    sb.caption(f"First callable date: month {months} (observation {months // unit}).")
    if ss.get(NONCALL_NOTE_KEY):
        sb.caption(ss[NONCALL_NOTE_KEY])
    return months // unit


def window_labels(asof: str) -> dict:
    """Options of the worst-of input source; the dates of each realised window (cut at `asof`) come from the data."""
    windows = state.realised_windows(asof)
    full, recent = windows[state.WINDOW_LONGEST], windows[state.WINDOW_RECENT]
    return {
        state.WINDOW_LONGEST: f"Realised, longest window in the data ({full['start']} to {full['end']})",
        state.WINDOW_RECENT: f"Realised, last {state.REALISED_YEARS} years ({recent['start']} to {recent['end']})",
        state.WINDOW_MANUAL: "Manual",
    }


def _clip(x: float, bounds: tuple[float, float]) -> float:
    return min(max(x, bounds[0]), bounds[1])


def window_widget_values(window: str, asof: str) -> dict:
    """Widget values (vols in %, 0.1 point; correlation, 0.01) of a realised window cut at `asof`, inside the widget bounds."""
    est = state.realised_basket(window, asof)
    values = {f"vol_{i}": _clip(round(100.0 * v, 1), VOL_RANGE) for i, v in enumerate(est["vols"])}
    values["corr"] = _clip(round(est["corr"], 2), CORR_RANGE)
    return values


def _load_window(asof: str) -> None:
    """Source selector: a realised window (cut at `asof`) drives the vols and the correlation from now on; Manual keeps their
    values but marks both as typed.
    """
    window = st.session_state[WINDOW_KEY]
    st.session_state[VOL_SOURCE] = st.session_state[CORR_SOURCE] = window
    if window != state.WINDOW_MANUAL:
        st.session_state.update(window_widget_values(window, asof))


def _mark_manual(source_key: str) -> None:
    """on_change of a vol or of the correlation: that input no longer follows a window."""
    st.session_state[source_key] = state.WINDOW_MANUAL


def _mark_typed(flag_key: str) -> None:
    """on_change of the rate (RATE_TYPED) or of the dividend yield (DIV_TYPED)."""
    st.session_state[flag_key] = True


def _seed_basket_widgets(n: int, rate_default: float, div_default: float, asof: str) -> None:
    """Values of the worst-of widgets before they are created: Streamlit drops a widget's state in a run that does not render
    it (index selected). A typed input is restored from SAVED_KEY; the others follow their window or the snapshot's 5y value.
    """
    ss = st.session_state
    ss.setdefault(VOL_SOURCE, state.WINDOW_LONGEST)  # first run: the longest realised window
    ss.setdefault(CORR_SOURCE, state.WINDOW_LONGEST)
    saved, fallback = ss.get(SAVED_KEY, {}), window_widget_values(state.WINDOW_LONGEST, asof)
    groups = ((VOL_SOURCE, [f"vol_{i}" for i in range(n)]), (CORR_SOURCE, ["corr"]))
    for source_key, keys in groups:
        window = ss[source_key]
        values = window_widget_values(window, asof) if window != state.WINDOW_MANUAL else None
        for key in keys:
            if values is not None:
                ss[key] = values[key]
            elif key not in ss:
                ss[key] = saved.get(key, fallback[key])
    for key, flag, default in (("rate", RATE_TYPED, rate_default), ("div", DIV_TYPED, div_default)):
        if not ss.get(flag):
            ss[key] = default
        elif key not in ss:
            ss[key] = saved.get(key, default)
    ss[WINDOW_KEY] = ss[VOL_SOURCE] if ss[VOL_SOURCE] == ss[CORR_SOURCE] else state.WINDOW_MANUAL


def _window_source(window: str, asof: str, manual: str = "manual input") -> str:
    if window == state.WINDOW_MANUAL:
        return manual
    est = state.realised_basket(window, asof)
    return f"realised from {est['start']} to {est['end']} ({_window_name(window)}), not implied"


def _basket_inputs(sb, market: MarketSnapshot) -> Basket:
    """Worst-of inputs: vols and correlation from a realised window (longest by default) until typed, rate and dividend
    yield from the snapshot's 5y values. A correlation that follows a window is priced as its full pairwise matrix, as in
    sensitivity.json; a typed one is common to every pair.
    """
    sb.header("Worst-of inputs")
    asof = market.valuation_date.isoformat()  # the realised windows stop at the snapshot's date (point in time)
    labels = window_labels(asof)
    tickers = state.realised_basket(state.WINDOW_LONGEST, asof)["tickers"]
    defaults = state.market_defaults(market)
    rate_default = _clip(round(100 * defaults["rate"], 2), RATE_RANGE)
    div_default = _clip(round(100 * defaults["div"], 2), DIV_RANGE)
    _seed_basket_widgets(len(tickers), rate_default, div_default, asof)
    sb.radio(
        "Volatilities and correlation", list(labels), format_func=labels.get, key=WINDOW_KEY, on_change=_load_window, args=(asof,),
        help="Realised statistics of daily log returns (real-world, historical), not implied: the snapshot has no single-stock options. "
        "While a window drives them, the note is priced on its unrounded vols and its full pairwise correlation matrix; the boxes below show them rounded.",
    )
    vol_pct = [
        sb.number_input(
            f"{state.TICKER_NAMES.get(t, t)} volatility (%)", *VOL_RANGE, step=0.5, format="%.1f", key=f"vol_{i}",
            on_change=_mark_manual, args=(VOL_SOURCE,),
            help="Annualised volatility of this stock, in %. Typing a value makes the volatilities manual inputs.",
        )
        for i, t in enumerate(tickers)
    ]
    corr = sb.number_input(
        "Pairwise correlation", *CORR_RANGE, step=0.05, format="%.2f", key="corr", on_change=_mark_manual, args=(CORR_SOURCE,),
        help="Mean pairwise correlation of the three stocks. A realised window prices every pair at its own realised correlation; "
        "typing a value prices one common correlation for every pair.",
    )
    rate_pct = sb.number_input(
        "Risk-free rate (%, continuous)", *RATE_RANGE, step=0.05, format="%.2f", key="rate", on_change=_mark_typed, args=(RATE_TYPED,),
        help="Flat continuously compounded rate used to grow the stocks and to discount. Left alone it is the snapshot's calibrated 5-year zero rate.",
    )
    div_pct = sb.number_input(
        "Dividend yield (%, continuous)", *DIV_RANGE, step=0.05, format="%.2f", key="div", on_change=_mark_typed, args=(DIV_TYPED,),
        help="Flat continuous dividend yield of each stock. Left alone it is the index's implied 5-year dividend yield from the snapshot.",
    )
    st.session_state[SAVED_KEY] = {**{f"vol_{i}": v for i, v in enumerate(vol_pct)}, "corr": corr, "rate": rate_pct, "div": div_pct}
    vols = tuple(v / 100.0 for v in vol_pct)
    vol_window, corr_window = st.session_state[VOL_SOURCE], st.session_state[CORR_SOURCE]
    rate_typed, div_typed = not math.isclose(rate_pct, rate_default, abs_tol=1e-9), not math.isclose(div_pct, div_default, abs_tol=1e-9)
    for flag, typed in ((RATE_TYPED, rate_typed), (DIV_TYPED, div_typed)):
        if not typed:
            st.session_state[flag] = False  # back on the snapshot's value: follow the snapshot again after a refresh
    rate_text = f"typed (the snapshot's 5y zero rate is {rate_default:.2f}%)" if rate_typed else "the calibrated 5y zero rate of the snapshot"
    div_text = (
        f"typed (the snapshot's implied 5y index dividend yield is {div_default:.2f}%)" if div_typed else "the implied 5y index dividend yield of the snapshot"
    )
    vol_note = ", shown rounded to 0.1 vol point (priced unrounded)" if vol_window != state.WINDOW_MANUAL else ""
    corr_note = (
        f"{_window_source(corr_window, asof)}, every pair at its own realised value (the box shows their mean, rounded to 0.01)"
        if corr_window != state.WINDOW_MANUAL
        else "manual input, one common value for every pair"
    )
    sb.caption(
        f"Volatilities: {_window_source(vol_window, asof, 'manual inputs')}{vol_note}. Correlation: {corr_note}. "
        f"Rate: {rate_text}. Dividend yield: {div_text}, the same for each stock. "
        "The coupon is very sensitive to the correlation (see the warning under the coupon and the Surrogate tab)."
    )
    # Inputs that follow a window, or the snapshot, are priced unrounded (the boxes show them rounded); typed ones as typed.
    est_vol = state.realised_basket(vol_window, asof) if vol_window != state.WINDOW_MANUAL else None
    rate = rate_pct / 100.0 if rate_typed else defaults["rate"]
    div = div_pct / 100.0 if div_typed else defaults["div"]
    if corr_window != state.WINDOW_MANUAL:
        est = state.realised_basket(corr_window, asof)
        return Basket(tuple(est_vol["vols"]) if est_vol else vols, est["corr"], rate, div, vol_window, corr_window, rate_typed, div_typed, state.matrix_key(est["matrix"]))
    return Basket(tuple(est_vol["vols"]) if est_vol else vols, float(corr), rate, div, vol_window, corr_window, rate_typed, div_typed)


def window_basket(window: str, asof: str, rate: float, div: float, rate_typed: bool = False, div_typed: bool = False) -> Basket:
    """Worst-of inputs the selector loads for a realised `window` cut at `asof`: unrounded vols, mean pairwise correlation
    (shown) and full pairwise matrix (priced); `rate` and `div` as given.
    """
    est = state.realised_basket(window, asof)
    return Basket(tuple(est["vols"]), est["corr"], rate, div, window, window, rate_typed, div_typed, state.matrix_key(est["matrix"]))


def about(market: MarketSnapshot) -> None:
    with st.expander("About this tool"):
        st.markdown(
            "**Product.** An autocallable note on one underlying (or on the worst performer of three stocks).\n\n"
            "1. At each observation the note is redeemed at par and ends if the underlying is at or above the autocall trigger; "
            "the trigger can step down by a fixed number of points per observation after the first callable one.\n"
            "2. At each observation it pays the periodic coupon if the underlying is at or above the coupon barrier; with memory it also pays every coupon missed so far.\n"
            "3. At maturity, if still alive, it repays par when the underlying is at or above the protection barrier (European, observed at maturity only), "
            "otherwise the investor receives the underlying's performance and loses capital.\n"
            "4. The note is issued at par (100% of notional). The coupon is solved so that the model value equals the target model value; "
            "the gap between par and the model value is the issuer margin, distribution included. "
            "Cash flows are discounted on the market curve plus the issuer funding spread."
        )
        st.markdown(
            f"**Data.** Eurex EURO STOXX 50 option (OESX) daily settlement prices of {market.valuation_date.isoformat()}, spot {market.spot:,.2f}. "
            "History: STOXX price-index file extended with Yahoo ^STOXX50E for the index; Yahoo daily closes (split-adjusted, not dividend-adjusted) for TotalEnergies, LVMH and Sanofi. "
            "Every result on this page is computed live by the code in `src/autocall` or read from `results/metrics`; the text does not quote results. "
            "Monte Carlo figures are shown with their standard error (one s.e.)."
        )
        st.markdown(
            "**Models.** Index: Dupire local volatility from an implied-volatility surface (SVI-theta) fitted to the settlements, simulated with a log-Euler scheme "
            f"({REFERENCE_MC['steps_per_year']} steps a year), forwards and discount factors implied by put-call parity. "
            "Worst-of: correlated multi-asset Black-Scholes, exact at the observation dates, flat rate and dividend yield."
        )
        st.markdown(
            "**Limitations.** Settlement prices are not traded quotes and are treated as mid prices. There are no single-stock implied vols: the worst-of volatilities and "
            "correlation default to realised values (real-world, unstable, not implied), and the index dividend yield and 5y zero rate stand in for the three stocks. "
            "No bid-offer, no issuer credit beyond the flat funding spread, no fees or tax. The history tab replays today's coupon on past data."
        )


# First screen: term sheet and key figures
def term_sheet(inputs: Inputs, market: MarketSnapshot) -> None:
    """The note in term-sheet wording, built from the sidebar's AutocallSpec and the snapshot date only."""
    s, day = inputs.spec, market.valuation_date.isoformat()
    level = lambda x: f"{100 * x:g}%"  # noqa: E731
    underlying = (
        "EURO STOXX 50 index" if inputs.underlying == INDEX
        else "the worst performer of TotalEnergies, LVMH and Sanofi"
    )
    month = 12 // s.obs_per_year * s.first_call_obs
    step = f", then falling by {100 * s.trigger_step_down:g} points at each later observation" if s.trigger_step_down else ""
    memory = "with memory: coupons missed on earlier dates are paid later" if s.memory else "without memory: a missed coupon is lost"
    with st.container(border=True):
        st.markdown(
            f"**Autocall note on {underlying}**, struck at the close of {day} (initial level), issued at par, "
            f"{s.maturity_years} years, {FREQUENCIES[s.obs_per_year].lower()} observations ({s.n_obs} in all).\n\n"
            f"- **Early redemption:** from observation {s.first_call_obs} (month {month}), if the underlying is at or above {level(s.autocall_trigger)} of its initial level{step}, "
            "the note is repaid at 100% plus the coupon and ends.\n"
            f"- **Coupon:** conditional, paid at an observation at or above {level(s.coupon_barrier)} of the initial level, {memory}. "
            f"The rate is solved for a model value of {level(inputs.target_price)} of notional; the gap to par is the issuer margin.\n"
            f"- **At maturity:** at or above {level(s.protection_barrier)} (European barrier, observed at maturity only) the investor gets 100% back; "
            "below it the investor bears the underlying's loss one for one."
        )


def _quoted_help(mode: str) -> str:
    return {
        COUPON_PUBLISHED: "Coupon rate paid per year. Published quote: the reference run's solved coupon rounded down to 5 bp (results/metrics/pricing.json), the figure in the README and the note.",
        COUPON_RULE: "Coupon rate paid per year, solved on this page's Monte Carlo for the target model value and rounded down to 5 bp.",
    }.get(mode, "Coupon rate paid per year, typed in the Pricing tab.")


def key_figures(inputs: Inputs, market: MarketSnapshot, coupon: float) -> None:
    """Coupon, issuer margin, probability of a first-date call (Q), probability of a capital loss (Q; P in the caption) and
    bank hedge. On the base note the probabilities come from pricing.json and, at the quoted coupon, the margin and the hedge
    from pricing.json and risk.json; otherwise from this page's run, the hedge reading "see Risk tab".
    """
    try:
        ev = state.evaluate_inputs(inputs)
    except (ValueError, FloatingPointError):
        return
    s = inputs.spec
    ref = comparable_reference(inputs, market)
    comparable = ref is not None and ref["quoted"] is not None
    quoted_is_published = comparable and math.isclose(coupon, ref["quoted"], rel_tol=0.0, abs_tol=1e-12)
    pub = state.published_figures(s.first_call_obs) if comparable else {}
    live = f"live run, {ev['n_paths']:,} paths"
    paths_pub = f"{ref['n_paths']:,} paths" if comparable and ref["n_paths"] else "published run"
    mode = st.session_state.get(MODE_KEY, COUPON_RULE)
    cols = st.columns(5)

    with cols[0]:
        st.metric("Quoted coupon (p.a.)", pct(coupon), help=_quoted_help(mode))
        if quoted_is_published:
            st.caption(f"Published, {paths_pub}")
        elif mode == COUPON_CUSTOM:
            st.caption("Typed in the Pricing tab")
        else:
            st.caption(f"Solved on the {live}, s.e. {bp(ev['coupon_se'])} before rounding")

    def figure(published, value: float, se: float, source: str) -> tuple[float, float | None, str]:
        """(value, standard error or None, source): the published pair when there is one, else this page's run."""
        return (published[0], published[1], f"published, {paths_pub}") if published else (value, se, source)

    def se_text(se: float | None, unit: str = "pt") -> str:
        return "s.e. not recorded" if se is None else f"s.e. {se_pt(se) if unit == 'pt' else f'{NOTIONAL * se:,.0f}'}"

    price, price_se = state.price_at(ev, coupon)
    margin, margin_se, margin_src = figure(pub.get("margin") if quoted_is_published else None, 1.0 - price, price_se, live)
    with cols[1]:
        st.metric(
            "Issuer margin", pct(margin),
            help="Par (100% of notional) minus the model value of the note at the quoted coupon: what the issuer keeps, distribution included. A model value, not a market price.",
        )
        st.caption(f"EUR {NOTIONAL * margin:,.0f} per 10m, {se_text(margin_se, 'eur')}; {margin_src}")

    k = s.first_call_obs - 1
    p_call, p_call_se, call_src = figure(pub.get("p_call_first"), float(ev["end_probability"][k]), float(ev["end_probability_se"][k]), live)
    with cols[2]:
        st.metric(
            "P(called at the first date), Q", pct(p_call),
            help="Q: probability under the pricing (risk-neutral) model that the note is redeemed early at its first callable observation. A model probability, not a forecast.",
        )
        st.caption(f"{se_text(p_call_se)}; {call_src}")

    p_loss, p_loss_se, loss_src = figure(pub.get("p_loss"), ev["p_loss"], ev["p_loss_se"], live)
    history = _history_loss(inputs, coupon, market)
    with cols[3]:
        st.metric(
            "P(capital loss at maturity), Q", pct(p_loss),
            help="Q: probability under the pricing (risk-neutral) model that the note reaches maturity with the underlying below the protection barrier. "
            "The caption gives P: the share of launches that ended with a capital loss in the historical replay (one realised history, overlapping windows).",
        )
        st.caption(f"{se_text(p_loss_se)}; {loss_src}. P (history): {history}")

    contracts = None
    if inputs.underlying == INDEX:
        risk_json = state.published_risk(market, inputs.terms, coupon, inputs.funding_spread)
        contracts = _published_contracts(risk_json)
    with cols[4]:
        help_hedge = (
            "FESX (Euro Stoxx 50 future) contracts the bank buys at issue to hedge the delta of EUR 10m of this note, which it is short. "
            "Published from results/metrics/risk.json when the terms and the coupon are the base note's; otherwise computed in the Risk tab."
        )
        if contracts is not None:
            st.metric(HEDGE_LABEL, f"{contracts[0]:.1f}", help=help_hedge)
            n_risk = risk_json["mc"].get("n_paths") if isinstance(risk_json.get("mc"), dict) else None
            hedge_se = f"s.e. {contracts[1]:.1f}" if contracts[1] is not None else "s.e. not recorded"
            st.caption(f"{hedge_se}; published, {n_risk:,} paths (risk.json)" if isinstance(n_risk, int) else f"{hedge_se}; published (risk.json)")
        else:
            st.metric(HEDGE_LABEL, "see Risk tab", help=help_hedge)
            st.caption("Computed there for these terms" if inputs.underlying == INDEX else "Exposures to correlation and to each stock, not an index future")


def _history_loss(inputs: Inputs, coupon: float, market: MarketSnapshot) -> str:
    """Share of historical launches that ended with a capital loss at this coupon (P), as text. Starts at `state.LAUNCH_START`
    and ignores history dated after the snapshot.
    """
    if coupon < 0.0:
        return "needs a non-negative coupon"
    try:
        summary = state.backtest(inputs.underlying, inputs.terms, coupon, asof=market.valuation_date.isoformat())["summary"]
        return f"{pct(summary['coupon_independent']['p_matured_capital_loss'])} of {summary['launches']['n_launches']:,} launches"
    except (ValueError, KeyError, TypeError):
        return "not available"


def _published_contracts(risk_json: dict | None) -> tuple[float, float | None] | None:
    """(contracts, stderr) of risk.json hedges_per_10m.delta; None when absent or mistyped."""
    try:
        delta = risk_json["hedges_per_10m"]["delta"]
        contracts, se = state.finite_number(delta["contracts"]), state.finite_number(delta.get("contracts_stderr"))
    except (KeyError, TypeError):
        return None
    return None if contracts is None else (contracts, se)


# Pricing
def _same_terms(inputs: Inputs, ref: dict) -> bool:
    """True when the note, the target model value and the funding spread are those of the reference run."""
    spec, target = ref.get("spec"), ref.get("target")
    if spec is None or target is None or inputs.funding_spread != 0.0:
        return False
    numeric = {k: v for k, v in inputs.terms.items() if not isinstance(v, bool)}
    return (
        all(state.finite_number(spec.get(k)) is not None and np.isclose(spec[k], v) for k, v in numeric.items())
        and spec.get("memory") == inputs.spec.memory
        and bool(np.isclose(target, inputs.target_price))
    )


def comparable_reference(inputs: Inputs, market: MarketSnapshot) -> dict | None:
    """The reference run (`state.reference_run`) when it prices the same note on the same snapshot as this page, else None."""
    ref = state.reference_run()
    if ref is None or "problem" in ref or inputs.underlying != INDEX:
        return None
    if ref["valuation_date"] != market.valuation_date.isoformat() or not _same_terms(inputs, ref):
        return None
    return ref


def _difference(inputs: Inputs, ev: dict, ref: dict) -> tuple[float, float | None, str]:
    """Live solved coupon minus the reference run's: (difference in bp, its standard error in bp or None when the reference
    s.e. is not recorded, how the runs relate: "nested", "shared seed" or "independent").
    """
    diff = 1e4 * (ev["coupon"] - ref["coupon"])
    if ref["se"] is None:
        return diff, None, "unrecorded"
    if state.paths_nested_in_reference(inputs.n_paths, inputs.seed, ref):
        # sub-sample mean minus full-sample mean: Var = se_this^2 - se_ref^2 (delta method for a solved coupon)
        return diff, 1e4 * math.sqrt(max(ev["coupon_se"] ** 2 - ref["se"] ** 2, 0.0)), "nested"
    return diff, 1e4 * math.hypot(ev["coupon_se"], ref["se"]), "shared seed" if ref.get("seed") == inputs.seed else "independent"


def _difference_sentence(inputs: Inputs, ev: dict, ref: dict) -> str:
    """'Difference with this run: ...' with the standard error that fits how the live paths relate to the reference run's."""
    diff, se, relation = _difference(inputs, ev, ref)
    if relation == "unrecorded":
        return f"Difference with this run: {diff:+.1f} bp (s.e. of this run {bp(ev['coupon_se'])}; the reference s.e. is not recorded)."
    if relation == "nested":
        return (
            f"Difference with this run: {diff:+.1f} bp (s.e. of the difference {se:.1f} bp: this run's paths are a"
            " subset of the reference run's, same seed and grid)."
        )
    if relation == "shared seed":
        return (
            f"Difference with this run: {diff:+.1f} bp (combined s.e. {se:.1f} bp;"
            " the two runs share a seed on other settings, so this overstates the noise of the difference)."
        )
    return f"Difference with this run: {diff:+.1f} bp (combined s.e. {se:.1f} bp, independent paths)."


def _reference_caption(inputs: Inputs, ev: dict, market: MarketSnapshot) -> str:
    """Reference run of the base note from pricing.json, compared when it prices the same terms on the same snapshot. A
    malformed file gives a 'not available' caption.
    """
    try:
        ref = state.reference_run()
        if ref is None:
            return "Reference pricing not yet generated (results/metrics/pricing.json)."
        if "problem" in ref:
            return f"Reference pricing not available: {ref['problem']}."
        where = ", ".join(
            x for x in (f"{ref['n_paths']:,} paths" if ref["n_paths"] else "", "results/metrics/pricing.json",
                        f"valuation date {ref['valuation_date']}" if ref["valuation_date"] else "") if x
        )
        text = f"Reference run of the base note ({where}): solved coupon {pct(ref['coupon'])}"
        text += f" +/- {bp(ref['se'])}" if ref["se"] is not None else " (standard error not recorded)"
        text += f", quoted {pct(ref['quoted'])}." if ref["quoted"] is not None else "."
        this_date = market.valuation_date.isoformat()
        if ref["valuation_date"] is None:
            return text + f" Its valuation date is not recorded, so it may not be a run on this snapshot ({this_date}): not compared."
        if ref["valuation_date"] != this_date:
            return text + f" It is not a run on this snapshot ({this_date}): not compared."
        if ref["spec"] is None or ref["target"] is None:
            return text + " Its terms are not recorded in a readable form (spec, target_price): not compared."
        if not _same_terms(inputs, ref):
            return text + " Your terms differ from the base note."
        return text + " " + _difference_sentence(inputs, ev, ref)
    except (KeyError, TypeError, ValueError, AttributeError) as err:
        return f"Reference pricing not available: results/metrics/pricing.json has an unexpected layout ({type(err).__name__})."


def _open_surrogate_tab() -> None:
    st.session_state[TAB_KEY] = SURROGATE_TAB


def _window_text(est: dict) -> str:
    return f"{est['corr']:.2f} over {est['start']} to {est['end']} ({est['n_returns']:,} daily returns)"


def _window_name(window: str) -> str:
    return "the longest window in the data" if window == state.WINDOW_LONGEST else f"the last {state.REALISED_YEARS} years"


# Historical sell-offs a realised window can contain (dates, not results), with coarse bounds: a window "contains" an
# episode when it starts before the first date and ends after the second.
SELL_OFFS = (("2000-2003", "2000-12-31", "2003-04-30"), ("2008", "2008-09-01", "2009-03-31"), ("2020", "2020-02-01", "2020-04-30"))


def _vols_text(names: list[str], vols) -> str:
    return ", ".join(f"{n} {pct(v, 1)}" for n, v in zip(names, vols))


def _sell_offs(est: dict) -> list[str]:
    return [name for name, first, last in SELL_OFFS if est["start"] <= first and est["end"] >= last]


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def other_window_coupon(inputs: Inputs) -> tuple[str, Basket, dict] | None:
    """(other realised window, its inputs, evaluation of the same note on them) when the vols and the correlation both follow
    one realised window. The inputs are those the selector loads for the other window (`window_basket`); rate, dividend
    yield, paths and seed are those of `inputs`. None for typed inputs or when the note cannot be priced on that window.
    """
    b = inputs.basket
    if inputs.underlying != WORSTOF or b is None or b.vol_window != b.corr_window or b.vol_window == state.WINDOW_MANUAL:
        return None
    other = state.WINDOW_RECENT if b.vol_window == state.WINDOW_LONGEST else state.WINDOW_LONGEST
    alt = window_basket(other, inputs.asof, b.rate, b.div, b.rate_typed, b.div_typed)
    try:
        ev = state.evaluate(WORSTOF, inputs.terms, inputs.target_price, inputs.funding_spread, inputs.n_paths, inputs.seed, alt.key())
    except (ValueError, FloatingPointError):
        return None
    return other, alt, ev


def _direction(x: float, y: float) -> str:
    return "higher" if x > y else "lower" if x < y else "the same"


def _comparison_text(basket: Basket, ev: dict, comparison: tuple[str, Basket, dict], names: list[str], crises: list[str]) -> str:
    """The same note on the other realised window: how the correlation and mean volatility differ, which way each
    difference usually pushes a worst-of coupon, and the two solved coupons with their standard errors (same seed and
    path count).
    """
    other, alt, ev_alt = comparison
    mean_vol, mean_alt = float(np.mean(basket.vols)), float(np.mean(alt.vols))
    corr_dir, vol_dir = _direction(basket.corr, alt.corr), _direction(mean_vol, mean_alt)
    effects = []
    if corr_dir != "the same":
        effects.append(f"the {corr_dir} correlation usually {'lowers' if corr_dir == 'higher' else 'raises'} a worst-of coupon")
    if vol_dir != "the same":
        why = " (crisis periods included)" if crises and vol_dir == "higher" else ""
        effects.append(f"the {vol_dir} volatilities{why} usually {'raise' if vol_dir == 'higher' else 'lower'} it")
    return (
        f" Against {_window_name(other)}, the correlation here is {corr_dir} ({basket.corr:.2f} against {alt.corr:.2f}) and the mean volatility "
        f"{vol_dir} ({pct(mean_vol, 1)} against {pct(mean_alt, 1)})" + (f": {' and '.join(effects)}." if effects else ".")
        + f" With the inputs of {_window_name(other)} ({_vols_text(names, alt.vols)}, correlation {alt.corr:.2f}) the same note solves to "
        f"{pct(ev_alt['coupon'])} (s.e. {bp(ev_alt['coupon_se'])}), against {pct(ev['coupon'])} (s.e. {bp(ev['coupon_se'])}) here, with the same random numbers "
        f"({ev['n_paths']:,} paths, same seed)."
    )


def _pairs_text(matrix) -> str:
    """Off-diagonal entries of a correlation matrix (upper triangle, row by row) as 'a/b/c'."""
    m = np.asarray(matrix, dtype=float)
    return "/".join(f"{c:.2f}" for c in m[np.triu_indices_from(m, k=1)])


def correlation_warning(basket: Basket, asof: str, ev: dict | None = None, comparison: tuple[str, Basket, dict] | None = None) -> None:
    """Warning under the worst-of coupon: realised or typed correlation, model figure, strong sensitivity to the correlation.
    The expander adds the note priced on the other window when `ev` and `comparison` (`other_window_coupon`) are given.
    Windows are cut at `asof`.
    """
    windows = state.realised_windows(asof)
    names = [state.TICKER_NAMES.get(t, t) for t in windows[state.WINDOW_LONGEST]["tickers"]]
    if basket.corr_window == state.WINDOW_MANUAL:
        references = "; ".join(f"{_window_text(est)}, {_window_name(w)}" for w, est in windows.items())
        head = (
            f"**Correlation {basket.corr:.2f}: manual input, not an implied correlation.** One correlation for every pair of stocks. "
            f"Realised mean pairwise correlation (real-world, unstable): {references}."
        )
        short = (
            f"**Correlation {basket.corr:.2f}: manual input, not an implied correlation.** It is one value typed for every pair, so this coupon is a model "
            "figure, not a market level, and it is very sensitive to the correlation."
        )
    else:
        est = windows[basket.corr_window]
        others = "; ".join(f"{_window_text(o)}, {_window_name(w)}" for w, o in windows.items() if w != basket.corr_window)
        head = (
            f"**Correlation {basket.corr:.2f}: realised, not implied.** It is the mean pairwise correlation of the daily log returns of the three stocks "
            f"from {est['start']} to {est['end']} ({est['n_returns']:,} returns, {_window_name(basket.corr_window)}); the note is priced on the full pairwise "
            f"matrix ({_pairs_text(est['matrix'])}), a real-world historical estimate, not an implied correlation marked from options. "
            f"It is unstable from one window to the next: {others}."
        )
        short = (
            f"**Correlation {basket.corr:.2f}: realised, not implied.** It is the mean pairwise correlation of daily returns from {est['start']} to "
            f"{est['end']}, not marked from options: this coupon is a model figure, not a market level, and it is very sensitive to the correlation."
        )
    if basket.vol_window == state.WINDOW_MANUAL:
        realised = "; ".join(f"{_window_name(w)}, {_vols_text(names, est['vols'])}" for w, est in windows.items())
        vols = f" **Volatilities: manual inputs** ({_vols_text(names, basket.vols)}). Realised over {realised}."
    else:
        est = windows[basket.vol_window]
        crises = _sell_offs(est)
        span = f", a window that contains the {_join(crises)} sell-offs" if crises else ""
        vols = (
            f" **Volatilities: realised too**, annualised from the daily log returns of {est['start']} to {est['end']}{span}: "
            f"{_vols_text(names, basket.vols)}."
        )
        if ev is not None and comparison is not None:
            vols += _comparison_text(basket, ev, comparison, names, crises)
        else:
            others = "; ".join(f"{_window_name(w)}, {_vols_text(names, o['vols'])}" for w, o in windows.items() if w != basket.vol_window)
            vols += f" Over {others}."
    dividend = "the dividend yield typed in the sidebar" if basket.div_typed else "the index's implied 5y dividend yield"
    st.warning(short)
    with st.expander("Where the volatilities and the correlation come from"):
        st.markdown(
            f"{head}{vols} Worst-of terms quoted by banks are priced on single-stock implied volatilities, an implied correlation and single-stock "
            f"dividends; this snapshot has none of them (Eurex index options only; each stock here carries {dividend}), so this coupon is a "
            "model figure on historical inputs, not a market level. "
            f"The solved coupon is very sensitive to the correlation: the curve *{CURVE_TITLE}* in the {SURROGATE_TAB} tab (button below) "
            "shows the coupon at every correlation from 0 to 1, the other inputs held fixed, for the nearest note of the surrogate family "
            "(the three volatilities replaced by their mean; that tab lists any other difference from your terms)."
        )
    st.button(f"{CURVE_TITLE} ({SURROGATE_TAB} tab)", key="open_correlation_curve", on_click=_open_surrogate_tab)


def _rounding_note(ev: dict, reference: dict | None) -> str | None:
    """Caption under the quoted coupon when the 5 bp rounding is not resolved: the solved coupon plus or minus two standard
    errors spans a 5 bp step, so another seed could quote another coupon.
    """
    lo, hi = state.round_down_5bp(ev["coupon"] - TWO_SE * ev["coupon_se"]), state.round_down_5bp(ev["coupon"] + TWO_SE * ev["coupon_se"])
    if lo == hi:
        return None
    text = (
        f"Rounding not resolved at {ev['n_paths']:,} paths: the solved coupon +/- 2 standard errors spans a 5 bp step, "
        f"so another seed could quote from {pct(lo)} to {pct(hi)}."
    )
    if reference is not None and reference["quoted"] is not None:
        paths = f", {reference['n_paths']:,} paths" if reference["n_paths"] else ""
        text += f" The reference run quotes {pct(reference['quoted'])} (results/metrics/pricing.json{paths})."
    return text


def _sync_coupon_mode(options: list[str], comparable: bool) -> None:
    """Choice of the coupon radio before it is created: the published quote when the reference becomes comparable (first run, or
    terms back on the base note), the rule when the selected option is gone. Anything else the user picked stays.
    """
    ss = st.session_state
    if ss.get(MODE_KEY) not in options or (comparable and not ss.get(MODE_SEEN_KEY, False)):
        ss[MODE_KEY] = options[0]
    ss[MODE_SEEN_KEY] = comparable


def _coupon_choice(ev: dict, reference: dict | None = None) -> float:
    """Coupon the History and Risk tabs use. With a comparable reference run that records a quoted coupon, the default is its
    published quote; the solved and rounded live coupon, with its rounding caption, and a custom coupon are the other
    options. Any term change drops the published option and reverts to the rule.
    """
    published = reference is not None and reference["quoted"] is not None
    options = ([COUPON_PUBLISHED] if published else []) + [COUPON_RULE, COUPON_CUSTOM]
    _sync_coupon_mode(options, published)
    quoted = state.round_down_5bp(ev["coupon"])
    mode = st.radio(
        "Coupon used for History and Risk", options, key=MODE_KEY,
        help="The published quote is the reference run's coupon, solved on far more paths than this page uses and rounded down to 5 bp "
        "(results/metrics/pricing.json). It is offered only for the base note on today's snapshot. Otherwise the coupon is solved on this page "
        "and rounded down to 5 bp, or typed.",
    )
    if mode == COUPON_PUBLISHED:
        st.caption(f"{pct(reference['quoted'])} per annum")
        return reference["quoted"]
    if mode == COUPON_RULE:
        st.caption(f"{pct(quoted)} per annum")
        note = _rounding_note(ev, reference)
        if note:
            st.caption(note)
        return quoted
    return st.number_input("Coupon (% per annum)", 0.0, 40.0, 7.0, 0.05, format="%.2f", key="coupon_custom") / 100.0


def _published_caption(ref: dict) -> str:
    """Under the published quote: the solved coupon behind it, its standard error, the path count and the rounding check."""
    text = f"Solved {pct(ref['coupon'], 3)}"
    text += f" +/- {ref['se'] * 1e4:.2f} bp" if ref["se"] is not None else " (standard error not recorded)"
    text += f" at {ref['n_paths']:,} paths" if ref["n_paths"] else ""
    if ref["rounding_resolved"] is None:
        return text + "; rounding check not recorded."
    z = f" (z {ref['rounding_z']:.2f})" if ref["rounding_z"] is not None else ""
    return text + f"; rounding {'resolved' if ref['rounding_resolved'] else 'not resolved'}{z}."


def _live_vs_published(inputs: Inputs, ev: dict, ref: dict) -> str:
    """Live minus published solved coupon, with the standard error of the difference that fits how the two runs' paths relate."""
    diff, se, relation = _difference(inputs, ev, ref)
    if se is None:
        return f"{diff:+.1f} bp against the published run (its s.e. is not recorded)."
    how = {"nested": "nested paths", "shared seed": "shared seed", "independent": "independent paths"}[relation]
    return f"{diff:+.1f} bp against the published run (s.e. {se:.1f} bp, {how})."


def pricing_tab(inputs: Inputs, market: MarketSnapshot) -> float:
    """Pricing tab; returns the coupon selected for the other tabs. On the base note and the reference run's snapshot the
    headline is the quoted coupon of pricing.json, otherwise the coupon solved here.
    """
    try:
        ev = state.evaluate_inputs(inputs)
    except (ValueError, FloatingPointError) as err:
        st.error(f"The note cannot be priced with these terms: {err}")
        st.stop()
    spec, n = inputs.spec, ev["n_paths"]
    reference = comparable_reference(inputs, market)
    published = reference is not None and reference["quoted"] is not None
    c1, c2, c3 = st.columns(3)
    with c2:
        coupon = _coupon_choice(ev, reference)
    with c1:
        if published:
            st.metric("Quoted coupon (p.a.)", pct(reference["quoted"]), help="Solved coupon of the reference run rounded down to 5 bp: the figure in the README and the note.")
            st.caption(_published_caption(reference))
        else:
            st.metric(
                f"Solved coupon (p.a.) for a model value of {pct(inputs.target_price, 1)}", pct(ev["coupon"]),
                help="The coupon rate for which the model value of the note equals the target model value, solved on this page's Monte Carlo paths.",
            )
            caption = f"Standard error {bp(ev['coupon_se'])}, {n:,} paths ({n // 2:,} antithetic pairs)"
            if inputs.underlying == WORSTOF and inputs.basket is not None:
                b = inputs.basket
                vol_origin = "manual inputs" if b.vol_window == state.WINDOW_MANUAL else "realised"
                if b.corr_matrix is not None:
                    corr_text = f"realised pairwise correlations {_pairs_text(b.corr_matrix)} (mean {b.corr:.2f})"
                else:
                    corr_text = f"correlation {b.corr:.2f}, manual input, one value for every pair"
                caption += f"; {corr_text}, and volatilities {vol_origin}, not implied (warning below)"
            st.caption(caption)
    price, price_se = state.price_at(ev, coupon)
    with c3:
        if published:
            st.metric(
                "Live re-run on this page", pct(ev["coupon"]),
                help="The coupon solved by this page's own Monte Carlo (the path count of the sidebar), shown against the published run as a check.",
            )
            st.caption(f"+/- {bp(ev['coupon_se'])} at {n:,} paths; {_live_vs_published(inputs, ev, reference)}")
        else:
            st.metric(
                f"Issuer margin at a {pct(coupon)} coupon", pct(1.0 - price),
                help="Par (100% of notional) minus the model value of the note at the selected coupon: what the issuer keeps, distribution included.",
            )
            st.caption(f"Standard error {se_pt(price_se)}; EUR {NOTIONAL * (1.0 - price):,.0f} per 10m")
    if inputs.underlying == WORSTOF and inputs.basket is not None:
        correlation_warning(inputs.basket, inputs.asof, ev, other_window_coupon(inputs))
    if ev["coupon"] < 0.0:
        st.warning(
            f"The redemption leg alone is worth {pct(ev['redemption_leg'])}, above the target model value of {pct(inputs.target_price, 1)}: "
            "so no positive coupon reaches the target and the solved coupon is negative."
        )

    left, right = st.columns(2)
    with left:
        st.subheader(
            "Price decomposition",
            help="Redemption leg: present value of the principal repaid, at a call or at maturity. Coupon annuity: present value of 100% a year of coupon rate, in years. "
            "PV of coupons: the coupon rate times the annuity. Price: redemption leg plus PV of coupons.",
        )
        table(
            pd.DataFrame(
                [
                    ("Redemption leg", pct(ev["redemption_leg"], 3), se_pt(ev["redemption_leg_se"])),
                    ("Coupon annuity (years)", f"{ev['coupon_annuity']:.4f}", f"{ev['coupon_annuity_se']:.4f}"),
                    (f"PV of coupons at {pct(coupon)}", pct(coupon * ev["coupon_annuity"], 3), se_pt(abs(coupon) * ev["coupon_annuity_se"])),
                    ("Price", pct(price, 3), se_pt(price_se)),
                ],
                columns=["Component", "Value", "Standard error"],
            )
        )
    with right:
        st.subheader("Life and capital at risk")
        m1, m2 = st.columns(2)
        m1.metric("Expected life (years)", f"{ev['expected_life']:.2f}")
        m1.caption(f"Standard error {ev['expected_life_se']:.4f} years")
        m2.metric("Probability of a capital loss at maturity", pct(ev["p_loss"]))
        m2.caption(f"Standard error {se_pt(ev['p_loss_se'])}; {pct(ev['p_alive'])} reach maturity")
        if ev["loss_given_loss"] is None:
            st.write("Expected loss given a loss: no loss path in this sample.")
        else:
            st.metric("Expected loss given a loss (% of notional)", pct(ev["loss_given_loss"]))
            st.caption(f"Standard error {se_pt(ev['loss_given_loss_se'])}")

    left, right = st.columns(2)
    with left:
        st.subheader("Where the note ends")
        split = (ev["p_matured_par"], ev["p_matured_par_se"], ev["p_loss"], ev["p_loss_se"])  # the last bar: capital repaid, capital lost
        st.pyplot(charts.end_probability(spec.obs_times(), ev["end_probability"], ev["end_probability_se"], maturity_split=split), clear_figure=True)
    with right:
        st.subheader("Final performance if alive at maturity")
        if ev["final_alive"].size:
            st.pyplot(charts.terminal_histogram(ev["final_alive"], spec.protection_barrier, spec.coupon_barrier, ev["low_perf"]), clear_figure=True)
        else:
            st.write("No path reaches maturity: every simulated note is called earlier.")

    _client_outcomes(inputs, ev, coupon, market)
    if inputs.underlying == INDEX:
        _flat_vol_block(inputs, ev, market)
        with st.expander("Reference run and extrapolation"):
            st.caption(_reference_caption(inputs, ev, market))
            if ev["p_below_low"] is not None:
                st.caption(
                    f"{pct(ev['p_below_low'])} of paths (s.e. {se_pt(ev['p_below_low_se'])}) end below {pct(ev['low_perf'], 0)} of the initial level, the lowest strike kept in the fit "
                    "at the nearest listed expiry (the calibration's quote filter drops deeper settlements): the local vol is extrapolated there, "
                    "so the shape of the loss region is not fitted to market prices. The histogram marks that level and greys the zone to its left."
                )
        if reference is not None:
            _published_cross_checks(inputs, market)
    return coupon


# Outcomes for the client
def _client_receives(row: dict, spec: AutocallSpec, coupon: float) -> str:
    """What the investor is paid in that outcome, in words (the coupon of one period, the redemption)."""
    period = pct(coupon / spec.obs_per_year)
    memory = " and any missed coupons" if spec.memory else ""
    if row["key"].startswith("called_") or row["key"] == "par_coupon":
        return f"100% and the {period} coupon{memory}"
    if row["key"] == "par_no_coupon":
        return "100%, no coupon on that date" + (" (missed coupons are lost)" if spec.memory else "")
    if row.get("mean_redemption") is None:
        return "the underlying's performance (no simulated path loses capital)"
    se = "" if row.get("mean_redemption_se") is None else f", s.e. {se_pt(row['mean_redemption_se'])}"
    return f"{pct(row['mean_redemption'])} on average (the underlying's performance{se})"


def _client_outcomes(inputs: Inputs, ev: dict, coupon: float, market: MarketSnapshot) -> None:
    """'Outcomes for the client': every way the note can end with its probability under the pricing model (Q) and its frequency in one realised history (P), and the cash at maturity against the final performance. Collapsed by default."""
    spec = inputs.spec
    with st.expander("Outcomes for the client"):
        history = None
        if coupon > 0.0:  # the replay needs a positive coupon here (`state.backtest` rejects a negative one)
            try:
                history = state.backtest(inputs.underlying, inputs.terms, coupon, asof=market.valuation_date.isoformat())
            except ValueError:
                history = None
        rows = state.client_outcomes(ev, spec, history)
        cells = [
            (r["label"] + (f" (month {r['month']})" if r["month"] else ""), _client_receives(r, spec, coupon),
             f"{pct(r['q'])} (s.e. {se_pt(r['q_se'])})", "n/a" if r["p"] is None else pct(r["p"]))
            for r in rows
        ]
        cells.append(("All outcomes", "", pct(sum(r["q"] for r in rows)), "n/a" if history is None else pct(sum(r["p"] for r in rows))))
        table(pd.DataFrame(cells, columns=["Outcome", "Client receives", "Q, risk-neutral", "P, one realised history"]))
        launches = history["summary"]["launches"] if history else None
        p_text = (
            f"P: share of the {launches['n_launches']:,} launches from {launches['first_launch']} to {launches['last_launch']} that ended this way, "
            f"at today's {pct(coupon)} coupon replayed on past data; about {launches['effective_independent_windows']:.1f} independent windows: one realised history, "
            "no confidence interval, not a probability."
            if launches else "P needs a positive coupon and a history that covers a full maturity: not shown."
        )
        st.caption(
            f"Q: probabilities under the pricing (risk-neutral) model, {ev['n_paths']:,} paths, one standard error each; they add up to 100%. "
            f"A model value, not a forecast or a promise of return. {p_text}"
        )
        st.subheader("Cash at maturity against the final performance")
        st.pyplot(charts.payoff_at_maturity(spec, coupon), clear_figure=True)
        st.caption(
            "For a note still alive at its last observation: principal and the coupons paid that day, computed with the payoff of autocall.product on synthetic paths "
            "(the earlier observations either earned their coupons or missed them all; they differ only with memory)."
        )


def _published_cross_checks(inputs: Inputs, market: MarketSnapshot) -> None:
    """Cross-checks of the published reference run, in reference mode only: the PDE coupon and the Monte Carlo minus PDE gap
    (pde.json) and the Heston / stochastic-local-vol band (model_risk.json, quoted only when its repricing check passed).
    Each names its file and valuation date; a file that does not describe this note and snapshot says why.
    """
    with st.expander("Cross-checks of the published reference run"):
        pde, why = state.published_metrics("pde.json", market, inputs.terms, spec_path=("settings", "spec"))
        if pde is None:
            st.caption(f"PDE cross-check not shown: {why}")
        else:
            coupon, gap = state.finite_number(state.dig(pde, "pricing", "coupon")), state.dig(pde, "mc_headline_minus_pde_bp")
            value, se, z = (state.finite_number(state.dig(gap, k)) for k in ("value", "stderr", "z"))
            if coupon is None or value is None or se is None or z is None:
                st.caption("PDE cross-check not shown: results/metrics/pde.json has an unexpected layout (pricing.coupon, mc_headline_minus_pde_bp).")
            else:
                grid = state.dig(pde, "settings", "pde_grid") or {}
                st.markdown(
                    f"**PDE cross-check** (results/metrics/pde.json, valuation date {pde['valuation_date']}): a Crank-Nicolson PDE on the same local volatility "
                    f"solves a coupon of {pct(coupon, 3)} for the same target model value"
                    + (f" ({grid.get('nx'):,} space points, {grid.get('steps_per_year')} time steps a year)" if isinstance(grid.get("nx"), int) else "")
                    + f". The Monte Carlo headline minus the PDE coupon is {value:+.2f} bp (Monte Carlo s.e. {se:.2f} bp, z = {z:+.2f}): "
                    + ("within two standard errors." if abs(z) <= TWO_SE else "more than two standard errors apart: see the file for the time-step bias.")
                )
        record, why = state.published_metrics("model_risk.json", market)
        if record is None:
            st.caption(f"Model-risk band not shown: {why}")
            return
        st.markdown(_band_text(record))


def _band_text(record: dict) -> str:
    """Sentence on the Heston / stochastic-local-vol band of model_risk.json: the band only when band_bp.quotable is true, the
    single verdict on the SLV runs' vanilla fit (decided by the rule band_bp.rule names), otherwise why no band is quoted
    (band_bp.reason).
    """
    band = state.dig(record, "band_bp")
    where = f"results/metrics/model_risk.json, valuation date {record.get('valuation_date')}"
    quotable = state.dig(band, "quotable")
    rule = state.dig(band, "rule") or "not recorded"
    if quotable is True:
        lo, hi = state.finite_number(state.dig(band, "min")), state.finite_number(state.dig(band, "max"))
        lo_se, hi_se = state.finite_number(state.dig(band, "min_paired_stderr")), state.finite_number(state.dig(band, "max_paired_stderr"))
        if lo is None or hi is None:
            return f"**Model-risk band** ({where}): the band is quotable (band_bp.quotable, rule {rule}) but not recorded (band_bp.min, band_bp.max)."
        se = max(x for x in (lo_se, hi_se, 0.0) if x is not None)
        return (
            f"**Model-risk band** ({where}): the coupon of the stochastic-local-vol note minus the local-vol coupon, over the mixing weights tested, "
            f"runs from {hi:+.1f} to {lo:+.1f} bp (paired s.e. up to {se:.1f} bp), with the leverage function repricing the surface within tolerance "
            f"(band_bp.quotable, rule {rule}). A model-risk range around the local-vol coupon, not a price."
        )
    reason = state.dig(band, "reason")
    status = "false" if quotable is False else "not recorded"
    return (
        f"**Model-risk band: not quotable** ({where}). The vanilla and digital fit of the stochastic-local-vol runs is not demonstrated "
        f"(band_bp.quotable: {status}, rule {rule}" + (f"; {reason}" if isinstance(reason, str) and reason else "") + "), so its coupon is a different "
        "model's, not a model-risk band around the local-vol coupon, and no band is quoted."
    )


def _flat_vol_block(inputs: Inputs, ev: dict, market: MarketSnapshot) -> None:
    fb = state.flat_bs_coupon(inputs.terms, inputs.target_price, inputs.funding_spread, inputs.n_paths, inputs.seed, inputs.market_key)
    diff = ev["coupon"] - fb["coupon"]
    se = math.hypot(ev["coupon_se"], fb["coupon_se"])  # independent samples: the two simulators draw differently
    st.subheader("Local volatility against flat Black-Scholes")
    a, b = st.columns(2)
    a.metric("Flat Black-Scholes coupon", pct(fb["coupon"]))
    a.caption(f"{fb['maturity']:g}y ATM-forward vol {pct(fb['sigma'])}; standard error {bp(fb['coupon_se'])}")
    b.metric("Difference (local vol minus flat)", f"{1e4 * diff:+.0f} bp")
    b.caption(f"Standard error {bp(se)} (independent paths)")
    barrier = inputs.spec.protection_barrier
    iv_barrier = float(np.asarray(market.implied_vol_strike(barrier * market.spot, fb["maturity"])).reshape(-1)[0])
    flat = "Flat Black-Scholes reads one number, the at-the-money-forward vol, while local vol reads the whole smile"
    if abs(diff) < TWO_SE * se:
        why = (
            f"The difference is not resolved at {inputs.n_paths:,} paths (less than 2 standard errors): no sign is claimed. "
            f"{flat}; raise the path count to separate the two models on these terms."
        )
    elif diff > 0 and iv_barrier > fb["sigma"]:
        extrapolated = ev["low_perf"] is not None and barrier < ev["low_perf"]
        why = (
            f"{flat}: at the {pct(barrier, 0)} protection barrier the {fb['maturity']:g}y implied vol of the surface is {pct(iv_barrier)}"
            f"{' (extrapolated: below the lowest strike kept in the fit)' if extrapolated else ''}, against {pct(fb['sigma'])} at the money forward. "
            "The put the investor is short is worth more under local vol, and with these terms the net effect of the smile is a higher coupon "
            "to reach the target model value."
        )
    else:
        direction = "raises" if diff > 0 else "lowers"
        why = (
            f"{flat}; with these terms the net effect of the smile on the protection put, the call feature and the coupon digitals "
            f"{direction} the coupon needed to reach the target model value."
        )
    with st.expander("Why the smile moves the coupon"):
        st.write(why)


# Compare
PINS_KEY, PIN_COUNTER_KEY, PIN_NOTE_KEY, MAX_PINS = "pins", "pin_counter", "pin_note", 4  # session keys: pinned terms, their counter, note on the last refused pin; and the cap


@dataclasses.dataclass(frozen=True)
class Pin:
    """Terms pinned in the Compare tab: everything `state.evaluate_inputs` needs, so a pin survives later moves of the sidebar,
    a switch of underlying and a change of tab. `label` is the default name; the user's edit lives in the widget `pin_label_<id>`.
    """

    id: int
    label: str
    inputs: Inputs


def _pins() -> list[Pin]:
    return st.session_state.setdefault(PINS_KEY, [])


def _pin_label(pin: Pin) -> str:
    """The label the user gave the pin (its text box), else its default; never empty."""
    return (st.session_state.get(f"pin_label_{pin.id}") or pin.label).strip() or pin.label


def _pin_labels(pins: list[Pin]) -> list[str]:
    """Labels of the pins, made unique (a repeated label gets ' (2)'...): they head the columns of the table."""
    seen, out = {}, []
    for pin in pins:
        label = _pin_label(pin)
        seen[label] = seen.get(label, 0) + 1
        out.append(label if seen[label] == 1 else f"{label} ({seen[label]})")
    return out


def _next_letter(pins: list[Pin]) -> str:
    taken = {_pin_label(p) for p in pins}
    return next((x for x in "ABCDEFGH" if x not in taken), f"Pin {len(pins) + 1}")


def _add_pin(inputs: Inputs, label: str | None = None) -> None:
    """Pin `inputs` unless four are pinned or the same terms already are (the page says why in `PIN_NOTE_KEY`)."""
    pins, ss = _pins(), st.session_state
    if len(pins) >= MAX_PINS:
        ss[PIN_NOTE_KEY] = f"{MAX_PINS} pins already: remove one first."
        return
    twin = next((p for p in pins if p.inputs == inputs), None)
    if twin is not None:
        ss[PIN_NOTE_KEY] = f"These terms are already pinned as {_pin_label(twin)}."
        return
    ss[PIN_COUNTER_KEY] = ss.get(PIN_COUNTER_KEY, 0) + 1
    pins.append(Pin(ss[PIN_COUNTER_KEY], label or _next_letter(pins), inputs))
    ss.pop(PIN_NOTE_KEY, None)


def _pin_current(inputs: Inputs) -> None:
    _add_pin(inputs)


def _pin_preset(name: str, inputs: Inputs) -> None:
    """on_click of a preset: pins the current terms first as the reference A when nothing is pinned, then the variant."""
    spec = state.preset_spec(inputs.spec, name)
    if spec is None:
        return
    if not _pins():
        _add_pin(inputs)
    _add_pin(dataclasses.replace(inputs, spec=spec), state.PRESETS[name][0])


def _remove_pin(pin_id: int) -> None:
    st.session_state[PINS_KEY] = [p for p in _pins() if p.id != pin_id]
    st.session_state.pop(f"pin_label_{pin_id}", None)
    st.session_state.pop(PIN_NOTE_KEY, None)


def _clear_pins() -> None:
    for p in _pins():
        st.session_state.pop(f"pin_label_{p.id}", None)
    st.session_state[PINS_KEY] = []
    st.session_state.pop(PIN_NOTE_KEY, None)


def _where(pin: Pin) -> str:
    i = pin.inputs
    place = "Euro Stoxx 50" if i.underlying == INDEX else "Worst-of"
    when = f", {i.market_key[0]}" if i.underlying == INDEX and i.market_key else ", realised inputs"
    return f"{place}{when}, {i.n_paths // 1000}k paths, seed {i.seed}"


def variant_table(pins: list[Pin], labels: list[str]) -> tuple[pd.DataFrame, list[dict | None], list[tuple | None]]:
    """The Compare table (one column per pin, one row per measure), the evaluation of each pin (None when it cannot be priced)
    and the comparison of each pin with the first (`state.compare`; None for the first and for an unpriced pin).
    """
    evs: list[dict | None] = []
    problems: list[str] = []
    for pin in pins:
        try:
            evs.append(state.evaluate_inputs(pin.inputs))
            problems.append("")
        except (ValueError, FloatingPointError, KeyError, AttributeError, OSError) as err:  # e.g. a coupon annuity that is not positive, a snapshot gone
            evs.append(None)
            problems.append(f"{type(err).__name__}: {_first_line(err, 80)}")
    base = evs[0]
    versus = [None if (j == 0 or ev is None or base is None) else state.compare(base, ev) for j, ev in enumerate(evs)]
    rows: dict[str, list[str]] = {name: [] for name in (
        "Terms that differ from the first pin", "Underlying, snapshot, paths", "Solved coupon (p.a.)", "Quoted coupon (rounded down to 5 bp)",
        "Coupon minus the first pin's", "Expected life (years)", "Called by year 1", "P(capital loss at maturity)", "Expected loss given a loss", "Issuer margin at the quoted coupon",
    )}
    for j, (pin, ev, cmp_) in enumerate(zip(pins, evs, versus)):
        rows["Terms that differ from the first pin"].append("reference" if j == 0 else state.describe_difference(pin.inputs, pins[0].inputs))
        rows["Underlying, snapshot, paths"].append(_where(pin))
        if ev is None:
            for name in list(rows)[2:]:
                rows[name].append(f"cannot be priced ({problems[j]})" if name == "Solved coupon (p.a.)" else "n/a")
            continue
        quoted = state.round_down_5bp(ev["coupon"])
        price, price_se = state.price_at(ev, quoted)
        rows["Solved coupon (p.a.)"].append(f"{pct(ev['coupon'], 3)} (s.e. {bp(ev['coupon_se'])})")
        rows["Quoted coupon (rounded down to 5 bp)"].append(pct(quoted) if ev["coupon"] >= 0.0 else "negative: not quotable")
        rows["Coupon minus the first pin's"].append("(reference)" if j == 0 else "n/a" if cmp_ is None else f"{cmp_[0]:+.1f} bp (s.e. {cmp_[1]:.2f}, {cmp_[2]})")
        rows["Expected life (years)"].append(f"{ev['expected_life']:.2f} (s.e. {ev['expected_life_se']:.4f})")
        rows["Called by year 1"].append(f"{pct(ev['p_called_year1'])} (s.e. {se_pt(ev['p_called_year1_se'])})")
        rows["P(capital loss at maturity)"].append(f"{pct(ev['p_loss'])} (s.e. {se_pt(ev['p_loss_se'])})")
        rows["Expected loss given a loss"].append("no loss path" if ev["loss_given_loss"] is None else f"{pct(ev['loss_given_loss'])} (s.e. {se_pt(ev['loss_given_loss_se'])})")
        rows["Issuer margin at the quoted coupon"].append(f"{pct(1.0 - price)} (s.e. {se_pt(price_se)})" if ev["coupon"] >= 0.0 else "n/a")
    return pd.DataFrame(rows, index=labels).T, evs, versus


def compare_tab(inputs: Inputs, market: MarketSnapshot) -> None:
    """Compare tab: pin up to four sets of terms (the sidebar's, or a one-click preset of them) and read them side by side.
    Variants sharing the observation grid, path count, seed and snapshot are priced on the same random numbers, so the
    difference of two coupons carries its paired standard error; otherwise the combined independent one is shown and labelled.
    """
    st.write(
        "Pin the terms set in the sidebar, change them and pin again, or start from a preset of the current terms: the first pin is the reference "
        "the others are measured against. Variants that share the grid, the paths and the snapshot reuse the same random numbers."
    )
    pins = _pins()
    room = MAX_PINS - len(pins)
    st.button(
        "Pin these terms", key="pin_current", on_click=_pin_current, args=(inputs,), disabled=room <= 0,
        help=f"Adds the terms and settings of the sidebar as a column of the table (up to {MAX_PINS}). The first pin is the reference.",
    )
    names = list(state.PRESETS)
    for row in range(0, len(names), 3):
        for col, name in zip(st.columns(3), names[row : row + 3]):
            applicable = state.preset_spec(inputs.spec, name) is not None
            col.button(
                state.PRESETS[name][0], key=f"preset_{name}", on_click=_pin_preset, args=(name, inputs), width="stretch",
                disabled=not applicable or room < (1 if pins else 2),
                help="Pins the current terms as the reference when nothing is pinned, then this variant of them.",
            )
    if st.session_state.get(PIN_NOTE_KEY):
        st.caption(st.session_state[PIN_NOTE_KEY])
    if not pins:
        st.info("Nothing pinned yet. Pin the current terms, or click a preset.")
    else:
        for pin, col in zip(pins, st.columns(len(pins))):
            with col:
                st.text_input("Label", pin.label, key=f"pin_label_{pin.id}", max_chars=24)
                st.button("Remove", key=f"pin_remove_{pin.id}", on_click=_remove_pin, args=(pin.id,))
        labels = _pin_labels(pins)
        frame, evs, versus = variant_table(pins, labels)
        table(frame, index=True)
        priced = [(label, c) for label, c in zip(labels, versus) if c is not None]
        if priced:
            st.pyplot(
                charts.variant_deltas([x[0] for x in priced], [x[1][0] for x in priced], [x[1][1] for x in priced], [x[1][2] == state.PAIRED for x in priced]),
                clear_figure=True,
            )
        relations = {c[2] for c in versus if c is not None}
        notes = []
        if state.PAIRED in relations:
            notes.append(
                "paired: both coupons were priced on the same random numbers (same grid, paths, seed and snapshot), so the standard error is that of the "
                "path-by-path difference, usually far below the s.e. of either coupon"
            )
        if state.INDEPENDENT in relations:
            notes.append(
                "independent: the observation grid, the path count, the seed or the market differ, so the runs do not share random numbers; the standard "
                "error is the combined one, sqrt(s.e.^2 + s.e.^2), which overstates the noise of the difference when the two runs are positively correlated"
            )
        st.caption("Coupon differences come with one standard error. " + "; ".join(n[0].upper() + n[1:] for n in notes) + "." if notes else "Standard errors are one s.e. of the Monte Carlo.")
        st.button("Clear all pins", key="pins_clear", on_click=_clear_pins)
    _published_variants(inputs, market)
    _structuring_grid(inputs, market)


def _published_variants(inputs: Inputs, market: MarketSnapshot) -> None:
    """Published sensitivity variants (sensitivity.json, local-vol rows: each difference with the base on the same random
    numbers, paired s.e.), on the base terms and the snapshot the file describes; otherwise a line says what is missing.
    """
    record, why = state.published_metrics(
        "sensitivity.json", market, inputs.terms if inputs.underlying == INDEX else None, ("settings", "valuation_date"), ("settings", "base_spec")
    )
    settings = state.dig(record, "settings")
    if inputs.underlying != INDEX:
        st.caption("Published variants (sensitivity.json) are priced on the Euro Stoxx 50: select the index to see them.")
        return
    if record is None:
        st.caption(f"Published variants (sensitivity.json) are shown on the base terms and the published snapshot: {why}")
        return
    if inputs.funding_spread != 0.0 or not math.isclose(inputs.target_price, state.finite_number(settings.get("target_price")) or -1.0, abs_tol=1e-12):
        st.caption("Published variants (sensitivity.json) are priced at the file's target model value and without a funding spread; the sidebar differs.")
        return
    n_paths = state.dig(settings, "mc", "n_paths")
    rows = []
    for r in record.get("rows", []):
        delta, se = (state.finite_number(r.get(k)) for k in ("delta_vs_base_bp", "delta_vs_base_paired_se_bp"))
        if r.get("model") != "local_vol" or delta is None or se is None or r.get("label") == "Base":
            continue
        coupon, coupon_se, p_loss, p_loss_se, life, life_se = (
            state.finite_number(r.get(k)) for k in ("coupon", "coupon_se", "p_loss", "p_loss_se", "expected_life", "expected_life_se")
        )
        rows.append((
            r.get("label", ""), "n/a" if coupon is None else pct(coupon, 3) + ("" if coupon_se is None else f" (s.e. {bp(coupon_se)})"),
            f"{delta:+.1f} bp (paired s.e. {se:.2f})",
            "n/a" if p_loss is None else pct(p_loss) + ("" if p_loss_se is None else f" (s.e. {se_pt(p_loss_se)})"),
            "n/a" if life is None else f"{life:.2f}" + ("" if life_se is None else f" (s.e. {life_se:.4f})"),
        ))
    with st.expander(f"Published variants (sensitivity.json, {n_paths:,} paths)" if isinstance(n_paths, int) else "Published variants (sensitivity.json)"):
        st.caption(
            f"Source: results/metrics/sensitivity.json, valuation date {settings['valuation_date']}, seed {state.dig(settings, 'mc', 'seed')}, "
            f"{state.dig(settings, 'mc', 'steps_per_year')} steps a year; every variant is priced on the paths of the base note, so its difference carries a paired s.e."
        )
        if rows:
            table(pd.DataFrame(rows, columns=["Variant", "Solved coupon", "Minus the base", "P(capital loss)", "Expected life (years)"]))
        else:
            st.write("The file records no local-vol variant.")


def _structuring_grid(inputs: Inputs, market: MarketSnapshot) -> None:
    """Slice of the published structuring grid (structuring.json): solved coupon by coupon barrier (rows) and protection
    barrier (columns) at the maturity, memory and step-down of the sidebar (the base slice when those are off the grid),
    with the sidebar's own cell marked. Index notes with the grid's trigger, first call and frequency, at the file's target.
    """
    if inputs.underlying != INDEX:
        return
    record, why = state.published_metrics("structuring.json", market)
    if record is None:
        st.caption(f"Published structuring grid not shown: {why}")
        return
    base, axes, points = state.dig(record, "settings", "base_spec"), state.dig(record, "settings", "axes"), record.get("grid")
    mc = state.dig(record, "settings", "mc") or {}
    s = inputs.spec
    try:
        fits = all(math.isclose(getattr(s, k), base[k], abs_tol=1e-12) for k in ("autocall_trigger", "obs_per_year", "first_call_obs")) and inputs.funding_spread == 0.0
        fits = fits and math.isclose(inputs.target_price, record["target_price"], abs_tol=1e-12)
        maturities, memories, steps = axes["maturity_years"], axes["memory"], axes["trigger_step_down"]
        cbs, pbs = axes["coupon_barrier"], axes["protection_barrier"]
        if not fits or not isinstance(points, list):
            st.caption("Published structuring grid not shown: the sidebar's trigger, first call, frequency, target value or funding spread are not those of results/metrics/structuring.json.")
            return
        on_grid = s.maturity_years in maturities and s.memory in memories and any(math.isclose(s.trigger_step_down, x, abs_tol=1e-12) for x in steps)
        maturity, memory, step = (s.maturity_years, s.memory, s.trigger_step_down) if on_grid else (base["maturity_years"], base["memory"], base["trigger_step_down"])
        sel = {
            (round(p["coupon_barrier"], 6), round(p["protection_barrier"], 6)): p
            for p in points
            if p["maturity_years"] == maturity and p["memory"] == memory and math.isclose(p["trigger_step_down"], step, abs_tol=1e-12)
            and p["obs_per_year"] == base["obs_per_year"] and p["first_call_obs"] == base["first_call_obs"]
        }
        frame = pd.DataFrame(
            [
                [
                    (f"{pct(sel[(round(cb, 6), round(pb, 6))]['coupon'], 2)} +/- {1e4 * sel[(round(cb, 6), round(pb, 6))]['coupon_se']:.1f} bp"
                     + ("  <- terms of the sidebar" if on_grid and math.isclose(cb, s.coupon_barrier, abs_tol=1e-9) and math.isclose(pb, s.protection_barrier, abs_tol=1e-9) else ""))
                    if (round(cb, 6), round(pb, 6)) in sel else "not on the grid"
                    for pb in pbs
                ]
                for cb in cbs
            ],
            index=[f"Coupon barrier {100 * cb:g}%" for cb in cbs], columns=[f"Protection {100 * pb:g}%" for pb in pbs],
        )
    except (KeyError, TypeError, ValueError, IndexError) as err:
        st.caption(f"Published structuring grid not shown: results/metrics/structuring.json has an unexpected layout ({type(err).__name__}).")
        return
    n_paths = mc.get("n_paths")
    with st.expander(f"Published structuring grid (structuring.json, {n_paths:,} paths)" if isinstance(n_paths, int) else "Published structuring grid (structuring.json)"):
        st.caption(
            f"Source: results/metrics/structuring.json, valuation date {record['valuation_date']}, seed {mc.get('seed')}: solved coupon (p.a., +/- one s.e.) for a model value of {pct(record['target_price'], 1)} "
            f"of a {maturity}-year annual note, memory {'on' if memory else 'off'}, trigger step-down {100 * step:g} points."
            + ("" if on_grid else " The sidebar's maturity, memory or step-down is off the grid: the base slice is shown.")
        )
        table(frame, index=True)


# History
LAUNCH_WINDOW_KEY = "launch_window"


def _launch_window(inputs: Inputs) -> str:
    """First launch date of the History tab. The index offers two windows: from `state.LAUNCH_START` (the first date of the
    basket closes, shared with the worst-of) and from the first date of the SX5E file, whose values before the index launch
    (`state.INDEX_LAUNCH`) are STOXX back-calculations; the worst-of has the first only.
    """
    if inputs.underlying != INDEX:
        return state.LAUNCH_START
    since_2000, since_first = state.index_launch_starts()
    if since_first >= since_2000:
        return since_2000
    labels = {
        since_2000: f"Since {since_2000} (the window shared with the worst-of)",
        since_first: f"Since {since_first} (the whole index history; values before the index launch on {state.INDEX_LAUNCH} are STOXX back-calculations)",
    }
    if st.session_state.get(LAUNCH_WINDOW_KEY) not in labels:
        st.session_state.pop(LAUNCH_WINDOW_KEY, None)
    return st.radio(
        "Launch window", list(labels), format_func=labels.get, key=LAUNCH_WINDOW_KEY,
        help="The note is replayed on every trading day from the first launch date. A longer window adds independent periods "
        "but its first years rest on back-calculated index values.",
    )


def history_tab(inputs: Inputs, coupon: float, market: MarketSnapshot) -> None:
    spec = inputs.spec.with_(coupon_rate=coupon)
    if coupon < 0.0:
        st.warning("The backtest needs a non-negative coupon: choose a custom coupon or change the terms so that the solved coupon is positive.")
        return
    launch_start = _launch_window(inputs)
    try:
        bt = state.backtest(inputs.underlying, inputs.terms, coupon, launch_start, market.valuation_date.isoformat())
    except ValueError as err:
        st.error(f"Backtest not possible with these terms: {err}")
        return
    summary, table_ = bt["summary"], bt["table"]
    launches, outcome, ret = summary["launches"], summary["coupon_independent"], summary["coupon_dependent"]
    what = "Euro Stoxx 50" if inputs.underlying == INDEX else "the TotalEnergies / LVMH / Sanofi worst-of"
    st.write(
        f"The note replayed on {what} at a {pct(coupon)} coupon, launched on every trading day from {launches['first_launch']} to {launches['last_launch']} "
        f"({launches['n_launches']:,} launches, computed in {bt['seconds']:.2f} s, no subsampling). Last data date {launches['last_data_date']}."
    )
    if inputs.underlying == INDEX:
        n_back = int((table_["launch_date"] < pd.Timestamp(state.INDEX_LAUNCH)).sum())
        if n_back:
            st.caption(
                f"{n_back:,} of the {launches['n_launches']:,} launches fall before the index launch on {state.INDEX_LAUNCH}: they strike on index values that STOXX "
                "back-calculated afterwards, for dates when the index did not exist yet. They are kept and labelled here; the window starting on "
                f"{state.LAUNCH_START} avoids them."
            )
    opt = lambda v: "none" if v is None else pct(v)  # noqa: E731
    a, b, c = st.columns(3)
    with a:
        st.caption("Sample")
        table(
            pd.DataFrame(
                [
                    ("Launches", f"{launches['n_launches']:,}"),
                    ("Excluded, still in flight", f"{launches['n_excluded_in_flight']:,}"),
                    ("Effective independent windows", f"{launches['effective_independent_windows']:.1f}"),
                    ("Expected life (years)", f"{outcome['expected_life_years']:.2f}"),
                ],
                columns=["Statistic", "Value"],
            )
        )
    with b:
        st.caption("Outcomes")
        table(
            pd.DataFrame(
                [
                    ("Called at the first callable date", pct(outcome["called_at_first_callable_date"])),
                    ("Matured with full redemption", pct(outcome["p_matured_full_redemption"])),
                    ("Matured with a capital loss", pct(outcome["p_matured_capital_loss"])),
                    ("Mean loss given a loss", opt(outcome["loss_given_loss_mean"])),
                    ("Worst loss", opt(outcome["loss_given_loss_worst"])),
                ],
                columns=["Statistic", "Value"],
            )
        )
    with c:
        st.caption(f"Investor IRR at a {pct(coupon)} coupon (effective, p.a.)")
        table(
            pd.DataFrame(
                [
                    ("Mean", pct(ret["irr_mean"])),
                    ("Median", pct(ret["irr_median"])),
                    ("5th percentile", pct(ret["irr_p5"])),
                    ("95th percentile", pct(ret["irr_p95"])),
                    ("Share of launches below 0%", pct(ret["irr_share_negative"])),
                ],
                columns=["Statistic", "Value"],
            )
        )

    left, right = st.columns([2, 3])
    with left:
        st.subheader("Where the note ended")
        st.pyplot(charts.end_probability(spec.obs_times(), outcome["end_probability"], None, "Share of launches ending here (%)"), clear_figure=True)
    with right:
        st.subheader("Investor IRR by launch date")
        st.pyplot(charts.irr_by_launch(table_), clear_figure=True)

    eff = launches["effective_independent_windows"]
    extra = (
        "The index series is the Euro Stoxx 50 as it was: its constituents are re-selected over time, so it carries a survivorship benefit that no fixed set of companies has."
        if inputs.underlying == INDEX
        else "The three names were picked today, with hindsight; their prices are split-adjusted but spin-offs and other corporate actions are not adjusted."
    )
    st.info(
        f"**Read this before quoting it.** Today's coupon ({pct(coupon)}) is replayed on past data: the market would not have offered this coupon on those dates. "
        f"Consecutive launches share almost all of their price path, so the {launches['n_launches']:,} launches are about {eff:.1f} independent "
        f"{spec.maturity_years}-year windows, not {launches['n_launches']:,} observations; the loss periods shaded above come from a few episodes. "
        f"It is one realised path of history, not a probability. {extra}"
    )


# Surrogate
LABELS = {"sigma": "volatility", "rho": "correlation", "rate": "rate", "div": "dividend yield", "barrier": "protection barrier", "maturity": "maturity (years)"}


def _domain_text(info: dict) -> str:
    d = info["domain"]
    pc = lambda name: f"{100 * d[name][0]:g}% to {100 * d[name][1]:g}%"  # noqa: E731
    return (
        f"volatility {pc('sigma')}, correlation {d['rho'][0]:g} to {d['rho'][1]:g}, rate {pc('rate')}, dividend yield {pc('div')}, "
        f"protection barrier {pc('barrier')}, maturity {d['maturity'][0]:g} to {d['maturity'][1]:g} years"
    )


def _fmt_value(name: str, v: float) -> str:
    return f"{v:g}" if name in ("rho", "maturity") else f"{100 * v:g}%"


def surrogate_tab(inputs: Inputs, coupon: float) -> None:
    info, problem = state.read_surrogate_info()
    if info is None:
        st.info(f"The surrogate network is not available: {problem}. The Pricing tab prices every note by Monte Carlo.")
        return
    if inputs.underlying != WORSTOF:
        st.info(
            "The surrogate covers the Black-Scholes worst-of family, not the Euro Stoxx 50 local-vol note; select the worst-of underlying to compare it with Monte Carlo. "
            f"Training domain: {_domain_text(info)}."
        )
        return
    fam = state.surrogate_family()
    st.write(
        "A neural network (inputs: vol, correlation, rate, dividend yield, protection barrier, maturity; outputs: the redemption leg A and the coupon annuity K, "
        f"so price = A + c K) replaces the Monte Carlo for the Black-Scholes worst-of family: 3 assets with identical vol, annual observations, trigger {pct(fam['autocall_trigger'], 0)}, "
        f"coupon barrier {pct(fam['coupon_barrier'], 0)}, memory {'on' if fam['memory'] else 'off'}, flat rate, no funding spread."
    )
    st.caption(f"Training domain: {_domain_text(info)}.")
    if inputs.basket.corr_matrix is not None:
        st.caption(
            "Single correlation: the network takes one correlation for every pair, here the mean of the realised pairwise matrix "
            f"({_pairs_text(inputs.basket.corr_matrix)}), whereas the Pricing tab prices the full matrix. The network and the Monte Carlo below use that one value, "
            "so their coupons differ from the Pricing tab's."
        )

    member, x = state.surrogate_member(inputs)
    mism = state.surrogate_mismatches(inputs)
    if mism:
        st.warning(
            "Some terms are outside the surrogate family. The network and the Monte Carlo below both price the nearest member of the family, not your note "
            "(the Pricing tab prices your terms exactly)."
        )
        table(pd.DataFrame(mism, columns=["Term", "Your note", "Surrogate member"]))
    outside = state.outside_domain(x, info)
    if outside:
        items = "; ".join(f"{LABELS[n]} = {_fmt_value(n, v)} outside {_fmt_value(n, lo)} to {_fmt_value(n, hi)}" for n, v, lo, hi in outside)
        st.warning(f"Inputs outside the training domain: {items}. The network extrapolates there and its error is not controlled; rely on the Monte Carlo.")

    try:
        legs = state.network_legs(x)
    # load_surrogate reads model.json fields that read_surrogate_info does not check (input_normalisation,
    # output_standardisation, architecture); a malformed one raises KeyError or TypeError
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, pickle.UnpicklingError) as err:
        st.info(
            f"The surrogate network cannot be loaded from results/surrogate ({type(err).__name__}: {_first_line(err)}). "
            "The Pricing tab prices every note by Monte Carlo."
        )
        return
    mc = state.member_monte_carlo(x, coupon, inputs.target_price, inputs.n_paths, inputs.seed)
    price_nn = legs["A"] + coupon * legs["K"]
    coupon_nn = (inputs.target_price - legs["A"]) / legs["K"] if legs["K"] > 0 else float("nan")
    n = inputs.n_paths

    def with_se(value: float, se: float, unit: str = "pt") -> str:
        return f"{pct(value, 3)} (s.e. {se_pt(se) if unit == 'pt' else bp(se)})"

    def diff_bp(nn: float, ref: float, se: float | None = None) -> str:
        return f"{1e4 * (nn - ref):+.1f} bp" + ("" if se is None else f" (MC s.e. {1e4 * se:.1f} bp)")

    rows = [
        (f"Price at a {pct(coupon)} coupon", pct(price_nn, 3), with_se(mc["price"], mc["stderr"]), diff_bp(price_nn, mc["price"], mc["stderr"])),
        (
            f"Coupon for a model value of {pct(inputs.target_price, 1)}", pct(coupon_nn, 3),
            with_se(mc["coupon"], mc["coupon_stderr"], "bp"), diff_bp(coupon_nn, mc["coupon"], mc["coupon_stderr"]),
        ),
        ("Redemption leg A", pct(legs["A"], 3), with_se(mc["redemption_leg"], mc["redemption_leg_stderr"]), diff_bp(legs["A"], mc["redemption_leg"])),
        (
            "Coupon annuity K (years)", f"{legs['K']:.4f}",
            f"{mc['coupon_annuity']:.4f} (s.e. {mc['coupon_annuity_stderr']:.4f})", f"{legs['K'] - mc['coupon_annuity']:+.4f}",
        ),
        (
            "Wall time", f"{1e3 * legs['seconds']:.3f} ms (one call after a warm-up)",
            f"{1e3 * mc['seconds']:.0f} ms ({n:,} paths, simulation + pricing)", f"network {mc['seconds'] / legs['seconds']:,.0f} x faster",
        ),
    ]
    st.subheader("Network against Monte Carlo at the same inputs")
    table(pd.DataFrame(rows, columns=["", "Neural network", f"Monte Carlo ({n:,} paths)", "Network minus Monte Carlo"]))
    st.caption(
        f"Inputs of both: volatility {pct(x[0])}, correlation {x[1]:.2f}, rate {pct(x[2])}, dividend yield {pct(x[3])}, protection barrier {pct(x[4], 0)}, maturity {x[5]:g} years. "
        "Timings are single wall-clock measurements on this machine, taken when the result was first computed; the Monte Carlo timing includes path generation."
    )

    rho_grid = tuple(np.linspace(0.0, 1.0, 101))
    curve = state.network_coupon_curve(x, rho_grid, inputs.target_price)
    mc_rho = (0.0, 0.5, 1.0)
    pts = [state.member_monte_carlo(x[:1] + (r,) + x[2:], 0.0, inputs.target_price, inputs.n_paths, inputs.seed) for r in mc_rho]
    st.subheader(CURVE_TITLE)
    left, right = st.columns([3, 2])
    with left:
        st.pyplot(
            charts.coupon_vs_correlation(rho_grid, curve, mc_rho, [p["coupon"] for p in pts], [p["coupon_stderr"] for p in pts], x[1]),
            clear_figure=True,
        )
    with right:
        st.write("The curve is one batched network call (101 correlations); the dots are Monte Carlo runs with the same other inputs.")
        windows = state.realised_windows(inputs.asof)
        st.caption(
            f"Dashed line: the correlation of the note ({x[1]:.2f}). Realised mean pairwise correlation (real-world, not implied): "
            f"{_window_text(windows[state.WINDOW_LONGEST])}; {_window_text(windows[state.WINDOW_RECENT])}."
        )
        sm = state.surrogate_metrics()
        if sm is None:
            st.write("Network accuracy on its test set: results/metrics/surrogate.json not found or unreadable (written by scripts/train_surrogate.py).")
        else:
            try:
                st.write(
                    f"Accuracy of the network on its test set: price RMSE {sm['accuracy_bp']['all']['price']['rmse_noise_adjusted']:.1f} bp (noise-adjusted). "
                    f"A Monte Carlo of the same accuracy needs about {sm['speed']['mc_matched_paths']:,} paths (results/metrics/surrogate.json)."
                )
            except (KeyError, TypeError, ValueError, IndexError) as err:
                st.write(f"Network accuracy on its test set: results/metrics/surrogate.json has an unexpected layout ({type(err).__name__}: {err}).")


# Risk
RISK_SENTENCES = (  # (name, value key, standard-error key, sentence when positive, sentence when negative)
    (
        "Delta", "delta_per_1pct_spot", "delta_stderr",
        "positive, the note gains when the index rises (coupons become more likely, the protection barrier recedes); the bank, short the note, loses and hedges by buying the index.",
        "negative, the note loses when the index rises; the bank, short the note, gains and hedges by selling the index.",
    ),
    (
        "Gamma", "gamma_per_1pct_spot_squared", "gamma_stderr",
        "positive, the note's value is convex in the index; the bank, short the note, is short gamma.",
        "negative, the note's value is concave in the index; the bank, short the note, is long gamma.",
    ),
    (
        "Vega", "vega_per_vol_point", "vega_stderr",
        "positive, higher volatility raises the note's value; the bank, short the note, is short vega.",
        "negative, higher volatility lowers the note's value, reflecting the protection put the investor is short; the bank, short the note, is long vega.",
    ),
    (
        "Rho", "rho_per_10bp", "rho_stderr",
        "positive, the higher forward outweighs the higher discounting; the bank, short the note, loses when rates rise.",
        "negative, the higher discounting outweighs the higher forward; the bank, short the note, gains when rates rise.",
    ),
    (
        "Dividend", "dividend_per_10bp", "dividend_stderr",
        "positive, the note gains when the dividend yield rises; the bank, short the note, loses.",
        "negative, a higher dividend yield lowers the forward, so coupons and early redemption become less likely and the barrier closer; the bank, short the note, gains.",
    ),
)


def _risk_sentences(g: dict, n_paths: int) -> list[str]:
    """One sentence per sensitivity; the sign is stated only when the estimate is at least 2 standard errors from zero."""
    out = []
    for name, value, stderr, positive, negative in RISK_SENTENCES:
        v, se = float(g[value]), abs(float(g.get(stderr) or 0.0))
        if abs(v) < TWO_SE * se or v == 0.0:
            out.append(f"{name}: sign not resolved at {n_paths:,} paths (the estimate is less than 2 standard errors from zero).")
        else:
            out.append(f"{name}: {positive if v > 0 else negative}")
    return out


def _eur(x: float, signed: bool = True) -> str:
    return f"EUR {x:+,.0f}" if signed else f"EUR {x:,.0f}"


def _pm(value: float, se: float | None) -> str:
    """'EUR +64,466 (s.e. 433)' for a published bank exposure."""
    return f"{_eur(value)} (s.e. {se:,.0f})" if se is not None else _eur(value)


def _bank(node) -> tuple[float, float | None]:
    """(bank_eur_per_10m, its standard error) of an exposure leaf of risk.json."""
    return float(node["bank_eur_per_10m"]), state.finite_number(node.get("bank_stderr_eur_per_10m"))


def _published_bank_book(market: MarketSnapshot, record: dict) -> None:
    """The bank book of risk.json, shown without a click: hedge, vega, theta, scenario grid, 2008 scenarios, delta and vega
    profiles, vega by maturity bucket. Every figure carries the standard error the file records.
    """
    mc = record["mc"]
    n_paths = mc["n_paths"]
    exposures = record["exposures_inception"]
    st.subheader("Published bank book")
    st.caption(
        f"Source: results/metrics/risk.json, valuation date {market.valuation_date.isoformat()}, written by scripts/run_risk.py on {record.get('generated_on', 'an unrecorded date')}: "
        f"{n_paths:,} paths, {mc['steps_per_year']} steps a year, seed {mc['seed']}, note at a {pct(record['coupon']['value'])} coupon. "
        "EUR per EUR 10m of notes sold, the bank short the note; positive means the bank gains. Standard errors are one s.e. of the paired path differences."
    )
    delta = record["hedges_per_10m"]["delta"]
    theta, net = exposures["theta_1w"], exposures["theta_1w_net_of_discount_unwind"]
    a, b, c, d = st.columns(4)
    a.metric(
        "FESX contracts to buy", f"{delta['contracts']:.1f}",
        help="Index futures (EUR 10 per point) the bank buys at issue so that its position does not move with the index to first order: "
        "minus the bank's delta, that is the note's delta, since the bank is short the note.",
    )
    a.caption(f"s.e. {delta['contracts_stderr']:.1f}")
    vega, vega_se = _bank(exposures["vega"])
    b.metric("Vega, EUR per vol point", f"{vega:+,.0f}", help="Change of the bank's position for +1 vol point on every quoted implied vol, the surface refitted. Positive: the bank is long volatility.")
    b.caption(f"s.e. {vega_se:,.0f}")
    g, g_se = _bank(theta)
    n_, n_se = _bank(net)
    c.metric("1-week theta, EUR", f"{g:+,.0f}", help="Bank P&L over five trading days from the passage of time alone, gross: it includes the unwind of the discounting, which a desk offsets with interest on the issue proceeds.")
    c.caption(f"s.e. {g_se:,.0f}")
    d.metric("1-week theta net of carry, EUR", f"{n_:+,.0f}", help="The same theta without the discount unwind: time decay of the knock-in put, the autocall and the coupon digitals, plus the drift of the forwards.")
    d.caption(f"s.e. {n_se:,.0f}")

    grid = record["scenarios"]["grid"]
    st.subheader("Scenario grid: bank P&L after an instantaneous move")
    st.pyplot(
        charts.scenario_grid(grid["spot_moves"], grid["vol_moves_vol_points"], grid["unhedged_eur_per_10m"], grid["unhedged_stderr"],
                             grid["delta_hedged_eur_per_10m"], grid["delta_hedged_stderr"]),
        clear_figure=True,
    )
    st.caption(
        "Spot moved with the barriers at the original fixing, every quoted implied vol shifted in parallel and the surface refitted; delta-hedged means short-covered with index futures "
        "sized on the inception delta. An instantaneous jump: no rehedging, no funding, no bid-offer."
    )
    with st.expander("Numbers behind the grid (EUR k per EUR 10m, +/- one standard error)"):
        columns = [f"{100 * s:+.0f}%" for s in grid["spot_moves"]]
        rows = [f"{v:+g} vol points" for v in grid["vol_moves_vol_points"]]
        for name, key in (("Unhedged", "unhedged"), ("Delta-hedged", "delta_hedged")):
            values, ses = grid[f"{key}_eur_per_10m"], grid[f"{key}_stderr"]
            st.caption(f"{name}; columns: index move, rows: parallel vol move")
            table(
                pd.DataFrame([[f"{v / 1e3:+,.0f} +/- {e / 1e3:,.0f}" for v, e in zip(vrow, erow)] for vrow, erow in zip(values, ses)], index=rows, columns=columns),
                index=True,
            )

    st.subheader("2008-type crash")
    crisis = []
    for key in ("crisis_2008_like", "crisis_2008_term_structure"):
        block = record["scenarios"].get(key)
        if not isinstance(block, dict) or block.get("computed") is False:
            crisis.append((key.replace("_", " "), "not computed", "not computed", "not computed"))
            continue
        move = f"Spot {100 * block['spot_move']:+.0f}%, dividend yield x{block['dividend_scale']:g}, "
        label = move + (
            f"every quoted vol {block['vol_move_vol_points']:+g} points" if "vol_move_vol_points" in block
            else f"2008 VSTOXX term-structure change ({block['shift_at_5y_vol_points']:+.1f} points at 5y)"
        )
        crisis.append((
            label,
            _pm(block["unhedged_eur"], block["unhedged_stderr"]),
            _pm(block["delta_hedged_eur"], block["delta_hedged_stderr"]),
            f"{pct(block['note_price'], 1)} (s.e. {se_pt(block['note_price_stderr'])})",
        ))
    table(pd.DataFrame(crisis, columns=["Scenario", "Bank P&L, unhedged", "Bank P&L, delta-hedged", "Note value after"]))

    st.subheader("Delta and vega against the index level")
    ref = record["profiles"]["reference"]
    st.pyplot(
        charts.risk_profiles(ref["spot_levels"], ref["bank_delta_eur_per_1pct"], ref["bank_delta_stderr"], ref["bank_vega_eur_per_vol_point"], ref["bank_vega_stderr"]),
        clear_figure=True,
    )
    buckets = record["vega_by_maturity_bucket"]["buckets"]
    labels = [f"{lo:g} to {hi:g}" for lo, hi in (b_["bucket_years"] for b_ in buckets)]
    values, ses = zip(*(_bank(b_["central"]) for b_ in buckets))
    last_obs = float(record["spec"]["maturity_years"])
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Vega by maturity bucket")
        st.pyplot(charts.vega_buckets(labels, values, ses, [b_["bucket_years"][0] >= last_obs for b_ in buckets]), clear_figure=True)
    with right:
        st.caption(
            "Vega of the quotes of one maturity bucket at a time, the surface refitted. Grey: a bucket entirely beyond the note's last observation, whose vega is leakage of the "
            "parametric refit into the local vol, not exposure; it measures the resolution of this decomposition. The buckets need not add up to the parallel vega."
        )


def _published_worst_of(inputs: Inputs, market: MarketSnapshot) -> bool:
    """Bank exposures of the worst-of from risk.json for the window the page prices; False (with a sentence on the page) when
    the file does not describe the page's snapshot, terms and inputs.
    """
    record, why = state.published_risk_check(market, inputs.terms, None, inputs.funding_spread)
    b = inputs.basket
    block = None
    if record is not None:
        worst = record.get("worst_of") if isinstance(record.get("worst_of"), dict) else {}
        if b is None or b.vol_window != b.corr_window or b.vol_window == state.WINDOW_MANUAL:
            why = "The published worst-of exposures are computed on a realised window; the volatilities or the correlation on this page are typed or from different windows."
        elif b.rate_typed or b.div_typed:
            why = "The published worst-of exposures use the snapshot's 5-year rate and index dividend yield; the page uses typed ones."
        elif not math.isclose(inputs.target_price, state.finite_number(worst.get("target_price")) or -1.0, abs_tol=1e-12):
            why = "The published worst-of exposures are solved for another target model value than the one on this page."
        else:
            block = next((blk for blk in (worst, worst.get("full_sample_window")) if isinstance(blk, dict) and blk.get("window") == b.vol_window), None)
            if block is None:
                why = f"results/metrics/risk.json has no worst-of block for the {b.vol_window} window."
            else:
                # The page's realised window must be the one the published exposures were computed on.
                est = state.realised_basket(b.vol_window, market.valuation_date)
                recorded = block["inputs"].get("realised_window_returns") if isinstance(block.get("inputs"), dict) else None
                if recorded != [est["start"], est["end"]]:
                    shown = f"{recorded[0]} to {recorded[1]}" if isinstance(recorded, list) and len(recorded) == 2 else "an unrecorded window"
                    why = f"results/metrics/risk.json is computed on the returns of {shown}; the page's window runs from {est['start']} to {est['end']}."
                    block = None
    if block is None:
        st.info(f"No published bank book is shown for the worst-of: {why}")
        return False
    try:
        mc, win = worst["mc"], block["inputs"]["realised_window_returns"]
        st.subheader("Published bank book, worst-of")
        st.warning(
            f"**Realised, not implied.** These exposures are computed on realised volatilities and correlations ({win[0]} to {win[1]}, {block['inputs']['n_daily_returns']:,} daily returns): "
            "the snapshot has no single-stock options, whereas a desk marks implied volatilities and an implied correlation."
        )
        st.caption(
            f"Source: results/metrics/risk.json, worst_of, window {b.vol_window}: {mc['n_paths']:,} paths, seed {mc['seed']}, note at its solved coupon "
            f"{pct(block['coupon'], 2)} (s.e. {bp(block['coupon_stderr'])}) for a model value of {pct(inputs.target_price, 1)}. EUR per EUR 10m of notes, the bank short the note; positive means the bank gains."
        )
        corr = block["correlation_per_plus_0_05_parallel"]
        names = [state.TICKER_NAMES.get(tk, tk) for tk in worst["basket"]]
        cols = st.columns(5)
        cols[0].metric(
            "Correlation +0.05, every pair", f"{corr['bank_eur']:+,.0f}",
            help="Change of the bank's position when every pairwise correlation rises by 0.05. Negative: the bank is short correlation, because the note it is short is worth more when the stocks move together.",
        )
        cols[0].caption(f"EUR, s.e. {corr['bank_stderr']:,.0f}")
        for col, (ticker, name) in zip(cols[1:4], zip(worst["basket"], names)):
            leaf = block["vol_per_vol_point_by_stock"][ticker]
            col.metric(f"Vega, {name}", f"{leaf['bank_eur']:+,.0f}", help="Change of the bank's position for +1 vol point on this stock's volatility alone. Positive: the bank is long this stock's volatility.")
            col.caption(f"EUR per vol point, s.e. {leaf['bank_stderr']:,.0f}")
        div = block["dividend_per_10bp_all_stocks"]
        cols[4].metric("Dividend +10 bp, all stocks", f"{div['bank_eur']:+,.0f}", help="Change of the bank's position when every stock's dividend yield rises by 10 bp. Positive: the bank gains.")
        cols[4].caption(f"EUR, s.e. {div['bank_stderr']:,.0f}")
        if corr.get("significant") and corr["bank_eur"] < 0:
            st.write("Measured: the bank loses when correlation rises, a short-correlation position (sign confirmed beyond two standard errors).")
    except (KeyError, TypeError, ValueError, IndexError) as err:
        st.info(f"results/metrics/risk.json has an unexpected worst-of layout ({type(err).__name__}: {_first_line(err)}); nothing is shown from it.")
        return False
    return True


def risk_tab(inputs: Inputs, coupon: float, market: MarketSnapshot) -> None:
    """Risk tab. On the base note the published bank book is shown at once; below it, the sensitivities of this page's terms
    are recomputed on click (the bumped markets and paths are cached).
    """
    if inputs.underlying != INDEX:
        st.info("Sensitivities are computed for the Euro Stoxx 50 note, where the bumps act on the calibrated market (spot, surface, curves). Select the index underlying.")
        _published_worst_of(inputs, market)
        return
    if coupon < 0.0:
        st.warning("The sensitivities need a non-negative coupon: choose a custom coupon or change the terms so that the solved coupon is positive.")
        return
    record, why = state.published_risk_check(market, inputs.terms, coupon, inputs.funding_spread)
    if record is not None:
        try:
            _published_bank_book(market, record)
        except (KeyError, TypeError, ValueError, IndexError) as err:
            st.info(f"results/metrics/risk.json has an unexpected layout ({type(err).__name__}: {_first_line(err)}); the published bank book is not shown.")
    else:
        st.info(f"No published bank book is shown: {why} The sensitivities of these terms are computed below.")
    st.subheader("Sensitivities of the terms on this page")
    key = (tuple(sorted(inputs.terms.items())), coupon, inputs.target_price, inputs.funding_spread, inputs.n_paths, inputs.seed, inputs.market_key)
    b = DEFAULT_BUMPS
    st.write(
        f"Central finite differences of the note price at a {pct(coupon)} coupon on common random numbers: index +/-{100 * b['spot']:g}% (strike kept at the original fixing), "
        f"volatility +/-{100 * b['vol']:g} point on every quoted implied vol with a refit of the surface, zero rate +/-{1e4 * b['rate']:g} bp, dividend yield +/-{1e4 * b['div']:g} bp. "
        "Positive means the note gains when the factor rises. The first click refits the surface and simulates the nine runs (several seconds); "
        "a later click on the same dates and paths, after a new barrier, coupon or memory switch, re-prices the cached runs."
    )
    if st.button("Compute sensitivities", key="risk_run", type="primary"):
        try:
            st.session_state["risk"] = (
                key, state.risk(inputs.terms, coupon, inputs.target_price, inputs.funding_spread, inputs.n_paths, inputs.seed, inputs.market_key)
            )
        except (RuntimeError, ValueError) as err:
            st.error(f"Sensitivities could not be computed with these terms: {err}")
            return
    saved = st.session_state.get("risk")
    if saved is None:
        return
    if saved[0] != key:
        st.info("The terms or the market snapshot changed since the last run: click the button to recompute.")
        return
    g = saved[1]
    b = g["bumps"]
    spec_rows = [
        (f"Delta, per +{100 * b['spot']:g}% index", "delta_per_1pct_spot", "delta_stderr"),
        (f"Gamma, second difference for a +/-{100 * b['spot']:g}% index move", "gamma_per_1pct_spot_squared", "gamma_stderr"),
        (f"Vega, per +{100 * b['vol']:g} vol point (parallel, surface refit)", "vega_per_vol_point", "vega_stderr"),
        (f"Rho, per +{1e4 * b['rate']:g} bp zero rate", "rho_per_10bp", "rho_stderr"),
        (f"Dividend, per +{1e4 * b['div']:g} bp dividend yield", "dividend_per_10bp", "dividend_stderr"),
    ]
    rows = [
        (
            label,
            f"{100 * g[v]:+.3f}%",
            f"{100 * g[e]:.3f} pt",
            f"{NOTIONAL * g[v]:+,.0f}",
            f"{NOTIONAL * g[e]:,.0f}",
            f"{-NOTIONAL * g[v]:+,.0f}",
        )
        for label, v, e in spec_rows
    ]
    table(
        pd.DataFrame(
            rows,
            columns=["Sensitivity", "Note, % of notional", "Standard error", "Note, EUR per 10m", "Standard error (EUR)", "Bank (short the note), EUR per 10m"],
        )
    )
    contracts, contracts_se = state.fesx_contracts(g["delta_per_1pct_spot"], g["delta_stderr"], market.spot)
    st.metric(
        "FESX contracts the bank buys, per 10m", f"{contracts:.1f}",
        help="The bank is short the note, so it hedges by trading the note's delta: delta per 1% index move times EUR 10m, divided by what one FESX contract (EUR 10 per index point) moves for 1%. Positive: the bank buys.",
    )
    st.caption(f"s.e. {contracts_se:.1f}; live run, {inputs.n_paths:,} paths. Price at this coupon {pct(g['price'], 3)} (s.e. {se_pt(g['price_stderr'])}); rates and dividends bumped with the smile sticky in moneyness.")
    if not g.get("cached_runs", True):
        st.caption(
            f"The nine runs of this grid ({state.risk_runs_bytes(inputs.n_paths, inputs.spec.n_obs) / 1024**2:,.0f} MB) are above the {state.RISK_CACHE_LIMIT_BYTES // 1024**2} MB cache limit: "
            "they are recomputed at every click."
        )
    for sentence in _risk_sentences(g, inputs.n_paths):
        st.write(sentence)


# Market
def _nearest_expiry(market: MarketSnapshot, t: float) -> float:
    expiries = np.unique(market.quotes.T)
    return float(expiries[np.argmin(np.abs(expiries - t))])


def market_tab(market: MarketSnapshot) -> None:
    a, b, c = st.columns(3)
    a.metric("Spot (index points)", f"{market.spot:,.2f}")
    b.metric("Valuation date", market.valuation_date.isoformat())
    c.metric("Quotes used in the fit", f"{market.quotes.n:,}")
    maturities = np.arange(1.0, 6.0)
    zero = market.discount.zero_rate(maturities)
    div = implied_div_yield(market.discount, market.forward, maturities)
    fwd = market.fwd(maturities)
    atm = [atm_forward_vol(market, float(t)) for t in maturities]
    st.subheader("Curves and at-the-money-forward volatility")
    table(
        pd.DataFrame(
            {
                "Maturity (years)": [f"{t:g}" for t in maturities],
                "Zero rate (continuous)": [pct(v) for v in zero],
                "Implied dividend yield": [pct(v) for v in div],
                "Forward (index points)": [f"{v:,.1f}" for v in fwd],
                "ATM-forward implied vol": [pct(v) for v in atm],
            }
        )
    )
    q = market.quotes
    left, right = st.columns(2)
    with left:
        st.subheader("Smile at the 5y expiry")
        t5 = _nearest_expiry(market, 5.0)
        sel = np.isclose(q.T, t5)
        k = np.linspace(q.k[sel].min(), q.k[sel].max(), 200)
        st.pyplot(
            charts.smile(q.k[sel], q.iv[sel], k, market.surface.implied_vol(k, t5), t5, market.surface.kind),
            clear_figure=True,
        )
        st.caption(f"Nearest listed expiry to 5 years: {t5:.2f}y, {int(sel.sum())} out-of-the-money settlement quotes after filtering.")
    with right:
        st.subheader("Dupire local volatility")
        k = np.linspace(-0.9, 0.4, 131)
        curves = []
        for t in (1.0, 5.0):
            near = np.isclose(q.T, _nearest_expiry(market, t))
            curves.append(
                {"t": t, "k": k, "sigma": market.local_vol(k, t), "inside": (k >= q.k[near].min()) & (k <= q.k[near].max())}
            )
        st.pyplot(charts.local_vol(curves), clear_figure=True)
        st.caption("Dotted: outside the strikes kept in the fit at the nearest listed expiry, where the surface and the local vol are extrapolated.")

    _fit_residuals(market)
    st.subheader("Solved coupon and 5y ATM-forward vol across refreshes")
    ts = state.timeseries()
    if ts is not None:  # rows dated after the snapshot are not drawn
        ts = ts[ts["valuation_date"] <= pd.Timestamp(market.valuation_date)].reset_index(drop=True)
    missing = [] if ts is None else [c for c in ("coupon_solved", "atm_fwd_vol_5y") if c not in ts.columns]
    if ts is None or len(ts) < 2:
        n = 0 if ts is None else len(ts)
        if not _market_history_chart(market):
            st.write(
                "The history of the solved coupon and of the 5y ATM-forward implied vol appears here once results/timeseries.csv holds more than one refresh "
                f"(currently {n} readable row{'s' if n != 1 else ''})."
            )
    elif missing:
        st.write(f"results/timeseries.csv has no column {', '.join(missing)} (written by scripts/refresh.py): the history chart is not drawn.")
    else:
        se = ts["coupon_solved_stderr"] if "coupon_solved_stderr" in ts.columns else None
        st.pyplot(charts.coupon_history(ts["valuation_date"], ts["coupon_solved"], ts["atm_fwd_vol_5y"], se), clear_figure=True)
        ref = state.reference_run()
        paths = f"; {ref['n_paths']:,} paths in the current one" if ref is not None and ref.get("n_paths") else ""
        st.caption(
            f"One point per run of scripts/refresh.py (results/timeseries.csv): the solved coupon of the base note at a {pct(TARGET_PRICE, 0)} target model value "
            f"(the reference Monte Carlo run of that refresh, results/metrics/pricing.json{paths}) and the 5y ATM-forward implied vol of the calibrated surface "
            "on that valuation date. "
            + (
                "Error bars: one standard error of each run's Monte Carlo coupon (coupon_solved_stderr)."
                if se is not None
                else "No standard error is recorded (no coupon_solved_stderr column): the coupon points carry Monte Carlo noise that is not shown."
            )
        )


def _fit_residuals(market: MarketSnapshot) -> None:
    """How well the fitted surface reproduces the quotes: market minus fitted implied vol at every quote kept by the
    calibration, against log-moneyness, with the RMSE, the largest error and the count, and the published RMSE
    (calibration.json) when that file describes this snapshot.
    """
    st.subheader("Fit of the surface to the quotes")
    try:
        fit = state.fit_residuals(market)
    except ValueError as err:
        st.write(f"No fit residuals: {err}.")
        return
    a, b, c = st.columns(3)
    a.metric("RMSE of the fit (vol points)", f"{fit['rmse']:.3f}", help="Root mean square of market minus fitted implied vol over the quotes kept by the calibration, unweighted.")
    b.metric("Largest absolute error (vol points)", f"{fit['max_abs']:.2f}")
    c.metric("Quotes in the fit", f"{fit['n']:,}")
    labels = [f"{lo:g} to {hi:g} years" if hi < 50 else f"beyond {lo:g} years" for lo, hi in state.FIT_BUCKETS]
    left, right = st.columns([3, 2])
    with left:
        st.pyplot(charts.fit_residuals(fit["k"], fit["resid"], fit["bucket"], labels), clear_figure=True)
    with right:
        published, why = state.published_metrics("calibration.json", market)
        reference = state.finite_number(state.dig(published, "fit", "final_rmse_vol_points_unweighted"))
        if reference is None:
            st.caption(f"Not compared with the published calibration: {why or 'results/metrics/calibration.json records no fit.final_rmse_vol_points_unweighted.'}")
        elif abs(fit["rmse"] - reference) <= 1e-6:
            st.caption(f"Same RMSE as the published calibration (results/metrics/calibration.json, valuation date {published['valuation_date']}: {reference:.4f} vol points).")
        else:
            st.caption(
                f"Published calibration (results/metrics/calibration.json, valuation date {published['valuation_date']}): {reference:.4f} vol points, "
                f"{fit['rmse']:.4f} here: the snapshot and the file were not fitted on the same quotes."
            )
        st.caption(
            "Residual = market implied vol minus the fitted surface's, in vol points, at the out-of-the-money settlements the calibration kept; the quotes it filtered out are not drawn. "
            "A small residual says the surface reproduces the fitted quotes, not that the quotes are tradable prices."
        )


def _market_history_chart(market: MarketSnapshot) -> bool:
    """Coupon of the base note struck on each past valuation date (market_history.json), drawn while timeseries.csv has fewer
    than two rows. Rows dated after the snapshot are ignored. False when nothing can be drawn.
    """
    record, _why = state.published_metrics("market_history.json", market, require_date=False)
    if record is None:
        return False
    rows = state.history_rows_until(record.get("rows"), market.valuation_date.isoformat())
    usable = [r for r in rows if state.finite_number(r.get("coupon_solved")) is not None and state.finite_number(r.get("atm_fwd_vol_5y")) is not None]
    if len(usable) < 2:
        return False
    se = [state.finite_number(r.get("coupon_solved_stderr")) for r in usable]
    st.pyplot(
        charts.coupon_history([r["valuation_date"] for r in usable], [r["coupon_solved"] for r in usable], [r["atm_fwd_vol_5y"] for r in usable],
                              None if None in se else se),
        clear_figure=True,
    )
    grid = state.dig(record, "mc", "grid") or "reference grid"
    st.caption(
        f"Source: results/metrics/market_history.json, {len(usable)} valuation dates from {usable[0]['valuation_date']} to {usable[-1]['valuation_date']} "
        f"({grid}). The base note struck on each date at a {pct(TARGET_PRICE, 0)} target model value, priced with the same code and random numbers, so the changes between dates are market moves; "
        "error bars: one standard error of each coupon. results/timeseries.csv, written by each refresh, replaces this chart once it holds two rows."
    )
    return True


# Freshness
def _first_line(value, limit: int = 200) -> str:
    """First line of a status field (string, or a problem record with a message), at most `limit` characters."""
    if isinstance(value, dict):
        value = next((value[k] for k in ("message", "problem", "detail", "error", "reason") if isinstance(value.get(k), str)), value)
    lines = str(value).strip().splitlines()
    return lines[0][:limit] if lines else ""


DOCS_FINE = ("ok", "unchanged")


def docs_status_text(status: dict | None, on_disk: dict[str, dict] | None = None) -> str | None:
    """Sentence on the rendered documents when they are stale, else None. `on_disk` (`state.stale_documents`) wins over the
    `docs` block of refresh_status.json, which then only adds the render problems; without it the block is used alone
    ({"status": "ok" | "unchanged" | "stale", "failed_on", "problems", "documents"}, any field missing).
    """
    docs = status.get("docs") if isinstance(status, dict) else None
    verdict = docs.get("status") if isinstance(docs, dict) else docs
    verdict = verdict.strip() if isinstance(verdict, str) else ""
    block = docs if isinstance(docs, dict) else {}
    if on_disk:
        verdict, failed_on = "stale", max(d["failed_on"] for d in on_disk.values())
        shown = [f"{target} still shows the metrics of {d['shows']}" for target, d in on_disk.items()]
    elif on_disk is not None and verdict.lower() == "stale":
        return None  # the status block lags: no document on disk carries the banner any more
    elif not verdict or verdict.lower() in DOCS_FINE:
        return None
    else:
        failed_on = block.get("failed_on") if isinstance(block.get("failed_on"), str) else None
        documents = block.get("documents")
        shown = (
            [f"{target} still shows the metrics of {d['shows']}" for target, d in documents.items() if isinstance(d, dict) and isinstance(d.get("shows"), str)]
            if isinstance(documents, dict) else []
        )
    text = f" Rendered documents: {verdict}"
    if failed_on:
        text += f" (rendering failed on {failed_on[:10]})"
    if shown:
        text += ": " + "; ".join(shown)
    elif verdict.lower() == "stale":
        text += ": the documents rendered from the metrics still show those of an earlier refresh"
    text += "; this page reads the current results." if verdict.lower() == "stale" else "."
    problems = block.get("problems") if str(block.get("status", "")).strip().lower() == verdict.lower() else None
    if isinstance(problems, (str, dict)):
        problems = [problems]
    if isinstance(problems, list) and problems:
        first = _first_line(problems[0])
        if first:
            text += f" First render problem: {first}" + (f" ({len(problems)} in all)." if len(problems) > 1 else ".")
    return text


def _parse_time(value) -> datetime | None:
    """ISO 8601 timestamp of a status field as an aware UTC datetime (naive means UTC); None when absent or malformed."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        t = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _utc_text(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")


def _refresh_sentences(status: dict | None) -> tuple[list[str], str, str | None]:
    """(sentences on the last refresh, its state: "ok", "failed" (failed or interrupted) or "unknown" (status file unreadable),
    valuation date of a successful one).
    """
    if status is None:
        return ["No refresh recorded yet (results/refresh_status.json missing)."], "ok", None
    if state.UNREADABLE in status:
        return [f"results/refresh_status.json exists but cannot be read ({_first_line(status[state.UNREADABLE])}): the outcome of the last refresh is unknown."], "unknown", None
    verdict = str(status.get("status", "unknown"))
    vd = status.get("valuation_date") if isinstance(status.get("valuation_date"), str) and status.get("valuation_date") else None
    if verdict == "running":
        started = _parse_time(status.get("started_at"))
        now = datetime.now(timezone.utc)
        alive, how = state.run_alive(status, now)  # a local status is judged by the run lock; the age rule is for GitHub's
        when = f"started on {_utc_text(started)} UTC" if started else "start time not recorded"
        if how == state.LOCK_HELD:
            return [f"A refresh is running ({when}; its run lock is held)."], "ok", None
        if how == state.LOCK_FREE:
            return [f"A refresh ({when}) is no longer running: its run lock is free, so it was interrupted."], "failed", None
        if how == state.LOCK_OTHER:
            return [f"A refresh ({when}) is no longer running: another process holds the run lock now, so it was interrupted."], "failed", None
        if started is None:
            return ["results/refresh_status.json says a refresh is running but records no start time: it may have been interrupted."], "unknown", None
        if now - started <= timedelta(hours=RUNNING_STALE_HOURS):
            return [f"A refresh is running (started on {_utc_text(started)} UTC)."], "ok", None
        return [f"A refresh started on {_utc_text(started)} UTC has not finished after {RUNNING_STALE_HOURS} hours: it was probably interrupted."], "failed", None
    failed = verdict != "ok"
    finished = _parse_time(status.get("finished_at"))
    head = f"Last refresh: {verdict}" + (", up to date" if status.get("up_to_date") else "") + (f" on {_utc_text(finished)} UTC" if finished else "")
    sentences = [head + (f" for valuation date {vd}." if vd else ".")]
    if failed and status.get("reason"):
        reason = _first_line(status["reason"]).rstrip(". ")
        if reason:
            sentences.append(f"Reason: {reason}.")
    return sentences, ("failed" if failed else "ok"), (vd if not failed else None)


def _failure_sentence(failure: dict | None, status: dict | None) -> str | None:
    """Sentence on refresh_failure.json when refresh_status.json does not describe that failed run: the record is more
    recent, or precedes a run still running or interrupted (a "running" status is compared on started_at). Any field of
    either file may be missing or mistyped.
    """
    if failure is None:
        return None
    t_fail = _parse_time(failure.get("finished_at")) or _parse_time(failure.get("started_at"))
    running = isinstance(status, dict) and status.get("status") == "running"
    t_status = None
    if isinstance(status, dict):
        t_status = _parse_time(status.get("finished_at")) or (_parse_time(status.get("started_at")) if running else None)
    earlier = t_fail is not None and t_status is not None and t_fail <= t_status
    if earlier and not running:
        return None
    lead = "The refresh before it failed" if earlier else "A more recent refresh failed"
    attempted, step = failure.get("attempted_valuation_date"), failure.get("failed_step")
    details = [x for x in (
        f"{_utc_text(t_fail)} UTC" if t_fail else "",
        f"valuation date {attempted}" if isinstance(attempted, str) and attempted else "",
        f"{step} step" if isinstance(step, str) and step else "",
    ) if x]
    text = f"{lead} (results/refresh_failure.json" + (f": {', '.join(details)}" if details else "") + ")."
    reason = _first_line(failure.get("reason")).rstrip(". ") if failure.get("reason") else ""
    return text + (f" Reason: {reason}." if reason else "")


def _published_mismatch(valuation_date: str, refreshed: str | None) -> str | None:
    """Sentence when the published metrics (or the last successful refresh) describe another valuation date than the snapshot
    the page prices, as an interrupted refresh, a failed publish or a calibration run by hand leaves them.
    """
    dates = state.published_valuation_dates()
    if refreshed:
        dates["results/refresh_status.json (last successful refresh)"] = refreshed
    other = {source: vd for source, vd in dates.items() if vd != valuation_date}
    if not other:
        return None
    listed = "; ".join(f"{source}: {vd}" for source, vd in other.items())
    return (
        f"This page prices the snapshot of {valuation_date}, but the published results describe another valuation date ({listed}). "
        "The figures read from results/metrics, such as the reference run, are not compared with this snapshot. A refresh still running or "
        "interrupted after its calibration, a failed publish or a calibration run by hand leaves this state; the next successful refresh realigns them."
    )


def freshness_banner(market: MarketSnapshot, market_problem: str | None = None) -> None:
    """Valuation date and age of the snapshot, status of the last refresh. A warning when the snapshot is older than
    STALE_THRESHOLD_BUSINESS_DAYS, a refresh failed, `market_problem` says the pointed snapshot cannot be read, the
    published metrics are of another date, or rendered documents are stale.
    """
    vd = market.valuation_date.isoformat()
    age = market.age_business_days()
    sentences = [f"Market snapshot of {vd} ({age} business day{'s' if age != 1 else ''} old)."]
    if market_problem:
        sentences.append(
            f"The snapshot data/processed/market_latest.json points at cannot be read ({_first_line(market_problem)}): "
            "this page prices the newest older snapshot that can be read."
        )
    status = state.refresh_status()
    refresh, outcome, refreshed = _refresh_sentences(status)
    sentences += refresh
    failed = outcome == "failed"
    failure = _failure_sentence(state.refresh_failure(), status)
    if failure:
        sentences.append(failure)
        failed = True
    stale = market.is_stale()
    if stale:
        sentences.append(f"The snapshot is more than {STALE_THRESHOLD_BUSINESS_DAYS} business days old.")
    if stale or failed or market_problem:
        sentences.append("The figures on this page describe the last good snapshot, not today's market.")
    mismatch = _published_mismatch(vd, refreshed)
    if mismatch:
        sentences.append(mismatch)
    docs_text = docs_status_text(status if isinstance(status, dict) and state.UNREADABLE not in status else None, state.stale_documents())
    text = " ".join(sentences) + (docs_text or "")
    if stale or failed or outcome == "unknown" or market_problem or mismatch or docs_text:
        st.warning(text)
    else:
        st.info(text)
