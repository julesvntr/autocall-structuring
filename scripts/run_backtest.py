"""Historical backtest of the reference autocall: launch on every trading day since 2000-01-03.

Usage: uv run python scripts/run_backtest.py [--coupon 0.08]

The launch window starts at the first date of the basket closes, so the SX5E and worst-of scenarios share one window.
sx5e_base_full_history launches from the first SX5E date; sx5e_decrement_5pct launches on a synthetic 5% decrement index
(autocall.backtest.history) next to the same launches on the price index.
Coupon: --coupon, else coupon_quoted of results/metrics/pricing.json (fallback coupon_solved), else 0.08 as a placeholder.
Reads data/processed/sx5e_history.csv and basket_closes.csv, and for the decrement scenario sx5t_history.csv and
sx5e_dividend_points.csv (without them that scenario is written with computed False and the reason). The splice validation
needs data/raw/stoxx/hbrbcpe.txt and a Yahoo ^STOXX50E archive, fetched with scripts/fetch_data.py fetch --source stoxx
and --source yahoo. A missing input stops the script with the command that provides it.
Writes results/metrics/backtest.json and results/figures/backtest_*.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from autocall.analysis.config import BASKET as BASKET_TICKERS
from autocall.backtest.backtest import calendar_gap_impact, run_backtest, summarize
from autocall.backtest.history import (
    BASKET_PROCESSED_FILE,
    DECREMENT_RATE,
    INDEX_DECIMALS,
    MAX_CHAIN_GAP_DAYS,
    SPLICE_TOLERANCE,
    STOXX_FILE,
    SX5E_DIVIDEND_POINTS_FILE,
    SX5E_PROCESSED_FILE,
    SX5T_PROCESSED_FILE,
    decrement_series,
    drop_non_trading_days,
    launches_on_continuous_series,
    load_basket_history,
    load_sx5e_gross_return_history,
    load_sx5e_history,
    load_sx5t_history,
    overlap_validation,
    read_stoxx_file,
    series_gaps,
    six_extra_holiday,
    splice_sources,
    tail_calendar_gaps,
)
from autocall.data import yahoo
from autocall.market import resolve_market_date
from autocall.plotting import GREY, INDIGO, INK, ONE_COL, ROSE, TWO_COL, WINE, band_candidates, cloud_candidates, ink_on, label_widest_band, place_text, plt, save
from autocall.product import AutocallSpec
from autocall.results import DATA_RAW, METRICS, ROOT, save_metrics

LAUNCH_START = "2000-01-03"  # first date of data/processed/basket_closes.csv: one launch window for the index and the worst-of (main stops if the file starts later)
SX5E_LIVE_LAUNCH = "1998-02-26"  # EURO STOXX 50 launch date: earlier values of the SX5E file are STOXX back-calculations
PLACEHOLDER_COUPON = 0.08
DECREMENT_SCENARIO = "sx5e_decrement_5pct"
COUPON_GRID = [0.05, 0.06, 0.07, 0.08, 0.09, 0.10]
BASKET = list(BASKET_TICKERS)  # autocall.analysis.config.BASKET: TotalEnergies, LVMH, Sanofi

# Outcome colours shared by the backtest figures: called, matured at 100%, matured with a loss.
OUTCOME_COLORS = (GREY, INDIGO, WINE)


def snapshot_date() -> str | None:
    """Valuation date of the market snapshot the pipeline prices on, None without any snapshot."""
    try:
        return resolve_market_date().isoformat()
    except FileNotFoundError:
        return None


def resolve_coupon(cli_value: float | None, market_date: str | None = None) -> tuple[float, str]:
    """Coupon of the backtest: --coupon, else pricing.json's quoted (or solved) coupon, else the placeholder.

    A pricing.json coupon quoted on another valuation date than `market_date` (or on none) stops the run with SystemExit
    instead of replaying another date's terms. Without a snapshot (market_date None) nothing is compared.
    """
    if cli_value is not None:
        return cli_value, "command line (--coupon)"
    path = METRICS / "pricing.json"
    if path.exists():
        pricing = json.loads(path.read_text())
        for key in ("coupon_quoted", "coupon_solved"):
            value = pricing.get(key)
            if isinstance(value, (int, float)) and np.isfinite(value) and value > 0:
                if market_date is not None and pricing.get("valuation_date") != market_date:
                    raise SystemExit(
                        f"error: results/metrics/pricing.json quotes {key} on the market of {pricing.get('valuation_date')}, the market snapshot is of {market_date}: "
                        "re-run scripts/run_pricing.py on this snapshot first"
                    )
                return float(value), f"results/metrics/pricing.json: {key}"
        return PLACEHOLDER_COUPON, "placeholder pending pricing (results/metrics/pricing.json has no positive coupon_quoted or coupon_solved)"
    return PLACEHOLDER_COUPON, "placeholder pending pricing"


def repo_relative(path: Path | str) -> str:
    """Path as written in the metrics: relative to the repository root when inside it, so no home directory appears.

    A relative path is read against the root, not the working directory.
    """
    p = Path(path)
    p = (p if p.is_absolute() else ROOT / p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def splice_validation(stoxx_path: Path = STOXX_FILE, raw_root: Path = DATA_RAW) -> dict:
    """Frozen official SX5E file against Yahoo ^STOXX50E on their overlap, and the Yahoo tail calendar.

    Yahoo is the newest archive of autocall.data.yahoo, rounded to INDEX_DECIMALS. Raises FileNotFoundError naming the
    fetch command when an input is missing.
    """
    if not Path(stoxx_path).exists():
        raise FileNotFoundError(f"{stoxx_path} not found: the splice validation needs the frozen STOXX file; run `uv run python scripts/fetch_data.py fetch --source stoxx`")
    found = yahoo.latest_close_series(yahoo.SYMBOLS["SX5E"], raw_root, decimals=INDEX_DECIMALS)
    if found is None:
        raise FileNotFoundError(f"no Yahoo ^STOXX50E archive under {Path(raw_root) / 'yahoo'}: run `uv run python scripts/fetch_data.py fetch --source yahoo`")
    yahoo_closes, info = found
    stoxx, calendar_counts = drop_non_trading_days(read_stoxx_file(stoxx_path))
    spliced = splice_sources([("stoxx_file", stoxx), ("yahoo", yahoo_closes)])
    tail = yahoo_closes[yahoo_closes.index > stoxx.index[-1]]
    # Weekdays absent from the Yahoo-sourced tail that are not TARGET closing days: possible
    # Eurex/Xetra sessions missing because Yahoo follows the SIX (Zurich) calendar.
    tail_gaps = tail_calendar_gaps(tail)
    by_holiday = [six_extra_holiday(d) for d in tail_gaps]
    return {
        "yahoo_exchange": info["exchange"],
        "yahoo_tail_weekdays_missing_not_target_holiday": [d.date().isoformat() for d in tail_gaps],
        "yahoo_tail_missing_by_holiday": {k: by_holiday.count(k) for k in sorted(set(by_holiday))},
        **overlap_validation(stoxx, yahoo_closes, "stoxx", "yahoo", SPLICE_TOLERANCE),
        "n_yahoo_tail_weekdays_missing_not_target_holiday": int(len(tail_gaps)),
        "n_yahoo_tail_days": int(len(tail)),
        "stoxx_calendar_cleaning": calendar_counts,
        "n_days_spliced": int(len(spliced)),
        "yahoo_file": repo_relative(info["file"]),
    }


def used_calendar_gaps(sx5e: pd.Series, after: str) -> tuple[pd.DatetimeIndex, dict]:
    """Weekdays after `after` (the frozen file's last date) missing from `sx5e` and not TARGET closing days, with their count per SIX holiday.

    Measured on the processed series itself, which also holds official 3-month-file closes that can fall on SIX holidays Yahoo lacks.
    """
    gaps = tail_calendar_gaps(sx5e[sx5e.index > pd.Timestamp(after)])
    labels = [six_extra_holiday(d) for d in gaps]
    return gaps, {k: labels.count(k) for k in sorted(set(labels))}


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


def format_counts(counts: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))


def describe(spec: AutocallSpec) -> str:
    """Terms of the note in words, generated from the spec so that the text cannot drift from it."""

    def pct(x: float) -> str:
        return f"{100 * x:g}%"

    freq = {1: "annual", 2: "semi-annual", 4: "quarterly", 12: "monthly"}.get(spec.obs_per_year, f"{spec.obs_per_year} per year")
    callable_trig = spec.triggers()[np.isfinite(spec.triggers())]
    trigger = (
        f"autocall trigger {pct(callable_trig[0])}"
        if np.all(callable_trig == callable_trig[0])
        else "autocall trigger " + " / ".join(pct(x) for x in callable_trig)
    )
    return (
        f"{spec.maturity_years}y, {freq} observations, {trigger} from observation {spec.first_call_obs}, "
        f"coupon barrier {pct(spec.coupon_barrier)} {'with' if spec.memory else 'without'} memory, "
        f"European protection {pct(spec.protection_barrier)}"
    )


def keep_continuous(df: pd.DataFrame, gaps: pd.DataFrame | None) -> pd.DataFrame:
    """Launches whose scheduled window [launch, last observation] holds no gap of `gaps` (`series_gaps`); `gaps` None keeps all.

    The attributes of the table (coupon, right-censoring counts) are kept and `n_excluded_discontinuity` is added.
    """
    if gaps is None or len(gaps) == 0:
        return df
    ok = launches_on_continuous_series(df["launch_date"], df["maturity_date"], gaps)
    out = df[ok].reset_index(drop=True)
    out.attrs.update({**df.attrs, "n_excluded_discontinuity": int((~ok).sum())})
    return out


def run_scenario(
    prices, spec: AutocallSpec, coupon: float, description: str, basket: list[str] | None, launch_start: str = LAUNCH_START, exclude_gaps: pd.DataFrame | None = None
) -> tuple[dict, pd.DataFrame]:
    """Backtest at the base coupon, plus IRR statistics over the coupon grid.

    `exclude_gaps` (`series_gaps` of the prices) drops the launches whose window contains a gap; None keeps every launch
    that is not right-censored.
    """
    df = keep_continuous(run_backtest(prices, spec, coupon, launch_start), exclude_gaps)
    summary = summarize(df, spec)
    by_coupon = {}
    for c in COUPON_GRID:
        s = summarize(keep_continuous(run_backtest(prices, spec, c, launch_start), exclude_gaps), spec)
        by_coupon[f"{c:.2f}"] = s["coupon_dependent"]
    out = {
        "description": f"{description}: {describe(spec)}",
        "launch_start": launch_start,
        "underlying": basket if basket else ["SX5E"],
        "spec": spec_dict(spec),
        **summary,
        "irr_by_coupon": by_coupon,
    }
    return out, df


def subset(df: pd.DataFrame, mask) -> pd.DataFrame:
    """Rows of a backtest table where `mask` holds, keeping the table's attrs."""
    out = df[np.asarray(mask, dtype=bool)].reset_index(drop=True)
    out.attrs.update(df.attrs)
    return out


def compact_summary(df: pd.DataFrame, spec: AutocallSpec) -> dict | None:
    """Headline statistics of a backtest table, for side-by-side comparison: launches, call, loss, life and IRR at the table's coupon. None for an empty table."""
    if len(df) == 0:
        return None
    s = summarize(df, spec)
    ln, ci, cd = s["launches"], s["coupon_independent"], s["coupon_dependent"]
    return {
        "n_launches": ln["n_launches"],
        "first_launch": ln["first_launch"],
        "last_launch": ln["last_launch"],
        "end_probability": ci["end_probability"],
        "called_at_first_callable_date": ci["called_at_first_callable_date"],
        "p_called": ci["p_called"],
        "p_matured_full_redemption": ci["p_matured_full_redemption"],
        "p_matured_capital_loss": ci["p_matured_capital_loss"],
        "loss_given_loss_mean": ci["loss_given_loss_mean"],
        "loss_given_loss_worst": ci["loss_given_loss_worst"],
        "expected_life_years_act365": ci["expected_life_years_act365"],
        "irr_mean": cd["irr_mean"],
        "irr_median": cd["irr_median"],
        "irr_p5": cd["irr_p5"],
        "irr_share_negative": cd["irr_share_negative"],
    }


COMPARED = ("called_at_first_callable_date", "p_matured_capital_loss", "loss_given_loss_mean", "expected_life_years_act365", "irr_mean", "irr_median")


def difference(a: dict | None, b: dict | None, keys=COMPARED) -> dict | None:
    """a - b for the statistics `keys` of two compact summaries (None where either is missing)."""
    if a is None or b is None:
        return None
    return {k: (None if a[k] is None or b[k] is None else a[k] - b[k]) for k in keys}


def annualised_drift(a: pd.Series, b: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Annualised log difference of two index series between two dates, ln[(a_end / a_start) / (b_end / b_start)] / years (ACT/365)."""
    years = (end - start).days / 365.0
    return float(np.log((a[end] / a[start]) / (b[end] / b[start])) / years)


def decrement_scenario(sx5e: pd.Series, base: AutocallSpec, coupon: float) -> tuple[dict, dict[str, pd.DataFrame]]:
    """The reference note on a 5% decrement index: chained gross return (SX5T net, then SX5E plus dividend points) x exp(-0.05 t), t ACT/365.

    The price-index, gross-return and decrement backtests share one calendar, the same launches and the price-index coupon.
    Without SX5T, the dividend points or a valid chain: {"computed": False, "reason"} and no frames."""
    try:
        chain = load_sx5e_gross_return_history(sx5e=sx5e)
        raw_sx5t_gaps = series_gaps(load_sx5t_history().index)
    except (FileNotFoundError, ValueError) as exc:
        return {"computed": False, "reason": f"{type(exc).__name__}: {exc}", "inputs": [repo_relative(SX5T_PROCESSED_FILE), repo_relative(SX5E_DIVIDEND_POINTS_FILE)]}, {}
    switch = chain.attrs["net_gross_switch"]
    last_net, first_gross = pd.Timestamp(switch["last_net_date"]), pd.Timestamp(switch["first_gross_date"])
    common = chain.index.intersection(sx5e.index)
    price, gross = sx5e.reindex(common), chain.reindex(common)
    dec_full = decrement_series(chain)
    dec = dec_full.reindex(common)
    gaps = series_gaps(common)
    first = common[0].date().isoformat()
    out, df_d = run_scenario(
        dec, base, coupon, f"SX5E synthetic {100 * DECREMENT_RATE:g}% decrement index (gross-return series x exp(-{DECREMENT_RATE:g} t)), reference product", None, launch_start=first, exclude_gaps=gaps
    )
    df_p = keep_continuous(run_backtest(price, base, coupon, first), gaps)
    df_g = keep_continuous(run_backtest(gross, base, coupon, first), gaps)
    for name, df in (("price index", df_p), ("gross return", df_g)):
        if not np.array_equal(df["launch_date"].to_numpy(), df_d["launch_date"].to_numpy()):
            raise RuntimeError(f"the {name} backtest and the decrement backtest launch on different dates: the common calendar is broken")
    frames = {"price_index": df_p, "gross_return": df_g, "decrement": df_d}

    net_only = (df_d["maturity_date"] <= last_net).to_numpy()
    gross_only = (df_d["launch_date"] >= first_gross).to_numpy()
    crossing = ~net_only & ~gross_only
    groups = {"net_only": net_only, "crossing_the_switch": crossing, "gross_only": gross_only}
    windows = {
        "net_only": f"last scheduled observation on or before {last_net.date()}: SX5T net return only",
        "crossing_the_switch": f"launch on or before {last_net.date()} and last scheduled observation after it: net return then gross",
        "gross_only": f"launch on or after {first_gross.date()}: SX5E price + distribution points only",
    }
    by_basis = {
        label: {
            "window": windows[label],
            "n_launches": int(mask.sum()),
            "price_index": compact_summary(subset(df_p, mask), base),
            "gross_return": compact_summary(subset(df_g, mask), base),
            "decrement": compact_summary(subset(df_d, mask), base),
            "decrement_minus_price_index": difference(compact_summary(subset(df_d, mask), base), compact_summary(subset(df_p, mask), base)),
        }
        for label, mask in groups.items()
    }
    summaries = {k: compact_summary(f, base) for k, f in frames.items()}
    n = {label: int(mask.sum()) for label, mask in groups.items()}

    span_sx5e = sx5e.index[(sx5e.index >= common[0]) & (sx5e.index <= common[-1])]
    sx5e_not_in_chain = span_sx5e.difference(common)
    chain_not_in_sx5e = chain.index.difference(sx5e.index)
    impact = calendar_gap_impact(common, sx5e_not_in_chain, pd.DatetimeIndex(df_d["launch_date"]), base)
    drift = {
        "gross_return_minus_price_index": {"all": annualised_drift(gross, price, common[0], common[-1]), "net_segment": annualised_drift(gross, price, common[0], last_net)},
        "decrement_minus_price_index": {"all": annualised_drift(dec, price, common[0], common[-1]), "net_segment": annualised_drift(dec, price, common[0], last_net)},
    }
    out.update(
        {
            "computed": True,
            "index": {
                "construction": (
                    f"gross-return series: SX5T (net return) up to {last_net.date()}, then the SX5E price index plus the daily STOXX distribution points (gross), reinvested at the ex-date close, "
                    f"level continuous at the switch; decrement index = gross-return series x exp(-{DECREMENT_RATE:g} t), t in years = calendar days since {dec_full.attrs['base_date']} / 365 (ACT/365)"
                ),
                "decrement_rate": DECREMENT_RATE,
                "day_count": dec_full.attrs["day_count"],
                "synthetic": True,
                "official_index": "EURO iSTOXX 50 Decrement 5% (ISXE50D5): its history is licensed STOXX data and is not used; its official percentage-decrement formula and day count were not checked here",
                "files": [repo_relative(SX5E_PROCESSED_FILE), repo_relative(SX5T_PROCESSED_FILE), repo_relative(SX5E_DIVIDEND_POINTS_FILE)],
                "first_date": common[0].date().isoformat(),
                "last_date": common[-1].date().isoformat(),
                "n_dates": int(len(common)),
                "n_sx5e_dates_not_in_chain": int(len(sx5e_not_in_chain)),
                "n_chain_dates_not_in_sx5e": int(len(chain_not_in_sx5e)),
                "dates_in_chain_not_in_sx5e": [d.date().isoformat() for d in chain_not_in_sx5e],
                "calendar_gap_impact": impact,
                "dividend_coverage": chain.attrs["dividend_coverage"],
                "chain_check_against_official_net_index": chain.attrs["chain_check"],
                "annualised_drift_vs_price_index": drift,
                "max_abs_decrement_over_gross_return_minus_exp_check": float(np.abs(dec / gross - np.exp(-DECREMENT_RATE * ((common - dec_full.index[0]).days.to_numpy() / 365.0))).max()),
            },
            "continuity": {
                "max_gap_calendar_days": MAX_CHAIN_GAP_DAYS,
                "n_gaps_on_the_chained_series": int(len(gaps)),
                "gaps": [{"before": r.before.date().isoformat(), "after": r.after.date().isoformat(), "calendar_days": int(r.calendar_days)} for r in gaps.itertuples()],
                "n_launches_excluded_discontinuity": int(df_d.attrs.get("n_excluded_discontinuity", 0)),
                "raw_sx5t_gaps_bridged_by_the_chain": [{"before": r.before.date().isoformat(), "after": r.after.date().isoformat(), "calendar_days": int(r.calendar_days)} for r in raw_sx5t_gaps.itertuples()],
                "reading": "a launch is kept only when no gap longer than max_gap_calendar_days lies inside its scheduled window; the free SX5T series alone has the gaps listed in "
                "raw_sx5t_gaps_bridged_by_the_chain, which the chained series does not have",
            },
            "net_gross_switch": {
                "flag": bool(n["crossing_the_switch"] or (n["net_only"] and n["gross_only"])),
                **switch,
                "n_launches_by_window": n,
                "reading": (
                    f"{n['net_only']} launches end on SX5T net return, {n['crossing_the_switch']} have a window that crosses {last_net.date()} (net return, then gross) and {n['gross_only']} start on "
                    f"price + distribution points (gross). Net return is below gross return, so the decrement index is understated before the switch and the loss frequency is, if anything, overstated "
                    "for the windows that touch the net segment; the size of that effect is not measured here (chain_check_against_official_net_index covers the 2026 rolling window only). "
                    "by_window_basis gives each group separately."
                ),
            },
            "price_index_same_launches": summaries["price_index"],
            "gross_return_same_launches": summaries["gross_return"],
            "decrement_same_launches": summaries["decrement"],
            "decrement_minus_price_index": difference(summaries["decrement"], summaries["price_index"]),
            "by_window_basis": by_basis,
            "coupon_note": f"every table uses the base coupon {coupon:.4f} of the price-index note: a note on the decrement index would carry a higher coupon at the same model value, so the IRRs are those of equal terms on another underlying; the call, loss and life statistics do not depend on the coupon",
        }
    )
    return out, frames


def decrement_assumptions(sc: dict) -> list[str]:
    """Assumption texts of the decrement scenario, from its measured fields; one line giving the reason when it was not computed."""
    if not sc.get("computed"):
        return [f"Scenario {DECREMENT_SCENARIO} not computed: {sc['reason']}. No decrement figure is quoted and backtest_decrement_vs_price.png is not written."]
    ix, sw, ct = sc["index"], sc["net_gross_switch"], sc["continuity"]
    return [
        f"{DECREMENT_SCENARIO}: SYNTHETIC index, gross return x exp(-{ix['decrement_rate']:g} t) with t in years = calendar days since {ix['first_date']} / 365 (ACT/365), "
        "so decrement / gross return = exp(-0.05 t) exactly; a continuous-compounding stand-in for EURO iSTOXX 50 Decrement 5% (ISXE50D5), whose official history is licensed STOXX data and is not used and whose official "
        "percentage-decrement formula and day count were not checked here. Its fixings are used in place of the SX5E price fixings by the same payoff (autocall.product), with the reference terms and the price-index note's coupon.",
        f"Gross-return series: SX5T, the NET return index, up to {sw['last_net_date']}; from {sw['first_gross_date']} the SX5E price index plus the daily STOXX distribution points (gross, before withholding tax), reinvested at the "
        "ex-date close; the level is continuous at the switch and the return basis is not (net, then gross). Net return is below gross return, so before the switch the decrement index is understated and the loss frequency "
        f"overstated; {sw['n_launches_by_window']['net_only']} launches lie entirely on the net segment, {sw['n_launches_by_window']['crossing_the_switch']} cross the switch and {sw['n_launches_by_window']['gross_only']} lie entirely "
        "on the gross segment (net_gross_switch, by_window_basis). Dividend coverage is verified by autocall.backtest.history.dividend_coverage (index.dividend_coverage).",
        f"The free SX5T series has no value from 2015-12-18 to 2026-07-23; the chain bridges it with SX5E and the dividend points, and a launch is kept only if no gap longer than {ct['max_gap_calendar_days']} calendar days lies in its scheduled window "
        f"({ct['n_launches_excluded_discontinuity']} launches excluded). The three tables (price index, gross return, decrement) run on the {ix['n_dates']} dates present in both the chain and the SX5E file "
        f"({ix['n_sx5e_dates_not_in_chain']} SX5E dates are absent from the chain, mostly SIX holidays missing from the free SX5T source), so they launch and observe on the same dates; "
        f"{ix['calendar_gap_impact']['n_observations_moved']} of {ix['calendar_gap_impact']['n_observations']} observation dates move later than on the full SX5E calendar.",
    ]


def outcome_shares(df: pd.DataFrame, spec: AutocallSpec) -> list[float]:
    """Shares of launches: called at each observation before maturity, matured at 100%, matured with loss."""
    n = len(df)
    called_at = [float((df["end_obs"] == i + 1).sum() / n) for i in range(spec.n_obs - 1)]
    full = float((~df["called"] & ~df["capital_loss"]).sum() / n)
    loss = float(df["capital_loss"].sum() / n)
    return called_at + [full, loss]


def loss_runs(dates: pd.Series, loss: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """First and last launch date of each run of consecutive launches whose note ended with a capital loss."""
    flag = loss.to_numpy(dtype=bool)
    d = pd.DatetimeIndex(dates)
    edges = np.flatnonzero(np.diff(np.r_[0, flag.astype(int), 0]))
    return [(d[i], d[j - 1]) for i, j in zip(edges[::2], edges[1::2])]


def shade_losses(ax, dates: pd.Series, loss: pd.Series, join_days: int = 90) -> list[list[pd.Timestamp]]:
    """One band per loss episode: runs of loss launches less than `join_days` apart are drawn as one band. Returns the bands."""
    bands: list[list[pd.Timestamp]] = []
    for lo, hi in loss_runs(dates, loss):
        if bands and (lo - bands[-1][1]).days < join_days:
            bands[-1][1] = hi
        else:
            bands.append([lo, hi])
    for lo, hi in bands:
        ax.axvspan(lo, hi, color=WINE, alpha=0.15, linewidth=0, zorder=0)
    return bands


OUTCOME_LABELS = ("called", "matured at 100%", "capital loss")


def outcome_masks(df: pd.DataFrame) -> list[np.ndarray]:
    return [df["called"].to_numpy(), (~df["called"] & ~df["capital_loss"]).to_numpy(), df["capital_loss"].to_numpy()]


def scatter_outcomes(ax, df: pd.DataFrame, x: np.ndarray, s: float = 1.5) -> None:
    """IRR by outcome, each cloud labelled next to its points (loss first, the rarest)."""
    y = 100 * df["irr"].to_numpy()
    groups = list(zip(outcome_masks(df), OUTCOME_LABELS, OUTCOME_COLORS))
    for m, label, color in groups:
        ax.scatter(x[m], y[m], s=s, color=color, linewidths=0, label=label, rasterized=True)
    for m, label, color in reversed(groups):
        if m.any():
            place_text(ax, label, cloud_candidates(ax, x[m], y[m]), fontsize=7, color=color)


def fig_history(sx5e: pd.Series, df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=ONE_COL)
    px = sx5e[LAUNCH_START:]
    bands = shade_losses(ax, df["launch_date"], df["capital_loss"])
    ax.plot(px.index, px.to_numpy(), color=INDIGO, linewidth=0.7)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=np.arange(1, 10)))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.minorticks_off()
    ax.set_xlim(px.index[0], px.index[-1])
    ax.set_ylabel("SX5E close (log scale)")
    label_widest_band(ax, bands, "launches that\nended in a loss", WINE)
    save(fig, "backtest_sx5e_history.png")


def fig_life(df: pd.DataFrame, spec: AutocallSpec) -> None:
    shares = 100 * np.array(outcome_shares(df, spec))
    n_called = spec.n_obs - 1
    x = np.arange(1, spec.n_obs + 1)
    called, full, loss = shares[:n_called], shares[n_called], shares[n_called + 1]
    fig, ax = plt.subplots(figsize=ONE_COL)
    ax.bar(x[:n_called], called, width=0.6, color=GREY)
    ax.bar(x[-1], full, width=0.6, color=INDIGO)
    ax.bar(x[-1], loss, width=0.6, bottom=full, color=WINE)
    for xi, v in zip(x[:n_called], called):
        ax.text(xi, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    ax.text(x[-1], full + loss + 1, f"{full + loss:.1f}", ha="center", va="bottom", fontsize=7)
    ax.text(x[-1] + 0.36, full / 2, f"at 100%\n{full:.1f}", ha="left", va="center", fontsize=6.5, color=INDIGO)
    ax.text(x[-1] + 0.36, full + loss / 2, f"loss\n{loss:.1f}", ha="left", va="center", fontsize=6.5, color=WINE)
    ax.set_xticks(x)
    ax.set_xlim(0.4, spec.n_obs + 1.1)
    ax.set_ylim(0, 1.15 * max(shares.max(), full + loss))
    # the bars carry their values: no y scale on top of them
    ax.tick_params(axis="y", which="both", left=False, right=False, labelleft=False)
    ax.grid(False)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlabel("Year the note ends")
    ax.set_ylabel("Share of launches (%)")
    save(fig, "backtest_life_distribution.png")


def fig_irr(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=ONE_COL)
    ax.axhline(0, color=GREY, linewidth=0.5)
    ax.set_ylabel("IRR (% p.a.)")
    scatter_outcomes(ax, df, df["launch_date"].to_numpy())
    save(fig, "backtest_irr_by_launch.png")


def _fig_two_notes(df_a: pd.DataFrame, df_b: pd.DataFrame, spec: AutocallSpec, names: tuple[str, str], name: str, band=None, band_text: str = "") -> None:
    """Outcome shares (left) and IRR by launch date (right, one panel per note) of the same note on two underlyings."""
    labels = [str(i + 1) for i in range(spec.n_obs - 1)] + ["par", "loss"]
    a, b = 100 * np.array(outcome_shares(df_a, spec)), 100 * np.array(outcome_shares(df_b, spec))
    x = np.arange(len(labels))
    w = 0.4
    fig = plt.figure(figsize=(TWO_COL[0], 3.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.2], hspace=0.12, wspace=0.28)
    ax1 = fig.add_subplot(gs[:, 0])
    ax1.bar(x - w / 2, a, width=w, color=INDIGO)
    ax1.bar(x + w / 2, b, width=w, color=ROSE)
    ax1.set_ylim(0, 1.15 * max(a.max(), b.max()))
    # names written up the first pair of bars, inside them; above a bar too short to hold its name
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for off, v, text, color in ((-w / 2, a[0], names[0], INDIGO), (w / 2, b[0], names[1], ROSE)):
        t = ax1.annotate(text, (x[0] + off, 0), xytext=(0, 3), textcoords="offset points", rotation=90, ha="center", va="bottom", fontsize=7, color=ink_on(color))
        if t.get_window_extent(renderer).y1 + 3 * fig.dpi / 72 > ax1.transData.transform((0, v))[1]:
            t.xy = (x[0] + off, v)
            t.set_color(color)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.tick_params(axis="x", which="both", top=False, bottom=False)
    ax1.set_xlabel("Called in year, or matured")
    ax1.set_ylabel("Share of launches (%)")

    ymin = 100 * min(df_a["irr"].min(), df_b["irr"].min()) - 1.0
    ymax = 100 * max(df_a["irr"].max(), df_b["irr"].max()) + 1.0
    xlim = (min(df_a["launch_date"].min(), df_b["launch_date"].min()), max(df_a["launch_date"].max(), df_b["launch_date"].max()))
    ax_top = None
    for k, (d, color, text) in enumerate(((df_a, INDIGO, names[0]), (df_b, ROSE, names[1]))):
        ax = fig.add_subplot(gs[k, 1], sharex=ax_top)
        ax_top = ax_top or ax
        if band is not None:
            ax.axvspan(*band, color=GREY, alpha=0.2, linewidth=0, zorder=0)
        ax.scatter(d["launch_date"], 100 * d["irr"], s=1.5, color=color, linewidths=0, rasterized=True)
        ax.axhline(0, color=GREY, linewidth=0.5)
        ax.set_ylim(ymin, ymax)
        ax.set_xlim(*xlim)
        corners = [(0.02, 0.06, "left", "bottom"), (0.98, 0.06, "right", "bottom"), (0.5, 0.06, "center", "bottom"), (0.02, 0.5, "left", "center")]
        place_text(ax, text, [(*c, ax.transAxes) for c in corners], fontsize=7, color=color)
        ax.set_ylabel("IRR (% p.a.)")
        ax.xaxis.set_major_locator(mdates.YearLocator(4 if (xlim[1] - xlim[0]).days < 30 * 365 else 8))
        if k == 0:
            ax.tick_params(labelbottom=False)
            if band is not None and band_text:
                place_text(ax, band_text, band_candidates(ax, *band), fontsize=6.5, color=INK, linespacing=1.0)
    save(fig, name)


def fig_worstof(df_idx: pd.DataFrame, df_wo: pd.DataFrame, spec: AutocallSpec) -> None:
    _fig_two_notes(df_idx, df_wo, spec, ("SX5E", "worst-of"), "backtest_worstof_vs_index.png")


def fig_decrement_vs_price(df_price: pd.DataFrame, df_dec: pd.DataFrame, spec: AutocallSpec, sc: dict) -> None:
    # grey band: launches whose window starts on the SX5T net return and ends on the gross one
    sw = sc["net_gross_switch"]
    last_net, first_gross = pd.Timestamp(sw["last_net_date"]), pd.Timestamp(sw["first_gross_date"])
    crossing_from = df_dec.loc[df_dec["maturity_date"] > last_net, "launch_date"].min()
    names = ("price index", f"{100 * DECREMENT_RATE:g}% decrement")
    band_text = "window from net\nto gross return"
    _fig_two_notes(df_price, df_dec, spec, names, "backtest_decrement_vs_price.png", band=(crossing_from, first_gross), band_text=band_text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coupon", type=float, default=None, help="annual coupon rate (fraction of notional)")
    args = parser.parse_args()
    coupon, coupon_source = resolve_coupon(args.coupon, snapshot_date())

    sx5e = load_sx5e_history()  # processed file (committed); the raw splice only when it is absent
    splice = splice_validation()
    stocks, stock_calendar = load_basket_history(BASKET)  # processed file only; raises with the fetch/build commands
    base = AutocallSpec().with_(coupon_rate=coupon)
    basket_first = stocks.index[0].date().isoformat()
    sx5e_first = sx5e.index[0].date().isoformat()
    if basket_first > LAUNCH_START:  # the processed file never loses rows (autocall.data.store): a later start means a rebuilt or truncated file
        raise SystemExit(
            f"error: the basket closes now start on {basket_first}, after LAUNCH_START {LAUNCH_START}: the worst-of would not share the SX5E launch window; "
            "check data/processed/basket_closes.csv before updating LAUNCH_START"
        )
    # an earlier first date (the vendor extending its history) keeps the common window from LAUNCH_START, and the text says so
    window_reason = (
        f"the first date of the basket closes ({repo_relative(BASKET_PROCESSED_FILE)})"
        if basket_first == LAUNCH_START
        else f"the first date of the basket closes when the window was set ({repo_relative(BASKET_PROCESSED_FILE)} now starts on {basket_first})"
    )

    scenarios: dict[str, dict] = {}
    frames: dict[str, pd.DataFrame] = {}
    plan = [
        ("sx5e_base", sx5e, base, "SX5E, reference product", None),
        ("worst_of_tte_mc_san", stocks, base, "Worst-of TotalEnergies / LVMH / Sanofi, same terms as the reference product", BASKET),
        ("sx5e_protection_50", sx5e, base.with_(protection_barrier=0.50), "SX5E, protection barrier 50%", None),
        ("sx5e_protection_70", sx5e, base.with_(protection_barrier=0.70), "SX5E, protection barrier 70%", None),
        ("sx5e_step_down_5pts", sx5e, base.with_(trigger_step_down=0.05), "SX5E, autocall trigger stepping down 5 points per year", None),
        ("sx5e_no_memory", sx5e, base.with_(memory=False), "SX5E, coupons without memory", None),
    ]
    for name, prices, spec, description, basket in plan:
        scenarios[name], frames[name] = run_scenario(prices, spec, coupon, description, basket)
    # start-date sensitivity: the base note launched from the first SX5E date (back-calculated values before the index's launch)
    scenarios["sx5e_base_full_history"], frames["sx5e_base_full_history"] = run_scenario(
        sx5e, base, coupon, f"SX5E, reference product, launches from the first date of the SX5E file ({sx5e_first})", None, launch_start=sx5e_first
    )
    full = scenarios["sx5e_base_full_history"]
    scenarios[DECREMENT_SCENARIO], decrement_frames = decrement_scenario(sx5e, base, coupon)

    b = scenarios["sx5e_base"]
    n_stock_days = len(stocks)
    # Calendar of the series the backtest runs on after the frozen file: Yahoo bars (SIX calendar) plus the rows of
    # the official rolling 3-month file that the processed SX5E keeps (which can hold SIX-holiday closes Yahoo lacks).
    # Its missing weekdays are measured on that series, not on Yahoo alone, then their effect on the base schedule.
    rows_by_source = sx5e.attrs.get("source_counts")  # None for the raw splice (processed file absent)
    gap_days, gap_by_holiday = used_calendar_gaps(sx5e, splice["stoxx_last_date"])
    gap_impact = calendar_gap_impact(sx5e.index, gap_days, pd.DatetimeIndex(frames["sx5e_base"]["launch_date"]), base)
    n_official_3m = int((rows_by_source or {}).get("stoxx_3m", 0))
    official_3m_text = f" except {n_official_3m} rows from the official rolling 3-month STOXX file (data.sx5e.rows_by_source)" if n_official_3m else ""
    basket_dropped = stock_calendar["basket"]["dropped_all_assets_unchanged"]
    target_dropped = ", ".join(f"{t} {c['dropped_target_closing_day']}" for t, c in stock_calendar["per_stock"].items())
    assumptions = [
        "Each launch strikes at the close of its launch date and issues at par; observations are at closes; cash flows are paid on the observation date (no payment lag).",
        "Observation i is the first trading date on or after the calendar anniversary of the launch; a 29 Feb anniversary is clipped to 28 Feb in common years (Excel EDATE convention).",
        "Right-censoring: launches whose last observation falls after the last data date are excluded and counted, never kept as partial outcomes.",
        "IRR is the effective annual rate of an investor who pays 100% at launch and receives the note's cash flows (ACT/365): no issuer default, no fees or issue premium, no tax, no financing cost.",
        f"Coupon {coupon:.4f} ({coupon_source}). The same coupon is applied to every variant and to the worst-of so that only the structure changes; "
        "every launch issues at par, but the coupon solved for each variant at the same model value would differ, so the variants do not carry the same margin.",
        f"Launch window: launches start on {LAUNCH_START}, {window_reason}, so the SX5E and the worst-of share one window. "
        f"The SX5E file starts on {sx5e_first}; values before the index's launch on {SX5E_LIVE_LAUNCH} are STOXX back-calculations. With about "
        f"{b['launches']['effective_independent_windows']:.1f} independent windows the start date moves the frequencies: scenario sx5e_base_full_history launches the same note "
        f"from {sx5e_first} ({full['launches']['n_launches']} launches, about {full['launches']['effective_independent_windows']:.1f} independent windows): capital loss on "
        f"{full['coupon_independent']['p_matured_capital_loss']:.1%} of launches against {b['coupon_independent']['p_matured_capital_loss']:.1%} from {LAUNCH_START}.",
        "The coupon is also held fixed across launch dates: today's terms are replayed on history. A note actually issued in 2000 or 2007 would have "
        "carried the coupon of its own market (rates, volatility, dividends), so the IRR figures are those of the 2026 terms, not of historical issues; "
        "call, loss and life statistics do not depend on the coupon.",
        "Coupon barrier 80% of the initial level is a design choice of the reference product (a conditional coupon with memory needs a level; docs/design.md).",
        "SX5E is the price index: no dividend reinvestment, matching the payoff. Stock closes are split-adjusted and not dividend-adjusted. "
        "Spin-offs are not adjusted (e.g. Arkema from Total in 2006, EUROAPI from Sanofi in 2022), whereas a term sheet would adjust the initial level.",
        f"Stock calendar: Yahoo bars on TARGET closing days (Euronext shut; Yahoo mostly repeats the previous close there) are dropped ({target_dropped}), and "
        f"{basket_dropped} dates on which all three stocks repeat their previous close (carried-forward missing sessions) are dropped from the basket.",
        "Worst-of basket (TotalEnergies, LVMH, Sanofi) is the one set in docs/design.md; it is a single basket, not a sample of baskets, so its result is one case and not a general worst-of statistic. "
        "All three are large caps that still exist today (survivorship): the worst-of loss frequency is flattered relative to a basket drawn ex ante in 2000.",
        f"Windows overlap: consecutive launches share almost the whole price path. The {b['launches']['n_launches']} launches carry about "
        f"{b['launches']['effective_independent_windows']:.1f} independent {b['launches']['maturity_years']:.0f}-year windows, so frequencies are descriptive of one history and carry no confidence interval.",
        "Historical frequencies are real-world outcomes of one sample; they are not risk-neutral probabilities and must not be compared with the Monte Carlo prices as like-for-like.",
        f"Calendar: the STOXX file is cleaned of non-trading days by the rule in autocall.backtest.history; after {splice['stoxx_last_date']} the closes are Yahoo's "
        f"(exchange {splice['yahoo_exchange']}, SIX calendar){official_3m_text}, and that calendar omits {len(gap_days)} weekdays that are not TARGET holidays "
        f"(data.sx5e.tail_weekdays_missing_not_target_holiday), by SIX holiday: {format_counts(gap_by_holiday)}. On the 2007-2016 overlap the official file has closes on "
        f"{splice['n_stoxx_only_days_in_overlap']} days missing from Yahoo ({format_counts(splice['stoxx_only_days_in_overlap_by_holiday'])}), "
        "so STOXX does publish on these days and the tail calendar is incomplete. "
        f"In the base case this moves {gap_impact['n_observations_moved']} of {gap_impact['n_observations']} observation dates "
        f"({gap_impact['n_launches_with_a_moved_observation']} launches) later by at most {gap_impact['max_delay_reference_trading_days']} euro-area trading days, "
        f"and removes {gap_impact['n_launch_dates_missing']} launch dates.",
        "On the 2007-2016 overlap Yahoo disagrees with the official file on a few days (listed in data.splice_validation); the official file is used there.",
        *decrement_assumptions(scenarios[DECREMENT_SCENARIO]),
    ]

    metrics = {
        "generated_by": "scripts/run_backtest.py",
        "assumptions": assumptions,
        "coupon": {
            "base_coupon": coupon,
            "source": coupon_source,
            "is_placeholder": coupon_source.startswith("placeholder"),
            "grid_for_irr_statistics": COUPON_GRID,
        },
        "data": {
            "launch_start": LAUNCH_START,
            "sx5e": {
                "first_date": sx5e.index[0].date().isoformat(),
                "last_date": sx5e.index[-1].date().isoformat(),
                "n_days": int(len(sx5e)),
                "file": repo_relative(sx5e.attrs.get("history_file", SX5E_PROCESSED_FILE)) if sx5e.attrs.get("history_source") == "processed" else "raw splice (autocall.backtest.history.build_sx5e_history)",
                "rows_by_source": rows_by_source,
                "tail_weekdays_missing_not_target_holiday": [d.date().isoformat() for d in gap_days],
                "n_tail_weekdays_missing_not_target_holiday": int(len(gap_days)),
                "tail_missing_by_holiday": gap_by_holiday,
            },
            "stocks": {
                "file": repo_relative(BASKET_PROCESSED_FILE),
                "tickers": BASKET,
                "first_date": stocks.index[0].date().isoformat(),
                "last_date": stocks.index[-1].date().isoformat(),
                "n_common_days": int(n_stock_days),
                "calendar_cleaning": stock_calendar,
            },
            "splice_validation": splice,
            "sx5e_yahoo_calendar_gap_impact_base_case": gap_impact,
        },
        "scenarios": scenarios,
        "figures": [
            "results/figures/backtest_sx5e_history.png",
            "results/figures/backtest_life_distribution.png",
            "results/figures/backtest_irr_by_launch.png",
            "results/figures/backtest_worstof_vs_index.png",
            *(["results/figures/backtest_decrement_vs_price.png"] if scenarios[DECREMENT_SCENARIO].get("computed") else []),
        ],
    }
    path = save_metrics("backtest", metrics)

    fig_history(sx5e, frames["sx5e_base"])
    fig_life(frames["sx5e_base"], base)
    fig_irr(frames["sx5e_base"])
    fig_worstof(frames["sx5e_base"], frames["worst_of_tte_mc_san"], base)
    if scenarios[DECREMENT_SCENARIO].get("computed"):
        fig_decrement_vs_price(decrement_frames["price_index"], decrement_frames["decrement"], base, scenarios[DECREMENT_SCENARIO])

    print(f"coupon {coupon:.4f} ({coupon_source})")
    for name, s in scenarios.items():
        if s.get("computed") is False:
            print(f"{name:22s} not computed: {s['reason']}")
            continue
        ci, cd, ln = s["coupon_independent"], s["coupon_dependent"], s["launches"]
        print(
            f"{name:22s} n={ln['n_launches']} excl={ln['n_excluded_in_flight']} "
            f"called={ci['p_called']:.3f} yr1={ci['called_at_first_callable_date']:.3f} "
            f"full={ci['p_matured_full_redemption']:.3f} loss={ci['p_matured_capital_loss']:.3f} "
            f"life={ci['expected_life_years']:.2f} IRR mean={cd['irr_mean']:.4f} med={cd['irr_median']:.4f} "
            f"p5={cd['irr_p5']:.4f} p95={cd['irr_p95']:.4f} neg={cd['irr_share_negative']:.3f}"
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
