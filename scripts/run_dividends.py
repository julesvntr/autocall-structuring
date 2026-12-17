"""Dividends and carry on the published market: FEXD schedule, implied repo, FESX check, seasonal forward, decrement index,
dividend exposure per FEXD contract.

Usage: uv run python scripts/run_dividends.py
Reads the published market snapshot, the processed FEXD, FESX, dividend-point and ECB files (rows dated after the valuation
date are ignored) and pricing.json and risk.json from the results folder (AUTOCALL_RESULTS_DIR when staged).
Writes results/metrics/dividends.json and results/figures/dividends_term_structure.png, dividends_seasonal_profile.png.
Every Monte Carlo difference uses REFERENCE_MC on common random numbers and carries the paired standard error. A block that
cannot be computed is {"computed": false, "reason": ...}.
"""

from __future__ import annotations

import json
import os
import time
from datetime import date

import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from autocall.analysis.config import BASE_SPEC, REFERENCE_MC, TARGET_PRICE
from autocall.analysis.pricer import discount_factors, simulate_perf
from autocall.analysis.risk import DIVIDEND_FUTURE_POINT_VALUE, NOTIONAL
from autocall.analysis.sensitivity import note_statistics
from autocall.data.store import CONTRACTS, read_series
from autocall.market import MarketSnapshot, load_market
from autocall.market import dividends as dv
from autocall.market.curves import DiscountCurve, ForwardCurve, SeasonalCarry
from autocall.mc import DEFAULT_BATCH_SIZE
from autocall.plotting import GREEN, GREY, INDIGO, INK, ONE_COL, ROSE, TEAL, label_lines, plt
from autocall.product import AutocallSpec, mc_estimate, path_values
from autocall.results import DATA_PROCESSED, METRICS, figure_path, save_metrics

SCRIPT = "scripts/run_dividends.py"
SECTION = "dividends"
MC = REFERENCE_MC
ANTITHETIC = bool(MC["antithetic"])
PARALLEL_DQ = 0.001  # 10 bp of continuous yield, the bump of risk.json
BUMP_POINTS = 1.0  # index dividend points per FEXD year, the secondary (noisier) bump; the main one is spot x PARALLEL_DQ
STRIP_TOLERANCE = 0.10  # relative gap allowed between the per-contract sum and the parallel strip
PILLAR_TOLERANCE = 1e-10  # relative, seasonal forward against the parity pillars
CONSISTENCY_SHARE_OF_SE = 1e-3  # decrement consistency: |coupon difference| below this share of the base coupon SE
ECB_FILE = DATA_PROCESSED / "ecb_yield_curve.csv"
FIGURES = ("dividends_term_structure.png", "dividends_seasonal_profile.png")

T_START = time.perf_counter()
TIMINGS: dict[str, float] = {}


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T_START:6.1f} s] {msg}", flush=True)


def loadavg() -> list[float]:
    return [round(x, 2) for x in os.getloadavg()]


def timed(name: str, fn, *args, **kw):
    t0 = time.perf_counter()
    out = fn(*args, **kw)
    TIMINGS[name] = TIMINGS.get(name, 0.0) + time.perf_counter() - t0
    return out


def not_computed(reason: str, **extra) -> dict:
    return {"computed": False, "reason": reason, **extra}


def read_metrics(name: str) -> dict | None:
    path = METRICS / f"{name}.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def spec_dict(spec: AutocallSpec) -> dict:
    return {
        "maturity_years": spec.maturity_years,
        "obs_per_year": spec.obs_per_year,
        "autocall_trigger": spec.autocall_trigger,
        "first_call_obs": spec.first_call_obs,
        "coupon_barrier": spec.coupon_barrier,
        "memory": spec.memory,
        "protection_barrier": spec.protection_barrier,
    }


def read_ecb_aaa(valuation_date: date) -> tuple[DiscountCurve | None, str | None]:
    """ECB AAA zero curve of the valuation date as a DiscountCurve (ln DF linear in T between tenors), or a reason."""
    if not ECB_FILE.exists():
        return None, f"{ECB_FILE.name} not found"
    frame = read_series(ECB_FILE, CONTRACTS["ecb_yield_curve"])
    rows = frame[(frame["date"] == pd.Timestamp(valuation_date)) & (frame["curve"] == "aaa")].sort_values("tenor_years")
    if len(rows) < 3:
        return None, f"no ECB AAA curve dated {valuation_date} in {ECB_FILE.name}"
    t = rows["tenor_years"].to_numpy(dtype=float)
    z = rows["zero_rate"].to_numpy(dtype=float)
    return DiscountCurve(t, np.exp(-z * t)), None


def resolve_coupon(valuation_date: date, solved: float) -> tuple[float, str]:
    """Quoted coupon of pricing.json on the same valuation date, else the coupon solved here."""
    d = read_metrics("pricing")
    if d is not None and d.get("valuation_date") == valuation_date.isoformat():
        v = d.get("coupon_quoted")
        if isinstance(v, (int, float)) and np.isfinite(v) and v > 0:
            return float(v), "results/metrics/pricing.json: coupon_quoted"
    return solved, "solved here on REFERENCE_MC (pricing.json absent, of another date or without coupon_quoted)"


# Monte Carlo helpers: the same REFERENCE_MC on every market, so differences are on common random numbers


def simulate(name: str, market: MarketSnapshot) -> np.ndarray:
    return timed("simulations", simulate_perf, market, BASE_SPEC, mc=MC)


def solve(perf: np.ndarray, market: MarketSnapshot):
    """Solved coupon at TARGET_PRICE with its statistics and per-path vectors."""
    return note_statistics(perf, BASE_SPEC, discount_factors(market, BASE_SPEC), ANTITHETIC, TARGET_PRICE)


def coupon_block(stats: dict) -> dict:
    keys = ("coupon", "coupon_se", "p_loss", "p_loss_se", "expected_life", "expected_life_se", "p_called_y1", "p_called_y1_se", "end_probability")
    return {k: stats[k] for k in keys}


def paired(a: tuple, b: tuple) -> dict:
    """Coupon of a minus coupon of b in bp, paired standard error from the per-path influences, and the same for p_loss and life."""
    (sa, va), (sb, vb) = a, b
    se = mc_estimate(va.influence - vb.influence, ANTITHETIC)[1]
    diff = sa["coupon"] - sb["coupon"]
    return {"coupon_bp": 1e4 * diff, "paired_se_bp": 1e4 * se, "z": diff / se if se > 0 else None}


def bank_values(perf: np.ndarray, market: MarketSnapshot, spec: AutocallSpec) -> np.ndarray:
    """Per-path value of the bank's position, short EUR NOTIONAL of the note: -NOTIONAL x discounted payoff."""
    return -NOTIONAL * path_values(perf, spec, discount_factors(market, spec))


def exposure(diff_paths: np.ndarray) -> dict:
    m, se = mc_estimate(diff_paths, ANTITHETIC)
    return {"bank_eur": m, "bank_stderr_eur": se, "z": m / se if se > 0 else None}


def contract_exposures(market: MarketSnapshot, schedule: dv.DividendSchedule, spec: AutocallSpec, v0: np.ndarray, h: float, current_year: int) -> dict:
    """Bank EUR per point of each FEXD year with an unpaid ex-date before the last observation, central differences of +/-h points.

    A year with fewer than h unpaid points is bumped down by its unpaid points only (forward difference when it has none).
    Returns the rows and the path-wise sums: all contracts, without the current year, weighted by years in the horizon.
    """
    val = market.valuation_date
    t_last = float(BASE_SPEC.obs_times()[-1])
    rows, weighted, raw, ex_current = [], np.zeros_like(v0), np.zeros_like(v0), np.zeros_like(v0)
    for yd in schedule.years:
        first_t = float(dv.year_fraction(val, yd.ex_dates[0])) if yd.ex_dates else np.inf
        if first_t > t_last:
            break
        up_m = timed("bumped markets", dv.dividend_bumped_market, market, schedule, yd.year, h)
        v_up = bank_values(simulate(f"fexd {yd.year} up", up_m), up_m, spec)
        down = min(h, yd.unpaid)
        if down > 0.0:
            dn_m = timed("bumped markets", dv.dividend_bumped_market, market, schedule, yd.year, -down)
            v_dn = bank_values(simulate(f"fexd {yd.year} down", dn_m), dn_m, spec)
            d_paths = (v_up - v_dn) / (h + down)
            scheme = f"+{h:.4g} / -{down:.4g} points"
        else:
            d_paths, scheme = (v_up - v0) / h, f"forward +{h:.4g} points (no unpaid points)"
        e = exposure(d_paths)
        lo = float(dv.year_fraction(val, max(yd.period_start, val)))
        hi = min(float(dv.year_fraction(val, yd.period_end)), t_last)
        overlap = max(hi - lo, 0.0)
        weighted += overlap * d_paths
        raw += d_paths
        if yd.year != current_year:
            ex_current += d_paths
        rows.append(
            {
                "year": yd.year,
                "fexd_maturity": yd.period_end.isoformat(),
                "bank_eur_per_point": e["bank_eur"],
                "bank_stderr_eur_per_point": e["bank_stderr_eur"],
                "z": e["z"],
                "contracts": -e["bank_eur"] / DIVIDEND_FUTURE_POINT_VALUE,
                "contracts_stderr": e["bank_stderr_eur"] / DIVIDEND_FUTURE_POINT_VALUE,
                "unpaid_points": yd.unpaid,
                "split": yd.split,
                "bump": scheme,
                "years_of_note_horizon_in_period": overlap,
            }
        )
        log(f"FEXD {yd.year} (bump {h:.3g}): {e['bank_eur']:,.1f} EUR per point (SE {e['bank_stderr_eur']:,.1f}), contracts {-e['bank_eur'] / DIVIDEND_FUTURE_POINT_VALUE:+.3f}")
    return {"rows": rows, "weighted": weighted, "raw": raw, "ex_current": ex_current}


def summarise_contracts(res: dict, par_diff: np.ndarray, spot: float, strip_total: float, risk_strip: float | None) -> dict:
    w, raw, exc = exposure(res["weighted"]), exposure(res["raw"]), exposure(res["ex_current"])
    gap = exposure(res["weighted"] * spot * PARALLEL_DQ - par_diff)
    eq = -w["bank_eur"] / DIVIDEND_FUTURE_POINT_VALUE
    rel = eq / strip_total - 1.0
    return {
        "by_contract": res["rows"],
        "sum_contracts_all": -raw["bank_eur"] / DIVIDEND_FUTURE_POINT_VALUE,
        "sum_contracts_all_stderr": raw["bank_stderr_eur"] / DIVIDEND_FUTURE_POINT_VALUE,
        "sum_contracts_excluding_current_year": -exc["bank_eur"] / DIVIDEND_FUTURE_POINT_VALUE,
        "sum_contracts_excluding_current_year_stderr": exc["bank_stderr_eur"] / DIVIDEND_FUTURE_POINT_VALUE,
        "parallel_equivalent_contracts": eq,
        "parallel_equivalent_contracts_stderr": w["bank_stderr_eur"] / DIVIDEND_FUTURE_POINT_VALUE,
        "parallel_strip_contracts_total_same_paths": strip_total,
        "risk_json_parallel_strip_contracts_total": risk_strip,
        "relative_difference_vs_parallel_strip": rel,
        "relative_difference_vs_risk_json_strip": None if risk_strip is None else eq / risk_strip - 1.0,
        "within_10pct": bool(abs(rel) <= STRIP_TOLERANCE),
        "tolerance": STRIP_TOLERANCE,
        "per_contract_minus_parallel_eur_per_10bp": gap["bank_eur"],
        "per_contract_minus_parallel_paired_stderr_eur": gap["bank_stderr_eur"],
        "per_contract_minus_parallel_z": gap["z"],
    }


def obs_date(valuation_date: date, T: float) -> date:
    return dv.pillar_dates(valuation_date, np.array([T]))[0]


def term_structure(market: MarketSnapshot, schedule: dv.DividendSchedule | None, aaa: DiscountCurve | None, aaa_reason: str | None) -> dict:
    disc, fwd, val = market.discount, market.forward, market.valuation_date
    pillars = fwd.times
    q_par = dv.parity_carry(disc, fwd, pillars) / pillars
    se_by_T = {round(p.T, 10): p.se_fwd for p in market.parity}
    rows = []
    for i, (t, d) in enumerate(zip(pillars, dv.pillar_dates(val, pillars))):
        se_fwd = se_by_T.get(round(float(t), 10))
        row = {
            "expiry": d.isoformat(),
            "T": float(t),
            "forward_parity": float(fwd.fwds[i]),
            "q_parity": float(q_par[i]),
            "q_parity_stderr_forward_only": None if se_fwd is None else float(se_fwd / fwd.fwds[i] / t),
        }
        if schedule is not None:
            q_div = float(schedule.q_div(disc, t))
            row.update(q_div=q_div, implied_repo=float(q_par[i] - q_div))
        rows.append(row)
    years = np.arange(1, BASE_SPEC.maturity_years + 1, dtype=float)
    at_years = []
    for T in years:
        r = {"T": float(T), "forward_parity": float(fwd(T)), "q_parity": float(dv.parity_carry(disc, fwd, T) / T)}
        if schedule is not None:
            q = float(schedule.q_div(disc, T))
            r.update(
                q_div=q,
                implied_repo=float(dv.implied_repo(disc, fwd, schedule, T)),
                q_parity_minus_q_div=float(r["q_parity"] - q),
                forward_fexd_zero_repo=float(fwd.spot * np.exp(-np.log(disc(T)) - q * T)),
            )
            if aaa is not None:
                r["implied_repo_ecb_aaa_financing"] = float(dv.implied_repo(aaa, fwd, schedule, T))
        at_years.append(r)
    out = {
        "financing_curve": "parity-implied discount curve (OESX put-call parity regression, the curve that discounts the note)",
        "implied_repo_definition": (
            "Repo = Q_parity - Q_div at the parity pillars (by_pillar: implied_repo = q_parity - q_div exactly), linear in T between "
            "them; at_years.implied_repo reads that line at T. at_years.q_parity_minus_q_div is the plain difference at T, which mixes "
            "the log-linear parity carry with the discrete dividend clock (between pillars it carries the dividend season, not repo)"
        ),
        "units": "continuously compounded yields a year (decimals); forwards in index points; T in years ACT/365",
        "by_pillar": rows,
        "at_years": at_years,
        "computed_q_div": schedule is not None,
    }
    if schedule is not None:
        repo_years = np.array([r["implied_repo"] for r in at_years])
        out["implied_repo_at_years_bp"] = {f"{int(r['T'])}y": 1e4 * r["implied_repo"] for r in at_years}
        out["implied_repo_range_1_5y_bp"] = [float(1e4 * repo_years.min()), float(1e4 * repo_years.max())]
        out["alternative_financing_ecb_aaa"] = (
            {
                "curve": "ECB AAA euro area government zero curve of the valuation date (Svensson, continuous), ln DF linear between tenors",
                "implied_repo_at_years_bp": {f"{int(r['T'])}y": 1e4 * r["implied_repo_ecb_aaa_financing"] for r in at_years},
            }
            if aaa is not None
            else not_computed(aaa_reason or "ECB AAA curve unavailable")
        )
    return out


def seasonal_profile_block(season: dv.HistoricalSeason, schedule: dv.DividendSchedule | None, valuation_date: date, current_year: int) -> dict:
    last_complete = season.years[-1]
    out = {
        "complete_years": list(season.years),
        "share_ex_by_valuation_day": season.share_on(valuation_date, current_year),
        "share_definition": "share of each complete FEXD year's points (E_{y-1}, E_y] gone ex by the same month and day; sd with ddof 1",
        "quarterly_reading": dv.quarterly_reading(season, last_complete),
        "quarterly_reading_note": "FEXD March, June and September contracts read as year to date from the previous December expiry; "
        "the realised profile of the last complete year is shown for comparison",
    }
    if schedule is not None:
        cur = schedule.year(current_year) if current_year == schedule.years[0].year else None
        out["current_year_realised_share_of_fexd"] = (cur.realised / cur.fexd_settle) if cur is not None and cur.fexd_settle > 0 else None
        out["fexd_quarterly_shares"] = {
            str(y.year): [{"date": d, "ytd_points": v, "ytd_share": v / y.fexd_settle} for d, v in y.anchors[1:]] for y in schedule.years if y.split == "fexd_quarterly"
        }
    return out


def fexd_annual(schedule: dv.DividendSchedule) -> dict:
    return {str(y.year): y.fexd_settle for y in schedule.years}


def fig_term_structure(market: MarketSnapshot, schedule: dv.DividendSchedule | None, ts: dict, reason: str | None) -> str:
    path = figure_path(FIGURES[0])
    fig, ax = plt.subplots(figsize=ONE_COL)
    rows = ts["by_pillar"]
    T = np.array([r["T"] for r in rows])
    qp = 100 * np.array([r["q_parity"] for r in rows])
    se = np.array([np.nan if r["q_parity_stderr_forward_only"] is None else 100 * r["q_parity_stderr_forward_only"] for r in rows])
    ax.plot(T, qp, color=INDIGO, marker="o", ms=2, label="$q$ parity")
    ax.errorbar(T, qp, yerr=se, fmt="none", ecolor=INDIGO, elinewidth=0.6)
    if schedule is not None:
        grid = np.linspace(float(T[0]), float(T[-1]), 1200)
        ax.step(grid, 100 * schedule.q_div(market.discount, grid), where="post", color=ROSE, label="$q$ dividends")
        repo = 100 * np.array([r["implied_repo"] for r in rows])
        ax.plot(T, repo, color=GREEN, marker="s", ms=2, label="repo")
        ax.errorbar(T, repo, yerr=se, fmt="none", ecolor=GREEN, elinewidth=0.6)
    else:
        ax.text(0.5, 0.1, f"q dividends and repo not computed: {reason}", transform=ax.transAxes, ha="center", color=GREY, fontsize=7)
    ax.axhline(0.0, color=GREY, lw=0.5)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Continuous yield (% p.a.)")
    ax.set_xlim(0.0, float(T[-1]) * 1.25)
    label_lines(ax, fontsize=7.5)
    fig.savefig(path)
    plt.close(fig)
    return path.name


def fig_seasonal_profile(season: dv.HistoricalSeason, schedule: dv.DividendSchedule | None, valuation_date: date, current_year: int) -> str:
    path = figure_path(FIGURES[1])
    year = current_year + 1  # first complete FEXD year ahead: the calendar of the x axis
    start, end = dv.december_expiry(year - 1), dv.december_expiry(year)
    days = [date.fromordinal(o) for o in range(start.toordinal() + 1, end.toordinal() + 1)]
    shares = 100 * season.shares(days, year)
    mean, sd = shares.mean(axis=0), shares.std(axis=0, ddof=1) if shares.shape[0] > 1 else np.zeros(len(days))
    x = pd.to_datetime(days)
    fig, ax = plt.subplots(figsize=(5.0, 3.2), layout="constrained")
    for i, row in enumerate(shares):
        ax.plot(x, row, color=GREY, lw=0.4, alpha=0.5, label="single years" if i == 0 else "_")
    ax.fill_between(x, mean - sd, mean + sd, color=INDIGO, alpha=0.2, lw=0, label=f"{season.years[0]}-{season.years[-1]}, mean $\\pm$ 1 sd")
    ax.plot(x, mean, color=INDIGO, lw=1.2)
    q = dv.quarterly_reading(season, season.years[-1])
    qx = [pd.Timestamp(dv.shift_years(date.fromisoformat(d), year - season.years[-1])) for d in q["expiries"]]
    if q["ytd_share"] is not None:
        ax.plot(qx, 100 * np.array(q["ytd_share"]), ls="none", marker="D", ms=3, color=GREEN, label=f"{season.years[-1]} at FEXD expiries")
    if schedule is not None:
        for y in schedule.years:
            if y.split != "fexd_quarterly":
                continue
            ax.plot(
                [pd.Timestamp(dv.shift_years(date.fromisoformat(d), year - y.year)) for d, _ in y.anchors[1:]],
                [100 * v / y.fexd_settle for _, v in y.anchors[1:]],
                ls="none",
                marker="o" if y.year == year else "s",
                ms=3.5,
                mfc="none",
                color=ROSE if y.year == year else TEAL,
                label=f"FEXD {y.year}",
            )
    v = dv.shift_years(valuation_date, year - current_year)
    s = season.share_on(valuation_date, current_year)
    ax.plot([pd.Timestamp(v)], [100 * s["mean"]], ls="none", marker="o", ms=3, mfc="white", color=INK)
    # the cumulative share rises from lower left to upper right: the note goes to the empty corner on the far side
    late = (v - start).days > 0.5 * (end - start).days
    corner = (0.97, 0.3, "right") if late else (0.03, 0.9, "left")
    sd_txt = f", sd {100 * s['sd']:.1f}%" if s["sd"] is not None else ""
    ax.annotate(
        f"by {valuation_date:%d %b}: {100 * s['mean']:.1f}%{sd_txt}", (pd.Timestamp(v), 100 * s["mean"]), xytext=corner[:2], textcoords="axes fraction",
        ha=corner[2], va="center", fontsize=7, color=INK, arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.5, "shrinkA": 2, "shrinkB": 3},
    )
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlabel(f"Ex-date (FEXD year {year})")
    ax.set_ylabel("Share of points gone ex (%)")
    ax.set_ylim(-2, 102)
    fig.legend(loc="outside upper center", ncol=3, columnspacing=1.0, handlelength=1.5)  # five entries: inside, they would sit on the steep part of the curve
    fig.savefig(path)
    plt.close(fig)
    return path.name


def main() -> None:
    load_start = loadavg()
    market = timed("load_market", load_market)
    val = market.valuation_date
    disc, fwd, spot = market.discount, market.forward, float(market.spot)
    current_year = val.year if val < dv.december_expiry(val.year) else val.year + 1
    obs = BASE_SPEC.obs_times()
    log(f"market {val} spot {spot} (loadavg {load_start})")

    inputs: dict = {"market": {"valuation_date": val.isoformat(), "file": market.path.name if market.path else None, "spot": spot, "fingerprint": market.fingerprint()}}
    reasons: dict[str, str] = {}
    points, season, schedule = None, None, None
    try:
        points, inputs["dividend_points"] = dv.dividend_points_until(val)
        season = dv.HistoricalSeason.from_points(points)
    except (OSError, ValueError) as exc:
        reasons["dividend_points"] = str(exc)
        inputs["dividend_points"] = not_computed(str(exc))
    try:
        fexd, inputs["fexd"] = dv.fexd_on(val)
        if points is None:
            raise ValueError("dividend points unavailable: realised points of the current year unknown")
        schedule = timed("schedule", dv.build_schedule, val, spot, fexd, points)
    except (OSError, ValueError, KeyError) as exc:
        reasons["schedule"] = str(exc)
        inputs.setdefault("fexd", not_computed(str(exc)))
    schedule_reason = reasons.get("schedule")
    log(f"schedule: {'ok' if schedule else schedule_reason}")

    aaa, aaa_reason = read_ecb_aaa(val)
    inputs["ecb_aaa"] = {"file": "data/processed/ecb_yield_curve.csv", "date": val.isoformat()} if aaa is not None else not_computed(aaa_reason or "")

    # FESX check
    try:
        fesx = dv.fesx_minus_parity(val, fwd)
        fesx_reason = None
    except (OSError, ValueError, KeyError) as exc:
        fesx, fesx_reason = None, str(exc)
    if fesx is not None:
        inputs["fesx"] = fesx.pop("inputs")
        fesx["tick_points"] = 1.0
        log(f"FESX minus parity: max |{fesx['max_abs']:.3f}| points on {fesx['n_common']} expiries")

    ts = term_structure(market, schedule, aaa, aaa_reason)
    schedule_block = (
        {
            "computed": True,
            "fexd_annual_points": fexd_annual(schedule),
            "by_year": schedule.summary(),
            "tail_yield": schedule.tail_yield(disc),
            "tail_yield_definition": f"continuous dividend yield of FEXD year {schedule.years[-1].year}, used beyond its December expiry",
            "payment_timing": "a dividend lowers the forward on its ex-date and is discounted from its ex-date with the parity discount curve (payment lag ignored)",
            "contract_period": "FEXD December Y: ex-dates in (E_{Y-1}, E_Y], E_Y the third Friday of December; quarterlies year to date",
        }
        if schedule is not None
        else not_computed(schedule_reason or "no schedule")
    )
    profile = seasonal_profile_block(season, schedule, val, current_year) if season is not None else not_computed(reasons.get("dividend_points", ""))
    if schedule is not None:
        log("implied repo bp at 1-5y: " + ", ".join(f"{v:+.1f}" for v in ts["implied_repo_at_years_bp"].values()))

    # Monte Carlo on common random numbers: seasonal forward, decrement, exposures
    perf0 = simulate("base", market)
    base = solve(perf0, market)
    log(f"base coupon {base[0]['coupon']:.6f} (SE {1e4 * base[0]['coupon_se']:.2f} bp)")
    checks: dict = {}
    sens = read_metrics("sensitivity")
    if sens is not None and sens.get("settings", {}).get("valuation_date") == val.isoformat() and "base" in sens:
        ref = sens["base"].get("coupon")
        checks["base_coupon_vs_sensitivity_json"] = {
            "sensitivity_json_coupon": ref,
            "difference": None if ref is None else base[0]["coupon"] - ref,
            "bit_identical": ref == base[0]["coupon"],
        }
    else:
        checks["base_coupon_vs_sensitivity_json"] = not_computed("sensitivity.json absent or of another valuation date")

    if schedule is not None:
        seasonal = {"computed": True, "default": "log_linear", "default_unchanged": True, "decision": "the seasonal forward is measured here, not adopted as the default"}
        curves = {s: dv.seasonal_forward(fwd, disc, schedule, s) for s in dv.SPLITS}
        uniform = SeasonalCarry(np.array([0.0, 2.0 * float(fwd.times[-1])]), np.array([0.0, 2.0 * float(fwd.times[-1])]))
        grid = np.linspace(0.0, float(fwd.times[-1]), 4001)
        uni = ForwardCurve(fwd.spot, fwd.times, fwd.fwds, uniform)
        pillar = {s: float(np.max(np.abs(c(fwd.times) / fwd(fwd.times) - 1.0))) for s, c in curves.items()}
        pillar["uniform_clock_max_rel_diff_on_grid"] = float(np.max(np.abs(uni(grid) / fwd(grid) - 1.0)))
        pillar["tolerance"] = PILLAR_TOLERANCE
        pillar["passed"] = bool(max(pillar[s] for s in dv.SPLITS) <= PILLAR_TOLERANCE and pillar["uniform_clock_max_rel_diff_on_grid"] <= PILLAR_TOLERANCE)
        seasonal["pillar_check"] = pillar
        seasonal["forward_at_obs"] = [
            {
                "T": float(t),
                "date": obs_date(val, float(t)).isoformat(),
                "log_linear": float(fwd(t)),
                **{s: float(c(t)) for s, c in curves.items()},
                **{f"{s}_rel_diff": float(c(t) / fwd(t) - 1.0) for s, c in curves.items()},
            }
            for t in obs
        ]
        seasonal["coupon_effect"] = {}
        for s, c in curves.items():
            m = dv.with_forward(market, c)
            res = solve(simulate(s, m), m)
            eff = paired(res, base)
            seasonal["coupon_effect"][s] = {
                **eff,
                "coupon": res[0]["coupon"],
                "coupon_se": res[0]["coupon_se"],
                "p_loss": res[0]["p_loss"],
                "p_loss_se": res[0]["p_loss_se"],
                "expected_life": res[0]["expected_life"],
                "expected_life_se": res[0]["expected_life_se"],
            }
            log(f"seasonal {s}: {eff['coupon_bp']:+.3f} bp (paired SE {eff['paired_se_bp']:.3f})")
        seasonal["coupon_effect"]["definition"] = "solved coupon on the seasonal forward minus on the log-linear forward, same paths; paired SE from the per-path influences"
        seasonal["splits"] = {
            "whole_carry": "the whole carry increment of each pillar interval (dividends and repo, Q_parity) placed by the FEXD dividend clock",
            "dividends": "FEXD dividends on their ex-dates, repo and rates linear between pillars: ln F = ln S + R - Repo_linear - Q_div",
        }
    else:
        seasonal = not_computed(schedule_reason or "no schedule")

    coupon_q, coupon_source = resolve_coupon(val, base[0]["coupon"])
    spec_q = BASE_SPEC.with_(coupon_rate=coupon_q)
    v0 = bank_values(perf0, market, spec_q)

    # parallel 10 bp dividend bump, as in risk.json (sticky moneyness)
    par_paths = {}
    for sign in (1, -1):
        m = timed("bumped markets", market.bumped, div_shift=sign * PARALLEL_DQ)
        par_paths[sign] = bank_values(simulate("parallel", m), m, spec_q)
    par_diff = (par_paths[1] - par_paths[-1]) / 2.0
    parallel = exposure(par_diff)
    points_per_10bp = spot * PARALLEL_DQ * float(obs[-1])
    strip_per_year = -(parallel["bank_eur"] / points_per_10bp) / DIVIDEND_FUTURE_POINT_VALUE
    parallel_block = {
        "bank_eur_per_10m_per_10bp": parallel["bank_eur"],
        "bank_stderr_eur_per_10m": parallel["bank_stderr_eur"],
        "z": parallel["z"],
        "dividend_points_per_10bp": points_per_10bp,
        "contracts_per_year": strip_per_year,
        "contracts_strip_total": strip_per_year * float(obs[-1]),
        "contracts_strip_total_stderr": parallel["bank_stderr_eur"] / (spot * PARALLEL_DQ) / DIVIDEND_FUTURE_POINT_VALUE,
        "definition": "MarketSnapshot.bumped(div_shift=+/-10 bp), sticky moneyness, central difference; strip as risk.json: spot x dq points per year on each annual expiry",
    }
    risk = read_metrics("risk")
    risk_ok = (
        risk is not None
        and risk.get("market", {}).get("valuation_date") == val.isoformat()
        and isinstance(risk.get("coupon", {}).get("value"), (int, float))
        and float(risk["coupon"]["value"]) == coupon_q
    )
    if risk_ok and risk is not None:
        try:  # a renamed or missing key of risk.json gives a reason instead of stopping the unattended refresh
            r_div = risk["exposures_inception"]["dividend_sticky_moneyness"]["bank_eur_per_10m"]
            r_strip = risk["hedges_per_10m"]["dividend"]["parallel_sticky_moneyness"]["contracts_strip_total"]
            if not all(isinstance(v, (int, float)) for v in (r_div, r_strip)):
                raise TypeError("non-numeric exposure in risk.json")
        except (KeyError, TypeError) as exc:
            checks["parallel_dividend_vs_risk_json"] = not_computed(f"risk.json of the same date and coupon lacks the parallel dividend exposure or strip ({exc!r})")
        else:
            checks["parallel_dividend_vs_risk_json"] = {
                "risk_json_bank_eur_per_10m": r_div,
                "here_bank_eur_per_10m": parallel["bank_eur"],
                "difference": parallel["bank_eur"] - r_div,
                "bit_identical": parallel["bank_eur"] == r_div,
                "risk_json_contracts_strip_total": r_strip,
            }
    else:
        checks["parallel_dividend_vs_risk_json"] = not_computed("risk.json absent, of another valuation date or at another coupon")
    log(f"parallel dividend exposure {parallel['bank_eur']:,.0f} EUR per 10 bp (SE {parallel['bank_stderr_eur']:,.0f})")

    # per FEXD contract: bump of spot x 10 bp points (the per-year size of the parallel bump), and a 1-point bump
    if schedule is not None:
        h_main = spot * PARALLEL_DQ
        main = contract_exposures(market, schedule, spec_q, v0, h_main, current_year)
        one = contract_exposures(market, schedule, spec_q, v0, BUMP_POINTS, current_year)
        strip_total = parallel_block["contracts_strip_total"]
        risk_strip = checks["parallel_dividend_vs_risk_json"].get("risk_json_contracts_strip_total")
        exposures_block = {
            "computed": True,
            "coupon": coupon_q,
            "coupon_source": coupon_source,
            "bump_points": h_main,
            "bump_rule": "spot x 10 bp index points per FEXD year, central difference: the change of one year's dividends under risk.json's parallel 10 bp bump",
            "point_value_eur": DIVIDEND_FUTURE_POINT_VALUE,
            **summarise_contracts(main, par_diff, spot, strip_total, risk_strip),
            "one_point_bumps": {
                "bump_points": BUMP_POINTS,
                "reading": "same estimator with +/-1 point: the finite difference of a payoff with digital features has a standard error growing like "
                "1 / sqrt(bump), about 2.5 times the main one here; kept to show the noise, not used for the hedge",
                **summarise_contracts(one, par_diff, spot, strip_total, risk_strip),
            },
            "definition": (
                "bump of one FEXD year's unpaid dividends spread like its flows, forward F exp(-(Q'_div - Q_div)) at fixed rates and repo, "
                "on the log-linear market of risk.json, at the quoted coupon, reported per index dividend point; contracts = -bank EUR per point / "
                "EUR 100 (sold when negative). parallel_equivalent_contracts weights each contract by the years of its period inside the note "
                "horizon (a parallel yield shift moves contract Y by spot x dq x those years, risk.json's first-order rule): the like-for-like "
                "comparison with the parallel strip. sum_contracts_all hedges +1 point on every contract, the current-year stub counted as a full point."
            ),
        }
        log(
            f"per-contract parallel-equivalent {exposures_block['parallel_equivalent_contracts']:+.3f} contracts against strip {strip_total:+.3f} "
            f"({100 * exposures_block['relative_difference_vs_parallel_strip']:+.1f}%); 1-point bumps "
            f"{100 * exposures_block['one_point_bumps']['relative_difference_vs_parallel_strip']:+.1f}%"
        )
    else:
        exposures_block = not_computed(schedule_reason or "no schedule")

    if schedule is not None:
        q_pillars = schedule.q_cum(disc, fwd.times)
        dec_m = dv.decrement_market(market, schedule)
        perf_d = simulate("decrement", dec_m)
        dec = solve(perf_d, dec_m)
        cons_m = dv.decrement_market(market, schedule, deduction=lambda T: schedule.q_cum(disc, T))
        cons = solve(simulate("consistency", cons_m), cons_m)
        cons_eff = paired(cons, base)
        cons_fwd = float(np.max(np.abs(cons_m.fwd(np.concatenate([fwd.times, obs])) / fwd(np.concatenate([fwd.times, obs])) - 1.0)))
        spec_d = BASE_SPEC.with_(coupon_rate=dec[0]["coupon"])
        div_paths, repo_paths = {}, {}
        for sign in (1, -1):
            d = sign * PARALLEL_DQ
            mb = market.bumped(div_shift=d)
            m_div = dv.with_forward(market, dv.decrement_forward(mb, q_pillars + d * fwd.times))
            div_paths[sign] = bank_values(simulate("decrement div", m_div), m_div, spec_d)
            m_repo = dec_m.bumped(div_shift=d)
            repo_paths[sign] = bank_values(simulate("decrement repo", m_repo), m_repo, spec_d)
        dec_div = exposure((div_paths[1] - div_paths[-1]) / 2.0)
        dec_repo = exposure((repo_paths[1] - repo_paths[-1]) / 2.0)
        risk_div = checks["parallel_dividend_vs_risk_json"].get("risk_json_bank_eur_per_10m")
        decrement = {
            "computed": True,
            "index": "modelled on EURO iSTOXX 50 Decrement 5% (ISXE50D5): gross-return base, 5% a year subtracted",
            "rate": dv.DECREMENT_RATE,
            "forward": "F_D(T) = D0 exp(R(T) - Repo(T) - rate T) at the parity pillars, log-linear between them; D0 = SX5E level (normalisation)",
            "surface": "SX5E surface and local vol reused in forward moneyness k = ln(K / F_D) (sticky moneyness, assumption: no listed decrement options)",
            "forward_ratio_at_obs": [{"T": float(t), "decrement": float(dec_m.fwd(t) / spot), "price_index": float(fwd(t) / spot)} for t in obs],
            **coupon_block(dec[0]),
            "base_price_index": coupon_block(base[0]),
            "coupon_minus_base_bp": paired(dec, base)["coupon_bp"],
            "coupon_minus_base_paired_se_bp": paired(dec, base)["paired_se_bp"],
            "p_loss_minus_base": dec[0]["p_loss"] - base[0]["p_loss"],
            "p_loss_minus_base_paired_se": mc_estimate(_loss(perf_d, dec_m) - _loss(perf0, market), ANTITHETIC)[1],
            "expected_life_minus_base": dec[0]["expected_life"] - base[0]["expected_life"],
            "expected_life_minus_base_paired_se": mc_estimate(_life(perf_d) - _life(perf0), ANTITHETIC)[1],
            "consistency": {
                "test": "decrement whose deduction equals q_div, so that repo + decrement = q_div + repo = q_parity: the price-index forward",
                "forward_max_rel_diff": cons_fwd,
                "coupon": cons[0]["coupon"],
                "coupon_minus_base_bp": cons_eff["coupon_bp"],
                "paired_se_bp": cons_eff["paired_se_bp"],
                "tolerance_bp": 1e4 * CONSISTENCY_SHARE_OF_SE * base[0]["coupon_se"],
                "reproduces_price_index_coupon": bool(abs(cons_eff["coupon_bp"]) <= 1e4 * CONSISTENCY_SHARE_OF_SE * base[0]["coupon_se"]),
            },
            "exposures": {
                "coupon": dec[0]["coupon"],
                "coupon_note": "decrement note sold at its own solved coupon; bank short EUR 10m",
                "dividend_bank_eur_per_10m_per_10bp": dec_div["bank_eur"],
                "dividend_bank_stderr_eur": dec_div["bank_stderr_eur"],
                "dividend_definition": "+/-10 bp of dividend yield at fixed repo: parity forward and q_div moved together, decrement forward rebuilt (F_D holds no dividend term)",
                "repo_bank_eur_per_10m_per_10bp": dec_repo["bank_eur"],
                "repo_bank_stderr_eur": dec_repo["bank_stderr_eur"],
                "repo_z": dec_repo["z"],
                "repo_definition": "+/-10 bp of repo: decrement forward F_D exp(-/+ d T) (MarketSnapshot.bumped(div_shift) on the decrement market)",
                "price_index_note_dividend_bank_eur_per_10m_per_10bp_same_paths": parallel["bank_eur"],
                "price_index_note_dividend_stderr_eur": parallel["bank_stderr_eur"],
                "price_index_note_risk_json_bank_eur_per_10m": risk_div,
                "price_index_note_reading": "for the price-index note a repo move and a dividend move both act through q_parity: the same exposure",
            },
        }
        log(
            f"decrement coupon {dec[0]['coupon']:.6f} ({decrement['coupon_minus_base_bp']:+.2f} bp, paired SE {decrement['coupon_minus_base_paired_se_bp']:.2f}); "
            f"consistency {cons_eff['coupon_bp']:+.2e} bp; dividend exposure {dec_div['bank_eur']:.3g} EUR, repo {dec_repo['bank_eur']:,.0f} EUR per 10 bp"
        )
    else:
        decrement = not_computed(schedule_reason or "no schedule")

    if schedule is not None:
        checks["seasonal_pillars_reproduced"] = seasonal["pillar_check"]["passed"]
        checks["decrement_consistency"] = decrement["consistency"]["reproduces_price_index_coupon"]
        checks["per_contract_within_10pct_of_parallel_strip"] = exposures_block["within_10pct"]
        checks["year_sums_reproduce_fexd"] = bool(
            all(abs(float(y.points.sum()) - y.unpaid) <= 1e-9 * max(1.0, y.unpaid) for y in schedule.years)
        )
    # the per-path loss and life indicators of the paired SEs must be note_statistics' own (single payoff source)
    checks["path_indicators_match_note_statistics"] = bool(
        mc_estimate(_loss(perf0, market), ANTITHETIC)[0] == base[0]["p_loss"] and mc_estimate(_life(perf0), ANTITHETIC)[0] == base[0]["expected_life"]
    )

    figures = [fig_term_structure(market, schedule, ts, schedule_reason)]
    if season is not None:
        figures.append(fig_seasonal_profile(season, schedule, val, current_year))
    load_end = loadavg()
    runtime = time.perf_counter() - T_START
    TIMINGS["total"] = runtime

    out = {
        "valuation_date": val.isoformat(),
        "generated_by": SCRIPT,
        "settings": {
            "mc": {**MC, "batch_size": DEFAULT_BATCH_SIZE, "model": "local_vol"},
            "spec": spec_dict(BASE_SPEC),
            "target_price": TARGET_PRICE,
            "parallel_dividend_bump": PARALLEL_DQ,
            "fexd_bump_points": {"main": "spot x parallel_dividend_bump", "secondary": BUMP_POINTS},
            "decrement_rate": dv.DECREMENT_RATE,
            "strip_tolerance": STRIP_TOLERANCE,
            "pillar_tolerance": PILLAR_TOLERANCE,
            "max_points_lag_calendar_days": dv.MAX_POINTS_LAG_DAYS,
            "negative_remainder_tolerance_points": dv.NEGATIVE_REMAINDER_TOLERANCE,
            "splits": list(dv.SPLITS),
            "notional_eur": NOTIONAL,
        },
        "assumptions": assumptions(val, coupon_q, coupon_source),
        "inputs": {**inputs, "reasons": reasons},
        "schedule": schedule_block,
        "seasonal_profile": profile,
        "term_structure": ts,
        "fesx_minus_parity_points": fesx,
        "fesx_minus_parity_points_reason": fesx_reason,
        "seasonal_forward": seasonal,
        "decrement": decrement,
        "parallel_dividend_exposure": parallel_block,
        "dividend_exposure_by_contract": exposures_block,
        "consistency_checks": checks,
        "figures": figures,
        "timings_seconds": {**{k: round(v, 2) for k, v in TIMINGS.items()}, "load_average_at_start": load_start, "load_average_at_end": load_end},
    }
    save_metrics(SECTION, out)
    log(f"wrote results/metrics/{SECTION}.json and {', '.join(figures)} in {runtime:.1f} s (loadavg {load_end})")


def _loss(perf: np.ndarray, market: MarketSnapshot) -> np.ndarray:
    """Capital-loss indicator per path, defined as in note_statistics."""
    from autocall.product import cashflow_components

    cf = cashflow_components(perf, BASE_SPEC)
    last = BASE_SPEC.n_obs - 1
    return ((cf.end_obs == last) & (cf.redemption[:, last] < 1.0)).astype(float)


def _life(perf: np.ndarray) -> np.ndarray:
    """Life of the note in years per path, defined as in note_statistics."""
    from autocall.product import cashflow_components

    return BASE_SPEC.obs_times()[cashflow_components(perf, BASE_SPEC).end_obs]


def assumptions(val: date, coupon: float, coupon_source: str) -> list[str]:
    return [
        "FEXD December contract Y settles on the SX5E dividend points with an ex-date in (E_{Y-1}, E_Y], E_Y the third Friday of December "
        "(exchange-holiday shifts not modelled); March, June and September contracts are read as year to date from E_{Y-1} (checked against the "
        "realised points of the last complete year: seasonal_profile.quarterly_reading).",
        f"Only rows dated on or before the valuation date {val.isoformat()} are read from the processed files; FEXD and FESX settlements are those of "
        "the valuation date only (an older settlement is never used: the block is null with a reason).",
        "Schedule: current FEXD year = December settlement minus the STOXX points realised since E_{Y-1}, spread over the remaining days by the "
        "historical profile; later years = December settlement split at the listed year-to-date quarterlies, each segment spread by the historical "
        "profile (mean share across the complete years 2016 onward, same month and day); beyond the last December contract the last year's continuous yield.",
        "Payment timing: a dividend lowers the forward on its ex-date and is discounted from its ex-date with the parity discount curve; the "
        "payment lag of a few business days is ignored. Cash dividends: Q_div = -ln(1 - PV_div / S).",
        "Implied repo = q_parity - q_div is a residual between two markets (OESX parity forwards and FEXD settlements) under the parity-implied "
        "financing curve; it is reported, never fed back into the calibration (svi_theta surface and parity forwards unchanged). The ECB AAA "
        "reading only shows how much the number depends on the financing curve.",
        "Seasonal forward: an option of ForwardCurve, not the default; it reproduces every parity pillar and moves only the forwards between pillars. "
        "Split whole_carry places the whole carry increment of a pillar interval by the FEXD dividend clock; split dividends places the FEXD "
        "dividends on their ex-dates with repo and rates linear between pillars.",
        "Decrement index modelled on EURO iSTOXX 50 Decrement 5% (gross-return base, 5% a year subtracted): F_D = D0 exp((r - repo - 5%) T) at the "
        "parity pillars with the implied repo above; the SX5E implied surface and local vol are reused in forward moneyness (sticky moneyness): "
        "a modelling choice, decrement indices have no listed options. The official index formula and day count were not verified here.",
        f"Exposures: bank short EUR {NOTIONAL:,.0f} of the price-index note at coupon {coupon:.5f} ({coupon_source}); bumps on common random numbers "
        "(REFERENCE_MC), central differences; index dividend futures EUR 100 per dividend point (risk.json's assumption). Per FEXD contract the bump is "
        "spot x 10 bp points (one year's change under risk.json's parallel bump), reported per point; the 1-point bump is reported beside it and is "
        "about 2.5 times noisier (finite differences of a payoff with digital features).",
        "FESX settlements are on a 1-point tick: differences with the parity forwards within 0.5 point are rounding.",
    ]


if __name__ == "__main__":
    main()
