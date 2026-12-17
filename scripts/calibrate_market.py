"""Calibrate the market snapshot of one (or every missing) archived Eurex date.

Usage:
  uv run python scripts/calibrate_market.py [--date YYYY-MM-DD] [--all-missing] [--until YYYY-MM-DD]
                                            [--recalibrate-archived] [--report PATH]

--date        valuation date to calibrate (default without --all-missing: the newest folder under
              data/raw/eurex/, recalibrated even when its processed file exists).
--all-missing calibrate every archived date that has no data/processed/market_<YYYYMMDD>.json yet
              (plus the --date one when given), oldest first; nothing to do when every date is processed,
              so a scheduled run after a fetch is idempotent.
--until       ignore the archived dates after this one (to keep a frozen valuation date while later raw dates
              sit in the archive).
--recalibrate-archived
              rewrite the compact records already on disk (after a change of the calibration or of the
              local-vol settings, e.g. t_min); full snapshots are never touched by it. A record whose raw
              folder is gone is reported as failed and kept as it is.
--report      write what the run did to PATH (JSON: the dates planned, calibrated, failed with their reason, and
              the published date), also when a date failed; scripts/refresh.py reads it to tell a failed older
              date (listed and skipped) from a failed valuation date (the refresh fails).

Two kinds of processed file, both `market_<YYYYMMDD>.json` (autocall.market.snapshot):
- the published date (the newest of the run, when no processed snapshot is newer, pointer included) gets the full
  snapshot (quotes included), data/processed/market_latest.json, results/metrics/calibration.json and
  results/figures/calib_{smiles,atm_term,localvol,forward_div}.png;
- every other date gets a compact record (no quotes block, about 12 KB, plus a `calibration` block); the pointer, the
  metrics and the figures are not touched. An explicit --date on an older date that already has a full snapshot
  rewrites it as a full snapshot, never as a compact record.
With several dates a failing one (e.g. no spot: Eurex leaves `underlyingClosingPrice` at 0.0 on past dates and the
official close is missing from data/processed/sx5e_history.csv) is reported and skipped, the others still run, and the
exit code is 1.

Run lock: the command takes results/.refresh.lock (autocall.runlock) non-blocking for the whole run. While another
process holds it (a refresh, a fetch, a backup) it writes nothing and exits at once with BUSY_EXIT_CODE (75). As a child
of scripts/refresh.py it recognises its parent's lock (AUTOCALL_RUNLOCK_HOLDER). When the tests point PROCESSED_DIR at a
temporary folder the lock sits beside it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

from autocall import runlock
from autocall.market.curves import PARITY_BAND, PARITY_MIN_STRIKES, implied_div_yield
from autocall.market.eurex import as_date, list_available_dates, load_eurex, official_close
from autocall.market.localvol import LocalVol, tabulation_error
from autocall.market.snapshot import (
    FINAL_MODEL,
    RECORD_COMPACT,
    RECORD_FULL,
    Calibration,
    calibrate,
    list_processed_dates,
    existing_record_kind,
    list_record_kinds,
    plan_calibration_dates,
    processed_path,
    read_latest_pointer,
    write_compact_record,
    write_latest_pointer,
)
from autocall.market.ssvi import BUMP_SHAPE_ANCHOR, RHO_SCALE_MIN, arbitrage_check, fit_surface
from autocall.plotting import GREY, INDIGO, INK, ROSE, TEAL, TWO_COL, label_lines, plt, save
from autocall.results import DATA_PROCESSED, ROOT, save_metrics

PROCESSED_DIR = DATA_PROCESSED  # the tests point it at a temporary folder

YEARS = [1, 2, 3, 4, 5]
WINDOW_1_5Y = (0.9, 5.25)  # maturities in years for the fit-quality window (the 1y-5y region where a 5y autocall lives)
SMILE_TARGET_T = [0.15, 0.65, 1.0, 2.15, 3.15, 5.15]  # six smile panels: the quoted expiry nearest to each (years)
LV_TIMES = [0.5, 1.0, 2.0, 3.0, 5.0]


def market_vol_at(quotes, T: float, k: float) -> float:
    """Quoted implied vol at log-moneyness k on expiry T, linear in k between quotes."""
    m = quotes.T == T
    order = np.argsort(quotes.k[m])
    kq, iv = quotes.k[m][order], quotes.iv[m][order]
    if not kq[0] <= k <= kq[-1]:
        return float("nan")
    return float(np.interp(k, kq, iv))


def rmse_window(per_expiry: list[dict], lo: float, hi: float) -> dict:
    sel = [e for e in per_expiry if lo <= e["T"] <= hi]
    n = sum(e["n_quotes"] for e in sel)
    sse = sum(e["n_quotes"] * e["rmse_vol_points"] ** 2 for e in sel)
    return {
        "T_window": [lo, hi],
        "n_expiries": len(sel),
        "n_quotes": n,
        "rmse_vol_points_unweighted": float(np.sqrt(sse / n)),
        "max_abs_error_vol_points": float(max(e["max_abs_error_vol_points"] for e in sel)),
    }


def smile_expiries(expiry_of: dict[float, str]) -> list[str]:
    """Quoted expiries nearest to SMILE_TARGET_T, without repeats, in maturity order."""
    times = np.array(sorted(expiry_of))
    picked: list[float] = []
    for target in SMILE_TARGET_T:
        T = float(times[np.argmin(np.abs(times - target))])
        if T not in picked:
            picked.append(T)
    return [expiry_of[T] for T in sorted(picked)]


def is_newest(valuation_date: date) -> bool:
    newer = [d for d in list_processed_dates(PROCESSED_DIR) if d > valuation_date]
    pointer = read_latest_pointer(PROCESSED_DIR)
    if pointer is not None and as_date(pointer["valuation_date"]) > valuation_date:
        return False
    return not newer


def write_metrics_and_figures(cal: Calibration, t_cal: float) -> None:
    """results/metrics/calibration.json and the four calib_*.png figures for the latest snapshot."""
    snap = cal.snapshot
    vd = snap.valuation_date
    data = load_eurex(valuation_date=vd)
    expiry_of = {c.T: c.expiry.isoformat() for c in data.chains}
    min_settle = float(min(np.nanmin(np.concatenate([c.call, c.put])) for c in data.chains))
    first_days = (data.chains[0].expiry - data.valuation_date).days
    surf, q = snap.surface, snap.quotes

    pillars = []
    for p in snap.parity:
        pillars.append(
            {
                "expiry": expiry_of[p.T],
                "T": p.T,
                "df": p.df,
                "fwd": p.fwd,
                "zero_rate": float(snap.discount.zero_rate(p.T)),
                "div_yield": float(implied_div_yield(snap.discount, snap.forward, p.T)),
                "n_strikes_parity": p.n_strikes,
                "parity_rms_residual_pts": p.rms_residual,
                "parity_max_abs_residual_pts": p.max_abs_residual,
                "se_df": p.se_df,
                "se_fwd_pts": p.se_fwd,
            }
        )
    yrs = np.array(YEARS, dtype=float)
    r_y = snap.discount.zero_rate(yrs)
    q_y = implied_div_yield(snap.discount, snap.forward, yrs)

    atm = surf.implied_vol(0.0, yrs)
    m5 = {f"{x:.0%}": float(surf.implied_vol(np.log(x), 5.0)) for x in (0.6, 0.8, 1.0, 1.2)}
    k90, k110 = np.log(0.9), np.log(1.1)
    skew = {f"{y}y": float(100 * (surf.implied_vol(k90, y) - surf.implied_vol(k110, y))) for y in (1, 5)}
    nearest = {"1y": float(q.expiries[np.argmin(np.abs(q.expiries - 1.0))]), "5y": float(q.expiries[np.argmin(np.abs(q.expiries - 5.0))])}
    skew_check = {}
    for lab, T in nearest.items():
        mk = 100 * (market_vol_at(q, T, k90) - market_vol_at(q, T, k110))
        row = {"expiry": expiry_of[T], "T": T, "market": mk}
        for name, fit in cal.fits.items():
            s = fit.surface
            row[name] = float(100 * (s.implied_vol(k90, T) - s.implied_vol(k110, T)))
        skew_check[lab] = row
    # ATM forward vol sqrt(dtheta/dT): PCHIP theta vs piecewise-flat forward variance between the same nodes
    t_lo = snap.lv_settings.t_min
    tt = np.linspace(t_lo, WINDOW_1_5Y[1], 4000)
    fv = np.sqrt(surf.dtheta_dT(tt))
    nodes_t = np.concatenate([[0.0], surf.params.times])
    nodes_th = np.concatenate([[0.0], surf.params.theta])
    fv_flat = np.sqrt(np.diff(nodes_th) / np.diff(nodes_t))[nodes_t[1:] <= WINDOW_1_5Y[1]]
    atm_forward = {
        "t_range": [t_lo, WINDOW_1_5Y[1]],
        "pchip_min": float(fv.min()),
        "pchip_max": float(fv.max()),
        "pchip_t_of_max": float(tt[np.argmax(fv)]),
        "piecewise_flat_between_nodes_min": float(fv_flat.min()),
        "piecewise_flat_between_nodes_max": float(fv_flat.max()),
    }
    atm_check = []
    for T in q.expiries:
        row = {"expiry": expiry_of[T], "T": float(T), "market": market_vol_at(q, T, 0.0)}
        row.update({name: float(f.surface.implied_vol(0.0, T)) for name, f in cal.fits.items()})
        atm_check.append(row)

    arb = {name: arbitrage_check(f.surface) for name, f in cal.fits.items()}
    st = snap.lv_settings  # wide grid = local vol table domain
    arb_wide = arbitrage_check(surf, k=np.linspace(st.k_min, st.k_max, 601), T=np.linspace(0.005, st.t_max, 1000))
    arb_far = arbitrage_check(surf, k=np.linspace(-10.0, 10.0, 2001), T=np.linspace(0.005, st.t_max, 400))  # beyond the penalty grid

    lv = snap.local_vol_model
    st = lv.settings
    KK, TT = np.meshgrid(st.k_grid(), st.t_grid())
    v_atm = surf.implied_vol(0.0, np.maximum(TT, st.t_min)) ** 2
    likely = np.abs(KK + 0.5 * v_atm * TT) <= 4.0 * np.sqrt(v_atm * np.maximum(TT, st.t_min))
    spec_grid = (KK >= -1.5) & (KK <= 0.7) & (TT >= 0.02) & (TT <= 9.2)
    binding = {
        "table_grid": lv.binding(KK, TT),
        "spec_grid_k_-1.5_0.7_T_0.02_9.2": lv.binding(KK[spec_grid], TT[spec_grid]),
        "likely_region_4sd": lv.binding(KK[likely], TT[likely]),
    }
    tab_err = {"all": tabulation_error(lv, region="all"), "likely_4sd": tabulation_error(lv, region="likely")}
    x = np.random.default_rng(0).normal(-0.02, 0.2, 400_000)
    t1 = time.perf_counter()
    for i in range(260):
        snap.local_vol(x, i / 52)
    t_tab = (time.perf_counter() - t1) / 260
    t1 = time.perf_counter()
    for i in range(26):
        lv.exact(x, (i + 1) / 52)
    t_exact = (time.perf_counter() - t1) / 26

    # bumps: curve shifts are exact by construction (checked here); vol shifts refit the surface
    TB = np.linspace(0.0, st.t_max, 201)
    rb, db = snap.bumped(rate_shift=0.01), snap.bumped(div_shift=0.01)
    bumps = {
        "rate_+1pct_max_rel_error_df": float(np.max(np.abs(rb.df(TB) / (snap.df(TB) * np.exp(-0.01 * TB)) - 1.0))),
        "rate_+1pct_max_rel_error_fwd": float(np.max(np.abs(rb.fwd(TB) / (snap.fwd(TB) * np.exp(0.01 * TB)) - 1.0))),
        "div_+1pct_max_rel_error_fwd": float(np.max(np.abs(db.fwd(TB) / (snap.fwd(TB) * np.exp(-0.01 * TB)) - 1.0))),
    }
    K_reg, T_reg = np.linspace(-1.0, 0.4, 57)[None, :], np.linspace(0.5, 5.2, 48)[:, None]  # where a 5y autocall lives
    for d in (0.01, -0.01):
        t1 = time.perf_counter()
        b = snap.bumped(vol_shift=d)
        el = time.perf_counter() - t1
        ch = b.surface.implied_vol(q.k, q.T) - surf.implied_vol(q.k, q.T)
        reg = b.surface.implied_vol(K_reg, T_reg) - surf.implied_vol(K_reg, T_reg)
        # same anchored refit with much tighter tolerances: how much does the stopping point matter?
        again = fit_surface(b.quotes, FINAL_MODEL, init=surf, shape_anchor=BUMP_SHAPE_ANCHOR, tol=1e-13, max_nfev=3000).surface
        bwide = arbitrage_check(b.surface, k=np.linspace(st.k_min, st.k_max, 241), T=np.linspace(0.005, st.t_max, 400))
        bumps[f"vol_{100 * d:+.0f}vp"] = {
            "runtime_seconds": el,
            "optimizer_nfev": b.refit.nfev,
            "optimizer_message": b.refit.message,
            "rmse_vol_points_unweighted": 100 * b.refit.rmse_vol,
            "mean_change_at_quotes_vol_points": float(100 * ch.mean()),
            "max_abs_deviation_from_shift_at_quotes_vol_points": float(100 * np.abs(ch - d).max()),
            "change_range_k_-1_0.4_T_0.5_5.2_vol_points": [float(100 * reg.min()), float(100 * reg.max())],
            "tight_tolerance_drift_implied_vol_points_max": float(100 * np.abs(again.implied_vol(K_reg, T_reg) - b.surface.implied_vol(K_reg, T_reg)).max()),
            "tight_tolerance_drift_local_vol_points_max": float(
                100 * np.abs(LocalVol(again).exact(K_reg, T_reg) - LocalVol(b.surface).exact(K_reg, T_reg)).max()
            ),
            "arbitrage_wide_grid_passed": bwide["passed"],
        }

    final = cal.fits[FINAL_MODEL]
    spot_text = {
        "eurex_overview": "spot = overview.json underlyingClosingPrice",
        "sx5e_history": "spot = official close in data/processed/sx5e_history.csv (overview.json underlyingClosingPrice is 0.0 on past business dates)",
    }[cal.spot_source]
    close = official_close(vd)
    spot_check = None if close is None else {"official_close": close, "relative_difference": float(snap.spot / close - 1.0)}
    metrics = {
        "valuation_date": vd.isoformat(),
        "spot": snap.spot,
        "spot_source": cal.spot_source,
        "spot_check_vs_sx5e_history": spot_check,  # None when the processed history lacks the date
        "source": f"Eurex OESX daily settlement prices, business date {vd.isoformat()}; {spot_text}",
        "n_expiries": int(len(snap.parity)),
        "first_expiry": expiry_of[snap.parity[0].T],
        "last_expiry": expiry_of[snap.parity[-1].T],
        "n_quotes_used": q.n,
        "quote_filter": snap.quote_filter.to_dict(),
        "quote_counts": cal.quote_stats,
        "parity": {
            "method": f"OLS of C - P on K per expiry, strikes quoted on both sides with |ln(K/S)| <= {PARITY_BAND} max(1, sqrt(T)), at least {PARITY_MIN_STRIKES}",
            "max_rms_residual_pts": float(max(p.rms_residual for p in snap.parity)),
            "max_abs_residual_pts": float(max(p.max_abs_residual for p in snap.parity)),
            "median_rms_residual_pts": float(np.median([p.rms_residual for p in snap.parity])),
            "min_positive_settlement_pts": min_settle,
        },
        "pillars": pillars,
        "zero_rate_by_year": dict(zip([f"{y}y" for y in YEARS], map(float, r_y))),
        "div_yield_by_year": dict(zip([f"{y}y" for y in YEARS], map(float, q_y))),
        "df_by_year": dict(zip([f"{y}y" for y in YEARS], map(float, snap.df(yrs)))),
        "fwd_by_year": dict(zip([f"{y}y" for y in YEARS], map(float, snap.fwd(yrs)))),
        "atm_fwd_vol_by_year": dict(zip([f"{y}y" for y in YEARS], map(float, atm))),
        "vol_5y_by_fwd_moneyness": m5,
        "skew_90_110_vol_points": skew,
        "skew_90_110_definition": "sigma(K = 0.9 F(T)) - sigma(K = 1.1 F(T)) in vol points, forward moneyness, final surface",
        "skew_90_110_check_nearest_expiry": skew_check,
        "atm_forward_vol_sqrt_dtheta_dT": atm_forward,
        "atm_vol_check_per_expiry": atm_check,
        "fit": {
            "final_model": FINAL_MODEL,
            "final_parameters": surf.to_dict(),
            "rmse_1y_5y": {name: rmse_window(f.per_expiry, *WINDOW_1_5Y) for name, f in cal.fits.items()},
            "models": {name: f.summary() for name, f in cal.fits.items()},
            "svi_theta_multistart_objectives": cal.multistart_objectives,
            "free_ssvi_slices": cal.free_slices,
            "free_ssvi_slices_rmse_1y_5y": rmse_window(
                [dict(e, n_quotes=int((q.T == e["T"]).sum())) for e in cal.free_slices], *WINDOW_1_5Y
            ),
            "final_rmse_vol_points_unweighted": 100 * final.rmse_vol,
            "final_rmse_vol_points_weighted": 100 * final.weighted_rmse_vol,
            "final_max_abs_error_vol_points": 100 * final.max_abs_err_vol,
        },
        "arbitrage": {"spec_grid": arb, "final_wide_grid": arb_wide, "final_far_grid_k_-10_10": arb_far},
        "local_vol": {
            "settings": st.to_dict(),
            "tabulation_error": tab_err,
            "floor_cap_binding": binding,
            "eval_time_ms_per_call_400k_paths": {"table": 1e3 * t_tab, "exact": 1e3 * t_exact},
        },
        "bumps": bumps,
        "runtime_seconds_calibration": t_cal,
        "processed_file": str(snap.path.relative_to(ROOT)),
        "assumptions": [
            "Eurex daily settlement prices are treated as mid prices; they come from Eurex's own settlement model, not traded quotes, for most strikes.",
            f"Expiry date = date in the file name; T = ACT/365 from {vd.isoformat()}; no settlement lag between expiry and payment.",
            "Discount factors and forwards are implied by put-call parity on settlements (no external rate curve); DF includes whatever funding Eurex's settlement embeds.",
            "ln DF and ln F are linear in T between expiries (piecewise-flat forward rates; dividends spread evenly between expiries), last segment extrapolated.",
            "q(T) = r(T) - ln(F/S)/T is a continuous yield that absorbs dividends and repo.",
            f"Quote filter: OTM only, settlement >= {snap.quote_filter.min_premium} index points, k in [-{snap.quote_filter.put_band} sqrt(T), {snap.quote_filter.call_band} sqrt(T)] clipped to [{snap.quote_filter.k_floor}, {snap.quote_filter.k_cap}], never narrower than +/-{snap.quote_filter.min_band}.",
            "Fit weights: vol residuals, each expiry has the same total weight (1/sqrt(n) per quote).",
            "Final surface 'svi_theta': raw SVI slices whose parameters are power laws of theta (nests SSVI); no-arbitrage imposed by penalties and verified on grids, not by a closed-form theorem.",
            f"After the last expiry ({expiry_of[snap.parity[-1].T]}) the svi_theta smile shape is frozen and total variance grows by theta(T) - theta_last uniformly in k (extrapolation choice; dw/dT and the local vol jump there).",
            f"rho(theta) transition scale bounded below at {RHO_SCALE_MIN} (not identified below about 4 months of ATM variance).",
            f"Implied vols outside the quoted strike range and below the first expiry ({first_days} days) are model extrapolation.",
            "theta(T) is PCHIP in T: the ATM forward variance dtheta/dT is continuous but overshoots the piecewise-flat forward variance between expiries (see atm_forward_vol_sqrt_dtheta_dT); the ATM local vol term structure inherits these wiggles.",
            f"Local vol frozen for t < {st.t_min:.4f} y, clipped to [{st.floor}, {st.cap}], tabulated on k in [{st.k_min}, {st.k_max}] (dk = {(st.k_max - st.k_min) / (st.n_k - 1):.4f}) and t in [0, {st.t_max}] (dt = {st.dt:.5f}), k clamped outside the table.",
            "Bumps: rate and dividend shifts keep the surface in k (sticky moneyness) by default; vol shift is parallel on quoted vols then refit (warm start from the base surface).",
            f"Bump refits add a ridge {BUMP_SHAPE_ANCHOR} (x_shape - x_shape_base) on the 8 svi_theta shape parameters (theta free): it makes the refit unique (the objective has nearly flat directions) at the cost of a slightly worse fit (bumps.*.rmse_vol_points_unweighted vs the base fit); dependence on optimizer tolerances is measured in bumps.*.tight_tolerance_drift_*.",
        ],
        "generated_by": "scripts/calibrate_market.py",
    }
    save_metrics("calibration", metrics)

    plot_smiles(snap, cal.fits["ssvi"].surface, expiry_of)
    plot_atm_term(snap, cal.fits["ssvi"].surface)
    plot_localvol(snap)
    plot_forward_div(snap)
    print(f"{vd.isoformat()}: calibration {t_cal:.1f}s; final RMSE {100 * final.rmse_vol:.3f} vp; arbitrage passed {arb[FINAL_MODEL]['passed']}")


def calibrate_compact(valuation_date: date) -> Path:
    """Compact record of an archived date, written to `processed_path(date)`; returns its path.
    Writes no pointer, metrics or figure, and does not replace a full snapshot."""
    t0 = time.perf_counter()
    cal = calibrate(valuation_date)
    t_cal = time.perf_counter() - t0
    path = write_compact_record(cal, processed_path(valuation_date, PROCESSED_DIR))
    print(
        f"wrote {_shown(path)} (compact, {path.stat().st_size / 1024:.1f} KB): spot {cal.snapshot.spot} ({cal.spot_source}), {cal.snapshot.quotes.n} quotes, "
        f"final RMSE {100 * cal.fits[FINAL_MODEL].rmse_vol:.3f} vp, {t_cal:.1f}s"
    )
    return path


def _shown(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def calibrate_date(valuation_date: date, *, publish: bool | None = None) -> None:
    """Processed file for `valuation_date`. `publish` True: full snapshot, pointer, metrics and figures. False: nothing
    published; a compact record, or the full snapshot again when one is on disk (an unreadable file becomes a compact
    record). None (explicit --date): published when no processed snapshot is newer."""
    if publish is None:
        publish = is_newest(valuation_date)
    path = processed_path(valuation_date, PROCESSED_DIR)
    if not publish and existing_record_kind(path) != RECORD_FULL:
        calibrate_compact(valuation_date)
        print(f"{valuation_date.isoformat()}: compact record; pointer, metrics and figures not touched")
        return
    t0 = time.perf_counter()
    cal = calibrate(valuation_date)
    t_cal = time.perf_counter() - t0
    snap, final = cal.snapshot, cal.fits[FINAL_MODEL]
    path = snap.to_json(path)
    print(
        f"wrote {_shown(path)}: spot {snap.spot} ({cal.spot_source}), {snap.quotes.n} quotes, "
        f"final RMSE {100 * final.rmse_vol:.3f} vp, arbitrage passed {arbitrage_check(snap.surface)['passed']}, {t_cal:.1f}s"
    )
    if publish:
        pointer = write_latest_pointer(valuation_date, PROCESSED_DIR)
        print(f"updated {_shown(pointer)} -> {valuation_date.isoformat()}")
        write_metrics_and_figures(cal, t_cal)
    else:
        print(f"{valuation_date.isoformat()} is older than the latest processed snapshot: metrics and figures not rewritten")


def run_dates(todo: list[date], record: dict | None = None) -> list[str]:
    """Calibrate `todo` (ascending); only the last date can be published, and only when nothing newer is processed.
    A failing date is reported and skipped (a single date raises with its traceback); returns the failures as
    "<date>: <error>". `record` (the --report content) collects the calibrated, failed and published dates."""
    failed: list[str] = []
    record = record if record is not None else {}
    for d in todo:
        publish = d == todo[-1] and is_newest(d)
        try:
            calibrate_date(d, publish=publish)
        except Exception as exc:  # noqa: BLE001  one broken date must not block the others (a single date re-raises)
            reason = f"{type(exc).__name__}: {exc}"
            record.setdefault("failed", {})[d.isoformat()] = reason
            if len(todo) == 1:
                raise
            failed.append(f"{d.isoformat()}: {reason}")
            print(f"FAILED {failed[-1]}")
            continue
        record.setdefault("calibrated", []).append(d.isoformat())
        if publish:
            record["published"] = d.isoformat()
    return failed


def archived_compact_dates(until: date | None = None) -> list[date]:
    """Dates whose processed file is a compact record (the ones `--recalibrate-archived` rewrites), ascending."""
    return [d for d, kind in list_record_kinds(PROCESSED_DIR).items() if kind == RECORD_COMPACT and (until is None or d <= until)]


def lock_path() -> Path:
    """The repository's results/.refresh.lock, or a lock beside the processed folder when the tests point PROCESSED_DIR elsewhere."""
    if Path(PROCESSED_DIR).resolve() == DATA_PROCESSED.resolve():
        return runlock.default_lock_path()
    return Path(PROCESSED_DIR).parent / runlock.LOCK_NAME


def write_report(path: Path | None, record: dict) -> None:
    """The --report file (atomic); nothing without --report."""
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=as_date, default=None, help="valuation date YYYY-MM-DD (default: newest archived Eurex date)")
    parser.add_argument("--all-missing", action="store_true", help="also calibrate every archived date without a processed file")
    parser.add_argument("--until", type=as_date, default=None, help="ignore archived dates after YYYY-MM-DD (a frozen valuation date)")
    parser.add_argument("--recalibrate-archived", action="store_true", help="rewrite the compact records already on disk (full snapshots are never touched)")
    parser.add_argument("--report", type=Path, default=None, help="write the dates planned, calibrated, failed and published to this JSON file")
    args = parser.parse_args(argv)

    try:
        with runlock.hold(lock_path(), purpose="calibrate_market.py"):
            calibrate_under_lock(args)
    except runlock.LockBusy as e:
        print(
            f"calibrate_market.py: refused, the run lock results/{runlock.LOCK_NAME} is held by "
            f"{e.holder.describe() if e.holder else 'a process that left no record'} (a refresh, a fetch or a backup is "
            "writing); nothing written, try again when it has finished",
            file=sys.stderr,
        )
        raise SystemExit(runlock.BUSY_EXIT_CODE) from None


def calibrate_under_lock(args: argparse.Namespace) -> None:
    failed: list[str] = []
    todo: list[date] = []
    record: dict = {"planned": [], "calibrated": [], "failed": {}, "published": None, "recalibrated": []}
    try:
        if not args.recalibrate_archived or args.date is not None or args.all_missing:
            try:
                todo = plan_calibration_dates(list_available_dates(), list_processed_dates(PROCESSED_DIR), args.date, args.all_missing, args.until)
            except ValueError as exc:
                record["error"] = str(exc)
                raise SystemExit(str(exc)) from None
        record["planned"] = [d.isoformat() for d in todo]
        if not todo and not args.recalibrate_archived:
            print("nothing to calibrate: every archived Eurex date has a processed file")
            return
        failed += run_dates(todo, record)
        if args.recalibrate_archived:
            again = [d for d in archived_compact_dates(args.until) if d not in todo]
            print(f"recalibrating {len(again)} compact record(s)")
            for d in again:
                try:
                    calibrate_compact(d)
                except Exception as exc:  # noqa: BLE001  the record on disk is kept when its date cannot be calibrated again
                    record["failed"][d.isoformat()] = f"{type(exc).__name__}: {exc}"
                    failed.append(f"{d.isoformat()}: {type(exc).__name__}: {exc}")
                    print(f"FAILED {failed[-1]} (record kept)")
                    continue
                record["recalibrated"].append(d.isoformat())
        if failed:
            raise SystemExit("calibration failed for " + "; ".join(failed))
    finally:
        write_report(args.report, record)


def plot_smiles(snap, baseline, expiry_of) -> None:
    """Smiles of six expiries; `baseline` is the SSVI surface of the same fit, or None to leave it out."""
    q = snap.quotes
    by_date = {v: k for k, v in expiry_of.items()}
    chosen = smile_expiries({T: expiry_of[T] for T in q.expiries})
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), sharey=True)
    for ax, d in zip(axes.ravel(), chosen):
        T = by_date[d]
        m = q.T == T
        kk = np.linspace(q.k[m].min() - 0.05, q.k[m].max() + 0.05, 300)
        ax.plot(q.k[m], 100 * q.iv[m], ls="none", marker=".", ms=2.0, color=GREY, label="Eurex settlements")
        if baseline is not None:
            ax.plot(kk, 100 * baseline.implied_vol(kk, T), color=TEAL, ls="--", label="SSVI baseline")
        ax.plot(kk, 100 * snap.surface.implied_vol(kk, T), color=INDIGO, label="SVI-theta (final)")
        ax.text(0.96, 0.95, f"{d}, $T$ = {T:.2f} y", transform=ax.transAxes, ha="right", va="top", fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel(r"Log-moneyness $k = \ln(K/F)$")
    for ax in axes[:, 0]:
        ax.set_ylabel("Implied vol (%)")
    # the two fits lie on top of each other in every panel: one legend above the grid rather than on the data
    fig.tight_layout()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "calib_smiles.png")


def plot_atm_term(snap, baseline) -> None:
    """ATM-forward implied vol (left) and the forward vol sqrt(dtheta/dT) it implies (right); `baseline` as in plot_smiles."""
    q, s = snap.quotes, snap.surface
    TT = np.linspace(0.005, 9.2, 600)
    mk = [market_vol_at(q, T, 0.0) for T in q.expiries]
    # one y scale for both panels: the implied term structure is flat next to the forward vol
    fig, (a1, a2) = plt.subplots(1, 2, figsize=TWO_COL, sharey=True)
    a1.plot(q.expiries, 100 * np.array(mk), ls="none", marker=".", ms=3.5, color=GREY, label="Eurex")
    if baseline is not None:
        a1.plot(TT, 100 * baseline.implied_vol(0.0, TT), color=TEAL, ls="--", label="SSVI")
    a1.plot(TT, 100 * s.implied_vol(0.0, TT), color=INDIGO, label="SVI-theta")
    a1.set_ylabel("ATM-forward implied vol (%)")
    a1.set_xlim(right=1.3 * TT[-1])  # room for the end labels
    a2.plot(TT, 100 * np.sqrt(s.dtheta_dT(TT)), color=INDIGO)
    a2.set_ylabel(r"Forward vol $\sqrt{\partial_T \theta}$ (%)")
    a2.yaxis.set_tick_params(labelleft=True)
    for ax in (a1, a2):
        ax.set_xlabel("Maturity $T$ (years)")
    label_lines(a1, fontsize=7)  # last, once the shared y range is final
    save(fig, "calib_atm_term.png")


def plot_localvol(snap) -> None:
    s, lv = snap.surface, snap.local_vol_model
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.4), sharey=True, layout="constrained")
    for i, (ax, t) in enumerate(zip(axes.ravel(), LV_TIMES)):
        sd = float(s.implied_vol(0.0, t)) * np.sqrt(t)
        kk = np.linspace(max(-1.5, -4 * sd), min(0.7, 3 * sd), 400)
        mid = -0.5 * sd**2
        ax.axvspan(mid - 2 * sd, mid + 2 * sd, color=GREY, alpha=0.15, lw=0)
        lv_k, iv_k = 100 * lv.exact(kk, t), 100 * s.implied_vol(kk, t)
        ax.plot(kk, lv_k, color=INDIGO)
        ax.plot(kk, iv_k, color=TEAL, ls="--")
        ax.text(0.95, 0.95, f"$t$ = {t:g} y", transform=ax.transAxes, ha="right", va="top", fontsize=7)
        ax.set_xlabel(r"$k = \ln(S/F(t))$")
        if i == 0:
            # first panel only; both curves fall to the right, so the space above-right of the upper one and
            # below-left of the lower one is empty
            j, i_iv = len(kk) // 12, len(kk) // 3
            ax.annotate("local vol (Dupire)", (kk[j], lv_k[j]), xytext=(8, 2), textcoords="offset points", color=INDIGO, ha="left", va="center", fontsize=7)
            ax.annotate("implied vol", (kk[i_iv], iv_k[i_iv]), xytext=(-2, -4), textcoords="offset points", color=TEAL, ha="right", va="top", fontsize=7)
            ax.text(mid, 0.72, r"$\pm 2$ sd of $k$", transform=ax.get_xaxis_transform(), color=INK, ha="center", va="center", fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("Volatility (%)")
    for ax in axes.ravel()[len(LV_TIMES) :]:
        ax.remove()
    save(fig, "calib_localvol.png")


def plot_forward_div(snap) -> None:
    TT = np.linspace(0.01, 9.2, 600)
    Tp = snap.forward.times
    fig, (a1, a2) = plt.subplots(1, 2, figsize=TWO_COL)
    fp, fi = 100 * snap.forward.fwds / snap.spot, 100 * snap.fwd(TT) / snap.spot
    a1.plot(Tp, fp, ls="none", marker=".", ms=3.5, color=GREY)
    a1.plot(TT, fi, color=INDIGO)
    # the dots sit on the curve, which rises: curve label above-left of it, dot label below-right
    i = int(np.searchsorted(TT, 0.65 * TT[-1]))
    a1.annotate("interpolated", (TT[i], fi[i]), xytext=(-6, 6), textcoords="offset points", color=INDIGO, ha="right", va="bottom")
    j = int(np.argmin(np.abs(Tp - 0.55 * Tp[-1])))
    a1.annotate("put-call parity", (Tp[j], fp[j]), xytext=(6, -6), textcoords="offset points", color=GREY, ha="left", va="top")
    a1.set_xlabel("Maturity $T$ (years)")
    a1.set_ylabel("Forward / spot (%)")
    q_T, q_p = implied_div_yield(snap.discount, snap.forward, TT), implied_div_yield(snap.discount, snap.forward, Tp)
    a2.plot(TT, 100 * snap.discount.zero_rate(TT), color=INDIGO, label="$r(T)$")
    a2.plot(TT, 100 * q_T, color=ROSE, label="$q(T)$")
    a2.plot(Tp, 100 * snap.discount.zero_rate(Tp), ls="none", marker=".", ms=4, color=INDIGO)
    a2.plot(Tp, 100 * q_p, ls="none", marker=".", ms=4, color=ROSE)
    a2.set_xlabel("Maturity $T$ (years)")
    a2.set_ylabel("Continuously compounded rate (%)")
    a2.set_xlim(right=11.0)  # room for the end labels
    label_lines(a2)
    save(fig, "calib_forward_div.png")


if __name__ == "__main__":
    main()
