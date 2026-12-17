"""PDE cross-check of the local-vol Monte Carlo: headline coupon, time-step bias, vanilla repricing, t_min, Greeks.

Usage: uv run python scripts/run_pde.py
Writes results/metrics/pde.json and results/figures/pde_vs_mc_timestep.png, pde_gamma_map.png.

The PDE (autocall.pde, Crank-Nicolson on the same tabulated local vol as the Monte Carlo, grid REFERENCE_PDE) has no
sampling error, only the grid's, which is measured here. The Monte Carlo headline (pricing.json coupon_solved) stays the
published coupon; this script measures its gap to the PDE. Runtime about 3-5 minutes.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace

import numpy as np
from matplotlib.colors import SymLogNorm
from matplotlib.ticker import FuncFormatter

from autocall.analysis.config import BASE_SPEC, REFERENCE_MC, TARGET_PRICE
from autocall.analysis.risk import NOTIONAL, bank_exposure, fesx_contracts
from autocall.analysis.validation import DIGITAL_CALL_STRIKE, DIGITAL_PUT_STRIKE, MONEYNESS, N_SD_INSIDE, european_references
from autocall.market import load_market
from autocall.market.localvol import LocalVol, tabulation_error
from autocall.mc import price_note, simulate_local_vol
from autocall.pde import PDE_BUMPS, REFERENCE_PDE, PDEGrid, greeks_pde, price_european, price_pde, spot_profile
from autocall.plotting import CMAP_DIV, INDIGO, INK, ONE_COL, label_lines, plt, save
from autocall.product import mc_estimate, path_values
from autocall.results import METRICS, save_metrics

TIMESTEP_STEPS = (12, 26, 52, 104, 252)  # Euler steps per year, the grids of validation.json
MC_1008 = {"n_paths": 1_000_000, "steps_per_year": 1008, "seed": REFERENCE_MC["seed"], "antithetic": True}
COARSE_PDE = PDEGrid(nx=1500, steps_per_year=200)
DOMAIN_X_LO = (-2.5, -3.0, -4.5, -6.0)
DOMAIN_X_HI = 2.5
WING_LV_TIMES = (0.25, 0.5, 1.0, 2.0, 5.0)  # years
RUNTIME_REPEATS = 5
VANILLA_MATURITIES = (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0)
CANDIDATE_T_MIN = 1.0 / 365.0
T_MIN_STUDY = (("1/52", 1.0 / 52.0), ("1/104", 1.0 / 104.0), ("1/208", 1.0 / 208.0), ("1/365", CANDIDATE_T_MIN))
VANILLA_MAX_ABS_BP = 0.5  # recommendation criterion: max |PDE - surface| over the vanilla grid at t_min 1/365
DIAG_TABLE_STEPS = (730,)  # table steps per year of the diagnostic (t_min 1/365 with a finer local-vol table in t)
# Key of the vanilla_repricing block (and suffix of the pde_error_bp_* columns of validation_failures) for the local vol
# as used. Named after the t_min of every snapshot to date and read by docs/templates/results.md.tmpl, so it is fixed; the
# block carries its actual t_min.
CURRENT_VANILLA_KEY = "t_min_1_52"
ATTRIBUTION_T = 0.5
PROFILE_LEVELS = tuple(float(v) for v in np.round(np.arange(0.60, 1.4001, 0.05), 2))
GAMMA_TIMES = tuple(float(v) for v in np.round(np.linspace(4.0, 4.99, 100), 6))  # years from the strike date, final year
GAMMA_LEVELS = np.round(np.linspace(0.40, 1.20, 161), 4)
GAMMA_MEMORY_STATE = 0
GAMMA_TABLE_TIMES = (4.0, 4.5, 4.9, 4.99)
GAMMA_TABLE_LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1)

T_START = time.perf_counter()


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T_START:7.1f}s, load {os.getloadavg()[0]:.1f}] {msg}", flush=True)


def load_average() -> list[float]:
    return [round(v, 2) for v in os.getloadavg()]


def _py(o):
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_py(v) for v in o.tolist()]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


def read_metrics(section: str, attempts: int = 6) -> tuple[dict | None, str | None]:
    """results/metrics/<section>.json, retried while another job rewrites it; (None, reason) when unusable."""
    path = METRICS / f"{section}.json"
    for _ in range(attempts):
        if not path.exists():
            return None, f"results/metrics/{section}.json not found"
        try:
            return json.loads(path.read_text()), None
        except json.JSONDecodeError:
            time.sleep(5.0)
    return None, f"results/metrics/{section}.json did not parse after {attempts} attempts"


def same_market(d: dict | None, market, section: str) -> str | None:
    """None when `d` describes the market's valuation date, else the reason it cannot be compared."""
    if d is None:
        return f"results/metrics/{section}.json unavailable"
    vd = d.get("valuation_date") or (d.get("market") or {}).get("valuation_date")
    if vd != market.valuation_date.isoformat():
        return f"results/metrics/{section}.json is on the market of {vd}, the PDE on that of {market.valuation_date.isoformat()}"
    return None


def est(value: float, stderr: float | None) -> dict:
    return {"value": value, "stderr": stderr}


def pricing_block(market, coupon_quoted: float) -> tuple[dict, object]:
    spec = BASE_SPEC.with_(coupon_rate=coupon_quoted)
    base = price_pde(market, spec, coupon_rate=coupon_quoted)
    coupon = base.coupon_for_target(TARGET_PRICE)
    load_before = load_average()
    times = []
    for _ in range(RUNTIME_REPEATS):
        t = time.perf_counter()
        price_pde(market, spec, coupon_rate=coupon_quoted)
        times.append(time.perf_counter() - t)
    load_after = load_average()
    log(f"PDE coupon {100 * coupon:.4f}%, median {np.median(times):.2f} s per price")

    def coupon_on(grid: PDEGrid) -> tuple[float, float]:
        t = time.perf_counter()
        c = price_pde(market, spec, grid=grid).coupon_for_target(TARGET_PRICE)
        return c, time.perf_counter() - t

    conv = []
    for name, g in (("coarse", COARSE_PDE), ("reference", REFERENCE_PDE), ("doubled_nx_and_steps", REFERENCE_PDE.refined(2))):
        c, rt = (coupon, None) if name == "reference" else coupon_on(g)
        conv.append({"name": name, "grid": g.to_dict(), "coupon": c, "change_bp": 1e4 * (c - coupon), "runtime_seconds": rt, "load_average_1_5_15": load_average()})
    domain = []
    for x_lo in DOMAIN_X_LO:
        g = REFERENCE_PDE.with_domain(x_lo=x_lo)
        c, _ = (coupon, None) if x_lo == REFERENCE_PDE.x_lo else coupon_on(g)
        domain.append({"x_lo": x_lo, "x_hi": g.x_hi, "nx": g.nx, "h": g.h, "coupon": c, "change_bp": 1e4 * (c - coupon)})
    g = REFERENCE_PDE.with_domain(x_hi=DOMAIN_X_HI)
    c, _ = coupon_on(g)
    domain.append({"x_lo": g.x_lo, "x_hi": g.x_hi, "nx": g.nx, "h": g.h, "coupon": c, "change_bp": 1e4 * (c - coupon)})
    edge_k = np.array(sorted(set(DOMAIN_X_LO)))
    wing_lv = {
        "x": edge_k.tolist(),
        "t_years": list(WING_LV_TIMES),
        "local_vol": [np.asarray(market.local_vol(edge_k, t), dtype=float).tolist() for t in WING_LV_TIMES],
        "cap": float(market.lv_settings.cap),
        "table_k_min": float(market.lv_settings.k_min),
        "what": "local vol as the PDE and the engine read it (table, k clamped to the table range) at the candidate lower edges x = ln(S/F), one row per time",
    }
    block = {
        "coupon": coupon,
        "coupon_definition": f"annual coupon rate that makes the PDE value {TARGET_PRICE} (affine in the coupon: (target - A) / K)",
        "legs": {"A": base.A, "K": base.K, "A_definition": "redemption leg, per unit of notional", "K_definition": "coupon annuity, present value of one unit of annual coupon rate"},
        "price_at_quoted": base.price,
        "coupon_quoted": coupon_quoted,
        "grid": REFERENCE_PDE.to_dict(),
        "grid_convergence": conv,
        "domain_check": {
            "rows": domain,
            "wing_local_vol": wing_lv,
            "reading": "same space step h, lower edge moved: the wing local vol is high far below the money (wing_local_vol: at or near the cap in the first year), so a domain cut closer to the money freezes the value where it still moves; change_bp of each row against the reference edge",
        },
        "runtime_seconds": {
            "median": float(np.median(times)),
            "min": float(np.min(times)),
            "max": float(np.max(times)),
            "repeats": RUNTIME_REPEATS,
            "what": "one price_pde call (both legs) on the reference grid, market loaded and local-vol table built",
            "load_average_1_5_15_before": load_before,
            "load_average_1_5_15_after": load_after,
            "cpu_count": os.cpu_count(),
        },
    }
    return block, base


def headline_block(coupon_pde: float, pricing: dict | None, reason: str | None) -> dict:
    if reason is not None:
        return {"value": None, "stderr": None, "z": None, "reason": reason}
    c, se = pricing.get("coupon_solved"), pricing.get("coupon_solved_stderr")
    if c is None or not se:
        return {"value": None, "stderr": None, "z": None, "reason": "pricing.json has no coupon_solved with a standard error"}
    diff = 1e4 * (c - coupon_pde)
    return {
        "value": diff,
        "stderr": 1e4 * se,
        "z": diff / (1e4 * se),
        "within_2se": bool(abs(diff) <= 2e4 * se),
        "mc_coupon_solved": c,
        "mc_coupon_solved_stderr": se,
        "mc_settings": pricing.get("mc"),
        "pde_coupon": coupon_pde,
        "source": "results/metrics/pricing.json: coupon_solved, coupon_solved_stderr",
        "definition": "Monte Carlo headline coupon minus PDE coupon, bp; standard error of the Monte Carlo alone (the PDE has no sampling error)",
    }


def timestep_block(market, coupon_pde: float, pricing: dict | None, pricing_reason: str | None, validation: dict | None, validation_reason: str | None) -> dict:
    mc_p = (pricing or {}).get("mc") or {}
    n_paths = int(mc_p.get("n_paths", 4_000_000))
    seed = int(mc_p.get("seed", REFERENCE_MC["seed"]))
    spec = BASE_SPEC
    obs = spec.obs_times()
    df = np.asarray(market.df(obs), dtype=float)
    fit = {}
    if validation_reason is None:
        try:
            cf = validation["timestep_convergence"]["dt_extrapolation"]["coupon"]
            fit = {int(s): (b, se) for s, b, se in zip(cf["steps_per_year"], cf["bias_at_grid"], cf["bias_at_grid_stderr"])}
        except (KeyError, TypeError):
            validation_reason = "validation.json has no timestep_convergence.dt_extrapolation.coupon"
    rows = []
    for steps in TIMESTEP_STEPS:
        la = load_average()
        t = time.perf_counter()
        perf = simulate_local_vol(market.local_vol, market.fwd, market.spot, obs, n_paths, steps_per_year=steps, seed=seed, antithetic=True)
        out = price_note(perf, spec, df, antithetic=True, target_price=TARGET_PRICE)
        rt = time.perf_counter() - t
        del perf
        bias, se = 1e4 * (out["coupon"] - coupon_pde), 1e4 * out["coupon_stderr"]
        b_fit = fit.get(steps)
        rows.append(
            {
                "steps_per_year": steps,
                "coupon_mc": out["coupon"],
                "stderr": out["coupon_stderr"],
                "bias_vs_pde_bp": bias,
                "bias_stderr_bp": se,
                "z": bias / se,
                "validation_fit_bias_bp": None if b_fit is None else 1e4 * b_fit[0],
                "validation_fit_bias_stderr_bp": None if b_fit is None else 1e4 * b_fit[1],
                "runtime_seconds": rt,
                "load_average_1_5_15": la,
            }
        )
        log(f"time-step table: {steps} steps, coupon {100 * out['coupon']:.4f}% (SE {1e4 * out['coupon_stderr']:.2f} bp), minus PDE {bias:+.2f} bp, {rt:.1f} s")
    checks = {}
    if pricing_reason is None:
        r252 = next(r for r in rows if r["steps_per_year"] == 252)
        checks["row_252_minus_pricing_coupon_solved"] = r252["coupon_mc"] - pricing["coupon_solved"] if mc_p.get("steps_per_year") == 252 else None
        tc = (pricing.get("timestep_check") or {}).get("coupon_solved_check") or {}
        r_chk = next((r for r in rows if r["steps_per_year"] == (pricing.get("timestep_check") or {}).get("check_steps_per_year")), None)
        checks["row_check_grid_minus_pricing_timestep_check"] = None if (r_chk is None or tc.get("value") is None) else r_chk["coupon_mc"] - tc["value"]
    else:
        checks["reason"] = pricing_reason
    by = {r["steps_per_year"]: r for r in rows}
    reading = (
        f"Same seed, path count and batch size as the headline (pricing.json mc: {n_paths:,} antithetic paths, seed {seed}); only the Euler grid changes, "
        "so the 252-step row is the headline's own paths and the other rows draw the same random stream over another time grid (other Brownian paths). "
        f"Coupon minus PDE: {by[252]['bias_vs_pde_bp']:+.2f} bp at 252 steps per year (SE {by[252]['bias_stderr_bp']:.2f}), "
        f"{by[52]['bias_vs_pde_bp']:+.2f} bp at 52 (SE {by[52]['bias_stderr_bp']:.2f}), {by[12]['bias_vs_pde_bp']:+.2f} bp at 12 (SE {by[12]['bias_stderr_bp']:.2f})"
        + (
            f"; the dt fit of validation.json predicts {by[52]['validation_fit_bias_bp']:+.2f} bp at 52 and {by[252]['validation_fit_bias_bp']:+.2f} bp at 252 (a fit on independent seeds, no reference)"
            if by[52]["validation_fit_bias_bp"] is not None and by[252]["validation_fit_bias_bp"] is not None
            else ""
        )
        + ". Each z is against the deterministic PDE with the row's own Monte Carlo standard error; differences between rows are not paired and carry no standard error here."
    )
    return {
        "rows": rows,
        "n_paths": n_paths,
        "seed": seed,
        "antithetic": True,
        "batch_size": "engine default (autocall.mc.DEFAULT_BATCH_SIZE), as the headline",
        "pde_coupon": coupon_pde,
        "definition": "coupon solved by local-vol Monte Carlo (log-Euler) at the given steps per year minus the PDE coupon (reference grid), bp; z = bias / Monte Carlo SE; no fit",
        "headline_reproduction": checks,
        "validation_fit_source": "results/metrics/validation.json: timestep_convergence.dt_extrapolation.coupon.bias_at_grid" if validation_reason is None else validation_reason,
        "reading": reading,
    }


def t_min_label(t_min: float) -> str:
    """Label of a t_min in years: the T_MIN_STUDY label, else '1/n' when 1/t_min is an integer n, else 6 significant digits."""
    for label, t in T_MIN_STUDY:
        if abs(t - t_min) < 1e-12:
            return label
    n = 1.0 / t_min
    return f"1/{round(n)}" if abs(n - round(n)) <= 1e-9 * n else f"{t_min:.6g}"


def current_t_min_label(market) -> str:
    return t_min_label(float(market.lv_settings.t_min))


def lv_variant(market, t_min: float | None = None, cap: float | None = None, exact: bool = False):
    """Local vol of the market's surface with other settings; the table (as the engine uses it) unless exact."""
    st = market.lv_settings
    changes = {}
    if t_min is not None:
        changes["t_min"] = t_min
    if cap is not None:
        changes["cap"] = cap
    lv = LocalVol(market.surface, replace(st, **changes))
    if exact:
        return lv, lv.exact
    lv.tabulate()
    return lv, lv


def european_reference_value(market, T: float, kind: str, strike: float) -> float:
    ref = european_references(market, T, [strike])
    return float({"call": ref.call, "put": ref.put, "digital_call": ref.digital_call, "digital_put": ref.digital_put}[kind][0])


def vanilla_rows(market, lv) -> list[dict]:
    rows = []
    for T in VANILLA_MATURITIES:
        F = float(market.fwd(T)) / market.spot
        K_van = np.asarray(MONEYNESS) * F
        ref = european_references(market, T, K_van)
        dref = european_references(market, T, [DIGITAL_CALL_STRIKE, DIGITAL_PUT_STRIKE])
        payoffs = [("call", float(K)) for K in K_van] + [("put", float(K)) for K in K_van] + [("digital_call", DIGITAL_CALL_STRIKE), ("digital_put", DIGITAL_PUT_STRIKE)]
        v = price_european(market, T, payoffs, local_vol=lv)
        refs = list(ref.call) + list(ref.put) + [dref.digital_call[0], dref.digital_put[1]]
        ks = list(ref.k) + list(ref.k) + [dref.k[0], dref.k[1]]
        sigma_atm = float(market.surface.implied_vol(np.array([0.0]), T)[0])
        band = N_SD_INSIDE * sigma_atm * np.sqrt(T)
        for (kind, K), pde, r, k in zip(payoffs, v, refs, ks):
            rows.append(
                {
                    "T": T,
                    "kind": kind,
                    "moneyness": float(K / F),
                    "strike": float(K),
                    "pde": float(pde),
                    "surface": float(r),
                    "pde_minus_surface_bp": 1e4 * float(pde - r),
                    "inside_2sd": bool(abs(k) <= band),
                }
            )
    return rows


def summarize_vanilla(rows: list[dict]) -> dict:
    err = np.array([abs(r["pde_minus_surface_bp"]) for r in rows])
    inside = np.array([r["inside_2sd"] for r in rows])
    worst = rows[int(err.argmax())]
    return {
        "n_rows": len(rows),
        "max_abs_bp": float(err.max()),
        "worst_row": {k: worst[k] for k in ("T", "kind", "moneyness", "pde_minus_surface_bp")},
        "max_abs_inside_2sd_bp": float(err[inside].max()) if inside.any() else None,
        "n_inside_2sd": int(inside.sum()),
        "rows": rows,
    }


def attribution_block(market) -> dict:
    """Short-dated repricing error of the PDE by local-vol variant: table vs exact, t_min, cap."""
    T = ATTRIBUTION_T
    F = float(market.fwd(T)) / market.spot
    instruments = [("call", 1.0), ("call", 0.8), ("put", 0.8), ("put", 1.1)]
    payoffs = [(kind, m * F) for kind, m in instruments] + [("digital_call", DIGITAL_CALL_STRIKE)]
    refs = [european_reference_value(market, T, kind, K) for kind, K in payoffs]
    cur = current_t_min_label(market)
    variants = (
        (f"table, t_min {cur} (as used)", {}, False),
        (f"exact, t_min {cur}", {}, True),
        ("exact, t_min 1/365", {"t_min": CANDIDATE_T_MIN}, True),
        ("table, t_min 1/365", {"t_min": CANDIDATE_T_MIN}, False),
        ("exact, t_min 1/365, cap 5", {"t_min": CANDIDATE_T_MIN, "cap": 5.0}, True),
    )
    out = []
    for name, kw, exact in variants:
        lv = market.local_vol if (not kw and not exact) else lv_variant(market, exact=exact, **kw)[1]
        v = price_european(market, T, payoffs, local_vol=lv)
        out.append(
            {
                "local_vol": name,
                "rows": [
                    {"kind": kind, "moneyness": float(K / F), "pde_minus_surface_bp": 1e4 * float(p - r)}
                    for (kind, K), p, r in zip(payoffs, v, refs)
                ],
            }
        )
    return {"T": T, "variants": out}


def validation_failures_block(market, validation: dict | None, reason: str | None, lvs: dict) -> dict:
    """PDE error on the instruments that fail in validation.json (inside the 2 sd band), next to the Monte Carlo error."""
    if reason is not None:
        return {"rows": None, "reason": reason}
    rows = []
    for block in ("vanilla_repricing", "vanilla_repricing_252", "vanilla_repricing_1008"):
        b = validation.get(block) or {}
        for f in b.get("failed_inside_2sd") or []:
            if f.get("kind") not in ("call", "put", "digital_call", "digital_put"):
                continue
            rows.append({"validation_block": block, "mc_steps_per_year": b.get("steps_per_year"), "T": float(f["T"]), "kind": f["kind"], "moneyness": float(f["moneyness"]), "mc_error_bp": f.get("error_bp"), "mc_z": f.get("z")})
    cache: dict = {}
    for r in rows:
        T = r["T"]
        F = float(market.fwd(T)) / market.spot
        K = r["moneyness"] * F
        ref = european_reference_value(market, T, r["kind"], K)
        for name, lv in lvs.items():
            key = (name, T, r["kind"], round(K, 12))
            if key not in cache:
                cache[key] = float(price_european(market, T, [(r["kind"], K)], local_vol=lv)[0])
            r[f"pde_error_bp_{name}"] = 1e4 * (cache[key] - ref)
    return {
        "rows": rows,
        "source": "results/metrics/validation.json: <block>.failed_inside_2sd (Monte Carlo error and z as published there)",
        "reading": f"where the PDE error at t_min {current_t_min_label(market)} is close to the Monte Carlo error, the failure comes from the continuous-time local vol as specified (t_min freeze, table), not from the Euler discretisation; the 1/365 column shows what moving t_min does to it",
    }


def binding_4sd(lv: LocalVol) -> dict:
    """Floor and cap binding on the table grid points inside 4 sd of ln(S/F) (the region of calibration.json)."""
    st = lv.settings
    KK, TT = np.meshgrid(st.k_grid(), st.t_grid())
    v_atm = lv.surface.implied_vol(0.0, np.maximum(TT, st.t_min)) ** 2
    likely = np.abs(KK + 0.5 * v_atm * TT) <= 4.0 * np.sqrt(v_atm * np.maximum(TT, st.t_min))
    return lv.binding(KK[likely], TT[likely])


def t_min_block(market, vanilla_by_variant: dict, calibration: dict | None) -> dict:
    current = float(market.lv_settings.t_min)
    study = T_MIN_STUDY
    if not any(abs(t - current) < 1e-12 for _, t in study):  # a current setting outside the study is studied too (decreasing t_min)
        study = tuple(sorted((*study, (t_min_label(current), current)), key=lambda lt: -lt[1]))
    rows = []
    for label, t_min in study:
        t = time.perf_counter()
        lv, _ = lv_variant(market, t_min=t_min)
        c = price_pde(market, BASE_SPEC, local_vol=lv).coupon_for_target(TARGET_PRICE)
        rows.append(
            {
                "t_min_label": label,
                "t_min": t_min,
                "is_current": bool(abs(t_min - current) < 1e-12),
                "coupon": c,
                "floor_cap_binding_4sd": binding_4sd(lv),
                "tabulation_error_4sd": tabulation_error(lv, region="likely"),
                "runtime_seconds": time.perf_counter() - t,
            }
        )
        log(f"t_min {label}: coupon {100 * c:.4f}%")
    cur = next(r for r in rows if r["is_current"])
    for r in rows:
        r["coupon_change_bp"] = 1e4 * (r["coupon"] - cur["coupon"])
    cand = next(r for r in rows if abs(r["t_min"] - CANDIDATE_T_MIN) < 1e-12)
    van = vanilla_by_variant["t_min_1_365"]["max_abs_bp"]
    van_inside = vanilla_by_variant["t_min_1_365"]["max_abs_inside_2sd_bp"]
    # diagnostic, outside the gate: the same candidate with a finer table step in t (the current step is longer than t_min)
    diag = []
    for label, dt in (("current dt", float(market.lv_settings.dt)),) + tuple((f"1/{n}", 1.0 / n) for n in DIAG_TABLE_STEPS):
        t = time.perf_counter()
        lv = LocalVol(market.surface, replace(market.lv_settings, t_min=CANDIDATE_T_MIN, dt=dt))
        lv.tabulate()
        van_d = summarize_vanilla(vanilla_rows(market, lv))
        diag.append(
            {
                "table_dt_label": label,
                "table_dt": dt,
                "table_megabytes": lv.table.values.nbytes / 1e6,
                "coupon": price_pde(market, BASE_SPEC, local_vol=lv).coupon_for_target(TARGET_PRICE),
                "tabulation_error_4sd_vol_points": tabulation_error(lv, region="likely")["max_abs_error_vol_points"],
                "vanilla_max_abs_bp": van_d["max_abs_bp"],
                "vanilla_max_abs_inside_2sd_bp": van_d["max_abs_inside_2sd_bp"],
                "runtime_seconds": time.perf_counter() - t,
            }
        )
    for r in diag:
        r["coupon_change_bp_vs_current_t_min"] = 1e4 * (r["coupon"] - cur["coupon"])
    b_cur, b_new = cur["floor_cap_binding_4sd"], cand["floor_cap_binding_4sd"]
    tab_cur, tab_new = cur["tabulation_error_4sd"]["max_abs_error_vol_points"], cand["tabulation_error_4sd"]["max_abs_error_vol_points"]
    criteria = [
        {
            "name": "vanilla_repricing",
            "text": f"max |PDE - surface| over the vanilla grid (T {VANILLA_MATURITIES[0]} to {VANILLA_MATURITIES[-1]} years, K/F {MONEYNESS[0]} to {MONEYNESS[-1]}, calls, puts, digitals at {DIGITAL_PUT_STRIKE:.0%} and {DIGITAL_CALL_STRIKE:.0%}) <= {VANILLA_MAX_ABS_BP} bp at t_min 1/365",
            "value_bp": van,
            "worst_row": vanilla_by_variant["t_min_1_365"]["worst_row"],
            "value_inside_2sd_bp": van_inside,
            "threshold_bp": VANILLA_MAX_ABS_BP,
            "met": bool(van <= VANILLA_MAX_ABS_BP),
        },
        {
            "name": "no_new_binding",
            "text": "no new floor or cap binding in the 4-sd region of the local-vol table (n_floor and n_cap at 1/365 not above those at the current t_min)",
            "value": {"n_floor": b_new["n_floor"], "n_cap": b_new["n_cap"]},
            "current": {"n_floor": b_cur["n_floor"], "n_cap": b_cur["n_cap"]},
            "met": bool(b_new["n_floor"] <= b_cur["n_floor"] and b_new["n_cap"] <= b_cur["n_cap"]),
        },
        {
            "name": "tabulation_error",
            "text": "max table-minus-exact local vol in the 4-sd region at 1/365 not worse than at the current t_min (vol points)",
            "value_vol_points": tab_new,
            "current_vol_points": tab_cur,
            "met": bool(tab_new <= tab_cur),
        },
    ]
    calib_check = None
    if calibration is not None:
        try:
            lv_cal = calibration["local_vol"]
            calib_check = {
                "tabulation_error_4sd_vol_points": lv_cal["tabulation_error"]["likely_4sd"]["max_abs_error_vol_points"],
                "matches_recomputed_current": bool(abs(lv_cal["tabulation_error"]["likely_4sd"]["max_abs_error_vol_points"] - tab_cur) < 1e-12),
                "binding_n_cap_4sd": lv_cal["floor_cap_binding"]["likely_region_4sd"]["n_cap"],
                "binding_n_floor_4sd": lv_cal["floor_cap_binding"]["likely_region_4sd"]["n_floor"],
            }
        except (KeyError, TypeError):
            calib_check = None
    recommend = all(c["met"] for c in criteria)
    return {
        "current_t_min": current,
        "rows": rows,
        "recommend_t_min_1_365": recommend,
        "criteria": criteria,
        "calibration_json_today": calib_check,
        "diagnostic_table_step_at_t_min_1_365": {
            "rows": diag,
            "reading": f"not part of the gate: t_min 1/365 with the local-vol table step in t refined (LocalVolSettings.dt; the current step 1/{1.0 / float(market.lv_settings.dt):.0f} year is longer than 1/365, so the table interpolates linearly across the fast short-dated change of the local vol)",
        },
        "scope": "measurement and gate only: the local-vol settings in data/processed are unchanged; variants are built in memory with LocalVol(market.surface, replace(market.lv_settings, t_min=...)) and tabulated as the engine uses them",
        "reading": (
            (
                f"Moving t_min from {cur['t_min_label']} to 1/365 changes the PDE coupon by {cand['coupon_change_bp']:+.2f} bp; "
                f"the vanilla grid error goes from {vanilla_by_variant[CURRENT_VANILLA_KEY]['max_abs_bp']:.2f} bp to {van:.2f} bp (max abs); "
                if cand is not cur
                else f"t_min is already 1/365, the candidate: the coupon change is zero by construction and the vanilla grid error is {van:.2f} bp (max abs); "
            )
            + f"recommendation {'met' if recommend else 'not met'}"
            + ("" if recommend else " (failed: " + ", ".join(c["name"] for c in criteria if not c["met"]) + ")")
        ),
    }


RISK_KEYS = {
    "delta": ("delta_per_1pct_spot", "delta"),
    "gamma": ("gamma_per_1pct_spot_squared", "gamma"),
    "vega": ("vega_per_vol_point", "vega"),
    "rho": ("rho_per_10bp", "rho_sticky_moneyness"),
    "dividend": ("dividend_per_10bp", "dividend_sticky_moneyness"),
}
UNITS = {
    "delta": "per +1% of spot, barriers at the original fixing (sticky strike)",
    "gamma": "per (1% of spot)^2: change of the per-1% delta for a +1% spot move",
    "vega": "per +1 vol point parallel shift of the quoted implied vols, surface refitted",
    "rho": "per +10 bp of continuously compounded zero rate, smile follows the forward (sticky moneyness)",
    "dividend": "per +10 bp of continuous dividend yield, sticky moneyness",
}


def mc_1008_block(market, spec, pde_note: dict) -> dict:
    obs = spec.obs_times()
    df = np.asarray(market.df(obs), dtype=float)
    vals, la, t = {}, load_average(), time.perf_counter()
    for y0 in (0.99, 1.0, 1.01):
        perf = simulate_local_vol(
            market.local_vol, market.fwd, market.spot, obs, MC_1008["n_paths"], steps_per_year=MC_1008["steps_per_year"], seed=MC_1008["seed"], antithetic=True, y0=y0
        )
        vals[y0] = path_values(perf, spec, df)
        del perf
    rt = time.perf_counter() - t
    d, d_se = mc_estimate((vals[1.01] - vals[0.99]) / 2.0, True)
    g, g_se = mc_estimate(vals[1.01] - 2.0 * vals[1.0] + vals[0.99], True)
    p, p_se = mc_estimate(vals[1.0], True)
    bank_d, bank_d_se = float(bank_exposure(d)), NOTIONAL * d_se
    bank_g, bank_g_se = float(bank_exposure(g)), NOTIONAL * g_se
    pde_d, pde_g = float(bank_exposure(pde_note["delta_per_1pct_spot"])), float(bank_exposure(pde_note["gamma_per_1pct_spot_squared"]))
    log(f"1,008-step MC delta {bank_d:,.0f} EUR (SE {bank_d_se:,.0f}) vs PDE {pde_d:,.0f}; {rt:.0f} s")
    return {
        "mc": {**MC_1008, "batch_size": "engine default"},
        "mc_bank_eur_per_10m": bank_d,
        "mc_bank_stderr_eur_per_10m": bank_d_se,
        "pde_bank_eur_per_10m": pde_d,
        "mc_minus_pde_bank_eur_per_10m": bank_d - pde_d,
        "z": (bank_d - pde_d) / bank_d_se,
        "within_2se": bool(abs(bank_d - pde_d) <= 2.0 * bank_d_se),
        "gamma": {
            "mc_bank_eur_per_10m": bank_g,
            "mc_bank_stderr_eur_per_10m": bank_g_se,
            "pde_bank_eur_per_10m": pde_g,
            "z": (bank_g - pde_g) / bank_g_se,
        },
        "price": est(p, p_se),
        "runtime_seconds": rt,
        "load_average_1_5_15_before": la,
        "load_average_1_5_15_after": load_average(),
        "method": "central differences y0 = 1 +/- 0.01 on common random numbers (same seed, n_paths, batch size), standard errors from paired antithetic averages; run once by this script",
    }


def greeks_block(market, coupon: float, base, risk: dict | None, risk_reason: str | None) -> tuple[dict, dict]:
    spec = BASE_SPEC.with_(coupon_rate=coupon)
    t = time.perf_counter()
    la = load_average()
    g = greeks_pde(market, spec, coupon, base=base)
    log(f"PDE Greeks in {time.perf_counter() - t:.1f} s (vega refits {g['timings_seconds']['vega']:.1f} s)")
    if risk_reason is None:
        rc = risk.get("coupon")
        rc = rc.get("value") if isinstance(rc, dict) else rc
        if not isinstance(rc, (int, float)) or not np.isfinite(rc):
            risk_reason = "risk.json has no coupon value: its exposures cannot be matched to the PDE coupon"
        elif abs(float(rc) - coupon) > 1e-12:
            risk_reason = f"risk.json is at coupon {rc}, the PDE Greeks at {coupon}"
    exp_mc = (risk or {}).get("exposures_inception") or {}
    exposures = {}
    for name, (note_key, risk_key) in RISK_KEYS.items():
        note = float(g[note_key])
        bank = float(bank_exposure(note))
        row = {"note_per_unit_notional": note, "bank_eur_per_10m": bank, "unit": UNITS[name]}
        m = exp_mc.get(risk_key) if risk_reason is None else None
        if m is not None and m.get("bank_stderr_eur_per_10m"):
            diff = m["bank_eur_per_10m"] - bank
            row["mc_252"] = {
                "bank_eur_per_10m": m["bank_eur_per_10m"],
                "bank_stderr_eur_per_10m": m["bank_stderr_eur_per_10m"],
                "mc_minus_pde_bank_eur_per_10m": diff,
                "z": diff / m["bank_stderr_eur_per_10m"],
                "source": f"results/metrics/risk.json: exposures_inception.{risk_key}",
            }
        else:
            row["mc_252"] = {"bank_eur_per_10m": None, "reason": risk_reason or f"risk.json has no exposures_inception.{risk_key}"}
        exposures[name] = row
    hedge = fesx_contracts(exposures["delta"]["bank_eur_per_10m"], float(market.spot))
    mc_hedge = ((risk or {}).get("hedges_per_10m") or {}).get("delta") if risk_reason is None else None
    hedges = {
        "fesx_contracts": hedge["contracts"],
        "bank_delta_eur_per_index_point": hedge["bank_delta_eur_per_index_point"],
        "instrument": "FESX EURO STOXX 50 index future, EUR 10 per index point, assumed to move one for one with the spot",
        "mc_252_contracts": None if mc_hedge is None else mc_hedge.get("contracts"),
        "mc_252_contracts_stderr": None if mc_hedge is None else mc_hedge.get("contracts_stderr"),
        "mc_minus_pde_contracts": None if mc_hedge is None else mc_hedge["contracts"] - hedge["contracts"],
        "z": None if mc_hedge is None or not mc_hedge.get("contracts_stderr") else (mc_hedge["contracts"] - hedge["contracts"]) / mc_hedge["contracts_stderr"],
        "mc_source": "results/metrics/risk.json: hedges_per_10m.delta" if mc_hedge is not None else (risk_reason or "risk.json has no hedges_per_10m.delta"),
    }
    prof = spot_profile(base, PROFILE_LEVELS, coupon)
    levels = np.asarray(prof["spot_levels"])
    bank_delta = bank_exposure(prof["delta"])
    profiles = {
        "spot_levels": prof["spot_levels"],
        "price": prof["price"],
        "bank_delta_eur_per_1pct": bank_delta.tolist(),
        "bank_gamma_eur_per_1pct_squared": bank_exposure(prof["gamma"]).tolist(),
        "fesx_contracts_to_hedge": [fesx_contracts(float(b), float(market.spot) * float(y))["contracts"] for b, y in zip(bank_delta, levels)],
        "definition": "at spot level y (fraction of the initial fixing, barriers unchanged), delta per +1% of the current level and gamma per (1% of the current level)^2, from the one inception solve (no Monte Carlo noise)",
    }
    block = {
        "coupon_rate": coupon,
        "coupon_source": "results/metrics/pricing.json: coupon_quoted",
        "sign_convention": "bank exposure = -(note sensitivity) x EUR 10m; positive = the bank gains when the risk factor rises (risk.json)",
        "notional_eur": NOTIONAL,
        "bumps": dict(PDE_BUMPS),
        "price": g["price"],
        "exposures": exposures,
        "hedges_per_10m_pde": hedges,
        "profiles": profiles,
        "timings_seconds": {**g["timings_seconds"], "total": time.perf_counter() - t, "load_average_1_5_15_before": la, "load_average_1_5_15_after": load_average()},
        "mc_comparison_note": "risk.json exposures come from 400,000 paths at 252 Euler steps per year: their difference to the PDE mixes Monte Carlo noise (the z) and the time-step bias of the Euler scheme; delta_vs_mc_1008 repeats the delta with four times finer steps",
    }
    return block, g


def gamma_map(market, coupon: float) -> tuple[dict, np.ndarray]:
    spec = BASE_SPEC.with_(coupon_rate=coupon)
    res = price_pde(market, spec, coupon_rate=coupon, store_times=GAMMA_TIMES)
    h = PDE_BUMPS["spot"]
    gam = np.empty((len(GAMMA_TIMES), GAMMA_LEVELS.size))
    for a, s in enumerate(GAMMA_TIMES):
        g = res.grids[s]
        v = {}
        for f in (1.0 + h, 1.0, 1.0 - h):
            A, K = g.legs_at(GAMMA_LEVELS * f, GAMMA_MEMORY_STATE)
            v[f] = (A + coupon * K) / g.discount_factor
        gam[a] = bank_exposure(v[1.0 + h] - 2.0 * v[1.0] + v[1.0 - h])
    idx_t = [GAMMA_TIMES.index(t) for t in GAMMA_TABLE_TIMES]
    idx_l = [int(np.argmin(np.abs(GAMMA_LEVELS - lv))) for lv in GAMMA_TABLE_LEVELS]
    table = {f"{t:g}": {f"{lv:g}": float(gam[a, b]) for lv, b in zip(GAMMA_TABLE_LEVELS, idx_l)} for t, a in zip(GAMMA_TABLE_TIMES, idx_t)}
    block = {
        "times_years_from_strike": [GAMMA_TIMES[0], GAMMA_TIMES[-1], len(GAMMA_TIMES)],
        "spot_levels": [float(GAMMA_LEVELS[0]), float(GAMMA_LEVELS[-1]), int(GAMMA_LEVELS.size)],
        "memory_state": GAMMA_MEMORY_STATE,
        "coupon_rate": coupon,
        "unit": "bank EUR per (1% of the current spot level)^2 per EUR 10m, value in money of that date (alive note, coupon of year 4 paid: no missed period)",
        "table_bank_gamma": table,
        "max_abs_bank_gamma": float(np.abs(gam).max()),
        "figure": "results/figures/pde_gamma_map.png",
    }
    return block, gam


def fig_timestep(block: dict, coupon_pde: float) -> None:
    rows = block["rows"]
    x = np.array([r["steps_per_year"] for r in rows], dtype=float)
    y = 100 * np.array([r["coupon_mc"] for r in rows])
    se = 100 * np.array([r["stderr"] for r in rows])
    fig, ax = plt.subplots(figsize=ONE_COL)
    # drawn over the steps range (not axhline) so that label_lines can place its label
    ax.plot(x, np.full(x.size, 100 * coupon_pde), color=INK, label=f"PDE {100 * coupon_pde:.3f}%")
    ax.errorbar(x, y, yerr=2.0 * se, color=INDIGO, marker="o", elinewidth=0.6, label="Monte Carlo")
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(v)}" for v in x])
    ax.minorticks_off()
    ax.set_xlabel("Euler steps per year")
    ax.set_ylabel("Coupon (% p.a.)")
    label_lines(ax, at={f"PDE {100 * coupon_pde:.3f}%": float(x[len(x) // 2])}, fontsize=7)
    ax.annotate("Monte Carlo", (x[0], y[0]), xytext=(5, 1), textcoords="offset points", color=INDIGO, ha="left", va="bottom", fontsize=7)
    save(fig, "pde_vs_mc_timestep.png")


def _thousands(v, _pos=None) -> str:
    return f"{v:,.0f}".replace("-", "\u2212")


def fig_gamma_map(gam: np.ndarray, coupon: float) -> None:
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    vmax = float(np.abs(gam).max())
    norm = SymLogNorm(linthresh=1e3, linscale=0.6, vmin=-vmax, vmax=vmax, base=10)
    t = np.asarray(GAMMA_TIMES)
    # reversed so that short gamma, where the bank loses on large moves, takes the wine end
    im = ax.pcolormesh(t, 100 * GAMMA_LEVELS, gam.T, cmap=plt.get_cmap(CMAP_DIV).reversed(), norm=norm, shading="nearest", rasterized=True)
    for lvl, text in ((0.6, "protection barrier 60%"), (0.8, "coupon barrier 80%")):
        ax.axhline(100 * lvl, color=INK, lw=0.6, ls="--")
        ax.text(t[0] + 0.01, 100 * lvl + 0.8, text, fontsize=7, color=INK, va="bottom")
    ax.set_xlabel("Time from strike date (years)")
    ax.set_ylabel("Spot (% of initial)")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax)
    decades = [10.0**e for e in range(3, int(np.floor(np.log10(max(vmax, 1e3)))) + 1)]
    cb.set_ticks([-d for d in reversed(decades)] + [0.0] + decades)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(_thousands))
    cb.ax.minorticks_off()
    cb.set_label("Bank gamma, EUR per $(1\\%)^2$\nper EUR 10m notional")
    save(fig, "pde_gamma_map.png")


def main() -> None:
    market = load_market()
    _ = market.local_vol_model  # build the table once
    log(f"market {market.valuation_date}, spot {market.spot}")
    pricing, pricing_reason = read_metrics("pricing")
    pricing_reason = pricing_reason or same_market(pricing, market, "pricing")
    risk, risk_reason = read_metrics("risk")
    risk_reason = risk_reason or same_market(risk, market, "risk")
    validation, validation_reason = read_metrics("validation")
    validation_reason = validation_reason or same_market(validation, market, "validation")
    calibration, calibration_reason = read_metrics("calibration")
    calibration_reason = calibration_reason or same_market(calibration, market, "calibration")
    if pricing_reason is None and pricing.get("coupon_quoted") is not None:
        coupon_quoted = float(pricing["coupon_quoted"])
    else:
        raise SystemExit(f"error: no quoted coupon to price the Greeks at ({pricing_reason or 'pricing.json has no coupon_quoted'}); run scripts/run_pricing.py first")

    pricing_b, base_q = pricing_block(market, coupon_quoted)
    coupon_pde = pricing_b["coupon"]
    headline = headline_block(coupon_pde, pricing, pricing_reason)
    log(f"MC headline minus PDE: {headline['value']:+.2f} bp (SE {headline['stderr']:.2f})" if headline["value"] is not None else headline["reason"])

    timestep = timestep_block(market, coupon_pde, pricing, pricing_reason, validation, validation_reason)

    lv365 = lv_variant(market, t_min=CANDIDATE_T_MIN)[1]
    vanilla = {
        CURRENT_VANILLA_KEY: {"local_vol": "the market's table as the engine uses it (t_min = current setting)", "t_min": float(market.lv_settings.t_min), **summarize_vanilla(vanilla_rows(market, market.local_vol))},
        "t_min_1_365": {"local_vol": "table with t_min 1/365, other settings unchanged", "t_min": CANDIDATE_T_MIN, **summarize_vanilla(vanilla_rows(market, lv365))},
    }
    log(f"vanilla max |PDE - surface|: {vanilla[CURRENT_VANILLA_KEY]['max_abs_bp']:.2f} bp at the current t_min ({current_t_min_label(market)}), {vanilla['t_min_1_365']['max_abs_bp']:.2f} bp at 1/365")
    vanilla_block = {
        **vanilla,
        "definition": "PDE (reference grid) minus Black-76 on the fitted surface, bp of spot; digitals skew-corrected (autocall.analysis.validation.european_references); inside_2sd: |ln(K/F)| <= 2 sigma_ATM sqrt(T)",
        "maturities": list(VANILLA_MATURITIES),
        "moneyness": list(MONEYNESS),
        "digital_strikes": {"call": DIGITAL_CALL_STRIKE, "put": DIGITAL_PUT_STRIKE},
        "attribution": attribution_block(market),
        "validation_failures": validation_failures_block(market, validation, validation_reason, {CURRENT_VANILLA_KEY: market.local_vol, "t_min_1_365": lv365}),
    }
    study = t_min_block(market, vanilla, calibration if calibration_reason is None else None)

    greeks, g_note = greeks_block(market, coupon_quoted, base_q, risk, risk_reason)
    greeks["delta_vs_mc_1008"] = mc_1008_block(market, BASE_SPEC.with_(coupon_rate=coupon_quoted), g_note)
    gmap, gam = gamma_map(market, coupon_quoted)
    greeks["gamma_map"] = gmap

    fig_timestep(timestep, coupon_pde)
    fig_gamma_map(gam, coupon_quoted)

    metrics = {
        "valuation_date": market.valuation_date.isoformat(),
        "spot": float(market.spot),
        "generated_by": "scripts/run_pde.py",
        "settings": {
            "pde_grid": REFERENCE_PDE.to_dict(),
            "scheme": "x = ln(S/F(t)), V_t + 0.5 sigma_LV^2 (V_xx - V_x) = 0 between observations, theta = 1/2 (Crank-Nicolson) with 4 implicit Euler half steps after each observation (Rannacher), local vol at mid-step, cell-averaged indicators and payoff, boundary rows frozen, memory states as right-hand sides of one banded solve",
            "local_vol": market.lv_settings.to_dict(),
            "spec": {k: getattr(BASE_SPEC, k) for k in ("maturity_years", "obs_per_year", "autocall_trigger", "trigger_step_down", "first_call_obs", "coupon_barrier", "memory", "protection_barrier")},
            "target_price": TARGET_PRICE,
            "timestep_mc": {"steps_per_year": list(TIMESTEP_STEPS), "n_paths": timestep["n_paths"], "seed": timestep["seed"], "antithetic": True},
            "mc_1008": dict(MC_1008),
            "bumps": dict(PDE_BUMPS),
            "sources": {
                "pricing": pricing_reason or "results/metrics/pricing.json",
                "risk": risk_reason or "results/metrics/risk.json",
                "validation": validation_reason or "results/metrics/validation.json",
                "calibration": calibration_reason or "results/metrics/calibration.json",
            },
        },
        "assumptions": [
            f"Same model as the Monte Carlo: Dupire local vol of the fitted surface of {market.valuation_date.isoformat()}, tabulated (LocalVolTable) exactly as the engine reads it, parity-implied discount and forward curves, issuer funding spread 0.",
            f"The PDE is solved in x = ln(S/F(t)) on [{REFERENCE_PDE.x_lo}, {REFERENCE_PDE.x_hi}] with frozen boundary rows; the truncation and the grid error are measured (pricing.grid_convergence, pricing.domain_check), not assumed.",
            "PDE numbers carry no standard error: their error is the grid's; every Monte Carlo number next to them carries its own standard error, and differences use the Monte Carlo standard error only.",
            "The Monte Carlo headline (pricing.json coupon_solved) stays the published coupon; the PDE cross-checks it.",
            "Greeks: central finite differences with the bump sizes of autocall.analysis.pricer.DEFAULT_BUMPS; delta and gamma from one solve at spot ratios 1 +/- 0.01 (sticky strike, cubic interpolation in x); vega through MarketSnapshot.bumped (parallel shift of the quoted implied vols, surface refitted); rho and dividend sticky moneyness.",
            "t_min variants are built in memory from the same surface; the recommendation is a gate for a later decision, the processed market file is not changed.",
            "Gamma map: memory state 0 (the year-4 coupon paid), value in money of each date (present value divided by the discount factor of that date).",
        ],
        "pricing": pricing_b,
        "mc_headline_minus_pde_bp": headline,
        "timestep_bias": timestep,
        "vanilla_repricing": vanilla_block,
        "t_min_study": study,
        "greeks": greeks,
        "figures": ["results/figures/pde_vs_mc_timestep.png", "results/figures/pde_gamma_map.png"],
        "script_runtime_seconds": time.perf_counter() - T_START,
        "script_load_average_1_5_15_at_end": load_average(),
    }
    path = save_metrics("pde", _py(metrics))
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
