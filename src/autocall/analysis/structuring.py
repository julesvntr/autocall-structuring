"""Structuring grid: the coupon the desk can offer for given terms, on one simulation per observation frequency.

- Local vol is simulated once per frequency on `config.REFERENCE_MC` out to `MAX_MATURITY_YEARS`; a note of maturity T
  uses the first T x obs_per_year columns, so all points share the paths and coupon differences have paired errors.
- The grid stops before the last Eurex expiry: a longer note would rest on an extrapolated surface.
- Coupons are annual rates per unit of notional, solved so that the note is worth `TARGET_PRICE`.
- Step-down: the trigger falls by `trigger_step_down` per observation after the first callable one.
  Athena: coupon barrier = autocall trigger = 100%, with memory.
- Margin = 1 - target; the price is affine in the coupon, so a point of margin moves it by 100 / K bp, K the coupon annuity.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from autocall.analysis.config import BASE_SPEC, REFERENCE_MC, TARGET_PRICE
from autocall.analysis.pricer import discount_factors, simulate_perf
from autocall.market import MarketSnapshot
from autocall.mc import price_note
from autocall.product import AutocallSpec, cashflow_components, mc_estimate

MATURITIES = (3, 4, 5, 6, 7, 8)
MAX_MATURITY_YEARS = max(MATURITIES)
COUPON_BARRIERS = (0.60, 0.70, 0.80, 0.90, 1.00)
PROTECTION_BARRIERS = (0.50, 0.55, 0.60, 0.65, 0.70)
STEP_DOWNS = (0.0, 0.05)
MEMORY_SETTINGS = (True, False)
TARGET_COUPONS = (0.06, 0.07, 0.08)
MARGIN_TARGETS = (0.98, 0.97, 0.96, 0.95)
QUARTERLY_OBS_PER_YEAR = 4
MONOTONE_TOLERANCE_SE = 2.0  # a coupon may fall by this many paired standard errors when a barrier is raised
SENSITIVITY_FIELDS = (
    ("coupon", "coupon"),
    ("coupon_se", "coupon_se"),
    ("p_loss", "p_loss"),
    ("p_loss_se", "p_loss_se"),
    ("el_given_loss", "el_given_loss"),
    ("el_given_loss_se", "el_given_loss_se"),
    ("expected_life", "expected_life"),
    ("expected_life_se", "expected_life_se"),
    ("p_called_y1", "p_called_y1"),
    ("p_called_y1_se", "p_called_y1_se"),
    ("delta_vs_base_bp", "delta_vs_base_bp"),
    ("paired_se_bp", "delta_vs_base_paired_se_bp"),
)  # (key here, key in sensitivity.json rows)

# Named families: overrides of BASE_SPEC, all annual except the quarterly one.
FAMILY_DESCRIPTIONS = {
    "phoenix_memory": "Reference note (BASE_SPEC): conditional coupon with memory at the coupon barrier, autocall trigger flat at 100%, European protection barrier.",
    "phoenix_no_memory": "Phoenix without memory: a coupon missed at an observation is lost.",
    "athena": "Athena (snowball): coupon barrier = autocall trigger = 100% with memory, so the coupons accumulate and are paid on redemption.",
    "phoenix_stepdown_5pts": "Phoenix with a trigger falling 5 points per observation after the first callable one (100/95/90/...).",
    "quarterly_phoenix": "Phoenix observed quarterly, first callable at one year (the frequency effect alone, as in the sensitivity table's quarterly row).",
}
FAMILY_OVERRIDES: dict[str, dict] = {
    "phoenix_memory": {},
    "phoenix_no_memory": {"memory": False},
    "athena": {"coupon_barrier": BASE_SPEC.autocall_trigger},
    "phoenix_stepdown_5pts": {"trigger_step_down": 0.05},
    "quarterly_phoenix": {"obs_per_year": QUARTERLY_OBS_PER_YEAR, "first_call_obs": QUARTERLY_OBS_PER_YEAR},
}


def _num(x: float) -> float | None:
    """A plain float, or None for NaN (JSON has no NaN)."""
    x = float(x)
    return None if math.isnan(x) else x


def _est(pair: tuple[float, float]) -> dict:
    return {"value": float(pair[0]), "stderr": float(pair[1])}


def spec_terms(spec: AutocallSpec) -> dict:
    """Terms of a note as stored: `asdict` without the placeholder `coupon_rate`."""
    return {k: v for k, v in asdict(spec).items() if k != "coupon_rate"}


def margin_to_par(target: float) -> float:
    """Issuer margin to par of a note issued at par and worth `target` (float noise of 1 - 0.98 removed)."""
    return round(1.0 - target, 12)


def point_id(spec: AutocallSpec) -> str:
    """Stable identifier of a grid point, e.g. '5y|cb0.8|pb0.6|sd0|mem1|obs1'."""
    return f"{spec.maturity_years}y|cb{spec.coupon_barrier:g}|pb{spec.protection_barrier:g}|sd{spec.trigger_step_down:g}|mem{int(spec.memory)}|obs{spec.obs_per_year}"


def grid_spec(maturity: int, coupon_barrier: float, protection_barrier: float, step_down: float, memory: bool) -> AutocallSpec:
    """Annual grid point as a setting of the reference note."""
    return BASE_SPEC.with_(
        maturity_years=maturity, coupon_barrier=coupon_barrier, protection_barrier=protection_barrier, trigger_step_down=step_down, memory=memory
    )


def family_spec(name: str, maturity: int) -> AutocallSpec:
    return BASE_SPEC.with_(maturity_years=maturity, **FAMILY_OVERRIDES[name])


def _terms_key(maturity, obs_per_year, first_call_obs, trigger, step_down, coupon_barrier, memory, protection_barrier) -> tuple:
    """The eight terms that define a note here, normalised so that a stored row and a spec compare equal."""
    return (maturity, obs_per_year, first_call_obs, float(trigger), float(step_down), float(coupon_barrier), memory, float(protection_barrier))


def lifetime_loss_statistics(perf: np.ndarray, spec: AutocallSpec, antithetic: bool) -> dict:
    """End-of-life and capital-loss statistics of `spec` on `perf` (n_paths, spec.n_obs), with standard errors.

    They do not depend on the coupon barrier or memory, so the grid computes them once per (maturity, step-down, protection).
    """
    cf = cashflow_components(perf, spec)
    last = spec.n_obs - 1
    matured = cf.end_obs == last
    final_red = cf.redemption[:, last]
    loss = matured & (final_red < 1.0)
    loss_amt = np.where(loss, 1.0 - final_red, 0.0)
    t_end = spec.obs_times()[cf.end_obs]
    p_loss, p_loss_se = mc_estimate(loss.astype(float), antithetic)
    if loss.any():
        el = float(loss_amt.mean() / p_loss)
        el_influence = (loss_amt - el * loss) / p_loss
        el_se = mc_estimate(el_influence, antithetic)[1]
    else:
        el, el_se = float("nan"), float("nan")
    life, life_se = mc_estimate(t_end, antithetic)
    p_y1, p_y1_se = mc_estimate((~matured & (t_end <= 1.0 + 1e-9)).astype(float), antithetic)
    return {
        "p_loss": _num(p_loss),
        "p_loss_se": _num(p_loss_se),
        "el_given_loss": _num(el),
        "el_given_loss_se": _num(el_se),
        "expected_life": _num(life),
        "expected_life_se": _num(life_se),
        "p_called_y1": _num(p_y1),
        "p_called_y1_se": _num(p_y1_se),
    }


def _loss_key(spec: AutocallSpec) -> tuple:
    return (spec.maturity_years, spec.obs_per_year, spec.first_call_obs, float(spec.autocall_trigger), float(spec.trigger_step_down), float(spec.protection_barrier))


@dataclass
class Solved:
    """One priced note: the solved coupon, its standard error and the per-path influence of the coupon."""

    spec: AutocallSpec
    coupon: float
    coupon_se: float
    influence: np.ndarray


class Pricer:
    """Prices notes of any maturity of one frequency on the first columns of one set of simulated paths."""

    def __init__(self, market: MarketSnapshot, perf: np.ndarray, antithetic: bool, target: float):
        self.market, self.perf, self.antithetic, self.target = market, perf, antithetic, target
        self._loss: dict[tuple, dict] = {}

    def paths(self, spec: AutocallSpec) -> np.ndarray:
        if spec.n_obs > self.perf.shape[1]:
            raise ValueError(f"{spec.n_obs} observations requested, the simulation holds {self.perf.shape[1]}")
        return self.perf[:, : spec.n_obs]

    def solve(self, spec: AutocallSpec, target: float | None = None) -> Solved:
        out = price_note(
            self.paths(spec), spec, discount_factors(self.market, spec), self.antithetic,
            target_price=self.target if target is None else target, return_influence=True,
        )  # fmt: skip
        return Solved(spec, float(out["coupon"]), float(out["coupon_stderr"]), out["coupon_influence"])

    def loss_statistics(self, spec: AutocallSpec) -> dict:
        key = _loss_key(spec)
        if key not in self._loss:
            self._loss[key] = lifetime_loss_statistics(self.paths(spec), spec, self.antithetic)
        return self._loss[key]

    def paired_se_bp(self, a: Solved, b: Solved) -> float:
        return 1e4 * mc_estimate(a.influence - b.influence, self.antithetic)[1]


def point_record(pricer: Pricer, solved: Solved, base: Solved) -> dict:
    spec = solved.spec
    return {
        "id": point_id(spec),
        "maturity_years": spec.maturity_years,
        "obs_per_year": spec.obs_per_year,
        "coupon_barrier": float(spec.coupon_barrier),
        "protection_barrier": float(spec.protection_barrier),
        "trigger_step_down": float(spec.trigger_step_down),
        "memory": bool(spec.memory),
        "first_call_obs": spec.first_call_obs,
        "coupon": solved.coupon,
        "coupon_se": solved.coupon_se,
        "delta_vs_base_bp": 1e4 * (solved.coupon - base.coupon),
        "paired_se_bp": pricer.paired_se_bp(solved, base),
        **pricer.loss_statistics(spec),
    }


def bracket_target(xs: list[float], coupons: list[float], target: float) -> dict:
    """Where `target` falls among `coupons` (solved at the grid values `xs`, in axis order).

    No extrapolation: outside the slice the status is 'below_grid' or 'above_grid' with no solution; otherwise
    'interpolated', with the first bracketing pair (`i`, weight `w` of the upper point) and the linear axis value `x`.
    """
    if len(xs) != len(coupons) or len(xs) < 2:
        raise ValueError("a slice needs at least two points")
    if target < min(coupons):
        return {"status": "below_grid", "i": None, "w": None, "x": None}
    if target > max(coupons):
        return {"status": "above_grid", "i": None, "w": None, "x": None}
    for i in range(len(xs) - 1):
        c0, c1 = coupons[i], coupons[i + 1]
        if c0 != c1 and min(c0, c1) <= target <= max(c0, c1):
            w = (target - c0) / (c1 - c0)
            return {"status": "interpolated", "i": i, "w": float(w), "x": float(xs[i] + w * (xs[i + 1] - xs[i]))}
    return {"status": "flat_slice", "i": None, "w": None, "x": None}  # only if every bracket is flat: not reachable with Monte Carlo coupons


def reverse_solve_row(pricer: Pricer, slice_specs: list[AutocallSpec], solved: list[Solved], axis: str, target: float) -> dict:
    """One reverse-solve answer on a slice of the grid at fixed other terms.

    `solution_se` is the delta-method standard error of x* = x0 + w (x1 - x0), w = (target - c0) / (c1 - c0), with
    influence dw = -[(1 - w) dc0 + w dc1] / (c1 - c0). `coupon_at_solution` prices the note at x* on the same paths;
    its distance to the target is the interpolation error, not Monte Carlo noise.
    """
    xs = [float(getattr(s, axis)) for s in slice_specs]
    coupons = [s.coupon for s in solved]
    b = bracket_target(xs, coupons, target)
    spec0 = slice_specs[0]
    row = {
        "maturity_years": spec0.maturity_years,
        "vary": axis,
        "target_coupon": float(target),
        "status": b["status"],
        "solution": b["x"],
        "solution_se": None,
        "bracket": None,
        "coupon_at_solution": None,
        "interpolation_residual_bp": None,
    }
    if b["status"] != "interpolated":
        return row
    i, w = b["i"], b["w"]
    lo, hi = solved[i], solved[i + 1]
    mixed = (1.0 - w) * lo.influence + w * hi.influence
    se_w = mc_estimate(mixed, pricer.antithetic)[1] / abs(hi.coupon - lo.coupon)
    at_x = pricer.solve(slice_specs[i].with_(**{axis: b["x"]}))
    row.update(
        solution_se=float(abs(xs[i + 1] - xs[i]) * se_w),
        bracket={
            "low": {axis: xs[i], "coupon": lo.coupon, "coupon_se": lo.coupon_se},
            "high": {axis: xs[i + 1], "coupon": hi.coupon, "coupon_se": hi.coupon_se},
            "weight_of_high": w,
        },
        coupon_at_solution={"value": at_x.coupon, "stderr": at_x.coupon_se},
        interpolation_residual_bp=1e4 * (at_x.coupon - target),
    )
    return row


def margin_section(pricer: Pricer, base: Solved, pricing_reference: dict | None, valuation_date: str, targets: tuple[float, ...] = MARGIN_TARGETS) -> dict:
    """Coupon against the model value the note is issued at, and what a point of margin costs the client.

    K = coupon_annuity of the headline solve comes from `pricing_reference` (pricing.json), used only if it has the
    same valuation date, otherwise null with the reason. The same ratio on this run's paths is stored next to it.
    """
    spec = base.spec
    life = pricer.loss_statistics(spec)
    life_v, life_se = life["expected_life"], life["expected_life_se"]
    solved = {t: base if t == pricer.target else pricer.solve(spec, t) for t in targets}
    rows, life_rows = [], []
    for t in targets:
        s = solved[t]
        rows.append(
            {
                "target_price": float(t),
                "issuer_margin_to_par": margin_to_par(t),
                "coupon": {"value": s.coupon, "stderr": s.coupon_se},
                "difference_to_base_target_bp": {"value": 1e4 * (s.coupon - base.coupon), "stderr": pricer.paired_se_bp(s, base)},
            }
        )
        m = margin_to_par(t)
        life_rows.append(
            {
                "target_price": float(t),
                "issuer_margin_to_par": float(m),
                "value": float(m / life_v),
                "stderr": float(m * life_se / life_v**2),
            }
        )
    ann = price_note(pricer.paths(spec), spec, discount_factors(pricer.market, spec), pricer.antithetic, target_price=pricer.target)
    k_run, k_run_se = float(ann["coupon_annuity"]), float(ann["coupon_annuity_stderr"])
    slope_checks = [abs(-r["difference_to_base_target_bp"]["value"] / (100.0 * (pricer.target - r["target_price"])) - 100.0 / k_run) for r in rows if r["target_price"] != pricer.target]
    out = {
        "base_spec": spec_terms(spec),
        "base_target_price": float(pricer.target),
        "coupon_by_target": rows,
        "expected_life_years": _est((life_v, life_se)),
        "margin_per_year_of_expected_life": life_rows,
        "margin_per_year_definition": "(1 - target_price) / expected_life of the base note on these paths: the issuer margin to par spread over the expected life of the note",
        "coupon_annuity_K_this_run": _est((k_run, k_run_se)),
        "coupon_bp_per_margin_point_this_run": float(100.0 / k_run),
        "max_abs_measured_bp_per_margin_point_minus_100_over_K_this_run": float(max(slope_checks)) if slope_checks else None,
        "coupon_annuity_K": None,
        "coupon_bp_per_margin_point": None,
        "coupon_bp_per_margin_point_stderr": None,
        "coupon_annuity_K_source": None,
        "coupon_annuity_K_unavailable_reason": None,
        "reading": None,
    }
    reason = None
    if pricing_reference is None:
        reason = "results/metrics/pricing.json not available: K (legs_at_solved_coupon.coupon_annuity) not read"
    elif pricing_reference.get("valuation_date") != valuation_date:
        reason = f"pricing.json describes the valuation date {pricing_reference.get('valuation_date')}, this run {valuation_date}: K not read (no stale value)"
    elif pricing_reference.get("coupon_annuity") is None:
        reason = "pricing.json holds no legs_at_solved_coupon.coupon_annuity"
    if reason is None:
        k, k_se = float(pricing_reference["coupon_annuity"]["value"]), float(pricing_reference["coupon_annuity"]["stderr"])
        out.update(
            coupon_annuity_K={"value": k, "stderr": k_se},
            coupon_bp_per_margin_point=float(100.0 / k),
            coupon_bp_per_margin_point_stderr=float(100.0 * k_se / k**2),
            coupon_annuity_K_source=str(pricing_reference.get("source", "results/metrics/pricing.json: legs_at_solved_coupon.coupon_annuity")),
        )
        out["reading"] = (
            f"One point of issuer margin (1% of notional) moves the solved coupon by 100 / K = {out['coupon_bp_per_margin_point']:.1f} bp a year, K = {k:.4f} being "
            f"the PV of one unit of annual coupon of the headline solve; on this run's paths the ratio is {out['coupon_bp_per_margin_point_this_run']:.1f} bp. "
            f"The same margin spread over the expected life of {life_v:.2f} years is {100 * margin_to_par(pricer.target) / life_v:.2f}% of notional a year at the {100 * margin_to_par(pricer.target):g}% margin."
        )
    else:
        out["coupon_annuity_K_unavailable_reason"] = reason
    return out


def crosscheck_sensitivity(records: list[dict], sensitivity: dict | None, mc: dict, valuation_date: str) -> dict:
    """Every sensitivity.json row that is also a point of this study, compared field by field (equality expected).

    Rows are matched on their terms among the local-vol rows without market shock or funding spread. If the valuation
    date or the Monte Carlo settings differ, nothing is compared and the reason is returned.
    """
    if sensitivity is None:
        return {"compared": False, "reason": "results/metrics/sensitivity.json not available"}
    s_set = sensitivity.get("settings", {})
    s_mc, s_date = s_set.get("mc", {}), s_set.get("valuation_date")
    keys = ("n_paths", "seed", "steps_per_year", "antithetic")
    if s_date != valuation_date:
        return {"compared": False, "reason": f"sensitivity.json describes the valuation date {s_date}, this run {valuation_date}"}
    if any(s_mc.get(k) != mc[k] for k in keys):
        return {"compared": False, "reason": f"sensitivity.json ran on {s_mc}, this run on {({k: mc[k] for k in keys})}: the random numbers differ"}
    by_key = {_terms_key(r["maturity_years"], r["obs_per_year"], r["first_call_obs"], BASE_SPEC.autocall_trigger, r["trigger_step_down"], r["coupon_barrier"], r["memory"], r["protection_barrier"]): r for r in records}
    compared, worst = [], {k: 0.0 for k, _ in SENSITIVITY_FIELDS}
    for row in sensitivity.get("rows", []):
        sp = row.get("spec", {})
        if row.get("model") != "local_vol" or any(v != 0 for v in (row.get("shocks") or {}).values()):  # no market shock, no funding spread
            continue
        key = _terms_key(*(sp.get(k, math.nan) for k in ("maturity_years", "obs_per_year", "first_call_obs", "autocall_trigger", "trigger_step_down", "coupon_barrier", "memory", "protection_barrier")))
        mine = by_key.get(key)
        if mine is None:
            continue
        diffs = {k: abs(float(mine[k]) - float(row[theirs])) for k, theirs in SENSITIVITY_FIELDS}
        for k, d in diffs.items():
            worst[k] = max(worst[k], d)
        compared.append({"sensitivity_row": row["id"], "point": mine["id"], "identical": bool(all(d == 0.0 for d in diffs.values())), "max_abs_difference": float(max(diffs.values()))})
    n_identical = sum(c["identical"] for c in compared)
    return {
        "compared": True,
        "n_rows_matched": len(compared),
        "n_identical": int(n_identical),
        "all_identical": bool(compared) and n_identical == len(compared),
        "max_abs_difference_by_field": {k: float(v) for k, v in worst.items()},
        "rows": compared,
        "reading": (
            "Rows of sensitivity.json that are also points of this study, matched on their terms, on the same paths: "
            + ("all fields are bit-identical." if compared and n_identical == len(compared) else "some fields differ, see rows.")
        ),
    }


def monotonicity_summary(pairs: list[dict], tolerance_se: float = MONOTONE_TOLERANCE_SE) -> dict:
    """Adjacent pairs (the coupon rises with the barrier): violations are falls beyond `tolerance_se` paired standard errors."""
    if not pairs:
        return {"n_pairs": 0, "n_violations": 0, "min_difference_over_paired_se": None, "worst_pair": None, "violations": [], "tolerance_paired_se": tolerance_se}
    z = [p["difference_bp"] / p["paired_se_bp"] if p["paired_se_bp"] > 0 else (math.inf if p["difference_bp"] >= 0 else -math.inf) for p in pairs]
    bad = [p for p, zz in zip(pairs, z) if zz < -tolerance_se]
    worst = int(np.argmin(z))
    return {
        "n_pairs": len(pairs),
        "n_violations": len(bad),
        "min_difference_over_paired_se": float(z[worst]),
        "worst_pair": pairs[worst],
        "violations": bad,
        "tolerance_paired_se": float(tolerance_se),
    }


def run_structuring(
    market: MarketSnapshot,
    mc: dict = REFERENCE_MC,
    target: float = TARGET_PRICE,
    maturities: tuple[int, ...] = MATURITIES,
    coupon_barriers: tuple[float, ...] = COUPON_BARRIERS,
    protection_barriers: tuple[float, ...] = PROTECTION_BARRIERS,
    step_downs: tuple[float, ...] = STEP_DOWNS,
    memory_settings: tuple[bool, ...] = MEMORY_SETTINGS,
    target_coupons: tuple[float, ...] = TARGET_COUPONS,
    margin_targets: tuple[float, ...] = MARGIN_TARGETS,
    pricing_reference: dict | None = None,
    sensitivity: dict | None = None,
    log: Callable[[str], None] = lambda s: None,
) -> dict:
    """The whole structuring section as a metrics dict.

    `pricing_reference` is {"valuation_date", "coupon_annuity": {"value", "stderr"}, "source"} read from pricing.json;
    `sensitivity` is sensitivity.json (cross-check only). Both may be None, the dependent numbers are then null with a
    reason. The reference note must be a point of the grid.
    """
    t_start = time.perf_counter()
    load_start = os.getloadavg()[0]
    anti = bool(mc["antithetic"])
    def on_grid(spec: AutocallSpec) -> bool:
        return (
            spec.maturity_years in maturities and spec.coupon_barrier in coupon_barriers and spec.protection_barrier in protection_barriers
            and spec.trigger_step_down in step_downs and spec.memory in memory_settings
        )  # fmt: skip

    if BASE_SPEC.obs_per_year != 1 or not on_grid(BASE_SPEC):
        raise ValueError("the reference note (BASE_SPEC, annual) must be a point of the grid")
    for name in FAMILY_OVERRIDES:
        if name != "quarterly_phoenix" and not on_grid(family_spec(name, BASE_SPEC.maturity_years)):
            raise ValueError(f"family {name} is not a point of the grid")
    # Maturities beyond the last quoted expiry are dropped (null with a reason), not extrapolated: a later market whose quotes
    # stop earlier must not stop an unattended refresh. Only the reference note itself is required.
    requested = tuple(maturities)
    last_expiry = last_quoted_expiry(market)
    beyond = [m for m in requested if m > last_expiry]
    if BASE_SPEC.maturity_years in beyond:
        raise ValueError(f"maturity {BASE_SPEC.maturity_years}y exceeds the last quoted expiry ({last_expiry:.2f}y): the surface would be extrapolated")
    maturities = tuple(m for m in requested if m <= last_expiry)
    dropped = [
        {"maturity_years": m, "coupon": None, "reason": f"beyond the last quoted Eurex expiry ({last_expiry:.2f} years): the surface would be extrapolated, nothing is priced"}
        for m in beyond
    ]
    if dropped:
        log(f"maturities {beyond} dropped: beyond the last quoted expiry {last_expiry:.2f}y")
    t_max = max(maturities)

    simulations = []

    def simulate(obs_per_year: int) -> np.ndarray:
        t0 = time.perf_counter()
        spec = BASE_SPEC.with_(maturity_years=t_max, obs_per_year=obs_per_year, first_call_obs=1 if obs_per_year == 1 else obs_per_year)
        perf = simulate_perf(market, spec, "local_vol", mc=mc)
        simulations.append({"obs_per_year": obs_per_year, "horizon_years": t_max, "n_observations": spec.n_obs, "runtime_seconds": float(time.perf_counter() - t0)})
        log(f"simulated {obs_per_year} observation(s) per year to {t_max}y: {simulations[-1]['runtime_seconds']:.1f} s")
        return perf

    annual = Pricer(market, simulate(1), anti, target)
    base = annual.solve(BASE_SPEC)

    # Annual grid: one block per (maturity, step-down, memory), coupon barrier x protection barrier inside
    grid: list[dict] = []
    pairs = {"coupon_barrier": [], "protection_barrier": []}
    family_rows: dict[str, list[dict]] = {name: [] for name in FAMILY_OVERRIDES}
    phoenix_memory_solved: dict[int, Solved] = {}
    reverse_rows: list[dict] = []
    t_grid = time.perf_counter()
    for T in maturities:
        family_keep: dict[str, Solved] = {}
        for sd in step_downs:
            for mem in memory_settings:
                block: dict[tuple[float, float], Solved] = {}
                for cb in coupon_barriers:
                    for pb in protection_barriers:
                        block[(cb, pb)] = annual.solve(grid_spec(T, cb, pb, sd, mem))
                for s in block.values():
                    grid.append(point_record(annual, s, base))
                for ci, cb in enumerate(coupon_barriers):
                    for pi, pb in enumerate(protection_barriers):
                        if ci:
                            lo, hi = block[(coupon_barriers[ci - 1], pb)], block[(cb, pb)]
                            pairs["coupon_barrier"].append(_pair(annual, "coupon_barrier", T, sd, mem, pb, lo, hi))
                        if pi:
                            lo, hi = block[(cb, protection_barriers[pi - 1])], block[(cb, pb)]
                            pairs["protection_barrier"].append(_pair(annual, "protection_barrier", T, sd, mem, cb, lo, hi))
                for name in FAMILY_OVERRIDES:
                    if name == "quarterly_phoenix":
                        continue
                    fs = family_spec(name, T)
                    if (fs.trigger_step_down, fs.memory) == (sd, mem):
                        family_keep[name] = block[(fs.coupon_barrier, fs.protection_barrier)]
                if sd == BASE_SPEC.trigger_step_down and mem == BASE_SPEC.memory:  # reverse solve on the reference slices of this maturity
                    for axis, xs in (("protection_barrier", protection_barriers), ("coupon_barrier", coupon_barriers)):
                        slice_solved = [block[(BASE_SPEC.coupon_barrier, x)] if axis == "protection_barrier" else block[(x, BASE_SPEC.protection_barrier)] for x in xs]
                        slice_specs = [s.spec for s in slice_solved]
                        for tc in target_coupons:
                            reverse_rows.append(reverse_solve_row(annual, slice_specs, slice_solved, axis, tc))
                del block
        phoenix_memory_solved[T] = family_keep["phoenix_memory"]
        for name, s in family_keep.items():
            row = point_record(annual, s, base)
            row.update(_vs_phoenix(annual, s, family_keep["phoenix_memory"]))
            family_rows[name].append(row)
        log(f"maturity {T}y: {len(grid)} grid points so far, {time.perf_counter() - t_grid:.1f} s")
    grid_seconds = time.perf_counter() - t_grid

    # Quarterly family on its own simulation (same normals, finer observation dates)
    quarterly = Pricer(market, simulate(QUARTERLY_OBS_PER_YEAR), anti, target)
    step = QUARTERLY_OBS_PER_YEAR  # quarterly paths at the annual dates against the annual paths: same normals, only the time grid differs
    paths_gap = float(np.max(np.abs(quarterly.perf[:, step - 1 :: step] / annual.perf - 1.0)))
    for T in maturities:
        s = quarterly.solve(family_spec("quarterly_phoenix", T))
        row = point_record(quarterly, s, base)
        row.update(_vs_phoenix(quarterly, s, phoenix_memory_solved[T]))
        family_rows["quarterly_phoenix"].append(row)

    margin = margin_section(annual, base, pricing_reference, market.valuation_date.isoformat(), margin_targets)

    # Checks
    mono = {axis: monotonicity_summary(p) for axis, p in pairs.items()}
    cross = crosscheck_sensitivity(grid + family_rows["quarterly_phoenix"], sensitivity, mc, market.valuation_date.isoformat())
    ref_point = next(r for r in grid if r["id"] == point_id(BASE_SPEC))
    runtime = time.perf_counter() - t_start
    metrics = {
        "valuation_date": market.valuation_date.isoformat(),
        "spot": float(market.spot),
        "model": "local_vol",
        "target_price": float(target),
        "settings": {
            "mc": {k: mc[k] for k in ("n_paths", "steps_per_year", "seed", "antithetic")},
            "target_price": float(target),
            "base_spec": spec_terms(BASE_SPEC),
            "reference_for_deltas": "delta_vs_base_bp is the coupon minus the coupon of the reference note (BASE_SPEC: 5 years, annual, coupon barrier 80%, memory, protection 60%, flat 100% trigger), with the paired standard error",
            "axes": {
                "maturity_years": list(maturities),
                "coupon_barrier": [float(x) for x in coupon_barriers],
                "protection_barrier": [float(x) for x in protection_barriers],
                "trigger_step_down": [float(x) for x in step_downs],
                "memory": list(memory_settings),
            },
            "maturities_requested": list(requested),
            "maturities_dropped": dropped,
            "n_grid_points": len(grid),
            "maturity_cap_years": int(t_max),
            "last_eurex_expiry_years": last_expiry,
            "maturity_cap_reason": f"the grid stops at {t_max} years because the last quoted Eurex expiry is {last_expiry:.2f} years out: beyond it a note would rest on an extrapolated surface",
            "simulations": simulations,
            "families": {name: {"description": FAMILY_DESCRIPTIONS[name], "overrides": FAMILY_OVERRIDES[name]} for name in FAMILY_OVERRIDES},
            "reverse_targets": [float(t) for t in target_coupons],
            "margin_targets": [float(t) for t in margin_targets],
            "truncation": "a note of maturity T is priced on the first T x obs_per_year columns of the simulation to the maximum maturity: bit-identical to simulating T years (checks.sensitivity_crosscheck)",
        },
        "reference_point": ref_point,
        "grid": grid,
        "families": {
            name: {"description": FAMILY_DESCRIPTIONS[name], "overrides": FAMILY_OVERRIDES[name], "by_maturity": rows} for name, rows in family_rows.items()
        },
        "reverse_solve": {
            "method": (
                "linear interpolation of the solved coupon between the two grid values that bracket the target, on the reference slices "
                "(protection barrier varied at the base coupon barrier, coupon barrier varied at the base protection barrier; step-down and memory as in the base note), at each maturity; "
                "null outside the grid, never extrapolated. solution_se: delta method from the two bracketing coupons on the same paths. "
                "coupon_at_solution re-prices the note at the interpolated barrier on the same paths: its distance to the target is the interpolation error."
            ),
            "targets": [float(t) for t in target_coupons],
            "rows": reverse_rows,
        },
        "margin": margin,
        "checks": {
            "monotone_in_coupon_barrier": mono["coupon_barrier"],
            "monotone_in_protection_barrier": mono["protection_barrier"],
            "monotonicity_rule": f"the solved coupon must not fall by more than {MONOTONE_TOLERANCE_SE:g} paired standard errors between adjacent values of the coupon barrier or of the protection barrier (other terms fixed)",
            "sensitivity_crosscheck": cross,
            "reference_point_is_base": bool(ref_point["delta_vs_base_bp"] == 0.0 and ref_point["paired_se_bp"] == 0.0),
            "quarterly_paths_vs_annual_paths_max_relative_difference": paths_gap,
        },
        "runtime": {
            "seconds": float(runtime),
            "grid_pricing_seconds": float(grid_seconds),
            "load_average_1m_at_start": float(load_start),
            "load_average_1m_at_end": float(os.getloadavg()[0]),
            "note": "wall time of the whole run (two simulations, the grid, the families, the margin axis) on a machine shared with other processes: indicative",
        },
    }
    return metrics


def last_quoted_expiry(market: MarketSnapshot) -> float:
    """Last quoted Eurex expiry of `market` in years: its quotes, or the parity forward pillars of a compact record."""
    if market.quotes is not None:
        return float(np.max(market.quotes.T))
    return float(np.max(market.forward.times))


def _pair(pricer: Pricer, axis: str, maturity: int, step_down: float, memory: bool, other: float, lo: Solved, hi: Solved) -> dict:
    return {
        "axis": axis,
        "maturity_years": maturity,
        "trigger_step_down": float(step_down),
        "memory": bool(memory),
        "other_barrier": float(other),
        "from": float(getattr(lo.spec, axis)),
        "to": float(getattr(hi.spec, axis)),
        "difference_bp": 1e4 * (hi.coupon - lo.coupon),
        "paired_se_bp": pricer.paired_se_bp(hi, lo),
    }


def _vs_phoenix(pricer: Pricer, solved: Solved, phoenix: Solved) -> dict:
    """Difference to the reference family at the same maturity, with the paired standard error."""
    return {
        "delta_vs_phoenix_memory_same_maturity_bp": 1e4 * (solved.coupon - phoenix.coupon),
        "delta_vs_phoenix_memory_same_maturity_paired_se_bp": pricer.paired_se_bp(solved, phoenix),
    }
