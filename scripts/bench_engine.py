"""Benchmark the Monte Carlo engine and write results/metrics/engine.json.

Times `simulate_local_vol` (5y, annual observations, antithetic) at 100k and 400k paths and 52 and 252 steps per
year with a toy skewed local vol. Along the way it checks the forward martingale property, the discretisation error
against a displaced-diffusion closed form, the note price at 52 vs 252 steps, reproducibility, the antithetic
variance ratio, and that thread counts 1 to 10 give the serial paths bit for bit (`parallel_identical_to_serial`).
The local vols and the curve are toy inputs: no number here is a market price.

    uv run python scripts/bench_engine.py
"""

from __future__ import annotations

import os
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import scipy

from autocall.analysis.config import REFERENCE_MC
from autocall.mc.engine import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_WORKERS,
    WORKERS_ENV,
    black_call,
    black_digital_call,
    build_time_grid,
    price_note,
    resolve_workers,
    simulate_black_scholes,
    simulate_local_vol,
)
from autocall.product import AutocallSpec, cashflow_components, mc_estimate, path_values
from autocall.results import save_metrics

SPOT = 6068.22  # SX5E close on 2026-10-23
RATE, DIV = 0.025, 0.030  # toy flat curve
VOL_INTERCEPT, VOL_SLOPE, VOL_FLOOR, VOL_CAP = 0.20, 0.15, 0.05, 1.0  # toy local vol
TARGET_PRICE = 0.98  # price the coupon is solved for
SEED = 2026
REPEATS = 3
SWEEP_REPEATS = 2
N_PATHS = (100_000, 400_000)
STEPS_PER_YEAR = (52, 252)
BATCH_SWEEP = (5_000, 10_000, 25_000, 50_000, 100_000, 200_000, 400_000)
WORKERS_SWEEP = (1, 2, 3, 4, 6, 8, 10)  # 1 is the serial reference of the identity check
# Displaced diffusion dY = s (beta Y + 1 - beta) dW: skewed local vol with closed-form prices (toy).
DD_S, DD_BETA, DD_CAP = 0.25, 0.6, 2.0
DD_OBS = (0.5, 1.0, 2.0)
DD_STRIKES = (0.7, 1.0, 1.3)
DD_N_PATHS = 1_600_000
DISC_N_PATHS = 1_600_000  # 52 vs 252 steps note comparison


def fwd(T):
    return SPOT * np.exp((RATE - DIV) * np.asarray(T, dtype=float))


def toy_local_vol(k, t):
    return np.clip(VOL_INTERCEPT - VOL_SLOPE * k, VOL_FLOOR, VOL_CAP)


def dd_local_vol(k, t):
    return np.minimum(DD_S * (DD_BETA + (1.0 - DD_BETA) * np.exp(-k)), DD_CAP)


def timed(fn, repeats=REPEATS):
    """Median wall time, all wall times, CPU/wall ratio of fn() over `repeats` runs, last result."""
    times, cpu, result = [], 0.0, None
    for _ in range(repeats):
        c0, t0 = time.process_time(), time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
        cpu += time.process_time() - c0
    return statistics.median(times), times, cpu / sum(times), result


def sysctl(name: str) -> str | None:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def hardware_notes() -> dict:
    mem = sysctl("hw.memsize")
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_brand": sysctl("machdep.cpu.brand_string"),
        "logical_cpus": os.cpu_count(),
        "memory_gb": round(int(mem) / 2**30, 1) if mem else None,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def path_legs(perf, spec, df):
    """Per-path discounted redemption leg and coupon annuity (price = red + c * ann)."""
    cf = cashflow_components(perf, spec)
    return cf.redemption @ df, (cf.coupon_units @ df) / spec.obs_per_year


def coupon_influence(red, ann, target):
    """Solved coupon and its per-path delta-method influence (same formula as price_note)."""
    a, b = red.mean(), ann.mean()
    c = (target - a) / b
    return c, -((red - a) + c * (ann - b)) / b


def n_batches_of(n_paths: int, batch_size: int, antithetic: bool = True) -> int:
    """Number of batches `simulate_local_vol` cuts n_paths into (same arithmetic as the engine)."""
    n_base = n_paths // 2 if antithetic else n_paths
    per_batch = max(1, batch_size // 2) if antithetic else batch_size
    return -(-n_base // per_batch)


def workers_sweep(obs: np.ndarray) -> dict:
    """simulate_local_vol on REFERENCE_MC for each thread count (median of REPEATS runs), with the machine load around each row.
    The paths must equal those of the serial run (workers 1): the thread count is outside the random-number contract."""
    mc = REFERENCE_MC
    n_steps = build_time_grid(obs, mc["steps_per_year"])[0].size - 1
    batches = n_batches_of(mc["n_paths"], DEFAULT_BATCH_SIZE, mc["antithetic"])
    rows, serial, base_s = [], None, None
    for w in WORKERS_SWEEP:
        load_before = os.getloadavg()
        median_s, times, cpu_ratio, perf = timed(
            lambda: simulate_local_vol(
                toy_local_vol, fwd, SPOT, obs, mc["n_paths"], steps_per_year=mc["steps_per_year"],
                seed=mc["seed"], antithetic=mc["antithetic"], batch_size=DEFAULT_BATCH_SIZE, workers=w,
            ),
            repeats=REPEATS,
        )
        load_after = os.getloadavg()
        row = {
            "workers": w,
            "threads_used": min(w, batches),
            "simulate_seconds_median": median_s,
            "simulate_seconds_all": times,
            "path_steps_per_second": mc["n_paths"] * n_steps / median_s,
            "cpu_seconds_over_wall_seconds": cpu_ratio,
            "loadavg_before_1_5_15min": list(load_before),
            "loadavg_after_1_5_15min": list(load_after),
        }
        if w == 1:
            serial, base_s = perf, median_s
        else:
            row["identical_to_serial"] = bool(np.array_equal(perf, serial))
        row["time_ratio_vs_one_worker"] = median_s / base_s
        rows.append(row)
        load_txt = f"load {load_before[0]:.1f} -> {load_after[0]:.1f}"
        print(f"workers {w:>2}: {median_s:6.2f} s ({row['time_ratio_vs_one_worker']:.2f}x the serial time, cpu/wall {cpu_ratio:.2f}, {load_txt})")
    return {
        "n_paths": mc["n_paths"],
        "steps_per_year": mc["steps_per_year"],
        "seed": mc["seed"],
        "antithetic": mc["antithetic"],
        "batch_size": DEFAULT_BATCH_SIZE,
        "n_batches": batches,
        "repeats": REPEATS,
        "local_vol": "toy",
        "serial_reference": "workers 1; the identity check applies to the other rows",
        "results": rows,
    }


def displaced_diffusion_check(steps_per_year: int) -> dict:
    """Engine prices against the displaced-diffusion closed form, flat forward (Y = perf)."""
    obs = np.asarray(DD_OBS)
    perf = simulate_local_vol(
        dd_local_vol, lambda T: np.full_like(np.asarray(T, dtype=float), SPOT), SPOT, obs, DD_N_PATHS,
        steps_per_year=steps_per_year, seed=SEED,
    )
    rows = []
    for i, t in enumerate(obs):
        for strike in DD_STRIKES:
            shifted = DD_BETA * strike + 1.0 - DD_BETA
            for kind, payoff, exact in (
                ("call", np.maximum(perf[:, i] - strike, 0.0), black_call(1.0, shifted, t, DD_BETA * DD_S) / DD_BETA),
                ("digital_call", (perf[:, i] > strike).astype(float), black_digital_call(1.0, shifted, t, DD_BETA * DD_S)),
            ):
                m, se = mc_estimate(payoff, True)
                rows.append({"kind": kind, "maturity": float(t), "strike": strike, "mc": m, "exact": float(exact),
                             "error": m - float(exact), "stderr": se, "z": (m - float(exact)) / se})
    return {"steps_per_year": steps_per_year, "n_paths": DD_N_PATHS,
            "max_abs_z": max(abs(r["z"]) for r in rows), "rows": rows}


def main() -> None:
    spec = AutocallSpec()
    obs = spec.obs_times()
    df = np.exp(-RATE * obs)
    fwd_ratio = fwd(obs) / SPOT
    simulate_local_vol(toy_local_vol, fwd, SPOT, obs, 10_000, steps_per_year=52, seed=0)
    default_workers = resolve_workers(None)  # AUTOCALL_MC_WORKERS, else min(4, cpus): what every pricer call uses

    runs = []
    for n_paths in N_PATHS:
        for spy in STEPS_PER_YEAR:
            median_s, times, cpu_ratio, perf = timed(
                lambda: simulate_local_vol(toy_local_vol, fwd, SPOT, obs, n_paths, steps_per_year=spy, seed=SEED, workers=default_workers)
            )
            n_steps = build_time_grid(obs, spy)[0].size - 1
            t0 = time.perf_counter()
            note = price_note(perf, spec, df, antithetic=True, target_price=TARGET_PRICE)
            pricing_s = time.perf_counter() - t0
            y = perf / fwd_ratio
            martingale_z = [(m - 1.0) / se for m, se in (mc_estimate(y[:, i], True) for i in range(obs.size))]
            runs.append(
                {
                    "n_paths": n_paths,
                    "steps_per_year": spy,
                    "n_steps": n_steps,
                    "batch_size": DEFAULT_BATCH_SIZE,
                    "workers": default_workers,
                    "simulate_seconds_median": median_s,
                    "simulate_seconds_all": times,
                    "cpu_seconds_over_wall_seconds": cpu_ratio,
                    "path_steps_per_second": n_paths * n_steps / median_s,
                    "price_note_seconds": pricing_s,
                    "max_abs_martingale_z": float(np.max(np.abs(martingale_z))),
                    "note_price_at_spec_coupon": note["price"],
                    "note_price_stderr": note["stderr"],
                    "coupon_for_target": note["coupon"],
                    "coupon_stderr": note["coupon_stderr"],
                    "expected_life_years": note["expected_life_years"],
                    "end_probability": note["end_probability"],
                }
            )
            print(
                f"{n_paths:>8} paths  {spy:>3} steps/y  {median_s:6.2f} s ({default_workers} workers, cpu/wall {cpu_ratio:.2f})  "
                f"price {note['price']:.5f} +- {note['stderr']:.5f}  "
                f"coupon {note['coupon']:.5%} +- {note['coupon_stderr']:.5%}  "
                f"max|z| {max(abs(z) for z in martingale_z):.2f}"
            )

    # Weekly vs daily steps. Both runs share the seed and batch layout, so path p uses the same normals in both:
    # the estimates are correlated and the standard error of the difference is taken on paired path differences.
    big = max(N_PATHS)
    lo_spy, hi_spy = min(STEPS_PER_YEAR), max(STEPS_PER_YEAR)
    (red_lo, ann_lo), (red_hi, ann_hi) = (
        path_legs(simulate_local_vol(toy_local_vol, fwd, SPOT, obs, DISC_N_PATHS, steps_per_year=s, seed=SEED), spec, df)
        for s in (lo_spy, hi_spy)
    )
    v_lo, v_hi = red_lo + spec.coupon_rate * ann_lo, red_hi + spec.coupon_rate * ann_hi
    d_price, d_price_se = mc_estimate(v_lo - v_hi, True)
    c_lo, infl_lo = coupon_influence(red_lo, ann_lo, TARGET_PRICE)
    c_hi, infl_hi = coupon_influence(red_hi, ann_hi, TARGET_PRICE)
    d_coupon_se = mc_estimate(infl_lo - infl_hi, True)[1]
    discretisation = {
        "n_paths": DISC_N_PATHS,
        "steps_per_year": [lo_spy, hi_spy],
        "price_difference": d_price,
        "price_difference_stderr_paired": d_price_se,
        "coupon_difference": c_lo - c_hi,
        "coupon_difference_stderr_paired": d_coupon_se,
        "path_value_correlation": float(np.corrcoef(v_lo, v_hi)[0, 1]),
    }

    dd_checks = [displaced_diffusion_check(spy) for spy in STEPS_PER_YEAR]
    for chk in dd_checks:
        worst = max(chk["rows"], key=lambda r: abs(r["z"]))
        print(f"displaced diffusion {chk['steps_per_year']:>3} steps/y: max|z| {chk['max_abs_z']:.2f} "
              f"({worst['kind']} T={worst['maturity']} K={worst['strike']}: error {worst['error']:+.2e})")

    # Batch size is a memory knob; the paths change with it.
    sweep = []
    for batch in BATCH_SWEEP:
        median_s, _, _, _ = timed(
            lambda: simulate_local_vol(
                toy_local_vol, fwd, SPOT, obs, big, steps_per_year=52, seed=SEED, batch_size=batch, workers=default_workers
            ),
            repeats=SWEEP_REPEATS,
        )
        sweep.append({"batch_size": batch, "n_batches": n_batches_of(big, batch), "simulate_seconds_median": median_s})
        print(f"batch {batch:>7}: {median_s:6.2f} s")

    workers_block = workers_sweep(obs)
    parallel_identical = all(r["identical_to_serial"] for r in workers_block["results"] if r["workers"] != 1)

    # Reproducibility and antithetic efficiency.
    a = simulate_local_vol(toy_local_vol, fwd, SPOT, obs, 50_000, steps_per_year=52, seed=SEED, batch_size=10_000)
    b = simulate_local_vol(toy_local_vol, fwd, SPOT, obs, 50_000, steps_per_year=52, seed=SEED, batch_size=10_000)
    perf = simulate_local_vol(toy_local_vol, fwd, SPOT, obs, big, steps_per_year=52, seed=SEED)
    values = path_values(perf, spec, df)
    _, se_paired = mc_estimate(values, antithetic=True)
    _, se_independent = mc_estimate(values, antithetic=False)  # std of the marginal path values / sqrt(n)
    bs_s, _, _, _ = timed(lambda: simulate_black_scholes(0.20, fwd, SPOT, obs, big, seed=SEED), repeats=REPEATS)
    cpu_ratio_max = max(r["cpu_seconds_over_wall_seconds"] for r in runs)

    metrics = {
        "generated_by": "scripts/bench_engine.py",
        "hardware": hardware_notes(),
        "toy_local_vol": {
            "formula": "sigma(k, t) = clip(a - b k, floor, cap), k = log(S / F(t))",
            "a": VOL_INTERCEPT,
            "b": VOL_SLOPE,
            "floor": VOL_FLOOR,
            "cap": VOL_CAP,
        },
        "toy_curve": {"spot": SPOT, "rate": RATE, "dividend_yield": DIV},
        "spec": {
            "maturity_years": spec.maturity_years,
            "obs_per_year": spec.obs_per_year,
            "coupon_rate": spec.coupon_rate,
            "coupon_barrier": spec.coupon_barrier,
            "protection_barrier": spec.protection_barrier,
            "target_price": TARGET_PRICE,
        },
        "seed": SEED,
        "repeats": REPEATS,
        "runs": runs,
        "discretisation_52_vs_252": discretisation,
        "displaced_diffusion_closed_form": {
            "formula": "dY = s (beta Y + 1 - beta) dW, local vol min(s (beta + (1 - beta) exp(-k)), cap), "
            "call = Black(1, beta K + 1 - beta, vol beta s) / beta, digital = N(d2) of the same",
            "s": DD_S,
            "beta": DD_BETA,
            "cap": DD_CAP,
            "checks": dd_checks,
        },
        "batch_size_sweep": {"n_paths": big, "steps_per_year": 52, "repeats": SWEEP_REPEATS, "workers": default_workers, "results": sweep},
        "workers_default": {
            "resolved": default_workers,
            "rule": f"${WORKERS_ENV} if set, else min({DEFAULT_MAX_WORKERS}, os.cpu_count())",
            "environment_value": os.environ.get(WORKERS_ENV),
        },
        "workers_sweep": workers_block,
        "parallel_identical_to_serial": parallel_identical,
        "reproducibility": {
            "identical_for_same_seed_and_batch_size": bool(np.array_equal(a, b)),
            "n_paths": 50_000,
            "batch_size": 10_000,
        },
        "antithetic": {
            "n_paths": big,
            "steps_per_year": 52,
            "note_stderr_paired": se_paired,
            "note_stderr_unpaired_formula": se_independent,
            "variance_ratio_paired_over_independent": (se_paired / se_independent) ** 2,
        },
        "black_scholes_exact_sampler": {"n_paths": big, "seconds_median": bs_s},
        "assumptions": [
            f"Toy local vol sigma(k, t) = clip({VOL_INTERCEPT} - {VOL_SLOPE} k, {VOL_FLOOR}, {VOL_CAP}); not calibrated, only used to time the engine and check its numerics.",
            f"Toy flat curve: spot {SPOT} (SX5E close 2026-10-23), continuously compounded rate {RATE}, dividend yield {DIV}; not the parity-implied market curve.",
            "Note prices in this file are on the toy model and are not market prices; the coupon is solved for a target price of "
            f"{TARGET_PRICE} on the reference product (AutocallSpec() defaults, coupon barrier 80% is an assumption).",
            f"Wall times: median of {REPEATS} runs after a warm-up ({SWEEP_REPEATS} for the batch sweep), on a machine shared with other processes; treat them as indicative. "
            f"The batches run on {default_workers} threads (workers, see workers_default). Measured CPU time / wall time of the timed runs is at most {cpu_ratio_max:.2f} "
            "(about 1 means one core busy, about the number of threads means all of them busy).",
            "The antithetic ratio compares the paired standard error with the unpaired formula applied to the same path values; it is a variance ratio at equal path count.",
            "The 52 vs 252 note comparison shares the seed, so path p uses the same normal draws at different times in both runs; "
            "the difference standard error is computed on paired path differences. It bounds the discretisation bias to within Monte Carlo noise; it is not a convergence rate.",
            f"Displaced diffusion (s {DD_S}, beta {DD_BETA}, flat forward, vol capped at {DD_CAP}) is a toy skewed model with closed-form prices, used only to measure the "
            "weak discretisation error of the log-Euler scheme under a state-dependent vol; the cap and the log scheme (Y > 0) differ from the exact model only "
            "with probability about 1e-5 at 2 years.",
            # appended, not inserted: documents cite assumptions by index
            "workers_sweep times simulate_local_vol on the reference grid (autocall.analysis.config.REFERENCE_MC: "
            f"{REFERENCE_MC['n_paths']:,} {'antithetic ' if REFERENCE_MC['antithetic'] else ''}paths, {REFERENCE_MC['steps_per_year']} steps per year) with the toy local vol, "
            f"median of {REPEATS} runs per thread count, with os.getloadavg() (1, 5 and 15 minute averages) read before and after each row: other jobs on the machine slow a row, "
            "so compare rows with their load. A thread count above the number of batches adds no thread (threads_used). "
            "The thread count does not enter the random numbers: every row with workers above 1 is compared with the serial run, array_equal (identical_to_serial).",
        ],
    }
    path = save_metrics("engine", metrics)
    print(f"antithetic variance ratio {metrics['antithetic']['variance_ratio_paired_over_independent']:.3f}")
    print(f"discretisation 52 vs 252: price diff {d_price:+.5f} (paired se {d_price_se:.5f}), "
          f"coupon diff {c_lo - c_hi:+.5%} (paired se {d_coupon_se:.5%}), path corr {discretisation['path_value_correlation']:.2f}")
    print(f"BS exact sampler {big} paths: {bs_s:.2f} s")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
