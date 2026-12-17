"""Train and evaluate the neural-network surrogate pricer.

Family: worst-of 3 autocall under multi-asset Black-Scholes (see autocall.surrogate.data).
Steps: sample-based training labels -> MLP fit -> independent high-accuracy Monte Carlo
test set -> accuracy in bp of notional, extrapolation, speed, autodiff Greeks against
MC finite differences. Writes results/surrogate/ (model.pt, model.json, test_set.npz),
results/metrics/surrogate.json and results/figures/surrogate_*.png.

    uv run python scripts/train_surrogate.py                      # full run
    uv run python scripts/train_surrogate.py --quick --output DIR  # smoke test, writes only to DIR
    uv run python scripts/train_surrogate.py --reuse-model --reuse-test-set --reuse-speed  # redo evaluation and figures only

`--reuse-speed` keeps the speed block (wall-clock timings, not reproducible) of the existing metrics file when it
describes the same measurement (same mode, repeats, timing point, architecture, matched path count); otherwise it
times again. Nothing but a plain run (no `--reuse-model`) trains.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from autocall.analysis.config import TARGET_PRICE
from autocall.plotting import GREY, INDIGO, INK, TWO_COL, plt
from autocall.results import METRICS, RESULTS, figure_path, save_metrics
from autocall.surrogate.data import (
    AUTOCALL_TRIGGER,
    COUPON_BARRIER,
    FEATURES,
    N_ASSETS,
    Domain,
    boundary_mask,
    mc_legs,
    path_legs,
    sobol_params,
    training_labels,
)
from autocall.surrogate.evaluate import (
    BP,
    error_stats,
    fd_greeks,
    network_greeks,
    predict,
    summarise,
    test_errors,
    timed,
)
from autocall.surrogate.model import Architecture, SurrogateMLP, load_surrogate, save_surrogate
from autocall.surrogate.train import TrainConfig, pick_device, train_surrogate

GENERATED_BY = "scripts/train_surrogate.py"
SEEDS = {
    "train_design": 1,
    "train_paths": 0,
    "test_design": 2026,
    "test_paths": 10_000,  # point j uses seed + j
    "test_coupons": 3,
    "greek_design": 7,
    "greek_coupons": 8,
    "greek_paths": 50_000,
    "extrapolation_paths": 90_000,
    "speed_paths": 0,
}
BUMPS = {"sigma": 0.01, "rho": 0.05, "rate": 0.001, "div": 0.001}
BUMP_LABELS = {"sigma": "1 vol point", "rho": "0.05 correlation", "rate": "10 bp rate", "div": "10 bp dividend yield"}
BASE_POINT = {"sigma": 0.25, "rho": 0.5, "rate": 0.02, "div": 0.025, "barrier": 0.60, "maturity": 5}
EXTRAP_COUPON = 0.08
MAX_MATCHED_PATHS = 20_000_000  # timing guard only; the full run needs well under 1M
SLICES = {
    "sigma": np.round(np.arange(0.04, 0.6001, 0.02), 4),
    "rho": np.round(np.arange(-0.45, 1.0001, 0.05), 4),
    "rate": np.round(np.arange(-0.03, 0.0801, 0.01), 4),
    "div": np.round(np.arange(0.0, 0.1001, 0.01), 4),
    "barrier": np.round(np.arange(0.25, 0.9501, 0.05), 4),
    "maturity": np.arange(1, 13).astype(float),
}
NAMED_POINTS = {
    "sigma_0.55": {"sigma": 0.55},
    "maturity_10": {"maturity": 10},
    "rho_-0.2": {"rho": -0.2},
    "sigma_0.55_maturity_10_rho_-0.2": {"sigma": 0.55, "maturity": 10, "rho": -0.2},
}
AXIS_LABELS = {
    "sigma": r"Volatility $\sigma$",
    "rho": r"Correlation $\rho$",
    "rate": r"Rate $r$",
    "div": r"Dividend yield $q$",
    "barrier": r"Barrier $B$ (fraction of initial)",
    "maturity": r"Maturity $T$ (years)",
}
SYMBOLS = {"sigma": r"$\sigma$", "rho": r"$\rho$", "rate": r"$r$", "div": r"$q$"}


@dataclass(frozen=True)
class RunConfig:
    log2_draws: int = 21
    paths_per_draw: int = 256  # antithetic: 128 pairs per draw
    train_margin: float = 0.05  # training box = domain widened by 5% of each range per side
    arch: Architecture = Architecture(width=256, depth=4)
    train: TrainConfig = TrainConfig(max_epochs=110, max_seconds=330.0)
    n_test: int = 512
    test_paths: int = 1_000_000
    greek_points: int = 20
    greek_paths: int = 1_000_000
    extrap_paths: int = 1_000_000
    named_point_paths: int = 1_000_000
    slice_step: int = 1
    speed_repeats: int = 7
    device: str = field(default_factory=pick_device)


QUICK = RunConfig(
    log2_draws=12,
    paths_per_draw=16,
    arch=Architecture(width=32, depth=2),
    train=TrainConfig(batch_size=512, max_epochs=30, stop_patience=10, max_seconds=30.0),
    n_test=16,
    test_paths=4096,
    greek_points=2,
    greek_paths=8192,
    extrap_paths=4096,
    named_point_paths=4096,
    slice_step=5,
    speed_repeats=2,
    device="cpu",
)


class Outputs:
    """Repository locations by default; everything under `root` when one is given."""

    def __init__(self, root: Path | None):
        self.root = root
        self.model_dir = (root if root is not None else RESULTS) / "surrogate"

    def figure(self, name: str) -> Path:
        if self.root is None:
            return figure_path(name)
        (self.root / "figures").mkdir(parents=True, exist_ok=True)
        return self.root / "figures" / name

    def metrics_path(self) -> Path:
        return (METRICS if self.root is None else self.root / "metrics") / "surrogate.json"

    def metrics(self, data: dict) -> Path:
        if self.root is None:
            return save_metrics("surrogate", data)
        path = self.metrics_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, sort_keys=True, default=float) + "\n")
        return path


def point(**overrides) -> np.ndarray:
    p = {**BASE_POINT, **overrides}
    return np.array([[p[f] for f in FEATURES]], dtype=float)


def hardware() -> dict:
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except OSError:
        cpu = ""
    return {
        "cpu": cpu or platform.processor(),
        "logical_cores": os.cpu_count(),
        "torch_cpu_threads": torch.get_num_threads(),
        "mps_available": bool(torch.backends.mps.is_available()),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }


def fit_model(cfg: RunConfig, domain: Domain, box: Domain, out: Outputs) -> tuple[SurrogateMLP, dict]:
    n_draws = 2**cfg.log2_draws
    t0 = time.perf_counter()
    x = sobol_params(n_draws, SEEDS["train_design"], box)
    y, var = training_labels(x, cfg.paths_per_draw, SEEDS["train_paths"], device=cfg.device)
    label_seconds = time.perf_counter() - t0
    print(f"labels: {n_draws} draws x {cfg.paths_per_draw} paths in {label_seconds:.1f}s", flush=True)

    y_mean, y_std = y.mean(axis=0), y.std(axis=0)
    model = SurrogateMLP(domain.lo, domain.hi, y_mean, y_std, cfg.arch)
    fit = train_surrogate(model, x, y, cfg.train, cfg.device)
    val_idx, hist = fit.pop("val_index"), fit.pop("history")
    best = fit["best_epoch"] - 1
    val_mse = np.array([hist["val_loss_A"][best], hist["val_loss_K"][best]])
    floor = (var[val_idx] / y_std**2).mean(axis=0)  # label-noise part of the validation MSE
    print(f"training: {fit['epochs_run']} epochs, best {fit['best_epoch']}, {fit['train_seconds']:.0f}s", flush=True)

    training = {
        "n_draws": n_draws,
        "design": "scrambled Sobol over the training box, T = 2 + floor(7 u)",
        "paths_per_draw": cfg.paths_per_draw,
        "antithetic_pairs_per_draw": cfg.paths_per_draw // 2,
        "label_dtype": "float32",
        "label_device": cfg.device,
        "label_seconds": label_seconds,
        "label_noise_se": {"A_bp": float(np.sqrt(var[:, 0].mean()) * BP), "K_bp": float(np.sqrt(var[:, 1].mean()) * BP)},
        "differential_labels": False,
        "loss": "MSE on standardised [A, K], equal weights",
        "optimizer": "Adam",
        "config": asdict(cfg.train),
        "val_mse_standardised": {"A": float(val_mse[0]), "K": float(val_mse[1])},
        "val_label_noise_floor_standardised": {"A": float(floor[0]), "K": float(floor[1])},
        "val_note": "validation MSE on noisy labels sits at the label-noise floor; the network error is below the "
        "resolution of the validation set and is measured on the high-accuracy test set instead",
        **fit,
    }
    out.model_dir.mkdir(parents=True, exist_ok=True)
    save_surrogate(
        model,
        out.model_dir,
        {
            "features": list(FEATURES),
            "outputs": ["A (PV of redemption leg)", "K (PV of one unit of annual coupon rate)"],
            "domain": domain.as_dict(),
            "training_box": box.as_dict(),
            "product": product_description(),
            "training": training,
            "val_loss_history": hist["val_loss"],
            "lr_history": hist["lr"],
            "seeds": SEEDS,
            "generated_by": GENERATED_BY,
        },
    )
    return model.cpu().eval(), training


def build_test_set(cfg: RunConfig, domain: Domain, out: Outputs, reuse: bool) -> tuple[dict, float, bool]:
    path = out.model_dir / "test_set.npz"
    if reuse and path.exists():
        d = dict(np.load(path))
        if int(d["paths"]) == cfg.test_paths and d["x"].shape[0] == cfg.n_test:
            return d, float(d["seconds"]), True
    t0 = time.perf_counter()
    x = sobol_params(cfg.n_test, SEEDS["test_design"], domain)
    coupon = np.random.default_rng(SEEDS["test_coupons"]).uniform(0.0, 0.20, cfg.n_test)
    mc = mc_legs(x, cfg.test_paths, SEEDS["test_paths"])
    seconds = time.perf_counter() - t0
    d = {"x": x, "coupon": coupon, "paths": np.array(cfg.test_paths), "seconds": np.array(seconds), **mc}
    out.model_dir.mkdir(parents=True, exist_ok=True)
    np.savez(path, **d)
    print(f"test set: {cfg.n_test} points x {cfg.test_paths} paths in {seconds:.0f}s", flush=True)
    return d, seconds, False


def accuracy(model: SurrogateMLP, test: dict, domain: Domain) -> tuple[dict, dict, np.ndarray]:
    pred = predict(model, test["x"])
    errs = test_errors(pred, test, test["coupon"], TARGET_PRICE)
    b = boundary_mask(test["x"], domain, 0.10)
    by_t = {}
    for t in np.unique(test["x"][:, -1]).astype(int):
        m = test["x"][:, -1] == t
        by_t[str(t)] = {k: {"n": int(m.sum()), "rmse": s["rmse"], "rmse_noise_adjusted": s["rmse_noise_adjusted"]}
                        for k, s in summarise(errs, m).items()}
    res = {
        "all": summarise(errs),
        "interior": summarise(errs, ~b),
        "boundary": summarise(errs, b),
        "n_interior": int((~b).sum()),
        "n_boundary": int(b.sum()),
        "by_maturity": by_t,
        "fair_coupon_mc_range": [float(np.min((TARGET_PRICE - test["A"]) / test["K"])),
                                 float(np.max((TARGET_PRICE - test["A"]) / test["K"]))],
    }
    return res, errs, pred


def extrapolation(model: SurrogateMLP, cfg: RunConfig, domain: Domain) -> dict:
    lo, hi = dict(zip(FEATURES, domain.lo)), dict(zip(FEATURES, domain.hi))
    seed = SEEDS["extrapolation_paths"]
    slices = {}
    for name, grid in SLICES.items():
        vals = grid[:: cfg.slice_step]
        if cfg.slice_step > 1:
            vals = np.unique(np.concatenate([vals, grid[[0, -1]]]))
        x = np.concatenate([point(**{name: v}) for v in vals])
        mc = mc_legs(x, cfg.extrap_paths, seed)
        seed += len(vals)
        e = test_errors(predict(model, x), mc, np.full(len(vals), EXTRAP_COUPON), TARGET_PRICE)
        outside = (vals < lo[name] - 1e-12) | (vals > hi[name] + 1e-12)
        pe, ps = e["price"]
        slices[name] = {
            "values": vals.tolist(),
            "outside_domain": outside.tolist(),
            "mc_price": (mc["A"] + EXTRAP_COUPON * mc["K"]).tolist(),
            "price_error_bp": pe.tolist(),
            "price_se_bp": ps.tolist(),
            "A_error_bp": e["A"][0].tolist(),
            "K_error_bp": e["K"][0].tolist(),
            "max_abs_price_error_inside_bp": float(np.abs(pe[~outside]).max()) if (~outside).any() else None,
            "max_abs_price_error_outside_bp": float(np.abs(pe[outside]).max()) if outside.any() else None,
        }
    named = {}
    xs = np.concatenate([point(**p) for p in NAMED_POINTS.values()])
    mc = mc_legs(xs, cfg.named_point_paths, seed)
    pred = predict(model, xs)
    e = test_errors(pred, mc, np.full(len(xs), EXTRAP_COUPON), TARGET_PRICE)
    for j, (name, p) in enumerate(NAMED_POINTS.items()):
        named[name] = {
            "inputs": {**BASE_POINT, **p},
            "mc_A": float(mc["A"][j]),
            "mc_K": float(mc["K"][j]),
            **{f"{k}_error_bp": float(v[0][j]) for k, v in e.items()},
            **{f"{k}_se_bp": float(v[1][j]) for k, v in e.items()},
        }
    base = point()
    mc0 = mc_legs(base, cfg.named_point_paths, seed + 100)
    e0 = test_errors(predict(model, base), mc0, np.array([EXTRAP_COUPON]), TARGET_PRICE)
    named["base_point"] = {"inputs": BASE_POINT, "mc_A": float(mc0["A"][0]), "mc_K": float(mc0["K"][0]),
                           **{f"{k}_error_bp": float(v[0][0]) for k, v in e0.items()},
                           **{f"{k}_se_bp": float(v[1][0]) for k, v in e0.items()}}
    return {
        "base_point": BASE_POINT,
        "coupon_for_price": EXTRAP_COUPON,
        "mc_paths_slices": cfg.extrap_paths,
        "mc_paths_points": cfg.named_point_paths,
        "slices": slices,
        "points": named,
    }


def mc_price(x: np.ndarray, n_paths: int, coupon: float, device: str, dtype: torch.dtype, chunk: int = 1_000_000) -> float:
    g = torch.Generator(device=device).manual_seed(SEEDS["speed_paths"])
    xt = torch.as_tensor(x, dtype=dtype, device=device)
    total, done = 0.0, 0
    while done < n_paths:
        m = min(chunk, n_paths - done)
        a, k = path_legs(xt, m, g)
        total += float((a + coupon * k).sum())
        done += m
    return total / n_paths


def matched_paths(cfg: RunConfig, price_rmse_adj_bp: float, price_se_bp: np.ndarray) -> tuple[int, bool]:
    """MC path count whose standard error equals the surrogate's noise-adjusted price RMSE, and whether the cap bound."""
    mean_var = float(np.mean(price_se_bp**2))
    n_match = int(np.ceil(cfg.test_paths * mean_var / max(price_rmse_adj_bp, 1e-9) ** 2 / 2) * 2)
    return min(max(n_match, 2), MAX_MATCHED_PATHS), n_match > MAX_MATCHED_PATHS  # cap: guard for a degenerate (clipped to zero) adjusted RMSE


def saved_speed(out: Outputs, cfg: RunConfig, mode: str, n_match: int) -> tuple[dict | None, float | None, str]:
    """The speed block of the existing metrics file, its stage seconds, and a reason; None when it does not describe this measurement."""
    path = out.metrics_path()
    try:
        prev = json.loads(path.read_text())
        block = prev["speed"]
        arch = prev["architecture"]
    except (OSError, ValueError, KeyError) as exc:
        return None, None, f"no usable speed block in {path} ({type(exc).__name__})"
    checks = {
        "mode": prev.get("mode") == mode,
        "repeats": block.get("mc_repeats") == cfg.speed_repeats,
        "timing point": block.get("timing_point") == BASE_POINT and block.get("coupon") == EXTRAP_COUPON,
        "architecture": all(arch.get(k) == v for k, v in asdict(cfg.arch).items()),
        "matched path count": block.get("mc_matched_paths") == n_match,
    }
    stale = [k for k, ok in checks.items() if not ok]
    if stale:
        return None, None, f"the saved speed block differs in: {', '.join(stale)}"
    t = prev.get("timings_seconds", {})
    seconds = t.get("speed", t.get("reused_not_in_total", {}).get("speed"))
    return block, seconds, "reused"


def speed(model: SurrogateMLP, cfg: RunConfig, test: dict, n_match: int, n_match_capped: bool) -> dict:
    x1 = point()
    reps = cfg.speed_repeats
    mps = torch.backends.mps.is_available()
    sync = torch.mps.synchronize if mps else None
    nn_single_reps, nn_batch_reps = max(20, 30 * reps), max(5, 3 * reps)
    res: dict = {"timing_point": BASE_POINT, "coupon": EXTRAP_COUPON,
                 "timing": "best (minimum) of N repeats after a warm-up call",
                 "mc_repeats": reps, "nn_single_repeats": nn_single_reps, "nn_batch_repeats": nn_batch_reps,
                 "load_average_1m_before": os.getloadavg()[0],
                 "mc_matched_paths": n_match, "mc_matched_capped": n_match_capped,
                 "mc_matched_definition": "test_paths * mean(test price SE^2) / (noise-adjusted price RMSE)^2, "
                 f"at most {MAX_MATCHED_PATHS}",
                 "mc_dtype_note": "float64 CPU is the reference pricer; float32 CPU is timed as well so that the MC and "
                 "the float32 network are compared at the same precision; the MC price SE at the timing point is given "
                 "for each path count (the 100k MC is less accurate than the surrogate, the matched MC equally accurate)",
                 "nn_dtype": "float32"}
    for label, n in (("100k", 100_000), ("matched", n_match)):
        res[f"mc_{label}_cpu_float64_s"] = timed(lambda n=n: mc_price(x1, n, EXTRAP_COUPON, "cpu", torch.float64), reps)
        res[f"mc_{label}_cpu_float32_s"] = timed(lambda n=n: mc_price(x1, n, EXTRAP_COUPON, "cpu", torch.float32), reps)
        if mps:
            res[f"mc_{label}_mps_float32_s"] = timed(lambda n=n: mc_price(x1, n, EXTRAP_COUPON, "mps", torch.float32), reps, sync)
        leg = mc_legs(x1, n, SEEDS["speed_paths"])
        var_price = leg["var_A"][0] + EXTRAP_COUPON**2 * leg["var_K"][0] + 2 * EXTRAP_COUPON * leg["cov_AK"][0]
        res[f"mc_{label}_price_se_bp"] = float(np.sqrt(max(var_price, 0.0)) * BP)

    model = model.cpu().eval()
    xb = np.resize(test["x"], (10_000, len(FEATURES)))
    cb = np.resize(test["coupon"], 10_000)
    with torch.no_grad():
        x1t = torch.as_tensor(x1, dtype=torch.float32)
        c1 = torch.tensor([EXTRAP_COUPON], dtype=torch.float32)
        res["nn_single_cpu_s"] = timed(lambda: model.price(x1t, c1), nn_single_reps)
        xbt, cbt = torch.as_tensor(xb, dtype=torch.float32), torch.as_tensor(cb, dtype=torch.float32)
        res["nn_batch10k_cpu_s"] = timed(lambda: model.price(xbt, cbt), nn_batch_reps)
        if mps:
            mm = model.to("mps")
            x1m, c1m = x1t.to("mps"), c1.to("mps")
            xbm, cbm = xbt.to("mps"), cbt.to("mps")
            res["nn_single_mps_s"] = timed(lambda: mm.price(x1m, c1m), nn_single_reps, sync)
            res["nn_batch10k_mps_s"] = timed(lambda: mm.price(xbm, cbm), nn_batch_reps, sync)
            model.cpu()
    res["nn_batch10k_cpu_per_price_s"] = res["nn_batch10k_cpu_s"] / 10_000
    if mps:
        res["nn_batch10k_mps_per_price_s"] = res["nn_batch10k_mps_s"] / 10_000
    best_nn_batch = min(res["nn_batch10k_cpu_per_price_s"], res.get("nn_batch10k_mps_per_price_s", np.inf))
    res["speedup"] = {
        "mc_100k_cpu_over_nn_single_cpu": res["mc_100k_cpu_float64_s"] / res["nn_single_cpu_s"],
        "mc_100k_cpu_float32_over_nn_single_cpu": res["mc_100k_cpu_float32_s"] / res["nn_single_cpu_s"],
        "mc_100k_cpu_over_nn_batch_cpu_per_price": res["mc_100k_cpu_float64_s"] / res["nn_batch10k_cpu_per_price_s"],
        "mc_matched_cpu_over_nn_single_cpu": res["mc_matched_cpu_float64_s"] / res["nn_single_cpu_s"],
        "mc_matched_cpu_float32_over_nn_single_cpu": res["mc_matched_cpu_float32_s"] / res["nn_single_cpu_s"],
        "mc_matched_cpu_over_nn_batch_cpu_per_price": res["mc_matched_cpu_float64_s"] / res["nn_batch10k_cpu_per_price_s"],
    }
    if mps:
        res["speedup"]["mc_100k_mps_over_nn_batch_best_per_price"] = res["mc_100k_mps_float32_s"] / best_nn_batch
        res["speedup"]["mc_matched_mps_over_nn_batch_best_per_price"] = res["mc_matched_mps_float32_s"] / best_nn_batch
    res["load_average_1m_after"] = os.getloadavg()[0]
    res["hardware"] = hardware()
    return res


def greeks(model: SurrogateMLP, cfg: RunConfig, domain: Domain) -> dict:
    inner = domain.resized(-0.10)  # bumps stay inside the domain
    x = sobol_params(32, SEEDS["greek_design"], inner)[: cfg.greek_points]
    coupon = np.random.default_rng(SEEDS["greek_coupons"]).uniform(0.0, 0.20, x.shape[0])
    t0 = time.perf_counter()
    nn = network_greeks(model, x, coupon)
    fd, fd_se = fd_greeks(x, coupon, BUMPS, cfg.greek_paths, SEEDS["greek_paths"])
    seconds = time.perf_counter() - t0
    h = np.array(list(BUMPS.values()))
    nn_bp, fd_bp, se_bp = nn * h * BP, fd * h * BP, fd_se * h * BP
    out = {
        "n_points": int(x.shape[0]),
        "design": "scrambled Sobol over the domain shrunk by 10% of each range per side",
        "coupon": "uniform in [0, 0.20] per point, price = A + c K",
        "units": "bp of notional per bump: autodiff dV/dx * h versus MC (V(x+h) - V(x-h)) / 2",
        "bumps": {k: {"size": v, "label": BUMP_LABELS[k]} for k, v in BUMPS.items()},
        "mc_paths_per_valuation": cfg.greek_paths,
        "common_random_numbers": True,
        "seconds": seconds,
        "points": x.tolist(),
        "coupons": coupon.tolist(),
    }
    for j, name in enumerate(BUMPS):
        err = nn_bp[:, j] - fd_bp[:, j]
        out[name] = {
            "nn_bp": nn_bp[:, j].tolist(),
            "mc_fd_bp": fd_bp[:, j].tolist(),
            "mc_fd_se_bp": se_bp[:, j].tolist(),
            "mean_abs_mc_fd_bp": float(np.abs(fd_bp[:, j]).mean()),
            "error": error_stats(err, se_bp[:, j]),
            "relative_rmse": float(np.sqrt(np.mean(err**2)) / np.sqrt(np.mean(fd_bp[:, j] ** 2))),
            "correlation": float(np.corrcoef(nn_bp[:, j], fd_bp[:, j])[0, 1]) if x.shape[0] > 2 else None,
        }
    return out


# Figures


def fig_pred_vs_mc(test: dict, pred: np.ndarray, domain: Domain, path: Path) -> None:
    b = boundary_mask(test["x"], domain, 0.10)
    c_mc = (TARGET_PRICE - test["A"]) / test["K"]
    c_nn = (TARGET_PRICE - pred[:, 0]) / pred[:, 1]
    panels = [
        (test["A"] * 100, pred[:, 0] * 100, "A, MC (% of notional)", "A, surrogate (% of notional)"),
        (test["K"], pred[:, 1], "K, MC (years)", "K, surrogate (years)"),
        (c_mc * 100, c_nn * 100, "Coupon, MC (% p.a.)", "Coupon, surrogate (% p.a.)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(TWO_COL[0], 2.5))
    for ax, (xm, yn, xl, yl) in zip(axes, panels):
        lo, hi = min(xm.min(), yn.min()), max(xm.max(), yn.max())
        ax.plot([lo, hi], [lo, hi], color=GREY, linewidth=0.6, zorder=1)
        ax.scatter(xm[b], yn[b], s=3, color=GREY, linewidths=0, zorder=2)
        ax.scatter(xm[~b], yn[~b], s=3, color=INDIGO, linewidths=0, zorder=3)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
    # the clouds lie on the diagonal: the empty upper-left corner takes the two class names
    axes[0].text(0.05, 0.90, "near an edge", transform=axes[0].transAxes, color=GREY, ha="left", va="top", fontsize=7.5)
    axes[0].text(0.05, 0.80, "interior", transform=axes[0].transAxes, color=INDIGO, ha="left", va="top", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_error_hist(errs: dict, path: Path) -> None:
    """Surrogate minus MC on the test set, against the spread the MC label noise alone would give.

    The coupon panel is the coupon solved for the target model value.
    """
    labels = {"A": "Error on A (bp)", "K": "Error on K (bp)", "price": "Price error (bp)", "coupon_98": "Coupon error (bp p.a.)"}
    fig, axes = plt.subplots(2, 2, figsize=(5.6, 4.2))
    for ax, (k, xl) in zip(axes.ravel(), labels.items()):
        e, se = errs[k]
        lim = np.quantile(np.abs(e), 0.995) * 1.1
        bins = np.linspace(-lim, lim, 41)
        ax.hist(np.clip(e, -lim, lim), bins=bins, color=INDIGO, alpha=0.55, edgecolor="white", linewidth=0.3)
        s = np.sqrt(np.mean(se**2))
        g = np.linspace(-lim, lim, 400)
        density = lambda u: e.size * (bins[1] - bins[0]) * np.exp(-0.5 * (u / s) ** 2) / (s * np.sqrt(2 * np.pi))  # noqa: E731
        ax.plot(g, density(g), color=INK, linewidth=1.0)
        ax.annotate(f"MC noise\nsd {s:.1f}", xy=(0.75 * s, density(0.75 * s)), xytext=(0.97, 0.94), textcoords="axes fraction", ha="right", va="top",
                    fontsize=7.5, linespacing=1.3, arrowprops={"arrowstyle": "-", "color": INK, "linewidth": 0.5, "shrinkA": 2, "shrinkB": 1, "relpos": (0.0, 0.5)})
        ax.set_xlabel(xl)
    for ax in axes[:, 0]:
        ax.set_ylabel("Test points")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_extrapolation(ext: dict, domain: Domain, path: Path) -> None:
    lo, hi = dict(zip(FEATURES, domain.lo)), dict(zip(FEATURES, domain.hi))
    fig, axes = plt.subplots(2, 3, figsize=(TWO_COL[0], 4.4))
    names = [name for name in SLICES if name in ext["slices"]]  # the metrics file stores the slices sorted by name
    for ax, name in zip(axes.ravel(), names):
        s = ext["slices"][name]
        v = np.array(s["values"])
        e, se = np.array(s["price_error_bp"]), np.array(s["price_se_bp"])
        # dotted edges rather than a shaded span, so that the noise band keeps one colour
        for edge in (lo[name], hi[name]):
            ax.axvline(edge, color=GREY, linewidth=0.6, linestyle=":", zorder=1)
        ax.fill_between(v, -2 * se, 2 * se, color=INDIGO, alpha=0.15, linewidth=0)
        ax.axhline(0, color=GREY, linewidth=0.6)
        ax.plot(v, e, color=INDIGO, linewidth=1.0, marker="o", markersize=2.0)
        ax.set_xlabel(AXIS_LABELS[name])
    first, name = axes[0, 0], names[0]
    first.text(0.5 * (lo[name] + hi[name]), 0.95, "training\ndomain", transform=first.get_xaxis_transform(), ha="center", va="top", fontsize=7, linespacing=1.3)
    s = ext["slices"][name]
    v, se = np.array(s["values"]), np.array(s["price_se_bp"])
    i = int(np.argmin(np.abs(v - (lo[name] + 0.75 * (hi[name] - lo[name])))))
    first.annotate(r"$\pm$2 MC s.e.", xy=(v[i], 2 * se[i]), xytext=(v[i], 0.27), textcoords=("data", "axes fraction"), ha="center", va="bottom", fontsize=7,
                   arrowprops={"arrowstyle": "-", "color": INK, "linewidth": 0.5, "shrinkA": 1, "shrinkB": 0})
    for ax in axes[:, 0]:
        ax.set_ylabel(f"Price error at {EXTRAP_COUPON:.0%} (bp)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_greeks(g: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(5.6, 4.6))
    for ax, name in zip(axes.ravel(), BUMPS):
        fd, nn, se = (np.array(g[name][k]) for k in ("mc_fd_bp", "nn_bp", "mc_fd_se_bp"))
        lo, hi = min(fd.min(), nn.min()), max(fd.max(), nn.max())
        pad = 0.05 * (hi - lo + 1e-9)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=GREY, linewidth=0.6)
        ax.errorbar(fd, nn, xerr=2 * se, fmt="o", markersize=2.5, color=INDIGO, ecolor=INK, elinewidth=0.5, capsize=0)
        ax.text(0.04, 0.95, f"{SYMBOLS[name]}, {BUMP_LABELS[name]}", transform=ax.transAxes, ha="left", va="top", fontsize=7.5)
    for ax in axes[1, :]:
        ax.set_xlabel("MC finite difference (bp)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Surrogate autodiff (bp)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def product_description() -> dict:
    return {
        "underlying": f"worst-of {N_ASSETS} assets, identical vol sigma and dividend yield q, equal pairwise correlation rho",
        "model": "multi-asset Black-Scholes, flat rate r, exact log-normal sampling at annual observation dates",
        "observations": "annual, t_i = 1..T",
        "autocall_trigger": AUTOCALL_TRIGGER,
        "first_call_year": 1,
        "coupon_barrier": COUPON_BARRIER,
        "memory": True,
        "protection": "European barrier B observed at maturity; below it the investor receives the worst-of performance",
        "discounting": "DF_i = exp(-r t_i), no funding spread, no payment lag",
        "price": "A + c K per unit of notional; coupon for target P is (P - A) / K",
    }


def assumptions(cfg: RunConfig, box: Domain) -> list[str]:
    return [
        "Stylised Black-Scholes family (flat vol, rate and dividend yield; identical vol and dividend yield for the three "
        "assets; equal pairwise correlation), not calibrated to market data: the surrogate replicates this pricer, "
        "not the local-volatility engine.",
        "Continuous dividend yield (no discrete dividends), no issuer funding spread, no payment lag, annual observations, "
        "trigger 100% from year 1, coupon barrier 80% with memory: fixed product terms of the family.",
        f"Training box = domain widened by {cfg.train_margin:.0%} of each continuous range per side "
        f"(sigma {box.sigma[0]:.4f}-{box.sigma[1]:.4f}, rho {box.rho[0]:.2f}-{box.rho[1]:.2f}, "
        f"r {box.rate[0]:.4f}-{box.rate[1]:.4f}, q {box.div[0]:.4f}-{box.div[1]:.4f}, B {box.barrier[0]:.2f}-{box.barrier[1]:.2f}; "
        "T unchanged) to limit edge effects; accuracy is reported on the domain only.",
        f"Training labels are sample averages over {cfg.paths_per_draw} antithetic paths per parameter draw (Huge and Savine "
        "sample-based labels); the regression learns their conditional expectation. Pathwise differential labels are not "
        "used: the payoff is discontinuous (autocall and coupon digitals, protection barrier), so pathwise derivatives "
        "miss the jump terms and are biased.",
        f"Test labels are Monte Carlo estimates ({cfg.test_paths} antithetic paths, float64); the noise-adjusted RMSE "
        "assumes test-label noise independent of the surrogate error.",
        "Boundary point: any input within 10% of its range width from an edge; for the integer T this means T = 2 or T = 8.",
        "Monte Carlo timings use this module's torch simulator (exact annual sampling, no time stepping, vectorised); a "
        "time-stepped local-volatility engine would be slower, so the speed-ups are conservative for that case.",
        "Network Greeks come from a network trained on values only; their accuracy is measured, not guaranteed. MC "
        "finite differences are central, with common random numbers, and carry an O(h^2) bias and the noise of "
        "discontinuous payoffs.",
    ]


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="tiny sizes for the smoke test")
    ap.add_argument("--output", type=Path, default=None, help="write everything under this directory")
    ap.add_argument("--reuse-model", action="store_true", help="load the saved model instead of training")
    ap.add_argument("--reuse-test-set", action="store_true", help="load the cached test set when sizes match")
    ap.add_argument("--reuse-speed", action="store_true", help="keep the speed block of the existing metrics file when it describes the same measurement")
    args = ap.parse_args(argv)

    cfg = QUICK if args.quick else RunConfig()
    if args.quick and args.output is None:
        args.output = Path(tempfile.mkdtemp(prefix="surrogate_quick_"))
    out = Outputs(args.output)
    torch.manual_seed(0)
    domain = Domain()
    box = domain.resized(cfg.train_margin)
    timings = {}  # wall-clock seconds of the stages run by this invocation; "total" is the whole invocation
    reused_stages = {}  # seconds of stages reused from the earlier invocation that produced the cache: not in "total"
    t_all = time.perf_counter()

    t = time.perf_counter()
    reused_model = bool(args.reuse_model and (out.model_dir / "model.pt").exists())
    if reused_model:
        model, info = load_surrogate(out.model_dir)
        training = info["training"]
        reused_stages["training_labels"] = training.get("label_seconds")
        reused_stages["training_fit"] = training.get("train_seconds")
    else:
        model, training = fit_model(cfg, domain, box, out)
    timings["model_load" if reused_model else "training_stage"] = time.perf_counter() - t

    t = time.perf_counter()
    test, test_mc_seconds, reused = build_test_set(cfg, domain, out, args.reuse_test_set)
    if reused:
        timings["test_set_load"] = time.perf_counter() - t
        reused_stages["test_set_mc"] = test_mc_seconds
    else:
        timings["test_set_mc"] = test_mc_seconds
    t = time.perf_counter()
    acc, errs, pred = accuracy(model, test, domain)
    timings["accuracy"] = time.perf_counter() - t
    print("accuracy (bp):", {k: round(v["rmse"], 2) for k, v in acc["all"].items()}, flush=True)

    t = time.perf_counter()
    ext = extrapolation(model, cfg, domain)
    timings["extrapolation"] = time.perf_counter() - t

    t = time.perf_counter()
    n_match, n_match_capped = matched_paths(cfg, acc["all"]["price"]["rmse_noise_adjusted"], errs["price"][1])
    spd, prev_speed_seconds, why = (None, None, "not requested") if not args.reuse_speed else saved_speed(out, cfg, "quick" if args.quick else "full", n_match)
    reused_speed = spd is not None
    if args.reuse_speed:
        print(f"speed: {why}" + ("" if reused_speed else "; timing again"), flush=True)
    if reused_speed:
        timings["speed_load"] = time.perf_counter() - t
        reused_stages["speed"] = prev_speed_seconds
    else:
        spd = speed(model, cfg, test, n_match, n_match_capped)
        timings["speed"] = time.perf_counter() - t

    g = greeks(model, cfg, domain)
    timings["greeks"] = g["seconds"]

    t = time.perf_counter()
    fig_pred_vs_mc(test, pred, domain, out.figure("surrogate_pred_vs_mc.png"))
    fig_error_hist(errs, out.figure("surrogate_error_hist.png"))
    fig_extrapolation(ext, domain, out.figure("surrogate_extrapolation.png"))
    fig_greeks(g, out.figure("surrogate_greeks.png"))
    timings["figures"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - t_all
    timings["reused_not_in_total"] = reused_stages
    timings["definition"] = (
        "wall-clock seconds of the stages run by this invocation; 'total' is the wall time of the whole invocation. Stages reused from the earlier "
        "invocation that wrote the cache (--reuse-model: label generation and fit; --reuse-test-set: test-set Monte Carlo; --reuse-speed: the speed timings) are replaced by their load "
        "time ('model_load', 'test_set_load') and listed under 'reused_not_in_total' with the seconds they took when they ran; they are not part of 'total'."
    )

    metrics = {
        "generated_by": GENERATED_BY,
        "mode": "quick" if args.quick else "full",
        "reused_model": reused_model,
        "reused_speed": reused_speed,
        "reference": "Huge and Savine (2020), Differential Machine Learning",
        "product": product_description(),
        "features": list(FEATURES),
        "domain": domain.as_dict(),
        "training_box": box.as_dict(),
        "architecture": {
            **asdict(cfg.arch),
            "n_parameters": int(sum(p.numel() for p in model.net.parameters())),
            "inputs": "(sigma, sqrt(1 - rho), r, q, B, T) mapped affinely to [-1, 1] over the domain; T enters as a "
            "number; sqrt(1 - rho) removes the square-root singularity of worst-of prices at rho = 1",
            "outputs": "[A, K], standardised with the training label mean and sd",
        },
        "training": training,
        "test_set": {
            "n_points": int(test["x"].shape[0]),
            "design": "scrambled Sobol over the domain (seed independent of training), T = 2 + floor(7 u)",
            "paths_per_point": int(test["paths"]),
            "antithetic": True,
            "dtype": "float64, CPU",
            "seed": "seed + point index, independent across points",
            "coupon": "uniform in [0, 0.20] per point for the price error",
            "seconds": float(test["seconds"]),
            "reused_cache": reused,
        },
        "accuracy_bp": acc,
        "extrapolation": ext,
        "speed": spd,
        "greeks": g,
        "timings_seconds": timings,
        "seeds": SEEDS,
        "assumptions": assumptions(cfg, box),
    }
    path = out.metrics(metrics)
    print(f"metrics -> {path} (total {timings['total']:.0f}s)", flush=True)
    return metrics


if __name__ == "__main__":
    main()
