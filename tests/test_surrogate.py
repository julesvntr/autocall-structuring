import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from autocall.product import AutocallSpec, cashflow_components as product_cashflows, decompose_price
from autocall.surrogate.data import Domain, boundary_mask, mc_legs, sobol_params, training_labels
from autocall.surrogate.evaluate import error_stats
from autocall.surrogate.evaluate import test_errors as point_errors  # alias: not a pytest test
from autocall.surrogate.model import SurrogateMLP, load_surrogate
from autocall.surrogate.payoff import cashflow_components, discounted_legs
from autocall.surrogate.simulate import equicorrelate, sample_basket, simulate_bs_basket

ROOT = Path(__file__).resolve().parents[1]


def _grid_paths(n, n_max, seed):
    """Random paths rounded to a 0.05 grid, so ties at 80%, 100% and B occur often."""
    rng = np.random.default_rng(seed)
    perf = np.exp(np.cumsum(rng.normal(-0.05, 0.25, (n, n_max)), axis=1))
    return np.round(perf / 0.05) * 0.05


@pytest.mark.parametrize("memory", [True, False])
def test_payoff_matches_product_exactly(memory):
    n, n_max = 30_000, 8
    perf = _grid_paths(n, n_max, 1)
    rng = np.random.default_rng(2)
    mat = rng.integers(1, n_max + 1, n)
    barrier = rng.choice([0.40, 0.55, 0.60, 0.65, 0.80], n)
    red, units, end = (t.numpy() for t in cashflow_components(
        torch.tensor(perf), torch.tensor(mat), torch.tensor(barrier), memory=memory))
    assert (units >= 2).sum() > 1000 if memory else units.max() == 1  # memory catch-ups exercised
    assert ((red > 0) & (red < 1)).sum() > 500  # capital losses exercised
    assert (perf == 0.80).sum() > 1000 and (perf == 1.00).sum() > 1000  # ties at the barriers
    for t in range(1, n_max + 1):
        for b in np.unique(barrier):
            m = (mat == t) & (barrier == b)
            ref = product_cashflows(perf[m, :t], AutocallSpec(maturity_years=t, protection_barrier=float(b), memory=memory))
            np.testing.assert_array_equal(red[m, :t], ref.redemption)
            np.testing.assert_array_equal(units[m, :t], ref.coupon_units)
            np.testing.assert_array_equal(end[m], ref.end_obs)
            assert not red[m, t:].any() and not units[m, t:].any()


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_payoff_edge_cases_both_dtypes(dtype):
    """Hand-checked cases: memory catch-up, loss at maturity after missed coupons, ties at 80%, 100%
    and B, a call on the first date, and observations after a sample's maturity that would have
    called (padding must stay zero). Float32 perf with the barrier passed in float32."""
    perf = np.array([
        [0.70, 0.75, 0.85, 1.20, 1.30],  # two misses, 3 units at i=2, called at i=3
        [0.70, 0.75, 0.50, 1.20, 1.30],  # T=3: no coupon ever, 50% < B at maturity, later calls ignored
        [0.70, 0.79, 0.80, 0.59, 0.61],  # tie at 80% pays 3 units; T=4: 0.59 < B = 0.60 -> 0.59
        [1.00, 0.80, 0.80, 0.80, 0.80],  # tie at 100%: coupon and call on the first date
        [0.99, 0.99, 0.99, 0.99, 0.99],  # never called, coupon every year, full redemption
    ], dtype=dtype)
    for t_mat, b in ((5, 0.60), (3, 0.60), (4, 0.60), (2, 0.80), (1, 0.40)):
        red, units, end = (v.numpy() for v in cashflow_components(
            torch.tensor(perf), torch.tensor(t_mat), torch.tensor(np.array(b, dtype=dtype))))
        ref = product_cashflows(perf[:, :t_mat].astype(np.float64), AutocallSpec(maturity_years=t_mat, protection_barrier=b))
        np.testing.assert_array_equal(red[:, :t_mat].astype(np.float64), ref.redemption)
        np.testing.assert_array_equal(units[:, :t_mat].astype(np.float64), ref.coupon_units)
        np.testing.assert_array_equal(end, ref.end_obs)
        assert not red[:, t_mat:].any() and not units[:, t_mat:].any()
    b60 = torch.tensor(np.array(0.6, dtype=dtype))
    red, units, end = (v.numpy() for v in cashflow_components(torch.tensor(perf), torch.tensor(5), b60))
    assert units[0].tolist() == [0, 0, 3, 1, 0] and red[0].tolist() == [0, 0, 0, 1, 0] and end[0] == 3
    assert units[2].tolist() == [0, 0, 3, 0, 0] and red[2, 4] == 1 and end[2] == 4  # 0.61 >= B but < 80%: no coupon
    assert units[3].tolist() == [1, 0, 0, 0, 0] and red[3].tolist() == [1, 0, 0, 0, 0] and end[3] == 0
    red3, _, end3 = (v.numpy() for v in cashflow_components(torch.tensor(perf), torch.tensor(3), b60))
    assert red3[1].tolist() == pytest.approx([0, 0, 0.5, 0, 0]) and end3[1] == 2


def test_discounted_legs_match_decompose_price():
    perf = _grid_paths(20_000, 6, 3)
    spec = AutocallSpec(maturity_years=6, protection_barrier=0.6)
    r = 0.027
    f64 = lambda v: torch.tensor(v, dtype=torch.float64)  # noqa: E731  (ties at B: same dtype as perf)
    a, k = discounted_legs(f64(perf), torch.tensor(6), f64(0.6), f64(r))
    ref = decompose_price(perf, spec, np.exp(-r * spec.obs_times()))
    assert a.mean().item() == pytest.approx(ref.redemption_leg, abs=1e-12)
    assert k.mean().item() == pytest.approx(ref.coupon_annuity, abs=1e-12)


@pytest.mark.parametrize("rho", [0.0, 0.6, -0.2])
def test_simulator_moments_and_correlation(rho):
    sigma, r, q, n_obs, n = 0.3, 0.02, 0.035, 4, 400_000
    g = torch.Generator().manual_seed(11)
    p = lambda v: torch.tensor([v], dtype=torch.float64)  # noqa: E731
    perf = sample_basket(p(sigma), p(rho), p(r), p(q), n_obs, n, g)[:, 0].numpy()  # (3, n, n_obs)
    t = np.arange(1, n_obs + 1)
    mean = perf.mean(axis=1)
    se = perf.std(axis=1) / np.sqrt(n)
    assert np.all(np.abs(mean - np.exp((r - q) * t)) < 5 * se)
    inc = np.diff(np.log(perf), axis=-1, prepend=0.0)  # yearly log returns
    assert inc.std(axis=1) == pytest.approx(np.full((3, n_obs), sigma), abs=3e-3)
    assert inc.mean(axis=1) == pytest.approx(np.full((3, n_obs), r - q - 0.5 * sigma**2), abs=1e-12)  # antithetic
    c = np.corrcoef(inc[:, :, 2])
    assert c[np.triu_indices(3, 1)] == pytest.approx([rho] * 3, abs=1e-2)
    half = n // 2  # antithetic layout: second half from -Z
    drift = r - q - 0.5 * sigma**2
    np.testing.assert_allclose(inc[:, half:] - drift, -(inc[:, :half] - drift), atol=1e-12)


def test_unit_correlation_gives_identical_assets_and_crn():
    z = torch.randn(3, 5, 7, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    x = equicorrelate(z, torch.tensor(1.0, dtype=torch.float64))
    np.testing.assert_allclose(x[0], x[1], atol=1e-14)
    np.testing.assert_allclose(x.std().item(), 1.0, atol=0.4)
    p = lambda v: torch.tensor([v], dtype=torch.float64)  # noqa: E731
    a = sample_basket(p(0.2), p(0.5), p(0.01), p(0.0), 3, 64, torch.Generator().manual_seed(5))
    b = sample_basket(p(0.2), p(0.5), p(0.01), p(0.0), 3, 64, torch.Generator().manual_seed(5))
    assert torch.equal(a, b)  # same seed and shape: common random numbers


def test_general_basket_twin_matches_design_conventions():
    corr = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]])
    sig, q, r = np.array([0.2, 0.3, 0.25]), np.array([0.01, 0.02, 0.03]), 0.015
    perf = simulate_bs_basket(sig, corr, r, q, [0.5, 1.0, 2.0], 400_000, seed=3)
    assert perf.shape == (3, 400_000, 3)
    se = perf[:, :, -1].std(axis=1) / np.sqrt(400_000)
    assert np.all(np.abs(perf[:, :, -1].mean(axis=1) - np.exp((r - q) * 2.0)) < 5 * se)
    lr = np.log(perf[:, :, 0])
    np.testing.assert_allclose(np.corrcoef(lr), corr, atol=1e-2)
    ones = simulate_bs_basket([0.2] * 3, np.ones((3, 3)), r, 0.0, [1.0, 2.0], 1000, seed=0)  # singular corr allowed
    np.testing.assert_allclose(ones[0], ones[2], rtol=1e-12)


def test_general_basket_twin_keeps_perfectly_correlated_assets_together_whatever_sign_eigh_gives_the_null_eigenvalues(monkeypatch):
    real_eigh = np.linalg.eigh

    def positive_noise(c):  # what some machines return for the two null eigenvalues of the all-ones matrix
        lam, vec = real_eigh(c)
        return np.where(np.abs(lam) < 1e-12, 1e-17, lam), vec

    monkeypatch.setattr(np.linalg, "eigh", positive_noise)
    ones = simulate_bs_basket([0.2] * 3, np.ones((3, 3)), 0.015, 0.0, [1.0, 2.0], 1000, seed=0)
    np.testing.assert_allclose(ones[0], ones[2], rtol=1e-12)
    np.testing.assert_allclose(ones[0], ones[1], rtol=1e-12)


def test_labels_unbiased_and_mc_reproducible():
    x = sobol_params(4, 0)
    ref = mc_legs(x, 200_000, 100)
    again = mc_legs(x, 200_000, 100)
    assert np.array_equal(ref["A"], again["A"]) and np.array_equal(ref["K"], again["K"])
    y, var = training_labels(x, 200_000, 7, dtype=torch.float64)
    se_a = np.sqrt(ref["var_A"] + var[:, 0])
    se_k = np.sqrt(ref["var_K"] + var[:, 1])
    assert np.all(np.abs(y[:, 0] - ref["A"]) < 5 * se_a)
    assert np.all(np.abs(y[:, 1] - ref["K"]) < 5 * se_k)


def test_antithetic_variance_calibrated():
    """Reported estimator variances are computed on antithetic pair averages (n/2 effective draws):
    they must match the spread of the estimates across independent seeds."""
    x = sobol_params(2, 9)
    runs = [mc_legs(x, 20_000, 500 + 2 * s) for s in range(80)]
    for leg in ("A", "K"):
        ratio = np.var([r[leg] for r in runs], axis=0, ddof=1) / np.mean([r[f"var_{leg}"] for r in runs], axis=0)
        assert np.all((0.55 < ratio) & (ratio < 1.6)), ratio  # chi2(79)/79 has sd 0.16
    ys, vs = zip(*(training_labels(x, 2_000, 700 + s, dtype=torch.float64) for s in range(80)))
    ratio = np.var(ys, axis=0, ddof=1) / np.mean(vs, axis=0)
    assert np.all((0.55 < ratio) & (ratio < 1.6)), ratio


def test_error_stats_and_delta_method():
    rng = np.random.default_rng(0)
    net, noise = rng.normal(0, 1.5, 4000), rng.normal(0, 2.0, 4000)
    s = error_stats(net + noise, np.full(4000, 2.0))
    assert s["rms_label_se"] == 2.0
    assert s["rmse_noise_adjusted"] == pytest.approx(np.sqrt(s["rmse"] ** 2 - 4.0), abs=1e-12)
    assert s["rmse_noise_adjusted"] == pytest.approx(1.5, abs=0.1)
    assert error_stats(np.full(10, 0.1), np.full(10, 1.0))["rmse_noise_adjusted"] == 0.0  # clipped to 0
    a, k, c = 0.7, 1.5, 0.08
    mc = {"A": [a], "K": [k], "var_A": [4e-8], "var_K": [1e-6], "cov_AK": [-1e-7]}
    mc = {key: np.array(v) for key, v in mc.items()}
    e = point_errors(np.array([[a + 1e-4, k - 2e-3]]), mc, np.array([c]), 0.98)
    assert e["price"][0][0] == pytest.approx((1e-4 - c * 2e-3) * 1e4)
    assert e["price"][1][0] == pytest.approx(np.sqrt(4e-8 + c**2 * 1e-6 - 2 * c * 1e-7) * 1e4)
    c_mc = (0.98 - a) / k
    assert e["coupon_98"][0][0] == pytest.approx(((0.98 - a - 1e-4) / (k - 2e-3) - c_mc) * 1e4)
    # delta method: dc = -(dA + c dK) / K
    assert e["coupon_98"][1][0] == pytest.approx(np.sqrt(4e-8 + c_mc**2 * 1e-6 - 2 * c_mc * 1e-7) / k * 1e4)


def test_design_and_boundary():
    d = Domain()
    x = sobol_params(1024, 5, d)
    assert set(np.unique(x[:, -1])) == set(range(2, 9))
    assert np.all(x >= d.lo) and np.all(x <= d.hi)
    assert boundary_mask(x, d).mean() == pytest.approx(1 - 0.8**5 * 5 / 7, abs=0.05)
    wide = d.resized(0.05)
    assert wide.rho == (-0.05, 1.0) and wide.sigma[0] == pytest.approx(0.0825)


def test_closed_form_coupon_inverts_price():
    d = Domain()
    model = SurrogateMLP(d.lo, d.hi, [0.8, 2.0], [0.1, 1.0])
    x = torch.as_tensor(sobol_params(16, 1, d), dtype=torch.float32)
    with torch.no_grad():
        c = model.coupon_for_price(x, 0.98)
        assert model.price(x, c).numpy() == pytest.approx(np.full(16, 0.98), abs=1e-5)


def test_quick_training_smoke(tmp_path):
    out = tmp_path / "run"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train_surrogate.py"), "--quick", "--output", str(out)],
        capture_output=True, text=True, timeout=600, cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    m = json.loads((out / "metrics" / "surrogate.json").read_text())
    assert m["mode"] == "quick" and m["generated_by"] == "scripts/train_surrogate.py" and m["assumptions"]
    for name in ("pred_vs_mc", "error_hist", "extrapolation", "greeks"):
        assert (out / "figures" / f"surrogate_{name}.png").stat().st_size > 10_000
    model, info = load_surrogate(out / "surrogate")
    hist = info["val_loss_history"]
    assert hist[-1] < 0.5 * hist[0]
    for k in ("A", "K", "price", "coupon_98"):
        assert np.isfinite(m["accuracy_bp"]["all"][k]["rmse"])
    assert m["speed"]["speedup"]["mc_100k_cpu_over_nn_single_cpu"] > 1

    def stages(t):  # seconds of the stages run by the invocation
        return {k: v for k, v in t.items() if isinstance(v, (int, float)) and k != "total"}

    t1 = m["timings_seconds"]
    assert {"training_stage", "test_set_mc"} <= set(t1) and t1["reused_not_in_total"] == {} and t1["definition"]
    assert sum(stages(t1).values()) <= t1["total"]

    # rerun on the cached model and test set: reused stages leave the total and are named as such
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train_surrogate.py"), "--quick", "--output", str(out), "--reuse-model", "--reuse-test-set"],
        capture_output=True, text=True, timeout=600, cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    m2 = json.loads((out / "metrics" / "surrogate.json").read_text())
    t2 = m2["timings_seconds"]
    assert m2["reused_model"] is True and m2["test_set"]["reused_cache"] is True
    assert {"model_load", "test_set_load"} <= set(t2) and not {"training_stage", "test_set_mc"} & set(t2)
    assert t2["reused_not_in_total"]["test_set_mc"] == pytest.approx(t1["test_set_mc"])
    assert set(t2["reused_not_in_total"]) == {"test_set_mc", "training_labels", "training_fit"}
    assert sum(stages(t2).values()) <= t2["total"]
    for k in ("A", "K", "price", "coupon_98"):
        assert m2["accuracy_bp"]["all"][k]["rmse"] == pytest.approx(m["accuracy_bp"]["all"][k]["rmse"], rel=1e-6)
    assert m2["reused_speed"] is False and "speed" in t2 and "speed_load" not in t2

    # --reuse-speed keeps the speed block of the existing metrics file, bit for bit, and says so
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train_surrogate.py"), "--quick", "--output", str(out), "--reuse-model", "--reuse-test-set", "--reuse-speed"],
        capture_output=True, text=True, timeout=600, cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    assert "speed: reused" in proc.stdout
    m3 = json.loads((out / "metrics" / "surrogate.json").read_text())
    t3 = m3["timings_seconds"]
    assert m3["reused_speed"] is True and m3["speed"] == m2["speed"]
    assert "speed_load" in t3 and "speed" not in t3 and t3["reused_not_in_total"]["speed"] == t2["speed"]
    assert set(t3["reused_not_in_total"]) == {"test_set_mc", "training_labels", "training_fit", "speed"}
    assert sum(stages(t3).values()) <= t3["total"]
    for k in ("accuracy_bp", "extrapolation"):  # everything else is recomputed, identically
        assert m3[k] == m2[k]
    assert {**m3["greeks"], "seconds": 0} == {**m2["greeks"], "seconds": 0}  # the wall-clock aside


def _load_train_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_surrogate_script", ROOT / "scripts" / "train_surrogate.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_saved_speed_is_reused_only_when_it_describes_the_same_measurement(tmp_path):
    ts = _load_train_script()
    cfg, out = ts.QUICK, ts.Outputs(tmp_path)
    reason = ts.saved_speed(out, cfg, "quick", 1000)
    assert reason[0] is None and "no usable speed block" in reason[2]  # no file: time again
    block = {"mc_repeats": cfg.speed_repeats, "timing_point": ts.BASE_POINT, "coupon": ts.EXTRAP_COUPON, "mc_matched_paths": 1000, "nn_single_cpu_s": 1e-4}
    saved = {"mode": "quick", "architecture": asdict(cfg.arch), "speed": block, "timings_seconds": {"speed": 2.5}}
    out.metrics(saved)
    assert ts.saved_speed(out, cfg, "quick", 1000) == (block, 2.5, "reused")
    out.metrics({**saved, "timings_seconds": {"reused_not_in_total": {"speed": 7.0}}})  # a file that itself reused the block
    assert ts.saved_speed(out, cfg, "quick", 1000)[1] == 7.0
    for label, changed_saved, n_match in (
        ("matched path count", saved, 1002),
        ("mode", {**saved, "mode": "full"}, 1000),
        ("repeats", {**saved, "speed": {**block, "mc_repeats": cfg.speed_repeats + 1}}, 1000),
        ("timing point", {**saved, "speed": {**block, "timing_point": {**ts.BASE_POINT, "sigma": 0.3}}}, 1000),
        ("architecture", {**saved, "architecture": {**asdict(cfg.arch), "width": cfg.arch.width * 2}}, 1000),
    ):
        out.metrics(changed_saved)
        got, _, why = ts.saved_speed(out, cfg, "quick", n_match)
        assert got is None and label in why, (label, why)


def test_training_figures_name_the_target_model_value_not_a_98_percent_price():
    ts = _load_train_script()
    from autocall.analysis.config import TARGET_PRICE

    source = (ROOT / "scripts" / "train_surrogate.py").read_text()
    assert ts.TARGET_PRICE == TARGET_PRICE and "98% price" not in source and "at 98%" not in source
    assert "target model value" in ts.fig_error_hist.__doc__
