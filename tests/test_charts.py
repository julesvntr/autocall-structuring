"""Figures of app/charts.py: labelled axes, error bars on Monte Carlo quantities, the input shapes of the Risk tab."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import charts  # noqa: E402  (app/charts.py)

SPOTS, VOLS = [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2], [-5.0, 0.0, 5.0, 10.0]


def grid(seed: int = 1):
    rng = np.random.default_rng(seed)
    values = rng.normal(0.0, 8e5, size=(4, 6))
    return values, np.abs(rng.normal(8e3, 2e3, size=(4, 6)))


def texts(ax) -> list[str]:
    return [t.get_text() for t in ax.texts]


def error_bars(ax) -> list:
    """Segments of the error bars drawn on `ax` (a bar chart keeps its error bars in a separate container)."""
    for container in ax.containers:
        errorbar = getattr(container, "errorbar", None) or (container if hasattr(container, "lines") else None)
        if errorbar is not None:
            return errorbar.lines[2][0].get_segments()
    return []


def test_scenario_grid_annotates_every_cell_with_its_value_and_standard_error():
    unhedged, unhedged_se = grid(1)
    hedged, hedged_se = grid(2)
    fig = charts.scenario_grid(SPOTS, VOLS, unhedged, unhedged_se, hedged, hedged_se)
    assert isinstance(fig, Figure)
    heat = [ax for ax in fig.axes if ax.images]
    assert len(heat) == 2 and [ax.get_title() for ax in heat] == ["Unhedged", "Delta-hedged"]
    for ax, values, ses in zip(heat, (unhedged, hedged), (unhedged_se, hedged_se)):
        cells = texts(ax)
        assert len(cells) == 24 and all("+/-" in c for c in cells)
        first = cells[0].split("\n")  # row 0 (vol -5), column 0 (spot -30%), in EUR k
        assert first[0] == f"{values[0, 0] / 1e3:+,.0f}" and first[1] == f"+/-{ses[0, 0] / 1e3:,.0f}"
        assert [t.get_text() for t in ax.get_xticklabels()] == ["-30%", "-20%", "-10%", "0%", "+10%", "+20%"]
        assert ax.get_xlabel() == "Index move (%)"
    assert [t.get_text() for t in heat[0].get_yticklabels()] == ["-5", "0", "+5", "+10"] and heat[0].get_ylabel().startswith("Parallel vol move")
    assert fig.axes[-1].get_ylabel().startswith("Bank P&L (EUR k")  # the colour bar
    a, b = (np.asarray(ax.images[0].get_array()) for ax in heat)
    assert np.allclose(a, unhedged / 1e3) and np.allclose(b, hedged / 1e3)
    assert heat[0].images[0].norm.vmin == -heat[0].images[0].norm.vmax == heat[1].images[0].norm.vmin  # one symmetric scale for both panels


def test_scenario_grid_rejects_a_grid_of_the_wrong_shape():
    values, ses = grid()
    with pytest.raises(ValueError, match="4 vol moves x 6 spot moves"):
        charts.scenario_grid(SPOTS, VOLS, values[:3], ses[:3], values, ses)
    with pytest.raises(ValueError):
        charts.scenario_grid(SPOTS, VOLS, values, ses[:, :5], values, ses)


def test_risk_profiles_draw_one_standard_error_bars_in_eur_thousands():
    levels = [0.6, 0.8, 1.0, 1.2]
    delta, delta_se = np.array([-5e4, -7e4, -6e4, -8e3]), np.array([400.0, 450.0, 530.0, 240.0])
    vega, vega_se = np.array([4.8e4, 6.2e4, 6.4e4, 2.5e4]), np.array([350.0, 390.0, 430.0, 340.0])
    fig = charts.risk_profiles(levels, delta, delta_se, vega, vega_se)
    left, right = fig.axes
    for ax, y, se in ((left, delta, delta_se), (right, vega, vega_se)):
        container = ax.containers[0]
        line, (_, _), (bars,) = container.lines
        assert np.allclose(line.get_ydata(), y / 1e3) and np.allclose(line.get_xdata(), [60, 80, 100, 120])
        segments = bars.get_segments()
        assert np.allclose([s[1][1] - s[0][1] for s in segments], 2 * se / 1e3)
        assert ax.get_xlabel().startswith("Index level") and "EUR k" in ax.get_ylabel()
    assert "delta" in left.get_ylabel() and "vega" in right.get_ylabel()


def test_vega_buckets_grey_out_the_bucket_beyond_the_last_observation():
    fig = charts.vega_buckets(["0 to 1.5", "1.5 to 3", "3 to 6", "6 to 10"], [18858.0, 17293.0, 30389.0, -2790.0], [677.0, 968.0, 793.0, 176.0], [False, False, False, True])
    ax = fig.axes[0]
    patches = ax.patches
    assert [round(p.get_height(), 2) for p in patches] == [18.86, 17.29, 30.39, -2.79]
    assert patches[3].get_facecolor() != patches[0].get_facecolor()  # the leakage bucket is not drawn like an exposure
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0 to 1.5", "1.5 to 3", "3 to 6", "6 to 10"]
    assert ax.get_xlabel().startswith("Maturity bucket") and ax.get_ylabel().startswith("Bank vega (EUR k")
    assert len(error_bars(ax)) == 4


def test_end_probability_and_terminal_histogram_label_their_axes():
    fig = charts.end_probability([1, 2, 3, 4, 5], [0.57, 0.12, 0.07, 0.07, 0.17], [0.0013] * 5)
    ax = fig.axes[0]
    assert ax.get_xlabel().startswith("Observation date") and "Probability" in ax.get_ylabel() and len(ax.patches) == 5 and len(error_bars(ax)) == 5
    fig = charts.terminal_histogram(np.linspace(0.05, 1.4, 500), 0.6, 0.8)
    ax = fig.axes[0]
    assert "Final performance" in ax.get_xlabel() and len(ax.lines) == 2 and ax.get_legend() is not None


def test_irr_smile_and_local_vol_figures_are_built_from_plain_arrays():
    launches = pd.DataFrame({"launch_date": pd.date_range("2000-01-03", periods=50, freq="B"), "irr": np.linspace(-0.05, 0.07, 50), "capital_loss": [True] * 10 + [False] * 40})
    assert charts.irr_by_launch(launches).axes[0].get_ylabel().startswith("Investor IRR")
    k = np.linspace(-0.3, 0.2, 20)
    assert charts.smile(k, 0.2 + 0.0 * k, k, 0.2 + 0.0 * k, 5.0, "svi_theta").axes[0].get_ylabel() == "Implied volatility (%)"
    curve = {"t": 1.0, "k": k, "sigma": 0.2 + 0.0 * k, "inside": k > -0.1}
    assert charts.local_vol([curve]).axes[0].get_ylabel() == "Local volatility (%)"
    fig = charts.coupon_vs_correlation(np.linspace(0, 1, 11), np.linspace(0.3, 0.1, 11), [0.0, 1.0], [0.3, 0.1], [0.002, 0.001], 0.42)
    assert fig.axes[0].get_xlabel() == "Pairwise correlation" and fig.axes[0].containers


def bars(ax) -> list:
    """Bar patches of `ax` (rectangles with a height), in drawing order."""
    return [p for p in ax.patches if hasattr(p, "get_height") and p.get_height() != 0.0]


def test_the_last_bar_of_the_end_probability_is_stacked_par_then_loss_with_one_standard_error_each():
    probs, ses = [0.57, 0.12, 0.07, 0.07, 0.17], [0.0013, 0.001, 0.0008, 0.0008, 0.0012]
    plain = charts.end_probability([1, 2, 3, 4, 5], probs, ses)
    fig = charts.end_probability([1, 2, 3, 4, 5], probs, ses, maturity_split=(0.11, 0.0007, 0.06, 0.0005))
    ax = fig.axes[0]
    heights = [round(p.get_height(), 6) for p in ax.patches]
    assert heights == [57.0, 12.0, 7.0, 7.0, 11.0, 6.0]  # the first four bars, then par, then the loss stacked on it
    assert ax.patches[5].get_y() == pytest.approx(11.0) and ax.patches[4].get_y() == 0.0
    assert sum(heights[4:]) == pytest.approx(100.0 * probs[-1])  # the stack is as high as the unsplit bar was
    assert ax.patches[4].get_facecolor() == plain.axes[0].patches[0].get_facecolor() != ax.patches[5].get_facecolor()  # par and loss in different colours
    assert ax.patches[5].get_hatch()  # the loss is hatched as well
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Matured, capital repaid", "Matured below the protection barrier"]
    assert len(error_bars(ax)) == 4 and ax.get_xlabel().startswith("Observation date") and "Probability" in ax.get_ylabel()
    first, par_bar, loss_bar = [c for c in ax.containers if hasattr(c, "lines")]  # the error bars of the first four bars, of par and of the loss
    assert np.allclose([s[1][1] - s[0][1] for s in par_bar.lines[2][0].get_segments()], 2 * 0.07)  # +/- one s.e. of the par share, in %
    assert np.allclose([s[1][1] - s[0][1] for s in loss_bar.lines[2][0].get_segments()], 2 * 0.05)
    assert len(first.lines[2][0].get_segments()) == 4


def test_the_terminal_histogram_marks_the_lowest_fitted_strike_and_greys_the_extrapolated_zone():
    final = np.linspace(0.05, 1.4, 500)
    plain = charts.terminal_histogram(final, 0.6, 0.8).axes[0]
    ax = charts.terminal_histogram(final, 0.6, 0.8, low_perf=0.2472).axes[0]
    assert len(plain.lines) == 2 and len(ax.lines) == 3  # the barriers, plus one line at the lowest strike kept in the fit
    marked = [line for line in ax.lines if line.get_label().startswith("Lowest strike kept in the fit")]
    assert len(marked) == 1 and marked[0].get_xdata()[0] == pytest.approx(24.72) and marked[0].get_label().endswith("25%")
    spans = [p for p in ax.patches if hasattr(p, "get_xy") and p.get_label().startswith("Local vol extrapolated")]
    assert len(spans) == 1
    assert spans[0].get_x() == 0.0 and spans[0].get_x() + spans[0].get_width() == pytest.approx(24.72)  # the grey zone is to the left of the line
    assert "not fitted to quotes" in spans[0].get_label()
    assert ax.get_xlabel().startswith("Final performance") and ax.get_legend() is not None


def test_the_variant_bars_draw_one_standard_error_and_tell_the_independent_ones_apart():
    fig = charts.variant_deltas(["Memory off", "Protection 70%", "Maturity 6y"], [83.7, 45.6, -20.0], [0.9, 0.92, 3.1], [True, True, False])
    ax = fig.axes[0]
    widths = [p.get_width() for p in ax.patches]
    assert widths == pytest.approx([83.7, 45.6, -20.0])
    assert ax.patches[0].get_facecolor() == ax.patches[1].get_facecolor() != ax.patches[2].get_facecolor() and ax.patches[2].get_hatch()
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Memory off", "Protection 70%", "Maturity 6y"]
    assert ax.get_xlabel().startswith("Coupon minus the first pin's") and "bp" in ax.get_xlabel()
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["paired s.e. (same random numbers)", "independent s.e. (different grid or paths)"]
    segments = [c.lines[2][0].get_segments() for c in ax.containers if hasattr(c, "lines")]
    assert [s[0][1][0] - s[0][0][0] for s in segments] == pytest.approx([2 * 0.9, 2 * 0.92, 2 * 3.1])  # an error bar of one s.e. each side, in bp
    only_paired = charts.variant_deltas(["a"], [1.0], [0.1], [True]).axes[0]
    assert len(only_paired.get_legend().get_texts()) == 1


def test_the_fit_residual_figure_colours_the_maturity_buckets_and_counts_every_quote():
    k = np.linspace(-1.0, 0.4, 60)
    bucket = np.repeat([0, 1, 2], 20)
    fig = charts.fit_residuals(k, 0.1 * np.sin(5 * k), bucket, ["0 to 0.5 years", "0.5 to 1 years", "1 to 2 years", "2 to 5 years"])
    ax = fig.axes[0]
    assert sum(len(c.get_offsets()) for c in ax.collections) == 60 and len(ax.collections) == 3  # empty buckets are not drawn
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["0 to 0.5 years (20 quotes)", "0.5 to 1 years (20 quotes)", "1 to 2 years (20 quotes)"]
    assert ax.get_xlabel().startswith("Log-moneyness") and "vol points" in ax.get_ylabel()


def test_the_payoff_figure_is_computed_from_the_spec_it_is_given():
    from autocall.analysis.config import BASE_SPEC

    for spec in (BASE_SPEC, BASE_SPEC.with_(protection_barrier=0.5, coupon_barrier=0.7), BASE_SPEC.with_(maturity_years=3, obs_per_year=2)):
        x = np.array([0.0, spec.protection_barrier - 0.01, spec.protection_barrier, spec.coupon_barrier, 1.3])
        cash = charts.maturity_cashflows(spec, 0.06, x)
        assert cash["protection"] == spec.protection_barrier and cash["coupon_barrier"] == spec.coupon_barrier
        assert cash["paid"][0] == 0.0 and cash["paid"][1] == pytest.approx(spec.protection_barrier - 0.01)  # below the barrier: the performance
        assert cash["paid"][2] == 1.0 and cash["paid"][3] == pytest.approx(1.0 + 0.06 / spec.obs_per_year)  # at it: the principal; at the coupon barrier, one more coupon
        assert cash["missed"][4] == pytest.approx(1.0 + spec.n_obs * 0.06 / spec.obs_per_year)  # memory pays the whole life's coupons at once
