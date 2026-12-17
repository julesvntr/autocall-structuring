import struct

import matplotlib.pyplot as plt

from autocall import plotting


def test_style_is_science_without_latex_with_one_palette():
    plotting.use_style()
    assert plt.rcParams["text.usetex"] is False
    assert plt.rcParams["font.family"] == ["serif"]
    assert [c["color"] for c in plt.rcParams["axes.prop_cycle"]] == list(plotting.PALETTE)
    assert plt.rcParams["savefig.dpi"] == 300


def test_save_writes_a_png_at_300_dpi(tmp_path, monkeypatch):
    monkeypatch.setattr(plotting, "figure_path", lambda name: tmp_path / name)
    fig, ax = plt.subplots(figsize=plotting.ONE_COL)
    ax.plot([0, 1], [0, 1])
    data = plotting.save(fig, "line.png").read_bytes()
    at = data.index(b"pHYs")
    x, y, unit = struct.unpack(">IIB", data[at + 4 : at + 13])
    assert unit == 1 and x == y == round(300 / 0.0254)  # pixels per metre


def test_label_lines_writes_one_label_per_named_line():
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 1, 4], label="fast")
    ax.plot([0, 1, 2], [0, 1, 2], label="slow")
    ax.plot([0, 2], [0, 0], label="_zero")
    texts = plotting.label_lines(ax, at={"slow": 1.0}, labels={"fast": "quadratic"})
    assert sorted(t.get_text() for t in texts) == ["quadratic", "slow"]
    assert ax.get_legend() is None
    plt.close(fig)


def test_an_end_label_that_does_not_fit_before_the_right_spine_starts_outside_it():
    fig, ax = plt.subplots(figsize=plotting.ONE_COL)
    ax.plot([0, 9, 10], [0, 9, 10], label="ends at the frame")
    ax.plot([0, 2, 3], [5, 6, 7], label="short")
    ax.set_xlim(0, 10.2)
    texts = {t.get_text(): t for t in plotting.label_lines(ax)}
    fig.canvas.draw()
    renderer, spine = fig.canvas.get_renderer(), ax.bbox.x1
    assert texts["ends at the frame"].get_window_extent(renderer).x0 > spine
    assert texts["short"].get_window_extent(renderer).x1 < spine
    plt.close(fig)


def _bytes(rgba) -> tuple:
    return tuple(round(255 * v) for v in rgba[:3])


def _hex(colour: str) -> tuple:
    return tuple(int(colour[i : i + 2], 16) for i in (1, 3, 5))


def test_heat_map_ramps_are_built_from_the_palette():
    one_sign, around_zero = plt.get_cmap(plotting.CMAP), plt.get_cmap(plotting.CMAP_DIV)
    assert _bytes(one_sign(0.0)) == (255, 255, 255) and _bytes(one_sign(1.0)) == _hex(plotting.INDIGO)
    assert _bytes(around_zero(0.0)) == _hex(plotting.INDIGO) and _bytes(around_zero(1.0)) == _hex(plotting.WINE)
    assert min(_bytes(around_zero(0.5))) >= 250


def test_ink_on_a_dark_colour_is_white_and_on_a_light_one_is_dark():
    assert plotting.ink_on(plotting.INDIGO) == "white" and plotting.ink_on(plotting.WINE) == "white"
    assert plotting.ink_on("white") == plotting.INK and plotting.ink_on(plotting.SAND) == plotting.INK
    assert plotting.ink_on((0.2, 0.133, 0.533, 1.0)) == "white"


def test_place_text_takes_the_first_candidate_that_covers_no_drawn_point():
    fig, ax = plt.subplots(figsize=plotting.ONE_COL)
    ax.plot([0, 10], [5, 5])
    ax.set(xlim=(0, 10), ylim=(0, 10))
    on_the_line, free = (5, 5, "center", "center", ax.transData), (5, 8, "center", "center", ax.transData)
    text = plotting.place_text(ax, "label", [on_the_line, free])
    assert text.get_position() == (5, 8)
    # with no free spot the label goes where it covers the fewest points, here the only candidate
    assert plotting.place_text(ax, "another", [on_the_line]).get_position() == (5, 5)
    plt.close(fig)


def test_band_candidates_start_inside_the_band_and_cloud_candidates_sit_beside_the_points():
    fig, ax = plt.subplots(figsize=plotting.ONE_COL)
    ax.scatter([1, 2, 3], [1, 2, 3])
    ax.set(xlim=(0, 4), ylim=(0, 4))
    band = plotting.band_candidates(ax, 1.0, 3.0)
    assert band[0][:4] == (2.0, 0.97, "center", "top") and band[1][:4] == (2.0, 0.03, "center", "bottom")
    cloud = plotting.cloud_candidates(ax, [1, 2, 3], [1, 2, 3])
    assert cloud[0][:4] == (2.0, 2.0, "left", "center") and len(cloud) == 3 * 3 * 4
    plt.close(fig)
