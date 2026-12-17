"""Tests of the share image of the site (scripts/site_share_image.py): the og:image shown when the page link is posted.

The image takes five already-formatted strings and nothing else; the values of SAMPLE stand for formatted results.
"""

from __future__ import annotations

import dataclasses
import itertools
import re
import struct
import sys
from pathlib import Path

import pytest
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import site_guards as sg  # noqa: E402
import site_share_image as ssi  # noqa: E402
from site_share_image import ShareValues, draw_share_image  # noqa: E402

SAMPLE = ShareValues("6.70%", "80%", "60%", "5", "23 October 2026")


def test_share_values_are_exactly_five_formatted_strings():
    assert [f.name for f in dataclasses.fields(ShareValues)] == ["coupon_quoted", "coupon_barrier", "protection_barrier", "maturity_years", "valuation_date"]


def test_share_image_is_a_1200x630_png_without_software_tag():
    png = draw_share_image(SAMPLE)
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", png[16:24]) == (1200, 630)
    assert b"Software" not in png and b"matplotlib" not in png


def test_share_image_is_byte_deterministic():
    assert draw_share_image(SAMPLE) == draw_share_image(SAMPLE)


def test_share_image_refuses_marked_text():
    with pytest.raises(ValueError):
        draw_share_image(dataclasses.replace(SAMPLE, coupon_quoted=sg.mark("6.70%")))


@pytest.mark.parametrize("field", [f.name for f in dataclasses.fields(ShareValues)])
@pytest.mark.parametrize("marker", [sg.MARK_OPEN, sg.MARK_CLOSE], ids=["open", "close"])
def test_share_image_refuses_either_mark_in_any_field(field, marker):
    with pytest.raises(ValueError, match=field):
        draw_share_image(dataclasses.replace(SAMPLE, **{field: f"1{marker}2"}))


@pytest.mark.parametrize("field", [f.name for f in dataclasses.fields(ShareValues)])
def test_share_image_draws_every_value(field):
    other = dataclasses.replace(SAMPLE, **{field: "9"})
    assert draw_share_image(other) != draw_share_image(SAMPLE)


def drawn_figure(monkeypatch, values: ShareValues) -> Figure:
    """The figure `draw_share_image(values)` draws, kept by a Figure subclass the module builds instead of its own."""
    kept: list[Figure] = []

    class Kept(Figure):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            kept.append(self)

    monkeypatch.setattr(ssi, "Figure", Kept)
    draw_share_image(values)
    assert len(kept) == 1
    return kept[0]


def test_share_image_calls_the_coupon_a_model_quote_of_a_hypothetical_note(monkeypatch):
    texts = [t.get_text() for t in drawn_figure(monkeypatch, SAMPLE).axes[0].texts]
    assert "Conditional coupon, model quote" in texts and "Conditional coupon, quoted" not in texts
    assert "Hypothetical note · model output, not an offer" in texts


def test_share_image_never_reads_a_dollar_sign_as_mathtext(monkeypatch):
    texts = drawn_figure(monkeypatch, SAMPLE).axes[0].texts
    assert texts and not any(t.get_parse_math() for t in texts)
    # with mathtext on, an unknown command between two dollar signs raises at draw time instead of being drawn as text
    assert draw_share_image(dataclasses.replace(SAMPLE, valuation_date=r"$\notacommand$"))[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("values", [SAMPLE, ShareValues("100.00%", "100%", "100%", "10", "30 September 2026")], ids=["sample", "widest"])
def test_share_image_texts_stay_inside_the_image_and_do_not_overlap(monkeypatch, values):
    fig = drawn_figure(monkeypatch, values)
    renderer = fig.canvas.get_renderer()
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in fig.axes[0].texts]
    assert all(0 <= b.x0 and b.x1 <= ssi.WIDTH and 0 <= b.y0 and b.y1 <= ssi.HEIGHT for _, b in boxes), boxes
    assert [(s, u) for (s, a), (u, b) in itertools.combinations(boxes, 2) if a.overlaps(b)] == []


def test_share_image_colours_are_the_light_tokens_of_the_site():
    css = (ROOT / "site" / "static" / "site.css").read_text(encoding="utf-8")
    light = dict(re.findall(r"(--[\w-]+):(#[0-9A-Fa-f]{6})", re.search(r"(?<![\w-]):root\s*\{([^{}]*)\}", css).group(1)))
    assert (ssi.BG, ssi.INK, ssi.MUTED, ssi.LINE, ssi.ACCENT) == (light["--bg"], light["--ink"], light["--muted"], light["--line"], light["--accent"])
