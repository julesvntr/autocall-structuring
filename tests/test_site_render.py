"""Tests of the site hooks of scripts/render_docs.py: a target of another suffix than .md, and the marking of placeholder outputs.

`mark(text, label)` wraps the output of every placeholder with its resolved metrics path (`<section>:<path>`), also through a
for block: the label names the key, not the loop variable, so the site build can trace each number on the page to a key.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import render_docs as rd  # noqa: E402


def write_template(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "x.tmpl"
    path.write_text(text, encoding="utf-8")
    return path


def metrics(tmp_path: Path, data: dict) -> rd.Metrics:
    (tmp_path / "m").mkdir(exist_ok=True)
    (tmp_path / "m" / "s.json").write_text(json.dumps(data), encoding="utf-8")
    return rd.Metrics(tmp_path / "m")


def render_marked(tmp_path: Path, body: str, data: dict) -> tuple[str, list[str]]:
    """Rendering of `body` with a mark that brackets every output, and the labels the mark received, in order."""
    t = write_template(tmp_path, "<!-- target: a.md -->\n" + body)
    seen: list[str] = []
    r = rd.render_template(t, metrics(tmp_path, data), tmp_path, mark=lambda text, label: seen.append(label) or f"[{text}]")
    return r.text[len(rd.banner("x.tmpl")) :], seen


def test_html_target_is_rejected_by_default(tmp_path):
    t = write_template(tmp_path, "<!-- target: site/dist/x.html -->\n{{s:x|pct:1}}\n")
    with pytest.raises(rd.RenderError, match=r"must be a \.md file"):
        rd.render_template(t, metrics(tmp_path, {"x": 0.05}), tmp_path)


def test_html_target_renders_with_target_suffix(tmp_path):
    t = write_template(tmp_path, "<!-- target: site/dist/x.html -->\n<p>{{s:x|pct:1}}</p>\n")
    r = rd.render_template(t, metrics(tmp_path, {"x": 0.05}), tmp_path, target_suffix=".html")
    assert r.target == Path("site/dist/x.html")
    assert r.text == rd.banner("x.tmpl") + "<p>5.0%</p>\n"


def test_mark_wraps_placeholder_output_with_its_resolved_label(tmp_path):
    body = (
        '{% if s:x|sign == "+" %}up {{s:x|pct:1}}{% endif %}'
        "{% for v in s:xs if v > 1 %} {{v|num:0}}{% endfor %}"
        "{% for r in s:rows %} {{r:a.b|num:0}}{% endfor %}"
        "{% for c in s:o %} {{c:value|num:0}}{% endfor %}\n"
    )
    t = write_template(tmp_path, "<!-- target: a.md -->\n" + body)
    data = {"x": 0.05, "xs": [1, 2], "rows": [{"a": {"b": 4}}], "o": {"k": 3}}
    seen = []
    r = rd.render_template(t, metrics(tmp_path, data), tmp_path, mark=lambda text, label: seen.append(label) or f"[{text}]")
    assert r.text.endswith("up [5.0%] [2] [4] [3]\n")
    assert seen == ["s:x", "s:xs[1]", "s:rows[0].a.b", "s:o.k"]


def test_object_entry_key_and_value_share_one_label_and_nested_loops_extend_it(tmp_path):
    body = (
        "{% for c in s:o %}{{c:key}}={{c:value.n|num:0}}/{{c:value.l[1]|num:0}}"
        "{% for d in c:value.l %}:{{d|num:0}}{% endfor %}"
        "{% for e in c:value.deep %}{{e:value}}{% endfor %};{% endfor %}\n"
    )
    data = {"o": {"a.b": {"n": 1, "l": [7, 8], "deep": {"z": "q"}}}}
    text, seen = render_marked(tmp_path, body, data)
    assert text == "[a.b]=[1]/[8]:[7]:[8][q];\n"
    assert seen == [
        's:o["a.b"]',
        's:o["a.b"].n',
        's:o["a.b"].l[1]',
        's:o["a.b"].l[0]',
        's:o["a.b"].l[1]',
        's:o["a.b"].deep.z',
    ]


def test_a_list_element_holding_a_value_key_keeps_it_in_its_label(tmp_path):
    body = "{% for r in s:rows %}{{r:value|num:0}}{% endfor %}\n"
    _, seen = render_marked(tmp_path, body, {"rows": [{"value": 3}, {"value": 4}]})
    assert seen == ["s:rows[0].value", "s:rows[1].value"]


def test_mark_reaches_every_branch_and_never_wraps_conditions_or_assertions(tmp_path):
    body = (
        "<!-- assert s:x|sign == + -->\n"
        '{% if s:x|sign == "-" %}down{% elif s:xs|len == 2 %}two {{s:x|pct:0}}{% else %}other{% endif %}'
        "{% for v in s:none %}{{v}}{% else %} none {{s:xs[0]|num:0}}{% endfor %}\n"
    )
    text, seen = render_marked(tmp_path, body, {"x": 0.05, "xs": [1, 2], "none": []})
    assert text == "two [5%] none [1]\n"
    assert seen == ["s:x", "s:xs[0]"]


def test_calls_without_the_new_keywords_render_plain_text(tmp_path):
    t = write_template(tmp_path, "<!-- target: a.md -->\n{% for v in s:xs %}{{v|num:0}};{% endfor %}{{s:x|pct:1}}\n")
    r = rd.render_template(t, metrics(tmp_path, {"x": 0.05, "xs": [1, 2]}), tmp_path)
    assert r.text == rd.banner("x.tmpl") + "1;2;5.0%\n"
