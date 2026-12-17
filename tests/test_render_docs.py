"""Document renderer (scripts/render_docs.py): formatters, key paths, blocks, errors, --check, and the repository templates
rendered against the live metrics and against perturbed copies of them (one boolean, count, sign or comparison at a time).

The live-metrics tests skip inside the test gate of scripts/refresh.py (AUTOCALL_RESULTS_DIR set to the staging copy): the
documents are out of date there until the refresh renders them from the staged metrics, in its docs step after the gate.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import render_docs as rd  # noqa: E402
from render_docs import RenderError, ValueProblem, format_value, parse_placeholder, resolve  # noqa: E402

NBSP = "\u00a0"


@pytest.mark.parametrize(
    ("value", "fmt", "arg", "expected"),
    [
        (0.0671510907, "pct", "2", "6.72%"),
        (0.0671510907, "pct", "3", "6.715%"),
        (-0.4, "pct", "+0", "-40%"),
        (0.0123, "pct", "+1", "+1.2%"),
        (7.190427e-05, "bp", "1", "0.7"),
        (0.0129597, "bp", "+0", "+130"),
        (0.01, "vp", "0", "1"),
        (0.000189, "vp", "2", "0.02"),
        (96.2286, "num", "+1", "+96.2"),
        (1234567.891, "num", "2", "1,234,567.89"),
        (-58393.67, "int", None, "-58,394"),
        (4375205.1, "int", "+", "+4,375,205"),
        (2097152, "int", None, "2,097,152"),
        (3.6458e-05, "us", "0", "36"),
        (0.0141869, "ms", "1", "14.2"),
        ("2026-10-23", "date", None, "2026-10-23"),
        ("2026-10-23", "date", "long", "23 October 2026"),
        ("2007-03-29", "date", "year", "2007"),
        ("2026-10-26T14:02:11+00:00", "date", None, "2026-10-26"),
        ([1, 2, 3], "len", None, "3"),
        ({"a": 1}, "len", None, "1"),
        (-118322.4, "sign", None, "-"),
        (64466.5, "sign", None, "+"),
        (0.0, "sign", None, "0"),
        ("coupon_solved rounded down", "text", None, "coupon_solved rounded down"),
    ],
)
def test_formatters(value, fmt, arg, expected):
    assert format_value(value, fmt, arg) == expected


def test_value_rounding_to_zero_prints_without_sign():
    assert format_value(-0.00004, "num", "2") == "0.00"
    assert format_value(-0.00004, "num", "+2") == "0.00"
    assert format_value(0.0, "pct", "+1") == "0.0%"


def test_french_locale_uses_decimal_comma_and_no_break_spaces():
    assert format_value(0.553, "pct", "1", "fr") == f"55,3{NBSP}%"
    assert format_value(4.509, "num", "1", "fr") == "4,5"
    assert format_value(16927.14, "int", "", "fr") == f"16{NBSP}927"
    assert format_value(1234567.891, "num", "2", "fr") == f"1{NBSP}234{NBSP}567,89"
    assert format_value("2026-10-23", "date", "long", "fr") == "23 octobre 2026"
    assert format_value("2026-10-01", "date", "long", "fr") == "1er octobre 2026"  # the first of a month is an ordinal in French
    assert format_value("2027-02-02", "date", "long", "fr") == "2 février 2027" and format_value("2031-12-31", "date", "long", "fr") == "31 décembre 2031"
    assert format_value("2026-10-01", "date", "long") == "1 October 2026"  # English keeps the cardinal


def test_no_formatter_accepts_strings_and_integers_only():
    assert format_value("2026-10-23", None) == "2026-10-23"
    assert format_value(20261023, None) == "20261023"  # seeds and counts: no thousands separator
    for bad in (0.067, True, None, [1], {"a": 1}, ""):
        with pytest.raises(ValueProblem, match="needs a formatter|is not"):
            format_value(bad, None)


@pytest.mark.parametrize("bad", ["0.067", True, None, [0.1], {"v": 1.0}, float("nan"), math.inf])
@pytest.mark.parametrize("fmt", ["pct", "bp", "vp", "num", "ms", "us"])
def test_numeric_formatters_reject_non_numbers(bad, fmt):
    with pytest.raises(ValueProblem, match="not a number|not finite"):
        format_value(bad, fmt, "1")


@pytest.mark.parametrize(
    ("value", "fmt", "arg", "match"),
    [
        (0.1, "pct", None, "needs a number of decimals"),
        (0.1, "pct", "x", "decimals must be"),
        (0.1, "num", "7", "decimals must be"),
        (12.0, "int", "2", "int takes no decimals"),
        (12, "date", None, "not an ISO date string"),
        ("23/10/2026", "date", None, "not an ISO date"),
        ("2026-10-23", "date", "short", "date takes"),
        (3, "len", None, "not a list"),
        (True, "int", None, "not a number"),
        (1.5, "text", None, "not a string"),
        (1.5, "nope", None, "unknown formatter"),
    ],
)
def test_formatter_errors(value, fmt, arg, match):
    with pytest.raises(ValueProblem, match=match):
        format_value(value, fmt, arg)


DOC = {
    "coupon": 0.067,
    "a": {"b": [{"c": 1.5}, {"c": 2.5}]},
    "points": {"sigma_0.55": {"err": -52.7}},
    "rows": [
        {"id": "memory|memory|on", "value": "on", "delta": 0.0},
        {"id": "memory|memory|off", "value": "off", "delta": 84.1},
        {"id": "rho|common_rho|0.5", "value": 0.5, "delta": 1291.2},
        {"id": "dup", "value": 1},
        {"id": "dup", "value": 2},
    ],
}


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("m:coupon", 0.067),
        ("m:a.b[1].c", 2.5),
        ("m:a.b[-1].c", 2.5),
        ('m:points["sigma_0.55"].err', -52.7),
        ("m:points['sigma_0.55'].err", -52.7),
        ('m:rows[id="memory|memory|off"].delta', 84.1),
        ("m:rows[value=0.5].delta", 1291.2),
        ("m:rows[value=off].delta", 84.1),
    ],
)
def test_key_paths(body, expected):
    ph = parse_placeholder(body)
    assert ph.section == "m"
    assert resolve(DOC, ph.steps) == expected


def test_placeholder_formatter_and_locale_are_parsed():
    ph = parse_placeholder(' sensitivity:rows[id="memory|memory|off"].coupon|pct:2:fr ')
    assert (ph.section, ph.formatter, ph.arg, ph.locale) == ("sensitivity", "pct", "2", "fr")
    assert ph.path_label() == 'rows[id="memory|memory|off"].coupon'
    assert parse_placeholder("risk:x.y|int:+").arg == "+"


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("coupon", "is not <section>:<path>"),
        ("Pricing:coupon", "is not <section>:<path>"),
        ("m:a..b", "empty key"),
        ("m:a[", "bad bracket|unclosed"),
        ("m:a[1", "bad bracket|unclosed"),
        ('m:a["x].b', "unclosed quote"),
        ("m:a[?]", "bad bracket"),
        ("m:a b", "unexpected"),
        ("m:coupon|pct:2:de", "unknown locale"),
        ("m:coupon|pctx", "unknown formatter"),
        ("m:coupon|pct 2", "bad formatter"),
    ],
)
def test_placeholder_syntax_errors(body, match):
    with pytest.raises(ValueProblem, match=match):
        parse_placeholder(body)


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("m:coupn", r"key 'coupn' not found under <root> \(keys: a, coupon, points, rows\)"),
        ("m:a.b[2].c", r"index \[2\] out of range under a.b \(length 2\)"),
        ("m:coupon.x", "is a float, not an object"),
        ("m:a[0]", "is a dict, not a list"),
        ('m:rows[id="memory|memory|maybe"].delta', "matches 0 elements"),
        ("m:rows[id=dup].value", "matches 2 elements"),
    ],
)
def test_resolution_errors(body, match):
    with pytest.raises(ValueProblem, match=match):
        resolve(DOC, parse_placeholder(body).steps)


METRICS = {
    "pricing": {
        "valuation_date": "2026-10-23",
        "coupon_quoted": 0.067,
        "coupon_solved_stderr": 7.19e-05,
        "spec": {"memory": True, "maturity_years": 5},
        "label": "base",
    },
    "risk": {"vega": 64466.48, "clusters": [{"start": "2000-02-03"}, {"start": "2007-03-29"}]},
}


def make_repo(tmp_path: Path, templates: dict[str, str], metrics: dict | None = None) -> Path:
    (tmp_path / "docs" / "templates").mkdir(parents=True)
    (tmp_path / "results" / "metrics").mkdir(parents=True)
    for name, data in (metrics if metrics is not None else METRICS).items():
        (tmp_path / "results" / "metrics" / f"{name}.json").write_text(json.dumps(data))
    for name, text in templates.items():
        (tmp_path / "docs" / "templates" / name).write_text(text, encoding="utf-8")
    return tmp_path


GOOD = (
    "<!-- target: OUT.md -->\n"
    "# Title\n"
    "<!-- assert pricing:spec.memory == true -->\n"
    "<!-- assert risk:vega|sign == + -->\n"
    "Coupon {{pricing:coupon_quoted|pct:2}} (SE {{pricing:coupon_solved_stderr|bp:1}} bp), {{pricing:valuation_date}}.\n"
    "<!-- a comment kept as is -->\n"
    "Vega {{risk:vega|int:+}}; clusters {{risk:clusters|len}}, last {{risk:clusters[-1].start|date:year}}."
)


def test_render_replaces_placeholders_drops_header_and_assertions(tmp_path):
    root = make_repo(tmp_path, {"out.md.tmpl": GOOD})
    [r] = rd.render_all(root, root / "results" / "metrics")
    assert r.target == Path("OUT.md")
    assert r.text == (
        rd.banner("docs/templates/out.md.tmpl")
        + "# Title\n"
        + "Coupon 6.70% (SE 0.7 bp), 2026-10-23.\n"
        + "<!-- a comment kept as is -->\n"
        + "Vega +64,466; clusters 2, last 2007.\n"
    )


def test_missing_key_is_an_error_naming_the_template_line(tmp_path):
    root = make_repo(tmp_path, {"out.md.tmpl": "<!-- target: OUT.md -->\nline two\nline three {{pricing:coupon_quotd|pct:2}}\n"})
    with pytest.raises(RenderError) as e:
        rd.render_all(root, root / "results" / "metrics")
    [problem] = e.value.problems
    assert problem.startswith("docs/templates/out.md.tmpl:3: {{pricing:coupon_quotd|pct:2}}: key 'coupon_quotd' not found")


def test_missing_metrics_file_and_non_numeric_value_are_errors_with_their_lines(tmp_path):
    text = "<!-- target: OUT.md -->\n{{validation:x|num:1}}\nok {{pricing:coupon_quoted|pct:1}}\n{{pricing:label|pct:1}} and {{pricing:spec.memory|num:0}}\n"
    root = make_repo(tmp_path, {"out.md.tmpl": text})
    with pytest.raises(RenderError) as e:
        rd.render_all(root, root / "results" / "metrics")
    problems = e.value.problems
    assert len(problems) == 3
    assert problems[0].startswith("docs/templates/out.md.tmpl:2:") and "metrics file" in problems[0] and "validation.json not found" in problems[0]
    assert problems[1].startswith("docs/templates/out.md.tmpl:4:") and 'value "base" is not a number' in problems[1]
    assert problems[2].startswith("docs/templates/out.md.tmpl:4:") and "value true is not a number" in problems[2]


def test_failed_assertion_and_unclosed_placeholder_are_errors(tmp_path):
    text = (
        "<!-- target: OUT.md -->\n"
        "<!-- assert pricing:spec.memory == false -->\n"
        "<!-- assert risk:vega|sign == - -->\n"
        "<!-- assert pricing:spec.maturity_years == five -->\n"
        "{{pricing:coupon_quoted|pct:2\n"
    )
    root = make_repo(tmp_path, {"out.md.tmpl": text})
    with pytest.raises(RenderError) as e:
        rd.render_all(root, root / "results" / "metrics")
    p = e.value.problems
    assert p[0].startswith("docs/templates/out.md.tmpl:2: assertion failed: pricing:spec.memory is true, expected false")
    assert p[1].startswith("docs/templates/out.md.tmpl:3: assertion failed: risk:vega|sign renders '+', expected '-'")
    assert p[2].startswith("docs/templates/out.md.tmpl:4: assertion: expected value 'five' is not a JSON literal")
    assert p[3].startswith("docs/templates/out.md.tmpl:5: unclosed placeholder")


@pytest.mark.parametrize(
    "line",
    [
        "<!-- assert pricing:spec.memory = true -->",  # single '='
        "<!-- assert pricing:spec.memory == true",  # unclosed comment
        "text <!-- assert pricing:spec.memory == false --> more text",  # not a whole line
        "<!--assert pricing:spec.memory==true-->",  # no spaces around '=='
    ],
)
def test_malformed_assertion_is_an_error_not_a_skipped_check(tmp_path, line):
    root = make_repo(tmp_path, {"out.md.tmpl": f"<!-- target: OUT.md -->\nx\n{line}\n"})
    with pytest.raises(RenderError) as e:
        rd.render_all(root, root / "results" / "metrics")
    [problem] = e.value.problems
    assert problem.startswith("docs/templates/out.md.tmpl:3: malformed assertion")


def test_assertion_without_formatter_distinguishes_bool_from_number(tmp_path):
    metrics = {"m": {"flag": True, "one": 1.0}}
    ok = "<!-- target: OUT.md -->\n<!-- assert m:flag == true -->\n<!-- assert m:one == 1 -->\nx\n"
    root = make_repo(tmp_path, {"out.md.tmpl": ok}, metrics)
    assert rd.render_all(root, root / "results" / "metrics")[0].text.endswith("x\n")
    bad = "<!-- target: OUT.md -->\n<!-- assert m:flag == 1 -->\n"
    (root / "docs" / "templates" / "out.md.tmpl").write_text(bad)
    with pytest.raises(RenderError, match="assertion failed"):
        rd.render_all(root, root / "results" / "metrics")


@pytest.mark.parametrize(
    ("header", "match"),
    [
        ("# no header", "first line must be"),
        ("<!-- target: /tmp/x.md -->", "relative path inside the repository"),
        ("<!-- target: ../x.md -->", "relative path inside the repository"),
        ("<!-- target: results/metrics/pricing.md -->", "lies under results/"),
        ("<!-- target: data/x.md -->", "lies under data/"),
        ("<!-- target: docs/templates/x.md -->", "lies under docs/templates/"),
        ("<!-- target: README.txt -->", "must be a .md file"),
    ],
)
def test_bad_targets_are_refused(tmp_path, header, match):
    root = make_repo(tmp_path, {"out.md.tmpl": header + "\ntext\n"})
    with pytest.raises(RenderError, match=match):
        rd.render_all(root, root / "results" / "metrics")


def test_two_templates_with_one_target_are_refused(tmp_path):
    root = make_repo(tmp_path, {"a.md.tmpl": "<!-- target: OUT.md -->\na\n", "b.md.tmpl": "<!-- target: OUT.md -->\nb\n"})
    with pytest.raises(RenderError, match="is also the target of docs/templates/a.md.tmpl"):
        rd.render_all(root, root / "results" / "metrics")


def test_no_template_is_an_error(tmp_path):
    root = make_repo(tmp_path, {})
    with pytest.raises(RenderError, match="no templates found"):
        rd.render_all(root, root / "results" / "metrics")


BLOCK_METRICS = {
    "v": {
        "flag": True,
        "off": False,
        "n": 2,
        "x": -0.5,
        "label": "local_vol",
        "nothing": None,
        "day": "2007-03-29",
        "cmp_on": {"compared": True, "agree": False, "z": 2.4},
        "cmp_off": {"compared": False, "reason": "validation.json describes another market"},
        "rows": [
            {"kind": "call", "T": 0.5, "err": -1.99},
            {"kind": "put", "T": 0.5, "err": -1.37},
            {"kind": "call", "T": 2.0, "err": 0.4},
        ],
        "one": [{"kind": "put", "T": 1.0, "err": 0.2}],
        "none": [],
        "years": [1.0, 3.0, 5.0],
        "checks": {"a_check": True, "b_check": False, "c_check": False},
        "clusters": [{"start": "2000-02-03", "end": "2000-06-26"}, {"start": "2007-01-15", "end": "2007-12-31"}],
    }
}


def render_text(tmp_path: Path, body: str, metrics: dict | None = None) -> str:
    """Rendering of a one-template repository whose template is `body` after the header line, banner removed."""
    root = make_repo(tmp_path, {"out.md.tmpl": "<!-- target: OUT.md -->\n" + body}, metrics if metrics is not None else BLOCK_METRICS)
    [r] = rd.render_all(root, root / "results" / "metrics")
    return r.text[len(rd.banner("docs/templates/out.md.tmpl")) :]


def render_problems(tmp_path: Path, body: str, metrics: dict | None = None) -> list[str]:
    root = make_repo(tmp_path, {"out.md.tmpl": "<!-- target: OUT.md -->\n" + body}, metrics if metrics is not None else BLOCK_METRICS)
    with pytest.raises(RenderError) as e:
        rd.render_all(root, root / "results" / "metrics")
    return e.value.problems


@pytest.mark.parametrize(
    ("cond", "expected"),
    [
        ("v:flag", "yes"),
        ("v:off", "no"),
        ("not v:off", "yes"),
        ("v:n == 2", "yes"),
        ("v:n != 2", "no"),
        ("v:n >= 2 and v:x < 0", "yes"),
        ("v:off or v:x > 0", "no"),
        ("not v:off and v:flag", "yes"),
        ("v:off and v:flag or v:flag", "yes"),  # and binds tighter than or
        ('v:label == "local_vol"', "yes"),
        ('v:x|sign == "-"', "yes"),
        ('v:x|num:0 == "-0"', "no"),  # formatted text: -0.5 prints "0" at 0 decimals, a value that rounds to zero has no sign
        ('v:x|num:0 == "0"', "yes"),
        ("v:rows|len == 3", "yes"),
        ("v:checks|len > 2", "yes"),
        ('v:day|date:year == "2007"', "yes"),
        ('v:day < "2008-01-01"', "yes"),
        ("v:clusters[0].end < v:clusters[1].start", "yes"),
        ("v:nothing == null", "yes"),
        ("v:n == null", "no"),
        ("v:n > v:x", "yes"),
    ],
)
def test_condition_values(tmp_path, cond, expected):
    assert render_text(tmp_path, f"{{% if {cond} %}}yes{{% else %}}no{{% endif %}}\n") == expected + "\n"


def test_if_elif_else_renders_the_first_branch_that_holds_and_drops_tag_only_lines(tmp_path):
    body = (
        "Before.\n"
        "{% if v:n == 1 %}\n"
        "One row.\n"
        "{% elif v:n == 2 %}\n"
        "Two rows ({{v:rows[0].kind|text}}).\n"
        "  {% else %}  \n"
        "Many rows.\n"
        "{% endif %}\n"
        "Inline: the two {% if v:cmp_on.agree %}agree{% else %}do not agree{% endif %}, z = {{v:cmp_on.z|num:1}}.\n"
    )
    assert render_text(tmp_path, body) == "Before.\nTwo rows (call).\nInline: the two do not agree, z = 2.4.\n"


def test_untaken_branches_and_short_circuit_never_read_their_keys(tmp_path):
    body = (
        "{% if v:cmp_off.compared and v:cmp_off.agree %}agree, z = {{v:cmp_off.z|num:1}}"
        "{% elif v:cmp_off.compared %}disagree, z = {{v:cmp_off.z|num:1}}"
        "{% else %}not compared: {{v:cmp_off.reason|text}}{% endif %}.\n"
    )
    assert render_text(tmp_path, body) == "not compared: validation.json describes another market.\n"


def test_a_missing_key_in_the_taken_branch_or_a_condition_is_an_error_with_its_line(tmp_path):
    body = "x\n{% if v:cmp_on.compared %}\nz = {{v:cmp_on.zz|num:1}}\n{% endif %}\n{% if v:nope %}a{% elif v:flag %}b{% endif %}\n{% if v:off %}{% elif v:nope2 %}{% endif %}\n"
    p = render_problems(tmp_path, body)
    assert len(p) == 3
    assert p[0].startswith("docs/templates/out.md.tmpl:4: {{v:cmp_on.zz|num:1}}: key 'zz' not found")
    assert p[1].startswith("docs/templates/out.md.tmpl:6: {% if %}: key 'nope' not found")
    assert p[2].startswith("docs/templates/out.md.tmpl:7: {% elif %}: key 'nope2' not found")


@pytest.mark.parametrize(
    ("cond", "match"),
    [
        ("v:n", "is not a boolean: compare it explicitly"),
        ("v:label", "is not a boolean"),
        ("v:flag == 1", "cannot compare v:flag .*, a boolean, with 1, a number"),
        ('v:n == "2"', "a number, with \"2\", a string"),
        ('v:label < "m"', "needs two numbers or two ISO dates"),
        ("v:flag > v:off", "needs two numbers or two ISO dates"),
        ("v:rows == 3", "is a list: compare its length"),
        ("v:checks", "is an object: compare its length"),
        ("v:rows|len == v:rows", "is a list"),
        ("v:n|pct > 0", "needs a number of decimals"),  # a formatter's argument is checked when it formats
    ],
)
def test_condition_operands_of_the_wrong_kind_are_errors(tmp_path, cond, match):
    [problem] = render_problems(tmp_path, f"{{% if {cond} %}}a{{% endif %}}\n")
    assert problem.startswith("docs/templates/out.md.tmpl:2: {% if %}:")
    assert re.search(match, problem), problem


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "empty condition"),
        ("v:n ==", "ends where an operand is expected"),
        ("v:n == == 2", "'==' where an operand is expected"),
        ("v:n==2", "write spaces around a comparison operator"),
        ("v:n 2", "unexpected '2'"),
        ("and v:flag", "'and' where an operand is expected"),
        ("v:n == 2x", "bad literal '2x'"),
        ("v:n == -Infinity", "not finite"),
        ("v:n == 'two'", "is not <section>:<path>"),
        ("v:rows[0.kind", "unclosed"),
        ('v:label == "x', "unclosed quote"),
        ("(v:flag)", "is not <section>:<path>"),
    ],
)
def test_condition_syntax_errors(text, match):
    with pytest.raises(ValueProblem, match=match):
        rd.parse_condition(text)


def test_for_joins_rows_with_sep_and_last_and_handles_one_and_none(tmp_path):
    row = "{{r:kind|text}} {{r:T|num:1}}y ({{r:err|num:+1}} bp)"
    body = (
        f'Failed: {{% for r in v:rows if r:err < 0 sep ", " last " and " %}}{row}{{% else %}}none{{% endfor %}}.\n'
        f'All: {{% for r in v:rows sep ", " last " and " %}}{row}{{% endfor %}}.\n'
        f'One: {{% for r in v:one sep ", " last " and " %}}{row}{{% endfor %}}.\n'
        f'Empty: {{% for r in v:none sep ", " %}}{row}{{% else %}}all {{{{v:none|len}}}} rows pass{{% endfor %}}.\n'
        'Tenors: {% for t in v:years sep ", " last " and " %}{{t|num:0}}y{% endfor %}.\n'
    )
    assert render_text(tmp_path, body) == (
        "Failed: call 0.5y (-2.0 bp) and put 0.5y (-1.4 bp).\n"
        "All: call 0.5y (-2.0 bp), put 0.5y (-1.4 bp) and call 2.0y (+0.4 bp).\n"
        "One: put 1.0y (+0.2 bp).\n"
        "Empty: all 0 rows pass.\n"
        "Tenors: 1y, 3y and 5y.\n"
    )


def test_for_over_an_object_binds_key_and_value_and_blocks_nest(tmp_path):
    body = (
        'Failed checks: {% for c in v:checks if not c:value sep ", " %}`{{c:key}}`{% endfor %}.\n'
        "{% for c in v:clusters %}\n"
        "- {{c:start}} to {{c:end}}{% if c:start|date:year == c:end|date:year %} (one year){% endif %}\n"
        "{% endfor %}\n"
        "{% for c in v:clusters if c:start <= \"2015-12-31\" and c:end >= \"2015-01-01\" %}x{% else %}no 2015 cluster{% endfor %}\n"
    )
    assert render_text(tmp_path, body) == (
        "Failed checks: `b_check`, `c_check`.\n- 2000-02-03 to 2000-06-26 (one year)\n- 2007-01-15 to 2007-12-31 (one year)\nno 2015 cluster\n"
    )


def test_a_problem_inside_a_loop_is_reported_once(tmp_path):
    [problem] = render_problems(tmp_path, "{% for r in v:rows %}{{r:moneyness|pct:0}}{% endfor %}\n")
    assert problem.startswith("docs/templates/out.md.tmpl:2: {{r:moneyness|pct:0}}: loop variable 'r': key 'moneyness' not found")


@pytest.mark.parametrize(
    ("header", "match"),
    [
        ("for r v:rows", "expected 'for <var> in"),
        ("for R in v:rows", "must be a lower-case name"),
        ("for sep in v:rows", "not a keyword"),
        ("for v in v:rows", "would hide results/metrics/v.json"),
        ("for r in v:rows|len", "takes no formatter"),
        ("for r in v:rows sep ,", "is not a JSON string"),
        ("for r in v:rows sep", "sep needs a JSON string"),
        ("for r in v:rows last \", \" sep \", \"", "unexpected 'sep'"),
        ("for r in v:rows if", "empty condition"),
    ],
)
def test_malformed_for_headers_are_errors(tmp_path, header, match):
    [problem] = render_problems(tmp_path, f"{{% {header} %}}x{{% endfor %}}\n")
    assert problem.startswith("docs/templates/out.md.tmpl:2: {% for %}:") and match in problem, problem


def test_loop_errors_at_render(tmp_path):
    p = render_problems(tmp_path, "{% for r in v:n %}x{% endfor %}\n{% for r in v:rows %}{% for r in v:one %}{% endfor %}{% endfor %}\n")
    assert p[0].startswith("docs/templates/out.md.tmpl:2: {% for %}: v:n is 2, not a list or an object")
    assert p[1].startswith("docs/templates/out.md.tmpl:3: {% for %}: loop variable 'r' is already bound by an enclosing for")


def test_a_loop_that_selects_nothing_needs_an_else(tmp_path):
    """An empty selection without {% else %} would leave a blank in the prose ("at  the simulation"): it is an error."""
    p = render_problems(tmp_path, 'x\nTenors: {% for t in v:none sep ", " %}{{t|num:0}}y{% endfor %}.\n{% for r in v:rows if r:err > 9 %}{{r:kind|text}}{% endfor %}\n')
    assert p[0].startswith("docs/templates/out.md.tmpl:3: {% for %}: v:none selects no element and the block has no {% else %}")
    assert p[1].startswith("docs/templates/out.md.tmpl:4: {% for %}: v:rows selects no element")
    assert render_text(tmp_path / "b", "{% for r in v:rows if r:err > 9 %}{{r:kind|text}}{% else %}none{% endfor %}\n") == "none\n"


@pytest.mark.parametrize(
    ("body", "line", "match"),
    [
        ("a\n{% elif v:flag %}\n", 3, "elif without an open if"),
        ("{% if v:flag %}\n{% else %}\n{% elif v:flag %}\n{% endif %}\n", 4, "elif after else"),
        ("{% if v:flag %}{% else %}{% else %}{% endif %}\n", 2, "else without an open if or for (or a second else)"),
        ("a\n\n{% endif %}\n", 4, "endif does not close an if: no block is open"),
        ("{% for r in v:rows %}\n{% endif %}\n", 3, "endif does not close an if: the for of line 2 is still open"),
        ("x\n{% if v:flag %}\nnever closed\n", 3, "if block not closed (no {% endif %})"),
        ("{% for r in v:rows %}\n", 2, "for block not closed (no {% endfor %})"),
        ("{% iff v:flag %}a\n", 2, "unknown tag 'iff'"),
        ("{%  %}\n", 2, "empty tag"),
        ("{% if v:flag %}a{% endif v:flag %}\n", 2, "endif takes nothing"),
        ("{% if v:flag %}a{% else v:off %}b{% endif %}\n", 2, "else takes nothing"),
        ("text {% if v:flag\n", 2, "unclosed tag '{%'"),
    ],
)
def test_malformed_blocks_are_errors_naming_the_line(tmp_path, body, line, match):
    problems = render_problems(tmp_path, body)
    assert any(p.startswith(f"docs/templates/out.md.tmpl:{line}: ") and match in p for p in problems), problems


def test_syntax_errors_are_reported_in_untaken_branches_too(tmp_path):
    body = "{% if v:off %}\n{{v:n|pct}} {{v:n|nope:1}}\n<!-- assert v:n = 2 -->\n{% if v:n === 2 %}{% endif %}\n{% endif %}\n"
    p = render_problems(tmp_path, body)
    assert any(x.startswith("docs/templates/out.md.tmpl:3: {{v:n|nope:1}}: unknown formatter") for x in p)
    assert any(x.startswith("docs/templates/out.md.tmpl:4: malformed assertion") for x in p)
    assert any(x.startswith("docs/templates/out.md.tmpl:5: {% if %}:") for x in p)


def test_assertions_inside_blocks_are_checked_only_when_rendered_and_see_loop_variables(tmp_path):
    body = (
        "{% if v:off %}\n<!-- assert v:n == 3 -->\n{% endif %}\n"
        '{% for r in v:one %}\n<!-- assert r:kind == "put" -->\n{{r:kind|text}}\n{% endfor %}\n'
    )
    assert render_text(tmp_path, body) == "put\n"
    [problem] = render_problems(tmp_path / "b", '{% for r in v:rows %}\n<!-- assert r:kind == "put" -->\n{% endfor %}\n')
    assert problem.startswith('docs/templates/out.md.tmpl:3: assertion failed: r:kind is "call", expected "put"')


def test_branch_refs_lists_what_a_template_branches_on(tmp_path):
    root = make_repo(
        tmp_path,
        {
            "out.md.tmpl": "<!-- target: OUT.md -->\n"
            "{% if v:a.flag and v:n|len > 2 %}x{% elif v:b < v:c %}y{% endif %}\n"
            "{% for r in v:rows if r:err < 0 and v:d %}{% if r:ok %}{% endif %}{% endfor %}\n"
            "{{v:not_a_branch|num:1}}\n"
        },
        BLOCK_METRICS,
    )
    assert rd.branch_refs(root / "docs" / "templates" / "out.md.tmpl", root) == ["v:a.flag", "v:n", "v:b", "v:c", "v:rows", "v:d"]


def test_check_mode_detects_missing_stale_and_up_to_date_targets(tmp_path, capsys):
    root = make_repo(tmp_path, {"out.md.tmpl": GOOD})
    args = ["--root", str(root)]
    assert rd.main([*args, "--check"]) == 1
    assert not (root / "OUT.md").exists()
    assert "missing: OUT.md" in capsys.readouterr().out

    assert rd.main(args) == 0
    assert "wrote: OUT.md" in capsys.readouterr().out
    assert rd.main([*args, "--check"]) == 0
    assert "up to date: OUT.md" in capsys.readouterr().out

    # a refresh changes a metric: the rendered file is now stale, --check says so and leaves it alone
    metrics = json.loads(json.dumps(METRICS))
    metrics["pricing"]["coupon_quoted"] = 0.0675
    (root / "results" / "metrics" / "pricing.json").write_text(json.dumps(metrics["pricing"]))
    before = (root / "OUT.md").read_text()
    assert rd.main([*args, "--check"]) == 1
    out = capsys.readouterr().out
    assert "out of date: OUT.md" in out and "-Coupon 6.70%" in out and "+Coupon 6.75%" in out
    assert (root / "OUT.md").read_text() == before

    assert rd.main(args) == 0
    assert "Coupon 6.75%" in (root / "OUT.md").read_text()
    assert rd.main([*args, "--check"]) == 0


def test_hand_edit_of_a_rendered_file_fails_the_check(tmp_path):
    root = make_repo(tmp_path, {"out.md.tmpl": GOOD})
    assert rd.main(["--root", str(root)]) == 0
    path = root / "OUT.md"
    path.write_text(path.read_text().replace("6.70%", "6.80%"))
    assert rd.main(["--root", str(root), "--check"]) == 1


def test_one_bad_template_writes_nothing_and_exits_2(tmp_path, capsys):
    root = make_repo(
        tmp_path,
        {"a.md.tmpl": "<!-- target: A.md -->\n{{pricing:coupon_quoted|pct:2}}\n", "b.md.tmpl": "<!-- target: B.md -->\nx\n{{pricing:nope|pct:2}}\n"},
    )
    assert rd.main(["--root", str(root)]) == 2
    err = capsys.readouterr().err
    assert "nothing written" in err and "docs/templates/b.md.tmpl:3:" in err
    assert not (root / "A.md").exists() and not (root / "B.md").exists()
    assert rd.main(["--root", str(root), "--check"]) == 2


def test_metrics_dir_option_overrides_the_default(tmp_path):
    root = make_repo(tmp_path, {"out.md.tmpl": "<!-- target: OUT.md -->\n{{pricing:coupon_quoted|pct:2}}\n"})
    other = tmp_path / "staging"
    other.mkdir()
    (other / "pricing.json").write_text(json.dumps({"coupon_quoted": 0.07}))
    assert rd.main(["--root", str(root), "--metrics-dir", str(other)]) == 0
    assert (root / "OUT.md").read_text().endswith("7.00%\n")


IN_REFRESH_STAGING = pytest.mark.skipif(
    bool(os.environ.get("AUTOCALL_RESULTS_DIR")),
    reason="AUTOCALL_RESULTS_DIR is set (test gate of scripts/refresh.py on staged metrics): the refresh's docs step renders the documents after the gate; on a render error it still publishes the metrics and leaves the documents stale under a banner",
)


@pytest.fixture(scope="module")
def rendered() -> dict[str, rd.Rendered]:
    return {r.target.as_posix(): r for r in rd.render_all(ROOT, rd.default_metrics_dir(ROOT))}


@IN_REFRESH_STAGING
def test_repository_templates_render_against_current_metrics(rendered):
    assert {"README.md", "docs/note.md", "docs/results.md"} <= set(rendered)
    for r in rendered.values():
        assert "{{" not in r.text and "}}" not in r.text


@IN_REFRESH_STAGING
def test_repository_documents_are_up_to_date(rendered):
    """Fails after a script rewrites a metrics file, until `uv run python scripts/render_docs.py` is run (what --check tests)."""
    stale = [name for name, r in rendered.items() if not (ROOT / name).is_file() or (ROOT / name).read_text(encoding="utf-8") != r.text]
    assert stale == [], f"out of date, run `uv run python scripts/render_docs.py`: {stale}"


@IN_REFRESH_STAGING
@pytest.mark.parametrize("target", ["README.md", "docs/results.md"])
def test_relative_links_exist(rendered, target):
    # a relative link resolves from the folder of the document (docs/results.md links ../results/figures/...)
    links = re.findall(r"\]\(([^)\s]+)\)", rendered[target].text)
    assert links, f"{target} links its figures and docs"
    base = (ROOT / target).parent
    missing = [link for link in links if not link.startswith(("http://", "https://", "#")) and not (base / link).exists()]
    assert missing == []


# Labels with digits that are names or definitions, not results.
ALLOWED_DIGIT_LABELS = (
    r"Euro Stoxx 50",  # index name
    r"\bSX5[ET]\b",  # index tickers
    r"\b2008-like\b",  # name of the risk.json scenario crisis_2008_like
    r"\bcrash years 2008 and 2020\b",  # the naive expectation of the loss vintages, stated in order to correct it
    r"\bthe (?:2008|2020) crash\b",  # historical events named by their year
    r"\b5th to 95th percentile\b",  # definition of the statistic shown
    r"\)\^2",  # square in a unit, (1% of spot)^2
    r"\b2020-like\b",  # name of the risk.json scenario covid_2020_like
    r"\bscale of 1 to 7\b",  # the scale of the PRIIPs summary risk indicator, a regulatory definition
    r"\b1/K\b",  # notation: the inverse of the coupon annuity K (coupon per point of model value)
)


def typed_digits(template_text: str) -> list[str]:
    """Lines of a template that still hold a digit once placeholders, code, link targets and labels are removed."""
    text = re.sub(r"```.*?```", "", template_text, flags=re.DOTALL)
    found = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if lineno == 1 or rd.ASSERT_RE.match(line):
            continue
        stripped = rd.PLACEHOLDER_RE.sub("", line)
        stripped = rd.TAG_RE.sub("", stripped)  # tags are code: their literals are thresholds and labels, not quoted results
        stripped = re.sub(r"`[^`]*`", "", stripped)
        stripped = re.sub(r"\]\([^)]*\)", "]", stripped)
        for pattern in ALLOWED_DIGIT_LABELS:
            stripped = re.sub(pattern, "", stripped)
        if re.search(r"\d", stripped):
            found.append(f"{lineno}: {stripped.strip()[:160]}")
    return found


@pytest.mark.parametrize("name", ["README.md.tmpl", "results.md.tmpl", "note.md.tmpl"])
def test_templates_type_no_number(name):
    assert typed_digits((ROOT / "docs" / "templates" / name).read_text(encoding="utf-8")) == []


def test_typed_digit_detector_catches_a_typed_number():
    assert typed_digits("<!-- target: X.md -->\nCoupon 6.70% p.a.\nCoupon {{pricing:coupon_quoted|pct:2}} `uv run x2`\n") == ["2: Coupon 6.70% p.a."]
    assert typed_digits('<!-- target: X.md -->\n{% if m:x > 0.5 %}high{% endif %} and 3 rows\n') == ["2: high and 3 rows"]


@pytest.mark.parametrize("name", ["results.md.tmpl", "note.md.tmpl"])
def test_target_model_value_is_not_called_an_issue_price(name):
    """pricing.json: target_price is the model value the coupon is solved to; the note is issued at par (backtest.json: assumptions)."""
    text = (ROOT / "docs" / "templates" / name).read_text(encoding="utf-8")
    assert not re.search(r"issue price[^|.;]*\{\{pricing:target_price", text, flags=re.IGNORECASE)
    assert not re.search(r"\{\{pricing:target_price\|pct:0\}\}\s+(?:issue\s+)?price", text)
    assert re.search(r"issued at par", text, flags=re.IGNORECASE)


@pytest.mark.parametrize("name", ["results.md.tmpl", "note.md.tmpl"])
def test_worst_of_coupon_leads_with_the_longest_window(name):
    """The app defaults to the longest realised window: the documents quote it first, then the last five years."""
    text = (ROOT / "docs" / "templates" / name).read_text(encoding="utf-8")
    full = text.find("{{sensitivity:like_for_like.full_sample.worst_of_coupon|")
    recent = text.find("{{sensitivity:like_for_like.last_5y.worst_of_coupon|")
    assert 0 <= full < recent


Mutator = Callable[[dict], None]


def _at(metrics: dict, ref: str) -> tuple[object, object]:
    """(container, key) of `section:path` in `metrics` ({section: parsed JSON}), for an assignment."""
    ph = parse_placeholder(ref)
    parent = resolve(metrics[ph.section], ph.steps[:-1]) if len(ph.steps) > 1 else metrics[ph.section]
    last = ph.steps[-1]
    return parent, (last.key if last.kind == "key" else last.index)


def get(metrics: dict, ref: str) -> object:
    parent, key = _at(metrics, ref)
    return parent[key]


def put(metrics: dict, ref: str, value: object) -> None:
    parent, key = _at(metrics, ref)
    parent[key] = value


def negate(ref: str) -> Mutator:
    return lambda m: put(m, ref, -get(m, ref) if get(m, ref) != 0 else 1.0)


def flip(ref: str) -> Mutator:
    return lambda m: put(m, ref, not get(m, ref))


def setter(ref: str, value: object) -> Mutator:
    return lambda m: put(m, ref, copy.deepcopy(value))


def cross(ref: str, other: str) -> Mutator:
    """Move `ref` to the other side of `other` (10% beyond it), whichever side it is on now: the comparison flips."""
    return lambda m: put(m, ref, get(m, other) / 1.1 if get(m, ref) > get(m, other) else get(m, other) * 1.1)


CMP = "validation:timestep_convergence.pricing_check_comparison"
# A compared block for the perturbations that need one when the live block is not compared.
COMPARED_BLOCK = {
    "compared": True,
    "headline_steps_per_year": 252,
    "check_steps_per_year": 52,
    "pricing_n_estimates": 13,
    "implied_difference_check_minus_headline_bp": {"value": 1.5, "stderr": 0.3},
    "measured_difference_check_minus_headline_bp": {"value": 2.6, "stderr": 0.3},
    "measured_minus_implied_bp": {"value": 1.1, "stderr": 0.4},
    "z": 2.5,
    "p_value_two_sided": 0.012,
    "agree": False,
}


def comparison(**changes) -> Mutator:
    def mutate(m: dict) -> None:
        block = get(m, CMP)
        if not block.get("compared"):
            block = copy.deepcopy(COMPARED_BLOCK)
        put(m, CMP, {**block, **changes})

    return mutate


def toggle_compared(m: dict) -> None:
    block = get(m, CMP)
    put(m, CMP, {"compared": False, "reason": "pricing.json describes another market (test input)"} if block.get("compared") else copy.deepcopy(COMPARED_BLOCK))


def flip_agreement_side(m: dict) -> None:
    comparison(agree=False)(m)
    block = get(m, CMP)
    block["measured_minus_implied_bp"] = {**block["measured_minus_implied_bp"], "value": -block["measured_minus_implied_bp"]["value"]}


def flip_implied_sign(m: dict) -> None:
    """The fit's implied difference changes sign, the measured-minus-implied gap does not: a larger gap does not mean a larger bias."""
    comparison(agree=False)(m)
    block = get(m, CMP)
    implied = block["implied_difference_check_minus_headline_bp"]
    block["implied_difference_check_minus_headline_bp"] = {**implied, "value": -implied["value"]}


def bias_unavailable(m: dict) -> None:
    """What scripts/run_backtest_historical_terms.py writes when today's proxy market is incomplete (e.g. no VSTOXX print yet)."""
    m["backtest_historical_terms"]["bias"] = {"available": False, "reason": "proxy market incomplete on 2026-10-30 (test input)"}


def no_loss_launches(m: dict) -> None:
    """What summarize_historical_terms writes for a launch window without a capital loss (e.g. --launch-start after 2008)."""
    cv = m["backtest_historical_terms"]["coupon_vs_irr"]
    cv.update(n_loss_launches=0, mean_coupon_loss_launches=None, mean_vol_loss_launches=None)


def all_checks_pass(m: dict) -> None:
    m["validation"]["checks"] = {k: True for k in m["validation"]["checks"]}
    m["validation"]["all_passed"] = True


def surface_check(m: dict) -> None:
    e = m["validation"]["eurex_repricing_252"]
    e["passed_vs_surface"] = not e["passed_vs_surface"]
    e["n_failed_vs_surface_inside_2sd"] = 0 if e["passed_vs_surface"] else 3


CLUSTERS = "backtest:scenarios.sx5e_base.coupon_independent.loss_launch_clusters"


def add_2015_cluster(m: dict) -> None:
    get(m, CLUSTERS).append({"start": "2015-03-02", "end": "2015-04-30", "count": 40, "n_runs": 1, "worst_loss": 0.45})


FULL_HISTORY = "sx5e_base_full_history"


def toggle_full_history(m: dict) -> None:
    """Remove the start-date scenario of scripts/run_backtest.py if the metrics hold it, else add one:
    docs/results.md quotes it when it exists and says no other start date is tested when it does not."""
    scenarios = m["backtest"]["scenarios"]
    if FULL_HISTORY in scenarios:
        del scenarios[FULL_HISTORY]
        return
    full = copy.deepcopy(scenarios["sx5e_base"])
    full["launches"].update(first_launch="1986-12-31", n_launches=8760, effective_independent_windows=7.9)
    full["coupon_independent"]["p_matured_capital_loss"] = 0.071
    scenarios[FULL_HISTORY] = full


TERM_STRUCTURE = "crisis_2008_term_structure"


def toggle_term_structure(m: dict) -> None:
    """Mark the term-structured 2008 scenario of scripts/run_risk.py as not computed if the metrics hold a computed one
    (what run_risk.py writes without the VSTOXX term-structure file), else add a computed one."""
    scenarios = m["risk"]["scenarios"]
    if (scenarios.get(TERM_STRUCTURE) or {}).get("computed"):
        scenarios[TERM_STRUCTURE] = {"computed": False, "reason": "data/processed/vstoxx_term_structure.csv absent (test input)"}
        return
    term = copy.deepcopy(scenarios["crisis_2008_like"])
    term.update(
        computed=True,
        shift_by_tenor=[{"sub_index": "V6I1", "tenor_years": 0.0833, "shift_vol_points": 38.8}],
        shift_at_5y_vol_points=11.8,
        unhedged_eur=3.8e6,
        delta_hedged_eur=1.5e6,
        pnl_minus_parallel_eur=-5.4e5,
        pnl_minus_parallel_stderr=3.0e3,
    )
    scenarios[TERM_STRUCTURE] = term


def escalate_paths(m: dict) -> None:
    """What scripts/run_pricing.py writes when the coupon SE target needed more paths than requested."""
    mc = m["pricing"]["mc"]
    if mc["paths_escalated"]:
        mc.update(paths_escalated=False, n_paths=mc["n_paths_requested"])
    else:
        mc.update(paths_escalated=True, n_paths=2 * mc["n_paths_requested"])


def drop_last(ref: str) -> Mutator:
    return lambda m: put(m, ref, get(m, ref)[:-1])


def add_failed_row(ref: str) -> Mutator:
    row = {"T": 2.0, "kind": "put", "moneyness": 0.6, "error_bp": 3.0, "limit_error_bp": 2.5, "limit_stderr_bp": 0.2, "z": 4.0}
    return lambda m: put(m, ref, [*get(m, ref), row] if get(m, ref) else [row])


def mark_not_computed(ref: str, reason: str) -> Mutator:
    """What a script writes for a block it could not compute: {computed: false, reason} and nothing else.
    Skips when the live block is already not computed: there is then no computed branch to move away from."""

    def mutate(m: dict) -> None:
        if not get(m, ref).get("computed"):
            pytest.skip(f"{ref} is not computed in the live metrics")
        put(m, ref, {"computed": False, "reason": reason})

    return mutate


def mark_scenario_not_computed(section: str, key: str, reason: str) -> Mutator:
    """A scenario of risk.json or backtest.json written as not computed; skips when the live one is not computed."""

    def mutate(m: dict) -> None:
        scenarios = m[section]["scenarios"]
        if not (scenarios.get(key) or {}).get("computed"):
            pytest.skip(f"{section}.json: scenarios.{key} is not computed in the live metrics")
        scenarios[key] = {"computed": False, "reason": reason}

    return mutate


COVID = "covid_2020_like"
DECREMENT = "sx5e_decrement_5pct"
toggle_covid = mark_scenario_not_computed("risk", COVID, "VSTOXX term structure of 2020 absent (test input)")
toggle_decrement = mark_scenario_not_computed("backtest", DECREMENT, "gross-return history absent (test input)")


def change_to(ref: str, value: object) -> Mutator:
    """Set `ref` to `value`; skips when the live value already is `value` (nothing to move across)."""

    def mutate(m: dict) -> None:
        if get(m, ref) == value:
            pytest.skip(f"{ref} is already {value!r} in the live metrics")
        put(m, ref, copy.deepcopy(value))

    return mutate


def z_branch(ref: str, step: int) -> Mutator:
    """Move a z-score to another of the three branches z <= -2, |z| < 2, z >= 2: one step or two steps round, whatever
    branch the live value is in, so that the two mutators together reach both other branches."""
    branches = (-3.0, 0.5, 3.0)

    def mutate(m: dict) -> None:
        z = get(m, ref)
        now = 0 if z <= -2 else 2 if z >= 2 else 1
        put(m, ref, branches[(now + step) % 3])

    return mutate


VOL_GAP = "hedging:history.vol_gap"


def toggle_vol_gap_reading(m: dict) -> None:
    """The history slope reading (positive slope at z >= 2) switched on or off."""
    g = get(m, VOL_GAP)
    if g["ols_slope_eur_per_vol_point"] > 0 and g["ols_slope_z"] >= 2:
        g.update(ols_slope_eur_per_vol_point=-abs(g["ols_slope_eur_per_vol_point"]), ols_slope_z=1.0)
    else:
        g.update(ols_slope_eur_per_vol_point=abs(g["ols_slope_eur_per_vol_point"]) or 1.0e4, ols_slope_z=3.0)


def set_status(ref: str, status: str, reason: str) -> Mutator:
    """An in-life block of inlife.json with another status and its reason."""
    return lambda m: put(m, ref, {**get(m, ref), "status": status, "reason": reason})


def all_criteria_met(m: dict) -> None:
    if all(c["met"] for c in m["pde"]["t_min_study"]["criteria"]):
        pytest.skip("every t_min criterion is met in the live metrics")
    for c in m["pde"]["t_min_study"]["criteria"]:
        c["met"] = True


def ecb_curves_unavailable(m: dict) -> None:
    """What run_pricing.py writes when the ECB curves of the valuation date cannot be read."""
    for d in m["pricing"]["issuer_economics"]["discount_curve_choice"]:
        if d["curve"] != "parity":
            d.update(available=False, reason="ECB yield curve not published for the valuation date (test input)")


def parity_curve_only(m: dict) -> None:
    choices = m["pricing"]["issuer_economics"]["discount_curve_choice"]
    m["pricing"]["issuer_economics"]["discount_curve_choice"] = [d for d in choices if d["curve"] == "parity"]


def drop_scenario_row(name: str) -> Mutator:
    """client.json: scenario_table without the archetype `name`."""
    return lambda m: put(m, "client:scenario_table", [s for s in get(m, "client:scenario_table") if s["name"] != name])


def no_note_priced(m: dict) -> None:
    for e in m["benchmark"]["entries"]:
        if e["status"] == "priced":
            e["status"] = "not_priced"


def priced_like_for_like(m: dict) -> None:
    """Every like-for-like flag of the priced benchmark notes set true: the gap then lists no item."""
    for e in m["benchmark"]["entries"]:
        for f in (e.get("like_for_like") or {}).get("flags", []):
            f["like_for_like"] = True


PRIIPS_UNAVAILABLE = "history unusable: the last close is 11 days before the valuation date (test input)"
PRIIPS_CRM = "CRM 8 above 6 (credit quality step 6, subordinated): no CRM class and no SRI are published (test input)"


def priips_unavailable(m: dict) -> None:
    """What scripts/run_priips.py writes when the history window or pricing.json is unusable: no market risk, no SRI, no figure."""
    m["priips"].update(market_risk=None, sri=None, figures=[], unavailable_reason=PRIIPS_UNAVAILABLE)


def priips_no_sri(m: dict) -> None:
    """Market risk computed, no SRI published (a credit risk class above 6); skips when the live file holds no estimate."""
    if not m["priips"].get("figures") or not m["priips"].get("sri"):
        pytest.skip("priips.json holds no computed estimate in the live metrics")
    m["priips"]["sri"].update(value=None, reason=PRIIPS_CRM)


def drop_last_credit_step(m: dict) -> None:
    if not m["priips"].get("sri"):
        pytest.skip("priips.json holds no SRI in the live metrics")
    steps = m["priips"]["sri"]["by_credit_quality_step"]
    steps.pop(list(steps)[-1])


PDE_NO_PRICING = "pricing.json describes another market (test input)"
PDE_NO_RISK = "risk.json absent (test input)"
PDE_NO_VALIDATION = "validation.json describes another market (test input)"


def pde_headline_not_compared(m: dict) -> None:
    """What scripts/run_pde.py writes when pricing.json is unusable: no Monte Carlo minus PDE figure, its reason."""
    put(m, "pde:mc_headline_minus_pde_bp", {"value": None, "stderr": None, "z": None, "reason": PDE_NO_PRICING})


def pde_no_mc_delta(m: dict) -> None:
    """What scripts/run_pde.py writes when risk.json is unusable: the PDE hedge alone, the Monte Carlo fields null."""
    get(m, "pde:greeks.hedges_per_10m_pde").update(mc_252_contracts=None, mc_252_contracts_stderr=None, mc_minus_pde_contracts=None, z=None, mc_source=PDE_NO_RISK)


def pde_no_validation(m: dict) -> None:
    """What scripts/run_pde.py writes when validation.json is unusable: no failure rows, no dt-fit column."""
    put(m, "pde:vanilla_repricing.validation_failures", {"rows": None, "reason": PDE_NO_VALIDATION})
    for r in get(m, "pde:timestep_bias.rows"):
        r.update(validation_fit_bias_bp=None, validation_fit_bias_stderr_bp=None)


NO_FLAT_VOL = "the solved local-vol coupon is above the flat Black-Scholes coupon at the end of the range searched (test input)"


def implied_flat_vol_not_found(m: dict) -> None:
    """What run_pricing writes when no flat vol of the hard range reproduces the local-vol coupon: null numbers, the reason."""
    get(m, "pricing:flat_bs.implied_flat_vol_of_note").update(flat_sigma=None, stderr=None, coupon_at_root=None, slope_coupon_per_vol_point=None, unavailable_reason=NO_FLAT_VOL)
    put(m, "pricing:flat_bs.skew_effect.implied_flat_vol_minus_5y_atm_forward_vol_vol_points", {"value": None, "stderr": None, "reason": "no implied flat vol of the note (test input)"})


TEACHERS_SKIPPED = "the comparisons were left out of this run (test input)"


def teachers_quick_run(m: dict) -> None:
    """What scripts/train_teachers.py --quick writes under `mode`: docs/results.md then says the figures of the section are not results."""
    m["teachers"]["mode"] = "quick"


def teachers_one_absent(m: dict) -> None:
    """A teacher without a finished block (teachers_absent): it is named and no training or test size is quoted."""
    m["teachers"]["teachers_absent"] = {"cev": "no finished block (test input)"}


def teachers_drop_last_row(m: dict) -> None:
    """One row less in the summary, as for a teacher without a block: one line less in the tables of README.md and docs/results.md."""
    m["teachers"]["summary"].pop()


def teachers_comparison_skipped(m: dict) -> None:
    """What --skip-comparison writes for the rule 'variance': no scenario and the reason."""
    m["teachers"]["comparison"].update(skipped=True, reason=TEACHERS_SKIPPED, scenarios=[])


def toggle_at_bounds(model: str) -> Mutator:
    """Empty the list of the fitted parameters on a calibration bound, or fill it when it is empty."""

    def mutate(m: dict) -> None:
        block = m["teacher_anchors"]["eurex_fit"][model]["calibration"]
        block["at_bounds"] = [] if block["at_bounds"] else ["lam (upper)"]

    return mutate


# Every metrics value a template branches on (rd.branch_refs), with the perturbations that move it across the
# branch: each must keep every template rendering and change its wording (numbers aside).
PERTURBATIONS: dict[str, list[Mutator]] = {
    "pricing:flat_bs.implied_flat_vol_of_note.flat_sigma": [implied_flat_vol_not_found],
    "pricing:flat_bs.skew_effect.implied_flat_vol_minus_5y_atm_forward_vol_vol_points.value": [negate("pricing:flat_bs.skew_effect.implied_flat_vol_minus_5y_atm_forward_vol_vol_points.value")],
    "risk:exposures_inception.theta_1w.horizon_years": [setter("risk:exposures_inception.theta_1w.horizon_years", 0.04)],
    "risk:exposures_inception.vega.bank_eur_per_10m": [negate("risk:exposures_inception.vega.bank_eur_per_10m")],
    "risk:exposures_inception.gamma.bank_eur_per_10m": [negate("risk:exposures_inception.gamma.bank_eur_per_10m")],
    "risk:exposures_inception.dividend_sticky_moneyness.bank_eur_per_10m": [negate("risk:exposures_inception.dividend_sticky_moneyness.bank_eur_per_10m")],
    # the documents read the sign of the worst-of correlation exposure on the longest window, the app's default
    "risk:worst_of.full_sample_window.correlation_per_plus_0_05_parallel.bank_eur": [negate("risk:worst_of.full_sample_window.correlation_per_plus_0_05_parallel.bank_eur")],
    # a side (long / short) is named only for an exposure risk.json flags as significant (|z| >= SIGNIFICANCE_Z)
    "risk:exposures_inception.vega.significant": [flip("risk:exposures_inception.vega.significant")],
    "risk:exposures_inception.gamma.significant": [flip("risk:exposures_inception.gamma.significant")],
    "risk:exposures_inception.dividend_sticky_moneyness.significant": [flip("risk:exposures_inception.dividend_sticky_moneyness.significant")],
    "risk:worst_of.full_sample_window.correlation_per_plus_0_05_parallel.significant": [flip("risk:worst_of.full_sample_window.correlation_per_plus_0_05_parallel.significant")],
    "pricing:coupon_rounding_stability.resolved": [flip("pricing:coupon_rounding_stability.resolved")],
    "surrogate:speed.mc_100k_price_se_bp": [cross("surrogate:speed.mc_100k_price_se_bp", "surrogate:accuracy_bp.all.price.rmse")],
    "surrogate:accuracy_bp.all.price.rmse": [cross("surrogate:accuracy_bp.all.price.rmse", "surrogate:speed.mc_100k_price_se_bp")],
    "backtest_historical_terms:today.fixed_coupon_is_placeholder": [flip("backtest_historical_terms:today.fixed_coupon_is_placeholder")],
    "backtest_historical_terms:bias.effects_bp.total_proxy_minus_local_vol_quoted": [negate("backtest_historical_terms:bias.effects_bp.total_proxy_minus_local_vol_quoted")],
    f"{CMP}.compared": [toggle_compared],
    f"{CMP}.agree": [lambda m: comparison(agree=not get(m, CMP).get("agree", False))(m)],
    f"{CMP}.measured_minus_implied_bp.value": [flip_agreement_side],
    f"{CMP}.implied_difference_check_minus_headline_bp.value": [flip_implied_sign],
    "backtest_historical_terms:bias.available": [bias_unavailable],
    "backtest_historical_terms:coupon_vs_irr.n_loss_launches": [no_loss_launches],
    "validation:all_passed": [all_checks_pass],
    "validation:vanilla_repricing_252.failed_inside_2sd": [setter("validation:vanilla_repricing_252.failed_inside_2sd", []), add_failed_row("validation:vanilla_repricing_252.failed_inside_2sd")],
    "validation:discretisation_extrapolation.failed_inside_2sd": [setter("validation:discretisation_extrapolation.failed_inside_2sd", []), add_failed_row("validation:discretisation_extrapolation.failed_inside_2sd")],
    "validation:eurex_repricing_252.passed_vs_settlement": [flip("validation:eurex_repricing_252.passed_vs_settlement")],
    "validation:eurex_repricing_252.passed_vs_surface": [surface_check],
    "validation:checks.static_replication_local_vol_reference_mc_steps": [flip("validation:checks.static_replication_local_vol_reference_mc_steps")],
    # compared with the protection barrier, an asserted product term (60%): the strike moves across it instead
    "pricing:decomposition.maturity.lowest_fitted_strike_over_initial_level": [cross("pricing:decomposition.maturity.lowest_fitted_strike_over_initial_level", "pricing:spec.protection_barrier")],
    "pricing:spec.protection_barrier": [cross("pricing:decomposition.maturity.lowest_fitted_strike_over_initial_level", "pricing:spec.protection_barrier")],
    CLUSTERS: [add_2015_cluster, setter(CLUSTERS, [])],
    "calibration:arbitrage.final_wide_grid.n_butterfly_violations": [setter("calibration:arbitrage.final_wide_grid.n_butterfly_violations", 3)],
    "calibration:arbitrage.final_wide_grid.n_calendar_violations": [setter("calibration:arbitrage.final_wide_grid.n_calendar_violations", 2)],
    "pricing:mc.antithetic": [flip("pricing:mc.antithetic")],
    "pricing:decomposition.end_probability_by_observation": [drop_last("pricing:decomposition.end_probability_by_observation")],
    "backtest:scenarios.sx5e_base.coupon_independent.end_probability": [drop_last("backtest:scenarios.sx5e_base.coupon_independent.end_probability")],
    "pricing:decomposition.maturity.p_capital_loss.value": [cross("pricing:decomposition.maturity.p_capital_loss.value", "backtest:scenarios.sx5e_base.coupon_independent.p_matured_capital_loss")],
    "backtest:scenarios.sx5e_base.coupon_independent.p_matured_capital_loss": [cross("backtest:scenarios.sx5e_base.coupon_independent.p_matured_capital_loss", "pricing:decomposition.maturity.p_capital_loss.value")],
    "pricing:mc.stderr_target_met": [flip("pricing:mc.stderr_target_met")],
    "pricing:mc.paths_escalated": [escalate_paths],
    "backtest:scenarios": [toggle_full_history, toggle_decrement],
    "risk:scenarios": [toggle_term_structure, toggle_covid],
    # the headline and reference grids differ (both 252 today): docs/results.md names the headline grid apart
    "validation:timestep_convergence.reference_mc_steps_per_year": [setter("validation:timestep_convergence.reference_mc_steps_per_year", 104)],
    "pricing:mc.steps_per_year": [setter("pricing:mc.steps_per_year", 104)],
    "backtest:data.launch_start": [setter("backtest:data.launch_start", "2001-01-02")],
    "backtest:data.stocks.first_date": [setter("backtest:data.stocks.first_date", "1999-01-04")],
    "backtest_historical_terms:bias.proxy_applied_to_today.coupon": [cross("backtest_historical_terms:bias.proxy_applied_to_today.coupon", "backtest_historical_terms:historical_coupon.median")],
    "backtest_historical_terms:historical_coupon.median": [cross("backtest_historical_terms:historical_coupon.median", "backtest_historical_terms:bias.proxy_applied_to_today.coupon")],
    "sensitivity:index_vol_gap.implied_minus_realised_last_5y_vol_points": [
        setter("sensitivity:index_vol_gap.implied_minus_realised_last_5y_vol_points", 3.0),
        setter("sensitivity:index_vol_gap.implied_minus_realised_last_5y_vol_points", -3.0),
    ],
    "risk:vega_by_maturity_bucket.buckets": [drop_last("risk:vega_by_maturity_bucket.buckets")],
    # PDE cross-check (pde.json, scripts/run_pde.py)
    "pde:mc_headline_minus_pde_bp.within_2se": [flip("pde:mc_headline_minus_pde_bp.within_2se")],
    "pde:greeks.delta_vs_mc_1008.within_2se": [flip("pde:greeks.delta_vs_mc_1008.within_2se")],
    "pde:timestep_bias.rows": [drop_last("pde:timestep_bias.rows")],
    "pde:t_min_study.recommend_t_min_1_365": [flip("pde:t_min_study.recommend_t_min_1_365")],
    "pde:t_min_study.criteria": [all_criteria_met],
    # null-with-reason states of pde.json when pricing.json, risk.json or validation.json is unusable
    "pde:mc_headline_minus_pde_bp.value": [pde_headline_not_compared],
    "pde:greeks.hedges_per_10m_pde.mc_252_contracts": [pde_no_mc_delta],
    "pde:vanilla_repricing.validation_failures": [pde_no_validation],
    # client view and issuer economics
    "client:scenario_table": [drop_scenario_row("called_at_4")],  # a row neither the note nor the product sheets select
    "client:vs_index.total_return.capital_loss_launches.share_alternative_better": [setter("client:vs_index.total_return.capital_loss_launches.share_alternative_better", 0.9)],
    "pricing:issuer_economics.discount_curve_choice": [ecb_curves_unavailable, parity_curve_only],
    "pricing:issuer_economics.curve_spreads.parity_minus_aaa_5y_bp": [change_to("pricing:issuer_economics.curve_spreads.parity_minus_aaa_5y_bp", None)],
    "pricing:issuer_economics.curve_spreads.parity_minus_estr_1y_bp": [change_to("pricing:issuer_economics.curve_spreads.parity_minus_estr_1y_bp", None)],
    # simulated hedging (hedging.json, scripts/run_hedging.py)
    "hedging:model_world.computed": [mark_not_computed("hedging:model_world", "pricing.json describes another market (test input)")],
    "hedging:model_world.by_frequency.daily.pnl_mean_within_2se_of_zero": [flip("hedging:model_world.by_frequency.daily.pnl_mean_within_2se_of_zero")],
    "hedging:slv_world.computed": [mark_not_computed("hedging:slv_world", "model_risk.json absent (test input)")],
    "hedging:slv_world.by_eta": [drop_last("hedging:slv_world.by_eta")],
    "hedging:slv_world.repricing_verdict.quotable": [flip("hedging:slv_world.repricing_verdict.quotable")],
    "hedging:history.computed": [mark_not_computed("hedging:history", "VSTOXX history absent (test input)")],
    "hedging:history.pnl.z": [z_branch("hedging:history.pnl.z", 1), z_branch("hedging:history.pnl.z", 2)],
    "hedging:history.vol_gap.ols_slope_eur_per_vol_point": [toggle_vol_gap_reading],
    "hedging:history.vol_gap.ols_slope_z": [toggle_vol_gap_reading],
    # model risk (model_risk.json): the band is quoted as a band only when its repricing rule passes
    "model_risk:coupon_by_mixing": [drop_last("model_risk:coupon_by_mixing")],
    "model_risk:band_bp.quotable": [flip("model_risk:band_bp.quotable")],
    # dividends, repo and the decrement index (dividends.json)
    "dividends:schedule.computed": [mark_not_computed("dividends:schedule", "FEXD settlements absent (test input)")],
    "dividends:fesx_minus_parity_points_reason": [change_to("dividends:fesx_minus_parity_points_reason", "FESX settlements absent (test input)")],
    "dividends:seasonal_forward.computed": [mark_not_computed("dividends:seasonal_forward", "FEXD settlements absent (test input)")],
    "dividends:seasonal_forward.default": [setter("dividends:seasonal_forward.default", "seasonal")],
    "dividends:decrement.computed": [mark_not_computed("dividends:decrement", "gross-return history absent (test input)")],
    # in-life valuation, market history, PRIIPs-type estimate, benchmark
    "inlife:retro_note.status": [set_status("inlife:retro_note", "not_valued", "fewer than two archived dates (test input)")],
    "inlife:live_tracking.status": [set_status("inlife:live_tracking", "not_tracked", "no published note on record (test input)")],
    "market_history:summary.n_dates": [change_to("market_history:summary.n_dates", 1)],
    "priips:figures": [priips_unavailable],
    "priips:sri.value": [priips_no_sri],
    "priips:scenarios.status": [setter("priips:scenarios.status", "computed")],
    "priips:sri.by_credit_quality_step": [drop_last_credit_step],
    "benchmark:entries": [no_note_priced, priced_like_for_like],
    # teachers beyond Black-Scholes (teachers.json, teacher_anchors.json: hand-run files, carried through a refresh)
    "teachers:mode": [teachers_quick_run],
    "teachers:teachers_absent": [teachers_one_absent],
    "teachers:summary": [teachers_drop_last_row],
    "teachers:comparison.scenarios": [teachers_comparison_skipped],
    "teacher_anchors:eurex_fit.bates.calibration.at_bounds": [toggle_at_bounds("bates")],
    "teacher_anchors:eurex_fit.merton.calibration.at_bounds": [toggle_at_bounds("merton")],
}


def wording(text: str) -> str:
    """`text` with every number replaced by '#': what is left is the wording."""
    return re.sub(r"[+-]?\d(?:[\d,.]*\d)?", "#", text)


def render_real_templates(metrics: dict, tmp_path: Path) -> dict[str, str]:
    """The repository's templates rendered against `metrics` ({section: parsed JSON}) written under `tmp_path`."""
    mdir = tmp_path / "metrics"
    mdir.mkdir(parents=True, exist_ok=True)
    for name, data in metrics.items():
        (mdir / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    m = rd.Metrics(mdir)
    return {t.name: rd.render_template(t, m, ROOT).text for t in rd.find_templates(ROOT)}


def live_metrics() -> dict:
    mdir = rd.default_metrics_dir(ROOT)
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(mdir).glob("*.json"))}


@IN_REFRESH_STAGING
def test_documents_say_so_when_the_proxy_bias_is_not_measured(tmp_path):
    """bias.available false (today's VSTOXX, curve or dividend proxy missing): no bias figure is quoted, the reason is."""
    metrics = copy.deepcopy(live_metrics())
    bias_unavailable(metrics)
    docs = render_real_templates(metrics, tmp_path)
    assert "not measured in this run: proxy market incomplete on 2026-10-30 (test input)" in docs["results.md.tmpl"]
    assert "the proxy itself quotes" not in docs["results.md.tmpl"] and "the proxy gives" not in docs["note.md.tmpl"]
    assert "not like for like (flat vol against local vol)" in docs["note.md.tmpl"]


@IN_REFRESH_STAGING
def test_results_say_no_other_start_date_is_tested_only_without_the_full_history_scenario(tmp_path):
    """backtest.json: scenarios.sx5e_base_full_history (scripts/run_backtest.py) is quoted when present; the claim that no
    other start date is tested appears only when it is absent."""
    with_full, without_full = copy.deepcopy(live_metrics()), copy.deepcopy(live_metrics())
    if FULL_HISTORY not in with_full["backtest"]["scenarios"]:
        toggle_full_history(with_full)
    else:
        toggle_full_history(without_full)
    results_with = render_real_templates(with_full, tmp_path / "with")["results.md.tmpl"]
    results_without = render_real_templates(without_full, tmp_path / "without")["results.md.tmpl"]
    assert "no other start date is tested" not in results_with and "Launched from " in results_with
    assert "no other start date is tested" in results_without and "Launched from " not in results_without and FULL_HISTORY not in results_without


@IN_REFRESH_STAGING
def test_documents_say_the_term_structured_shock_is_not_measured_only_when_it_is_not(tmp_path):
    """risk.json: scenarios.crisis_2008_term_structure (scripts/run_risk.py) is quoted when computed; 'not measured' only otherwise."""
    computed, absent = copy.deepcopy(live_metrics()), copy.deepcopy(live_metrics())
    if (computed["risk"]["scenarios"].get(TERM_STRUCTURE) or {}).get("computed"):
        toggle_term_structure(absent)
    else:
        toggle_term_structure(computed)
    with_term = render_real_templates(computed, tmp_path / "computed")
    without_term = render_real_templates(absent, tmp_path / "absent")
    assert "a term-structured scenario is not measured" not in with_term["results.md.tmpl"]
    assert "in place of the parallel shift" in with_term["results.md.tmpl"] and "in place of the parallel shift" not in without_term["results.md.tmpl"]
    assert "not measured)" not in with_term["note.md.tmpl"] and "VSTOXX term structure instead, net" in with_term["note.md.tmpl"]
    assert "a term-structured scenario is not measured" in without_term["results.md.tmpl"] and "not measured)" in without_term["note.md.tmpl"]


@IN_REFRESH_STAGING
def test_documents_name_a_side_only_for_a_significant_exposure(tmp_path):
    """risk.json: <exposure>.significant (scripts/run_risk.py, |z| >= SIGNIFICANCE_Z): without it, no long or short is claimed."""
    metrics = copy.deepcopy(live_metrics())
    for factor in ("vega", "gamma", "dividend_sticky_moneyness"):
        metrics["risk"]["exposures_inception"][factor]["significant"] = False
    metrics["risk"]["worst_of"]["full_sample_window"]["correlation_per_plus_0_05_parallel"]["significant"] = False
    docs = render_real_templates(metrics, tmp_path)
    for name in ("results.md.tmpl", "note.md.tmpl"):
        assert docs[name].count("not significantly different from zero, z = ") == 4
        assert not re.search(r"(?<!nor )\b(?:long|short) (?:vega|vol|gamma|dividends|correlation)\b", docs[name])


@IN_REFRESH_STAGING
@pytest.mark.parametrize(("implied", "gap", "larger"), [(1.5, 1.0, True), (-1.5, -1.0, True), (1.5, -1.0, False), (-1.5, 1.0, False)])
def test_time_step_wording_says_larger_only_when_the_measured_difference_is_larger_in_size(implied, gap, larger, tmp_path):
    """'the bias left may be larger' needs |measured| > |implied|, i.e. the gap measured - implied of the sign of implied."""
    metrics = copy.deepcopy(live_metrics())
    comparison(
        agree=False,
        implied_difference_check_minus_headline_bp={"value": implied, "stderr": 0.3},
        measured_difference_check_minus_headline_bp={"value": implied + gap, "stderr": 0.3},
        measured_minus_implied_bp={"value": gap, "stderr": 0.4},
    )(metrics)
    docs = render_real_templates(metrics, tmp_path)
    assert ("may be larger than the fit's figure" in docs["results.md.tmpl"]) is larger
    assert "the residual bias may be larger" not in docs["note.md.tmpl"]  # the note points to the Method section of docs/results.md
    assert ("is not confirmed" in docs["results.md.tmpl"]) is not larger


def test_every_branch_of_the_templates_has_a_perturbation():
    refs = {ref for t in rd.find_templates(ROOT) for ref in rd.branch_refs(t, ROOT)}
    missing = sorted(refs - set(PERTURBATIONS))
    assert missing == [], f"add a perturbation to PERTURBATIONS for each value a template branches on: {missing}"


@IN_REFRESH_STAGING
@pytest.mark.parametrize(("ref", "i"), [(ref, i) for ref, mutators in PERTURBATIONS.items() for i in range(len(mutators))])
def test_templates_render_and_reword_under_each_perturbation(ref, i, tmp_path):
    base_metrics = live_metrics()
    base = render_real_templates(base_metrics, tmp_path / "base")
    perturbed_metrics = copy.deepcopy(base_metrics)
    PERTURBATIONS[ref][i](perturbed_metrics)
    try:
        perturbed = render_real_templates(perturbed_metrics, tmp_path / "perturbed")
    except RenderError as e:
        pytest.fail(f"perturbing {ref} breaks the rendering:\n" + "\n".join(e.problems))
    changed = [name for name in base if wording(base[name]) != wording(perturbed[name])]
    assert changed, f"perturbing {ref} (mutator {i}) changes no wording in any template: the branch it should drive is dead or missing"


OWN = ("results.md.tmpl", "note.md.tmpl")


def render_with(tmp_path: Path, *mutators: Mutator, names: tuple[str, ...] = OWN) -> dict[str, str]:
    """The templates `names` rendered against a copy of the live metrics altered by `mutators`."""
    metrics = copy.deepcopy(live_metrics())
    for mutate in mutators:
        mutate(metrics)
    mdir = tmp_path / "metrics"
    mdir.mkdir(parents=True, exist_ok=True)
    for name, data in metrics.items():
        (mdir / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    m = rd.Metrics(mdir)
    return {name: rd.render_template(ROOT / "docs" / "templates" / name, m, ROOT).text for name in names}


def section(text: str, heading: str) -> str:
    """The section under `heading`, to the next heading of the same or a higher level."""
    start = text.index(heading)
    nxt = re.search(r"^#{1,3} ", text[start + len(heading) :], flags=re.MULTILINE)
    return text[start : start + len(heading) + nxt.start()] if nxt else text[start:]


@IN_REFRESH_STAGING
@pytest.mark.parametrize("agree", [True, False])
def test_mc_minus_pde_agreement_is_worded_by_its_flag(agree, tmp_path):
    """pde.json: mc_headline_minus_pde_bp.within_2se: agreement is claimed at two stated SEs only."""
    docs = render_with(tmp_path, setter("pde:mc_headline_minus_pde_bp.within_2se", agree))
    results, note = docs["results.md.tmpl"], docs["note.md.tmpl"]
    assert ("agreement within two of the stated standard errors" in results) is agree
    assert ("more than two standard errors apart, a gap the stated SE does not cover" in results) is not agree
    assert ("within two of its stated SEs" in note) is agree and ("more than two SEs apart" in note) is not agree


@IN_REFRESH_STAGING
def test_pde_blocks_give_their_reason_when_an_input_is_unusable(tmp_path):
    """pde.json null-with-reason states (run_pde.py): every document renders and says why."""
    docs = render_with(tmp_path, pde_headline_not_compared, pde_no_mc_delta, pde_no_validation)
    results, note = docs["results.md.tmpl"], docs["note.md.tmpl"]
    assert f"The Monte Carlo headline is not set against the PDE in this run ({PDE_NO_PRICING})." in results
    assert f"not set against the Monte Carlo in this run ({PDE_NO_PRICING})." in note
    assert f"with no Monte Carlo delta to set against it in this run ({PDE_NO_RISK})" in results
    assert "I have not pinned down where that gap comes from" not in results
    assert f"the Monte Carlo failures of `validation.json` are not set against the PDE in this run ({PDE_NO_VALIDATION})" in results
    assert "| not available |" in section(results, "### PDE cross-check")


@IN_REFRESH_STAGING
@pytest.mark.parametrize("found", [True, False])
def test_results_quote_the_implied_flat_vol_or_say_why_it_is_not_computed(found, tmp_path):
    """pricing.json flat_bs.implied_flat_vol_of_note: a number with its SE and its gap to the ATM-forward vol, or (no flat vol of
    the hard range reproduces the coupon, run_pricing) null with the reason: the row says so instead of failing to render."""
    star = live_metrics()["pricing"]["flat_bs"]["implied_flat_vol_of_note"]
    if star["flat_sigma"] is None:
        pytest.skip("the live pricing.json already holds the null case")
    docs = render_with(tmp_path, *(() if found else (implied_flat_vol_not_found,)))
    row = next(line for line in docs["results.md.tmpl"].splitlines() if line.startswith("| Flat vol that reproduces the local-vol coupon |"))
    if found:
        assert f"{format_value(star['flat_sigma'], 'pct', '2')} (SE " in row and "the ATM-forward vol (" in row and "not computed" not in row
    else:
        assert f"| not computed: {NO_FLAT_VOL} |" in row and "vol points" not in row
    # the caption of the skew figure names the implied flat vol only when the figure marks it (scripts/run_pricing.py)
    lines = docs["results.md.tmpl"].splitlines()
    caption = lines[next(i for i, line in enumerate(lines) if line.endswith("(../results/figures/pricing_skew_effect.png)")) + 2]
    assert caption.startswith("Coupon solved for the target model value against a flat Black-Scholes vol (pink curve), with the local-vol coupon as the dark blue line")
    assert ("and the implied flat vol of the note where they cross." in caption) is found
    other = render_with(tmp_path / "other", *(() if found else (implied_flat_vol_not_found,)), names=("note.md.tmpl",))
    assert all("{{" not in text for text in other.values())  # the note does not read the implied flat vol


@IN_REFRESH_STAGING
def test_results_client_rows_carry_no_empty_before_clause(tmp_path):
    """client.json describes a call at observation 1 as 'at the observations before 1': docs/results.md words that row itself."""
    text = section(render_with(tmp_path)["results.md.tmpl"], "### Client view")
    rows = live_metrics()["client"]["scenario_table"]
    if not any(s["called"] and s["end_obs"] == 1 for s in rows):
        pytest.skip("client.json lists no call at the first observation in the live metrics")
    for s in rows:
        if s["called"] and s["end_obs"] == 1:
            assert f"| index at {format_value(s['index_price_performance_at_end'], 'pct', '0')} at observation 1: called |" in text
        else:
            assert f"| {s['description']} |" in text
    assert not re.search(r"before 1\b", text)


@IN_REFRESH_STAGING
def test_slv_band_says_the_rule_is_not_passed_and_leaves_the_verdict_in_the_metrics(tmp_path):
    results = render_with(tmp_path, setter("model_risk:band_bp.quotable", False))["results.md.tmpl"]
    text = section(results, "### Model risk")
    assert "the runs fail my repricing rule" in text
    assert get(live_metrics(), "model_risk:band_bp.reason") not in results


@IN_REFRESH_STAGING
@pytest.mark.parametrize("quotable", [True, False])
def test_slv_band_is_never_quoted_as_a_price(quotable, tmp_path):
    """model_risk.json: band_bp.quotable false (both repricing rules fail today): an indicative range, not a price or a band."""
    docs = render_with(tmp_path, setter("model_risk:band_bp.quotable", quotable))
    results, note = docs["results.md.tmpl"], docs["note.md.tmpl"]
    assert ("The band is not quotable" in results) is not quotable and ("indicative range only" in results) is not quotable
    assert ("an indicative range, not quotable under its repricing rule" in note) is not quotable
    assert ("is a measured model risk; it is not a price" in results) is quotable
    assert ("a measured model risk, not a price" in note) is quotable
    assert not re.search(r"SLV (?:price|coupon) of", results + note)


@IN_REFRESH_STAGING
def test_market_history_section_needs_two_dates(tmp_path):
    if live_metrics()["market_history"]["summary"]["n_dates"] < 2:
        pytest.skip("the live market history holds fewer than two dates")
    assert "### Market history" in render_with(tmp_path / "live")["results.md.tmpl"]
    assert "### Market history" not in render_with(tmp_path / "one", setter("market_history:summary.n_dates", 1))["results.md.tmpl"]


@IN_REFRESH_STAGING
def test_hedging_blocks_say_not_computed_with_their_reason(tmp_path):
    reasons = {"model_world": "pricing.json describes another market (test input)", "slv_world": "model_risk.json absent (test input)", "history": "VSTOXX history absent (test input)"}
    results = render_with(tmp_path, *[mark_not_computed(f"hedging:{k}", r) for k, r in reasons.items()])["results.md.tmpl"]
    for reason in reasons.values():
        assert f"not computed in this run ({reason})" in results
    assert "Newey-West" not in results and "consistent with zero at" not in results


@IN_REFRESH_STAGING
@pytest.mark.parametrize("within", [True, False])
def test_daily_hedge_mean_is_called_consistent_with_zero_only_within_two_se(within, tmp_path):
    if not live_metrics()["hedging"]["model_world"].get("computed"):
        pytest.skip("hedging.json: model_world not computed in the live metrics")
    results = render_with(tmp_path, setter("hedging:model_world.by_frequency.daily.pnl_mean_within_2se_of_zero", within))["results.md.tmpl"]
    assert ("The daily mean is consistent with zero at" in results) is within
    assert ("standard errors from zero at" in results) is not within


@IN_REFRESH_STAGING
@pytest.mark.parametrize("step", [0, 1, 2])
def test_history_hedge_is_read_with_hac_standard_errors(step, tmp_path):
    """hedging.json: history: overlapping launches, so HAC SEs, said in so many words; the sign is read from z only."""
    if not live_metrics()["hedging"]["history"].get("computed"):
        pytest.skip("hedging.json: history not computed in the live metrics")
    results = render_with(tmp_path, *([z_branch("hedging:history.pnl.z", step)] if step else []))["results.md.tmpl"]
    z = get(live_metrics(), "hedging:history.pnl.z")
    now = 0 if z <= -2 else 2 if z >= 2 else 1
    branch = (now + step) % 3
    assert "Newey-West HAC" in results and "HAC SE" in results
    assert ("a loss on average" in results) is (branch == 0)
    assert ("a gain on average" in results) is (branch == 2)
    assert ("not significantly different from zero;" in results) is (branch == 1)


@IN_REFRESH_STAGING
def test_dividend_blocks_give_their_reason(tmp_path):
    results = render_with(
        tmp_path,
        mark_not_computed("dividends:schedule", "FEXD settlements absent (test input)"),
        setter("dividends:fesx_minus_parity_points_reason", "FESX settlements absent (test input)"),
        mark_not_computed("dividends:seasonal_forward", "seasonal profile absent (test input)"),
        mark_not_computed("dividends:decrement", "gross-return history absent (test input)"),
    )["results.md.tmpl"]
    assert "The dividend schedule is not computed in this run (FEXD settlements absent (test input))" in results
    assert "No FESX check in this run (FESX settlements absent (test input))" in results
    assert "not computed in this run (seasonal profile absent (test input))" in results
    assert "not computed in this run (gross-return history absent (test input))" in results
    assert "implied repo, linear between" not in results


@IN_REFRESH_STAGING
@pytest.mark.parametrize("state", ["live", "no_sri", "unavailable"])
def test_priips_section_is_an_estimate_in_every_state(state, tmp_path):
    """priips.json: an estimate of PRIIPs type from the UK onshored text, not a KID, whatever the state of the run."""
    mutators = {"live": [], "no_sri": [priips_no_sri], "unavailable": [priips_unavailable]}[state]
    text = section(render_with(tmp_path, *mutators)["results.md.tmpl"], "### PRIIPs-type risk indicator and costs")
    assert "not a regulatory KID" in text or "not a KID" in text
    assert "UK onshored text" in text and "not from the amended EU regulation" in text
    if state == "live":
        if not live_metrics()["priips"].get("figures"):
            pytest.skip("priips.json holds no computed estimate in the live metrics")
        assert re.search(r"summary risk indicator \d on the scale of 1 to 7, for one date and one model run", text)
    elif state == "no_sri":
        assert f"no summary risk indicator is published: {PRIIPS_CRM}" in text and "on the scale of 1 to 7" not in text
    else:
        assert f"The PRIIPs figures are not estimated in this run ({PRIIPS_UNAVAILABLE})." in text and "summary risk indicator" not in text


@IN_REFRESH_STAGING
@pytest.mark.parametrize("state", ["live", "none_priced", "all_like_for_like"])
def test_benchmark_gap_is_a_finding_never_a_validation(state, tmp_path):
    mutators = {"live": [], "none_priced": [no_note_priced], "all_like_for_like": [priced_like_for_like]}[state]
    text = section(render_with(tmp_path, *mutators)["results.md.tmpl"], "### Benchmark against disclosed terms")
    assert "a result to explain, not a check that the model passes" in text and "I do not calibrate on it" in text
    priced = any(e["status"] == "priced" for e in live_metrics()["benchmark"]["entries"])
    assert ("no note is priced in this run" in text) is (state == "none_priced" or not priced)
    if priced and state == "all_like_for_like":
        assert "| none: like for like on every listed item |" in text
    assert not re.search(r"\bvalidates?\b|\bconfirms?\b", text)


@IN_REFRESH_STAGING
def test_inlife_blocks_give_their_reason(tmp_path):
    results = render_with(
        tmp_path,
        set_status("inlife:retro_note", "not_valued", "fewer than two archived dates (test input)"),
        set_status("inlife:live_tracking", "not_tracked", "no published note on record (test input)"),
    )["results.md.tmpl"]
    assert "The hypothetical retro note is not valued in this run (fewer than two archived dates (test input))" in results
    assert "The published note is not tracked in this run (no published note on record (test input))" in results


@IN_REFRESH_STAGING
def test_covid_and_decrement_scenarios_say_so_when_absent(tmp_path):
    live = render_with(tmp_path / "live")["results.md.tmpl"]
    absent = render_with(tmp_path / "absent", toggle_covid, toggle_decrement)["results.md.tmpl"]
    assert "No 2020-like scenario is computed in this run." in absent and "No decrement backtest in this run." in absent
    assert "No 2020-like scenario" not in live and "No decrement backtest" not in live
    assert "which the quoted SEs, sampling only, do not cover" in live  # the 252-step bias of risk.json levels
    assert "not for these stressed levels" in live and "applied to the dividend-plus-repo yield" in live


@IN_REFRESH_STAGING
def test_discount_curve_choice_says_what_is_not_available(tmp_path):
    unavailable = render_with(tmp_path / "u", ecb_curves_unavailable)["results.md.tmpl"]
    assert "kept (sovereign proxies, not a bank funding curve):" not in unavailable  # the curve labels say it, once each
    assert "not available in this run (ECB yield curve not published for the valuation date (test input))" in unavailable
    assert "no ECB curve is listed in this run" in render_with(tmp_path / "p", parity_curve_only)["results.md.tmpl"]
    spreads = render_with(
        tmp_path / "s",
        setter("pricing:issuer_economics.curve_spreads.parity_minus_aaa_5y_bp", None),
        setter("pricing:issuer_economics.curve_spreads.parity_minus_estr_1y_bp", None),
    )["results.md.tmpl"]
    assert "The parity-minus-AAA spread is not measured in this run" in spreads and "the euro short-term rate is not available in this run" in spreads


@IN_REFRESH_STAGING
def test_client_view_never_sets_the_conditional_coupon_against_the_zero_rate(tmp_path):
    docs = render_with(tmp_path)
    client_results = section(docs["results.md.tmpl"], "### Client view")
    note = docs["note.md.tmpl"]
    client_note = note[note.index("**Client.**") : note.index("**Worst-of.**")]
    for text in (client_results, client_note):
        assert "zero rate" not in text and "zero-coupon" not in text
    assert "archetypal" in client_note.lower() and "not probabilities" in client_note


@IN_REFRESH_STAGING
def test_note_client_rows_are_worded_from_their_own_fields(tmp_path):
    note = render_with(tmp_path / "live", names=("note.md.tmpl",))["note.md.tmpl"]
    assert "called, missed coupons paid (memory)" in note and "throughout: capital loss" in note
    assert "throughout: every coupon, par" in note and "throughout: no coupon, par" in note
    keep_none = lambda m: put(m, "client:scenario_table", [s for s in get(m, "client:scenario_table") if s["name"].startswith("called_at_2")])  # noqa: E731
    empty = render_with(tmp_path / "none", keep_none, names=("note.md.tmpl",))["note.md.tmpl"]
    assert "| no archetype in this run | | | |" in empty


@IN_REFRESH_STAGING
@pytest.mark.parametrize("state", ["live", "recommend", "all_met"])
def test_t_min_reading_follows_the_pre_set_criteria(state, tmp_path):
    """pde.json: t_min_study: the criteria were set before the study; t_min moves only when they are met."""
    mutators = {"live": [], "recommend": [flip("pde:t_min_study.recommend_t_min_1_365")], "all_met": [all_criteria_met]}[state]
    results = render_with(tmp_path, *mutators)["results.md.tmpl"]
    recommend = get(live_metrics(), "pde:t_min_study.recommend_t_min_1_365") is not (state == "recommend")
    assert ("the shorter t_min is recommended" in results) is recommend
    assert ("so t_min stays at" in results) is not recommend
    if state == "all_met" and not recommend:
        assert "none listed as failed" in results


def test_note_moves_the_validation_detail_to_the_results_and_adds_the_structuring_reading():
    """The vanilla z-scores sit in the Method of docs/results.md; the note gains the 3x3 slice, the client table and 1/K."""
    note = (ROOT / "docs" / "templates" / "note.md.tmpl").read_text(encoding="utf-8")
    results = (ROOT / "docs" / "templates" / "results.md.tmpl").read_text(encoding="utf-8")
    assert "validation:vanilla_repricing_252.failed_inside_2sd" not in note and "Validation: within two SD" not in note
    assert "validation:vanilla_repricing_252.failed_inside_2sd" in results
    assert "| Coupon barrier | Protection" in note and "{% for s in client:scenario_table" in note
    assert "1/K = {{structuring:margin.coupon_bp_per_margin_point|" in note
    assert "{{structuring:margin.margin_per_year_of_expected_life[" in note and "a year of expected life" in note


def test_readme_states_the_licence_decision():
    readme = (ROOT / "docs" / "templates" / "README.md.tmpl").read_text(encoding="utf-8")
    assert "The code has no licence for now and the repository is private." in readme
