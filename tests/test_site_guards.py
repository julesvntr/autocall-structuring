"""Tests of the output guards of the site build (scripts/site_guards.py): marking, raw third-party values, forbidden content,
untraced numbers.

The guards are pure functions on text or on a folder of metrics. Numbers such as 5123.47 and 4098.78 stand for index levels.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import site_guards as sg  # noqa: E402


def write_json(path: Path, data: dict) -> None:
    """`data` as JSON in insertion order (the first occurrence of a value depends on the document order)."""
    path.write_text(json.dumps(data), encoding="utf-8")


def test_deny_match_reads_list_wildcards_literally():
    assert sg.deny_match("validation:puts.rows[3].settle") == "validation:*rows[*].settle*"
    assert sg.deny_match("pricing:spot") == "pricing:spot"
    assert sg.deny_match("pricing:coupon_quoted") is None
    assert sg.deny_match("x:rows*.settle", ["x:rows[*].settle"]) is None
    assert sg.deny_match("validation:eurex_repricing_252.rows[4].iv_mc") == "validation:eurex_repricing*.rows[*].iv_mc"


def test_find_code_comments():
    assert sg.find_code_comments(".a { color: var(--ink); }") == []
    assert len(sg.find_code_comments("/* live dot */ .a {}\n<!-- x -->")) == 2


def test_value_variants_cover_scaling_and_separators():
    v = sg.value_variants(5123.47)
    assert {"5123.47", "5,123.47", "5123.5", "5,123", "51.23"} <= v and "5.1" not in v
    assert {"22.84", "22.8"} <= sg.value_variants(0.228394)


def test_find_raw_leaks_matches_whole_tokens_only():
    raw = {5123.47: "pricing:spot"}
    assert sg.find_raw_leaks("initial level 5,123.47 points", raw) == ["5,123.47 (pricing:spot)"]
    assert sg.find_raw_leaks("ids 15123.47 and 5123.479", raw) == []


def test_raw_values_reads_deny_paths_and_numbers_inside_strings(tmp_path):
    write_json(tmp_path / "pricing.json", {"spot": 5123.47, "assumptions": ["struck at 5123.47 index points", "barrier 4098.78"], "coupon_quoted": 0.067})
    assert sg.raw_values(tmp_path) == {5123.47: "pricing:spot", 4098.78: "pricing:assumptions[1]"}


@pytest.mark.parametrize(
    "sample",
    [
        "<!-- x -->",
        "/Users/a/b",
        "wf_0123abcd-456",
        "123e4567-e89b-12d3-a456-426614174000",
        "Barclays",
        "FR0000131104",
        "Jules's note",
        "refreshed weekly",
        "coupon_solved",
        '<link href="https://fonts.googleapis.com/css2">',
    ],
)
def test_find_forbidden_flags_each_class(sample):
    assert sg.find_forbidden(f"<p>{sample}</p>")


def test_find_forbidden_accepts_a_clean_page_and_allowed_links():
    page = '<p>Jules Ventre, structured products</p><a href="https://www.linkedin.com/in/x">LinkedIn</a>'
    assert sg.find_forbidden(page, allowed_urls={"https://www.linkedin.com/in/x"}) == []


def test_issuer_patterns_match_the_product_tests():
    import test_render_products as trp

    for name in ("REAL_ISSUERS", "ISIN_LIKE", "LEI_LIKE"):
        assert getattr(sg, name).pattern == getattr(trp, name).pattern


def test_untraced_numbers_ignores_marked_text_and_svg_geometry():
    html = f'<p>{sg.mark("6.70%")} and 42</p><svg viewBox="0 0 10 10"><rect x="3" width="4" data-v="0.0671"/></svg>'
    assert sg.untraced_numbers(html, allowed=frozenset()) == ["42", "0.0671"]


def test_untraced_numbers_skips_names_scripts_and_viewport():
    html = '<meta name="viewport" content="initial-scale=1"><p>Euro Stoxx 50 · SX5E</p><script>if (a === 1) {}</script>'
    assert sg.untraced_numbers(html) == []


def test_scannable_text_drops_marks_and_geometry_and_keeps_code_on_request():
    html = f'<p>{sg.mark("6.70%")} x</p><svg viewBox="0 0 9 9"><circle cx="6.70"><title>t</title></circle></svg><script>s</script>'
    with_code = sg.scannable_text(html, include_code=True)
    assert "6.70" not in with_code and "s" in with_code.split()
    assert "s" not in sg.scannable_text(html, include_code=False).split()


def test_find_js_problems():
    assert sg.find_js_problems("x === 0 || y === 1") == []
    assert len(sg.find_js_problems("// note\nsetTimeout(f, 120) /* t */")) == 3


def test_mark_and_unmark_round_trip():
    assert sg.unmark(sg.mark("6.70%")) == "6.70%"
    assert sg.mark("x").startswith(sg.MARK_OPEN) and sg.mark("x").endswith(sg.MARK_CLOSE)


def test_deny_match_returns_the_first_covering_pattern_and_normalises_negative_indexes():
    assert sg.deny_match("pricing:assumptions[2]") == "*:*assumptions*"
    assert sg.deny_match("validation:puts.rows[-1].settle") == "validation:*rows[*].settle*"
    assert sg.deny_match("pricing:observation_schedule.rows[0].upper_level_points") == "pricing:observation_schedule.rows[*].*_level_points"
    assert sg.deny_match("risk:market.spot", ("a:b", "risk:market.*")) == "risk:market.*"


def test_value_variants_use_the_magnitude():
    assert sg.value_variants(-5123.47) == sg.value_variants(5123.47)


def test_value_variants_do_not_count_the_trailing_zeros_of_a_form_without_a_decimal_point():
    # 99.65 rounds to "100", 2,000,000 x 0.001 is "2000", 80,000 x 0.01 is "800": scale, not precision
    for x in (99.65, 2_000_000, 200_000, 80_000):
        assert not {"100", "2000", "2,000", "800"} & sg.value_variants(x)
    # after a decimal point a trailing zero is a printed digit, so these forms of a round strike stay sought
    v = sg.value_variants(6700)
    assert {"6.70", "67.0", "6700.0", "6,700.00"} <= v and not {"6700", "6,700", "67"} & v
    assert {"5123", "5,123", "51.23"} <= sg.value_variants(5123.47) and "5,120" in sg.value_variants(5120.4)


def test_find_raw_leaks_ignores_the_numbers_of_ordinary_markup():
    raw = {99.65: "x:assumptions[0]", 2_000_000.0: "x:assumptions[1]", 200_000.0: "x:assumptions[2]", 80_000.0: "x:assumptions[3]", 5123.47: "pricing:spot"}
    page = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><rect width="100"/></svg>'
        '<div style="width:100%;font-weight:800;max-width:2000px">a</div><style>.a{width:100%;z-index:2000}</style>'
    )
    assert sg.find_raw_leaks(sg.scannable_text(page, include_code=True), raw) == []
    assert sg.find_raw_leaks(sg.scannable_text(f"{page}<p>5,123.47</p>", include_code=True), raw) == ["5,123.47 (pricing:spot)"]


def test_raw_values_skips_years_dates_short_numbers_and_files_without_deny_paths(tmp_path):
    write_json(
        tmp_path / "pricing.json",
        {"spot": 2007, "assumptions": ["valuation 2026-10-23T14:02:11+00:00, year 2007, 100,000 paths, ratio 0.5, 3 points", "level 5,123.47"], "levels_in_index_points": {"a": 4098.78, "b": True, "c": 12}},
    )
    write_json(tmp_path / "plain.json", {"x": 123456.789})
    write_json(tmp_path / "validation.json", {"puts": {"rows": [{"settle": 1234.5}, {"settle": -1234.5}]}})
    assert sg.raw_values(tmp_path) == {
        100000.0: "pricing:assumptions[0]",
        5123.47: "pricing:assumptions[1]",
        4098.78: "pricing:levels_in_index_points.a",
        1234.5: "validation:puts.rows[0].settle",
        -1234.5: "validation:puts.rows[1].settle",
    }


def test_raw_values_keeps_four_digit_levels_that_are_not_years(tmp_path):
    write_json(tmp_path / "pricing.json", {"spot": 6700, "levels_in_index_points": {"a": 2100, "b": 1899, "c": 2000.0}})
    assert sg.raw_values(tmp_path) == {6700.0: "pricing:spot", 2100.0: "pricing:levels_in_index_points.a", 1899.0: "pricing:levels_in_index_points.b", 2000.0: "pricing:levels_in_index_points.c"}


def test_raw_values_labels_are_written_as_render_docs_writes_them(tmp_path):
    write_json(tmp_path / "pricing.json", {"levels_in_index_points": {"a.b": 5123.47, "rows": [{"c d": 4098.78}]}, "x": {"y": 1}})
    assert sg.raw_values(tmp_path) == {5123.47: 'pricing:levels_in_index_points["a.b"]', 4098.78: 'pricing:levels_in_index_points.rows[0]["c d"]'}


def test_find_raw_leaks_reports_each_distinct_token_once_and_finds_scaled_forms():
    raw = {5123.47: "pricing:spot"}
    assert sg.find_raw_leaks("5,123.47 then 5,123.47 and 51.23", raw) == ["5,123.47 (pricing:spot)", "51.23 (pricing:spot)"]
    assert sg.find_raw_leaks("see 5,123.47, and 5,123.", raw) == ["5,123.47 (pricing:spot)", "5,123 (pricing:spot)"]
    assert sg.find_raw_leaks("neighbours 5,5123.47 x.5123.47 5123,47", raw) == []


def test_find_forbidden_flags_unlisted_links_and_machine_paths_but_not_names_or_the_signature():
    assert sg.find_forbidden('<script src="https://cdn.example.org/a.js"></script>')
    assert sg.find_forbidden('<a href="https://www.linkedin.com/in/y">x</a>', allowed_urls={"https://www.linkedin.com/in/x"})
    assert sg.find_forbidden("<p>/private/tmp/x</p>")
    assert sg.find_forbidden("<p>Jules</p>") and sg.find_forbidden("<p>Jules Venture</p>")
    assert sg.find_forbidden('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1"></svg>') == []
    assert sg.find_forbidden('<a href="https://x.org/?a=1&amp;b=2">x</a>', allowed_urls={"https://x.org/?a=1&b=2"}) == []
    assert sg.find_forbidden("<p>Euro Stoxx 50 priced on the smile, 30 September 2026</p>") == []


@pytest.mark.parametrize(
    "html, url",
    [
        ('<link rel="stylesheet" href="//fonts.googleapis.com/css2?family=Inter">', "//fonts.googleapis.com/css2?family=Inter"),
        ('<img src="//cdn.example.org/x.png" alt="">', "//cdn.example.org/x.png"),
        ("<img src=//cdn.example.org/x.png alt=''>", "//cdn.example.org/x.png"),
        ('<img src="&#47;&#47;cdn.example.org/x.png" alt="">', "//cdn.example.org/x.png"),
        ('<img srcset="og.png 1x, https://cdn.example.org/x.png 2x" alt="">', "https://cdn.example.org/x.png"),
        ('<img srcset="og.png, //cdn.example.org/x.png 2x" alt="">', "//cdn.example.org/x.png"),
        ('<object data="https://cdn.example.org/x.svg"></object>', "https://cdn.example.org/x.svg"),
        ('<video poster="HTTPS://cdn.example.org/p.jpg"></video>', "HTTPS://cdn.example.org/p.jpg"),
        ('<form action="https://forms.example.org/post"></form>', "https://forms.example.org/post"),
        ('<a href="#top" ping="https://x.example/p">x</a>', "https://x.example/p"),
        ('<a href="#top" ping="//x.example/p">x</a>', "//x.example/p"),
        ('<form action="/post"><button formaction="https://forms.example.org/post">go</button></form>', "https://forms.example.org/post"),
        ('<input type="submit" FORMACTION=//forms.example.org/post>', "//forms.example.org/post"),
        ('<link rel="preload" as="image" href="og.png" imagesrcset="og.png 1x, https://cdn.example.org/x.png 2x">', "https://cdn.example.org/x.png"),
        ('<link rel="preload" as="image" imagesrcset="//cdn.example.org/x.png">', "//cdn.example.org/x.png"),
    ],
)
def test_find_forbidden_flags_every_external_resource_attribute(html, url):
    assert sg.find_forbidden(html) == [f"external resource: {url}"]


def test_find_forbidden_reads_every_url_of_a_ping_list():
    assert sg.find_forbidden('<a href="#top" ping="/hit https://x.example/p">x</a>') == ["external resource: https://x.example/p"]
    assert sg.find_forbidden('<a href="#top" ping="/hit /other">x</a><button formaction="#a" imagesrcset="">x</button>') == []


@pytest.mark.parametrize(
    "tag",
    [
        '<meta http-equiv="refresh" content="0;url=https://x.example/">',
        '<meta http-equiv="refresh" content="30">',
        "<meta HTTP-EQUIV='Refresh' content='5; url=assets/x'>",
        "<meta http-equiv=refresh content=5>",
        '<meta content="5" http-equiv=" refresh ">',
        '<meta http-equiv="&#114;efresh" content="5">',
    ],
)
def test_find_forbidden_flags_a_meta_refresh(tag):
    assert any(f.startswith("meta refresh: ") for f in sg.find_forbidden(tag))


def test_find_forbidden_accepts_the_other_meta_declarations():
    page = '<meta charset="utf-8"><meta http-equiv="content-type" content="text/html"><meta name="refresh-note" content="x"><meta name="description" content="http-equiv refresh">'
    assert sg.find_forbidden(page) == []


def test_find_forbidden_accepts_relative_resources_and_only_the_exact_allowed_urls():
    page = (
        '<link rel="stylesheet" href="assets/site.css"><a href="#pricing">p</a><img srcset="og.png 1x, assets/og.png 2x" alt="">'
        '<div data-x="y"></div><svg xmlns="http://www.w3.org/2000/svg"></svg><a href="https://example.github.io/autocall/">x</a>'
    )
    assert sg.find_forbidden(page, allowed_urls={"https://example.github.io/autocall/"}) == []
    assert sg.find_forbidden('<a href="//example.github.io/autocall/">x</a>', allowed_urls={"https://example.github.io/autocall/"}) == ["external resource: //example.github.io/autocall/"]


@pytest.mark.parametrize(
    "text, kind",
    [
        ("<p>write to jane.doe+site@example.co.uk</p>", "e-mail address"),
        ('<a href="mailto:someone">mail</a>', "e-mail address"),
        ("<p>see societegenerale.com and jpmorgan.com</p>", "issuer or bank name (glued or lower case)"),
        ("<p>bnpparibas</p>", "issuer or bank name (glued or lower case)"),
        ("<p>a barclays desk</p>", "issuer or bank name (glued or lower case)"),
        ("<p>SOCIÉTÉGÉNÉRALE</p>", "issuer or bank name (glued or lower case)"),
    ],
)
def test_find_forbidden_flags_e_mail_addresses_and_glued_or_lower_case_issuers(text, kind):
    assert any(f.startswith(f"{kind}: ") for f in sg.find_forbidden(text))


def test_an_allowed_linkedin_url_naming_an_issuer_is_still_refused():
    url = "https://www.linkedin.com/in/jane-doe-jpmorgan/"
    found = sg.find_forbidden(f'<a href="{url}">LinkedIn</a>', allowed_urls={url})
    assert found == ["issuer or bank name (glued or lower case): jpmorgan"]


def _top_level_alternatives(pattern: str) -> list[str]:
    """The alternatives of the outer `\\b(?:...)\\b` group of `pattern`, split on the '|' that are not inside a nested group."""
    body = pattern[len(r"\b(?:") : -len(r")\b")]
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(body):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "|" and depth == 0:
            parts.append(body[start:i])
            start = i + 1
    return [*parts, body[start:]]


# One name per alternative of REAL_ISSUERS, as a page would write it.
ISSUER_SAMPLES = (
    "BNP", "Paribas", "Société Générale", "Natixis", "Crédit Agricole", "CIC", "Barclays", "BMO", "CIBC", "Deutsche Bank", "BofA",
    "Bank of America", "Goldman", "Morgan Stanley", "J.P. Morgan", "UBS", "HSBC", "Citigroup", "Citibank", "Citi", "Santander",
    "UniCredit", "Commerzbank", "Nomura", "Leonteq",
)


def test_every_issuer_of_five_letters_or_more_and_bnp_is_caught_glued_and_in_lower_case():
    alternatives = _top_level_alternatives(sg.REAL_ISSUERS.pattern)
    assert all(any(re.fullmatch(alt, name) for name in ISSUER_SAMPLES) for alt in alternatives), "a REAL_ISSUERS name has no sample here"
    for name in ISSUER_SAMPLES:
        assert sg.REAL_ISSUERS.fullmatch(name)
        glued = re.sub(r"[\s.]", "", name).lower()
        caught = any(f.startswith("issuer or bank name (glued or lower case): ") for f in sg.find_forbidden(f"<p>x{glued}x</p>"))
        assert caught == (len(glued) >= 5 or glued == "bnp"), name


def test_find_forbidden_names_the_class_and_the_text():
    found = sg.find_forbidden("<p>Barclays and coupon_solved</p><!-- note -->")
    assert any("Barclays" in f for f in found) and any("coupon_solved" in f for f in found) and any("<!--" in f for f in found)


def test_find_code_comments_returns_comments_and_catches_an_unterminated_one():
    assert sg.find_code_comments("/* a */ .x {}\n/* b\nc */") == ["/* a */", "/* b\nc */"]
    assert len(sg.find_code_comments(".x {} /* never closed")) == 1


def test_find_js_problems_skips_strings_and_identifiers():
    assert sg.find_js_problems("const url = 'a//b'; const s = \"x /* y */\"; let a1 = b2 + c_3; f(-1, 0, 1)") == []
    assert len(sg.find_js_problems("x = 0.5; y = 100; z = 0x10; w = 1e3; v = .25")) == 5


@pytest.mark.parametrize(
    "js, token",
    [
        ('document.title = "Coupon 4.35% p.a.";', "4.35"),
        ("el.textContent = 'over flat by 120 bp';", "120"),
        ("el.textContent = `${coupon} against 4.35% for the PDE`;", "4.35"),
        ("el.textContent = `${coupon + 2}`;", "2"),
        ('s = "\\u0034";', "0034"),
    ],
)
def test_find_js_problems_reports_a_number_typed_in_a_string_or_a_template_literal(js, token):
    problems = sg.find_js_problems(js)
    assert problems and problems[0].startswith(f"number typed in a JS string: {token} in ")


def test_find_js_problems_lets_an_allowed_expression_stand_in_a_string():
    assert sg.find_js_problems('label = "Euro Stoxx 50";') == []
    assert sg.find_js_problems('label = "Euro Stoxx 50, 51";') == ['number typed in a JS string: 51 in "Euro Stoxx 50, 51"']


@pytest.mark.parametrize(
    "js, excerpt",
    [
        ('fetch("https://example.org/hit");', '"https://example.org/hit"'),
        ("navigator.sendBeacon('//x.example/b');", "'//x.example/b'"),
        ('import("//x");', '"//x"'),
        ("el.src = `https://x`;", "`https://x`"),
        ('fetch("HTTP://example.org");', '"HTTP://example.org"'),
        ('fetch("  //x.example");', '"  //x.example"'),
        ('fetch("\\\\\\\\x.example");', '"\\\\\\\\x.example"'),
        ('fetch("\\x68ttps://x.example");', '"\\x68ttps://x.example"'),
        ('fetch("\\u{2f}\\/x.example");', '"\\u{2f}\\/x.example"'),
        ("el.src = `https://${host}/x`;", "`https://${host}/x`"),
        ("a = 'see https://x.example/p.png';", "'see https://x.example/p.png'"),
        ("a = 'see //x.example/p.png';", "'see //x.example/p.png'"),
        ("a = '//';", "'//'"),  # a fragment of a concatenated URL: "https:" + "//" + host
    ],
)
def test_find_js_problems_reports_a_string_that_starts_with_an_external_url(js, excerpt):
    # the escaped forms hold digits (\\x68, \\u{2f}), which the number guard reports after the URL
    assert sg.find_js_problems(js)[0] == f"external URL in a JS string: {excerpt}"


@pytest.mark.parametrize(
    "js",
    [
        r"""document.body.insertAdjacentHTML("beforeend", "<img alt=\"\" src=\"https://x.example/p.png\">");""",
        r"""document.body.insertAdjacentHTML('beforeend', '<img src="//x.example/p.png">');""",
        r"""document.body.insertAdjacentHTML("beforeend", "<img src=\"\\\\x.example/p.png\">");""",
        r"""el.innerHTML = `<img alt="" src="https://x.example/p.png">`;""",
        r"""el.innerHTML = `<img alt="" src=//x.example/p.png>`;""",
        r"""el.innerHTML = `<div style="background:url(//x.example/p.png)"></div>`;""",
        r"""el.innerHTML = `<p>${label}</p><img src="https://${host}/p.png">`;""",
        r"""el.innerHTML = "<img src=\x22https://x.example/p.png\x22>";""",
    ],
    ids=["insertAdjacentHTML-dq", "insertAdjacentHTML-sq-protocol-relative", "insertAdjacentHTML-backslashes", "innerHTML-template", "innerHTML-bare-attribute", "innerHTML-css-url", "innerHTML-substitution", "escaped-quote"],
)
def test_find_js_problems_reports_an_external_url_inside_a_markup_string(js):
    assert any(p.startswith("external URL in a JS string: ") for p in sg.find_js_problems(js))


def test_find_js_problems_reads_a_string_that_is_not_an_external_url_as_clean():
    assert sg.find_js_problems("a = \"a//b\"; b = '/assets/x'; c = `${base}//x`; e = \"http:x\"; f = '\\\\x'") == []
    assert sg.find_js_problems("a = 'one // two'; b = '(//)'; c = `x ${a}//${b}`; d = 'https:'; e = 'http//x'; f = '/a//b'; g = 'a /// b'") == []


def test_the_published_script_if_any_holds_no_number_in_its_strings():
    script = ROOT / "site" / "static" / "site.js"  # the page has none; a script added later is checked here
    assert not script.exists() or sg.find_js_problems(script.read_text(encoding="utf-8")) == []


def test_scannable_text_filters_attributes_and_hides_the_viewport_meta():
    html = '<meta name="viewport" content="width=device-width"><meta name="description" content="d"><p class="k" title="tt" data-v="9">a</p><rect x="1" d="M0 0" aria-label="L"/>'
    assert sg.scannable_text(html, include_code=False).split("\n") == ["description", "d", "k", "tt", "9", "a", "L"]
    assert sg.scannable_text(html, include_code=False, attrs=("title", "data-*")).split("\n") == ["tt", "9", "a"]


def test_scannable_text_reads_script_text_in_one_piece_and_keeps_document_order():
    html = "<p>one</p><script>if (a < b) { go(); }</script><p title='t'>two</p>"
    assert sg.scannable_text(html, include_code=True).split("\n") == ["one", "if (a < b) { go(); }", "t", "two"]


def test_untraced_numbers_removes_allowed_expressions_not_bare_numbers():
    html = "<p>Euro Stoxx 50 and 50, SX5E</p>"
    assert sg.untraced_numbers(html) == ["50"]
    assert sg.untraced_numbers(html, allowed=frozenset({"Euro Stoxx 50", "SX5E", "50"})) == []


def test_untraced_numbers_reads_data_and_label_attributes_but_not_style_or_class():
    html = '<g class="c3" style="width:12px" data-tip="7.5" aria-label="area 9" title="t 4" alt="a 2"></g><meta name="description" content="from 8 to 11">'
    assert sg.untraced_numbers(html, allowed=frozenset()) == ["7.5", "9", "4", "2", "8", "11"]
