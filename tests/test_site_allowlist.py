"""Tests of the site allowlist (scripts/site_allowlist.py): the only metrics paths the page renderer can read.

The last tests read the committed `site/allowlist.json` against the key table (what must and must not be listed), the deny
patterns of scripts/site_guards.py (no listed path may hold a raw third-party value) and the live metrics (every listed path
resolves). The live-metrics one skips inside the test gate of scripts/refresh.py.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import render_docs as rd  # noqa: E402
import site_allowlist as sa  # noqa: E402

KEY_TABLE = ROOT / "site" / "key_table.json"
METRICS = rd.default_metrics_dir(ROOT)

IN_REFRESH_STAGING = pytest.mark.skipif(
    bool(os.environ.get("AUTOCALL_RESULTS_DIR")),
    reason="AUTOCALL_RESULTS_DIR is set (test gate of scripts/refresh.py on staged metrics): the refresh's docs step renders the documents after the gate; on a render error it still publishes the metrics and leaves the documents stale under a banner",
)


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def test_parse_allow_path_handles_keys_indices_and_wildcards():
    assert sa.parse_allow_path("a.b[2].c") == ("a", "b", 2, "c")
    assert sa.parse_allow_path("rows[*].x") == ("rows", None, "x")
    assert sa.parse_allow_path("rows[-1]") == ("rows", -1)
    with pytest.raises(ValueError):
        sa.parse_allow_path("a..b")


@pytest.mark.parametrize("text", ["", "a.", ".a", "a[", "a[x]", "a[1", "a]", "a[1]b", "a b", "a-b", "a[*", 'a["b"]', "a[1.5]"])
def test_parse_allow_path_refuses_what_the_grammar_does_not_know(text):
    with pytest.raises(ValueError):
        sa.parse_allow_path(text)


def test_prune_refuses_containers_except_boolean_objects():
    doc = {"checks": {"a": True, "b": False}, "b": {"c": 2}}
    assert sa.prune(doc, ["checks"]) == {"checks": {"a": True, "b": False}}
    with pytest.raises(ValueError, match="b"):
        sa.prune(doc, ["b"])


def test_prune_refuses_a_list_and_an_object_that_is_not_all_boolean():
    with pytest.raises(ValueError, match="rows"):
        sa.prune({"rows": [1, 2]}, ["rows"])
    with pytest.raises(ValueError, match="checks"):
        sa.prune({"checks": {"a": True, "n": 1}}, ["checks"])
    with pytest.raises(ValueError, match=r"rows\[\*\]"):
        sa.prune({"rows": [{"x": 1}]}, ["rows[*]"])


def test_prune_keeps_only_listed_leaves():
    doc = {"a": 1, "b": {"c": 2, "d": 3}, "rows": [{"x": 1, "spot": 9}, {"x": 2, "spot": 8}]}
    assert sa.prune(doc, ["b.c", "rows[*].x"]) == {"b": {"c": 2}, "rows": [{"x": 1}, {"x": 2}]}


def test_prune_keeps_a_list_as_long_as_it_was_and_blanks_the_elements_not_listed():
    doc = {"r": [10, 20, 30]}
    assert sa.prune(doc, ["r[1]"]) == {"r": [None, 20, None]}
    assert sa.prune(doc, ["r[-1]", "r[0]"]) == {"r": [10, None, 30]}
    assert sa.prune(doc, ["r[*]"]) == doc


def test_prune_merges_paths_that_share_a_prefix_and_does_not_alias_the_document():
    doc = {"b": {"c": 2, "d": 3}, "checks": {"a": True}}
    out = sa.prune(doc, ["b.c", "b.d", "checks"])
    assert out == doc
    out["checks"]["a"] = False
    assert doc["checks"]["a"] is True


def test_prune_wildcard_on_an_empty_list_is_not_an_error():
    assert sa.prune({"rows": []}, ["rows[*].x"]) == {"rows": []}


def test_prune_with_no_path_keeps_nothing():
    assert sa.prune({"a": 1}, []) == {}


def test_prune_names_an_unresolved_path():
    with pytest.raises(KeyError, match="b.z"):
        sa.prune({"b": {}}, ["b.z"])


@pytest.mark.parametrize(
    ("doc", "path"),
    [
        ({"r": [1]}, "r[1]"),
        ({"r": [1]}, "r[-2]"),
        ({"r": [1]}, "r.x"),
        ({"d": {"x": 1}}, "d[0]"),
        ({"d": {"x": 1}}, "d[*]"),
        ({"x": 1}, "x.y"),
    ],
)
def test_prune_raises_key_error_when_the_shape_does_not_match_the_path(doc, path):
    with pytest.raises(KeyError):
        sa.prune(doc, [path])


def test_allowlisted_metrics_hides_unlisted_keys_and_sections(tmp_path):
    write_json(tmp_path / "s.json", {"ok": 1, "secret": 2})
    write_json(tmp_path / "other.json", {"x": 1})
    m = sa.AllowlistedMetrics(tmp_path, {"s": ["ok"]})
    assert m.section("s") == {"ok": 1}
    with pytest.raises(rd.ValueProblem, match="other"):
        m.section("other")
    assert m.has_section("s") and not m.has_section("other")


def test_allowlisted_metrics_resolves_placeholders_on_the_pruned_copy(tmp_path):
    write_json(tmp_path / "s.json", {"ok": 1, "secret": 2})
    m = sa.AllowlistedMetrics(tmp_path, {"s": ["ok"]})
    assert m.value(rd.parse_placeholder("s:ok")) == 1
    with pytest.raises(rd.ValueProblem, match="secret"):
        m.value(rd.parse_placeholder("s:secret"))


def test_a_missing_allowlisted_key_is_a_value_problem_naming_it(tmp_path):
    write_json(tmp_path / "s.json", {"ok": 1})
    with pytest.raises(rd.ValueProblem, match="s:gone"):
        sa.AllowlistedMetrics(tmp_path, {"s": ["ok", "gone"]}).section("s")


def test_an_allowlisted_container_or_a_bad_path_is_a_value_problem_naming_it(tmp_path):
    write_json(tmp_path / "s.json", {"ok": 1, "box": {"x": 1}})
    with pytest.raises(rd.ValueProblem, match="s:box is a container"):
        sa.AllowlistedMetrics(tmp_path, {"s": ["ok", "box"]}).section("s")
    with pytest.raises(rd.ValueProblem, match=r"s:ok\.\.x"):
        sa.AllowlistedMetrics(tmp_path, {"s": ["ok..x"]}).section("s")


def test_a_missing_metrics_file_stays_a_value_problem(tmp_path):
    with pytest.raises(rd.ValueProblem, match="not found"):
        sa.AllowlistedMetrics(tmp_path, {"s": ["ok"]}).section("s")


def test_a_template_reports_a_renamed_key_with_its_line_and_never_a_trace(tmp_path):
    write_json(tmp_path / "s.json", {"renamed": 1})
    template = tmp_path / "x.tmpl"
    template.write_text("<!-- target: a.html -->\n<p>{{s:ok|int}}</p>\n", encoding="utf-8")
    with pytest.raises(rd.RenderError, match=r"x\.tmpl:2.*s:ok"):
        rd.render_template(template, sa.AllowlistedMetrics(tmp_path, {"s": ["ok"]}), tmp_path, target_suffix=".html")


def test_allowlist_problems_name_the_path_and_the_pattern_that_covers_it():
    allow = {"pricing": ["coupon_quoted", "spot"], "validation": ["vanilla_repricing_252.rows[3].settle", "checks"]}
    assert sa.allowlist_problems(allow) == [
        "pricing:spot (pricing:spot)",
        "validation:vanilla_repricing_252.rows[3].settle (validation:*rows[*].settle*)",
    ]
    assert sa.allowlist_problems({"pricing": ["spot"]}, deny=["pricing:other"]) == []


def test_no_allowlisted_path_matches_a_deny_pattern():
    assert sa.allowlist_problems(sa.load_allowlist()) == []


def test_allowlist_file_is_sorted_by_section_and_lists_each_path_once():
    allow = sa.load_allowlist()
    assert list(allow) == sorted(allow)
    for section, paths in allow.items():
        assert len(paths) == len(set(paths)), section
        for path in paths:
            sa.parse_allow_path(path)


def test_allowlist_holds_every_key_table_entry_without_status_and_none_with_status():
    table = json.loads(KEY_TABLE.read_text(encoding="utf-8"))
    allow = sa.load_allowlist()
    for e in table:
        paths = allow.get(e["file"].removesuffix(".json"), [])
        assert (e["key"] in paths) == ("status" not in e), e
        if e["se"]:
            assert (e["se"] in paths) == ("status" not in e), e


def test_allowlist_names_the_grid_of_each_block_the_page_describes():
    # vega and the two crashes run on risk.json mc, the headline coupon on pricing.json mc: the page reads both grids
    allow = sa.load_allowlist()
    assert {"mc.n_paths", "mc.steps_per_year"} <= set(allow["risk"])
    assert {"mc.n_paths", "mc.steps_per_year"} <= set(allow["pricing"])
    # the pooled coupon of the Method take names the path count of its independent seeds
    assert "timestep_check.independent_seeds[*].n_paths" in allow["pricing"]


@IN_REFRESH_STAGING
def test_every_allowlisted_path_resolves_in_the_live_metrics():
    allow = sa.load_allowlist()
    for section, paths in allow.items():
        sa.prune(json.loads((METRICS / f"{section}.json").read_text(encoding="utf-8")), paths)


@IN_REFRESH_STAGING
def test_the_allowlisted_view_of_every_live_section_loads_through_the_metrics_class():
    m = sa.AllowlistedMetrics(METRICS, sa.load_allowlist())
    for section in sa.load_allowlist():
        assert m.has_section(section)
        assert m.section(section)
