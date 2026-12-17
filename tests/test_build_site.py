"""Tests of the site build (scripts/build_site.py): the one-page site in site/dist, from the metrics, templates and static files.

The builds read the live metrics through `AllowlistedMetrics` and skip inside the test gate of scripts/refresh.py.
Every perturbation is written to a copy in `tmp_path`.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_site as bs  # noqa: E402
import render_docs as rd  # noqa: E402
import site_guards as sg  # noqa: E402

METRICS = rd.default_metrics_dir(ROOT)
SITE = ROOT / "site"
STATUS = METRICS.parent / "refresh_status.json"
CONFIG_OK = bs.SiteConfig("https://example.github.io/autocall/", "https://www.linkedin.com/in/example")
# ["--config", <file holding CONFIG_OK>]: filled by the module fixture `_config_file`, under pytest's temporary directory.
CFG_ARGS: list[str] = []


def manifest_args(tmp_path: Path) -> list[str]:
    """["--manifest", <tmp>/build/manifest.json]: a test that passes --out never writes the repository's site/build."""
    return ["--manifest", str(tmp_path / "build" / "manifest.json")]

IN_REFRESH_STAGING = pytest.mark.skipif(
    bool(os.environ.get("AUTOCALL_RESULTS_DIR")),
    reason="AUTOCALL_RESULTS_DIR is set (test gate of scripts/refresh.py on staged metrics): the refresh's docs step renders the documents after the gate; on a render error it still publishes the metrics and leaves the documents stale under a banner",
)


@pytest.fixture(autouse=True, scope="module")
def _config_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("config") / "config.json"
    path.write_text(json.dumps(dataclasses.asdict(CONFIG_OK)), encoding="utf-8")
    CFG_ARGS[:] = ["--config", str(path)]
    yield
    CFG_ARGS.clear()


@dataclass(frozen=True)
class TmpMetrics:
    """A copy of the live metrics in `dir` (<tmp>/results/metrics) with refresh_status.json beside it, in `status`."""

    dir: Path
    status: Path

    def _rewrite(self, section: str, keys: list[str], change) -> None:
        path = self.dir / f"{section}.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        node = doc
        for key in keys[:-1]:
            node = node[key]
        change(node, keys[-1])
        path.write_text(json.dumps(doc), encoding="utf-8")

    def edit(self, section: str, keys: list[str], value: object) -> None:
        self._rewrite(section, keys, lambda node, key: node.__setitem__(key, value))

    def delete(self, section: str, keys: list[str]) -> None:
        """Delete the key at `keys` of `section`, as a script that renamed it would leave the file."""
        self._rewrite(section, keys, lambda node, key: node.__delitem__(key))


@pytest.fixture
def tmp_metrics(tmp_path) -> TmpMetrics:
    results = tmp_path / "results"
    shutil.copytree(METRICS, results / "metrics")
    shutil.copy2(STATUS, results / "refresh_status.json")
    return TmpMetrics(results / "metrics", results / "refresh_status.json")


@dataclass(frozen=True)
class TmpSite:
    """A copy of what the build reads under site/ (templates/, static/, allowlist.json), in `dir`."""

    dir: Path

    def append(self, where: str, text: str) -> None:
        """`text` before `</body>` of the page template ("template"), at the end of the README template ("readme"), or at
        the end of a file of static/ (its name). The real site has no site.js: appending to "site.js" creates it and puts its
        slot in the page template, as a site that ships a script has them."""
        if where == "site.js":
            self.add_script_slot()
            (self.dir / "static" / "site.js").touch()
        if where == "template":
            path = self.dir / "templates" / "index.html.tmpl"
            page = path.read_text(encoding="utf-8")
            assert page.count("</body>") == 1
            path.write_text(page.replace("</body>", f"{text}\n</body>"), encoding="utf-8")
            return
        path = self.dir / "templates" / "README.md.tmpl" if where == "readme" else self.dir / "static" / where
        path.write_text(path.read_text(encoding="utf-8") + f"\n{text}\n", encoding="utf-8")

    def add_script_slot(self) -> None:
        path = self.dir / "templates" / "index.html.tmpl"
        page = path.read_text(encoding="utf-8")
        assert page.count("</head>") == 1 and "<!-- script:site.js -->" not in page
        path.write_text(page.replace("</head>", "<!-- script:site.js -->\n</head>"), encoding="utf-8")


@pytest.fixture
def tmp_site(tmp_path) -> TmpSite:
    site = tmp_path / "site"
    for folder in ("templates", "static"):
        shutil.copytree(SITE / folder, site / folder)
    shutil.copy2(SITE / "allowlist.json", site / "allowlist.json")
    return TmpSite(site)


@IN_REFRESH_STAGING
def test_build_is_deterministic():
    a, _ = bs.build(METRICS, SITE, CONFIG_OK, draft=False, status_file=STATUS)
    b, _ = bs.build(METRICS, SITE, CONFIG_OK, draft=False, status_file=STATUS)
    assert a == b


@IN_REFRESH_STAGING
def test_draft_build_drops_config_lines_and_marks_itself():
    files, _ = bs.build(METRICS, SITE, bs.SiteConfig(None, None), draft=True, status_file=STATUS)
    assert ".draft" in files and b"@@" not in files["index.html"] and b"canonical" not in files["index.html"]


@IN_REFRESH_STAGING
def test_publishable_build_without_config_fails():
    with pytest.raises(bs.BuildError, match="base_url"):
        bs.build(METRICS, SITE, bs.SiteConfig(None, None), draft=False, status_file=STATUS)


@IN_REFRESH_STAGING
def test_dist_holds_only_published_patterns():
    files, _ = bs.build(METRICS, SITE, CONFIG_OK, draft=False, status_file=STATUS)
    assert all(any(fnmatch(p, pat) for pat in bs.PUBLISH_PATTERNS) for p in files)
    assert "assets/site.js" not in files and len(files["index.html"]) < 150_000


@IN_REFRESH_STAGING
def test_manifest_labels_every_traced_number():
    _, manifest = bs.build(METRICS, SITE, CONFIG_OK, draft=False, status_file=STATUS)
    assert manifest and all(e["text"] and re.fullmatch(r"[a-z_0-9]+:\S+", e["label"]) for e in manifest)
    assert {"pricing:coupon_quoted", "pricing:valuation_date", "pricing:spec.coupon_barrier"} <= {e["label"] for e in manifest}


@IN_REFRESH_STAGING
def test_mismatched_valuation_dates_fail(tmp_metrics):
    tmp_metrics.edit("risk", ["market", "valuation_date"], "2026-10-22")
    assert any("valuation_dates" in p for p in bs.check_inputs(tmp_metrics.dir, STATUS))


@IN_REFRESH_STAGING
@pytest.mark.parametrize("status, fails", [("stale", True), ("unchanged", False), ("ok", False)])
def test_only_stale_documents_fail(tmp_path, status, fails):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"docs": {"status": status}, "valuation_date": "2026-10-23"}))
    assert any("docs" in p for p in bs.check_inputs(METRICS, path)) == fails


@IN_REFRESH_STAGING
def test_an_unknown_metrics_file_is_reported(tmp_metrics):
    (tmp_metrics.dir / "brand_new.json").write_text("{}")
    assert any("brand_new" in p for p in bs.check_inputs(tmp_metrics.dir, STATUS))


@IN_REFRESH_STAGING
def test_the_build_reads_nothing_of_backtest_json_but_still_knows_the_file(tmp_metrics):
    # the page uses no statistic of the index history, so a backtest of another date, or none, does not stop the build
    tmp_metrics.edit("backtest", ["scenarios", "sx5e_base", "launches", "last_data_date"], "2000-01-03")
    assert bs.check_inputs(tmp_metrics.dir, tmp_metrics.status) == []
    (tmp_metrics.dir / "backtest.json").unlink()
    assert bs.check_inputs(tmp_metrics.dir, tmp_metrics.status) == []
    files, _ = bs.build(tmp_metrics.dir, SITE, CONFIG_OK, draft=False, status_file=tmp_metrics.status)
    assert b"backtest" not in files["index.html"].lower()
    (tmp_metrics.dir / "backtest.json").write_text("{}", encoding="utf-8")  # the file is a known metrics file, whatever it holds
    assert bs.check_inputs(tmp_metrics.dir, tmp_metrics.status) == []


@IN_REFRESH_STAGING
def test_a_renamed_key_fails_the_build_with_its_name_and_exit_code_2(tmp_metrics, tmp_path):
    tmp_metrics.delete("pricing", ["coupon_quoted"])
    with pytest.raises(bs.BuildError, match="pricing:coupon_quoted"):
        bs.build(tmp_metrics.dir, SITE, CONFIG_OK, draft=False, status_file=tmp_metrics.status)
    out = tmp_path / "dist"
    assert bs.main(["--metrics-dir", str(tmp_metrics.dir), "--out", str(out), *manifest_args(tmp_path)] + CFG_ARGS) == 2
    assert not out.exists() and not (tmp_path / "build").exists()


def build_problems(site: Path, metrics: Path = METRICS, status: Path = STATUS) -> list[str]:
    with pytest.raises(bs.BuildError) as excinfo:
        bs.build(metrics, site, CONFIG_OK, draft=False, status_file=status)
    return excinfo.value.problems


def raw_level() -> tuple[str, str]:
    """The index level of pricing.json as the page would print it (`|num:2`), and the label the raw-value scan reports it with."""
    spot = json.loads((METRICS / "pricing.json").read_text(encoding="utf-8"))["spot"]
    return rd.format_value(spot, "num", "2"), sg.raw_values(METRICS)[spot]


@IN_REFRESH_STAGING
def test_a_typed_raw_level_in_the_template_fails_the_build(tmp_site):
    text, label = raw_level()
    tmp_site.append("template", f"<p>{text}</p>")
    with pytest.raises(bs.BuildError, match=re.escape(f"index.html: raw third-party value {text} ({label})")):
        bs.build(METRICS, tmp_site.dir, CONFIG_OK, draft=False, status_file=STATUS)


@IN_REFRESH_STAGING
@pytest.mark.parametrize(
    "where, line, published",
    [("site.js", 'document.title = "{}";', "index.html"), ("readme", "Initial level {} points.", "README.md")],
    ids=["script-string", "readme"],
)
def test_the_raw_value_scan_reads_the_inline_script_and_the_readme(tmp_site, where, line, published):
    text, label = raw_level()
    tmp_site.append(where, line.format(text))
    assert f"{published}: raw third-party value {text} ({label})" in build_problems(tmp_site.dir)


@IN_REFRESH_STAGING
def test_the_unperturbed_copy_of_the_site_builds(tmp_site):
    files, manifest = bs.build(METRICS, tmp_site.dir, CONFIG_OK, draft=False, status_file=STATUS)
    assert {"index.html", "README.md", "og.png", ".nojekyll", "assets/site.css"} <= set(files) and manifest


@IN_REFRESH_STAGING
@pytest.mark.parametrize(
    "where, text, problem",
    [
        ("readme", "refreshed weekly", "README.md: banned word: weekly"),
        ("site.css", "/* x */", "assets/site.css: code comment /* x */"),
        ("site.css", ".live{color:red}", "assets/site.css: banned word: live"),
    ],
)
def test_every_published_text_file_goes_through_the_guards(tmp_site, where, text, problem):
    tmp_site.append(where, text)
    with pytest.raises(bs.BuildError, match=re.escape(problem)):
        bs.build(METRICS, tmp_site.dir, CONFIG_OK, draft=False, status_file=STATUS)


@IN_REFRESH_STAGING
@pytest.mark.parametrize(
    "where, text, problem",
    [
        ("template", '<link rel="stylesheet" href="//fonts.googleapis.com/css2?family=Inter">', "index.html: external resource: //fonts.googleapis.com/css2?family=Inter"),
        ("template", '<img src="//cdn.example.org/pixel.png" alt="">', "index.html: external resource: //cdn.example.org/pixel.png"),
        ("template", '<img srcset="og.png 1x, https://cdn.example.org/pixel.png 2x" alt="">', "index.html: external resource: https://cdn.example.org/pixel.png"),
        ("template", '<object data="https://cdn.example.org/x.svg"></object>', "index.html: external resource: https://cdn.example.org/x.svg"),
        ("template", '<style>@import url("assets/site.css");</style>', "index.html: external resource (url(//...) or @import)"),
        ("readme", '<span style="background:url(//cdn.example.org/pixel.png)"></span>', "README.md: external resource (url(//...) or @import)"),
    ],
    ids=["protocol-relative-href", "src", "srcset", "object-data", "import-in-page", "url-in-readme"],
)
def test_an_external_resource_in_the_page_or_the_readme_fails_the_build(tmp_site, where, text, problem):
    tmp_site.append(where, text)
    assert problem in build_problems(tmp_site.dir)


@pytest.mark.parametrize(
    "css",
    [
        "background:url(//cdn.example.org/p.png)",
        "background:URL(//cdn.example.org/p.png)",
        'background:url( "HTTPS://cdn.example.org/p.png")',
        "@import 'assets/site.css';",
        "@IMPORT url(assets/site.css);",
        "@Import url(assets/site.css);",
        'background:image-set("https://cdn.example.org/p.png" 1x)',
        "background:image-set('//cdn.example.org/p.png' 1x)",
        "background:image-set(https://cdn.example.org/p.png 1x)",
        "background:image-set(//cdn.example.org/p.png 1x)",
        'background:-webkit-image-set("assets/a.png" 1x, "//cdn.example.org/b.png" 2x)',
        "background:IMAGE-SET( 'HTTP://cdn.example.org/p.png' 1x)",
    ],
)
def test_the_external_reference_pattern_reads_url_import_and_image_set_in_any_case(css):
    assert bs.EXTERNAL_REFERENCE.search(css)


@pytest.mark.parametrize(
    "css",
    [
        "background:url(assets/p.png)",
        'background:url("data:image/svg+xml;base64,AAAA")',
        'background:image-set("assets/a.png" 1x, "assets/b.png" 2x)',
        "background:image-set(assets/a.png 1x)",
        "color:red; background:image-set('assets/a.png' 1x); width:calc(10px)",
        "<p>an image-set is a CSS function</p><a href=\"#a\">x</a>",
    ],
)
def test_the_external_reference_pattern_leaves_local_references_alone(css):
    assert not bs.EXTERNAL_REFERENCE.search(css)


@IN_REFRESH_STAGING
@pytest.mark.parametrize(
    "where, text, problem",
    [
        ("template", '<a href="#top" ping="https://cdn.example.org/p">top</a>', "index.html: external resource: https://cdn.example.org/p"),
        ("template", '<form action="#"><button formaction="//forms.example.org/post">go</button></form>', "index.html: external resource: //forms.example.org/post"),
        ("template", '<link rel="preload" as="image" imagesrcset="og.png 1x, https://cdn.example.org/p.png 2x">', "index.html: external resource: https://cdn.example.org/p.png"),
        ("template", '<meta http-equiv="refresh" content="0;url=assets/site.css">', 'index.html: meta refresh: <meta http-equiv="refresh" content="0;url=assets/site.css">'),
        ("template", '<style>@IMPORT url("assets/site.css");</style>', "index.html: external resource (url(//...) or @import)"),
        ("template", '<style>.a{background:image-set("https://cdn.example.org/p.png" 1x)}</style>', "index.html: external resource (url(//...) or @import)"),
        ("template", '<style>.a{background:URL(HTTPS://cdn.example.org/p.png)}</style>', "index.html: external resource (url(//...) or @import)"),
        ("readme", '<span style="background:image-set(//cdn.example.org/p.png 1x)"></span>', "README.md: external resource (url(//...) or @import)"),
        ("site.css", ".a{background:image-set('https://cdn.example.org/p.png' 1x)}", "assets/site.css: external resource (url(//...) or @import)"),
    ],
    ids=["ping", "formaction", "imagesrcset", "meta-refresh", "upper-case-import", "image-set-in-page", "upper-case-url", "image-set-in-readme", "image-set-in-css"],
)
def test_the_template_authoring_gaps_fail_the_build(tmp_site, where, text, problem):
    tmp_site.append(where, text)
    assert problem in build_problems(tmp_site.dir)


@IN_REFRESH_STAGING
def test_a_script_element_typed_in_the_template_goes_through_the_script_guards(tmp_site):
    tmp_site.append("template", '<script>document.title = "Coupon 4.35% p.a.";</script>')
    problems = build_problems(tmp_site.dir)
    assert 'index.html: in a <script> element: number typed in a JS string: 4.35 in "Coupon 4.35% p.a."' in problems


@IN_REFRESH_STAGING
@pytest.mark.parametrize(
    "script, problem",
    [
        ('fetch("https://example.org/hit");', 'index.html: in a <script> element: external URL in a JS string: "https://example.org/hit"'),
        ("var n = 42; // note", "index.html: in a <script> element: script numeric literal: 42"),
        ("var n = 0; // note", "index.html: in a <script> element: script comment: // note"),
    ],
    ids=["external-url", "numeric-literal", "comment"],
)
def test_every_script_guard_reads_a_script_element_typed_in_the_template(tmp_site, script, problem):
    tmp_site.append("template", f"<script>{script}</script>")
    assert problem in build_problems(tmp_site.dir)


@IN_REFRESH_STAGING
@pytest.mark.parametrize("tag", ['<script src="assets/extra.js"></script>', "<script defer src=extra.js></script>", '<script type="module" src="//cdn.example.org/x.js"></script>'])
def test_a_script_with_a_src_attribute_fails_the_build(tmp_site, tag):
    tmp_site.append("template", tag)
    assert any(p.startswith("index.html: script with a src attribute: ") for p in build_problems(tmp_site.dir))


@IN_REFRESH_STAGING
def test_a_problem_of_the_static_script_is_reported_once(tmp_site):
    tmp_site.append("site.js", 'document.title = "Coupon 4.35% p.a.";')
    problems = build_problems(tmp_site.dir)
    assert sum("number typed in a JS string: 4.35" in p for p in problems) == 1


@IN_REFRESH_STAGING
def test_the_real_page_builds_clean_in_memory_publishable_and_draft():
    files, _ = bs.build(METRICS, SITE, CONFIG_OK, draft=False, status_file=STATUS)
    assert "<script" not in files["index.html"].decode("utf-8") and "assets/site.js" not in files  # the page needs no script
    draft, _ = bs.build(METRICS, SITE, bs.SiteConfig(None, None), draft=True, status_file=STATUS)
    assert ".draft" in draft


@IN_REFRESH_STAGING
def test_a_number_typed_in_a_string_of_the_script_fails_the_build(tmp_site):
    tmp_site.append("site.js", 'document.title = "Coupon 4.35% p.a.";')
    assert 'site.js: number typed in a JS string: 4.35 in "Coupon 4.35% p.a."' in build_problems(tmp_site.dir)


@IN_REFRESH_STAGING
def test_an_external_url_in_a_string_of_the_script_fails_the_build(tmp_site):
    tmp_site.append("site.js", 'fetch("https://example.org/hit");')
    assert 'site.js: external URL in a JS string: "https://example.org/hit"' in build_problems(tmp_site.dir)


@IN_REFRESH_STAGING
def test_the_real_site_ships_no_script_file_and_no_script_slot():
    assert not (SITE / "static" / "site.js").exists()
    assert bs.SCRIPT_SLOT not in (SITE / "templates" / "index.html.tmpl").read_text(encoding="utf-8")


@IN_REFRESH_STAGING
def test_a_script_slot_inlines_static_site_js_and_the_file_itself_is_not_published(tmp_site):
    tmp_site.append("site.js", 'document.title = "Autocall";')
    files, _ = bs.build(METRICS, tmp_site.dir, CONFIG_OK, draft=False, status_file=STATUS)
    page = files["index.html"].decode("utf-8")
    assert page.count("<script>") == 1 and 'document.title = "Autocall";' in page and bs.SCRIPT_SLOT not in page
    assert "assets/site.js" not in files


@IN_REFRESH_STAGING
def test_the_script_slot_may_stand_at_most_once(tmp_site):
    tmp_site.append("site.js", 'document.title = "Autocall";')
    template = tmp_site.dir / "templates" / "index.html.tmpl"
    template.write_text(template.read_text(encoding="utf-8").replace("</head>", f"{bs.SCRIPT_SLOT}\n</head>"), encoding="utf-8")
    assert any(f"{bs.SCRIPT_SLOT} may stand once in the template, found 2 times" in p for p in build_problems(tmp_site.dir))


@IN_REFRESH_STAGING
def test_a_script_slot_without_static_site_js_is_a_problem(tmp_site):
    tmp_site.add_script_slot()
    assert any(f"{bs.SCRIPT_SLOT} stands in the template but" in p and "does not exist" in p for p in build_problems(tmp_site.dir))


@IN_REFRESH_STAGING
def test_without_the_slot_no_script_is_inlined_even_when_static_site_js_exists(tmp_site):
    (tmp_site.dir / "static" / "site.js").write_text('document.title = "Autocall";\n', encoding="utf-8")
    files, _ = bs.build(METRICS, tmp_site.dir, CONFIG_OK, draft=False, status_file=STATUS)
    assert "<script" not in files["index.html"].decode("utf-8") and "assets/site.js" not in files


@IN_REFRESH_STAGING
def test_digits_in_the_configured_urls_do_not_trip_the_number_guards():
    config = bs.SiteConfig("https://example1234.github.io/autocall/", "https://www.linkedin.com/in/example-0123")
    files, _ = bs.build(METRICS, SITE, config, draft=False, status_file=STATUS)
    assert b"example1234" in files["index.html"]


@IN_REFRESH_STAGING
def test_check_mode_exit_codes(tmp_path):
    out = tmp_path / "dist"
    assert bs.main(["--out", str(out), *manifest_args(tmp_path)] + CFG_ARGS) == 0
    assert (tmp_path / "build" / "manifest.json").is_file()
    assert bs.main(["--check", "--out", str(out), *manifest_args(tmp_path)] + CFG_ARGS) == 0
    (out / "index.html").write_text("x")
    assert bs.main(["--check", "--out", str(out), *manifest_args(tmp_path)] + CFG_ARGS) == 1


@IN_REFRESH_STAGING
def test_the_manifest_goes_to_its_own_option_never_next_to_the_output(tmp_path, monkeypatch):
    default = tmp_path / "private" / "manifest.json"
    monkeypatch.setattr(bs, "MANIFEST", default)
    out = tmp_path / "clone" / "autocall"
    assert bs.main(["--out", str(out)] + CFG_ARGS) == 0
    assert default.is_file() and not (tmp_path / "clone" / "build").exists()


@pytest.mark.parametrize("inside", ["manifest.json", "build/manifest.json"])
def test_a_manifest_inside_the_output_folder_is_refused(tmp_path, capsys, inside):
    out = tmp_path / "dist"
    assert bs.main(["--out", str(out), "--manifest", str(out / inside)] + CFG_ARGS) == 2
    assert "inside the output folder" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("inside", ["DIST/manifest.json", "DIST/build/manifest.json", "Dist/a/b/manifest.json"])
def test_a_manifest_under_the_output_folder_in_another_case_is_refused(tmp_path, capsys, inside):
    out = tmp_path / "dist"
    out.mkdir()
    assert bs.main(["--draft", "--out", str(out), "--manifest", str(tmp_path / inside)] + CFG_ARGS) == 2
    assert "inside the output folder" in capsys.readouterr().err
    assert list(out.iterdir()) == [] and sorted(p.name for p in tmp_path.iterdir()) == ["dist"] and not (tmp_path / inside).exists()


def test_a_manifest_folder_that_is_the_output_folder_under_another_name_is_refused_by_samefile(tmp_path):
    out = tmp_path / "dist"
    out.mkdir()
    if not (tmp_path / "DIST").exists():
        pytest.skip("case-sensitive file system: DIST is another folder than dist, only the case-folded comparison applies")
    assert bs._ancestor_is_the_same_folder(tmp_path / "DIST" / "build" / "manifest.json", out)
    assert not bs._ancestor_is_the_same_folder(tmp_path / "private" / "manifest.json", out)
    assert not bs._ancestor_is_the_same_folder(tmp_path / "DIST" / "manifest.json", tmp_path / "missing")


@pytest.mark.parametrize("manifest", ["private/manifest.json", "dist-private/manifest.json", "distant/build/manifest.json"])
def test_a_manifest_beside_the_output_folder_is_not_refused(tmp_path, manifest):
    out = tmp_path / "dist"
    assert not bs._inside_folder((tmp_path / manifest).resolve(), out.resolve())


def test_an_explicit_config_file_that_does_not_exist_is_a_problem(tmp_path, capsys):
    missing = tmp_path / "typo.json"
    assert bs.main(["--draft", "--out", str(tmp_path / "dist"), *manifest_args(tmp_path), "--config", str(missing)]) == 2
    assert f"{missing}: not found" in capsys.readouterr().err
    assert not (tmp_path / "dist").exists()


def test_only_the_default_config_file_may_be_missing(tmp_path):
    assert bs.load_config(tmp_path / "absent.json") == bs.SiteConfig(None, None)
    with pytest.raises(bs.BuildError, match="not found"):
        bs.load_config(tmp_path / "absent.json", required=True)


# Malformed metrics files
@IN_REFRESH_STAGING
def test_a_metrics_file_that_is_not_an_object_is_named_and_does_not_skip_the_date_check(tmp_metrics):
    (tmp_metrics.dir / "risk.json").write_text("[]", encoding="utf-8")
    problems = bs.check_inputs(tmp_metrics.dir, tmp_metrics.status)
    assert any(p.startswith("metrics file risk.json is not a JSON object") for p in problems)
    with pytest.raises(bs.BuildError, match=re.escape("metrics file risk.json is not a JSON object")):
        bs.build(tmp_metrics.dir, SITE, CONFIG_OK, draft=False, status_file=tmp_metrics.status)


@IN_REFRESH_STAGING
@pytest.mark.parametrize("name, text", [("engine.json", "{"), ("surrogate.json", "\"null\""), ("pricing.json", "{")])
def test_a_malformed_metrics_file_exits_2_naming_it_without_a_trace(tmp_metrics, tmp_path, capsys, name, text):
    (tmp_metrics.dir / name).write_text(text, encoding="utf-8")
    out = tmp_path / "dist"
    for check in ([], ["--check"]):
        assert bs.main([*check, "--metrics-dir", str(tmp_metrics.dir), "--out", str(out), *manifest_args(tmp_path)] + CFG_ARGS) == 2
        err = capsys.readouterr().err
        assert f"metrics file {name} is not" in err and "Traceback" not in err
    assert not out.exists()


def test_check_inputs_reads_a_non_utf8_metrics_file_as_a_problem(tmp_path):
    (tmp_path / "engine.json").write_bytes(b"\xff\xfe{}")
    assert any(p.startswith("metrics file engine.json is not valid JSON") for p in bs.check_inputs(tmp_path, tmp_path / "status.json"))


# Hidden files
@pytest.mark.parametrize("rel", ["assets/fonts/._Inter-Regular.woff2", "assets/fonts/.x.woff2", "assets/._site.css", "._index.html"])
def test_a_dot_file_never_matches_a_pattern_that_does_not_start_with_a_dot(rel):
    assert bs.is_published(rel) is False
    assert bs.is_published(".nojekyll") is True


@IN_REFRESH_STAGING
def test_appledouble_and_hidden_files_of_static_are_not_published(tmp_site):
    fonts = tmp_site.dir / "static" / "fonts"
    (fonts / "._Inter-Regular.woff2").write_bytes(b"\x00\x05\x16\x07 https://example.org/where-from")
    (fonts / ".x.woff2").write_bytes(b"wOF2")
    files, _ = bs.build(METRICS, tmp_site.dir, CONFIG_OK, draft=False, status_file=STATUS)
    assert not any(rel.split("/")[-1].startswith(".") and rel != ".nojekyll" for rel in files)
    assert "assets/fonts/Inter-Regular.woff2" in files


def test_write_dist_replaces_an_earlier_build_but_never_a_folder_holding_another_file(tmp_path):
    out, leftover = tmp_path / "dist", tmp_path / "dist.tmp"
    bs.write_dist({".draft": b"", "index.html": b"a"}, out)
    bs.write_dist({"assets/site.css": b"b", "index.html": b"c"}, out)
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == ["assets/site.css", "index.html"]
    for folder in (out, leftover):
        folder.mkdir(exist_ok=True)
        (folder / "notes.txt").write_text("mine")
        with pytest.raises(bs.BuildError, match="notes.txt"):
            bs.write_dist({"index.html": b"d"}, out)
        assert (folder / "notes.txt").read_text() == "mine" and (out / "index.html").read_bytes() == b"c"
        (folder / "notes.txt").unlink()
    (leftover / "og.png").write_bytes(b"half-written")
    bs.write_dist({"index.html": b"d"}, out)
    assert not leftover.exists() and [p.name for p in out.iterdir()] == ["index.html"]


def test_makefile_and_gitignore():
    mk = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert re.search(r"^site:.*\n\tuv run --frozen python scripts/build_site.py \$\(ARGS\)$", mk, re.M)
    assert "site" in re.search(r"^\.PHONY:(.*)$", mk, re.M).group(1).split()
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert {"site/dist/", "site/dist.tmp/", "site/build/"} <= set(ignored)
