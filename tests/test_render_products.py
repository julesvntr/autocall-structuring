"""Illustrative product documents: docs/term_sheet.md (English) and docs/fiche_produit.md (French).

Both are rendered by scripts/render_docs.py from docs/templates/. The tests pin the 'illustrative, non-binding, hypothetical product'
banner, the hypothetical issuer (no ISIN, LEI or real issuer name), no typed number, French number formatting in the French
document, and the PRIIPs-type risk indicator in each state scripts/run_priips.py can write (computed; no SRI; not computed).

The tests that render the templates read the live metrics and skip inside the test gate of scripts/refresh.py, like those of
tests/test_render_docs.py.
"""

from __future__ import annotations

import copy
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import render_docs as rd  # noqa: E402

from autocall import refresh_contract  # noqa: E402

TEMPLATES = {"term_sheet.md.tmpl": "docs/term_sheet.md", "fiche_produit.md.tmpl": "docs/fiche_produit.md"}
EN, FR = "term_sheet.md.tmpl", "fiche_produit.md.tmpl"
BANNERS = {EN: "illustrative, non-binding, hypothetical product", FR: "document illustratif, non contractuel, produit hypothétique"}
ISSUERS = {EN: "Hypothetical Issuer", FR: "Émetteur hypothétique"}
PRIIPS_LABELS = {EN: "estimate of PRIIPs type, not a KID", FR: "estimation de type PRIIPs, pas un DIC"}

# Two letters and ten alphanumerics (the ISIN layout, ISO 6166), and the LEI layout (ISO 17442: 18 alphanumerics and two
# check digits). Upper case only: an ordinary twelve-letter word is not an identifier.
ISIN_LIKE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}[A-Z0-9]{10}(?![A-Za-z0-9])")
LEI_LIKE = re.compile(r"(?<![A-Za-z0-9])[A-Z0-9]{18}[0-9]{2}(?![A-Za-z0-9])")
# Issuers of structured notes a reader could take the hypothetical issuer for (benchmark.json names some of them).
REAL_ISSUERS = re.compile(
    r"\b(?:BNP|Paribas|Soci[ée]t[ée] G[ée]n[ée]rale|Natixis|Cr[ée]dit Agricole|CIC|Barclays|BMO|CIBC|Deutsche Bank|BofA|Bank of America|"
    r"Goldman|Morgan Stanley|J\.?P\.? ?Morgan|UBS|HSBC|Citi(?:group|bank)?|Santander|UniCredit|Commerzbank|Nomura|Leonteq)\b"
)

IN_REFRESH_STAGING = pytest.mark.skipif(
    bool(os.environ.get("AUTOCALL_RESULTS_DIR")),
    reason="AUTOCALL_RESULTS_DIR is set (test gate of scripts/refresh.py on staged metrics): the refresh's docs step renders the documents after the gate; on a render error it still publishes the metrics and leaves the documents stale under a banner",
)


def template_text(name: str) -> str:
    return (ROOT / "docs" / "templates" / name).read_text(encoding="utf-8")


def live_metrics() -> dict:
    mdir = rd.default_metrics_dir(ROOT)
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(mdir).glob("*.json"))}


def render_products(metrics: dict, tmp_path: Path) -> dict[str, str]:
    """The two product templates rendered against `metrics` ({section: parsed JSON}) written under `tmp_path`."""
    mdir = tmp_path / "metrics"
    mdir.mkdir(parents=True, exist_ok=True)
    for name, data in metrics.items():
        (mdir / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    m = rd.Metrics(mdir)
    return {name: rd.render_template(ROOT / "docs" / "templates" / name, m, ROOT).text for name in TEMPLATES}


@pytest.fixture(scope="module")
def rendered() -> dict[str, str]:
    m = rd.Metrics(rd.default_metrics_dir(ROOT))
    return {name: rd.render_template(ROOT / "docs" / "templates" / name, m, ROOT).text for name in TEMPLATES}


def test_the_templates_target_their_documents_and_the_refresh_declares_them():
    for name, target in TEMPLATES.items():
        assert rd.HEADER_RE.match(template_text(name).splitlines()[0]).group("target") == target
    assert len(refresh_contract.RENDERED_DOCS) == 5
    assert set(TEMPLATES.values()) <= set(refresh_contract.RENDERED_DOCS)


@pytest.mark.parametrize("name", list(TEMPLATES))
def test_templates_carry_the_banner_and_the_hypothetical_issuer(name):
    text = template_text(name)
    first_block = text.split("\n## ", 1)[0]  # the banner stands before the first section
    assert BANNERS[name] in first_block
    assert ISSUERS[name] in text


@pytest.mark.parametrize("name", list(TEMPLATES))
def test_templates_name_no_isin_lei_or_real_issuer(name):
    text = template_text(name)
    assert ISIN_LIKE.findall(text) == [] and LEI_LIKE.findall(text) == []
    assert REAL_ISSUERS.findall(text) == []


def test_identifier_detectors_catch_isin_and_lei_layouts():
    assert ISIN_LIKE.findall("ISIN XS0123456789 and FR00ABCDEF12, not EURO STOXX 50 or SX5E") == ["XS0123456789", "FR00ABCDEF12"]
    assert ISIN_LIKE.findall("illustrative CONTRACTUELS1") == []  # lower case, or eleven characters
    assert LEI_LIKE.findall("LEI 529900ABCDEFGHIJKL12 here, not 529900ABCDEFGHIJKLMN") == ["529900ABCDEFGHIJKL12"]
    assert REAL_ISSUERS.findall("issued by Natixis or Société Générale") == ["Natixis", "Société Générale"]


@IN_REFRESH_STAGING
@pytest.mark.parametrize("name", list(TEMPLATES))
def test_rendered_documents_carry_the_banner_and_name_no_identifier(rendered, name):
    text = rendered[name]
    assert BANNERS[name] in text.split("\n## ", 1)[0] and ISSUERS[name] in text
    assert ISIN_LIKE.findall(text) == [] and LEI_LIKE.findall(text) == []
    assert REAL_ISSUERS.findall(text) == []
    assert "{{" not in text and "}}" not in text and PRIIPS_LABELS[name] in text


@IN_REFRESH_STAGING
def test_product_documents_are_up_to_date(rendered):
    stale = [TEMPLATES[n] for n, text in rendered.items() if not (ROOT / TEMPLATES[n]).is_file() or (ROOT / TEMPLATES[n]).read_text(encoding="utf-8") != text]
    assert stale == [], f"out of date, run `uv run python scripts/render_docs.py`: {stale}"


# Labels with digits that are names or definitions, not results.
ALLOWED_DIGIT_LABELS = (
    r"EURO STOXX 50",  # index name
    r"\bSX5E\b",  # index ticker
    r"\((?:EU|UE)\) \d{4}/\d+",  # regulation identifiers: Delegated Regulations (EU) 2017/653 and 2021/2268
    r"\b(?:Category|catégorie) 3\b",  # the PRIIPs market-risk category whose method the estimate applies (Annex II), a name
    r"\b1 (?:to|à) 7\b",  # the SRI scale, a definition of the indicator
)


def typed_digits(template_text: str) -> list[str]:
    """Lines of a template that still hold a digit once placeholders, tags, code spans, link targets and labels are removed."""
    text = re.sub(r"```.*?```", "", template_text, flags=re.DOTALL)
    found = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if lineno == 1 or rd.ASSERT_RE.match(line):
            continue
        stripped = rd.PLACEHOLDER_RE.sub("", line)
        stripped = rd.TAG_RE.sub("", stripped)
        stripped = re.sub(r"`[^`]*`", "", stripped)
        stripped = re.sub(r"\]\([^)]*\)", "]", stripped)
        for pattern in ALLOWED_DIGIT_LABELS:
            stripped = re.sub(pattern, "", stripped)
        if re.search(r"\d", stripped):
            found.append(f"{lineno}: {stripped.strip()[:160]}")
    return found


@pytest.mark.parametrize("name", list(TEMPLATES))
def test_templates_type_no_number(name):
    assert typed_digits(template_text(name)) == []


def test_typed_digit_detector_catches_a_typed_number():
    assert typed_digits("<!-- target: X.md -->\nCoupon 6.70% p.a.\nCoupon {{pricing:coupon_quoted|pct:2}} on the EURO STOXX 50\n") == ["2: Coupon 6.70% p.a."]
    assert typed_digits("<!-- target: X.md -->\n| Barrière | 60 % |\nSRI de 1 à 7, catégorie 3\n") == ["2: | Barrière | 60 % |"]


def test_the_french_document_formats_every_number_the_french_way():
    """Decimal comma and no-break spaces: every numeric placeholder of the fiche carries the ':fr' locale (dates in long form too)."""
    english = []
    for line in template_text(FR).splitlines()[1:]:
        if rd.ASSERT_RE.match(line):
            continue
        for body in rd.PLACEHOLDER_RE.findall(line):
            ph = rd.parse_placeholder(body, loop_vars=("q",))
            if ph.formatter in ("pct", "bp", "vp", "num", "int") or (ph.formatter == "date" and ph.arg):
                if ph.locale != "fr":
                    english.append(body)
            elif ph.formatter == "date":
                english.append(body)  # an ISO date in French prose: use date:long:fr
    assert english == []


def test_the_french_document_uses_the_french_desk_vocabulary():
    text = template_text(FR)
    for term in ("Phoenix à effet mémoire", "barrière de coupon", "barrière de protection", "rappel anticipé automatique", "TRI"):
        assert term.lower() in text.lower(), term


def priips_available(m: dict) -> None:
    """A computed estimate: SRI 5 from market risk class 5 and credit risk class 2."""
    p = m["priips"]
    p["figures"] = ["results/figures/priips_value_distribution.png", "results/figures/priips_vev_runs.png"]
    p.pop("unavailable_reason", None)
    p["rhp"] = {**(p.get("rhp") or {}), "years": 5.0}
    p["crm_assumption"] = {**(p.get("crm_assumption") or {}), "credit_quality_step": 2, "rank": "senior", "crm": 2}
    p["market_risk"] = {
        **(p.get("market_risk") or {}),
        "vev": 0.25,
        "vev_se": 0.001,
        "mrm_class": 5,
        "near_boundary": {"z_to_nearest_boundary": 50.0, "nearest_boundary": 0.3},
    }
    p["sri"] = {
        "value": 5,
        "mrm_class": 5,
        "crm": 2,
        "label": "estimate of PRIIPs type, not a regulatory KID",
        "by_credit_quality_step": {"0": 5, "1": 5, "2": 5, "3": 5, "4": 5, "5": 5, "6": 6},
    }
    p["costs"] = {
        **(p.get("costs") or {}),
        "entry_cost": {"value": 0.02, "stderr": 0.0001},
        "riy_at_rhp": {"value": 0.004, "stderr": 0.00002, "holding_years": 5.0, "performance_assumption": 0.03},
    }


CRM_REASON = "CRM 8 above 6 (credit quality step 6, subordinated: + 2 classes, points 50-51): no CRM class and no SRI are published (test input)"
UNAVAILABLE_REASON = "history unusable: the last close (2026-10-12) is 11 days before the valuation date 2026-10-23 (test input)"


def priips_crm_above_six(m: dict) -> None:
    """What scripts/run_priips.py writes for a claim whose credit risk class exceeds 6: market risk computed, no SRI."""
    priips_available(m)
    m["priips"]["sri"].update(value=None, reason=CRM_REASON)


def priips_unavailable(m: dict) -> None:
    """What scripts/run_priips.py writes when the history window or pricing.json is unusable: no market risk, no SRI, no figure."""
    p = m["priips"]
    p.update(market_risk=None, sri=None, figures=[], unavailable_reason=UNAVAILABLE_REASON)


def drop_last_credit_step(m: dict) -> None:
    steps = m["priips"]["sri"]["by_credit_quality_step"]
    steps.pop(list(steps)[-1])


SRI_TEXT = {
    EN: ("**Summary risk indicator: 5**", "No summary risk indicator is published on this date: ", "Not computed on this date: "),
    FR: ("**Indicateur synthétique de risque (SRI) estimé : 5**", "Aucun indicateur synthétique de risque n'est publié à cette date : ", "Non calculé à cette date : "),
}


@IN_REFRESH_STAGING
@pytest.mark.parametrize("state", ["available", "crm_above_six", "unavailable"])
def test_the_risk_indicator_block_renders_each_state_truthfully(state, tmp_path):
    metrics = copy.deepcopy(live_metrics())
    {"available": priips_available, "crm_above_six": priips_crm_above_six, "unavailable": priips_unavailable}[state](metrics)
    docs = render_products(metrics, tmp_path)
    for name, (shown, not_published, not_computed) in SRI_TEXT.items():
        text = docs[name]
        assert PRIIPS_LABELS[name] in text  # the label stands in the heading, whatever the state
        assert (shown in text) is (state == "available")
        assert (not_published + CRM_REASON in text) is (state == "crm_above_six")
        assert (not_computed + UNAVAILABLE_REASON in text) is (state == "unavailable")
        by_step = "(step: SRI): 0: 5, 1: 5" if name == EN else "(échelon : SRI) : 0 : 5 ; 1 : 5"
        assert (by_step in text) is (state == "available")


# Every metrics value the product templates branch on (rd.branch_refs), with perturbations that move it across the
# branch. tests/test_render_docs.py checks the same over every template: its PERTURBATIONS needs these three entries.
PRODUCT_PERTURBATIONS: dict[str, list[Callable[[dict], None]]] = {
    "priips:figures": [priips_unavailable],
    "priips:sri.value": [priips_crm_above_six],
    "priips:sri.by_credit_quality_step": [drop_last_credit_step],
}


def test_every_branch_of_the_product_templates_has_a_perturbation():
    refs = {ref for name in TEMPLATES for ref in rd.branch_refs(ROOT / "docs" / "templates" / name, ROOT)}
    assert refs == set(PRODUCT_PERTURBATIONS)


def wording(text: str) -> str:
    return re.sub(r"[+-]?\d(?:[\d,.]*\d)?", "#", text)


@IN_REFRESH_STAGING
@pytest.mark.parametrize(("ref", "i"), [(ref, i) for ref, mutators in PRODUCT_PERTURBATIONS.items() for i in range(len(mutators))])
def test_product_templates_render_and_reword_under_each_perturbation(ref, i, tmp_path):
    base_metrics = copy.deepcopy(live_metrics())
    priips_available(base_metrics)  # the branches are read from a computed estimate, whatever state the live file is in
    base = render_products(base_metrics, tmp_path / "base")
    perturbed_metrics = copy.deepcopy(base_metrics)
    PRODUCT_PERTURBATIONS[ref][i](perturbed_metrics)
    try:
        perturbed = render_products(perturbed_metrics, tmp_path / "perturbed")
    except rd.RenderError as e:
        pytest.fail(f"perturbing {ref} breaks the rendering:\n" + "\n".join(e.problems))
    assert [n for n in base if wording(base[n]) != wording(perturbed[n])] == list(TEMPLATES)


def test_live_priips_figures_are_empty_exactly_when_no_estimate_is_computed():
    """The templates test `priips:figures|len == 0` for 'not computed' (the renderer has no null test for an object):
    scripts/run_priips.py writes the figures only when it computes market_risk, and sri with it. Consistency check of the
    published file (gate-safe: no statistical bound)."""
    path = Path(rd.default_metrics_dir(ROOT)) / "priips.json"
    if not path.is_file():
        pytest.skip(f"{path} not found (scripts/run_priips.py has not run)")
    p = json.loads(path.read_text(encoding="utf-8"))
    not_computed = p["market_risk"] is None
    assert (len(p["figures"]) == 0) == not_computed and (p["sri"] is None) == not_computed and ("unavailable_reason" in p) == not_computed
