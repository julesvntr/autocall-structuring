"""Checks that the documentation matches the code.

- In `docs/design.md`, `docs/data_sources.md`, `ops/README.md` and `docs/methodology.md`, every backticked `autocall.<module>.<name>`, repository path and `--option` must resolve. Placeholders (`<date>`, `*`, `{...}`) are skipped.
- docs/methodology.md has one block per method, each naming its module, and quotes no result number. A few identities it states are checked on synthetic inputs with fixed seeds.
"""
from __future__ import annotations

import fnmatch
import importlib
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
DOCS = ("docs/design.md", "docs/data_sources.md", "ops/README.md", "docs/methodology.md")

# (document, token) -> why it cannot resolve in a clean clone
WHITELIST: dict[tuple[str, str], str] = {
    ("docs/design.md", "results/refresh_failure.json"): "written by a failed refresh only and committed by the GitHub route; absent from a clean tree by construction",
    ("ops/README.md", "results/refresh_failure.json"): "same: exists only after a failed refresh",
    ("ops/README.md", "--python-platform"): "uv option of the `uv tree` runbook lines, not an option of this repository",
    ("ops/README.md", "--upgrade-package"): "uv option of the yearly dependency bump runbook",
    ("ops/README.md", "--upgrade"): "uv option of the yearly dependency bump runbook",
}

TICK = re.compile(r"`([^`\n]+)`")
PATH_TOKEN = re.compile(r"[\w./<>*{}\-]+\.(?:py|md|json|csv|txt|yml|plist|sh|tmpl|docx|js|toml|lock|png)")
DOTTED = re.compile(r"(autocall(?:\.\w+)+)(?:\(.*)?")
FLAG = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]+")
PATH_ROOTS = ("", "src/autocall", "data/processed", "data/raw", "results", "results/metrics", "docs", "scripts", "ops", "tests")


@dataclass(frozen=True)
class Ref:
    doc: str
    line: int
    kind: str  # "dotted", "path" or "flag"
    token: str

    def __str__(self) -> str:
        return f"{self.doc}:{self.line}: unresolved {self.kind} `{self.token}`"


def resolves_dotted(name: str) -> bool:
    parts = name.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        try:
            for attr in parts[i:]:
                obj = getattr(obj, attr)
        except AttributeError:
            return False
        return True
    return False


def gitignore_patterns(repo: Path) -> list[str]:
    path = repo / ".gitignore"
    if not path.exists():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith(("#", "!"))]


def is_ignored(rel: str, patterns: list[str]) -> bool:
    """Handles a small subset of the `.gitignore` syntax: names, globs, directories."""
    for pat in patterns:
        directory = pat.endswith("/")
        pat = pat.strip("/")
        anchored = "/" in pat
        pat = pat.replace("**", "*")
        if anchored:
            if fnmatch.fnmatch(rel, pat) or rel.startswith(pat + "/"):
                return True
        else:
            names = rel.split("/")
            hit = names[:-1] if directory else names
            if any(fnmatch.fnmatch(n, pat) for n in hit):
                return True
    return False


def code_flags(repo: Path) -> set[str]:
    files = [*repo.glob("src/**/*.py"), *repo.glob("scripts/*.py"), *repo.glob("app/**/*.py"), *repo.glob("ops/*.sh"), *repo.glob(".github/workflows/*.yml"), repo / "Makefile", repo / "tests" / "conftest.py", repo / "pyproject.toml"]
    found: set[str] = set()
    for p in files:
        if p.exists():
            found.update(FLAG.findall(p.read_text(encoding="utf-8", errors="ignore")))
    return found


RAW_SOURCES = ("eurex", "stoxx", "yahoo", "ecb", "frozen")  # folders of data/raw, which the documents sometimes cite relative to it


def path_exists(token: str, repo: Path, patterns: list[str]) -> bool:
    if "/" not in token:
        return True  # a bare file name is not located by this check
    for root in PATH_ROOTS:
        if (repo / root / token).exists():
            return True
    if is_ignored(token, patterns):
        return True  # git-ignored output or raw data, absent from a clean clone by design
    return token.split("/", 1)[0] in RAW_SOURCES and is_ignored("data/raw/" + token, patterns)


def unresolved(doc: str, text: str, repo: Path = REPO, whitelist: dict[tuple[str, str], str] | None = None) -> list[Ref]:
    whitelist = WHITELIST if whitelist is None else whitelist
    patterns = gitignore_patterns(repo)
    flags = code_flags(repo)
    out: list[Ref] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        for raw in TICK.findall(line):
            token = raw.strip()
            if re.search(r"[<>*{]|YYYY", token):  # a pattern or a template, not a name
                continue
            if PATH_TOKEN.fullmatch(token):
                if not token.startswith(("h_", "hbr")) and not path_exists(token, repo, patterns) and (doc, token) not in whitelist:
                    out.append(Ref(doc, line_no, "path", token))
                continue
            for flag in FLAG.findall(token):
                if flag not in flags and (doc, flag) not in whitelist:
                    out.append(Ref(doc, line_no, "flag", flag))
            m = DOTTED.fullmatch(token)
            if m and not resolves_dotted(m.group(1)) and (doc, m.group(1)) not in whitelist:
                out.append(Ref(doc, line_no, "dotted", m.group(1)))
    return out


@pytest.mark.parametrize("doc", DOCS)
def test_the_code_references_of_the_document_resolve(doc):
    text = (REPO / doc).read_text(encoding="utf-8")
    bad = unresolved(doc, text)
    assert not bad, "\n".join(str(r) for r in bad)


def test_the_whitelist_is_short_and_every_entry_is_justified():
    assert len(WHITELIST) <= 10
    for (doc, token), reason in WHITELIST.items():
        assert doc in DOCS and token and len(reason) > 20, (doc, token)


def test_the_resolver_finds_what_it_should_and_misses_what_it_should(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "tool.py").write_text('parser.add_argument("--known-option")\n')
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "real.md").write_text("x\n")
    (tmp_path / ".gitignore").write_text("data/raw/\nresults/.refresh*\n*.pyc\n# comment\n")
    text = (
        "Good: `autocall.product.cashflow_components`, `autocall.mc.simulate_local_vol(spot, ...)`, `autocall.mc.slv.simulate_slv`, "
        "`docs/real.md`, `scripts/tool.py`, `--known-option`, `data/raw/eurex/x.json`, `results/.refresh.lock`, `data/raw/<date>/a.json`, `results/*.json`.\n"
        "Bad: `autocall.product.no_such_function`, `autocall.no_such_module.f`, `docs/missing.md`, `src/autocall/nothing.py`, `--unknown-option`.\n"
        "Whitelisted: `docs/gone.md`.\n"
    )
    refs = unresolved("some.md", text, repo=tmp_path, whitelist={("some.md", "docs/gone.md"): "a path that is gone on purpose, kept for the test"})
    assert [(r.line, r.kind, r.token) for r in refs] == [
        (2, "dotted", "autocall.product.no_such_function"),
        (2, "dotted", "autocall.no_such_module.f"),
        (2, "path", "docs/missing.md"),
        (2, "path", "src/autocall/nothing.py"),
        (2, "flag", "--unknown-option"),
    ]


def test_gitignore_matching_covers_the_forms_of_this_repository():
    patterns = ["data/raw/", "results/.refresh-*", "results/**/*.tmp", "*.pyc", "results/logs/", ".venv/"]
    for rel in ("data/raw/eurex/20261023/x.json", "results/.refresh-2026-1/a", "results/metrics/x.tmp", "src/a/b.pyc", "results/logs/2026/x.log", ".venv/bin/python"):
        assert is_ignored(rel, patterns), rel
    for rel in ("data/processed/x.csv", "results/metrics/pricing.json", "src/autocall/product.py"):
        assert not is_ignored(rel, patterns), rel


METHODOLOGY = REPO / "docs" / "methodology.md"
BLOCKS = (
    ("1.", "payoff", "autocall.product"),
    ("2.", "parity", "autocall.market.curves"),
    ("3.", "svi_theta", "autocall.market.ssvi"),
    ("4.", "Dupire", "autocall.market.localvol"),
    ("5.", "Euler", "autocall.mc.engine"),
    ("6.", "coupon", "autocall.analysis.pricer"),
    ("7.", "Greeks", "autocall.analysis.risk"),
    ("8.", "Hedge", "autocall.analysis.risk"),
    ("9.", "Backtest", "autocall.backtest.backtest"),
    ("10.", "Historical-terms", "autocall.analysis.historical_terms"),
    ("11.", "surrogate", "autocall.surrogate"),
    ("12.", "Crank-Nicolson", "autocall.pde"),
    ("13.", "Heston", "autocall.mc.slv"),
)


def sections(text: str) -> dict[str, str]:
    out = {}
    for m in re.finditer(r"^## (\d+\.) (.+?)\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL):
        out[m.group(1)] = (m.group(2), m.group(3))
    return out


def test_every_method_has_a_block_that_names_its_module():
    blocks = sections(METHODOLOGY.read_text(encoding="utf-8"))
    assert list(blocks) == [b[0] for b in BLOCKS]
    for number, keyword, module in BLOCKS:
        title, body = blocks[number]
        assert keyword.lower() in title.lower(), (number, title)
        first = body.strip().splitlines()[0]
        assert first.startswith("Module"), f"block {number} must open with its module line, found {first!r}"
        assert module in first, f"block {number} does not name {module}"
        assert len(body.split()) > 80, f"block {number} is a stub"


def strip_math(text: str) -> tuple[str, list[str]]:
    spans = re.findall(r"\$\$.*?\$\$|\$[^$\n]+\$", text, re.DOTALL)
    return re.sub(r"\$\$.*?\$\$|\$[^$\n]+\$", " ", text, flags=re.DOTALL), spans


STRUCTURAL_IN_MATH = {"0.01", "100", "365", "12"}  # per-cent and per-vol-point conversions, ACT/365, months per year
STRUCTURAL_PERCENT = {"1", "100"}  # "per 1 % of spot" (a bump convention) and "100 %" (par)


def result_like_numbers(text: str) -> list[str]:
    """Numbers that look like a typed result.
    Prose: a decimal, four or more digits outside a citation year, any figure with a bp or vp unit, any percentage but 1 % and 100 %.
    Equation: a decimal or a three-digit integer that is not a unit conversion, any percentage but 1 % and 100 %.
    """
    prose, math_spans = strip_math(text)
    prose = re.sub(r"(?:\b[A-Z][\w\-]+|\bal\.)\s+\(?(?:19|20)\d{2}\)?", " ", prose)  # a citation year: "Lee 2004", "Jacquier (2014)", "et al. 2007"
    found = []
    for m in re.finditer(r"(?<![\w.])\d+(?:[.,]\d+)?(?![\w.])", prose):
        s = m.group()
        after = prose[m.end() : m.end() + 4]
        percent = re.match(r"\s*%", after) is not None and s not in STRUCTURAL_PERCENT
        if re.search(r"[.,]\d", s) or len(s.replace(",", "")) >= 4 or re.match(r"\s*(?:bp|vp)\b", after) or percent:
            found.append(s)
    for span in math_spans:
        for m in re.finditer(r"(?<![\w.^_{])\d+(?:\.\d+)?", span):
            s = m.group()
            percent = re.match(r"\s*(?:\\[,;! ]\s*)?\\%", span[m.end() :]) is not None and s not in STRUCTURAL_PERCENT
            if (("." in s or len(s) >= 3) and s not in STRUCTURAL_IN_MATH) or percent:
                found.append(s)
    return found


def test_methodology_holds_no_result_number():
    assert result_like_numbers(METHODOLOGY.read_text(encoding="utf-8")) == []


def test_the_result_number_detector_catches_what_it_should():
    assert result_like_numbers("The coupon is 6.715 percent.") == ["6.715"]
    assert result_like_numbers("a gain of 12 bp and 400 000 paths on 4000000 draws") == ["12", "4000000"]
    assert result_like_numbers("the coupon c = 0.0672 here: $c = 0.0672$") == ["0.0672", "0.0672"]
    assert result_like_numbers("Gatheral and Jacquier (2014) and ACT/365, one in $100\\,\\%$, $\\tfrac12$, $0.01\\,S_0$, $(1+\\mathsf m)$") == []
    assert result_like_numbers("- Lee (2004), The moment formula, Mathematical Finance.") == []
    assert result_like_numbers("a coupon of 7 % a year, in math $7\\,\\%$ or $12\\%$; par is 100 % and the bump +1 % or $+1\\,\\%$") == ["7", "7", "12"]


def test_methodology_has_no_emoji_no_placeholder_and_balanced_math():
    text = METHODOLOGY.read_text(encoding="utf-8")
    assert not re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", text)
    assert "TODO" not in text and "TBD" not in text
    assert text.count("$$") % 2 == 0
    for line in text.splitlines():
        if not line.startswith("|"):
            assert line.count("$") % 2 == 0 or "$$" in line or line.strip() in ("$$",), f"unbalanced $ in: {line[:100]}"


def test_methodology_names_the_constants_it_does_not_quote():
    text = METHODOLOGY.read_text(encoding="utf-8")
    for name in ("REFERENCE_MC", "TARGET_PRICE", "HEADLINE_MC", "VEGA_BUCKETS", "BUMP_SHAPE_ANCHOR", "DEFAULT_BUMPS", "PARITY_BAND"):
        assert name in text, name


# Identities stated in the methodology


def synthetic_ssvi():
    from autocall.market.ssvi import SSVIParams

    times = np.array([0.1, 0.25, 0.5, 1.0, 2.0, 5.0])
    theta = 0.04 * times**0.9
    return SSVIParams(times=times, theta=theta, rho_0=-0.55, rho_inf=-0.55, rho_scale=0.1, eta=0.9, gamma=0.4)


def test_ssvi_matches_its_closed_form_and_svi_theta_nests_it():
    from autocall.market.ssvi import SSVISurface, SVIThetaParams, SVIThetaSurface

    p = synthetic_ssvi()
    ssvi = SSVISurface(p)
    nested = SVIThetaSurface(SVIThetaParams.from_ssvi(p))
    k = np.linspace(-1.2, 0.6, 25)[None, :]
    T = np.array([0.15, 0.4, 0.9, 1.7, 4.0])[:, None]
    w_ssvi, w_nested = ssvi.total_variance(k, T), nested.total_variance(k, T)
    theta = ssvi.theta(T)
    phi = p.eta * theta ** (-p.gamma) * (1.0 + theta) ** (p.gamma - 1.0)
    psi = theta * phi
    closed = 0.5 * (theta + p.rho_0 * psi * k + np.sqrt((psi * k + p.rho_0 * theta) ** 2 + (1.0 - p.rho_0**2) * theta**2))
    np.testing.assert_allclose(w_ssvi, closed, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(w_nested, w_ssvi, rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(ssvi.total_variance(np.zeros(1), T), theta, rtol=1e-12)


def test_the_dupire_denominator_is_the_durrleman_function():
    from autocall.market.localvol import dupire_components
    from autocall.market.ssvi import SSVISurface, SVIThetaParams, SVIThetaSurface

    p = synthetic_ssvi()
    k = np.linspace(-1.0, 0.5, 31)[None, :]
    t = np.array([0.2, 0.7, 1.5, 3.0])[:, None]
    for surface in (SSVISurface(p), SVIThetaSurface(SVIThetaParams.from_ssvi(p))):
        w_T, g = dupire_components(surface, k, t)
        np.testing.assert_allclose(g, surface.durrleman_g(k, t), rtol=1e-11, atol=1e-13)
        assert np.all(w_T > 0) and np.all(g > 0)  # the surface is free of calendar and butterfly arbitrage


def test_dupire_local_variance_is_the_total_variance_slope_over_g():
    from autocall.market.localvol import LocalVol, LocalVolSettings
    from autocall.market.ssvi import SSVISurface

    surface = SSVISurface(synthetic_ssvi())
    lv = LocalVol(surface, LocalVolSettings(floor=1e-3, cap=10.0))
    k = np.array([-0.3, 0.0, 0.2])
    t = np.array([0.5, 1.0, 2.0])
    h = 1e-6
    w_T = (surface.total_variance(k, t + h) - surface.total_variance(k, t - h)) / (2 * h)
    kk = 1e-4
    w, w_p = surface.total_variance(k, t), (surface.total_variance(k + kk, t) - surface.total_variance(k - kk, t)) / (2 * kk)
    w_pp = (surface.total_variance(k + kk, t) - 2 * w + surface.total_variance(k - kk, t)) / kk**2
    g = 1.0 - k / w * w_p + 0.25 * (-0.25 - 1.0 / w + k**2 / w**2) * w_p**2 + 0.5 * w_pp
    np.testing.assert_allclose(lv.exact(k, t) ** 2, w_T / g, rtol=2e-5)


def synthetic_paths(n: int = 20_000, seed: int = 11):
    from autocall.product import AutocallSpec

    rng = np.random.default_rng(seed)
    spec = AutocallSpec(coupon_rate=0.07)
    z = rng.standard_normal((n // 2, spec.n_obs))
    z = np.concatenate([z, -z])
    t = spec.obs_times()
    perf = np.exp(np.cumsum(0.2 * np.sqrt(np.diff(np.concatenate([[0.0], t]))) * z - 0.5 * 0.04 * np.diff(np.concatenate([[0.0], t])), axis=1))
    return spec, perf, np.exp(-0.03 * t)


def test_the_price_is_affine_in_the_coupon_and_the_solved_coupon_hits_the_target():
    from autocall.mc import price_note
    from autocall.product import cashflow_components

    spec, perf, df = synthetic_paths()
    cf = cashflow_components(perf, spec)
    A = float((cf.redemption @ df).mean())
    K = float((cf.coupon_units @ df).mean() / spec.obs_per_year)
    out = price_note(perf, spec, df, antithetic=True, target_price=0.98)
    assert out["coupon"] == pytest.approx((0.98 - A) / K, rel=1e-12)
    assert out["redemption_leg"] == pytest.approx(A, rel=1e-12) and out["coupon_annuity"] == pytest.approx(K, rel=1e-12)
    for c in (0.0, 0.03, 0.09):
        other = price_note(perf, spec.with_(coupon_rate=c), df, antithetic=True)
        assert other["price"] == pytest.approx(A + c * K, rel=1e-12)
    assert A + out["coupon"] * K == pytest.approx(0.98, rel=1e-12)


def test_the_delta_method_influence_is_the_derivative_of_the_solved_coupon():
    from autocall.mc import price_note
    from autocall.product import cashflow_components

    spec, perf, df = synthetic_paths()
    out = price_note(perf, spec, df, antithetic=True, target_price=0.98, return_influence=True)
    psi = out["coupon_influence"]
    cf = cashflow_components(perf, spec)
    a, k = cf.redemption @ df, (cf.coupon_units @ df) / spec.obs_per_year
    u = np.random.default_rng(3).standard_normal(a.size)

    def solved(eps: float) -> float:
        w = 1.0 + eps * u
        return (0.98 - (w * a).sum() / w.sum()) / ((w * k).sum() / w.sum())

    eps = 1e-6
    derivative = (solved(eps) - solved(-eps)) / (2 * eps)
    assert derivative == pytest.approx(float(np.mean(u * psi)), rel=1e-5, abs=1e-12)
    assert float(psi.mean()) == pytest.approx(0.0, abs=1e-12)


def test_irr_solves_its_defining_equation():
    from autocall.backtest.backtest import irr

    t = np.array([1.0, 2.0, 3.0, 4.0, 5.0]) + np.array([0.0, 0.003, 0.0, 0.008, 0.0])
    cf = np.array([0.07, 0.07, 0.0, 0.07, 1.07])
    r = irr(t, cf)
    assert float(np.sum(cf * (1.0 + r) ** (-t))) == pytest.approx(1.0, abs=1e-10)
    assert irr(np.array([2.0]), np.array([1.0])) == 0.0  # par back: exactly zero, not root-finder noise
    assert irr(np.array([1.0, 2.0]), np.array([0.0, 0.0])) == -1.0


def test_parity_regression_recovers_the_discount_factor_and_the_forward():
    from datetime import date

    from autocall.market.curves import parity_regression
    from autocall.market.eurex import OptionChain

    df, fwd, spot, T = 0.9712, 6190.0, 6068.22, 0.6
    strikes = np.arange(5600.0, 6700.0, 50.0)
    rng = np.random.default_rng(5)
    diff = df * (fwd - strikes) + 0.05 * rng.standard_normal(strikes.size)  # settlements are rounded to the tick
    call, put = np.maximum(diff, 0.0) + 40.0, np.maximum(-diff, 0.0) + 40.0  # C - P = diff
    chain = OptionChain(date(2027, 5, 21), T, strikes, call, put, np.ones_like(strikes), np.ones_like(strikes))
    fit = parity_regression(chain, spot)
    assert fit.df == pytest.approx(df, abs=5e-4) and fit.fwd == pytest.approx(fwd, abs=1.0)
    assert fit.se_df > 0 and fit.se_fwd > 0


def test_the_first_order_hedge_ratios_follow_the_formulas_of_the_methodology():
    from autocall.analysis.risk import (
        DIVIDEND_FUTURE_POINT_VALUE,
        FESX_POINT_VALUE,
        OESX_POINT_VALUE,
        bank_exposure,
        dividend_futures_hedge,
        fesx_contracts,
        straddle_hedge,
        straddle_vega_per_vol_point,
    )
    from autocall.market.implied import black76_vega

    assert bank_exposure(0.01, notional=1_000_000.0) == pytest.approx(-10_000.0)  # the bank is short the note

    spot = 6000.0
    assert fesx_contracts(-60_000.0, spot)["contracts"] == pytest.approx(-(-60_000.0 / (0.01 * spot)) / FESX_POINT_VALUE)

    T, sigma, F, DF = 4.0, 0.2, 6300.0, 0.88
    market = SimpleNamespace(spot=spot, fwd=lambda t: F, df=lambda t: DF, surface=SimpleNamespace(implied_vol=lambda k, t: np.full(np.shape(k), sigma)))
    d1 = sigma * np.sqrt(T) / 2.0
    expected = 2.0 * DF * F * np.exp(-0.5 * d1 * d1) / np.sqrt(2.0 * np.pi) * np.sqrt(T) / 100.0
    assert straddle_vega_per_vol_point(market, T)["vega_eur_per_vol_point_per_index_unit"] == pytest.approx(expected, rel=1e-12)
    assert expected == pytest.approx(2.0 * float(black76_vega(F, F, T, sigma, DF)) / 100.0, rel=1e-12)
    hedge = straddle_hedge(25_000.0, market, T)
    assert hedge["index_units"] == pytest.approx(-25_000.0 / expected) and hedge["oesx_contracts"] == pytest.approx(hedge["index_units"] / OESX_POINT_VALUE)

    div = dividend_futures_hedge(-3_000.0, spot, 3.0)
    points = spot * 3.0 * 0.001  # first order: spot * horizon * dq
    assert div["dividend_points_per_10bp"] == pytest.approx(points)
    assert div["contracts_per_year"] == pytest.approx(-(-3_000.0 / points) / DIVIDEND_FUTURE_POINT_VALUE)
    assert div["contracts_strip_total"] == pytest.approx(3.0 * div["contracts_per_year"])
