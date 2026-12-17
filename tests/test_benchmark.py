"""Public term-sheet benchmark (data/reference/public_terms.json, autocall.analysis.benchmark).

Status logic runs on synthetic stores and a fake record loader, without Monte Carlo; the pricing and saved-file tests check
consistency only, so they hold on any date.
"""

import copy
import json
import re
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from autocall.analysis import benchmark as B
from autocall.market.snapshot import load_record
from autocall.mc import price_note
from autocall.product import cashflow_components
from autocall.results import METRICS, ROOT

VD = date(2026, 10, 23)
SMALL_MC = {"n_paths": 20_000, "steps_per_year": 52, "seed": 7, "antithetic": True}
SHA = re.compile(r"^[0-9a-f]{64}$")
NO_CLOSES = pd.Series(dtype=float, index=pd.DatetimeIndex([]))


@pytest.fixture(scope="module")
def store() -> dict:
    return B.load_public_terms()


def entry_of(store: dict, prefix: str) -> dict:
    return copy.deepcopy(next(e for e in store["entries"] if e["id"].startswith(prefix)))


def closes_with(entry: dict, after: dict | None = None) -> pd.Series:
    """A close equal to the entry's starting value on its pricing date, plus optional later rows."""
    rows = {pd.Timestamp(entry["pricing_date"]): float(entry["starting_value"])}
    rows.update({pd.Timestamp(k): v for k, v in (after or {}).items()})
    return pd.Series(rows).sort_index()


class Loader:
    """Fake record loader: records the dates asked for, returns a stub record or raises."""

    def __init__(self, spot: float | None = None, exc: Exception | None = None):
        self.calls: list[str] = []
        self.spot, self.exc = spot, exc

    def __call__(self, iso: str):
        self.calls.append(iso)
        if self.exc is not None:
            raise self.exc
        return SimpleNamespace(spot=self.spot, is_compact=True)


def run_one(entry: dict, closes: pd.Series, loader) -> dict:
    out = B.run_benchmark({"schema_version": 1, "entries": [entry]}, closes, loader, VD, SMALL_MC)
    assert sum(out["status_counts"].values()) == 1
    return out["entries"][0]


# provenance store


def test_every_store_entry_has_url_sha256_and_retrieval_date(store):
    assert store["schema_version"] == B.SCHEMA_VERSION and len(store["entries"]) >= 2
    for e in store["entries"]:
        assert B.retrieval_problems(e) == [], e["id"]
        assert e["url"].startswith("https://") and SHA.match(e["sha256"]) and date.fromisoformat(e["retrieved_on"])
        assert e["sha256_source"] and e.get("local_copy") is None  # documents are not kept in the repository
        assert isinstance(e["unsupported_features"], list)
        B.spec_from_terms(e["terms"])
        assert 0.0 < e["disclosed_coupon_rate"] < 1.0 and e["issue_price"] == 1.0
        if e["disclosed_estimated_value"] is not None:
            assert 0.0 < e["disclosed_estimated_value"] <= e["issue_price"]


def test_the_store_loader_rejects_a_bad_store(tmp_path, store):
    bad = copy.deepcopy(store)
    bad["entries"][0]["terms"]["knock_in"] = 0.6
    path = tmp_path / "terms.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="not AutocallSpec fields"):
        B.load_public_terms(path)
    bad = copy.deepcopy(store)
    del bad["entries"][1]["sha256"]
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="lacks"):
        B.load_public_terms(path)


def test_the_bmo_terms_reproduce_the_call_and_maturity_amounts_of_the_document(store):
    e = entry_of(store, "bmo_")
    spec = B.spec_from_terms(e["terms"])
    c = e["disclosed_coupon_rate"]
    paths = np.array([[1.02, 1.0, 1.0], [0.95, 1.01, 1.0], [0.9, 0.97, 1.0], [0.9, 0.97, 0.5], [0.9, 0.97, 0.999]])
    cf = cashflow_components(paths, spec).cashflows(spec, c)
    received = cf.sum(axis=1)
    assert received[:3] == pytest.approx([1.0 + c, 1.0 + 2 * c, 1.0 + 3 * c], abs=1e-15)  # $11.317, $12.634, $13.951 per $10
    assert received[3] == 0.5 and received[4] == pytest.approx(0.999, abs=1e-15)  # 1-to-1 below the starting value, no coupon
    assert [int(np.flatnonzero(r)[-1]) for r in cf] == [0, 1, 2, 2, 2]


# statuses


def test_an_entry_without_sha256_or_https_url_is_not_retrieved_and_gets_no_number(store):
    for change in ({"sha256": None}, {"sha256": "abc"}, {"url": "http://example.org/doc.pdf"}, {"retrieved_on": "yesterday"}):
        e = {**entry_of(store, "bmo_"), **change}
        loader = Loader(spot=e["starting_value"])
        out = run_one(e, closes_with(e), loader)
        assert out["status"] == "not_retrieved" and out["model"] is None and out["finding"] is None, change


def test_a_starting_value_mismatch_fails_the_entry(store):
    e = entry_of(store, "bmo_")
    good = closes_with(e)
    e["starting_value"] = e["starting_value"] + 1.0
    out = run_one(e, good, Loader(spot=float(good.iloc[0])))
    assert out["status"] == "starting_value_mismatch" and out["model"] is None and out["finding"] is None
    assert out["starting_value_check"]["difference_to_history_close"] == pytest.approx(1.0)
    # a record spot that differs fails the entry too, even when the history close matches
    e = entry_of(store, "bmo_")
    out = run_one(e, closes_with(e), Loader(spot=e["starting_value"] - 0.5))
    assert out["status"] == "starting_value_mismatch" and out["model"] is None
    ok = B.starting_value_check(e, closes_with(e), e["starting_value"] + 0.004)
    assert ok["status"] == "match"


def test_unsupported_features_or_another_underlying_give_not_priced_without_a_number(store):
    e = entry_of(store, "bmo_")
    e["unsupported_features"] = ["buffered downside"]
    out = run_one(e, closes_with(e), Loader(spot=e["starting_value"]))
    assert out["status"] == "not_priced" and "buffered downside" in out["status_reason"] and out["model"] is None
    cic = entry_of(store, "cic_")
    loader = Loader(spot=1.0)
    out = run_one(cic, NO_CLOSES, loader)
    assert out["status"] == "not_priced" and out["model"] is None and loader.calls == []  # no record of another underlying is loaded
    for e in store["entries"]:
        if e["unsupported_features"]:
            assert run_one(copy.deepcopy(e), closes_with(e) if e["starting_value"] else NO_CLOSES, Loader(spot=e["starting_value"] or 1.0))["status"] == "not_priced"


def test_no_record_of_the_pricing_date_gives_no_snapshot_without_a_number(store):
    e = entry_of(store, "cibc_")
    out = run_one(e, closes_with(e), Loader(exc=FileNotFoundError(f"no processed record: {ROOT}/data/processed/market_20260813.json")))
    assert out["status"] == "no_snapshot" and out["model"] is None and "21 business days" in out["status_reason"]
    assert str(ROOT) not in out["status_reason"] and "data/processed/market_20260813.json" in out["status_reason"]  # no local absolute path
    fee = B.fee_row(e, None)
    assert fee["implied_margin_per_year_of_expected_life"] is None and fee["implied_margin_disclosed"] == round(1.0 - e["disclosed_estimated_value"], 12)


def test_a_pricing_date_after_the_valuation_date_is_never_loaded_and_later_closes_are_ignored(store):
    e = entry_of(store, "bmo_")
    e["pricing_date"] = "2026-10-26"
    loader = Loader(spot=e["starting_value"])
    out = run_one(e, closes_with(e), loader)
    assert loader.calls == [] and out["status"] == "no_snapshot" and "after the valuation date" in out["snapshot"]["reason"]
    assert out["starting_value_check"]["status"] == "no_history"




def test_fee_row_margins_and_margin_per_year_of_expected_life(store):
    e = entry_of(store, "bmo_")
    model = {"expected_life_years": {"value": 2.0, "stderr": 0.01}, "model_implied_margin_to_issue_price": {"value": 0.01, "stderr": 0.001}}
    row = B.fee_row(e, model)
    margin = round(1.0 - e["disclosed_estimated_value"], 12)
    itemised = e["fees"]["underwriting_discount"] + e["fees"]["hedging_related_charge"]
    assert row["implied_margin_disclosed"] == margin and row["itemised_fees"] == round(itemised, 12)
    assert row["margin_not_itemised"] == round(margin - itemised, 12)
    assert row["implied_margin_per_year_of_expected_life"]["value"] == pytest.approx(margin / 2.0, abs=1e-15)
    assert row["implied_margin_per_year_of_expected_life"]["stderr"] == pytest.approx(margin / 2.0 * 0.005, abs=1e-15)
    with pytest.raises(ValueError):
        B.margin_per_year(0.02, 0.0)




@pytest.mark.parametrize("prefix", ["bmo_", "barclays_"])
def test_priced_on_the_record_of_its_own_pricing_date_with_standard_errors(store, prefix):
    e = entry_of(store, prefix)
    try:
        record = load_record(e["pricing_date"])
    except (FileNotFoundError, ValueError) as exc:
        pytest.skip(f"no processed record of {e['pricing_date']}: {exc}")
    if abs(float(record.spot) - e["starting_value"]) > B.STARTING_VALUE_TOLERANCE:
        pytest.fail(f"record spot {record.spot} differs from the printed starting value {e['starting_value']}")
    out = run_one(e, closes_with(e), lambda iso: load_record(iso))
    assert out["status"] == "priced" and out["snapshot"]["available"]
    m = out["model"]
    assert m["market_record"]["valuation_date"] == e["pricing_date"] and m["market_record"]["fingerprint"] == record.fingerprint()
    for key in ("value_at_disclosed_coupon", "coupon_for_disclosed_value", "coupon_gap_disclosed_minus_model_bp", "value_gap_model_minus_disclosed_points", "expected_life_years", "p_capital_loss"):
        assert m[key]["stderr"] > 0.0, key
    assert sum(m["end_probability"]) == pytest.approx(1.0, abs=1e-12)
    # same paths: the note at the solved coupon is worth the disclosed estimated value exactly
    spec = B.spec_from_terms(e["terms"])
    perf = B.simulate_perf(record, spec, "local_vol", mc=SMALL_MC)
    df = B.discount_factors(record, spec)
    again = price_note(perf, spec.with_(coupon_rate=m["coupon_for_disclosed_value"]["value"]), df, antithetic=True)
    assert again["price"] == pytest.approx(e["disclosed_estimated_value"], abs=1e-12)
    assert m["coupon_gap_disclosed_minus_model_bp"]["value"] == pytest.approx(1e4 * (e["disclosed_coupon_rate"] - m["coupon_for_disclosed_value"]["value"]), abs=1e-9)
    flags = {f["item"]: f["like_for_like"] for f in out["like_for_like"]["flags"]}
    assert flags == {"currency_quanto": False, "issuer_internal_funding": False, "model": False, "schedule": False}
    assert out["like_for_like"]["is_like_for_like"] is False and "not a validation" in out["finding"]


# saved file


@pytest.fixture(scope="module")
def saved() -> dict:
    path = METRICS / "benchmark.json"
    if not path.exists():
        pytest.skip("results/metrics/benchmark.json not generated (run scripts/run_benchmark_terms.py)")
    return json.loads(path.read_text())


def test_the_provenance_lists_the_store_and_every_market_record_asked_for(tmp_path):
    seen = []
    loader, asked = B.recording_loader(lambda d: seen.append(d) or "record")
    assert loader("2026-10-01") == "record" and loader("2026-10-02") == "record" and asked == seen == ["2026-10-01", "2026-10-02"]
    files = B.input_files(date(2026, 10, 23), ["2026-10-01", "2026-10-01"], tmp_path, tmp_path / "public_terms.json")
    assert [p.name for p in files] == ["public_terms.json", "market_latest.json", "market_20261023.json", "sx5e_history.csv", "market_20261001.json"]
    assert B.input_files(date(2026, 10, 23), [])[0] == B.PUBLIC_TERMS_FILE


def test_saved_benchmark_entries_are_consistent_with_their_status(saved):
    m = saved
    assert str(ROOT) not in (METRICS / "benchmark.json").read_text()  # no local absolute path in a shared metrics file
    vd = date.fromisoformat(m["valuation_date"])
    assert m["generated_by"] == "scripts/run_benchmark_terms.py" and m["assumptions"] and m["settings"]["mc"]
    assert sum(m["status_counts"].values()) == len(m["entries"]) == m["store"]["n_entries"]
    for e in m["entries"]:
        assert e["url"].startswith("https://") and SHA.match(e["sha256"]) and date.fromisoformat(e["retrieved_on"]), e["id"]
        assert e["status"] in B.STATUSES and e["like_for_like"]["flags"]
        if e["status"] == "priced":
            mod = e["model"]
            assert mod["market_record"]["valuation_date"] == e["pricing_date"] and date.fromisoformat(e["pricing_date"]) <= vd
            assert e["starting_value_check"]["status"] == "match"
            assert mod["value_at_disclosed_coupon"]["stderr"] > 0.0 and mod["coupon_for_disclosed_value"]["stderr"] > 0.0
            assert e["finding"] and "not a validation" in e["finding"]
        else:
            assert e["model"] is None and e["finding"] is None and e["status_reason"]
    for prefix in ("bmo_", "barclays_"):
        e = next(x for x in m["entries"] if x["id"].startswith(prefix))
        assert e["status"] in ("priced", "no_snapshot"), e["status"]  # priced while the record of its pricing date is kept
    for r in m["fees"]["rows"]:
        if r["disclosed_estimated_value"] is not None:
            assert r["implied_margin_disclosed"] == round(r["issue_price"] - r["disclosed_estimated_value"], 12)
    ref = m["reference"]
    assert ref["implied_margin"] == round(1.0 - ref["target_price"], 12) and ref["margin_per_year_of_expected_life"]["stderr"] > 0.0
