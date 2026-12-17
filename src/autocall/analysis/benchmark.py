"""Real autocallables from public term sheets, priced on the market record of their own pricing date.

Terms, disclosed estimated values and fees come from `data/reference/public_terms.json`, with the url, sha256
and retrieval date of each document. Entries the payoff of `autocall.product` can express are priced with local vol.

Conventions: amounts per unit of issue price (1.0 = 100%), coupons per annum, times in years from the pricing
date, observations on exact anniversaries with payment on the observation date.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import fields
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from autocall.analysis.config import REFERENCE_MC, TARGET_PRICE
from autocall.analysis.pricer import discount_factors, simulate_perf
from autocall.market import MarketSnapshot
from autocall.mc import price_note
from autocall.product import AutocallSpec, cashflow_components, mc_estimate
from autocall.results import DATA_PROCESSED, ROOT

PUBLIC_TERMS_FILE = ROOT / "data" / "reference" / "public_terms.json"
SCHEMA_VERSION = 1
MODELLED_UNDERLYINGS = ("SX5E",)
MODEL_CURRENCY = "EUR"
STARTING_VALUE_TOLERANCE = 0.005  # index points, two-decimal prints
STATUSES = ("not_retrieved", "starting_value_mismatch", "not_priced", "no_snapshot", "priced")
REQUIRED_FIELDS = (
    "id",
    "issuer",
    "document_type",
    "url",
    "retrieved_on",
    "sha256",
    "sha256_source",
    "pricing_date",
    "currency",
    "underlying",
    "starting_value",
    "issue_price",
    "disclosed_coupon_rate",
    "terms",
    "unsupported_features",
    "disclosed_estimated_value",
    "fees",
    "entry_costs",
)
SPEC_FIELDS = tuple(f.name for f in fields(AutocallSpec))
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def load_public_terms(path: Path = PUBLIC_TERMS_FILE) -> dict:
    """The provenance store, checked for schema version, unique ids and required fields."""
    store = json.loads(Path(path).read_text())
    if store.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema_version {store.get('schema_version')!r}, expected {SCHEMA_VERSION}")
    entries = store.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: no entries")
    ids = [e.get("id") for e in entries]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate entry ids")
    for e in entries:
        missing = [k for k in REQUIRED_FIELDS if k not in e]
        if missing:
            raise ValueError(f"{path}: entry {e.get('id')!r} lacks {missing}")
        unknown = sorted(set(e["terms"]) - set(SPEC_FIELDS)) if isinstance(e["terms"], dict) else ["terms is not a mapping"]
        if unknown:
            raise ValueError(f"{path}: entry {e['id']!r} has terms that are not AutocallSpec fields: {unknown}")
    return store


def retrieval_problems(entry: dict) -> list[str]:
    """Why an entry's provenance is incomplete (url, 64-hex sha256 and ISO retrieval date are required)."""
    out = []
    url = entry.get("url")
    if not isinstance(url, str) or not url.startswith("https://"):
        out.append("no https url")
    sha = entry.get("sha256")
    if not isinstance(sha, str) or not _SHA256.match(sha):
        out.append("no sha256 of the document bytes")
    try:
        date.fromisoformat(str(entry.get("retrieved_on")))
    except ValueError:
        out.append("no ISO retrieval date")
    return out


def spec_from_terms(terms: dict) -> AutocallSpec:
    """AutocallSpec of an entry's `terms`; missing fields keep the AutocallSpec defaults."""
    unknown = sorted(set(terms) - set(SPEC_FIELDS))
    if unknown:
        raise ValueError(f"terms that are not AutocallSpec fields: {unknown}")
    return AutocallSpec(**terms)


def starting_value_check(entry: dict, closes: pd.Series, record_spot: float | None = None, tolerance: float = STARTING_VALUE_TOLERANCE) -> dict:
    """Printed starting value against the close of the pricing date (and the spot of the pricing-date record).

    `status`: "match", "mismatch" (fails the entry), "not_disclosed", "no_history" (other underlying, or no
    close on that date). `closes` must already be cut at the valuation date.
    """
    sv = entry.get("starting_value")
    out = {"document_value": sv, "history_close": None, "record_spot": record_spot, "tolerance_index_points": tolerance}
    if sv is None:
        return {**out, "status": "not_disclosed", "reason": entry.get("starting_value_note") or "the document prints no starting value"}
    if entry.get("underlying") not in MODELLED_UNDERLYINGS:
        return {**out, "status": "no_history", "reason": f"underlying {entry.get('underlying')}: this repository holds no history of it"}
    day = pd.Timestamp(entry["pricing_date"])
    if day not in closes.index:
        return {**out, "status": "no_history", "reason": f"no SX5E close on {day.date()} in the history (cut at the valuation date)"}
    close = float(closes.loc[day])
    out["history_close"] = close
    out["difference_to_history_close"] = float(sv) - close
    bad = abs(float(sv) - close) > tolerance
    if record_spot is not None:
        out["difference_to_record_spot"] = float(sv) - float(record_spot)
        bad = bad or abs(float(sv) - float(record_spot)) > tolerance
    if bad:
        return {**out, "status": "mismatch", "reason": f"printed starting value {sv} differs from the close of the pricing date by more than {tolerance} index points"}
    return {**out, "status": "match", "reason": None}


def like_for_like_flags(entry: dict) -> list[dict]:
    """What makes a model value not comparable with the issuer's disclosed value, one item each."""
    flags = []
    cur = entry.get("currency")
    flags.append(
        {
            "item": "currency_quanto",
            "like_for_like": cur == MODEL_CURRENCY,
            "detail": (
                f"{cur}-denominated note paying on the EUR level of the index (a quanto): the model prices in EUR, on the EUR parity-implied curve, "
                "with no quanto drift (correlation of the index with EUR/USD) and no USD discounting"
                if cur != MODEL_CURRENCY
                else "EUR note on a EUR index: same currency as the model"
            ),
        }
    )
    flags.append(
        {
            "item": "issuer_internal_funding",
            "like_for_like": False,
            "detail": "the issuer's estimated value discounts the debt component at its internal funding rate (disclosed: "
            + (entry.get("issuer_funding_disclosure") or "not described in the document")
            + "); the model discounts at the parity-implied EUR curve with no issuer spread",
        }
    )
    flags.append(
        {
            "item": "model",
            "like_for_like": False,
            "detail": "issuer's internal pricing models (not disclosed) against this repository's local volatility calibrated to the Eurex OESX settlements of the pricing date",
        }
    )
    printed = entry.get("terms_as_printed") or {}
    flags.append(
        {
            "item": "schedule",
            "like_for_like": False,
            "detail": "the model observes on exact anniversaries of the pricing date and pays on the observation date; printed: "
            + "; ".join(f"{k} {v}" for k, v in printed.items() if k in ("observation_dates", "maturity_date", "call_settlement", "settlement"))
            if printed
            else "the model observes on exact anniversaries of the pricing date and pays on the observation date",
        }
    )
    return flags


def entry_status(entry: dict, sv_check: dict, record: MarketSnapshot | None, record_reason: str | None) -> tuple[str, str | None]:
    """(status, reason) of an entry, tested in the order of `STATUSES`."""
    problems = retrieval_problems(entry)
    if problems:
        return "not_retrieved", "; ".join(problems)
    if sv_check["status"] == "mismatch":
        return "starting_value_mismatch", sv_check["reason"]
    reasons = list(entry.get("unsupported_features") or [])
    if entry.get("underlying") not in MODELLED_UNDERLYINGS and not any(entry.get("underlying", "") in r for r in reasons):
        reasons.append(f"underlying {entry.get('underlying')} is not modelled")
    if reasons:
        return "not_priced", "unsupported: " + " | ".join(reasons)
    if record is None:
        return "no_snapshot", record_reason
    return "priced", None


def _est(value: float, stderr: float) -> dict:
    return {"value": float(value), "stderr": float(stderr)}


def expected_life(perf: np.ndarray, spec: AutocallSpec, antithetic: bool) -> dict:
    end = cashflow_components(perf, spec).end_obs
    return _est(*mc_estimate(spec.obs_times()[end], antithetic))


def price_on_record(spec: AutocallSpec, market: MarketSnapshot, disclosed_coupon: float, disclosed_value: float | None, mc: dict = REFERENCE_MC) -> dict:
    """Model value at the disclosed coupon and coupon for the disclosed value, on common paths.

    Discounted on the parity-implied curve of the record, no funding spread. `disclosed_value` None gives no solved coupon.
    """
    perf = simulate_perf(market, spec, "local_vol", mc=mc)
    df = discount_factors(market, spec)
    anti = bool(mc["antithetic"])
    at = price_note(perf, spec.with_(coupon_rate=disclosed_coupon), df, antithetic=anti, target_price=disclosed_value)
    out = {
        "value_at_disclosed_coupon": _est(at["price"], at["stderr"]),
        "coupon_annuity": _est(at["coupon_annuity"], at["coupon_annuity_stderr"]),
        "redemption_leg": _est(at["redemption_leg"], at["redemption_leg_stderr"]),
        "end_probability": at["end_probability"],
        "expected_life_years": expected_life(perf, spec, anti),
        "p_capital_loss": _est(*mc_estimate((cashflow_components(perf, spec).redemption.sum(axis=1) < 1.0).astype(float), anti)),
        "coupon_for_disclosed_value": None,
        "coupon_gap_disclosed_minus_model_bp": None,
        "value_gap_model_minus_disclosed_points": None,
        "model_implied_margin_to_issue_price": _est(1.0 - at["price"], at["stderr"]),
        "discount_curve": "parity-implied EUR curve of the pricing-date record, no issuer funding spread",
        "market_record": {"valuation_date": market.valuation_date.isoformat(), "kind": "compact" if market.is_compact else "full", "fingerprint": market.fingerprint(), "spot": float(market.spot)},
    }
    if disclosed_value is not None:
        out["coupon_for_disclosed_value"] = _est(at["coupon"], at["coupon_stderr"])
        out["coupon_gap_disclosed_minus_model_bp"] = _est(1e4 * (disclosed_coupon - at["coupon"]), 1e4 * at["coupon_stderr"])
        out["value_gap_model_minus_disclosed_points"] = _est(100.0 * (at["price"] - disclosed_value), 100.0 * at["stderr"])
    return out


def margin_per_year(margin: float, life_years: float) -> float:
    """Margin spread over the expected life, straight-line."""
    if not (life_years > 0.0 and math.isfinite(life_years)):
        raise ValueError("expected life must be positive")
    return margin / life_years


def fee_row(entry: dict, model: dict | None) -> dict:
    """Implied margin from the disclosed estimated value, and per year of the model's expected life (priced entries)."""
    ev = entry.get("disclosed_estimated_value")
    issue = float(entry.get("issue_price") or 1.0)
    fees = entry.get("fees") or {}
    itemised = [fees[k] for k in ("underwriting_discount", "hedging_related_charge") if isinstance(fees.get(k), (int, float))]
    margin = None if ev is None else round(issue - float(ev), 12)  # hand-entered decimals: no float noise
    row = {
        "id": entry["id"],
        "issuer": entry["issuer"],
        "currency": entry["currency"],
        "issue_price": issue,
        "disclosed_estimated_value": ev,
        "implied_margin_disclosed": margin,
        "itemised_fees": (round(sum(itemised), 12) if itemised else None),
        "underwriting_discount": fees.get("underwriting_discount"),
        "hedging_related_charge": fees.get("hedging_related_charge"),
        "distribution_fee_max": fees.get("distribution_fee_max"),
        "distribution_fee_per_year_as_printed": fees.get("distribution_fee_per_year_as_printed"),
        "margin_not_itemised": round(margin - sum(itemised), 12) if (margin is not None and itemised) else None,
        "entry_costs": entry.get("entry_costs"),
        "model_expected_life_years": None,
        "implied_margin_per_year_of_expected_life": None,
        "model_implied_margin": None,
        "source": "disclosed in the document (data/reference/public_terms.json); the per-year figure divides by this model's expected life",
    }
    if model is not None:
        life = model["expected_life_years"]
        row["model_expected_life_years"] = life
        row["model_implied_margin"] = model["model_implied_margin_to_issue_price"]
        if margin is not None:
            per_year = margin_per_year(margin, life["value"])
            row["implied_margin_per_year_of_expected_life"] = _est(per_year, per_year * life["stderr"] / life["value"])
    return row


def reference_margin(market: MarketSnapshot, spec: AutocallSpec, mc: dict = REFERENCE_MC, target: float = TARGET_PRICE) -> dict:
    """Reference note: margin 1 - target at par, its expected life and the margin per year."""
    perf = simulate_perf(market, spec, "local_vol", mc=mc)
    life = expected_life(perf, spec, bool(mc["antithetic"]))
    margin = round(1.0 - target, 12)
    per_year = margin_per_year(margin, life["value"])
    return {
        "valuation_date": market.valuation_date.isoformat(),
        "target_price": target,
        "implied_margin": margin,
        "expected_life_years": life,
        "margin_per_year_of_expected_life": _est(per_year, per_year * life["stderr"] / life["value"]),
        "source": "autocall.analysis.config.TARGET_PRICE (a design choice of the reference product, not a market quote) and the expected life of the reference note on this run's paths",
    }


def finding(entry: dict, model: dict | None, flags: list[dict]) -> str | None:
    """One sentence with the measured gap and the items that are not like for like; None when nothing was priced."""
    if model is None or model.get("coupon_for_disclosed_value") is None:
        return None
    gap = model["coupon_gap_disclosed_minus_model_bp"]
    vg = model["value_gap_model_minus_disclosed_points"]
    items = ", ".join(f["item"] for f in flags if not f["like_for_like"])
    return (
        f"disclosed coupon {100 * entry['disclosed_coupon_rate']:.2f}% per year against {100 * model['coupon_for_disclosed_value']['value']:.2f}% "
        f"(SE {model['coupon_for_disclosed_value']['stderr'] * 1e4:.1f} bp) for the disclosed value in this model, a gap of {gap['value']:+.0f} bp; "
        f"model value at the disclosed coupon {100 * model['value_at_disclosed_coupon']['value']:.2f}% against {100 * entry['disclosed_estimated_value']:.2f}% disclosed "
        f"({vg['value']:+.2f} points). A finding, not a validation: not like for like on {items}."
    )


RecordLoader = Callable[[str], MarketSnapshot]


def recording_loader(load_record: RecordLoader) -> tuple[RecordLoader, list[str]]:
    """`load_record` wrapped to list every pricing date it is asked for."""
    asked: list[str] = []

    def load(day: str) -> MarketSnapshot:
        asked.append(str(day))
        return load_record(day)

    return load, asked


def input_files(valuation_date, record_dates, processed: Path = DATA_PROCESSED, terms: Path = PUBLIC_TERMS_FILE) -> list[Path]:
    """Files read by the benchmark run: terms store, market pointer, record of the valuation date, SX5E closes and the pricing-date records."""
    from autocall.market.snapshot import LATEST_POINTER_NAME, processed_path

    p = Path(processed)
    records = [processed_path(d, p) for d in dict.fromkeys(record_dates)]
    return [Path(terms), p / LATEST_POINTER_NAME, processed_path(valuation_date, p), p / "sx5e_history.csv", *records]


def run_benchmark(
    store: dict,
    closes: pd.Series,
    load_record: RecordLoader,
    valuation_date: date,
    mc: dict = REFERENCE_MC,
    log: Callable[[str], None] = lambda s: None,
) -> dict:
    """Check and price every entry of the provenance store.

    `closes` is cut at `valuation_date`. `load_record(iso_date)` returns the market record of that date or raises
    FileNotFoundError / ValueError. A pricing date after `valuation_date` is never loaded.
    """
    vd = pd.Timestamp(valuation_date)
    closes = closes[closes.index <= vd]
    entries, fee_rows = [], []
    for e in store["entries"]:
        record, record_reason = None, None
        pricing_day = date.fromisoformat(e["pricing_date"])
        if pricing_day > valuation_date:
            record_reason = f"pricing date {pricing_day} is after the valuation date {valuation_date}: not loaded"
        elif e.get("underlying") in MODELLED_UNDERLYINGS:
            try:
                record = load_record(e["pricing_date"])
            except (FileNotFoundError, ValueError) as exc:
                message = str(exc).replace(f"{ROOT}/", "")  # no local absolute path in the metrics
                record_reason = f"no processed market record of {e['pricing_date']} ({type(exc).__name__}: {message}); the Eurex API keeps 21 business days, so a date outside the archive cannot be calibrated"
        else:
            record_reason = f"underlying {e.get('underlying')} has no market record in this repository"
        sv = starting_value_check(e, closes, None if record is None else float(record.spot))
        status, reason = entry_status(e, sv, record, record_reason)
        flags = like_for_like_flags(e)
        model = None
        if status == "priced":
            log(f"pricing {e['id']} on the record of {e['pricing_date']}")
            model = price_on_record(spec_from_terms(e["terms"]), record, float(e["disclosed_coupon_rate"]), e.get("disclosed_estimated_value"), mc)
        entries.append(
            {
                "id": e["id"],
                "issuer": e["issuer"],
                "document_type": e["document_type"],
                "url": e["url"],
                "sha256": e["sha256"],
                "sha256_source": e["sha256_source"],
                "retrieved_on": e["retrieved_on"],
                "pricing_date": e["pricing_date"],
                "currency": e["currency"],
                "underlying": e["underlying"],
                "status": status,
                "status_reason": reason,
                "starting_value_check": sv,
                "snapshot": {
                    "available": record is not None,
                    "reason": record_reason,
                    "kind": None if record is None else ("compact" if record.is_compact else "full"),
                },
                "terms": e["terms"],
                "unsupported_features": e["unsupported_features"],
                "disclosed": {
                    "coupon_rate": e["disclosed_coupon_rate"],
                    "coupon_text": e.get("disclosed_coupon_text"),
                    "estimated_value": e["disclosed_estimated_value"],
                    "fees": e["fees"],
                    "entry_costs": e["entry_costs"],
                },
                "model": model,
                "like_for_like": {"is_like_for_like": all(f["like_for_like"] for f in flags), "flags": flags},
                "finding": finding(e, model, flags),
            }
        )
        fee_rows.append(fee_row(e, model))
    counts = {s: sum(1 for x in entries if x["status"] == s) for s in STATUSES}
    return {
        "valuation_date": valuation_date.isoformat(),
        "entries": entries,
        "status_counts": counts,
        "fees": {"rows": fee_rows},
        "settings": {
            "mc": {k: mc[k] for k in ("n_paths", "steps_per_year", "seed", "antithetic")},
            "model": "local_vol",
            "starting_value_tolerance_index_points": STARTING_VALUE_TOLERANCE,
            "modelled_underlyings": list(MODELLED_UNDERLYINGS),
            "model_currency": MODEL_CURRENCY,
            "statuses": list(STATUSES),
        },
    }
