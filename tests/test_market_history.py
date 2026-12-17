"""Market history (autocall.analysis.market_history, scripts/run_market_history.py).

The unit tests price the two snapshots committed under data/processed (2026-10-22 and 2026-10-23) and variants of them
on a small grid (20k antithetic paths, 52 steps a year). The real history (400k paths, 252 steps) is checked against the
committed metrics files at the end.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from conftest import assert_json_close

from autocall.analysis import market_history as mh
from autocall.analysis.config import BASE_SPEC, REFERENCE_MC
from autocall.analysis.pricer import PricingSettings, solve_coupon
from autocall.market.snapshot import CALIBRATION_KEYS, MarketSnapshot, load_market, processed_path
from autocall.results import METRICS, ROOT

SCRIPTS = str(ROOT / "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

SMALL_MC = {**REFERENCE_MC, "n_paths": 20_000, "steps_per_year": 52}
D1, D2, D3 = date(2026, 10, 22), date(2026, 10, 23), date(2026, 10, 26)
HAVE_MARKET = all((ROOT / "data" / "processed" / f"market_{d:%Y%m%d}.json").exists() for d in (D1, D2))
pytestmark = pytest.mark.skipif(not HAVE_MARKET, reason="data/processed/market_20261022.json and market_20261023.json are required")


@pytest.fixture(scope="module")
def full_snaps() -> dict[date, MarketSnapshot]:
    return {d: load_market(d) for d in (D1, D2)}


def calibration_block(snap: MarketSnapshot, spot_source: str = "sx5e_history") -> dict:
    block = {k: None for k in CALIBRATION_KEYS}
    block.update(
        source="test", spot_source=spot_source, final_model="svi_theta", n_quotes=snap.quotes.n if snap.quotes else 0, n_expiries=len(snap.parity),
        rmse_vol_points_unweighted=0.1234, rmse_vol_points_weighted=0.1, max_abs_error_vol_points=0.5, arbitrage_passed=True,
    )
    return block


def write_records(tmp: Path, snaps: dict[date, MarketSnapshot], compact: tuple[date, ...] = ()) -> Path:
    """Processed folder with one record per snapshot; those named in `compact` as compact records."""
    tmp.mkdir(parents=True, exist_ok=True)
    for d, snap in snaps.items():
        if d in compact:
            replace(snap, calibration=snap.calibration or calibration_block(snap)).to_json(processed_path(d, tmp), compact=True)
        else:
            snap.to_json(processed_path(d, tmp))
    return tmp


def no_raw(tmp_path: Path) -> Path:
    return tmp_path / "no_raw_archive"


def history(tmp_path: Path, snaps: dict[date, MarketSnapshot], **kw) -> dict:
    processed = write_records(tmp_path / "processed", snaps, kw.pop("compact", ()))
    return mh.build_history(processed_dir=processed, archive=kw.pop("archive", no_raw(tmp_path)), mc=SMALL_MC, **kw)


def bumped_record(snap: MarketSnapshot, d: date, rate_shift: float = 0.002) -> MarketSnapshot:
    """A third date: the 2026-10-23 market with the rate curve shifted (a different, valid record)."""
    return replace(snap.bumped(rate_shift=rate_shift), valuation_date=d)


# rows
def test_rows_hold_the_documented_fields_and_the_pricer_coupon_bit_for_bit(tmp_path, full_snaps):
    res = history(tmp_path, full_snaps)
    assert [r["valuation_date"] for r in res["rows"]] == ["2026-10-22", "2026-10-23"] and res["valuation_date"] == "2026-10-23"
    assert tuple(res["rows"][0]) == mh.ROW_KEYS
    for row, d in zip(res["rows"], (D1, D2)):
        c, se = solve_coupon(full_snaps[d], BASE_SPEC, PricingSettings("local_vol"), SMALL_MC)
        assert row["coupon_solved"] == c and row["coupon_solved_stderr"] == se > 0.0
        assert row["spot"] == full_snaps[d].spot and row["zero_rate_5y"] > 0.0 and 0.05 < row["atm_fwd_vol_5y"] < 0.5
        assert row["skew_90_110_1y"] > 0.0  # puts richer than calls: the equity skew
    assert res["rows"][1]["spot_source"] in ("eurex_overview", "sx5e_history", None)


def test_market_fields_equal_the_calibration_metrics_of_the_published_date(full_snaps):
    path = METRICS / "calibration.json"
    if not path.exists() or json.loads(path.read_text())["valuation_date"] != D2.isoformat():
        pytest.skip("results/metrics/calibration.json does not describe 2026-10-23")
    cal = json.loads(path.read_text())
    f = mh.market_fields(full_snaps[D2])
    from autocall.market.snapshot import fit_rmse_vol_points

    recomputed = {
        "spot": f["spot"],
        "atm_fwd_vol_1y": f["atm_fwd_vol_1y"],
        "atm_fwd_vol_5y": f["atm_fwd_vol_5y"],
        "skew_90_110_1y": f["skew_90_110_1y"],
        "skew_90_110_5y": f["skew_90_110_5y"],
        "zero_rate_5y": f["zero_rate_5y"],
        "div_yield_5y": f["div_yield_5y"],
        "fit_rmse": fit_rmse_vol_points(full_snaps[D2]),
    }
    published = {
        "spot": cal["spot"],
        "atm_fwd_vol_1y": cal["atm_fwd_vol_by_year"]["1y"],
        "atm_fwd_vol_5y": cal["atm_fwd_vol_by_year"]["5y"],
        "skew_90_110_1y": cal["skew_90_110_vol_points"]["1y"],
        "skew_90_110_5y": cal["skew_90_110_vol_points"]["5y"],
        "zero_rate_5y": cal["zero_rate_by_year"]["5y"],
        "div_yield_5y": cal["div_yield_by_year"]["5y"],
        "fit_rmse": cal["fit"]["final_rmse_vol_points_unweighted"],
    }
    assert_json_close(recomputed, published)  # equal up to the rounding of another machine


def test_diagnostics_come_from_the_record_then_the_metrics_then_the_raw_folder(tmp_path, full_snaps):
    rec = mh.Record(D2, "full", full_snaps[D2], full_snaps[D2].fingerprint())
    metrics = {"valuation_date": "2026-10-23", "spot_source": "eurex_overview"}
    diag, source = mh.diagnostics(rec, metrics, no_raw(tmp_path))
    assert source == "metrics" and diag["spot_source"] == "eurex_overview" and diag["calibration_rmse_vol_points"] > 0.0
    wrong_date = {**metrics, "valuation_date": "2026-10-22"}
    diag, source = mh.diagnostics(rec, wrong_date, no_raw(tmp_path))
    assert source == "quotes" and diag["spot_source"] is None  # nothing says how the spot was obtained: null
    compact = mh.Record(D2, "compact", replace(full_snaps[D2], quotes=None, calibration=calibration_block(full_snaps[D2], "eurex_overview")), "x")
    diag, source = mh.diagnostics(compact, None, no_raw(tmp_path))
    assert source == "record" and diag == {"spot_source": "eurex_overview", "calibration_rmse_vol_points": 0.1234}


def test_a_compact_record_gives_the_same_row_and_fingerprint_as_the_full_snapshot(tmp_path, full_snaps):
    full = history(tmp_path / "a", full_snaps)
    compact = history(tmp_path / "b", full_snaps, compact=(D1, D2))
    assert [r["valuation_date"] for r in compact["rows"]] == [r["valuation_date"] for r in full["rows"]]
    for a, b in zip(full["rows"], compact["rows"]):
        for k in ("spot", "atm_fwd_vol_1y", "atm_fwd_vol_5y", "skew_90_110_1y", "skew_90_110_5y", "zero_rate_5y", "div_yield_5y", "coupon_solved", "coupon_solved_stderr"):
            assert a[k] == b[k], k
    assert {d: v["fingerprint"] for d, v in full["records"].items()} == {d: v["fingerprint"] for d, v in compact["records"].items()}
    assert {v["kind"] for v in compact["records"].values()} == {"compact"} and compact["rows"][0]["calibration_rmse_vol_points"] == 0.1234


# moves
def test_moves_telescope_exactly_and_every_se_is_positive(tmp_path, full_snaps):
    snaps = {**full_snaps, D3: bumped_record(full_snaps[D2], D3)}
    res = history(tmp_path, snaps)
    assert len(res["moves"]) == 2 and [(m["from"], m["to"]) for m in res["moves"]] == [("2026-10-22", "2026-10-23"), ("2026-10-23", "2026-10-26")]
    for m in res["moves"]:
        assert m["surface_bp"] + m["discount_bp"] + m["forward_dividend_bp"] == m["total_bp"]  # exact, evaluated left to right
        assert m["substitution_order"] == ["surface", "discount", "forward_dividend"]
        assert m["telescoping_residual_bp"] < 1e-9 and m["total_bp_stderr"] > 0.0 and m["discount_bp_stderr"] > 0.0 and m["forward_dividend_bp_stderr"] > 0.0
    by = {r["valuation_date"]: r["coupon_solved"] for r in res["rows"]}
    first = res["moves"][0]  # two real dates: every step moves, every SE is positive
    assert first["surface_bp_stderr"] > 0.0 and first["surface_bp"] != 0.0
    assert first["total_bp"] == pytest.approx(1e4 * (by["2026-10-23"] - by["2026-10-22"]), abs=1e-9)
    # a pure rate shift of the later date keeps the surface (sticky moneyness): the surface step is nil with a nil SE (the same
    # surface on the same paths), the discount and forward steps carry the move
    second = res["moves"][1]
    assert second["surface_bp"] == 0.0 and second["surface_bp_stderr"] == 0.0 and second["discount_bp"] != 0.0 and second["forward_dividend_bp"] != 0.0


def test_each_step_is_the_coupon_of_the_substituted_market_priced_independently(tmp_path, full_snaps):
    res = history(tmp_path, full_snaps)
    m, m0, m1 = res["moves"][0], full_snaps[D1], full_snaps[D2]
    c0 = solve_coupon(m0, BASE_SPEC, PricingSettings("local_vol"), SMALL_MC)[0]
    a = replace(m0, surface=m1.surface, lv_settings=m1.lv_settings, _lv=None)
    ca = solve_coupon(a, BASE_SPEC, PricingSettings("local_vol"), SMALL_MC)[0]
    b = replace(a, discount=m1.discount, _lv=None)
    cb = solve_coupon(b, BASE_SPEC, PricingSettings("local_vol"), SMALL_MC)[0]
    c = replace(b, forward=m1.forward, spot=m1.spot, _lv=None)
    c1 = solve_coupon(c, BASE_SPEC, PricingSettings("local_vol"), SMALL_MC)[0]
    assert c1 == res["rows"][1]["coupon_solved"]  # the three substitutions rebuild the later date's market whole
    assert m["surface_bp"] == 1e4 * (ca - c0) and m["discount_bp"] == 1e4 * (cb - ca) and m["forward_dividend_bp"] == 1e4 * (c1 - cb)


def test_paired_standard_error_matches_the_spread_over_independent_seeds(full_snaps):
    """The influence-based SE of a coupon difference against the standard deviation of that difference over 16 seeds."""
    m0, m1 = full_snaps[D1], full_snaps[D2]
    diffs = []
    for seed in range(100, 116):
        mc = {**SMALL_MC, "seed": seed}
        diffs.append(1e4 * (mh.solve_market(m1, BASE_SPEC, mc).coupon - mh.solve_market(m0, BASE_SPEC, mc).coupon))
    s0, s1 = mh.solve_market(m0, BASE_SPEC, SMALL_MC), mh.solve_market(m1, BASE_SPEC, SMALL_MC)
    paired = mh.paired_se_bp(s1, s0, SMALL_MC)
    assert 0.6 < np.std(diffs, ddof=1) / paired < 1.6, (np.std(diffs, ddof=1), paired)  # 16 seeds: the ratio is itself known to about 20%
    independent = 1e4 * np.hypot(s0.stderr, s1.stderr)
    assert paired < 0.5 * independent  # common random numbers cut the noise of the difference by more than half


def test_a_skipped_date_is_listed_and_the_move_joins_its_neighbours(tmp_path, full_snaps):
    archive = tmp_path / "archive"
    for d in ("20261021", "20261022", "20261023"):  # raw files exist for 21 October, which has no record
        (archive / d).mkdir(parents=True)
        (archive / d / "overview.json").write_text("{}")
        (archive / d / "oesx_20261218.json").write_text("{}")
    res = history(tmp_path, full_snaps, archive=archive)
    assert res["skipped_dates"] == [{"date": "2026-10-21", "reason": "raw Eurex files but no processed record (its calibration failed or has not run)"}]
    assert [r["valuation_date"] for r in res["rows"]] == ["2026-10-22", "2026-10-23"]
    early = {**full_snaps, date(2026, 10, 19): replace(full_snaps[D1], valuation_date=date(2026, 10, 19))}
    gapped = history(tmp_path / "gapped", early, archive=archive)
    assert [(m["from"], m["to"], m["gap_business_days"]) for m in gapped["moves"]] == [("2026-10-19", "2026-10-22", 3), ("2026-10-22", "2026-10-23", 1)]
    assert gapped["summary"]["n_moves"] == 2 and gapped["summary"]["n_daily_moves"] == 1  # the 3-day move is not a daily move


def test_an_unreadable_record_is_skipped_with_its_reason(tmp_path, full_snaps):
    processed = write_records(tmp_path / "processed", full_snaps)
    processed_path(date(2026, 10, 21), processed).write_text("{not json")
    records, skipped = mh.collect_records(processed, no_raw(tmp_path), D2)
    assert [r.valuation_date for r in records] == [D1, D2] and skipped[0]["date"] == "2026-10-21" and "unreadable record" in skipped[0]["reason"]


def test_records_after_the_published_date_are_ignored(tmp_path, full_snaps):
    snaps = {**full_snaps, D3: bumped_record(full_snaps[D2], D3)}
    processed = write_records(tmp_path / "processed", snaps)
    records, _ = mh.collect_records(processed, no_raw(tmp_path), D2)
    assert [r.valuation_date for r in records] == [D1, D2]
    assert [r.valuation_date for r in mh.collect_records(processed, no_raw(tmp_path), None)[0]] == [D1, D2, D3]
    with pytest.raises(ValueError, match="no processed market record"):
        mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), until=date(2026, 1, 1), mc=SMALL_MC)


# incremental
def test_an_identical_rerun_recomputes_nothing(tmp_path, full_snaps, monkeypatch):
    processed = write_records(tmp_path / "processed", full_snaps)
    first = mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC)
    assert first["incremental"]["mode"] == "full" and first["incremental"]["rows_recomputed"] == ["2026-10-22", "2026-10-23"]
    stored = json.loads(json.dumps(first))  # through JSON, as the file on disk

    def boom(*a, **k):
        raise AssertionError("a stored row or move was recomputed")

    monkeypatch.setattr(mh, "solve_market", boom)
    monkeypatch.setattr(mh, "substitution_move", boom)
    again = mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC, previous=stored)
    inc = again["incremental"]
    assert inc["mode"] == "incremental" and inc["rows_recomputed"] == [] and inc["moves_recomputed"] == 0 and inc["anchors_checked_bit_for_bit"] == []
    assert inc["move_anchors_checked_bit_for_bit"] == [] and inc["rows_reused"] == 2 and inc["moves_reused"] == 1
    assert again["rows"] == stored["rows"] and again["moves"] == stored["moves"] and again["summary"] == stored["summary"]


def test_a_new_date_is_priced_alone_after_an_anchor_check_and_matches_a_full_run(tmp_path, full_snaps):
    processed = write_records(tmp_path / "processed", full_snaps)
    stored = json.loads(json.dumps(mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC)))
    snaps = {**full_snaps, D3: bumped_record(full_snaps[D2], D3)}
    processed = write_records(tmp_path / "processed", snaps)
    inc = mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC, previous=stored)
    meta = inc["incremental"]
    assert meta["mode"] == "incremental" and meta["rows_recomputed"] == ["2026-10-26"] and meta["moves_recomputed"] == 1 and meta["moves_reused"] == 1
    assert meta["anchors_checked_bit_for_bit"] == ["2026-10-23"]  # the earlier end of the new move, simulated again, equals its stored coupon
    fresh = mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC, full=True)
    assert fresh["incremental"]["mode"] == "full" and fresh["incremental"]["reason"] == "--full"
    assert inc["rows"] == fresh["rows"] and inc["moves"] == fresh["moves"] and inc["summary"] == fresh["summary"]


def test_a_changed_record_settings_or_code_invalidate_what_depends_on_them(tmp_path, full_snaps, monkeypatch):
    snaps = {**full_snaps, D3: bumped_record(full_snaps[D2], D3)}
    processed = write_records(tmp_path / "processed", snaps)
    stored = json.loads(json.dumps(mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC)))
    # one record recalibrated to other numbers: its row and the two moves around it are computed again, the first row is not
    snaps[D2] = replace(full_snaps[D2], spot=full_snaps[D2].spot * 1.001)
    write_records(tmp_path / "processed", snaps)
    meta = mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC, previous=stored)["incremental"]
    assert meta["rows_recomputed"] == ["2026-10-23"] and meta["moves_recomputed"] == 2 and meta["rows_reused"] == 2
    # other Monte Carlo settings: nothing is reused
    other = mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc={**SMALL_MC, "n_paths": 10_000}, previous=stored)["incremental"]
    assert other["mode"] == "full" and "settings" in other["reason"] and len(other["rows_recomputed"]) == 3
    # other code that leaves the numbers alone (records as first stored): the newest stored date and the newest stored move are
    # simulated again as anchors (the move needs its earlier end too), nothing is recomputed
    snaps[D2] = full_snaps[D2]
    write_records(tmp_path / "processed", snaps)
    monkeypatch.setattr(mh, "code_fingerprint", lambda *a, **k: "0" * 64)
    same = mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC, previous=stored)
    meta = same["incremental"]
    assert meta["mode"] == "incremental" and meta["rows_recomputed"] == [] and meta["moves_recomputed"] == 0
    assert meta["anchors_checked_bit_for_bit"] == ["2026-10-26", "2026-10-23"] and meta["move_anchors_checked_bit_for_bit"] == [["2026-10-23", "2026-10-26"]]
    assert "pricing code changed" in meta["reason"] and same["mc"]["code_fingerprint"] == "0" * 64 and same["rows"] == stored["rows"] and same["moves"] == stored["moves"]


def test_a_stored_coupon_that_the_code_no_longer_reproduces_discards_the_whole_history(tmp_path, full_snaps):
    processed = write_records(tmp_path / "processed", full_snaps)
    stored = json.loads(json.dumps(mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC)))
    original = stored["rows"][1]["coupon_solved"]
    stored["rows"][1]["coupon_solved"] = original + 1e-9  # the stored number came from other code or other random numbers
    snaps = {**full_snaps, D3: bumped_record(full_snaps[D2], D3)}
    processed = write_records(tmp_path / "processed", snaps)
    res = mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC, previous=stored)
    assert res["incremental"]["mode"] == "full" and "discarded" in res["incremental"]["reason"] and len(res["incremental"]["rows_recomputed"]) == 3
    assert res["rows"][1]["coupon_solved"] == original


def test_changed_code_that_moves_the_numbers_is_caught_without_a_new_date(tmp_path, full_snaps, monkeypatch):
    processed = write_records(tmp_path / "processed", full_snaps)
    stored = json.loads(json.dumps(mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC)))
    original = stored["rows"][1]["coupon_solved"]
    stored["rows"][1]["coupon_solved"] = original + 1e-9
    monkeypatch.setattr(mh, "code_fingerprint", lambda *a, **k: "1" * 64)  # other pricing source files: the newest stored date is simulated again
    res = mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC, previous=stored)
    assert res["incremental"]["mode"] == "full" and "discarded" in res["incremental"]["reason"] and res["rows"][1]["coupon_solved"] == original


def test_changed_code_that_moves_the_split_but_not_the_rows_is_caught(tmp_path, full_snaps, monkeypatch):
    """The rows alone do not exercise substitution_move: with other pricing code the newest stored move is an anchor too."""
    processed = write_records(tmp_path / "processed", full_snaps)
    stored = json.loads(json.dumps(mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC)))
    original = stored["moves"][0]["surface_bp"]
    stored["moves"][0]["surface_bp"] = original + 1e-9  # a split computed by other code (rows untouched)
    monkeypatch.setattr(mh, "code_fingerprint", lambda *a, **k: "2" * 64)
    res = mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC, previous=stored)
    assert res["incremental"]["mode"] == "full" and "discarded" in res["incremental"]["reason"] and "surface_bp" in res["incremental"]["reason"]
    assert res["moves"][0]["surface_bp"] == original
    # without a code change the stored split is trusted (same code, same bits): nothing is simulated
    monkeypatch.setattr(mh, "code_fingerprint", lambda *a, **k: stored["mc"]["code_fingerprint"])
    kept = mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC, previous=stored)
    assert kept["incremental"]["moves_recomputed"] == 0 and kept["moves"][0]["surface_bp"] == original + 1e-9


def test_a_stored_column_the_record_no_longer_gives_discards_the_history_without_a_code_change(tmp_path, full_snaps):
    """The anchors test the coupon only: the columns derived from the record (market_fields, the RMSE) are derived again for
    every reused date, whatever the code fingerprint, so a stored date never keeps an older definition of them."""
    assert mh.DERIVED_KEYS == (*mh.market_fields(full_snaps[D1]), "calibration_rmse_vol_points") and set(mh.DERIVED_KEYS) <= set(mh.ROW_KEYS)
    assert "market/snapshot.py" in mh.PRICING_CODE
    processed = write_records(tmp_path / "processed", full_snaps)
    stored = json.loads(json.dumps(mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC)))
    for key in ("div_yield_5y", "calibration_rmse_vol_points"):
        stale = json.loads(json.dumps(stored))
        original = stale["rows"][0][key]
        stale["rows"][0][key] = original + 1e-9  # written by an older definition; same code fingerprint, no new date
        res = mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC, previous=stale)
        meta = res["incremental"]
        assert meta["mode"] == "full" and "discarded" in meta["reason"] and key in meta["reason"] and len(meta["rows_recomputed"]) == 2
        assert res["rows"] == stored["rows"] and res["rows"][0][key] == original
    # spot_source is not compared (machine- and run-dependent for a full snapshot): the history is kept
    other_source = json.loads(json.dumps(stored))
    other_source["rows"][0]["spot_source"] = "another machine"
    kept = mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC, previous=other_source)
    assert kept["incremental"]["mode"] == "incremental" and kept["incremental"]["rows_recomputed"] == []
    assert mh._same_value(float("nan"), float("nan")) and mh._same_value(None, None) and not mh._same_value(0.1, 0.1 + 1e-12)


def test_a_stored_row_without_every_row_key_is_recomputed(tmp_path, full_snaps):
    processed = write_records(tmp_path / "processed", full_snaps)
    stored = json.loads(json.dumps(mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC)))
    del stored["rows"][0]["skew_90_110_5y"]  # a history without the row key
    res = mh.build_history(processed_dir=processed, archive=no_raw(tmp_path), mc=SMALL_MC, previous=stored)
    assert res["incremental"]["rows_recomputed"] == ["2026-10-22"] and tuple(res["rows"][0]) == mh.ROW_KEYS


def test_malformed_previous_histories_are_ignored():
    current = mh.settings_block(SMALL_MC, BASE_SPEC, "c")
    assert mh.reusable_previous(None, current)[0] is None
    assert mh.reusable_previous({"schema_version": 0}, current)[1].startswith("previous schema")
    ok = {"schema_version": mh.SCHEMA_VERSION, "mc": dict(current), "rows": [], "moves": [], "records": {}}
    assert mh.reusable_previous(ok, current)[0] is ok
    assert mh.reusable_previous({**ok, "rows": None}, current)[1] == "previous history malformed"
    assert mh.reusable_previous({**ok, "mc": {**current, "code_fingerprint": "d"}}, current)[1].startswith("settings and note identical; pricing code changed")
    assert mh.reusable_previous({**ok, "mc": {**current, "target_price": 0.97}}, current)[1] == "settings changed (target_price)"


def test_code_fingerprint_follows_the_bytes_of_the_pricing_files(tmp_path):
    for name in mh.PRICING_CODE:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    a = mh.code_fingerprint(root=tmp_path)
    assert a == mh.code_fingerprint(root=tmp_path) and len(a) == 64
    (tmp_path / "mc" / "engine.py").write_text("changed")
    assert mh.code_fingerprint(root=tmp_path) != a
    assert all((mh.SRC_ROOT / name).exists() for name in mh.PRICING_CODE)


# summary
def synthetic_rows(coupons_bp: list[float], start: str = "2026-10-05") -> list[dict]:
    days = [d.date() for d in __import__("pandas").bdate_range(start, periods=len(coupons_bp))]
    return [{"valuation_date": d.isoformat(), "coupon_solved": 0.06 + c / 1e4, "coupon_solved_stderr": 2e-4} for d, c in zip(days, coupons_bp)]


def test_summary_extremes_daily_and_weekly_moves():
    rows = synthetic_rows([0, 5, 3, 20, 18, 10, 12, 30, 25])
    moves = [
        {"from": a["valuation_date"], "to": b["valuation_date"], "gap_business_days": 1, "total_bp": 1e4 * (b["coupon_solved"] - a["coupon_solved"]), "total_bp_stderr": 0.9, "telescoping_residual_bp": 1e-15}
        for a, b in zip(rows, rows[1:])
    ]
    s = mh.summarize(rows, moves, 0.015, None)
    assert s["n_dates"] == 9 and s["coupon_min"]["date"] == rows[0]["valuation_date"] and s["coupon_max"]["value"] == pytest.approx(0.063)
    assert s["largest_daily_move_bp"]["value"] == pytest.approx(18.0) and s["largest_daily_move_bp"]["date"] == rows[7]["valuation_date"] and s["largest_daily_move_bp"]["stderr"] == 0.9
    w = s["weekly_move_quantiles_bp"]  # row i against row i + 5: 10, 7, 27, 5
    assert w["n"] == 4 and w["min"] == pytest.approx(5.0) and w["max"] == pytest.approx(27.0) and w["quantiles"]["0.5"] == pytest.approx(8.5)
    assert w["largest_abs"]["from"] == rows[2]["valuation_date"] and w["largest_abs"]["to"] == rows[7]["valuation_date"]
    assert w["largest_abs"]["stderr_upper_bound_bp"] == pytest.approx(5 * 0.9)  # five daily moves of SE 0.9 chain the two dates
    assert [m["stderr_upper_bound_bp"] for m in mh.weekly_moves(rows)] == [None] * 4
    assert s["drift_limit_bp"] == pytest.approx(150.0) and s["largest_abs_weekly_move_over_drift_limit"] == pytest.approx(27.0 / 150.0)


def test_summary_without_a_drift_limit_or_a_daily_move_says_why():
    rows = synthetic_rows([0, 4, 9])
    moves = [{"from": rows[0]["valuation_date"], "to": rows[2]["valuation_date"], "gap_business_days": 2, "total_bp": 9.0, "total_bp_stderr": 1.0, "telescoping_residual_bp": 0.0}]
    s = mh.summarize(rows, moves, None, "COUPON_DRIFT_LIMIT not found in scripts/refresh.py")
    assert s["largest_daily_move_bp"] is None and s["drift_limit_bp"] is None and s["drift_limit_reason"].startswith("COUPON_DRIFT_LIMIT")
    assert s["weekly_move_quantiles_bp"] == {"n": 0, "reason": "fewer than 6 dated rows within the window"} and s["largest_abs_weekly_move_over_drift_limit"] is None


def test_weekly_moves_skip_closing_days():
    # Good Friday (26 March) and Easter Monday (29 March) 2027 are TARGET closing days: 5 business days after Tue 23 March is Thu 1 April
    rows = synthetic_rows([0, 1, 2, 3, 4, 5])
    for row, d in zip(rows, ("2027-03-23", "2027-03-24", "2027-03-25", "2027-03-30", "2027-03-31", "2027-04-01")):
        row["valuation_date"] = d
    assert [(m["from"], m["to"]) for m in mh.weekly_moves(rows)] == [("2027-03-23", "2027-04-01")]


def test_drift_limit_is_read_from_the_refresh_script_without_importing_it(tmp_path):
    p = tmp_path / "refresh.py"
    p.write_text("import nothing_that_exists\nCOUPON_DRIFT_LIMIT = 0.0175  # 175 bp\n")
    assert mh.read_drift_limit(p) == (0.0175, None)
    p.write_text("OTHER = 1\n")
    assert mh.read_drift_limit(p)[0] is None and "not found" in mh.read_drift_limit(p)[1]
    p.write_text("COUPON_DRIFT_LIMIT = compute()\n")
    assert "not a literal" in mh.read_drift_limit(p)[1]
    p.write_text("def (:\n")
    assert mh.read_drift_limit(p)[0] is None and "unreadable" in mh.read_drift_limit(p)[1]
    value, reason = mh.read_drift_limit()
    assert reason is None and value == pytest.approx(0.015)  # scripts/refresh.py COUPON_DRIFT_LIMIT


# script
def test_script_writes_metrics_and_figure_and_a_rerun_computes_nothing(tmp_path, monkeypatch):
    processed = ROOT / "data" / "processed"
    available = sorted(p.stem[-8:] for p in processed.glob("market_2026????.json"))
    if len(available) < 3:
        pytest.skip("fewer than three processed market records")
    import run_market_history as rmh
    import autocall.results as results

    out = tmp_path / "results"
    for module in (results, rmh):
        monkeypatch.setattr(module, "METRICS", out / "metrics")
    monkeypatch.setattr(results, "FIGURES", out / "figures")
    monkeypatch.setattr(rmh, "LIVE_METRICS", tmp_path / "nowhere")
    monkeypatch.setattr(rmh, "REFERENCE_MC", SMALL_MC)
    until = f"{available[2][:4]}-{available[2][4:6]}-{available[2][6:]}"
    assert rmh.main(["--until", until]) == 0
    saved = json.loads((out / "metrics" / "market_history.json").read_text())
    assert saved["generated_by"] == "scripts/run_market_history.py" and saved["valuation_date"] == until and (out / "figures" / "market_history_coupon.png").stat().st_size > 5000
    assert saved["assumptions"] and saved["units"] and saved["figures"] == ["market_history_coupon.png"] and saved["load_average_at_end"] and saved["runtime_seconds"] > 0
    assert saved["summary"]["drift_limit_bp"] == pytest.approx(150.0) and all(m["total_bp_stderr"] > 0 for m in saved["moves"])
    assert rmh.main(["--until", until]) == 0
    again = json.loads((out / "metrics" / "market_history.json").read_text())
    assert again["incremental"]["rows_recomputed"] == [] and again["incremental"]["moves_recomputed"] == 0 and again["rows"] == saved["rows"]
    assert again["incremental"]["previous_read_from"].endswith("market_history.json")
    assert rmh.main(["--until", until, "--full"]) == 0
    assert json.loads((out / "metrics" / "market_history.json").read_text())["incremental"]["mode"] == "full"


def test_previous_read_from_names_the_published_file_not_the_staging_folder(tmp_path, monkeypatch):
    """The refresh stages the run in results/.refresh-<stamp>/ and deletes it after the swap.
    previous_read_from names the published results/metrics/market_history.json, never that folder; --previous as given."""
    import run_market_history as rmh
    from autocall.data.store import repo_relative

    staged, live = tmp_path / ".refresh-20261030T000000Z-1" / "metrics", tmp_path / "live"
    for folder in (staged, live):
        folder.mkdir(parents=True)
        (folder / "market_history.json").write_text(json.dumps({"rows": [], "source": folder.name}))
    monkeypatch.setattr(rmh, "METRICS", staged)
    monkeypatch.setattr(rmh, "LIVE_METRICS", live)
    data, where = rmh.previous_history(None)
    assert data["source"] == "metrics" and where == "results/metrics/market_history.json"
    (staged / "market_history.json").unlink()  # no staged copy: the live file, under its published name
    data, where = rmh.previous_history(None)
    assert data["source"] == "live" and where == "results/metrics/market_history.json"
    explicit = live / "market_history.json"
    assert rmh.previous_history(explicit)[1] == repo_relative(explicit)
    monkeypatch.setattr(rmh, "LIVE_METRICS", tmp_path / "nowhere")
    explicit.unlink()
    assert rmh.previous_history(None) == (None, None)


HISTORY = METRICS / "market_history.json"


@pytest.mark.skipif(not HISTORY.exists(), reason="results/metrics/market_history.json not generated yet (scripts/run_market_history.py)")
def test_committed_history_is_consistent_with_the_other_metrics_files():
    h = json.loads(HISTORY.read_text())
    assert h["mc"]["settings"] == {k: v for k, v in sorted(REFERENCE_MC.items())} and h["generated_by"] == "scripts/run_market_history.py"
    assert len(h["moves"]) == len(h["rows"]) - 1 and h["summary"]["n_dates"] == len(h["rows"]) and h["valuation_date"] == h["rows"][-1]["valuation_date"]
    for m in h["moves"]:
        assert m["surface_bp"] + m["discount_bp"] + m["forward_dividend_bp"] == m["total_bp"]
        assert min(m[f"{k}_bp_stderr"] for k in ("total", "surface", "discount", "forward_dividend")) > 0.0
    assert all(r["coupon_solved_stderr"] > 0.0 for r in h["rows"])
    sens = METRICS / "sensitivity.json"
    if sens.exists() and json.loads(sens.read_text())["base"]["n_paths"] == REFERENCE_MC["n_paths"]:
        base = json.loads(sens.read_text())["base"]
        last = h["rows"][-1]
        pricing = METRICS / "calibration.json"
        if pricing.exists() and json.loads(pricing.read_text())["valuation_date"] == last["valuation_date"]:
            assert last["coupon_solved"] == base["coupon"] and last["coupon_solved_stderr"] == base["coupon_se"]
