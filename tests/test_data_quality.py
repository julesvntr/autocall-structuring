"""Data hygiene: ECB archive naming and combined reads, EST precision, data-quality checks, UTC day, TLS bundle.

Synthetic payloads are written inline. Tests on data/processed/ read the committed series (skipped when absent); the one
on data/raw/ uses the raw_data marker on the newest archive. Those that pin real values cut the frame at 2026-10-23 and
skip when a vendor revision changes a pinned value.
"""

from __future__ import annotations

import ssl
import sys
from http import client as http_client
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autocall.analysis import historical_terms
from autocall.data import build, ecb
from autocall.data import health as health_mod
from autocall.data import http, store
from autocall.data.http import Response
from autocall.data.store import VSTOXX_COLUMNS, latest_archive, read_manifest, read_series, write_raw
from autocall.results import DATA_PROCESSED, DATA_RAW

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import health_check  # noqa: E402

DAY = date(2026, 10, 26)
YC_HEADER = "KEY,FREQ,REF_AREA,CURRENCY,PROVIDER_FM,INSTRUMENT_FM,PROVIDER_FM_ID,DATA_TYPE_FM,TIME_PERIOD,OBS_VALUE"
EST_HEADER = "KEY,FREQ,BENCHMARK_ITEM,DATA_TYPE_EST,TIME_PERIOD,OBS_VALUE"


def yc_csv(curve: str, values: dict[str, str], tenor: str = "10Y") -> str:
    code = ecb.CURVES[curve]
    rows = [f"YC.B.U2.EUR.4F.{code}.SV_C_YM.SR_{tenor},B,U2,EUR,4F,{code},SV_C_YM,SR_{tenor},{d},{v}" for d, v in values.items()]
    return "\n".join([YC_HEADER, *rows]) + "\n"


def est_csv(values: dict[str, str]) -> str:
    rows = [f"EST.B.EU000A2X2A25.WT,B,EU000A2X2A25,WT,{d},{v}" for d, v in values.items()]
    return "\n".join([EST_HEADER, *rows]) + "\n"


def transport_for(full: dict[str, str], incremental: dict[str, str]):
    """Fake transport: `full` / `incremental` map 'aaa', 'all', 'estr' to bodies, picked by startPeriod in the URL."""

    def transport(url: str) -> Response:
        bodies = incremental if "startPeriod=" in url else full
        name = "estr" if "/EST/" in url else ("aaa" if "G_N_A" in url else "all")
        return Response(url, 200, bodies[name].encode(), 0.01, "text/csv", url)

    return transport


def newest_ecb_archive(filename: str) -> str:
    """Repository-relative path of `filename` in the newest ECB archive folder holding it (a placeholder when none)."""
    found = latest_archive("ecb", filename, DATA_RAW)
    folder = found[0].name if found is not None else "<YYYYMMDD>"
    return f"data/raw/ecb/{folder}/{filename}"


FULL = {
    "aaa": yc_csv("aaa", {"2026-09-22": "3.50", "2026-09-23": "3.52"}),
    "all": yc_csv("all", {"2026-09-22": "3.60", "2026-09-23": "3.62"}),
    "estr": est_csv({"2026-09-22": "2.439", "2026-09-23": "2.44"}),
}
INCR = {
    "aaa": yc_csv("aaa", {"2026-09-23": "3.53", "2026-09-24": "3.55"}),  # revises 09-23, adds 09-24
    "all": yc_csv("all", {"2026-09-23": "3.63", "2026-09-24": "3.65"}),
    "estr": est_csv({"2026-09-23": "2.441", "2026-09-24": "2.442"}),
}


# ECB raw archive: incremental pulls never replace a full-history file
class TestEcbArchive:
    def test_archive_names(self):
        assert ecb.archive_name("aaa") == "yc_aaa.csv" and ecb.archive_name("estr") == "estr.csv"
        assert ecb.archive_name("aaa", "2026-09-23") == "yc_aaa_since20260923.csv"
        assert ecb.archive_name("estr", "2026-09-23") == "estr_since20260923.csv"
        with pytest.raises(ValueError):
            ecb.archive_name("aaa", "23/09/2026")

    def test_incremental_pull_of_the_same_day_keeps_the_full_history_file(self, tmp_path):
        transport = transport_for(FULL, INCR)
        full = ecb.fetch(DAY, transport=transport, root=tmp_path)
        incr = ecb.fetch(DAY, start_period="2026-09-23", transport=transport, root=tmp_path)
        folder = tmp_path / "ecb" / "20261026"
        assert {e["file"] for e in full.values()} == {"yc_aaa.csv", "yc_all.csv", "estr.csv"} and all(e["kind"] == "full" for e in full.values())
        assert {e["file"] for e in incr.values()} == {"yc_aaa_since20260923.csv", "yc_all_since20260923.csv", "estr_since20260923.csv"}
        assert (folder / "yc_aaa.csv").read_text() == FULL["aaa"] and (folder / "yc_aaa_since20260923.csv").read_text() == INCR["aaa"]
        manifest = read_manifest(folder)["files"]
        assert len(manifest) == 6
        assert "startPeriod" not in manifest["estr.csv"]["url"] and "startPeriod=2026-09-23" in manifest["estr_since20260923.csv"]["url"]
        for name, entry in manifest.items():
            assert entry["bytes"] == (folder / name).stat().st_size

    def test_failed_incremental_pull_is_kept_aside(self, tmp_path):
        def transport(url):
            return Response(url, 500, b"", 0.01, "text/plain", url)

        out = ecb.fetch(DAY, start_period="2026-09-23", transport=transport, root=tmp_path)
        assert out["aaa"]["file"] == "yc_aaa_since20260923.csv.failed" and not out["aaa"]["ok"]
        assert ecb.read_archived("aaa", tmp_path) is None

    def test_read_archived_combines_the_last_full_pull_with_later_incremental_pulls(self, tmp_path):
        transport = transport_for(FULL, INCR)
        ecb.fetch(date(2026, 10, 19), transport=transport, root=tmp_path)
        ecb.fetch(DAY, start_period="2026-09-23", transport=transport, root=tmp_path)
        frame, as_of = ecb.read_archived("estr", tmp_path)
        assert as_of == DAY
        assert frame["date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-09-22", "2026-09-23", "2026-09-24"]
        assert frame["rate"].tolist() == [0.02439, 0.02441, 0.02442]  # the later pull wins on 09-23
        yc, _ = ecb.read_archived("aaa", tmp_path)
        assert yc["zero_rate"].tolist() == pytest.approx([0.035, 0.0353, 0.0355], abs=1e-15) and not yc.duplicated(list(ecb.KEYS["aaa"])).any()

    def test_fetch_order_within_a_folder_follows_the_manifest(self, tmp_path):
        early, late = datetime(2026, 10, 26, 13, 0, tzinfo=timezone.utc), datetime(2026, 10, 26, 14, 0, tzinfo=timezone.utc)
        write_raw("ecb", DAY, "estr_since20260923.csv", INCR["estr"].encode(), url="u?startPeriod=2026-09-23", status=200, root=tmp_path, fetched_at=early)
        write_raw("ecb", DAY, "estr.csv", FULL["estr"].encode(), url="u", status=200, root=tmp_path, fetched_at=late)
        frame, _ = ecb.read_archived("estr", tmp_path)
        assert frame["rate"].tolist() == [0.02439, 0.0244]  # the incremental pull is older than the full one: superseded
        later = datetime(2026, 10, 26, 15, 0, tzinfo=timezone.utc)
        write_raw("ecb", DAY, "estr_since20260924.csv", est_csv({"2026-09-24": "2.45"}).encode(), url="u?startPeriod=2026-09-24", status=200, root=tmp_path, fetched_at=later)
        assert ecb.read_archived("estr", tmp_path)[0]["rate"].tolist() == [0.02439, 0.0244, 0.0245]

    def test_fetch_order_across_folders_follows_fetched_at_not_the_folder_date(self, tmp_path):
        # an incremental pull filed under 2026-10-23, then a full pull fetched later but filed under 2026-10-20 (--as-of)
        incr_at, full_at = datetime(2026, 10, 23, 18, 0, tzinfo=timezone.utc), datetime(2026, 10, 26, 15, 0, tzinfo=timezone.utc)
        write_raw("ecb", date(2026, 10, 23), "estr_since20260923.csv", INCR["estr"].encode(), url="u?startPeriod=2026-09-23", status=200, root=tmp_path, fetched_at=incr_at)
        write_raw("ecb", date(2026, 10, 20), "estr.csv", FULL["estr"].encode(), url="u", status=200, root=tmp_path, fetched_at=full_at)
        assert [p.full for p in ecb.archived_pulls("estr", tmp_path)] == [False, True]
        frame, as_of = ecb.read_archived("estr", tmp_path)
        assert frame["rate"].tolist() == [0.02439, 0.0244] and as_of == date(2026, 10, 20)  # the older incremental pull is superseded

    def test_without_a_full_pull_every_incremental_pull_is_combined(self, tmp_path):
        transport = transport_for(FULL, INCR)
        ecb.fetch(date(2026, 10, 19), start_period="2026-09-22", transport=transport_for(FULL, FULL), root=tmp_path)
        ecb.fetch(DAY, start_period="2026-09-23", transport=transport, root=tmp_path)
        frame, as_of = ecb.read_archived("estr", tmp_path)
        assert as_of == DAY and frame["rate"].tolist() == [0.02439, 0.02441, 0.02442]

    def test_build_reads_full_and_incremental_pulls(self, tmp_path):
        transport = transport_for(FULL, INCR)
        ecb.fetch(DAY, transport=transport, root=tmp_path)
        ecb.fetch(DAY, start_period="2026-09-23", transport=transport, root=tmp_path)
        results, info = build.build_ecb(root=tmp_path, processed=tmp_path / "processed")
        assert results["ecb_estr"].rows_after == 3 and results["ecb_yield_curve"].rows_after == 6
        assert info["sources"]["estr"]["first_date"] == "2026-09-22" and info["sources"]["estr"]["last_date"] == "2026-09-24"

    @pytest.mark.raw_data(newest_ecb_archive("yc_aaa.csv"), newest_ecb_archive("estr.csv"))
    def test_newest_full_archive_holds_the_full_history(self):
        for name, first in (("aaa", "2004-09-06"), ("estr", "2019-10-01")):
            pulls = ecb.archived_pulls(name)
            assert any(p.full for p in pulls)
            frame, _ = ecb.read_archived(name)
            assert frame["date"].min() == pd.Timestamp(first)


class TestEstrPrecision:
    def test_rates_are_rounded_at_parse(self):
        values = {f"2026-01-{d:02d}": f"{2.400 + 0.001 * d:.3f}" for d in range(1, 29)} | {"2026-02-02": "2.44", "2026-02-03": "-0.554"}
        frame = ecb.parse_estr(est_csv(values))
        for v, published in zip(frame["rate"], values.values()):
            assert repr(float(v)) == repr(float(Decimal(published) / 100))  # shortest repr of the decimal rate, no binary noise
            assert abs(v - float(published) / 100.0) < 1e-9
        assert repr(float(frame["rate"].iloc[-2])) == "0.0244" and repr(2.44 / 100.0) == "0.024399999999999998"  # the noise rounding removes

    def test_processed_estr_carries_no_float_noise(self):
        path = DATA_PROCESSED / "ecb_estr.csv"
        if not path.exists():
            pytest.skip("no processed ecb_estr.csv")
        raw = pd.read_csv(path, dtype=str)["rate"]
        decimals = raw.str.split(".").str[-1].str.len()
        assert int(decimals.max()) <= ecb.ESTR_DECIMALS, raw[decimals > ecb.ESTR_DECIMALS].head().tolist()


UNIT_REPLAY_END = pd.Timestamp("2026-10-23")  # the frozen history: later rows (a refresh) do not change what the test replays


class TestUnitCheckOnTheProcessedHistory:
    """`store.check_units` never fires on the real history (2014-2022 near-zero and negative rates included). Each date D
    of a unit-checked file is replayed: the history up to D on disk, and a refresh with the 30-day overlap unchanged plus
    the next 1 or 5 dates. Every `step`-th date."""

    @pytest.mark.parametrize(
        "name,step", [("ecb_estr", 1), ("ecb_yield_curve", 10), ("fexd_settlements", 1), ("sx5e_dividend_points", 5), ("sx5t_history", 10), ("sx5e_history", 10)]
    )
    def test_no_refusal_on_the_real_history(self, name, step):
        path = DATA_PROCESSED / f"{name}.csv"
        if not path.exists():
            pytest.skip(f"no processed {path.name}")
        contract = store.CONTRACTS[name]
        keyed = read_series(path, contract).set_index(list(contract.key))
        keyed = keyed[keyed.index.get_level_values("date") <= UNIT_REPLAY_END]
        stamps = keyed.index.get_level_values("date").to_numpy()  # sorted: the key starts with the date
        dates = np.unique(stamps)
        replayed = 0
        for gap in (1, 5):
            for i in range(0, len(dates) - gap, step):
                d = dates[i]
                disk = keyed.iloc[np.searchsorted(stamps, d - np.timedelta64(40, "D"), "right") : np.searchsorted(stamps, d, "right")]
                new = keyed.iloc[np.searchsorted(stamps, d - np.timedelta64(30, "D"), "right") : np.searchsorted(stamps, dates[i + gap], "right")]
                store.check_units(disk, new, contract, path.name)
                replayed += 1
        assert replayed > 0


# VSTOXX bad prints
def vstoxx_frame(n: int = 12) -> pd.DataFrame:
    """Calm term structure: every column flat except small daily wiggles, V2TX < V6I1 < ... < V6I8."""
    idx = pd.bdate_range("2026-01-05", periods=n, name="date")
    wiggle = 0.1 * np.sin(np.arange(n))
    return pd.DataFrame({c: 15.0 + k + wiggle for k, c in enumerate(VSTOXX_COLUMNS)}, index=idx)


def kinds(flags: pd.DataFrame) -> dict[tuple[str, str], str]:
    return {(r.column, r.date.strftime("%Y-%m-%d")): r.kind for r in flags.itertuples()}


class TestVstoxxSpikes:
    def test_one_day_spike_and_shared_moves(self):
        v = vstoxx_frame()
        v.iloc[3, v.columns.get_loc("V6I8")] += 8.0  # isolated: flagged
        v.iloc[6, v.columns.get_loc("V6I2")] -= 4.0  # short tenor, against V2TX: flagged
        v.iloc[8, :] += 5.0  # whole curve moves for one day, V6I4 included: nothing flagged on that date
        flags = health_mod.vstoxx_spike_flags(v)
        d = v.index.strftime("%Y-%m-%d")
        got = kinds(flags)
        assert got == {("V6I8", d[3]): "one_day", ("V6I2", d[6]): "one_day"}
        row = flags[flags["column"] == "V6I8"].iloc[0]
        assert row["reference"] == "V6I4" and row["value"] == pytest.approx(v["V6I8"].iloc[3]) and row["previous"] == pytest.approx(v["V6I8"].iloc[2])
        assert flags.loc[flags["column"] == "V6I2", "reference"].item() == "V2TX"

    def test_short_end_is_screened_against_v2tx(self):
        """A 1-3 month move shared by the 30-day index is not flagged on the sub-index, even when the 6-month index stayed put."""
        v = vstoxx_frame()
        for c in ("V2TX", "V6I1"):
            v.iloc[5, v.columns.get_loc(c)] += 4.0  # front of the curve jumps for a day (option expiry), V6I4 calm
        flags = health_mod.vstoxx_spike_flags(v)
        assert flags["column"].tolist() == ["V2TX"]  # V2TX itself is screened against V6I4; V6I1 moved with V2TX: not flagged
        v.iloc[5, v.columns.get_loc("V2TX")] -= 4.0  # V6I1 alone: flagged against V2TX
        assert set(zip(health_mod.vstoxx_spike_flags(v)["column"], health_mod.vstoxx_spike_flags(v)["reference"])) == {("V6I1", "V2TX")}
        assert health_mod.VSTOXX_SPIKE_REFERENCE == {"V2TX": "V6I4", "V6I1": "V2TX", "V6I2": "V2TX", "V6I3": "V2TX", "V6I4": "V2TX", "V6I5": "V6I4", "V6I6": "V6I4", "V6I7": "V6I4", "V6I8": "V6I4"}
        assert set(health_mod.VSTOXX_SHORT_END) | set(health_mod.VSTOXX_LONG_END) == set(VSTOXX_COLUMNS) and not set(health_mod.VSTOXX_SHORT_END) & set(health_mod.VSTOXX_LONG_END)

    def test_reference_of_v6i4_is_v2tx_and_v2tx_is_screened(self):
        v = vstoxx_frame()
        v.iloc[4, v.columns.get_loc("V6I4")] += 4.0
        v.iloc[7, v.columns.get_loc("V2TX")] += 4.0
        flags = health_mod.vstoxx_spike_flags(v)
        assert set(zip(flags["column"], flags["reference"])) == {("V6I4", "V2TX"), ("V2TX", "V6I4")}

    def test_two_day_run_is_flagged_but_not_a_lasting_move(self):
        v = vstoxx_frame(14)
        v.iloc[4:6, v.columns.get_loc("V6I6")] += 13.0  # two-day plateau (V6I6, January 2026)
        v.iloc[9:, v.columns.get_loc("V6I7")] += 6.0  # level shift that lasts: not a bad print
        flags = health_mod.vstoxx_spike_flags(v)
        d = v.index.strftime("%Y-%m-%d")
        assert kinds(flags) == {("V6I6", d[4]): "two_day_run", ("V6I6", d[5]): "two_day_run"}
        pair = flags.set_index("date")
        assert pair["previous"].tolist() == pytest.approx([v["V6I6"].iloc[3]] * 2) and pair["next"].tolist() == pytest.approx([v["V6I6"].iloc[6]] * 2)
        v = vstoxx_frame(14)
        v.iloc[4:7, v.columns.get_loc("V6I6")] += 13.0  # three days: beyond the screen
        assert health_mod.vstoxx_spike_flags(v).empty
        v = vstoxx_frame(14)
        v.iloc[4, v.columns.get_loc("V6I6")] += 6.0
        v.iloc[5, v.columns.get_loc("V6I6")] -= 6.0  # up then down: two one-day spikes, not a run
        assert set(kinds(health_mod.vstoxx_spike_flags(v)).values()) == {"one_day"}

    def test_two_day_run_is_judged_on_the_published_values_around_it(self):
        col = "V6I6"
        v = vstoxx_frame(14)
        j = v.columns.get_loc(col)
        v.iloc[4, j] += 3.0
        v.iloc[5, j] += 6.0
        v.iloc[6:8, j] = np.nan  # unpublished after the pair
        v.iloc[8, j] += 1.5  # the published value after the pair: day 4 is within 2.5 points of it, not a run
        flags = health_mod.vstoxx_spike_flags(v)
        d = v.index.strftime("%Y-%m-%d")
        assert kinds(flags) == {(col, d[5]): "one_day"}  # 3 above day 4, 4.5 above day 8
        row = flags.iloc[0]
        assert row["previous"] == pytest.approx(v[col].iloc[4]) and row["next"] == pytest.approx(v[col].iloc[8])
        v = vstoxx_frame(14)
        v.iloc[4, j] += 13.0
        v.iloc[5, j] = np.nan
        v.iloc[6, j] += 13.0  # two consecutive published values around an unpublished day
        flags = health_mod.vstoxx_spike_flags(v)
        assert kinds(flags) == {(col, d[4]): "two_day_run", (col, d[6]): "two_day_run"}
        assert flags["previous"].tolist() == pytest.approx([v[col].iloc[3]] * 2) and flags["next"].tolist() == pytest.approx([v[col].iloc[7]] * 2)

    def test_flagged_values_satisfy_the_rule_on_the_values_reported(self):
        """A property of every flag, whatever the data (this file runs in the refresh gate on live data)."""
        path = DATA_PROCESSED / "vstoxx_term_structure.csv"
        if not path.exists():
            pytest.skip("no processed vstoxx_term_structure.csv")
        frame = read_series(path)
        flags = health_mod.vstoxx_spike_flags(frame.set_index(pd.DatetimeIndex(frame["date"])).drop(columns="date"))
        done = flags[flags["kind"] != "suspect_unconfirmed"]
        if done.empty:
            pytest.skip("the processed VSTOXX file holds no confirmed spike flag: nothing to check the rule on")
        up, down = done["value"] - done["previous"], done["value"] - done["next"]
        tol = historical_terms.MAX_ONE_DAY_SPIKE_VOL_POINTS
        assert ((up.abs() > tol) & (down.abs() > tol) & (np.sign(up) == np.sign(down))).all()

    def test_latest_date_is_suspect_unconfirmed(self):
        v = vstoxx_frame()
        v.iloc[-1, v.columns.get_loc("V6I8")] += 7.0
        flags = health_mod.vstoxx_spike_flags(v)
        assert kinds(flags) == {("V6I8", v.index[-1].strftime("%Y-%m-%d")): "suspect_unconfirmed"} and np.isnan(flags["next"].iloc[0])
        v.iloc[-1, v.columns.get_loc("V6I4")] += 2.0  # the reference moved too: a market move, not flagged
        assert health_mod.vstoxx_spike_flags(v).empty
        v = vstoxx_frame()
        v.iloc[-1, v.columns.get_loc("V6I8")] += 2.0  # below the threshold
        assert health_mod.vstoxx_spike_flags(v).empty

    def test_rule_is_historical_terms_flag_vol_spikes(self, monkeypatch):
        calls = []
        original = historical_terms.flag_vol_spikes

        def spy(*args, **kwargs):
            calls.append(args[1] if len(args) > 1 else kwargs.get("columns"))
            return original(*args, **kwargs)

        monkeypatch.setattr(historical_terms, "flag_vol_spikes", spy)
        health_mod.vstoxx_spike_flags(vstoxx_frame())
        assert len(calls) == 8 * len(VSTOXX_COLUMNS)  # one-day, three run pairs, latest date: per column
        v = vstoxx_frame()
        v.iloc[3, v.columns.get_loc("V6I8")] += 3.0
        assert health_mod.vstoxx_spike_flags(v, tol=3.5).empty and not health_mod.vstoxx_spike_flags(v).empty

    # The flagged column and the reference V6I4 on the row before, of and after each known flag (vol points, 4 decimals,
    # STOXX files fetched 2026-10-26): the values the known flags turn on.
    PINNED_KNOWN_FLAGS = {
        ("V6I8", "2005-11-08"): ((18.4787, 12.3532, 18.3397), (15.9393, 15.828, 15.8673)),
        ("V6I8", "2005-11-18"): ((18.1866, 12.3179, 18.0636), (15.7954, 15.5928, 15.2432)),
        ("V6I8", "2007-12-03"): ((25.418, 40.7611, 24.9632), (22.3756, 22.1706, 22.6295)),
        ("V6I8", "2024-03-04"): ((19.5539, 25.3043, 19.6512), (15.2091, 15.1326, 15.8243)),
        ("V6I8", "2024-03-08"): ((19.2207, 32.0945, 20.0799), (15.416, 15.3286, 16.1227)),
        ("V6I8", "2025-01-16"): ((21.8127, 26.9749, 20.643), (18.6457, 18.1733, 18.1331)),
        ("V6I6", "2026-01-15"): ((21.3464, 34.5857, 33.3104), (20.3175, 19.7317, 20.0593)),
        ("V6I6", "2026-01-16"): ((34.5857, 33.3104, 22.5331), (19.7317, 20.0593, 21.4528)),
        ("V6I8", "2026-04-20"): ((25.4075, 32.0274, 26.3439), (21.3214, 22.6398, 23.3557)),
        ("V6I7", "2026-07-31"): ((26.0538, 30.102, 24.9263), (20.392, 20.0333, 19.1676)),
    }

    def test_known_bad_prints_of_the_processed_file(self):
        v = processed_vstoxx()
        if v.index.max() < pd.Timestamp("2026-10-23"):
            pytest.skip("processed VSTOXX file ends before 2026-10-23")
        v = v.loc[:"2026-10-23"]
        revised = []
        for (col, d), (pinned, pinned_ref) in self.PINNED_KNOWN_FLAGS.items():
            if pd.Timestamp(d) not in v.index:
                revised.append(f"{col} {d} (date gone)")
                continue
            i = v.index.get_loc(pd.Timestamp(d))
            seen, ref = v[col].iloc[i - 1 : i + 2].to_numpy(dtype=float), v["V6I4"].iloc[i - 1 : i + 2].to_numpy(dtype=float)
            if not (np.allclose(seen, pinned, rtol=0.0, atol=1e-4) and np.allclose(ref, pinned_ref, rtol=0.0, atol=1e-4)):
                revised.append(f"{col} {d}")
        if revised:
            pytest.skip(f"STOXX revised the VSTOXX values behind the known flags {', '.join(revised)}: the flags this test pins may be gone")
        flags = kinds(health_mod.vstoxx_spike_flags(v))
        known = {("V6I8", d): "one_day" for d in ("2005-11-08", "2005-11-18", "2007-12-03", "2024-03-04", "2024-03-08", "2025-01-16", "2026-04-20")}
        known |= {("V6I6", "2026-01-15"): "two_day_run", ("V6I6", "2026-01-16"): "two_day_run", ("V6I7", "2026-07-31"): "one_day"}
        assert set(known) == set(self.PINNED_KNOWN_FLAGS)
        assert {k: flags.get(k) for k in known} == known

    def test_a_spike_flag_the_cross_tenor_check_contradicts_is_annotated_not_dropped(self, tmp_path):
        """Low V6I6 prints on three days, two good days, one low day (October 2026 pattern): the spike screen flags the
        good pair; the cross-tenor check flags the low prints around it, so the pair is annotated as contradicted."""
        v = vstoxx_frame(14)
        j = v.columns.get_loc("V6I6")
        for k in (4, 5, 6, 9):
            v.iloc[k, j] -= 3.0
        d = v.index.strftime("%Y-%m-%d")
        spikes = health_mod.vstoxx_spike_flags(v)
        contradicted = health_mod.spikes_contradicted_by_cross_tenor(spikes, health_mod.vstoxx_cross_tenor_flags(v), v)
        assert dict(zip(spikes["date"].dt.strftime("%Y-%m-%d"), contradicted)) == {d[7]: True, d[8]: True, d[9]: False}  # d[9] is low itself
        e, t = TestSx5tReversals().closes()
        write_processed(tmp_path, v, e, t)
        entry = health_mod.data_quality_checks(tmp_path)["vstoxx_spikes"]
        assert not entry["passed"] and entry["n_flags"] == 3 and entry["n_contradicted_by_cross_tenor"] == 2  # kept, annotated
        assert [r["contradicted_by_cross_tenor"] for r in entry["recent"]] == [True, True, False]
        assert "contradicted by vstoxx_cross_tenor" in entry["detail"] and f"V6I6 {d[7]}, V6I6 {d[8]}" in entry["detail"]
        assert not health_mod.spikes_contradicted_by_cross_tenor(spikes.iloc[0:0], health_mod.vstoxx_cross_tenor_flags(v), v).any()
        v2 = vstoxx_frame(14)
        v2.iloc[3, v2.columns.get_loc("V6I8")] += 8.0  # an end tenor: never tested by the cross-tenor check, never contradicted
        s2 = health_mod.vstoxx_spike_flags(v2)
        assert len(s2) == 1 and not health_mod.spikes_contradicted_by_cross_tenor(s2, health_mod.vstoxx_cross_tenor_flags(v2), v2).any()


# VSTOXX cross-tenor consistency
def total_variance_vol(t: float, t_lo: float, s_lo: float, t_hi: float, s_hi: float) -> float:
    """Vol points at t from sigma^2 T linear in T between (t_lo, s_lo) and (t_hi, s_hi), tenors in years."""
    w_lo, w_hi = (s_lo / 100) ** 2 * t_lo, (s_hi / 100) ** 2 * t_hi
    return 100 * np.sqrt((w_lo + (w_hi - w_lo) * (t - t_lo) / (t_hi - t_lo)) / t)


def processed_vstoxx() -> pd.DataFrame:
    path = DATA_PROCESSED / "vstoxx_term_structure.csv"
    if not path.exists():
        pytest.skip("no processed vstoxx_term_structure.csv")
    frame = read_series(path)
    return frame.set_index(pd.DatetimeIndex(frame["date"])).drop(columns="date")


class TestVstoxxCrossTenor:
    def test_calm_curve_is_not_flagged_and_end_tenors_are_never_tested(self):
        flags = health_mod.vstoxx_cross_tenor_flags(vstoxx_frame(20))
        assert flags.empty and list(flags.columns)[:3] == ["date", "column", "kind"]
        v = vstoxx_frame(20)
        v.iloc[5, v.columns.get_loc("V2TX")] += 9.0  # V2TX is not part of the cross-section
        v.iloc[6, v.columns.get_loc("V6I1")] -= 6.0  # an end tenor: not tested, and kept off V6I2
        v.iloc[7, v.columns.get_loc("V6I8")] += 8.0  # an end tenor: not tested, and kept off V6I7 (V6I8 spikes of 2024-03-04/08)
        v.iloc[8, v.columns.get_loc("V6I8")] += 3.0
        assert health_mod.vstoxx_cross_tenor_flags(v).empty
        assert health_mod.VSTOXX_TERM_STRUCTURE == tuple(c for c in VSTOXX_COLUMNS if c != "V2TX")
        inner = set(health_mod.VSTOXX_TERM_STRUCTURE[1:-1])
        assert set(health_mod.VSTOXX_CROSS_TENOR_LONG_END) | set(health_mod.VSTOXX_CROSS_TENOR_SHORT_END) == inner
        assert not set(health_mod.VSTOXX_CROSS_TENOR_LONG_END) & set(health_mod.VSTOXX_CROSS_TENOR_SHORT_END)

    def test_a_wrong_value_is_flagged_whatever_its_duration(self):
        v = vstoxx_frame(20)
        v.iloc[4:16, v.columns.get_loc("V6I6")] -= 3.0  # twelve days below its neighbours (V6I6, 22 Sep - 7 Oct 2026)
        d = v.index.strftime("%Y-%m-%d")
        flags = health_mod.vstoxx_cross_tenor_flags(v)
        assert kinds(flags) == {("V6I6", d[k]): "low" for k in range(4, 16)}
        assert health_mod.vstoxx_spike_flags(v).empty  # the time-series screen sees nothing in a run of three days or more
        assert (flags["lower"] == "V6I5").all() and (flags["upper"] == "V6I7").all()
        episodes = health_mod.cross_tenor_episodes(flags, v)
        assert len(episodes) == 1 and episodes.iloc[0]["n_dates"] == 12 and episodes.iloc[0]["first"] == v.index[4] and episodes.iloc[0]["last"] == v.index[15]

    def test_october_2026_pattern_names_the_low_prints_not_the_good_days_between(self):
        """Low V6I6 on three days, two good days, one low day: the spike screen flags the good pair and misses the run."""
        v = vstoxx_frame(14)
        j = v.columns.get_loc("V6I6")
        for k in (4, 5, 6, 9):
            v.iloc[k, j] -= 3.0
        d = v.index.strftime("%Y-%m-%d")
        assert kinds(health_mod.vstoxx_spike_flags(v)) == {("V6I6", d[7]): "two_day_run", ("V6I6", d[8]): "two_day_run", ("V6I6", d[9]): "one_day"}
        flags = health_mod.vstoxx_cross_tenor_flags(v)
        assert kinds(flags) == {("V6I6", d[k]): "low" for k in (4, 5, 6, 9)}
        episodes = health_mod.cross_tenor_episodes(flags, v)
        assert episodes["n_dates"].tolist() == [3, 1] and episodes["first"].tolist() == [v.index[4], v.index[9]]

    def test_neighbours_of_a_wrong_tenor_are_not_flagged(self):
        """A wrong V6I5 shifts the interpolation of V6I4 and V6I6 by more than the tolerance: only V6I5 is named."""
        v = vstoxx_frame(14)
        v.iloc[5, v.columns.get_loc("V6I5")] += 4.0
        v.iloc[9, v.columns.get_loc("V6I3")] -= 5.0
        d = v.index.strftime("%Y-%m-%d")
        x = v.iloc[5]
        assert x["V6I4"] - total_variance_vol(0.5, 0.25, x["V6I3"], 0.75, x["V6I5"]) < -health_mod.CROSS_TENOR_VOL_POINTS  # contaminated
        assert x["V6I6"] - total_variance_vol(1.0, 0.75, x["V6I5"], 1.5, x["V6I7"]) < -health_mod.CROSS_TENOR_VOL_POINTS
        assert kinds(health_mod.vstoxx_cross_tenor_flags(v)) == {("V6I5", d[5]): "high", ("V6I3", d[9]): "low"}

    def test_interpolation_is_linear_in_total_variance_between_published_neighbours(self):
        v = vstoxx_frame(14)
        v.iloc[3, v.columns.get_loc("V6I6")] -= 3.0
        v.iloc[6, v.columns.get_loc("V6I6")] -= 3.0
        v.iloc[6, v.columns.get_loc("V6I7")] = np.nan  # unpublished: V6I8 is the upper neighbour
        v.iloc[10, v.columns.get_loc("V6I7")] = 0.0  # non-positive counts as unpublished: nothing to flag
        flags = health_mod.vstoxx_cross_tenor_flags(v).set_index("date")
        assert list(flags.index) == [v.index[3], v.index[6]]
        r3, r6 = flags.loc[v.index[3]], flags.loc[v.index[6]]
        x3, x6 = v.iloc[3], v.iloc[6]
        assert (r3["lower"], r3["upper"], r6["lower"], r6["upper"]) == ("V6I5", "V6I7", "V6I5", "V6I8")
        assert r3["interpolated"] == pytest.approx(total_variance_vol(1.0, 0.75, x3["V6I5"], 1.5, x3["V6I7"]), abs=1e-12)
        assert r6["interpolated"] == pytest.approx(total_variance_vol(1.0, 0.75, x6["V6I5"], 2.0, x6["V6I8"]), abs=1e-12)
        assert r3["deviation"] == pytest.approx(r3["value"] - r3["interpolated"]) and r6["upper_value"] == pytest.approx(x6["V6I8"])
        linear_in_vol = x3["V6I5"] + (x3["V6I7"] - x3["V6I5"]) / 3.0
        assert abs(r3["interpolated"] - linear_in_vol) > 1e-3  # not an interpolation in vol

    def test_curve_wide_moves_and_smooth_shapes_are_not_flagged(self):
        v = vstoxx_frame(14)
        v.iloc[6, :] += 6.0  # the whole curve for one day
        tenors = np.array([health_mod_tenor(c) for c in health_mod.VSTOXX_TERM_STRUCTURE])
        v0, theta, kappa = 0.45**2, 0.25**2, 2.0  # stressed, inverted curve: expected variance of a mean-reverting model
        w = theta * tenors + (v0 - theta) * (1 - np.exp(-kappa * tenors)) / kappa
        v.iloc[9, [v.columns.get_loc(c) for c in health_mod.VSTOXX_TERM_STRUCTURE]] = 100 * np.sqrt(w / tenors)
        assert health_mod.vstoxx_cross_tenor_flags(v).empty

    def test_latest_date_needs_no_next_print_and_parameters_are_honoured(self):
        v = vstoxx_frame(12)
        v.iloc[-1, v.columns.get_loc("V6I6")] -= 3.0
        flags = health_mod.vstoxx_cross_tenor_flags(v)
        assert kinds(flags) == {("V6I6", v.index[-1].strftime("%Y-%m-%d")): "low"}
        assert health_mod.vstoxx_cross_tenor_flags(v, tol=3.5).empty
        assert health_mod.vstoxx_cross_tenor_flags(v, isolation=0.0).empty  # neighbours never exactly on the curve
        with pytest.raises(ValueError):
            health_mod.vstoxx_cross_tenor_flags(pd.concat([v, v.iloc[[0]]]))

    # V6I5, V6I6, V6I7 of the processed file on the dates the October 2026 assertions turn on (STOXX files fetched 2026-10-26)
    PINNED_OCTOBER_2026 = {
        "2026-10-14": (21.4322, 19.9055, 22.049),
        "2026-10-19": (21.5215, 22.3528, 21.9638),
        "2026-10-20": (21.6558, 22.4797, 22.31),
        "2026-10-21": (21.2661, 19.7179, 22.0186),
    }

    def test_real_data_name_the_october_2026_v6i6_low_prints(self):
        """On the processed file: V6I6 low on 14-16 and 21 Oct 2026 (and 22 Sep - 7 Oct), in line on 19-20 Oct."""
        v = processed_vstoxx()
        if v.index.max() < pd.Timestamp("2026-10-23"):
            pytest.skip("processed VSTOXX file ends before 2026-10-23")
        v = v.loc[:"2026-10-23"]
        try:
            seen = {d: v.loc[d, ["V6I5", "V6I6", "V6I7"]].to_numpy(dtype=float) for d in self.PINNED_OCTOBER_2026}
        except KeyError as e:
            pytest.skip(f"a pinned October 2026 date is no longer in the processed VSTOXX file: {e}")
        revised = [d for d, x in seen.items() if not np.allclose(x, self.PINNED_OCTOBER_2026[d], rtol=0.0, atol=1e-4)]
        if revised:
            pytest.skip(f"STOXX revised V6I5..V6I7 on {', '.join(revised)}: the October 2026 pattern this test pins is gone")
        flags = health_mod.vstoxx_cross_tenor_flags(v)
        got = kinds(flags)
        low = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-09-22", "2026-10-07")] + ["2026-10-14", "2026-10-15", "2026-10-16", "2026-10-21"]
        assert {d: got.get(("V6I6", d)) for d in low} == {d: "low" for d in low}
        for d in ("2026-10-08", "2026-10-09", "2026-10-12", "2026-10-13", "2026-10-19", "2026-10-20", "2026-10-22", "2026-10-23"):
            assert ("V6I6", d) not in got, d
        recent = flags[flags["date"] >= pd.Timestamp("2026-09-22")]  # to 2026-10-23 (frame cut above)
        assert set(recent["column"]) == {"V6I6"}  # the neighbours V6I5 and V6I7 are not blamed
        assert got.get(("V6I6", "2026-01-15")) == "high" and got.get(("V6I7", "2026-07-31")) == "high"
        assert ("V6I7", "2024-03-04") not in got and ("V6I7", "2024-03-08") not in got  # V6I8 spikes, an end tenor
        spikes = kinds(health_mod.vstoxx_spike_flags(v))
        assert spikes.get(("V6I6", "2026-10-19")) == "two_day_run" and ("V6I6", "2026-10-14") not in spikes  # the good pair is flagged by the spike screen; the low print of 14 Oct is not

    def test_report_lists_the_runs_of_the_recent_window(self, tmp_path):
        v = vstoxx_frame(40)
        j = v.columns.get_loc("V6I6")
        for k in (30, 31, 32, 35):
            v.iloc[k, j] -= 3.0
        v.iloc[2, v.columns.get_loc("V6I2")] += 3.0  # short end, old
        e, t = TestSx5tReversals().closes()
        write_processed(tmp_path, v, e, t)
        q = health_mod.data_quality_checks(tmp_path, recent_days=15)
        cross, short = q["vstoxx_cross_tenor"], q["vstoxx_cross_tenor_short_end"]
        d = v.index.strftime("%Y-%m-%d")
        assert not cross["passed"] and cross["informational"] and cross["n_flags"] == 4 and cross["n_episodes"] == 2
        assert cross["by_column"] == {"V6I6": {"low": 4}} and cross["columns"] == list(health_mod.VSTOXX_CROSS_TENOR_LONG_END)
        assert cross["tolerance_vol_points"] == health_mod.CROSS_TENOR_VOL_POINTS and cross["isolation_ratio"] == health_mod.CROSS_TENOR_ISOLATION
        assert f"V6I6 low {d[30]}..{d[32]} (3 dates); V6I6 low {d[35]} (1 date)" in cross["detail"]
        assert cross["detail"].startswith("4 cross-tenor VSTOXX outliers (V6I4, V6I5, V6I6, V6I7) in 2 runs over the whole history")
        assert [r["date"] for r in cross["recent"]] == [d[k] for k in (30, 31, 32, 35)] and [r["n_dates"] for r in cross["recent_episodes"]] == [3, 1]
        assert "flags" not in cross and "episodes" not in cross
        assert short["passed"] and short["n_flags"] == 1 and short["by_column"] == {"V6I2": {"high": 1}} and "none in the last 15 days" in short["detail"]
        full = health_mod.data_quality_checks(tmp_path, details=True)["vstoxx_cross_tenor"]
        assert len(full["flags"]) == 4 and len(full["episodes"]) == 2
        rows = {r["check"]: r for r in health_check.quality_rows(q)}
        assert rows["quality vstoxx_cross_tenor"]["informational"] and not rows["quality vstoxx_cross_tenor"]["ok"]


def health_mod_tenor(column: str) -> float:
    """Nominal tenor in years of a VSTOXX column (the cross-tenor check reads historical_terms.VOL_TENOR_MONTHS)."""
    return historical_terms.VOL_TENOR_MONTHS[column] / 12.0


class TestSx5tReversals:
    def closes(self) -> tuple[pd.Series, pd.Series]:
        idx = pd.bdate_range("2001-03-01", periods=10)
        e = pd.Series(4000.0 * np.exp(0.002 * np.arange(10)), index=idx)
        return e, e * 1.25

    def test_excursion_that_reverses_is_flagged_with_both_dates(self):
        e, t = self.closes()
        t.iloc[3] *= np.exp(0.015)  # bad SX5T print: y up 1.5%, back down the next day
        t.iloc[6:] *= np.exp(0.004)  # ex-dividend rise of y that lasts: not a reversal
        e.iloc[8] *= np.exp(0.003)  # SX5E bad print: y dips 0.3% and recovers
        out = health_mod.sx5t_sx5e_reversals(e, t)
        assert out["date"].tolist() == [e.index[3], e.index[8]] and out["direction"].tolist() == ["up", "down"]
        assert out["next_date"].iloc[0] == e.index[4] and out["move"].iloc[0] == pytest.approx(0.015) and out["reversal"].iloc[0] == pytest.approx(-0.015)

    def test_gaps_are_not_compared(self):
        e, t = self.closes()
        t.iloc[3] *= np.exp(0.015)
        t = t.drop(t.index[[2, 4]])  # neighbours missing: the common dates around it are close enough
        assert len(health_mod.sx5t_sx5e_reversals(e, t)) == 1
        e, t = self.closes()
        t.iloc[5] *= np.exp(0.015)
        t = t.drop(t.index[[1, 2, 3, 4]])  # the previous common date is 7 days back: within the limit
        assert len(health_mod.sx5t_sx5e_reversals(e, t, max_gap_days=6)) == 0 and len(health_mod.sx5t_sx5e_reversals(e, t, max_gap_days=7)) == 1

    # SX5E (official STOXX file) and SX5T (Yahoo SX5T.Z, frozen) closes the 2001 reversals turn on, processed files of 2026-10-26
    PINNED_2001 = {
        "2001-03-02": (4300.35, 5438.91),
        "2001-03-05": (4347.4, 5582.17),
        "2001-03-06": (4412.11, 5580.25),
        "2001-11-09": (3665.78, 4697.17),
        "2001-11-12": (3567.55, 4798.21),
        "2001-11-13": (3717.98, 4764.06),
    }

    def test_yahoo_bad_prints_of_2001(self):
        """Runs in the refresh gate on live data: a vendor revision of the pinned closes skips it instead of failing."""
        paths = [DATA_PROCESSED / f"{n}_history.csv" for n in ("sx5e", "sx5t")]
        if not all(p.exists() for p in paths):
            pytest.skip("no processed SX5E / SX5T history")
        e, t = (read_series(p).set_index("date")["close"] for p in paths)
        revised = [d for d, (pe, pt) in self.PINNED_2001.items() if pd.Timestamp(d) not in e.index or pd.Timestamp(d) not in t.index or abs(e[d] - pe) > 1e-6 or abs(t[d] - pt) > 1e-6]
        if revised:
            pytest.skip(f"SX5E or SX5T closes revised on {', '.join(revised)}: the 2001 reversals this test pins may be gone")
        out = health_mod.sx5t_sx5e_reversals(e, t)
        dips = dict(zip(out["next_date"].dt.strftime("%Y-%m-%d"), out["reversal"]))
        assert dips["2001-11-13"] == pytest.approx(-0.048, abs=5e-4) and dips["2001-03-06"] == pytest.approx(-0.015, abs=5e-4)


# Reporting: informational, never blocking
def write_processed(folder: Path, vstoxx: pd.DataFrame, sx5e: pd.Series, sx5t: pd.Series) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    store.write_series(folder / "vstoxx_term_structure.csv", vstoxx.reset_index(), store.CONTRACTS["vstoxx_term_structure"])
    for name, s in (("sx5e_history", sx5e), ("sx5t_history", sx5t)):
        store.write_series(folder / f"{name}.csv", pd.DataFrame({"date": s.index, "close": s.to_numpy(), "source": "yahoo"}), store.CONTRACTS[name])


def empty_revision_log(folder: Path) -> None:
    """The build_checks.json a build writes when no vendor revision was ever recorded."""
    build.record_revisions(store.MergeResult("x.csv", 0, 0, 0, 0, 0, 0, False, None, None), {}, {}, folder)


class TestReporting:
    def test_data_quality_checks_are_informational(self, tmp_path):
        v = vstoxx_frame()
        v.iloc[3, v.columns.get_loc("V6I8")] += 8.0
        v.iloc[-1, v.columns.get_loc("V6I7")] += 8.0
        v.iloc[4, v.columns.get_loc("V6I3")] -= 5.0
        e, t = TestSx5tReversals().closes()
        write_processed(tmp_path, v, e, t)
        empty_revision_log(tmp_path)
        q = health_mod.data_quality_checks(tmp_path, recent_days=3)
        assert set(q) == {
            "vstoxx_spikes", "vstoxx_spikes_short_end", "vstoxx_cross_tenor", "vstoxx_cross_tenor_short_end", "sx5t_sx5e_reversals", "vendor_revisions"
        } and all(e["informational"] for e in q.values())
        vs = q["vstoxx_spikes"]
        assert not vs["passed"] and vs["n_flags"] == 2 and vs["by_column"] == {"V6I7": {"suspect_unconfirmed": 1}, "V6I8": {"one_day": 1}}
        assert "suspect, unconfirmed: V6I7" in vs["detail"] and [r["column"] for r in vs["recent"]] == ["V6I7"] and "flags" not in vs
        assert "2 suspected VSTOXX bad prints" in vs["detail"] and "whole history" in vs["detail"]
        assert len(health_mod.data_quality_checks(tmp_path, details=True)["vstoxx_spikes"]["flags"]) == 2
        short = q["vstoxx_spikes_short_end"]  # one old flag only (2026-01-09, last date 2026-01-20): passed, counted
        assert short["passed"] and short["n_flags"] == 1 and short["by_column"] == {"V6I3": {"one_day": 1}} and short["reference"]["V6I3"] == "V2TX"
        assert "1 suspected VSTOXX bad prints" in short["detail"] and "none in the last 3 days" in short["detail"]
        assert not health_mod.data_quality_checks(tmp_path, recent_days=31)["vstoxx_spikes_short_end"]["passed"]  # within 31 days: noted
        assert q["sx5t_sx5e_reversals"]["passed"] and q["sx5t_sx5e_reversals"]["n_flags"] == 0
        assert q["vendor_revisions"]["passed"] and q["vendor_revisions"]["n_flags"] == 0
        cross = q["vstoxx_cross_tenor"]  # the V6I7 print of the last date is out of line; the V6I8 spike (an end tenor) is not tested
        assert not cross["passed"] and cross["n_flags"] == 1 and cross["by_column"] == {"V6I7": {"high": 1}} and cross["recent"][0]["column"] == "V6I7"
        cross_short = q["vstoxx_cross_tenor_short_end"]  # the V6I3 print of row 4 (old in a 3-day window)
        assert cross_short["passed"] and cross_short["n_flags"] == 1 and cross_short["by_column"] == {"V6I3": {"low": 1}}

    def test_old_flags_alone_pass_the_check(self, tmp_path):
        """passed judges the recent window: a check is not noted forever by one bad print years ago."""
        v = vstoxx_frame(60)
        v.iloc[3, v.columns.get_loc("V6I8")] += 8.0
        e, t = TestSx5tReversals().closes()
        write_processed(tmp_path, v, e, t)
        vs = health_mod.data_quality_checks(tmp_path)["vstoxx_spikes"]
        assert vs["passed"] and vs["n_flags"] == 1 and vs["recent"] == [] and vs["recent_days"] == health_mod.QUALITY_RECENT_DAYS == 31

    def test_vendor_revisions_are_noted_while_recent(self, tmp_path):
        result = store.MergeResult(
            "basket_closes.csv", 12, 12, 0, 12, 0, 0, True, "2026-09-01", "2026-09-16",
            ({"group_column": "ticker", "group": "TTE.PA", "kind": "whole_group_replacement", "rows_on_disk": 12, "rows_revised": 12, "share": 1.0,
              "first_revised_date": "2026-09-01", "last_revised_date": "2026-09-16", "max_abs_relative_change": 0.75},),
        )
        import autocall.data.build as build_mod

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(build_mod, "today_utc", lambda: date(2026, 10, 27))
            build.record_revisions(result, {"TTE.PA": "TTE.PA"}, {"TTE.PA": "2026-10-27"}, tmp_path)
        q = health_mod.revisions_quality(tmp_path, today=date(2026, 11, 2))
        assert not q["passed"] and q["informational"] and q["n_flags"] == 1 and q["n_whole_series_replacements"] == 1
        assert "TTE.PA 12 of 12 rows (whole_group_replacement" in q["detail"] and q["last_date"] == "2026-10-27"
        later = health_mod.revisions_quality(tmp_path, today=date(2026, 12, 15))
        assert later["passed"] and later["n_flags"] == 1 and "1 vendor revisions recorded" in later["detail"]
        assert health_mod.data_quality_checks(tmp_path / "nowhere")["vendor_revisions"]["detail"].startswith("not run")

    def test_basket_freshness_is_its_stalest_ticker(self, tmp_path):
        path = tmp_path / "basket_closes.csv"
        path.write_text("date,ticker,close,source\n2026-09-01,B,2.0,yahoo\n2026-10-23,A,1.1,yahoo\n")
        r = health_mod.series_freshness(path, store.CONTRACTS["basket_closes"], today=DAY)
        assert not r["ok"] and r["last_date"] == "2026-09-01" and "stalest ticker B" in r["detail"]
        rows = {x["check"]: x for x in health_check.series_rows(tmp_path, DAY)}
        assert "series basket_closes" in rows and not rows["series basket_closes"]["ok"] and "stalest ticker B" in rows["series basket_closes"]["detail"]
        assert set(health_mod.processed_series_freshness(tmp_path, DAY)) == set(store.CONTRACTS) and "basket_closes" in store.CONTRACTS

    def test_vstoxx_and_ecb_freshness_is_their_stalest_series(self, tmp_path):
        """A VSTOXX sub-index no longer published (its column empty while the others go on) or an ECB curve no longer
        served is as stale as its last value; a tie (every series on the same last date) gives the plain `N rows, ...` text.
        """
        days = pd.bdate_range("2026-08-03", "2026-10-23")
        v = pd.DataFrame({"date": days, **{c: 20.0 + i for i, c in enumerate(VSTOXX_COLUMNS)}})
        rows = [(d, c, t, 0.02) for d in days for c in ("aaa", "all") for t in (1.0, 5.0)]
        yc = pd.DataFrame(rows, columns=["date", "curve", "tenor_years", "zero_rate"])
        fresh_text = health_mod.freshness(date(2026, 10, 23), DAY)[1]
        for name, frame, stop, label in (
            ("vstoxx_term_structure", v, lambda f: f.assign(V6I4=f["V6I4"].where(f["date"] <= "2026-08-31")), "stalest column V6I4"),
            ("ecb_yield_curve", yc, lambda f: f[(f["curve"] != "all") | (f["date"] <= "2026-08-31")], "stalest curve all"),
        ):
            path, contract = tmp_path / f"{name}.csv", store.CONTRACTS[name]
            frame.to_csv(path, index=False, date_format="%Y-%m-%d")
            tie = health_mod.series_freshness(path, contract, today=DAY)
            assert tie["ok"] and tie["detail"] == f"{len(frame)} rows, {fresh_text}"  # the plain text
            stopped = stop(frame)
            stopped.to_csv(path, index=False, date_format="%Y-%m-%d")
            r = health_mod.series_freshness(path, contract, today=DAY)
            assert not r["ok"] and r["last_date"] == "2026-08-31" and f"{label}: last date 2026-08-31 is" in r["detail"], r
            row = {x["check"]: x for x in health_check.series_rows(tmp_path, DAY)}[f"series {name}"]
            assert not row["ok"] and label in row["detail"]

    def test_basket_freshness_judges_the_basket_tickers_only(self, tmp_path):
        """A ticker retired from autocall.analysis.config.BASKET keeps its rows (never deleted) but is named, not judged;
        a ticker of the basket that stops is still the stalest."""
        from autocall.analysis.config import BASKET

        path, contract = tmp_path / "basket_closes.csv", store.CONTRACTS["basket_closes"]

        def write(last: dict[str, str]) -> None:
            rows = sorted([(d, t) for t, d in last.items()] + [("2021-03-01", "FP.PA")])
            path.write_text("date,ticker,close,source\n" + "".join(f"{d},{t},100.0,yahoo\n" for d, t in rows))

        write({t: "2026-10-23" for t in BASKET})
        r = health_mod.series_freshness(path, contract, today=DAY)
        assert r["ok"] and r["last_date"] == "2026-10-23" and f"all {len(BASKET)} tickers (not in the basket, not judged: FP.PA)" in r["detail"], r
        write({**{t: "2026-10-23" for t in BASKET}, BASKET[-1]: "2026-09-01"})
        r = health_mod.series_freshness(path, contract, today=DAY)
        assert not r["ok"] and r["last_date"] == "2026-09-01" and f"stalest ticker {BASKET[-1]} (not in the basket, not judged: FP.PA)" in r["detail"], r
        assert health_mod.series_last_date(read_series(path, contract), basket=("A", "B"))[1].startswith("stalest ticker FP.PA")  # no basket ticker held: all judged

    def test_a_check_that_cannot_run_is_reported_not_raised(self, tmp_path):
        q = health_mod.data_quality_checks(tmp_path / "nowhere")
        assert all(not e["passed"] and e["informational"] and e["detail"].startswith("not run") for e in q.values())

    def test_health_check_shows_noted_rows_without_failing(self, tmp_path):
        v = vstoxx_frame()
        v.iloc[3, v.columns.get_loc("V6I8")] += 8.0
        e, t = TestSx5tReversals().closes()
        write_processed(tmp_path, v, e, t)
        report = {"ok": True, "checked_at": "now", "rows": [health_check.row("snapshot", True, "fresh")]}
        report["rows"] += health_check.quality_rows(health_mod.data_quality_checks(tmp_path))
        names = {r["check"]: r for r in report["rows"]}
        assert names["quality vstoxx_spikes"]["informational"] and not names["quality vstoxx_spikes"]["ok"]
        table = health_check.format_table(report)
        assert "noted" in table and "FAIL" not in table.replace("overall: ok", "")
        full = health_check.collect(network=False, processed=tmp_path, results=tmp_path, today=DAY)
        assert "quality" in full and {r["check"] for r in full["rows"]} >= {"quality vstoxx_spikes", "quality sx5t_sx5e_reversals"}
        assert not full["ok"]  # no snapshot, series or refresh status in tmp_path: those rows fail

    def test_noted_rows_alone_keep_the_verdict_and_the_exit_code(self, tmp_path, monkeypatch, capsys):
        v = vstoxx_frame()
        v.iloc[3, v.columns.get_loc("V6I8")] += 8.0
        e, t = TestSx5tReversals().closes()
        t.iloc[3] *= np.exp(0.015)
        write_processed(tmp_path, v, e, t)
        empty_revision_log(tmp_path)
        monkeypatch.setattr(health_check, "snapshot_row", lambda processed, today: health_check.row("snapshot", True, "fresh"))
        monkeypatch.setattr(health_check, "series_rows", lambda processed, today: [health_check.row("series x", True, "fresh")])
        # the docs and consistency rows read results/ and the documents: stubbed like the others
        monkeypatch.setattr(health_check, "refresh_row", lambda *args, **kwargs: health_check.row("refresh", True, "ok"))
        monkeypatch.setattr(health_check, "docs_row", lambda *args, **kwargs: health_check.row("docs", True, "no stale banner"))
        monkeypatch.setattr(health_check, "consistency_row", lambda *args, **kwargs: health_check.row("consistency", True, "agree"))
        report = health_check.collect(network=False, processed=tmp_path, results=tmp_path, today=DAY)
        quality = {r["check"]: r for r in report["rows"] if r["check"].startswith("quality")}
        noted = sorted(k for k, r in quality.items() if not r["ok"])
        assert len(quality) == 6 and noted == ["quality sx5t_sx5e_reversals", "quality vstoxx_spikes"] and report["ok"]  # V6I8 spike: no cross-tenor flag
        original = health_check.collect
        monkeypatch.setattr(health_check, "collect", lambda **kw: original(**kw, processed=tmp_path, results=tmp_path, today=DAY))
        assert health_check.main(["--no-network"]) == 0
        out = capsys.readouterr().out
        assert out.count("noted") == 2 and "overall: ok" in out and "FAIL" not in out
        monkeypatch.setattr(health_check, "snapshot_row", lambda processed, today: health_check.row("snapshot", False, "stale"))
        assert health_check.main(["--no-network"]) == 1  # a non-informational failure still fails the exit code


def test_snapshot_age_counts_to_the_utc_day(monkeypatch):
    from autocall.market.snapshot import MarketSnapshot, processed_path

    path = processed_path(date(2026, 10, 23))
    if not path.exists():
        pytest.skip("no processed market_20261023.json")
    snap = MarketSnapshot.from_json(path)
    monkeypatch.setattr(store, "today_utc", lambda: date(2026, 10, 26))
    assert snap.age_business_days() == 1 and snap.age_business_days(as_of=date(2026, 11, 9)) == 11
    monkeypatch.setattr(store, "today_utc", lambda: date(2026, 11, 9))
    assert snap.is_stale() and not snap.is_stale(threshold=11)


def test_snapshot_age_is_the_data_layer_count_on_weekends_and_holidays():
    from autocall.market import snapshot

    days = pd.date_range("2026-12-17", "2027-01-08").date  # Christmas, New Year and four weekends
    for start in days[::3]:
        for end in days:
            assert snapshot.business_days_between(start, end) == health_mod.business_days_between(start, end), (start, end)
    friday, saturday = date(2026, 10, 23), date(2026, 10, 24)
    assert snapshot.business_days_between(friday, saturday) == 0 and snapshot.business_days_between(friday, date(2026, 10, 26)) == 1
    ok, _ = health_mod.freshness(date(2026, 10, 9), saturday)  # 10 business days: at the limit for both
    assert ok and snapshot.business_days_between(date(2026, 10, 9), saturday) == 10


# Transport: a truncated body or a garbled status line is retried
class CutBody:
    """What urlopen returns when the connection drops after the headers: read() raises IncompleteRead."""

    status, headers = 200, {"Content-Type": "application/json"}

    def __init__(self, body: bytes | None = None):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self) -> bytes:
        if self.body is None:
            raise http_client.IncompleteRead(b'{"head', 1000)
        return self.body

    def geturl(self) -> str:
        return "https://example.invalid/x"


class TestTransportRetries:
    """IncompleteRead and BadStatusLine are http.client.HTTPException, not OSError: they are retried like a connection
    error, TransportError after MAX_ATTEMPTS."""

    @pytest.mark.parametrize("failure", ["incomplete_read", "bad_status_line"])
    def test_a_cut_body_or_a_bad_status_line_is_retried_then_a_transport_error(self, monkeypatch, failure):
        calls: list[str] = []

        def urlopen(req, timeout=None, context=None):
            calls.append(req.full_url)
            if failure == "bad_status_line":
                raise http_client.BadStatusLine("garbage")
            return CutBody()

        monkeypatch.setattr(http.urllib.request, "urlopen", urlopen)
        with pytest.raises(http.TransportError, match=f"no response after {http.MAX_ATTEMPTS} attempts"):
            http.http_get("https://example.invalid/x", sleep=lambda s: None)
        assert len(calls) == http.MAX_ATTEMPTS == 3

    def test_the_attempt_after_a_cut_body_returns_the_complete_answer(self, monkeypatch):
        answers = iter([CutBody(), CutBody(b'{"ok": true}')])
        monkeypatch.setattr(http.urllib.request, "urlopen", lambda req, timeout=None, context=None: next(answers))
        r = http.http_get("https://example.invalid/x", sleep=lambda s: None)
        assert r.ok and r.content == b'{"ok": true}' and r.content_type == "application/json"

    @pytest.mark.parametrize("code", [503, 404])
    def test_an_error_answer_whose_body_is_cut_keeps_its_status(self, monkeypatch, code):
        """A 4xx/5xx body cut short must not raise IncompleteRead out of http_get: the status is kept with an empty body,
        a 503 is retried (the next attempt answers), a 404 returned.
        """
        import email.message
        import io
        import urllib.error

        class CutErrorBody(io.BytesIO):
            def read(self, *args):
                raise http_client.IncompleteRead(b"<ht", 500)

        def error() -> urllib.error.HTTPError:
            headers = email.message.Message()
            headers["Content-Type"] = "text/html"
            return urllib.error.HTTPError("https://example.invalid/x", code, "error", headers, CutErrorBody())

        answers = iter([error(), CutBody(b'{"ok": true}')])

        def urlopen(req, timeout=None, context=None):
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(http.urllib.request, "urlopen", urlopen)
        r = http.http_get("https://example.invalid/x", sleep=lambda s: None)
        if code >= 500:
            assert r.ok and r.content == b'{"ok": true}'
        else:
            assert r.status == 404 and r.content == b"" and r.content_type == "text/html"


# TLS: certifi is a declared dependency, not replaced by the system store
class TestCertifi:
    def test_context_verifies_against_the_certifi_bundle_only(self):
        import certifi

        http.ssl_context.cache_clear()
        ctx = http.ssl_context()
        bundle = Path(certifi.where()).read_text(encoding="ascii", errors="replace").count("BEGIN CERTIFICATE")
        assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname and len(ctx.get_ca_certs()) == bundle > 0
        assert http.ssl_context() is ctx

    def test_missing_certifi_is_an_error_before_any_request(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "certifi", None)  # `import certifi` raises ImportError

        def no_network(*args, **kwargs):
            raise AssertionError("urlopen reached without certifi")

        monkeypatch.setattr(http.urllib.request, "urlopen", no_network)
        http.ssl_context.cache_clear()
        try:
            with pytest.raises(ImportError, match="declared dependency"):
                http.ssl_context()
            with pytest.raises(ImportError, match="uv sync"):
                http.http_get("https://data-api.ecb.europa.eu/", sleep=lambda s: None)
        finally:
            http.ssl_context.cache_clear()  # rebuilt with the real certifi at the next request
