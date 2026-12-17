"""Data layer: parsers on recorded fixtures, raw archive, merge semantics, builders, health logic.

Fixtures under tests/fixtures/data were recorded from the live sources on 2026-10-26 and trimmed to a few rows.
Tests marked `network` hit the live endpoints and are skipped by default.
"""

from __future__ import annotations

import errno
import hashlib
import io
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autocall.backtest import history
from autocall.data import build, ecb, eurex_api, stoxx_files, yahoo
from autocall.data import health as health_mod
from autocall.data.http import Response
from autocall.data import store
from autocall.data.store import (
    BUILD_CHECKS_FILE,
    CONTRACTS,
    REVISION_MIN_ROWS,
    HistoryShrinkError,
    RevisionError,
    SchemaError,
    archive_dates,
    merge_series,
    read_build_checks,
    read_manifest,
    read_series,
    recorded_revisions,
    write_raw,
)
from autocall.results import DATA_PROCESSED, ROOT
from autocall.market.eurex import load_eurex

FX = Path(__file__).parent / "fixtures" / "data"
TODAY = date(2026, 10, 26)  # the fixtures' fetch date (a Monday; last business date 2026-10-23)


def fx(*parts: str) -> str:
    return (FX.joinpath(*parts)).read_text()


def resp(url: str, body: str | bytes, status: int = 200) -> Response:
    content = body.encode() if isinstance(body, str) else body
    return Response(url, status, content, 0.01, "text/plain", url)


# STOXX files
class TestStoxxParse:
    def test_three_column_file(self):
        s = stoxx_files.parse(fx("stoxx", "h_v2tx_sample.txt"), "V2TX")
        assert s.name == "V2TX" and s.index.is_monotonic_increasing and not s.index.has_duplicates
        assert s.index[0] == pd.Timestamp("1999-01-04") and s.iloc[0] == 18.2033
        assert s.index[-1] == pd.Timestamp("2026-10-23") and s.iloc[-1] == 21.9152

    def test_trailing_semicolon_of_rolling_files(self):
        s = stoxx_files.parse(fx("stoxx", "h_3msx5e_sample.txt"), "SX5E")
        assert s.index[-1] == pd.Timestamp("2026-10-23") and s.iloc[-1] == 6068.22
        t = stoxx_files.parse(fx("stoxx", "h_3msx5t_sample.txt"), "SX5T")
        assert t.iloc[-1] == 15095.99

    def test_empty_value_row_is_skipped(self):
        text = fx("stoxx", "h_v6i1_sample.txt")
        assert "21.06.2006;V6I1;" in text
        s = stoxx_files.parse(text, "V6I1")
        assert pd.Timestamp("2006-06-21") not in s.index and len(s) == 7

    def test_rejects_wrong_symbol_header_and_duplicates(self):
        with pytest.raises(ValueError, match="expected symbol"):
            stoxx_files.parse(fx("stoxx", "h_v2tx_sample.txt"), "V6I1")
        with pytest.raises(ValueError, match="header"):
            stoxx_files.parse("Date;Value\n04.01.1999;1.0\n")
        with pytest.raises(ValueError, match="duplicated"):
            stoxx_files.parse("Date;Symbol;Indexvalue\n04.01.1999;X;1\n04.01.1999;X;2\n")
        with pytest.raises(ValueError, match="one symbol"):
            stoxx_files.parse("Date;Symbol;Indexvalue\n04.01.1999;X;1\n05.01.1999;Y;2\n")

    def test_dividend_points(self):
        df = stoxx_files.parse_dividend_points(fx("stoxx", "h_sx5edd_sample.txt"))
        assert list(df.columns) == ["date", "dividend_points"]
        assert df["dividend_points"].iloc[0] == 0.0 and df["date"].iloc[0] == pd.Timestamp("2015-12-18")
        assert (np.diff(df["dividend_points"]) >= 0).all()

    def test_calendar_rules_are_imported_from_backtest_history(self):
        assert stoxx_files.drop_non_trading_days is history.drop_non_trading_days
        assert stoxx_files.read_stoxx_file is history.read_stoxx_file


class TestStoxxFetch:
    def test_fetch_archives_ok_files_and_marks_failures(self, tmp_path):
        bodies = {stoxx_files.url_for("V2TX"): fx("stoxx", "h_v2tx_sample.txt"), stoxx_files.url_for("SX5EDD"): "<html>login</html>"}

        def transport(url):
            return resp(url, bodies[url], 200 if url.endswith("h_v2tx.txt") else 302)

        out = stoxx_files.fetch(TODAY, ["V2TX", "SX5EDD"], transport=transport, root=tmp_path)
        folder = tmp_path / "stoxx" / "20261026"
        assert out["V2TX"]["ok"] and out["V2TX"]["changed"] and (folder / "h_v2tx.txt").exists()
        assert not out["SX5EDD"]["ok"] and (folder / "h_sx5edd.txt.failed").exists()
        assert read_manifest(folder)["files"]["h_sx5edd.txt.failed"]["status"] == 302
        again = stoxx_files.fetch(TODAY, ["V2TX"], transport=transport, root=tmp_path)
        assert again["V2TX"]["changed"] is False
        series, as_of = stoxx_files.read_archived("V2TX", tmp_path)
        assert as_of == TODAY and len(series) == 8

    def test_a_refetch_on_a_later_day_keeps_the_archived_file_and_says_so(self, tmp_path, monkeypatch):
        """`fetch --as-of 20261026` four days later (a relabelled folder) never rewrites what was fetched on 2026-10-26;
        a second fetch the same UTC day still refreshes that day's snapshot."""
        body = fx("stoxx", "h_v2tx_sample.txt")
        revised = body.replace("21.9152", "21.9")
        assert revised != body
        folder = tmp_path / "stoxx" / "20261026"
        monkeypatch.setattr(store, "utc_now", lambda: datetime(2026, 10, 26, 17, tzinfo=timezone.utc))
        stoxx_files.fetch(TODAY, ["V2TX"], transport=lambda u: resp(u, body), root=tmp_path)
        before = {p.name: p.read_bytes() for p in folder.iterdir()}
        monkeypatch.setattr(store, "utc_now", lambda: datetime(2026, 10, 30, 9, tzinfo=timezone.utc))
        out = stoxx_files.fetch(TODAY, ["V2TX"], transport=lambda u: resp(u, revised), root=tmp_path)["V2TX"]
        assert out["ok"] and out["changed"] is False and out["kept_original"] and out["refetched_sha256"] == hashlib.sha256(revised.encode()).hexdigest()
        assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
        monkeypatch.setattr(store, "utc_now", lambda: datetime(2026, 10, 26, 21, tzinfo=timezone.utc))
        again = stoxx_files.fetch(TODAY, ["V2TX"], transport=lambda u: resp(u, revised), root=tmp_path)["V2TX"]
        assert again["changed"] and not again.get("kept_original") and (folder / "h_v2tx.txt").read_text() == revised

    def test_health_fresh_stale_and_broken(self):
        body = fx("stoxx", "h_3msx5e_sample.txt")
        ok = stoxx_files.health(lambda u: resp(u, body), today=TODAY)
        assert ok["ok"] and ok["last_date"] == "2026-10-23" and ok["latency_s"] is not None
        stale = stoxx_files.health(lambda u: resp(u, body), today=date(2026, 11, 20))
        assert not stale["ok"] and "business days old" in stale["detail"]
        assert not stoxx_files.health(lambda u: resp(u, "<html>", 302), today=TODAY)["ok"]
        assert not stoxx_files.health(lambda u: resp(u, "garbage"), today=TODAY)["ok"]
        closed = stoxx_files.health(lambda u: Response(u, 200, b"<!doctype html><html>login</html>", 0.01, "text/html", "https://www.stoxx.com/login"), today=TODAY)
        assert not closed["ok"] and "free path was closed" in closed["detail"] and "stoxx.com/login" in closed["detail"]

        def boom(url):
            raise OSError("dns")

        assert "unreachable" in stoxx_files.health(boom, today=TODAY)["detail"]


def frozen_file(last: str = "04.10.2016") -> bytes:
    """A miniature `hbrbcpe.txt` (synthetic closes): the header lines of the frozen STOXX file naming SX5P and SX5E, then
    `dd.mm.yyyy;SX5P;SX5E;` rows up to `last` (an earlier `last` is a body cut at a row boundary)."""
    rows = [("29.09.2016", "2800.00", "3000.00"), ("30.09.2016", "2810.00", "3010.00"), ("03.10.2016", "2820.00", "3020.00"), ("04.10.2016", "2830.00", "3030.00")]
    head = "Price Indices - EURO Currency\nDate    ;Blue-Chip;Blue-Chip\n        ;  Europe ;Euro-Zone\n        ;  SX5P   ;  SX5E   \n"
    keep = [r for r in rows if pd.Timestamp(datetime.strptime(r[0], "%d.%m.%Y")) <= pd.Timestamp(datetime.strptime(last, "%d.%m.%Y"))]
    return (head + "".join(f"{d}; {p};  {e};\n" for d, p, e in keep)).encode()


class TestFrozenFile:
    """`fetch_frozen_if_missing` puts hbrbcpe.txt in place only once it is checked (`check_frozen_file`): an HTTP 200
    login page, a body cut at a row boundary or inside the last row, or a write that fails leaves no file, and the next fetch
    tries again."""

    def files(self, root: Path) -> list[str]:
        return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())

    def test_a_login_page_or_a_cut_body_is_refused_and_nothing_written(self, tmp_path):
        html = b"<!DOCTYPE html><html><head><title>Login</title></head><body>Please log in</body></html>\n"
        inside_last_row = frozen_file()[:-3]  # "...;  3030.0": parses, ends on 2016-10-04, last close 3030.0 for 3030.00
        cut = tmp_path / "cut.txt"
        cut.write_bytes(inside_last_row)
        closes = stoxx_files.read_frozen_sx5e(cut)[0]
        assert closes.index[-1] == pd.Timestamp(stoxx_files.FROZEN_LAST_DATE) and closes.iloc[-1] == 3030.0  # passed the date check
        cut.unlink()
        for body, match in (
            (html, r"not the frozen STOXX file .*HTML answer"),
            (frozen_file("03.10.2016"), r"end on 2016-10-03, not on 2016-10-04"),
            (inside_last_row, r"the last line has no line end"),
        ):
            with pytest.raises(RuntimeError, match=match):
                stoxx_files.fetch_frozen_if_missing(transport=lambda u, b=body: resp(u, b), root=tmp_path)
            assert self.files(tmp_path) == []  # no hbrbcpe.txt, no .tmp, no archive copy

    def test_a_failed_write_leaves_no_file_and_the_next_fetch_puts_the_checked_file_in_place(self, tmp_path, monkeypatch):
        good = frozen_file()
        real_write_bytes = Path.write_bytes

        def disk_full(self, data):
            with open(self, "wb") as fh:
                fh.write(data[: len(data) // 2])
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(Path, "write_bytes", disk_full)
        with pytest.raises(OSError, match="No space left"):
            stoxx_files.fetch_frozen_if_missing(transport=lambda u: resp(u, good), root=tmp_path)
        monkeypatch.setattr(Path, "write_bytes", real_write_bytes)
        assert self.files(tmp_path) == []  # the half-written body never reached its final path
        assert stoxx_files.fetch_frozen_if_missing(transport=lambda u: resp(u, good), root=tmp_path) is True
        target = tmp_path / "stoxx" / "hbrbcpe.txt"
        assert target.read_bytes() == good and stoxx_files.read_frozen_sx5e(target)[0].index[-1] == pd.Timestamp(stoxx_files.FROZEN_LAST_DATE)
        assert [f for f in self.files(tmp_path) if f.endswith("hbrbcpe.txt")][-1] == "stoxx/hbrbcpe.txt" and len(self.files(tmp_path)) == 3  # + archive copy, manifest

        def never(url):
            raise AssertionError("re-fetched a file already in place")

        assert stoxx_files.fetch_frozen_if_missing(transport=never, root=tmp_path) is False


# Eurex
# FESX settlements of 2026-10-23 (live payload, trimmed to the fields the parser reads): quarterly maturities, index points
FESX_SETTLES_20261023 = {
    "20261218": 6073.0, "20270319": 6108.0, "20270618": 6053.0, "20270917": 6092.0, "20271217": 6117.0, "20280317": 6159.0,
    "20280616": 6107.0, "20280915": 6150.0, "20281215": 6176.0, "20290316": 6213.0, "20290615": 6156.0, "20290921": 6213.0,
}


def fesx_overview(settles: dict[str, float] | None = None, header: dict | None = None) -> str:
    """FESX overview payload (same shape as the live one) with the trading dates of the FEXD fixture."""
    settles = FESX_SETTLES_20261023 if settles is None else settles
    base = json.loads(fx("eurex", "fexd_overview.json"))
    rows = [
        {"date": d, "open": 0.0, "high": 0.0, "low": 0.0, "last": 0.0, "dSettle": v, "volume": 0.0, "openInt": 1.0, "contractType": "M"}
        for d, v in settles.items()
    ]
    return json.dumps({"header": header or base["header"], "meta": {"productCode": "FESX", "isin": "DE0009652388", "productType": "F"}, "dataRows": rows})


class FakeEurex:
    """Fake transport: data for `available` business dates, the empty payload otherwise."""

    def __init__(self, available: set[str]):
        self.available = available
        self.overview = fx("eurex", "oesx_overview.json")
        self.detail = fx("eurex", "oesx_detail_20261218.json")
        self.fexd = fx("eurex", "fexd_overview.json")
        self.fesx = fesx_overview()
        self.empty = fx("eurex", "empty_overview.json")
        self.calls: list[str] = []

    def __call__(self, url: str) -> Response:
        self.calls.append(url)
        busdate = url.split("busdate=")[1][:8] if "busdate=" in url else "20261023"
        if busdate not in self.available:
            return resp(url, self.empty)
        if "filtertype=detail" in url:
            return resp(url, self.detail)
        return resp(url, self.fexd if "/54036?" in url else self.fesx if "/34652?" in url else self.overview)


class TestEurex:
    def test_payload_helpers(self):
        ov = json.loads(fx("eurex", "oesx_overview.json"))
        dates = eurex_api.trading_dates(ov)
        assert len(dates) == 21 and dates[0] == date(2026, 10, 23) and dates[-1] == date(2026, 9, 25)
        assert eurex_api.monthly_expiries(ov) == ["20261120", "20261218", "20271217"]
        assert eurex_api.has_data(ov) and not eurex_api.has_data(json.loads(fx("eurex", "empty_overview.json")))

    def test_parse_fexd_settlements(self):
        df = eurex_api.parse_fexd(json.loads(fx("eurex", "fexd_overview.json")), date(2026, 10, 23))
        assert list(df.columns) == ["date", "maturity", "settle"]
        dec26 = df[df["maturity"] == pd.Timestamp("2026-12-18")]["settle"].item()
        assert dec26 == 172.3  # payload holds 172.30000000000007
        assert (df["settle"] > 0).all() and df["date"].nunique() == 1 and len(df) == 14

    def test_parse_oesx_chain_drops_zero_settles(self):
        df = eurex_api.parse_oesx_chain(json.loads(fx("eurex", "oesx_detail_20261218.json")))
        assert set(df["call_or_put"]) == {"Call", "Put"} and (df["settle"] > 0).all()
        assert df["expiry"].iloc[0] == pd.Timestamp("2026-12-18")

    def test_fetch_missing_days_archives_only_missing_dates_and_is_idempotent(self, tmp_path):
        fake = FakeEurex({"20261023", "20261022", "20261021"})
        reports = eurex_api.fetch_missing_days(transport=fake, root=tmp_path, sleep=lambda s: None)
        assert [r.business_date for r in reports if r.files_written] == [date(2026, 10, 21), date(2026, 10, 22), date(2026, 10, 23)]
        assert archive_dates("eurex", tmp_path, containing="overview.json") == [date(2026, 10, 21), date(2026, 10, 22), date(2026, 10, 23)]
        folder = tmp_path / "eurex" / "20261023"
        assert sorted(p.name for p in folder.iterdir()) == [
            "fesx_overview.json", "fexd_overview.json", "manifest.json", "oesx_20261120.json", "oesx_20261218.json", "oesx_20271217.json", "overview.json"
        ]
        skipped = [r for r in reports if r.skipped]
        assert skipped and all(r.files_written == 0 for r in skipped)  # empty payloads never archived
        n_calls = len(fake.calls)
        again = eurex_api.fetch_missing_days(transport=fake, root=tmp_path, sleep=lambda s: None)
        assert all(r.files_written == 0 for r in again)
        # second run: one overview listing plus two probes per date still empty, no detail calls
        assert not any("filtertype=detail" in u for u in fake.calls[n_calls:])

    def test_interrupted_fetch_leaves_no_overview_and_is_completed_next_run(self, tmp_path):
        fake = FakeEurex({"20261023"})
        calls = {"n": 0}

        def flaky(url: str) -> Response:
            calls["n"] += 1
            if "productdate=20261218" in url and calls["n"] < 10:
                raise RuntimeError("connection reset")  # second expiry fails on the first run
            return fake(url)

        with pytest.raises(RuntimeError, match="connection reset"):
            eurex_api.fetch(date(2026, 10, 23), transport=flaky, root=tmp_path, sleep=lambda s: None)
        folder = tmp_path / "eurex" / "20261023"
        assert (folder / "oesx_20261120.json").exists() and not (folder / "overview.json").exists()  # overview is written last
        assert eurex_api.archived_products(date(2026, 10, 23), tmp_path) == set()
        assert not eurex_api.oesx_snapshot_complete(folder)
        reports = eurex_api.fetch_missing_days(transport=flaky, root=tmp_path, sleep=lambda s: None)
        done = [r for r in reports if r.business_date == date(2026, 10, 23)][0]
        assert done.files_written == 5 and done.files_unchanged == 1  # 2 expiries + overview + fexd + fesx written, the first expiry kept
        assert eurex_api.archived_products(date(2026, 10, 23), tmp_path) == {"OESX", "FEXD", "FESX"}
        # a folder with overview.json but a missing expiry file is incomplete too
        (folder / "oesx_20271217.json").unlink()
        assert eurex_api.archived_products(date(2026, 10, 23), tmp_path) == {"FEXD", "FESX"}

    def test_a_refetch_of_an_archived_date_keeps_every_archived_file(self, tmp_path):
        """`fetch --as-of` of a date already archived never rewrites it. The API answers a past busdate with other bytes
        than when it was the latest (header spot 0.0 on most past dates; a moved tradingDates window): the archived file
        and its manifest entry are kept, counted in files_kept, whatever the day."""
        eurex_api.fetch(date(2026, 10, 23), transport=FakeEurex({"20261023"}), root=tmp_path, sleep=lambda s: None)
        folder = tmp_path / "eurex" / "20261023"
        before = {p.name: p.read_bytes() for p in folder.iterdir()}
        later = FakeEurex({"20261023"})
        later.overview = later.overview.replace('"underlyingClosingPrice": 6068.220000000051', '"underlyingClosingPrice": 0.0')
        assert later.overview != FakeEurex(set()).overview
        report = eurex_api.fetch(date(2026, 10, 23), transport=later, root=tmp_path, sleep=lambda s: None)
        assert report.files_written == 0 and report.files_kept == 1 and report.files_unchanged == 5
        assert "1 kept as archived" in report.summary()
        assert {p.name: p.read_bytes() for p in folder.iterdir()} == before  # overview and manifest untouched
        assert load_eurex(folder, date(2026, 10, 23)).spot == 6068.22

    def test_the_manifest_records_the_overview_url_actually_requested(self, tmp_path):
        """The newest date's overview is the listing fetched without busdate (fetch_missing_days reuses it); its
        manifest entry names that URL, not a busdate URL that was never requested."""
        fake = FakeEurex({"20261023", "20261022"})
        eurex_api.fetch_missing_days(transport=fake, root=tmp_path, sleep=lambda s: None)
        oesx = eurex_api.PRODUCTS["OESX"]
        newest = read_manifest(tmp_path / "eurex" / "20261023")["files"]["overview.json"]["url"]
        older = read_manifest(tmp_path / "eurex" / "20261022")["files"]["overview.json"]["url"]
        assert newest == eurex_api.overview_url(oesx) and "busdate=" not in newest
        assert older == eurex_api.overview_url(oesx, date(2026, 10, 22))
        assert {newest, older} <= set(fake.calls)

    def test_archived_files_are_readable_by_market_eurex_unchanged(self, tmp_path):
        fake = FakeEurex({"20261023"})
        eurex_api.fetch(date(2026, 10, 23), transport=fake, root=tmp_path, sleep=lambda s: None)
        data = load_eurex(tmp_path / "eurex" / "20261023", date(2026, 10, 23))
        assert data.spot == 6068.22 and len(data.chains) == 3
        chain = data.chains[0]
        assert chain.strikes.size and chain.both_sides.any()
        manifest = read_manifest(tmp_path / "eurex" / "20261023")
        entry = manifest["files"]["oesx_20261218.json"]
        assert entry["status"] == 200 and "productdate=20261218" in entry["url"] and entry["bytes"] > 0

    def test_official_close_from_processed_history(self, tmp_path):
        merge_series(tmp_path / "sx5e_history.csv", frame(["2026-10-22", "2026-10-23"], [6087.01, 6068.22], "stoxx_3m"))
        assert eurex_api.official_close(date(2026, 10, 23), processed=tmp_path) == 6068.22
        with pytest.raises(KeyError, match="no SX5E close"):
            eurex_api.official_close(date(2026, 10, 24), processed=tmp_path)
        with pytest.raises(FileNotFoundError):
            eurex_api.official_close(date(2026, 10, 23), processed=tmp_path / "nowhere")

    def test_fetch_outside_window_raises(self, tmp_path):
        fake = FakeEurex({"20261023"})
        with pytest.raises(ValueError, match="not among"):
            eurex_api.fetch(date(2026, 9, 1), transport=fake, root=tmp_path, sleep=lambda s: None)

    def test_fexd_settlements_from_archive(self, tmp_path):
        fake = FakeEurex({"20261023", "20261022"})
        eurex_api.fetch_missing_days(products=("FEXD",), transport=fake, root=tmp_path, sleep=lambda s: None)
        df = eurex_api.archived_fexd_settlements(tmp_path)
        assert df["date"].nunique() == 2 and len(df) == 28
        result, info = build.build_fexd_settlements(root=tmp_path, processed=tmp_path / "processed")
        assert result.rows_after == 28 and info["n_business_dates"] == 2
        on_disk = pd.read_csv(tmp_path / "processed" / "fexd_settlements.csv")
        assert list(on_disk.columns) == ["date", "maturity", "settle"] and on_disk["date"].iloc[0] == "2026-10-22"

    def test_health(self):
        fake = FakeEurex({"20261023"})
        ok = eurex_api.health(fake, today=TODAY)
        assert ok["ok"] and ok["last_date"] == "2026-10-23"
        assert not eurex_api.health(fake, today=date(2026, 11, 10))["ok"]
        assert not eurex_api.health(lambda u: resp(u, "{}"), today=TODAY)["ok"]
        assert not eurex_api.health(lambda u: resp(u, "not json"), today=TODAY)["ok"]
        assert not eurex_api.health(lambda u: resp(u, "", 503), today=TODAY)["ok"]


def synthetic_archive(root: Path, dates: list[str], *, partial: tuple[str, ...] = (), no_overview: tuple[str, ...] = ()) -> None:
    """Raw Eurex archive of the OESX fixture: one folder per date (overview + the 3 expiry files).
    `partial`: dates whose last expiry file is missing; `no_overview`: dates without overview.json (an interrupted run).
    Every overview carries the fixture header (21 offered dates, 2026-09-25 to 2026-10-23).
    """
    overview, detail = fx("eurex", "oesx_overview.json"), fx("eurex", "oesx_detail_20261218.json")
    expiries = eurex_api.monthly_expiries(json.loads(overview))
    for d in dates:
        folder = root / "eurex" / d
        folder.mkdir(parents=True)
        for e in expiries:
            if d in partial and e == expiries[-1]:
                continue
            (folder / f"oesx_{e}.json").write_text(detail)
        if d not in no_overview:
            (folder / "overview.json").write_text(overview)


class TestFesx:
    def test_fesx_is_a_product_of_the_archive_with_its_own_overview_file(self):
        assert eurex_api.PRODUCTS["FESX"] == 34652 and eurex_api.OVERVIEW_FILE["FESX"] == "fesx_overview.json"
        assert "FESX" in eurex_api.DEFAULT_PRODUCTS and eurex_api.overview_url(34652, date(2026, 10, 23)).endswith("/34652?busdate=20261023&filtertype=overview")

    def test_parse_fesx_keeps_positive_settlements_in_index_points(self):
        payload = json.loads(fesx_overview({**FESX_SETTLES_20261023, "20300315": 0.0}))
        df = eurex_api.parse_fesx(payload, date(2026, 10, 23))
        assert list(df.columns) == ["date", "maturity", "settle"] and len(df) == 12  # the zero settlement is dropped
        assert df["settle"].iloc[0] == 6073.0 and df["maturity"].iloc[0] == pd.Timestamp("2026-12-18") and df["maturity"].is_monotonic_increasing
        assert eurex_api.parse_fexd(payload, date(2026, 10, 23)).equals(df)  # one parser for both futures

    def test_fetch_archives_fesx_overview_without_detail_calls(self, tmp_path):
        fake = FakeEurex({"20261023"})
        report = eurex_api.fetch(date(2026, 10, 23), products=("FESX",), transport=fake, root=tmp_path, sleep=lambda s: None)
        assert report.files_written == 1 and not report.skipped
        assert not any("filtertype=detail" in u for u in fake.calls) and any("/34652?busdate=20261023" in u for u in fake.calls)
        manifest = read_manifest(tmp_path / "eurex" / "20261023")
        assert manifest["files"]["fesx_overview.json"]["status"] == 200 and "/34652?" in manifest["files"]["fesx_overview.json"]["url"]
        assert eurex_api.archived_products(date(2026, 10, 23), tmp_path) == {"FESX"}

    def test_an_empty_fesx_payload_is_skipped_and_never_archived(self, tmp_path):
        """The oldest date offered answers with an empty header (2026-09-28 for FESX on 2026-10-27): nothing is written."""
        fake = FakeEurex({"20261023"})

        def empty_fesx(url: str) -> Response:
            return resp(url, fx("eurex", "empty_overview.json")) if "/34652?" in url else fake(url)

        report = eurex_api.fetch(date(2026, 10, 23), products=("FESX",), transport=empty_fesx, root=tmp_path, sleep=lambda s: None)
        assert report.skipped == ["FESX"] and report.files_written == 0 and not (tmp_path / "eurex" / "20261023" / "fesx_overview.json").exists()
        assert eurex_api.archived_products(date(2026, 10, 23), tmp_path) == set()

    def test_settlements_csv_is_built_under_its_store_contract(self, tmp_path):
        fake = FakeEurex({"20261023", "20261022"})
        eurex_api.fetch_missing_days(products=("FESX",), transport=fake, root=tmp_path, sleep=lambda s: None)
        raw = eurex_api.archived_fesx_settlements(tmp_path)
        assert raw["date"].nunique() == 2 and len(raw) == 24
        processed = tmp_path / "processed"
        result, info = build.build_fesx_settlements(root=tmp_path, processed=processed)
        contract = CONTRACTS["fesx_settlements"]
        assert result.rows_after == 24 and info["n_business_dates"] == 2 and info["n_maturities_last_date"] == 12
        assert contract.columns == ("date", "maturity", "settle") and contract.key == ("date", "maturity") and contract.dtypes["maturity"] == "date"
        on_disk = pd.read_csv(processed / "fesx_settlements.csv")
        assert list(on_disk.columns) == list(contract.columns) and on_disk["date"].iloc[0] == "2026-10-22" and on_disk["settle"].iloc[0] == 6073.0
        typed = read_series(processed / "fesx_settlements.csv")
        assert typed["maturity"].dtype.kind == "M" and typed["settle"].dtype == float
        assert not build.build_fesx_settlements(root=tmp_path, processed=processed)[0].written
        assert build.BUILDERS["fesx"] is build.build_fesx_settlements and "fesx" in build.SERIES

    def test_build_until_ignores_later_archived_dates(self, tmp_path):
        fake = FakeEurex({"20261023", "20261022"})
        eurex_api.fetch_missing_days(products=("FESX",), transport=fake, root=tmp_path, sleep=lambda s: None)
        result, info = build.build_fesx_settlements(root=tmp_path, processed=tmp_path / "p", until=date(2026, 10, 22))
        assert result.last_date == "2026-10-22" and info["until"] == "2026-10-22" and result.rows_after == 12

    def test_a_unit_change_or_a_missing_archive_never_writes(self, tmp_path):
        (tmp_path / "eurex" / "20261023").mkdir(parents=True)
        (tmp_path / "eurex" / "20261023" / "fesx_overview.json").write_text(fesx_overview({"20261218": 60.73}))  # /100
        with pytest.raises(store.PlausibilityError, match="settle"):
            build.build_fesx_settlements(root=tmp_path, processed=tmp_path / "p")
        assert not (tmp_path / "p" / "fesx_settlements.csv").exists()
        report = build.build_all(["fesx"], root=tmp_path / "nowhere", processed=tmp_path / "p")
        assert report["fesx"]["ok"] is False and "MissingRawData" in report["fesx"]["error"]

    def test_fexd_and_fesx_share_the_archive_reader(self, tmp_path):
        fake = FakeEurex({"20261023"})
        eurex_api.fetch(date(2026, 10, 23), products=("FEXD", "FESX"), transport=fake, root=tmp_path, sleep=lambda s: None)
        assert len(eurex_api.archived_futures_settlements("FEXD", tmp_path)) == 14 and len(eurex_api.archived_futures_settlements("FESX", tmp_path)) == 12
        with pytest.raises(ValueError, match="not a futures product"):
            eurex_api.archived_futures_settlements("OESX", tmp_path)


class TestArchiveStatus:
    def test_empty_archive_has_nothing_to_judge(self, tmp_path):
        st = eurex_api.archive_status(tmp_path, today=date(2026, 10, 27))
        assert st["complete_dates"] == [] and st["first"] is None and st["gaps"] == [] and st["margin_business_days"] is None

    def test_a_missing_date_between_two_complete_dates_is_a_gap(self, tmp_path):
        synthetic_archive(tmp_path, ["20261019", "20261021", "20261023"])
        st = eurex_api.archive_status(tmp_path, today=date(2026, 10, 26))
        assert st["complete_dates"] == ["2026-10-19", "2026-10-21", "2026-10-23"] and st["first"] == "2026-10-19" and st["last"] == "2026-10-23"
        assert st["gaps"] == ["2026-10-20", "2026-10-22"]  # listed by the headers, no folder

    def test_dates_before_first_and_after_last_are_not_gaps(self, tmp_path):
        synthetic_archive(tmp_path, ["20261021", "20261022"])
        st = eurex_api.archive_status(tmp_path, today=date(2026, 10, 26))
        assert st["gaps"] == [] and st["first"] == "2026-10-21" and st["last"] == "2026-10-22"  # the header lists 09-25..10-23 around them

    def test_a_partial_folder_counts_as_a_gap(self, tmp_path):
        synthetic_archive(tmp_path, ["20261020", "20261021", "20261022", "20261023"], partial=("20261021",))
        st = eurex_api.archive_status(tmp_path, today=date(2026, 10, 26))
        assert st["gaps"] == ["2026-10-21"] and st["partial_dates"] == ["2026-10-21"] and st["n_complete"] == 3 and st["n_archived_folders"] == 4

    def test_a_folder_without_overview_counts_as_a_gap_even_when_no_header_lists_it(self, tmp_path):
        synthetic_archive(tmp_path, ["20261020", "20261021", "20261023"], no_overview=("20261021",))
        (tmp_path / "eurex" / "20261022").mkdir()  # the unlisted weekend-like folder: still an incomplete archive between first and last
        for p in (tmp_path / "eurex").glob("*/overview.json"):  # headers that do not list 10-21 and 10-22
            payload = json.loads(p.read_text())
            payload["header"]["tradingDates"] = ["23-10-2026 12:00", "20-10-2026 12:00", "19-10-2026 12:00"]
            p.write_text(json.dumps(payload))
        st = eurex_api.archive_status(tmp_path, today=date(2026, 10, 26))
        assert st["gaps"] == ["2026-10-21", "2026-10-22"] and st["partial_dates"] == ["2026-10-21", "2026-10-22"]

    def test_window_and_margin_with_a_fixed_today(self, tmp_path):
        synthetic_archive(tmp_path, ["20261022", "20261023"])
        st = eurex_api.archive_status(tmp_path, today=date(2026, 10, 27))
        assert st["window_size"] == 21 and st["usable_window"] == 20 and st["header_of"] == "2026-10-23"  # 2026-09-25 is offered but empty
        assert st["business_days_since_last"] == 2 and st["margin_business_days"] == 18  # 2026-10-26 and 2026-10-27
        assert st["first_unarchived"] == "2026-10-26" and st["margin_zero_date"] == "2026-11-20"
        assert eurex_api.archive_status(tmp_path, today=date(2026, 10, 23))["margin_business_days"] == 20  # archived the same day
        assert eurex_api.archive_status(tmp_path, today=date(2026, 11, 20))["margin_business_days"] == 0
        assert eurex_api.archive_status(tmp_path, today=date(2026, 11, 23))["margin_business_days"] == -1
        assert eurex_api.archive_status(tmp_path, today=date(2026, 11, 23))["margin_zero_date"] is None

    def test_the_first_unarchived_session_leaves_the_api_one_business_day_after_the_margin_reaches_zero(self, tmp_path):
        """Of the 21 dates a header offers, the oldest is empty, so a session is usable for `usable_window` = 20
        publications (its own included): 2026-10-26 is the oldest of the window of 2026-11-20 (margin 0) and has left it
        with the publication of 2026-11-23 (margin -1)."""
        synthetic_archive(tmp_path, ["20261022", "20261023"])
        st = eurex_api.archive_status(tmp_path, today=date(2026, 10, 27))
        assert st["first_unarchived"] == "2026-10-26" and st["first_unarchived_leaves_api"] == "2026-11-23"
        assert st["first_unarchived_leaves_api"] == eurex_api.add_business_days(date(2026, 10, 26), st["usable_window"]).isoformat()
        assert eurex_api.archive_status(tmp_path, today=date(2026, 11, 20))["margin_business_days"] == 0
        assert eurex_api.archive_status(tmp_path, today=date(2026, 11, 23))["margin_business_days"] == -1
        assert eurex_api.add_business_days(date(2026, 11, 20), 1) == date(2026, 11, 23)

    def test_the_margin_skips_target_closing_days(self, tmp_path):
        # Good Friday 2027-03-26 and Easter Monday 2027-03-29 are TARGET closing days: of (03-25, 03-30] only 03-30 counts
        synthetic_archive(tmp_path, ["20270325"])
        assert eurex_api.archive_status(tmp_path, today=date(2027, 3, 30))["margin_business_days"] == 19
        assert eurex_api.archive_status(tmp_path, today=date(2027, 3, 31))["margin_business_days"] == 18
        # 25 December 2026 (Friday) and 26 December (Saturday) never count; 24 December is open
        synthetic_archive(tmp_path / "xmas", ["20261223"])
        assert eurex_api.archive_status(tmp_path / "xmas", today=date(2026, 12, 28))["margin_business_days"] == 18

    def test_the_newest_readable_header_defines_the_window(self, tmp_path):
        synthetic_archive(tmp_path, ["20261022", "20261023"])
        (tmp_path / "eurex" / "20261023" / "overview.json").write_text("{not json")  # newest folder unreadable: previous header
        st = eurex_api.archive_status(tmp_path, today=date(2026, 10, 27))
        assert st["header_of"] == "2026-10-22" and st["usable_window"] == 20 and st["last"] == "2026-10-22" and st["partial_dates"] == ["2026-10-23"]

    def test_the_real_archive_has_no_gap_when_present(self):
        st = eurex_api.archive_status(today=date(2026, 10, 27))
        if st["n_complete"] < 2:
            pytest.skip("no raw Eurex archive on this machine (data/raw is git-ignored)")
        assert st["gaps"] == [] and st["first"] <= st["last"] and st["usable_window"] == st["window_size"] - 1

    def test_add_business_days_skips_weekends_and_closing_days(self):
        assert eurex_api.add_business_days(date(2026, 10, 23), 1) == date(2026, 10, 26)
        assert eurex_api.add_business_days(date(2027, 3, 25), 1) == date(2027, 3, 30)
        assert eurex_api.add_business_days(date(2026, 12, 24), 1) == date(2026, 12, 28)
        assert eurex_api.add_business_days(date(2026, 10, 23), 0) == date(2026, 10, 23)
        with pytest.raises(ValueError):
            eurex_api.add_business_days(date(2026, 10, 23), -1)


class TestFetchIsolation:
    def test_a_date_that_raises_does_not_stop_the_others_and_the_source_stays_failed(self, tmp_path):
        fake = FakeEurex({"20261023", "20261022", "20261021"})

        def stub(url: str) -> Response:
            if "busdate=20261022" in url:
                raise RuntimeError("connection reset on 2026-10-22")
            return fake(url)

        with pytest.raises(eurex_api.FetchFailed, match="2026-10-22") as exc:
            eurex_api.fetch_missing_days(transport=stub, root=tmp_path, sleep=lambda s: None)
        assert list(exc.value.failures) == [date(2026, 10, 22)] and isinstance(exc.value.__cause__, RuntimeError)
        assert isinstance(exc.value, RuntimeError) and "1 business date(s) failed" in str(exc.value)
        done = {r.business_date for r in exc.value.reports if r.files_written}
        assert done == {date(2026, 10, 21), date(2026, 10, 23)}  # the dates around the failure were archived
        assert eurex_api.archived_products(date(2026, 10, 21), tmp_path) == {"OESX", "FEXD", "FESX"}
        assert eurex_api.archived_products(date(2026, 10, 23), tmp_path) == {"OESX", "FEXD", "FESX"}
        assert eurex_api.archived_products(date(2026, 10, 22), tmp_path) == set()
        again = eurex_api.fetch_missing_days(transport=fake, root=tmp_path, sleep=lambda s: None)  # the next run completes it
        assert [r.business_date for r in again if r.files_written] == [date(2026, 10, 22)]
        assert eurex_api.archive_status(tmp_path, today=date(2026, 10, 23))["gaps"] == []

    def test_every_failing_date_is_reported_in_one_error(self, tmp_path):
        fake = FakeEurex({"20261023", "20261022", "20261021"})

        def stub(url: str) -> Response:
            if "busdate=20261021" in url or "busdate=20261022" in url:
                raise RuntimeError("HTTP 503")
            return fake(url)

        with pytest.raises(eurex_api.FetchFailed) as exc:
            eurex_api.fetch_missing_days(transport=stub, root=tmp_path, sleep=lambda s: None)
        assert set(exc.value.failures) == {date(2026, 10, 21), date(2026, 10, 22)}
        assert "2026-10-21" in str(exc.value) and "2026-10-22" in str(exc.value)

    def test_a_failure_of_the_latest_listing_raises_at_once(self, tmp_path):
        def down(url: str) -> Response:
            raise RuntimeError("DNS failure")

        with pytest.raises(RuntimeError, match="DNS failure"):
            eurex_api.fetch_missing_days(transport=down, root=tmp_path, sleep=lambda s: None)

    def test_an_interrupt_is_not_swallowed(self, tmp_path):
        fake = FakeEurex({"20261023"})

        def stub(url: str) -> Response:
            if "busdate=20261022" in url:
                raise KeyboardInterrupt
            return fake(url)

        with pytest.raises(KeyboardInterrupt):
            eurex_api.fetch_missing_days(transport=stub, root=tmp_path, sleep=lambda s: None)


class TestYahoo:
    def test_parse_rounds_and_excludes_live_session(self):
        text = fx("yahoo", "STOXX50E_sample.csv")
        s = yahoo.parse(text, as_of=TODAY)
        assert s.index[-1] == pd.Timestamp("2026-10-23") and s.iloc[-1] == 6068.22  # 6068.22021484375 rounded
        assert pd.Timestamp("2026-10-26") not in s.index
        raw = yahoo.parse(text, decimals=None)
        assert pd.Timestamp("2026-10-26") in raw.index and raw.loc["2026-10-23"] == 6068.22021484375

    def test_csv_round_trip_from_yfinance_frame(self):
        idx = pd.DatetimeIndex(["2026-03-27", "2026-03-30", "2026-04-03"], tz="Europe/Zurich", name="Date")
        frame = pd.DataFrame({"Open": [1.0, 2.0, 3.0], "High": [1, 2, 3], "Low": [1, 2, 3], "Close": [100.123, np.nan, 102.5], "Adj Close": [100.123, np.nan, 102.5], "Volume": [0, 0, 0]}, index=idx)
        text = yahoo.frame_to_csv(frame)
        assert text.splitlines()[0] == "date,timestamp,open,high,low,close,adj_close,volume"
        s = yahoo.parse(text)
        assert list(s.index.strftime("%Y-%m-%d")) == ["2026-03-27", "2026-04-03"] and s.iloc[0] == 100.12

    def test_fetch_with_fake_downloader_and_latest_series(self, tmp_path):
        idx = pd.DatetimeIndex(["2026-10-22", "2026-10-23", "2026-10-26"], tz="Europe/Zurich")
        frame = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": [6087.009765625, 6068.22021484375, 6110.3], "Adj Close": 1.0, "Volume": 0}, index=idx)
        out = yahoo.fetch(TODAY, ["^STOXX50E"], downloader=lambda sym, period: (frame, {"symbol": sym}), root=tmp_path)
        assert out["^STOXX50E"]["ok"] and (tmp_path / "yahoo" / "20261026" / "STOXX50E.csv").exists()
        assert json.loads((tmp_path / "yahoo" / "20261026" / "STOXX50E_meta.json").read_text())["symbol"] == "^STOXX50E"
        s, info = yahoo.latest_close_series("^STOXX50E", tmp_path)
        assert list(s) == [6087.01, 6068.22] and info["archive_date"] == "2026-10-26"
        failed = yahoo.fetch(TODAY, ["SX5T.Z"], downloader=lambda s, p: (pd.DataFrame(), {}), root=tmp_path)
        assert failed["SX5T.Z"]["ok"] is False and yahoo.latest_close_series("SX5T.Z", tmp_path) is None

    def test_health_with_fake_downloader(self):
        idx = pd.DatetimeIndex(["2026-10-22", "2026-10-23", "2026-10-26"], tz="Europe/Zurich")
        frame = pd.DataFrame({"Close": [1.0, 2.0, 3.0]}, index=idx)
        ok = yahoo.health(lambda s, p: (frame, {}), today=TODAY)
        assert ok["ok"] and ok["last_date"] == "2026-10-23"  # the live 26 Oct bar is not a completed session
        assert not yahoo.health(lambda s, p: (frame, {}), today=date(2026, 11, 20))["ok"]
        assert not yahoo.health(lambda s, p: (pd.DataFrame(), {}), today=TODAY)["ok"]

        def boom(s, p):
            raise RuntimeError("429")

        assert "429" in yahoo.health(boom, today=TODAY)["detail"]


class TestECB:
    def test_keys_and_urls(self):
        assert ecb.yc_key("aaa").startswith("YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_3M+SR_6M+SR_1Y") and ecb.yc_key("aaa").endswith("SR_30Y")
        assert "G_N_C" in ecb.yc_key("all")
        url = ecb.series_url(ecb.ESTR_KEY, start_period="2026-09-01")
        assert url == "https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT?format=csvdata&detail=dataonly&startPeriod=2026-09-01"
        assert "updatedAfter=2026-10-20T00%3A00%3A00%2B00%3A00" in ecb.series_url(ecb.ESTR_KEY, updated_after="2026-10-20T00:00:00+00:00")

    def test_parse_yield_curve_long_format_in_decimals(self):
        df = ecb.parse_yield_curve(fx("ecb", "yc_aaa_dataonly.csv"), "aaa")
        assert list(df.columns) == ["date", "curve", "tenor_years", "zero_rate"] and len(df) == 30
        assert set(df["curve"]) == {"aaa"} and sorted(set(df["tenor_years"])) == [0.25, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30]
        five = df[(df["date"] == "2026-10-23") & (df["tenor_years"] == 5.0)]["zero_rate"].item()
        assert five == pytest.approx(0.031103920371, abs=1e-15)  # percent -> decimal only: ECB rates are continuous already
        with pytest.raises(ValueError, match="G_N_C"):
            ecb.parse_yield_curve(fx("ecb", "yc_aaa_dataonly.csv"), "all")
        both = ecb.parse_yield_curve(fx("ecb", "yc_all_dataonly.csv"), "all")
        assert len(both) == 30 and set(both["curve"]) == {"all"}

    def test_rate_conversion(self):
        assert ecb.to_continuous(0.05, "continuous") == 0.05
        assert ecb.to_continuous(0.05, "annual") == pytest.approx(np.log(1.05))
        assert np.exp(-ecb.to_continuous(0.05, "annual") * 2.0) == pytest.approx(1.05**-2)
        with pytest.raises(ValueError):
            ecb.to_continuous(0.05, "monthly")
        assert ecb.COMPOUNDING == "continuous"

    def test_parse_estr(self):
        df = ecb.parse_estr(fx("ecb", "estr_dataonly.csv"))
        assert list(df.columns) == ["date", "rate"] and df["rate"].iloc[-1] == pytest.approx(0.02442)
        with pytest.raises(ValueError, match="EST"):
            ecb.parse_estr(fx("ecb", "yc_aaa_dataonly.csv"))
        assert len(ecb.parse_estr("")) == 0

    def test_fetch_and_read_archived(self, tmp_path):
        bodies = {"G_N_A": fx("ecb", "yc_aaa_dataonly.csv"), "G_N_C": fx("ecb", "yc_all_dataonly.csv"), "EST/": fx("ecb", "estr_dataonly.csv")}

        def transport(url):
            body = next(b for k, b in bodies.items() if k in url)
            return resp(url, body)

        out = ecb.fetch(TODAY, start_period="2026-10-01", transport=transport, root=tmp_path)
        assert all(e["ok"] for e in out.values()) and all("startPeriod=2026-10-01" in e["url"] for e in out.values())
        frame, as_of = ecb.read_archived("all", tmp_path)
        assert as_of == TODAY and len(frame) == 30
        results, info = build.build_ecb(root=tmp_path, processed=tmp_path / "processed")
        assert results["ecb_yield_curve"].rows_after == 60 and results["ecb_estr"].rows_after == 3
        on_disk = read_series(tmp_path / "processed" / "ecb_yield_curve.csv")
        assert list(on_disk.columns) == ["date", "curve", "tenor_years", "zero_rate"]
        assert not on_disk.duplicated(["date", "curve", "tenor_years"]).any()

    def test_health_checks_compounding_title(self):
        detail = fx("ecb", "yc_5y_detail.csv")
        ok = ecb.health(lambda u: resp(u, detail), today=TODAY)
        assert ok["ok"] and ok["last_date"] == "2026-10-23" and "continuous" in ok["detail"]
        changed = ecb.health(lambda u: resp(u, detail.replace("continuous compounding", "annual compounding")), today=TODAY)
        assert not changed["ok"] and "compounding" in changed["detail"]
        assert not ecb.health(lambda u: resp(u, detail), today=date(2026, 11, 20))["ok"]
        assert not ecb.health(lambda u: resp(u, "", 500), today=TODAY)["ok"]
        assert not ecb.health(lambda u: resp(u, fx("ecb", "estr_dataonly.csv")), today=TODAY)["ok"]


# Store: raw manifest and processed merge
class TestRawArchive:
    def test_manifest_fields_and_idempotence(self, tmp_path):
        content = b"Date;Symbol;Indexvalue\n04.01.1999;V2TX;18.2033\n"
        entry, changed = write_raw("stoxx", TODAY, "h_v2tx.txt", content, url="https://x/h_v2tx.txt", status=200, root=tmp_path)
        assert changed and entry["sha256"] == hashlib.sha256(content).hexdigest() and entry["bytes"] == len(content)
        assert entry["url"] == "https://x/h_v2tx.txt" and entry["status"] == 200
        fetched_at = datetime.fromisoformat(entry["fetched_at"])
        assert fetched_at.tzinfo is not None and fetched_at.utcoffset().total_seconds() == 0
        manifest = read_manifest(tmp_path / "stoxx" / "20261026")
        assert manifest["source"] == "stoxx" and manifest["as_of"] == "2026-10-26" and manifest["files"]["h_v2tx.txt"] == entry
        same, changed2 = write_raw("stoxx", TODAY, "h_v2tx.txt", content, url="https://x/h_v2tx.txt", status=200, root=tmp_path)
        assert not changed2 and same == entry
        same_day = fetched_at  # a re-fetch the same UTC day replaces that day's snapshot (an explicit time: no midnight race)
        new, changed3 = write_raw(
            "stoxx", TODAY, "h_v2tx.txt", content + b"05.01.1999;V2TX;18.0\n", url="https://x/h_v2tx.txt", status=200, root=tmp_path, fetched_at=same_day
        )
        assert changed3 and new["sha256"] != entry["sha256"]
        assert archive_dates("stoxx", tmp_path) == [TODAY]

    def test_an_archived_file_is_never_overwritten_with_other_bytes(self, tmp_path):
        """A later fetch into the same folder, a file without a manifest entry, and an immutable (Eurex) file the
        same day: nothing is written, the entry on record is returned with kept_original and the sha256 not written."""
        v1, v2 = b"Date;Symbol;Indexvalue\n04.01.1999;V2TX;18.2033\n", b"Date;Symbol;Indexvalue\n04.01.1999;V2TX;18.9\n"
        monday = datetime(2026, 10, 26, 17, tzinfo=timezone.utc)
        folder = tmp_path / "stoxx" / "20261026"
        entry, _ = write_raw("stoxx", TODAY, "h_v2tx.txt", v1, url="u", status=200, root=tmp_path, fetched_at=monday)
        manifest = (folder / "manifest.json").read_bytes()
        kept, changed = write_raw("stoxx", TODAY, "h_v2tx.txt", v2, url="u", status=200, root=tmp_path, fetched_at=monday + timedelta(days=4))
        assert not changed and kept["kept_original"] and kept["refetched_sha256"] == hashlib.sha256(v2).hexdigest()
        assert {k: kept[k] for k in entry} == entry and (folder / "h_v2tx.txt").read_bytes() == v1 and (folder / "manifest.json").read_bytes() == manifest
        late = datetime(2026, 10, 26, 23, 30, tzinfo=timezone(timedelta(hours=-2)))  # 2026-10-27 01:30 UTC: the next UTC day
        assert write_raw("stoxx", TODAY, "h_v2tx.txt", v2, url="u", status=200, root=tmp_path, fetched_at=late)[0]["kept_original"]
        (folder / "by_hand.txt").write_bytes(b"put there by hand")  # no manifest entry: kept too
        kept, changed = write_raw("stoxx", TODAY, "by_hand.txt", b"other", url="u", status=200, root=tmp_path, fetched_at=monday)
        assert not changed and kept["kept_original"] and kept["sha256"] == hashlib.sha256(b"put there by hand").hexdigest() and kept["url"] is None
        assert (folder / "by_hand.txt").read_bytes() == b"put there by hand" and "by_hand.txt" not in read_manifest(folder)["files"]
        eurex = dict(url="u", status=200, root=tmp_path, fetched_at=monday, immutable=True)
        write_raw("eurex", date(2026, 10, 23), "overview.json", b'{"a": 1}', **eurex)
        kept, changed = write_raw("eurex", date(2026, 10, 23), "overview.json", b'{"a": 0}', **eurex)
        assert not changed and kept["kept_original"] and (tmp_path / "eurex" / "20261023" / "overview.json").read_bytes() == b'{"a": 1}'
        assert write_raw("eurex", date(2026, 10, 23), "overview.json", b'{"a": 1}', **eurex) == (read_manifest(tmp_path / "eurex" / "20261023")["files"]["overview.json"], False)


def frame(dates: list[str], closes: list[float], source: str = "yahoo") -> pd.DataFrame:
    return pd.DataFrame({"date": pd.to_datetime(dates), "close": closes, "source": source})


class TestMergeSeries:
    def test_create_append_and_file_format(self, tmp_path):
        path = tmp_path / "sx5e_history.csv"
        r1 = merge_series(path, frame(["2026-10-02", "2026-10-01"], [2.0, 1.0]))
        assert r1.written and r1.appended == 2 and r1.rows_before == 0 and r1.first_date == "2026-10-01"
        assert path.read_text() == "date,close,source\n2026-10-01,1.0,yahoo\n2026-10-02,2.0,yahoo\n"
        r2 = merge_series(path, frame(["2026-10-05", "2026-10-02"], [5.0, 2.0]))
        assert r2.appended == 1 and r2.changed == 0 and r2.unchanged == 1 and r2.rows_after == 3
        assert read_series(path)["date"].is_monotonic_increasing

    def test_overwrites_changed_rows_and_counts_them(self, tmp_path):
        path = tmp_path / "sx5e_history.csv"
        merge_series(path, frame(["2026-10-01", "2026-10-02"], [1.0, 2.0]))
        r = merge_series(path, frame(["2026-10-01", "2026-10-02"], [1.0, 2.5], "stoxx_3m"))
        assert r.changed == 2 and r.appended == 0 and r.written  # value changed on 02, source changed on both
        on_disk = read_series(path)
        assert on_disk["close"].tolist() == [1.0, 2.5] and on_disk["source"].tolist() == ["stoxx_3m", "stoxx_3m"]

    def test_second_identical_merge_changes_nothing(self, tmp_path):
        path = tmp_path / "sx5e_history.csv"
        merge_series(path, frame(["2026-10-01", "2026-10-02"], [1.1, 2.2]))
        before = path.read_bytes()
        r = merge_series(path, frame(["2026-10-01", "2026-10-02"], [1.1, 2.2]))
        assert r.no_change and not r.written and r.changed == 0 and r.appended == 0 and "no change" in r.summary()
        assert path.read_bytes() == before

    def test_rows_absent_from_refresh_are_kept(self, tmp_path):
        path = tmp_path / "sx5e_history.csv"
        merge_series(path, frame(["2026-10-01", "2026-10-02", "2026-10-05"], [1.0, 2.0, 5.0]))
        r = merge_series(path, frame(["2026-10-02", "2026-10-06"], [2.0, 6.0]))
        assert r.missing_in_new == 2 and r.rows_after == 4 and r.appended == 1
        assert read_series(path)["date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-10-01", "2026-10-02", "2026-10-05", "2026-10-06"]

    def test_refuses_to_shrink(self, tmp_path):
        path = tmp_path / "sx5e_history.csv"
        path.write_text("date,close,source\n2026-10-01,1.0,yahoo\n2026-10-01,1.5,yahoo\n2026-10-02,2.0,yahoo\n")  # duplicated key on disk
        with pytest.raises(HistoryShrinkError, match="never deletes history"):
            merge_series(path, frame(["2026-10-02"], [2.0]))
        assert path.read_text().count("\n") == 4

    def test_duplicated_key_on_disk_that_the_refresh_carries_raises_the_module_error(self, tmp_path):
        """A duplicated key on disk raises the module error, not a numpy broadcast ValueError."""
        path = tmp_path / "sx5e_history.csv"
        text = "date,close,source\n2026-10-01,1.0,yahoo\n2026-10-01,1.5,yahoo\n2026-10-02,2.0,yahoo\n"
        path.write_text(text)
        with pytest.raises(HistoryShrinkError, match="duplicated keys") as exc:
            merge_series(path, frame(["2026-10-01", "2026-10-02"], [1.0, 2.0]))
        assert not isinstance(exc.value, ValueError) and "2026-10-01" in str(exc.value)
        with pytest.raises(HistoryShrinkError, match="never deletes history"):  # appended rows would hide the dropped one: still refused
            merge_series(path, frame(["2026-10-01", "2026-10-05", "2026-10-06"], [1.0, 5.0, 6.0]))
        assert path.read_text() == text
        basket = tmp_path / "basket_closes.csv"
        basket.write_text("date,ticker,close,source\n2026-10-01,A,1.0,yahoo\n2026-10-01,A,1.0,yahoo\n")
        with pytest.raises(HistoryShrinkError, match="duplicated keys"):  # composite key, contract from the stem
            merge_series(basket, pd.DataFrame({"date": pd.to_datetime(["2026-10-01"]), "ticker": ["A"], "close": [1.0], "source": ["yahoo"]}))

    def test_schema_validation(self, tmp_path):
        path = tmp_path / "sx5e_history.csv"
        with pytest.raises(SchemaError, match="columns"):
            merge_series(path, pd.DataFrame({"date": pd.to_datetime(["2026-10-01"]), "close": [1.0]}))
        with pytest.raises(SchemaError, match="duplicated"):
            merge_series(path, frame(["2026-10-01", "2026-10-01"], [1.0, 2.0]))
        with pytest.raises(SchemaError, match="dates"):
            merge_series(path, pd.DataFrame({"date": ["01.10.2026"], "close": [1.0], "source": ["x"]}))
        with pytest.raises(SchemaError, match="empty"):
            merge_series(path, frame([], []))
        assert not path.exists()

    def test_composite_key_from_contract(self, tmp_path):
        path = tmp_path / "ecb_yield_curve.csv"
        df = pd.DataFrame({"date": pd.to_datetime(["2026-10-23"] * 2), "curve": ["aaa", "all"], "tenor_years": [5.0, 5.0], "zero_rate": [0.031, 0.036]})
        r = merge_series(path, df)  # key='date' default, contract key (date, curve, tenor_years) takes precedence
        assert r.rows_after == 2
        r2 = merge_series(path, df.assign(zero_rate=[0.031, 0.0365]))
        assert r2.changed == 1 and r2.rows_after == 2
        assert CONTRACTS["ecb_yield_curve"].key == ("date", "curve", "tenor_years")

    def test_generic_frame_without_contract(self, tmp_path):
        path = tmp_path / "custom.csv"
        df = pd.DataFrame({"date": pd.to_datetime(["2026-10-01"]), "x": [1.0]})
        assert merge_series(path, df, key="date").rows_after == 1
        with pytest.raises(SchemaError, match="key column"):
            merge_series(path, df, key="missing")


# Builders: TARGET-day rule reuse and source precedence
FROZEN_SAMPLE = (
    "Blue-chip price indices\n"
    "Date;SX5P;SX5E;\n"
    ";;;\n"
    "30.12.2015;3000.00;3267.52;\n"
    "31.12.2015;3001.00;3267.52;\n"  # stale repeat -> dropped
    "01.01.2016;3001.00;3267.52;\n"  # TARGET closing day -> dropped
    "04.01.2016;2990.00;3164.76;\n"
    "29.03.2016;0.00;0.00;\n"  # zero placeholder on a weekday -> dropped (non-positive rule)
    "03.10.2016;2870.00;3030.00;\n"
    "04.10.2016;2871.06;3029.50;\n"
)

ROLLING_SAMPLE = "Date;Symbol;Indexvalue;\n" + "".join(
    f"{d};SX5E;{v};\n"
    for d, v in [("22.10.2026", "6087.01"), ("23.10.2026", "6068.22"), ("24.10.2026", "6068.22")]  # 24 Oct is a Saturday -> dropped
)

YAHOO_SAMPLE = "date,timestamp,open,high,low,close,adj_close,volume\n" + "".join(
    f"{d},{d}T00:00:00+02:00,1,1,1,{c},{c},0\n"
    for d, c in [
        ("2016-10-04", "3029.5"),  # overlaps the frozen file: frozen wins
        ("2016-10-05", "3027.419921875"),
        ("2016-10-06", "3017.919921875"),
        ("2026-05-01", "5000.0"),  # TARGET closing day -> dropped
        ("2026-10-22", "6087.009765625"),
        ("2026-10-23", "6068.0"),  # disagrees with the official rolling file by 0.0036%
        ("2026-10-26", "6110.2998046875"),  # live session on the fetch date -> dropped
    ]
)


def vstoxx_frame(days: list[str], level: float, step: float = 0.1) -> pd.DataFrame:
    """A vstoxx_term_structure frame: one row per day, every column at `level` + k * `step` vol points."""
    values = level + step * np.arange(len(days))
    return pd.DataFrame({"date": pd.to_datetime(days), **{c: values for c in store.VSTOXX_COLUMNS}})


class TestRevisionGuardOnEverySeries:
    """A wholesale vendor revision of a STOXX, ECB or Eurex file is refused until a human accepts it, and a value
    outside the contract's plausibility bounds is never written."""

    def test_wholesale_vstoxx_revision_is_refused_then_accepted_and_logged(self, tmp_path, monkeypatch):
        monkeypatch.setattr(build, "today_utc", lambda: date(2026, 10, 27))
        processed = tmp_path / "processed"
        path = processed / "vstoxx_term_structure.csv"
        days = business_days("2026-09-01", 20)
        build.merge_source_file(path, vstoxx_frame(days, 20.0), "2026-10-26", processed, ())
        before = path.read_text()
        assert read_build_checks(processed)["revisions"] == []  # the first build creates the (empty) log
        rescaled = vstoxx_frame(days, 20.0)
        rescaled[list(store.VSTOXX_COLUMNS)] = rescaled[list(store.VSTOXX_COLUMNS)] * 1.1  # every row revised
        with pytest.raises(RevisionError, match=r"--accept-revision vstoxx_term_structure\.csv"):
            build.merge_source_file(path, rescaled, "2026-10-27", processed, ())
        assert path.read_text() == before and read_build_checks(processed)["revisions"] == []
        result, logged = build.merge_source_file(path, rescaled, "2026-10-27", processed, ("vstoxx_term_structure.csv",))
        assert result.changed == 20 and len(logged) == 1
        (entry,) = read_build_checks(processed)["revisions"]
        assert entry["file"] == "vstoxx_term_structure.csv" and entry["kind"] == "whole_file_revision" and entry["rows_revised"] == 20
        assert entry["accepted"].startswith("--accept-revision") and entry["archive_date"] == "2026-10-27" and entry["ticker"] == build.SOURCE_LABELS["vstoxx_term_structure.csv"]
        report = build.build_all(["vstoxx"], root=tmp_path / "no_raw", processed=processed, accept_revisions=("x.csv",))
        assert report["vstoxx"]["ok"] is False  # no raw archive: reported as not ok

    def test_ordinary_corrections_pass_unreported_and_the_guard_needs_ten_rows(self, tmp_path):
        path = tmp_path / "vstoxx_term_structure.csv"
        days = business_days("2026-09-01", 40)
        merge_series(path, vstoxx_frame(days, 20.0))
        corrected = vstoxx_frame(days, 20.0)
        corrected.loc[3, "V2TX"] = 21.7  # one print corrected: 1 row of 40, under both limits
        r = merge_series(path, corrected)
        assert r.changed == 1 and r.revisions == ()
        short = tmp_path / "short" / "ecb_estr.csv"
        merge_series(short, pd.DataFrame({"date": pd.to_datetime(days[:9]), "rate": 0.019}))
        r = merge_series(short, pd.DataFrame({"date": pd.to_datetime(days[:9]), "rate": 0.020}))  # 9 rows: below REVISION_MIN_ROWS
        assert r.changed == 9 and r.revisions == ()

    def test_a_value_outside_the_bounds_is_never_written(self, tmp_path):
        path = tmp_path / "ecb_estr.csv"
        days = business_days("2026-09-01", 5)
        merge_series(path, pd.DataFrame({"date": pd.to_datetime(days), "rate": 0.0193}))
        before = path.read_text()
        in_percent = pd.DataFrame({"date": pd.to_datetime(business_days("2026-09-08", 2)), "rate": 1.93})  # a unit change: % not decimal
        with pytest.raises(store.PlausibilityError, match="ecb_estr.csv"):
            merge_series(path, in_percent)
        assert path.read_text() == before
        assert issubclass(store.PlausibilityError, SchemaError)
        vol = tmp_path / "vstoxx_term_structure.csv"
        frame = vstoxx_frame(days, 20.0)
        frame.loc[2, "V6I6"] = 0.2  # a VSTOXX print in decimals
        with pytest.raises(store.PlausibilityError, match="V6I6"):
            merge_series(vol, frame)
        assert not vol.exists()
        frame.loc[2, "V6I6"] = np.nan  # an unpublished value is not a breach
        assert merge_series(vol, frame).appended == 5

    def test_every_contract_but_the_index_history_has_bounds(self):
        bounded = {name for name, c in CONTRACTS.items() if c.bounds}
        assert bounded == {"sx5t_history", "vstoxx_term_structure", "ecb_yield_curve", "ecb_estr", "sx5e_dividend_points", "fexd_settlements", "fesx_settlements"}
        assert CONTRACTS["basket_closes"].auto_accept_group_replacement and not CONTRACTS["sx5e_history"].auto_accept_group_replacement


UNIT_COLUMNS = {"ecb_estr.csv": "rate", "ecb_yield_curve.csv": "zero_rate", "fexd_settlements.csv": "settle"}


def unit_frame(name: str, days: list[str]) -> pd.DataFrame:
    """A frame of `name` (a key of UNIT_COLUMNS) on `days`, at today's levels with a small daily drift.

    ESTR 2.44 % (+0.1 bp a day); the AAA and all-issuer curves at 1, 5 and 10 years; three FEXD maturities (+0.1 point a day).
    """
    k = np.arange(len(days))
    if name == "ecb_estr.csv":
        return pd.DataFrame({"date": pd.to_datetime(days), "rate": 0.0244 + 1e-5 * k})
    if name == "ecb_yield_curve.csv":
        tenors = {1.0: 0.0215, 5.0: 0.0311, 10.0: 0.0337}
        rows = [(d, c, t, r + (0.0005 if c == "all" else 0.0) + 1e-5 * i) for i, d in enumerate(days) for c in ("aaa", "all") for t, r in tenors.items()]
        return pd.DataFrame(rows, columns=["date", "curve", "tenor_years", "zero_rate"]).assign(date=lambda f: pd.to_datetime(f["date"]))
    settles = {"2026-12-18": 172.3, "2027-12-17": 187.8, "2028-12-15": 192.5}
    rows = [(d, m, s + 0.1 * i) for i, d in enumerate(days) for m, s in settles.items()]
    return pd.DataFrame(rows, columns=["date", "maturity", "settle"]).assign(date=lambda f: pd.to_datetime(f["date"]), maturity=lambda f: pd.to_datetime(f["maturity"]))


def unit_message(name: str, rows: str, factor: float) -> str:
    """Regex of the UnitChangeError message: the file, the column, the row set ("revised" or "appended") and the factor."""
    return rf"{re.escape(name)}: .*{UNIT_COLUMNS[name]}: the \d+ {rows} row\(s\) [^;]* {re.escape(f'{factor:.3g}')} times"


class TestUnitCheck:
    """A x100 or /100 unit change of the ECB rates, FEXD settlements, dividend points and index
    closes is refused at the merge (`store.check_units`), on the revised overlap and on appended dates, even when it passes
    the bounds and the vendor-revision guard (an incremental pull revises fewer than 5 % of the rows on disk)."""

    @pytest.mark.parametrize("factor", [0.01, 100.0])
    @pytest.mark.parametrize("name", list(UNIT_COLUMNS))
    def test_a_rescaled_overlap_is_refused_and_nothing_written(self, tmp_path, monkeypatch, name, factor):
        col, days = UNIT_COLUMNS[name], business_days("2024-11-01", 500)
        path = tmp_path / name
        merge_series(path, unit_frame(name, days))
        before = path.read_bytes()
        refresh = unit_frame(name, business_days("2024-11-01", 505))  # the last full pull plus an incremental one (read_archived)
        rescaled = (refresh["date"] >= pd.Timestamp(days[-21])) & (refresh["date"] <= pd.Timestamp(days[-1]))  # the 30-day overlap
        refresh.loc[rescaled, col] *= factor
        refresh.loc[refresh["date"] > pd.Timestamp(days[-1]), col] *= factor  # and the new dates
        with pytest.raises(store.UnitChangeError, match=unit_message(name, "revised", factor)) as err:
            merge_series(path, refresh)
        assert path.read_bytes() == before and isinstance(err.value, store.PlausibilityError)
        assert re.search(unit_message(name, "appended", factor), str(err.value))
        if factor == 0.01:  # with the unit check off, the /100 merge is written without a revision record
            monkeypatch.setattr(store, "check_units", lambda *a, **k: None)
            r = merge_series(path, refresh)
            assert r.written and r.revisions == () and r.changed / r.rows_before < store.REVISION_SHARE_LIMIT

    @pytest.mark.parametrize("factor", [0.01, 100.0])
    @pytest.mark.parametrize("name", list(UNIT_COLUMNS))
    def test_rescaled_new_dates_alone_are_refused_against_the_last_values_on_disk(self, tmp_path, name, factor):
        col, days = UNIT_COLUMNS[name], business_days("2026-08-03", 60)
        path = tmp_path / name
        merge_series(path, unit_frame(name, days[:55]))
        before = path.read_bytes()
        refresh = unit_frame(name, days)  # the overlap unchanged, five new dates in the new unit
        new = refresh["date"] > pd.Timestamp(days[54])
        refresh.loc[new, col] *= factor
        for frame in (refresh, refresh[new]):  # with the overlap, and a pull of the new dates only
            with pytest.raises(store.UnitChangeError, match=unit_message(name, "appended", factor) + " the last values on disk"):
                merge_series(path, frame)
        assert path.read_bytes() == before

    @pytest.mark.parametrize("name, level, series", [("ecb_yield_curve.csv", "curve", "aaa"), ("fexd_settlements.csv", "maturity", "2027-12-17")])
    def test_one_series_rescaled_alone_is_refused_by_its_own_median(self, tmp_path, name, level, series):
        """One ECB curve (or one FEXD maturity) /100 while the others are unchanged is refused: the median is taken per
        `Contract.unit_series` value, not pooled over the file.
        """
        col, days = UNIT_COLUMNS[name], business_days("2026-08-03", 60)
        path = tmp_path / name
        merge_series(path, unit_frame(name, days[:55]))
        before = path.read_bytes()
        refresh = unit_frame(name, days)
        alone = refresh[level] == (pd.Timestamp(series) if level == "maturity" else series)
        new = refresh["date"] > pd.Timestamp(days[54])
        refresh.loc[new & alone, col] /= 100.0
        with pytest.raises(store.UnitChangeError, match=unit_message(name, "appended", 0.01) + rf" the last values on disk .*per {level} .*1 of the \d+ judged refused"):
            merge_series(path, refresh)
        revised = unit_frame(name, days[:55])
        overlap = revised["date"] > pd.Timestamp(days[34])
        revised.loc[overlap & ~(revised[level] == (pd.Timestamp(series) if level == "maturity" else series)), col] *= 1.01  # a correction of the others
        revised.loc[overlap & (revised[level] == (pd.Timestamp(series) if level == "maturity" else series)), col] /= 100.0  # and the series /100
        with pytest.raises(store.UnitChangeError, match=unit_message(name, "revised", 0.01) + rf" their values on disk \(median ratio per {level}: 1 of the \d+ judged refused"):
            merge_series(path, revised)
        assert path.read_bytes() == before

    def test_the_tenors_of_a_curve_are_pooled(self, tmp_path):
        """One tenor /100 among the tenors of its curve is not refused: the median is taken over the whole ECB curve, since a
        per-tenor median fails on near-zero tenors (all-issuer 5y on 2020-03-26, AAA 10y on 2016-09-08).
        """
        name, days = "ecb_yield_curve.csv", business_days("2026-08-03", 60)
        path = tmp_path / name
        merge_series(path, unit_frame(name, days[:55]))
        refresh = unit_frame(name, days)
        refresh.loc[(refresh["date"] > pd.Timestamp(days[54])) & (refresh["curve"] == "aaa") & (refresh["tenor_years"] == 10.0), "zero_rate"] /= 100.0
        assert merge_series(path, refresh).appended == 30

    def test_ordinary_corrections_and_market_moves_are_accepted(self, tmp_path):
        days = business_days("2024-11-01", 500)
        for name, col in UNIT_COLUMNS.items():
            path = tmp_path / name
            merge_series(path, unit_frame(name, days))
            refresh = unit_frame(name, business_days("2024-11-01", 505))
            overlap = (refresh["date"] >= pd.Timestamp(days[-21])) & (refresh["date"] <= pd.Timestamp(days[-1]))
            new = refresh["date"] > pd.Timestamp(days[-1])
            refresh.loc[overlap, col] *= 1.02  # every overlap print revised by 2 %
            refresh.loc[new, col] *= 0.5  # the new dates halve (2.44 % -> 1.22 %): a move, not a unit
            r = merge_series(path, refresh)
            assert r.changed == int(overlap.sum()) and r.appended == int(new.sum()) and r.revisions == ()
        fexd = tmp_path / "fexd_settlements.csv"
        listed = pd.DataFrame({"date": pd.to_datetime(["2026-10-26"]), "maturity": pd.to_datetime(["2036-12-19"]), "settle": [1.665]})
        assert merge_series(fexd, listed).appended == 1  # a maturity just listed has no value on disk to compare with

    @pytest.mark.parametrize("name", ["ecb_estr", "ecb_yield_curve"])
    def test_a_real_negative_rate_overlap_is_corrected_but_never_rescaled(self, tmp_path, name):
        src = DATA_PROCESSED / f"{name}.csv"
        if not src.exists():
            pytest.skip(f"{src.name} absent")
        col = UNIT_COLUMNS[f"{name}.csv"]
        real = read_series(src)
        window = real[(real["date"] >= "2019-10-01") & (real["date"] <= "2021-12-31")].reset_index(drop=True)  # negative-rate years
        path = tmp_path / f"{name}.csv"
        merge_series(path, window[window["date"] <= "2021-11-30"])
        before = path.read_bytes()
        overlap = (window["date"] > "2021-10-31") & (window["date"] <= "2021-11-30")
        new = window["date"] > "2021-11-30"
        assert (window.loc[overlap, col] < 0).mean() > 0.5  # real negative prints (the curve: near-zero long tenors too)
        rescaled = window.copy()
        rescaled.loc[overlap | new, col] /= 100.0
        with pytest.raises(store.UnitChangeError, match=unit_message(f"{name}.csv", "revised", 0.01)):
            merge_series(path, rescaled)
        assert path.read_bytes() == before
        corrected = window.copy()
        corrected.loc[overlap, col] -= 0.0001  # an ordinary correction of every overlap print by -1 bp, signs crossing zero included
        r = merge_series(path, corrected)
        assert r.changed == int(overlap.sum()) and r.appended == int(new.sum()) and r.revisions == ()

    def test_accept_revision_never_waives_the_unit_check(self, tmp_path):
        days = business_days("2026-08-03", 40)
        path = tmp_path / "ecb_estr.csv"
        merge_series(path, unit_frame("ecb_estr.csv", days))
        before = path.read_bytes()
        whole = unit_frame("ecb_estr.csv", days).assign(rate=lambda f: f["rate"] / 100.0)  # every row: a wholesale revision too
        with pytest.raises(store.UnitChangeError, match=r"0\.01 times.*--accept-revision does not waive"):
            merge_series(path, whole, accept_revision=True)
        with pytest.raises(store.UnitChangeError):
            build.merge_source_file(path, whole, "2026-10-27", tmp_path, ("ecb_estr.csv",))
        assert path.read_bytes() == before and not (tmp_path / BUILD_CHECKS_FILE).exists()  # nothing merged, nothing logged
        with pytest.raises(RevisionError):  # an ordinary rescaling by 1.1 is still the revision guard's
            merge_series(path, whole.assign(rate=lambda f: f["rate"] * 110.0))

    def test_values_within_the_floor_are_not_judged(self, tmp_path):
        """The documented limit: ESTR at -0.09 % (2022-07-27 to 2022-09-13) lies within RATE_UNIT_FLOOR, so a ratio cannot tell a unit."""
        days = business_days("2020-09-01", 505)
        on_disk = pd.DataFrame({"date": pd.to_datetime(days[:500]), "rate": np.where(np.arange(500) < 475, -0.0054, -0.0009)})
        path = tmp_path / "ecb_estr.csv"
        merge_series(path, on_disk)
        rescaled = pd.DataFrame({"date": pd.to_datetime(days), "rate": np.r_[on_disk["rate"].to_numpy()[:479], np.full(26, -0.0009 / 100.0)]})
        assert abs(-0.0009) <= CONTRACTS["ecb_estr"].unit_floors["rate"] < abs(-0.0054)
        r = merge_series(path, rescaled)  # the last 21 rows on disk and 5 new dates /100: not judged, merged
        assert r.changed == 21 and r.appended == 5 and r.revisions == ()

    def test_the_other_index_files_are_covered(self, tmp_path):
        days = business_days("2026-08-03", 30)
        for name, col, level in (("sx5t_history.csv", "close", 16273.0), ("sx5e_history.csv", "close", 6073.0), ("sx5e_dividend_points.csv", "dividend_points", 1422.57)):
            path = tmp_path / name
            frame = pd.DataFrame({"date": pd.to_datetime(days), col: level})
            if "source" in CONTRACTS[name[:-4]].columns:
                frame["source"] = "stoxx_3m"
            merge_series(path, frame.iloc[:25])
            rescaled = frame.copy()
            rescaled.loc[25:, col] = level / 100.0  # inside the bounds of SX5T (100 to 1e6) and of the dividend points (0 to 20,000)
            with pytest.raises(store.UnitChangeError, match=rf"{re.escape(name)}: {col}: the 5 appended row\(s\) are 0\.01 times"):
                merge_series(path, rescaled)

    def test_build_ecb_refuses_a_rescaled_incremental_pull(self, tmp_path):
        full_at, incr_at = datetime(2026, 10, 26, 15, tzinfo=timezone.utc), datetime(2026, 10, 27, 15, tzinfo=timezone.utc)
        for stem in ("estr", "yc_aaa", "yc_all"):
            write_raw("ecb", TODAY, f"{stem}.csv", fx("ecb", f"{stem}_dataonly.csv").encode(), url="u", status=200, root=tmp_path, fetched_at=full_at)
        processed = tmp_path / "processed"
        build.build_ecb(root=tmp_path, processed=processed)
        before = {p.name: p.read_bytes() for p in processed.glob("*.csv")}
        for stem in ("estr", "yc_aaa", "yc_all"):  # the ECB switches OBS_VALUE to decimals: the overlap and a new date
            pull = pd.read_csv(io.StringIO(fx("ecb", f"{stem}_dataonly.csv")), dtype=str)
            last = pull[pull["TIME_PERIOD"] == pull["TIME_PERIOD"].max()]
            pull = pd.concat([pull, last.assign(TIME_PERIOD="2026-10-26")], ignore_index=True)
            pull["OBS_VALUE"] = (pull["OBS_VALUE"].astype(float) / 100.0).map(repr)
            write_raw("ecb", date(2026, 10, 27), f"{stem}_since20261022.csv", pull.to_csv(index=False).encode(), url="u", status=200, root=tmp_path, fetched_at=incr_at)
        report = build.build_all(["ecb"], root=tmp_path, processed=processed)
        assert report["ecb"]["ok"] is False and "UnitChangeError: ecb_yield_curve.csv: zero_rate:" in report["ecb"]["error"] and "0.01 times" in report["ecb"]["error"]
        assert {p.name: p.read_bytes() for p in processed.glob("*.csv")} == before
        with pytest.raises(store.UnitChangeError, match=r"ecb_estr\.csv: rate: .*0\.01 times"):
            build.merge_source_file(processed / "ecb_estr.csv", ecb.read_archived("estr", tmp_path)[0], "2026-10-27", processed, ())

    def test_unit_series_are_key_columns_other_than_date(self):
        assert CONTRACTS["ecb_yield_curve"].unit_series == ("curve",) and CONTRACTS["fexd_settlements"].unit_series == ("maturity",)
        assert {name for name, c in CONTRACTS.items() if c.unit_series} == {"ecb_yield_curve", "fexd_settlements"}
        assert all(set(c.unit_series) <= set(c.key) - {"date"} for c in CONTRACTS.values())
        with pytest.raises(ValueError, match="unit_series"):
            store._contract("x", ("date", "v"), ("date",), unit_series=("v",))

    def test_contracts_under_the_unit_check_and_those_their_bounds_cover(self):
        checked = {name for name, c in CONTRACTS.items() if c.unit_floors}
        assert checked == {"ecb_yield_curve", "ecb_estr", "fexd_settlements", "sx5e_dividend_points", "sx5t_history", "sx5e_history"}
        for name, c in CONTRACTS.items():
            if c.bounds and not c.unit_floors:  # VSTOXX, FESX: any in-bounds value x100 or /100 leaves the bounds
                assert all(0 < low and high < 100 * low for low, high in c.bounds.values()), name
        assert not CONTRACTS["basket_closes"].unit_floors  # a stock split is a legitimate rescaling (whole-ticker replacement guard)
        assert all(set(c.unit_floors) <= {col for col, kind in c.dtypes.items() if kind == "float"} for c in CONTRACTS.values() if c.unit_floors)


class TestBuilders:
    def test_sx5e_history_precedence_calendar_and_checks(self, tmp_path, monkeypatch):
        frozen = tmp_path / "hbrbcpe.txt"
        frozen.write_text(FROZEN_SAMPLE)
        write_raw("stoxx", TODAY, "h_3msx5e.txt", ROLLING_SAMPLE.encode(), url="u", status=200, root=tmp_path)
        write_raw("yahoo", TODAY, "STOXX50E.csv", YAHOO_SAMPLE.encode(), url="u", status=200, root=tmp_path)
        legacy = pd.Series([3267.52, 3164.76, 3030.0, 3029.5, 3027.42], index=pd.to_datetime(["2015-12-30", "2016-01-04", "2016-10-03", "2016-10-04", "2016-10-05"]))
        monkeypatch.setattr(history, "build_sx5e_history", lambda: (legacy, {}))  # the raw splice, never the processed file
        processed = tmp_path / "processed"
        result, checks = build.build_sx5e_history(root=tmp_path, processed=processed, frozen_path=frozen)
        df = read_series(processed / "sx5e_history.csv")
        dates = df["date"].dt.strftime("%Y-%m-%d").tolist()
        assert dates == ["2015-12-30", "2016-01-04", "2016-10-03", "2016-10-04", "2016-10-05", "2016-10-06", "2026-10-22", "2026-10-23"]
        by_date = df.set_index("date")
        assert by_date.loc["2016-10-04", "source"] == "stoxx_file" and by_date.loc["2016-10-05", "source"] == "yahoo"
        assert by_date.loc["2026-10-23", "source"] == "stoxx_3m" and by_date.loc["2026-10-23", "close"] == 6068.22
        assert by_date.loc["2016-10-05", "close"] == 3027.42  # Yahoo rounded to two decimals
        cleaning = checks["sources"]["stoxx_file"]["calendar_cleaning"]
        assert cleaning["dropped_target_closing_day"] == 1 and cleaning["dropped_non_positive"] == 1 and cleaning["dropped_stale_repeat"] == 1
        assert checks["sources"]["stoxx_3m"]["calendar_cleaning"]["dropped_weekend"] == 1
        ov = checks["overlap_yahoo_vs_stoxx_3m"]  # history.overlap_validation: official file primary, Yahoo secondary
        assert ov["n_common_days"] == 2 and ov["n_days_above_tolerance"] == 0 and ov["max_relative_difference"] == pytest.approx(0.22 / 6068.0, rel=1e-9)
        assert ov["stoxx_3m_first_date"] == "2026-10-22" and ov["n_yahoo_only_days_in_overlap"] == 0
        rep = checks["legacy_reproduction"]
        assert rep["available"] and rep["n_common_days"] == 5 and rep["max_abs_difference"] == 0.0 and rep["n_only_in_new"] == 3
        checks_file = processed / "sx5e_history_checks.json"
        assert result.rows_after == 8 and checks_file.exists()
        on_disk = json.loads(checks_file.read_text())
        assert "merge" not in on_disk and on_disk["processed_file"]["rows"] == 8 and "merge" in checks  # delta returned, not persisted
        assert read_build_checks(processed)["revisions"] == [] and checks["revisions"] == []
        before = checks_file.read_bytes()
        again, checks2 = build.build_sx5e_history(root=tmp_path, processed=processed, frozen_path=frozen)
        assert again.no_change
        assert checks_file.read_bytes() == before  # same content: not rewritten, generated_at included
        # the check must not read the processed file back: a wrong legacy splice is detected on every run
        monkeypatch.setattr(history, "build_sx5e_history", lambda: (legacy.mul(1.01), {}))
        _, checks3 = build.build_sx5e_history(root=tmp_path, processed=processed, frozen_path=frozen)
        assert checks3["legacy_reproduction"]["n_days_different"] == 5
        assert checks_file.read_bytes() != before  # content changed: rewritten

    def test_official_rolling_rows_are_kept_once_they_leave_the_window(self, tmp_path, monkeypatch):
        """A rolling official print already in the processed file is never replaced by Yahoo once its date ages out.

        Without `build.keep_official_rows` the 2026-10-23 row would flip to Yahoo's 6068.0 (label "yahoo"), which the
        vendor-revision guard cannot see (it compares rows of the same label)."""
        frozen = tmp_path / "hbrbcpe.txt"
        frozen.write_text(FROZEN_SAMPLE)
        legacy = pd.Series([3267.52], index=pd.to_datetime(["2015-12-30"]))
        monkeypatch.setattr(history, "build_sx5e_history", lambda: (legacy, {}))
        write_raw("stoxx", TODAY, "h_3msx5e.txt", ROLLING_SAMPLE.encode(), url="u", status=200, root=tmp_path)
        write_raw("yahoo", TODAY, "STOXX50E.csv", YAHOO_SAMPLE.encode(), url="u", status=200, root=tmp_path)
        processed = tmp_path / "processed"
        build.build_sx5e_history(root=tmp_path, processed=processed, frozen_path=frozen)
        path = processed / "sx5e_history.csv"
        first = read_series(path).set_index("date")
        assert first.loc["2026-10-23", "source"] == "stoxx_3m" and first.loc["2026-10-23", "close"] == 6068.22
        # three months later: the rolling window has moved past October, Yahoo still serves its own 6068.0 for 2026-10-23
        later = date(2027, 1, 28)
        rolling = "Date;Symbol;Indexvalue;\n26.01.2027;SX5E;6200.00;\n27.01.2027;SX5E;6210.00;\n"
        bars = "".join(f"{d},{d}T00:00:00+01:00,1,1,1,{c},{c},0\n" for d, c in [("2027-01-26", "6200.0"), ("2027-01-27", "6210.0")])  # YAHOO_SAMPLE ends 2026-10-26
        write_raw("stoxx", later, "h_3msx5e.txt", rolling.encode(), url="u", status=200, root=tmp_path)
        write_raw("yahoo", later, "STOXX50E.csv", (YAHOO_SAMPLE + bars).encode(), url="u", status=200, root=tmp_path)
        result, checks = build.build_sx5e_history(root=tmp_path, processed=processed, frozen_path=frozen)
        after = read_series(path).set_index("date")
        assert after.loc["2026-10-23", "source"] == "stoxx_3m" and after.loc["2026-10-23", "close"] == 6068.22
        assert after.loc["2026-10-22", "source"] == "stoxx_3m" and after.loc["2026-10-26", "source"] == "yahoo"
        assert after.loc["2027-01-27", "source"] == "stoxx_3m"
        assert checks["stoxx_3m_rows_kept_from_processed_file"] == 2 and result.changed == 0 and result.appended == 3 and result.revisions == ()
        assert json.loads((processed / "sx5e_history_checks.json").read_text())["stoxx_3m_rows_kept_from_processed_file"] == 2
        flipped, kept = build.keep_official_rows(build.splice_index([], None, pd.Series([6068.0], index=pd.to_datetime(["2026-10-23"]))), path)
        assert kept == 1 and flipped["close"].tolist() == [6068.22] and flipped["source"].tolist() == ["stoxx_3m"]
        same, none = build.keep_official_rows(flipped, tmp_path / "absent.csv")
        assert same is flipped and none == 0

    def test_splice_is_history_splice_sources_without_interleaving(self, tmp_path, monkeypatch):
        """build.py imports the splice rule of autocall.backtest.history: a Yahoo bar inside an official span is never used."""
        assert not hasattr(build, "compose") and not hasattr(build, "overlap_check")
        calls = []
        original = history.splice_sources
        monkeypatch.setattr(history, "splice_sources", lambda sources: calls.append([n for n, _ in sources]) or original(sources))
        frozen = pd.Series([10.0, 11.0, 12.0], index=pd.to_datetime(["2016-10-03", "2016-10-05", "2016-10-06"]))  # no 2016-10-04
        rolling = pd.Series([20.0, 21.0], index=pd.to_datetime(["2026-10-21", "2026-10-23"]))  # no 2026-10-22
        yahoo_closes = pd.Series([10.0, 10.5, 11.0, 13.0, 19.0, 20.0, 20.5, 21.0, 22.0], index=pd.to_datetime(
            ["2016-10-03", "2016-10-04", "2016-10-05", "2016-10-07", "2026-10-20", "2026-10-21", "2026-10-22", "2026-10-23", "2026-10-26"]
        ))
        out = build.splice_index([("stoxx_file", frozen)], rolling, yahoo_closes).set_index("date")
        assert calls == [["stoxx_file", "yahoo", "stoxx_3m", "yahoo"]]
        assert out.index.strftime("%Y-%m-%d").tolist() == ["2016-10-03", "2016-10-05", "2016-10-06", "2016-10-07", "2026-10-20", "2026-10-21", "2026-10-23", "2026-10-26"]
        assert out["source"].tolist() == ["stoxx_file"] * 3 + ["yahoo"] * 2 + ["stoxx_3m"] * 2 + ["yahoo"]
        two = build.splice_index([("stoxx_file", frozen)], None, yahoo_closes).reset_index(drop=True)
        expected = history.splice_sources([("stoxx_file", frozen), ("yahoo", yahoo_closes)]).reset_index()
        pd.testing.assert_frame_equal(two, expected, check_exact=True)

    def test_checks_json_paths_are_repository_relative(self, tmp_path):
        assert store.repo_relative(ROOT / "data" / "raw" / "yahoo" / "20261026" / "STOXX50E.csv") == "data/raw/yahoo/20261026/STOXX50E.csv"
        assert store.repo_relative("data/processed/sx5e_history.csv") == "data/processed/sx5e_history.csv"
        assert store.repo_relative(tmp_path / "x.csv") == str(tmp_path / "x.csv")  # outside the repository: unchanged
        assert merge_series(tmp_path / "x.csv", pd.DataFrame({"date": pd.to_datetime(["2026-10-01"]), "x": [1.0]})).path == str(tmp_path / "x.csv")
        committed = DATA_PROCESSED / "sx5e_history_checks.json"
        if not committed.exists():
            pytest.skip("no committed sx5e_history_checks.json")
        text = committed.read_text()
        assert str(ROOT) not in text and "/Users/" not in text, "absolute path in the committed checks JSON"

    def test_vstoxx_and_dividend_points_drop_target_closing_days(self, tmp_path):
        header = "Date;Symbol;Indexvalue\n"
        rows = [("24.03.2005", "12.4834"), ("25.03.2005", "12.4834"), ("29.03.2005", "13.0552"), ("01.05.2026", "20.0"), ("04.05.2026", "21.0")]  # Good Friday 2005, 1 May 2026
        for name, file in stoxx_files.FILES.items():
            if name.startswith("V"):
                write_raw("stoxx", TODAY, file, (header + "".join(f"{d};{name};{v}\n" for d, v in rows)).encode(), url="u", status=200, root=tmp_path)
        write_raw("stoxx", TODAY, "h_sx5edd.txt", (header + "".join(f"{d};SX5EDD;{v}\n" for d, v in rows)).encode(), url="u", status=200, root=tmp_path)
        processed = tmp_path / "processed"
        r, info = build.build_vstoxx(root=tmp_path, processed=processed)
        dates = read_series(processed / "vstoxx_term_structure.csv")["date"].dt.strftime("%Y-%m-%d").tolist()
        assert dates == ["2005-03-24", "2005-03-29", "2026-05-04"] and info["dropped_weekend_or_target_day"] == 2
        r2, _ = build.build_dividend_points(root=tmp_path, processed=processed)
        assert read_series(processed / "sx5e_dividend_points.csv")["date"].dt.strftime("%Y-%m-%d").tolist() == dates

    def test_missing_raw_data_raises_instead_of_fabricating(self, tmp_path):
        with pytest.raises(build.MissingRawData):
            build.build_vstoxx(root=tmp_path, processed=tmp_path / "p")
        with pytest.raises(build.MissingRawData):
            build.build_dividend_points(root=tmp_path, processed=tmp_path / "p")
        with pytest.raises(build.MissingRawData):
            build.build_fexd_settlements(root=tmp_path, processed=tmp_path / "p")
        with pytest.raises(build.MissingRawData):
            build.build_sx5t_history(root=tmp_path, processed=tmp_path / "p")
        report = build.build_all(["vstoxx"], root=tmp_path, processed=tmp_path / "p")
        assert report["vstoxx"]["ok"] is False and "MissingRawData" in report["vstoxx"]["error"]
        assert not (tmp_path / "p").exists()

    def test_vstoxx_and_dividend_points(self, tmp_path):
        for name, file in stoxx_files.FILES.items():
            if name.startswith("V"):
                body = fx("stoxx", "h_v2tx_sample.txt").replace("V2TX", name)
                write_raw("stoxx", TODAY, file, body.encode(), url="u", status=200, root=tmp_path)
        write_raw("stoxx", TODAY, "h_sx5edd.txt", fx("stoxx", "h_sx5edd_sample.txt").encode(), url="u", status=200, root=tmp_path)
        processed = tmp_path / "processed"
        r, info = build.build_vstoxx(root=tmp_path, processed=processed)
        df = read_series(processed / "vstoxx_term_structure.csv")
        assert list(df.columns) == ["date", "V2TX", "V6I1", "V6I2", "V6I3", "V6I4", "V6I5", "V6I6", "V6I7", "V6I8"] and len(df) == 8
        r2, info2 = build.build_dividend_points(root=tmp_path, processed=processed)
        assert r2.rows_after == 9 and info2["source"]["n_decreases"] == 0

    def test_sx5t_history_uses_stale_rule_on_yahoo_mirror(self, tmp_path):
        body = "date,timestamp,open,high,low,close,adj_close,volume\n" + "".join(
            f"{d},{d}T00:00:00+01:00,1,1,1,{c},{c},0\n" for d, c in [("1986-12-31", "804.280029"), ("1987-01-01", "804.280029"), ("1987-01-02", "810.5"), ("2026-10-26", "15081.54")]
        )
        write_raw("yahoo", TODAY, "SX5T.Z.csv", body.encode(), url="u", status=200, root=tmp_path)
        write_raw("stoxx", TODAY, "h_3msx5t.txt", fx("stoxx", "h_3msx5t_sample.txt").encode(), url="u", status=200, root=tmp_path)
        r, checks = build.build_sx5t_history(root=tmp_path, processed=tmp_path / "p")
        df = read_series(tmp_path / "p" / "sx5t_history.csv")
        assert df["date"].dt.strftime("%Y-%m-%d").tolist()[:2] == ["1986-12-31", "1987-01-02"]  # 1 Jan dropped (TARGET day)
        assert df["source"].tolist()[-1] == "stoxx_3m" and df["close"].iloc[-1] == 15095.99 and r.rows_after == 10


# Worst-of basket: Yahoo archives to data/processed/basket_closes.csv
BASKET = yahoo.BASKET_SYMBOLS
# Synthetic stock bars (float32-noisy values as Yahoo serves them; 2026-10-26 is the live session of the fetch day).
STOCK_BARS = [("2026-04-30", 61.29999923706055), ("2026-05-01", 61.29999923706055), ("2026-05-04", 62.04999923706055), ("2026-10-23", 83.44999694824219), ("2026-10-26", 84.0)]


def stock_csv(bars: list[tuple[str, float]], scale: float = 1.0) -> str:
    body = "date,timestamp,open,high,low,close,adj_close,volume\n"
    return body + "".join(f"{d},{d}T00:00:00+02:00,1,1,1,{c * scale!r},{c * scale!r},100\n" for d, c in bars)


def chart_json(path: Path, bars: list[tuple[str, float]], tz: str = "Europe/Paris", exchange: str = "PAR") -> None:
    """Chart API JSON (the format of data/raw/yahoo/<ticker>.json) with 09:00 local session stamps."""
    stamps = [int(pd.Timestamp(f"{d} 09:00", tz=tz).timestamp()) for d, _ in bars]
    result = {"meta": {"exchangeTimezoneName": tz, "exchangeName": exchange}, "timestamp": stamps, "indicators": {"quote": [{"close": [c for _, c in bars]}]}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"chart": {"result": [result]}}))


def archive_basket(root: Path, tickers=BASKET, bars=STOCK_BARS, as_of: date = TODAY) -> None:
    for i, t in enumerate(tickers):
        write_raw("yahoo", as_of, f"{t}.csv", stock_csv(bars, 1.0 + i).encode(), url="u", status=200, root=root)
        write_raw("yahoo", as_of, f"{t}_meta.json", json.dumps({"symbol": t, "exchangeName": "PAR"}).encode(), url="u", status=200, root=root)


def revisions_after_snapshot(tickers, snapshot_last: date, processed: Path = DATA_PROCESSED) -> list[str]:
    """Logged revisions of `tickers` recorded after `snapshot_last` that revised a date on or before it (one line each)."""
    return [
        f"{r['ticker']} {r['kind']} recorded {r['recorded_on']} ({r['rows_revised']} rows from {r['first_revised_date']})"
        for t in tickers
        for r in recorded_revisions(t, recorded_after=snapshot_last, revised_on_or_before=snapshot_last, processed=processed)
    ]


def business_days(start: str, n: int) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(start, periods=n)]


class TestBasket:
    def test_basket_symbols_and_decimal_policy(self):
        from autocall.analysis.config import BASKET as CONFIG_BASKET

        assert yahoo.BASKET_SYMBOLS == tuple(CONFIG_BASKET) == ("TTE.PA", "MC.PA", "SAN.PA")
        # SX5T.Z (frozen since 2015-12-17) left the weekly fetch: fetched once by fetch_frozen_if_missing
        assert yahoo.DEFAULT_SYMBOLS == ("^STOXX50E", *CONFIG_BASKET) and yahoo.FROZEN_SYMBOLS == ("SX5T.Z",)
        assert yahoo.CRITICAL_SYMBOLS == ("^STOXX50E",)
        assert yahoo.decimals_for("^STOXX50E") == yahoo.decimals_for("SX5T.Z") == 2
        assert all(yahoo.decimals_for(t) is None for t in CONFIG_BASKET)  # stocks: never rounded
        assert build.BASKET_CONTRACT.columns == history.BASKET_COLUMNS and build.BASKET_CONTRACT.key == ("date", "ticker")
        assert CONTRACTS["basket_closes"] is build.BASKET_CONTRACT and CONTRACTS["basket_closes"].revision_group == "ticker"
        assert set(build.BASKET_SOURCE_LABELS.values()) == set(history.BASKET_SOURCES)
        assert "basket" in build.SERIES and build.BUILDERS["basket"] is build.build_basket_closes

    def test_fetch_archives_every_default_symbol(self, tmp_path):
        idx = pd.DatetimeIndex(["2026-10-22", "2026-10-23"], tz="Europe/Paris")
        frame = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": [83.0, 83.44999694824219], "Adj Close": 1.0, "Volume": 0}, index=idx)
        calls: list[str] = []

        def downloader(sym, period):
            calls.append(sym)
            return frame, {"symbol": sym}

        out = yahoo.fetch(TODAY, downloader=downloader, root=tmp_path)
        assert list(out) == list(yahoo.DEFAULT_SYMBOLS) and all(e["ok"] for e in out.values())
        names = {f.name for f in (tmp_path / "yahoo" / "20261026").iterdir()}
        assert {"STOXX50E.csv", "TTE.PA.csv", "MC.PA.csv", "SAN.PA.csv", "TTE.PA_meta.json", "manifest.json"} <= names
        assert "SX5T.Z.csv" not in names  # frozen series: not part of the weekly fetch
        frozen = yahoo.fetch_frozen_if_missing(TODAY, downloader=downloader, root=tmp_path)
        assert frozen["SX5T.Z"]["ok"] and (tmp_path / "yahoo" / "20261026" / "SX5T.Z.csv").exists() and calls[-1] == "SX5T.Z"
        n_calls = len(calls)
        again = yahoo.fetch_frozen_if_missing(date(2026, 11, 2), downloader=downloader, root=tmp_path)
        assert again["SX5T.Z"]["ok"] and not again["SX5T.Z"]["changed"] and "frozen series" in again["SX5T.Z"]["skipped"]
        assert len(calls) == n_calls  # archived once: never downloaded again

    def test_latest_close_series_applies_the_policy_and_prefers_the_csv_archive(self, tmp_path):
        chart_json(tmp_path / "yahoo" / "TTE.PA.json", STOCK_BARS[:4])
        s, info = yahoo.latest_close_series("TTE.PA", tmp_path)  # no CSV archive yet: chart JSON
        assert info["format"] == "chart_json" and info["exchange"] == "PAR" and info["archive_date"] is None
        assert s.iloc[0] == 61.29999923706055 and len(s) == 4  # unrounded
        archive_basket(tmp_path, ["TTE.PA"])
        s, info = yahoo.latest_close_series("TTE.PA", tmp_path)
        assert info["format"] == "csv" and info["exchange"] == "PAR" and info["archive_date"] == "2026-10-26"
        assert s.tolist() == [b[1] for b in STOCK_BARS[:4]]  # exact float64 values, live 26 Oct bar dropped
        rounded, _ = yahoo.latest_close_series("TTE.PA", tmp_path, decimals=2)
        assert rounded.iloc[0] == 61.3
        assert yahoo.latest_close_series("MC.PA", tmp_path) is None

    def test_build_contract_idempotence_and_source_labels(self, tmp_path):
        archive_basket(tmp_path)
        processed = tmp_path / "processed"
        result, info = build.build_basket_closes(root=tmp_path, processed=processed)
        path = processed / "basket_closes.csv"
        lines = path.read_text().splitlines()
        assert lines[0] == "date,ticker,close,source"
        assert lines[1:4] == ["2026-04-30,MC.PA,122.5999984741211,yahoo", "2026-04-30,SAN.PA,183.89999771118164,yahoo", "2026-04-30,TTE.PA,61.29999923706055,yahoo"]
        df = history.read_processed_basket(path)
        assert len(df) == 12 and set(df["ticker"]) == set(BASKET) and (df["source"] == "yahoo").all()
        assert pd.Timestamp("2026-05-01") in set(df["date"])  # TARGET closing day kept as published: the loader drops and counts it
        assert pd.Timestamp("2026-10-26") not in set(df["date"])  # live session of the fetch day excluded
        assert result.rows_after == 12 and info["decimals"] == {t: None for t in BASKET}
        assert info["sources"]["TTE.PA"]["format"] == "csv" and info["legacy_equality"]["TTE.PA"]["available"] is False
        again, _ = build.build_basket_closes(root=tmp_path, processed=processed)
        assert again.no_change and path.read_text().splitlines() == lines
        frame, counts = history.load_basket_history(list(BASKET), processed_path=path)
        assert list(frame.columns) == list(BASKET) and frame.index.strftime("%Y-%m-%d").tolist() == ["2026-04-30", "2026-05-04", "2026-10-23"]
        assert counts["per_stock"]["TTE.PA"]["rows_in_file"] == 4 and counts["per_stock"]["TTE.PA"]["dropped_target_closing_day"] == 1

    def test_build_merges_never_deletes_and_refuses_to_shrink(self, tmp_path):
        archive_basket(tmp_path)
        processed = tmp_path / "processed"
        build.build_basket_closes(root=tmp_path, processed=processed)
        # next fetch: one value revised, the oldest bar gone from Yahoo, a new session appended
        later = date(2026, 10, 27)
        bars = [("2026-05-01", 61.29999923706055), ("2026-05-04", 62.5), ("2026-10-23", 83.44999694824219), ("2026-10-26", 84.0)]
        archive_basket(tmp_path, bars=bars, as_of=later)
        result, _ = build.build_basket_closes(root=tmp_path, processed=processed)
        assert (result.appended, result.changed, result.missing_in_new, result.rows_after) == (3, 3, 3, 15)
        df = history.read_processed_basket(processed / "basket_closes.csv")
        assert pd.Timestamp("2026-04-30") in set(df["date"])  # kept from disk
        path = processed / "basket_closes.csv"
        before = path.read_text()
        path.write_text(before.replace("2026-04-30,TTE.PA,61.29999923706055,yahoo\n", "2026-04-30,TTE.PA,61.29999923706055,yahoo\n" * 2))  # duplicated key on disk
        with pytest.raises(HistoryShrinkError, match="never deletes history"):
            build.build_basket_closes(root=tmp_path, processed=processed)
        assert path.read_text().count("\n") == before.count("\n") + 1

    def test_missing_ticker_or_malformed_file_never_writes(self, tmp_path):
        archive_basket(tmp_path, ["TTE.PA", "MC.PA"])
        processed = tmp_path / "processed"
        with pytest.raises(build.MissingRawData, match="SAN.PA"):
            build.build_basket_closes(root=tmp_path, processed=processed)
        assert not processed.exists()
        report = build.build_all(["basket"], root=tmp_path, processed=processed)
        assert report["basket"]["ok"] is False and "MissingRawData" in report["basket"]["error"]
        archive_basket(tmp_path)
        processed.mkdir()
        (processed / "basket_closes.csv").write_text("date,close\n2026-10-23,1.0\n")  # wrong columns on disk
        with pytest.raises(SchemaError):
            build.build_basket_closes(root=tmp_path, processed=processed)
        assert (processed / "basket_closes.csv").read_text() == "date,close\n2026-10-23,1.0\n"

    def test_a_ticker_without_archive_keeps_its_rows_on_disk_and_is_reported_degraded(self, tmp_path):
        archive_basket(tmp_path)
        processed = tmp_path / "processed"
        build.build_basket_closes(root=tmp_path, processed=processed)
        path = processed / "basket_closes.csv"
        before = path.read_text()
        san_rows = [line for line in before.splitlines() if ",SAN.PA," in line]
        assert san_rows
        root2 = tmp_path / "bare"  # a runner without data/raw for SAN.PA (failed fetch, renamed symbol)
        archive_basket(root2, ["TTE.PA", "MC.PA"])
        result, info = build.build_basket_closes(root=root2, processed=processed)
        assert info["degraded"] == ["SAN.PA"] and result.missing_in_new == len(san_rows)
        assert [line for line in path.read_text().splitlines() if ",SAN.PA," in line] == san_rows  # kept as they are
        assert "SAN.PA" not in info["sources"]
        with pytest.raises(build.MissingRawData, match="SAN.PA"):  # no archive and no row on disk: nothing to keep
            build.build_basket_closes(root=root2, processed=tmp_path / "empty")
        assert not (tmp_path / "empty").exists()

    def test_wholesale_yahoo_readjustment_is_a_whole_ticker_replacement_and_is_logged(self, tmp_path, monkeypatch):
        monkeypatch.setattr(build, "today_utc", lambda: date(2026, 10, 27))
        days = business_days("2026-09-01", 12)
        bars = [(d, 40.0 + k) for k, d in enumerate(days)]
        archive_basket(tmp_path, bars=bars)
        processed = tmp_path / "processed"
        build.build_basket_closes(root=tmp_path, processed=processed)
        assert read_build_checks(processed)["revisions"] == []
        # next fetch: Yahoo re-adjusts TTE.PA for a 4:1 split (every bar divided by 4), the other stocks unchanged, one new bar each
        later = date(2026, 10, 27)
        for i, t in enumerate(BASKET):
            scale = 0.25 if t == "TTE.PA" else 1.0 + i
            write_raw("yahoo", later, f"{t}.csv", stock_csv(bars + [("2026-09-17", 60.0)], scale).encode(), url="u", status=200, root=tmp_path)
        result, info = build.build_basket_closes(root=tmp_path, processed=processed)
        assert result.changed == 12 and result.appended == 3
        (rev,) = result.revisions
        assert rev["group"] == "TTE.PA" and rev["kind"] == "whole_group_replacement" and rev["rows_revised"] == rev["rows_on_disk"] == 12
        assert rev["max_abs_relative_change"] == pytest.approx(0.75) and rev["first_revised_date"] == days[0]
        df = history.read_processed_basket(processed / "basket_closes.csv")
        tte = df[df["ticker"] == "TTE.PA"].set_index("date")["close"]
        assert tte.tolist() == [c * 0.25 for _, c in bars] + [15.0]  # every row on the new basis, none left on the old one
        (logged,) = read_build_checks(processed)["revisions"]
        assert logged["ticker"] == "TTE.PA" and logged["file"] == "basket_closes.csv" and logged["recorded_on"] == "2026-10-27" and logged["archive_date"] == "2026-10-27"
        assert info["revisions"] == [logged]
        assert recorded_revisions("TTE.PA", recorded_after=date(2026, 10, 23), revised_on_or_before=date(2026, 10, 23), processed=processed) == [logged]
        assert recorded_revisions("TTE.PA", revised_on_or_before=date(2026, 8, 31), processed=processed) == []  # revised dates after
        assert recorded_revisions("MC.PA", processed=processed) == []
        before = (processed / BUILD_CHECKS_FILE).read_bytes()
        again, _ = build.build_basket_closes(root=tmp_path, processed=processed)
        assert again.no_change and again.revisions == () and (processed / BUILD_CHECKS_FILE).read_bytes() == before

    def test_wholesale_revision_without_the_whole_history_is_refused(self, tmp_path):
        days = business_days("2026-09-01", 12)
        bars = [(d, 40.0 + k) for k, d in enumerate(days)]
        archive_basket(tmp_path, bars=bars)
        processed = tmp_path / "processed"
        build.build_basket_closes(root=tmp_path, processed=processed)
        path = processed / "basket_closes.csv"
        before, log_before = path.read_text(), (processed / BUILD_CHECKS_FILE).read_text()
        later = date(2026, 10, 27)
        for i, t in enumerate(BASKET):  # TTE.PA re-adjusted, and its first bar no longer served: old and new basis would mix
            rows = bars[1:] if t == "TTE.PA" else bars
            write_raw("yahoo", later, f"{t}.csv", stock_csv(rows, 0.25 if t == "TTE.PA" else 1.0 + i).encode(), url="u", status=200, root=tmp_path)
        with pytest.raises(RevisionError, match="whole-ticker replacement.*lacks 1 of its keys"):
            build.build_basket_closes(root=tmp_path, processed=processed)
        assert path.read_text() == before and (processed / BUILD_CHECKS_FILE).read_text() == log_before
        report = build.build_all(["basket"], root=tmp_path, processed=processed)
        assert report["basket"]["ok"] is False and "RevisionError" in report["basket"]["error"]

    def test_small_correction_is_applied_row_by_row_and_logged(self, tmp_path):
        days = business_days("2026-09-01", 12)
        bars = [(d, 40.0 + k) for k, d in enumerate(days)]
        archive_basket(tmp_path, bars=bars)
        processed = tmp_path / "processed"
        build.build_basket_closes(root=tmp_path, processed=processed)
        corrected = bars[:-1] + [(bars[-1][0], 52.5)]  # Yahoo corrects one close
        archive_basket(tmp_path, bars=corrected, as_of=date(2026, 10, 27))
        result, _ = build.build_basket_closes(root=tmp_path, processed=processed)
        assert result.changed == 3 and {r["kind"] for r in result.revisions} == {"rows"} and {r["rows_revised"] for r in result.revisions} == {1}
        assert len(read_build_checks(processed)["revisions"]) == 3 and REVISION_MIN_ROWS > 1

    def test_index_history_guard_covers_the_yahoo_rows_only(self, tmp_path):
        """sx5e_history: only rows labelled yahoo on disk and in the refresh are a Yahoo revision; a label change is not."""
        path = tmp_path / "sx5e_history.csv"
        days = business_days("2026-01-05", 15)
        merge_series(path, pd.DataFrame({"date": pd.to_datetime(days), "close": np.arange(15.0) + 100, "source": ["stoxx_3m"] * 3 + ["yahoo"] * 12}))
        revised = pd.DataFrame({"date": pd.to_datetime(days), "close": np.arange(15.0) + 100.5, "source": ["yahoo"] * 3 + ["yahoo"] * 12})
        before = path.read_text()
        # a wholesale revision of the index history is never merged without review: only the stock basket is
        # accepted automatically (a split re-adjusts every bar); the error names the command that accepts it
        with pytest.raises(RevisionError, match=r"--accept-revision sx5e_history\.csv"):
            merge_series(path, revised)
        assert path.read_text() == before
        relabel = merge_series(path, revised, accept_revision=True)
        (rev,) = relabel.revisions  # the 3 official rows changed label: not Yahoo revising its own values
        assert rev["group"] == "yahoo" and rev["rows_revised"] == 12 and rev["kind"] == "whole_group_replacement" and relabel.changed == 15
        assert rev["accepted"].startswith("--accept-revision")
        with pytest.raises(RevisionError, match="whole-source replacement"):  # incomplete history: refused even when accepted
            merge_series(path, pd.DataFrame({"date": pd.to_datetime(days[1:]), "close": np.arange(14.0) + 200, "source": "yahoo"}), accept_revision=True)

    def test_legacy_equality_is_exact_and_counts_differences(self, tmp_path):
        archive_basket(tmp_path)
        for i, t in enumerate(BASKET):
            bars = [(d, c * (1.0 + i)) for d, c in STOCK_BARS[:4]]
            if t == "SAN.PA":
                bars = bars[:-1] + [(bars[-1][0], bars[-1][1] + 1e-9)] + [("2026-04-29", 60.0)]  # one day off by 1e-9, one day only in legacy
            chart_json(tmp_path / "yahoo" / f"{t}.json", sorted(bars))
        _, info = build.build_basket_closes(root=tmp_path, processed=tmp_path / "processed")
        eq = info["legacy_equality"]
        assert eq["TTE.PA"]["n_common_days"] == 4 and eq["TTE.PA"]["max_abs_difference"] == 0.0 and eq["TTE.PA"]["n_days_different"] == 0
        assert eq["SAN.PA"]["n_days_different"] == 1 and eq["SAN.PA"]["dates_different"] == ["2026-10-23"]  # no tolerance
        assert eq["SAN.PA"]["n_only_in_legacy"] == 1 and eq["SAN.PA"]["only_in_legacy"] == ["2026-04-29"]

    def test_a_revision_log_that_cannot_be_written_leaves_the_csv_untouched(self, tmp_path):
        """The revision is logged before the CSV is written (store.merge_series on_revisions): never applied unlogged."""
        days = business_days("2026-09-01", 12)
        bars = [(d, 40.0 + k) for k, d in enumerate(days)]
        archive_basket(tmp_path, bars=bars)
        processed = tmp_path / "processed"
        build.build_basket_closes(root=tmp_path, processed=processed)
        path, log_path = processed / "basket_closes.csv", processed / BUILD_CHECKS_FILE
        before = path.read_text()
        log_path.write_text("{truncated")  # unreadable log: never overwritten, the merge must not write either
        later = date(2026, 10, 27)
        for i, t in enumerate(BASKET):
            write_raw("yahoo", later, f"{t}.csv", stock_csv(bars, 0.25 if t == "TTE.PA" else 1.0 + i).encode(), url="u", status=200, root=tmp_path)
        with pytest.raises(ValueError):
            build.build_basket_closes(root=tmp_path, processed=processed)
        assert path.read_text() == before and log_path.read_text() == "{truncated"
        assert build.build_all(["basket"], root=tmp_path, processed=processed)["basket"]["ok"] is False
        log_path.unlink()  # repaired by hand: the next build applies the revision and logs it
        result, info = build.build_basket_closes(root=tmp_path, processed=processed)
        assert result.changed == 12 and [r["kind"] for r in info["revisions"]] == ["whole_group_replacement"]
        assert read_build_checks(processed)["revisions"] == info["revisions"]

    @pytest.mark.raw_data("data/raw/yahoo/TTE.PA.json", "data/raw/yahoo/MC.PA.json", "data/raw/yahoo/SAN.PA.json")
    @pytest.mark.parametrize("ticker", BASKET)
    def test_processed_basket_equals_the_legacy_chart_json_on_common_dates(self, ticker):
        """On every common date the committed file holds exactly the frozen JSON value (stocks unrounded).
        Skipped for a ticker once a Yahoo revision of its frozen dates is recorded in data/processed/build_checks.json after the snapshot (split, spin-off, correction); the other tickers are still compared.
        """
        legacy = history.read_yahoo_chart(history.YAHOO_DIR / f"{ticker}.json")
        legacy_last = legacy.index[-1].date()
        revised = revisions_after_snapshot([ticker], legacy_last)
        if revised:
            pytest.skip(f"Yahoo revision recorded after the legacy snapshot ({legacy_last}) touches legacy dates: {revised}; exact equality with the legacy chart JSON no longer holds by construction")
        assert yahoo.decimals_for(ticker) is None
        df = history.read_processed_basket(history.BASKET_PROCESSED_FILE)
        rows = df[df["ticker"] == ticker]
        new = pd.Series(rows["close"].to_numpy(), index=pd.DatetimeIndex(rows["date"]))
        common = legacy.index.intersection(new.index)
        assert len(common) == len(legacy), f"{ticker}: {len(legacy) - len(common)} legacy dates missing from the processed file"
        assert (new[common].to_numpy() == legacy[common].to_numpy()).all(), ticker  # exact: no tolerance
        assert set(rows.loc[rows["date"] <= pd.Timestamp(legacy_last), "source"]) <= set(history.BASKET_SOURCES)


class TestHealthLogic:
    def test_business_days_skip_weekends_and_target_days(self):
        assert health_mod.business_days_between(date(2026, 10, 23), date(2026, 10, 26)) == 1  # Fri -> Mon
        assert health_mod.business_days_between(date(2026, 12, 24), date(2027, 1, 4)) == 5  # 25 Dec and 1 Jan excluded
        assert health_mod.business_days_between(date(2026, 10, 26), date(2026, 10, 26)) == 0
        assert health_mod.business_days_between(date(2026, 10, 26), date(2026, 10, 23)) == -1

    def test_freshness_threshold(self):
        ok, _ = health_mod.freshness(date(2026, 10, 23), today=date(2026, 11, 6))  # exactly 10 business days
        assert ok
        stale, detail = health_mod.freshness(date(2026, 10, 23), today=date(2026, 11, 9))  # 11 business days
        assert not stale and "11 business days" in detail
        assert health_mod.freshness(None, today=TODAY) == (False, "no last date in payload")

    def test_run_health_checks_aggregates_and_never_raises(self):
        def raising():
            raise ConnectionError("no route")

        checks = {
            "good": lambda: {"ok": True, "detail": "fine", "last_date": "2026-10-23"},
            "stale": lambda: health_mod.result(*health_mod.freshness(date(2026, 9, 1), TODAY), 0.1, date(2026, 9, 1)),
            "broken": raising,
        }
        report = health_mod.run_health_checks(checks, today=TODAY)
        assert report["ok"] is False and set(report["sources"]) == {"good", "stale", "broken"}
        assert report["sources"]["good"]["ok"] and report["sources"]["good"]["latency_s"] is not None
        assert not report["sources"]["stale"]["ok"] and "business days old" in report["sources"]["stale"]["detail"]
        assert not report["sources"]["broken"]["ok"] and "ConnectionError" in report["sources"]["broken"]["detail"]
        assert health_mod.run_health_checks({"good": checks["good"]}, today=TODAY)["ok"] is True
        table = health_mod.format_table(report)
        assert "broken" in table and table.strip().endswith("FAIL (checked " + report["checked_at"] + ")")


@pytest.mark.network
class TestLive:
    def test_stoxx_rolling_file(self):
        r = stoxx_files.health()
        assert r["ok"], r

    def test_eurex_overview(self):
        r = eurex_api.health()
        assert r["ok"], r

    def test_ecb_aaa_5y(self):
        r = ecb.health()
        assert r["ok"], r

    def test_yahoo_sx5e(self):
        r = yahoo.health()
        assert r["ok"], r
