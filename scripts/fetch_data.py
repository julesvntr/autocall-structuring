"""Fetch raw market data, build the processed CSVs, check the sources.

Usage:
  uv run python scripts/fetch_data.py fetch  [--source eurex|stoxx|yahoo|ecb|all] [--as-of YYYYMMDD] [--full]
  uv run python scripts/fetch_data.py build  [--series sx5e|sx5t|vstoxx|ecb|dividends|fexd|basket|all] [--accept-revision FILE]...
  uv run python scripts/fetch_data.py health [--json]

fetch   archives raw payloads under data/raw/<source>/<YYYYMMDD>/ with a manifest. An archived file is
        never overwritten with other bytes: the line says "kept as archived". Eurex: every business
        date still offered and not yet archived (--as-of: that date only). STOXX, Yahoo, ECB: whole
        files under the fetch date (--as-of relabels the folder). Yahoo: ^STOXX50E and the worst-of
        stocks; SX5T.Z (frozen since 2015-12-17) only when no archive of it exists. ECB pulls from the
        last processed date minus 30 days unless --full.
build   merges the latest archives into data/processed/*.csv (append, overwrite changed rows, never
        delete) and prints what changed. `basket` writes basket_closes.csv. A wholesale vendor revision
        of a file (more than 5% and at least 10 of its rows revised) is refused until reviewed:
        --accept-revision FILE (e.g. vstoxx_term_structure.csv; repeatable) applies it and logs it in
        data/processed/build_checks.json.
health  one table, exit code 1 when any source fails (unreachable, malformed, or last date older than
        10 business days).
Idempotent: a second run writes nothing and says so. Exit code 1 on any failure.
Run lock: `fetch` and `build` take results/.refresh.lock (autocall.runlock) without waiting. While a
refresh or another writer holds it they print one line to stderr, write nothing and exit with code 75
(EX_TEMPFAIL, not a failure). Run by a refresh as a child process they recognise its lock
(AUTOCALL_RUNLOCK_HOLDER) and proceed. `health` writes nothing and takes no lock.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date

from autocall import runlock
from autocall.data import ecb, eurex_api, stoxx_files, yahoo
from autocall.data.build import SERIES, build_all
from autocall.data.health import format_table, run_health_checks
from autocall.data.store import parse_yyyymmdd

SOURCES = ("eurex", "stoxx", "yahoo", "ecb")
LOCKED_COMMANDS = ("fetch", "build")  # these write data/raw or data/processed, so they take the run lock
log = logging.getLogger("fetch_data")


def _as_of(value: str | None) -> date | None:
    return parse_yyyymmdd(value) if value else None


def cmd_fetch(args: argparse.Namespace) -> int:
    sources = SOURCES if args.source == "all" else (args.source,)
    as_of = _as_of(args.as_of)
    failures, changed = 0, 0
    for source in sources:
        try:
            if source == "eurex":
                reports = [eurex_api.fetch(as_of)] if as_of else eurex_api.fetch_missing_days()
                for r in reports:
                    print(r.summary())
                changed += sum(r.files_written for r in reports)
                if not reports:
                    print("eurex: nothing to do (every offered business date is archived)")
            else:
                if source == "stoxx":
                    if stoxx_files.fetch_frozen_if_missing():
                        print("stoxx: frozen hbrbcpe.txt downloaded")
                    entries = stoxx_files.fetch(as_of)
                elif source == "yahoo":
                    entries = yahoo.fetch(as_of)
                    entries.update(yahoo.fetch_frozen_if_missing(as_of))  # SX5T.Z: only when no archive of it exists
                else:
                    start = None if args.full else ecb.incremental_start()
                    entries = ecb.fetch(as_of, start_period=start)
                    print(f"ecb: startPeriod={start or 'full history'}")
                for name, e in entries.items():
                    status = "ok" if e.get("ok") else "FAILED"
                    state = "written" if e.get("changed") else ("unchanged" if e.get("ok") else e.get("detail", ""))
                    if e.get("kept_original") and e.get("ok"):
                        state = "kept as archived (the re-download differs; an archived file is never overwritten)"
                    print(f"{source} {name}: {status}, {e.get('bytes', 0)} bytes, {state}")
                failures += sum(1 for e in entries.values() if not e.get("ok"))
                changed += sum(1 for e in entries.values() if e.get("changed"))
        except Exception as e:  # noqa: BLE001 - one source failing must not hide the others
            log.error("%s: %s: %s", source, type(e).__name__, e)
            print(f"{source}: FAILED ({type(e).__name__}: {e})")
            failures += 1
    print("nothing changed" if changed == 0 else f"{changed} raw files written")
    return 1 if failures else 0


def cmd_build(args: argparse.Namespace) -> int:
    series = list(SERIES) if args.series == "all" else [args.series]
    report = build_all(series, accept_revisions=tuple(args.accept_revision or ()))
    failures = 0
    for name, r in report.items():
        if not r["ok"]:
            failures += 1
            print(f"{name}: FAILED {r['error']}")
            continue
        for key, m in r["results"].items():
            state = "no change" if not m["written"] else f"+{m['appended']} rows, {m['changed']} changed"
            print(f"{key}: {state}; {m['rows_after']} rows {m['first_date']}..{m['last_date']}")
        if name == "sx5e":
            rep = r["info"].get("legacy_reproduction", {})
            if rep.get("available"):
                print(
                    f"  sx5e vs backtest.history: {rep['n_common_days']} common days, max abs diff {rep['max_abs_difference']}, "
                    f"{rep['n_only_in_legacy']} only in legacy, {rep['n_only_in_new']} only in new"
                )
            ov = r["info"].get("overlap_yahoo_vs_stoxx_3m")
            if ov:
                print(f"  yahoo vs stoxx 3m: {ov['n_common_days']} days, max rel diff {ov['max_relative_difference']}, {ov['n_days_above_tolerance']} above 0.05%")
        if name == "basket":
            if r["info"].get("degraded"):
                print(f"  degraded (no Yahoo archive, rows on disk kept): {', '.join(r['info']['degraded'])}")
            for ticker, rep in r["info"]["legacy_equality"].items():
                if rep.get("available"):
                    print(
                        f"  {ticker} vs legacy chart JSON: {rep['n_common_days']} common days, max abs diff {rep['max_abs_difference']}, "
                        f"{rep['n_days_different']} different, {rep['n_only_in_legacy']} only in legacy, {rep['n_only_in_new']} only in new"
                    )
    if all(not m["written"] for r in report.values() if r["ok"] for m in r["results"].values()) and not failures:
        print("nothing changed")
    return 1 if failures else 0


def cmd_health(args: argparse.Namespace) -> int:
    report = run_health_checks()
    print(json.dumps(report, indent=2) if args.json else format_table(report))
    return 0 if report["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fetch", help="archive raw payloads")
    p.add_argument("--source", choices=(*SOURCES, "all"), default="all")
    p.add_argument("--as-of", help="YYYYMMDD: Eurex business date, or archive folder date for the other sources")
    p.add_argument("--full", action="store_true", help="ECB: full history instead of the incremental window")
    p.set_defaults(func=cmd_fetch)
    p = sub.add_parser("build", help="merge archives into data/processed/*.csv")
    p.add_argument("--series", choices=(*SERIES, "all"), default="all")
    p.add_argument(
        "--accept-revision",
        action="append",
        metavar="FILE",
        help="processed file name (e.g. vstoxx_term_structure.csv) whose wholesale vendor revision you reviewed and accept; repeatable",
    )
    p.set_defaults(func=cmd_build)
    p = sub.add_parser("health", help="check every source")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_health)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    if args.command not in LOCKED_COMMANDS:
        return args.func(args)
    try:
        with runlock.hold(purpose=f"fetch_data.py {args.command}"):
            return args.func(args)
    except runlock.LockBusy as e:
        holder = e.holder.describe() if e.holder else "a process that left no record"
        print(
            f"fetch_data.py {args.command}: refused, the run lock results/{runlock.LOCK_NAME} is held by {holder} (a refresh or another writer is "
            "running); nothing was fetched or written. Wait for it to finish (results/refresh_status.json) and run this again.",
            file=sys.stderr,
        )
        return runlock.BUSY_EXIT_CODE


if __name__ == "__main__":
    sys.exit(main())
