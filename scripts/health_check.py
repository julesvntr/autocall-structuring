"""Health check for cron alerting: sources, snapshot freshness, processed series, last refresh.

Usage:
  uv run python scripts/health_check.py [--json] [--no-network] [--max-refresh-age-days N] [--quality-details]
                                        [--warnings-exit-code N]

Rows (one table on stdout; exit code 1 when any non-informational row fails):
  source <name>   live check of each data source (reachable, well-formed, last date within 10 business
                  days); "--no-network" skips them
  snapshot        data/processed/market_latest.json: valuation date and its age in TARGET business days
                  (fails beyond 10)
  series <name>   each processed CSV of autocall.data.store.CONTRACTS: last date and age, fails beyond 10
                  business days or when missing. The last date is that of the file's stalest series (each
                  ticker of the worst-of basket, each ECB curve, each VSTOXX sub-index), named in the
                  detail when it lags
  quality <name>  informational data-quality checks (VSTOXX bad prints, sub-indices out of line with their
                  neighbouring tenors, one-day reversals of ln(SX5T / SX5E), vendor revisions logged in
                  data/processed/build_checks.json): "noted" when something is flagged within the last 31
                  days, never counted in the exit code. "--json" adds the entries under "quality",
                  "--quality-details" adds every flag, not only the recent ones
  refresh         results/refresh_status.json: status, valuation date and finish time of the last run of
                  scripts/refresh.py. Fails when missing, failed, or older than --max-refresh-age-days
                  (default 10 calendar days: a weekly job with slack for a long weekend). A "running" status
                  is judged on the run before it while the run lock (results/.refresh.lock) is held, and
                  fails at once when the lock is free (the run died); the 6-hour rule applies only to a
                  status that comes from GitHub, where there is no lock. A results/refresh_failure.json
                  newer than the status file fails it too
  docs            documents rendered by the refresh (README.md, docs/fiche_produit.md,
                  docs/note.md, docs/results.md, docs/term_sheet.md): "WARN" when one still starts with the
                  stale banner of a failed render. A warning, not a failure: the metrics are published, the
                  prose lags (fix the template, `make docs`)
  consistency     market_latest.json against results/metrics/calibration.json: fails when the pointer names
                  another date than the published calibration, except while a refresh is running. "WARN"
                  when the last ok status names another valuation date than calibration.json (a step run by
                  hand with --only)
  backup          the off-machine copy made by scripts/backup_raw.py, judged on the Eurex section of its
                  MANIFEST.json only: fails when a complete Eurex date older than 7 days is missing from the
                  manifest or the destination cannot be read; "WARN" when AUTOCALL_BACKUP_DIR is not set
  eurex archive   the local OESX archive data/raw/eurex: complete dates, the newest, and the margin in TARGET
                  business days before the first date not yet archived leaves the public API window (about
                  20 usable business days; a date out of the window can never be fetched again). Fails on a
                  gap between the first and the newest archived dates or a margin of 5 business days or
                  less; "WARN" at 10 or less, or when there is nothing to judge
Exit code: 1 when a row fails, else 0; a warning alone keeps 0 (--warnings-exit-code N makes it N, as
ops/run_health_check.sh does). The overall line counts the warnings. Nothing here fetches data or writes files.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from datetime import date, datetime, timezone
from pathlib import Path

from autocall import runlock
from autocall.data.eurex_api import archive_status
from autocall.data.health import STALE_AFTER_BUSINESS_DAYS, Check, data_quality_checks, freshness, run_health_checks, series_freshness
from autocall.data.store import CONTRACTS
from autocall.market.snapshot import read_latest_pointer
from autocall.refresh_contract import REFRESH_FAILURE_FILE, RENDERED_DOCS, RUNNING_STALE_HOURS, STALE_BANNER_RE, STATUS_FILE, shown_in_language
from autocall.results import DATA_PROCESSED, DATA_RAW, RESULTS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backup_raw  # noqa: E402 - the manifest of the off-machine backup (the `backup` row reads it)

DEFAULT_MAX_REFRESH_AGE_DAYS = 10
# `eurex archive` row: margin in TARGET business days before the first unarchived date leaves the API window.
EUREX_ARCHIVE_FAIL_MARGIN = 5  # fails at or below: a week of missed daily fetches loses a date for good
EUREX_ARCHIVE_WARN_MARGIN = 10  # warns at or below


def row(check: str, ok: bool, detail: str, last_date: str | None = None, informational: bool = False, warning: bool = False) -> dict:
    """`informational`: never counted, shown "noted" when not ok. `warning`: shown "WARN" when not ok, not counted as a failure."""
    out = {"check": check, "ok": bool(ok), "last_date": last_date, "detail": detail}
    if informational:
        out["informational"] = True
    if warning:
        out["warning"] = True
    return out


def first_line(text: object, limit: int | None = 240, empty: str = "no reason recorded") -> str:
    """First non-empty line of a recorded reason, cut to `limit` characters (None: not cut), with the number of lines left out."""
    lines = [ln.strip() for ln in str(text if text is not None else "").splitlines() if ln.strip()]
    if not lines:
        return empty
    out = lines[0] if limit is None or len(lines[0]) <= limit else lines[0][: limit - 3] + "..."
    return out + (f" (+{len(lines) - 1} more lines)" if len(lines) > 1 else "")


def read_json_or_none(path: Path) -> dict | None | str:
    """The JSON object of `path`, None when the file is missing, an error string when it cannot be read."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        return f"unreadable {path.name}: {e}"
    return data if isinstance(data, dict) else f"{path.name} is not a JSON object"


def parse_time(value: object) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value)).astimezone(timezone.utc) if value else None
    except ValueError:
        return None


def quality_rows(entries: Mapping[str, Mapping]) -> list[dict]:
    return [row(f"quality {name}", e.get("passed", False), str(e.get("detail")), e.get("last_date"), informational=True) for name, e in entries.items()]


def snapshot_row(processed: Path = DATA_PROCESSED, today: date | None = None) -> dict:
    pointer = read_latest_pointer(processed)
    if pointer is None:
        return row("snapshot", False, f"no readable {processed / 'market_latest.json'}")
    if not (Path(processed) / pointer["file"]).exists():
        return row("snapshot", False, f"pointer names a missing file {pointer['file']}", pointer["valuation_date"])
    vd = date.fromisoformat(pointer["valuation_date"])
    ok, detail = freshness(vd, today, STALE_AFTER_BUSINESS_DAYS)
    return row("snapshot", ok, f"{pointer['file']}: {detail}", vd.isoformat())


def series_rows(processed: Path = DATA_PROCESSED, today: date | None = None) -> list[dict]:
    out = []
    for name, contract in CONTRACTS.items():
        r = series_freshness(Path(processed) / f"{name}.csv", contract, today, STALE_AFTER_BUSINESS_DAYS)
        out.append(row(f"series {name}", r["ok"], r["detail"], r["last_date"]))
    return out


LOCK_OTHER = "lock held by another writer"


def run_alive(results: Path, status: Mapping, now: datetime) -> tuple[bool, str]:
    """(alive, how it was judged: "lock held" | "lock free" | LOCK_OTHER | "age") for the run a "running" status describes.

    A status written here is judged by the run lock: held by the run of the status, it is alive whatever its age; free, or
    held by another pid (a short writer after the run died), it is dead. Same rule as `running_elsewhere` in refresh.py.
    The RUNNING_STALE_HOURS age rule is for a GitHub status, an unknown host or a lock file that cannot be probed."""
    if status.get("host") == "local":
        lock = Path(results) / runlock.LOCK_NAME
        try:
            held = runlock.is_held(lock)
        except OSError:
            held = None
        if held is not None:
            if not held:
                return False, "lock free"
            holder = runlock.read_holder(lock)
            try:
                pid = int(status.get("pid"))
            except (TypeError, ValueError):
                pid = None
            if holder is not None and holder.pid is not None and pid is not None and holder.pid != pid:
                return False, LOCK_OTHER
            return True, "lock held"
    started = parse_time(status.get("started_at"))
    return started is not None and (now - started).total_seconds() / 3600 <= RUNNING_STALE_HOURS, "age"


def refresh_row(
    results: Path = RESULTS, today: date | None = None, max_age_days: int = DEFAULT_MAX_REFRESH_AGE_DAYS, now: datetime | None = None
) -> dict:
    path = Path(results) / STATUS_FILE
    status = read_json_or_none(path)
    failure = read_json_or_none(Path(results) / REFRESH_FAILURE_FILE)
    now = now or datetime.now(timezone.utc)
    today = today or now.date()
    if isinstance(status, str):
        return row("refresh", False, status)
    if isinstance(failure, dict):
        failed_at = parse_time(failure.get("finished_at"))
        status_at = parse_time(status.get("finished_at") or status.get("started_at")) if isinstance(status, dict) else None
        if failed_at is not None and (status_at is None or failed_at > status_at):
            return row(
                "refresh",
                False,
                f"{REFRESH_FAILURE_FILE}: the run of {failure.get('finished_at')} failed at the {failure.get('failed_step')} step "
                f"(valuation date {failure.get('attempted_valuation_date')}): {first_line(failure.get('reason'))}",
                failure.get("attempted_valuation_date"),
            )
    if status is None:
        return row("refresh", False, f"{path} missing: scripts/refresh.py has never completed")
    running_note = ""
    if status.get("status") == "running":
        started = parse_time(status.get("started_at"))
        hours = (now - started).total_seconds() / 3600 if started else None
        alive, how = run_alive(results, status, now)
        if not alive:
            if how == LOCK_OTHER:
                holder = runlock.read_holder(Path(results) / runlock.LOCK_NAME)
                why = f"{runlock.LOCK_NAME} is held by another writer" + (f" (pid {holder.pid})" if holder is not None and holder.pid is not None else "")
            else:
                why = f"{runlock.LOCK_NAME} is free" if how == "lock free" else f"> {RUNNING_STALE_HOURS} h, no run lock to probe on this status"
            return row(
                "refresh",
                False,
                f"status running since {status.get('started_at')} (pid {status.get('pid')}, "
                + (f"{hours:.1f} hours" if hours is not None else "start unreadable")
                + f", {why}): the run died without cleaning up (killed, power cut); the next refresh "
                "repairs its leftovers (startup repairs) and resets the pointer to the published date",
            )
        since = f"since {status.get('started_at')} (pid {status.get('pid')})"
        held = ", lock held" if how == "lock held" else ""
        running_note = f"; a refresh is running{held} {since}"
        status = status.get("previous_run") or {}
        if not status.get("status"):
            return row("refresh", True, f"first refresh running{held} {since}")
    state = status.get("status")
    finished = status.get("finished_at")
    vd = status.get("valuation_date")
    finished_at = parse_time(finished)
    age = (today - finished_at.date()).days if finished_at else None
    detail = f"status {state}, valuation date {vd}, finished {finished}" + (f" ({age} days ago)" if age is not None else "")
    if state != "ok":
        return row("refresh", False, detail + f"; reason: {first_line(status.get('reason'))}" + running_note, vd)
    sources = status.get("sources") if isinstance(status.get("sources"), dict) else {}
    if sources and all(isinstance(v, dict) and v.get("status") == "skipped" for v in sources.values()):
        detail += "; nothing fetched in that run (--skip-fetch): the series rows judge the data"
    if age is None or age > max_age_days:
        return row("refresh", False, detail + f"; older than {max_age_days} days" + running_note, vd)
    return row("refresh", True, detail + running_note, vd)


def banners_on_disk(root: Path) -> dict[str, dict]:
    """{target: {"shown", "failed_on"}} for each RENDERED_DOCS file of `root` whose first line is a stale banner; `shown` in English."""
    out = {}
    for target in RENDERED_DOCS:
        path = Path(root) / target
        if not path.is_file():
            continue
        try:
            first = path.read_text(encoding="utf-8").partition("\n")[0]
        except (OSError, UnicodeDecodeError):
            continue
        m = STALE_BANNER_RE.match(first)
        if m:
            out[target] = {"shown": shown_in_language(m.group("shown"), False), "failed_on": m.group("failed_on")}
    return out


def docs_row(results: Path = RESULTS, root: Path | None = None) -> dict:
    """Stale documents: a warning from the banners on disk (render_docs.py run by hand removes them without touching the
    status file) and the docs block of the status file (the problems behind them)."""
    root = Path(root) if root is not None else Path(results).resolve().parent
    status = read_json_or_none(Path(results) / STATUS_FILE)
    block = status.get("docs") if isinstance(status, dict) else None
    block = block if isinstance(block, dict) else {}
    banners = banners_on_disk(root)
    if banners:
        failed_on = block.get("failed_on") or max(b["failed_on"] for b in banners.values())
        shown = sorted({b["shown"] for b in banners.values()})
        problems = block.get("problems") or []
        problem = first_line(problems[0]) if problems else "the problem is not recorded in results/refresh_status.json (docs)"
        return row(
            "docs",
            False,
            f"stale: {', '.join(banners)} still show the metrics of {', '.join(shown)} (rendering failed on {failed_on}): {problem}; "
            "fix the template or the metrics key, then `make docs`",
            failed_on,
            warning=True,
        )
    if block.get("status") == "stale":
        return row("docs", True, f"the status file says stale (failed on {block.get('failed_on')}) but no document carries the banner any more: re-rendered since")
    if block.get("status") == "ok" and block.get("updated_by"):
        return row("docs", True, f"rendered ({block.get('updated_by')}, {block.get('updated_at')})")
    return row("docs", True, "no stale banner in " + ", ".join(RENDERED_DOCS))


def consistency_row(processed: Path = DATA_PROCESSED, results: Path = RESULTS, now: datetime | None = None) -> dict:
    """Pointer vs published calibration.json (fail) and vs the valuation date of the last ok status (warning).

    While a refresh is running the pointer names the date it calibrated until its publish step catches up: ok. The
    `refresh` row judges a run that died."""
    pointer = read_latest_pointer(processed)
    calibration = read_json_or_none(Path(results) / "metrics" / "calibration.json")
    if not isinstance(calibration, dict) or not calibration.get("valuation_date"):
        why = calibration if isinstance(calibration, str) else "results/metrics/calibration.json missing or without valuation_date"
        return row("consistency", False, why)
    published = str(calibration["valuation_date"])
    named = pointer.get("valuation_date") if pointer else None
    status = read_json_or_none(Path(results) / STATUS_FILE)
    if named != published and isinstance(status, dict) and status.get("status") == "running":
        alive, how = run_alive(results, status, now or datetime.now(timezone.utc))
        if alive:
            return row(
                "consistency",
                True,
                f"market_latest.json names {named}, the published calibration.json {published}: a refresh is running"
                f"{', lock held,' if how == 'lock held' else ''} since {status.get('started_at')} "
                "(its calibration moved the pointer, its publish step has not run yet)",
                named,
            )
    if named != published:
        return row(
            "consistency",
            False,
            f"market_latest.json names {named} while results/metrics/calibration.json describes {published}: the app prices a "
            "snapshot the published metrics do not describe (a run killed after its calibration); the next refresh resets the "
            "pointer, or by hand: see ops/README.md (interrupted run)",
            named,
        )
    if isinstance(status, dict) and status.get("status") == "ok" and status.get("valuation_date") not in (None, published):
        return row(
            "consistency",
            False,
            f"pointer and calibration.json name {published}, the last ok refresh {status.get('valuation_date')} (a step run by hand with --only?)",
            published,
            warning=True,
        )
    return row("consistency", True, f"pointer and published calibration.json agree on {published}", published)


def backup_row(raw: Path = DATA_RAW, today: date | None = None, environ: Mapping[str, str] | None = None) -> dict:
    """The off-machine backup (scripts/backup_raw.py), read from its MANIFEST.json only, Eurex section only.

    "WARN" when AUTOCALL_BACKUP_DIR is not set; fails when the destination or its manifest cannot be read, or when a
    complete Eurex date of `raw` older than 7 days is missing from the manifest (the API serves about 21 business days, so
    such a date exists nowhere else once it has left the window)."""
    dest = backup_raw.destination(environ)
    if dest is None:
        return row(
            "backup",
            False,
            f"{backup_raw.BACKUP_DIR_ENV} is not set: nothing copies data/raw/eurex, the frozen raw files (STOXX and Yahoo), the rolling "
            "STOXX files or the uncommitted data/processed, results/history and results/timeseries.csv off this machine (ops/README.md, "
            "section 9)",
            warning=True,
        )
    today = today or datetime.now(timezone.utc).date()
    due = [d for d in backup_raw.complete_eurex_dates(raw) if (today - d).days > backup_raw.BACKUP_DUE_DAYS]
    if not dest.is_dir():
        return row("backup", False, f"destination {dest} does not exist (volume not mounted?)")
    manifest = backup_raw.read_manifest(dest)
    if isinstance(manifest, str):
        return row("backup", False, manifest)
    backed = set((manifest or {}).get("eurex", {}))
    missing = [d for d in due if d.strftime("%Y%m%d") not in backed]
    if missing:
        what = f"no {backup_raw.MANIFEST_NAME} in {dest}" if manifest is None else f"{backup_raw.MANIFEST_NAME} of {dest}"
        return row(
            "backup",
            False,
            f"{what}: {len(missing)} complete Eurex date(s) older than {backup_raw.BACKUP_DUE_DAYS} days not backed up "
            f"(oldest {missing[0].isoformat()}, newest {missing[-1].isoformat()}): uv run python scripts/backup_raw.py backup",
            missing[-1].isoformat(),
        )
    newest = max(backed) if backed else None
    detail = f"{len(backed)} Eurex dates in {backup_raw.MANIFEST_NAME}" + (f", newest {newest}" if newest else "") + f"; none of the {len(due)} complete dates older than {backup_raw.BACKUP_DUE_DAYS} days is missing"
    return row("backup", True, detail, f"{newest[:4]}-{newest[4:6]}-{newest[6:]}" if newest else None)


def eurex_archive_row(raw: Path = DATA_RAW, today: date | None = None) -> dict:
    s = archive_status(raw, today)
    partial = s.get("partial_dates") or []
    partial_note = f"; {len(partial)} incomplete folder(s): {', '.join(partial[:5])}{', ...' if len(partial) > 5 else ''}" if partial else ""
    if not s.get("n_complete"):
        return row("eurex archive", False, f"no complete Eurex date under {raw / 'eurex'}: nothing to judge (a fresh checkout, or the raw archive kept elsewhere){partial_note}", warning=True)
    margin = s.get("margin_business_days")
    detail = f"{s['n_complete']} dates since {s['first']}, newest {s['last']}, margin " + (f"{margin} business days" if margin is not None else "unknown (no readable overview.json header gives the window size)")
    if s.get("first_unarchived_leaves_api"):
        detail += f"; the oldest unarchived session {s['first_unarchived']} leaves the API on {s['first_unarchived_leaves_api']} (with that evening's publication)"
    gaps = s.get("gaps") or []
    if gaps:
        return row(
            "eurex archive",
            False,
            f"{len(gaps)} gap(s) between {s['first']} and {s['last']}: {', '.join(gaps[:5])}{', ...' if len(gaps) > 5 else ''} (refetch while still offered: "
            f"uv run python scripts/fetch_data.py fetch); {detail}{partial_note}",
            s["last"],
        )
    if margin is None:
        return row("eurex archive", False, detail + partial_note, s["last"], warning=True)
    if margin <= EUREX_ARCHIVE_FAIL_MARGIN:
        return row("eurex archive", False, f"{detail} (at most {EUREX_ARCHIVE_FAIL_MARGIN}: fetch now, uv run python scripts/fetch_data.py fetch){partial_note}", s["last"])
    if margin <= EUREX_ARCHIVE_WARN_MARGIN:
        return row("eurex archive", False, f"{detail} (at most {EUREX_ARCHIVE_WARN_MARGIN}){partial_note}", s["last"], warning=True)
    return row("eurex archive", True, detail + partial_note, s["last"])


def collect(
    *,
    network: bool = True,
    source_checks: Mapping[str, Check] | None = None,
    processed: Path = DATA_PROCESSED,
    results: Path = RESULTS,
    today: date | None = None,
    max_refresh_age_days: int = DEFAULT_MAX_REFRESH_AGE_DAYS,
    quality_details: bool = False,
    root: Path | None = None,
    now: datetime | None = None,
    raw: Path | None = None,
) -> dict:
    """Every row; `source_checks` overrides the live checks. Returns {"ok", "warnings", "checked_at", "rows", "quality"}.

    "ok" ignores the informational and the warning rows. `root` defaults to the parent of `results`, `raw` to `<root>/data/raw`.
    """
    rows: list[dict] = []
    if network:
        report = run_health_checks(source_checks, today=today)
        for name, r in report["sources"].items():
            rows.append(row(f"source {name}", r["ok"], r["detail"], r.get("last_date")))
    else:
        rows.append(row("sources", True, "skipped (--no-network)"))
    rows.append(snapshot_row(processed, today))
    rows.extend(series_rows(processed, today))
    quality = data_quality_checks(processed, details=quality_details, today=today)
    rows.extend(quality_rows(quality))
    rows.append(refresh_row(results, today, max_refresh_age_days, now))
    rows.append(docs_row(results, root))
    rows.append(consistency_row(processed, results, now))
    raw_dir = Path(raw) if raw is not None else (Path(root) if root is not None else Path(results).resolve().parent) / "data" / "raw"
    rows.append(backup_row(raw_dir, today))
    rows.append(eurex_archive_row(raw_dir, today))
    return {
        "ok": all(r["ok"] for r in rows if not r.get("informational") and not r.get("warning")),
        "warnings": [r["check"] for r in rows if r.get("warning") and not r["ok"]],
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": rows,
        "quality": quality,
    }


def verdict(r: Mapping) -> str:
    return "ok" if r["ok"] else ("noted" if r.get("informational") else ("WARN" if r.get("warning") else "FAIL"))


def format_table(report: Mapping) -> str:
    rows = [("check", "ok", "last_date", "detail")]
    rows += [(r["check"], verdict(r), str(r.get("last_date")), first_line(r["detail"], limit=None, empty="")) for r in report["rows"]]
    widths = [max(len(r[i]) for r in rows) for i in range(3)]
    lines = ["  ".join(r[i].ljust(widths[i]) for i in range(3)) + "  " + r[3] for r in rows]
    warnings = report.get("warnings") or []
    overall = ("ok" if report["ok"] else "FAIL") + (f", {len(warnings)} warning{'s' if len(warnings) > 1 else ''} ({', '.join(warnings)})" if warnings else "")
    lines.append(f"overall: {overall} (checked {report['checked_at']})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog="\n".join(__doc__.splitlines()[1:]))
    parser.add_argument("--json", action="store_true", help="JSON report instead of the table")
    parser.add_argument("--no-network", action="store_true", help="skip the live source checks")
    parser.add_argument("--max-refresh-age-days", type=int, default=DEFAULT_MAX_REFRESH_AGE_DAYS)
    parser.add_argument("--quality-details", action="store_true", help="every data-quality flag in the JSON report, not only the recent ones")
    parser.add_argument("--warnings-exit-code", type=int, default=0, metavar="N", help="exit code when nothing fails but a warning row is raised (default 0)")
    args = parser.parse_args(argv)
    report = collect(network=not args.no_network, max_refresh_age_days=args.max_refresh_age_days, quality_details=args.quality_details)
    print(json.dumps(report, indent=2) if args.json else format_table(report))
    if not report["ok"]:
        return 1
    return args.warnings_exit_code if report["warnings"] else 0


if __name__ == "__main__":
    sys.exit(main())
