"""Diff the numeric leaves of two metrics folders or two metrics files.

Usage:
  uv run python scripts/diff_metrics.py A B [--rel-tol X] [--abs-tol X] [--file NAME ...] [--json OUT] [--max-lines N]

A and B: a metrics folder (results/metrics, results/history/<YYYYMMDD>/metrics), a folder holding one (results,
results/history/<YYYYMMDD>), or two .json files. Comparison is exact unless --rel-tol or --abs-tol is given. The
`provenance` block and the duration keys (wall times, load averages, throughputs) are skipped. A changed leaf with a
standard error beside it gets a z-score; added and removed leaves are grouped by parent path. --json writes every
change to OUT.

Exit codes: 0 no change, 1 changes found, 2 an input is missing or unreadable.

Examples:
  uv run python scripts/diff_metrics.py results/history/20261022 results/history/20261023
  uv run python scripts/diff_metrics.py results/history/20261023/metrics results/metrics --file pricing.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from autocall.metrics_diff import diff_files, diff_folders, format_report

EXIT_SAME, EXIT_CHANGED, EXIT_UNREADABLE = 0, 1, 2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", type=Path, help="metrics folder (or file) A, the reference")
    parser.add_argument("b", type=Path, help="metrics folder (or file) B")
    parser.add_argument("--rel-tol", type=float, default=0.0, help="relative tolerance (default 0: bit-identical)")
    parser.add_argument("--abs-tol", type=float, default=0.0, help="absolute tolerance (default 0)")
    parser.add_argument("--file", action="append", default=None, dest="files", help="compare this metrics file only (repeatable), e.g. pricing.json")
    parser.add_argument("--json", type=Path, default=None, help="write the whole diff as JSON to this path")
    parser.add_argument("--max-lines", type=int, default=40, help="changes shown per list (default 40)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for side in (args.a, args.b):
        if not side.exists():
            print(f"diff_metrics: {side} does not exist", file=sys.stderr)
            return EXIT_UNREADABLE
    if args.a.is_file() and args.b.is_file():
        diff = diff_files(args.a, args.b, rel_tol=args.rel_tol, abs_tol=args.abs_tol)
    elif args.a.is_dir() and args.b.is_dir():
        diff = diff_folders(args.a, args.b, rel_tol=args.rel_tol, abs_tol=args.abs_tol, files=args.files)
    else:
        print("diff_metrics: A and B must both be folders or both be files", file=sys.stderr)
        return EXIT_UNREADABLE
    print(format_report(diff, max_lines=args.max_lines))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(diff.to_dict(), indent=2, sort_keys=True) + "\n")
        print(f"wrote {args.json}")
    if diff.unreadable:
        return EXIT_UNREADABLE
    return EXIT_CHANGED if diff.n_changes else EXIT_SAME


if __name__ == "__main__":
    sys.exit(main())
