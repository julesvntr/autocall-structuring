"""Download and storage of the market data.

- raw payloads are archived as fetched under `data/raw/<source>/<YYYYMMDD>/` with a `manifest.json`;
- processed series are `data/processed/*.csv`, written only through `store.merge_series`;
- an unreachable or malformed source makes its builder raise, and the previous file stays.
"""

from autocall.data.health import run_health_checks
from autocall.data.store import CONTRACTS, HistoryShrinkError, MergeResult, RevisionError, merge_series, read_series, write_raw

__all__ = [
    "CONTRACTS",
    "HistoryShrinkError",
    "MergeResult",
    "RevisionError",
    "merge_series",
    "read_series",
    "run_health_checks",
    "write_raw",
]
