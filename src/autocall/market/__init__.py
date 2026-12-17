"""Market layer: Eurex settlements -> curves -> implied vols -> surface -> local vol.

Every entry point takes a valuation date (None: the latest snapshot); see `snapshot`.
"""

from autocall.market.eurex import DEFAULT_VALUATION_DATE, list_available_dates, load_snapshot_dir, official_close
from autocall.market.snapshot import (
    MarketSnapshot,
    calibrate,
    list_processed_dates,
    load_market,
    plan_calibration_dates,
    processed_path,
    read_latest_pointer,
    resolve_market_date,
    write_latest_pointer,
)

__all__ = [
    "DEFAULT_VALUATION_DATE",
    "MarketSnapshot",
    "calibrate",
    "list_available_dates",
    "list_processed_dates",
    "load_market",
    "load_snapshot_dir",
    "official_close",
    "plan_calibration_dates",
    "processed_path",
    "read_latest_pointer",
    "resolve_market_date",
    "write_latest_pointer",
]
