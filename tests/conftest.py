"""Shared pytest configuration.

- Marker `network`: tests that reach live data sources, skipped unless `--run-network` or AUTOCALL_NETWORK=1.
- Marker `raw_data(*paths)`: tests that read git-ignored files under `data/raw/` (repository-relative paths); skipped with the missing paths named when any is absent.
- `assert_json_close(a, b, rel=1e-12)`: compares recomputed floats with a committed metrics file (floats within a relative tolerance, everything else exactly).
  Not equality: the file was written on one machine, and the last digits of a sum, a matrix product or an exponential depend on the BLAS kernel, the vector width and the libm.
- Autouse fixture `no_machine_specific_environment`: AUTOCALL_BACKUP_DIR and AUTOCALL_PING_URL describe this machine, so every test starts without them.
"""

import math
import numbers
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RAW_DATA_HINT = (
    "git-ignored raw data, licences; `uv run python scripts/fetch_data.py fetch` archives today's STOXX, Yahoo and ECB "
    "files and the last 21 Eurex business days; older Eurex dates and the legacy Yahoo chart JSON files "
    "(data/raw/yahoo/*.json) cannot be fetched again"
)


MACHINE_ENV = ("AUTOCALL_BACKUP_DIR", "AUTOCALL_PING_URL")
# Set by the refresh for its pytest gate or on purpose: never removed.
KEPT_ENV = ("AUTOCALL_RESULTS_DIR", "AUTOCALL_REFRESH_GATE", "AUTOCALL_RUNLOCK_HOLDER", "AUTOCALL_NETWORK", "AUTOCALL_MC_WORKERS")


@pytest.fixture(autouse=True)
def no_machine_specific_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in MACHINE_ENV:
        monkeypatch.delenv(name, raising=False)


def missing_raw(paths: tuple[str, ...]) -> list[str]:
    return [p for p in paths if not (REPO / p).exists()]


def _json_mismatch(a, b, rel: float, abs_tol: float, path: str) -> str | None:
    if hasattr(a, "tolist") and not isinstance(a, (str, bytes)):  # numpy scalars and arrays
        a = a.tolist()
    if hasattr(b, "tolist") and not isinstance(b, (str, bytes)):
        b = b.tolist()
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            only_a, only_b = sorted(map(str, set(a) - set(b))), sorted(map(str, set(b) - set(a)))
            return f"{path}: keys differ (only in first: {only_a}, only in second: {only_b})"
        for key in a:
            found = _json_mismatch(a[key], b[key], rel, abs_tol, f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return f"{path}: lengths differ ({len(a)} vs {len(b)})"
        for i, (x, y) in enumerate(zip(a, b)):
            found = _json_mismatch(x, y, rel, abs_tol, f"{path}[{i}]")
            if found:
                return found
        return None
    real = (isinstance(a, numbers.Real) and not isinstance(a, bool)) and (isinstance(b, numbers.Real) and not isinstance(b, bool))
    if real and (isinstance(a, float) or isinstance(b, float)):
        if math.isnan(a) and math.isnan(b):  # NaN has no JSON form
            return None
        if math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol):
            return None
        return f"{path}: {a!r} vs {b!r} (relative difference {abs(a - b) / max(abs(a), abs(b)):.3g}, tolerance {rel:g})"
    if type(a) is not type(b) and not (real and isinstance(a, numbers.Integral) and isinstance(b, numbers.Integral)):
        return f"{path}: types differ ({type(a).__name__} {a!r} vs {type(b).__name__} {b!r})"
    return None if a == b else f"{path}: {a!r} vs {b!r}"


def assert_json_close(a, b, rel: float = 1e-12, abs_tol: float = 0.0) -> None:
    """Floats within `rel` (`math.isclose`, `abs_tol` as the absolute floor; NaN matches NaN).
    Every other leaf is equal and of the same kind (a bool is not an int); keys and lengths match.
    The first difference is reported with its path.
    """
    found = _json_mismatch(a, b, rel, abs_tol, "$")
    assert found is None, found


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--run-network", action="store_true", default=False, help="run tests marked 'network' (live HTTP)")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "network: live network access; skipped unless --run-network or AUTOCALL_NETWORK=1")
    config.addinivalue_line(
        "markers", "raw_data(*paths): reads these repository-relative files under data/raw (git-ignored); skipped, with the missing paths named, when any is absent"
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    run_network = config.getoption("--run-network") or os.environ.get("AUTOCALL_NETWORK") == "1"
    skip_network = pytest.mark.skip(reason="network test: pass --run-network or set AUTOCALL_NETWORK=1")
    for item in items:
        if "network" in item.keywords and not run_network:
            item.add_marker(skip_network)
        for marker in item.iter_markers(name="raw_data"):
            missing = missing_raw(tuple(marker.args))
            if missing:
                item.add_marker(pytest.mark.skip(reason=f"raw data absent: {', '.join(missing)} ({RAW_DATA_HINT})"))
                break
