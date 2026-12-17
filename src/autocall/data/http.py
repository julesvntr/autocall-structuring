"""HTTP transport shared by the adapters.

Browser-like User-Agent, explicit timeout, at most three attempts with exponential backoff on connection errors
(including `http.client.HTTPException`, which is not an OSError), HTTP 429 and 5xx. Other 4xx answers are returned
as is so that the manifest records the status. TLS is verified against certifi's bundle only.
"""

from __future__ import annotations

import functools
import http.client
import logging
import socket
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

log = logging.getLogger(__name__)


@functools.cache
def ssl_context() -> ssl.SSLContext:
    """SSL context on certifi's CA bundle, built once.

    The macOS system bundle lacks the Sectigo root of data-api.ecb.europa.eu, so there is no fallback to it.
    """
    try:
        import certifi
    except ImportError as e:
        raise ImportError(
            "certifi is not importable: it is a declared dependency of this project (pyproject.toml) and the only CA "
            "bundle autocall.data.http verifies TLS against; run `uv sync` and use `uv run`"
        ) from e
    return ssl.create_default_context(cafile=certifi.where())


USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
)
DEFAULT_TIMEOUT_S = 30.0
MAX_ATTEMPTS = 3
BACKOFF_S = 1.5


@dataclass(frozen=True)
class Response:
    url: str
    status: int
    content: bytes
    latency_s: float
    content_type: str = ""
    final_url: str = ""

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")


Transport = Callable[[str], Response]


class TransportError(RuntimeError):
    """No complete HTTP answer after the allowed attempts (DNS, connection, timeout, truncated body, bad status line)."""


def http_get(
    url: str,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    attempts: int = MAX_ATTEMPTS,
    backoff_s: float = BACKOFF_S,
    headers: dict[str, str] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Response:
    """GET `url` with retries; returns the last response or raises TransportError."""
    context = ssl_context()
    req_headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if headers:
        req_headers.update(headers)
    last_error: Exception | None = None
    last_response: Response | None = None
    for attempt in range(attempts):
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=timeout_s, context=context) as resp:
                content = resp.read()
                last_response = Response(
                    url, resp.status, content, time.perf_counter() - t0, resp.headers.get("Content-Type", ""), resp.geturl()
                )
        except urllib.error.HTTPError as e:
            try:
                body = e.read() if hasattr(e, "read") else b""
            except (http.client.HTTPException, OSError):  # an error body cut short: the status is kept, the body dropped
                body = b""
            ctype = e.headers.get("Content-Type", "") if e.headers is not None else ""
            last_response = Response(url, e.code, body, time.perf_counter() - t0, ctype, e.geturl() or url)
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError, http.client.HTTPException) as e:
            last_error = e
            log.warning("GET %s attempt %d/%d failed: %s", url, attempt + 1, attempts, e)
            if attempt + 1 < attempts:
                sleep(backoff_s * 2**attempt)
            continue
        if last_response.status == 429 or last_response.status >= 500:
            log.warning("GET %s attempt %d/%d: HTTP %d", url, attempt + 1, attempts, last_response.status)
            if attempt + 1 < attempts:
                sleep(backoff_s * 2**attempt)
            continue
        return last_response
    if last_response is not None:
        return last_response
    raise TransportError(f"GET {url}: no response after {attempts} attempts ({last_error})")
