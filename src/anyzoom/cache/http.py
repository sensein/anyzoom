"""HTTP range requests with retries, shared by the fetch daemon, the pool filler and the mirror check."""

from __future__ import annotations

import threading

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

USER_AGENT = "anyzoom/0.1 (+https://github.com/sensein/anyzoom)"
_local = threading.local()


def session() -> requests.Session:
    """One pooled session per thread."""
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        retry = Retry(total=6, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=("GET", "HEAD"))
        adapter = HTTPAdapter(max_retries=retry, pool_connections=32, pool_maxsize=32)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        s.headers["User-Agent"] = USER_AGENT
        _local.session = s
    return s


def range_header(byte_range: tuple | None) -> dict[str, str]:
    """byte_range: None (whole object), ("range", start, end_exclusive), ("offset", start) or ("suffix", n)."""
    if byte_range is None:
        return {}
    kind = byte_range[0]
    if kind == "range":
        _, start, end = byte_range
        if end <= start:
            raise ValueError(f"empty byte range {byte_range}")
        return {"Range": f"bytes={start}-{end - 1}"}
    if kind == "offset":
        return {"Range": f"bytes={byte_range[1]}-"}
    if kind == "suffix":
        return {"Range": f"bytes=-{byte_range[1]}"}
    raise ValueError(f"unknown byte range {byte_range}")


def fetch(url: str, byte_range: tuple | None = None, timeout: float = 120.0) -> bytes | None:
    """GET an object or part of it. Returns None when the object does not exist (403/404 from S3)."""
    r = session().get(url, headers=range_header(byte_range), timeout=timeout)
    if r.status_code in (403, 404):
        return None
    if r.status_code == 416:  # range past the end of the object
        return b""
    r.raise_for_status()
    if byte_range is not None and r.status_code == 200:
        # the server ignored the Range header; slice locally
        data = r.content
        kind = byte_range[0]
        if kind == "range":
            return data[byte_range[1]:byte_range[2]]
        if kind == "offset":
            return data[byte_range[1]:]
        return data[-byte_range[1]:]
    return r.content


def cache_key(url: str, byte_range: tuple | None) -> str:
    return url if byte_range is None else f"{url}|{':'.join(str(x) for x in byte_range)}"
