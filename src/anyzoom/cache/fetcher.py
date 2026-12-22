"""Object access for the data jobs: local mirror first, then the shared cache, then the network.

Three modes, set by `sources.fetch_mode`:

* ``writer``: this process owns the pack cache (the job on the data transfer node). Misses are fetched and stored.
* ``client``: another job owns the cache. Misses go to it over the direct channel (cache/channel.py) when one is
  published; if that fails, through the request queue, whose reply says where in the cache each object landed. After
  `timeout` the client can fetch directly (``client_fallback_direct``) without storing.
* ``direct``: no cache; for tests and one-off reads.

Objects that do not exist (absent Zarr chunks, which Zarr reads as fill value) are remembered as such, so a sparse
array does not cost a request per empty chunk on every pass.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..timing import StageClock
from . import http
from .packstore import PackReader, PackWriter, intact, object_id
from .queue import RequestQueue

_MISSING = "404|"


def read_local(path: Path, byte_range: tuple | None) -> bytes | None:
    try:
        with open(path, "rb") as f:
            if byte_range is None:
                return f.read()
            kind = byte_range[0]
            if kind == "range":
                return os.pread(f.fileno(), byte_range[2] - byte_range[1], byte_range[1])
            if kind == "offset":
                f.seek(byte_range[1])
                return f.read()
            size = os.fstat(f.fileno()).st_size
            n = min(byte_range[1], size)
            return os.pread(f.fileno(), n, size - n)
    except FileNotFoundError:
        return None


class FetchError(RuntimeError):
    pass


class Fetcher:
    def __init__(self, mode: str = "direct", cache_root: str | os.PathLike | None = None,
                 cache_bytes: int = 0, pack_bytes: int = 512 * 2**20, queue_root: str | os.PathLike | None = None,
                 client_timeout_s: float = 600.0, client_fallback_direct: bool = True, workers: int = 16,
                 local_prefixes: dict[str, str] | None = None, channel_root: str | os.PathLike | None = None,
                 channel_tls_cert: str = ""):
        if mode not in ("writer", "client", "direct"):
            raise ValueError(f"fetch mode must be writer, client or direct, not {mode!r}")
        self.mode = mode
        self.clock = StageClock()
        self.workers = workers
        # Threads that live as long as the fetcher, because each keeps its HTTP connections open (cache/http.py). A
        # connection opened per request costs a TLS handshake each time. `requests` runs whole lookups for the Zarr
        # store and `network` the misses of one lookup; one pool for both could wait for itself.
        self.requests = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lookup")
        self._network = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="network")
        self.local_prefixes = dict(local_prefixes or {})  # URL prefix -> local directory (validated mirror copies)
        self.client_timeout_s = client_timeout_s
        self.client_fallback_direct = client_fallback_direct
        self.writer: PackWriter | None = None
        self.reader: PackReader | None = None
        self.queue: RequestQueue | None = None
        self.counts = {"local": 0, "cache": 0, "fetched": 0, "missing": 0, "channel": 0, "queued": 0, "fallback": 0, "reread": 0}
        self.channel = None
        self.channel_error = ""
        self._channel_down_until = 0.0
        if mode == "writer":
            self.writer = PackWriter(cache_root, max_bytes=cache_bytes, pack_bytes=pack_bytes)
        elif mode == "client":
            self.reader = PackReader(cache_root)
            self.queue = RequestQueue(queue_root)
            if channel_root is not None:
                from .channel import ChannelClient
                self.channel = ChannelClient(channel_root, timeout_s=client_timeout_s, tls_cert=channel_tls_cert)

    # ----- helpers -----
    def _local(self, url: str, byte_range: tuple | None) -> tuple[bool, bytes | None]:
        for prefix, directory in self.local_prefixes.items():
            if url.startswith(prefix):
                data = read_local(Path(directory) / url[len(prefix):], byte_range)
                return True, data
        return False, None

    def _cached(self, key: str) -> tuple[bool, bytes | None]:
        store = self.writer or self.reader
        if store is None:
            return False, None
        data = store.get(key)
        if data is not None:
            return True, data
        if store.get(_MISSING + key) is not None:
            return True, None
        return False, None

    def _fetch_and_store(self, url: str, byte_range: tuple | None) -> bytes | None:
        t = time.perf_counter()
        data = http.fetch(url, byte_range)
        self.clock.record("network", time.perf_counter() - t, n_bytes=len(data or b""))
        key = http.cache_key(url, byte_range)
        if self.writer is not None:
            with self.clock("cache write"):
                if data is None:
                    self.writer.put(_MISSING + key, b"")
                else:
                    self.writer.put(key, data)
        self.counts["fetched" if data is not None else "missing"] += 1
        return data

    def locate(self, url: str, byte_range: tuple | None) -> list | None:
        """Writer side: where an object sits in the cache, for the queue's reply, with its length and checksum. None if the
        source does not have it, and an empty list if the cache does not (evicted before it was asked for)."""
        key = http.cache_key(url, byte_range)
        w = self.writer
        if w is None:
            return None
        oid = object_id(key)
        with w._mutex:
            if oid in w._open_index:
                w._open_file.flush()
                return [w._open_name, *w._open_index[oid]]
            hit = w._index.get(oid)
        if hit is None and _MISSING + key not in w:
            return []
        return list(hit) if hit else None

    # ----- public -----
    def get(self, url: str, byte_range: tuple | None = None) -> bytes | None:
        return self.get_many([(url, byte_range)])[0]

    def get_many(self, items: list[tuple[str, tuple | None]]) -> list[bytes | None]:
        out: list[bytes | None] = [None] * len(items)
        todo: list[int] = []
        for i, (url, br) in enumerate(items):
            found, data = self._local(url, br)
            if found:
                out[i] = data
                self.counts["local"] += 1
                continue
            t = time.perf_counter()
            found, data = self._cached(http.cache_key(url, br))
            if found:
                self.clock.record("cache read", time.perf_counter() - t, n_bytes=len(data or b""))
                out[i] = data
                self.counts["cache"] += 1
                continue
            todo.append(i)
        if not todo:
            return out
        if self.mode == "client":
            if self.channel is not None and time.monotonic() >= self._channel_down_until:
                from .channel import ChannelError
                try:
                    for i, data in zip(todo, self.channel.get_many([items[i] for i in todo])):
                        out[i] = data
                    self.counts["channel"] += len(todo)
                    return out
                except ChannelError as exc:
                    self.channel_error = str(exc)  # fall back to the file queue; retry the channel in a minute
                    self._channel_down_until = time.monotonic() + 60
            self._via_queue(items, todo, out)
            return out
        if len(todo) == 1:  # the usual case, one chunk: stay on this thread and its open connection
            out[todo[0]] = self._fetch_and_store(*items[todo[0]])
            return out
        for i, data in zip(todo, self._network.map(lambda j: self._fetch_and_store(*items[j]), todo)):
            out[i] = data
        return out

    def _via_queue(self, items, todo, out) -> None:
        rid = self.queue.submit([items[i] for i in todo])
        self.counts["queued"] += len(todo)
        result = self.queue.wait(rid, timeout=self.client_timeout_s)
        if result is not None:
            if "error" in result:  # never to be taken for missing objects, which Zarr would fill with zeros
                raise FetchError(f"the fetch daemon failed: {result['error']}")
            for i, loc in zip(todo, result["locations"], strict=True):
                out[i] = None if loc is None else self._located(items[i], loc)
            return
        if not self.client_fallback_direct:
            raise TimeoutError(f"fetch daemon did not answer within {self.client_timeout_s} s")
        for i in todo:
            out[i] = http.fetch(*items[i])
            self.counts["fallback"] += 1

    def _located(self, item: tuple, loc: list) -> bytes | None:
        """An object where the daemon said it is. It may have written it a moment ago, and the content can reach this node
        after the size of the file, so a read that fails its check is repeated for a few seconds."""
        if loc:
            name, off, length, *crc = loc
            for wait in (0.05, 0.2, 0.5, 1, 2, 4, 0):
                data = read_local(self.reader.packs_dir / f"{name}.dat", ("range", off, off + length)) if length else b""
                if data is None:  # the pack is gone
                    break
                if intact(data, length, crc[0] if crc else None):
                    return data
                self.counts["reread"] += 1
                time.sleep(wait)
        data = self.reader.get(http.cache_key(*item))
        if data is None and not self.client_fallback_direct:
            raise FetchError(f"{item[0]}: the cache did not return the object that the fetch daemon stored")
        if data is None:
            self.counts["fallback"] += 1
            data = http.fetch(*item)
        return data

    def close(self) -> None:
        self.requests.shutdown(wait=True, cancel_futures=True)
        self._network.shutdown(wait=True, cancel_futures=True)
        if self.writer is not None:
            self.writer.close()
        if self.reader is not None:
            self.reader.close()
