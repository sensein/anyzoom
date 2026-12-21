"""A read-only Zarr store over HTTP(S) that reads through a `Fetcher` (mirror, shared cache, network).

Works for Zarr v2 (DANDI:000108) and sharded Zarr v3 (DANDI:000243, 001278): Zarr asks for shard indexes and inner
chunks with byte ranges, and each (key, range) is one cache object.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable

from zarr.abc.store import ByteRequest, OffsetByteRequest, RangeByteRequest, Store, SuffixByteRequest
from zarr.core.buffer import Buffer, BufferPrototype, default_buffer_prototype

from .fetcher import Fetcher


def _range(byte_range: ByteRequest | None) -> tuple | None:
    if byte_range is None:
        return None
    if isinstance(byte_range, RangeByteRequest):
        return ("range", byte_range.start, byte_range.end)
    if isinstance(byte_range, OffsetByteRequest):
        return ("offset", byte_range.offset)
    if isinstance(byte_range, SuffixByteRequest):
        return ("suffix", byte_range.suffix)
    raise TypeError(f"unsupported byte range {byte_range!r}")


class CachedHTTPStore(Store):
    supports_writes = False
    supports_deletes = False
    supports_listing = False
    supports_partial_writes = False

    def __init__(self, base_url: str, fetcher: Fetcher):
        super().__init__(read_only=True)
        self.base_url = base_url.rstrip("/") + "/"
        self.fetcher = fetcher

    def __eq__(self, other: object) -> bool:
        return isinstance(other, CachedHTTPStore) and other.base_url == self.base_url

    def __str__(self) -> str:
        return self.base_url

    def __repr__(self) -> str:
        return f"CachedHTTPStore({self.base_url!r}, mode={self.fetcher.mode})"

    def with_read_only(self, read_only: bool = False) -> CachedHTTPStore:
        if not read_only:
            raise ValueError("CachedHTTPStore is read-only")
        return self

    async def get(self, key: str, prototype: BufferPrototype | None = None,
                  byte_range: ByteRequest | None = None) -> Buffer | None:
        prototype = prototype or default_buffer_prototype()
        data = await asyncio.get_running_loop().run_in_executor(
            self.fetcher.requests, self.fetcher.get, self.base_url + key, _range(byte_range))
        return None if data is None else prototype.buffer.from_bytes(data)

    async def get_partial_values(self, prototype: BufferPrototype,
                                 key_ranges: Iterable[tuple[str, ByteRequest | None]]) -> list[Buffer | None]:
        items = [(self.base_url + k, _range(r)) for k, r in key_ranges]
        results = await asyncio.get_running_loop().run_in_executor(self.fetcher.requests, self.fetcher.get_many, items)
        return [None if d is None else prototype.buffer.from_bytes(d) for d in results]

    async def exists(self, key: str) -> bool:
        return (await self.get(key)) is not None

    async def set(self, key: str, value: Buffer) -> None:
        raise PermissionError("CachedHTTPStore is read-only")

    async def delete(self, key: str) -> None:
        raise PermissionError("CachedHTTPStore is read-only")

    async def list(self) -> AsyncIterator[str]:
        raise NotImplementedError("listing is not supported over HTTP")
        yield ""  # pragma: no cover

    async def list_prefix(self, prefix: str) -> AsyncIterator[str]:
        raise NotImplementedError("listing is not supported over HTTP")
        yield ""  # pragma: no cover

    async def list_dir(self, prefix: str) -> AsyncIterator[str]:
        raise NotImplementedError("listing is not supported over HTTP")
        yield ""  # pragma: no cover
