import threading

import pytest

from anyzoom.cache.fetcher import Fetcher
from anyzoom.cache.packstore import PackReader, PackWriter, WriterLockError, cache_stats
from anyzoom.cache.queue import RequestQueue


def test_put_get_and_reader_sees_sealed(tmp_path):
    w = PackWriter(tmp_path, max_bytes=10_000, pack_bytes=1_000)
    w.put("a", b"x" * 400)
    w.put("b", b"y" * 700)  # seals pack 0 (1,100 bytes >= 1,000)
    assert w.get("a") == b"x" * 400
    r = PackReader(tmp_path, refresh_s=0)
    assert r.get("a") == b"x" * 400 and r.get("b") == b"y" * 700
    w.put("c", b"z" * 10)
    assert r.get("c") is None  # open pack is not visible to readers
    w.seal()
    r.refresh(force=True)
    assert r.get("c") == b"z" * 10
    w.close()


def test_eviction_keeps_cap(tmp_path):
    w = PackWriter(tmp_path, max_bytes=5_000, pack_bytes=1_000)
    for i in range(40):
        w.put(f"k{i}", bytes([i % 256]) * 500)
        assert w.total_bytes <= 5_000
    assert w.get("k0") is None  # oldest packs went first
    assert w.get("k39") == bytes([39]) * 500
    assert w.evicted_bytes > 0
    w.close()
    assert cache_stats(tmp_path)["bytes"] <= 5_000


def test_single_writer_and_restart(tmp_path):
    w = PackWriter(tmp_path, max_bytes=10_000, pack_bytes=1_000)
    with pytest.raises(WriterLockError):
        PackWriter(tmp_path, max_bytes=10_000, pack_bytes=1_000)
    w.put("a", b"1" * 1200)
    w.put("unsealed", b"2" * 10)
    w._open_file.flush()
    w.lock.release()  # simulate a killed writer: no seal
    w2 = PackWriter(tmp_path, max_bytes=10_000, pack_bytes=1_000)
    assert w2.get("a") == b"1" * 1200
    assert w2.get("unsealed") is None  # orphaned pack removed
    w2.close()


def test_queue_round_trip(tmp_path, monkeypatch):
    calls = []

    def fake_fetch(url, byte_range=None, timeout=120.0):
        calls.append((url, byte_range))
        return None if url.endswith("missing") else f"{url}:{byte_range}".encode()

    monkeypatch.setattr("anyzoom.cache.http.fetch", fake_fetch)
    writer = Fetcher("writer", cache_root=tmp_path / "cache", cache_bytes=10**6, pack_bytes=10**5)
    queue = RequestQueue(tmp_path / "queue")
    stop = threading.Event()

    def daemon():
        while not stop.is_set():
            for req in queue.claim():
                writer.get_many(req["items"])
                queue.finish(req, {"locations": [writer.locate(u, r) for u, r in req["items"]]})

    t = threading.Thread(target=daemon)
    t.start()
    client = Fetcher("client", cache_root=tmp_path / "cache", queue_root=tmp_path / "queue", client_timeout_s=10)
    got = client.get_many([("http://h/a", ("range", 0, 4)), ("http://h/missing", None)])
    stop.set()
    t.join()
    assert got == [b"http://h/a:('range', 0, 4)", None]
    # the miss is remembered: a second writer read does not fetch again
    n = len(calls)
    assert writer.get("http://h/missing") is None and len(calls) == n
    writer.close()


def test_a_pack_that_is_not_yet_visible_is_read_again(tmp_path, monkeypatch):
    """Another node can see the new size of the open pack before its content. The client checks length and checksum."""
    from anyzoom.cache import fetcher as module

    monkeypatch.setattr("anyzoom.cache.http.fetch", lambda url, byte_range=None, timeout=120.0: b"payload")
    monkeypatch.setattr(module.time, "sleep", lambda s: None)
    writer = Fetcher("writer", cache_root=tmp_path / "cache", cache_bytes=10**6, pack_bytes=10**5)
    item = ("https://h/x", None)
    writer.get(*item)
    client = Fetcher("client", cache_root=tmp_path / "cache", queue_root=tmp_path / "queue", client_timeout_s=10)
    answers = [b"\0" * 7, b"pay", b"payload"]
    monkeypatch.setattr(module, "read_local", lambda path, r: answers.pop(0))
    client.queue.submit, client.queue.wait = lambda *a, **k: "r", lambda rid, timeout: {"locations": [writer.locate(*item)]}
    assert client.get(*item) == b"payload" and client.counts["reread"] == 2 and not answers
    # it stays unreadable: the source, or an error if that is not allowed, and never bytes that failed the check
    monkeypatch.setattr(module, "read_local", lambda path, r: b"\0" * 7)
    assert client.get(*item) == b"payload" and client.counts["fallback"] == 1
    client.client_fallback_direct = False
    with pytest.raises(module.FetchError):
        client.get(*item)
    # a failed fetch is an error and not a missing object, which Zarr would fill with zeros
    client.queue.wait = lambda rid, timeout: {"locations": [None], "error": "HTTP 503"}
    with pytest.raises(module.FetchError, match="503"):
        client.get(*item)
    writer.close()


def test_a_damaged_object_is_a_miss(tmp_path):
    w = PackWriter(tmp_path, max_bytes=10_000, pack_bytes=1_000)
    w.put("a", b"1" * 1200)  # sealed
    pack = next((tmp_path / "packs").glob("*.dat"))
    reader = PackReader(tmp_path)
    assert reader.get("a") == b"1" * 1200
    pack.write_bytes(b"\0" * 1200)
    assert PackReader(tmp_path).get("a") is None and w.get("a") is None
    w.close()


def test_reads_reuse_a_fixed_set_of_threads(monkeypatch):
    """HTTP sessions belong to threads, so new threads for every read would open a new connection each time."""
    import numpy as np
    import zarr

    from anyzoom.cache import http
    from anyzoom.cache.zarrstore import CachedHTTPStore

    mem = zarr.storage.MemoryStore()
    zarr.create_array(mem, name="0", data=np.arange(32**3, dtype=np.uint16).reshape(32, 32, 32), chunks=(8, 8, 8))
    objects = {k: v.to_bytes() for k, v in mem._store_dict.items()}
    threads = set()

    def fetch(url, byte_range=None):
        threads.add(threading.get_ident())
        return objects.get(url.removeprefix("https://x/"))

    monkeypatch.setattr(http, "fetch", fetch)
    f = Fetcher("direct", workers=4)
    a = zarr.open_group(store=CachedHTTPStore("https://x/", f), mode="r")["0"]
    for _ in range(5):
        assert (a[:] == np.arange(32**3, dtype=np.uint16).reshape(32, 32, 32)).all()
    f.get_many([(f"https://x/0/c/{i}/0/0", None) for i in range(4)])
    assert f.counts["fetched"] > 300 and len(threads) <= 8
    f.close()
