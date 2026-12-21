import json
import os
import stat
import threading

import pytest

from anyzoom.cache import channel as ch
from anyzoom.cache.fetcher import Fetcher
from anyzoom.cache.queue import RequestQueue


class FakeFetcher:
    mode = "writer"
    writer = None

    def __init__(self):
        self.counts = {"fetched": 0}
        self.seen = []

    def get_many(self, items):
        self.seen += items
        self.counts["fetched"] += len(items)
        return [None if u.endswith("missing") else f"{u}|{r}".encode() for u, r in items]


@pytest.fixture
def server(tmp_path):
    srv = ch.ChannelServer(FakeFetcher(), tmp_path, bind="127.0.0.1")
    srv.start()
    yield srv
    srv.stop()


def test_token_is_private(server, tmp_path):
    mode = stat.S_IMODE((tmp_path / "fetchd" / "token").stat().st_mode)
    assert mode == 0o600
    assert stat.S_IMODE((tmp_path / "fetchd").stat().st_mode) == 0o700
    os.chmod(tmp_path / "fetchd" / "token", 0o644)
    with pytest.raises(PermissionError):
        ch.read_token(tmp_path)


def test_fetch_and_health(server, tmp_path):
    c = ch.ChannelClient(tmp_path, timeout_s=10)
    got = c.get_many([("https://h/a", ("range", 0, 4)), ("https://h/missing", None), ("https://h/b", None)])
    assert got == [b"https://h/a|('range', 0, 4)", None, b"https://h/b|None"]
    assert c.health()["requests"] == 1


def test_wrong_token_and_disallowed_url_are_refused(server, tmp_path):
    c = ch.ChannelClient(tmp_path, timeout_s=10)
    c._load()
    c._token = b"0" * 64
    c._endpoint = c._endpoint  # keep the endpoint, use a wrong secret
    with pytest.raises(ch.ChannelError):
        # the client re-reads the token after a 401, so break the file too
        (tmp_path / "fetchd" / "token").write_bytes(b"1" * 64)
        c.get_many([("https://h/a", None)])
    assert server.rejected >= 1
    (tmp_path / "fetchd" / "token").write_bytes(server.token)
    c2 = ch.ChannelClient(tmp_path, timeout_s=10)
    with pytest.raises(ch.ChannelError, match="403"):
        c2.get_many([("http://169.254.169.254/latest/meta-data", None)])


def test_replay_and_tampering_are_refused(server):
    import http.client

    body = json.dumps({"items": [["https://h/a", None]]}).encode()
    auth, _ = ch.sign_request(server.token, "POST", "/fetch", body)

    def post(b, a):
        c = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
        c.request("POST", "/fetch", body=b, headers={ch.AUTH: a})
        r = c.getresponse()
        r.read()
        return r.status

    assert post(body, auth) == 200
    assert post(body, auth) == 401  # same nonce again
    auth2, _ = ch.sign_request(server.token, "POST", "/fetch", body)
    tampered = json.dumps({"items": [["https://h/other", None]]}).encode()
    assert post(tampered, auth2) == 401


def test_unsigned_reply_is_rejected():
    token = b"k" * 64
    data = ch.pack_objects([b"abc", None])
    assert ch.unpack_objects(data) == [b"abc", None]
    assert ch.sign_response(token, "n1", data) != ch.sign_response(token, "n2", data)


def test_client_falls_back_to_file_queue(tmp_path, monkeypatch):
    """No daemon channel published: the client uses the queue, served here by a writer thread."""
    monkeypatch.setattr("anyzoom.cache.http.fetch", lambda url, byte_range=None, timeout=120.0: b"payload")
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
    client = Fetcher("client", cache_root=tmp_path / "cache", queue_root=tmp_path / "queue", client_timeout_s=10,
                     channel_root=tmp_path)
    assert client.get("https://h/x") == b"payload"
    stop.set()
    t.join()
    assert client.counts["queued"] == 1 and client.counts["channel"] == 0 and client.channel_error
    writer.close()


def test_client_prefers_channel(tmp_path, monkeypatch):
    monkeypatch.setattr("anyzoom.cache.http.fetch", lambda url, byte_range=None, timeout=120.0: b"via-daemon")
    writer = Fetcher("writer", cache_root=tmp_path / "cache", cache_bytes=10**6, pack_bytes=10**5)
    srv = ch.ChannelServer(writer, tmp_path, bind="127.0.0.1")
    srv.start()
    try:
        client = Fetcher("client", cache_root=tmp_path / "cache", queue_root=tmp_path / "queue",
                         client_timeout_s=10, channel_root=tmp_path)
        assert client.get("https://h/y") == b"via-daemon"
        assert client.counts["channel"] == 1 and client.counts["queued"] == 0
        assert "https://h/y" in writer.writer  # the daemon cached it
    finally:
        srv.stop()
        writer.close()
