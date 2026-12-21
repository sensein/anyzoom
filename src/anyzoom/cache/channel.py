"""A direct, authenticated channel from compute jobs to the transfer-node job, with the file queue as fallback.

The transfer-node job (`anyzoom fetchd`) runs a small HTTP server on its node. Compute jobs find it through
`<root>/fetchd/endpoint.json` (host, port, Slurm job) and authenticate with a shared secret in `<root>/fetchd/token`,
created by the server with mode 0600 inside a 0700 directory, so only the account that runs the jobs can read it.

The secret never crosses the network. Each request carries a timestamp, a random nonce and an HMAC-SHA256 over the
method, path, timestamp, nonce and body; the server rejects a wrong MAC, a clock skew above `max_skew_s` and a nonce
it has seen. Each response carries an HMAC over the request nonce and the response body, so a client detects a
tampered or replayed answer. The payload itself is public archive data and travels unencrypted unless a certificate
is configured (`channel_tls_cert`, `channel_tls_key`), in which case the server speaks HTTPS and the client checks it
against that certificate.

The server fetches only URLs under `channel_allowed_prefixes` (https:// by default), so the token cannot be used to
make the transfer node reach arbitrary internal addresses.

Wire format of a /fetch reply: 8-byte big-endian header length, a JSON header {"lengths": [n or -1 for missing]},
then the objects back to back.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import os
import secrets
import socket
import ssl
import struct
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .fsutil import atomic_write_json, read_json

AUTH = "X-Anyzoom-Auth"
SIG = "X-Anyzoom-Sig"


# ----- secret and endpoint files ---------------------------------------------------------------------------------
def channel_dir(root: str | os.PathLike) -> Path:
    return Path(root) / "fetchd"


def create_token(root: str | os.PathLike) -> bytes:
    """Write a fresh 256-bit secret, readable only by this user. A new one on every server start."""
    d = channel_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o700)
    path = d / "token"
    tmp = d / f".token.{os.getpid()}"
    token = secrets.token_hex(32).encode()
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(token)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return token


def read_token(root: str | os.PathLike) -> bytes | None:
    path = channel_dir(root) / "token"
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    if st.st_mode & 0o077:
        raise PermissionError(f"{path} is readable by others (mode {oct(st.st_mode & 0o777)}); refusing to use it")
    return path.read_bytes().strip()


# ----- signing ---------------------------------------------------------------------------------------------------
def _mac(token: bytes, *parts: bytes | str) -> str:
    h = hmac.new(token, digestmod=hashlib.sha256)
    for p in parts:
        b = p.encode() if isinstance(p, str) else p
        h.update(len(b).to_bytes(8, "big"))
        h.update(b)
    return h.hexdigest()


def sign_request(token: bytes, method: str, path: str, body: bytes) -> tuple[str, str]:
    ts = f"{time.time():.3f}"
    nonce = secrets.token_hex(16)
    return f"{ts}:{nonce}:{_mac(token, method, path, ts, nonce, hashlib.sha256(body).digest())}", nonce


def sign_response(token: bytes, nonce: str, body: bytes) -> str:
    return _mac(token, "response", nonce, hashlib.sha256(body).digest())


class NonceCache:
    def __init__(self, ttl_s: float):
        self.ttl_s = ttl_s
        self._seen: OrderedDict[str, float] = OrderedDict()
        self._lock = threading.Lock()

    def add(self, nonce: str) -> bool:
        """False if the nonce was seen within the TTL."""
        now = time.monotonic()
        with self._lock:
            while self._seen and next(iter(self._seen.values())) < now - self.ttl_s:
                self._seen.popitem(last=False)
            if nonce in self._seen:
                return False
            self._seen[nonce] = now
            return True


def verify_request(token: bytes, header: str | None, method: str, path: str, body: bytes, nonces: NonceCache,
                   max_skew_s: float = 60.0) -> str | None:
    """Returns the nonce if the request is authentic and fresh, else None."""
    if not header or header.count(":") != 2:
        return None
    ts, nonce, mac = header.split(":")
    try:
        if abs(time.time() - float(ts)) > max_skew_s:
            return None
    except ValueError:
        return None
    want = _mac(token, method, path, ts, nonce, hashlib.sha256(body).digest())
    if not hmac.compare_digest(want, mac):
        return None
    return nonce if nonces.add(nonce) else None


# ----- framing ---------------------------------------------------------------------------------------------------
def pack_objects(objs: list[bytes | None]) -> bytes:
    header = json.dumps({"lengths": [-1 if o is None else len(o) for o in objs]}).encode()
    return struct.pack(">Q", len(header)) + header + b"".join(o for o in objs if o is not None)


def unpack_objects(data: bytes) -> list[bytes | None]:
    (n,) = struct.unpack(">Q", data[:8])
    lengths = json.loads(data[8:8 + n])["lengths"]
    out, off = [], 8 + n
    for length in lengths:
        if length < 0:
            out.append(None)
        else:
            out.append(data[off:off + length])
            off += length
    if off != len(data):
        raise ValueError("reply length does not match its header")
    return out


# ----- server ----------------------------------------------------------------------------------------------------
def default_bind_address() -> str:
    """The address the node's own hostname resolves to (its cluster-internal interface), not 0.0.0.0."""
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"


class ChannelServer:
    def __init__(self, fetcher, root: str | os.PathLike, bind: str = "", port: int = 0,
                 allowed_prefixes: tuple[str, ...] = ("https://",), tls_cert: str = "", tls_key: str = "",
                 max_items: int = 4096, max_skew_s: float = 60.0, advertise: str = ""):
        self.fetcher = fetcher
        self.root = Path(root)
        self.allowed = tuple(allowed_prefixes)
        self.max_items = max_items
        self.max_skew_s = max_skew_s
        self.token = create_token(root)
        self.nonces = NonceCache(ttl_s=2 * max_skew_s)
        self.requests = 0
        self.rejected = 0
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # quiet; the daemon logs counts
                pass

            def _deny(self, code: int, msg: str) -> None:
                server.rejected += 1
                body = msg.encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _reply(self, nonce: str, body: bytes, ctype: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header(SIG, sign_response(server.token, nonce, body))
                self.end_headers()
                self.wfile.write(body)

            def _body(self) -> bytes:
                n = int(self.headers.get("Content-Length", "0"))
                if n > 64 * 2**20:
                    raise ValueError("request too large")
                return self.rfile.read(n) if n else b""

            def _auth(self, body: bytes) -> str | None:
                return verify_request(server.token, self.headers.get(AUTH), self.command, self.path, body,
                                      server.nonces, server.max_skew_s)

            def do_GET(self):
                nonce = self._auth(b"")
                if nonce is None:
                    return self._deny(401, "unauthorized")
                if self.path != "/health":
                    return self._deny(404, "not found")
                stats = {"ok": True, "host": socket.gethostname(), "requests": server.requests,
                         "rejected": server.rejected, "counts": server.fetcher.counts}
                if server.fetcher.writer is not None:
                    stats["cache"] = server.fetcher.writer.stats()
                self._reply(nonce, json.dumps(stats).encode(), "application/json")

            def do_POST(self):
                try:
                    body = self._body()
                except ValueError:
                    return self._deny(413, "too large")
                nonce = self._auth(body)
                if nonce is None:
                    return self._deny(401, "unauthorized")
                if self.path != "/fetch":
                    return self._deny(404, "not found")
                try:
                    items = [(u, tuple(r) if r else None) for u, r in json.loads(body)["items"]]
                except (ValueError, KeyError, TypeError):
                    return self._deny(400, "bad request")
                if len(items) > server.max_items or not all(isinstance(u, str) and u.startswith(server.allowed)
                                                            for u, _ in items):
                    return self._deny(403, "url not allowed")
                server.requests += 1
                try:
                    objs = server.fetcher.get_many(items)
                except Exception as exc:  # report to the client, keep serving
                    return self._deny(502, f"fetch failed: {exc!r}")
                self._reply(nonce, pack_objects(objs), "application/octet-stream")

        self.httpd = ThreadingHTTPServer((bind or default_bind_address(), port), Handler)
        self.httpd.daemon_threads = True
        self.tls = bool(tls_cert and tls_key)
        if self.tls:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.load_cert_chain(tls_cert, tls_key)
            self.httpd.socket = ctx.wrap_socket(self.httpd.socket, server_side=True)
        self.host, self.port = self.httpd.server_address[:2]
        self.advertise = advertise or (socket.getfqdn() if self.host not in ("127.0.0.1", "localhost") else self.host)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> None:
        self.thread.start()
        d = channel_dir(self.root)
        atomic_write_json(d / "endpoint.json", {
            "host": self.advertise, "address": self.host, "port": self.port, "tls": self.tls,
            "pid": os.getpid(), "slurm_job": os.environ.get("SLURM_JOB_ID", ""), "started": time.time()})

    def stop(self) -> None:
        ep = channel_dir(self.root) / "endpoint.json"
        if (read_json(ep, {}) or {}).get("pid") == os.getpid():
            ep.unlink(missing_ok=True)
        self.httpd.shutdown()
        self.httpd.server_close()


# ----- client ----------------------------------------------------------------------------------------------------
class ChannelError(RuntimeError):
    pass


class ChannelClient:
    """Talks to the ChannelServer named in <root>/fetchd/endpoint.json. Raises ChannelError when it cannot."""

    def __init__(self, root: str | os.PathLike, timeout_s: float = 600.0, tls_cert: str = "",
                 connect_timeout_s: float = 10.0):
        self.root = Path(root)
        self.timeout_s = timeout_s
        self.connect_timeout_s = connect_timeout_s
        self.tls_cert = tls_cert
        self._endpoint: dict | None = None
        self._token: bytes | None = None

    def _load(self, force: bool = False) -> tuple[dict, bytes]:
        if force or self._endpoint is None or self._token is None:
            self._endpoint = read_json(channel_dir(self.root) / "endpoint.json")
            self._token = read_token(self.root)
        if not self._endpoint or not self._token:
            raise ChannelError("no fetch daemon endpoint or token")
        return self._endpoint, self._token

    def _conn(self, ep: dict) -> http.client.HTTPConnection:
        hosts = [h for h in (ep.get("host"), ep.get("address")) if h]
        last = None
        for host in hosts:
            try:
                if ep.get("tls"):
                    ctx = ssl.create_default_context(cafile=self.tls_cert or None)
                    if self.tls_cert:
                        ctx.check_hostname = False  # pinned to the configured certificate
                    c = http.client.HTTPSConnection(host, ep["port"], timeout=self.connect_timeout_s, context=ctx)
                else:
                    c = http.client.HTTPConnection(host, ep["port"], timeout=self.connect_timeout_s)
                c.connect()
                c.sock.settimeout(self.timeout_s)  # fetching many objects can take longer than connecting
                return c
            except OSError as exc:
                last = exc
        raise ChannelError(f"cannot reach the fetch daemon at {hosts}:{ep.get('port')}: {last!r}")

    def _call(self, method: str, path: str, body: bytes = b"") -> bytes:
        for attempt in range(2):  # re-read the endpoint once: the daemon may have restarted elsewhere
            ep, token = self._load(force=attempt > 0)
            try:
                c = self._conn(ep)
                auth, nonce = sign_request(token, method, path, body)
                c.request(method, path, body=body or None, headers={AUTH: auth, "Content-Type": "application/json"})
                r = c.getresponse()
                data = r.read()
                c.close()
            except (ChannelError, OSError, http.client.HTTPException) as exc:
                if attempt:
                    raise ChannelError(str(exc)) from exc
                continue
            if r.status == 401 and not attempt:
                continue  # token rotated by a restarted daemon
            if r.status != 200:
                raise ChannelError(f"fetch daemon answered {r.status}: {data[:200]!r}")
            if not hmac.compare_digest(sign_response(token, nonce, data), r.getheader(SIG, "")):
                raise ChannelError("reply failed its signature check")
            return data
        raise ChannelError("fetch daemon refused the request")

    def health(self) -> dict:
        return json.loads(self._call("GET", "/health"))

    def get_many(self, items: list[tuple[str, tuple | None]]) -> list[bytes | None]:
        body = json.dumps({"items": [[u, list(r) if r else None] for u, r in items]}).encode()
        return unpack_objects(self._call("POST", "/fetch", body))
