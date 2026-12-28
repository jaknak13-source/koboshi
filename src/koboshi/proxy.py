"""The client-facing HTTP server. It stays up while the engine restarts: requests wait for the engine,
and a request whose engine died before the first answer byte is sent again, a limited number of times."""
from __future__ import annotations

import contextlib
import ctypes
import hmac
import http.client
import http.server
import ipaddress
import json
import re
import select
import socket
import socketserver
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from typing import Any, Optional

from . import __version__
from .cache import PATHS, Cache, cache_key, deterministic, finished, replay
from .engine import Engine, say, write_line

# Accept-Encoding stays here too: a compressed answer could neither be cached nor end with an error event.
HOP_BY_HOP = {"accept-encoding", "host", "content-length", "connection", "transfer-encoding", "te", "trailer",
              "upgrade", "keep-alive", "proxy-connection", "x-request-id"}
NOT_RELAYED = {"content-length", "connection", "transfer-encoding", "x-request-id"}
PROBES = ("/health", "/ready")
STATUS_PATH = "/koboshi/status"
REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
ENGINE_ERRORS = (OSError, http.client.HTTPException)
CLIENT_GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)
CRITICAL_PRESSURE = 4
TERMINAL = (b"[DONE]", b"message_stop", b'"error"')


class EngineUnavailable(Exception):
    """No answer from the engine; `retry` tells the client whether trying again can help."""

    def __init__(self, message: str, retry: bool = True) -> None:
        super().__init__(message)
        self.retry = retry


class ClientGone(Exception):
    pass


def memory_pressure() -> int:
    """macOS memory pressure: 1 normal, 2 warning, 4 critical; 0 where the system does not report it."""
    if sys.platform != "darwin":
        return 0
    value, size = ctypes.c_int(0), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
    failed = ctypes.CDLL(None).sysctlbyname(b"kern.memorystatus_vm_pressure_level", ctypes.byref(value),
                                            ctypes.byref(size), None, ctypes.c_size_t(0))
    return 0 if failed else value.value


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def host_name(address: str) -> str:
    """The host in a Host header or in an origin without its scheme: no port, no brackets."""
    return address[1:address.find("]")] if address.startswith("[") else address.partition(":")[0]


def disconnected(client: socket.socket) -> bool:
    """Whether the client closed its connection (a readable socket that has nothing to read)."""
    try:
        poll = select.poll()  # select() fails for descriptors above 1023
        poll.register(client, select.POLLIN)
        if not poll.poll(0):
            return False
        return client.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return True


class Exchange:
    """One request on its way through the engine. A watcher closes the engine connection as soon as the
    client leaves, so an abandoned request does not keep generating."""

    def __init__(self, engine: Engine, client: socket.socket, generates: bool) -> None:
        self.engine, self.client, self.generates = engine, client, generates
        self.connection = http.client.HTTPConnection("127.0.0.1", engine.port)
        self.client_gone = self.connected = False
        self._done = threading.Event()

    def send(self, method: str, path: str, body: bytes, headers: dict[str, str]) -> http.client.HTTPResponse:
        self.connection.connect()
        self.connected = True
        if self.generates:
            self.engine.begin()
        try:
            threading.Thread(target=self._watch, args=(self.connection.sock,), daemon=True).start()
        except RuntimeError:  # out of threads
            self._end()
            raise
        self.connection.request(method, path, body=body or None, headers=headers)
        response = self.connection.getresponse()
        self.progress()
        return response

    def progress(self) -> None:
        if self.generates:
            self.engine.progress()

    def _end(self) -> None:
        if self.generates:
            self.engine.end()

    def _watch(self, upstream: socket.socket) -> None:
        try:
            while not self._done.wait(0.5):
                if disconnected(self.client):
                    self.client_gone = True
                    try:
                        upstream.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    return
        finally:
            self._done.wait()
            self._end()

    def close(self) -> None:
        self._done.set()
        self.connection.close()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 120  # seconds a client may stall while sending its request or reading the answer
    server: Server

    # Logging: one line per request, never its content.

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def log_request(self, code: Any = "-", size: Any = "-") -> None:
        self.answered = int(code)

    def handle_one_request(self) -> None:
        self.command, self.path = "", ""
        self.answered, self.notes, self.request_id = 0, [], uuid.uuid4().hex[:16]
        began = time.monotonic()
        try:
            super().handle_one_request()
        except (*CLIENT_GONE, ClientGone):
            self.server.count("client_gone")
            self.notes.append("client-gone")
            self.close_connection = True
        route = self.path.split("?")[0]
        if self.command and route not in (*PROBES, STATUS_PATH):
            write_line(f"{self.request_id} {self.command} {route[:200]!r} {self.answered or '-'} "
                       f"{time.monotonic() - began:.2f}s {' '.join(self.notes)}".rstrip())

    # Answers.

    def answer(self, status: int, headers: list[tuple[str, str]], body: bytes) -> None:
        self.start_answer(status, headers)
        if self.command == "HEAD":  # the length a GET would have, which only the engine knows
            for name, value in headers:
                if name.lower() == "content-length":
                    self.send_header(name, value)
        elif status not in (204, 304):
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def start_answer(self, status: int, headers: list[tuple[str, str]]) -> None:
        self.send_response_only(status)
        self.log_request(status)
        for name, value in headers:
            if name.lower() not in NOT_RELAYED or (name, value) == ("Connection", "close"):
                self.send_header(name, value)
        self.send_header("X-Request-Id", self.request_id)

    def answer_json(self, status: int, value: Any, headers: tuple[tuple[str, str], ...] = ()) -> None:
        self.answer(status, [("Content-Type", "application/json"), *headers], json.dumps(value).encode())

    def refuse(self, status: int, kind: str, message: str, *headers: tuple[str, str]) -> None:
        """Answer with an error. For a request that is refused before its body was read, take the body
        off the connection first: closing with unread data makes the client lose the answer."""
        unread = status in (400, 401, 403, 411, 413)
        if unread:
            self.close_connection = True
            headers = (*headers, ("Connection", "close"))
        self.answer_json(status, {"error": {"type": kind, "code": status, "message": message}}, headers)
        if unread:
            with contextlib.suppress(OSError):
                self.connection.shutdown(socket.SHUT_WR)
                self.connection.settimeout(1)
                end = time.monotonic() + 5
                while time.monotonic() < end and self.connection.recv(1 << 20):
                    pass

    # Checks before a request is looked at.

    def admitted(self) -> bool:
        given_id = self.headers.get("X-Request-Id", "")
        if REQUEST_ID.fullmatch(given_id):
            self.request_id = given_id
        if not self.path.isascii() or not self.path.isprintable():
            self.refuse(400, "invalid_request_error", "bad request path")
            return False
        route = self.path.split("?")[0]
        # Browsers send the OPTIONS request that precedes a cross-origin call without the key.
        open_route = ((self.command == "OPTIONS" and route != STATUS_PATH)
                      or (self.command in ("GET", "HEAD") and route in PROBES))
        key = self.server.api_key
        if key:
            if open_route:
                return True
            scheme, _, token = self.headers.get("Authorization", "").partition(" ")
            given = token.strip() if scheme.lower() == "bearer" else self.headers.get("x-api-key", "")
            if hmac.compare_digest(given.encode(), key.encode()):
                return True
            self.server.count("unauthorized")
            self.refuse(401, "authentication_error", "missing or wrong API key", ("WWW-Authenticate", "Bearer"))
            return False
        # Without a key only this machine can connect, but a web page in its browser is on this machine
        # too. Its requests carry its Origin, or Sec-Fetch-Site when they load an image or a script; and
        # when its name was pointed at 127.0.0.1 (DNS rebinding), they carry that name as Host.
        origin = self.headers.get("Origin")
        if (self.headers.get("Sec-Fetch-Site") != "cross-site"
                and is_loopback(host_name(self.headers.get("Host", "localhost")))
                and (origin is None or is_loopback(host_name(origin.partition("://")[2])))):
            return True
        self.refuse(403, "permission_error", "without an API key this server only answers localhost and its pages")
        return False

    def read_body(self) -> Optional[bytes]:
        """The request body, or None after refusing it. Every route calls this: a body left on the
        connection, here or in an engine that expects none, would be taken for the next request."""
        if self.headers.get("Transfer-Encoding"):
            self.refuse(411, "invalid_request_error", "send the body with Content-Length")
            return None
        length = self.headers.get("Content-Length", "0").strip()
        if not re.fullmatch(r"[0-9]{1,18}", length):
            self.refuse(400, "invalid_request_error", "bad Content-Length")
            return None
        limit = self.server.max_body if self.command in ("POST", "PUT", "PATCH") else 0
        if int(length) > limit:
            self.refuse(413, "invalid_request_error", f"a {self.command} request body may have {limit} bytes at most")
            return None
        body = self.rfile.read(int(length))
        if len(body) < int(length):
            raise ClientGone
        return body

    # Routes.

    def do_GET(self) -> None:
        if not self.admitted():
            return
        body = self.read_body()
        if body is None:
            return
        route = self.path.split("?")[0]
        if route == STATUS_PATH:
            return self.answer_json(200, self.server.status())
        if route in PROBES and not self.server.engine.ready.is_set():
            return self.answer_json(503, {"status": "starting"}, (("Retry-After", "5"),))
        self.forward(body)

    do_HEAD = do_DELETE = do_OPTIONS = do_GET

    def do_POST(self) -> None:
        if self.admitted():
            body = self.read_body()
            if body is not None:
                self.forward(body)

    do_PUT = do_PATCH = do_POST

    def forward(self, body: bytes) -> None:
        self.server.count("requests")
        with self.server.active():
            self.forward_counted(body)

    def forward_counted(self, body: bytes) -> None:
        # Answers to web pages carry CORS headers for that page, which the cache does not keep.
        cacheable = self.command == "POST" and "Origin" not in self.headers
        key, stream = self.server.lookup_key(self.path, body) if cacheable else (None, False)
        if key and self.server.cache:
            stored = replayed = None
            try:
                stored = self.server.cache.get(key)
                if stored and (finished(stored[1]) or not stream):
                    replayed = replay(stored[1], stream)
            except ValueError:
                pass  # damaged on disk: ask the engine, whose answer replaces it
            if stored and replayed:
                self.server.count("cache_hits")
                self.notes.append("cache-hit")
                headers = [("Content-Type", stored[0]), ("X-Koboshi-Cache", "hit")]
                return self.answer(200, headers, replayed)
        if self.command == "POST" and self.server.shedding:
            self.server.count("shed")
            return self.refuse(503, "overloaded_error", "memory pressure is critical, try again shortly",
                               ("Retry-After", "10"))
        exchange = None
        answer: Optional[bytes]
        try:
            exchange, response = self.ask(body)
            if response.getheader("Content-Type", "").startswith("text/event-stream"):
                answer = self.relay_stream(exchange, response)
            else:
                answer = self.head
                self.answer(response.status, response.getheaders(), answer)
            # The identity is part of the key: do not store when the engine changed meanwhile.
            if (key and self.server.cache and response.status == 200 and answer is not None
                    and (not stream or finished(answer)) and self.server.lookup_key(self.path, body)[0] == key):
                self.server.cache.put(key, response.getheader("Content-Type", ""), answer)
        except EngineUnavailable as error:
            self.server.count("failed")
            # The official OpenAI and Anthropic clients read x-should-retry before they retry on a 5xx.
            self.refuse(503, "engine_unavailable", str(error), ("Retry-After", "5"),
                        ("x-should-retry", "true" if error.retry else "false"))
        finally:
            if exchange:
                exchange.close()

    def ask(self, body: bytes) -> tuple[Exchange, http.client.HTTPResponse]:
        """The engine's response to this request, waiting while the engine restarts. A request the engine
        died on is sent again up to `resend` times, then given up: it may be what kills the engine."""
        engine = self.server.engine
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_BY_HOP}
        headers["X-Request-Id"] = self.request_id
        deadline = time.monotonic() + self.server.wait
        sent = 0
        while True:
            self.wait_for_engine(deadline)
            starts = engine.starts
            exchange = Exchange(engine, self.connection, self.command in ("POST", "PUT", "PATCH"))
            try:
                response = exchange.send(self.command, self.path, body, headers)
                # Read before anything goes to the client, so that an engine that dies here is retried:
                # the whole answer, or the first piece of a stream.
                streamed = response.getheader("Content-Type", "").startswith("text/event-stream")
                self.head = response.read1(65536) if streamed else response.read()
                if streamed and not self.head:
                    raise ConnectionResetError("empty stream")
                exchange.progress()
                return exchange, response
            except ENGINE_ERRORS as error:
                exchange.close()
                if exchange.client_gone or disconnected(self.connection):
                    raise ClientGone from None
                if not exchange.connected:  # it is restarting or its queue is full; it never saw the request
                    if time.monotonic() >= deadline:
                        raise EngineUnavailable("the engine does not accept connections") from None
                    time.sleep(0.2)
                    continue
                sent += 1
                if sent > self.server.resend:
                    raise EngineUnavailable(f"the engine stopped {sent} times while answering this request",
                                            retry=False) from error
                deadline = time.monotonic() + self.server.wait  # the time it ran is not time it waited
                self.server.count("resent")
                self.notes.append("resent")
            except BaseException:
                exchange.close()
                raise
            # Let the supervisor notice the exit before asking whether the engine is ready.
            settle = time.monotonic() + 2
            while engine.ready.is_set() and engine.starts == starts and time.monotonic() < settle:
                time.sleep(0.05)

    def wait_for_engine(self, deadline: float) -> None:
        engine = self.server.engine
        if engine.ready.is_set():
            return
        self.server.count("waited")
        self.notes.append("waited")
        while not engine.ready.is_set():
            if engine.stopping.wait(0.1):
                raise EngineUnavailable("the server is shutting down")
            if disconnected(self.connection):
                raise ClientGone
            if time.monotonic() >= deadline:
                raise EngineUnavailable(f"the engine was not ready within {self.server.wait:.0f} s")

    def relay_stream(self, exchange: Exchange, response: http.client.HTTPResponse) -> Optional[bytes]:
        """Pass the event stream on as it arrives. Returns it when it is complete."""
        self.close_connection = True
        self.start_answer(response.status, response.getheaders())
        self.send_header("Connection", "close")
        self.end_headers()
        chunks, starts = [self.head], exchange.engine.starts
        self.wfile.write(self.head)
        try:
            for chunk in self.chunks(response):
                exchange.progress()
                self.wfile.write(chunk)
                chunks.append(chunk)
            # A chunked stream that breaks off has already raised an error, but an engine that is told to stop
            # may end it properly. Streams of other routes have no terminal event that could be missing.
            known = self.path.split("?")[0] in PATHS
            if (known or not response.chunked) and self.cut_short(exchange.engine, starts, b"".join(chunks[-3:])):
                raise EngineUnavailable("stream ended early")
        except EngineUnavailable:
            if exchange.client_gone:
                raise ClientGone from None
            # Bytes are out, so the request cannot be repeated. Say so inside the stream: a connection
            # that just ends looks like a finished answer to many clients.
            self.server.count("broken_streams")
            self.notes.append("engine-died-mid-stream")
            error = {"type": "engine_unavailable", "message": "the engine stopped while answering"}
            if self.path.split("?")[0] == "/v1/messages":
                event = b"event: error\ndata: " + json.dumps({"type": "error", "error": error}).encode()
            else:
                event = b"data: " + json.dumps({"error": error}).encode()
            self.wfile.write(b"\n\n" + event + b"\n\n")
            return None
        return b"".join(chunks)

    def cut_short(self, engine: Engine, starts: int, tail: bytes) -> bool:
        """Whether the stream ended because the engine died. Without chunked encoding a dead engine and
        a finished answer both just close the connection, so look for the terminal event."""
        if any(mark in tail for mark in TERMINAL):
            return False
        end = time.monotonic() + 1
        while time.monotonic() < end:
            if engine.starts != starts or not engine.ready.is_set():
                return True
            time.sleep(0.05)
        return False

    @staticmethod
    def chunks(response: http.client.HTTPResponse) -> Iterator[bytes]:
        while True:
            try:
                chunk = response.read1(65536)
            except (*ENGINE_ERRORS, ValueError) as error:
                raise EngineUnavailable("stream broke off") from error
            if not chunk:
                return
            yield chunk


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128

    def __init__(self, host: str, port: int, engine: Engine, *, api_key: Optional[str] = None,
                 cache: Optional[Cache] = None, wait: float = 600, resend: int = 2,
                 max_body: int = 128 << 20) -> None:
        if ":" in host:
            self.address_family = socket.AF_INET6
        super().__init__((host, port), Handler)
        self.engine, self.api_key, self.cache, self.wait, self.max_body = engine, api_key, cache, wait, max_body
        self.resend = resend
        self.shedding = False
        self.started = time.time()
        self._counts = dict.fromkeys(("requests", "waited", "resent", "failed", "broken_streams", "client_gone",
                                      "shed", "unauthorized", "cache_hits"), 0)
        self._active = 0
        self._lock = threading.Lock()

    @contextlib.contextmanager
    def active(self) -> Iterator[None]:
        with self._lock:
            self._active += 1
        try:
            yield
        finally:
            with self._lock:
                self._active -= 1

    def finish(self, seconds: float) -> None:
        """Let requests that are being answered end before the process does."""
        end = time.monotonic() + seconds
        while self._active and time.monotonic() < end:
            time.sleep(0.02)

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)  # HTTPServer's own does a slow reverse DNS lookup
        self.server_name, self.server_port = str(self.server_address[0]), int(self.server_address[1])

    def handle_error(self, request: Any, client_address: Any) -> None:
        if not isinstance(sys.exc_info()[1], CLIENT_GONE):
            super().handle_error(request, client_address)

    def count(self, name: str) -> None:
        with self._lock:
            self._counts[name] += 1

    def lookup_key(self, path: str, raw: bytes) -> tuple[Optional[str], bool]:
        """Cache key of a request (None: not cacheable) and whether it asks for a stream."""
        if not self.cache or path.split("?")[0] not in PATHS or not self.engine.identity:
            return None, False
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError):
            return None, False
        if not deterministic(body):
            return None, False
        return cache_key(path, self.engine.identity, body), bool(body.get("stream"))

    def status(self) -> dict[str, Any]:
        with self._lock:
            counts = dict(self._counts)
        return {"version": __version__, "uptime_seconds": round(time.time() - self.started),
                "engine": self.engine.status(), "requests": counts,
                "memory_pressure": {0: "unknown", 1: "normal", 2: "warning", 4: "critical"}.get(memory_pressure()),
                "cache": self.cache is not None and self.engine.identity is not None}

    def watch_memory(self) -> None:
        """Refuse new work while memory pressure is critical in two readings in a row: more requests
        would push the Mac into swap and stall the ones already running."""
        critical = 0
        while not self.engine.stopping.wait(2):
            critical = critical + 1 if memory_pressure() >= CRITICAL_PRESSURE else 0
            if self.shedding != (critical >= 2):
                self.shedding = critical >= 2
                say("memory pressure critical, refusing new requests" if self.shedding else "memory pressure eased")
