"""GET /api/experts/live: the grid event at once and each second, hot events as the XHOT lines come, eight viewers at
most, and an end on server stop or a changed service or engine run. The stream thread runs on a real socket pair."""
import re
import socket
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.engine.process_run import EngineRun
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve import handler_pages
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


class FakeProc:
    def __init__(self):
        self.stdout, self.stdin = [], types.SimpleNamespace(write=lambda s: None, flush=lambda: None)

    def poll(self):
        return None


class Svc:
    """A service with a real ProcessEngine behind it: the stream reads its engine run's console."""
    def __init__(self, model="m"):
        self.model = model
        self.engine = ProcessEngine("fake", [], lazy=True)
        self.engine._run.proc, self.engine._run.ended = FakeProc(), False
        self.engine._run.info = {"expert_grid": 2}

    def expert_grid(self, live=False):
        return {"model": self.model, **self.engine.expert_grid(live=live)}

    @property
    def run(self):
        return self.engine._run


class Router:
    def __init__(self, svc):
        self.current = svc

    def shown(self):
        return self.current

    def service_for(self, name):
        return self.current if name in (None, self.current.model) else None


class FakeHandler:
    """What stream_experts uses of the request handler: the connection, its writer, the reply helpers, the server."""
    def __init__(self, sock, ui):
        self.connection, self.wfile = sock, sock.makefile("wb")
        self.server = types.SimpleNamespace(ui_state=ui)
        self.close_connection, self.replies = False, []

    def _sse(self):
        pass

    def _json(self, code, obj, headers=None):
        self.replies.append(code)


class Reader:
    """Reads a socket's bytes in order; until(needle) returns the bytes up to and including the needle."""
    def __init__(self, sock):
        self.sock, self.buf = sock, b""

    def until(self, needle: bytes, timeout: float = 5.0) -> bytes:
        end = time.monotonic() + timeout
        while needle not in self.buf:
            left = end - time.monotonic()
            if left <= 0:
                raise AssertionError(f"no {needle!r} within {timeout} s; got {self.buf[-200:]!r}")
            self.sock.settimeout(left)
            chunk = self.sock.recv(65536)
            if not chunk:
                raise AssertionError("the stream closed")
            self.buf += chunk
        i = self.buf.index(needle) + len(needle)
        got, self.buf = self.buf[:i], self.buf[i:]
        return got


def tcp_pair(server_sndbuf=None, client_rcvbuf=None):
    ls = socket.socket()
    ls.bind(("127.0.0.1", 0))
    ls.listen(1)
    client = socket.socket()
    if client_rcvbuf:
        client.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, client_rcvbuf)
    client.connect(ls.getsockname())
    server, _ = ls.accept()
    ls.close()
    if server_sndbuf:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, server_sndbuf)
    return server, client


GRID = b"event: grid\ndata: "


def hot(i: int) -> bytes:
    return f"event: hot\ndata: 2 {i} 0:1\n\n".encode()


class StreamThread:
    """stream_experts on its own thread, over a socket pair; `client` is the viewer's end."""
    def __init__(self, router, ui, name=None, sndbuf=None, rcvbuf=None):
        server, self.client = tcp_pair(sndbuf, rcvbuf)
        self.handler = FakeHandler(server, ui)
        self.thread = threading.Thread(target=handler_pages.stream_experts, args=(self.handler, router, name),
                                       daemon=True)
        self.thread.start()
        self.reader = Reader(self.client)

    def close(self):
        self.client.close()
        self.thread.join(10)


class LiveStream(unittest.TestCase):
    def setUp(self):
        self.ui = types.SimpleNamespace(stop=threading.Event())
        self.svc = Svc()
        self.router = Router(self.svc)
        self.streams = []

    def tearDown(self):
        self.ui.stop.set()
        for s in self.streams:
            s.close()

    def open(self, **kw):
        s = StreamThread(self.router, self.ui, **kw)
        self.streams.append(s)
        s.reader.until(GRID)
        return s

    def test_hot_lines_arrive_in_order_within_100_ms_of_feed(self):
        s = self.open()
        console = self.svc.run.console
        for i in range(5):
            t0 = time.perf_counter()
            console.feed(f"XHOT 2 {i} 0:1")
            s.reader.until(hot(i))
            self.assertLess(time.perf_counter() - t0, 0.1, i)
        for i in range(5, 12):                                  # several waiting together come in one order
            console.feed(f"XHOT 2 {i} 0:1")
        seen = []
        while len(seen) < 7:
            seen += [int(n) for n in re.findall(rb"event: hot\ndata: 2 (\d+) 0:1", s.reader.until(hot(11)))]
        self.assertEqual(seen, list(range(5, 12)))

    def test_a_client_that_never_reads_does_not_slow_the_feed_and_its_thread_ends(self):
        server, client = tcp_pair(server_sndbuf=4096, client_rcvbuf=4096)
        handler = FakeHandler(server, self.ui)
        console = self.svc.run.console
        with mock.patch.object(handler_pages, "LIVE_WRITE_S", 0.5):
            t = threading.Thread(target=handler_pages.stream_experts, args=(handler, self.router, None), daemon=True)
            t.start()
            time.sleep(0.2)
            t0 = time.perf_counter()
            pairs = "0:1," * 70 + "0:1"                          # long lines: the buffers fill after a few writes
            for i in range(2000):
                console.feed(f"XHOT 2 {i} {pairs}")
            fed = time.perf_counter() - t0
            t.join(15)
            self.assertFalse(t.is_alive())
        self.assertLess(fed, 1.0)
        client.close()
        server.close()

    def test_a_ninth_viewer_gets_503_and_a_freed_place_is_reusable(self):
        held = [self.open() for _ in range(8)]
        nine = FakeHandler(tcp_pair()[0], self.ui)
        handler_pages.stream_experts(nine, self.router, None)
        self.assertEqual(nine.replies, [503])
        held.pop().close()                                      # a viewer goes: its thread ends on the next write
        deadline = time.monotonic() + 10
        while True:
            again = StreamThread(self.router, self.ui)
            self.streams.append(again)
            try:
                again.reader.until(GRID, 2)
                break
            except AssertionError:                              # still 503: the old thread has not ended yet
                if time.monotonic() > deadline:
                    self.fail("no place was freed")
                again.close()

    def test_the_stream_ends_on_server_stop(self):
        s = self.open()
        self.ui.stop.set()
        s.thread.join(3)
        self.assertFalse(s.thread.is_alive())

    def test_the_stream_ends_when_the_engine_run_changes(self):
        s = self.open()
        self.svc.engine._run = EngineRun(ended=True)
        s.thread.join(3)
        self.assertFalse(s.thread.is_alive())

    def test_the_stream_ends_when_the_service_changes(self):
        s = self.open()
        self.router.current = Svc("other")
        s.thread.join(3)
        self.assertFalse(s.thread.is_alive())

    def test_an_unknown_model_is_404_before_any_stream(self):
        h = FakeHandler(tcp_pair()[0], self.ui)
        handler_pages.stream_experts(h, self.router, "nope")
        self.assertEqual(h.replies, [404])


class Http(unittest.TestCase):
    """The route on the real server, with the mock engine: no key, grid events only, and the eighth and ninth viewer."""
    def start(self, api_key=None):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "Hello.", max_context=16384), tok, ChatTemplate.from_file(TEMPLATE))
        self.svc.api_key = api_key
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def raw(self, headers=""):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        s.sendall(f"GET /api/experts/live HTTP/1.1\r\nHost: 127.0.0.1\r\n{headers}\r\n".encode())
        return s

    def test_without_the_key_401(self):
        self.start(api_key="s3cret")
        s = self.raw()
        self.assertIn(b" 401 ", Reader(s).until(b"\r\n", 5))
        s.close()
        s = self.raw("Authorization: Bearer s3cret\r\n")
        self.assertIn(b" 200 ", Reader(s).until(b"\r\n", 5))
        s.close()

    def test_the_mock_engine_sends_only_grid_events(self):
        self.start()
        s = self.raw()
        r = Reader(s)
        r.until(GRID)
        r.until(GRID, 5)                                        # the second one, a second later
        s.close()
        self.assertNotIn(b"event: hot", r.buf)

    def test_eight_viewers_then_503_and_a_freed_place_is_taken(self):
        self.start()
        held = [self.raw() for _ in range(8)]
        readers = [Reader(s) for s in held]
        for r in readers:
            self.assertIn(b" 200 ", r.until(b"\r\n", 5))
        nine = self.raw()
        self.assertIn(b" 503 ", Reader(nine).until(b"\r\n", 5))
        nine.close()
        held.pop().close()
        deadline = time.monotonic() + 15
        while True:
            s = self.raw()
            try:
                if b" 200 " in Reader(s).until(b"\r\n", 5):
                    s.close()
                    break
            except AssertionError:
                pass
            s.close()
            if time.monotonic() > deadline:
                self.fail("the freed place was not taken")
            time.sleep(0.5)
        for s in held:
            s.close()


if __name__ == "__main__":
    unittest.main()
