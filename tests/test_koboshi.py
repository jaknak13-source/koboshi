"""Behaviour of the whole server in front of a stand-in engine. No model, no GPU, no dependencies.

Run: PYTHONPATH=src python3 -m unittest discover tests
"""
import fcntl
import http.client
import json
import os
import plistlib
import resource
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from koboshi import cache, cli, launchd, proxy
from koboshi.engine import Engine, group_alive, process_start, stop_group

FAKE = Path(__file__).with_name("fake_engine.py")
KEY = "not-a-real-key-" + "x" * 8


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def eventually(condition, seconds=30):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


class Stack(unittest.TestCase):
    """A server with its engine, in this process."""

    def launch(self, engine_options=None, use_cache=False, **server_options):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.dir = Path(self.temporary.name)
        for name, value in server_options.pop("settings", {}).items():
            (self.dir / name).write_text(value)
        port = free_port()
        options = {"stop_timeout": 2, "health_interval": 0.2, **(engine_options or {})}
        self.engine = Engine([sys.executable, str(FAKE), str(port), str(self.dir)], port, self.dir, **options)
        store = cache.Cache(self.dir / "cache", 10_000_000) if use_cache else None
        self.server = proxy.Server("127.0.0.1", 0, self.engine, cache=store, **server_options)
        supervisor = threading.Thread(target=self.engine.run)
        serving = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02})
        supervisor.start()
        serving.start()

        def stop():
            self.engine.shutdown()
            self.server.shutdown()
            supervisor.join(20)
            self.server.server_close()

        self.addCleanup(stop)

    def request(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=30)
        self.addCleanup(c.close)
        c.request(method, path, body, headers or {})
        response = c.getresponse()
        return response, response.read()

    def ask(self, prompt, headers=None, path="/v1/chat/completions", **fields):
        body = {"messages": [{"role": "user", "content": prompt}], **fields}
        return self.request("POST", path, json.dumps(body), headers)

    def seen(self):
        file = self.dir / "seen"
        return file.read_text().split("\n")[:-1] if file.exists() else []


class Restarts(Stack):
    def test_request_waits_while_the_model_loads(self):
        self.launch(settings={"load_seconds": "1"})
        response, _ = self.ask("hello")
        self.assertEqual(response.status, 200)
        self.assertEqual(self.seen(), ["hello"])

    def test_every_request_survives_a_killed_engine(self):
        self.launch(settings={"load_seconds": "0.5"})
        self.assertTrue(self.engine.ready.wait(30))
        with ThreadPoolExecutor(12) as pool:
            answers = [pool.submit(self.ask, f"request {i}") for i in range(6)]
            os.kill(self.engine.process.pid, signal.SIGKILL)
            answers += [pool.submit(self.ask, f"request {i}") for i in range(6, 12)]
            self.assertEqual([a.result()[0].status for a in answers], [200] * 12)
        self.assertEqual(self.engine.status()["restarts"], 1)
        self.assertIn("SIGKILL", self.engine.status()["last_failure"])

    def test_request_the_engine_died_on_is_sent_again(self):
        self.launch()
        response, body = self.ask("crash twice")
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(body)["text"], "crash twice é")
        self.assertEqual(self.seen(), ["crash twice"] * 3)

    def test_request_that_keeps_killing_the_engine_is_given_up(self):
        self.launch()
        response, body = self.ask("crash always")
        self.assertEqual(response.status, 503)
        self.assertEqual(response.getheader("x-should-retry"), "false")
        self.assertEqual(json.loads(body)["error"]["type"], "engine_unavailable")
        self.assertEqual(self.seen(), ["crash always"] * 3)
        self.assertEqual(self.ask("next")[0].status, 200)

    def test_broken_stream_ends_with_an_error_event(self):
        self.launch()
        response, body = self.ask("die mid-stream", stream=True)
        self.assertEqual(response.status, 200)
        last = body.decode().strip().split("\n\n")[-1]
        self.assertEqual(json.loads(last[len("data: "):])["error"]["type"], "engine_unavailable")
        self.assertNotIn(b"[DONE]", body)
        self.assertEqual(self.seen(), ["die mid-stream"])

    def test_broken_stream_without_v1_in_its_path_ends_with_an_error_event(self):
        self.launch()
        _, body = self.ask("die mid-stream", stream=True, path="/chat/completions")
        self.assertIn(b'"engine_unavailable"', body)

    def test_stream_an_engine_ends_early_when_stopped_gets_an_error_event(self):
        self.launch({"stall_timeout": 1, "stop_timeout": 10}, settings={"polite": "1"})
        _, body = self.ask("polite", stream=True)
        self.assertIn(b'"engine_unavailable"', body)

    def test_broken_anthropic_stream_ends_with_its_error_event(self):
        self.launch()
        _, body = self.ask("die mid-stream", stream=True, path="/v1/messages")
        self.assertIn(b"event: error\ndata: ", body)

    def test_waiting_ends_with_503(self):
        self.launch(settings={"load_seconds": "60"}, wait=0.5)
        response, _ = self.ask("hello")
        self.assertEqual((response.status, response.getheader("Retry-After")), (503, "5"))
        self.assertEqual(self.seen(), [])

    def test_error_in_the_supervisor_does_not_end_supervision(self):
        self.launch()
        self.assertTrue(self.engine.ready.wait(30))
        first = self.engine.process.pid
        original, calls = self.engine.identify, []

        def broken_once():
            calls.append(self.engine.process.pid)
            if len(calls) == 1:
                raise RuntimeError("unexpected")
            return original()

        self.engine.identify = broken_once
        self.engine.pid_file = self.dir / "missing" / "file"
        os.kill(first, signal.SIGKILL)
        self.assertTrue(eventually(lambda: self.engine.starts == 3 and self.engine.ready.is_set(), 20))
        self.assertFalse(group_alive(calls[0]), "the engine it lost track of must be stopped")


class Hangs(Stack):
    def test_hung_engine_is_replaced(self):
        self.launch({"stall_timeout": 1})
        response, _ = self.ask("hang")
        self.assertEqual(response.status, 200)
        self.assertIn("produced nothing", self.engine.last_failure)

    def test_time_in_a_hung_engine_does_not_count_as_waiting(self):
        self.launch({"stall_timeout": 9}, wait=8)
        self.assertEqual(self.ask("hang")[0].status, 200)

    def test_other_requests_do_not_hide_a_hung_engine(self):
        self.launch({"stall_timeout": 2})
        with ThreadPoolExecutor(1) as pool:
            hung = pool.submit(self.ask, "hang")
            while not hung.done():
                self.request("GET", "/v1/models")
                time.sleep(0.1)
                if self.engine.starts > 1:
                    break
            self.assertEqual(hung.result()[0].status, 200)
        self.assertIn("produced nothing", self.engine.last_failure)

    def test_clients_that_give_up_do_not_hide_a_hung_engine(self):
        self.launch({"stall_timeout": 4})
        self.assertTrue(self.engine.ready.wait(30))
        body = json.dumps({"messages": [{"content": "hang until restart"}]})

        def impatient():
            client = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=1.5)
            try:
                client.request("POST", "/v1/chat/completions", body)
                client.getresponse()
            except OSError:
                pass
            client.close()
            time.sleep(1)  # until the proxy has noticed that nobody waits
            return self.engine.starts > 1

        self.assertTrue(eventually(impatient))

    def test_requests_a_full_engine_did_not_accept_are_not_lost(self):
        self.launch(settings={"one_thread": "1", "pieces": "20", "pause": "0.2"})
        self.assertTrue(self.engine.ready.wait(30))
        with ThreadPoolExecutor(14) as pool:
            busy = pool.submit(self.ask, "busy", stream=True)
            self.assertTrue(eventually(lambda: self.seen() == ["busy"]))
            others = [pool.submit(self.ask, f"request {i}") for i in range(13)]
            self.assertEqual([r.result()[0].status for r in (busy, *others)], [200] * 14)
        self.assertEqual((self.engine.starts, len(self.seen())), (1, 14))

    def test_busy_engine_with_one_thread_is_left_alone(self):
        self.launch(settings={"one_thread": "1", "pieces": "40", "pause": "0.2"})
        self.assertTrue(self.engine.ready.wait(30))
        probe = self.engine.get
        self.engine.get = lambda path: probe(path, timeout=0.2)
        _, body = self.ask("hello", stream=True)
        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
        self.assertEqual(self.engine.starts, 1)

    def test_unhealthy_engine_is_replaced(self):
        self.launch()
        self.assertTrue(self.engine.ready.wait(30))
        (self.dir / "sick").write_text("1")
        self.assertTrue(eventually(lambda: self.engine.starts == 2))
        self.assertIn("health checks", self.engine.last_failure)

    def test_engine_that_ignores_sigterm_is_killed(self):
        self.launch({"stop_timeout": 0.5}, settings={"ignore_sigterm": "1"})
        self.assertTrue(self.engine.ready.wait(30))
        pid = self.engine.process.pid
        self.engine.shutdown()
        self.assertTrue(eventually(lambda: not group_alive(pid), 5))

    def test_children_of_a_dead_engine_do_not_delay_the_restart(self):
        self.launch({"stop_timeout": 60}, settings={"child": "1"})
        self.assertTrue(self.engine.ready.wait(30))
        first = self.engine.process.pid
        os.kill(first, signal.SIGKILL)
        self.assertTrue(eventually(lambda: self.engine.starts == 2 and self.engine.ready.is_set(), 25))
        self.assertFalse(group_alive(first))
        second = self.engine.process.pid
        self.engine.shutdown()  # here the engine goes at our SIGTERM and leaves its child
        self.assertTrue(eventually(lambda: not group_alive(second), 25))

    def test_process_start_is_the_same_text_for_everyone(self):
        plain = process_start(os.getpid())
        self.assertTrue(plain)
        with mock.patch.dict(os.environ, {"LC_ALL": "de_DE.UTF-8", "TZ": "Asia/Tokyo"}):
            self.assertEqual(process_start(os.getpid()), plain)

    def test_engine_left_over_from_a_killed_run_is_stopped(self):
        with tempfile.TemporaryDirectory() as directory:
            child = subprocess.Popen(["sleep", "60"], start_new_session=True)
            threading.Thread(target=child.wait, daemon=True).start()
            engine = Engine(["x"], 1, Path(directory), stop_timeout=2)
            engine.pid_file.write_text(json.dumps({"pid": child.pid, "started": "another process"}))
            engine.stop_leftover()
            self.assertIsNone(child.poll(), "a reused pid must not be touched")
            engine.pid_file.write_text(json.dumps({"pid": child.pid, "started": process_start(child.pid)}))
            engine.stop_leftover()
            self.assertTrue(eventually(lambda: child.poll() is not None, 5))

    def test_a_killed_engine_is_gone_when_stopping_returns(self):
        child = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(15, signal.SIG_IGN); "
                                  "print(1, flush=True); time.sleep(60)"],
                                 stdout=subprocess.PIPE, start_new_session=True)
        with child.stdout:
            child.stdout.readline()
            stop_group(child.pid, 0.2, child.poll)
        self.assertFalse(group_alive(child.pid))


class Clients(Stack):
    def test_stream_passes_through_unchanged(self):
        self.launch()
        response, body = self.ask("hello", stream=True)
        self.assertEqual(response.getheader("Content-Type"), "text/event-stream")
        self.assertEqual(body.count(b"data: "), 4)
        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))

    def test_abandoned_request_is_cancelled_in_the_engine(self):
        self.launch()
        self.assertTrue(self.engine.ready.wait(30))
        with socket.create_connection(("127.0.0.1", self.server.server_port)) as client:
            body = json.dumps({"messages": [{"content": "slow"}]}).encode()
            client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                           b"Content-Length: %d\r\n\r\n%s" % (len(body), body))
            self.assertTrue(eventually(lambda: self.seen() == ["slow"]))
        self.assertTrue(eventually((self.dir / "cancelled").exists, 5))
        self.assertTrue(eventually(lambda: self.engine.inflight == 0, 5))
        self.assertEqual(self.seen(), ["slow"], "an abandoned request must not be sent again")

    def test_connection_is_reused(self):
        self.launch()
        c = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        self.addCleanup(c.close)
        for _ in range(3):
            c.request("GET", "/v1/models")
            response = c.getresponse()
            self.assertEqual((response.status, json.loads(response.read())["data"][0]["id"]), (200, "fake"))

    def test_health_answers_while_the_engine_is_down(self):
        self.launch(settings={"load_seconds": "60"})
        self.assertEqual(self.request("GET", "/health")[0].status, 503)

    def test_head_keeps_the_length_of_the_engine(self):
        self.launch()
        response, body = self.request("HEAD", "/v1/models")
        self.assertEqual((response.getheader("Content-Length"), body), ("1234", b""))

    def test_engine_is_asked_for_uncompressed_answers(self):
        self.launch()
        _, body = self.ask("hello", {"Accept-Encoding": "gzip"})
        self.assertIn(json.loads(body)["encoding"], (None, "identity"))

    def test_client_check_works_with_many_open_files(self):
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, 2000), hard))
        self.addCleanup(resource.setrlimit, resource.RLIMIT_NOFILE, (soft, hard))
        ours, theirs = socket.socketpair()
        high = socket.socket(fileno=fcntl.fcntl(ours.fileno(), fcntl.F_DUPFD, 1500))
        with ours, theirs, high:
            self.assertFalse(proxy.disconnected(high))
            theirs.close()
            self.assertTrue(proxy.disconnected(high))

    def test_critical_memory_pressure_refuses_new_requests(self):
        self.launch()
        self.server.shedding = True
        response, _ = self.ask("hello")
        self.assertEqual((response.status, response.getheader("Retry-After")), (503, "10"))
        self.assertEqual(self.seen(), [])


class Security(Stack):
    def test_key_is_required_everywhere_but_health(self):
        self.launch(api_key=KEY)
        self.assertTrue(self.engine.ready.wait(30))
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"x-api-key": "wrong"}):
            self.assertEqual(self.ask("hello", headers)[0].status, 401)
            self.assertEqual(self.request("GET", "/v1/models", headers=headers)[0].status, 401)
            self.assertEqual(self.request("GET", proxy.STATUS_PATH, headers=headers)[0].status, 401)
        self.assertEqual(self.seen(), [])
        self.assertEqual(self.request("GET", "/health")[0].status, 200)
        self.assertEqual(self.ask("hello", {"Authorization": f"Bearer {KEY}"})[0].status, 200)
        self.assertEqual(self.ask("hello", {"x-api-key": KEY})[0].status, 200)

    def test_foreign_host_name_is_refused_without_a_key(self):
        self.launch()
        self.assertEqual(self.ask("hello", {"Host": "evil.example"})[0].status, 403)
        self.assertEqual(self.ask("hello", {"Host": "[::1]:8000"})[0].status, 200)
        self.assertEqual(self.seen(), ["hello"])

    def raw(self, data):
        with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=10) as client:
            client.sendall(data)
            answer = client.recv(65536)
            client.settimeout(0.3)  # is there a second answer?
            try:
                while piece := client.recv(65536):
                    answer += piece
            except (socket.timeout, TimeoutError):
                pass
        return answer

    def test_request_hidden_in_a_body_never_reaches_the_engine(self):
        self.launch()
        body = json.dumps({"messages": [{"content": "hidden"}]}).encode()
        hidden = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n%s"
                  % (len(body), body))
        for method in (b"OPTIONS", b"GET", b"DELETE"):
            for path in (b"/koboshi/status", b"/health", b"/v1/models"):
                for host in (b"evil.example", b"localhost"):
                    with self.subTest(method=method, path=path, host=host):
                        answer = self.raw(b"%s %s HTTP/1.1\r\nHost: %s\r\nContent-Length: %d\r\n\r\n%s"
                                          % (method, path, host, len(hidden), hidden))
                        self.assertEqual(answer.count(b"HTTP/1.1 "), 1)
        self.assertEqual(self.seen(), [])

    def test_options_does_not_open_the_status(self):
        self.launch(api_key=KEY)
        self.assertEqual(self.request("OPTIONS", proxy.STATUS_PATH)[0].status, 401)

    def test_web_pages_are_refused_without_a_key(self):
        self.launch()
        self.assertEqual(self.ask("page", {"Origin": "https://evil.example"})[0].status, 403)
        self.assertEqual(self.ask("page", {"Origin": "null"})[0].status, 403)
        self.assertEqual(self.request("GET", "/v1/models", headers={"Sec-Fetch-Site": "cross-site"})[0].status, 403)
        self.assertEqual(self.ask("local", {"Origin": "http://localhost:3000"})[0].status, 200)
        self.assertEqual(self.seen(), ["local"])

    def test_refusal_of_a_large_body_reaches_the_client(self):
        self.launch(api_key=KEY)
        for _ in range(5):
            response, _ = self.ask("x" * 5_000_000, {"Authorization": "Bearer wrong"})
            self.assertEqual(response.status, 401)

    def test_path_with_raw_bytes_is_refused(self):
        self.launch()
        self.assertIn(b" 400 ", self.raw(b"GET /v1/\xc3\xa9 HTTP/1.1\r\nHost: localhost\r\n\r\n"))

    def test_bad_bodies_are_refused(self):
        self.launch(max_body=100)
        self.assertEqual(self.ask("x" * 200)[0].status, 413)
        for length in ("-1", "9" * 5000):
            self.assertEqual(self.request("POST", "/v1/messages", headers={"Content-Length": length})[0].status, 400)
        self.assertEqual(self.request("POST", "/v1/messages",
                                      headers={"Transfer-Encoding": "chunked"})[0].status, 411)

    def test_network_address_needs_a_key(self):
        with mock.patch.dict(os.environ, {"KOBOSHI_API_KEY": ""}), self.assertRaises(SystemExit) as stop:
            cli.main(["run", "--host", "0.0.0.0", "--", sys.executable, "{port}"])
        self.assertEqual(stop.exception.code, 78)

    def test_key_file_others_can_read_is_refused(self):
        with tempfile.NamedTemporaryFile("w") as file:
            file.write(KEY)
            file.flush()
            os.chmod(file.name, 0o644)
            with self.assertRaises(SystemExit):
                cli.read_key(Path(file.name))
            os.chmod(file.name, 0o600)
            self.assertEqual(cli.read_key(Path(file.name)), KEY)
            for bad in ("short", KEY + "\nsecond-line", KEY + "\u00e9"):
                Path(file.name).write_text(bad)
                with self.assertRaises(SystemExit), mock.patch("sys.stderr") as output:
                    cli.read_key(Path(file.name))
                self.assertNotIn(KEY, str(output.write.call_args_list))


class ResponseCache(Stack):
    def stored(self):
        """Answers on disk. They are written after the client has its answer."""
        return len([file for file in (self.dir / "cache").glob("*/*") if file.suffix != ".tmp"])

    def test_identical_deterministic_request_is_replayed(self):
        self.launch(use_cache=True, settings={"model": "one"})
        for stream in (False, True):
            self.assertTrue(self.engine.ready.wait(30))
            _, first = self.ask(f"cached {stream}", temperature=0, stream=stream)
            self.assertTrue(eventually(lambda expected=1 + stream: self.stored() == expected))
            response, second = self.ask(f"cached {stream}", temperature=0, stream=stream)
            self.assertEqual(response.getheader("X-Koboshi-Cache"), "hit")
            self.assertEqual(self.seen().count(f"cached {stream}"), 1)
            parse = (lambda b: json.loads(b.split(b"\n")[0][6:])) if stream else json.loads
            old, new = parse(first), parse(second)
            self.assertNotEqual(old.pop("id"), new.pop("id"))
            old.pop("created"), new.pop("created")
            self.assertEqual(old, new)

    def test_sampled_requests_and_unknown_engines_are_not_cached(self):
        self.launch(use_cache=True, settings={"model": "one"})
        self.assertTrue(self.engine.ready.wait(30))
        for _ in range(2):
            self.ask("sampled", temperature=0.7)
            self.ask("default")
        self.engine.identity = None
        for _ in range(2):
            self.ask("no identity", temperature=0)
        self.assertEqual(len(self.seen()), 6)

    def change_and_restart(self, setting, value):
        """Ask, change the engine, restart it and ask again while it still loads."""
        self.launch(use_cache=True, settings={"model": "one", "template": "old"})
        self.assertTrue(self.engine.ready.wait(30))
        self.ask("question", temperature=0)
        self.assertTrue(eventually(lambda: self.stored() == 1))
        (self.dir / setting).write_text(value)
        (self.dir / "load_seconds").write_text("1")
        os.kill(self.engine.process.pid, signal.SIGKILL)
        self.assertTrue(eventually(lambda: not self.engine.ready.is_set()))
        for _ in ("while it loads", "afterwards"):
            self.assertIsNone(self.ask("question", temperature=0)[0].getheader("X-Koboshi-Cache"))

    def test_old_model_is_not_replayed(self):
        self.change_and_restart("model", "two")

    def test_old_chat_template_is_not_replayed(self):
        self.change_and_restart("template", "new")

    def test_web_pages_are_never_answered_from_the_cache(self):
        self.launch(use_cache=True, settings={"model": "one"})
        self.assertTrue(self.engine.ready.wait(30))
        self.ask("question", temperature=0)
        self.assertTrue(eventually(lambda: self.stored() == 1))
        response, _ = self.ask("question", {"Origin": "http://localhost:3000"}, temperature=0)
        self.assertIsNone(response.getheader("X-Koboshi-Cache"))

    def test_absurdly_nested_request_is_left_to_the_engine(self):
        self.launch(use_cache=True, settings={"model": "one"})
        self.assertTrue(self.engine.ready.wait(30))
        self.assertEqual(self.server.lookup_key("/v1/messages", b"[" * 200_000), (None, False))

    def test_damaged_entry_is_asked_for_again(self):
        self.launch(use_cache=True, settings={"model": "one"})
        self.assertTrue(self.engine.ready.wait(30))
        cut_stream = b'text/event-stream\ndata: {"id": "x"}\n\n'
        for number, (damage, stream) in enumerate(((b"", False), (b"no json", False), (b"\xff", False),
                                                   (cut_stream, True))):
            question = f"question {number}"
            self.ask(question, temperature=0, stream=stream)
            self.assertTrue(eventually(lambda expected=number + 1: self.stored() == expected))
            file = max((self.dir / "cache").glob("*/*"), key=lambda entry: entry.stat().st_mtime_ns)
            file.write_bytes(damage)
            self.assertEqual(self.ask(question, temperature=0, stream=stream)[0].status, 200)
            self.assertEqual(self.seen().count(question), 2)
            self.assertTrue(eventually(lambda path=file, broken=damage: path.read_bytes() != broken))
            again = self.ask(question, temperature=0, stream=stream)[0]
            self.assertEqual(again.getheader("X-Koboshi-Cache"), "hit")

    def test_unfinished_or_failed_streams_do_not_count_as_finished(self):
        self.assertTrue(cache.finished(b'data: {"a": 1}\n\ndata: [DONE]\n\n'))
        self.assertTrue(cache.finished(b'event: message_stop\ndata: {"type": "message_stop"}\n\n'))
        self.assertFalse(cache.finished(b'data: {"a": 1}\n\n'))
        self.assertFalse(cache.finished(b'data: {"error": {"message": "x"}}\n\ndata: [DONE]\n\n'))
        self.assertFalse(cache.finished(b'event: error\ndata: {}\n\ndata: [DONE]\n\n'))

    def test_size_limit_evicts_the_least_recently_used(self):
        with tempfile.TemporaryDirectory() as directory:
            store = cache.Cache(Path(directory), 2500)
            for age, name in ((3, "aa1"), (2, "bb2"), (1, "cc3")):
                store.put(name, "t", b"x" * 1000)
                os.utime(store._file(name), (time.time() - age * 100,) * 2)
            store.get("aa1")
            store.sweep(force=True)
            self.assertEqual([bool(store.get(n)) for n in ("aa1", "bb2", "cc3")], [True, False, True])
            self.assertEqual(os.stat(store._file("aa1")).st_mode & 0o777, 0o600)


class CommandLine(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.dir = Path(temporary.name)
        self.log = self.dir / "service.log"
        self.port, self.engine_port = free_port(), free_port()

    def run_server(self, *options, port=None, log=True, **popen):
        environment = {**os.environ, "PYTHONPATH": str(Path(cli.__file__).parents[1])}
        logging = ["--log-file", str(self.log)] if log else []
        process = subprocess.Popen(
            [sys.executable, "-m", "koboshi", "run", "--port", str(port or self.port), "--engine-port",
             str(self.engine_port), "--data-dir", str(self.dir), "--allow-sleep", "--no-shed", *logging, *options,
             "--", sys.executable, str(FAKE), "{port}", str(self.dir)], env=environment, **popen)

        def stop():
            process.terminate()  # not kill: it has an engine to stop
            try:
                process.wait(30)
            finally:
                process.kill()

        self.addCleanup(stop)
        return process

    def engine_pid(self):
        """The pid of the engine once it is ready."""
        def ready():
            with mock.patch("builtins.print") as output:
                try:
                    if cli.main(["status", "--port", str(self.port)]) == 0:
                        found.append(json.loads(output.call_args.args[0])["engine"]["pid"])
                except SystemExit:
                    pass
            return found
        found = []
        self.assertTrue(eventually(ready))
        return found[0]

    def drill(self):
        with mock.patch("builtins.print"):
            return cli.main(["drill", "--port", str(self.port)])

    def test_run_serves_and_stops_cleanly(self):
        for stop in (signal.SIGTERM, signal.SIGHUP):
            with self.subTest(stop):
                process = self.run_server()
                self.engine_pid()
                self.assertEqual(self.drill(), 0)
                engine = self.engine_pid()
                process.send_signal(stop)
                self.assertEqual(process.wait(20), 0)
                self.assertFalse(group_alive(engine))
                self.assertIn("stopped", self.log.read_text().splitlines()[-1])
                self.assertEqual(self.log.stat().st_mode & 0o777, 0o600)

    def test_full_disk_does_not_stop_the_service(self):
        limit = 400  # bytes a file may have, as if the disk were full
        process = self.run_server(preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit)))
        self.engine_pid()
        for _ in range(2):
            self.assertEqual(self.drill(), 0)
        process.terminate()
        self.assertEqual(process.wait(20), 0)

    def test_closed_terminal_does_not_stop_the_service(self):
        process = self.run_server(log=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.engine_pid()
        process.stdout.close()
        self.assertEqual(self.drill(), 0)

    def test_waiting_request_is_answered_at_shutdown(self):
        (self.dir / "load_seconds").write_text("60")
        process = self.run_server()
        self.assertTrue(eventually(lambda: self.log.exists() and "starting engine" in self.log.read_text()))
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        self.addCleanup(connection.close)
        connection.request("GET", "/v1/models")
        time.sleep(0.3)
        process.terminate()
        self.assertEqual(connection.getresponse().status, 503)

    def test_second_server_leaves_the_engine_of_the_first_alone(self):
        self.run_server()
        engine = self.engine_pid()
        second = self.run_server(port=free_port(), log=False, stderr=subprocess.PIPE, text=True)
        self.assertIn("another koboshi", second.communicate(timeout=20)[1])
        self.assertEqual(second.returncode, 78)
        self.assertEqual(self.engine_pid(), engine)

    def test_startup_error_reaches_the_log(self):
        with socket.create_server(("127.0.0.1", self.port)):
            self.assertEqual(self.run_server().wait(20), 78)
        self.assertIn("cannot listen", self.log.read_text())
        self.assertEqual(self.run_server(port=70000).wait(20), 1)
        self.assertIn("OverflowError", self.log.read_text())

    def test_drill_never_kills_by_the_process_id_of_another_machine(self):
        victim = subprocess.Popen(["sleep", "60"])
        self.addCleanup(victim.wait)
        self.addCleanup(victim.kill)
        answers = {"/v1/models": {"data": [{"id": "m"}]}, "/v1/chat/completions": {}}

        def call(options, method, path, body=None):
            return 200, answers.get(path, {"engine": {"pid": victim.pid}})

        with mock.patch.multiple(cli, call=call, on_this_machine=lambda host, port: False), \
                mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            cli.main(["drill", "--host", "192.0.2.1"])
        self.assertIsNone(victim.poll())

    def test_misspelled_option_is_refused_at_install(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            cli.parser().parse_args(["install", "--nam", "x"])

    def test_wrong_engine_commands_are_explained(self):
        for command in (["no-such-engine", "{port}"], [sys.executable], []):
            with self.subTest(command), self.assertRaises(SystemExit) as stop:
                cli.command_line(command, 8001)
            self.assertEqual(stop.exception.code, 78)

    def test_service_description(self):
        raw = ["install", "--name", "x", "--port", "9000", "--", sys.executable, "-m", "engine", "--name", "{port}"]
        options = cli.parser().parse_args(raw[:raw.index("--")])
        options.command = raw[raw.index("--") + 1:]
        arguments = cli.service_arguments(options, raw)
        plist = plistlib.loads(plistlib.dumps(launchd.describe("x", arguments, options.data_dir)))
        program = plist["ProgramArguments"]
        self.assertEqual(program[1:6], ["-m", "koboshi", "run", "--port", "9000"])
        self.assertEqual(program[-3:], ["engine", "--name", "9001"])
        self.assertTrue(plist["KeepAlive"] and plist["RunAtLoad"])


if __name__ == "__main__":
    unittest.main()
