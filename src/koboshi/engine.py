"""The supervised engine process: start, readiness, health, stall detection, restart."""
from __future__ import annotations

import fcntl
import hashlib
import http.client
import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import IO, Any, Callable, Optional

POLL_S = 0.25
# Answers to a readiness path that mean "this engine does not offer the path", not "not ready yet".
NOT_OFFERED = (401, 403, 404, 405, 501)


def write_line(line: str) -> None:
    """Print for the log. A closed terminal or a full disk must not stop the server."""
    try:
        print(f"{time.strftime('%F %T')} {line}", flush=True)
    except (OSError, ValueError):
        pass


def say(message: str) -> None:
    write_line(f"koboshi: {message}")


def process_start(pid: int) -> str:
    """Start time of a process as ps prints it, '' when it is gone. Guards against reused pids."""
    environment = {**os.environ, "LC_ALL": "C", "TZ": "UTC"}  # the text must not depend on who asks
    try:
        return subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True,
                              env=environment).stdout.strip()
    except OSError:
        return ""


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # macOS answers EPERM for a group that only holds a zombie.
        return False
    return True


def signal_group(pgid: int, number: int) -> None:
    try:
        os.killpg(pgid, number)
    except (ProcessLookupError, PermissionError):
        pass


def stop_group(pgid: int, grace: float, reap: Callable[[], Any] = lambda: None) -> None:
    """SIGTERM to the leader, so it can stop its children in order. Children that outlive it get their own
    SIGTERM and 5 s. SIGKILL to whatever is left."""
    leader_gone = False
    try:
        os.kill(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    end = time.monotonic() + grace
    while time.monotonic() < end:
        if reap() is not None and not leader_gone:
            leader_gone = True
            signal_group(pgid, signal.SIGTERM)
            end = min(end, time.monotonic() + 5)
        if not group_alive(pgid):
            return
        time.sleep(0.1)
    signal_group(pgid, signal.SIGKILL)
    end = time.monotonic() + 5
    while time.monotonic() < end:  # its port and memory are free only once it is gone
        reap()
        if not group_alive(pgid):
            return
        time.sleep(0.05)


class Engine:
    """Runs `command` and restarts it when it exits, stops answering its health check, or produces
    nothing for `stall_timeout` seconds while requests are waiting on it."""

    def __init__(self, command: list[str], port: int, data_dir: Path, *, health_path: Optional[str] = None,
                 start_timeout: float = 3600, stall_timeout: float = 1800, health_interval: float = 15,
                 stop_timeout: float = 45, max_backoff: float = 60, api_key: Optional[str] = None,
                 output: Optional[IO[bytes]] = None) -> None:
        self.command, self.port, self.health_path = command, port, health_path
        self.start_timeout, self.stall_timeout = start_timeout, stall_timeout
        self.health_interval, self.stop_timeout, self.max_backoff = health_interval, stop_timeout, max_backoff
        self.api_key, self.output = api_key, output
        self.pid_file = data_dir / f"engine-{port}.json"
        self.ready = threading.Event()
        self.identity: Optional[str] = None
        self.stopping = threading.Event()
        self.process: Optional[subprocess.Popen[bytes]] = None
        self.starts = 0
        self.last_failure: Optional[str] = None
        self.ready_since: Optional[float] = None
        self._lock = threading.Lock()
        self._inflight = 0
        self._progress = time.monotonic()
        self._silence = 0.0

    # Called by the proxy for every generation it forwards. Other requests say nothing about whether the
    # engine still generates.

    def begin(self) -> None:
        with self._lock:
            if self._inflight == 0:
                self._progress = time.monotonic() - self._silence
            self._inflight += 1

    def progress(self) -> None:
        self._progress = time.monotonic()

    def end(self) -> None:
        with self._lock:
            self._inflight -= 1
            if self._inflight == 0:  # clients that give up and come back do not make a hung engine healthy
                self._silence = time.monotonic() - self._progress

    @property
    def inflight(self) -> int:
        return self._inflight

    def stalled(self) -> bool:
        """New requests do not count as progress, or a hung engine under load would look alive."""
        with self._lock:
            return bool(self.stall_timeout and self._inflight
                        and time.monotonic() - self._progress > self.stall_timeout)

    # Probes.

    def get(self, path: str, timeout: float = 10) -> tuple[int, bytes]:
        """Status and body of a GET on the engine; status 0 when it does not answer."""
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            connection.request("GET", path, headers=headers)
            response = connection.getresponse()
            return response.status, response.read()
        except (OSError, http.client.HTTPException):
            return 0, b""
        finally:
            connection.close()

    def healthy(self) -> Optional[bool]:
        """None when nothing answered while requests are running: a server with a single thread cannot
        answer while it generates, and refuses connections once its queue is full. The stall timeout covers
        one that hangs like this, and a dead one is noticed by its exit."""
        # Splash answers /health before its model is loaded and /ready after; llama-server has only
        # /health; MLX servers often have neither.
        paths = [self.health_path] if self.health_path else ["/ready", "/health", "/v1/models"]
        status = 0
        for path in paths:
            status = self.get(path)[0]
            if status not in NOT_OFFERED:
                break
        if not status and self._inflight:
            return None
        return status == 200 or (status == 401 and not self.health_path)

    def identify(self) -> Optional[str]:
        """A hash of the loaded model and the engine build, or None when the engine reports neither.
        The response cache is keyed by it, so another model never replays this one's answers."""
        status, body = self.get("/props")
        try:
            if status == 200:
                props = json.loads(body)
                model = props.get("model_path")
                if not model:
                    return None
                facts: Any = [model, props.get("build_info"), props.get("chat_template"),
                              props.get("default_generation_settings")]
                if os.path.isfile(model):
                    info = os.stat(model)
                    facts += [info.st_size, info.st_mtime_ns]
            else:
                status, body = self.get("/status")
                facts = json.loads(body).get("identity") if status == 200 else None
                if not facts:
                    return None
        except (ValueError, AttributeError, OSError):
            return None
        return hashlib.sha256(json.dumps([self.command, facts], sort_keys=True).encode()).hexdigest()

    # Life cycle.

    def claim(self) -> bool:
        """Take this engine port for the life of the process; False when another koboshi has it."""
        self._claim = open(self.pid_file.with_suffix(".lock"), "w")  # noqa: SIM115
        try:
            fcntl.flock(self._claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def stop_leftover(self) -> None:
        """Stop the engine of a koboshi that was itself killed: it still holds the port and memory."""
        try:
            saved = json.loads(self.pid_file.read_text())
            pid, started = int(saved["pid"]), saved["started"]
        except (OSError, ValueError, KeyError, TypeError):
            return
        if started and process_start(pid) == started:
            say(f"stopping engine pid {pid} left over from an earlier run")
            stop_group(pid, self.stop_timeout)

    def start(self) -> None:
        environment = {k: v for k, v in os.environ.items() if k != "KOBOSHI_API_KEY"}
        self.starts += 1
        with self._lock:
            self._progress, self._silence = time.monotonic(), 0.0
        say(f"starting engine (start {self.starts}): {self.command[0]}")
        self.process = subprocess.Popen(self.command, stdin=subprocess.DEVNULL, stdout=self.output,
                                        stderr=self.output, env=environment, start_new_session=True)
        saved = {"pid": self.process.pid, "started": process_start(self.process.pid)}
        try:
            self.pid_file.write_text(json.dumps(saved))
        except OSError as error:
            say(f"cannot write {self.pid_file}: {error}")

    def watch(self) -> str:
        """Follow the running engine until it has to be replaced; returns why."""
        assert self.process is not None
        started = next_check = time.monotonic()
        failures = 0
        while not self.stopping.is_set():
            code = self.process.poll()
            if code is not None:
                return f"exited with status {code}" if code >= 0 else f"was killed by {signal.Signals(-code).name}"
            if self.stalled():
                return f"produced nothing for {self.stall_timeout:.0f} s with {self._inflight} request(s) waiting"
            now = time.monotonic()
            if now >= next_check:
                ok = self.healthy()
                if ok and not self.ready.is_set():
                    self.identity = self.identify()
                    self.ready_since = time.time()
                    self.ready.set()
                    say(f"engine ready after {time.monotonic() - started:.1f} s")
                if self.ready.is_set():
                    if ok is not None:
                        failures = 0 if ok else failures + 1
                    if failures >= 4:
                        return "failed 4 health checks in a row"
                    next_check = now + self.health_interval
                else:
                    if self.start_timeout and now - started > self.start_timeout:
                        return f"was not ready after {self.start_timeout:.0f} s"
                    next_check = now + POLL_S
            self.stopping.wait(POLL_S)
        return "stopped"

    def run(self) -> None:
        backoff = 1.0
        while not self.stopping.is_set():
            began = time.monotonic()
            self.process = None
            try:
                self.start()
                reason = self.watch()
            except Exception as error:  # whatever it is, the engine has to come back
                reason = f"could not be supervised: {type(error).__name__}: {error}"
            self.ready.clear()
            self.identity = None
            self.ready_since = None
            self.stop_process()
            if self.stopping.is_set():
                return
            self.last_failure = f"{time.strftime('%F %T')} engine {reason}"
            if time.monotonic() - began > 600:
                backoff = 1.0
            say(f"engine {reason}; restarting in {backoff:.0f} s")
            self.stopping.wait(backoff)
            backoff = min(backoff * 2, self.max_backoff)

    def stop_process(self) -> None:
        process = self.process
        if process:
            stop_group(process.pid, self.stop_timeout, process.poll)
            process.wait()
        try:
            self.pid_file.unlink(missing_ok=True)
        except OSError as error:
            say(f"cannot remove {self.pid_file}: {error}")

    def shutdown(self) -> None:
        self.stopping.set()

    def status(self) -> dict[str, Any]:
        process = self.process
        return {"ready": self.ready.is_set(), "pid": process.pid if process else None,
                "restarts": max(0, self.starts - 1), "requests_in_flight": self._inflight,
                "ready_seconds": round(time.time() - self.ready_since) if self.ready_since else 0,
                "last_failure": self.last_failure}
