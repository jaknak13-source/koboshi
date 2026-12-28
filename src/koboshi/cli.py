"""Command line: run, install, uninstall, status, drill."""
from __future__ import annotations

import argparse
import http.client
import json
import logging.handlers
import os
import re
import resource
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, NoReturn, Optional

from . import __version__, launchd
from .cache import Cache
from .engine import Engine, say
from .proxy import STATUS_PATH, Server, is_loopback, memory_pressure

DATA = Path.home() / ".koboshi"
KEY_VARIABLE = "KOBOSHI_API_KEY"
EXAMPLE = """example:
  koboshi run -- llama-server -m model.gguf --port {port}
  curl http://127.0.0.1:8000/v1/models

{port} becomes the engine's own port (--engine-port). Clients use --port."""


def fail(message: str) -> NoReturn:
    print(f"koboshi: {message}", file=sys.stderr)
    raise SystemExit(78)  # EX_CONFIG


def read_key(file: Optional[Path]) -> Optional[str]:
    if file is None:
        key = os.environ.get(KEY_VARIABLE, "").strip()
        where = KEY_VARIABLE
    else:
        try:
            info = file.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                fail(f"{file} must be a regular file of yours that nobody else can read (chmod 600)")
            key = file.read_text().strip()
        except (OSError, UnicodeDecodeError) as error:
            fail(f"cannot read the API key file: {error}")
        where = str(file)
        if not key:
            fail(f"{file} is empty")
    if key and not re.fullmatch(r"[!-~]{16,}", key):
        fail(f"the API key in {where} has to be one line of at least 16 letters, digits or symbols, no spaces")
    return key or None


class PrivateRotatingFile(logging.handlers.RotatingFileHandler):
    def _open(self) -> Any:
        return open(os.open(self.baseFilename, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a",
                    encoding="utf-8", errors="replace")

    def handleError(self, record: logging.LogRecord) -> None:
        """Drop the line when the disk is full. The default prints a traceback, into this same log."""


class LogFile:
    """Rotating log for everything koboshi and the engine print: 6 files of 20 MB at most."""

    def __init__(self, path: Path) -> None:
        self.handler = PrivateRotatingFile(path, maxBytes=20_000_000, backupCount=5)
        reader, self.writer = os.pipe()
        os.dup2(self.writer, 1)
        os.dup2(self.writer, 2)
        self.thread = threading.Thread(target=self._copy, args=(reader,), daemon=True)
        self.thread.start()

    def close(self) -> None:
        """Write what is still in the pipe."""
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 1)
        os.dup2(null, 2)
        os.close(self.writer)
        self.thread.join(5)

    def _copy(self, reader: int) -> None:
        with os.fdopen(reader, "r", errors="replace") as lines:
            for line in lines:
                self.handler.emit(logging.makeLogRecord({"msg": line.rstrip("\n")}))


def command_line(given: list[str], engine_port: int) -> list[str]:
    command = [part.replace("{port}", str(engine_port)) for part in given]
    if not command:
        fail("no engine command given; put it after --, see koboshi run --help")
    if command == given and str(engine_port) not in " ".join(given):
        fail(f"the engine has to listen on port {engine_port}: write {{port}} where its command takes the port")
    executable = shutil.which(command[0])
    if not executable:
        fail(f"engine command not found: {command[0]}")
    return [os.path.abspath(executable), *command[1:]]


def port_taken(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(2)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def run(options: argparse.Namespace) -> int:
    engine_port = options.engine_port or options.port + 1
    command = command_line(options.command, engine_port)
    key = read_key(options.api_key_file)
    if not key and not is_loopback(options.host):
        fail(f"--host {options.host} is reachable from the network and needs an API key "
             f"(--api-key-file or {KEY_VARIABLE})")
    data: Path = options.data_dir
    data.mkdir(parents=True, exist_ok=True, mode=0o700)
    data.chmod(0o700)
    if not options.log_file:
        return serve(options, command, engine_port, key)
    log = LogFile(options.log_file)
    try:
        return serve(options, command, engine_port, key)
    except Exception:
        traceback.print_exc()  # now, while stderr still leads to the log
        raise
    finally:
        log.close()


def serve(options: argparse.Namespace, command: list[str], engine_port: int, key: Optional[str]) -> int:
    data: Path = options.data_dir
    # macOS allows 256 open files by default; a busy server holds two sockets per request.
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = 8192 if hard == resource.RLIM_INFINITY else min(8192, hard)
    if soft != resource.RLIM_INFINITY and soft < wanted:
        resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))

    engine = Engine(command, engine_port, data, health_path=options.health_path,
                    start_timeout=options.start_timeout, stall_timeout=options.stall_timeout, api_key=key)
    cache = Cache(data / "cache", options.cache_mb * 1_000_000) if options.cache else None
    try:
        server = Server(options.host, options.port, engine, api_key=key, cache=cache, wait=options.wait,
                        resend=options.resend, max_body=options.max_request_mb << 20)
    except OSError as error:
        fail(f"cannot listen on {options.host}:{options.port}: {error.strerror}")
    if not engine.claim():
        fail(f"another koboshi already runs an engine on port {engine_port}; choose another --engine-port")
    engine.stop_leftover()
    if port_taken(engine_port):
        fail(f"port {engine_port} is already in use; choose another with --engine-port")

    supervisor = threading.Thread(target=engine.run)
    awake = None
    if sys.platform == "darwin" and not options.allow_sleep:
        awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    if memory_pressure() and not options.no_shed:
        threading.Thread(target=server.watch_memory, daemon=True).start()

    def stop(*_: Any) -> None:
        engine.shutdown()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:  # nohup: outlive the terminal
        signal.signal(signal.SIGHUP, stop)
    say(f"listening on http://{options.host}:{options.port}, engine on port {engine_port}")
    supervisor.start()
    server.serve_forever(poll_interval=0.2)
    supervisor.join()
    server.finish(2)
    if awake:
        awake.terminate()
    say("stopped")
    return 0


def service_arguments(options: argparse.Namespace, raw: list[str]) -> list[str]:
    """The arguments of `install` as `run` takes them, without the options only `install` has."""
    split = raw.index("--")
    before, skip = [], False
    for argument in raw[1:split]:
        if skip:
            skip = False
        elif argument == "--name":
            skip = True
        elif not argument.startswith("--name="):
            before.append(argument)
    if not options.log_file:
        before += ["--log-file", str(options.data_dir / f"{options.name}.log")]
    command = command_line(options.command, options.engine_port or options.port + 1)
    return [*before, "--", *command]


def install(options: argparse.Namespace, raw: list[str]) -> int:
    if sys.platform != "darwin":
        fail("install uses launchd and works on macOS only; on Linux put `koboshi run` in a systemd unit")
    if not re.fullmatch(r"[A-Za-z0-9-]{1,40}", options.name):
        fail("--name takes letters, digits and dashes")
    if os.environ.get(KEY_VARIABLE) and not options.api_key_file:
        fail(f"a service does not see {KEY_VARIABLE}; put the key in a file and pass --api-key-file")
    key = read_key(options.api_key_file)
    if not key and not is_loopback(options.host):
        fail(f"--host {options.host} is reachable from the network and needs --api-key-file")
    options.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    arguments = service_arguments(options, raw)
    for path in launchd.guarded_paths(arguments):
        print(f"warning: {path} is in a folder macOS protects; the service may be denied access to it",
              file=sys.stderr)
    check = ["koboshi", "status", "--port", str(options.port)]
    if options.host != "127.0.0.1":
        check += ["--host", options.host]
    if options.api_key_file:
        check += ["--api-key-file", str(options.api_key_file)]
    installed = launchd.install(options.name, arguments, options.data_dir)
    print(f"installed {installed}\nlog: {options.log_file or options.data_dir / (options.name + '.log')}\n"
          f"check: {shlex.join(check)}")
    return 0


def uninstall(options: argparse.Namespace) -> int:
    removed = launchd.uninstall(options.name)
    print(f"removed {launchd.label(options.name)}" if removed else f"no service named {options.name}")
    return 0 if removed else 1


def call(options: argparse.Namespace, method: str, path: str, body: Any = None) -> tuple[int, Any]:
    key = read_key(options.api_key_file)
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    connection = http.client.HTTPConnection(options.host, options.port, timeout=900)
    try:
        connection.request(method, path, json.dumps(body) if body else None, headers)
        response = connection.getresponse()
        return response.status, json.loads(response.read() or b"null")
    except (OSError, ValueError, http.client.HTTPException) as error:
        print(f"koboshi: no usable answer on port {options.port}: {error}", file=sys.stderr)
        raise SystemExit(1) from None
    finally:
        connection.close()


def status(options: argparse.Namespace) -> int:
    code, value = call(options, "GET", STATUS_PATH)
    print(json.dumps(value, indent=2))
    return 0 if code == 200 and value["engine"]["ready"] else 1


def on_this_machine(host: str, port: int) -> bool:
    with socket.create_connection((host, port), timeout=10) as connection:
        return bool(connection.getsockname()[0] == connection.getpeername()[0])


def drill(options: argparse.Namespace) -> int:
    """Kill the engine and show that the next request still gets its answer."""
    def ask() -> tuple[int, float]:
        began = time.monotonic()
        code, _ = call(options, "POST", "/v1/chat/completions", request)
        return code, time.monotonic() - began

    code, models = call(options, "GET", "/v1/models")
    if code != 200 or not models.get("data"):
        print(f"koboshi: the engine lists no model (HTTP {code})", file=sys.stderr)
        return 1
    if not on_this_machine(options.host, options.port):
        fail("drill kills the engine by its process id, so run it on the machine koboshi runs on")
    request = {"model": models["data"][0]["id"], "max_tokens": 16,
               "messages": [{"role": "user", "content": "Count from one to five."}]}
    code, seconds = ask()
    print(f"before the kill:  HTTP {code} in {seconds:.1f} s")
    if code != 200:
        return 1
    pid = call(options, "GET", STATUS_PATH)[1]["engine"]["pid"]
    os.kill(pid, signal.SIGKILL)
    print(f"engine pid {pid} killed (SIGKILL)")
    code, seconds = ask()
    print(f"after the kill:   HTTP {code} in {seconds:.1f} s, engine restart included")
    return 0 if code == 200 else 1


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="koboshi", description="Keep a local LLM server answering.")
    top.add_argument("--version", action="version", version=__version__)
    commands = top.add_subparsers(dest="action", required=True)

    client = argparse.ArgumentParser(add_help=False)
    client.add_argument("--port", type=int, default=8000, help="port clients use (default 8000)")
    client.add_argument("--host", default="127.0.0.1", help="address koboshi listens on (default 127.0.0.1)")
    client.add_argument("--api-key-file", type=Path, metavar="FILE", help="file with the API key, mode 600")

    server = argparse.ArgumentParser(add_help=False, parents=[client])
    server.add_argument("--engine-port", type=int, help="port of the engine itself (default: --port + 1)")
    server.add_argument("--health-path", metavar="PATH",
                        help="engine path that answers 200 when it is ready (default: found automatically)")
    server.add_argument("--wait", type=float, default=600, metavar="S",
                        help="how long a request waits for the engine (default 600)")
    server.add_argument("--resend", type=int, default=2, metavar="N",
                        help="how often to send a request again when the engine dies before answering it (default 2)")
    server.add_argument("--start-timeout", type=float, default=3600, metavar="S",
                        help="restart an engine that is not ready after this long; 0: never (default 3600)")
    server.add_argument("--stall-timeout", type=float, default=1800, metavar="S",
                        help="restart an engine that sends nothing for this long while requests wait on it; "
                             "0: never (default 1800)")
    server.add_argument("--cache", action="store_true",
                        help="store answers to deterministic requests on disk and replay them")
    server.add_argument("--cache-mb", type=int, default=2048, help="size limit of that cache (default 2048)")
    server.add_argument("--max-request-mb", type=int, default=128, help="request size limit (default 128)")
    server.add_argument("--no-shed", action="store_true",
                        help="accept requests at critical memory pressure too")
    server.add_argument("--allow-sleep", action="store_true", help="let the Mac sleep when idle")
    server.add_argument("--data-dir", type=Path, default=DATA, help="default ~/.koboshi")
    server.add_argument("--log-file", type=Path, help="write a rotating log here instead of the terminal")

    named = argparse.ArgumentParser(add_help=False)
    named.add_argument("--name", default="default", help="name of the service, to run more than one")

    style = argparse.RawDescriptionHelpFormatter
    for action, parents, text in (("run", [server], "run an engine in the foreground"),
                                  ("install", [server, named], "run it as a launchd service from now on")):
        sub = commands.add_parser(action, allow_abbrev=False, parents=parents, help=text, epilog=EXAMPLE,
                                  formatter_class=style,
                                  usage=f"koboshi {action} [options] -- ENGINE_COMMAND ...")
        sub.set_defaults(command=[])
    commands.add_parser("uninstall", parents=[named], help="stop and remove the service")
    commands.add_parser("status", parents=[client], help="show the state of a running server")
    commands.add_parser("drill", parents=[client], help="kill the engine and check that requests survive")
    return top


def main(arguments: Optional[list[str]] = None) -> int:
    raw = list(sys.argv[1:] if arguments is None else arguments)
    split = raw.index("--") if "--" in raw else len(raw)
    options = parser().parse_args(raw[:split])
    options.command = raw[split + 1:]
    if options.action in ("run", "install"):
        for name in ("data_dir", "log_file", "api_key_file"):
            if getattr(options, name):
                setattr(options, name, getattr(options, name).expanduser().absolute())
    if options.action == "run":
        return run(options)
    if options.action == "install":
        if not options.command:
            fail("no engine command given; put it after --, see koboshi install --help")
        return install(options, raw)
    return {"uninstall": uninstall, "status": status, "drill": drill}[options.action](options)
