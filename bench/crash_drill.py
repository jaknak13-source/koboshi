"""What clients see when a real engine is killed: a plain restart loop against koboshi.

Sends one short chat request every 0.5 s for 30 s and kills the engine (SIGKILL) at 6 s and 18 s.
Then measures what the proxy adds to a request. Needs llama-server and a small GGUF model.

Usage: PYTHONPATH=src python3 bench/crash_drill.py MODEL.gguf [--stream]
"""
import http.client
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

MODEL, STREAM = sys.argv[1], "--stream" in sys.argv
ENGINE = ["llama-server", "-m", MODEL, "-c", "4096", "-np", "4", "--no-mmproj", "--cache-ram", "0", "--port"]
SECONDS, EVERY, KILLS = 30, 0.5, (6, 18)


def ask(port, tokens=32):
    """(outcome, seconds). A stream only counts when it ends with its terminal event."""
    began = time.monotonic()
    body = {"messages": [{"role": "user", "content": "Write one sentence about the sea."}],
            "max_tokens": tokens, "stream": STREAM, "chat_template_kwargs": {"enable_thinking": False}}
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = connection.getresponse()
        data = response.read()
        if response.status != 200:
            outcome = f"HTTP {response.status}"
        elif STREAM:
            outcome = "error event" if b'"error"' in data else "ok" if b"[DONE]" in data else "cut off silently"
        else:
            outcome = "ok" if json.loads(data)["choices"] else "empty"
    except (OSError, ValueError, http.client.HTTPException) as error:
        outcome = type(error).__name__
    finally:
        connection.close()
    return outcome, time.monotonic() - began


def engine_pid(port):
    out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"], capture_output=True, text=True).stdout
    return int(out.split()[0]) if out.split() else None


def wait_ready(port):
    for _ in range(600):
        if ask(port, 1)[0] == "ok":
            return
        time.sleep(0.1)
    raise SystemExit("engine did not start")


def drill(name, client_port, engine_port):
    wait_ready(client_port)
    killers = [threading.Timer(at, lambda: os.kill(engine_pid(engine_port), signal.SIGKILL)) for at in KILLS]
    for killer in killers:
        killer.start()
    began = time.monotonic()
    with ThreadPoolExecutor(64) as pool:
        futures = []
        for index in range(int(SECONDS / EVERY)):
            time.sleep(max(0, began + index * EVERY - time.monotonic()))
            futures.append(pool.submit(ask, client_port))
        results = [future.result() for future in futures]
    outcomes = {}
    for outcome, _ in results:
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
    answered = [seconds for outcome, seconds in results if outcome == "ok"]
    print(f"{name}: {len(answered)}/{len(results)} answered, slowest {max(answered, default=0):.1f} s, {outcomes}",
          flush=True)


def main():
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "start_new_session": True}
    loop = subprocess.Popen(["/bin/sh", "-c", 'while true; do "$@"; sleep 1; done', "sh", *ENGINE, "18801"], **quiet)
    try:
        drill("restart loop", 18801, 18801)
    finally:
        os.killpg(loop.pid, signal.SIGKILL)
        loop.wait()
    with tempfile.TemporaryDirectory() as directory:
        server = subprocess.Popen([sys.executable, "-m", "koboshi", "run", "--port", "18810", "--data-dir",
                                   directory, "--", *ENGINE, "{port}"], **quiet)
        try:
            drill("koboshi ", 18810, 18811)
            direct, proxied = [], []
            for _ in range(100):
                direct.append(ask(18811, 1)[1])
                proxied.append(ask(18810, 1)[1])
            print(f"one-token request, median of 100: direct {statistics.median(direct) * 1000:.1f} ms, "
                  f"through koboshi {statistics.median(proxied) * 1000:.1f} ms")
        finally:
            server.terminate()
            server.wait(60)


if __name__ == "__main__":
    main()
