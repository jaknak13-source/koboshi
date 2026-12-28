"""A stand-in for an LLM server. The prompt tells it how to misbehave. Usage: fake_engine.py PORT DIR"""
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path

PORT, DIR = int(sys.argv[1]), Path(sys.argv[2])
BORN = time.monotonic()


def setting(name, default=""):
    file = DIR / name
    return file.read_text() if file.exists() else default


def die():
    os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(10)  # the kernel may let this thread run on for a moment


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, code, value):
        data = json.dumps(value).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        loading = time.monotonic() - BORN < float(setting("load_seconds", "0"))
        if self.path == "/health":
            sick = loading or setting("sick")
            return self.reply(503 if sick else 200, {"status": "loading" if sick else "ok"})
        if self.path == "/props" and setting("model"):
            return self.reply(200, {"model_path": setting("model"), "build_info": "fake",
                                    "chat_template": setting("template")})
        if self.path == "/v1/models":
            return self.reply(200, {"data": [{"id": "fake"}]})
        self.reply(404, {})

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", "1234")
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][0]["content"]
        with open(DIR / "seen", "a") as seen:
            seen.write(prompt + "\n")
        if time.monotonic() - BORN < float(setting("load_seconds", "0")):
            return self.reply(503, {"error": "Loading model"})
        times = (DIR / "seen").read_text().split("\n").count(prompt)
        if prompt == "crash always" or (prompt == "crash twice" and times <= 2):
            die()
        if (prompt == "hang" and times == 1) or (prompt == "hang until restart" and self.server.first):
            time.sleep(600)
        if prompt == "slow":
            for _ in range(100):
                time.sleep(0.1)
                if self.connection.recv(1, 0x42) == b"" if self.readable() else False:
                    (DIR / "cancelled").touch()
                    return
        answer = {"id": f"chatcmpl-{os.getpid()}-{times}", "created": 1, "pid": os.getpid(),
                  "encoding": self.headers["Accept-Encoding"], "text": f"{prompt} é"}
        if not body.get("stream"):
            return self.reply(200, answer)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        chunked = prompt == "polite"
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        if chunked:  # one event, then a proper end without [DONE] when told to stop
            event = b'data: {"n": 0}\n\n'
            self.wfile.write(b"%x\r\n%s\r\n" % (len(event), event))
            while not stopping.wait(0.05):
                pass
            self.wfile.write(b"0\r\n\r\n")
            os._exit(0)
        for index in range(int(setting("pieces", "3"))):
            time.sleep(float(setting("pause", "0")))
            self.wfile.write(b"data: " + json.dumps({**answer, "n": index}).encode() + b"\n\n")
            self.wfile.flush()
            if prompt == "die mid-stream":
                time.sleep(0.2)
                die()
        self.wfile.write(b"data: [DONE]\n\n")
        self.close_connection = True

    def readable(self):
        import select
        return bool(select.select([self.connection], [], [], 0)[0])


stopping = threading.Event()
if setting("polite"):
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
if setting("ignore_sigterm"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if setting("child"):
    # a child that needs its own SIGTERM and does not go by itself
    subprocess.Popen(["sleep", "60"])
kind = HTTPServer if setting("one_thread") else ThreadingHTTPServer
if kind is ThreadingHTTPServer:
    kind.request_queue_size = 64
server = kind(("127.0.0.1", PORT), Handler)
server.first = not (DIR / "ran").exists()
(DIR / "ran").touch()
server.serve_forever()
