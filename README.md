# Koboshi

Local LLM servers crash, hang and take a minute to load. Koboshi sits in front of one,
restarts it when it dies or stops answering, and holds your clients' requests until the model is loaded
again.

The name comes from the *okiagari-koboshi*, a Japanese doll that gets back up when you knock it over.

It is made for llama-server, [Splash](https://github.com/incoai/splash), MLX servers and anything else
that speaks the OpenAI or Anthropic API over HTTP. It is plain Python (3.9 or newer) with no dependencies,
for macOS and Linux. Version 0.1.0 has been tested on macOS with llama-server. Reports about other engines
and Linux are welcome.

```bash
uv tool install git+https://github.com/jaknak13-source/koboshi
koboshi run -- llama-server -m model.gguf --port {port}
```

Point your client at `http://127.0.0.1:8000`. `{port}` becomes the engine's own port (8001 here).

## What happens when the engine dies

[bench/crash_drill.py](bench/crash_drill.py) sends 60 chat requests to llama-server in 30 seconds and kills
the engine twice on the way with SIGKILL. It does this once with a shell loop that restarts the engine,
and once with Koboshi in front:

| | Restart loop | Koboshi |
|---|---|---|
| Requests answered | 13 of 60 | 60 of 60 |
| Streaming requests answered | 11 of 60 | 52 of 60 |
| What the other clients got | refused and dropped connections, 503 while the model loads, streams that stop in the middle | 8 streams that were already running ended with an error event |
| Slowest answer | 8 s | 70 s |

Measured with Qwen3.5 0.8B (Q4_K_M) on an M4 MacBook Air that was busy with other jobs, so the model loaded
slowly. On an idle machine the loop loses fewer requests: those that arrive during the restart and those
running when the engine dies. The price of answering them all is waiting. Koboshi itself added 5 to 8 ms to
a request in these runs.

## What it does

| Problem | What Koboshi does |
|---|---|
| The engine crashes | Restarts it, after 1 s at first and with growing pauses if it keeps failing. |
| A request arrives while the model loads | Holds it until the engine is ready (up to `--wait`, 10 minutes by default). |
| The engine dies on a request before answering | Sends the request again, up to twice (`--resend`). If the engine dies every time, the client gets a 503 with `x-should-retry: false`, so one bad prompt cannot crash the engine in a loop. |
| The engine dies in the middle of a stream | Ends the stream with an error event. A connection that just closes looks like a finished answer to many clients. |
| The engine hangs with its process still alive | Restarts it when it fails 4 health checks in a row, or sends nothing for 30 minutes while requests wait on it (`--stall-timeout`). An engine that is too busy to answer the health check is left alone. |
| A client gives up | Closes the engine's connection too, so the abandoned answer does not keep the GPU busy. |
| The Mac runs out of memory | Refuses new requests with a 503 while macOS reports critical memory pressure, and lets the running ones finish. |
| Koboshi itself is killed | launchd starts it again. It finds the engine that was left over and stops it before starting a new one. |

## Run it as a service

```bash
koboshi install -- llama-server -m ~/models/model.gguf --port {port}
koboshi status
koboshi drill       # kills the engine and checks that the next request is still answered
koboshi uninstall
```

`install` writes a launchd agent that starts when you log in and keeps the Mac awake while it runs
(`--allow-sleep` turns that off). Logs go to `~/.koboshi/default.log` and rotate at 20 MB. Use
`--name` and `--port` to run more than one, and leave the port after each for its engine (8000, 8010).

Two things about macOS to know:
- A launchd agent starts at login, not at boot. After a power cut the Mac waits at the login screen
  unless automatic login is on, which FileVault does not allow.
- Keep models out of `Desktop`, `Documents` and `Downloads`. macOS asks for permission before a
  background service may read those folders. `install` warns about this.

On Linux, put `koboshi run` into a systemd unit. The memory check works on macOS only.

## Other engines

```bash
koboshi run -- splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --port {port}
koboshi run -- mlx_lm.server --model mlx-community/SOME-MODEL --port {port}
```

Koboshi asks the engine for `/ready`, then `/health`, then `/v1/models` to see whether it is up.
Set `--health-path` if yours uses something else.

## Access from other machines

Koboshi listens on this machine only. To open it to your network, give it a key:

```bash
mkdir -p ~/.koboshi && (umask 077; openssl rand -hex 24 > ~/.koboshi/api-key)
koboshi run --host 0.0.0.0 --api-key-file ~/.koboshi/api-key -- llama-server -m model.gguf --port {port}
```

It refuses to start on a network address without one. Clients send the key as `Authorization: Bearer`
or `x-api-key`, and `koboshi status` and `koboshi drill` take the same `--api-key-file`. Traffic is plain
HTTP, so use a VPN or a TLS proxy outside a network you trust. More in [SECURITY.md](SECURITY.md).

## Response cache

With `--cache`, a request that is identical to an earlier one and deterministic (temperature 0, `top_k` 1
or a fixed `seed`) is answered from disk. This helps when a test suite or an evaluation repeats the same
calls. Entries belong to the exact model file, engine build and command, so changing any of them starts
fresh. It works with llama-server and Splash, which report what they have loaded.

Requests from web pages are never cached. The cache is off by default because it stores answers unencrypted
in `~/.koboshi/cache`, readable by your user only.

## Status

`GET /koboshi/status` (or `koboshi status`) reports the engine's state, restarts and last failure,
and how many requests waited, were sent again or failed:

```json
{
  "engine": {"ready": true, "pid": 4211, "restarts": 2, "requests_in_flight": 1, "ready_seconds": 5310,
             "last_failure": "2026-12-27 03:14:07 engine was killed by SIGKILL"},
  "requests": {"requests": 1840, "waited": 6, "resent": 2, "failed": 0, "broken_streams": 1}
}
```

(Shortened example.)

## When to use something else

- You want to switch between several models on demand:
  [llama-swap](https://github.com/mostlygeek/llama-swap). It also starts a crashed engine again on the
  next request. A request that was running when the engine died gets a 502 there.
- You only need the process restarted and your clients retry on their own: a launchd agent or systemd
  unit with `KeepAlive` or `Restart=always` is enough.
- You serve many users from several GPUs: vLLM behind a load balancer.

## Limits

- One engine per instance. During a restart nothing is answered, requests wait.
- An answer that has started to stream cannot be repeated without the client seeing it twice, so it
  ends with an error.
- An answer without streaming that takes longer than `--stall-timeout` counts as a hang if nothing
  else moves. Raise the value for very long generations.
- Sending a request again means the engine may compute it more than once.
- `GET`, `HEAD`, `DELETE` and `OPTIONS` requests with a body are refused, and so are chunked request
  bodies. The OpenAI and Anthropic APIs need neither.

## Development

```bash
PYTHONPATH=src python3 -m unittest discover tests   # a few minutes, no model needed
uvx ruff check . && uvx mypy
# the measurements above, need llama-server
PYTHONPATH=src python3 bench/crash_drill.py model.gguf
PYTHONPATH=src python3 bench/crash_drill.py model.gguf --stream
```

[CONTRIBUTING.md](CONTRIBUTING.md) has the rest. Licensed under [Apache-2.0](LICENSE).
