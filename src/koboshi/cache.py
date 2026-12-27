"""Exact response cache (off by default): replays the answer to a request that is identical and
deterministic, meaning temperature 0, top_k 1 or a fixed seed."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from .engine import say

PATHS = {"/v1/chat/completions", "/v1/completions", "/v1/messages"}
SWEEP_EVERY_S = 30


def deterministic(body: Any) -> bool:
    if not isinstance(body, dict) or body.get("n", 1) not in (1, None):
        return False
    try:
        temperature, seed = body.get("temperature"), body.get("seed")
        return ((temperature is not None and float(temperature) <= 0) or body.get("top_k") == 1
                or (seed is not None and int(seed) >= 0))
    except (TypeError, ValueError, OverflowError):
        return False  # malformed: the engine answers it


def cache_key(path: str, identity: str, body: dict[str, Any]) -> str:
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{path}\n{identity}\n{canonical}".encode()).hexdigest()


def finished(stream: bytes) -> bool:
    """Whether an SSE stream reached its terminal event without reporting an error on the way."""
    done = False
    for line in stream.split(b"\n"):
        line = line.strip()
        if line == b"event: error":
            return False
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            continue
        try:
            event = json.loads(data)
        except ValueError:
            return False
        if isinstance(event, dict):
            if event.get("error") or event.get("type") == "error":
                return False
            done = done or event.get("type") == "message_stop"
    return done


def new_id(old: str) -> str:
    prefix = "msg_" if old.startswith("msg_") else old.split("-")[0] + "-"
    return prefix + uuid.uuid4().hex[:24]


def refresh(event: Any, response_id: Optional[str] = None) -> Any:
    """Give a replayed answer a new id and timestamp; its content stays as the engine wrote it."""
    if isinstance(event, dict):
        holder = event["message"] if isinstance(event.get("message"), dict) else event
        if isinstance(holder.get("id"), str):
            holder["id"] = response_id or new_id(holder["id"])
        if isinstance(event.get("created"), int):
            event["created"] = int(time.time())
    return event


def replay(body: bytes, stream: bool) -> bytes:
    if not stream:
        return json.dumps(refresh(json.loads(body)), ensure_ascii=False).encode()
    lines, response_id = [], None
    for line in body.split(b"\n"):
        if line.startswith(b"data: {"):
            event = json.loads(line[6:])
            holder = event["message"] if isinstance(event.get("message"), dict) else event
            if response_id is None and isinstance(holder.get("id"), str):
                response_id = new_id(holder["id"])
            line = b"data: " + json.dumps(refresh(event, response_id), ensure_ascii=False).encode()
        lines.append(line)
    return b"\n".join(lines)


class Cache:
    """One file per answer, readable by the owner only, least recently used evicted above the cap."""

    def __init__(self, root: Path, max_bytes: int) -> None:
        self.root, self.max_bytes = root, max_bytes
        self._sweep, self._swept = threading.Lock(), 0.0
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        root.chmod(0o700)

    def _file(self, key: str) -> Path:
        return self.root / key[:2] / key

    def get(self, key: str) -> Optional[tuple[str, bytes]]:
        """Content type and body of a stored answer."""
        file = self._file(key)
        try:
            content_type, _, body = file.read_bytes().partition(b"\n")
            os.utime(file)
        except OSError:
            return None
        return content_type.decode(), body

    def put(self, key: str, content_type: str, body: bytes) -> None:
        file = self._file(key)
        temporary = file.with_name(f"{key}.{uuid.uuid4().hex}.tmp")
        try:
            file.parent.mkdir(exist_ok=True, mode=0o700)
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(content_type.encode() + b"\n" + body)
            os.replace(temporary, file)
            self.sweep()
        except OSError as error:
            # A full disk costs the replay, never the answer already sent.
            say(f"response cache write failed: {error}")
            with contextlib.suppress(OSError):
                temporary.unlink(missing_ok=True)

    def sweep(self, force: bool = False) -> None:
        if not force and time.monotonic() - self._swept < SWEEP_EVERY_S:
            return
        if not self._sweep.acquire(blocking=False):
            return
        try:
            self._swept = time.monotonic()
            entries = []
            for file in self.root.glob("*/*"):
                try:
                    info = file.stat()
                except FileNotFoundError:
                    continue
                entries.append((info.st_mtime, info.st_size, file))
            total = sum(size for _, size, _ in entries)
            for _, size, file in sorted(entries, key=lambda entry: entry[0]):
                if total <= self.max_bytes:
                    break
                file.unlink(missing_ok=True)
                total -= size
        finally:
            self._sweep.release()
