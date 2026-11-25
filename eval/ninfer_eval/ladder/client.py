"""Blocking OpenAI Chat Completions client and NInfer metrics reader for the ladder runner."""

from __future__ import annotations

import contextlib
import http.client
import json
import socket
import threading
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any

from ..secrets import ResolvedTarget


class RequestError(RuntimeError):
    """A request that failed after its retries.

    `fatal` marks a client error (HTTP 4xx other than 408 and 429): the server rejected the
    request body itself, so every other trial of the run would be rejected the same way.
    """

    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


class RequestCancelled(RuntimeError):
    """The run was cancelled while this request was in flight or waiting to retry."""


@dataclass(frozen=True)
class ChatResult:
    content: str
    reasoning: str
    finish_reason: str
    usage: dict[str, Any]
    # llama.cpp's per-request `timings` block; empty for a server that sends none.
    timings: dict[str, Any]
    elapsed_seconds: float


class ChatClient:
    """One endpoint, shared by all worker threads. Each request uses its own connection.

    `cancel()` shuts down every in-flight connection so blocked workers return promptly and
    the server sees the disconnects; it may be called from any thread.
    """

    def __init__(self, target: ResolvedTarget):
        config = target.config
        url = urllib.parse.urlsplit(config.base_url)
        if url.hostname is None:
            raise ValueError(f"target {config.name} base_url has no host: {config.base_url}")
        self._https = url.scheme == "https"
        self._host = url.hostname
        self._port = url.port
        self._path = url.path.rstrip("/")
        self._model = config.model
        self._timeout = config.request.timeout_seconds
        self._retries = config.request.retries
        self._retry_interval = config.request.retry_interval_seconds
        self._headers = {"Content-Type": "application/json", **config.request.headers}
        if target.api_key:
            self._headers["Authorization"] = f"Bearer {target.api_key}"
        self._lock = threading.Lock()
        self._active: set[http.client.HTTPConnection] = set()
        self._cancelled = threading.Event()

    def _connect(self, timeout: float) -> http.client.HTTPConnection:
        factory = http.client.HTTPSConnection if self._https else http.client.HTTPConnection
        return factory(self._host, self._port, timeout=timeout)

    def cancel(self) -> None:
        self._cancelled.set()
        with self._lock:
            active = list(self._active)
        for connection in active:
            # Closing a socket does not wake a thread blocked reading it; shutting it down
            # does, and the reader then fails with a transport error.
            sock = connection.sock
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)

    def complete(self, messages: list[dict[str, str]], body: dict[str, Any]) -> ChatResult:
        """POST one non-streaming chat completion, retrying transport and server errors.

        Raises RequestError once the retries are spent or the server rejects the body, and
        RequestCancelled when `cancel()` interrupts the request or a retry wait.
        """
        payload = json.dumps({"model": self._model, "messages": messages, **body}).encode()
        attempt = 0
        while True:
            if self._cancelled.is_set():
                raise RequestCancelled("run cancelled")
            started = time.monotonic()
            try:
                status, raw = self._exchange("POST", f"{self._path}/chat/completions", payload)
            except (OSError, http.client.HTTPException) as exc:
                if self._cancelled.is_set():
                    raise RequestCancelled("run cancelled") from exc
                failure = f"transport error: {exc}"
            else:
                if status == 200:
                    return _parse_chat(raw, time.monotonic() - started)
                failure = f"HTTP {status}: {raw[:400].decode('utf-8', 'replace')}"
                if 400 <= status < 500 and status not in (408, 429):
                    raise RequestError(failure, fatal=True)
            attempt += 1
            if attempt > self._retries:
                raise RequestError(failure)
            if self._cancelled.wait(self._retry_interval):
                raise RequestCancelled("run cancelled")

    def metrics(self) -> dict[str, Any] | None:
        """NInfer's `/metrics.json` snapshot, or None when the endpoint does not provide one."""
        root = self._path.removesuffix("/v1")
        try:
            status, raw = self._exchange(
                "GET", f"{root}/metrics.json", None, timeout=10.0, cancellable=False
            )
            if status != 200:
                return None
            snapshot = json.loads(raw)
        except (OSError, http.client.HTTPException, ValueError):
            return None
        return snapshot if isinstance(snapshot, dict) else None

    def _exchange(
        self,
        method: str,
        path: str,
        payload: bytes | None,
        timeout: float | None = None,
        cancellable: bool = True,
    ) -> tuple[int, bytes]:
        """One request on its own connection. A cancellable exchange is interrupted by
        `cancel()`; a metrics read is not, so counters can still be read as a job stops."""
        connection = self._connect(self._timeout if timeout is None else timeout)
        if cancellable:
            with self._lock:
                self._active.add(connection)
        try:
            connection.connect()
            # `cancel()` sets its flag before it looks for sockets to shut down. A cancel that
            # found this connection without a socket is therefore visible here, and one that
            # arrives later finds the socket.
            if cancellable and self._cancelled.is_set():
                raise RequestCancelled("run cancelled")
            connection.request(method, path, body=payload, headers=self._headers)
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            with self._lock:
                self._active.discard(connection)
            connection.close()


def _parse_chat(raw: bytes, elapsed_seconds: float) -> ChatResult:
    try:
        data = json.loads(raw)
        choice = data["choices"][0]
        message = choice["message"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise RequestError(f"malformed chat completion response: {exc}") from exc
    usage = data.get("usage")
    timings = data.get("timings")
    return ChatResult(
        content=message.get("content") or "",
        reasoning=message.get("reasoning_content") or "",
        finish_reason=str(choice.get("finish_reason") or ""),
        usage=usage if isinstance(usage, dict) else {},
        timings=timings if isinstance(timings, dict) else {},
        elapsed_seconds=elapsed_seconds,
    )
