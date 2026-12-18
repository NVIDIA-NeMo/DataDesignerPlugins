# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test helper: an offline OpenAI-compatible chat endpoint (scripted answers, recorded requests).

The responder returns the reply text, or ``{"content", "tool_calls"}`` for a turn
with tool calls. It gets the messages (content as text), or with ``full_request=True``
the whole request body (model, messages, tools, parameters). An optional ``embedder(texts) -> vectors`` answers ``/embeddings``
requests (recorded in ``embedding_requests``).

    with StubEndpoint(lambda messages: '{"ok": true}') as stub:
        provider = dd.ModelProvider(name="stub", endpoint=stub.url, provider_type="openai", api_key="x")
        ...
        stub.requests  # [{"messages": [{"role", "content"(str)}], ...}], health check excluded
        stub.raw_requests  # the same requests as sent (content as on the wire)
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

HEALTH_CHECK_PROMPT = "Hello!"


def message_text(content: Any) -> str:
    """Chat content as text (a string, or a list of text parts)."""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content or [] if isinstance(part, dict))


class StubEndpoint:
    def __init__(
        self,
        responder: Callable[[list[dict]], str],
        embedder: Callable[[list[str]], list[list[float]]] | None = None,
        *,
        full_request: bool = False,
    ) -> None:
        self.responder = responder
        self.full_request = full_request
        self.embedder = embedder
        self.requests: list[dict] = []
        self.raw_requests: list[dict] = []
        self.embedding_requests: list[list[str]] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def user_prompts(self) -> list[str]:
        return [request["messages"][-1]["content"] for request in self.requests]

    def __enter__(self) -> StubEndpoint:
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, payload: dict) -> None:
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _embeddings(self, request: dict) -> None:
                texts = request.get("input")
                texts = [texts] if isinstance(texts, str) else list(texts or [])
                if stub.embedder is None:
                    self.send_error(404, "this stub has no embedder")
                    return
                if texts != [HEALTH_CHECK_PROMPT]:
                    with stub._lock:
                        stub.embedding_requests.append(texts)
                vectors = stub.embedder(texts)
                self._send(
                    {
                        "object": "list",
                        "model": request.get("model", "stub"),
                        "data": [
                            {"object": "embedding", "index": index, "embedding": list(vector)}
                            for index, vector in enumerate(vectors)
                        ],
                        "usage": {"prompt_tokens": 1, "total_tokens": 1},
                    }
                )

            def do_GET(self) -> None:
                self._send({"object": "list", "data": [{"id": "stub", "object": "model"}]})

            def do_POST(self) -> None:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.rstrip("/").endswith("/embeddings"):
                    self._embeddings(request)
                    return
                messages = [
                    {"role": message["role"], "content": message_text(message.get("content"))}
                    for message in request.get("messages", [])
                ]
                if messages and messages[-1]["content"] == HEALTH_CHECK_PROMPT:
                    content = "ok"
                else:
                    with stub._lock:
                        stub.requests.append({**request, "messages": messages})
                        stub.raw_requests.append(request)
                    content = stub.responder({**request, "messages": messages} if stub.full_request else messages)
                # A responder may return {"content", "tool_calls"} for a tool-calling turn.
                reply = content if isinstance(content, dict) else {"content": content}
                message = {"role": "assistant", "content": reply.get("content", "")}
                if reply.get("tool_calls"):
                    message["tool_calls"] = reply["tool_calls"]
                self._send(
                    {
                        "id": "stub",
                        "object": "chat.completion",
                        "created": 0,
                        "model": request.get("model", "stub"),
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                                "message": message,
                            }
                        ],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    }
                )

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
