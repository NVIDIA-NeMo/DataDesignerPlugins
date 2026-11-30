# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

WORKSPACE = "/tmp/gym-feedback-workspace"
FIXTURE = f"{WORKSPACE}/fixture.txt"
REQUEST_LOG = Path("/tmp/gym-feedback-model-requests.jsonl")
TOOL_MARKER = "SYNTHETIC_READ_RESULT"
FEEDBACK = "SYNTHETIC_FEEDBACK: acknowledge and stop."
FINAL = "SYNTHETIC_ACTIVATION_COMPLETE"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return

        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        messages = [message for message in payload["messages"] if message["role"] != "system"]
        with REQUEST_LOG.open("a") as output:
            output.write(json.dumps({"session": self.headers["X-Session-Id"], "messages": messages}) + "\n")

        if any(message["role"] == "tool" for message in messages):
            first_delta, finish = {"content": FINAL}, "stop"
        else:
            call = {
                "index": 0,
                "id": "call_fixture_read",
                "type": "function",
                "function": {"name": "read", "arguments": json.dumps({"path": FIXTURE})},
            }
            first_delta, finish = {"tool_calls": [call]}, "tool_calls"

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for delta, reason in (({"role": "assistant", **first_delta}, None), ({}, finish)):
            chunk = {
                "id": "scripted-completion",
                "object": "chat.completion.chunk",
                "model": "dummy_model",
                "created": 1,
                "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
            }
            if reason:
                chunk["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 8787), Handler).serve_forever()
