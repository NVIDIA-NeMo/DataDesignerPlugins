# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multi-turn chat with tools on a Data Designer model.

``RoleModel(facade).complete(messages, tools)`` sends OpenAI-style message dicts
(system / user / assistant with tool_calls / tool) through ``ModelFacade.acompletion``,
so Data Designer's retries, throttling and usage tracking apply, and returns the
assistant turn as a ``ChatResult``.

Text content goes on the wire as a plain string (``PlainTextMessage``), as an
OpenAI-compatible client sends it; Data Designer's ``ChatMessage`` sends every
content as a list of text parts, which some servers render differently.
``plain_text(facade)`` applies the same to ``ModelFacade.agenerate`` calls.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from data_designer.engine.models.utils import ChatMessage


@dataclass
class ChatResult:
    content: str
    reasoning: str
    tool_calls: list[dict] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)
    raw: Any = None
    model: str | None = None


class PlainTextMessage(ChatMessage):
    """A ``ChatMessage`` whose string content is sent as a string (a list of
    content parts, e.g. multimodal, is sent as Data Designer sends it)."""

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        if isinstance(self.content, str):
            result["content"] = self.content
        return result

    @classmethod
    def of(cls, message: ChatMessage) -> PlainTextMessage:
        if isinstance(message, cls):
            return message
        return cls(
            role=message.role,
            content=message.content,
            reasoning_content=message.reasoning_content,
            tool_calls=list(message.tool_calls),
            tool_call_id=message.tool_call_id,
        )


class _PlainTextFacade:
    """A ``ModelFacade`` view whose requests carry string content as strings. Every
    other attribute is the facade's; ``agenerate`` is Data Designer's own (parser,
    correction steps, MCP tools, error mapping) running on this view."""

    def __init__(self, facade: Any) -> None:
        self._facade = facade

    def __getattr__(self, name: str) -> Any:
        return getattr(self._facade, name)

    async def acompletion(self, messages: list[ChatMessage], *args: Any, **kwargs: Any) -> Any:
        return await self._facade.acompletion([PlainTextMessage.of(m) for m in messages], *args, **kwargs)

    async def agenerate(self, *args: Any, **kwargs: Any) -> Any:
        return await type(self._facade).agenerate(self, *args, **kwargs)


def plain_text(facade: Any) -> Any:
    """``facade`` sending string message content as a plain string."""
    return facade if isinstance(facade, _PlainTextFacade) else _PlainTextFacade(facade)


def to_chat_message(message: dict) -> ChatMessage:
    content = message.get("content")
    return PlainTextMessage(
        role=message["role"],
        content=content if isinstance(content, (str, list)) else ("" if content is None else str(content)),
        reasoning_content=message.get("reasoning_content") or None,
        tool_calls=list(message.get("tool_calls") or []),
        tool_call_id=message.get("tool_call_id"),
    )


def raw_payload(raw: Any) -> Any:
    """The provider response as JSON-compatible data."""
    if raw is None or isinstance(raw, (dict, list, str, int, float, bool)):
        return raw
    for method in ("model_dump", "to_dict", "dict"):
        if hasattr(raw, method):
            try:
                return getattr(raw, method)()
            except Exception:  # noqa: BLE001 - fall through to the next form
                continue
    try:
        return json.loads(json.dumps(raw, default=str))
    except (TypeError, ValueError):
        return str(raw)


class RoleModel:
    """One conversation role on a Data Designer model alias."""

    def __init__(self, facade: Any, *, role: str = "") -> None:
        self.facade, self.role = facade, role

    async def complete(self, messages: list[dict], tools: list[dict] | None = None, **params: Any) -> ChatResult:
        kwargs = dict(params)
        if tools:
            kwargs["tools"] = tools
        response = await self.facade.acompletion(
            [to_chat_message(message) for message in messages], allow_multiple_choices=False, **kwargs
        )
        choice = response.choices[0] if response.choices else None
        message = response.message
        usage = response.usage
        raw = raw_payload(response.raw)
        return ChatResult(
            content=message.content or "",
            reasoning=message.reasoning_content or "",
            tool_calls=[
                {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.arguments_json}}
                for call in message.tool_calls
            ],
            finish_reason=choice.finish_reason if choice is not None else None,
            usage={
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "reasoning_tokens": getattr(usage, "reasoning_tokens", None),
            }
            if usage is not None
            else {},
            raw=raw,
            model=(raw or {}).get("model") if isinstance(raw, dict) else None,
        )
