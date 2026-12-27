"""Predict the prompt_tokens of a Claude Haiku 4.5 agent call offline, from its Messages API payload.

ctok counts the text; the constants below are the scaffolding the API puts around it. They were measured in
August 2026 with the probes described in the article (README.md). A constant holds for the tools of agent_haiku.py only: TOOLS_PREAMBLE.
"""

from __future__ import annotations

import json
from typing import Any

from ctok import token_count

FRAME = 8
TOOLS_PREAMBLE = 805  # of agent_haiku.TOOLS; one more when there is a system prompt
_EDGE = "/[{("


def tok(text: str) -> int:
    """Tokens of the text alone, without the frame of a message."""
    return int(token_count(text, "3.0")) - 7 if text else 0


def _string(value: str) -> int:
    if not value.strip():
        return 1
    if value.isdigit():
        return (len(value) + 2) // 3
    cost = max(tok(f'"{value}"') - 2, 1)
    if len(value) >= 2:
        for edge, inner in ((value[0], value[1]), (value[-1], value[-2])):
            if edge in _EDGE + "'" and inner != edge and (inner.isalnum() or inner == "/"):
                cost += 1
    return cost


def value_cost(value: Any) -> int:
    """Tokens of the value of a tool argument."""
    if isinstance(value, str):
        return _string(value)
    if isinstance(value, bool) or value is None:
        return 1
    if isinstance(value, int):
        return max((len(str(abs(value))) + 2) // 3, 1) + (value < 0)
    return tok(json.dumps(value))


def result_cost(block: dict[str, Any]) -> int:
    """Tokens of a tool_result block."""
    content = block.get("content") or ""
    return tok(f'"{content}"') - 3 + (content[-1:] in ("'", "/")) + (8 if block.get("is_error") else 0)


def _call_cost(block: dict[str, Any], position: int, first_round: bool) -> int:
    name = tok(block["name"])
    if position == 0:
        cost = (47 if first_round else 46) + name
    else:
        cost = (65 if position == 1 else 39 if position == 2 else 41) + 2 * name
    return cost + sum(15 + tok(key) + value_cost(value) for key, value in block["input"].items())


def predict(messages: list[dict[str, Any]], system: str = "", tools_preamble: int = TOOLS_PREAMBLE) -> int:
    """The prompt_tokens the API reports: input, cache read and cache creation tokens together."""
    total = FRAME + tools_preamble + (tok(system) + 1 if system else 0)
    rounds = 0
    previous = None
    for message in messages:
        role, content = message["role"], message["content"]
        if role == "user" and isinstance(content, list):
            total += sum(result_cost(block) for block in content)
        elif role == "user":
            total += tok(content) + (-1 if previous is None else 1 if previous == "user" else 6)
        elif isinstance(content, list):
            calls = [block for block in content if block["type"] == "tool_use"]
            rounds += bool(calls)
            total += sum(tok(b["text"]) + (rounds > 1) for b in content if b["type"] == "text")
            total += sum(_call_cost(block, i, rounds == 1) for i, block in enumerate(calls))
        else:
            total += tok(content)
        previous = role
    return total
