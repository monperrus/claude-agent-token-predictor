"""The rules of the article, on the values it reports; and the replication loop, with a fake API."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import replicate  # noqa: E402
from predict import predict, value_cost  # noqa: E402


@pytest.mark.parametrize(("value", "cost"), [
    ("x", 1), ("a.txt", 3), ("/etc/hostname", 4), ("done", 1), ("123456789", 3), ("  ", 1),
    (7, 1), (1000, 2), (1234567, 3), (-7, 2), (True, 1), (None, 1)])
def test_values_reported_in_the_post(value: Any, cost: int) -> None:
    assert value_cost(value) == cost


def _round(*names: str) -> list[dict[str, Any]]:
    calls = [{"type": "tool_use", "id": str(i), "name": n, "input": {}} for i, n in enumerate(names)]
    results = [{"type": "tool_result", "tool_use_id": str(i), "content": "OK"} for i, _ in enumerate(names)]
    return [{"role": "assistant", "content": calls}, {"role": "user", "content": results}]


def test_the_discount_is_per_round() -> None:
    start = [{"role": "user", "content": "a"}]
    first = predict([*start, *_round("f", "f")]) - predict(start)
    second = predict([*start, *_round("f"), *_round("f", "f")]) - predict([*start, *_round("f")])
    assert first - second == 1


def test_a_run_is_recorded_and_checked(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def fake(payload: dict[str, Any]) -> dict[str, Any]:
        n = predict(payload["messages"], payload["system"])
        done = len(payload["messages"]) > 1
        call = {"type": "tool_use", "id": "t", "name": "write_file", "input": {"path": "a.txt", "content": "x"}}
        return {"content": [{"type": "text", "text": "ok"}] if done else [call], "usage": {"input_tokens": n}}

    records = replicate.trajectory(fake, 0, "write x")
    assert [len(r["messages"]) for r in records] == [1, 3]
    assert json.loads(json.dumps(records)) == records
    assert replicate.check(records) == 0
    records[1]["prompt_tokens"] += 1
    assert replicate.check(records) == 1
    assert "WRONG" in capsys.readouterr().out
