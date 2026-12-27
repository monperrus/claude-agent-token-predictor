#!/usr/bin/env python3
"""Run live trajectories and compare the token counts of the API with the offline prediction.

`run` lets agent_haiku.py's agent do eleven small tasks, each in its own temporary folder, and records every call in
trajectories.jsonl. The model chooses the shell commands, and they run on this machine.
`check` compares the recorded calls with the prediction, offline. Both exit 1 when a prediction is wrong.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import agent_haiku
from predict import FRAME, predict, tok

HERE = Path(__file__).resolve().parent
TASKS = [
    "Write 'hi from haiku' into hello.txt, then read it back.",
    "Run uname -r and tell me the result.",
    "In parallel, write 'one' to a.txt and 'two' to b.txt. Then read both in parallel.",
    "Read missing.txt. If it does not exist, say so and stop.",
    "Write f.py, which prints the sum of 1 to 10. Run it with python3, then read it back.",
    "List the files with ls, write 'done' into log.txt, read it back, then echo finished in the shell.",
    "Read the file /etc/hosts.allow with its absolute path and say in one sentence what it is.",
    "In parallel, write 'x' to sub/a.txt and 'y' to sub/b.txt. Then show both with one cat command.",
    "Write the numbers 1 to 5, one per line, into n.txt. Read only its lines 2 to 3. Then run date +%Y.",
    "Write 'abc' to r.txt. Then, in parallel, read r.txt and run wc -c r.txt.",
    'Write {"name": "demo", "size": 3} into config.json, read it back, then run wc -c config.json.',
]
Call = Callable[[dict[str, Any]], dict[str, Any]]


def sdk_call(payload: dict[str, Any]) -> dict[str, Any]:
    """Call the API with $ANTHROPIC_API_KEY."""
    import anthropic

    reply: dict[str, Any] = anthropic.Anthropic().messages.create(**payload).model_dump(exclude_none=True)
    return reply


def command_call(command: str) -> Call:
    """Call the API through a command: the payload on its stdin, the reply on its stdout."""

    def call(payload: dict[str, Any]) -> dict[str, Any]:
        done = subprocess.run(shlex.split(command), input=json.dumps(payload), capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(done.stderr[-500:])
        reply: dict[str, Any] = json.loads(done.stdout)
        return reply

    return call


def prompt_tokens(reply: dict[str, Any]) -> int:
    names = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    return sum(reply["usage"].get(name) or 0 for name in names)


def request(messages: list[dict[str, Any]], max_tokens: int = 1024) -> dict[str, Any]:
    return {"model": agent_haiku.DEFAULT_MODEL, "max_tokens": max_tokens, "system": agent_haiku.SYSTEM_PROMPT,
            "tools": agent_haiku.TOOLS, "messages": messages}


def trajectory(call: Call, number: int, task: str) -> list[dict[str, Any]]:
    """Run one task; one record per call."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": task}]
    records = []
    with tempfile.TemporaryDirectory() as folder:
        for _ in range(8):
            reply = call(request(messages))
            records.append({"task": number, "messages": json.loads(json.dumps(messages)),
                            "prompt_tokens": prompt_tokens(reply)})
            keep = {"text": ("type", "text"), "tool_use": ("type", "id", "name", "input")}
            blocks = [{k: b[k] for k in keep[b["type"]]} for b in reply["content"]]
            calls = [b for b in blocks if b["type"] == "tool_use"]
            if not calls:
                break
            messages.append({"role": "assistant", "content": blocks})
            results = []
            for b in calls:
                text, is_error = agent_haiku.execute_tool(Path(folder), b["name"], b["input"])
                results.append({"type": "tool_result", "tool_use_id": b["id"], "content": text, "is_error": is_error})
            messages.append({"role": "user", "content": results})
    return records


def check(records: list[dict[str, Any]]) -> int:
    """Print every call; the number of wrong predictions."""
    wrong = 0
    for record in records:
        predicted = predict(record["messages"], agent_haiku.SYSTEM_PROMPT)
        good = predicted == record["prompt_tokens"]
        wrong += not good
        print(f"task {record['task']:2}  api={record['prompt_tokens']:5}  predicted={predicted:5}  {'ok' if good else 'WRONG'}")
    print(f"{len(records) - wrong}/{len(records)} exact")
    return wrong


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["run", "check"])
    parser.add_argument("--command", help="call the API through this command instead of $ANTHROPIC_API_KEY")
    parser.add_argument("--file", type=Path, default=HERE / "trajectories.jsonl")
    args = parser.parse_args()
    if args.action == "run":
        call = command_call(args.command) if args.command else sdk_call
        # Control: a bare message costs its frame and its text. Anything else means the route adds text of its own.
        bare = call({"model": agent_haiku.DEFAULT_MODEL, "max_tokens": 1, "messages": [{"role": "user", "content": "OK"}]})
        expected = FRAME + tok("OK") - 1
        if prompt_tokens(bare) != expected:
            print(f"control failed: a bare 'OK' costs {prompt_tokens(bare)} tokens, not {expected}", file=sys.stderr)
            return 2
        with ThreadPoolExecutor(3) as pool:
            runs = pool.map(lambda job: trajectory(call, *job), enumerate(TASKS))
            args.file.write_text("".join(json.dumps(record) + "\n" for run in runs for record in run))
    return 1 if check([json.loads(line) for line in args.file.read_text().splitlines()]) else 0


if __name__ == "__main__":
    sys.exit(main())
