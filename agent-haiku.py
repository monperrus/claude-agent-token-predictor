#!/usr/bin/env python3
"""Minimal coding agent implementing spec-anthropic.md.

Authentication follows ~/bin/claude-haiku-bare: falls back to the
claude.ai OAuth token in ~/.claude/.credentials.json when no API key
is supplied, so it works out of the box with a Claude subscription
login instead of requiring $ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

try:
    import anthropic
except ImportError:
    sys.exit("pip install anthropic")

CREDENTIALS_FILE = Path.home() / ".claude" / ".credentials.json"
DEFAULT_MODEL = "claude-haiku-4-5-20251001"
DEFAULT_BASE_URL = "https://api.anthropic.com"
DEFAULT_MAX_TURNS = 20
MAX_OUTPUT_CHARS = 10_000
MAX_TOKENS = 4096

SYSTEM_PROMPT = """You are a coding agent running on the user's machine.
You have access to tools to read and write files and run shell commands.
Use them to complete the user's task.
Work incrementally: read before you write, run tests after changes.
When the task is done, summarise what you did."""

TOOLS = [
    {
        "name": "read_file",
        "description": "Read the contents of a file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the working directory"},
                "start_line": {"type": "integer", "description": "First line to return (1-based, default 1)"},
                "end_line": {"type": "integer", "description": "Last line to return (inclusive, default EOF)"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write or overwrite a file. Creates parent directories if they do not exist.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the working directory"},
                "content": {"type": "string", "description": "Full new content of the file"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "run_shell",
        "description": "Run a shell command and capture output.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute (bash -c)"},
                "timeout": {"type": "integer", "description": "Max seconds to wait (default 30)"},
            },
            "required": ["command"],
        },
    },
]


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    extra = len(text) - MAX_OUTPUT_CHARS
    return text[:MAX_OUTPUT_CHARS] + f"\n... [truncated, {extra} more characters]"


# --- Tools -------------------------------------------------------------


def tool_read_file(cwd: Path, args: dict) -> str:
    path = args["path"]
    start_line = args.get("start_line", 1)
    end_line = args.get("end_line")
    try:
        text = (cwd / path).read_text()
    except Exception as e:
        return f"ERROR: {e}"
    lines = text.splitlines(keepends=True)
    start_idx = max(start_line - 1, 0)
    end_idx = end_line if end_line is not None else len(lines)
    return "".join(lines[start_idx:end_idx])


def tool_write_file(cwd: Path, args: dict) -> str:
    path = args["path"]
    content = args["content"]
    try:
        full_path = cwd / path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content)
    except Exception as e:
        return f"ERROR: {e}"
    return "OK"


def tool_run_shell(cwd: Path, args: dict) -> str:
    command = args["command"]
    timeout = args.get("timeout", 30)
    try:
        proc = subprocess.run(
            command, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout,
        )
        result = {
            "stdout": truncate(proc.stdout),
            "stderr": truncate(proc.stderr),
            "exit_code": proc.returncode,
        }
    except subprocess.TimeoutExpired as e:
        result = {
            "stdout": truncate(e.stdout or ""),
            "stderr": truncate((e.stderr or "") + "\n[TIMEOUT]"),
            "exit_code": -1,
        }
    return json.dumps(result)


TOOL_HANDLERS = {
    "read_file": tool_read_file,
    "write_file": tool_write_file,
    "run_shell": tool_run_shell,
}
TOOLS_BY_NAME = {t["name"]: t for t in TOOLS}


def execute_tool(cwd: Path, name: str, args: dict) -> tuple[str, bool]:
    tool_def = TOOLS_BY_NAME.get(name)
    if tool_def is None:
        return f"ERROR: unknown tool '{name}'", True

    required = tool_def["input_schema"].get("required", [])
    missing = [r for r in required if r not in args]
    if missing:
        return f"ERROR: missing required parameter(s): {', '.join(missing)}", True

    try:
        result = TOOL_HANDLERS[name](cwd, args)
    except Exception as e:
        return f"ERROR: {e}", True
    is_error = result.startswith("ERROR:")
    return result, is_error


def describe_call(name: str, args: dict) -> str:
    if name == "run_shell":
        return args.get("command", "")
    if name in ("read_file", "write_file"):
        return args.get("path", "")
    return json.dumps(args)


def describe_result(name: str, result: str, is_error: bool) -> str:
    if is_error:
        return result.splitlines()[0] if result else "error"
    if name == "run_shell":
        try:
            data = json.loads(result)
            return f"exit_code={data['exit_code']}"
        except Exception:
            return "done"
    if name == "read_file":
        return f"{len(result)} chars"
    return result


# --- Auth ----------------------------------------------------------------


def get_oauth_token() -> str:
    try:
        creds = json.loads(CREDENTIALS_FILE.read_text())
    except Exception as e:
        sys.exit(f"No API key given and could not read {CREDENTIALS_FILE}: {e}")
    token = creds.get("claudeAiOauth", {}).get("accessToken")
    if not token:
        sys.exit(f"No claudeAiOauth.accessToken in {CREDENTIALS_FILE}")
    return token


def build_client(api_key: str | None, base_url: str) -> "anthropic.Anthropic":
    if api_key:
        return anthropic.Anthropic(api_key=api_key, base_url=base_url)
    return anthropic.Anthropic(auth_token=get_oauth_token(), base_url=base_url)


# --- API call with retry ---------------------------------------------------


def empty_usage() -> dict:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": 0,
        "cache_creation_input_tokens": 0,
    }


def accumulate_usage(totals: dict, usage) -> None:
    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    cache_creation = getattr(usage, "cache_creation_input_tokens", 0) or 0
    prompt_tokens = usage.input_tokens + cache_read + cache_creation
    totals["prompt_tokens"] += prompt_tokens
    totals["completion_tokens"] += usage.output_tokens
    totals["total_tokens"] += prompt_tokens + usage.output_tokens
    totals["cached_tokens"] += cache_read
    totals["cache_creation_input_tokens"] += cache_creation


def call_api(client: "anthropic.Anthropic", model: str, messages: list, log_path: str | None = None):
    delay = 1.0
    for attempt in range(4):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=messages,
            )
            if log_path:
                usage = response.usage
                cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
                cache_creation = getattr(usage, "cache_creation_input_tokens", 0) or 0
                record = {
                    "messages": [
                        {"role": m["role"],
                         "content": ([b if isinstance(b, (str, dict)) else b.model_dump()
                                      for b in m["content"]]
                                     if isinstance(m.get("content"), list) else m.get("content"))}
                        for m in messages
                    ],
                    "system": SYSTEM_PROMPT,
                    "prompt_tokens": usage.input_tokens + cache_read + cache_creation,
                    "output_tokens": usage.output_tokens,
                }
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(record) + "\n")
            return response
        except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError) as e:
            if attempt == 3:
                raise
            log(f"[error] {e}; retrying in {delay:.0f}s")
            time.sleep(delay)
            delay *= 2
        except anthropic.APIStatusError as e:
            if e.status_code >= 500 and attempt < 3:
                log(f"[error] API error {e.status_code}; retrying in {delay:.0f}s")
                time.sleep(delay)
                delay *= 2
                continue
            raise


# --- Agent loop --------------------------------------------------------


def run_agent(task: str, model: str, base_url: str, api_key: str | None, max_turns: int, cwd: Path) -> tuple[int, dict]:
    client = build_client(api_key, base_url)
    messages: list = [{"role": "user", "content": task}]
    usage = empty_usage()
    turns = 0
    log_path = os.environ.get("AGENT_HAIKU_LOG")

    for _turn in range(max_turns):
        turns += 1
        response = call_api(client, model, messages, log_path=log_path)
        accumulate_usage(usage, response.usage)
        messages.append({"role": "assistant", "content": response.content})

        for b in response.content:
            if b.type == "text" and b.text.strip():
                log(f"[assistant] {b.text.strip()}")

        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]

        if response.stop_reason == "end_turn" or not tool_use_blocks:
            final_text = "".join(b.text for b in response.content if b.type == "text")
            return 0, {
                "response": final_text,
                "stop_reason": response.stop_reason,
                "model": response.model,
                "turns": turns,
                "usage": usage,
                "error": None,
            }

        tool_results = []
        for block in tool_use_blocks:
            log(f"[tool] {block.name}: {describe_call(block.name, block.input)}")
            result, is_error = execute_tool(cwd, block.name, block.input)
            log(f"[result] {describe_result(block.name, result, is_error)}")
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": result,
                "is_error": is_error,
            })

        messages.append({"role": "user", "content": tool_results})

    log(f"[warning] max turns ({max_turns}) exceeded without completion")
    return 1, {
        "response": None,
        "stop_reason": "max_turns_exceeded",
        "model": model,
        "turns": turns,
        "usage": usage,
        "error": f"max turns ({max_turns}) exceeded without completion",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal coding agent")
    parser.add_argument("task", nargs="?", help="Task for the agent to perform")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--cwd", default=".")
    args = parser.parse_args()

    if args.task:
        task = args.task
    elif not sys.stdin.isatty():
        task = sys.stdin.read()
    else:
        task = ""

    if not task.strip():
        sys.exit("Usage: agent-haiku.py [OPTIONS] \"<task>\"  or  echo <task> | agent-haiku.py")

    cwd = Path(args.cwd).resolve()
    api_key = args.api_key or None
    if api_key is None:
        import os
        api_key = os.environ.get("ANTHROPIC_API_KEY")

    try:
        exit_code, result = run_agent(task, args.model, args.base_url, api_key, args.max_turns, cwd)
    except anthropic.APIError as e:
        log(f"[error] unrecoverable API error: {e}")
        exit_code = 1
        result = {
            "response": None,
            "stop_reason": "error",
            "model": args.model,
            "turns": None,
            "usage": None,
            "error": str(e),
        }

    print(json.dumps(result, indent=2))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
