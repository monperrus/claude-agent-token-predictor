"""Predict agent-haiku trajectory prompt_tokens via ctok v3 content counts + measured request model.

Scheme (every constant measured against the live claude-haiku-4-5 Messages API):
  8 + tools_preamble
  system:                    content + 1
  first user:                content - 1
  later users:               6 + content
  assistant text:            content
  round r, n TUs (assistant msg with tool_calls):
    n = 1:  47 - (r-1) + tok(name) + Σargs + [8 + ctok(tr) - disc(tr)]
    n >= 2: 93 - (r-1) + 2*Σtok(names) + Σargs + Σ[8 + ctok(tr) - disc(tr)]
            (C constants for n=3: 125, n=4: 150 — TR frames excluded)
  args pair: 15 + tok(key) + tok(value)
  disc(tr): 1 + [<… or bare {/( start] + [.}])> end] + [all digits] - [trailing \n]
"""
from __future__ import annotations
import json, subprocess, sys
sys.path.insert(0, '/tmp/ctok')
from ctok import tokenize

def tok(s: str) -> int:
    return len(tokenize(s)) - 7 if s else 0

CLOSERS = set('.}])>')

def disc(s: str) -> int:
    if not s:
        return 0
    d = 1
    if s[0] == '<' or (s[0] in '{(' and '"' not in s[:2]):
        d += 1
    if s[-1] in CLOSERS:
        d += 1
    if s.isdigit():
        d += 1
    if s[-1] == '\n':
        d -= 1
    return d

def probe(payload: dict) -> int:
    payload.setdefault("max_tokens", 1); payload.setdefault("model", "x")
    out = subprocess.run(['/home/martin/bin/anthropic-completions.py', '--model', 'claude-haiku-4.5'],
                         input=json.dumps(payload), capture_output=True, text=True, timeout=120)
    if out.returncode != 0: raise RuntimeError(out.stderr[:300])
    return json.loads(out.stdout)['usage']['prompt_tokens']

def val_cost(v) -> int:
    if isinstance(v, str):
        if v.isdigit():                     # digit-only strings render as JSON numbers: groups of 3
            return (len(v) + 2) // 3
        return tok(v)
    return tok(json.dumps(v))

def args_cost(args: dict) -> int:
    return sum(15 + tok(k) + val_cost(v) for k, v in args.items())

def predict(messages: list[dict], tools_preamble: int = 0) -> int:
    total = 8 + tools_preamble
    n_users = 0
    round_no = 0
    frame = 0
    for m in messages:
        role = m.get("role")
        if role == "system":
            total += tok(m.get("content") or "") + 1
        elif role == "user":
            n_users += 1
            if n_users == 1:
                total += tok(m.get("content") or "") - 1
            else:
                total += 6 + tok(m.get("content") or "")
        elif role == "assistant":
            tcs = m.get("tool_calls")
            if tcs:
                round_no += 1
                n = len(tcs)
                base = 47 if n == 1 else {2: 93, 3: 125, 4: 150}.get(n, 150)
                base -= round_no - 1
                frame = 0 if n == 1 else 8
                total += base
                if n == 1:
                    total += tok(tcs[0]["function"]["name"])
                else:
                    total += 2 * sum(tok(tc_["function"]["name"]) for tc_ in tcs)
                for tc_ in tcs:
                    try: args = json.loads(tc_["function"].get("arguments") or "{}")
                    except json.JSONDecodeError: args = {}
                    total += args_cost(args)
                if m.get("content"):
                    total += tok(m["content"])
            else:
                total += tok(m.get("content") or "")
        elif role == "tool":
            s = m.get("content") or ""
            total += frame + tok(s) - disc(s)
    return total

if __name__ == "__main__":
    lines = open('/tmp/agentrun/payloads.jsonl').read().strip().split('\n')
    tools = json.loads(lines[0])['payload']['tools']
    PREAMBLE = probe({"messages": [{"role": "user", "content": "a"}], "tools": tools}) - 8
    print(f"tools preamble: {PREAMBLE}")
    ok = True
    for i, line in enumerate(lines):
        p = json.loads(line)['payload']
        msgs = [{k: v for k, v in m.items() if k != 'ts'} for m in p['messages']]
        pred = predict(msgs, PREAMBLE)
        api = probe({"messages": msgs, "tools": tools})
        status = "OK" if api == pred else "FAIL"
        ok &= api == pred
        print(f"call {i}: api={api:5} pred={pred:5} {status}")
    sys.exit(0 if ok else 1)
