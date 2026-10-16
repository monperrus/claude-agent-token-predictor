"""Regression harness with retry/backoff on 429."""
import json, subprocess, sys, glob, time
sys.path.insert(0, '/tmp/agentrun')
from predict import predict

def probe_retry(payload, tries=6):
    payload.setdefault("max_tokens", 1); payload.setdefault("model", "x")
    for attempt in range(tries):
        out = subprocess.run(['/home/martin/bin/anthropic-completions.py', '--model', 'claude-haiku-4.5'],
                             input=json.dumps(payload), capture_output=True, text=True, timeout=180)
        if out.returncode == 0:
            return json.loads(out.stdout)['usage']['prompt_tokens']
        if '429' in out.stderr or 'rate' in out.stderr.lower():
            time.sleep(20 + 15 * attempt)
            continue
        raise RuntimeError(out.stderr[:300])
    raise RuntimeError("rate limited out")

total_calls = ok_calls = 0
PREAMBLE = None
for path in sorted(glob.glob('/tmp/agentrun/saved_payloads/*.jsonl')):
    lines = open(path).read().strip().split('\n')
    tools = json.loads(lines[0])['payload']['tools']
    if PREAMBLE is None:
        PREAMBLE = probe_retry({"messages": [{"role": "user", "content": "a"}], "tools": tools}) - 8
        print(f"preamble {PREAMBLE}")
    print(f"== {path.split('/')[-1]}")
    for i, line in enumerate(lines):
        p = json.loads(line)['payload']
        msgs = [{k: v for k, v in m.items() if k != 'ts'} for m in p['messages']]
        pred = predict(msgs, PREAMBLE)
        api = probe_retry({"messages": msgs, "tools": tools})
        total_calls += 1
        status = "OK" if api == pred else "FAIL"
        ok_calls += api == pred
        print(f"  call {i}: api={api:5} pred={pred:5} {status}", flush=True)
print(f"\n{ok_calls}/{total_calls} exact")
