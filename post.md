# Reconstructing agentic token counts natively — no shim, no translation layer

Code and replication script: [github.com/monperrus/claude-tokenizer](https://github.com/monperrus/claude-tokenizer).

## The question

Can the prompt size of every call of an agent session be predicted offline?
[`ctok`](https://github.com/sanderland/ctok), by Sander Land, counts the tokens of a single message exactly; an agent
session also has tool definitions, tool calls and tool results.

The [previous post](https://github.com/monperrus/claude-tokenizer/blob/main/post-v1.md) answered it through the OAuth-backed completions shim: build
an OpenAI-style payload, let `claude-haiku-completions.py` translate it to a Messages request,
read `prompt_tokens` back. That worked — 10/10 calls exact — but it left a confounder on the
table. The shim writes its own message shapes, adds its own cache breakpoints, and wraps results
in its own way. Every constant I measured was a constant *of the translation*, not necessarily of
the API.

This round removes the shim entirely. `./agent_haiku.py` talks to
`claude-haiku-4-5-20251001` through the native Anthropic Messages API with **its own**
`SYSTEM_PROMPT`, **its own** three-tool `TOOLS` array (`read_file`, `write_file`,
`run_shell`), and **its own** loop. The agent records every request it makes
(`AGENT_HAIKU_LOG=…`) plus the exact `prompt_tokens = input + cache_read + cache_creation` the
API reported for it, and the predictor replays those records offline.

Question: can `ctok` still predict `prompt_tokens` exactly, call after call, against the native
Messages grammar?

Answer: **29/29 calls across eleven live trajectories, exact** — with a grammar that is
different from the shim's in almost every constant.

## Setup

- `tok(s) = len(tokenize(s)) − 7` — `ctok` v3, single-message frame stripped.
- Probes send hand-built Messages payloads through the agent's own client (same OAuth
  credentials, same `system`, same `tools`), vary one structural element at a time, and read
  `prompt_tokens`.
- Trajectories are real agent runs (`agent_haiku.py "<task>"`) with
  `AGENT_HAIKU_LOG=/tmp/log.jsonl`; each line is the `messages` list as sent, plus the billed
  prompt size.

## The message grammar

```
8                                  frame
+ 806                              tools preamble for the agent's TOOLS array
+ tok(system)                      system prompt: content only, no per-message fee
+ Σ user messages                  see below
+ Σ assistant messages             text and tool_use blocks, see below
+ Σ tool_result blocks             see below
```

- **Tools preamble is 805 without a system message, 806 with one.** System presence adds exactly
  one token to the preamble; the system content itself is billed separately at `tok(system)`.
  Measure once per `tools` array, then treat as a constant.
- **User #1 costs `tok(c) − 1`** — one token cheaper than its content, not more expensive.
- **A user message after a non-user message costs `6 + tok(c)`**; a user message directly after
  another user message (the API merges them) costs `1 + tok(c)`.
- **Assistant text-only message: `tok(c)`.** A text block *inside* a tool_use message is
  `tok(t)` in round 1 and `1 + tok(t)` from round 2 on (and +1 again if it follows the tool_use
  block rather than preceding it).

## Tool rounds

A round is one assistant message carrying `n` tool_use blocks plus the user message of
tool_result blocks that answers it:

```
i = 0:  47 + tok(name)              (−1 if round ≥ 2)
i = 1:  65 + 2·tok(name)
i ≥ 2:  39 + 2·tok(name)            (i = 3 measured once at 41; modelled 41 for i ≥ 3)
+ Σ args_cost
+ Σ tool_result costs
```

- **The round discount is `−1` once per round, not per call.** A 2-call round in position 2
  costs 112 over its predecessor, not 111.
- **`i = 0` renders the name once; every later call in the round renders it twice.** This is
  the same "name is counted twice" effect the shim showed, but it is positional: only calls
  after the first pay the double.
- The `39` for `i = 2` is the one constant I could not produce a clean ladder for; `n ≥ 4`
  rounds show name-position interactions (an `f` at `i = 0` inside a 5-call round costs 4, not
  1) that I did not chase further. The agent never issues four parallel calls.

### Tool arguments

```
args_cost = Σ pairs (15 + tok(key) + val(value))
```

- String values are tokenized as the JSON-encoded string **plus one token**, with a further
  `+1` when an opening or closing bracket (`/ [ { ( '`) is glued to a word character at the
  string's edge — the boundary between the JSON scaffold and the value's first/last token:
  `"x"` → 1, `"a.txt"` → 3, `"/etc/hostname"` → 4, `"sub/a.txt"` → 4, `"done"` → 1.
- Digit-only strings follow the digit-group rule (`"123456789"` → 3); whitespace-only strings
  cost 1.
- Integers cost `(len(str(abs(v)))+2)//3 − 1 + 1` (small ints 1, `1000` 2, `1234567` 3,
  negatives +1). Booleans and null cost 1. Containers cost `tok(json.dumps(v))`.

That quoted-plus-one rule fits 112 of 113 probed values. The quoted model *without* the +1
fits 75. The bracket-edge correction is doing real work: a path like `/etc/hostname` is one
token dearer than its quoted count suggests.

## Tool results

`tool_result` content is billed as the quoted string, minus a constant, with one edge rule:

```
tr(s) = tok('"' + s + '"') − 3  +  1 if s ends in ' or /
```

That fits all 48 probed contents in isolation — including `'`-terminated file paths, which the
plain quoted model undercounts by one. `is_error: true` adds a flat `+8`, additive with the
content rule. Tool ids are free. Multiple tool_result blocks in one user message each pay only
their content — there is no per-block fee, and no per-message fee either.

This is a cleaner account than the shim's, whose channel showed *two* systematic corrections
(trailing newline `+1`, paired angle-bracket tags `−2`). Those turn out to be artifacts of how
the shim wraps results. Natively, tool-result content simply tokenizes as if it sat inside the
JSON string it is serialized into — which is what it does.

## Results

```
== task 0  write + read hello.txt
  call 0: api=  895 pred=  895 OK
  call 1: api=  984 pred=  984 OK
  call 2: api= 1063 pred= 1063 OK
== task 1  shell: uname -r
  call 0: api=  892 pred=  892 OK
  call 1: api=  988 pred=  988 OK
== task 2  parallel writes + reads
  call 0: api=  900 pred=  900 OK
  call 1: api= 1093 pred= 1093 OK
  call 2: api= 1259 pred= 1259 OK
== task 3  read missing.txt (is_error)
  call 0: api=  885 pred=  885 OK
  call 1: api=  990 pred=  990 OK
  call 2: api= 1325 pred= 1325 OK
== task 4  write f.py, run it, read it back
  call 0: api=  905 pred=  905 OK
  call 1: api= 1025 pred= 1025 OK
  call 2: api= 1132 pred= 1132 OK
  call 3: api= 1225 pred= 1225 OK
== task 5  ls + write + read + echo
  call 0: api=  909 pred=  909 OK
  call 1: api= 1384 pred= 1384 OK
  call 2: api= 1573 pred= 1573 OK
== task 6  absolute path
  call 0: api=  904 pred=  904 OK
  call 1: api= 1119 pred= 1119 OK
== task 7  parallel writes into sub/ + cat
  call 0: api=  927 pred=  927 OK
  call 1: api= 1124 pred= 1124 OK
  call 2: api= 1225 pred= 1225 OK
== task 8  read_file with start/end line + date
  call 0: api=  898 pred=  898 OK
  call 1: api= 1153 pred= 1153 OK
== task 9  read + parallel shell
  call 0: api=  898 pred=  898 OK
  call 1: api= 1105 pred= 1105 OK
== task 10  json config + ls -la
  call 0: api=  913 pred=  913 OK
  call 1: api= 1503 pred= 1503 OK

29/29 exact
```

Six of the eleven trajectories involve parallel tool calls; one hits the `is_error` path; one
uses integer `start_line`/`end_line` arguments; one writes JSON into a file and reads it back
(the container-valued `ls -la` result is the single largest content in the set).

## What differs from the shim numbers

| | completions shim (v1) | native Messages (v2) |
|---|---|---|
| frame | 7 | 8 |
| tools preamble | 861 / 862 | 805 / 806 |
| first user message | `+tok(c)` | `tok(c) − 1` |
| later user messages | `+6+tok(c)` | `6 + tok(c)` (merged: `1 + tok(c)`) |
| round cost, 1 call | 45 (+1 first round) | 47 (−1 from round 2) |
| round cost, n calls | `45 + 38(n−1) + 24` | positional: 47 / 65 / 39 |
| name cost | `2·tok(name)` always | `tok` at i=0, `2·tok` after |
| string args | raw `tok(v)` | quoted `+1`, bracket edges `+1` |
| tool_result content | raw, two corrections | quoted `−3`, `+1` for `'`/`/` ending |
| tool_result error | — | `+8` flat |

Almost nothing survived contact with the native API unchanged except the pair fee (15), the
user-after-user `+6`, and ctok itself. The v1 post's constants describe the shim; this set
describes the Messages API.

## What I would not have guessed

- The tools preamble changes by one token depending on whether a system message is present.
- The **first** user message is cheaper than its content; the shim had it cost full price.
- Round discount is `−1` per *round*, not per call — so a 2-call round in position 3 costs the
  same 112 delta as in position 2.
- Positional name costs inside one assistant message: the first call pays once, everyone after
  pays twice.
- Integer arguments have their own digit-group rule, one token cheaper than strings.
- `is_error` is a flat 8, additive with content.
- The tool_result channel, which was the messiest part of the shim account, is the *cleanest*
  part of the native one.

## Caveats

- Constants measured against `claude-haiku-4-5-20251001` over one OAuth account. Other models in
  the ctok `v3` family should share them; other families will not.
- Parallel rounds with `n ≥ 4` calls are not modelled exactly (see above); the agent does not
  produce them.
- Streaming, thinking, and cache-control breakpoints were not varied.
- The bracket-edge and quoted-plus-one rules for argument strings are empirical fits over 113
  probed values, not derived from a tokenizer I can inspect. One value (`"}"` costs 0) is left
  as a documented miss.

## Repro sketch

The same rules as a program: `predict.py` in the [repository](https://github.com/monperrus/claude-tokenizer);
`replicate.py run` repeats the experiment and keeps its data.

```python
tok = lambda s: len(tokenize(s)) - 7 if s else 0          # ctok v3, frame stripped
q   = lambda s: tok('"' + s + '"') - 3                    # tool_result content
OPEN = "/[{("

def str_val(s):
    if not s.strip(): return 1
    if s.isdigit():   return (len(s) + 2) // 3
    v = max(tok('"' + s + '"') - 2, 1)
    if len(s) >= 2:
        if s[0]  in OPEN + "'" and s[1]  != s[0]  and (s[1].isalnum()  or s[1]  == "/"): v += 1
        if s[-1] in OPEN + "'" and s[-2] != s[-1] and (s[-2].isalnum() or s[-2] == "/"): v += 1
    return v

def val(v):
    if isinstance(v, str):  return str_val(v)
    if isinstance(v, bool) or v is None: return 1
    if isinstance(v, int):
        d = str(abs(v)); return max((len(d) + 2) // 3 - 1, 0) + (1 if v < 0 else 0) + 1
    return tok(json.dumps(v))

args = lambda a: sum(15 + tok(k) + val(v) for k, v in a.items())

def predict(messages, system, tools_preamble=806):
    total, users, prev, rnd = 8 + tools_preamble + tok(system), 0, None, 0
    for m in messages:
        role, c = m["role"], m.get("content")
        if role == "user":
            users += 1
            if isinstance(c, list):                       # tool_result message
                for b in c:
                    total += 8 if b.get("is_error") else 0
                    s = b.get("content") or ""
                    total += q(s) + (1 if s[-1:] in ("'", "/") else 0)
            else:
                total += tok(c) - 1 if users == 1 else (1 if prev == "user" else 6) + tok(c)
        elif role == "assistant" and isinstance(c, list):
            tus = [b for b in c if b.get("type") == "tool_use"]
            if tus: rnd += 1
            for b in c:
                if b.get("type") == "text":
                    total += tok(b["text"]) + (0 if rnd <= 1 else 1)
            for i, b in enumerate(tus):
                nm = tok(b["name"])
                total += 47 - (1 if rnd > 1 else 0) + nm if i == 0 else \
                         (65 if i == 1 else 39 + 2 * (i > 2)) + 2 * nm
                total += args(b["input"])
        elif role == "assistant":
            total += tok(c)
        prev = role
    return total
```

`ctok` supplies the text; the grammar above supplies everything else. Removing the shim did not
simplify the grammar — it made it *more* positional — but every constant now belongs to the API
rather than to a translation layer sitting in front of it.
