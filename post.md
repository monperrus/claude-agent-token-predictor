# Reconstructing multi-turn agentic token counts with `ctok`

## The question

The [previous post](https://tokencontributions.substack.com/p/on-the-biology-of-claudes-tokenizer)'s
tokenizer, `ctok`, answers exactly one question: *how many tokens does a single user message cost?*
My earlier verification run confirmed it does that perfectly — 56/56 inputs, zero drift, against a
Sonnet-class endpoint.

But nobody talks to an agent in one message. A real trajectory looks like this:

```
system    (agent prompt + CLAUDE.md + AGENTS.md)
user      ("create hello.txt with 'hi from haiku', then read it back")
assistant (tool_use: write_file, read_file)     ← parallel calls
tool      (OK: wrote 13 bytes to hello.txt)
tool      (<8ed3f6ad>hi from haiku</8ed3f6ad>)
assistant (final text)
user      ("now change it to 'hello world'")    ← second turn
...
```

Question: can `ctok` still predict `usage.prompt_tokens` exactly for every call in such a
trajectory, including the tool definitions, the tool calls, and the tool results?

Answer: yes — 10/10 calls across five live trajectories, exact match — once you model the
structural scaffolding the API wraps around each message.

## Setup

Target: `claude-haiku-4-5-20251001` reached through the OAuth-backed completions shim
(`claude-haiku-completions.py`), driven by `agentknit` (`agent-haiku`). The shim reports
`prompt_tokens = input_tokens + cache_read + cache_creation`, i.e. the full prompt, so it is the
right ground truth. Ground truth was obtained by replaying each recorded request with
`max_tokens=1` and reading `usage.prompt_tokens`.

`ctok` here is the `v3` family (`token_count(text, version="3.0")`); `tok(s)` below means
`len(tokenize(s)) - 7`, i.e. content cost with the single-message frame stripped.

## The message grammar

Probing one variable at a time gives a small additive grammar. A request costs:

```
7                                  base frame
+ tok(system)                      system message: content only, no per-message fee
+ Σ tok(user_i) + 6·(U−1)          every user message after the first costs +6
+ Σ tok(assistant text)            plain assistant text: content only
+ tools_preamble                   constant per tools definition (see below)
+ Σ tool rounds                    see below
```

Notes on the pieces:

- **Extra user messages cost +6 each.** A conversation `u"a" a"b" u"c"` is `7 + 1+1+1 + 6`.
  System messages get no such fee; assistant text messages get none either.
- **Tool definitions are a fixed preamble.** The four agentknit tools (read/write/edit/shell)
  cost a constant 861 tokens with no system message present, 862 with one. It does not vary with
  conversation content. Measure it once per tools definition, then treat it as a constant.

## Tool rounds

A *round* is one assistant message carrying `n` tool calls, plus its tool results. It costs:

```
C(n) + Σ_calls [ 2·tok(name) + args_cost + tok(tool_result) ]
C(1) = 45        C(n≥2) = 45 + 38·(n−1) + 24        first round of the request: +1
```

The non-obvious parts:

- **The tool name is counted twice.** This was the single most confusing datum: a second parallel
  call to `read_file` costs 6 more than one to `f`, not 4. Both the assistant's `tool_use` block
  and the tool-result header apparently render the name.
- **Parallel calls have their own scaffolding.** Two calls in one assistant message cost more than
  two rounds of one call each (113 vs 95 for identical no-arg calls) — hence the `+24` and the
  `38·(n−1)` ladder. Three parallel calls: 154. Four: 195.
- **The first round costs one extra token** (46 rather than 45 for a single call). I have no
  principled explanation; it is measured.
- **Tool-call ids are free.** A `toolu_…` id of 24 tokens changes nothing versus `t1`.

### Tool arguments

Arguments are rendered per key–value pair:

```
args_cost = Σ pairs (15 + tok(key) + tok(value))
```

- `15` is the per-pair scaffolding, constant across key and value lengths.
- String values are tokenized **raw** — unquoted. `{"path": "x.txt"}` is `15 + 1 + 3 = 19`.
- Containers are rendered as `json.dumps(v)` — quoted. `{"a": ["x","y"]}` is `15 + 1 + 6`.
- Numbers follow the digit-group rule (`123456789` → 3), booleans/null are one token each.

## Tool results: where `ctok` and the API disagree

Tool-result content is the one place where naïve `tok()` on the string is wrong, and it is worth
being precise about why.

In a **user message**, `ctok` is exact, including for angle-bracket tags:
`<ff130d1c>beethoven\n</ff130d1c>` is 17 in both the API and `ctok`.

In a **tool_result block**, the same strings count differently:

| content | API cost | `ctok` | diff |
|---|---|---|---|
| `OK` | 1 | 1 | 0 |
| `a\nb\nc` | 5 | 5 | 0 |
| `a\n` | 2 | 1 | +1 |
| `<ff130d1c>beethoven\n</ff130d1c>` | 15 | 17 | −2 |
| `{"stdout":"6.17.0-40-generic\n",…}` | 22 | 23 | −1 |

Two systematic effects:

1. A trailing newline costs +1 beyond what `ctok` reports (`ctok` appears to drop a final
   whitespace piece; inside the API's serialization the newline is not final).
2. Angle-bracket **pairs** are cheaper than `ctok`'s tiling suggests: `<tag>x</tag>` costs
   `4 + tok(x)` for a word tag, and the tag-name length matters in a digit-group-ish way
   (`<a>x</a>` = 5, `<0123456>x</0123456>` = 9), while a lone `<tag>` or `</tag>` always costs 1.
   `ctok`'s README already warns that *boundaries* are approximate even when lengths are not; the
   tool-result channel is where that surfaces.

In practice agentknit's tool results are exactly of this shape — a `<8-hex-hash>` wrapper around
file contents, and `{"stdout":…,"stderr":…,"returncode":…}` JSON for shell output — so I encoded
these two corrections in the predictor rather than fighting the general case.

## Results

Five live trajectories, every LLM call replayed against the API (`max_tokens=1`):

```
preamble 861
== traj_multistep.jsonl
  call 0: api= 1280 pred= 1280 OK
  call 1: api= 1681 pred= 1681 OK      (parallel: execute_shell_command + read_file)
== traj_rounds.jsonl
  call 0: api= 1287 pred= 1287 OK
  call 1: api= 1487 pred= 1487 OK      (parallel: read_file + execute_shell_command)
== traj_shell_read.jsonl
  call 0: api= 1280 pred= 1280 OK
  call 1: api= 1681 pred= 1681 OK
== traj_two_turns.jsonl
  call 0: api= 1258 pred= 1258 OK
  call 1: api= 1354 pred= 1354 OK      (single write_file round)
== traj_write_read.jsonl
  call 0: api= 1260 pred= 1260 OK
  call 1: api= 1463 pred= 1463 OK      (parallel: write_file + read_file)

10/10 exact
```

A sanity grid over (rounds × parallel calls) with real tool names and real argument shapes held
as well: `{"1,1":56, "1,2":121, "1,3":162, "2,1":103, "2,2":233, "3,1":150, …}` all matched
prediction.

## What I would not have guessed

- The `+6` per additional user message, versus **zero** for additional assistant text messages.
- Tool names counting twice inside a tool round.
- Parallel tool calls being structurally more expensive than sequential rounds, in a way that is
  linear (`38` each) after one fixed `+24`.
- A fixed ~860-token tax just for having tools at all, independent of everything else in the
  request.
- Tool-result content being counted under *different* tokenization rules than the same string in
  a user message — specifically trailing newlines and paired angle-bracket tags.

## Caveats

- Constants were measured against `claude-haiku-4-5-20251001` via one OAuth-backed endpoint.
  Other models in the `v3` family should share them, but each family (`v4.7`, `v5`) will need its
  own set — `ctok`'s own metadata differs per family (`message_overhead` 11 vs 6, etc.).
- Streaming, thinking-enabled requests, and cache-control breakpoints were not varied here; the
  shim adds cache breakpoints deterministically and they do not change the count.
- The tool-result corrections are empirical. A general exact account of that channel would need
  the same witness-probe treatment `ctok` applies to ordinary text.

## Repro sketch

```python
tok   = lambda s: len(tokenize(s)) - 7 if s else 0          # ctok v3, frame stripped
args  = lambda a: sum(15 + tok(k) + tok(v if isinstance(v, str) else json.dumps(v))
                      for k, v in a.items())
C     = lambda n: 45 if n == 1 else 45 + 38 * (n - 1) + 24

def predict(messages, tools_preamble):
    total, users, round_no = 7 + tools_preamble, 0, 0
    for m in messages:
        r = m["role"]
        if r == "system":   total += tok(m.get("content") or "")
        elif r == "user":   users += 1; total += tok(m.get("content") or "") + (6 if users > 1 else 0)
        elif r == "tool":   total += tok(m.get("content") or "")       # + the two corrections above
        elif m.get("tool_calls"):
            round_no += 1
            tcs = m["tool_calls"]
            total += C(len(tcs)) + (1 if round_no == 1 else 0)
            for tc in tcs:
                total += 2 * tok(tc["function"]["name"]) + args(json.loads(tc["function"]["arguments"]))
        else:               total += tok(m.get("content") or "")
    return total
```

`ctok` supplies the text costs; everything else is the request grammar, and the request grammar is
small enough to fit on a napkin once someone measures it for you.
