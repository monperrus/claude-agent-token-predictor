# claude-tokenizer

Offline reconstruction of Claude tokenizer counts (via [ctok](https://github.com/sanderland/ctok)),
extended to predict **entire `agent-haiku` trajectories** — the exact `prompt_tokens` the
claude-haiku-4-5 Messages API reports for each call of a multiturn agentic session, including
tool definitions, tool_use rounds and tool_result contents.

## Files

- `predict.py` — trajectory predictor: OpenAI-style message list → predicted `prompt_tokens`.
- `regress.py` — replays saved payload logs (jsonl of completions payloads) and compares
  prediction against the live API.

## Model

Content costs come from ctok v3 (`token_count(text, "3.0") - 7`). The request structure adds:

| element | tokens |
|---|---|
| frame (single-message reference) | 8 |
| tools array (agentknit's 4 tools) | 861 |
| system message | content + 1 |
| first user message | content − 1 |
| later user messages | 6 + content |
| assistant text message | content |
| tool round, 1 call | 47 − (round−1) + tok(name) + args + Σ(ctok(tr) − disc(tr)) |
| tool round, n≥2 calls | 93 − (round−1) + 2·Σtok(names) + Σargs + Σ(8 + ctok(tr) − disc(tr)) |
| tool args pair | 15 + tok(key) + tok(value) (digit-only values: groups of 3) |

`disc(tr)` = 1 + [bare `<`/`{`/`(` start] + [`. } ] >` end] + [all digits] − [trailing newline]:
the ctok word-boundary markers that vanish when content is embedded between JSON scaffold
characters instead of standing alone.

All constants were measured against the live API; see git history for the probe scripts.

## Verified

10/10 calls exact across five recorded trajectories (write/read, parallel tool calls, shell
output JSON results, `<hash>`-wrapped read results, merged user turns).
