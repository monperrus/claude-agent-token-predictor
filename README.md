# claude-agent-token-predictor

Offline reconstruction of Claude tokenizer counts (via [ctok](https://github.com/sanderland/ctok)),
extended to predict **entire `agent_haiku.py` trajectories** — the exact `prompt_tokens` the
claude-haiku-4-5 Messages API reports for each call of a multiturn agentic session, including
tool definitions, tool_use rounds and tool_result contents.

## Files

- The article: [Reconstructing agentic token counts natively](https://www.monperrus.net/martin/agentic-token-counts). `post-v1.md` is the earlier
  one, through a translation layer.
- `predict.py`: the predictor. `replicate.py`: runs eleven live tasks and compares, or checks recorded calls offline.
- `agent_haiku.py`: the agent under test, with three tools (`read_file`, `write_file`, `run_shell`).

```sh
export ANTHROPIC_API_KEY=...
uv run --with ctok --with anthropic replicate.py run    # the model picks shell commands that run on your machine
uv run --with ctok --with anthropic replicate.py check  # offline, on trajectories.jsonl
uv run --with ctok --with anthropic --with pytest pytest -q
```

## Model (native Messages API)

Content costs come from ctok v3 (`token_count(text, "3.0") - 7`). The request structure adds:

| element | tokens |
|---|---|
| frame | 8 |
| tools preamble (agent's TOOLS) | 805 (806 with a system message) |
| system message | content only |
| first user message | content − 1 |
| user after non-user | 6 + content |
| user after user (merged) | 1 + content |
| assistant text message | content |
| text block inside a tool_use message | content (+1 from round 2) |
| tool_use, i = 0 | 47 + tok(name), −1 if round ≥ 2 |
| tool_use, i = 1 | 65 + 2·tok(name) |
| tool_use, i ≥ 2 | 39 + 2·tok(name) |
| args pair | 15 + tok(key) + val(value) |
| string arg value | quoted + 1, +1 for bracket/quote glued to a word char at an edge |
| int arg value | digit groups of `abs(v)`, +1 for a minus sign |
| tool_result content | tok('"' + s + '"') − 3, +1 if it ends in `'` or `/` |
| tool_result `is_error` | +8 flat |

All constants were measured against the live API; see [the article](https://www.monperrus.net/martin/agentic-token-counts) for the probes.

## Verified

On 28 December 2026, with ctok 1.4.0: 31/32 calls exact across eleven live `agent_haiku.py` trajectories, recorded in
`trajectories.jsonl` (single and parallel tool calls, an `is_error` result, integer line-range arguments, JSON and
file-content results, an absolute path).

The miss is one token too many, on the content of `/etc/hosts.allow`. Probes locate it in the `tool_result` rule: a
content that starts with `# ` or `> ` and a word costs one token less than predicted (`# Title`, `> a`; not `## Title`,
`#a`, `- item`, nor a `# Title` on a later line). ctok counts the same texts exactly as plain messages. `predict.py`
does not model this.

An earlier run, on 15 August 2026, gave 29/29; its logs were not kept.
