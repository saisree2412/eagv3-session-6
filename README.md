# EAG Session 6 — Four-Layer Agent (Perception · Memory · Decision · Action)

A single-loop agent built on four cognitive layers, each backed by **typed
Pydantic v2 contracts**. Every LLM call goes through **LLM Gateway V3**; every
tool call goes over the **MCP server (stdio)**. No agentic framework
(LangGraph/LangChain/CrewAI), no provider SDKs, no regex on model output.

```
            ┌─────────────────────── agent6.run(query) ───────────────────────┐
            │  memory.remember(query)   ← durable classifier, once, top of run │
            │                                                                  │
            │   ┌── loop ───────────────────────────────────────────────────┐ │
            │   │ memory.read(query) ─► perception.perceive ─► [attach art] ─►│ │
            │   │                                  │                          │ │
            │   │                          decision.decide                    │ │
            │   │                          /            \                     │ │
            │   │                   TOOL_CALL            ANSWER ──► final      │ │
            │   │                       │                                     │ │
            │   │                action.execute ──► MCP stdio ──► artifact/    │ │
            │   │                                                 descriptor   │ │
            │   └─────────────── until all goals == done ────────────────────┘ │
            └──────────────────────────────────────────────────────────────────┘
   every LLM box → LLM Gateway V3 (auto_route: memory|perception|decision)
   every tool box → mcp_server.py over stdio (web_search, fetch_url, get_time,
                    currency_convert, read_file, list_dir, create/update/edit_file)
```

## Layers and contracts

| Layer | File | LLM route | Input contract | Output contract |
|---|---|---|---|---|
| Memory | `memory.py` | `auto_route="memory"` (classifier) | `str` | `RememberResult`, `MemoryHit[]` |
| Perception | `perception.py` | `auto_route="perception"` | `PerceptionInput` | `PerceptionOutput` (`Goal[]`) |
| Decision | `decision.py` | `auto_route="decision"` | `DecisionInput` | `DecisionOutput` (`TOOL_CALL`/`ANSWER`) |
| Action | `action.py` | — (MCP only) | `DecisionOutput` | `ActionResult` (+ `Artifact`) |

All models live in `schemas.py`. The only `dict` that crosses a boundary is a
tool's `args`, which is re-validated against that tool's own JSON-Schema at the
MCP layer. Structured output is parsed with `json.loads` + `model_validate` —
**never** regex.

## Repository layout

```
eag-session6/
├── agent6.py            # the loop that wires the four layers
├── schemas.py           # Pydantic v2 contracts for every boundary
├── memory.py            # durable memory (state/memory.json) + artifact store
├── perception.py        # goal list + force-attach safety net
├── decision.py          # TOOL_CALL | ANSWER
├── action.py            # MCP stdio dispatch; artifact spill
├── gateway.py           # the ONLY LLM substrate (HTTP -> Gateway V3)
├── mcp_server.py        # 9 tools, stdio transport (from Session 6)
├── prompts/             # Perception & Decision prompts (PoP)
│   ├── perception_prompt.txt
│   └── decision_prompt.txt
├── docs/pop_validation.json   # JSON Schemas + validated example I/O (PoP)
├── pyproject.toml       # uv project
├── clean_state.sh       # wipe state/ between attempts
├── .env.example         # copy to .env
└── state/               # GITIGNORED — memory.json + artifacts/ (runtime)
```

`state/` is excluded by `.gitignore`, so every clone starts empty.

## Prerequisites

1. **Python 3.10+ and [uv](https://docs.astral.sh/uv/).** No manual venv activation —
   `uv run` manages everything.
2. **LLM Gateway V3 running on `:8101`.** Clone/keep `llm_gatewayV3/` next to this
   repo, put your provider keys in its `.env`, then:
   ```bash
   cd llm_gatewayV3 && ./run.sh         # serves http://localhost:8101
   curl -s http://localhost:8101/v1/routers >/dev/null && echo "gateway up"
   ```
3. **Tavily key (optional)** for `web_search` (DuckDuckGo is the fallback). Put it
   in this repo's `.env`.
4. **A headless browser for `fetch_url`** (crawl4ai uses Playwright Chromium):
   ```bash
   uv run crawl4ai-setup            # or: uv run python -m playwright install chromium
   ```

## Setup

```bash
cd eag-session6
cp .env.example .env                 # set TAVILY_API_KEY (optional), LLM_GATEWAY_V3_URL
uv sync                              # resolve deps into .venv (uv does the rest)
uv run crawl4ai-setup                # one-time: install Chromium for fetch_url
```

The MCP server is **not** started by hand — `action.py` launches it as a
`uv run mcp_server.py` stdio subprocess on each run.

## Running the four queries

> Start each fresh attempt with `./clean_state.sh`. **Exception:** Query C's two
> runs must share state — clean *before run 1*, then run 2 against the same `state/`.

### Query A — Shannon Wikipedia (artifact attach), expected 3 iters
```bash
./clean_state.sh
uv run agent6.py "Fetch https://en.wikipedia.org/wiki/Claude_Shannon and tell me his birth date, death date, and three key contributions to information theory."
```

### Query B — Tokyo activities + weather (multi-goal, memory carryover), expected ~6 iters
```bash
./clean_state.sh
uv run agent6.py "Find 3 family-friendly things to do in Tokyo this weekend. Check Saturday's weather forecast there and tell me which one is most appropriate."
```

### Query C — Mom's birthday (durable memory across two runs), expected 4 then 2 iters
```bash
./clean_state.sh
# RUN 1 — records the fact and writes reminder files
uv run agent6.py "My mom's birthday is 15 May 2026. Remember that and give me a calendar reminder for two weeks before and on the day."
# RUN 2 — same state/, reads the fact back
uv run agent6.py "When is mom's birthday?"
```
After run 1, `state/memory.json` contains a `kind:"fact"` item with the date; run 2
finds it via keyword search and answers directly.

### Query D — Asyncio research (multi-source synthesis), expected 5–7 iters
```bash
./clean_state.sh
uv run agent6.py "Search for 'Python asyncio best practices', read the top 3 results, and give me a short numbered list of the advice they agree on."
```

## Iteration budget

A run is **passing** only if it converges within **2× the expected** count.

| Query | Expected | Pass ceiling (2×) |
|---|---|---|
| A | 3 | 6 |
| B | 6 | 12 |
| C | 4 (run 1) / 2 (run 2) | 8 / 4 |
| D | 5–7 | 14 |

The hard cap is `AGENT_MAX_ITERS` (default 14, set in `.env`).

## Cleaning state between attempts

```bash
./clean_state.sh     # removes state/ (memory.json + artifacts), sandbox/, usage.json
```

`state/` is gitignored, so it is never committed and each attempt is reproducible
from a clean checkout.

---

## Proof of Performance

### Prompts
- **Perception prompt:** [`prompts/perception_prompt.txt`](prompts/perception_prompt.txt)
- **Decision prompt:** [`prompts/decision_prompt.txt`](prompts/decision_prompt.txt)

### Validation JSON
[`docs/pop_validation.json`](docs/pop_validation.json) contains the live
`model_json_schema()` for `RememberResult`, `PerceptionOutput`, and
`DecisionOutput`, plus example instances (one per query) that pass
`model_validate`. It is regenerated from `schemas.py` so it can never drift.

### Captured terminal output

> These must be captured on **your** machine from a clean state (real keys, real
> network). The blocks below are placeholders — paste your actual runs.
>
> Capture with, e.g.: `./clean_state.sh && uv run agent6.py "<query>" | tee runs/queryA.txt`

<details><summary><b>Query A — actual run</b></summary>

```text
<PASTE the real terminal output of Query A here>
```
</details>

<details><summary><b>Query B — actual run</b></summary>

```text
<PASTE the real terminal output of Query B here>
```
</details>

<details><summary><b>Query C — actual runs (run 1 then run 2)</b></summary>

```text
<PASTE run 1 output here>

<PASTE run 2 output here>
```
</details>

<details><summary><b>Query D — actual run</b></summary>

```text
<PASTE the real terminal output of Query D here>
```
</details>

For reference, the **expected shape** of each trace (from the assignment) is in
[`docs/expected_traces.md`](docs/expected_traces.md).

### YouTube demo
`<PASTE your YouTube link demonstrating all four queries end to end>`

---

## Constraint compliance

| Requirement | Where |
|---|---|
| Four layers + `agent6.py` + `schemas.py` + MCP server | files above |
| Memory persists across runs in `state/` | `memory.py` → `state/memory.json` |
| Query C durable memory (write run 1, read run 2) | `Memory.remember` / `Memory.read` |
| Typed Pydantic contracts on every boundary | `schemas.py`, used by all layers |
| No free-form dict passing / no regex on LLM output | `gateway.structured` (`model_validate`), tokenizer is regex-free |
| LLM Gateway V3 is the sole LLM substrate | `gateway.py`; no provider SDK imported |
| `uv` for deps + execution, no manual venv | `pyproject.toml`, `uv run ...` |
| MCP stdio transport, no reimplemented dispatch | `action.py` uses `mcp.ClientSession.call_tool` |
| No third-party agentic framework | only `pydantic`, `httpx`, `mcp`, tool libs |
| `state/` cleanable + gitignored | `clean_state.sh`, `.gitignore` |

## Notes / gotchas

- **Attachment size vs. the gateway's HUGE tier.** Fetched pages (e.g. the ~263 KB
  Shannon page) are stored whole as artifacts, but Decision is sent a head-biased
  excerpt capped at `AGENT_ATTACH_CHAR_CAP` (16 000 chars ≈ ~4–5 k tokens) so the
  routed call stays in the LARGE tier instead of being 503'd as HUGE (>8 000 tokens).
- **Gemini 3 at low temperature can loop** on schema-constrained calls (see the
  gateway README). Decision/Perception use small but non-zero temperatures; if you
  see runaway output, lower `max_tokens` or override the worker with `provider="gr"`.
- **Cerebras router `queue_exceeded` is routine** — the gateway fails over; `fallback_used`
  is not an error.
