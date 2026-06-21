"""
Decision layer — given the active goal, the available MCP tools, memory hits,
and (optionally) an attached artifact excerpt, emit exactly one typed move:
  * TOOL_CALL{tool, args}  to make progress, or
  * ANSWER{answer}         when the active goal can be satisfied now.

LLM call: gateway.structured(DecisionOutput, ..., auto_route="decision").
"""
from __future__ import annotations

import json

from gateway import Gateway
from schemas import DecisionInput, DecisionOutput

DECISION_SYSTEM = """You are the Decision layer of a four-layer agent
(Perception -> Memory -> Decision -> Action). You work on ONE active goal at a
time and output exactly one move as JSON: either a TOOL_CALL or an ANSWER.

Rules:
1. Choose a tool ONLY from the AVAILABLE TOOLS list, and fill `args` to match
   that tool's parameters. Issue at most one tool call.
2. If ATTACHED CONTENT is present, extract the answer FROM IT. Do not re-fetch
   something you already have. Prefer type="ANSWER" in that case.
3. Use type="ANSWER" when the active goal can be satisfied now from attached
   content, memory hits, or prior results. Put the complete, final, user-facing
   text in `answer`. For the last/synthesis goal, this is the final answer.
4. Use type="TOOL_CALL" when you still need to fetch, search, compute, or write
   a file to make progress. Give concrete args (real URLs, real file paths/content).
5. Do NOT repeat a tool call that already appears under RECENT ACTIONS.
6. Never invent facts. If you lack information and a tool can get it, call the tool.
"""


def _render_tools(d_in: DecisionInput) -> str:
    lines = ["AVAILABLE TOOLS:"]
    for t in d_in.tools:
        props = (t.input_schema or {}).get("properties", {})
        required = (t.input_schema or {}).get("required", [])
        params = []
        for name, spec in props.items():
            typ = spec.get("type", "any") if isinstance(spec, dict) else "any"
            star = "*" if name in required else ""
            params.append(f"{name}{star}:{typ}")
        params_str = ", ".join(params) if params else "(none)"
        lines.append(f"  - {t.name}({params_str}) — {t.description}")
    lines.append("  (* = required parameter)")
    return "\n".join(lines)


def _render(d_in: DecisionInput) -> str:
    parts: list[str] = [f"USER QUERY:\n{d_in.query}\n"]

    parts.append("GOAL LIST:")
    for g in d_in.goals:
        parts.append(f"  [{g.status}] (id={g.id}) {g.text}")
    parts.append(f"\nACTIVE GOAL (work on this one): (id={d_in.active_goal.id}) {d_in.active_goal.text}\n")

    parts.append(_render_tools(d_in))
    parts.append("")

    if d_in.memory_hits:
        parts.append("MEMORY HITS (facts/observations/search results you already have):")
        parts.extend(f"  - {h}" for h in d_in.memory_hits)
        parts.append("")
    if d_in.recent_actions:
        parts.append("RECENT ACTIONS (do not repeat these):")
        parts.extend(f"  - {a}" for a in d_in.recent_actions)
        parts.append("")
    if d_in.attached_content:
        parts.append(
            f"ATTACHED CONTENT (artifact {d_in.attached_artifact_id} — extract your "
            f"answer from this; do not re-fetch):\n"
            "-------------------- BEGIN ATTACHED CONTENT --------------------\n"
            f"{d_in.attached_content}\n"
            "--------------------- END ATTACHED CONTENT ---------------------\n"
        )
    return "\n".join(parts)


class Decision:
    def __init__(self, gateway: Gateway):
        self.gateway = gateway

    def decide(self, d_in: DecisionInput) -> DecisionOutput:
        # Larger budget when we must synthesise from attached content.
        max_tokens = 2048 if d_in.attached_content else 1024
        return self.gateway.structured(
            DecisionOutput,
            _render(d_in),
            auto_route="decision",
            system=DECISION_SYSTEM,
            max_tokens=max_tokens,
            temperature=0.3,
        )
