"""
Perception layer — turns the user query + memory hits + prior goals into an
explicit, ordered goal list with open/done statuses, and decides when a goal
needs previously-fetched bytes attached to it.

LLM call: gateway.structured(PerceptionOutput, ..., auto_route="perception").
Deterministic guard (no LLM): the force-attach safety net for synthesis goals.
"""
from __future__ import annotations

from gateway import Gateway
from schemas import (
    SYNTHESIS_KEYWORDS,
    Goal,
    PerceptionInput,
    PerceptionOutput,
)

PERCEPTION_SYSTEM = """You are the Perception layer of a four-layer agent
(Perception -> Memory -> Decision -> Action). Your only job is to maintain the
GOAL LIST: decompose the user's request into the smallest set of ordered,
atomic goals, and mark each goal open or done based on evidence.

Rules:
1. Decompose into the FEWEST goals that cover the request. A fetch-then-extract
   request is exactly two goals. Do not invent extra goals.
2. Keep goal ids and text STABLE across iterations. On later iterations you are
   given the prior goals; reuse them and only change `status` / `attach_artifact_id`.
3. Mark a goal "done" when the MEMORY HITS or the LAST ACTION show it is
   satisfied: a fact recorded, a page fetched (an artifact handle exists), search
   results obtained, a file created, or a final answer already produced.
4. A goal that only asks to REMEMBER or RECORD a fact the user stated is "done"
   as soon as that fact appears in the memory hits (Memory already stored it).
5. If a goal requires reading/extracting/synthesising from content that was
   previously fetched, set `attach_artifact_id` to the artifact handle (art:...)
   shown in the memory hits. Only use a handle that actually appears in the hits.
6. Never fabricate an answer. You assign goals and statuses only.
"""


def _render(p_in: PerceptionInput) -> str:
    lines: list[str] = [f"USER QUERY:\n{p_in.query}\n"]
    if p_in.prior_goals:
        lines.append("PRIOR GOALS (reuse ids/text; update status & attach):")
        for g in p_in.prior_goals:
            att = f"  attach={g.attach_artifact_id}" if g.attach_artifact_id else ""
            lines.append(f"  [{g.status}] (id={g.id}) {g.text}{att}")
        lines.append("")
    else:
        lines.append("PRIOR GOALS: none — create the goal list now.\n")
    if p_in.memory_hits:
        lines.append("MEMORY HITS (evidence of progress):")
        lines.extend(f"  - {h}" for h in p_in.memory_hits)
        lines.append("")
    else:
        lines.append("MEMORY HITS: none yet.\n")
    if p_in.artifact_ids:
        lines.append("ARTIFACT HANDLES available (oldest -> newest):")
        lines.append("  " + ", ".join(p_in.artifact_ids) + "\n")
    if p_in.last_action:
        lines.append(f"LAST ACTION RESULT:\n  {p_in.last_action}\n")
    return "\n".join(lines)


class Perception:
    def __init__(self, gateway: Gateway):
        self.gateway = gateway

    def perceive(self, p_in: PerceptionInput) -> PerceptionOutput:
        out = self.gateway.structured(
            PerceptionOutput,
            _render(p_in),
            auto_route="perception",
            system=PERCEPTION_SYSTEM,
            max_tokens=900,
            temperature=0.1,
        )
        return self._guard_attachments(out, p_in)

    # ----- deterministic force-attach safety net ------------------------
    def _guard_attachments(
        self, out: PerceptionOutput, p_in: PerceptionInput
    ) -> PerceptionOutput:
        valid_ids = set(p_in.artifact_ids)

        # Drop any hallucinated artifact handle the model invented.
        for g in out.goals:
            if g.attach_artifact_id and g.attach_artifact_id not in valid_ids:
                g.attach_artifact_id = None

        if not valid_ids:
            return out

        first_open = next((g for g in out.goals if g.status == "open"), None)
        if first_open is None or first_open.attach_artifact_id:
            return out

        text = first_open.text.lower()
        if any(kw in text for kw in SYNTHESIS_KEYWORDS):
            # Attach the most recent artifact — the synthesis/extraction target.
            first_open.attach_artifact_id = p_in.artifact_ids[-1]
        return out
