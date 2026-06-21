"""
Typed Pydantic v2 contracts for every boundary between the four cognitive
layers (Perception, Memory, Decision, Action) and the agent loop.

Design rules enforced here:
  * Pydantic v2 on every boundary. No free-form dicts cross a role boundary
    except `tool args`, which are inherently dynamic and are re-validated
    against the MCP tool's own JSON-Schema at the Action layer.
  * No regex on LLM output: every LLM call returns one of these models via the
    gateway's `response_format=json_schema` path (validated by `model_validate`).
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}:{uuid.uuid4().hex[:16]}"


# =====================================================================
# MEMORY
# =====================================================================

MemoryKind = Literal["fact", "preference", "artifact", "observation"]


class MemoryItem(BaseModel):
    """One durable row in state/memory.json."""

    id: str = Field(default_factory=lambda: _new_id("mem"))
    run_id: str
    kind: MemoryKind
    value: str  # human-readable content (the fact, the descriptor, an artifact summary)
    keywords: list[str] = Field(default_factory=list)
    artifact_id: Optional[str] = None  # set only when kind == "artifact"
    created_at: str = Field(default_factory=_now_iso)


class MemoryHit(BaseModel):
    """A scored memory match returned by Memory.read()."""

    item: MemoryItem
    score: int  # keyword-overlap score (> 0)


class RememberResult(BaseModel):
    """
    Output of Memory.remember() — the durable-memory classifier.
    Produced by the gateway with auto_route="memory" + response_format.
    """

    is_durable: bool = Field(
        description="True only if the user's message STATES a fact/preference worth "
        "persisting across runs (e.g. 'My mom's birthday is 15 May 2026'). "
        "False for questions, commands, or requests."
    )
    kind: Literal["fact", "preference", "none"] = "none"
    value: str = Field(
        default="",
        description="Canonical third-person sentence to store, e.g. "
        "\"Mom's birthday is on 15 May 2026\". Empty when is_durable is false.",
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="Lowercase salient keywords for retrieval (entities, dates, nouns).",
    )


# =====================================================================
# PERCEPTION
# =====================================================================

GoalStatus = Literal["open", "done"]

# Words that mark a goal as a "synthesis/extraction" goal — used by the
# deterministic force-attach safety net in perception.py.
SYNTHESIS_KEYWORDS = (
    "synthesise",
    "synthesize",
    "extract",
    "summar",
    "list",
    "compare",
    "decide",
    "choose",
    "select",
    "recommend",
    "tell me",
    "which",
    "answer",
)


class Goal(BaseModel):
    """One atomic sub-goal of the user's request."""

    id: int
    text: str
    status: GoalStatus = "open"
    attach_artifact_id: Optional[str] = Field(
        default=None,
        description="If this goal needs the bytes of a previously stored artifact "
        "(extraction/synthesis over fetched content), the id of that artifact.",
    )


class PerceptionInput(BaseModel):
    query: str
    memory_hits: list[str] = Field(default_factory=list)  # rendered hit summaries
    artifact_ids: list[str] = Field(default_factory=list)  # ids present in hits, oldest->newest
    prior_goals: list[Goal] = Field(default_factory=list)
    last_action: Optional[str] = None  # short description of the previous action's result


class PerceptionOutput(BaseModel):
    """The full, re-stated goal list with updated statuses (model returns all goals)."""

    goals: list[Goal] = Field(min_length=1)


# =====================================================================
# DECISION
# =====================================================================


class ToolSpec(BaseModel):
    """A tool the Decision layer may choose, mirrored from the MCP server."""

    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)


class DecisionInput(BaseModel):
    query: str
    goals: list[Goal]
    active_goal: Goal
    tools: list[ToolSpec] = Field(default_factory=list)
    memory_hits: list[str] = Field(default_factory=list)
    recent_actions: list[str] = Field(default_factory=list)
    attached_artifact_id: Optional[str] = None
    attached_content: Optional[str] = None  # excerpt of the attached artifact's bytes


class DecisionOutput(BaseModel):
    """
    Exactly one of two moves: call a tool, or answer.
    Single typed object (discriminated by `type`) so the gateway's structured
    output works uniformly across providers.
    """

    model_config = ConfigDict(extra="ignore")

    type: Literal["TOOL_CALL", "ANSWER"]
    reasoning: str = Field(default="", description="One short sentence of justification.")
    tool: Optional[str] = Field(default=None, description="Tool name when type==TOOL_CALL.")
    args: dict[str, Any] = Field(
        default_factory=dict, description="Tool arguments when type==TOOL_CALL."
    )
    answer: Optional[str] = Field(
        default=None, description="Final answer text when type==ANSWER."
    )

    @model_validator(mode="after")
    def _check(self) -> "DecisionOutput":
        if self.type == "TOOL_CALL" and not self.tool:
            raise ValueError("TOOL_CALL requires a non-empty 'tool'.")
        if self.type == "ANSWER" and not (self.answer and self.answer.strip()):
            raise ValueError("ANSWER requires non-empty 'answer'.")
        return self


# =====================================================================
# ACTION
# =====================================================================


class Artifact(BaseModel):
    """A large tool output spilled to the artifact store under state/artifacts/."""

    id: str  # "art:<16 hex>"
    content_type: str = "text/markdown"
    length_bytes: int
    preview: str
    path: str


class ActionResult(BaseModel):
    """Typed result of executing one DecisionOutput TOOL_CALL over MCP."""

    ok: bool
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    artifact_id: Optional[str] = None
    length_bytes: Optional[int] = None
    preview: str = ""
    descriptors: list[str] = Field(default_factory=list)  # short facts to record in memory
    error: Optional[str] = None


# =====================================================================
# LOOP
# =====================================================================


class FinalAnswer(BaseModel):
    text: str
    iterations: int
    run_id: str
