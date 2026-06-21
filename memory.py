"""
Memory layer — durable across runs via state/memory.json, plus an artifact
store under state/artifacts/ for large tool outputs.

Responsibilities:
  * remember(text): classify the user's opening message; persist a fact/preference
    if it is durable (Query C run 1 writes; run 2 reads it back).
  * read(query): keyword-overlap retrieval over all stored items, including
    artifact handles (so Perception can see them and request an attach).
  * add_artifact / add_descriptor: how the Action layer records observations.

Retrieval is deterministic keyword overlap (no LLM, no regex). The only LLM call
is remember()'s durable-memory classifier, routed via auto_route="memory".
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Optional

from gateway import Gateway
from schemas import Artifact, MemoryHit, MemoryItem, RememberResult

# Minimal stopword set so retrieval keys on entities/dates/nouns, not glue words.
_STOP = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for",
    "is", "are", "was", "were", "be", "been", "being", "this", "that", "these",
    "those", "it", "its", "as", "by", "with", "from", "into", "about", "me",
    "my", "i", "you", "your", "we", "they", "them", "what", "when", "where",
    "which", "who", "how", "give", "tell", "find", "get", "do", "does", "please",
    "three", "key", "their", "there", "here", "then", "than", "so", "if", "can",
}

REMEMBER_SYSTEM = (
    "You are the durable-memory classifier of an agent. You decide whether the "
    "user's message STATES a personal fact or preference that should be remembered "
    "across sessions (e.g. a birthday, a name, a favourite). Questions, requests, "
    "and commands are NOT durable on their own. If the message both states a fact "
    "AND asks for something, set is_durable=true and capture only the fact in "
    "`value`. Output a canonical third-person sentence."
)


def tokenize(text: str) -> set[str]:
    """Lowercase alphanumeric tokens, no regex, stopwords and short tokens dropped."""
    out: set[str] = set()
    buf: list[str] = []
    for ch in text.lower():
        if ch.isalnum():
            buf.append(ch)
        else:
            if buf:
                tok = "".join(buf)
                buf = []
                if len(tok) >= 3 and tok not in _STOP:
                    out.add(tok)
    if buf:
        tok = "".join(buf)
        if len(tok) >= 3 and tok not in _STOP:
            out.add(tok)
    return out


def _preview(text: str, n: int = 220) -> str:
    flat = " ".join(text.split())
    return flat[:n]


class Memory:
    def __init__(self, state_dir: Path, gateway: Gateway, run_id: str):
        self.state_dir = Path(state_dir)
        self.artifacts_dir = self.state_dir / "artifacts"
        self.path = self.state_dir / "memory.json"
        self.gateway = gateway
        self.run_id = run_id
        self.query_keywords: set[str] = set()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.items: list[MemoryItem] = self._load()

    # ----- persistence --------------------------------------------------
    def _load(self) -> list[MemoryItem]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return [MemoryItem.model_validate(d) for d in raw]
        except (json.JSONDecodeError, OSError, ValueError):
            return []

    def _save(self) -> None:
        data = [it.model_dump() for it in self.items]
        self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    # ----- run context --------------------------------------------------
    def set_query(self, query: str) -> None:
        """Tag artifacts/descriptors recorded this run with the query's keywords
        so later retrieval against the same query always surfaces them."""
        self.query_keywords = tokenize(query)

    # ----- durable classifier ------------------------------------------
    def remember(self, text: str) -> RememberResult:
        prompt = f'Classify this user message for durable memory:\n\n"{text}"'
        result = self.gateway.structured(
            RememberResult, prompt, auto_route="memory", system=REMEMBER_SYSTEM,
            max_tokens=400, temperature=0.0,
        )
        if result.is_durable and result.kind in ("fact", "preference") and result.value.strip():
            kw = {k.lower() for k in result.keywords} | tokenize(result.value)
            self.items.append(
                MemoryItem(
                    run_id=self.run_id,
                    kind=result.kind,
                    value=result.value.strip(),
                    keywords=sorted(kw),
                )
            )
            self._save()
        return result

    # ----- retrieval ----------------------------------------------------
    def read(self, query: str) -> list[MemoryHit]:
        qk = tokenize(query) | self.query_keywords
        if not qk:
            return []
        hits: list[MemoryHit] = []
        for it in self.items:
            item_keys = {k.lower() for k in it.keywords} | tokenize(it.value)
            score = len(qk & item_keys)
            if score > 0:
                hits.append(MemoryHit(item=it, score=score))
        hits.sort(key=lambda h: (h.score, h.item.created_at), reverse=True)
        return hits

    # ----- writers (used by the Action layer) ---------------------------
    def add_descriptor(self, value: str, extra_keywords: Optional[set[str]] = None) -> MemoryItem:
        kw = set(self.query_keywords) | tokenize(value) | (extra_keywords or set())
        item = MemoryItem(
            run_id=self.run_id, kind="observation", value=value, keywords=sorted(kw)
        )
        self.items.append(item)
        self._save()
        return item

    def add_artifact(
        self, content: str, *, content_type: str = "text/markdown",
        source_url: str = "", summary: str = "",
    ) -> Artifact:
        h = uuid.uuid4().hex[:16]
        aid = f"art:{h}"
        fpath = self.artifacts_dir / f"{h}.txt"
        fpath.write_text(content, encoding="utf-8")
        length = len(content.encode("utf-8"))
        preview = _preview(content)
        summary = summary or f"Fetched content from {source_url}" if source_url else (summary or preview)
        kw = set(self.query_keywords) | tokenize(source_url) | tokenize(summary)
        self.items.append(
            MemoryItem(
                run_id=self.run_id, kind="artifact",
                value=f"{summary} (handle {aid}, {length} bytes)",
                keywords=sorted(kw), artifact_id=aid,
            )
        )
        self._save()
        return Artifact(
            id=aid, content_type=content_type, length_bytes=length,
            preview=preview, path=str(fpath),
        )

    # ----- artifact reads -----------------------------------------------
    def load_artifact(self, artifact_id: str) -> str:
        h = artifact_id.split(":", 1)[-1]
        return (self.artifacts_dir / f"{h}.txt").read_text(encoding="utf-8")

    def artifact_excerpt(self, artifact_id: str, cap: int) -> str:
        """Head-biased excerpt kept under `cap` characters so the routed Decision
        call stays inside the gateway's LARGE tier (< 8000 tokens)."""
        text = self.load_artifact(artifact_id)
        if len(text) <= cap:
            return text
        return text[:cap] + "\n\n[...excerpt truncated; full artifact stored on disk...]"

    def artifact_bytes(self, artifact_id: str) -> int:
        for it in self.items:
            if it.artifact_id == artifact_id:
                # value ends with "(handle art:..., N bytes)"
                tail = it.value.rsplit(",", 1)[-1].strip()
                digits = "".join(c for c in tail if c.isdigit())
                if digits:
                    return int(digits)
        h = artifact_id.split(":", 1)[-1]
        p = self.artifacts_dir / f"{h}.txt"
        return p.stat().st_size if p.exists() else 0

    def recent_artifact_ids(self) -> list[str]:
        return [it.artifact_id for it in self.items if it.kind == "artifact" and it.artifact_id]
