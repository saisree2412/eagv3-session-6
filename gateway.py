"""
The ONLY path to an LLM in this project.

Every cognitive layer (Memory / Perception / Decision) calls `Gateway.structured`,
which talks to LLM Gateway V3 over HTTP (/v1/chat). No provider SDK is imported
anywhere in the agent. The gateway picks the worker via `auto_route`.

Structured output strategy (provider-agnostic, no regex on model output):
  * Ask the gateway for `response_format={"type":"json_object"}` and embed the
    target JSON Schema in the prompt.
  * Read the gateway's `parsed` field if present; otherwise json.loads the text,
    locating the JSON object by brace position (string indexing, not regex).
  * Validate the result against the caller's Pydantic model. Retry once with a
    terse "return ONLY the JSON object" nudge if validation fails.
"""
from __future__ import annotations

import json
import os
from typing import Any, Optional, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

DEFAULT_URL = os.getenv("LLM_GATEWAY_V3_URL", "http://localhost:8101")

# Cognitive-layer role -> gateway auto_route value.
Role = str  # "perception" | "memory" | "decision"


class GatewayError(RuntimeError):
    pass


def _extract_json_object(text: str) -> Any:
    """
    Parse a JSON object out of model text WITHOUT regex.
    Tries a direct json.loads first, then falls back to the substring between the
    first '{' and the last '}'.
    """
    text = text.strip()
    # Strip a leading ```json / ``` fence by structural slicing (no regex).
    if text.startswith("```"):
        nl = text.find("\n")
        if nl != -1:
            text = text[nl + 1 :]
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


class Gateway:
    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    # ----- raw call -----------------------------------------------------
    def chat(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        provider: Optional[str] = None,
        auto_route: Optional[Role] = None,
        response_format: Optional[dict] = None,
        max_tokens: int = 2048,
        temperature: float = 0.3,
    ) -> dict:
        body = {
            "prompt": prompt,
            "system": system,
            "provider": provider,
            "auto_route": auto_route,
            "response_format": response_format,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        body = {k: v for k, v in body.items() if v is not None}
        try:
            r = httpx.post(f"{self.base_url}/v1/chat", json=body, timeout=self.timeout)
        except httpx.RequestError as e:
            raise GatewayError(
                f"Cannot reach LLM Gateway V3 at {self.base_url}. "
                f"Start it: cd llm_gatewayV3 && ./run.sh  ({e})"
            ) from e
        if r.status_code >= 400:
            raise GatewayError(f"Gateway {r.status_code}: {r.text[:400]}")
        return r.json()

    # ----- structured call ---------------------------------------------
    def structured(
        self,
        model_cls: type[T],
        prompt: str,
        *,
        auto_route: Role,
        system: Optional[str] = None,
        provider: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.3,
    ) -> T:
        """Return a validated instance of `model_cls`, routed via `auto_route`."""
        schema = json.dumps(model_cls.model_json_schema(), indent=2)
        schema_block = (
            "\nReturn ONLY a single JSON object that conforms to this JSON Schema. "
            "No prose, no markdown fences.\n\nJSON Schema:\n" + schema + "\n"
        )
        rf = {"type": "json_object"}

        last_err: Optional[Exception] = None
        for attempt in range(2):
            nudge = "" if attempt == 0 else "\nYour previous reply was not valid JSON for the schema. Return ONLY the JSON object."
            resp = self.chat(
                prompt + schema_block + nudge,
                system=system,
                provider=provider,
                auto_route=auto_route,
                response_format=rf,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            parsed = resp.get("parsed")
            if parsed is None:
                try:
                    parsed = _extract_json_object(resp.get("text", ""))
                except json.JSONDecodeError as e:
                    last_err = e
                    continue
            try:
                return model_cls.model_validate(parsed)
            except ValidationError as e:
                last_err = e
                continue
        raise GatewayError(
            f"Gateway returned output that failed {model_cls.__name__} validation "
            f"after 2 attempts: {last_err}"
        )

    def ping(self) -> bool:
        """True if the gateway router pool answers."""
        try:
            r = httpx.get(f"{self.base_url}/v1/routers", timeout=10)
            return r.status_code == 200
        except httpx.RequestError:
            return False
