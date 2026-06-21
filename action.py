"""
Action layer — executes a Decision's TOOL_CALL against the MCP server over the
stdio transport. Tool dispatch is done by the MCP ClientSession (not reimplemented).

Large outputs (e.g. a fetched web page) are spilled to the artifact store and
only a handle + preview is returned; small outputs are recorded as memory
descriptors so later layers can read them back via keyword search.
"""
from __future__ import annotations

import json
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from memory import Memory, tokenize
from schemas import ActionResult, DecisionOutput, ToolSpec

# Outputs whose serialized text exceeds this many bytes go to the artifact store.
ARTIFACT_THRESHOLD = 8000


def _launch_params(project_root: Path) -> StdioServerParameters:
    """How to start mcp_server.py. Defaults to `uv run mcp_server.py` (no manual
    venv activation); override with MCP_LAUNCHER (space-separated) if uv is absent."""
    launcher = os.getenv("MCP_LAUNCHER")
    if launcher:
        parts = launcher.split()
        command, pre_args = parts[0], parts[1:]
    else:
        command, pre_args = "uv", ["run"]
    return StdioServerParameters(
        command=command,
        args=[*pre_args, "mcp_server.py"],
        cwd=str(project_root),
        env=os.environ.copy(),
    )


class Action:
    def __init__(self, memory: Memory, project_root: Path):
        self.memory = memory
        self.project_root = Path(project_root)
        self._stack: AsyncExitStack | None = None
        self.session: ClientSession | None = None
        self.tools: list[ToolSpec] = []

    async def start(self) -> None:
        self._stack = AsyncExitStack()
        try:
            params = _launch_params(self.project_root)
            read, write = await self._stack.enter_async_context(stdio_client(params))
        except Exception:
            # Fallback: launch with the current (uv-managed) interpreter directly.
            params = StdioServerParameters(
                command=sys.executable,
                args=["mcp_server.py"],
                cwd=str(self.project_root),
                env=os.environ.copy(),
            )
            read, write = await self._stack.enter_async_context(stdio_client(params))
        self.session = await self._stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()
        listed = await self.session.list_tools()
        self.tools = [
            ToolSpec(name=t.name, description=(t.description or "").strip(),
                     input_schema=t.inputSchema or {})
            for t in listed.tools
        ]

    async def close(self) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
            self.session = None

    @property
    def tool_names(self) -> set[str]:
        return {t.name for t in self.tools}

    # ----- result payload helpers --------------------------------------
    @staticmethod
    def _payload(result: Any) -> Any:
        """Best-effort Python object from a CallToolResult across mcp versions."""
        sc = getattr(result, "structuredContent", None)
        if sc is not None:
            # FastMCP wraps non-dict returns as {"result": <value>}.
            if isinstance(sc, dict) and set(sc.keys()) == {"result"}:
                return sc["result"]
            return sc
        content = getattr(result, "content", None) or []
        if content:
            text = getattr(content[0], "text", None)
            if text is not None:
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return text
        return None

    @staticmethod
    def _error_text(result: Any) -> str:
        content = getattr(result, "content", None) or []
        for block in content:
            t = getattr(block, "text", None)
            if t:
                return t
        return "tool error"

    # ----- execute one tool call ---------------------------------------
    async def execute(self, decision: DecisionOutput) -> ActionResult:
        assert self.session is not None, "Action.start() not called"
        tool = decision.tool or ""
        args = decision.args or {}
        if tool not in self.tool_names:
            return ActionResult(ok=False, tool=tool, args=args,
                                 error=f"unknown tool '{tool}'", preview=f"unknown tool '{tool}'")
        try:
            result = await self.session.call_tool(tool, args)
        except Exception as e:  # transport / validation error
            return ActionResult(ok=False, tool=tool, args=args, error=str(e),
                                 preview=f"error: {e}")
        if getattr(result, "isError", False):
            err = self._error_text(result)
            return ActionResult(ok=False, tool=tool, args=args, error=err,
                                 preview=f"error: {err[:80]}")

        payload = self._payload(result)
        return self._record(tool, args, payload)

    # ----- turn a payload into memory + an ActionResult ----------------
    def _record(self, tool: str, args: dict, payload: Any) -> ActionResult:
        url = str(args.get("url", "")) if isinstance(args, dict) else ""

        # fetch_url -> {status, content_type, length_bytes, text}
        if tool == "fetch_url" and isinstance(payload, dict) and "text" in payload:
            body = payload.get("text", "") or ""
            size = int(payload.get("length_bytes") or len(body.encode("utf-8")))
            ctype = payload.get("content_type", "text/markdown")
            if size > ARTIFACT_THRESHOLD:
                art = self.memory.add_artifact(
                    body, content_type=ctype, source_url=url,
                    summary=f"Fetched page {url}",
                )
                preview = f"[artifact {art.id}, {art.length_bytes} bytes] preview: {art.preview[:60]}"
                return ActionResult(ok=True, tool=tool, args=args, artifact_id=art.id,
                                    length_bytes=art.length_bytes, preview=preview,
                                    descriptors=[f"fetched {url} -> {art.id}"])
            # small page: keep inline as a descriptor (e.g. a weather forecast)
            flat = " ".join(body.split())
            self.memory.add_descriptor(f"fetched {url}: {flat[:600]}",
                                       extra_keywords=tokenize(url))
            return ActionResult(ok=True, tool=tool, args=args, length_bytes=size,
                                preview=flat[:90], descriptors=[flat[:120]])

        # web_search -> list[{title,url,snippet}]
        if tool == "web_search" and isinstance(payload, list):
            descs = []
            for r in payload:
                if not isinstance(r, dict):
                    continue
                title = r.get("title", ""); rurl = r.get("url", ""); snip = r.get("snippet", "")
                d = f"search result: {title} — {rurl} — {snip[:160]}"
                self.memory.add_descriptor(d, extra_keywords=tokenize(title) | tokenize(rurl))
                descs.append(d)
            return ActionResult(ok=True, tool=tool, args=args,
                                preview=f"[{len(descs)} results returned, descriptors recorded]",
                                descriptors=descs)

        # read_file may be large
        if tool == "read_file" and isinstance(payload, dict) and "content" in payload:
            content = payload.get("content", "") or ""
            if len(content.encode("utf-8")) > ARTIFACT_THRESHOLD:
                art = self.memory.add_artifact(content, content_type="text/plain",
                                               source_url=str(args.get("path", "")),
                                               summary=f"Read file {args.get('path','')}")
                return ActionResult(ok=True, tool=tool, args=args, artifact_id=art.id,
                                    length_bytes=art.length_bytes,
                                    preview=f"[artifact {art.id}, {art.length_bytes} bytes]",
                                    descriptors=[f"read {args.get('path','')} -> {art.id}"])

        # generic dict/list/scalar
        summary = self._summarize(tool, payload)
        self.memory.add_descriptor(summary)
        return ActionResult(ok=True, tool=tool, args=args, preview=summary,
                            descriptors=[summary])

    @staticmethod
    def _summarize(tool: str, payload: Any) -> str:
        if isinstance(payload, dict):
            if payload.get("ok") is True and "path" in payload:
                return f"{tool}: ok ({payload.get('path')})"
            if tool == "get_time" and "human" in payload:
                return f"time: {payload['human']}"
            if tool == "currency_convert":
                return (f"currency: {payload.get('amount')} {payload.get('from')} = "
                        f"{payload.get('converted')} {payload.get('to')} "
                        f"(rate {payload.get('rate')})")
            if tool == "list_dir" or isinstance(payload, list):
                pass
            flat = json.dumps(payload, ensure_ascii=False)
            return f"{tool}: {flat[:300]}"
        if isinstance(payload, list):
            return f"{tool}: {json.dumps(payload, ensure_ascii=False)[:300]}"
        return f"{tool}: {str(payload)[:300]}"
