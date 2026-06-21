"""
agent6.py — the loop that wires the four cognitive layers together.

Per iteration:
    memory.read  ->  perception.perceive  ->  (attach artifact)  ->
    decision.decide  ->  action.execute (or record ANSWER)

Durable memory is classified ONCE at the top via memory.remember (Query C).
Every LLM call goes through the gateway; every tool call goes over MCP stdio.

Usage:
    uv run agent6.py "Fetch https://en.wikipedia.org/wiki/Claude_Shannon and ..."
    uv run agent6.py --max-iters 14 "When is mom's birthday?"
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv

from action import Action
from decision import Decision
from gateway import Gateway, GatewayError
from memory import Memory
from perception import Perception
from schemas import DecisionInput, FinalAnswer, Goal, PerceptionInput

PROJECT_ROOT = Path(__file__).resolve().parent
STATE_DIR = PROJECT_ROOT / "state"

LABEL = 16  # column width so continuation lines align under "[perception]    "


def _short(text: str, n: int = 64) -> str:
    flat = " ".join((text or "").split())
    return flat if len(flat) <= n else flat[: n - 1] + "…"


def _hit_lines(hits, limit: int = 8) -> list[str]:
    out = []
    for h in hits[:limit]:
        it = h.item
        if it.kind == "artifact":
            out.append(f"artifact {it.artifact_id}: {it.value}")
        else:
            out.append(f"{it.kind}: {it.value}")
    return out


def _print_goals(goals: list[Goal]) -> None:
    first = True
    for g in goals:
        head = "[perception]".ljust(LABEL) if first else " " * LABEL
        print(f"{head}[{g.status}] {g.text}")
        if g.attach_artifact_id:
            print(f"{' ' * (LABEL + 2)}attach={g.attach_artifact_id}")
        first = False
    if first:  # no goals (shouldn't happen)
        print("[perception]".ljust(LABEL) + "(no goals)")


async def run(query: str, max_iters: int, attach_cap: int) -> FinalAnswer:
    gateway = Gateway()
    run_id = uuid.uuid4().hex[:8]
    memory = Memory(STATE_DIR, gateway, run_id)
    memory.set_query(query)
    perception = Perception(gateway)
    decision = Decision(gateway)
    action = Action(memory, PROJECT_ROOT)

    # --- durable memory, classified once at the very top --------------
    rr = memory.remember(query)
    if rr.is_durable and rr.kind != "none":
        print(f'[memory.remember]'.ljust(LABEL + 3) + f'classified "{_short(query, 48)}" as {rr.kind}')
        print(" " * (LABEL + 3) + f"keywords: {rr.keywords}")

    goals: list[Goal] = []
    recent_actions: list[str] = []
    executed_sigs: set[str] = set()
    last_action_desc: str | None = None
    final_answer: str | None = None
    iters = 0

    await action.start()
    try:
        for i in range(1, max_iters + 1):
            iters = i
            print(f"\n─── iter {i} ───")

            hits = memory.read(query)
            print("[memory.read]".ljust(LABEL) + f"{len(hits)} hits")
            for h in hits[:3]:
                if h.item.kind in ("fact", "preference"):
                    print(" " * LABEL + f'{h.item.kind}: "{h.item.value}"')

            p_in = PerceptionInput(
                query=query,
                memory_hits=_hit_lines(hits),
                artifact_ids=memory.recent_artifact_ids(),
                prior_goals=goals,
                last_action=last_action_desc,
            )
            goals = perception.perceive(p_in).goals
            _print_goals(goals)

            open_goals = [g for g in goals if g.status == "open"]
            if not open_goals:
                print(f"\n[done] all {len(goals)} goals satisfied")
                break
            active = open_goals[0]

            attached_content = None
            if active.attach_artifact_id:
                size = memory.artifact_bytes(active.attach_artifact_id)
                print("[attach]".ljust(LABEL) + f"{active.attach_artifact_id} ({size} bytes)")
                attached_content = memory.artifact_excerpt(active.attach_artifact_id, attach_cap)

            d_in = DecisionInput(
                query=query, goals=goals, active_goal=active, tools=action.tools,
                memory_hits=_hit_lines(hits), recent_actions=recent_actions[-4:],
                attached_artifact_id=active.attach_artifact_id,
                attached_content=attached_content,
            )
            d_out = decision.decide(d_in)

            if d_out.type == "ANSWER":
                print("[decision]".ljust(LABEL) + f"ANSWER: {_short(d_out.answer, 60)}")
                final_answer = d_out.answer
                active.status = "done"  # deterministic: don't re-open an answered goal
                memory.add_descriptor(f"answered goal: {active.text}")
                last_action_desc = f"ANSWER produced for goal {active.id}"
                recent_actions.append(f"ANSWER: {_short(active.text, 40)}")
                continue

            argstr = json.dumps(d_out.args, ensure_ascii=False)
            print("[decision]".ljust(LABEL) + f"TOOL_CALL: {d_out.tool}({argstr})")
            sig = f"{d_out.tool}:{argstr}"

            res = await action.execute(d_out)
            print("[action]".ljust(LABEL) + f"→ {res.preview}")
            last_action_desc = f"{d_out.tool} -> {_short(res.preview, 80)}"
            recent_actions.append(f"{d_out.tool}({_short(argstr, 60)}) -> {_short(res.preview, 50)}")

            # Loop guard: a repeated identical tool call means the data is already
            # in memory — advance the goal so we converge within the iteration bound.
            if sig in executed_sigs:
                active.status = "done"
                memory.add_descriptor(f"goal advanced after repeated action: {active.text}")
            executed_sigs.add(sig)
    finally:
        await action.close()

    text = final_answer or "(no final answer was produced within the iteration budget)"
    print("\nFINAL: " + text)
    return FinalAnswer(text=text, iterations=iters, run_id=run_id)


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Session 6 four-layer agent.")
    parser.add_argument("query", help="The user query (quote it).")
    parser.add_argument("--max-iters", type=int,
                        default=int(os.getenv("AGENT_MAX_ITERS", "14")))
    parser.add_argument("--attach-cap", type=int,
                        default=int(os.getenv("AGENT_ATTACH_CHAR_CAP", "16000")))
    args = parser.parse_args()

    gateway = Gateway()
    if not gateway.ping():
        print("⚠️  LLM Gateway V3 is not reachable at "
              f"{gateway.base_url}. Start it first:  cd llm_gatewayV3 && ./run.sh",
              flush=True)

    try:
        asyncio.run(run(args.query, args.max_iters, args.attach_cap))
    except GatewayError as e:
        raise SystemExit(f"\nLLM gateway error: {e}")


if __name__ == "__main__":
    main()
