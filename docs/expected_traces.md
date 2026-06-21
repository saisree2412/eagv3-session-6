# Expected trace shapes (from the assignment)

These are the **target** traces and iteration counts. Your captured runs should
match this shape (exact wording from the LLM will vary; statuses, attach handles,
and iteration counts are what matter). Pass ceiling = 2× the expected count.

---

## Query A — Shannon Wikipedia (artifact attach). Expected: 3 iters

```
─── iter 1 ───
[memory.read]   1 hits
[perception]    [open] Fetch the Wikipedia page for Claude Shannon
                [open] Extract birth date, death date, and three contributions
[decision]      TOOL_CALL: fetch_url({"url": "https://en.wikipedia.org/wiki/Claude_Shannon"})
[action]        → [artifact art:09ff0a67fe264eb9, 263065 bytes] preview: ...

─── iter 2 ───
[memory.read]   2 hits
[perception]    [done] Fetch the Wikipedia page for Claude Shannon
                [open] Extract birth date, death date, and three contributions
                  attach=art:09ff0a67fe264eb9
[attach]        art:09ff0a67fe264eb9 (263065 bytes)
[decision]      ANSWER: Claude Shannon (1916-2001) was an American mathematician...

─── iter 3 ───
[perception]    [done] Fetch the Wikipedia page for Claude Shannon
                [done] Extract birth date, death date, and three contributions

[done] all 2 goals satisfied

FINAL: Birth date: April 30, 1916. Death date: February 24, 2001.
       Three key contributions: (1) A Mathematical Theory of Communication (1948);
       (2) the bit as the unit of information and the concept of entropy;
       (3) the Shannon limit for noisy channels.
```

The central property: in iter 2 Perception sees the artifact handle in the memory
hits and sets `attach_artifact_id` on goal 2; the loop loads the bytes and Decision
answers in one call without re-fetching.

---

## Query B — Tokyo activities + Saturday weather. Expected: ~6 iters

Three goals: search activities, fetch Saturday's weather, choose the best fit given
the weather. The weather fact recorded by Action in iter 2 is read by Decision in
the choice step via the keyword search at the top of each iteration.

```
[perception]    [open] Find 3 family-friendly things to do in Tokyo
                [open] Check Saturday's weather in Tokyo
                [open] Choose the most appropriate activity given the weather
... web_search -> fetch_url(weather) -> ANSWER (indoor option given patchy rain) ...
[done] all 3 goals satisfied
```

---

## Query C — Mom's birthday (durable memory). Expected: 4 iters (run 1), 2 iters (run 2)

```
[memory.remember]  classified "Mom's birthday is 15 May 2026" as fact
                   keywords: ["mom", "birthday", "may", "2026"]
... create_file reminders (1 May 2026 and 15 May 2026) ...
FINAL: Reminders created. Mom's birthday on 15 May 2026 is recorded.
```

Run 2 (same `state/`):

```
[memory.read]   1 hits
                fact: "Mom's birthday is on 15 May 2026"
[perception]    [open] Answer when mom's birthday is
[decision]      ANSWER: Mom's birthday is on 15 May 2026.
[done] all 1 goals satisfied
```

The fact crosses the run boundary via the persistent `state/memory.json`.

---

## Query D — Asyncio research (multi-source synthesis). Expected: 5–7 iters

`web_search` → fetch top 3 results (three artifacts) → Perception attaches the
synthesis-relevant artifact (force-attach safety net fires on the synthesis goal)
→ Decision returns a consolidated numbered list of the advice the sources agree on.
