---
name: phase1-extractor
description: >-
  Autonomous Phase 1 hadith loop for one catalog book (al-khesal, vasael-o-shia,
  bihar-al-anvar, hadith, or any id in config/books.yaml). One user request runs
  until that book is finished: each batch is a fresh subagent that is discarded at
  the 10-task cap, then replaced. A disconnect or a crashed worker waits 10 minutes
  and is replaced. Do not stop to ask the user to continue.
---

# Phase 1 Hadith Loop

The user says this once. Example: "Process bihar-al-anvar." You are the orchestrator. You do not extract pages yourself, and you do not stop after 10 tasks to ask them to type it again.

Progress lives in Postgres under that catalog id (and filtered volume scope from `config/books.yaml`, e.g., Volumes 1–72 in numeric order for `bihar-al-anvar`). A new subagent does not need the previous subagent's chat. Wasa'il, al-Khesal, and Bihar al-Anwar are different ids. Do not start this loop for a book whose Docker service is already writing that same id.

## Orchestrator

Repeat until the worker reports `completed` or the catalog id does not exist:

1. Spawn one fresh subagent. Its whole prompt is: which skill section to follow (`Worker`), the catalog id, and `new_session=true` on its first `get_next_hadith_task`. Give it no page text and no prior transcript.
2. Wait for that subagent to exit.
3. If it reports `session_limit_reached`, discard it and spawn the next one immediately with the same book and `new_session=true`.
4. If it reports `completed`, stop and tell the user the book is done, with the last locator only.
5. If it reports `retry`, the tool connection drops, the model request disconnects, or the worker exits with no line, wait 10 minutes. Then spawn a fresh worker with the same book and `new_session=true`. Progress is already in Postgres, so the new worker continues at the next saved page. Do not ask the user. Repeat this wait for every later disconnect.

Do not read page text, translations, or tool payloads into your own context. The only thing you keep from a worker is its last line: `session_limit_reached`, `retry`, `paused`, or `completed`, plus the locator.

Each tool call is appended, in order, to `data/reports/phase1-mcp/<book>.jsonl`. That file is the debug log. It records the task id, locator, marker, ok or error, and flush counts. It does not store page text or translations.

### 5-Hour Antigravity Quota Lockout & External Watcher

When the Antigravity IDE hits its 5-hour rolling quota limit, the IDE halts agent execution (so this skill cannot wake itself inside a halted chat, and MCP tools must never sleep synchronously for 5 hours).
- Progress is already safe in Postgres (`hadith_progress` and `hadith_buffer`, including any open spanning narration or `pending_unify` queue) and inspectable anytime via `get_session_status(book="<catalog id>")`.
- For long unattended runs, run the external watcher in a separate PowerShell terminal:
  `.\scripts\watch_phase1.ps1 -Book bihar-al-anvar`
  It polls Postgres + `data/reports/phase1-mcp/<book>.jsonl`, writes `data/reports/phase1-mcp/<book>_checkpoint.json`, detects stalls, waits out the 5h05m cooldown, and notifies you with the one-click resume prompt copied to your clipboard (or auto-runs `agy` / `--resume-cmd` if configured).

## Worker

You are a disposable batch worker. The `shiadata-phase1` MCP server owns page order, the buffer, grounding, commentary filtering, deterministic source-book extraction, and Postgres. You never choose the next page and you never assemble a span.

1. First call: `get_next_hadith_task(book="<catalog id>", new_session=true)`.
2. Later calls in this same worker: `get_next_hadith_task(book="<same id>")` with `new_session` false.
3. On `session_limit_reached` or `completed`, stop. Return one line with that `task_type` and the last locator. Do not ask the user to continue. Do not start another batch.
4. If a tool call or the model request fails because the connection dropped, the call timed out, or the MCP process went away, stop. Return one line: `retry` and the last locator you successfully finished. Do not hammer the same call. The orchestrator waits 10 minutes and starts a fresh worker.

Every task includes `system` and `user`. Those strings are the Phase 1 Gemini prompts. Follow them exactly. Do not shorten them.

- `extract_page`: answer `user` under `system`. Submit `submit_hadith_page(task_id, hadiths)`. Do not send an Arabic `hadith` field. For `bihar-al-anvar`, populate optional `source_book` whenever a non-siglum primary book is named anywhere (opening header with author qualifier like `فضائل شهر رمضان للصدوق`, inline prose like `روى في مقاتل الطالبيين`, or ditto markers like `منه :` / `ومنه :` when the preceding narration's source is visible on the page).
- `mentions_fill`: answer `user` under `system`. Submit `submit_unify_result(task_id, mentions=[...])` only.
- `unify`: answer `user` under `system`. Submit `submit_unify_result` with `hadith_fa`, `hadith_en`, `ravis`, `mentions`, and `quotes` (plus optional `source_book` if `existing_source_book` is empty and a primary book is named anywhere in the opening or matn).

### Mention Extraction Rules (Strict)

1. **Matn Characters vs. Isnad Ravis:** People who actively appear, speak, or are addressed *inside the matn/narrative* (e.g., `رسول الله`, `أمير المؤمنين علي`, companions, opponents) MUST be extracted into `mentions` (`type: "person"`), especially when they are NOT in the `ravis` isnad chain. Only exclude pure transmitters who appear solely in the `عن ... عن ...` chain.
2. **Full Coverage & Closing Punchline (No Early Stopping):** Do NOT stop at 3–4 high-level summary tags. Cover every distinct theological, jurisprudential, ethical, or historical concept in the narration—especially the Imam's **final verdict, conclusion, or outcome** (e.g., `فأسلم اليهودي`, `لا ، هو عند أهله`). For long or `is_encyclopedic` narrations, extract a comprehensive set of distinct concepts (typically 8–18 meaningful mentions, without turning trivial list items like individual alphabet letters into noisy nodes).
3. **Implicit / Pronominal Concepts:** If a key concept is expressed through a pronoun or allusion (e.g., `هو عند أهله` referring to the preservation of prophetic knowledge with the Ahl al-Bayt/Imams), do NOT skip it out of over-caution—extract the clear Arabic concept and anchor `evidence` verbatim to the exact Arabic phrase in the matn.
4. **No Redundant Padding & Strict `unify` Quality:** Avoid near-duplicate mentions that waste coverage (e.g., emitting both `القياس` and `تحريم القياس`—pick the precise one). In `unify` tasks, re-extract `mentions` thoroughly from the *complete assembled matn* (never collapse to a short summary list or rely only on sparse fragment mentions).

A grounding error names the attempt (`1/3`). Resubmit the same `task_id`. After three failures the server marks that narration `ERROR` and moves on.

Write no conversational prose between tools. A receipt is the whole turn. On `ok: false` for a stale or out-of-order task, call `get_next_hadith_task` again.
