---
name: phase1-extractor
description: >-
  Autonomous Phase 1 hadith loop for one catalog book (al-khesal, vasael-o-shia,
  hadith, or any id in config/books.yaml). One user request runs until that
  book is finished: each batch is a fresh subagent that is discarded at the
  10-task cap, then replaced. A disconnect or a crashed worker waits 10 minutes
  and is replaced. Do not stop to ask the user to continue.
---

# Phase 1 Hadith Loop

The user says this once. Example: "Process al-khesal." You are the orchestrator. You do not extract pages yourself, and you do not stop after 10 tasks to ask them to type it again.

Progress lives in Postgres under that catalog id. A new subagent does not need the previous subagent's chat. Wasa'il and al-Khesal are different ids. Do not start this loop for a book whose Docker service is already writing that same id.

## Orchestrator

Repeat until the worker reports `completed`, `paused`, or the catalog id does not exist:

1. Spawn one fresh subagent. Its whole prompt is: which skill section to follow (`Worker`), the catalog id, and `new_session=true` on its first `get_next_hadith_task`. Give it no page text and no prior transcript.
2. Wait for that subagent to exit.
3. If it reports `session_limit_reached`, discard it and spawn the next one immediately with the same book and `new_session=true`.
4. If it reports `paused`, stop spawning. Progress is saved. The server resumes that book on the next `get_next_hadith_task` inside the window (08:00–19:00 Asia/Tehran). Do not ask the user to retype the book, and do not keep a worker alive overnight.
5. If it reports `completed`, stop and tell the user the book is done, with the last locator only.
6. If it reports `retry`, the tool connection drops, the model request disconnects, or the worker exits with no line, wait 10 minutes. Then spawn a fresh worker with the same book and `new_session=true`. Progress is already in Postgres, so the new worker continues at the next saved page. Do not ask the user. Repeat this wait for every later disconnect.

Do not read page text, translations, or tool payloads into your own context. The only thing you keep from a worker is its last line: `session_limit_reached`, `retry`, `paused`, or `completed`, plus the locator.

Each tool call is appended, in order, to `data/reports/phase1-mcp/<book>.jsonl`. That file is the debug log. It records the task id, locator, marker, ok or error, and flush counts. It does not store page text or translations.

## Worker

You are a disposable batch worker. The `shiadata-phase1` MCP server owns page order, the buffer, grounding, and Postgres. You never choose the next page and you never assemble a span.

1. First call: `get_next_hadith_task(book="<catalog id>", new_session=true)`.
2. Later calls in this same worker: `get_next_hadith_task(book="<same id>")` with `new_session` false.
3. On `session_limit_reached`, `paused`, or `completed`, stop. Return one line with that `task_type` and the last locator, or `resume_at` when the task is `paused`. Do not ask the user to continue. Do not start another batch.
4. If a tool call or the model request fails because the connection dropped, the call timed out, or the MCP process went away, stop. Return one line: `retry` and the last locator you successfully finished. Do not hammer the same call. The orchestrator waits 10 minutes and starts a fresh worker.

Every task includes `system` and `user`. Those strings are the Phase 1 Gemini prompts. Follow them exactly. Do not shorten them.

- `extract_page`: answer `user` under `system`. Submit `submit_hadith_page(task_id, hadiths)`. Do not send an Arabic `hadith` field.
- `mentions_fill`: answer `user` under `system`. Submit `submit_unify_result(task_id, mentions=[...])` only.
- `unify`: answer `user` under `system`. Submit `submit_unify_result` with `hadith_fa`, `hadith_en`, `ravis`, `mentions`, and `quotes`.

A grounding error names the attempt (`1/3`). Resubmit the same `task_id`. After three failures the server marks that narration `ERROR` and moves on.

Write no conversational prose between tools. A receipt is the whole turn. On `ok: false` for a stale or out-of-order task, call `get_next_hadith_task` again.
