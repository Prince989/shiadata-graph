# Architecture Handoff: Phase 1 MCP Worker (v1.2)

**Project:** `shiadata-graph`  
**Server:** `src/mcp/hadith_phase1_server.py`  
**Skill:** `.agents/skills/phase1-extractor/SKILL.md`

Phase 1 hadith ingestion for any id in `config/books.yaml` is driven by an IDE agent. The MCP process calls `consume_page`, `needs_enrichment`, `ground_mentions`, and `persist_complete_hadith`. It does not call Gemini.

`book` selects the catalog id in `config/books.yaml`. `al-khesal` and `vasael-o-shia` are different rows. A Docker loop may keep running for one book while this server works on another. Do not run two writers on the same id.

Omit `book` and the server uses the `PHASE1_BOOK` environment variable (default `vasael-o-shia`). Set that in the MCP server entry when a chat should stay on one book without repeating the id. The skill still passes the id the user names, and that value wins.

## Postgres

`run_stdio_server` loads `DATABASE_URL` through `_settings_database_url()` (environment, then `.env`) and exits unless the URL starts with `postgres`. Tests inject a `StateManager` and do not open a database.

`docker-compose.yml` publishes `5432:5432`. The IDE on the host uses `localhost`, not the Compose hostname `postgres`.

```json
{
  "mcpServers": {
    "shiadata-phase1": {
      "command": "C:\\sd\\shiadata-graph\\.venv\\Scripts\\python.exe",
      "args": ["-m", "src.mcp.hadith_phase1_server"],
      "cwd": "C:\\sd\\shiadata-graph",
      "env": {
        "DATABASE_URL": "postgresql://shiadata:YOUR_POSTGRES_PASSWORD@localhost:5432/shiadata",
        "PHASE1_BOOK": "al-khesal"
      }
    }
  }
}
```

`YOUR_POSTGRES_PASSWORD` is `POSTGRES_PASSWORD` from `.env`. The Compose default is `shiadata` when that variable is unset.

## Task loop

`get_next_hadith_task(book, session_id, new_session, max_tasks_per_session)`:

1. `new_session=true` or a changed `session_id` resets the in-memory counter. The counter is not in Postgres. The first call of each chat must reset it.
2. At 10 completed submits, the tool returns `session_limit_reached` and does not read the book.
3. If `pending_unify` is non-empty, that narration is next. An encyclopedic row (`looks_encyclopedic` on the matn, not the model's flag) with fill still open returns `mentions_fill`. Otherwise `unify`.
4. Otherwise the next prepared unit after `hadith_progress`. `parse_file` then `prepare_units` supply the text: no banner, no Folklib footnotes. `should_skip` pages advance progress and are not tasks.
5. When the file's units are exhausted and `hadith_buffer.open` is still set, the server assembles it, appends `pending_unify`, clears `open`, writes the buffer, and returns that unify or mentions_fill. The next volume is not entered while that narration is open.

`submit_hadith_page` rejects any locator other than that next unit, and rejects a page while `pending_unify` is non-empty. Items are `HadithPageItem` (`marker`, `mentions`, `ravis`, `quotes`, `hadith_fa`, `hadith_en`). There is no `hadith` field. `consume_page` already grounds mentions inside `assemble`; the server does not ground them again. Rows that `needs_enrichment` accepts go to `pending_unify`. The rest are remapped and persisted.

Write order: `set_hadith_buffer` (including `applied_locator` and `last_receipt`), then `set_hadith_progress`. A retry of that same locator after a crash between the two writes returns `last_receipt` and sets progress. It does not call `consume_page` again.

## Unify and encyclopedic fill

`ground_mentions` is called only on mentions the agent just submitted:

```python
kept, dropped = ground_mentions(mentions, matn, ravis=ravis, quotes=quotes)
```

`mentions_fill` is one fragment per task (`arabic_pages`, otherwise 6000-character slices). The agent returns up to 12 new mentions. The server merges the ones that ground into the pending row and does not flush. Caps match `llm_processor`: 8 rounds per fragment, 20 calls, 160 mentions, stop a fragment after two rounds that add nothing. Fewer than 12 grounded mentions does not finish the fill while those caps are still open. Two mentions is not a finished inventory.

The following `unify` task requires `hadith_fa`, `hadith_en`, and optional `ravis` / `quotes`. Submitted mentions are merged. An encyclopedic list already on the row is not replaced. A narration that still has zero topics after grounding increments `unify_attempts` on the buffer row. Under 3, the tool returns the error and leaves the queue. At 3, the row is persisted as `ChunkStatus.ERROR` and popped. The receipt is stored on the buffer, so a retry after restart does not pop the next narration.

`MCP_JITTER_MIN_SEC` and `MCP_JITTER_MAX_SEC` default to `0`.

## Receipts

Tools do not echo matn or translations.

```json
{"ok": true, "flushed_count": 1, "pending_unify": 0, "session_remaining": 8}
```

A fill receipt adds `mention_count`. A grounding miss looks like:

```json
{"ok": false, "error": "Grounding failed: 0 mentions had verbatim evidence in the matn (attempt 1/3)."}
```
