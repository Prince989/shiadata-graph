# Workspace Rules: shiadata-graph

## 1. Classical Corpus & Arabic Text Preservation
- Never alter raw Arabic vocalization or text banners in `data/raw_epubs/`.
- Verbatim evidence spans in `mentions` must match the matn text character-for-character (ignoring whitespace and vowel diacritics).
- Narrators in isnad chains (`ravis`) must never be extracted as topic or concept mentions.

## 2. Phase 1 Cognitive Worker Rules
- Pass the catalog id the user named (`al-khesal`, `vasael-o-shia`, `hadith`, or another id in `config/books.yaml`) as `book` on every Phase 1 tool call. Do not assume Wasa'il.
- When processing Phase 1 tasks via the `shiadata-phase1` MCP server:
  - Do not echo back full Arabic or English texts into conversation turns to keep context fast and cheap.
  - The orchestrator runs until the book is done or the server returns `paused`. A worker stops at `session_limit_reached`; the orchestrator discards that worker and starts another with `new_session=true`. A disconnect, timeout, or crashed worker returns `retry`; the orchestrator waits 10 minutes and starts a fresh worker. Outside 08:00–19:00 Asia/Tehran the server returns `paused` and the orchestrator stops spawning. Do not ask the user to re-invoke the skill.
  - In `submit_hadith_page`, do not supply the `hadith` text (it is sliced server-side).

## 3. Database & State Safety
- Never drop SQLite or PostgreSQL tables or delete `data/output/phase1/` files without explicit confirmation from the user.
- Always preserve `hadith_buffer` during intermediate process terminations.
