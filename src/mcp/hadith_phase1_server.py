"""Stdio MCP server for Phase 1 hadith ingestion.

The agent fills HadithPageItem / unify fields. This process owns
consume_page, hadith_buffer, hadith_progress, and grounding. It never calls
an LLM API.
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from config.paths import OUTPUT_DIR
from config.settings import get_settings
from src.extractors.chunkers import split_page_structure_ex, strip_folklib_footnotes
from src.mcp.job_log import JOB_LOG_DIR, _safe_book, record_job
from src.models import HadithPageItem, Mention, QuotedSpan
from src.pipelines.catalog import resolve_book
from src.pipelines.grounding import ground_mentions
from src.pipelines.hadith_accumulator import OpenHadith, consume_page
from src.pipelines.llm_processor import (
    UNIFY_AR_HEAD,
    UNIFY_BODY_BUDGET,
    _ENCYCLOPEDIC_STREAK,
    _EXHAUSTIVE_MAX_CALLS,
    _EXHAUSTIVE_MAX_MENTIONS,
    _EXHAUSTIVE_MAX_ROUNDS,
    _matn_chunks_for_exhaustive,
    _merge_mentions,
    hadith_system_extra,
    looks_encyclopedic,
    needs_enrichment,
    persist_complete_hadith,
    should_skip,
)
from src.pipelines.prompts import hadith_prompt, mentions_fill_prompt, unify_prompt
from src.pipelines.ontology import remap_hadith_payload
from src.pipelines.runner import _split_resume_buffer, parse_file, prepare_units
from src.state_manager import ChunkStatus, StateManager, _settings_database_url

logger = logging.getLogger("hadith_phase1_mcp")


def default_book() -> str:
    """Catalog id used when a tool call omits `book`. Set PHASE1_BOOK to pin it."""
    return os.getenv("PHASE1_BOOK", "vasael-o-shia").strip() or "vasael-o-shia"


def _named_book(value: str | None) -> str:
    named = str(value or "").strip()
    return named or default_book()


def _window_zone() -> timezone | ZoneInfo:
    name = os.getenv("PHASE1_WINDOW_TZ", "Asia/Tehran").strip() or "Asia/Tehran"
    try:
        return ZoneInfo(name)
    except Exception:
        return timezone(timedelta(hours=3, minutes=30))


def run_window_status(now: datetime | None = None) -> dict[str, Any] | None:
    """Pause payload outside the local run window, otherwise None.

    Default window is 08:00–19:00 Asia/Tehran. Set PHASE1_WINDOW=off to disable.
    Hours are PHASE1_WINDOW_START and PHASE1_WINDOW_END, end exclusive.
    """
    flag = os.getenv("PHASE1_WINDOW", "on").strip().lower()
    if flag in {"0", "off", "false", "no"}:
        return None
    start_h = int(os.getenv("PHASE1_WINDOW_START", "8"))
    end_h = int(os.getenv("PHASE1_WINDOW_END", "19"))
    if start_h == end_h:
        return None
    zone = _window_zone()
    current = now.astimezone(zone) if now is not None else datetime.now(zone)
    if current.tzinfo is None:
        current = current.replace(tzinfo=zone)
    hour = current.hour
    if start_h < end_h:
        inside = start_h <= hour < end_h
    else:
        inside = hour >= start_h or hour < end_h
    if inside:
        return None
    resume = current.replace(hour=start_h, minute=0, second=0, microsecond=0)
    if current >= resume:
        resume = resume + timedelta(days=1)
    tz_name = os.getenv("PHASE1_WINDOW_TZ", "Asia/Tehran").strip() or "Asia/Tehran"
    window = f"{start_h:02d}:00-{end_h:02d}:00"
    return {
        "task_type": "paused",
        "ok": True,
        "resume_at": resume.isoformat(),
        "window": window,
        "timezone": tz_name,
        "message": (
            f"Outside the run window {window} {tz_name}. Progress is saved. "
            f"Resume at {resume.isoformat()}. Do not spawn another worker before then. "
            "Do not ask the user."
        ),
    }


def _gemini_page(
    locator: str,
    text: str,
    *,
    split_commentary: bool = False,
    extract_source_book: bool = False,
) -> dict[str, str]:
    """Same system and user strings as extract_hadith_page."""
    page = strip_folklib_footnotes(text)
    return {
        "system": hadith_prompt(
            hadith_system_extra(
                page,
                split_commentary=split_commentary,
                extract_source_book=extract_source_book,
            )
        ),
        "user": f"Locator: {locator}\n\nText:\n{page}",
    }


def _gemini_unify(rec: dict, *, extract_source_book: bool = False) -> dict[str, str]:
    """Same system and user strings as the soft unify call."""
    arabic = strip_folklib_footnotes(str(rec.get("hadith") or ""))
    head = arabic[:UNIFY_AR_HEAD]
    body = arabic if len(arabic) <= UNIFY_BODY_BUDGET else arabic[:UNIFY_BODY_BUDGET]
    topics = len(rec.get("mentions") or []) + len(rec.get("semantic_nodes") or [])
    need_source_book = extract_source_book and not str(rec.get("source_book") or "").strip()
    is_exhaustive = bool(rec.get("is_encyclopedic") or looks_encyclopedic(rec))
    system = unify_prompt(
        require_topics=topics < 1,
        is_exhaustive=is_exhaustive,
        extract_source_book=need_source_book,
    )
    return {
        "system": system,
        "user": (
            f"Isnad / opening:\n{head}\n\nMatn:\n{body}\n\n"
            "Re-extract `mentions` thoroughly from the complete assembled matn: "
            "include active matn characters (`type: person`), core concepts, "
            "pronominal/implicit concepts, and the closing verdict/outcome; "
            "avoid near-duplicate padding and trivial tokens."
        ),
    }


def _gemini_fill(rec: dict, text: str, known: list[str], frag: int, chunks: int, round_n: int) -> dict[str, str]:
    """Same system and user strings as exhaustive MentionsFill."""
    known_preview = ", ".join(known[-40:]) if known else "(none yet)"
    return {
        "system": mentions_fill_prompt(is_exhaustive=True),
        "user": (
            f"Arabic hadith fragment {frag + 1}/{chunks}, "
            f"extraction round {round_n}.\n"
            f"Already extracted (do NOT repeat these texts): {known_preview}\n\n"
            f"{text}\n\n"
            "Return the NEXT batch of distinct meaningful mentions still missing "
            "from the list above (including active matn characters, pronominal/implicit "
            "concepts, and any closing verdict/outcome in this fragment; skip trivial "
            "list tokens like individual alphabet letters and avoid near-duplicate padding). "
            "Prefer up to 12 new mentions this round."
        ),
    }

_FILL_BATCH = 12
_TOPIC_ATTEMPTS = 3


def _validate_ravis_and_quotes(
    ravis: Any, quotes: Any
) -> tuple[list[str], list[dict[str, Any]] | None]:
    """Validate ravis (non-empty strings) and quotes ({text, kind} dicts)."""
    clean_ravis: list[str] = []
    if ravis is not None:
        if not isinstance(ravis, list):
            raise ValueError("`ravis` must be a list of strings.")
        for idx, item in enumerate(ravis):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"`ravis[{idx}]` must be a non-empty string, got {type(item).__name__}."
                )
            clean_ravis.append(item)

    clean_quotes: list[dict[str, Any]] | None = None
    if quotes is not None:
        if not isinstance(quotes, list):
            raise ValueError("`quotes` must be a list of {text, kind} objects.")
        clean_quotes = []
        for idx, q in enumerate(quotes):
            if not isinstance(q, dict):
                raise ValueError(
                    f"`quotes[{idx}]` must be a {{text, kind}} object, got {type(q).__name__}."
                )
            if "text" not in q or "kind" not in q:
                raise ValueError(
                    f"`quotes[{idx}]` must include both `text` and `kind` keys."
                )
            if not isinstance(q["text"], str) or not q["text"].strip():
                raise ValueError(f"`quotes[{idx}].text` must be a non-empty string.")
            clean_quotes.append(QuotedSpan(**q).model_dump())
    return clean_ravis, clean_quotes


def require_postgres_url() -> str:
    """Refuse SQLite and an empty URL. The host IDE must share Docker's Postgres."""
    url = _settings_database_url().strip()
    if not url.lower().startswith("postgres"):
        raise SystemExit(
            "shiadata-phase1 requires DATABASE_URL to be a Postgres URL "
            "(postgresql://...). SQLite and an empty URL are refused."
        )
    return url


class HadithPhase1MCPServer:
    """Phase 1 task loop. Inject `state` in tests; the stdio entry opens Postgres."""

    def __init__(self, state: StateManager | None = None) -> None:
        self.settings = get_settings()
        if state is None:
            self.state = StateManager(database_url=require_postgres_url())
        else:
            self.state = state
        self.output_dir = OUTPUT_DIR / "phase1"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._current_session_id: str | None = None
        self._session_task_count: int = 0
        self._prepared_units_cache: dict[str, list[Any]] = {}
        self.jitter_min = float(os.getenv("MCP_JITTER_MIN_SEC", "0.0"))
        self.jitter_max = float(os.getenv("MCP_JITTER_MAX_SEC", "0.0"))

    def _apply_jitter(self) -> None:
        if self.jitter_max > 0.0 and self.jitter_max >= self.jitter_min:
            time.sleep(random.uniform(self.jitter_min, self.jitter_max))

    def _remaining(self, max_tasks: int) -> int:
        return max(0, max_tasks - self._session_task_count)

    def _note_session(
        self, session_id: str | None, new_session: bool
    ) -> None:
        if new_session or (
            session_id is not None and session_id != self._current_session_id
        ):
            self._session_task_count = 0
            self._current_session_id = session_id

    def _get_prepared_units(
        self, pipeline: str, path: Path, *, split_commentary: bool = False
    ) -> list[Any]:
        key = f"{path.resolve()}|sc={int(split_commentary)}"
        if key not in self._prepared_units_cache:
            self._prepared_units_cache[key] = prepare_units(
                pipeline,
                parse_file(path),
                self.settings,
                split_commentary=split_commentary,
            )
        return self._prepared_units_cache[key]

    def _prepared_units_for(self, spec: Any, path: Path) -> list[Any]:
        split_commentary = bool(getattr(spec, "split_commentary_blocks", False))
        if not split_commentary:
            return self._get_prepared_units(spec.pipeline, path)
        try:
            return self._get_prepared_units(
                spec.pipeline, path, split_commentary=True
            )
        except TypeError:
            return self._get_prepared_units(spec.pipeline, path)

    def _resolve_source_path(self, book_id: str, source_name: str) -> str:
        spec = resolve_book(book_id, self.settings.raw_data_dir)
        for path in spec.files:
            if path.name == source_name or str(path) == source_name:
                return str(path)
        raise FileNotFoundError(
            f"Volume source '{source_name}' not found for book '{book_id}'"
        )

    def _load(self, book: str, source: str) -> tuple[OpenHadith | None, list[dict], dict]:
        raw = self.state.get_hadith_buffer(book, source)
        buf, pending = _split_resume_buffer(raw if isinstance(raw, dict) else None)
        meta = {
            "applied_locator": None,
            "last_receipt": None,
            "unify_attempts": {},
            "unify_receipts": {},
            "last_source": None,
        }
        if isinstance(raw, dict):
            meta["applied_locator"] = raw.get("applied_locator")
            receipt = raw.get("last_receipt")
            meta["last_receipt"] = receipt if isinstance(receipt, dict) else None
            if isinstance(raw.get("unify_attempts"), dict):
                meta["unify_attempts"] = dict(raw["unify_attempts"])
            if isinstance(raw.get("unify_receipts"), dict):
                meta["unify_receipts"] = dict(raw["unify_receipts"])
            if isinstance(raw.get("last_source"), dict):
                meta["last_source"] = dict(raw["last_source"])
        return buf, pending, meta

    def _save(
        self,
        book: str,
        source: str,
        buf: OpenHadith | None,
        pending: list[dict],
        meta: dict,
    ) -> None:
        payload: dict[str, Any] = {
            "open": buf.to_dict() if buf else None,
            "pending_unify": [row for row in pending if isinstance(row, dict)],
        }
        if meta.get("applied_locator"):
            payload["applied_locator"] = meta["applied_locator"]
        if meta.get("last_receipt"):
            payload["last_receipt"] = meta["last_receipt"]
        if meta.get("unify_attempts"):
            payload["unify_attempts"] = meta["unify_attempts"]
        if meta.get("unify_receipts"):
            payload["unify_receipts"] = meta["unify_receipts"]
        if meta.get("last_source"):
            payload["last_source"] = meta["last_source"]
        empty = (
            payload["open"] is None
            and not payload["pending_unify"]
            and "applied_locator" not in payload
            and "unify_receipts" not in payload
            and "unify_attempts" not in payload
            and "last_source" not in payload
        )
        self.state.set_hadith_buffer(book, source, None if empty else payload)

    def _start_index(self, units: list[Any], progress: str | None) -> int:
        if not progress:
            return 0
        for i, unit in enumerate(units):
            if unit.locator == progress:
                return i + 1
        return 0

    def _next_content_unit(
        self,
        book: str,
        source: str,
        units: list[Any],
        progress: str | None,
        *,
        advance_skips: bool,
    ) -> Any | None:
        for unit in units[self._start_index(units, progress) :]:
            if should_skip(unit.text, self.settings.skip_min_chars):
                if advance_skips:
                    self.state.set_hadith_progress(book, source, unit.locator)
                continue
            return unit
        return None

    def _chunks(self, rec: dict) -> list[str]:
        chunks = _matn_chunks_for_exhaustive(rec)
        if chunks:
            return chunks
        return [str(rec.get("hadith") or "")]

    def _fill_cursor(self, rec: dict) -> dict[str, int | bool]:
        raw = rec.get("fill") if isinstance(rec.get("fill"), dict) else {}
        return {
            "fragment": int(raw.get("fragment") or 0),
            "round": int(raw.get("round") or 0),
            "stagnant": int(raw.get("stagnant") or 0),
            "calls": int(raw.get("calls") or 0),
            "done": bool(raw.get("done")),
        }

    def _mention_rows(self, rec: dict) -> list[dict]:
        return [m for m in (rec.get("mentions") or []) if isinstance(m, dict)]

    def _fill_open(self, rec: dict) -> bool:
        """Encyclopedic MentionsFill is still owed.

        A list shorter than the inventory streak is not finished while calls
        remain under the runner's cap. Two mentions do not close the fill.
        """
        if not looks_encyclopedic(rec):
            return False
        cur = self._fill_cursor(rec)
        if cur["done"]:
            return False
        if cur["calls"] >= _EXHAUSTIVE_MAX_CALLS:
            return False
        if len(self._mention_rows(rec)) >= _EXHAUSTIVE_MAX_MENTIONS:
            return False
        n = len(self._chunks(rec))
        if cur["fragment"] < n and cur["round"] < _EXHAUSTIVE_MAX_ROUNDS:
            return True
        return (
            len(self._mention_rows(rec)) < _ENCYCLOPEDIC_STREAK
            and int(cur["calls"]) < _EXHAUSTIVE_MAX_CALLS
        )

    def _park_fill_cursor(self, rec: dict) -> dict[str, int | bool]:
        """Wrap to fragment 0 when the schedule ended under the density floor."""
        cur = self._fill_cursor(rec)
        n = len(self._chunks(rec))
        exhausted = cur["fragment"] >= n or cur["round"] >= _EXHAUSTIVE_MAX_ROUNDS
        short = len(self._mention_rows(rec)) < _ENCYCLOPEDIC_STREAK
        if exhausted and short and int(cur["calls"]) < _EXHAUSTIVE_MAX_CALLS:
            cur = {
                "fragment": 0,
                "round": 0,
                "stagnant": 0,
                "calls": cur["calls"],
                "done": False,
            }
            rec["fill"] = cur
        return cur

    def _fill_task_id(self, book: str, source_name: str, rec: dict) -> str:
        cur = self._fill_cursor(rec)
        marker = str(rec.get("marker") or rec.get("locator") or "")
        return (
            f"fill:{book}:{source_name}:{int(cur['fragment'])}:"
            f"{int(cur['round'])}:{marker}"
        )

    def _unify_task_id(self, book: str, source_name: str, rec: dict) -> str:
        marker = str(rec.get("marker") or rec.get("locator") or "")
        return f"unify:{book}:{source_name}:{marker}"

    def _task_for_pending(
        self,
        book: str,
        source: str,
        source_name: str,
        buf: OpenHadith | None,
        pending: list[dict],
        meta: dict,
        max_tasks: int,
        *,
        extract_source_book: bool = False,
    ) -> dict[str, Any]:
        rec = pending[0]
        if self._fill_open(rec):
            self._park_fill_cursor(rec)
            self._save(book, source, buf, pending, meta)
            cur = self._fill_cursor(rec)
            chunks = self._chunks(rec)
            frag = int(cur["fragment"])
            text = chunks[frag] if frag < len(chunks) else chunks[-1]
            known = [str(m.get("text") or "") for m in self._mention_rows(rec)]
            round_n = int(cur["round"]) + 1
            prompt = _gemini_fill(rec, text, known, frag, len(chunks), round_n)
            return {
                "task_type": "mentions_fill",
                "task_id": self._fill_task_id(book, source_name, rec),
                "locator": rec.get("locator") or "",
                "marker": rec.get("marker") or "",
                "fragment_index": frag,
                "fragment_count": len(chunks),
                "round": round_n,
                "text": text,
                "known_mentions": known,
                "mention_count": len(known),
                "max_new": _FILL_BATCH,
                "mention_minimum": _ENCYCLOPEDIC_STREAK,
                "system": prompt["system"],
                "user": prompt["user"],
                "session_remaining": self._remaining(max_tasks),
            }
        multi = rec.get("page_start") != rec.get("page_end")
        topics = len(self._mention_rows(rec)) + len(rec.get("semantic_nodes") or [])
        prompt = _gemini_unify(rec, extract_source_book=extract_source_book)
        task: dict[str, Any] = {
            "task_type": "unify",
            "task_id": self._unify_task_id(book, source_name, rec),
            "locator": rec.get("locator") or "",
            "marker": rec.get("marker") or "",
            "matn": str(rec.get("hadith") or ""),
            "system": prompt["system"],
            "user": prompt["user"],
            "existing_fa": str(rec.get("hadith_fa") or ""),
            "existing_en": str(rec.get("hadith_en") or ""),
            "existing_ravis": list(rec.get("ravis") or []),
            "existing_mentions": self._mention_rows(rec),
            "existing_quotes": list(rec.get("quotes") or []),
            "need_topics": topics < 1,
            "is_encyclopedic": bool(looks_encyclopedic(rec)),
            "reason": "multi_page_assembled" if multi else "quality_enrichment",
            "session_remaining": self._remaining(max_tasks),
        }
        if extract_source_book:
            task["existing_source_book"] = str(rec.get("source_book") or "")
        return task

    def get_next_hadith_task(
        self,
        book: str | None = None,
        session_id: str | None = None,
        new_session: bool = False,
        max_tasks_per_session: int = 10,
        _now: datetime | None = None,
    ) -> dict[str, Any]:
        paused = run_window_status(_now)
        if paused is not None:
            return paused
        book = _named_book(book)
        self._note_session(session_id, new_session)
        if self._session_task_count >= max_tasks_per_session:
            return {
                "task_type": "session_limit_reached",
                "message": (
                    f"Worker batch of {max_tasks_per_session} tasks complete. "
                    "Progress is saved. Spawn a new subagent with new_session=true "
                    "for this same book. Do not ask the user."
                ),
            }
        spec = resolve_book(book, self.settings.raw_data_dir)
        book = getattr(spec, "book_id", book)
        split_commentary = bool(getattr(spec, "split_commentary_blocks", False))
        extract_source_book = bool(getattr(spec, "extract_source_book", False))
        for path in spec.files:
            source = str(path)
            source_name = path.name
            buf, pending, meta = self._load(book, source)
            if pending:
                return self._task_for_pending(
                    book,
                    source,
                    source_name,
                    buf,
                    pending,
                    meta,
                    max_tasks_per_session,
                    extract_source_book=extract_source_book,
                )
            units = self._prepared_units_for(spec, path)
            progress = self.state.get_hadith_progress(book, source)
            nxt = self._next_content_unit(
                book, source, units, progress, advance_skips=True
            )
            if nxt is not None:
                prompt = _gemini_page(
                    nxt.locator,
                    nxt.text,
                    split_commentary=split_commentary,
                    extract_source_book=extract_source_book,
                )
                return {
                    "task_type": "extract_page",
                    "task_id": f"page:{book}:{source_name}:{nxt.locator}",
                    "locator": nxt.locator,
                    "kitab": nxt.kitab or "",
                    "bab": nxt.bab or "",
                    "text": nxt.text,
                    "system": prompt["system"],
                    "user": prompt["user"],
                    "session_remaining": self._remaining(max_tasks_per_session),
                }
            if buf is not None:
                pending.append(buf.assemble())
                buf = None
                self._save(book, source, buf, pending, meta)
                return self._task_for_pending(
                    book,
                    source,
                    source_name,
                    buf,
                    pending,
                    meta,
                    max_tasks_per_session,
                    extract_source_book=extract_source_book,
                )
        return {
            "task_type": "completed",
            "message": f"Book '{book}' has no more pending units.",
        }

    def _cached_unify(self, meta: dict, task_id: str) -> dict | None:
        receipt = meta["unify_receipts"].get(task_id)
        return receipt if isinstance(receipt, dict) else None

    def submit_hadith_page(
        self,
        task_id: str,
        hadiths: list[dict[str, Any]],
        max_tasks_per_session: int = 10,
    ) -> dict[str, Any]:
        parsed = _parse_task_id(task_id)
        if parsed is None or parsed["kind"] != "page":
            return {"ok": False, "error": f"Invalid page task_id: {task_id}"}
        book_id = parsed["book"]
        source_name = parsed["source"]
        locator = parsed["locator"]
        source = self._resolve_source_path(book_id, source_name)
        spec = resolve_book(book_id, self.settings.raw_data_dir)
        book_id = getattr(spec, "book_id", book_id)
        split_commentary = bool(getattr(spec, "split_commentary_blocks", False))
        extract_source_book = bool(getattr(spec, "extract_source_book", False))
        units = self._prepared_units_for(spec, Path(source))
        buf, pending, meta = self._load(book_id, source)

        if meta.get("applied_locator") == locator and meta.get("last_receipt"):
            progress = self.state.get_hadith_progress(book_id, source)
            if progress != locator:
                expected = self._next_content_unit(
                    book_id, source, units, progress, advance_skips=False
                )
                if expected is not None and expected.locator == locator:
                    self.state.set_hadith_progress(book_id, source, locator)
            return dict(meta["last_receipt"])

        if pending:
            return {
                "ok": False,
                "error": "A unify or mentions_fill task is waiting. Submit that before the next page.",
            }

        expected = self._next_content_unit(
            book_id, source, units, self.state.get_hadith_progress(book_id, source),
            advance_skips=False,
        )
        if expected is None or expected.locator != locator:
            waiting = expected.locator if expected is not None else "(none)"
            return {
                "ok": False,
                "error": (
                    f"Locator '{locator}' is not the next page. "
                    f"Expected '{waiting}'."
                ),
            }

        target_idx = next(i for i, unit in enumerate(units) if unit.locator == locator)
        unit = units[target_idx]
        next_text = units[target_idx + 1].text if target_idx + 1 < len(units) else None

        if not isinstance(hadiths, list):
            return {"ok": False, "error": "Validation failed: `hadiths` must be a list."}
        leading, starts, _ = split_page_structure_ex(
            strip_folklib_footnotes(unit.text),
            unit.kitab,
            unit.bab,
            split_commentary=split_commentary,
        )
        if not hadiths and (starts or (buf is not None and bool(leading))):
            return {
                "ok": False,
                "error": (
                    "Validation failed: `hadiths` cannot be empty when the page has "
                    "numbered starts or an active continuation buffer."
                ),
            }

        validated: list[dict] = []
        for item in hadiths:
            if not isinstance(item, dict):
                return {
                    "ok": False,
                    "error": f"Validation failed on hadith item: expected object, got {type(item).__name__}.",
                }
            try:
                _validate_ravis_and_quotes(item.get("ravis"), item.get("quotes"))
                validated.append(HadithPageItem(**item).model_dump())
            except Exception as exc:
                return {
                    "ok": False,
                    "error": (
                        f"Validation failed on hadith item "
                        f"'{item.get('marker', '')}': {exc}"
                    ),
                }

        ls = meta.get("last_source") if extract_source_book else None
        prev_source = (
            (
                str(ls.get("book") or ""),
                list(ls.get("books") or []),
                str(ls.get("kitab") or ""),
                str(ls.get("bab") or ""),
            )
            if isinstance(ls, dict) and ls.get("book")
            else None
        )
        complete, buf = consume_page(
            unit.locator,
            unit.text,
            validated,
            buf,
            next_text,
            unit.quran_refs,
            (unit.kitab, unit.bab),
            split_commentary=split_commentary,
            extract_source_book=extract_source_book,
            prev_source=prev_source,
        )
        if extract_source_book:
            if buf is not None and (buf.source_book or buf.source_books):
                meta["last_source"] = {
                    "book": buf.source_book or buf.source_books[0],
                    "books": list(buf.source_books or [buf.source_book]),
                    "kitab": buf.kitab,
                    "bab": buf.bab,
                }
            elif complete:
                last_rec = complete[-1]
                sb = str(last_rec.get("source_book") or "")
                sbs = list(last_rec.get("source_books") or ([sb] if sb else []))
                meta["last_source"] = (
                    {
                        "book": sb,
                        "books": sbs,
                        "kitab": str(last_rec.get("kitab") or ""),
                        "bab": str(last_rec.get("bab") or ""),
                    }
                    if sb
                    else None
                )
        flushed = 0
        for record in complete:
            # assemble() already grounded these mentions. Do not ground again.
            if needs_enrichment(record):
                pending.append(record)
            else:
                persist_complete_hadith(
                    self.state,
                    book_id=book_id,
                    source_path=source,
                    payload=remap_hadith_payload(record),
                    output_dir=self.output_dir,
                )
                flushed += 1

        self._session_task_count += 1
        receipt = {
            "ok": True,
            "flushed_count": flushed,
            "pending_unify": len(pending),
            "session_remaining": self._remaining(max_tasks_per_session),
        }
        meta["applied_locator"] = locator
        meta["last_receipt"] = receipt
        # Buffer first, progress second. A crash between them retries this locator.
        self._save(book_id, source, buf, pending, meta)
        self.state.set_hadith_progress(book_id, source, locator)
        self._apply_jitter()
        return receipt

    def _fail_topics(
        self,
        *,
        book_id: str,
        source: str,
        buf: OpenHadith | None,
        pending: list[dict],
        meta: dict,
        task_id: str,
        max_tasks: int,
    ) -> dict[str, Any]:
        attempts = int(meta["unify_attempts"].get(task_id) or 0) + 1
        meta["unify_attempts"][task_id] = attempts
        if attempts < _TOPIC_ATTEMPTS:
            self._save(book_id, source, buf, pending, meta)
            return {
                "ok": False,
                "error": (
                    "Grounding failed: 0 mentions had verbatim evidence in the matn "
                    f"(attempt {attempts}/{_TOPIC_ATTEMPTS})."
                ),
                "pending_unify": len(pending),
            }
        target = dict(pending[0])
        persist_complete_hadith(
            self.state,
            book_id=book_id,
            source_path=source,
            payload=remap_hadith_payload(target),
            output_dir=self.output_dir,
            status=ChunkStatus.ERROR,
            error="Grounding dropped all mentions after 3 attempts",
        )
        pending.pop(0)
        self._session_task_count += 1
        receipt = {
            "ok": False,
            "error": "Grounding failed 3 times; marked as ERROR and advanced.",
            "flushed_count": 0,
            "pending_unify": len(pending),
            "session_remaining": self._remaining(max_tasks),
        }
        meta["unify_receipts"][task_id] = receipt
        self._save(book_id, source, buf, pending, meta)
        return receipt

    def submit_unify_result(
        self,
        task_id: str,
        hadith_fa: str = "",
        hadith_en: str = "",
        ravis: list[str] | None = None,
        mentions: list[dict[str, Any]] | None = None,
        quotes: list[dict[str, Any]] | None = None,
        source_book: str = "",
        max_tasks_per_session: int = 10,
    ) -> dict[str, Any]:
        parsed = _parse_task_id(task_id)
        if parsed is None or parsed["kind"] not in {"unify", "fill"}:
            return {"ok": False, "error": f"Invalid unify task_id: {task_id}"}
        book_id = parsed["book"]
        source_name = parsed["source"]
        spec = resolve_book(book_id, self.settings.raw_data_dir)
        book_id = getattr(spec, "book_id", book_id)
        source = self._resolve_source_path(book_id, source_name)
        buf, pending, meta = self._load(book_id, source)
        if not pending:
            cached = self._cached_unify(meta, task_id)
            if cached is not None:
                return dict(cached)
            return {
                "ok": False,
                "error": f"No pending unify tasks found in volume '{source_name}'",
            }
        rec = pending[0]
        marker = str(rec.get("marker") or rec.get("locator") or "")
        if parsed["marker"] != marker:
            cached = self._cached_unify(meta, task_id)
            if cached is not None:
                return dict(cached)
            return {
                "ok": False,
                "error": f"task_id does not match the pending narration '{marker}'",
            }
        if not isinstance(mentions, list) or not mentions:
            return {
                "ok": False,
                "error": "Validation failed: `mentions` must be a non-empty list.",
            }
        try:
            clean_ravis, clean_quotes = _validate_ravis_and_quotes(ravis, quotes)
        except ValueError as exc:
            return {"ok": False, "error": f"Validation failed: {exc}"}

        if parsed["kind"] == "fill":
            return self._submit_fill(
                task_id=task_id,
                parsed=parsed,
                book_id=book_id,
                source=source,
                buf=buf,
                pending=pending,
                meta=meta,
                mentions=mentions,
                max_tasks=max_tasks_per_session,
            )
        return self._submit_final_unify(
            task_id=task_id,
            book_id=book_id,
            source=source,
            buf=buf,
            pending=pending,
            meta=meta,
            hadith_fa=hadith_fa,
            hadith_en=hadith_en,
            ravis=clean_ravis,
            mentions=mentions,
            quotes=clean_quotes,
            source_book=source_book,
            max_tasks=max_tasks_per_session,
        )

    def _ground_new(
        self, mentions: list[dict], matn: str, ravis: list[str], quotes: list
    ) -> tuple[list, list]:
        cleaned: list[dict] = []
        for item in mentions:
            if not isinstance(item, dict):
                raise ValueError(
                    f"Each mention must be an object, got {type(item).__name__}."
                )
            try:
                cleaned.append(Mention(**item).model_dump())
            except Exception as exc:
                raise ValueError(str(exc)) from exc
        kept, dropped = ground_mentions(
            cleaned, matn, ravis=ravis, quotes=quotes
        )
        return kept, dropped

    def _submit_fill(
        self,
        *,
        task_id: str,
        parsed: dict,
        book_id: str,
        source: str,
        buf: OpenHadith | None,
        pending: list[dict],
        meta: dict,
        mentions: list[dict],
        max_tasks: int,
    ) -> dict[str, Any]:
        rec = pending[0]
        if not self._fill_open(rec):
            return {"ok": False, "error": "This narration is not waiting on mentions_fill"}
        self._park_fill_cursor(rec)
        expected = self._fill_task_id(parsed["book"], parsed["source"], rec)
        if task_id != expected:
            return {
                "ok": False,
                "error": f"Stale fill task. Expected '{expected}'.",
            }
        matn = str(rec.get("hadith") or "")
        ravis = list(rec.get("ravis") or [])
        try:
            kept, _dropped = self._ground_new(
                mentions, matn, ravis, list(rec.get("quotes") or [])
            )
        except ValueError as exc:
            return {"ok": False, "error": f"Validation failed: {exc}"}
        existing = self._mention_rows(rec)
        if not kept and not existing:
            return self._fail_topics(
                book_id=book_id,
                source=source,
                buf=buf,
                pending=pending,
                meta=meta,
                task_id=task_id,
                max_tasks=max_tasks,
            )
        merged = _merge_mentions(existing, kept)
        gained = len(merged) - len(existing)
        cur = self._fill_cursor(rec)
        cur["calls"] = int(cur["calls"]) + 1
        if gained == 0:
            cur["stagnant"] = int(cur["stagnant"]) + 1
        else:
            cur["stagnant"] = 0
        cur["round"] = int(cur["round"]) + 1
        if int(cur["stagnant"]) >= 2 or int(cur["round"]) >= _EXHAUSTIVE_MAX_ROUNDS:
            cur["fragment"] = int(cur["fragment"]) + 1
            cur["round"] = 0
            cur["stagnant"] = 0
        n_chunks = len(self._chunks(rec))
        if int(cur["calls"]) >= _EXHAUSTIVE_MAX_CALLS or len(merged) >= _EXHAUSTIVE_MAX_MENTIONS:
            cur["done"] = True
        elif int(cur["fragment"]) >= n_chunks and len(merged) >= _ENCYCLOPEDIC_STREAK:
            cur["done"] = True
        elif int(cur["fragment"]) >= n_chunks and len(merged) < _ENCYCLOPEDIC_STREAK:
            if int(cur["calls"]) >= _EXHAUSTIVE_MAX_CALLS:
                cur["done"] = True
            else:
                cur["fragment"] = 0
                cur["round"] = 0
                cur["stagnant"] = 0
                cur["done"] = False
        rec["fill"] = cur
        rec["mentions"] = merged
        pending[0] = rec
        self._session_task_count += 1
        self._apply_jitter()
        receipt = {
            "ok": True,
            "flushed_count": 0,
            "pending_unify": len(pending),
            "mention_count": len(merged),
            "session_remaining": self._remaining(max_tasks),
        }
        meta["unify_receipts"][task_id] = receipt
        self._save(book_id, source, buf, pending, meta)
        return receipt

    def _submit_final_unify(
        self,
        *,
        task_id: str,
        book_id: str,
        source: str,
        buf: OpenHadith | None,
        pending: list[dict],
        meta: dict,
        hadith_fa: str,
        hadith_en: str,
        ravis: list[str],
        mentions: list[dict],
        quotes: list[dict] | None,
        source_book: str = "",
        max_tasks: int,
    ) -> dict[str, Any]:
        rec = pending[0]
        if self._fill_open(rec):
            return {
                "ok": False,
                "error": "Encyclopedic mentions_fill is still open for this narration.",
            }
        expected = self._unify_task_id(book_id, Path(source).name, rec)
        if task_id != expected:
            return {"ok": False, "error": f"Stale unify task. Expected '{expected}'."}
        hadith_fa = hadith_fa or str(rec.get("hadith_fa") or "")
        hadith_en = hadith_en or str(rec.get("hadith_en") or "")
        if not str(hadith_fa or "").strip() or not str(hadith_en or "").strip():
            return {
                "ok": False,
                "error": "unify requires hadith_fa and hadith_en covering the full matn.",
            }
        matn = str(rec.get("hadith") or "")
        quote_rows = list(quotes if quotes is not None else (rec.get("quotes") or []))
        try:
            kept, _dropped = self._ground_new(mentions, matn, ravis, quote_rows)
        except ValueError as exc:
            return {"ok": False, "error": f"Validation failed: {exc}"}
        existing = self._mention_rows(rec)
        merged = _merge_mentions(existing, kept)
        topics_before = len(existing) + len(rec.get("semantic_nodes") or [])
        if topics_before < 1 and not merged:
            return self._fail_topics(
                book_id=book_id,
                source=source,
                buf=buf,
                pending=pending,
                meta=meta,
                task_id=task_id,
                max_tasks=max_tasks,
            )
        rec["hadith_fa"] = hadith_fa
        rec["hadith_en"] = hadith_en
        if ravis:
            rec["ravis"] = list(ravis)
        rec["mentions"] = merged
        if quotes is not None:
            rec["quotes"] = list(quotes)
        clean_src = " ".join(str(source_book or "").split()).strip()
        if clean_src and not str(rec.get("source_book") or "").strip():
            rec["source_book"] = clean_src
            if not rec.get("source_books"):
                rec["source_books"] = [clean_src]
        persist_complete_hadith(
            self.state,
            book_id=book_id,
            source_path=source,
            payload=remap_hadith_payload(rec),
            output_dir=self.output_dir,
        )
        pending.pop(0)
        self._session_task_count += 1
        self._apply_jitter()
        receipt = {
            "ok": True,
            "flushed_count": 1,
            "pending_unify": len(pending),
            "session_remaining": self._remaining(max_tasks),
        }
        meta["unify_receipts"][task_id] = receipt
        self._save(book_id, source, buf, pending, meta)
        return receipt

    def _last_job_timestamp(self, book: str) -> str | None:
        log_path = JOB_LOG_DIR / f"{_safe_book(book)}.jsonl"
        if not log_path.exists():
            return None
        try:
            lines = log_path.read_text(encoding="utf-8").splitlines()
            for raw in reversed(lines):
                raw = raw.strip()
                if not raw:
                    continue
                row = json.loads(raw)
                ts = row.get("ts")
                if ts:
                    return str(ts)
                break
        except Exception:
            return None
        return None

    def get_session_status(self, book: str | None = None) -> dict[str, Any]:
        book = _named_book(book)
        spec = resolve_book(book, self.settings.raw_data_dir)
        book = getattr(spec, "book_id", book)
        counts = self.state.counts(book)
        total_pending = 0
        has_open_buffer = False
        completed_volumes = 0
        next_volume: str | None = None
        next_locator: str | None = None
        next_task_type: str | None = None
        current: dict[str, str] = {}
        for path in spec.files:
            source = str(path)
            buf, pending, _meta = self._load(book, source)
            total_pending += len(pending)
            if buf is not None:
                has_open_buffer = True
            loc = self.state.get_hadith_progress(book, source)
            if loc:
                current[path.name] = loc
            if next_task_type is None:
                if pending:
                    rec = pending[0]
                    next_volume = path.name
                    next_locator = str(rec.get("locator") or "")
                    next_task_type = (
                        "mentions_fill" if self._fill_open(rec) else "unify"
                    )
                else:
                    units = self._prepared_units_for(spec, path)
                    nxt = self._next_content_unit(
                        book, source, units, loc, advance_skips=False
                    )
                    if nxt is not None:
                        next_volume = path.name
                        next_locator = nxt.locator
                        next_task_type = "extract_page"
                    elif buf is not None:
                        next_volume = path.name
                        next_locator = buf.page_end
                        next_task_type = "unify"
                    else:
                        completed_volumes += 1
        return {
            "book": book,
            "counts": counts,
            "total_volumes": len(spec.files),
            "completed_volumes": completed_volumes,
            "total_pending_unify": total_pending,
            "has_open_buffer": has_open_buffer,
            "next_volume": next_volume,
            "next_locator": next_locator,
            "next_task_type": next_task_type,
            "completed": next_task_type is None and total_pending == 0,
            "last_job_ts": self._last_job_timestamp(book),
            "current_locators": current,
            "session_tasks_completed": self._session_task_count,
            "session_id": self._current_session_id,
        }


def _parse_task_id(task_id: str) -> dict[str, Any] | None:
    parts = str(task_id or "").split(":")
    if len(parts) < 4:
        return None
    kind, book, source = parts[0], parts[1], parts[2]
    if kind == "page":
        return {
            "kind": "page",
            "book": book,
            "source": source,
            "locator": ":".join(parts[3:]),
        }
    if kind == "unify":
        return {
            "kind": "unify",
            "book": book,
            "source": source,
            "marker": ":".join(parts[3:]),
        }
    if kind == "fill" and len(parts) >= 6:
        try:
            fragment = int(parts[3])
            round_i = int(parts[4])
        except ValueError:
            return None
        return {
            "kind": "fill",
            "book": book,
            "source": source,
            "fragment": fragment,
            "round": round_i,
            "marker": ":".join(parts[5:]),
        }
    return None


def run_stdio_server() -> None:
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="[shiadata-mcp] %(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    server = HadithPhase1MCPServer()
    logger.info("Hadith Phase 1 MCP server listening on stdio.")
    while True:
        try:
            line = sys.stdin.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            request = json.loads(line)
            req_id = request.get("id")
            method = request.get("method")
            params = request.get("params") or {}
            if method == "initialize":
                response = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "shiadata-phase1", "version": "1.2.0"},
                    },
                }
            elif method in {"notifications/initialized", "initialized"}:
                continue
            elif method == "ping":
                response = {"jsonrpc": "2.0", "id": req_id, "result": {}}
            elif method == "tools/list":
                response = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"tools": _tool_specs()},
                }
            elif method == "tools/call":
                result = _dispatch(server, params.get("name"), params.get("arguments") or {})
                response = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": json.dumps(result, ensure_ascii=False)}
                        ],
                        "isError": not result.get("ok", True),
                    },
                }
            else:
                response = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        except SystemExit:
            raise
        except Exception as exc:
            logger.exception("MCP request failed: %s", exc)
            record_job(
                str(locals().get("method") or "request"),
                locals().get("params") if isinstance(locals().get("params"), dict) else {},
                {},
                error=str(exc),
            )
            if "req_id" in locals() and req_id is not None:
                err = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32603, "message": str(exc)},
                }
                sys.stdout.write(json.dumps(err, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def _dispatch(server: HadithPhase1MCPServer, name: str, args: dict) -> dict:
    try:
        if name == "get_next_hadith_task":
            result = server.get_next_hadith_task(
                book=_named_book(args.get("book")),
                session_id=args.get("session_id"),
                new_session=bool(args.get("new_session", False)),
                max_tasks_per_session=int(args.get("max_tasks_per_session", 10)),
            )
        elif name == "submit_hadith_page":
            result = server.submit_hadith_page(
                task_id=args.get("task_id", ""),
                hadiths=args.get("hadiths") or [],
                max_tasks_per_session=int(args.get("max_tasks_per_session", 10)),
            )
        elif name == "submit_unify_result":
            result = server.submit_unify_result(
                task_id=args.get("task_id", ""),
                hadith_fa=args.get("hadith_fa", ""),
                hadith_en=args.get("hadith_en", ""),
                ravis=args.get("ravis") or [],
                mentions=args.get("mentions") or [],
                quotes=args.get("quotes"),
                source_book=args.get("source_book", ""),
                max_tasks_per_session=int(args.get("max_tasks_per_session", 10)),
            )
        elif name == "get_session_status":
            result = server.get_session_status(book=_named_book(args.get("book")))
        else:
            result = {"ok": False, "error": f"Unknown tool: {name}"}
    except Exception as exc:
        record_job(name, args, {}, error=str(exc))
        raise
    record_job(name, args, result if isinstance(result, dict) else {})
    return result


def _tool_specs() -> list[dict]:
    mention = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "type": {"type": "string"},
            "salience": {"type": "number"},
            "evidence": {"type": "string"},
        },
        "required": ["text", "type", "evidence"],
    }
    return [
        {
            "name": "get_next_hadith_task",
            "description": (
                "Next Phase 1 task for one catalog book. The system and user fields "
                "are the exact Gemini Phase 1 prompts. Pass book as the id "
                "from config/books.yaml, for example al-khesal or vasael-o-shia. "
                "Omit book to use PHASE1_BOOK. Pass new_session=true on the "
                "first call of a chat."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "book": {
                        "type": "string",
                        "description": "Catalog id from config/books.yaml, such as al-khesal, vasael-o-shia, or hadith. Omit to use PHASE1_BOOK.",
                    },
                    "session_id": {"type": "string"},
                    "new_session": {"type": "boolean", "default": False},
                    "max_tasks_per_session": {"type": "integer", "default": 10},
                },
            },
        },
        {
            "name": "submit_hadith_page",
            "description": (
                "Submit HadithPageItem rows for the task_id just issued. "
                "Do not include the Arabic matn."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "hadiths": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "marker": {"type": "string"},
                                "mentions": {"type": "array", "items": mention},
                                "ravis": {"type": "array", "items": {"type": "string"}},
                                "quotes": {"type": "array"},
                                "hadith_fa": {"type": "string"},
                                "hadith_en": {"type": "string"},
                                "source_book": {"type": "string"},
                                "is_encyclopedic": {"type": "boolean"},
                            },
                            "required": ["marker", "mentions", "ravis", "hadith_fa", "hadith_en"],
                        },
                    },
                },
                "required": ["task_id", "hadiths"],
            },
        },
        {
            "name": "submit_unify_result",
            "description": (
                "Submit a mentions_fill batch (mentions only) or the final "
                "unify (hadith_fa, hadith_en, ravis, thoroughly re-extracted "
                "mentions across the complete matn, quotes)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "hadith_fa": {"type": "string"},
                    "hadith_en": {"type": "string"},
                    "ravis": {"type": "array", "items": {"type": "string"}},
                    "mentions": {"type": "array", "items": mention},
                    "quotes": {"type": "array"},
                    "source_book": {"type": "string"},
                },
                "required": ["task_id"],
            },
        },
        {
            "name": "get_session_status",
            "description": "Book progress and pending unify count. Does not advance state.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "book": {
                        "type": "string",
                        "description": "Catalog id from config/books.yaml. Omit to use PHASE1_BOOK.",
                    }
                },
            },
        },
    ]


if __name__ == "__main__":
    run_stdio_server()
