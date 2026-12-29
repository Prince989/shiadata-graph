"""Append-only log of Phase 1 MCP agent jobs.

One JSON object per line, in call order, under
`data/reports/phase1-mcp/<book>.jsonl`. Page text, prompts, and translations
are not stored. The directory is gitignored with the rest of `data/`.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.paths import DATA_DIR

logger = logging.getLogger("hadith_phase1_mcp.jobs")

JOB_LOG_DIR = DATA_DIR / "reports" / "phase1-mcp"

_RESULT_FIELDS = (
    "task_type",
    "task_id",
    "locator",
    "marker",
    "ok",
    "error",
    "flushed_count",
    "pending_unify",
    "mention_count",
    "session_remaining",
    "message",
)


def record_job(
    tool: str,
    args: dict[str, Any] | None,
    result: dict[str, Any] | None,
    *,
    log_dir: Path | None = None,
    error: str | None = None,
) -> None:
    """Append one job row. Logging must not break the tool call."""
    try:
        args = args or {}
        result = result or {}
        book = _book(tool, args, result)
        row: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "tool": tool,
            "book": book,
            "new_session": bool(args.get("new_session", False)),
            "session_id": args.get("session_id") or "",
            "submitted_markers": _markers(args.get("hadiths")),
            "submitted_count": _submitted_count(args),
        }
        for key in _RESULT_FIELDS:
            if key in result and result[key] not in (None, ""):
                value = result[key]
                if key == "error":
                    value = str(value)[:500]
                row[key] = value
        if error and "error" not in row:
            row["error"] = str(error)[:500]
        if "task_id" not in row and args.get("task_id"):
            row["task_id"] = args["task_id"]
        dest = (log_dir or JOB_LOG_DIR) / f"{_safe_book(book)}.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
    except Exception:
        logger.exception("phase1 mcp job log failed")


def _book(tool: str, args: dict, result: dict) -> str:
    named = str(args.get("book") or result.get("book") or "").strip()
    if named:
        return named
    task_id = str(args.get("task_id") or result.get("task_id") or "")
    parts = task_id.split(":")
    if len(parts) >= 2 and parts[1]:
        return parts[1]
    return "unknown"


def _markers(hadiths: Any) -> list[str]:
    if not isinstance(hadiths, list):
        return []
    out: list[str] = []
    for item in hadiths:
        if isinstance(item, dict) and item.get("marker"):
            out.append(str(item["marker"]))
    return out


def _submitted_count(args: dict) -> int | None:
    hadiths = args.get("hadiths")
    if isinstance(hadiths, list):
        return len(hadiths)
    mentions = args.get("mentions")
    if isinstance(mentions, list):
        return len(mentions)
    return None


def _safe_book(book: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in book.strip())
    return cleaned or "unknown"
