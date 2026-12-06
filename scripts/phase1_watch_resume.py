"""External Phase 1 watcher and 5-hour Antigravity quota-cooldown manager.

Why external?
When Antigravity IDE hits its 5-hour rolling quota limit, the IDE agent stops
executing turns. A static SKILL.md cannot wake itself up inside a halted chat,
and an MCP stdio tool cannot sleep 5 hours synchronously without hitting client
timeouts.

This watcher polls Postgres (`hadith_progress` / `hadith_buffer`) and the MCP
job log (`data/reports/phase1-mcp/<book>.jsonl`):
  - Writes a durable checkpoint JSON under `data/reports/phase1-mcp/`.
  - Detects when ingestion stalls (no MCP activity for `--stall-minutes`) while
    the book is still incomplete.
  - Waits out the 5-hour cooldown (`--cooldown-minutes 305`).
  - On wakeup: runs `--resume-cmd` (or `agy` if installed on PATH), OR on
    Windows IDE-only setups fires a desktop notification and copies the
    one-line resume prompt to the clipboard for one-click paste.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.mcp.hadith_phase1_server import (
    HadithPhase1MCPServer,
    require_postgres_url,
)
from src.mcp.job_log import JOB_LOG_DIR, _safe_book
from src.state_manager import StateManager


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _checkpoint_path(book: str) -> Path:
    return JOB_LOG_DIR / f"{_safe_book(book)}_checkpoint.json"


def write_checkpoint(status: dict[str, Any], *, state: str, resume_at: datetime | None = None) -> Path:
    path = _checkpoint_path(str(status["book"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "state": state,
        "resume_at": resume_at.isoformat() if resume_at else None,
        "resume_prompt": f"Process {status['book']} using phase1-extractor.",
        **status,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _copy_clipboard(text: str) -> bool:
    if sys.platform != "win32":
        return False
    try:
        subprocess.run(["clip.exe"], input=text.encode("utf-16-le"), check=True)
        return True
    except Exception:
        return False


def _notify_windows(title: str, message: str) -> None:
    if sys.platform != "win32":
        print(f"\a[NOTIFY] {title}: {message}", flush=True)
        return
    ps_script = (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, "
        "ContentType = WindowsRuntime] > $null; "
        "$template = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent("
        "[Windows.UI.Notifications.ToastTemplateType]::ToastText02); "
        "$nodes = $template.GetElementsByTagName('text'); "
        f"$nodes.Item(0).AppendChild($template.CreateTextNode({json.dumps(title)})) > $null; "
        f"$nodes.Item(1).AppendChild($template.CreateTextNode({json.dumps(message)})) > $null; "
        "$toast = [Windows.UI.Notifications.ToastNotification]::new($template); "
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('shiadata-phase1').Show($toast)"
    )
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        print(f"\a[NOTIFY] {title}: {message}", flush=True)


def _trigger_resume(
    book: str,
    status: dict[str, Any],
    *,
    resume_cmd: str | None,
    use_clipboard: bool,
    use_notify: bool,
) -> None:
    prompt = f"Process {book} using phase1-extractor."
    if resume_cmd:
        print(f"[resume] Running custom resume command: {resume_cmd}", flush=True)
        subprocess.Popen(resume_cmd, shell=True)
        return
    agy_bin = shutil.which("agy")
    if agy_bin:
        print(f"[resume] Found agy CLI at {agy_bin}; launching fresh session.", flush=True)
        subprocess.Popen([agy_bin, "--prompt", prompt])
        return
    copied = _copy_clipboard(prompt) if use_clipboard else False
    loc = f"{status.get('next_volume')} @ {status.get('next_locator')}"
    msg = f"5h cooldown finished for {book}. Next: {loc}."
    if copied:
        msg += " Resume prompt copied to clipboard."
    print(f"[resume] {msg}", flush=True)
    print(f"[resume] Paste into a new Antigravity chat: {prompt}", flush=True)
    if use_notify:
        _notify_windows("Shiadata Phase 1 Ready to Resume", msg)


def watch_loop(
    *,
    book: str,
    poll_seconds: int = 60,
    stall_minutes: int = 12,
    cooldown_minutes: int = 305,
    resume_cmd: str | None = None,
    use_clipboard: bool = True,
    use_notify: bool = True,
    once: bool = False,
) -> int:
    state = StateManager(database_url=require_postgres_url())
    server = HadithPhase1MCPServer(state=state)
    last_seen_progress: tuple[Any, ...] | None = None
    last_activity = datetime.now(timezone.utc)

    try:
        while True:
            status = server.get_session_status(book)
            canonical_book = str(status["book"])
            if status.get("completed"):
                cp = write_checkpoint(status, state="completed")
                msg = f"Book '{canonical_book}' completed ({status.get('completed_volumes')}/{status.get('total_volumes')} volumes)."
                print(f"[done] {msg} Checkpoint: {cp}", flush=True)
                if use_notify and not once:
                    _notify_windows("Shiadata Phase 1 Complete", msg)
                return 0

            progress_sig = (
                status.get("next_volume"),
                status.get("next_locator"),
                status.get("next_task_type"),
                status.get("total_pending_unify"),
                tuple(sorted((status.get("counts") or {}).items())),
            )
            job_ts = _parse_iso(status.get("last_job_ts"))
            now = datetime.now(timezone.utc)
            if progress_sig != last_seen_progress:
                last_seen_progress = progress_sig
                last_activity = max(now, job_ts) if job_ts else now
            elif job_ts and job_ts > last_activity:
                last_activity = job_ts

            cp = write_checkpoint(status, state="watching")
            print(
                f"[{now.astimezone().strftime('%H:%M:%S')}] book={canonical_book} "
                f"vols={status.get('completed_volumes')}/{status.get('total_volumes')} "
                f"next={status.get('next_volume')} ({status.get('next_task_type')}: {status.get('next_locator')}) "
                f"pending_unify={status.get('total_pending_unify')}",
                flush=True,
            )
            if once:
                print(f"Checkpoint written: {cp}", flush=True)
                return 0

            idle_seconds = (now - last_activity).total_seconds()
            if idle_seconds >= stall_minutes * 60:
                resume_at = now + timedelta(minutes=cooldown_minutes)
                write_checkpoint(status, state="cooldown", resume_at=resume_at)
                print(
                    f"[stalled] No MCP progress for {int(idle_seconds // 60)}m; "
                    f"waiting {cooldown_minutes}m cooldown until {resume_at.astimezone().isoformat()}",
                    flush=True,
                )
                while datetime.now(timezone.utc) < resume_at:
                    remaining = (resume_at - datetime.now(timezone.utc)).total_seconds()
                    time.sleep(min(60.0, max(1.0, remaining)))
                _trigger_resume(
                    canonical_book,
                    status,
                    resume_cmd=resume_cmd,
                    use_clipboard=use_clipboard,
                    use_notify=use_notify,
                )
                last_activity = datetime.now(timezone.utc)
            time.sleep(max(5, poll_seconds))
    finally:
        state.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Watch Phase 1 MCP progress and handle 5h quota cooldown.")
    parser.add_argument("--book", default="bihar-al-anvar", help="Catalog id from config/books.yaml")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--stall-minutes", type=int, default=12)
    parser.add_argument("--cooldown-minutes", type=int, default=305)
    parser.add_argument("--resume-cmd", default=None, help="Optional shell command to auto-launch after cooldown")
    parser.add_argument("--no-clipboard", action="store_true")
    parser.add_argument("--no-notify", action="store_true")
    parser.add_argument("--once", action="store_true", help="Print status, write checkpoint, and exit")
    args = parser.parse_args()
    return watch_loop(
        book=args.book,
        poll_seconds=args.poll_seconds,
        stall_minutes=args.stall_minutes,
        cooldown_minutes=args.cooldown_minutes,
        resume_cmd=args.resume_cmd,
        use_clipboard=not args.no_clipboard,
        use_notify=not args.no_notify,
        once=args.once,
    )


if __name__ == "__main__":
    raise SystemExit(main())
