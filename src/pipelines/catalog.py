"""Resolve CLI book ids to files and pipeline kinds."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from config.paths import BOOKS_YAML, RAW_EPUBS_DIR
from src.pipelines.ontology import load_ontology

__all__ = ["BookSpec", "load_book_catalog", "load_ontology", "resolve_book"]

_VOLUME_NUM_RE = re.compile(r"-(\d+)$")


@dataclass(frozen=True)
class BookSpec:
    book_id: str
    pipeline: str
    description: str
    files: list[Path]
    source_lang: str = ""
    split_commentary_blocks: bool = False
    extract_source_book: bool = False


def load_book_catalog() -> dict:
    return yaml.safe_load(BOOKS_YAML.read_text(encoding="utf-8"))


def _extract_volume_number(path: Path) -> int | None:
    match = _VOLUME_NUM_RE.search(path.stem)
    return int(match.group(1)) if match else None


def _parse_volume_ranges(raw: object) -> list[tuple[int, int]]:
    """Parse books.yaml volume filter entries ([1, 72], '1-72', {'start':1,'end':72}, 5)."""
    if not raw:
        return []
    if not isinstance(raw, (list, tuple)):
        raw = [raw]
    ranges: list[tuple[int, int]] = []
    for item in raw:
        if isinstance(item, int) and not isinstance(item, bool):
            ranges.append((item, item))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            start, end = int(item[0]), int(item[1])
            ranges.append((min(start, end), max(start, end)))
        elif isinstance(item, dict) and "start" in item and "end" in item:
            start, end = int(item["start"]), int(item["end"])
            ranges.append((min(start, end), max(start, end)))
        elif isinstance(item, str):
            text = item.strip()
            if "-" in text:
                a, b = text.split("-", 1)
                start, end = int(a.strip()), int(b.strip())
                ranges.append((min(start, end), max(start, end)))
            elif text.isdigit():
                val = int(text)
                ranges.append((val, val))
        else:
            raise ValueError(f"Invalid volume range entry in books.yaml: {item!r}")
    return ranges


def _volume_in_ranges(vol: int | None, ranges: list[tuple[int, int]]) -> bool:
    if vol is None:
        return False
    return any(lo <= vol <= hi for lo, hi in ranges)


def _canonical_book_id(catalog: dict, requested_id: str) -> str:
    if requested_id in catalog:
        return requested_id
    for cid, entry in catalog.items():
        if not isinstance(entry, dict):
            continue
        aliases = [str(a).strip() for a in (entry.get("aliases") or []) if str(a).strip()]
        if requested_id in aliases:
            return cid
    known = ", ".join(sorted(catalog))
    raise KeyError(f"Unknown book '{requested_id}'. Known: {known}")


def resolve_book(book_id: str, raw_dir: Path | None = None) -> BookSpec:
    catalog = load_book_catalog()
    canonical_id = _canonical_book_id(catalog, book_id)
    entry = catalog[canonical_id]
    root = raw_dir or RAW_EPUBS_DIR
    files: list[Path] = []
    for pattern in entry.get("globs", []):
        files.extend(sorted(root.glob(pattern)))
    unique = []
    seen = set()
    for path in files:
        if path.suffix.lower() not in {".txt", ".epub"}:
            continue
        if path.resolve() in seen:
            continue
        seen.add(path.resolve())
        unique.append(path)
    include_ranges = _parse_volume_ranges(entry.get("include_volumes"))
    exclude_ranges = _parse_volume_ranges(entry.get("exclude_volumes"))
    numeric_sort = bool(
        entry.get("numeric_volume_sort") or include_ranges or exclude_ranges
    )
    if include_ranges or exclude_ranges:
        filtered: list[Path] = []
        for path in unique:
            vol = _extract_volume_number(path)
            if include_ranges and not _volume_in_ranges(vol, include_ranges):
                continue
            if exclude_ranges and _volume_in_ranges(vol, exclude_ranges):
                continue
            filtered.append(path)
        unique = filtered
    if numeric_sort:
        unique.sort(
            key=lambda p: (
                (vol := _extract_volume_number(p)) is None,
                vol if vol is not None else 0,
                p.name,
            )
        )
    if not unique:
        raise FileNotFoundError(
            f"No source files for '{canonical_id}' under {root} (globs={entry.get('globs')})."
        )
    lang = str(entry.get("source_lang") or "").strip().lower()
    if lang not in {"ar", "fa"}:
        lang = ""
    return BookSpec(
        book_id=canonical_id,
        pipeline=entry["pipeline"],
        description=entry.get("description", ""),
        files=unique,
        source_lang=lang,
        split_commentary_blocks=bool(entry.get("split_commentary_blocks", False)),
        extract_source_book=bool(entry.get("extract_source_book", False)),
    )
