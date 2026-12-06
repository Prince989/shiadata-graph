"""Offline zero-LLM patcher for `kitab` and `bab` metadata in Phase 1 JSONs.

Re-runs only the deterministic parser (`parse_file` -> `hadith_units` ->
`consume_page` with empty LLM items) over the raw `.txt` volumes of a book,
then updates ONLY `kitab` and `bab` in existing `data/output/phase1/<book>/`
JSON files without calling any LLM or touching Postgres `hadith_progress` /
`hadith_buffer`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from config.paths import OUTPUT_DIR
from config.settings import get_settings
from src.extractors.chunkers import hadith_units
from src.pipelines.catalog import resolve_book
from src.pipelines.hadith_accumulator import consume_page, norm_marker
from src.pipelines.runner import parse_file

_WS_AND_MARKS = re.compile(r"[\s\u064B-\u065F\u0670\u06D6-\u06ED\u0640]+")
_MARKER_PREFIX = re.compile(
    r"^(?:\[\s*[0-9\u0660-\u0669]+\s*\]\s*)?[0-9\u0660-\u0669]+\s*[-–—ـ]\s*"
)


def _body_sig(text: str) -> str:
    stripped = _MARKER_PREFIX.sub("", (text or "").strip())
    return _WS_AND_MARKS.sub("", stripped)[:80]


def _local_marker(marker: str) -> str:
    cleaned = re.sub(r"^\[\s*[0-9\u0660-\u0669]+\s*\]\s*", "", (marker or "").strip())
    return norm_marker(cleaned)


def build_header_index(
    book_id: str, raw_dir: Path | None = None
) -> tuple[
    str,
    dict[tuple[str, str, str], tuple[str, str]],
    dict[tuple[str, str, str], tuple[str, str]],
    dict[tuple[str, str], list[tuple[str, str, str, str]]],
    dict[tuple[str, str], tuple[str, str]],
]:
    """Return `(canonical_book, by_locator, by_page_start, by_page_list, by_page_only)`."""
    settings = get_settings()
    spec = resolve_book(book_id, raw_dir or settings.raw_data_dir)
    canonical = getattr(spec, "book_id", book_id)
    split_commentary = bool(getattr(spec, "split_commentary_blocks", False))
    extract_source_book = bool(getattr(spec, "extract_source_book", False))

    by_locator: dict[tuple[str, str, str], tuple[str, str]] = {}
    by_page_start: dict[tuple[str, str, str], tuple[str, str]] = {}
    by_page_list: dict[tuple[str, str], list[tuple[str, str, str, str]]] = {}
    by_page_only: dict[tuple[str, str], tuple[str, str]] = {}

    for path in spec.files:
        stem = path.stem
        units = hadith_units(parse_file(path), split_commentary=split_commentary)
        buf = None
        for idx, unit in enumerate(units):
            by_page_only[(stem, unit.locator)] = (unit.kitab, unit.bab)
            next_text = units[idx + 1].text if idx + 1 < len(units) else None
            flushed, buf = consume_page(
                unit.locator,
                unit.text,
                [],
                buf,
                next_text,
                unit.quran_refs,
                (unit.kitab, unit.bab),
                split_commentary=split_commentary,
                extract_source_book=extract_source_book,
            )
            for rec in flushed:
                _record(by_locator, by_page_start, by_page_list, stem, rec)
        if buf is not None:
            _record(by_locator, by_page_start, by_page_list, stem, buf.assemble())

    return canonical, by_locator, by_page_start, by_page_list, by_page_only


def _record(
    by_locator: dict[tuple[str, str, str], tuple[str, str]],
    by_page_start: dict[tuple[str, str, str], tuple[str, str]],
    by_page_list: dict[tuple[str, str], list[tuple[str, str, str, str]]],
    stem: str,
    rec: dict[str, Any],
) -> None:
    kitab = str(rec.get("kitab") or "")
    bab = str(rec.get("bab") or "")
    pair = (kitab, bab)
    marker = norm_marker(str(rec.get("marker") or ""))
    local_m = _local_marker(str(rec.get("marker") or ""))
    sig = _body_sig(str(rec.get("hadith") or ""))
    locator = str(rec.get("locator") or "")
    page_start = str(rec.get("page_start") or "")
    if locator:
        by_locator[(stem, marker, locator)] = pair
    if page_start:
        by_page_start[(stem, marker, page_start)] = pair
        by_page_list.setdefault((stem, page_start), []).append(
            (local_m, sig, kitab, bab)
        )


def _bab_num(bab: str) -> str:
    m = re.match(r"^\s*([0-9\u0660-\u0669]+)\b", (bab or "").strip())
    return m.group(1) if m else ""


def _match_legacy_on_page(
    candidates: list[tuple[str, str, str, str]],
    marker: str,
    hadith_text: str,
    old_bab: str = "",
) -> tuple[str, str] | None:
    if not candidates:
        return None
    local_m = _local_marker(marker)
    sig = _body_sig(hadith_text)
    if sig:
        for _lm, csig, kitab, bab in candidates:
            if csig and (csig[:35] == sig[:35] or csig in sig or sig in csig):
                return (kitab, bab)
    matching_local = [(k, b) for lm, _s, k, b in candidates if lm == local_m]
    if len(matching_local) == 1:
        return matching_local[0]
    if len(matching_local) > 1 and old_bab:
        want_num = _bab_num(old_bab)
        if want_num:
            by_num = [(k, b) for k, b in matching_local if _bab_num(b) == want_num]
            if len(by_num) == 1:
                return by_num[0]
    return None


def patch_book_headers(
    book_id: str,
    *,
    dry_run: bool = False,
    output_root: Path | None = None,
    raw_dir: Path | None = None,
) -> dict[str, Any]:
    canonical, by_locator, by_page_start, by_page_list, by_page_only = (
        build_header_index(book_id, raw_dir=raw_dir)
    )
    book_dir = (output_root or (OUTPUT_DIR / "phase1")) / canonical
    if not book_dir.exists():
        raise FileNotFoundError(f"Phase 1 output directory not found: {book_dir}")

    scanned = 0
    changed = 0
    unmatched = 0
    samples: list[dict[str, str]] = []

    for json_path in sorted(book_dir.glob("*.json")):
        scanned += 1
        data = json.loads(json_path.read_text(encoding="utf-8"))
        stem = json_path.name.split("__", 1)[0]
        raw_marker = str(data.get("marker") or "")
        marker = norm_marker(raw_marker)
        locator = str(data.get("locator") or "")
        page_start = str(data.get("page_start") or "")

        old_kitab = str(data.get("kitab") or "")
        old_bab = str(data.get("bab") or "")
        target = (
            by_locator.get((stem, marker, locator))
            or by_page_start.get((stem, marker, page_start))
            or _match_legacy_on_page(
                by_page_list.get((stem, page_start or locator), []),
                raw_marker,
                str(data.get("hadith") or ""),
                old_bab=old_bab,
            )
        )
        if target is not None:
            new_kitab, new_bab = target
        else:
            page_pair = by_page_only.get((stem, page_start or locator))
            if page_pair is None:
                unmatched += 1
                continue
            new_kitab, page_bab = page_pair
            # When falling back to page-level metadata (legacy unbracketed
            # marker), fix kitab and expand bab only if it refers to the same
            # bab number (or old_bab was empty), avoiding shifting chapter ids.
            if not old_bab or (_bab_num(old_bab) and _bab_num(old_bab) == _bab_num(page_bab)):
                new_bab = page_bab
            else:
                # Also check all babs parsed on that page for the same bab number
                same_num = [
                    b
                    for _lm, _s, _k, b in by_page_list.get((stem, page_start or locator), [])
                    if _bab_num(b) and _bab_num(b) == _bab_num(old_bab)
                ]
                new_bab = same_num[0] if same_num else old_bab
        if (old_kitab, old_bab) == (new_kitab, new_bab):
            continue

        changed += 1
        samples.append(
            {
                "file": json_path.name,
                "marker": raw_marker,
                "locator": locator,
                "old_kitab": old_kitab,
                "new_kitab": new_kitab,
                "old_bab": old_bab,
                "new_bab": new_bab,
            }
        )
        if not dry_run:
            data["kitab"] = new_kitab
            data["bab"] = new_bab
            json_path.write_text(
                json.dumps(data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    return {
        "book": canonical,
        "dry_run": dry_run,
        "scanned": scanned,
        "changed": changed,
        "unmatched": unmatched,
        "samples": samples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Patch kitab/bab metadata in Phase 1 JSONs without LLM calls."
    )
    parser.add_argument("--book", required=True, help="Catalog id from config/books.yaml")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report counts and sample diffs without modifying JSON files.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=10,
        help="Number of before/after samples to print (default: 10).",
    )
    args = parser.parse_args()

    result = patch_book_headers(args.book, dry_run=args.dry_run)
    mode = "DRY-RUN" if result["dry_run"] else "PATCHED"
    print(
        f"[{mode}] book={result['book']} scanned={result['scanned']} "
        f"changed={result['changed']} unmatched={result['unmatched']}"
    )
    samples = result["samples"]
    featured = [
        s
        for s in samples
        if "vasael-o-shia-10" in s["file"] and "517" in s["locator"] and "١٤٠٠٠" in s["file"]
    ]
    rest = [s for s in samples if s not in featured]
    shown = (featured + rest)[: max(0, args.samples)]
    for idx, s in enumerate(shown, 1):
        print(f"\nSample {idx}: {s['file']} ({s['locator']} | {s['marker']})")
        print(f"  kitab: {s['old_kitab']!r} -> {s['new_kitab']!r}")
        print(f"  bab:   {s['old_bab']!r} -> {s['new_bab']!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
