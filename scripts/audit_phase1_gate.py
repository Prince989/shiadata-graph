"""Read-only Pre-Graph Quality Gate auditor for Phase 1 hadith JSONs.

Scans `data/output/phase1/<book>/` with zero LLM calls and zero mutations to
Phase 1 outputs, emits a terminal summary + volume counts, and writes JSON
manifests under `data/reports/audit_gate/<book>/`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.paths import DATA_DIR, OUTPUT_DIR, RAW_EPUBS_DIR  # noqa: E402
from src.extractors.bihar_sources import (  # noqa: E402
    _NORM_EXPLICIT,
    _NORM_EXPLICIT_SORTED,
    _norm_key,
    extract_bihar_sources,
)
from src.pipelines.catalog import resolve_book  # noqa: E402
from src.pipelines.grounding import (  # noqa: E402
    _SPEECH_OPEN_RE,
    _contains,
    _is_isnad_prefix,
)
from src.pipelines.llm_processor import translation_incomplete  # noqa: E402
from src.pipelines.morphology import _DIACRITICS, fold  # noqa: E402
from src.pipelines.phase1_report import _ascii_table  # noqa: E402
from src.pipelines.runner import parse_file  # noqa: E402

_DIGIT_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

_MARKER_PREFIX_RE = re.compile(
    r"^(?:\[\s*[0-9\u0660-\u0669\u06F0-\u06F9]+\s*\]\s*)?"
    r"[0-9\u0660-\u0669\u06F0-\u06F9]+\s*[-–—ـ]\s*"
)
_VOL_STEM_RE = re.compile(r"-(\d+)$")
_LOCATOR_VOL_RE = re.compile(r"جلد\s*([0-9\u0660-\u0669\u06F0-\u06F9]+)")
_LOCATOR_PAGE_RE = re.compile(r"صفحه\s*([0-9\u0660-\u0669\u06F0-\u06F9]+)")
_AN_CONN_RE = re.compile(r"(?:^|\s)عن(?=\s)")

_BAB_DANGLING = frozenset({"في", "من", "على", "علي", "عن", "لا", "و"})
_HADITH_DANGLING = frozenset(
    {"و", "في", "من", "على", "علي", "عن", "إلى", "الى", "أن", "ان", "لا", "ثم"}
)
_TERMINAL_PUNCT = frozenset({".", "؟", "!", "»", "…"})

_MD_LEAK_RE = re.compile(r"(?:^|\n)\s*#{1,6}\s|\*\*|```")
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0900-\u097f]"
)
_AR_RUN_IN_EN_RE = re.compile(
    r"[\u0600-\u06FF]{2,}\s+[\u0600-\u06FF]{2,}\s+[\u0600-\u06FF]{2,}"
)
_EN_RUN_IN_FA_RE = re.compile(r"[A-Za-z]{3,}\s+[A-Za-z]{3,}\s+[A-Za-z]{3,}")
_LOOP_RE = re.compile(r"(.{25,80})\1{3,}")

_INLINE_CITE_PREFIX_RE = re.compile(
    r"(?:^|[\s،.])(?:روى\s+في|وفي|في|من|نقلا?\s+(?:عن|من)|أورده\s+في)\s+(?:كتاب\s+)?"
)

_STRUCTURAL_PREFIXES: tuple[tuple[str, str], ...] = (
    ("وباسناده", "INHERITS_ISNAD_FROM"),
    ("وبهذا الاسناد", "INHERITS_ISNAD_FROM"),
    ("قال وروي", "VARIANT_OF"),
    ("وفي روايه", "ANNOTATES"),
    ("ومن كلامه", "INHERITS_SPEAKER_FROM"),
)

BLOCKING_CATEGORIES = (
    "pre_qala_missed_opening",
    "missing_or_bad_headers",
    "dangling_cutoff",
    "translation_anomaly",
    "malformed_payload_elements",
)
WARNING_CATEGORIES = (
    "sparse_mentions_or_ravis",
    "bihar_secondary_sources_missing",
)
INFO_CATEGORIES = ("structural_link_candidates",)


@dataclass
class BookAuditResult:
    book: str
    total_files: int = 0
    volume_counts: dict[str, int] = field(default_factory=dict)
    manifests: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    parse_errors: list[dict[str, str]] = field(default_factory=list)

    @property
    def blocking_total(self) -> int:
        return sum(len(self.manifests.get(k, [])) for k in BLOCKING_CATEGORIES)

    @property
    def warning_total(self) -> int:
        return sum(len(self.manifests.get(k, [])) for k in WARNING_CATEGORIES)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            reconf(encoding="utf-8", errors="replace")


def _to_int(token: str) -> int | None:
    norm = (token or "").translate(_DIGIT_TRANS).strip()
    return int(norm) if norm.isdigit() else None


def _extract_volume_label(json_path: Path, data: dict[str, Any]) -> tuple[int | None, str]:
    stem = json_path.name.split("__", 1)[0]
    m_stem = _VOL_STEM_RE.search(stem)
    if m_stem:
        vol = int(m_stem.group(1))
        return vol, f"vol_{vol}"
    locator = str(data.get("locator") or "")
    m_loc = _LOCATOR_VOL_RE.search(locator)
    if m_loc:
        vol = _to_int(m_loc.group(1))
        if vol is not None:
            return vol, f"vol_{vol}"
    return None, stem or "unknown"


def _strip_marks(text: str) -> str:
    return _DIACRITICS.sub("", text or "")


def _is_bihar_book(book: str) -> bool:
    return book in {"bihar-al-anvar", "bahar-al-anwar"}


def check_pre_qala_missed_opening(hadith: str, mentions: list[dict[str, Any]]) -> dict[str, Any] | None:
    folded = fold(hadith)
    match = _SPEECH_OPEN_RE.search(folded)
    if not match:
        return None
    prefix_folded = folded[: match.start()].strip()
    prefix_words = prefix_folded.split()
    if not prefix_words or _is_isnad_prefix(hadith, prefix_words):
        return None
    evidences = [
        str(m.get("evidence") or "").strip()
        for m in (mentions or [])
        if isinstance(m, dict)
    ]
    if any(ev and _contains(prefix_folded, ev) for ev in evidences):
        return None
    return {
        "opening_preview": prefix_folded[:120],
        "first_speech_verb": match.group(1),
    }


def check_missing_or_bad_headers(data: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    kitab = str(data.get("kitab") or "").strip()
    bab = str(data.get("bab") or "").strip()
    if not kitab:
        reasons.append("empty_kitab")
    else:
        if len(kitab) > 70:
            reasons.append("kitab_too_long")
        folded_k = fold(kitab)
        if "قال" in folded_k or "نقلا" in folded_k:
            reasons.append("kitab_prose")
    if not bab:
        reasons.append("empty_bab")
    else:
        cleaned_bab = re.sub(r"[:.,،؛؟!«»()\s]+$", "", bab)
        last_raw = cleaned_bab.split()[-1] if cleaned_bab.split() else ""
        last_unvoc = _strip_marks(last_raw)
        if last_unvoc in _BAB_DANGLING or fold(last_raw) in _BAB_DANGLING:
            reasons.append("bab_dangling_connector")
    return reasons


def _parse_page_num(locator: str) -> tuple[int | None, int | None]:
    vm = _LOCATOR_VOL_RE.search(locator or "")
    pm = _LOCATOR_PAGE_RE.search(locator or "")
    return (
        _to_int(vm.group(1)) if vm else None,
        _to_int(pm.group(1)) if pm else None,
    )


def check_dangling_cutoff(data: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    hadith = str(data.get("hadith") or "").strip()
    if hadith and hadith[-1] not in _TERMINAL_PUNCT:
        cleaned = re.sub(r"[:.,،؛؟!«»()\s]+$", "", hadith)
        tokens = cleaned.split()
        if tokens:
            last_unvoc = _strip_marks(tokens[-1])
            if last_unvoc in _HADITH_DANGLING:
                reasons.append(f"dangling_end_token:{last_unvoc}")

    page_start = str(data.get("page_start") or "")
    page_end = str(data.get("page_end") or "")
    v1, p1 = _parse_page_num(page_start)
    v2, p2 = _parse_page_num(page_end)
    arabic_pages = [p for p in (data.get("arabic_pages") or []) if str(p).strip()]
    if hadith and not arabic_pages:
        reasons.append("missing_arabic_pages")
    elif p1 is not None and p2 is not None and (v1 == v2 or v1 is None or v2 is None):
        expected = p2 - p1 + 1
        if expected > 1 and len(arabic_pages) < expected:
            reasons.append(f"arabic_pages_mismatch:{len(arabic_pages)}/{expected}")
    return reasons


def check_translation_anomaly(data: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    hadith = str(data.get("hadith") or "").strip()
    fa = str(data.get("hadith_fa") or "").strip()
    en = str(data.get("hadith_en") or "").strip()

    if not fa:
        reasons.append("empty_hadith_fa")
    if not en:
        reasons.append("empty_hadith_en")

    if fa and (fa.startswith("...") or fa.startswith("…") or translation_incomplete(fa)):
        reasons.append("incomplete_fa")
    if en and (en.startswith("...") or en.startswith("…") or translation_incomplete(en)):
        reasons.append("incomplete_en")

    if len(hadith) >= 80:
        if fa and len(fa) < len(hadith) * 0.25:
            reasons.append("fa_too_short")
        elif fa and len(fa) > len(hadith) * 5.5:
            reasons.append("fa_too_long")
        if en and len(en) < len(hadith) * 0.25:
            reasons.append("en_too_short")
        elif en and len(en) > len(hadith) * 5.5:
            reasons.append("en_too_long")

    if _MD_LEAK_RE.search(fa) or _MD_LEAK_RE.search(en):
        reasons.append("leaked_markdown")
    if (
        _FOREIGN_SCRIPT_RE.search(fa)
        or _FOREIGN_SCRIPT_RE.search(en)
        or _AR_RUN_IN_EN_RE.search(en)
        or _EN_RUN_IN_FA_RE.search(fa)
    ):
        reasons.append("non_target_script")
    if _LOOP_RE.search(fa) or _LOOP_RE.search(en):
        reasons.append("translation_looping")
    return reasons


_VALID_MENTION_TYPES = frozenset(
    {"concept", "person", "place", "group", "event", "work"}
)
_VALID_QUOTE_KINDS = frozenset({"quran", "hadith", "other"})


def check_malformed_payload_elements(data: dict[str, Any]) -> list[str]:
    reasons: list[str] = []

    ravis_raw = data.get("ravis")
    if ravis_raw is not None:
        if not isinstance(ravis_raw, list):
            reasons.append("ravis_not_list")
        else:
            for idx, r in enumerate(ravis_raw):
                if not isinstance(r, str) or not r.strip():
                    reasons.append(f"ravis_malformed:{idx}")
                    break

    quotes_raw = data.get("quotes")
    if quotes_raw is not None:
        if not isinstance(quotes_raw, list):
            reasons.append("quotes_not_list")
        else:
            for idx, q in enumerate(quotes_raw):
                if (
                    not isinstance(q, dict)
                    or not isinstance(q.get("text"), str)
                    or not q["text"].strip()
                    or q.get("kind") not in _VALID_QUOTE_KINDS
                ):
                    reasons.append(f"quotes_malformed:{idx}")
                    break

    mentions_raw = data.get("mentions")
    if mentions_raw is not None:
        if not isinstance(mentions_raw, list):
            reasons.append("mentions_not_list")
        else:
            for idx, m in enumerate(mentions_raw):
                if (
                    not isinstance(m, dict)
                    or not isinstance(m.get("text"), str)
                    or not m["text"].strip()
                    or m.get("type") not in _VALID_MENTION_TYPES
                    or (
                        "evidence" in m
                        and not isinstance(m.get("evidence"), str)
                    )
                ):
                    reasons.append(f"mentions_malformed:{idx}")
                    break
    return reasons


def check_sparse_mentions_or_ravis(data: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    hadith = str(data.get("hadith") or "").strip()
    mentions = [m for m in (data.get("mentions") or []) if isinstance(m, dict)]
    ravis = [r for r in (data.get("ravis") or []) if str(r).strip()]
    is_enc = bool(data.get("is_encyclopedic"))

    if len(hadith) > 800 and len(mentions) < 4:
        reasons.append(f"long_hadith_few_mentions:{len(mentions)}")
    if is_enc and len(mentions) < 6:
        reasons.append(f"encyclopedic_few_mentions:{len(mentions)}")

    unvoc = _strip_marks(hadith)
    an_count = len(_AN_CONN_RE.findall(unvoc))
    if not ravis and an_count >= 2:
        reasons.append(f"empty_ravis_with_an_chain:{an_count}")
    return reasons


def check_bihar_secondary_sources_missing(data: dict[str, Any]) -> list[str]:
    hadith = str(data.get("hadith") or "").strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n+", hadith) if p.strip()]
    if len(paras) < 2:
        return []

    existing = {
        str(s).strip()
        for s in (data.get("source_books") or [])
        if str(s).strip()
    }
    primary = str(data.get("source_book") or "").strip()
    if primary:
        existing.add(primary)

    missing: list[str] = []
    for para in paras[1:]:
        _prim, books = extract_bihar_sources("١ ـ " + para)
        for book in books:
            if book not in existing and book not in missing:
                missing.append(book)
        # Also catch inline prose citations like `روى في مقاتل الطالبيين`
        norm_para = _norm_key(para)
        for m in _INLINE_CITE_PREFIX_RE.finditer(norm_para):
            tail = norm_para[m.end() :]
            for title_key in _NORM_EXPLICIT_SORTED:
                if len(title_key) < 6:
                    continue
                if tail == title_key or tail.startswith(title_key + " "):
                    canon = _NORM_EXPLICIT[title_key]
                    if canon not in existing and canon not in missing:
                        missing.append(canon)
                    break
    return missing


def check_structural_link_candidate(data: dict[str, Any]) -> dict[str, Any] | None:
    hadith = str(data.get("hadith") or "").strip()
    rest = _MARKER_PREFIX_RE.sub("", hadith, count=1).strip()
    candidates = [fold(rest)]
    if ":" in rest[:45]:
        candidates.append(fold(rest.split(":", 1)[1].strip()))

    ravis = [r for r in (data.get("ravis") or []) if str(r).strip()]
    for cand in candidates:
        for prefix, edge_type in _STRUCTURAL_PREFIXES:
            if cand.startswith(prefix):
                return {
                    "prefix": prefix,
                    "edge_type": edge_type,
                    "empty_ravis": not bool(ravis),
                }
    return None


def audit_book(book: str, *, output_root: Path) -> BookAuditResult:
    book_dir = output_root / book
    if not book_dir.is_dir():
        raise FileNotFoundError(f"Phase 1 output directory not found: {book_dir}")

    is_bihar = _is_bihar_book(book)
    manifest_keys = list(BLOCKING_CATEGORIES) + ["sparse_mentions_or_ravis"]
    if is_bihar:
        manifest_keys.append("bihar_secondary_sources_missing")
    manifest_keys.append("structural_link_candidates")

    res = BookAuditResult(
        book=book,
        manifests={k: [] for k in manifest_keys},
    )
    vol_counter: Counter[tuple[int, str]] = Counter()

    for json_path in sorted(book_dir.glob("*.json")):
        res.total_files += 1
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            res.parse_errors.append({"path": str(json_path), "error": str(exc)})
            continue

        vol_num, vol_label = _extract_volume_label(json_path, data)
        vol_counter[(vol_num if vol_num is not None else 10**9, vol_label)] += 1

        hadith = str(data.get("hadith") or "")
        mentions = [m for m in (data.get("mentions") or []) if isinstance(m, dict)]
        base_entry = {
            "path": str(json_path.as_posix()),
            "locator": str(data.get("locator") or ""),
            "marker": str(data.get("marker") or ""),
        }

        pre_qala = check_pre_qala_missed_opening(hadith, mentions)
        if pre_qala:
            res.manifests["pre_qala_missed_opening"].append({**base_entry, **pre_qala})

        hdr_reasons = check_missing_or_bad_headers(data)
        if hdr_reasons:
            res.manifests["missing_or_bad_headers"].append(
                {**base_entry, "reasons": hdr_reasons}
            )

        cutoff_reasons = check_dangling_cutoff(data)
        if cutoff_reasons:
            res.manifests["dangling_cutoff"].append(
                {**base_entry, "reasons": cutoff_reasons}
            )

        trans_reasons = check_translation_anomaly(data)
        if trans_reasons:
            res.manifests["translation_anomaly"].append(
                {**base_entry, "reasons": trans_reasons}
            )

        mal_reasons = check_malformed_payload_elements(data)
        if mal_reasons:
            res.manifests["malformed_payload_elements"].append(
                {**base_entry, "reasons": mal_reasons}
            )

        sparse_reasons = check_sparse_mentions_or_ravis(data)
        if sparse_reasons:
            res.manifests["sparse_mentions_or_ravis"].append(
                {**base_entry, "reasons": sparse_reasons}
            )

        if is_bihar:
            missing_srcs = check_bihar_secondary_sources_missing(data)
            if missing_srcs:
                res.manifests["bihar_secondary_sources_missing"].append(
                    {
                        **base_entry,
                        "existing_source_books": list(data.get("source_books") or []),
                        "missing_sources": missing_srcs,
                    }
                )

        struct = check_structural_link_candidate(data)
        if struct:
            res.manifests["structural_link_candidates"].append({**base_entry, **struct})

    res.volume_counts = {
        label: count for (_num, label), count in sorted(vol_counter.items())
    }
    return res


def write_manifests(result: BookAuditResult, *, reports_root: Path) -> Path:
    dest = reports_root / result.book
    dest.mkdir(parents=True, exist_ok=True)
    for issue_key, items in result.manifests.items():
        payload = {
            "book": result.book,
            "issue": issue_key,
            "count": len(items),
            "files": [item["path"] for item in items],
            "items": items,
        }
        (dest / f"{issue_key}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return dest


def _volume_page_units(
    book: str,
    raw_dir: Path,
    stems_needed: set[str],
) -> tuple[dict[str, list[Any]], str | None]:
    try:
        spec = resolve_book(book, raw_dir)
    except Exception as exc:  # noqa: BLE001
        return {}, str(exc)

    by_stem: dict[str, list[Any]] = {}
    for path in spec.files:
        if path.stem in stems_needed:
            by_stem[path.stem] = parse_file(path)
    return by_stem, None


def _lookup_raw_pages(
    units_by_stem: dict[str, list[Any]],
    stem: str,
    data: dict[str, Any],
) -> list[dict[str, str]]:
    units = units_by_stem.get(stem) or []
    if not units:
        return []
    page_start = str(data.get("page_start") or data.get("locator") or "")
    page_end = str(data.get("page_end") or page_start)
    v1, p1 = _parse_page_num(page_start)
    v2, p2 = _parse_page_num(page_end)

    matched: list[dict[str, str]] = []
    if p1 is not None and p2 is not None and (v1 == v2 or v1 is None or v2 is None):
        for unit in units:
            uv, up = _parse_page_num(unit.locator)
            if up is not None and p1 <= up <= p2 and (v1 is None or uv is None or uv == v1):
                matched.append({"locator": unit.locator, "text": unit.text})
    if not matched:
        loc = str(data.get("locator") or "")
        for unit in units:
            if unit.locator == loc or unit.locator == page_start:
                matched.append({"locator": unit.locator, "text": unit.text})
    return matched


def build_sample_pack(
    result: BookAuditResult,
    n: int,
    *,
    output_root: Path,
    raw_dir: Path,
) -> list[dict[str, Any]]:
    if n <= 0:
        return []
    book_dir = output_root / result.book
    all_paths = sorted(book_dir.glob("*.json"))
    if not all_paths:
        return []

    flagged_by_path: dict[str, list[str]] = defaultdict(list)
    for key in BLOCKING_CATEGORIES + WARNING_CATEGORIES:
        for item in result.manifests.get(key, []):
            flagged_by_path[item["path"]].append(key)

    # Stratify into flagged vs clean, grouped by volume so samples span volumes.
    flagged_buckets: dict[str, list[Path]] = defaultdict(list)
    clean_buckets: dict[str, list[Path]] = defaultdict(list)
    for p in all_paths:
        vol_key = p.name.split("__", 1)[0]
        if p.as_posix() in flagged_by_path:
            flagged_buckets[vol_key].append(p)
        else:
            clean_buckets[vol_key].append(p)

    selected: list[Path] = []
    seen: set[Path] = set()

    def _round_robin(buckets: dict[str, list[Path]], quota: int) -> None:
        keys = sorted(buckets.keys())
        idx_map = {k: 0 for k in keys}
        # Pick evenly spaced items within each volume bucket across rounds.
        while len(selected) < quota and any(idx_map[k] < len(buckets[k]) for k in keys):
            for k in keys:
                if len(selected) >= quota:
                    break
                items = buckets[k]
                i = idx_map[k]
                if i < len(items):
                    pick = items[i]
                    idx_map[k] = i + max(1, len(items) // max(1, quota // max(1, len(keys))))
                    if pick not in seen:
                        seen.add(pick)
                        selected.append(pick)

    target_n = min(n, len(all_paths))
    flagged_quota = min(target_n // 2, sum(len(v) for v in flagged_buckets.values()))
    _round_robin(flagged_buckets, flagged_quota)
    _round_robin(clean_buckets, target_n)
    if len(selected) < target_n:
        for p in all_paths:
            if len(selected) >= target_n:
                break
            if p not in seen:
                seen.add(p)
                selected.append(p)

    stems_needed = {p.name.split("__", 1)[0] for p in selected}
    units_by_stem, raw_err = _volume_page_units(result.book, raw_dir, stems_needed)

    pack: list[dict[str, Any]] = []
    for p in selected:
        data = json.loads(p.read_text(encoding="utf-8"))
        stem = p.name.split("__", 1)[0]
        raw_pages = _lookup_raw_pages(units_by_stem, stem, data)
        raw_joined = "\n\n".join(
            f"--- [{rp['locator']}] ---\n{rp['text']}" for rp in raw_pages
        )
        entry: dict[str, Any] = {
            "json_path": p.as_posix(),
            "flagged_issues": flagged_by_path.get(p.as_posix(), []),
            "raw_pages": raw_pages,
            "raw_page_text": raw_joined,
            "extracted": data,
        }
        if raw_err:
            entry["raw_lookup_error"] = raw_err
        pack.append(entry)
    return pack


def write_sample_pack(
    result: BookAuditResult,
    n: int,
    *,
    output_root: Path,
    reports_root: Path,
    raw_dir: Path,
) -> Path:
    pack = build_sample_pack(result, n, output_root=output_root, raw_dir=raw_dir)
    dest = reports_root / result.book / "sample_pack.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(
            {
                "book": result.book,
                "requested": n,
                "count": len(pack),
                "samples": pack,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return dest


def format_summary(results: list[BookAuditResult], *, strict: bool) -> str:
    headers = [
        "Book",
        "Files",
        "PreQala",
        "BadHdr",
        "Cutoff",
        "Trans",
        "BadElem",
        "Sparse",
        "SrcMiss",
        "Struct",
        "Status",
    ]
    aligns = [
        "left",
        "right",
        "right",
        "right",
        "right",
        "right",
        "right",
        "right",
        "right",
        "right",
        "center",
    ]
    rows: list[list[str]] = []
    for r in results:
        src_miss = (
            str(len(r.manifests["bihar_secondary_sources_missing"]))
            if "bihar_secondary_sources_missing" in r.manifests
            else "-"
        )
        failed = r.blocking_total > 0 or (strict and r.warning_total > 0) or bool(r.parse_errors)
        status = "FAIL" if failed else ("WARN" if r.warning_total > 0 else "PASS")
        rows.append(
            [
                r.book,
                str(r.total_files),
                str(len(r.manifests["pre_qala_missed_opening"])),
                str(len(r.manifests["missing_or_bad_headers"])),
                str(len(r.manifests["dangling_cutoff"])),
                str(len(r.manifests["translation_anomaly"])),
                str(len(r.manifests["malformed_payload_elements"])),
                str(len(r.manifests["sparse_mentions_or_ravis"])),
                src_miss,
                str(len(r.manifests["structural_link_candidates"])),
                status,
            ]
        )

    lines = ["=== Phase 1 Pre-Graph Quality Gate Summary ===", *_ascii_table(headers, rows, aligns)]
    for r in results:
        if not r.volume_counts:
            continue
        counts = list(r.volume_counts.values())
        sorted_c = sorted(counts)
        median = sorted_c[len(sorted_c) // 2] if sorted_c else 0
        lines.append(f"\nVolume file counts ({r.book}):")
        vol_rows: list[list[str]] = []
        for vol, cnt in r.volume_counts.items():
            flag = "LOW (<35% median)" if len(counts) >= 3 and median > 0 and cnt < median * 0.35 else ""
            vol_rows.append([vol, str(cnt), flag])
        lines.extend(
            _ascii_table(
                ["Volume", "Files", "Note"],
                vol_rows,
                ["left", "right", "left"],
            )
        )
    return "\n".join(lines)


def _discover_books(output_root: Path) -> list[str]:
    if not output_root.is_dir():
        return []
    return sorted(p.name for p in output_root.iterdir() if p.is_dir())


def run_gate(
    *,
    books: list[str],
    output_root: Path,
    reports_root: Path,
    raw_dir: Path,
    strict: bool = False,
    sample_pack: int = 0,
) -> tuple[int, list[BookAuditResult]]:
    results: list[BookAuditResult] = []
    for book in books:
        res = audit_book(book, output_root=output_root)
        write_manifests(res, reports_root=reports_root)
        if sample_pack > 0:
            write_sample_pack(
                res,
                sample_pack,
                output_root=output_root,
                reports_root=reports_root,
                raw_dir=raw_dir,
            )
        results.append(res)

    print(format_summary(results, strict=strict))
    print(f"\nManifests written under: {reports_root.as_posix()}")

    has_failure = any(
        r.blocking_total > 0 or (strict and r.warning_total > 0) or bool(r.parse_errors)
        for r in results
    )
    return (1 if has_failure else 0), results


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Read-only Pre-Graph Quality Gate auditor for Phase 1 JSONs."
    )
    parser.add_argument("--book", help="Catalog book id under data/output/phase1/")
    parser.add_argument(
        "--all-books",
        action="store_true",
        help="Scan all book directories under data/output/phase1/.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail (non-zero exit) on warning categories as well as blocking issues.",
    )
    parser.add_argument(
        "--sample-pack",
        type=int,
        default=0,
        help="Export N stratified (raw page + extracted JSON) pairs to sample_pack.json.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_DIR / "phase1",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--reports-root",
        type=Path,
        default=DATA_DIR / "reports" / "audit_gate",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_EPUBS_DIR,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)

    if args.all_books:
        books = _discover_books(args.output_root)
        if not books:
            print(f"No book directories found under {args.output_root}", file=sys.stderr)
            return 1
    elif args.book:
        books = [args.book]
    else:
        parser.error("Pass either --book <id> or --all-books")

    code, _ = run_gate(
        books=books,
        output_root=args.output_root,
        reports_root=args.reports_root,
        raw_dir=args.raw_dir,
        strict=args.strict,
        sample_pack=args.sample_pack,
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
