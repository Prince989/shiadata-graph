"""Turn parsed units into pipeline-specific Gemini inputs."""

from __future__ import annotations

import re
from collections.abc import Iterator

from src.extractors.epub_parser import ParsedUnit
from src.extractors.txt_parser import is_ayah_locator

# ASCII N-  (al-Kafi, al-Khisal). Eastern digits are reserved for Wasa'il headers
# so that "١ ـ باب" / "١ ـ الكافي ٢ : ٤٦٤" are not treated as new hadiths.
_DIGIT = r"[0-9\u0660-\u0669\u06F0-\u06F9]"
_DASH = r"[-–—ـ]"

HADITH_START_RE = re.compile(
    rf"^(?:(?P<kafi>[0-9]+\s*[-–—])|(?P<wasail>\[\s*{_DIGIT}+\s*\]\s*{_DIGIT}+\s*{_DASH}))",
    re.MULTILINE,
)

# Kulayni headings and Folklib colophons are not matn. A last `N -` on a page
# used to run to the banner, so hadith 9 swallowed the next باب and hadith 5
# swallowed "تم كتاب العشرة" plus the editor's thanks.
_NUMBER_PREFIX = r"(?:[٠-٩0-9]{1,4}\s*[ـ\-–—]\s*)?"
_HEADING_LINE = re.compile(
    rf"^{_NUMBER_PREFIX}(?:كِتَابُ|كتاب|بَابُ|بَابٌ|باب)(?:\s|$)"
)
_COLOPHON_LINE = re.compile(
    r"^(?:"
    r"(?:تَمَّ|تم)\s+(?:كِتَابُ|كتاب)|"
    r"\(?\s*هذا آخر|"
    r"شكر\s+و\s+تقدير|"
    r"أقد[ّ]?م شكري|"
    r"على أكبر الغفار|"
    r"\(فى تأييد|"
    r"قد كن[ّ]?ا وعدنا"
    r")"
)
_EDITORIAL_PAGE = re.compile(
    r"شكر\s+و\s+تقدير|"
    r"(?:تَمَّ|تم)\s+(?:كِتَابُ|كتاب)|"
    r"هذا آخر|"
    r"فى تأييد|"
    r"قد كن[ّ]?ا وعدنا|"
    r"أقد[ّ]?م شكري|"
    r"العلّامة الطباطبائي"
)
_MAX_HEADING_JOIN = 2
_MAX_NUMBERED_BAB_JOIN = 10
_MAX_HEADING_CHARS = 120
_NUMBERED_BAB_HEAD = re.compile(
    r"^[٠-٩0-9]{1,4}\s*[ـ\-–—]\s*(?:بَابُ|بَابٌ|باب)(?:\s|$)"
)

_MIN_HADITH_CHARS = 20

# Folklib editor notes: [1] / [١] at line start. Python `\d` matches Arabic
# digits, and Wasa'il vol. 1 prints the narration id the same way with no
# space: `[٥١٥] ٦ ـ`. That is a hadith start, not a note — swallowing it
# deleted the narration and left the previous hadith open for hundreds of pages.
_FOOTNOTE_LINE = re.compile(r"^[ \t]*\[(\d{1,3})\]")
_INLINE_FOOTNOTE_REF = re.compile(
    rf"\[(\d{{1,3}})\](?!\s*{_DIGIT}+\s*{_DASH})"
)
_HARKAT = re.compile(r"[\u064B-\u0652]")
_NOTE_CONTINUATION = re.compile(
    r"^(أي|اى|في بعض|مضمون|و السبب|والسبب|أي خروجه|و في بعض)",
)
_EDITOR_ASIDE = re.compile(
    r"(يحتمل|تمثيلية|رحمه الل|رضوان الل|الظاهر أنّ?ه|في بعض النسخ|"
    r"يعني الرسوخ|المداقة|الشأن بالهمزة|قال الفيض|اتّحاد الرجلين|"
    r"ابن بندار|\( ?آت\))"
)


def _harakat_count(text: str) -> int:
    return len(_HARKAT.findall(text or ""))


def _footnote_opener(line: str):
    """Footnote `[1]` / `[١]` at line start, never a Wasa'il hadith header."""
    stripped = (line or "").strip()
    if not stripped or HADITH_START_RE.match(stripped):
        return None
    return _FOOTNOTE_LINE.match(line) or _FOOTNOTE_LINE.match(stripped)


def _looks_like_matn_resume(stripped: str) -> bool:
    if not stripped:
        return False
    if HADITH_START_RE.match(stripped):
        return True
    if _footnote_opener(stripped) or _NOTE_CONTINUATION.match(stripped):
        return False
    if _EDITOR_ASIDE.search(stripped):
        return False
    # One shadda on اللّه is not enough — folklib asides mention Allah constantly.
    if re.match(r"^[\u0600-\u06FF]", stripped) and _harakat_count(stripped) >= 4:
        return True
    return False


def _drop_editor_aside_lines(text: str) -> str:
    kept: list[str] = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped and _EDITOR_ASIDE.search(stripped) and _harakat_count(stripped) < 4:
            continue
        kept.append(line)
    return "\n".join(kept)


def _quote_delta(text: str) -> int:
    return text.count("«") - text.count("»")


def iter_line_roles(text: str) -> Iterator[tuple[str, str, str | None]]:
    """Yield (line, role, note_number) for every line, role in {"matn", "note"}.

    Single source of truth for where an editor footnote starts and stops. Both
    the stripper and the Qur'an-reference reader consume this, so they can never
    disagree about which lines are matn -- a disagreement is exactly how footnote
    text reached the citation scanner and produced a verse attributed to a
    hadith that never quoted it.

    Guillemet balance is tracked across a note because the harakat heuristic
    cannot survive a footnote that quotes vocalized Qur'an. Page 12 of al-Kafi 1
    has one: note [3] quotes «مِنْ شَرِّ الْوَسْواسِ الْخَنَّاسِ…», whose 27
    harakat sail past the threshold, so the note was declared finished mid-quote
    and both the rest of the verse and the editor's following sentence were
    appended to hadith 11's matn.

    Blank lines never end a note: this corpus double-spaces every line, so a
    note's own body is always separated from its opening by one.
    """
    in_note = False
    note_number: str | None = None
    quote_depth = 0
    for line in (text or "").splitlines():
        stripped = line.strip()
        opener = _footnote_opener(line)
        if opener:
            in_note = True
            note_number = opener.group(1)
            quote_depth = max(0, _quote_delta(stripped))
            yield line, "note", note_number
            continue
        if in_note:
            if not stripped:
                yield line, "note", note_number
                continue
            if HADITH_START_RE.match(stripped):
                in_note = False
                note_number = None
                quote_depth = 0
                yield line, "matn", None
                continue
            if quote_depth <= 0 and _looks_like_matn_resume(stripped):
                in_note = False
                note_number = None
                yield line, "matn", None
                continue
            quote_depth = max(0, quote_depth + _quote_delta(stripped))
            yield line, "note", note_number
            continue
        yield line, "matn", None


def strip_folklib_footnotes(text: str) -> str:
    """Drop editor footnotes ([1] أي …) and leftover inline [n] markers from matn."""
    out = [line for line, role, _ in iter_line_roles(text) if role == "matn"]
    joined = _drop_editor_aside_lines("\n".join(out))
    joined = _INLINE_FOOTNOTE_REF.sub("", joined)
    joined = re.sub(r"\s*\( ?آت\)", "", joined)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


_KITAB_START_LINE = re.compile(
    rf"^{_NUMBER_PREFIX}(?:كِتَابُ|كتاب)(?:\s|$)"
)
_KITAB_INLINE_PROSE = re.compile(
    r"[()«»:]"
    r"|(?:^|\s)(?:نقلا|قال|روى|روي|عنه|بإسناده|باسناده|وهي|وهو|ويتلوه|"
    r"بحمد\s+الله|الحمد\s+لله|صلى\s+الله|صلّى\s+الله|باب)(?:\s|$)"
)


def _heading_candidate(stripped: str) -> bool:
    if not stripped or len(stripped) > _MAX_HEADING_CHARS:
        return False
    if not _HEADING_LINE.match(stripped):
        return False
    if _KITAB_START_LINE.match(stripped):
        if _KITAB_INLINE_PROSE.search(stripped):
            return False
    if re.search(r"[،.؛!؟]", stripped):
        return False
    return True


def _colophon_line(stripped: str) -> bool:
    return bool(stripped and _COLOPHON_LINE.match(stripped))


# Istibsar prints the narration as `١ ـ أخبرني`. The same digits open a Wasa'il
# chapter (`١ ـ باب …`) or a cross-reference (`١ ـ الكافي ٢ : ٤٦٤`,
# `[٥٤] ٥٥ ـ التهذيب ج ١`). Those are not narrations.
_EASTERN_HADITH_START = re.compile(
    rf"^(?P<eastern>[٠-٩]{{1,4}}\s*{_DASH})(?P<rest>.*)$"
)
# Tahdhib al-Ahkam prints `(١) ١ ـ ما أخبرني`. The parentheses are the
# local count; the following number is the narration.
_TAHDHIB_HADITH_START = re.compile(
    rf"^(?P<tahdhib>\(\s*{_DIGIT}+\s*\)\s*{_DIGIT}+\s*{_DASH})"
)
_CITATION_TAIL = re.compile(
    r"^(?:في\s+)?(?:التهذيب|الكافي|الفقيه|الاستبصار|الوسائل|أخرجه)\b"
)
_BOOK_PAGE_REF_RE = re.compile(
    rf"^(?:[^:\n]{{2,55}}:\s*{_DIGIT}+(?:\s*[|،,\-ـ]\s*{_DIGIT}+)*\.?\s*|[^:\n]{{2,40}}:\s*)$"
)
# Majlisi commentary blocks in Bihar al-Anwar (and chapter Quranic preambles /
# parenthesized/starred bab headings). Only active when `split_commentary=True`
# so Wasa'il al-Shia / al-Kafi behavior remains 100% unchanged.
_COMMENTARY_LINE = re.compile(
    r"^(?:بيان|أقول|اقول|توضيح|إيضاح|ايضاح|تذنيب|تبيين)"
    r"(?:\s+(?:و\s*)?(?:توضيح|بيان))?"
    r"\s*(?:[:：]|(?=\s+(?:قوله|اعلم|المراد|أن|ان)\b))"
)
_BIHAR_STRUCT_LINE = re.compile(
    r"^(?:"
    r"\*\s*[\(«]"
    r"|[\(«]\s*(?:باب|أبواب|ابواب)\b"
    r"|(?:الايات|الآيات|تفسير)\s*[:：]"
    r"|باب\s+[٠-٩0-9]+"
    r")"
)


def _commentary_or_bihar_struct(stripped: str) -> bool:
    return bool(
        stripped
        and (_COMMENTARY_LINE.match(stripped) or _BIHAR_STRUCT_LINE.match(stripped))
    )


def _citation_core(stripped: str) -> str:
    """Drop the repeated `[٤٠٦] ٤٠٧ ـ` prefixes and leave the words after them."""
    core = re.sub(rf"\[\s*{_DIGIT}+\s*\]", " ", stripped or "")
    core = re.sub(rf"(?:{_DIGIT}+\s*{_DASH}\s*)+", " ", core)
    core = re.sub(r"\s+", " ", core).strip()
    return re.sub(rf"^(?:{_DIGIT}+\s+)+", "", core).strip()


def _is_citation_tail(rest: str) -> bool:
    core = _citation_core(rest)
    return bool(_CITATION_TAIL.match(core) or re.match(r"^ج\s+" + _DIGIT, core))


def _is_eastern_citation_tail(rest: str) -> bool:
    """Unbracketed `٨ ـ المقنع : ٩٠.` / `١ ـ قرب الإسناد : ١٢٨.` page-ref notes."""
    core = _citation_core(rest)
    return bool(_is_citation_tail(rest) or _BOOK_PAGE_REF_RE.match(core))


def _is_bihar_citation_tail(rest: str) -> bool:
    """In Bihar, `١٦ ـ الكافي ، عن ...` is a full narration, not a cross-ref."""
    core = _citation_core(rest)
    return bool(re.match(r"^ج\s+" + _DIGIT, core))


def _citation_line(stripped: str, *, split_commentary: bool = False) -> bool:
    """A numbered Tahdhib/Kafi cross-reference, not a narration."""
    if not stripped:
        return False
    if HADITH_START_RE.match(stripped) or _TAHDHIB_HADITH_START.match(stripped):
        return _is_citation_tail(stripped)
    if _EASTERN_HADITH_START.match(stripped):
        if split_commentary:
            return _is_bihar_citation_tail(stripped)
        return _is_eastern_citation_tail(stripped)
    return False


def _header_without_words(stripped: str) -> bool:
    """`[٥٢٦] ٥٢٧ ـ ٥٢٨ ـ ٥٢٩` with the book title wrapped onto the next line."""
    if not (
        HADITH_START_RE.match(stripped)
        or _EASTERN_HADITH_START.match(stripped)
        or _TAHDHIB_HADITH_START.match(stripped)
    ):
        return False
    core = _citation_core(stripped)
    return core == "" or bool(re.fullmatch(rf"{_DIGIT}+", core))


def _citation_continuation(stripped: str) -> bool:
    text = (stripped or "").lstrip("ـ-–—* ").strip()
    if not text:
        return False
    return bool(
        _is_citation_tail(text)
        or re.match(rf"^ج\s+{_DIGIT}", text)
        or re.match(rf"^(?:\|\s*{_DIGIT}|{_DIGIT}+\s*[،,|])", text)
    )


def _start_token(stripped: str, *, split_commentary: bool = False) -> str | None:
    tahdhib = _TAHDHIB_HADITH_START.match(stripped)
    if tahdhib:
        if _is_citation_tail(stripped[tahdhib.end() :]):
            return None
        return tahdhib.group("tahdhib").strip()
    match = HADITH_START_RE.match(stripped)
    if match:
        if match.group("wasail") and _is_citation_tail(stripped[match.end() :]):
            return None
        return (match.group("kafi") or match.group("wasail") or match.group(0)).strip()
    eastern = _EASTERN_HADITH_START.match(stripped)
    if not eastern:
        return None
    if _HEADING_LINE.match(stripped):
        return None
    tail_fn = (
        _is_bihar_citation_tail if split_commentary else _is_eastern_citation_tail
    )
    if tail_fn(eastern.group("rest")):
        return None
    return eastern.group("eastern").strip()


def _apply_heading_title(title: str, kitab: str, bab: str) -> tuple[str, str]:
    if _HEADING_LINE.match(title) and re.match(
        rf"^{_NUMBER_PREFIX}(?:كِتَابُ|كتاب)(?:\s|$)", title
    ):
        return title, ""
    return kitab, title


def split_page_structure_ex(
    text: str,
    kitab: str = "",
    bab: str = "",
    *,
    split_commentary: bool = False,
) -> tuple[str, list[tuple[str, str, str, str]], bool]:
    """Leading matn, (token, body, kitab, bab) starts, and ends_in_hadith flag.

    When `split_commentary=True` (Bihar al-Anwar), Majlisi commentary lines
    (`بيان:`, `أقول:`, `توضيح:`, `إيضاح:`, `تذنيب:`) and Bihar chapter markers
    close any preceding hadith and enter `struct` mode so commentary never leaks
    into `matn` or `leading`, and `ends_in_hadith` is False when the page ends
    inside commentary or a heading.
    """
    lines = (text or "").splitlines()
    leading_lines: list[str] = []
    starts: list[tuple[str, str, str, str]] = []
    mode = "leading"
    token: str | None = None
    body_lines: list[str] = []
    heading_join = 0
    heading_title = ""
    heading_numbered_bab = False
    cur_kitab, cur_bab = kitab, bab
    if split_commentary:
        from src.extractors.classification import _is_bihar_toc_page, bihar_heading_at

        toc_page = _is_bihar_toc_page(text)
    else:
        bihar_heading_at = None
        toc_page = False

    def flush_hadith() -> None:
        nonlocal token, body_lines
        if token is None:
            return
        body = "\n".join(body_lines).strip()
        if body:
            starts.append((token, body, cur_kitab, cur_bab))
        token = None
        body_lines = []

    def commit_heading() -> None:
        nonlocal heading_join, heading_title, heading_numbered_bab, cur_kitab, cur_bab
        if heading_title:
            cur_kitab, cur_bab = _apply_heading_title(
                re.sub(r"\s+", " ", heading_title).strip(), cur_kitab, cur_bab
            )
        heading_join = 0
        heading_title = ""
        heading_numbered_bab = False

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        start = (
            _start_token(stripped, split_commentary=split_commentary)
            if stripped
            else None
        )
        if stripped and _citation_line(stripped, split_commentary=split_commentary):
            i += 1
            if not split_commentary:
                while i < len(lines) and (
                    not lines[i].strip() or _citation_continuation(lines[i].strip())
                ):
                    i += 1
            continue
        if stripped and _header_without_words(stripped):
            nxt = i + 1
            while nxt < len(lines) and not lines[nxt].strip():
                nxt += 1
            if nxt < len(lines) and _citation_continuation(lines[nxt].strip()):
                i = nxt + 1
                while i < len(lines) and (
                    not lines[i].strip() or _citation_continuation(lines[i].strip())
                ):
                    i += 1
                continue
        if start:
            commit_heading()
            if mode == "hadith":
                flush_hadith()
            mode = "hadith"
            token = start
            body_lines = [line]
            i += 1
            continue
        if split_commentary and stripped and re.fullmatch(rf"{_DIGIT}{{1,3}}", stripped):
            nxt = i + 1
            while nxt < len(lines) and not lines[nxt].strip():
                nxt += 1
            if nxt < len(lines) and (
                _commentary_or_bihar_struct(lines[nxt].strip())
                or _heading_candidate(lines[nxt].strip())
                or (
                    not toc_page
                    and bihar_heading_at is not None
                    and bihar_heading_at(lines, nxt) is not None
                )
            ):
                if mode == "hadith":
                    flush_hadith()
                mode = "struct"
                commit_heading()
                i += 1
                continue
        if split_commentary and stripped and not toc_page and bihar_heading_at is not None:
            parsed_bihar = bihar_heading_at(lines, i)
            if parsed_bihar is not None:
                commit_heading()
                if mode == "hadith":
                    flush_hadith()
                mode = "struct"
                level, title, i = parsed_bihar
                if level == "kitab":
                    cur_kitab, cur_bab = title, ""
                else:
                    cur_bab = title
                continue
        if split_commentary and stripped and _commentary_or_bihar_struct(stripped):
            if mode == "hadith":
                flush_hadith()
            mode = "struct"
            commit_heading()
            i += 1
            continue
        if stripped and (_colophon_line(stripped) or _heading_candidate(stripped)):
            if mode == "hadith":
                flush_hadith()
            mode = "struct"
            if _heading_candidate(stripped):
                heading_title = stripped
                heading_numbered_bab = bool(_NUMBERED_BAB_HEAD.match(stripped))
                heading_join = (
                    _MAX_NUMBERED_BAB_JOIN if heading_numbered_bab else _MAX_HEADING_JOIN
                )
            else:
                commit_heading()
            i += 1
            continue
        if heading_join > 0 and stripped:
            if (
                _colophon_line(stripped)
                or _heading_candidate(stripped)
                or _footnote_opener(stripped)
                or re.match(r"^(?:أقول|اقول|بيان|توضيح)\s*:", stripped)
                or (heading_numbered_bab and re.search(r"[؛!؟]", stripped))
                or (not heading_numbered_bab and re.search(r"[،.؛!؟:]", stripped))
            ):
                commit_heading()
                continue
            heading_title = f"{heading_title} {stripped}"
            heading_join -= 1
            if heading_join == 0 or (
                heading_numbered_bab and re.search(r"[.:]\s*$", stripped)
            ):
                commit_heading()
            i += 1
            continue
        if heading_join > 0 and not stripped:
            i += 1
            continue
        if mode == "leading":
            leading_lines.append(line)
        elif mode == "hadith":
            body_lines.append(line)
        i += 1
    commit_heading()
    leading = "\n".join(leading_lines).strip()
    ends_in_hadith = mode == "hadith" or (mode == "leading" and bool(leading))
    if mode == "hadith":
        flush_hadith()
    return leading, starts, ends_in_hadith


def split_page_structure(
    text: str,
    kitab: str = "",
    bab: str = "",
    *,
    split_commentary: bool = False,
) -> tuple[str, list[tuple[str, str, str, str]]]:
    """Leading matn (continuation) plus (token, body, kitab, bab) starts.

    Headings and colophons are not part of any body. A باب between 9 - and 1 -
    closes 9, updates bab, and 1 inherits the new chapter.
    """
    leading, starts, _ = split_page_structure_ex(
        text, kitab, bab, split_commentary=split_commentary
    )
    return leading, starts


def page_prefix_and_starts(
    text: str, *, split_commentary: bool = False
) -> tuple[str, list[tuple[str, str]]]:
    """Split a page into leading text (before the first numbered start) and starts.

    Unlike split_hadith_page, the prefix is kept: on a continuation page it is the
    rest of the previous hadith, not a bab title to drop. Headings/colophons are
    stripped from both the prefix and each body.
    """
    leading, starts = split_page_structure(text, split_commentary=split_commentary)
    return leading, [(token, body) for token, body, _k, _b in starts]


def split_hadith_page(
    text: str, *, split_commentary: bool = False
) -> list[tuple[str, str]]:
    """Return (start_token, body) for each numbered hadith; drop prefix and short bodies."""
    _, starts = page_prefix_and_starts(text, split_commentary=split_commentary)
    return [(token, body) for token, body in starts if len(body) >= _MIN_HADITH_CHARS]


def is_editorial_page(text: str) -> bool:
    """True for afterword / thanks / Tabataba'i dumps, not a hadith page.

    A real hadith page may *end* with `تم كتاب…`; those markers in the prefix
    (before any numbered start) mean the page is apparatus, not matn.
    """
    stripped = (text or "").strip()
    if not stripped or not _EDITORIAL_PAGE.search(stripped):
        return False
    leading, _starts = split_page_structure(stripped)
    return bool(_EDITORIAL_PAGE.search(leading or stripped[:500]))


def next_page_continues(
    next_text: str | None, *, split_commentary: bool = False
) -> bool:
    """True if the following page still belongs to the hadith that ended the previous page."""
    if not next_text or not next_text.strip():
        return False
    leading, starts = page_prefix_and_starts(
        next_text, split_commentary=split_commentary
    )
    if leading and _EDITORIAL_PAGE.search(leading):
        return False
    if not starts:
        return bool(leading) if split_commentary else not _EDITORIAL_PAGE.search(next_text)
    return bool(leading)


def _is_footnote_page(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return True
    footnoteish = sum(1 for ln in lines if _footnote_opener(ln))
    return footnoteish >= max(1, len(lines) // 2)


def hadith_units(
    units: list[ParsedUnit], *, split_commentary: bool = False
) -> list[ParsedUnit]:
    """One Gemini unit per printed page. Intro pages before the first numbered
    hadith are skipped; continuation pages after that stay their own units.
    """
    # Local imports: both modules read HADITH_START_RE / iter_line_roles from
    # here, so importing them at module scope would be circular.
    from src.extractors.classification import attach_sections
    from src.extractors.quran_refs import page_quran_refs

    # Sections are resolved over the unfiltered volume, in reading order: a
    # heading can sit on a page this function is about to drop, and the bab it
    # opens still governs every page after it.
    units = attach_sections(units, bihar=split_commentary)

    refined: list[ParsedUnit] = []
    started = False
    for unit in units:
        raw = unit.text.strip()
        text = strip_folklib_footnotes(raw)
        if not text or _is_footnote_page(text):
            continue
        # Read citations off the raw page: this is the only place that still has
        # both the footnote bodies and the inline [n] markers linking them to a
        # hadith. `text` has had both deleted.
        refs = page_quran_refs(raw)
        if started and is_editorial_page(text):
            continue
        pieces = split_hadith_page(text, split_commentary=split_commentary)
        if pieces:
            started = True
            refined.append(
                ParsedUnit(
                    locator=unit.locator,
                    text=text,
                    source_path=unit.source_path,
                    quran_refs=refs,
                    kitab=unit.kitab,
                    bab=unit.bab,
                )
            )
            continue
        if started and len(text) >= _MIN_HADITH_CHARS:
            refined.append(
                ParsedUnit(
                    locator=unit.locator,
                    text=text,
                    source_path=unit.source_path,
                    quran_refs=refs,
                    kitab=unit.kitab,
                    bab=unit.bab,
                )
            )
    return refined


def tafsir_ayah_units(units: list[ParsedUnit]) -> list[ParsedUnit]:
    ayah = [u for u in units if is_ayah_locator(u.locator)]
    return ayah if ayah else units


# Al-Mizan section heads sit at line start: بيان, بحث روايتى, بحث فلسفى, …
# Folklib also opens the riwayat block as "رواياتى درباره …" with no
# "بحث روايتى" line. "حديثى از امام رضا" is a subheading inside that
# block and must not start a new unit. "بحث پيرامون كلمه" is prose.
_TAFSIR_HEADING = re.compile(
    r"^(?:بيان\b|"
    r"(?:يك\s+)?بحث\s+"
    r"(?:روايت[ىی]|فلسف[ىی]|تاريخ[ىی]|علم[ىی]|اخلاق[ىی]|اجتماع[ىی])"
    r"|روايات[ىی]\b"
    r"|روايت[ىی]\s+(?:از|درباره|در\s+باره|در\s+ذيل)"
    r")",
    re.MULTILINE,
)

_DUMP_TITLE = re.compile(r"^آيات?\s+\d+")
_DUMP_NUMBERED = re.compile(r"^\d{1,3}\s*[-–—]")
_DUMP_TRAILING_N = re.compile(r"\(\s*\d{1,3}\s*\)\s*$")
_PERSIAN_LETTERS = re.compile(r"[پچژگ]")


def _strong_mizan_dump_line(line: str) -> bool:
    s = (line or "").strip()
    if not s:
        return False
    return bool(
        _DUMP_TITLE.match(s) or _DUMP_NUMBERED.match(s) or _DUMP_TRAILING_N.search(s)
    )


def _weak_mizan_dump_line(line: str) -> bool:
    """Arabic mushaf lines after a dump has already started (no ayah number)."""
    s = (line or "").strip()
    if not s or _PERSIAN_LETTERS.search(s):
        return False
    squashed = re.sub(r"\s+", "", s)
    return 2 <= len(squashed) <= 80


def strip_mizan_mushaf_dump(text: str) -> str:
    """Drop the opening reprint of the banner's ayahs, keep Tabatabai's prose.

    Folklib reprints Arabic + Persian of the range, then commentary. Some
    banners never use a بيان line until later (or open with سبب ابتداء).
    Dropping everything before the first heading would delete real tafsir.
    """
    source = text or ""
    lines = source.splitlines()
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i >= len(lines):
        return source
    first = lines[i].strip()
    if not (
        _strong_mizan_dump_line(first)
        or first.startswith("بسم")
        or first.startswith("آيات")
    ):
        return source
    hits = 0
    last_dump = i - 1
    for j in range(i, len(lines)):
        s = lines[j].strip()
        if not s:
            continue
        if _strong_mizan_dump_line(s) or (hits and _weak_mizan_dump_line(s)) or (
            hits == 0 and s.startswith("بسم")
        ):
            hits += 1
            last_dump = j
            continue
        if hits >= 3 and _looks_interpretive(s):
            break
        if hits:
            last_dump = j
    if hits < 3:
        return source
    rest = "\n".join(lines[last_dump + 1 :]).strip()
    return rest if rest else source


def _looks_interpretive(line: str) -> bool:
    s = (line or "").strip()
    if len(s) < 40:
        return False
    if _DUMP_TRAILING_N.search(s) or _DUMP_NUMBERED.match(s) or _DUMP_TITLE.match(s):
        return False
    return bool(_PERSIAN_LETTERS.search(s)) or "مى" in s or "است" in s


def _section_label(heading: str, seen: dict[str, int]) -> str:
    line = (heading or "").strip().split("\n", 1)[0]
    line = re.sub(r"^يك\s+", "", line)
    if line.startswith("بيان"):
        kind = "بيان"
    elif re.match(r"بحث\s+روايت[ىی]", line) or line.startswith("روايات") or re.match(
        r"روايت[ىی]\s+(?:از|درباره|در\s+باره|در\s+ذيل)", line
    ):
        kind = "بحث روايتى"
    elif re.match(r"بحث\s+فلسف[ىی]", line):
        kind = "بحث فلسفى"
    elif re.match(r"بحث\s+تاريخ[ىی]", line):
        kind = "بحث تاريخى"
    elif re.match(r"بحث\s+علم[ىی]", line):
        kind = "بحث علمى"
    elif re.match(r"بحث\s+اخلاق[ىی]", line):
        kind = "بحث اخلاقى"
    elif re.match(r"بحث\s+اجتماع[ىی]", line):
        kind = "بحث اجتماعى"
    else:
        kind = line[:40] or "قسمت"
    seen[kind] = seen.get(kind, 0) + 1
    return kind if seen[kind] == 1 else f"{kind} {seen[kind]}"


def mizan_commentary_body(text: str) -> str:
    """Text used for verse matching: mushaf dump gone, start at first heading."""
    stripped = strip_mizan_mushaf_dump(text or "")
    match = _TAFSIR_HEADING.search(stripped)
    if match:
        return stripped[match.start() :]
    return stripped


def split_mizan_sections(unit: ParsedUnit) -> list[ParsedUnit]:
    """One Gemini unit per بيان / بحث / رواياتى block inside an ayah-range banner.

    The opening mushaf reprint is dropped. Prose before the first heading
    (سبب ابتداء, unlabeled tafsir) stays on the first section.
    """
    text = strip_mizan_mushaf_dump(unit.text or "")
    matches = list(_TAFSIR_HEADING.finditer(text))
    if not matches:
        if text.strip() and text.strip() != (unit.text or "").strip():
            return [
                ParsedUnit(
                    locator=f"{unit.locator} | بيان",
                    text=text,
                    source_path=unit.source_path,
                )
            ]
        return [unit]
    seen: dict[str, int] = {}
    parts: list[ParsedUnit] = []
    preamble = text[: matches[0].start()].strip()
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.start() : end].strip()
        if i == 0 and preamble:
            body = f"{preamble}\n\n{body}"
        if not body:
            continue
        label = _section_label(match.group(0), seen)
        locator = f"{unit.locator} | {label}"
        parts.append(
            ParsedUnit(
                locator=locator,
                text=body,
                source_path=unit.source_path,
            )
        )
    return parts or [unit]


def tafsir_section_units(units: list[ParsedUnit]) -> list[ParsedUnit]:
    out: list[ParsedUnit] = []
    for unit in tafsir_ayah_units(units):
        out.extend(split_mizan_sections(unit))
    return out


def pack_history(
    units: list[ParsedUnit],
    pages_per_call: int,
    max_chars: int,
) -> list[ParsedUnit]:
    packed: list[ParsedUnit] = []
    buf: list[ParsedUnit] = []
    size = 0
    for unit in units:
        next_size = size + len(unit.text)
        if buf and (len(buf) >= pages_per_call or next_size > max_chars):
            packed.append(_merge(buf))
            buf = []
            size = 0
        buf.append(unit)
        size += len(unit.text)
    if buf:
        packed.append(_merge(buf))
    return packed


def _merge(group: list[ParsedUnit]) -> ParsedUnit:
    first = group[0]
    last = group[-1]
    locator = first.locator if first.locator == last.locator else f"{first.locator} … {last.locator}"
    text = "\n\n".join(u.text for u in group)
    return ParsedUnit(locator=locator, text=text, source_path=first.source_path)
