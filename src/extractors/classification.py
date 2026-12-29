"""Recover the book's own topical classification: kitab -> bab -> hadith.

Al-Kafi is already a classified corpus. Kulayni grouped every narration under a
kitab and a bab, and those headings are printed in the source text -- 69 of them
in volume 1, 278 in volume 2. Inheriting them costs nothing, needs no model, and
cannot hallucinate.

This matters because it makes connectivity independent of extraction quality.
Whatever the model does or does not emit for a given hadith, every narration in
كتاب العقل و الجهل still shares one high-frequency node with the other thirty-odd
in that kitab. The LLM's semantic_nodes become an enrichment on top of a graph
that is already connected, instead of the only thing holding it together.
"""

from __future__ import annotations

import logging
import re

from src.extractors.chunkers import HADITH_START_RE, iter_line_roles
from src.extractors.epub_parser import ParsedUnit

logger = logging.getLogger(__name__)

# Wasa'il numbers every bab and closes the line with a colon:
#     ١ ـ باب وجوب العبادات الخمس :
# Requiring the line to START with باب, and rejecting any line containing a
# colon, made all 11,805 of its headings invisible -- the single richest topical
# index in the corpus, silently skipped by two characters of regex.
_NUMBER_PREFIX = r"(?:[٠-٩0-9]{1,4}\s*[ـ\-–—]\s*)?"
# The keyword may be the whole line. al-Kafi's typesetter prints `بَابُ` alone
# and the subject on the next line, which `_join_wrapped` is built to reassemble
# -- but it never ran, because requiring whitespace after the keyword meant the
# first line did not look like a heading in the first place. Volume 1 yielded 65
# headings instead of roughly 200, and `باب فرض العلم و وجوب طلبه` -- the chapter
# that gives the corpus طلب العلم at all -- was among the invisible ones.
_KITAB = re.compile(rf"^{_NUMBER_PREFIX}(?:كِتَابُ|كتاب)(?:\s|$)")
_BAB = re.compile(rf"^{_NUMBER_PREFIX}(?:بَابُ|باب)(?:\s|$)")
# The separator is optional here: `clean_heading` strips tatweel, so by the time
# a title reaches `heading_topic` the `١ ـ باب` has already become `١ باب`.
_HEADING_PREFIX = re.compile(
    r"^(?:[٠-٩0-9]{1,4}\s*[ـ\-–—]?\s*)?(?:كِتَابُ|كتاب|بَابُ|باب)(?:\s+|$)"
)

# Prose that merely begins with the word "kitab" is not a heading. Real headings
# are bare noun phrases: no sentence punctuation, and short. The preface line
# "كتاب الحجّة و إن لم نكمّله على استحقاقه، لأنّا كرهنا..." is the case this
# rejects, along with footnote glosses like "باب منع أي مشى. و يطلق على...".
# A TRAILING colon is punctuation of the heading itself, not of a sentence.
_SENTENCE_PUNCT = re.compile(r"[،.؛!؟:]")
_BAB_STOP_PUNCT = re.compile(r"[؛!؟]")
_BAB_END_PUNCT = re.compile(r"[.:]\s*$")
_TRAILING_COLON = re.compile(r"\s*:\s*$")
_MAX_HEADING_CHARS = 120
_MAX_NUMBERED_BAB_CHARS = 500
_MAX_NUMBERED_BAB_LINES = 10
_NUMBERED_BAB = re.compile(
    r"^[٠-٩0-9]{1,4}\s*[ـ\-–—]\s*(?:بَابُ|بَابٌ|باب)(?:\s|$)"
)
_KITAB_DISALLOWED = re.compile(r"[()«»:]")
_KITAB_PROSE_WORDS = re.compile(
    r"(?:^|\s)(?:نقلا|قال|روى|روي|عنه|باسناده|وهي|وهو|ويتلوه|"
    r"بحمد\s+الله|الحمد\s+لله|صلى\s+الله|عز\s*و\s*جل|"
    r"لسماحه|ايه\s+الله|من\s+كتاب|في\s+كتاب|كتاب|باب)(?:\s|$)"
)
_HADITH_NUM_START = re.compile(
    r"^(?:[0-9]+\s*[-–—]|\[\s*[0-9\u0660-\u0669\u06F0-\u06F9]+\s*\]\s*[0-9\u0660-\u0669\u06F0-\u06F9]+\s*[-–—ـ]|\(\s*[0-9\u0660-\u0669]+\s*\)\s*[0-9\u0660-\u0669]+\s*[-–—ـ])"
)
_COMMENTARY_OR_NOTE = re.compile(
    r"^(?:\[\d{1,3}\]|(?:بيان|أقول|اقول|توضيح)\s*:)"
)

# Footnote markers ride along on heading lines ("بَابُ النَّوَادِرِ [1]"), and an
# unterminated one can survive the line break.
_MARKER = re.compile(r"\s*\[\d{0,3}\]?\s*$")
# The basmala opens a kitab on the line after its title; it is not part of it.
_BASMALA = re.compile(r"^(?:بِسْمِ|بسم)\b")

# Headings wrap mid-phrase in this edition, and not always at a conjunction:
# al-Kafi 2 prints "بَابُ طِينَةِ" on one line and "الْمُؤْمِنِ وَ الْكَافِرِ" on the
# next. What is reliable is the layout -- nothing stands between a heading and
# its first numbered hadith except the rest of the heading -- so the title
# absorbs following lines until a hadith start, another heading, or the cap.
_MAX_JOINED_LINES = 2

# Babs named "miscellany" carry no topic and must not become a bucket key --
# every volume has one and they would merge unrelated narrations.
_EMPTY_TOPICS = ("النوادر", "نوادر")

# A long kitab is printed across several volumes, and the publisher stamps the
# division into the title: `كتاب الصلاة القسم الثالث`. Wasa'il also titles the
# fihrist that opens or closes a volume `كتاب الحج فهرس`. Neither the part
# number nor the word fihrist names a subject -- they are apparatus -- and
# leaving them attached forged five parents (الصلاة القسم الثالث/الرابع/الخامس,
# الطهارة القسم الثاني, الحج فهرس) out of books the corpus already had under
# their real names. Stripping them merges those spans onto the one kitab they
# always were.
#
# A trailing bare conjunction is the same kind of damage from the other end: a
# title that wrapped mid-phrase where `_join_wrapped` could not follow it, as in
# the fihrist row `كتاب الفرائض و` whose المواريث sits past a page number. No
# Arabic noun phrase ends in a dangling و, so the truncation is recoverable
# without guessing what was cut off.
_APPARATUS = re.compile(r"\s*(?:القسم\s+\S+|فهرست?)\s*$")
_DANGLING_CONJUNCTION = re.compile(r"\s+و\s*$")

# Bihar al-Anwar heading support (isolated behind `bihar=True` so Wasa'il,
# al-Kafi, and al-Khisal classification remain completely untouched).
_BIHAR_WRAPPED_LINE = re.compile(r"^(?:\*\s*[\(«]|[\(«])")
_BIHAR_WRAPPER_EDGES = re.compile(r"^[\s\*\(\)«»/]+|[\s\*\(\)«»/]+$")
_BIHAR_KITAB_COLOPHON = re.compile(
    r"^(كتاب\s+[^:：]{2,60}?)\s*[:：]\s*وهو\s+المجلد\b"
)
_BIHAR_ABWAB_TO_KITAB = (
    ("ابواب العلم", "كتاب العلم"),
)
_BIHAR_TOC_PAGE = re.compile(
    r"فهرست\s+الكتب|فهرست\s+ما\s+في\s+هذا\s+الجزء|فهرس\s+الجزء|\.{5,}"
)
_BIHAR_TOC_LINE = re.compile(
    r"\.{4,}|وفيه\s*\.?\s*[٠-٩0-9]+\s*(?:حديث|احاديث|أحاديث)|"
    r"^\*?\s*[\(«]?\s*فهرست?\b"
)
_BIHAR_BAB_START = re.compile(r"^(?:بَابُ|بَابٌ|باب)(?:\s|$)")
_BIHAR_KITAB_START = re.compile(r"^(?:كِتَابُ|كتاب)(?:\s|$)")
_BIHAR_STOP_LINE = re.compile(
    r"^(?:[٠-٩0-9]{1,4}\s*[ـ\-–—]|"
    r"(?:الايات|الآيات|تفسير)\s*[:：]|"
    r"(?:بيان|أقول|اقول|توضيح|إيضاح|ايضاح|تذنيب)\s*[:：]|"
    r"بسم\b|\[\s*\d+\s*\])"
)
_BIHAR_PROSE_START = re.compile(
    r"^(?:قال|روى|روي|حدثنا|أخبرنا|اخبرنا|عن)\b"
)
_BIHAR_BAB_PROSE_WORDS = re.compile(
    r"(?:^|\s)(?:نقلا|قال|روى|روي|عنه|باسناده|وهي|وهو|ويتلوه|مثله)(?:\s|$)"
)
_BIHAR_TRIVIAL_WRAPPED = re.compile(r"^(?:[عص]|آت|[٠-٩0-9]+)$")

# Majlisi's original Mujallad/Kitab divisions span multiple printed volumes in
# the 110-volume edition (Vol 2 continues كتاب العلم from Vol 1 p. 162, Vol 4
# continues كتاب التوحيد from Vol 3, etc.). Seeding by volume ensures single-
# volume calls still carry the active kitab.
_BIHAR_VOLUME_KITAB: list[tuple[range, str]] = [
    (range(2, 3), "كتاب العلم"),
    (range(3, 5), "كتاب التوحيد"),
    (range(5, 9), "كتاب العدل والمعاد"),
    (range(9, 11), "كتاب الاحتجاجات والمناظرات وجوامع العلوم"),
    (range(11, 15), "كتاب النبوة"),
    (range(15, 23), "كتاب تاريخ نبينا وأحواله"),
    (range(23, 28), "كتاب الإمامة"),
    (range(28, 35), "كتاب الفتن"),
    (range(35, 43), "كتاب تاريخ أمير المؤمنين"),
    (range(43, 46), "كتاب تاريخ فاطمة والحسن والحسين"),
    (range(46, 49), "كتاب تاريخ الباقر والصادق والكاظم"),
    (range(49, 51), "كتاب تاريخ الرضا والجواد والهادي والعسكري"),
    (range(51, 54), "كتاب الغيبة"),
    (range(57, 67), "كتاب السماء والعالم"),
    (range(67, 73), "كتاب الإيمان والكفر ومكارم الأخلاق"),
]


def bihar_initial_kitab(source_path: str | None) -> str:
    """Return the active Bihar kitab at the start of `source_path`, if known."""
    match = re.search(r"bihar-al-anvar-(\d+)\.txt$", str(source_path or ""))
    if not match:
        return ""
    vol = int(match.group(1))
    for span, title in _BIHAR_VOLUME_KITAB:
        if vol in span:
            return title
    return ""


def _strip_bihar_wrappers(line: str) -> str:
    text = _BIHAR_WRAPPER_EDGES.sub("", (line or "").strip())
    text = text.replace("‌", "")
    text = re.sub(r"^(باب|كتاب)([٠-٩0-9]+)", r"\1 \2", text)
    return re.sub(r"\s+", " ", text).strip()


def _normalize_plain(text: str) -> str:
    plain = _strip_marks(text)
    return (
        plain.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
    )


def _is_bihar_toc_page(text: str) -> bool:
    if not text:
        return False
    if _BIHAR_TOC_PAGE.search(text):
        return True
    toc_lines = sum(1 for ln in text.splitlines() if _BIHAR_TOC_LINE.search(ln.strip()))
    return toc_lines >= 2


def bihar_heading_at(lines: list[str], start: int) -> tuple[str, str, int] | None:
    """Parse a Bihar `kitab` or `bab` heading at `lines[start]`, joining wrapped subtitles."""
    raw = (lines[start] or "").strip()
    if not raw or _BIHAR_TOC_LINE.search(raw) or _BIHAR_STOP_LINE.match(raw):
        return None
    if HADITH_START_RE.match(raw) or _HADITH_NUM_START.match(raw) or _COMMENTARY_OR_NOTE.match(raw):
        return None

    colophon = _BIHAR_KITAB_COLOPHON.match(raw)
    if colophon:
        title = re.sub(r"\s+", " ", colophon.group(1)).strip()
        return ("kitab", title, start + 1)

    wrapped = bool(_BIHAR_WRAPPED_LINE.match(raw))
    inner = _strip_bihar_wrappers(raw)
    if not inner:
        return None
    plain_inner = _normalize_plain(inner)

    # Specific Bihar `أبواب ...` sections that open a distinct catalog kitab
    # (e.g. `(أبواب العلم وآدابه وأنواعه وأحكامه)` -> `كتاب العلم`).
    if wrapped:
        for prefix, kitab_title in _BIHAR_ABWAB_TO_KITAB:
            if plain_inner.startswith(prefix):
                return ("kitab", kitab_title, start + 1)

    if _BIHAR_KITAB_START.match(inner):
        if len(inner) > _MAX_HEADING_CHARS:
            return None
        if not wrapped and (_SENTENCE_PUNCT.search(raw) or _KITAB_DISALLOWED.search(raw)):
            return None
        if wrapped and (":" in inner or "؟" in inner or "؛" in inner):
            return None
        topic = heading_topic(inner)
        if topic and _names_a_book(topic):
            return ("kitab", re.sub(r"\s+", " ", inner).strip(), start + 1)
        return None

    if not _BIHAR_BAB_START.match(inner):
        return None

    if not wrapped:
        if len(raw) > _MAX_HEADING_CHARS:
            return None
        if _BAB_STOP_PUNCT.search(raw) or ":" in raw or "،" in raw:
            return None
        if _BIHAR_BAB_PROSE_WORDS.search(plain_inner):
            return None

    title = inner.rstrip(".").strip()
    has_words = bool(
        re.sub(r"^(?:بَابُ|بَابٌ|باب)(?:\s+[٠-٩0-9]+)?", "", title).strip()
    )
    index = start + 1
    joined = 0
    while joined < 6 and index < len(lines):
        nxt = (lines[index] or "").strip()
        if not nxt:
            index += 1
            continue
        if (
            _BIHAR_TOC_LINE.search(nxt)
            or _BIHAR_STOP_LINE.match(nxt)
            or HADITH_START_RE.match(nxt)
            or _HADITH_NUM_START.match(nxt)
            or _COMMENTARY_OR_NOTE.match(nxt)
        ):
            break
        nxt_wrapped = bool(_BIHAR_WRAPPED_LINE.match(nxt)) or nxt.startswith("*")
        nxt_inner = _strip_bihar_wrappers(nxt)
        if not nxt_inner or _BIHAR_TRIVIAL_WRAPPED.match(nxt_inner):
            if has_words or not re.fullmatch(r"[٠-٩0-9]+", nxt_inner):
                break
        if _BIHAR_BAB_START.match(nxt_inner) or _BIHAR_KITAB_START.match(nxt_inner):
            if not (nxt_wrapped and "كتاب" in nxt_inner and not has_words):
                if not (nxt_wrapped and not _BIHAR_BAB_START.match(nxt_inner)):
                    break
        if nxt_wrapped:
            if len(title) + len(nxt_inner) > _MAX_NUMBERED_BAB_CHARS:
                break
            title = f"{title} {nxt_inner.rstrip('.').strip()}".strip()
            has_words = True
            joined += 1
            index += 1
            continue
        # Unwrapped line right after a bare `(باب N)` / `*(باب)*` (e.g. Vol 3 p. 152).
        if has_words:
            break
        if _BIHAR_PROSE_START.match(nxt) or "[" in nxt or "]" in nxt:
            break
        if re.fullmatch(r"[٠-٩0-9]+", nxt_inner):
            title = f"{title} {nxt_inner}".strip()
            joined += 1
            index += 1
            continue
        if len(title) + len(nxt_inner) > _MAX_NUMBERED_BAB_CHARS:
            break
        title = f"{title} {nxt_inner.rstrip('.').strip()}".strip()
        has_words = True
        joined += 1
        index += 1
        break

    clean_title = re.sub(r"\s+", " ", title).strip()
    return ("bab", clean_title, index)


def _strip_marks(text: str) -> str:
    return re.sub(r"[ـً-ٟۖ-ۭ]", "", text or "")


def _names_a_book(topic: str) -> bool:
    """True when the words after كتاب form a title rather than a sentence.

    كتاب is also an ordinary noun -- a letter, a scripture, a written thing --
    and prose using it that way was opening spurious books mid-volume, each one
    stealing the babs of the real kitab it interrupted: `كتاب اللَّه حقّ` ("the
    Book of God is truth") took 26, `كتاب جليل و إذا فيه` ("a magnificent book,
    and therein...") took 36, and wrapped citations like `كتاب ( الإقبال )
    نقلا من كتاب ( الجعفريات ) وهي ألف حديث بإسناد واحد عظيم الشأن` poisoned
    hundreds of Wasa'il narrations.

    A title is a definite noun phrase. It is definite itself (الصلاة) or is the
    head of an annexation to a definite noun (فضل العلم, معاني الأخبار), and
    every later word is definite too, conjoined, or governed by a preposition.
    A bare indefinite word in final position is a predicate, which is what makes
    the line a sentence.
    """
    if not topic or _KITAB_DISALLOWED.search(topic):
        return False
    plain = _strip_marks(topic)
    plain = (
        plain.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
    )
    if _KITAB_PROSE_WORDS.search(plain):
        return False
    words = _strip_marks(topic).split()
    if not words or len(words) > 8:
        return False
    annexed = len(words) > 1 and words[1].startswith("ال")
    if not words[0].startswith("ال") and not annexed:
        return False
    last = words[-1]
    if len(words) > 1 and not last.startswith(("ال", "و", "ب", "ل", "ف")):
        return False
    return True


def _looks_like_heading(text: str, *, allow_bare_kitab: bool = False) -> bool:
    if not text or len(text) > _MAX_HEADING_CHARS:
        return False
    if not (_KITAB.match(text) or _BAB.match(text)):
        return False
    if _KITAB.match(text):
        if _SENTENCE_PUNCT.search(text) or _KITAB_DISALLOWED.search(text):
            return False
        topic = heading_topic(text)
        if not topic:
            return allow_bare_kitab
        return _names_a_book(topic)
    if _SENTENCE_PUNCT.search(_TRAILING_COLON.sub("", text)):
        return False
    return True


def heading_topic(title: str) -> str:
    """The heading with its number, its كتاب/باب word and its colon removed.

    `١ ـ باب وجوب العبادات الخمس :` becomes `وجوب العبادات الخمس`, which is the
    part that names a subject.
    """
    text = _TRAILING_COLON.sub("", clean_heading(title))
    text = _HEADING_PREFIX.sub("", text).strip()
    text = _APPARATUS.sub("", text).strip()
    return _DANGLING_CONJUNCTION.sub("", text).strip()


def is_empty_topic(heading: str) -> bool:
    """True for بَابُ النَّوَادِرِ and friends: a heading that names no subject."""
    plain = _strip_marks(heading)
    return any(word in plain for word in _EMPTY_TOPICS)


def _join_wrapped(lines: list[str], start: int) -> tuple[str, int]:
    """Reassemble a heading split across lines by the typesetter."""
    title = lines[start].strip()
    is_kitab = bool(_KITAB.match(title))
    is_numbered_bab = bool(_NUMBERED_BAB.match(title))
    max_lines = _MAX_NUMBERED_BAB_LINES if is_numbered_bab else _MAX_JOINED_LINES
    max_chars = _MAX_NUMBERED_BAB_CHARS if is_numbered_bab else _MAX_HEADING_CHARS
    consumed = 0
    index = start + 1
    while consumed < max_lines and index < len(lines):
        nxt = lines[index].strip()
        if not nxt:
            index += 1
            continue
        if (
            HADITH_START_RE.match(nxt)
            or _HADITH_NUM_START.match(nxt)
            or _looks_like_heading(nxt, allow_bare_kitab=True)
            or _COMMENTARY_OR_NOTE.match(nxt)
        ):
            break
        if _BASMALA.match(_strip_marks(nxt)):
            break
        if is_kitab:
            if (
                _SENTENCE_PUNCT.search(nxt)
                or _KITAB_DISALLOWED.search(nxt)
                or re.match(r"^فهرست?\b", nxt)
            ):
                break
            candidate_topic = heading_topic(f"{title} {nxt}")
            if not _names_a_book(candidate_topic):
                break
        elif is_numbered_bab:
            if _BAB_STOP_PUNCT.search(nxt):
                break
        else:
            if _SENTENCE_PUNCT.search(nxt):
                break
        if len(title) + len(nxt) > max_chars:
            break
        title = f"{title} {nxt}"
        consumed += 1
        index += 1
        if is_numbered_bab and _BAB_END_PUNCT.search(nxt):
            break
    return clean_heading(title), index


def clean_heading(title: str) -> str:
    """Drop footnote residue and the zero-width joiner this edition leaves behind."""
    text = _MARKER.sub("", (title or "").strip())
    text = text.replace("‌", "").replace("ـ", "")
    return re.sub(r"\s+", " ", text).strip()


def page_headings(text: str, *, bihar: bool = False) -> list[tuple[str, str]]:
    """(level, title) for each heading on this page, in order.

    Only matn lines are considered: a heading-shaped line inside a footnote is
    the editor glossing a bab title, not the bab itself.

    The fihrist pages are read like any other. They are dense -- a Wasa'il index
    lists 300-odd bab titles in a dozen pages -- but they are the book's own
    table of contents, grouped under the book's own kitab, and for the volumes
    whose body headings this parser cannot see they are the only record of those
    chapters at all: dropping them cost Wasa'il vol 4 all but two of its 181
    titles, and cost the catalog seven real parents (الرهن, الضمان, الوصية,
    المزارعة والمساقاة among them) to remove one malformed one.
    """
    if bihar and _is_bihar_toc_page(text):
        return []
    matn = [line for line, role, _ in iter_line_roles(text) if role == "matn"]
    found: list[tuple[str, str]] = []
    index = 0
    while index < len(matn):
        if bihar:
            parsed = bihar_heading_at(matn, index)
            if parsed is not None:
                level, title, index = parsed
                found.append((level, title))
                continue
            index += 1
            continue
        stripped = matn[index].strip()
        if not _looks_like_heading(stripped, allow_bare_kitab=True):
            index += 1
            continue
        title, index = _join_wrapped(matn, index)
        if _KITAB.match(title):
            if _names_a_book(heading_topic(title)):
                found.append(("kitab", title))
        else:
            found.append(("bab", title))
    return found


def attach_sections(
    units: list[ParsedUnit],
    *,
    bihar: bool = False,
    initial_kitab: str = "",
    initial_bab: str = "",
) -> list[ParsedUnit]:
    """Stamp every unit with the kitab and bab in force at that point.

    A heading applies from where it is printed until the next one of the same or
    higher level, so this is a running scan over the volume in reading order. A
    new kitab clears the current bab.
    """
    out: list[ParsedUnit] = []
    kitab = initial_kitab or (
        bihar_initial_kitab(units[0].source_path) if bihar and units else ""
    )
    bab = initial_bab
    for unit in units:
        incoming_kitab, incoming_bab = kitab, bab
        for level, title in page_headings(unit.text, bihar=bihar):
            if level == "kitab":
                kitab, bab = title, ""
                logger.info("kitab: %s", title)
            else:
                bab = title
        out.append(
            ParsedUnit(
                locator=unit.locator,
                text=unit.text,
                source_path=unit.source_path,
                quran_refs=unit.quran_refs,
                kitab=incoming_kitab,
                bab=incoming_bab,
            )
        )
    return out


def section_nodes(kitab: str, bab: str) -> list[dict]:
    """The classification as graph nodes, skipping topic-free headings."""
    nodes: list[dict] = []
    if kitab and not is_empty_topic(kitab):
        nodes.append({"node": kitab, "type": "kitab"})
    if bab and not is_empty_topic(bab):
        nodes.append({"node": bab, "type": "bab"})
    return nodes
