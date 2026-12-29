"""Deterministic original-source extraction for Bihar al-Anwar.

Allama al-Majlisi opens almost every narration in Bihar al-Anwar with a
siglum (symbol) or short book title between the hadith number and the first
colon (or comma before the isnad), as defined in Volume 1, Chapter 3
(الفصل الثالث في بيان الرموز).
"""

from __future__ import annotations

import re

_DIGIT = r"[0-9\u0660-\u0669\u06F0-\u06F9]"
_DASH = r"[-–—ـ]"
_HEADER_RE = re.compile(
    rf"^(?:{_DIGIT}+\s*{_DASH}\s*)(?P<rest>.+)$"
)
_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_HONORIFIC_RE = re.compile(
    r"(?:\(\s*(?:ع|ص|عج|س|ره|عليه\s+السلام)\s*\)|(?<=\s)[789/:](?=\s|$))"
)

# Official symbols from Bihar al-Anwar Vol. 1, Muqaddimah Ch. 3 (pp. 46-48),
# normalized via _norm_key().
SYMBOL_TO_BOOK: dict[str, str] = {
    # Saduq works
    "ن": "عيون أخبار الرضا",
    "ع": "علل الشرائع",
    "ك": "كمال الدين وتمام النعمة",
    "يد": "التوحيد",
    "ل": "الخصال",
    "لي": "أمالي الصدوق",
    "ثو": "ثواب الأعمال وعقاب الأعمال",
    "مع": "معاني الأخبار",
    "هد": "الهداية",
    "عد": "الاعتقادات",
    # Kutub Arba'a
    "كا": "الكافي",
    "يب": "تهذيب الأحكام",
    "صا": "الاستبصار",
    "يه": "من لا يحضره الفقيه",
    # Other classical primary sources (Ch. 3)
    "ب": "قرب الإسناد",
    "ير": "بصائر الدرجات",
    "ما": "أمالي الطوسي",
    "غط": "غيبة الطوسي",
    "مصبا": "مصباح المتهجد",
    "شا": "الإرشاد",
    "جا": "أمالي المفيد",
    "ختص": "الاختصاص",
    "مل": "كامل الزيارات",
    "سن": "المحاسن",
    "فس": "تفسير القمي",
    "شي": "تفسير العياشي",
    "م": "التفسير المنسوب للإمام العسكري",
    "ضه": "روضة الواعظين",
    "عم": "إعلام الورى",
    "مكا": "مكارم الأخلاق",
    "ج": "الاحتجاج",
    "قب": "مناقب آل أبي طالب",
    "كشف": "كشف الغمة",
    "ف": "تحف العقول",
    "مد": "العمدة",
    "نص": "كفاية الأثر",
    "نبه": "تنبيه الخاطر",
    "نهج": "نهج البلاغة",
    "طب": "طب الأئمة",
    "صح": "صحيفة الرضا",
    "ضا": "فقه الرضا",
    "يج": "الخرائج والجرائح",
    "ص": "قصص الأنبياء",
    "ضوء": "ضوء الشهاب",
    "طا": "أمان الأخطار",
    "شف": "كشف اليقين",
    "يف": "الطرائف",
    "قيه": "الدروع الواقية",
    "فتح": "فتح الأبواب",
    "نجم": "كتاب النجوم",
    "جم": "جمال الأسبوع",
    "قل": "إقبال الأعمال",
    "تم": "فلاح السائل",
    "مهج": "مهج الدعوات",
    "صبا": "مصباح الزائر",
    "حه": "فرحة الغري",
    "كنز": "كنز جامع الفوائد وتأويل الآيات الظاهرة",
    "غو": "غوالي اللئالي",
    "جع": "جامع الأخبار",
    "ني": "غيبة النعماني",
    "فض": "الروضة في الفضائل",
    "مص": "مصباح الشريعة",
    "قبس": "قبس المصباح",
    "ط": "الصراط المستقيم",
    "خص": "منتخب البصائر",
    "سر": "السرائر",
    "ق": "الكتاب العتيق الغروي",
    "كش": "رجال الكشي",
    "جش": "فهرست النجاشي",
    "بشا": "بشارة المصطفى",
    "ين": "كتابي الحسين بن سعيد",
    "عين": "العيون والمحاسن",
    "غر": "غرر الحكم ودرر الكلم",
    "كف": "مصباح الكفعمي",
    "لد": "البلد الأمين",
    "قضا": "قضاء الحقوق",
    "محص": "التمحيص",
    "عده": "عدة الداعي",
    "جنه": "جنة الأمان",
    "منها": "المنهاج",
    "د": "العدد القوية",
    "يل": "الفضائل",
    "فر": "تفسير فرات بن إبراهيم",
    "عا": "دعائم الإسلام",
}

# Common explicit book titles Majlisi writes without sigla (normalized).
EXPLICIT_BOOK_TITLES: dict[str, str] = {
    "الكافي": "الكافي",
    "التهذيب": "تهذيب الأحكام",
    "الاستبصار": "الاستبصار",
    "الفقيه": "من لا يحضره الفقيه",
    "من لا يحضره الفقيه": "من لا يحضره الفقيه",
    "العلل": "علل الشرائع",
    "علل الشرائع": "علل الشرائع",
    "عيون اخبار الرضا": "عيون أخبار الرضا",
    "التوحيد": "التوحيد",
    "الخصال": "الخصال",
    "معاني الاخبار": "معاني الأخبار",
    "ثواب الاعمال": "ثواب الأعمال وعقاب الأعمال",
    "كمال الدين": "كمال الدين وتمام النعمة",
    "اكمال الدين": "كمال الدين وتمام النعمة",
    "قرب الاسناد": "قرب الإسناد",
    "بصائر الدرجات": "بصائر الدرجات",
    "الاحتجاج": "الاحتجاج",
    "الارشاد": "الإرشاد",
    "الاختصاص": "الاختصاص",
    "المحاسن": "المحاسن",
    "مكارم الاخلاق": "مكارم الأخلاق",
    "كشف الغمه": "كشف الغمة",
    "تحف العقول": "تحف العقول",
    "نهج البلاغه": "نهج البلاغة",
    "الخرائج": "الخرائج والجرائح",
    "الخرائج والجرائح": "الخرائج والجرائح",
    "تفسير القمي": "تفسير القمي",
    "تفسير علي بن ابراهيم": "تفسير القمي",
    "تفسير العياشي": "تفسير العياشي",
    "تفسير فرات": "تفسير فرات بن إبراهيم",
    "مجمع البيان": "مجمع البيان",
    "نوادر الراوندي": "نوادر الراوندي",
    "دعوات الراوندي": "الدعوات للراوندي",
    "منيه المريد": "منية المريد",
    "كنز الكراجكي": "كنز الفوائد للكراجكي",
    "كنز الفوائد": "كنز الفوائد للكراجكي",
    "الدره الباهره": "الدرة الباهرة",
    "مصباح الانوار": "مصباح الأنوار",
    "مصباح": "المصباح",
    "المصباح": "المصباح",
    "البلد الامين": "البلد الأمين",
    "اقبال الاعمال": "إقبال الأعمال",
    "مهج الدعوات": "مهج الدعوات",
    "تاريخ بغداد": "تاريخ بغداد",
    "مقاتل الطالبيين": "مقاتل الطالبيين",
    "امالي الصدوق": "أمالي الصدوق",
    "امالي الطوسي": "أمالي الطوسي",
    "امالي المفيد": "أمالي المفيد",
    "روضة الواعظين": "روضة الواعظين",
    "روضه الواعظين": "روضة الواعظين",
    "اعلام الورى": "إعلام الورى",
    "اعلام الوري": "إعلام الورى",
    "كامل الزيارة": "كامل الزيارات",
    "كامل الزيارات": "كامل الزيارات",
    "كفاية الاثر": "كفاية الأثر",
    "كفايه الاثر": "كفاية الأثر",
    "غوالي اللئالي": "غوالي اللئالي",
    "غرر الحكم": "غرر الحكم ودرر الكلم",
    "جامع الاخبار": "جامع الأخبار",
    "بشاره المصطفي": "بشارة المصطفى",
    "رجا ل الكشي": "رجال الكشي",
    "رجال الكشي": "رجال الكشي",
    "توحيد المفضل": "توحيد المفضل",
    "طب الرضا": "طب الرضا",
    "طب النبي": "طب النبي",
    "الصحيفه السجاديه": "الصحيفة السجادية",
    "الصحيفة السجادية": "الصحيفة السجادية",
    "الغيبه": "الغيبة",
    "الغيبة": "الغيبة",
    "اسرار آل محمد": "كتاب سليم بن قيس",
    "سليم بن قيس": "كتاب سليم بن قيس",
    "كتاب سليم": "كتاب سليم بن قيس",
    "عيون المعجزات": "عيون المعجزات",
    "ارشاد القلوب": "إرشاد القلوب",
    "العيون": "عيون أخبار الرضا",
    "البصائر": "بصائر الدرجات",
    "منتخب البصائر": "منتخب البصائر",
    "المناقب": "مناقب آل أبي طالب",
    "النهج": "نهج البلاغة",
    "العياشي": "تفسير العياشي",
    "الدر المنثور": "الدر المنثور",
    "التفسير": "التفسير",
    "تفسير الامام": "التفسير المنسوب للإمام العسكري",
    "القصص": "قصص الأنبياء",
    "قصص الراوندي": "قصص الأنبياء للراوندي",
    "قصص الانبياء": "قصص الأنبياء",
    "الاقبال": "إقبال الأعمال",
    "الكشي": "رجال الكشي",
    "عدة الداعي": "عدة الداعي",
    "عده الداعي": "عدة الداعي",
    "مجالس الشيخ": "أمالي الطوسي",
    "مجالس ابن الشيخ": "أمالي ابن الشيخ الطوسي",
    "مجالس المفيد": "أمالي المفيد",
    "كنزالفوائد للكراجكي": "كنز الفوائد للكراجكي",
    "كنز الفوائد للكراجكي": "كنز الفوائد للكراجكي",
    "مشارق انوار اليقين": "مشارق أنوار اليقين",
    "ثواب الاعمال وعقاب الاعمال": "ثواب الأعمال وعقاب الأعمال",
    "الشهاب": "الشهاب في الحكم والأمثال",
    "اصول الكافي": "الكافي",
    "فضائل شهر رمضان": "فضائل الأشهر الثلاثة",
    "فضائل الاشهر الثلاثة": "فضائل الأشهر الثلاثة",
    "مجالس المؤمنين": "مجالس المؤمنين",
    "فقه الرضا": "فقه الرضا",
    "دعائم الاسلام": "دعائم الإسلام",
}

_DITTO_HEADS = (
    "منه",
    "ومنه",
    "منها",
    "ومنها",
    "من الكتاب المذكور",
    "ومن الكتاب المذكور",
)

_NON_SOURCE_HEADS = (
    "اقول",
    "قال",
    "وقال",
    "روي",
    "وروي",
    "حدثنا",
    "اخبرنا",
    "عن ",
    "وعن ",
    "بهذا الاسناد",
    "وبهذا الاسناد",
    "باسناده",
    "وباسناده",
    "في روايه",
    "ومنه",
    "منه",
    "في حديث",
    "ايضا",
)


def _norm_key(text: str) -> str:
    s = _DIACRITICS_RE.sub("", text or "")
    s = _HONORIFIC_RE.sub(" ", s)
    s = (
        s.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ى", "ي")
        .replace("ی", "ي")
        .replace("ک", "ك")
        .replace("ة", "ه")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
    )
    return re.sub(r"\s+", " ", s).strip()


_NORM_SYMBOLS: dict[str, str] = {_norm_key(k): v for k, v in SYMBOL_TO_BOOK.items()}
_NORM_EXPLICIT: dict[str, str] = {_norm_key(k): v for k, v in EXPLICIT_BOOK_TITLES.items()}
_NORM_EXPLICIT_SORTED: tuple[str, ...] = tuple(
    sorted(_NORM_EXPLICIT, key=len, reverse=True)
)
_AUTHOR_SUFFIX_RE = re.compile(
    r"\s+ل(?:ل)?(?:صدوق|صفار|طوسي|مفيد|كراجكي|راوندي|طبرسي|مجلسي|كليني|شيخ|سعد\s+بن\s+عبد\s*الله|علي\s+بن\s+ابراهيم|ابن\s+شهراشوب|قاضي|سيد)\b.*$"
)


def is_ditto_source(body: str) -> bool:
    """True when a Bihar narration opens with `منه` / `ومنه` / `ومن الكتاب المذكور`."""
    first_line = ""
    for line in (body or "").splitlines():
        s = line.strip()
        if s:
            first_line = s
            break
    if not first_line:
        return False
    match = _HEADER_RE.match(first_line)
    if not match:
        return False
    rest = match.group("rest").strip()
    head = rest.split(":", 1)[0].strip() if ":" in rest[:45] else rest.split("،", 1)[0].strip()
    norm_head = _norm_key(head)
    return any(
        norm_head == d or norm_head.startswith(d + " ")
        for d in _DITTO_HEADS
    )


def _lookup_source_token(token: str) -> str:
    key = _norm_key(token)
    if not key:
        return ""
    if key in _NORM_SYMBOLS:
        return _NORM_SYMBOLS[key]
    if key in _NORM_EXPLICIT:
        return _NORM_EXPLICIT[key]
    stripped_author = _AUTHOR_SUFFIX_RE.sub("", key).strip()
    if stripped_author and stripped_author in _NORM_EXPLICIT:
        return _NORM_EXPLICIT[stripped_author]
    for prefix in ("من ", "من كتاب ", "في ", "في كتاب ", "كتاب "):
        if key.startswith(prefix):
            sub = key[len(prefix) :].strip()
            if sub in _NORM_EXPLICIT:
                return _NORM_EXPLICIT[sub]
            sub_auth = _AUTHOR_SUFFIX_RE.sub("", sub).strip()
            if sub_auth and sub_auth in _NORM_EXPLICIT:
                return _NORM_EXPLICIT[sub_auth]
    return ""


def extract_bihar_sources(body: str) -> tuple[str, list[str]]:
    """Return `(primary_source_book, all_source_books)` from a Bihar hadith opening.

    Returns `("", [])` when the opening has no recognizable Majlisi siglum or
    known book title (e.g., `٧ ـ وقال الصادق :` or `١٩ ـ أقول : ...`), allowing
    LLM fallback extraction to supply `source_book` if present in the matn.
    """
    first_line = ""
    for line in (body or "").splitlines():
        s = line.strip()
        if s:
            first_line = s
            break
    if not first_line:
        return "", []
    match = _HEADER_RE.match(first_line)
    if not match:
        return "", []
    rest = match.group("rest").strip()
    if not rest:
        return "", []

    # 1. If a comma appears early before explicit book title(s) (e.g.
    # `الفقيه ، عن كامل قال : ...` or `العيون ، والعلل ، في خبر ...`), match
    # explicit titles before `قال :` can mask them. Never short-circuit on a
    # siglum here because `لى ، ن :` separates multiple sigla with `،`.
    if "،" in rest[:65]:
        comma_parts = [p.strip() for p in rest[:80].split("،")]
        bc_norm = _norm_key(comma_parts[0])
        if bc_norm in _NORM_EXPLICIT or (
            _AUTHOR_SUFFIX_RE.sub("", bc_norm).strip() in _NORM_EXPLICIT
        ):
            explicit_list: list[str] = []
            for cp in comma_parts:
                cp_clean = re.sub(r"^و(?:\s+|(?=ال))", "", cp.strip())
                cp_norm = _norm_key(cp_clean)
                hit = _NORM_EXPLICIT.get(cp_norm) or _NORM_EXPLICIT.get(
                    _AUTHOR_SUFFIX_RE.sub("", cp_norm).strip()
                )
                if hit and hit not in explicit_list:
                    explicit_list.append(hit)
                else:
                    break
            if explicit_list:
                return explicit_list[0], explicit_list

    # 2. Check segment before the first colon (siglum / short title) or comma.
    head = ""
    if ":" in rest[:70]:
        head = rest.split(":", 1)[0].strip()
    elif "،" in rest[:55]:
        head = rest.split("،", 1)[0].strip()

    if head:
        norm_head = _norm_key(head)
        if norm_head and not any(norm_head.startswith(p) for p in _NON_SOURCE_HEADS):
            whole = _lookup_source_token(head)
            if whole:
                return whole, [whole]

            # Split multiple sigla separated by Arabic/ASCII comma, "و", or
            # whitespace when every token is a known symbol (e.g. `ختص ، ير` or `مع  لي`).
            parts = re.split(r"[،,]+|\s+و\s+", head)
            resolved: list[str] = []
            ok = True
            for part in parts:
                part_s = part.strip()
                if not part_s:
                    continue
                found = _lookup_source_token(part_s)
                if not found:
                    sub_tokens = part_s.split()
                    if len(sub_tokens) > 1 and all(
                        _norm_key(t) in _NORM_SYMBOLS for t in sub_tokens
                    ):
                        for t in sub_tokens:
                            sym_book = _NORM_SYMBOLS[_norm_key(t)]
                            if sym_book not in resolved:
                                resolved.append(sym_book)
                        continue
                    norm_part = _norm_key(part_s)
                    if (
                        len(parts) == 1
                        and norm_part.startswith("كتاب ")
                        and 2 <= len(norm_part.split()) <= 6
                    ):
                        found = re.sub(r"\s+", " ", part_s).strip()
                    else:
                        ok = False
                        break
                if found not in resolved:
                    resolved.append(found)
            if ok and resolved:
                return resolved[0], resolved

    # 3. Fallback prefix check for explicit book titles written without `:` or `،`
    # immediately before `قال` / `عن` (e.g. `الدرّة الباهرة قال أبوالحسن...`).
    norm_rest = _norm_key(rest[:80])
    if not any(norm_rest.startswith(p) for p in _NON_SOURCE_HEADS):
        for title_key in _NORM_EXPLICIT_SORTED:
            if norm_rest == title_key or norm_rest.startswith(title_key + " "):
                canonical = _NORM_EXPLICIT[title_key]
                return canonical, [canonical]

    return "", []
