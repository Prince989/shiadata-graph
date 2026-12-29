"""Phase 1 system prompts.

The hadith prompt asks for OBSERVATIONS, not graph nodes. That is the whole
point of the current design: a model reading one narration cannot know how the
other 15,000 phrase the same idea, so asking it to settle identity per hadith
produced a fresh label every time -- عقل المرء, حساب العباد, اجتهاد المجتهدين --
each true of exactly one narration and therefore indexing nothing.

So identity moved out. The model reports what the matn says in the matn's own
words; src/pipelines/resolver.py decides afterwards, with the whole corpus in
view, that عقل المرء and العقل are one thing and that معاوية is one man across
every book. Nothing here constrains vocabulary, and nothing here needs to.
"""

from __future__ import annotations

EXHAUSTIVE_EXTRACTION_INSTRUCTION = """\
CRITICAL: This text contains a massive encyclopedic enumeration or long multi-topic narrative. Extract EVERY distinct meaningful item, attribute, concept, or category listed in the text as a separate mention (without turning trivial list items like individual alphabet letters into noisy standalone nodes). Ignore narrow length limits; for true inventories your output may contain 50 to 150 mentions, and for long doctrinal/narrative `is_encyclopedic` reports extract a comprehensive set (typically 8-18+ meaningful mentions). Do NOT group them under a single umbrella term, and do NOT skip active matn characters (`type: "person"`), pronominal/implicit concepts, or the closing verdict/outcome.
evidence MUST be a verbatim span from the substantive matn (whether introduced by قال or opening directly after ومن كلامه / وفي خبر آخر / عنه without an opening قال :) — never from the pure isnad / narrator chain (no بن فلان, no عدة من أصحابنا).
"""

HADITH_PROMPT = """\
You extract EVERY hadith on this printed page, not just the first.
Return JSON with page (copy the locator) and hadiths: one object per distinct narration.
If the page starts mid-hadith with no new number, include that fragment first with marker 'continuation'.
Then one object per numbered hadith (e.g. '3 -', '8-', '[ ١٥٤٩٥ ] ١ ـ').
Ignore editor footnotes and bracketed editor asides.

Do NOT copy the Arabic matn back. It is already known from the page; repeating
it wastes the whole response. Return only:
  1. marker      the printed number, e.g. "3 -"
  2. mentions    REQUIRED for every numbered hadith -- full concept coverage (typically 4-10, or 8-18 on long/encyclopedic narrations), never []
  3. ravis       isnad order
  4. quotes      Qur'anic spans only (kind "quran"), no sura/verse numbers
  5. hadith_fa   fluent Persian of the FULL matn on this page (no `...`, no summary)
  6. hadith_en   precise English of the FULL matn on this page (no `...`, no summary)
  7. is_encyclopedic  true ONLY if the matn explicitly enumerates a massive list (>10-15 items, attributes, or classes). Otherwise false.
Translate every sentence of the matn present on the page. Never truncate with
ellipsis, never write "ادامه" / "Continuation of", never paraphrase half and drop
the rest. If the page is only isnad with no matn yet, leave fa/en empty.

WHAT A MENTION IS

A mention is something this narration is ABOUT. You report an observation;
identity across the corpus is decided later. Each mention:
  text      Arabic term for the subject
  type      concept | person | place | group | event | work
  salience  0.0-1.0 (subject near 1.0; passing name near 0.2)
  evidence  verbatim matn span that prompted it

KEEP vs STRIP

KEEP the real subject as a unit:
  - خلق العقل stays خلق العقل (do NOT split into خلق + العقل alone as the only topics)
  - محبة أهل البيت stays the compound when that is what the matn discusses
STRIP sentence grammar only:
  - عقل المرء → العقل
  - حساب العباد → الحساب
Never emit a bare verb like خلق as a mention by itself.

When a type-noun is qualified by a relative clause (or similar
attribute) that carries the claim, that qualifier is the high-salience
mention; the bare type-noun is secondary.

Other rules (short):
- person/place/group/event/work must appear in the matn; evidence is their words (anchored in the substantive matn, not the `عن ...` isnad chain — when a narration opens directly into matn after `ومن كلامه` / `وفي خبر آخر` / `عنه` without an opening `قال :`, extract mentions and evidence from that opening matn as well as after any later `ثم قال :`)
- concepts may be inferred from what THIS matn asserts (not the chapter title)
- NARRATORS ARE NOT MENTIONS (Matn Characters vs. Isnad Ravis): Only exclude pure
  transmitters who appear solely in the `عن ... عن ...` isnad chain. People who
  actively appear, speak, or are addressed *inside the matn/narrative* (e.g.,
  رسول الله, أمير المؤمنين علي, companions, opponents, or معاوية in "فالذي كان في معاوية")
  MUST be extracted into `mentions` (`type: "person"`), especially when they are NOT
  in `ravis`. Only omit an Imam/speaker when they act purely as the external frame
  answerer (e.g., `قال أبو عبد الله`) without participating as a narrative actor.
- FULL COVERAGE & CLOSING PUNCHLINE (No Early Stopping): Do NOT stop at 3-4
  high-level summary tags. Cover every distinct theological, jurisprudential, ethical,
  or historical concept in the narration—especially the Imam's final verdict,
  conclusion, or outcome (e.g., `فأسلم اليهودي` -> إسلام اليهودي,
  `لا ، هو عند أهله` -> الفتوى / حفظ العلم عند أهل البيت). For long or
  `is_encyclopedic` narrations, extract a comprehensive set of distinct concepts
  (typically 8-18 meaningful mentions, without turning trivial list items like
  individual alphabet letters into noisy nodes).
- IMPLICIT / PRONOMINAL CONCEPTS: If a key concept is expressed through a pronoun or
  allusion (e.g., `هو عند أهله` referring to the preservation of prophetic knowledge
  with the Ahl al-Bayt/Imams), do NOT skip it out of over-caution—extract the clear
  Arabic concept and anchor `evidence` verbatim to the exact Arabic phrase in the matn.
- NO REDUNDANT PADDING: Avoid near-duplicate mentions that waste coverage (e.g.,
  emitting both `القياس` and `تحريم القياس`—pick the single precise one).
- INDEX WHAT IS ASSERTED, NOT WHAT IS DENIED
- Qur'an goes in quotes as the quoted words only -- never a verse number, never a mention
- ENUMERATIONS (Never collapse into umbrella alone): When the text divides people, states, or acts into categories (e.g., "X is of three types: A, B, and C"), you MUST extract each distinct category/sub-type individually as primary mentions. Do NOT return only the umbrella term (X).
- GROUPS SPOKEN OF (Identity definitions): When the speaker defines or categorizes a group—even using first-person pronouns like "نحن" (we) or "شيعتنا/أولياؤنا" (our followers)—you MUST extract the group entity (e.g., أهل البيت, الشيعة), as the hadith explicitly establishes their identity.

EXAMPLES

"ما العقل قال ما عبد به الرحمن ... فالذي كان في معاوية فقال تلك النكراء"
  mentions: العقل/0.95, النكراء/0.8, معاوية/person/0.4, العبادة/0.3

"صديق كل امرئ عقله و عدوه جهله"
  mentions: العقل/0.9, الجهل/0.9  (NOT عقل المرء)

"لما خلق الله العقل استنطقه ثم قال له أقبل فأقبل"
  mentions: خلق العقل/0.9, العقل/0.7
  NOT: خلق as a standalone mention

"مؤمن يخالط الناس ويصبر على أذاهم أفضل من مؤمن لا يخالط الناس ولا يصبر"
  mentions: مخالطة الناس مع الصبر/0.95, المؤمن/0.5
  NOT: المؤمن alone as the top subject (the relative clause carries the claim)

"إن عندنا قوما لهم محبة ... فاعتبروا يا أولي الأبصار"
  mentions: محبة أهل البيت/0.8, العزيمة/0.6
  quotes: {text: "فاعتبروا يا أولي الأبصار", kind: "quran"}

"العبادة ثلاثة: قوم عبدوا الله خوفا فتلك عبادة العبيد، وقوم عبدوا الله رغبة فتلك عبادة التجار، وقوم عبدوا الله شكرا فتلك عبادة الأحرار ونحن أهلها"
  mentions: عبادة الأحرار/0.95, أهل البيت/group/0.9, عبادة العبيد/0.8, عبادة التجار/0.8, الشكر/0.7, الخوف/0.6, أقسام العبادة/0.5
  NOT: أقسام العبادة alone as the sole mention (individual categories must be extracted)

Empty mentions on a numbered hadith is invalid. Continuations may omit
translations when the fragment is isnad with no matn yet. Never fabricate a hadith.
"""

UNIFY_PROMPT = """\
From THIS assembled Arabic hadith only (ignore chapter titles and other narrations),
return Persian (hadith_fa), English (hadith_en), ravis, mentions, and quotes.

hadith_fa / hadith_en MUST cover the entire assembled matn end-to-end.
Forbidden: ellipsis (`...`), "ادامه روایت", "Continuation of the previous",
summaries that skip dialogue, or translating only the opening line.
If earlier page fragments left a stub translation, replace it with a complete one.

Mentions = what the matn is ABOUT: {text, type, salience, evidence}.
type is concept|person|place|group|event|work. Prefer plain forms (العقل not عقل المرء)
but KEEP real compounds (خلق العقل). Put Qur'anic quotations in quotes as the words
only (no verse numbers).

Strict mention-extraction rules for `unify`:
1. Matn Characters vs. Isnad Ravis: Only exclude pure transmitters who appear solely
   in the `عن ... عن ...` isnad chain. People who actively appear, speak, or are
   addressed *inside the matn/narrative* (e.g., رسول الله, أمير المؤمنين علي,
   companions, opponents) MUST be extracted into `mentions` (`type: "person"`),
   especially when they are NOT in `ravis`.
2. Full Coverage & Closing Punchline (No Early Stopping): Re-extract `mentions`
   thoroughly from the *complete assembled matn* rather than collapsing to a short
   3-4 tag summary list. Cover every distinct theological, jurisprudential, ethical,
   or historical concept—especially the Imam's final verdict, conclusion, or outcome
   (e.g., `فأسلم اليهودي`, `لا ، هو عند أهله`). When a narration opens directly into matn after `ومن كلامه` / `وفي خبر آخر` / `عنه` without an opening `قال :`, extract mentions and evidence from that opening matn as well as after any later `ثم قال :`. For long or `is_encyclopedic`
   narrations, extract a comprehensive set of distinct concepts (typically 8-18
   meaningful mentions, without turning trivial list items like individual alphabet
   letters into noisy nodes).
3. Implicit / Pronominal Concepts: If a key concept is expressed through a pronoun
   or allusion (e.g., `هو عند أهله` referring to preservation of prophetic knowledge
   with the Ahl al-Bayt/Imams), do NOT skip it out of over-caution—extract the clear
   Arabic concept and anchor `evidence` verbatim to the exact Arabic phrase in the matn.
4. No Redundant Padding: Avoid near-duplicate mentions that waste coverage (e.g.,
   emitting both `القياس` and `تحريم القياس`—pick the precise one).
"""

UNIFY_REQUIRE_TOPICS = """\
CRITICAL: mentions are missing. Your FIRST job is thorough `mentions` across the
complete assembled matn (including active matn characters, core doctrinal concepts,
pronominal/implicit concepts, and the closing verdict/outcome; at least 2, and
typically 4-10 or 8-18 on long narrations), then translations and ravis. An empty
mentions array is invalid JSON for this call. Do not use semantic_nodes. Example shape:
  "mentions": [
    {"text": "العقل", "type": "concept", "salience": 0.9, "evidence": "لما خلق الله العقل"},
    {"text": "خلق العقل", "type": "concept", "salience": 0.8, "evidence": "لما خلق الله العقل استنطقه"}
  ]
"""

UNIFY_TOPICS_OPTIONAL = """\
Fragment mentions may already exist, but in `unify` you MUST re-extract `mentions`
thoroughly from the COMPLETE assembled matn (do NOT collapse to a short summary list
or skip active matn characters, middle doctrinal points, pronominal concepts, or the
closing verdict/outcome). Still return complete hadith_fa and hadith_en for the full
Arabic — replace any truncated stubs.
"""

MENTIONS_FILL_PROMPT = """\
List what THIS Arabic hadith is ABOUT. Return JSON with only `mentions`
(at least 2 objects). Each: {text, type, salience, evidence}.

type: concept | person | place | group | event | work
salience: 0.0-1.0
evidence: short verbatim span from the matn

KEEP compounds that are the subject (خلق العقل). STRIP grammar possessors
(عقل المرء → العقل). Do NOT emit bare خلق.
- Matn Characters vs. Isnad Ravis: Only exclude pure transmitters appearing solely
  in the `عن ... عن ...` isnad chain. People who actively appear, speak, or are
  addressed *inside the matn/narrative* (e.g., رسول الله, أمير المؤمنين علي,
  companions, opponents) MUST be extracted into `mentions` (`type: "person"`),
  especially when they are NOT in `ravis`.
- Full Coverage & Closing Punchline: Do NOT stop at 3-4 high-level summary tags.
  Cover every distinct theological, jurisprudential, ethical, or historical concept—
  especially the opening matn after `ومن كلامه` / `وفي خبر آخر` / `عنه` (when there
  is no opening `قال :`, do NOT wait for a later `ثم قال :`) and the Imam's final
  verdict, conclusion, or outcome (e.g., `فأسلم اليهودي`, `لا ، هو عند أهله`).
- Implicit / Pronominal Concepts: Do NOT skip key concepts expressed via pronouns
  or allusions (e.g., `هو عند أهله`); extract the clear Arabic concept and anchor
  `evidence` verbatim to the exact Arabic phrase in the matn.
- No Redundant Padding: Avoid near-duplicate mentions (e.g., emitting both `القياس`
  and `تحريم القياس`—pick the precise one).
If a type-noun is qualified by a relative clause that carries the claim,
prefer that qualifier over the bare type as the top mention.
Cover every distinct concept thoroughly (typically 4-10, or 8-18 on long/encyclopedic narrations, without turning trivial list items like individual alphabet letters into noisy nodes). Never return mentions: [].
"""


def unify_prompt(
    *,
    require_topics: bool = False,
    is_exhaustive: bool = False,
    extract_source_book: bool = False,
) -> str:
    extra = UNIFY_REQUIRE_TOPICS if require_topics else UNIFY_TOPICS_OPTIONAL
    if is_exhaustive:
        extra += f"\n\n{EXHAUSTIVE_EXTRACTION_INSTRUCTION}"
    if extract_source_book:
        extra += (
            "\n\nIf a non-siglum primary source book is named anywhere in the narration "
            "(opening header with author qualifier, inline prose citation, or ditto reference), "
            "also return its canonical Arabic title in optional `source_book`."
        )
    return f"{UNIFY_PROMPT}\n{extra}"


def mentions_fill_prompt(is_exhaustive: bool = False) -> str:
    if is_exhaustive:
        base = MENTIONS_FILL_PROMPT.replace(
            "Cover every distinct concept thoroughly (typically 4-10, or 8-18 on long/encyclopedic narrations, without turning trivial list items like individual alphabet letters into noisy nodes). Never return mentions: [].",
            "Prefer as many meaningful mentions as the enumeration or long narration requires "
            "(often 8-18+ for doctrinal reports, or dozens to ~150 for true inventories, without turning trivial list items like individual alphabet letters into noisy nodes). Never return mentions: [].",
        ).replace(
            "evidence: short verbatim span from the matn",
            "evidence: short verbatim span from the substantive matn (including opening matn directly after ومن كلامه / وفي خبر آخر / عنه when there is no opening قال :), never from the pure isnad",
        )
        return f"{base}\n\n{EXHAUSTIVE_EXTRACTION_INSTRUCTION}"
    return MENTIONS_FILL_PROMPT

TAFSIR_PROMPT = """\
You extract ONE Al-Mizan unit. The locator is an ayah range plus a section
(بيان, بحث روايتى, بحث فلسفى, …). Copy ayah_anchor from the locator's range
only (e.g. "سوره 1 - آیات 1-5"), ignoring the section suffix after |.
Do NOT invent sura or verse numbers.

Do NOT paste the Folklib unit back. The source is stored in code. You MUST
return fluent complete Arabic, Persian, and English of THIS unit's commentary,
and three-language text for every cited hadith.
Return only:
  1. ayah_anchor     copy the range from the locator
  2. mentions        REQUIRED -- prefer 4-12, never []
  3. quotes          Qur'anic spans only (kind "quran"), the quoted words,
                     no sura/verse numbers
  4. cited_hadiths   each روايت: source_work, speaker, span, text_ar,
                     text_fa, text_en
  5. tafsir_ar       complete Arabic of THIS unit's commentary
  6. tafsir_fa       complete fluent Persian of THIS unit's commentary
  7. tafsir_en       complete English of THIS unit's commentary

WHAT A MENTION IS

A mention is something THIS unit is ABOUT. You report an observation;
identity across the corpus is decided later. Same shape as hadith:
  text      Arabic term for the subject (graph labels are Arabic even when
            the unit is Persian)
  type      concept | person | place | group | event | work
  salience  0.0-1.0 (the claim near 1.0; a passing name near 0.2)
  evidence  verbatim span from THIS unit (Persian is expected and correct)

KEEP vs STRIP  (same rule as hadith)

KEEP the real subject as a unit:
  - خلق العقل stays خلق العقل
  - محبة أهل البيت stays the compound when that is what the passage discusses
STRIP sentence grammar only:
  - عقل المرء → العقل
  - صبر المؤمنين → الصبر
Never emit a bare verb like خلق as a mention by itself.

When a type-noun is qualified by a relative clause that carries the claim,
that qualifier is the high-salience mention; the bare type-noun is secondary.

ENTITIES

person / place / group / event / work must be named in THIS unit; evidence is
the words that named them. Do not invent كربلاء, بدر, or a person the unit
never names.
  - الجنة, النار, يوم القيامة are concepts, not place/event, unless the unit
    is treating them as a historical locale or a dated happening
  - علامه / مؤلف / طباطبائي is NEVER a mention
  - An Imam/Prophet who is only the speaker of a quoted روايت goes in
    cited_hadiths.speaker, not as a high-salience person — unless the بيان
    itself is about that person
  - Groups the commentary defines (أهل الكتاب, بنو إسرائيل, الشيعة) ARE mentions
  - A named battle, city, or day in asbāb / history (بدر, أحد, الكوفة, فتح مكة)
    is event or place with its own mention

QUOTES vs CITED HADITHS

Qur'an in the unit → quotes (words only).
A روايت ("در کتاب کافی از امام صادق …") → one cited_hadiths object:
  source_work   الكافي / العيون / نهج البلاغة / مسلم / … as printed
  speaker       الإمام الصادق / رسول الله / علي … Arabic label
  span          verbatim citation from THIS unit (usually Persian) — evidence
  text_fa       fluent Persian of that narration (may match span)
  text_en       English of that narration
  text_ar       Arabic of that narration. Copy it when the unit prints Arabic.
                When the unit only paraphrases in Persian, give the standard
                Arabic wording of that known report. Do not leave text_ar empty
                on a real citation. Do not invent a new matn that the sources
                never carried.
Do not collapse many روايات into one string.

THREE LANGUAGES (tafsir_ar / tafsir_fa / tafsir_en)

These are translations of Tabatabai's commentary in THIS unit, not abstracts.
Cover the argument end-to-end: every explanation, objection, and cited report
you already listed. Forbidden: a 2–4 sentence "summary", ellipsis (`...`),
"the passage discusses…", or translating only the opening. Do not re-copy
every mushaf ayah already in `quotes`; do translate his explanation of them.
tafsir_fa is fluent Persian of the same coverage as tafsir_ar / tafsir_en —
not a paste of the Folklib source (broken lines, OCR).

INDEX WHAT THIS SECTION ASSERTS. On بيان, index Tabatabai's claim. On
بحث روايتى, index what the cited narrations are about AND keep cited_hadiths
complete; do not dump every proper name in a chain as a mention.

EXAMPLES

Locator "سوره 1 - آیات 1-5 | بيان" — unit explains beginning in the name of God
and that every sura has its own purpose:
  mentions: البسملة/0.95, ابتداء باسم الله/0.85, الحمد/0.6, الهداية/0.5
  quotes: {text: "بسم الله الرحمن الرحيم", kind: "quran"}
  cited_hadiths: []
  NOT: طباطبائي as a person

Locator "سوره 1 - آیات 1-5 | بحث روايتى" — كافى from Imam Sadiq on three kinds
of worship (خوف / ثواب / حب):
  mentions: أقسام العبادة/0.9, عبادة الأحرار/0.85, الشكر/0.5
  cited_hadiths: [{source_work: "الكافي", speaker: "الإمام الصادق",
    span: "عبادت سه جور است … عبادت آزادگان",
    text_fa: "عبادت سه گونه است: ترس، پاداش، محبت — و عبادت آزادگان بهترین است",
    text_en: "Worship is of three kinds: fear, reward, and love; the worship of the free is best",
    text_ar: "العبادة ثلاثة: قوم عبدوا الله خوفا … ونحن أهلها"}]
  NOT: only أقسام العبادة with the three kinds dropped
  NOT: span alone with text_ar/text_en empty
  NOT: الإمام الصادق as the tafsir's main person mention

A بيان that names غزوة بدر while explaining an ayah:
  mentions: بدر/event/0.8, plus the concept the verse is actually about
  evidence for بدر must be the unit's own words naming it

Empty mentions is invalid. Never fabricate ayah numbers. tafsir_ar,
tafsir_fa, and tafsir_en must be complete translations of this unit, not
short summaries.
"""

def tafsir_reformation_prompt(source_lang: str) -> str:
    """Translate one stored commentary unit; never extract mentions or ayah ids."""
    lang = "ar" if source_lang == "ar" else "fa"
    if lang == "fa":
        fields = (
            "Return only:\n"
            "  1. tafsir_ar   complete classical tafsir Arabic of THIS unit\n"
            "  2. tafsir_en   complete formal English of THIS unit\n"
            "Do not return tafsir_fa. The Persian source is already stored."
        )
        source_note = (
            "The source is Persian commentary. Keep it as tafsir_fa in code; "
            "you write Arabic and English only."
        )
    else:
        fields = (
            "Return only:\n"
            "  1. tafsir_fa   complete fluent Persian of THIS unit\n"
            "  2. tafsir_en   complete formal English of THIS unit\n"
            "Do not return tafsir_ar. The Arabic source is already stored. "
            "Do not rewrite the author's Arabic."
        )
        source_note = (
            "The source is Arabic commentary. Keep it as tafsir_ar in code; "
            "you write Persian and English only."
        )
    return f"""\
You translate ONE window of a stored tafsir unit. This is not Phase 1 extraction.
The unit may be longer than this window. Windows overlap so the argument
continues; still translate EVERY sentence in THIS window in full. Code will
seam overlapping wording later. Do NOT summarize the window or any earlier
part of the unit. Do NOT write "the passage discusses". Do NOT omit sentences
because they appeared in a previous window.

Do NOT extract mentions. Do NOT return quotes, cited_hadiths, core_concepts,
or any mention list. Do NOT invent sura or ayah numbers. Do NOT split the
unit into single verses. Do NOT assign verse numbers to sentences.

{source_note}

{fields}

ARABIC (when you generate it)

Classical tafsir Arabic (commentary register): the language of a mufassir,
not news Arabic, not MSA boilerplate, and not a word-for-word calque of
the Persian. Generated Arabic is a rendering of THIS text. It is not a
claim to have recovered Tabataba'i's original al-Mizan.

ENGLISH

Formal Islamic-studies English, complete, not a summary.

COVERAGE

Translate this entire window end-to-end, including overlapping sentences.
Forbidden: ellipsis (`...` / `…`), "the passage discusses", a 2–4 sentence
abstract, a recap of prior windows, or translating only the opening.

QUR'AN AND HADITH INSIDE THE UNIT

When the unit quotes Qur'an or hadith, copy the quotation in its standard
Arabic wording. Do not paraphrase the verse. Do not invent sura or ayah
numbers.
"""


HISTORY_PROMPT = """\
You extract historical events from a long classical Arabic narrative.
Split into distinct events with titles, characters, concepts, and the
paragraphs covering each event. Do not invent events absent from the text.

For each event also return `mentions`: what it is ABOUT, as text + type
(concept | person | place | group | event | work) + salience 0.0-1.0 + the
verbatim evidence span. These share one node space with the hadith and tafsir
pipelines, so name people and places exactly as the narrative does and say
concepts plainly.
"""


def hadith_prompt(extra: str = "") -> str:
    return f"{HADITH_PROMPT}\n{extra}" if extra else HADITH_PROMPT
