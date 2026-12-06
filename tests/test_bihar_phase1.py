"""Unit and real-page dry-run tests for Bihar al-Anwar Phase 1 support."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.paths import RAW_EPUBS_DIR
from src.extractors.bihar_sources import extract_bihar_sources
from src.extractors.chunkers import (
    hadith_units,
    next_page_continues,
    split_page_structure,
    split_page_structure_ex,
)
from src.extractors.txt_parser import parse_txt
from src.mcp.hadith_phase1_server import HadithPhase1MCPServer
from src.pipelines.catalog import resolve_book
from src.pipelines.hadith_accumulator import consume_page
from tests.test_hadith_phase1_mcp import MemState


def test_bihar_volume_filtering_and_numeric_sort():
    spec = resolve_book("bihar-al-anvar", RAW_EPUBS_DIR)
    assert spec.book_id == "bihar-al-anvar"
    assert spec.split_commentary_blocks is True
    assert spec.extract_source_book is True
    assert len(spec.files) == 72
    names = [p.name for p in spec.files]
    assert names[0] == "bihar-al-anvar-1.txt"
    assert names[1] == "bihar-al-anvar-2.txt"
    assert names[9] == "bihar-al-anvar-10.txt"
    assert names[-1] == "bihar-al-anvar-72.txt"
    assert "bihar-al-anvar-73.txt" not in names
    assert "bihar-al-anvar-102.txt" not in names


def test_bahar_alias_resolves_to_canonical_bihar_book_id():
    spec = resolve_book("bahar-al-anwar", RAW_EPUBS_DIR)
    assert spec.book_id == "bihar-al-anvar"
    assert len(spec.files) == 72


def test_deterministic_source_book_extraction():
    assert extract_bihar_sources("١٧ ـ ع : ابن الوليد ، عن الصفار") == (
        "علل الشرائع",
        ["علل الشرائع"],
    )
    assert extract_bihar_sources("١٤ ـ ختص ، ير : عن محمد") == (
        "الاختصاص",
        ["الاختصاص", "بصائر الدرجات"],
    )
    assert extract_bihar_sources("٢ ـ لى ، ن : الهمداني") == (
        "أمالي الصدوق",
        ["أمالي الصدوق", "عيون أخبار الرضا"],
    )
    assert extract_bihar_sources("٦ ـ فس : أبي ، عن ابن محبوب") == (
        "تفسير القمي",
        ["تفسير القمي"],
    )
    assert extract_bihar_sources("١٦ ـ نوادر الراوندي : باسناده") == (
        "نوادر الراوندي",
        ["نوادر الراوندي"],
    )
    assert extract_bihar_sources("١٦ ـ الكافي ، عن محمد بن يحيى") == (
        "الكافي",
        ["الكافي"],
    )
    assert extract_bihar_sources("٧ ـ البصائر ، عن أحمد بن محمد") == (
        "بصائر الدرجات",
        ["بصائر الدرجات"],
    )
    assert extract_bihar_sources("١١ ـ كامل الزيارة : عن محمد") == (
        "كامل الزيارات",
        ["كامل الزيارات"],
    )
    assert extract_bihar_sources("٦ ـ العيون ، والعلل ، في خبر الشامي") == (
        "عيون أخبار الرضا",
        ["عيون أخبار الرضا", "علل الشرائع"],
    )
    assert extract_bihar_sources("٤٩ ـ فضائل شهر رمضان للصدوق ، عن محمد") == (
        "فضائل الأشهر الثلاثة",
        ["فضائل الأشهر الثلاثة"],
    )
    # No siglum / explicit header -> empty so LLM fallback may supply it.
    assert extract_bihar_sources("١٩ ـ أقول : روى في مقاتل الطالبيين") == ("", [])
    assert extract_bihar_sources("٧ ـ وقال الصادق 7 : ما كلم") == ("", [])


def test_ditto_source_carry_over():
    page = (
        "١١ ـ كامل الزيارة : عن محمد قال : أكل الطين حرام.\n"
        "١٢ ـ ومنه : عن علي بن الحسن قال : يستحب زيارة الحسين.\n"
    )
    flushed, _ = consume_page(
        "جلد 60 - صفحه 154",
        page,
        [],
        None,
        None,
        split_commentary=True,
        extract_source_book=True,
    )
    assert len(flushed) == 2
    assert flushed[0]["source_book"] == "كامل الزيارات"
    assert flushed[1]["source_book"] == "كامل الزيارات"


def test_commentary_blocks_do_not_leak_into_matn_and_wasail_unchanged():
    page = (
        "١٧ ـ ع : ابن الوليد قال قال أبو عبد الله : دعامة الانسان العقل.\n"
        "بيان : الدعامة بالكسر عماد البيت.\n"
        "١٨ ـ ب : هارون عن ابن صدقة قال : إن الله يبغض الشيخ الجاهل.\n"
        "أقول : والمراد بالجهل هنا ما يقابل العقل."
    )
    # Bihar mode closes hadiths cleanly at بيان / أقول.
    leading, starts, ends_in_hadith = split_page_structure_ex(
        page, split_commentary=True
    )
    assert leading == ""
    assert len(starts) == 2
    assert "بيان" not in starts[0][1]
    assert "أقول" not in starts[1][1]
    assert ends_in_hadith is False

    # Legacy mode (al-kafi / vasael-o-shia) stays 100% untouched.
    leading_legacy, starts_legacy = split_page_structure(page, split_commentary=False)
    assert leading_legacy == ""
    assert "بيان" in starts_legacy[0][1]
    assert "أقول" in starts_legacy[1][1]


def test_numbered_aqul_stays_a_hadith_and_real_pages_dry_run():
    vol1 = parse_txt(RAW_EPUBS_DIR / "bihar-al-anvar" / "bihar-al-anvar-1.txt")
    vol43 = parse_txt(RAW_EPUBS_DIR / "bihar-al-anvar" / "bihar-al-anvar-43.txt")
    u1 = hadith_units(vol1, split_commentary=True)
    u43 = hadith_units(vol43, split_commentary=True)

    p90 = next(u for u in u1 if u.locator == "جلد 1 - صفحه 90")
    p91 = next(u for u in u1 if u.locator == "جلد 1 - صفحه 91")
    flushed, buf = consume_page(
        p90.locator,
        p90.text,
        [
            {
                "marker": "١٧ ـ",
                "mentions": [{"text": "العقل", "type": "concept", "salience": 0.9, "evidence": "دعامة الانسان العقل"}],
                "ravis": ["ابن الوليد", "الصفار"],
                "hadith_fa": "ستون انسان عقل است.",
                "hadith_en": "The pillar of a human is intellect.",
            },
            {
                "marker": "١٨ ـ",
                "mentions": [{"text": "الجهل", "type": "concept", "salience": 0.9, "evidence": "الشيخ الجاهل"}],
                "ravis": ["هارون", "ابن صدقة"],
                "hadith_fa": "خداوند پیر نادان را دشمن دارد.",
                "hadith_en": "God dislikes the ignorant elder.",
            },
        ],
        None,
        p91.text,
        p90.quran_refs,
        (p90.kitab, p90.bab),
        split_commentary=True,
        extract_source_book=True,
    )
    assert len(flushed) == 2
    assert buf is None
    assert flushed[0]["source_book"] == "علل الشرائع"
    assert flushed[1]["source_book"] == "قرب الإسناد"
    assert "بيان" not in flushed[0]["hadith"]
    assert "بيان" not in flushed[1]["hadith"]

    # Vol 43 p. 18 starts with `بيان :` (continuation of p. 17 commentary), then 17, 18.
    # Vol 43 p. 19 has `١٩ ـ أقول : روى في مقاتل الطالبيين`, `٢٠ ـ مصباح الانوار`,
    # `* ( باب ) *`, then `١ ـ`..`٥ ـ` where `٥ ـ` genuinely spans onto p. 20.
    p18 = next(u for u in u43 if u.locator == "جلد 43 - صفحه 18")
    p19 = next(u for u in u43 if u.locator == "جلد 43 - صفحه 19")
    p20 = next(u for u in u43 if u.locator == "جلد 43 - صفحه 20")
    assert next_page_continues(p18.text, split_commentary=True) is False
    assert next_page_continues(p20.text, split_commentary=True) is True
    flushed19, buf19 = consume_page(
        p19.locator,
        p19.text,
        [
            {
                "marker": "١٩ ـ",
                "mentions": [{"text": "أم أبيها", "type": "concept", "salience": 0.9, "evidence": "ام أبيها"}],
                "ravis": ["جعفر بن محمد"],
                "hadith_fa": "کنیه فاطمه ام ابیها بود.",
                "hadith_en": "Fatima was given the kunya Umm Abiha.",
                "source_book": "مقاتل الطالبيين",
            },
            {
                "marker": "٢٠ ـ",
                "mentions": [{"text": "الطهارة", "type": "concept", "salience": 0.9, "evidence": "الطاهرة"}],
                "ravis": ["أبو جعفر"],
                "hadith_fa": "فاطمه طاهره نامیده شد.",
                "hadith_en": "Fatima was named al-Tahirah.",
            },
            {
                "marker": "١ ـ",
                "mentions": [{"text": "الركبان", "type": "concept", "salience": 0.8, "evidence": "الركبان"}],
                "ravis": ["ابن عباس"],
                "hadith_fa": "در باب رکبان گذشت.",
                "hadith_en": "Preceded in the chapter of riders.",
            },
            {
                "marker": "٢ ـ",
                "mentions": [{"text": "فضائل فاطمة", "type": "concept", "salience": 0.8, "evidence": "فاطمة"}],
                "ravis": ["عمر بن محمد الصيرفي"],
                "hadith_fa": "حدیث دوم.",
                "hadith_en": "Second narration.",
            },
            {
                "marker": "٣ ـ",
                "mentions": [{"text": "فضائل فاطمة", "type": "concept", "salience": 0.8, "evidence": "فاطمة"}],
                "ravis": ["ابن إدريس"],
                "hadith_fa": "حدیث سوم.",
                "hadith_en": "Third narration.",
            },
            {
                "marker": "٤ ـ",
                "mentions": [{"text": "فضائل فاطمة", "type": "concept", "salience": 0.8, "evidence": "فاطمة"}],
                "ravis": ["الرضا"],
                "hadith_fa": "حدیث چهارم.",
                "hadith_en": "Fourth narration.",
            },
            {
                "marker": "٥ ـ",
                "mentions": [{"text": "أهل الأرض", "type": "concept", "salience": 0.8, "evidence": "أهل الارض"}],
                "ravis": ["التميمي", "الرضا"],
                "hadith_fa": "پیامبر فرمود...",
                "hadith_en": "The Prophet said...",
            },
        ],
        None,
        p20.text,
        p19.quran_refs,
        (p19.kitab, p19.bab),
        split_commentary=True,
        extract_source_book=True,
    )
    assert len(flushed19) == 6
    assert flushed19[0]["source_book"] == "مقاتل الطالبيين"
    assert flushed19[1]["source_book"] == "مصباح الأنوار"
    assert "باب" not in flushed19[1]["hadith"]
    assert flushed19[3]["source_book"] == "أمالي المفيد"
    assert flushed19[4]["source_book"] == "الخصال"
    assert flushed19[5]["source_book"] == "عيون أخبار الرضا"
    assert buf19 is not None and buf19.marker == "٥ ـ"
    assert buf19.source_book == "عيون أخبار الرضا"

    # Verify Vol 60 full-title hadith starts like `١٦ ـ الكافي ، عن ...` are NOT dropped.
    vol60 = parse_txt(RAW_EPUBS_DIR / "bihar-al-anvar" / "bihar-al-anvar-60.txt")
    u60 = hadith_units(vol60, split_commentary=True)
    kafi_unit = next(u for u in u60 if "١٦ ـ الكافي ، عن محمد بن يحيى" in u.text)
    flushed60, _ = consume_page(
        kafi_unit.locator,
        kafi_unit.text,
        [],
        None,
        None,
        kafi_unit.quran_refs,
        (kafi_unit.kitab, kafi_unit.bab),
        split_commentary=True,
        extract_source_book=True,
    )
    assert any(
        r["marker"] == "١٦ ـ" and r.get("source_book") == "الكافي"
        for r in flushed60
    )


def test_watcher_checkpoint_helper(tmp_path, monkeypatch):
    import scripts.phase1_watch_resume as watcher

    monkeypatch.setattr(watcher, "JOB_LOG_DIR", tmp_path)
    out = watcher.write_checkpoint(
        {"book": "bihar-al-anvar", "completed": False, "next_volume": "bihar-al-anvar-1.txt"},
        state="cooldown",
    )
    assert out.exists()
    data = out.read_text(encoding="utf-8")
    assert '"state": "cooldown"' in data
    assert "Process bihar-al-anvar using phase1-extractor." in data


def test_mcp_server_filters_bihar_volumes_and_reports_checkpoint(monkeypatch):
    monkeypatch.setenv("PHASE1_WINDOW", "off")
    state = MemState()
    server = HadithPhase1MCPServer(state=state)
    task = server.get_next_hadith_task(book="bahar-al-anwar", new_session=True)
    assert task["task_type"] == "extract_page"
    assert task["task_id"].startswith("page:bihar-al-anvar:bihar-al-anvar-1.txt:")
    assert "source_book" in task["system"]

    status = server.get_session_status(book="bihar-al-anvar")
    assert status["book"] == "bihar-al-anvar"
    assert status["total_volumes"] == 72
    assert status["completed"] is False
    assert status["next_volume"] == "bihar-al-anvar-1.txt"
    assert status["next_task_type"] == "extract_page"


def test_bihar_kitab_and_bab_extraction_on_real_pages():
    vol1 = parse_txt(RAW_EPUBS_DIR / "bihar-al-anvar" / "bihar-al-anvar-1.txt")
    vol2 = parse_txt(RAW_EPUBS_DIR / "bihar-al-anvar" / "bihar-al-anvar-2.txt")
    vol3 = parse_txt(RAW_EPUBS_DIR / "bihar-al-anvar" / "bihar-al-anvar-3.txt")

    u1 = hadith_units(vol1, split_commentary=True)
    u2 = hadith_units(vol2, split_commentary=True)
    u3 = hadith_units(vol3, split_commentary=True)

    # Vol 1 p. 96 transitions intra-page from باب ١ to باب ٢.
    p96 = next(u for u in u1 if u.locator == "جلد 1 - صفحه 96")
    p97 = next(u for u in u1 if u.locator == "جلد 1 - صفحه 97")
    assert p96.kitab == "كتاب العقل والعلم والجهل"
    assert p96.bab == "باب ١ فضل العقل وذمّ الجهل"
    f96, _ = consume_page(
        p96.locator,
        p96.text,
        [],
        None,
        p97.text,
        p96.quran_refs,
        (p96.kitab, p96.bab),
        split_commentary=True,
        extract_source_book=True,
    )
    assert any(r["marker"] == "٣٩ ـ" and r["bab"] == "باب ١ فضل العقل وذمّ الجهل" for r in f96)
    assert any(
        r["marker"] == "١ ـ" and r["bab"] == "باب ٢ حقيقة العقل وكيفيته وبدو خلقه"
        for r in f96
    )

    # Vol 2 p. 305 & pp. 319-320 carry كتاب العلم + wrapped باب ٣٤ / باب ٣٥.
    p305 = next(u for u in u2 if u.locator == "جلد 2 - صفحه 305")
    p306 = next(u for u in u2 if u.locator == "جلد 2 - صفحه 306")
    assert p305.kitab == "كتاب العلم"
    assert p305.bab == "باب ٣٤ البدع والرأى والمقائيس"
    f305, _ = consume_page(
        p305.locator,
        p305.text,
        [],
        None,
        p306.text,
        p305.quran_refs,
        (p305.kitab, p305.bab),
        split_commentary=True,
        extract_source_book=True,
    )
    assert f305[0]["kitab"] == "كتاب العلم"
    assert f305[0]["bab"] == "باب ٣٤ البدع والرأى والمقائيس"

    p319 = next(u for u in u2 if u.locator == "جلد 2 - صفحه 319")
    p320 = next(u for u in u2 if u.locator == "جلد 2 - صفحه 320")
    assert p319.kitab == "كتاب العلم"
    assert (
        p319.bab
        == "باب ٣٥ غرائب العلوم من تفسير أبجد وحروف المعجم وتفسير الناقوس وغيرها"
    )
    assert p320.kitab == "كتاب العلم"
    assert p320.bab == p319.bab

    # Vol 3 pp. 10-12 carry كتاب التوحيد + multi-line باب ١.
    p10 = next(u for u in u3 if u.locator == "جلد 3 - صفحه 10")
    assert p10.kitab == "كتاب التوحيد"
    assert (
        p10.bab
        == "باب ١ ثواب الموحدين والعارفين ، وبيان وجوب المعرفة وعلته وبيان ما هو حق معرفته تعالى"
    )


def test_bihar_vol3_hadith_23_assembles_across_pages_10_to_12():
    vol3 = parse_txt(RAW_EPUBS_DIR / "bihar-al-anvar" / "bihar-al-anvar-3.txt")
    u3 = hadith_units(vol3, split_commentary=True)
    p10 = next(u for u in u3 if u.locator == "جلد 3 - صفحه 10")
    p11 = next(u for u in u3 if u.locator == "جلد 3 - صفحه 11")
    p12 = next(u for u in u3 if u.locator == "جلد 3 - صفحه 12")
    p13 = next(u for u in u3 if u.locator == "جلد 3 - صفحه 13")

    # Page 11 is a pure continuation page with no commentary; it must remain open.
    _, starts11, ends_in_hadith11 = split_page_structure_ex(
        p11.text, split_commentary=True
    )
    assert starts11 == []
    assert ends_in_hadith11 is True

    f10, buf = consume_page(
        p10.locator,
        p10.text,
        [],
        None,
        p11.text,
        p10.quran_refs,
        (p10.kitab, p10.bab),
        split_commentary=True,
        extract_source_book=True,
    )
    assert buf is not None and buf.marker == "٢٣ ـ"

    f11, buf = consume_page(
        p11.locator,
        p11.text,
        [],
        buf,
        p12.text,
        p11.quran_refs,
        (p11.kitab, p11.bab),
        split_commentary=True,
        extract_source_book=True,
    )
    assert f11 == []
    assert buf is not None and buf.marker == "٢٣ ـ"

    f12, buf = consume_page(
        p12.locator,
        p12.text,
        [],
        buf,
        p13.text,
        p12.quran_refs,
        (p12.kitab, p12.bab),
        split_commentary=True,
        extract_source_book=True,
    )
    h23 = next(r for r in f12 if r["marker"] == "٢٣ ـ")
    assert h23["locator"] == "جلد 3 - صفحه 10 تا 12"
    assert h23["kitab"] == "كتاب التوحيد"
    assert (
        h23["bab"]
        == "باب ١ ثواب الموحدين والعارفين ، وبيان وجوب المعرفة وعلته وبيان ما هو حق معرفته تعالى"
    )
    assert h23["hadith"].endswith("وفي ذلك فساد الخلق وإبطال الربوبية.")
    assert not h23["hadith"].endswith("أمر ربهم و")


def test_gemini_unify_respects_is_encyclopedic_flag():
    from src.mcp.hadith_phase1_server import _gemini_unify
    from src.pipelines.prompts import EXHAUSTIVE_EXTRACTION_INSTRUCTION

    base_rec = {
        "marker": "٢٣ ـ",
        "hadith": "٢٣ ـ قال الرضا عليه السلام : فإن قال قائل لم أمر الله الخلق بالإقرار بالله.",
        "mentions": [{"text": "الإقرار بالله", "type": "concept", "salience": 0.9, "evidence": "بالإقرار بالله"}],
        "is_encyclopedic": False,
    }
    plain_prompt = _gemini_unify(base_rec)
    assert EXHAUSTIVE_EXTRACTION_INSTRUCTION.strip() not in plain_prompt["system"]

    enc_rec = dict(base_rec, is_encyclopedic=True)
    enc_prompt = _gemini_unify(enc_rec)
    assert EXHAUSTIVE_EXTRACTION_INSTRUCTION.strip() in enc_prompt["system"]
