"""Unit tests for kitab/bab heading fixes, boundary preservation, and offline patcher."""

from __future__ import annotations

import json
from pathlib import Path

from src.extractors.classification import attach_sections, page_headings
from src.extractors.chunkers import hadith_units
from src.extractors.epub_parser import ParsedUnit
from src.pipelines.hadith_accumulator import consume_page
from scripts.patch_hadith_headers import patch_book_headers


def test_prose_kitab_citation_does_not_overwrite_active_kitab():
    raw_units = [
        ParsedUnit(
            locator="جلد 10 - صفحه 5",
            text="كتاب\n\nالصيام\n\nفهرس أنواع الابواب اجمالا",
            source_path="vasael-o-shia-10.txt",
        ),
        ParsedUnit(
            locator="جلد 10 - صفحه 320",
            text=(
                "[ ١٣٥٠٦ ] ٣ ـ علي بن موسى بن طاووس في\n\n"
                "كتاب ( الإقبال ) نقلا من كتاب ( الجعفريات ) وهي ألف حديث بإسناد واحد عظيم الشأن\n\n"
                "إلى مولانا موسى بن جعفر عليه‌السلام قال : لا تقولوا رمضان."
            ),
            source_path="vasael-o-shia-10.txt",
        ),
        ParsedUnit(
            locator="جلد 10 - صفحه 517",
            text="[ ١٤٠٠٠ ] ٤ ـ وبإسناده عن عمار بن موسى الساباطي قال : سألته عن الاضحى بمنى.",
            source_path="vasael-o-shia-10.txt",
        ),
    ]
    attached = attach_sections(raw_units)
    assert attached[1].kitab == "كتاب الصيام"
    assert attached[2].kitab == "كتاب الصيام"
    assert page_headings(raw_units[1].text) == []


def test_wrapped_multiline_bab_with_comma_joins_completely():
    text = (
        "٢ ـ باب تحريم صيام أيام التشريق على من كان\n\n"
        "بمنى خاصة لا\n\n"
        "بغيرها ، وحكم من قتل في الاشهر الحرم فصام\n\n"
        "شهرين منها\n\n"
        "ودخل فيها العيد وأيام التشريق\n\n"
        "[ ١٣٩٩٧ ] ١ ـ محمد بن الحسن بإسناده عن معاوية بن عمار قال : سألت أبا عبدالله."
    )
    headings = page_headings(text)
    assert len(headings) == 1
    assert headings[0][0] == "bab"
    assert headings[0][1] == (
        "٢ باب تحريم صيام أيام التشريق على من كان بمنى خاصة لا "
        "بغيرها ، وحكم من قتل في الاشهر الحرم فصام شهرين منها ودخل فيها العيد وأيام التشريق"
    )
    flushed, _ = consume_page(
        "جلد 10 - صفحه 516",
        text,
        [],
        None,
        None,
        section=("كتاب الصيام", "١ باب ..."),
    )
    assert len(flushed) == 1
    assert "ودخل فيها العيد وأيام التشريق" in flushed[0]["bab"]
    assert "محمد بن الحسن" not in flushed[0]["bab"]


def test_mid_hadith_kitab_citation_and_footnote_ref_preserve_boundary():
    p517 = (
        "[ ١٤٠٠٤ ] ٨ ـ وفي\n\n"
        "كتاب ( المقنع ) قال : روي أن النبي ( صلى الله عليه وآله\n\n"
        "٢ ـ الفقيه ٢ : ١١١\n\n"
        "| ٤٧٦.\n\n"
        "٨ ـ المقنع : ٩٠."
    )
    p518 = (
        "وسلم ) بعث بديل بن\n\n"
        "ورقاء الخزاعي على جمل أورق ، فأمره أن ينهى الناس عن صيام أيام منى."
    )
    flushed1, buf = consume_page(
        "جلد 10 - صفحه 517",
        p517,
        [],
        None,
        p518,
        section=("كتاب الصيام", "٢ باب تحريم صيام أيام التشريق"),
    )
    assert flushed1 == []
    assert buf is not None and buf.marker == "[ ١٤٠٠٤ ] ٨ ـ"
    flushed2, buf2 = consume_page(
        "جلد 10 - صفحه 518",
        p518,
        [],
        buf,
        None,
        section=("كتاب الصيام", "٢ باب تحريم صيام أيام التشريق"),
    )
    assert buf2 is None
    assert len(flushed2) == 1
    matn = flushed2[0]["hadith"]
    assert "كتاب ( المقنع )" in matn
    assert "وسلم ) بعث بديل بن" in matn
    assert "٤٧٦" not in matn
    assert "٩٠" not in matn


def test_patch_hadith_headers_idempotent_and_preserves_payload(tmp_path: Path, monkeypatch):
    raw_dir = tmp_path / "raw"
    (raw_dir / "hadith").mkdir(parents=True)
    raw_file = raw_dir / "hadith" / "vasael-o-shia-10.txt"
    raw_file.write_text(
        "--- [جلد 10 - صفحه 5] ---\n"
        "كتاب\n\nالصيام\n\n"
        "--- [جلد 10 - صفحه 516] ---\n"
        "٢ ـ باب تحريم صيام أيام التشريق على من كان\n\n"
        "بمنى خاصة لا\n\n"
        "بغيرها ، وحكم من قتل في الاشهر الحرم\n\n"
        "[ ١٣٩٩٧ ] ١ ـ حديث أول طويل بما يكفي من الحروف.\n"
        "--- [جلد 10 - صفحه 517] ---\n"
        "[ ١٤٠٠٠ ] ٤ ـ وبإسناده عن عمار بن موسى الساباطي قال : سألته عن الاضحى بمنى.\n",
        encoding="utf-8",
    )

    out_root = tmp_path / "phase1"
    book_out = out_root / "vasael-o-shia"
    book_out.mkdir(parents=True)
    json_path = book_out / "vasael-o-shia-10__١٤٠٠٠_٤_ـ__جلد_10_صفحه_517.json"
    original = {
        "marker": "[ ١٤٠٠٠ ] ٤ ـ",
        "locator": "جلد 10 - صفحه 517",
        "page_start": "جلد 10 - صفحه 517",
        "page_end": "جلد 10 - صفحه 517",
        "hadith": "ORIGINAL MATN",
        "hadith_fa": "ترجمه فارسی",
        "hadith_en": "English text",
        "mentions": [{"text": "الأضحى", "type": "concept", "salience": 0.9, "evidence": "الاضحى"}],
        "kitab": "كتاب ( الإقبال ) نقلا من كتاب ( الجعفريات )",
        "bab": "٢ باب تحريم صيام أيام التشريق على من كان بمنى خاصة لا",
    }
    json_path.write_text(json.dumps(original, ensure_ascii=False), encoding="utf-8")

    dry = patch_book_headers("vasael-o-shia", dry_run=True, output_root=out_root, raw_dir=raw_dir)
    assert dry["changed"] == 1
    assert json.loads(json_path.read_text(encoding="utf-8"))["kitab"] == original["kitab"]

    applied = patch_book_headers("vasael-o-shia", dry_run=False, output_root=out_root, raw_dir=raw_dir)
    assert applied["changed"] == 1
    updated = json.loads(json_path.read_text(encoding="utf-8"))
    assert updated["kitab"] == "كتاب الصيام"
    assert updated["bab"] == "٢ باب تحريم صيام أيام التشريق على من كان بمنى خاصة لا بغيرها ، وحكم من قتل في الاشهر الحرم"
    assert updated["hadith"] == "ORIGINAL MATN"
    assert updated["hadith_fa"] == "ترجمه فارسی"
    assert updated["mentions"] == original["mentions"]

    second = patch_book_headers("vasael-o-shia", dry_run=False, output_root=out_root, raw_dir=raw_dir)
    assert second["changed"] == 0
