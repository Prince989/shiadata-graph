"""Focused unit tests for the read-only Phase 1 Pre-Graph Quality Gate auditor."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.audit_phase1_gate import main, run_gate


def _valid_hadith_payload(**overrides) -> dict:
    base = {
        "marker": "١ ـ",
        "locator": "جلد 1 - صفحه 10",
        "page_start": "جلد 1 - صفحه 10",
        "page_end": "جلد 1 - صفحه 10",
        "hadith": "١ ـ عن أبي عبد الله عليه السلام قال : طلب العلم فريضة على كل مسلم.",
        "hadith_fa": "از امام صادق علیه‌السلام روایت است که فرمود: طلب علم بر هر مسلمانی واجب است.",
        "hadith_en": "It is narrated from Abu Abd Allah (peace be upon him) that he said: Seeking knowledge is obligatory upon every Muslim.",
        "mentions": [
            {"text": "طلب العلم", "type": "concept", "salience": 0.95, "evidence": "طلب العلم فريضة"},
            {"text": "المسلم", "type": "group", "salience": 0.7, "evidence": "على كل مسلم"},
        ],
        "quotes": [],
        "semantic_nodes": [],
        "ravis": ["أبو عبد الله عليه السلام"],
        "quran_refs": [],
        "proposed_nodes": [],
        "kitab": "كتاب العلم",
        "bab": "باب ١ فرض العلم",
        "is_encyclopedic": False,
        "arabic_pages": ["١ ـ عن أبي عبد الله عليه السلام قال : طلب العلم فريضة على كل مسلم."],
    }
    base.update(overrides)
    return base


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def test_clean_book_passes_strict_and_is_read_only(tmp_path: Path):
    out_root = tmp_path / "phase1"
    rep_root = tmp_path / "reports"
    raw_root = tmp_path / "raw"
    raw_root.mkdir()

    json_file = _write_json(
        out_root / "al-khesal" / "al-khesal-1__١_ـ__جلد_1_صفحه_10.json",
        _valid_hadith_payload(),
    )
    before_bytes = json_file.read_bytes()

    code, results = run_gate(
        books=["al-khesal"],
        output_root=out_root,
        reports_root=rep_root,
        raw_dir=raw_root,
        strict=True,
    )
    assert code == 0
    assert results[0].total_files == 1
    assert json_file.read_bytes() == before_bytes
    assert not (rep_root / "al-khesal" / "bihar_secondary_sources_missing.json").exists()
    assert (rep_root / "al-khesal" / "structural_link_candidates.json").exists()


def test_detects_all_issue_categories_and_manifests(tmp_path: Path):
    out_root = tmp_path / "phase1"
    rep_root = tmp_path / "reports"
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    bdir = out_root / "bihar-al-anvar"

    # 1. pre_qala_missed_opening (opening matn before ثم قال, no evidence in opening)
    _write_json(
        bdir / "bihar-al-anvar-1__١_ـ__جلد_1_صفحه_20.json",
        _valid_hadith_payload(
            locator="جلد 1 - صفحه 20",
            page_start="جلد 1 - صفحه 20",
            page_end="جلد 1 - صفحه 20",
            hadith=(
                "١ ـ ومن كلامه ع ويل للعلماء السوء تصلى عليهم النار. "
                "ثم قال : اشتدت مؤونة الدنيا ومؤونة الآخرة."
            ),
            mentions=[
                {
                    "text": "مؤونة الدنيا",
                    "type": "concept",
                    "salience": 0.9,
                    "evidence": "اشتدت مؤونة الدنيا",
                }
            ],
            source_book="أمالي الطوسي",
            source_books=["أمالي الطوسي"],
        ),
    )

    # 2. missing_or_bad_headers (prose kitab + dangling bab connector)
    _write_json(
        bdir / "bihar-al-anvar-1__٢_ـ__جلد_1_صفحه_21.json",
        _valid_hadith_payload(
            marker="٢ ـ",
            locator="جلد 1 - صفحه 21",
            page_start="جلد 1 - صفحه 21",
            page_end="جلد 1 - صفحه 21",
            kitab="كتاب الإقبال نقلا من كتاب الجعفريات عن مولانا موسى بن جعفر قال",
            bab="باب تحريم صيام أيام التشريق على",
            source_book="الخصال",
            source_books=["الخصال"],
        ),
    )

    # 3. dangling_cutoff (mid-sentence cutoff on على + arabic_pages mismatch)
    _write_json(
        bdir / "bihar-al-anvar-1__٣_ـ__جلد_1_صفحه_22_تا_24.json",
        _valid_hadith_payload(
            marker="٣ ـ",
            locator="جلد 1 - صفحه 22 تا 24",
            page_start="جلد 1 - صفحه 22",
            page_end="جلد 1 - صفحه 24",
            hadith="٣ ـ كا : عن أبي جعفر عليه السلام قال : من نوى الصوم ثم دخل على",
            arabic_pages=["٣ ـ كا : عن أبي جعفر عليه السلام قال : من نوى الصوم ثم دخل على"],
            source_book="الكافي",
            source_books=["الكافي"],
        ),
    )

    # 4. translation_anomaly (ellipsis start + markdown leak)
    _write_json(
        bdir / "bihar-al-anvar-1__٤_ـ__جلد_1_صفحه_25.json",
        _valid_hadith_payload(
            marker="٤ ـ",
            locator="جلد 1 - صفحه 25",
            page_start="جلد 1 - صفحه 25",
            page_end="جلد 1 - صفحه 25",
            hadith_fa="... ادامه روایت درباره فضیلت علم",
            hadith_en="**Note:** Continuation of narration about knowledge.",
            source_book="الكافي",
            source_books=["الكافي"],
        ),
    )

    # 5. sparse_mentions_or_ravis (long >800 chars, <4 mentions, >=2 عن with empty ravis)
    long_matn = (
        "٥ ـ ع : عن أحمد بن محمد عن علي بن إبراهيم عن أبيه عن أبي عبد الله عليه السلام قال : "
        + ("إن المؤمن إذا أخلص عمله لله أظهر الله الحكمة على لسانه. " * 20)
    )
    _write_json(
        bdir / "bihar-al-anvar-2__٥_ـ__جلد_2_صفحه_30.json",
        _valid_hadith_payload(
            marker="٥ ـ",
            locator="جلد 2 - صفحه 30",
            page_start="جلد 2 - صفحه 30",
            page_end="جلد 2 - صفحه 30",
            hadith=long_matn,
            hadith_fa=" ".join(f"جمله {i} درباره اخلاص در عبادت و حکمت است." for i in range(25)),
            hadith_en=" ".join(f"Sentence {i} about sincerity in worship and wisdom." for i in range(25)),
            mentions=[{"text": "الإخلاص", "type": "concept", "evidence": "أخلص عمله"}],
            ravis=[],
            arabic_pages=[long_matn],
            source_book="علل الشرائع",
            source_books=["علل الشرائع"],
        ),
    )

    # 6. bihar_secondary_sources_missing + structural_link_candidates
    _write_json(
        bdir / "bihar-al-anvar-2__٦_ـ__جلد_2_صفحه_31.json",
        _valid_hadith_payload(
            marker="٦ ـ",
            locator="جلد 2 - صفحه 31",
            page_start="جلد 2 - صفحه 31",
            page_end="جلد 2 - صفحه 31",
            hadith=(
                "٦ ـ وبإسناده عن ابن مسرور قال : العقل دليل المؤمن.\n\n"
                "ع ، ن : عن ابن عامر مثله."
            ),
            hadith_fa="و به سند خود از ابن مسرور روایت کرد که فرمود: عقل راهنمای مؤمن است و در علل و عیون نیز همانند آن آمده است.",
            hadith_en="And with his chain from Ibn Masrur: The intellect is the guide of the believer; similarly narrated in Ilal and Uyun.",
            mentions=[{"text": "العقل", "type": "concept", "evidence": "العقل دليل المؤمن"}],
            source_book="الاحتجاج",
            source_books=["الاحتجاج"],
        ),
    )

    code, results = run_gate(
        books=["bihar-al-anvar"],
        output_root=out_root,
        reports_root=rep_root,
        raw_dir=raw_root,
        strict=False,
    )
    assert code == 1
    res = results[0]
    assert res.total_files == 6
    assert res.volume_counts == {"vol_1": 4, "vol_2": 2}
    assert len(res.manifests["pre_qala_missed_opening"]) == 1
    assert len(res.manifests["missing_or_bad_headers"]) == 1
    assert len(res.manifests["dangling_cutoff"]) == 1
    assert len(res.manifests["translation_anomaly"]) == 1
    assert len(res.manifests["sparse_mentions_or_ravis"]) == 1
    assert len(res.manifests["bihar_secondary_sources_missing"]) == 1
    assert set(res.manifests["bihar_secondary_sources_missing"][0]["missing_sources"]) == {
        "علل الشرائع",
        "عيون أخبار الرضا",
    }
    # #1 has ومن كلامه and #6 has وبإسناده
    assert len(res.manifests["structural_link_candidates"]) == 2

    manifest = json.loads(
        (rep_root / "bihar-al-anvar" / "bihar_secondary_sources_missing.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["count"] == 1
    assert len(manifest["files"]) == 1


def test_strict_flag_turns_warnings_into_failure(tmp_path: Path):
    out_root = tmp_path / "phase1"
    rep_root = tmp_path / "reports"
    raw_root = tmp_path / "raw"
    raw_root.mkdir()

    # Only warning: secondary source missing on Bihar, no blocking issues
    _write_json(
        out_root / "bihar-al-anvar" / "bihar-al-anvar-1__١_ـ__جلد_1_صفحه_10.json",
        _valid_hadith_payload(
            hadith=(
                "١ ـ ج : عن أبي عبد الله عليه السلام قال : طلب العلم فريضة.\n\n"
                "سن : مثله سواء."
            ),
            hadith_fa="روایت از امام صادق علیه السلام درباره طلب علم و در محاسن نیز همانند آن آمده است.",
            hadith_en="Narrated from Abu Abd Allah on seeking knowledge; similarly in al-Mahasin.",
            source_book="الاحتجاج",
            source_books=["الاحتجاج"],
        ),
    )

    code_default = main(
        [
            "--book",
            "bihar-al-anvar",
            "--output-root",
            str(out_root),
            "--reports-root",
            str(rep_root),
            "--raw-dir",
            str(raw_root),
        ]
    )
    assert code_default == 0

    code_strict = main(
        [
            "--book",
            "bihar-al-anvar",
            "--strict",
            "--output-root",
            str(out_root),
            "--reports-root",
            str(rep_root),
            "--raw-dir",
            str(raw_root),
        ]
    )
    assert code_strict == 1


def test_sample_pack_exports_stratified_raw_and_json_pairs(tmp_path: Path):
    out_root = tmp_path / "phase1"
    rep_root = tmp_path / "reports"
    raw_root = tmp_path / "raw"
    (raw_root / "hadith").mkdir(parents=True)

    raw_v10 = raw_root / "hadith" / "vasael-o-shia-10.txt"
    raw_v10.write_text(
        "--- [جلد 10 - صفحه 10] ---\n"
        "١ ـ قرب الاسناد : عن الصادق قال : طلب العلم فريضة.\n"
        "--- [جلد 10 - صفحه 11] ---\n"
        "٢ ـ الكافي : عن الباقر قال : الصبر من الإيمان.\n",
        encoding="utf-8",
    )

    _write_json(
        out_root / "vasael-o-shia" / "vasael-o-shia-10__١_ـ__جلد_10_صفحه_10.json",
        _valid_hadith_payload(
            locator="جلد 10 - صفحه 10",
            page_start="جلد 10 - صفحه 10",
            page_end="جلد 10 - صفحه 10",
        ),
    )
    _write_json(
        out_root / "vasael-o-shia" / "vasael-o-shia-10__٢_ـ__جلد_10_صفحه_11.json",
        _valid_hadith_payload(
            marker="٢ ـ",
            locator="جلد 10 - صفحه 11",
            page_start="جلد 10 - صفحه 11",
            page_end="جلد 10 - صفحه 11",
            kitab="",  # flagged
        ),
    )

    code = main(
        [
            "--book",
            "vasael-o-shia",
            "--sample-pack",
            "2",
            "--output-root",
            str(out_root),
            "--reports-root",
            str(rep_root),
            "--raw-dir",
            str(raw_root),
        ]
    )
    assert code == 1
    pack_path = rep_root / "vasael-o-shia" / "sample_pack.json"
    assert pack_path.exists()
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    assert pack["count"] == 2
    locators = {s["extracted"]["locator"] for s in pack["samples"]}
    assert locators == {"جلد 10 - صفحه 10", "جلد 10 - صفحه 11"}
    for s in pack["samples"]:
        assert s["raw_pages"]
        assert s["raw_page_text"]


def test_flags_null_and_malformed_ravis_quotes_and_mentions(tmp_path: Path):
    out_root = tmp_path / "phase1"
    rep_root = tmp_path / "reports"
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    bdir = out_root / "al-khesal"

    _write_json(
        bdir / "al-khesal-1__١_ـ__جلد_1_صفحه_10.json",
        _valid_hadith_payload(ravis=[None]),
    )
    _write_json(
        bdir / "al-khesal-1__٢_ـ__جلد_1_صفحه_11.json",
        _valid_hadith_payload(marker="٢ ـ", quotes=[None, {"text": "آية"}]),
    )
    _write_json(
        bdir / "al-khesal-1__٣_ـ__جلد_1_صفحه_12.json",
        _valid_hadith_payload(marker="٣ ـ", mentions=[None]),
    )

    code, results = run_gate(
        books=["al-khesal"],
        output_root=out_root,
        reports_root=rep_root,
        raw_dir=raw_root,
        strict=False,
    )
    assert code == 1
    mal = results[0].manifests["malformed_payload_elements"]
    assert len(mal) == 3
    reasons = [item["reasons"][0] for item in mal]
    assert reasons == ["ravis_malformed:0", "quotes_malformed:0", "mentions_malformed:0"]
