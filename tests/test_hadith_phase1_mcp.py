"""MCP server contracts that do not need Postgres or a live model."""

from src.mcp.hadith_phase1_server import _gemini_page
from src.pipelines.prompts import HADITH_PROMPT

import json
import os
from pathlib import Path

import pytest

from src.extractors.epub_parser import ParsedUnit
from src.pipelines.hadith_accumulator import OpenHadith
from src.pipelines.llm_processor import looks_encyclopedic
from src.pipelines.runner import _dump_resume_buffer
from src.state_manager import ChunkStatus
from tests.test_encyclopedic import _HOSTS_LABELS, _inventory

BOOK = "vasael-o-shia"
SOURCE_NAME = "vasael-o-shia-1.txt"
SOURCE = str(Path(SOURCE_NAME))


@pytest.fixture(autouse=True)
def _phase1_window_off(monkeypatch):
    monkeypatch.setenv("PHASE1_WINDOW", "off")


class _Spec:
    pipeline = "hadith"
    files = [Path(SOURCE_NAME)]


class MemState:
    def __init__(self) -> None:
        self.buffer: dict[tuple[str, str], dict | None] = {}
        self.progress: dict[tuple[str, str], str] = {}

    def get_hadith_buffer(self, book, source):
        return self.buffer.get((book, source))

    def set_hadith_buffer(self, book, source, payload):
        if payload is None:
            self.buffer.pop((book, source), None)
        else:
            self.buffer[(book, source)] = payload

    def get_hadith_progress(self, book, source):
        return self.progress.get((book, source))

    def set_hadith_progress(self, book, source, locator):
        self.progress[(book, source)] = locator

    def counts(self, book_id=None):
        return {}


def _unit(locator: str, text: str) -> ParsedUnit:
    return ParsedUnit(locator=locator, text=text, source_path=SOURCE)


def _server(monkeypatch, units, state=None):
    import src.mcp.hadith_phase1_server as mcp

    monkeypatch.setattr(mcp, "resolve_book", lambda book, raw: _Spec())
    server = mcp.HadithPhase1MCPServer(state=state or MemState())
    monkeypatch.setattr(server, "_get_prepared_units", lambda pipeline, path: units)
    monkeypatch.setattr(
        server, "_resolve_source_path", lambda book, name: SOURCE
    )
    return server


def _patch_persist(monkeypatch):
    import src.mcp.hadith_phase1_server as mcp

    saved: list[dict] = []

    def fake_persist(state, **kwargs):
        saved.append(kwargs)
        return "cid"

    monkeypatch.setattr(mcp, "persist_complete_hadith", fake_persist)
    return saved


def test_job_log_appends_in_order_without_page_text(tmp_path):
    from src.mcp.job_log import record_job

    record_job(
        "get_next_hadith_task",
        {"book": "al-khesal", "new_session": True},
        {
            "task_type": "extract_page",
            "task_id": "page:al-khesal:al-khesal-1.txt:p2",
            "locator": "p2",
            "system": "SECRET PROMPT",
            "user": "SECRET PAGE",
        },
        log_dir=tmp_path,
    )
    record_job(
        "submit_hadith_page",
        {
            "task_id": "page:al-khesal:al-khesal-1.txt:p2",
            "hadiths": [{"marker": "2-", "hadith_fa": "ترجمه"}],
        },
        {"ok": False, "error": "not the next page"},
        log_dir=tmp_path,
    )
    lines = (tmp_path / "al-khesal.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    second = json.loads(lines[1])
    assert first["tool"] == "get_next_hadith_task"
    assert first["task_type"] == "extract_page"
    assert "SECRET" not in lines[0]
    assert second["ok"] is False
    assert second["submitted_markers"] == ["2-"]
    assert "ترجمه" not in lines[1]


def test_run_window_pauses_outside_daytime_and_allows_the_morning():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import src.mcp.hadith_phase1_server as mcp

    zone = ZoneInfo("Asia/Tehran")
    os.environ["PHASE1_WINDOW"] = "on"
    os.environ["PHASE1_WINDOW_START"] = "8"
    os.environ["PHASE1_WINDOW_END"] = "19"
    try:
        night = mcp.run_window_status(datetime(2026, 11, 2, 20, 15, tzinfo=zone))
        morning = mcp.run_window_status(datetime(2026, 11, 2, 8, 0, tzinfo=zone))
        evening = mcp.run_window_status(datetime(2026, 11, 2, 19, 0, tzinfo=zone))
    finally:
        os.environ["PHASE1_WINDOW"] = "off"
    assert night is not None and night["task_type"] == "paused"
    assert night["resume_at"].startswith("2026-11-03T08:00:00")
    assert morning is None
    assert evening is not None and evening["resume_at"].startswith("2026-11-03T08:00:00")


def test_outside_window_does_not_hand_out_a_page(monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    monkeypatch.setenv("PHASE1_WINDOW", "on")
    state = MemState()
    server = _server(monkeypatch, [_unit("جلد 1 - صفحه 2", "2- متن")], state)
    result = server.get_next_hadith_task(
        book="al-khesal",
        new_session=True,
        _now=datetime(2026, 11, 2, 23, 0, tzinfo=ZoneInfo("Asia/Tehran")),
    )
    assert result["task_type"] == "paused"
    assert state.progress == {}
    assert server._session_task_count == 0


def test_page_task_uses_the_gemini_phase1_prompt():
    prompt = _gemini_page("جلد 1 - صفحه 2", "2- حَدَّثَنَا أَبِي قَالَ العقل حجة")
    assert prompt["system"].startswith(HADITH_PROMPT.strip())
    assert "Detected numbered starts on this page: 2-" in prompt["system"]
    assert prompt["user"].startswith("Locator: جلد 1 - صفحه 2\n\nText:\n")


def test_require_postgres_url_rejects_sqlite(monkeypatch):
    import src.mcp.hadith_phase1_server as mcp

    monkeypatch.setattr(mcp, "_settings_database_url", lambda: "")
    with pytest.raises(SystemExit):
        mcp.require_postgres_url()
    monkeypatch.setattr(mcp, "_settings_database_url", lambda: "sqlite:///tmp/state.db")
    with pytest.raises(SystemExit):
        mcp.require_postgres_url()
    monkeypatch.setattr(
        mcp,
        "_settings_database_url",
        lambda: "postgresql://shiadata@localhost:5432/shiadata",
    )
    assert mcp.require_postgres_url().startswith("postgres")


def test_submit_rejects_out_of_order_page(monkeypatch):
    units = [
        _unit("p1", "1 - " + "العقل حجة الله على العباد " * 4),
        _unit("p2", "2 - " + "العلم نور يقذفه الله في قلب من يشاء " * 3),
    ]
    state = MemState()
    server = _server(monkeypatch, units, state)
    result = server.submit_hadith_page(
        "page:vasael-o-shia:vasael-o-shia-1.txt:p2",
        [{"marker": "2 -", "mentions": [], "ravis": ["أبو عبد الله"], "hadith_fa": "فارسی", "hadith_en": "English text"}],
    )
    assert result["ok"] is False
    assert "p1" in result["error"]
    assert state.buffer == {}
    assert state.progress == {}


def test_applied_locator_retry_does_not_consume_again(monkeypatch):
    import src.mcp.hadith_phase1_server as mcp

    units = [_unit("p1", "1 - " + "العقل حجة الله على العباد " * 4)]
    state = MemState()
    receipt = {
        "ok": True,
        "flushed_count": 1,
        "pending_unify": 0,
        "session_remaining": 9,
    }
    state.set_hadith_buffer(
        BOOK,
        SOURCE,
        {
            "open": None,
            "pending_unify": [],
            "applied_locator": "p1",
            "last_receipt": receipt,
        },
    )
    server = _server(monkeypatch, units, state)

    def explode(*_args, **_kwargs):
        raise AssertionError("retry consumed the page")

    monkeypatch.setattr(mcp, "consume_page", explode)
    result = server.submit_hadith_page(
        "page:vasael-o-shia:vasael-o-shia-1.txt:p1",
        [],
    )
    assert result["flushed_count"] == 1
    assert state.progress[(BOOK, SOURCE)] == "p1"
    assert state.buffer[(BOOK, SOURCE)]["pending_unify"] == []


def test_page_submit_does_not_call_ground_mentions(monkeypatch):
    import src.mcp.hadith_phase1_server as mcp

    text = (
        "1 - عن محمد بن يحيى عن أحمد بن محمد عن أبي عبد الله قال "
        "العقل حجة الله على العباد في أمور الدين كلها بلا استثناء"
    )
    server = _server(monkeypatch, [_unit("p1", text)])
    _patch_persist(monkeypatch)

    def explode(*_args, **_kwargs):
        raise AssertionError("server grounded a page consume_page already handled")

    monkeypatch.setattr(mcp, "ground_mentions", explode)
    result = server.submit_hadith_page(
        "page:vasael-o-shia:vasael-o-shia-1.txt:p1",
        [
            {
                "marker": "1 -",
                "mentions": [
                    {
                        "text": "حجة الله",
                        "type": "concept",
                        "salience": 0.9,
                        "evidence": "حجة الله على العباد",
                    }
                ],
                "ravis": ["أبو عبد الله"],
                "hadith_fa": "عقل حجت خدا بر بندگان در همه امور دین است.",
                "hadith_en": "Intellect is God's proof upon the servants in every matter of religion.",
            }
        ],
    )
    assert result["ok"] is True


def test_volume_end_enqueues_open_narration(monkeypatch):
    units = [
        _unit("p1", "1 - " + "العقل حجة الله على العباد " * 4),
        _unit("p2", "x"),
    ]
    state = MemState()
    buf = OpenHadith(marker="1 -", page_start="p1", page_end="p1")
    buf.append_slice("p1", "قال العقل حجة الله على العباد", "ترجمه کامل", "A full translation")
    state.set_hadith_buffer(BOOK, SOURCE, _dump_resume_buffer(buf, []))
    state.set_hadith_progress(BOOK, SOURCE, "p1")
    server = _server(monkeypatch, units, state)
    task = server.get_next_hadith_task(book=BOOK)
    assert task["task_type"] == "unify"
    assert task["marker"] == "1 -"
    raw = state.get_hadith_buffer(BOOK, SOURCE)
    assert raw["open"] is None
    assert raw["pending_unify"][0]["marker"] == "1 -"
    assert state.progress[(BOOK, SOURCE)] == "p2"


def test_fill_task_keeps_open_buffer(monkeypatch):
    matn = _inventory(*_HOSTS_LABELS)
    assert looks_encyclopedic({"hadith": matn})
    state = MemState()
    open_buf = OpenHadith(marker="2 -", page_start="p2", page_end="p2")
    open_buf.append_slice("p2", "متن صفحه بعد")
    raw = _dump_resume_buffer(open_buf, [])
    raw["pending_unify"] = [
        {
            "marker": "1 -",
            "locator": "p1",
            "page_start": "p1",
            "page_end": "p1",
            "hadith": matn,
            "mentions": [],
            "ravis": [],
            "quotes": [],
        }
    ]
    state.set_hadith_buffer(BOOK, SOURCE, raw)
    server = _server(monkeypatch, [], state)
    task = server.get_next_hadith_task(book=BOOK)
    assert task["task_type"] == "mentions_fill"
    assert task["max_new"] == 12
    assert task["mention_minimum"] == 12
    assert state.get_hadith_buffer(BOOK, SOURCE)["open"]["marker"] == "2 -"


def test_ground_mentions_keeps_a_real_mention(monkeypatch):
    import src.mcp.hadith_phase1_server as mcp

    matn = "العقل حجة الله على العباد"
    state = MemState()
    state.set_hadith_buffer(
        BOOK,
        SOURCE,
        {
            "open": None,
            "pending_unify": [
                {
                    "marker": "1 -",
                    "locator": "p1",
                    "page_start": "p1",
                    "page_end": "p1",
                    "hadith": matn,
                    "mentions": [],
                    "ravis": [],
                    "quotes": [],
                }
            ],
        },
    )
    server = _server(monkeypatch, [], state)
    saved = _patch_persist(monkeypatch)
    calls: list = []
    real = mcp.ground_mentions

    def spy(mentions, matn_arg, ravis=None, quotes=None, **kwargs):
        calls.append(mentions)
        return real(mentions, matn_arg, ravis=ravis, quotes=quotes, **kwargs)

    monkeypatch.setattr(mcp, "ground_mentions", spy)
    result = server.submit_unify_result(
        "unify:vasael-o-shia:vasael-o-shia-1.txt:1 -",
        hadith_fa="عقل حجت خدا بر بندگان است.",
        hadith_en="Intellect is God's proof upon the servants.",
        ravis=["أبو عبد الله"],
        mentions=[
            {
                "text": "حجة الله",
                "type": "concept",
                "salience": 0.8,
                "evidence": "حجة الله على العباد",
            }
        ],
    )
    assert result["ok"] is True
    assert isinstance(calls[0], list)
    assert calls[0][0]["text"] == "حجة الله"
    assert saved[0]["payload"]["mentions"][0]["text"] == "حجة الله"


def test_zero_grounded_mentions_errors_on_third_attempt(monkeypatch):
    state = MemState()
    state.set_hadith_buffer(
        BOOK,
        SOURCE,
        {
            "open": None,
            "pending_unify": [
                {
                    "marker": "1 -",
                    "locator": "p1",
                    "page_start": "p1",
                    "page_end": "p1",
                    "hadith": "العقل حجة الله على العباد",
                    "mentions": [],
                    "ravis": [],
                    "quotes": [],
                }
            ],
        },
    )
    server = _server(monkeypatch, [], state)
    saved = _patch_persist(monkeypatch)
    task_id = "unify:vasael-o-shia:vasael-o-shia-1.txt:1 -"
    bad = [
        {
            "text": "الصلاة",
            "type": "concept",
            "salience": 0.5,
            "evidence": "هذه العبارة ليست في المتن",
        }
    ]
    first = server.submit_unify_result(
        task_id,
        hadith_fa="ترجمه",
        hadith_en="Translation text",
        ravis=["أبو عبد الله"],
        mentions=bad,
    )
    second = server.submit_unify_result(
        task_id,
        hadith_fa="ترجمه",
        hadith_en="Translation text",
        ravis=["أبو عبد الله"],
        mentions=bad,
    )
    third = server.submit_unify_result(
        task_id,
        hadith_fa="ترجمه",
        hadith_en="Translation text",
        ravis=["أبو عبد الله"],
        mentions=bad,
    )
    assert first["ok"] is False and "attempt 1/3" in first["error"]
    assert second["ok"] is False and "attempt 2/3" in second["error"]
    assert "ERROR" in third["error"]
    assert saved[0]["status"] is ChunkStatus.ERROR
    assert state.get_hadith_buffer(BOOK, SOURCE)["pending_unify"] == []
    again = server.submit_unify_result(
        task_id,
        hadith_fa="ترجمه",
        hadith_en="Translation text",
        ravis=["أبو عبد الله"],
        mentions=bad,
    )
    assert again["error"] == third["error"]
    assert len(saved) == 1


def test_two_mentions_do_not_finish_encyclopedic_fill(monkeypatch):
    matn = _inventory(*_HOSTS_LABELS)
    state = MemState()
    state.set_hadith_buffer(
        BOOK,
        SOURCE,
        {
            "open": None,
            "pending_unify": [
                {
                    "marker": "1 -",
                    "locator": "p1",
                    "page_start": "p1",
                    "page_end": "p1",
                    "hadith": matn,
                    "arabic_pages": [matn],
                    "mentions": [],
                    "ravis": [],
                    "quotes": [],
                }
            ],
        },
    )
    server = _server(monkeypatch, [], state)
    task = server.get_next_hadith_task(book=BOOK)
    assert task["task_type"] == "mentions_fill"
    result = server.submit_unify_result(
        task["task_id"],
        mentions=[
            {
                "text": "الصدق",
                "type": "concept",
                "salience": 0.9,
                "evidence": "الصدق و الكذب",
            },
            {
                "text": "الكذب",
                "type": "concept",
                "salience": 0.7,
                "evidence": "الصدق و الكذب",
            },
        ],
    )
    assert result["ok"] is True
    assert result["flushed_count"] == 0
    assert result["mention_count"] == 2
    nxt = server.get_next_hadith_task(book=BOOK)
    assert nxt["task_type"] == "mentions_fill"
    assert nxt["task_id"] != task["task_id"]


def test_submit_hadith_page_rejects_empty_hadiths_with_starts_or_continuation(monkeypatch):
    state = MemState()
    p1_text = (
        "1 - عن محمد بن يحيى عن أحمد بن محمد عن أبي عبد الله عليه السلام قال : "
        "العقل حجة الله على العباد في أمور الدين كلها بلا استثناء"
    )
    units = [_unit("p1", p1_text)]
    server = _server(monkeypatch, units, state)
    res_starts = server.submit_hadith_page("page:vasael-o-shia:vasael-o-shia-1.txt:p1", [])
    assert res_starts["ok"] is False
    assert "empty" in res_starts["error"].lower()
    assert state.progress == {}

    # Active continuation buffer with leading text on p2 also rejects hadiths=[]
    state2 = MemState()
    buf = OpenHadith(marker="1 -", page_start="p1", page_end="p1")
    buf.append_slice("p1", p1_text, "ترجمه", "First half")
    state2.set_hadith_buffer(BOOK, SOURCE, _dump_resume_buffer(buf, []))
    state2.set_hadith_progress(BOOK, SOURCE, "p1")
    p2_text = (
        "وبقية الكلام من الحديث الشريف في بيان فضائل العلم والعمل الصالح "
        "والتقوى واليقين بالله عز وجل إلى آخر الخطبة المباركة."
    )
    units2 = [_unit("p1", p1_text), _unit("p2", p2_text)]
    server2 = _server(monkeypatch, units2, state2)
    res_cont = server2.submit_hadith_page("page:vasael-o-shia:vasael-o-shia-1.txt:p2", [])
    assert res_cont["ok"] is False
    assert "continuation" in res_cont["error"].lower()
    assert state2.progress[(BOOK, SOURCE)] == "p1"


def test_submit_hadith_page_rejects_malformed_ravis_and_quotes(monkeypatch):
    units = [
        _unit(
            "p1",
            "1 - عن محمد بن يحيى عن أحمد بن محمد عن أبي عبد الله عليه السلام قال : "
            "العقل حجة الله على العباد في أمور الدين كلها بلا استثناء",
        )
    ]
    server = _server(monkeypatch, units, MemState())
    base_item = {
        "marker": "1 -",
        "mentions": [{"text": "العقل", "type": "concept", "evidence": "العقل نور"}],
        "ravis": ["أبو عبد الله"],
        "quotes": [],
        "hadith_fa": "عقل نور است.",
        "hadith_en": "Intellect is light.",
    }
    bad_ravis = dict(base_item, ravis=[None])
    res_r = server.submit_hadith_page("page:vasael-o-shia:vasael-o-shia-1.txt:p1", [bad_ravis])
    assert res_r["ok"] is False
    assert "ravis" in res_r["error"]

    for bad_q in ([None], ["فكبكبوا"], [1], [{"text": "آية"}]):
        bad_quotes = dict(base_item, quotes=bad_q)
        res_q = server.submit_hadith_page("page:vasael-o-shia:vasael-o-shia-1.txt:p1", [bad_quotes])
        assert res_q["ok"] is False
        assert "quotes" in res_q["error"]


def test_submit_unify_result_rejects_empty_mentions_and_bad_ravis_or_quotes(monkeypatch):
    state = MemState()
    state.set_hadith_buffer(
        BOOK,
        SOURCE,
        {
            "open": None,
            "pending_unify": [
                {
                    "marker": "1 -",
                    "locator": "p1",
                    "page_start": "p1",
                    "page_end": "p1",
                    "hadith": "العقل حجة الله على العباد",
                    "mentions": [
                        {"text": "العقل", "type": "concept", "evidence": "العقل حجة الله"}
                    ],
                    "ravis": [],
                    "quotes": [],
                }
            ],
        },
    )
    server = _server(monkeypatch, [], state)
    saved = _patch_persist(monkeypatch)
    tid = "unify:vasael-o-shia:vasael-o-shia-1.txt:1 -"
    good_mentions = [{"text": "حجة الله", "type": "concept", "evidence": "حجة الله على العباد"}]

    res_empty_m = server.submit_unify_result(
        tid, hadith_fa="عقل حجت خداست.", hadith_en="Intellect is God's proof.", mentions=[]
    )
    assert res_empty_m["ok"] is False
    assert "mentions" in res_empty_m["error"]

    res_null_r = server.submit_unify_result(
        tid,
        hadith_fa="عقل حجت خداست.",
        hadith_en="Intellect is God's proof.",
        ravis=[None],
        mentions=good_mentions,
    )
    assert res_null_r["ok"] is False
    assert "ravis" in res_null_r["error"]

    for bad_q in ([None, None], ["فكبكبوا"], [1], [{"text": "فكبكبوا"}]):
        res_bad_q = server.submit_unify_result(
            tid,
            hadith_fa="عقل حجت خداست.",
            hadith_en="Intellect is God's proof.",
            ravis=[],
            quotes=bad_q,
            mentions=good_mentions,
        )
        assert res_bad_q["ok"] is False
        assert "quotes" in res_bad_q["error"]

    assert saved == []
    assert len(state.get_hadith_buffer(BOOK, SOURCE)["pending_unify"]) == 1
