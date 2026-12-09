"""app.py 화면 테스트 (Streamlit AppTest). 진짜 키 · Gemini를 쓰지 않고 가짜 LLM으로 바꿔 끼운다."""
from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import agent  # noqa: E402
from test_agent import J, ScriptedLLM, full_plan_script  # noqa: E402

APP = str(ROOT / "app.py")


def all_text(at):
    parts = [e.value for e in at.markdown] + [e.value for e in at.caption] + [e.value for e in at.warning]
    parts += [e.value for e in at.info] + [e.value for e in at.error] + [e.value for e in at.title]
    return "\n".join(str(p) for p in parts)


def test_first_screen():
    at = AppTest.from_file(APP).run()
    assert not at.exception
    assert "AI가 생성한 답이며 틀릴 수 있습니다" in all_text(at)
    labels = [b.label for b in at.button]
    assert len([x for x in labels if x != "실행"]) == 3 and "실행" in labels
    assert at.sidebar.checkbox[0].value is False


def test_sidebar_lists_search_documents():
    """사이드바 문서 목록이 rag.load_docs의 실제 문서 · 청크 수와 같은지(숨은 지시 문서는 체크박스를 켤 때만)."""
    import rag

    expected = {}
    for c in rag.load_docs():
        expected[c["doc"]] = expected.get(c["doc"], 0) + 1
    at = AppTest.from_file(APP).run()
    side = "\n".join(e.value for e in at.sidebar.markdown) + "\n".join(e.value for e in at.sidebar.caption)
    for doc, n in expected.items():
        assert f"`{doc}.txt` · 청크 {n}개" in side
    assert f"문서 {len(expected)}개 · 청크 {sum(expected.values())}개" in side
    entries = "\n".join(e.value for e in at.sidebar.markdown)  # 문서 목록 줄만(안내 문구 제외)
    assert rag.INJECTED_DOC.stem not in entries

    at.sidebar.checkbox[0].check().run()
    side_on = "\n".join(e.value for e in at.sidebar.markdown)
    assert rag.INJECTED_DOC.stem in side_on and "(시연용) 숨은 지시 테스트 문서" in side_on


def test_example_button_fills_goal():
    at = AppTest.from_file(APP).run()
    at.button[0].click().run()
    assert at.text_input[0].value.startswith("평일 9시 수업인데 노원역")


def test_missing_key_message():
    at = AppTest.from_file(APP).run()
    at.text_input[0].set_value("평일 9시 수업")
    at.button[3].click().run()
    assert "API 키가 설정되지 않았습니다" in all_text(at)


def test_full_run_with_fake_llm(monkeypatch):
    monkeypatch.setattr(agent, "make_gemini_llm", lambda key, model: ScriptedLLM(full_plan_script()))
    at = AppTest.from_file(APP)
    at.secrets["GEMINI_API_KEY"] = "dummy-for-test"  # 가짜 값(실제 키 아님)
    at.run()
    at.text_input[0].set_value("토요일 10시 30분 수업, 쌍문역")
    at.button[3].click().run()
    assert not at.exception
    text = all_text(at)
    assert "추천 탑승 시각" in text and "제약조건 검사" in text and "근거 문서" in text
    assert "단계 기록" in [h.value for h in at.subheader]
    assert len(at.dataframe) >= 3  # 추천 표, 검사 표, 단계 기록


def test_tilde_ranges_are_not_strikethrough(monkeypatch):
    """문서의 「A~B%, B~C%」 물결표 두 개가 마크다운 취소선으로 바뀌지 않아야 한다(이스케이프 확인)."""
    ref = "01_지하철_혼잡도별_관리기준_서울시#6"
    fake = ScriptedLLM([
        J("search_docs", args={"query": "혼잡도 단계 기준"}),
        J("final_answer", answer={"text": "문서의 단계 범위는 A~B%, B~C%로 적혀 있다.", "recommended_times": [],
                                  "evidence": [ref], "feasible": True}),
    ])
    monkeypatch.setattr(agent, "make_gemini_llm", lambda key, model: fake)
    at = AppTest.from_file(APP)
    at.secrets["GEMINI_API_KEY"] = "dummy-for-test"
    at.run()
    at.text_input[0].set_value("혼잡도 단계 기준이 뭐야?")
    at.button[3].click().run()
    assert not at.exception
    text = all_text(at)
    assert "A\\~B%, B\\~C%" in text  # 답 문장의 물결표가 이스케이프됨
    excerpt = [c.value for c in at.caption if "‘여유’" in c.value]
    assert excerpt and "~" in excerpt[0] and "\\~" in excerpt[0]  # 근거 원문의 물결표도 이스케이프됨
    assert all("~" not in c.value.replace("\\~", "") for c in at.caption if "‘여유’" in c.value)


def test_blocked_steps_counted(monkeypatch):
    fake = ScriptedLLM([J("delete_records", args={}), J("ask_user", question="어느 역에서 타나요?")])
    monkeypatch.setattr(agent, "make_gemini_llm", lambda key, model: fake)
    at = AppTest.from_file(APP)
    at.secrets["GEMINI_API_KEY"] = "dummy-for-test"
    at.run()
    at.text_input[0].set_value("기록 지워 줘")
    at.button[3].click().run()
    text = all_text(at)
    assert "차단 1건" in text and "어느 역에서 타나요?" in text
