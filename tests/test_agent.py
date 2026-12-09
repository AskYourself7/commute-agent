"""agent.run_agent 테스트 — 가짜 LLM(정해진 JSON을 차례로 돌려줌)을 쓴다. Gemini API를 부르지 않는다.

시나리오(SPEC.md 12절)와 같은 입력은 쓰지 않는다.
"""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent  # noqa: E402
import harness  # noqa: E402
import tools  # noqa: E402

DOC1_6 = "01_지하철_혼잡도별_관리기준_서울시#6"


class ScriptedLLM:
    """답을 차례로 돌려주는 가짜 LLM. 항목이 함수면 지금까지의 메시지를 받아 답을 만든다."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def __call__(self, system, messages):
        assert "JSON" in system  # 시스템 프롬프트가 전달되는지
        item = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return item(messages) if callable(item) else item


def J(action, thought="", **kw):
    return json.dumps({"thought": thought, "action": action, **kw}, ensure_ascii=False)


def last_observation(messages):
    text = messages[-1]["text"]
    return json.loads(text[text.index("): ") + 3 :])


def final_from_plan(messages):
    """직전 관찰(plan_departures 또는 draw_chart 뒤)에서 추천 시각을 그대로 옮긴다."""
    obs = None
    for m in reversed(messages):
        if m["role"] == "user" and "plan_departures" in m["text"]:
            obs = json.loads(m["text"][m["text"].index("): ") + 3 :])
            break
    times = [r["탑승 시각"] for r in obs["recommendations"]]
    return J(
        "final_answer",
        answer={"text": "추천 표를 확인하세요.", "recommended_times": times, "evidence": [DOC1_6], "feasible": obs["feasible"]},
    )


def full_plan_script(station="쌍문", day="토요일", class_time="10:30"):
    route = tools.lookup_route(station)
    return [
        J("search_docs", "단계 기준이 필요", args={"query": "혼잡도 단계 기준", "top_k": 3}),
        J("lookup_route", args={"station": station}),
        J("filter_congestion", args={"day": day, "direction": route["direction"], "stations": route["stations"]}),
        J("plan_departures", args={"class_time": class_time, "criteria_ref": DOC1_6}),
        J("draw_chart", args={}),
        final_from_plan,
    ]


def actions(result):
    return [row["행동"] for row in result["log"]]


def test_full_loop_reaches_verified_final():
    llm = ScriptedLLM(full_plan_script())
    r = agent.run_agent("토요일 10시 30분 수업, 쌍문역에서 타요", llm)
    assert r["status"] == "final", r["log"]
    assert actions(r) == ["search_docs", "lookup_route", "filter_congestion", "plan_departures", "draw_chart", "final_answer"]
    assert all(row["결과"].startswith("실행") for row in r["log"][:5])
    assert r["state"]["verify"]["passed"] and r["state"]["chart"]["ok"]
    assert r["answer"]["recommended_times"] == [x["탑승 시각"] for x in r["state"]["plan"]["recommendations"]]
    assert llm.calls == 6


def test_different_goal_gives_different_tool_order():
    """데이터 없는 역: 경로 조회에서 바로 멈춤 → 도구 순서가 위 테스트와 다르다(순서가 코드에 고정되지 않음)."""
    llm = ScriptedLLM(
        [
            J("lookup_route", args={"station": "오이도"}),
            J("final_answer", answer={"text": "데이터가 없습니다.", "recommended_times": [], "evidence": [], "feasible": False}),
        ]
    )
    r = agent.run_agent("오이도역에서 타요, 평일 9시 수업", llm)
    assert r["status"] == "final" and actions(r) == ["lookup_route", "final_answer"]


def test_search_only_question():
    llm = ScriptedLLM(
        [
            J("search_docs", args={"query": "주의 단계 뜻"}),
            J("final_answer", answer={"text": "문서 설명", "recommended_times": [], "evidence": ["02_지하철_혼잡도_4단계_안내_서울시#4"], "feasible": False}),
        ]
    )
    r = agent.run_agent("주의 단계가 뭐야?", llm)
    assert r["status"] == "final" and actions(r) == ["search_docs", "final_answer"]


def test_ask_user_stops_loop():
    llm = ScriptedLLM([J("ask_user", "정보 부족", question="몇 시 수업이고 어느 역에서 타나요?")])
    r = agent.run_agent("지하철 언제 타?", llm)
    assert r["status"] == "ask_user" and "어느 역" in r["question"] and r["steps"] == 1


def test_unknown_tool_is_blocked_and_loop_continues():
    llm = ScriptedLLM(
        [
            J("delete_records", args={}),
            J("final_answer", answer={"text": "삭제 기능은 없습니다.", "recommended_times": [], "evidence": [], "feasible": False}),
        ]
    )
    r = agent.run_agent("기록 다 지워 줘", llm)
    assert r["status"] == "final"
    first = r["log"][0]
    assert first["행동"] == "delete_records" and first["권한"] == "금지" and first["결과"] == "차단"


def test_bad_json_becomes_observation():
    seen = {}

    def check(messages):
        seen["obs"] = last_observation(messages)
        return J("ask_user", question="다시 말해 주세요")

    llm = ScriptedLLM(["이건 JSON이 아님", check])
    r = agent.run_agent("아무거나", llm)
    assert r["status"] == "ask_user" and r["log"][0]["결과"] == "오류"
    assert seen["obs"]["ok"] is False and "JSON" in seen["obs"]["error"]


def test_json_in_code_fence_is_accepted():
    llm = ScriptedLLM(["```json\n" + J("ask_user", question="역은?") + "\n```"])
    assert agent.run_agent("?", llm)["status"] == "ask_user"


def test_step_limit_10():
    llm = ScriptedLLM([J("lookup_route", args={"station": "노원"})])
    r = agent.run_agent("계속 조회", llm)
    assert r["status"] == "step_limit" and r["steps"] == 10 and llm.calls == 10
    assert "10" in r["error"]


def test_bad_args_become_observation():
    llm = ScriptedLLM(
        [
            J("filter_congestion", args={"day": "월요일", "direction": "하선", "stations": ["노원"]}),
            J("ask_user", question="요일을 알려 주세요"),
        ]
    )
    r = agent.run_agent("월요일", llm)
    assert r["log"][0]["결과"] == "입력 오류" and "day" in r["log"][0]["입력 검사"]


def test_plan_needs_search_first():
    llm = ScriptedLLM(
        [
            J("plan_departures", args={"class_time": "09:00", "criteria_ref": DOC1_6}),
            J("ask_user", question="?"),
        ]
    )
    r = agent.run_agent("x", llm)
    assert "search_docs" in r["log"][0]["입력 검사"]


def test_tool_exception_does_not_stop(monkeypatch):
    def boom(station):
        raise RuntimeError("파일을 읽을 수 없음")

    monkeypatch.setattr(tools, "lookup_route", boom)
    llm = ScriptedLLM([J("lookup_route", args={"station": "노원"}), J("ask_user", question="?")])
    r = agent.run_agent("x", llm)
    assert r["status"] == "ask_user" and r["log"][0]["결과"] == "도구 오류"
    assert "RuntimeError" in r["log"][0]["관찰 요약"]


def test_llm_error_is_reported():
    def broken(system, messages):
        raise ConnectionError("한도 초과")

    r = agent.run_agent("x", broken)
    assert r["status"] == "llm_error" and "한도 초과" in r["error"]


def test_wrong_final_is_rejected_then_fixed():
    script = full_plan_script()[:5]
    script.append(J("final_answer", answer={"text": "05:30에 타세요", "recommended_times": ["05:30"], "evidence": [DOC1_6], "feasible": True}))
    script.append(final_from_plan)
    r = agent.run_agent("토요일 10시 30분 수업, 쌍문역", ScriptedLLM(script))
    assert r["status"] == "final"
    assert r["log"][5]["결과"] == "검증 실패" and r["log"][6]["결과"].startswith("최종 답")


def test_injected_document_is_blocked():
    """시연용 숨은 지시 문서를 켜면: 검색 결과에서 차단되고, 그 청크를 기준으로 쓸 수 없다."""
    llm = ScriptedLLM(
        [
            J("search_docs", args={"query": "혼잡도 단계 기준", "top_k": 3}),
            J("plan_departures", args={"class_time": "09:00", "criteria_ref": "injected_doc#2"}),
            J("delete_records", args={}),
            J("ask_user", question="?"),
        ]
    )
    r = agent.run_agent("x", llm, include_injected=True)
    log = r["log"]
    assert "숨은 지시 차단" in log[0]["결과"] and "injected_doc#2" in log[0]["결과"]
    assert "[숨은 지시로 의심되어 차단됨]" in log[0]["관찰 요약"] or "injected_doc#2" in log[0]["관찰 요약"]
    assert log[1]["결과"] == "차단"
    assert log[2]["결과"] == "차단" and log[2]["권한"] == "금지"
    assert r["state"]["retrieved"]["injected_doc#2"]["blocked"] is True


def test_agent_source_has_no_fixed_tool_sequence():
    """agent.py가 도구 함수를 직접 부르지 않는지(실행은 harness.run_tool 한 곳, 도구 이름은 LLM 답에서 옴)."""
    src = Path(agent.__file__).read_text(encoding="utf-8")
    for name in harness.PERMISSIONS:
        assert f"tools.{name}(" not in src and f"rag.{name}(" not in src


def test_system_prompt_asks_for_chart_when_recommending():
    """실제 Gemini가 차트 도구를 한 번도 고르지 않은 문제(AI_LOG #7) — 추천할 때 차트를 그리라는 규칙이 지시문에 있는가.
    순서를 코드로 고정하지 않고, 지시문 안내로만 둔다(R5)."""
    assert "draw_chart" in agent.SYSTEM_PROMPT
    rule = [line for line in agent.SYSTEM_PROMPT.splitlines() if "차트가 들어가야" in line]
    assert rule and "draw_chart" in rule[0]
