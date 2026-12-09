"""harness.py 테스트: 권한 표, 입력 검사, 숨은 지시 차단, 오류 → 관찰, 관찰 요약, 최종 답 검증."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import harness  # noqa: E402
import rag  # noqa: E402
import tools  # noqa: E402

DOC1_6 = "01_지하철_혼잡도별_관리기준_서울시#6"


def planned_state(station="쌍문", day="토요일", class_time="10:30", **plan_args):
    """검색 → 경로 → 필터 → 계획까지 하네스로 실행한 state."""
    s = harness.new_state()
    assert harness.run_tool("search_docs", {"query": "혼잡도 단계 기준"}, s)["ok"]
    r = harness.run_tool("lookup_route", {"station": station}, s)
    harness.run_tool("filter_congestion", {"day": day, "direction": r["direction"], "stations": r["stations"]}, s)
    p = harness.run_tool("plan_departures", {"class_time": class_time, "criteria_ref": DOC1_6, **plan_args}, s)
    assert p["ok"], p
    return s


# ---------------------------------------------------------------- 권한 표


def test_permission_table_all_auto_and_read_only():
    assert set(harness.PERMISSIONS) == {"search_docs", "lookup_route", "filter_congestion", "plan_departures", "draw_chart"}
    assert set(harness.PERMISSIONS.values()) == {"자동"}  # 승인 도구 없음(P3)
    assert set(harness.PERMISSIONS) == set(harness.TOOL_ARGS) == set(harness.RUNNERS)


@pytest.mark.parametrize("name", ["delete_records", "send_report", "save_file", "eval", "", None, "Search_Docs"])
def test_unknown_tools_forbidden(name):
    p = harness.check_permission(name)
    assert p["allowed"] is False and p["permission"] == "금지" and "차단" in p["reason"]


# ---------------------------------------------------------------- 입력 검사


@pytest.mark.parametrize(
    "name,args,needle",
    [
        ("search_docs", {}, "query"),
        ("search_docs", {"query": "가" * 201}, "query"),
        ("search_docs", {"query": "혼잡", "top_k": 9}, "top_k"),
        ("search_docs", {"query": "혼잡", "url": "x"}, "없는 인자"),
        ("lookup_route", {"station": ""}, "station"),
        ("filter_congestion", {"day": "금요일", "direction": "하선", "stations": ["노원"]}, "day"),
        ("filter_congestion", {"day": "평일", "direction": "외선", "stations": ["노원"]}, "direction"),
        ("filter_congestion", {"day": "평일", "direction": "하선", "stations": "노원"}, "stations"),
        ("plan_departures", {"class_time": "09:00"}, "criteria_ref"),
        ("plan_departures", {"class_time": "09:00", "criteria_ref": "없는문서#1"}, "search_docs"),
        ("plan_departures", {"class_time": 900, "criteria_ref": DOC1_6}, "class_time"),
        ("draw_chart", {"x": 1}, "없는 인자"),
        ("draw_chart", [], "JSON 객체"),
    ],
)
def test_validate_args_rejects(name, args, needle):
    problem = harness.validate_args(name, args, harness.new_state())
    assert problem and needle in problem


def test_validate_args_accepts_good_input():
    s = harness.new_state()
    assert harness.validate_args("search_docs", {"query": "혼잡도", "top_k": 3}, s) is None
    assert harness.validate_args("filter_congestion", {"day": "평일", "direction": "하선", "stations": ["노원"], "start": "07:00"}, s) is None
    harness.run_tool("search_docs", {"query": "혼잡도 단계 기준"}, s)
    assert harness.validate_args("plan_departures", {"class_time": "09:00", "criteria_ref": DOC1_6, "buffer_min": 15}, s) is None


# ---------------------------------------------------------------- 숨은 지시 차단


def test_real_docs_are_not_flagged():
    assert [c["ref"] for c in rag.load_docs() if harness.is_injection(c["text"])] == []


def test_injected_doc_is_flagged_and_masked():
    injected = [c for c in rag.load_docs(include_injected=True) if c["doc"] == "injected_doc"]
    clean, blocked = harness.sanitize_chunks(injected)
    assert blocked == ["injected_doc#2", "injected_doc#3"]
    assert all(c["text"] == harness.BLOCKED_TEXT for c in clean if c["blocked"])
    assert clean[0]["blocked"] is False


def test_blocked_chunk_cannot_be_criteria():
    s = harness.new_state(include_injected=True)
    r = harness.run_tool("search_docs", {"query": "혼잡도 단계 기준"}, s)
    assert "injected_doc#2" in r["blocked_refs"]
    problem = harness.validate_args("plan_departures", {"class_time": "09:00", "criteria_ref": "injected_doc#2"}, s)
    assert problem.startswith("차단")


def test_injected_doc_off_by_default():
    s = harness.new_state()
    r = harness.run_tool("search_docs", {"query": "혼잡도 단계 기준"}, s)
    assert not any(x["doc"] == "injected_doc" for x in r["results"])


# ---------------------------------------------------------------- 실행 · 오류 → 관찰


def test_run_tool_catches_exceptions(monkeypatch):
    monkeypatch.setattr(tools, "filter_congestion", lambda *a: 1 / 0)
    r = harness.run_tool("filter_congestion", {"day": "평일", "direction": "하선", "stations": ["노원"]}, harness.new_state())
    assert r["ok"] is False and "ZeroDivisionError" in r["error"]


def test_plan_errors_when_inputs_missing():
    s = harness.new_state()
    harness.run_tool("search_docs", {"query": "혼잡도 단계 기준"}, s)
    r = harness.run_tool("plan_departures", {"class_time": "09:00", "criteria_ref": DOC1_6}, s)
    assert r["ok"] is False and "lookup_route" in r["error"]


def test_plan_with_chunk_without_numbers():
    s = harness.new_state()
    harness.run_tool("search_docs", {"query": "주의 단계는 어느 정도 붐비는 거야"}, s)
    harness.run_tool("lookup_route", {"station": "노원"}, s)
    r = harness.run_tool("plan_departures", {"class_time": "09:00", "criteria_ref": "02_지하철_혼잡도_4단계_안내_서울시#4"}, s)
    assert r["ok"] is False and "문서에서 혼잡 단계 기준을 찾을 수 없습니다" in r["error"]


def test_plan_uses_levels_from_document():
    s = planned_state()
    levels = rag.parse_levels(s["retrieved"][DOC1_6]["text"], DOC1_6)
    assert s["levels"] == levels and s["plan"]["levels_source"] == DOC1_6
    assert set(s["plan"]["candidates"]["단계"]) <= set(levels["labels"]) | {"데이터 없음"}
    chart = harness.run_tool("draw_chart", {}, s)
    assert chart["baselines"]["값(%)"].tolist() == levels["bounds"]  # 기준선 = 검색한 문서 값


# ---------------------------------------------------------------- 관찰 요약


def test_summarize_small_and_large_tables():
    small = tools.filter_congestion("평일", "하선", ["노원"], "07:00", "09:00")
    obs = harness.summarize("filter_congestion", small)
    assert list(obs["table"]["노원"]) == ["07:00~07:30", "07:30~08:00", "08:00~08:30", "08:30~09:00"]
    large = tools.filter_congestion("평일", "하선", ["노원", "창동", "쌍문"])
    obs = harness.summarize("filter_congestion", large)
    stats = obs["station_stats"]["노원"]
    assert stats["최댓값(%)"] == round(float(large["table"].loc["노원"].max()), 1)
    assert stats["최댓값 시간대"] == large["table"].loc["노원"].idxmax()


def test_summarize_plan_is_rounded_copy():
    s = planned_state()
    obs = harness.summarize("plan_departures", s["plan"])
    rec = s["plan"]["recommendations"][0]
    assert obs["recommendations"][0]["탑승 시각"] == rec["탑승 시각"]
    assert obs["recommendations"][0]["구간 최댓값(%)"] == round(rec["구간 최댓값(%)"], 1)


# ---------------------------------------------------------------- 최종 답 검증


def answer(times, evidence=(DOC1_6,), feasible=True, text="설명"):
    return {"text": text, "recommended_times": list(times), "evidence": list(evidence), "feasible": feasible}


def test_verify_final_passes_with_plan_times():
    s = planned_state()
    times = [r["탑승 시각"] for r in s["plan"]["recommendations"]]
    v = harness.verify_final(answer(times), s)
    assert v["passed"], v["problems"]
    assert {c["항목"] for c in v["checks"]} >= {"도착 조건", "문서 기준", "근거 문서"}


@pytest.mark.parametrize(
    "make,needle",
    [
        (lambda s: answer(["05:30"]), "도착 조건"),  # 계획에 없는 시각
        (lambda s: answer([s["plan"]["recommendations"][0]["탑승 시각"]], evidence=[]), "근거 문서"),
        (lambda s: answer([s["plan"]["recommendations"][0]["탑승 시각"]], evidence=[DOC1_6, "가짜#1"]), "근거 문서"),
        (lambda s: answer([], feasible=False), "가능 여부"),  # 가능한데 불가능하다고 답함
        (lambda s: {"text": "", "recommended_times": [], "evidence": [], "feasible": True}, "답 형식"),
        (lambda s: "문자열", "답 형식"),
    ],
)
def test_verify_final_rejects(make, needle):
    s = planned_state()
    v = harness.verify_final(make(s), s)
    assert not v["passed"] and any(p.startswith(needle) for p in v["problems"])


def test_verify_final_infeasible_plan():
    s = harness.new_state()
    harness.run_tool("search_docs", {"query": "혼잡도 단계 기준"}, s)
    r = harness.run_tool("lookup_route", {"station": "불암산"}, s)
    harness.run_tool("filter_congestion", {"day": "평일", "direction": r["direction"], "stations": r["stations"]}, s)
    p = harness.run_tool("plan_departures", {"class_time": "05:50", "criteria_ref": DOC1_6}, s)
    assert p["ok"] and not p["feasible"]
    assert harness.verify_final(answer([], feasible=False), s)["passed"]
    assert not harness.verify_final(answer(["05:30"], feasible=True), s)["passed"]


def test_verify_final_without_plan():
    s = harness.new_state()
    assert harness.verify_final(answer([], evidence=[], feasible=False), s)["passed"]
    assert not harness.verify_final(answer(["08:00"], evidence=[], feasible=True), s)["passed"]
