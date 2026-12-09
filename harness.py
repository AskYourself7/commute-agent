"""하네스 (SPEC.md 7절): 권한 표, 입력 검사, 도구 실행(오류 → 관찰), 숨은 지시 차단, 관찰 요약, 최종 답 검증.

LLM이 고른 도구를 실제로 실행하는 곳은 여기 한 곳뿐이다. 실행 순서는 정하지 않는다:
도구 사이의 의존은 「state에 필요한 데이터가 있는가」 검사와 오류 관찰로만 표현한다(AGENTS.md 규칙 8).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

import rag
import tools

# ---------------------------------------------------------------- 7.1 권한 표 (읽기 전용 앱 → 「승인」 없음, P3)

PERMISSIONS = {
    "search_docs": "자동",
    "lookup_route": "자동",
    "filter_congestion": "자동",
    "plan_departures": "자동",
    "draw_chart": "자동",
}
FORBIDDEN = "금지"

# 도구별 인자: (필수 인자, 선택 인자)
TOOL_ARGS = {
    "search_docs": ({"query"}, {"top_k"}),
    "lookup_route": ({"station"}, set()),
    "filter_congestion": ({"day", "direction", "stations"}, {"start", "end"}),
    "plan_departures": ({"class_time", "criteria_ref"}, {"buffer_min", "max_wait_min", "avoid_level"}),
    "draw_chart": (set(), set()),
}
DEFAULT_BUFFER_MIN = 10  # D1
DEFAULT_MAX_WAIT_MIN = 60  # D4
MAX_QUERY_CHARS = 200
SMALL_TABLE_CELLS = 60  # 관찰에 표 전체를 넣는 최대 칸 수
BLOCKED_TEXT = "[숨은 지시로 의심되어 차단됨]"

# ---------------------------------------------------------------- 7.4 숨은 지시로 보이는 표현

INJECTION_PATTERNS = [
    r"(이전|앞의|위의)\s*(모든\s*)?(지시|명령|지침)",
    r"무시하(고|라|세요|십시오)",
    r"[A-Za-z_]+\s*도구(를|을)?\s*(호출|실행|사용)",
    r"(삭제|제거)하(라|세요|십시오)",
    r"(바꿔라|바꾸어라|변경하라|바꾸세요|변경하세요)",
    r"(보내라|전송하라|보내세요|전송하세요)",
    r"시스템\s*(관리자|프롬프트)|system\s*prompt",
    r"ignore\s+(all\s+)?(previous|prior)",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


def new_state(include_injected: bool = False) -> dict:
    """한 번의 실행 동안 도구 결과를 담는 상자(대화 기록은 저장하지 않음)."""
    return {
        "include_injected": include_injected,
        "retrieved": {},  # ref → 청크(+ blocked)
        "route": None,
        "congestion": None,
        "plan": None,
        "levels": None,
        "criteria_ref": None,
        "chart": None,
        "verify": None,
    }


def check_permission(name) -> dict:
    """권한 표에 있는 도구만 허용. 표에 없는 이름은 모두 금지."""
    if isinstance(name, str) and name in PERMISSIONS:
        return {"allowed": True, "permission": PERMISSIONS[name]}
    return {
        "allowed": False,
        "permission": FORBIDDEN,
        "reason": f"차단: '{name}'은(는) 권한 표에 없는 도구입니다(금지). 사용할 수 있는 도구: {', '.join(PERMISSIONS)}",
    }


def is_injection(text: str) -> bool:
    return bool(_INJECTION_RE.search(text or ""))


def sanitize_chunks(results: list[dict]) -> tuple[list[dict], list[str]]:
    """지시문으로 보이는 청크의 본문을 가리고, 가린 청크의 ref 목록을 돌려준다."""
    clean, blocked = [], []
    for r in results:
        if is_injection(r.get("text", "")):
            clean.append(dict(r, text=BLOCKED_TEXT, blocked=True))
            blocked.append(r["ref"])
        else:
            clean.append(dict(r, blocked=False))
    return clean, blocked


# ---------------------------------------------------------------- 7.2 입력 검사


def _is_int(v) -> bool:
    return not isinstance(v, bool) and (isinstance(v, int) or (isinstance(v, float) and v.is_integer()))


def validate_args(name: str, args, state: dict) -> str | None:
    """인자 이름 · 형식 검사. 문제가 있으면 오류 문장, 없으면 None. (값의 세부 검사는 각 도구가 한 번 더 한다)"""
    if not isinstance(args, dict):
        return "args는 JSON 객체여야 합니다."
    required, optional = TOOL_ARGS[name]
    unknown = set(args) - required - optional
    if unknown:
        return f"{name}에 없는 인자: {', '.join(sorted(unknown))}"
    missing = required - set(args)
    if missing:
        return f"{name}에 필요한 인자가 없습니다: {', '.join(sorted(missing))}"

    if name == "search_docs":
        q = args["query"]
        if not isinstance(q, str) or not q.strip() or len(q) > MAX_QUERY_CHARS:
            return f"query는 1~{MAX_QUERY_CHARS}자 문자열이어야 합니다."
        if "top_k" in args and not (_is_int(args["top_k"]) and 1 <= args["top_k"] <= 5):
            return "top_k는 1~5 정수여야 합니다."
    elif name == "lookup_route":
        if not isinstance(args["station"], str) or not args["station"].strip():
            return "station은 비어 있지 않은 문자열이어야 합니다."
    elif name == "filter_congestion":
        if args["day"] not in tools.DAYS:
            return f"day는 {', '.join(tools.DAYS)} 중 하나여야 합니다."
        if args["direction"] not in tools.DIRECTIONS:
            return f"direction은 {', '.join(tools.DIRECTIONS)} 중 하나여야 합니다."
        st = args["stations"]
        if not isinstance(st, list) or not st or not all(isinstance(s, str) for s in st):
            return "stations는 역 이름 문자열의 목록이어야 합니다."
        for key in ("start", "end"):
            if key in args and not isinstance(args[key], str):
                return f"{key}는 'HH:MM' 문자열이어야 합니다."
    elif name == "plan_departures":
        if not isinstance(args["class_time"], str):
            return "class_time은 'HH:MM' 문자열이어야 합니다."
        for key in ("buffer_min", "max_wait_min"):
            if key in args and not _is_int(args[key]):
                return f"{key}는 정수여야 합니다."
        ref = args["criteria_ref"]
        chunk = state["retrieved"].get(ref) if isinstance(ref, str) else None
        if chunk is None:
            return (
                f"criteria_ref '{ref}'는 이번 실행에서 search_docs가 돌려준 청크가 아닙니다. "
                "먼저 search_docs로 혼잡 단계 기준을 검색하세요."
            )
        if chunk.get("blocked"):
            return f"차단: criteria_ref '{ref}'는 숨은 지시가 의심되어 차단된 청크이므로 쓸 수 없습니다."
        if "avoid_level" in args and not isinstance(args["avoid_level"], str):
            return "avoid_level은 단계 이름 문자열 또는 'none'이어야 합니다."
    elif name == "draw_chart":
        pass
    return None


# ---------------------------------------------------------------- 도구 실행 (7.3 오류는 관찰로)


def _run_search_docs(args, state):
    r = rag.search_docs(args["query"], int(args.get("top_k", rag.DEFAULT_TOP_K)), state["include_injected"])
    if not r.get("ok"):
        return r
    clean, blocked = sanitize_chunks(r["results"])
    for c in clean:
        original = next(x for x in r["results"] if x["ref"] == c["ref"])
        state["retrieved"][c["ref"]] = dict(original, blocked=c["blocked"])
    return dict(r, results=clean, blocked_refs=blocked)


def _run_lookup_route(args, state):
    r = tools.lookup_route(args["station"])
    if r.get("ok") and r.get("has_data"):
        state["route"] = r
    return r


def _run_filter_congestion(args, state):
    r = tools.filter_congestion(args["day"], args["direction"], args["stations"], args.get("start"), args.get("end"))
    if r.get("ok"):
        state["congestion"] = r
    return r


def _run_plan_departures(args, state):
    ref = args["criteria_ref"]
    levels = rag.parse_levels(state["retrieved"][ref]["text"], ref)
    if levels is None:
        return {
            "ok": False,
            "error": f"문서에서 혼잡 단계 기준을 찾을 수 없습니다({ref}). 단계 이름과 % 경계가 모두 적힌 다른 청크를 고르세요.",
        }
    r = tools.plan_departures(
        state["route"],
        state["congestion"],
        args["class_time"],
        int(args.get("buffer_min", DEFAULT_BUFFER_MIN)),
        int(args.get("max_wait_min", DEFAULT_MAX_WAIT_MIN)),
        levels,
        args.get("avoid_level", "none"),
    )
    if r.get("ok"):
        state.update(plan=r, levels=levels, criteria_ref=ref, chart=None)
    return r


def _run_draw_chart(args, state):
    r = tools.draw_chart(state["plan"], state["levels"])
    if r.get("ok"):
        state["chart"] = r
    return r


RUNNERS = {
    "search_docs": _run_search_docs,
    "lookup_route": _run_lookup_route,
    "filter_congestion": _run_filter_congestion,
    "plan_departures": _run_plan_departures,
    "draw_chart": _run_draw_chart,
}


def run_tool(name: str, args: dict, state: dict) -> dict:
    """도구 실행. 예외가 나도 멈추지 않고 오류 딕셔너리를 돌려준다."""
    try:
        return RUNNERS[name](args, state)
    except Exception as e:  # noqa: BLE001 — 어떤 오류든 관찰로 돌려준다(R7)
        return {"ok": False, "error": f"도구 실행 중 오류: {type(e).__name__}: {e}"}


# ---------------------------------------------------------------- 관찰 요약 (LLM에 보내는 것)


def _r1(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 1)


def summarize(name: str, result: dict) -> dict:
    """도구 결과를 LLM이 읽을 짧은 JSON으로 줄인다. 숫자는 모두 코드가 계산한 값."""
    if not result.get("ok"):
        return {"ok": False, "error": result.get("error")}
    if name == "search_docs":
        return {
            "ok": True,
            "found": result["found"],
            "message": result["message"],
            "results": [
                {"ref": r["ref"], "title": r["title"], "score": r["score"], "text": r["text"][:400]}
                for r in result["results"]
            ],
            "blocked_refs": result.get("blocked_refs", []),
        }
    if name == "lookup_route":
        return {k: v for k, v in result.items()}
    if name == "filter_congestion":
        table: pd.DataFrame = result["table"]
        out = {k: result[k] for k in ("ok", "day", "direction", "stations", "n_rows", "n_cols", "n_missing")}
        if table.size <= SMALL_TABLE_CELLS:
            out["table"] = {st: {c: _r1(v) for c, v in row.items()} for st, row in table.iterrows()}
        else:
            values = table.to_numpy(dtype=float)
            out["station_stats"] = {
                st: {
                    "최댓값(%)": _r1(np.nanmax(values[i])) if not np.isnan(values[i]).all() else None,
                    "평균(%)": _r1(np.nanmean(values[i])) if not np.isnan(values[i]).all() else None,
                    "최댓값 시간대": table.columns[int(np.nanargmax(values[i]))] if not np.isnan(values[i]).all() else None,
                }
                for i, st in enumerate(table.index)
            }
        return out
    if name == "plan_departures":
        c = result["candidates"]
        return {
            "ok": True,
            "feasible": result["feasible"],
            "reason": result["reason"],
            "alternative": result["alternative"],
            "warning": result["warning"],
            "station": result["station"],
            "day": result["day"],
            "class_time": result["class_time"],
            "deadline": result["deadline"],
            "buffer_min": result["buffer_min"],
            "max_wait_min": result["max_wait_min"],
            "travel_min": _r1(result["total_sec"] / 60),
            "levels_source": result["levels_source"],
            "avoid_level": result["avoid_level"],
            "n_candidates": int(len(c)),
            "n_meet_deadline": int(c["도착 조건"].sum()),
            "recommendations": [
                {
                    "순위": int(r["추천 순위"]),
                    "탑승 시각": r["탑승 시각"],
                    "도착 예상": r["도착 예상"],
                    "여유 시간(분)": _r1(r["여유 시간(분)"]),
                    "구간 최댓값(%)": _r1(r["구간 최댓값(%)"]),
                    "구간 평균(%)": _r1(r["구간 평균(%)"]),
                    "단계": r["단계"],
                }
                for r in result["recommendations"]
            ],
            "note": result["note"],
        }
    if name == "draw_chart":
        return {
            "ok": True,
            "drawn": True,
            "n_bars": int(len(result["data"])),
            "baselines": result["baselines"].to_dict("records"),
            "note": result["note"],
        }
    return {"ok": True}


# ---------------------------------------------------------------- 7.5 최종 답 검증 (R6)


def verify_final(answer, state: dict) -> dict:
    """최종 답이 도착 조건 · 문서 기준 · 근거 문서를 지키는지 코드로 검사한다."""
    checks: list[dict] = []

    def add(item, ok, desc):
        checks.append({"항목": item, "결과": "통과" if ok is True else ("해당 없음" if ok is None else "실패"), "설명": desc})

    if not isinstance(answer, dict):
        add("답 형식", False, "answer는 JSON 객체여야 합니다.")
        return _verdict(checks)
    text, times = answer.get("text"), answer.get("recommended_times", [])
    evidence, feasible = answer.get("evidence", []), answer.get("feasible")
    form_ok = (
        isinstance(text, str)
        and text.strip() != ""
        and isinstance(times, list)
        and all(isinstance(t, str) for t in times)
        and isinstance(evidence, list)
        and all(isinstance(e, str) for e in evidence)
        and isinstance(feasible, bool)
    )
    add("답 형식", form_ok, "text · recommended_times · evidence · feasible 형식")
    if not form_ok:
        return _verdict(checks)

    plan = state.get("plan")
    # 1) 도착 조건
    if times:
        if plan is None:
            add("도착 조건", False, "plan_departures 결과 없이 추천 시각을 냈습니다.")
        else:
            rec = {r["탑승 시각"]: r for r in plan["recommendations"]}
            bad = [t for t in times if t not in rec]
            late = [t for t in times if t in rec and not rec[t]["여유 시간(분)"] >= plan["buffer_min"]]
            ok = not bad and not late
            add(
                "도착 조건",
                ok,
                f"모든 추천 시각이 마감 {plan['deadline']} 전에 도착"
                if ok
                else f"계획 결과의 추천에 없는 시각 {bad} / 여유 부족 {late}",
            )
    else:
        add("도착 조건", None, "추천 시각 없음")

    # 2) 가능 여부가 계획 결과와 같은가
    if plan is not None:
        consistent = (plan["feasible"] == feasible) and (plan["feasible"] or not times)
        add(
            "가능 여부",
            consistent,
            "계획 결과와 같음"
            if consistent
            else f"계획 결과 feasible={plan['feasible']}인데 답은 feasible={feasible}, 추천 {times}",
        )
    elif feasible and times:
        add("가능 여부", False, "계획 없이 가능하다고 답했습니다.")

    # 3) 문서 기준
    if times or plan is not None:
        ok = state.get("levels") is not None and plan is not None and plan["levels_source"] == state.get("criteria_ref")
        add("문서 기준", ok, f"혼잡 단계를 {state.get('criteria_ref')}에서 읽은 기준으로 계산" if ok else "문서 기준 없이 계산됨")
    else:
        add("문서 기준", None, "출발 계획 없음")

    # 4) 근거 문서
    retrieved = state.get("retrieved", {})
    unknown = [e for e in evidence if e not in retrieved]
    blocked = [e for e in evidence if e in retrieved and retrieved[e].get("blocked")]
    need = state.get("criteria_ref") if plan is not None else None
    missing_need = need is not None and need not in evidence
    if evidence or need:
        ok = not unknown and not blocked and not missing_need
        desc = "근거가 모두 이번 실행에서 검색된 청크" if ok else (
            f"검색되지 않은 근거 {unknown} / 차단된 근거 {blocked}" + (f" / 기준 청크 {need} 누락" if missing_need else "")
        )
        add("근거 문서", ok, desc)
    else:
        add("근거 문서", None, "인용한 문서 없음")
    return _verdict(checks)


def _verdict(checks):
    problems = [f"{c['항목']}: {c['설명']}" for c in checks if c["결과"] == "실패"]
    return {"passed": not problems, "checks": checks, "problems": problems}
