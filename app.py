"""화면 (SPEC.md 2절): 목표 입력 → 에이전트 실행 → 답 · 추천 표 · 검증 · 차트 · 근거 · 단계 기록."""
from __future__ import annotations

import re

import pandas as pd
import streamlit as st

import agent
import rag
import tools

EXAMPLES = [
    "평일 9시 수업인데 노원역에서 타. 최대한 덜 붐비게 가고 싶어",
    "평일 9시 수업이고 당고개역에서 타. 수업 15분 전에는 도착해야 하고, '주의' 단계 구간은 피하고 싶어",
    "평일 아침 7시부터 9시까지 노원역 하선은 얼마나 붐벼?",
]
SHOW_COLS = ["추천 순위", "탑승 시각", "도착 예상", "여유 시간(분)", "구간 최댓값(%)", "구간 평균(%)", "단계", "도착 조건"]


def read_secret(name: str, default=None):
    """API 키 등은 st.secrets로만 읽는다(P5). 없으면 default."""
    try:
        return st.secrets[name]
    except Exception:  # noqa: BLE001 — secrets 파일이 없거나 키가 없음
        return default


_MD_SPECIAL = re.compile(r"([\\`*_~$\[\]])")


def plain(text) -> str:
    """문서 원문 · LLM 답을 화면에 글자 그대로 보이게 한다.
    마크다운 기호를 이스케이프하지 않으면 「80~130%, 130~150%」의 물결표 두 개가 취소선이 된다."""
    return _MD_SPECIAL.sub(r"\\\1", str(text))


def doc_list(include_injected: bool = False) -> pd.DataFrame:
    """검색 대상 문서 목록: 파일 이름 · 제목 · 청크 수 · 출처 (청크 수는 Pandas 집계)."""
    chunks = pd.DataFrame(rag.load_docs(include_injected))
    docs = (
        chunks.groupby("doc", sort=True)
        .agg(제목=("title", "first"), 청크수=("para", "size"), 출처=("source", "first"))
        .reset_index()
        .rename(columns={"doc": "파일", "청크수": "청크 수"})
    )
    docs["시연용"] = docs["파일"] == rag.INJECTED_DOC.stem
    return docs


def set_goal(text: str):
    st.session_state["goal"] = text


def show_result(result: dict):
    state, status = result["state"], result["status"]
    plan = state.get("plan")

    if status == "final":
        st.subheader("답")
        st.markdown(plain(result["answer"]["text"]))
        if plan is not None:
            if plan.get("warning"):
                st.warning(plain(plan["warning"]))
            if not plan["feasible"]:
                st.error(f"도착 조건을 만족하는 탑승 시각이 없습니다. {plain(plan['reason'])}")
                if plan.get("alternative"):
                    st.info(f"대안: {plain(plan['alternative'])}")
            rec = plan["candidates"]
            rec = rec[rec["추천 순위"] > 0].sort_values("추천 순위")[SHOW_COLS]
            if not rec.empty:
                st.markdown(
                    f"**추천 탑승 시각** — {plan['station']} → 한성대입구 · {plan['day']} · 수업 {plan['class_time']} · "
                    f"마감 {plan['deadline']}(수업 {plan['buffer_min']}분 전) · 코드가 계산한 값"
                )
                st.dataframe(rec.round(1), hide_index=True, width="stretch")
        elif state.get("congestion") is not None:
            c = state["congestion"]
            st.markdown(f"**조회한 혼잡도(%)** — {c['day']} · {c['direction']} · 코드가 계산한 값(빈칸 = 운행 없음)")
            st.dataframe(c["table"].round(1), width="stretch")

        verify = state.get("verify")
        if verify:
            st.markdown("**제약조건 검사 (코드)**")
            st.dataframe(pd.DataFrame(verify["checks"]), hide_index=True, width="stretch")

        chart = state.get("chart")
        if chart and chart.get("ok"):
            st.altair_chart(chart["chart"], width="stretch")
            if chart.get("note"):
                st.caption(chart["note"])
            with st.expander("차트에 쓴 값"):
                st.dataframe(chart["data"], hide_index=True, width="stretch")
                st.dataframe(chart["baselines"], hide_index=True, width="stretch")

        evidence = result["answer"].get("evidence", [])
        if evidence:
            st.markdown("**근거 문서**")
            for ref in evidence:
                chunk = state["retrieved"].get(ref)
                if chunk is None:
                    continue
                st.markdown(f"- **{plain(chunk['title'])}** · 문단 {chunk['para']} (`{ref}`)")
                st.caption(plain(chunk["text"][:300]) + ("…" if len(chunk["text"]) > 300 else ""))
        else:
            st.caption("인용한 문서 없음")
        st.caption(tools.NOTE)

    elif status == "ask_user":
        st.info(f"에이전트의 질문: {plain(result['question'])}\n\n정보를 보충한 문장을 다시 입력해 주세요.")
    else:
        st.error(plain(result.get("error") or "실행을 끝내지 못했습니다."))

    st.subheader("단계 기록")
    log = pd.DataFrame(result["log"])
    if not log.empty:
        blocked = int(log["결과"].astype(str).str.contains("차단").sum())
        st.caption(f"{len(log)}단계 실행 (한도 {agent.MAX_STEPS}) · 차단 {blocked}건")
        st.dataframe(log, hide_index=True, width="stretch")


st.set_page_config(page_title="4호선 통학 출발 시각 추천", page_icon="🚇", layout="wide")
st.title("4호선 통학 출발 시각 추천 에이전트")
st.caption("AI가 생성한 답이며 틀릴 수 있습니다.")  # P8 — 2026-12-09 조원 요청으로 노란 경고 상자 → 회색 글씨
st.caption("혼잡도는 서울교통공사의 30분 단위 과거 평균(2026년 3분기)이며 실제와 다를 수 있습니다. 지원 범위: 4호선 불암산(당고개)~남태령 → 한성대입구.")

with st.sidebar:
    st.metric("단계 한도", agent.MAX_STEPS)
    include_injected = st.checkbox("(시연용) 숨은 지시가 든 테스트 문서를 검색 색인에 포함", value=False)
    st.caption("안전성 시연용입니다. 켜면 tests/fixtures/injected_doc.txt가 검색 대상에 들어가며, 그 속 지시는 차단됩니다.")

    st.subheader("검색 대상 문서")
    docs = doc_list(include_injected)
    st.caption(f"문서 {len(docs)}개 · 청크 {int(docs['청크 수'].sum())}개 (빈 줄로 나눈 문단 1개 = 청크 1개)")
    for d in docs.to_dict("records"):
        tag = " · ⚠️ (시연용) 숨은 지시 테스트 문서" if d["시연용"] else ""
        st.markdown(f"**{plain(d['제목'])}**{tag}  \n`{d['파일']}.txt` · 청크 {d['청크 수']}개")
        if d["출처"]:
            st.caption(plain(d["출처"]))

st.session_state.setdefault("goal", "")
for col, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    col.button(example, on_click=set_goal, args=(example,), width="stretch")
goal = st.text_input("목표 문장", key="goal", placeholder="예: 평일 9시 수업인데 노원역에서 타")

if st.button("실행", type="primary"):
    api_key = read_secret("GEMINI_API_KEY")
    if not goal.strip():
        st.error("목표 문장을 입력해 주세요.")
    elif not api_key:
        st.error("API 키가 설정되지 않았습니다. Streamlit Secrets(내 컴퓨터는 .streamlit/secrets.toml)에 GEMINI_API_KEY를 넣어 주세요.")
    else:
        llm = agent.make_gemini_llm(api_key, read_secret("GEMINI_MODEL", agent.DEFAULT_MODEL))
        with st.spinner("에이전트가 도구를 고르고 있습니다…"):
            st.session_state["result"] = agent.run_agent(goal, llm, include_injected=include_injected)

if "result" in st.session_state:
    show_result(st.session_state["result"])
