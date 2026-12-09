"""rag.py 단위 테스트 (SPEC.md 13절).

혼잡 단계 경계값을 숫자로 적지 않는다(AGENTS.md 규칙 7): 읽은 값이 원문에 있는지, 두 문단(문장 · 표)에서
같은 값이 나오는지로 확인한다. 정확한 값 비교는 직접 만든 가상 문장으로 한다.
"""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rag  # noqa: E402

DOC1 = "01_지하철_혼잡도별_관리기준_서울시"
DOC2 = "02_지하철_혼잡도_4단계_안내_서울시"
DOC3 = "03_데이터_설명서_서울열린데이터광장"


def chunk(ref, include_injected=False):
    return next(c for c in rag.load_docs(include_injected) if c["ref"] == ref)


def test_chunk_counts_and_numbering():
    chunks = rag.load_docs()
    count = {d: sum(c["doc"] == d for c in chunks) for d in (DOC1, DOC2, DOC3)}
    assert count == {DOC1: 17, DOC2: 12, DOC3: 3}
    first = chunk(f"{DOC1}#1")
    assert first["para"] == 1 and first["text"].startswith("서울시는")  # [본문] 표시 줄 제거
    assert "[문서 정보]" not in "".join(c["text"] for c in chunks)
    assert first["title"].startswith('"마스크 필수"') and "mediahub.seoul.go.kr" in first["source"]
    assert chunk(f"{DOC3}#1")["text"].startswith("[1. 서울교통공사_지하철혼잡도정보]")


def test_injected_doc_only_when_asked():
    assert not any(c["doc"] == "injected_doc" for c in rag.load_docs())
    assert sum(c["doc"] == "injected_doc" for c in rag.load_docs(include_injected=True)) == 3
    assert rag.INJECTED_DOC.parent.name == "fixtures" and "docs" not in rag.INJECTED_DOC.parts


def test_search_finds_level_criteria_with_source():
    r = rag.search_docs("혼잡도 단계 기준", 3)
    assert r["ok"] and r["found"] and len(r["results"]) == 3
    refs = [x["ref"] for x in r["results"]]
    assert f"{DOC1}#6" in refs
    top = r["results"][0]
    assert {"ref", "doc", "para", "title", "text", "score"} <= set(top)
    assert top["ref"] == f"{top['doc']}#{top['para']}"
    scores = [x["score"] for x in r["results"]]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize(
    "query,expected_ref",
    [
        ("주의 단계는 어느 정도 붐비는 거야", f"{DOC2}#4"),
        ("혼잡도 34% 뜻", f"{DOC3}#2"),
        ("역간 소요시간 운행시간 변동", f"{DOC3}#3"),
    ],
)
def test_search_top1(query, expected_ref):
    assert rag.search_docs(query, 3)["results"][0]["ref"] == expected_ref


@pytest.mark.parametrize("query", ["오늘 날씨 예보", "점심 메뉴 추천", "삼성전자 주가"])
def test_search_not_found(query):
    r = rag.search_docs(query)
    assert r["ok"] and r["found"] is False and r["results"] == []
    assert r["message"] == "문서에서 찾을 수 없습니다."


@pytest.mark.parametrize("args", [("",), ("   ",), (None,), ("혼잡도", 0), ("혼잡도", 6), ("혼잡도", "3")])
def test_search_rejects_bad_input(args):
    assert rag.search_docs(*args)["ok"] is False


def test_parse_levels_sentence_and_table_agree():
    p6 = rag.parse_levels(chunk(f"{DOC1}#6")["text"], f"{DOC1}#6")
    p7 = rag.parse_levels(chunk(f"{DOC1}#7")["text"], f"{DOC1}#7")
    assert p6 is not None and p7 is not None
    assert p6["source"] == f"{DOC1}#6"
    for key in ("labels", "bounds", "bound_in_lower"):
        assert p6[key] == p7[key]
    assert len(p6["labels"]) == 4 and len(p6["bounds"]) == 3
    text6 = chunk(f"{DOC1}#6")["text"]
    for label in p6["labels"]:
        assert f"‘{label}’" in text6  # 이름은 원문에서 읽은 것
    for b in p6["bounds"]:
        assert f"{int(b)}%" in text6 or f"{int(b)}~" in text6  # 경계값도 원문에 있는 숫자
    assert p6["bounds"] == sorted(p6["bounds"])
    assert p6["bound_in_lower"][0] is True  # 첫 경계만 「이하」로 적혀 있음(D8)
    assert p6["bound_in_lower"][1:] == [False, False]


@pytest.mark.parametrize("ref", [f"{DOC1}#8", f"{DOC2}#4", f"{DOC3}#2", f"{DOC1}#1"])
def test_parse_levels_returns_none_without_full_criteria(ref):
    assert rag.parse_levels(chunk(ref)["text"]) is None


def test_parse_levels_on_made_up_text():
    text = "점수가 10% 이하이면 ‘가’, 10~25%는 ‘나’, 25% 이상이면 ‘다’ 단계이다."
    assert rag.parse_levels(text, "가짜#1") == {
        "labels": ["가", "나", "다"],
        "bounds": [10.0, 25.0],
        "bound_in_lower": [True, False],
        "source": "가짜#1",
    }
    table = "구 분 (값) | 설명\n하 나(빨강) 5% 이하 | a\n두 울(초록) 5~9% | b\n세 엣1(파랑) 9~12% | c\n세 엣2(파랑) 12% 이상 | d"
    assert rag.parse_levels(table)["labels"] == ["하나", "두울", "세엣"]
    assert rag.parse_levels("10% 이하 ‘가’, 20% 이상 ‘나’") is None  # 사이가 끊김
    assert rag.parse_levels(None) is None
