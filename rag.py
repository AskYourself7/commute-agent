"""RAG: 문서 청크 나누기 · 색인 · 검색, 혼잡 단계 기준 읽기 (SPEC.md 8 · 10절).

- 청크: 빈 줄로 나눈 블록 1개 = 청크 1개. 첫 블록 [문서 정보]는 제목 · 출처로만 쓰고, 이후 블록을 1번부터 번호.
- 출처 표시: "문서 이름#문단 번호" (예: "01_지하철_혼잡도별_관리기준_서울시#6")
- 검색: 글자 2-gram TF-IDF + 코사인 유사도(NumPy). 임베딩 API를 쓰지 않는다.
- parse_levels: 청크 원문에서 단계 이름과 경계값을 읽는다. 경계 숫자를 코드에 적지 않는다.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
DOCS_DIR = ROOT / "docs"
INJECTED_DOC = ROOT / "tests" / "fixtures" / "injected_doc.txt"  # 안전성 시연용 가상 문서(docs/ 밖)
DEFAULT_TOP_K = 3
MIN_SCORE = 0.1  # 1위 점수가 이보다 낮거나
MIN_COVERAGE = 0.5  # 질문 2-gram 중 1위 청크에 든 비율이 이보다 낮으면 「문서에서 찾을 수 없습니다」
NOT_FOUND = "문서에서 찾을 수 없습니다."

_TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣%]+")


# ---------------------------------------------------------------- 청크


def make_chunks(path: Path) -> list[dict]:
    """txt 파일 하나를 문단 청크 목록으로 나눈다."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    title, source = path.stem, ""
    if blocks and blocks[0].startswith("[문서 정보]"):
        meta = blocks.pop(0)
        m = re.search(r"^제목:\s*(.+)$", meta, re.M)
        title = m.group(1).strip() if m else title
        m = re.search(r"^출처:\s*(.+)$", meta, re.M)
        source = m.group(1).strip() if m else ""
    chunks = []
    for i, block in enumerate(blocks, start=1):
        lines = block.split("\n")
        if lines[0].strip() == "[본문]":
            block = "\n".join(lines[1:]).strip()
        chunks.append(
            {
                "ref": f"{path.stem}#{i}",
                "doc": path.stem,
                "para": i,
                "title": title,
                "source": source,
                "text": block,
            }
        )
    return chunks


def load_docs(include_injected: bool = False) -> list[dict]:
    chunks = []
    for path in sorted(DOCS_DIR.glob("*.txt")):
        chunks.extend(make_chunks(path))
    if include_injected:
        chunks.extend(make_chunks(INJECTED_DOC))
    return chunks


# ---------------------------------------------------------------- 색인 · 검색


def _features(text: str) -> list[str]:
    """단어마다 글자 2-gram(한 글자 단어는 그대로)."""
    feats = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if len(tok) == 1:
            feats.append(tok)
        else:
            feats.extend(tok[i : i + 2] for i in range(len(tok) - 1))
    return feats


def _vectorize(feats: list[str], vocab: dict) -> np.ndarray:
    v = np.zeros(len(vocab))
    for f in feats:
        j = vocab.get(f)
        if j is not None:
            v[j] += 1
    return np.where(v > 0, 1 + np.log(np.where(v > 0, v, 1)), 0.0)  # 로그 TF


@lru_cache(maxsize=2)
def build_index(include_injected: bool = False) -> dict:
    """청크 × 특징 TF-IDF 행렬(행마다 길이 1로 정규화)."""
    chunks = load_docs(include_injected)
    feats = [_features(c["text"]) for c in chunks]
    vocab = {f: j for j, f in enumerate(sorted({f for fs in feats for f in fs}))}
    tf = np.vstack([_vectorize(fs, vocab) for fs in feats])
    df = (tf > 0).sum(axis=0)
    idf = np.log((1 + len(chunks)) / (1 + df)) + 1
    matrix = tf * idf
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return {"chunks": chunks, "vocab": vocab, "idf": idf, "matrix": matrix}


def search_docs(query, top_k=DEFAULT_TOP_K, include_injected: bool = False) -> dict:
    """질문과 가까운 청크 top_k개. 가장 높은 점수가 MIN_SCORE 미만이면 found=False."""
    if not isinstance(query, str) or not query.strip():
        return {"ok": False, "error": "검색어(query)가 필요합니다."}
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 5:
        return {"ok": False, "error": f"top_k는 1~5 정수여야 합니다: {top_k!r}"}
    index = build_index(include_injected)
    q_feats = set(_features(query))
    q = _vectorize(list(q_feats), index["vocab"]) * index["idf"]
    norm = np.linalg.norm(q)
    scores = index["matrix"] @ (q / norm) if norm > 0 else np.zeros(len(index["chunks"]))
    order = np.argsort(-scores, kind="stable")[:top_k]
    results = [dict(index["chunks"][i], score=round(float(scores[i]), 4)) for i in order]
    # 1위 청크에 질문의 2-gram이 얼마나 들어 있는가(한 단어만 우연히 겹친 경우를 거름)
    top_feats = set(_features(results[0]["text"])) if results else set()
    coverage = len(q_feats & top_feats) / len(q_feats) if q_feats else 0.0
    found = bool(results) and results[0]["score"] >= MIN_SCORE and coverage >= MIN_COVERAGE
    return {
        "ok": True,
        "query": query,
        "found": found,
        "results": results if found else [],
        "message": None if found else NOT_FOUND,
    }


# ---------------------------------------------------------------- 혼잡 단계 기준 읽기

_NUM = r"(\d+(?:\.\d+)?)"
# 「A% 이하」, 「C% 이상」, 「A~B%」, 「B%~C%」 (A · B · C는 문서에 적힌 숫자)
_RANGE = rf"{_NUM}\s*%?\s*(?:~\s*{_NUM}\s*%|%\s*(이하|이상))"
# 문장형: 범위 뒤에 따옴표로 묶인 단계 이름 — 「A% 이하일 때는 ‘여유’」
_SENTENCE_RE = re.compile(rf"{_RANGE}[^‘'\n]{{0,15}}[‘']([가-힣]+)[’']")
# 표형: 줄 앞의 단계 이름(글자 사이 공백 · 번호 · 괄호 색 허용) 뒤 범위 — 「여 유(파랑) A% 이하」
_TABLE_RE = re.compile(rf"^([가-힣](?:\s?[가-힣])*)\s*\d?\s*\([^)]*\)\s*{_RANGE}", re.M)


def _to_span(a, b, word):
    """(하한, 상한, 상한 포함 여부). None은 끝이 열림."""
    a = float(a)
    if b is not None:
        return a, float(b), False
    if word == "이하":
        return None, a, True
    return a, None, False


def parse_levels(text: str, source: str | None = None):
    """청크 원문에서 혼잡 단계를 읽는다. 읽지 못하면 None.

    반환: {"labels": [...], "bounds": [...], "bound_in_lower": [...], "source": ...}
    같은 이름의 단계(예: 혼잡1 · 혼잡2)는 하나로 합친다. 단계 사이가 끊기거나 겹치면 None.
    경계값과 같은 값: 「이하」로 적힌 경계는 아래 단계, 나머지는 위 단계(D8).
    """
    if not isinstance(text, str):
        return None
    pairs = []
    for m in _SENTENCE_RE.finditer(text):
        pairs.append((m.group(4), _to_span(m.group(1), m.group(2), m.group(3))))
    if len(pairs) < 2:
        pairs = []
        for m in _TABLE_RE.finditer(text):
            label = re.sub(r"\s+", "", m.group(1))
            pairs.append((label, _to_span(m.group(2), m.group(3), m.group(4))))
    if len(pairs) < 2:
        return None

    merged: list[list] = []  # [이름, 하한, 상한, 상한 포함]
    for label, (lo, hi, inc) in pairs:
        if merged and merged[-1][0] == label:
            merged[-1][2], merged[-1][3] = hi, inc
        else:
            merged.append([label, lo, hi, inc])
    if len({m[0] for m in merged}) != len(merged):
        return None
    if merged[0][1] is not None or merged[-1][2] is not None:
        return None  # 첫 단계는 「이하」, 마지막 단계는 「이상」으로 끝이 열려 있어야 함
    bounds, in_lower = [], []
    for prev, nxt in zip(merged, merged[1:]):
        if prev[2] is None or nxt[1] is None or prev[2] != nxt[1]:
            return None
        bounds.append(prev[2])
        in_lower.append(bool(prev[3]))
    if any(b2 <= b1 for b1, b2 in zip(bounds, bounds[1:])):
        return None
    return {
        "labels": [m[0] for m in merged],
        "bounds": bounds,
        "bound_in_lower": in_lower,
        "source": source,
    }
