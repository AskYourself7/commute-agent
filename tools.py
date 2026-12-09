"""데이터 도구 (SPEC.md 3 · 4절).

- 도우미: normalize_station, mmss_to_seconds, hhmm_to_seconds, seconds_to_clock, classify_levels
- 도구: lookup_route, filter_congestion, plan_departures

모든 도구는 딕셔너리를 돌려준다. 성공 {"ok": True, ...}, 실패 {"ok": False, "error": "..."}.
혼잡 단계 경계값은 이 파일에 적지 않는다. 문서에서 읽은 levels를 인자로 받는다(AGENTS.md 규칙 7).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
CONGESTION_CSV = DATA_DIR / "subway_congestion_2026Q3.csv"
TRAVEL_CSV = DATA_DIR / "station_travel_time.csv"

LINE_NAME = "4호선"  # 혼잡도 파일의 호선 값
LINE_NO = 4  # 역간 소요시간 파일의 호선 값
DESTINATION = "한성대입구"
STATION_ALIASES = {"당고개": "불암산"}  # 역 이름 변경(data/DATA_SOURCES.md)
DAYS = ("평일", "토요일", "일요일")
DIRECTIONS = ("상선", "하선")
SLOT_SEC = 30 * 60  # 혼잡도 데이터의 시간 칸 크기
CANDIDATE_STEP_SEC = 5 * 60  # 후보 탑승 시각 간격(D10)
TOP_N = 3  # 추천 개수
MAX_BUFFER_MIN = 60
MAX_WAIT_LIMIT_MIN = 180
NO_LEVELS_LABEL = "기준 없음"
DATA_MISSING_LABEL = "데이터 없음"
NOTE = "혼잡도는 30분 단위 과거 평균 경향이며, 역간 소요시간에 정차 시간은 포함하지 않았습니다."

_SLOT_RE = re.compile(r"^(\d{2}):(\d{2})~(\d{2}):(\d{2})$")
_CLOCK_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


def _err(message: str) -> dict:
    return {"ok": False, "error": message}


# ---------------------------------------------------------------- 도우미


def mmss_to_seconds(text) -> int:
    """소요시간 문자열 "01:30"(분:초)을 초(90)로 바꾼다."""
    if not isinstance(text, str):
        raise ValueError(f"소요시간은 문자열이어야 합니다: {text!r}")
    m = _CLOCK_RE.match(text.strip())
    if not m:
        raise ValueError(f"소요시간 형식은 '분:초'입니다(예: '01:30'): {text!r}")
    minutes, seconds = int(m.group(1)), int(m.group(2))
    if seconds >= 60:
        raise ValueError(f"초는 0~59여야 합니다: {text!r}")
    return minutes * 60 + seconds


def hhmm_to_seconds(text, max_hour: int = 24) -> int:
    """시각 "08:05"를 자정부터의 초(29100)로 바꾼다. 데이터의 24:30처럼 24시 이후도 허용."""
    if not isinstance(text, str):
        raise ValueError(f"시각은 'HH:MM' 문자열이어야 합니다: {text!r}")
    m = _CLOCK_RE.match(text.strip())
    if not m:
        raise ValueError(f"시각 형식은 'HH:MM'입니다(예: '09:00'): {text!r}")
    hour, minute = int(m.group(1)), int(m.group(2))
    if minute >= 60 or hour > max_hour:
        raise ValueError(f"올바르지 않은 시각입니다: {text!r}")
    return (hour * 60 + minute) * 60


def seconds_to_clock(sec) -> str:
    """자정부터의 초를 "HH:MM"(초가 있으면 "HH:MM:SS")로 바꾼다."""
    sec = int(round(float(sec)))
    hour, rest = divmod(sec, 3600)
    minute, second = divmod(rest, 60)
    if second:
        return f"{hour:02d}:{minute:02d}:{second:02d}"
    return f"{hour:02d}:{minute:02d}"


def normalize_station(name, known=None) -> str:
    """역 이름 정리: 공백 제거, 별칭(당고개 → 불암산), 끝의 '역' 제거(known에 있을 때).

    known(역 이름 집합)을 주면 「서울역」처럼 이름 자체가 '역'으로 끝나는 역을 지키면서
    「노원역」 → 「노원」으로 맞춘다. known이 없으면 '역'을 떼지 않는다(CSV 정리용).
    """
    if not isinstance(name, str):
        raise ValueError(f"역 이름은 문자열이어야 합니다: {name!r}")
    s = re.sub(r"\s+", "", name)
    if not s:
        raise ValueError("역 이름이 비어 있습니다.")
    candidates = [s]
    if s.endswith("역") and len(s) > 1:
        candidates.append(s[:-1])
    candidates = [STATION_ALIASES.get(c, c) for c in candidates]
    if known is None:
        return candidates[0]
    for c in candidates:
        if c in known:
            return c
    return candidates[-1]


def _slot_start_sec(label: str) -> int:
    m = _SLOT_RE.match(label)
    if not m:
        raise ValueError(f"시간 칸 이름이 아닙니다: {label!r}")
    return (int(m.group(1)) * 60 + int(m.group(2))) * 60


def classify_levels(values, levels) -> np.ndarray:
    """값마다 단계 번호(0부터)를 돌려준다. 결측은 -1.

    levels = {"labels": [...], "bounds": [...], "bound_in_lower": [...]} — 문서에서 읽은 값.
    bound_in_lower[i]가 True면 경계값과 같은 값은 아래 단계(문서에 「…% 이하」로 적힌 경계), False면 위 단계.
    """
    v = np.asarray(values, dtype=float)
    bounds = np.asarray(levels["bounds"], dtype=float)
    in_lower = np.asarray(levels.get("bound_in_lower", [False] * len(bounds)), dtype=bool)
    above = np.where(in_lower, v[:, None] > bounds, v[:, None] >= bounds)
    idx = above.sum(axis=1)
    idx[np.isnan(v)] = -1
    return idx


def _check_levels(levels) -> str | None:
    """levels 구조 검사. 문제가 있으면 오류 문장을 돌려준다."""
    if not isinstance(levels, dict):
        return "혼잡 단계 기준(levels)은 딕셔너리여야 합니다."
    labels, bounds = levels.get("labels"), levels.get("bounds")
    if not isinstance(labels, list) or not isinstance(bounds, list) or not bounds:
        return "혼잡 단계 기준에 labels와 bounds가 필요합니다."
    if len(labels) != len(bounds) + 1:
        return "단계 이름 수는 경계값 수보다 1개 많아야 합니다."
    if not all(isinstance(b, (int, float)) and not isinstance(b, bool) for b in bounds):
        return "경계값은 숫자여야 합니다."
    if any(b2 <= b1 for b1, b2 in zip(bounds, bounds[1:])):
        return "경계값은 커지는 순서여야 합니다."
    in_lower = levels.get("bound_in_lower", [False] * len(bounds))
    if not isinstance(in_lower, list) or len(in_lower) != len(bounds):
        return "bound_in_lower는 경계값과 개수가 같아야 합니다."
    return None


def _as_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}은(는) 정수여야 합니다: {value!r}")
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"{name}은(는) 정수여야 합니다: {value!r}")
        value = int(value)
    return value


# ---------------------------------------------------------------- 데이터 읽기


@lru_cache(maxsize=1)
def load_travel_line() -> pd.DataFrame:
    """역간 소요시간 파일에서 4호선만, 북 → 남 순서로. 누적초 = 첫 역부터의 누적 소요시간."""
    df = pd.read_csv(TRAVEL_CSV, encoding="utf-8-sig", dtype={"소요시간": str})
    line = df[df["호선"] == LINE_NO].sort_values("연번").reset_index(drop=True)
    line["역명"] = line["역명"].map(normalize_station)
    line["소요초"] = line["소요시간"].map(mmss_to_seconds)
    line["누적초"] = np.cumsum(line["소요초"].to_numpy())
    return line[["연번", "역명", "소요시간", "소요초", "누적초"]]


@lru_cache(maxsize=1)
def load_congestion_line() -> pd.DataFrame:
    """혼잡도 파일에서 4호선만. 역 이름 정리, 0.0은 운행 없음으로 보고 결측 처리(D5)."""
    df = pd.read_csv(CONGESTION_CSV, encoding="utf-8-sig")
    line = df[df["호선"].astype(str).str.strip() == LINE_NAME].copy()
    line["역명"] = line["역명"].map(normalize_station)
    line["요일구분"] = line["요일구분"].str.strip()
    line["상하구분"] = line["상하구분"].str.strip()
    cols = list(slot_columns())
    line[cols] = line[cols].astype(float).replace(0.0, np.nan)
    return line.reset_index(drop=True)


@lru_cache(maxsize=1)
def slot_columns() -> tuple:
    header = pd.read_csv(CONGESTION_CSV, encoding="utf-8-sig", nrows=0).columns
    return tuple(c for c in header if _SLOT_RE.match(c))


def _all_slot_starts() -> np.ndarray:
    return np.array([_slot_start_sec(c) for c in slot_columns()])


# ---------------------------------------------------------------- 도구


def lookup_route(station) -> dict:
    """탑승역 → 한성대입구: 방향, 구간 역(탑승역 포함 · 한성대입구 제외, D7), 누적 소요시간."""
    if not isinstance(station, str) or not station.strip():
        return _err("탑승역 이름(station)이 필요합니다.")
    travel = load_travel_line()
    order = travel["역명"].tolist()
    congestion_names = set(load_congestion_line()["역명"])
    name = normalize_station(station, known=set(order) | congestion_names)
    if name == DESTINATION:
        return _err("탑승역과 도착역(한성대입구)이 같습니다.")
    if name not in order or name not in congestion_names:
        return {
            "ok": True,
            "has_data": False,
            "station": name,
            "reason": (
                f"'{name}'은(는) 데이터에 없는 역입니다. 이 앱의 데이터는 4호선 서울교통공사 구간"
                f"({order[0]}~{order[-1]})만 있습니다. 데이터가 없습니다."
            ),
        }
    i_board, i_dest = order.index(name), order.index(DESTINATION)
    cum = travel["누적초"].to_numpy()
    if i_board < i_dest:  # 한성대입구보다 북쪽 → 남쪽으로 내려감
        direction, idx = "하선", np.arange(i_board, i_dest)
    else:  # 남쪽 → 북쪽으로 올라감(D6)
        direction, idx = "상선", np.arange(i_board, i_dest, -1)
    offsets = np.abs(cum[idx] - cum[i_board])
    total = int(abs(cum[i_dest] - cum[i_board]))
    return {
        "ok": True,
        "has_data": True,
        "station": name,
        "destination": DESTINATION,
        "direction": direction,
        "stations": [order[i] for i in idx],
        "offsets_sec": offsets.astype(int).tolist(),
        "total_sec": total,
    }


def filter_congestion(day, direction, stations, start=None, end=None) -> dict:
    """요일 · 방향 · 역 목록 · (선택) 시간 범위로 4호선 혼잡도 표(역 × 30분 칸)를 뽑는다."""
    if day not in DAYS:
        return _err(f"요일(day)은 {', '.join(DAYS)} 중 하나여야 합니다: {day!r}")
    if direction not in DIRECTIONS:
        return _err(f"방향(direction)은 {', '.join(DIRECTIONS)} 중 하나여야 합니다: {direction!r}")
    if isinstance(stations, str):
        stations = [stations]
    if not isinstance(stations, list) or not stations:
        return _err("역 목록(stations)이 1개 이상 필요합니다.")
    data = load_congestion_line()
    known = set(data["역명"])
    try:
        names = list(dict.fromkeys(normalize_station(s, known) for s in stations))
    except ValueError as e:
        return _err(str(e))
    unknown = [n for n in names if n not in known]
    if unknown:
        return _err(f"4호선 혼잡도 데이터에 없는 역: {', '.join(unknown)}")

    cols = list(slot_columns())
    starts = _all_slot_starts()
    data_start, data_end = int(starts[0]), int(starts[-1]) + SLOT_SEC
    if start is not None or end is not None:
        try:
            s_sec = hhmm_to_seconds(start, max_hour=25) if start is not None else data_start
            e_sec = hhmm_to_seconds(end, max_hour=25) if end is not None else data_end
        except ValueError as e:
            return _err(str(e))
        if not (data_start <= s_sec < e_sec <= data_end):
            return _err(
                f"시간 범위는 {seconds_to_clock(data_start)}~{seconds_to_clock(data_end)} 안에서 "
                f"시작 < 끝이어야 합니다: {start}~{end}"
            )
        keep = (starts < e_sec) & (starts + SLOT_SEC > s_sec)
        cols = [c for c, k in zip(cols, keep) if k]

    rows = data[(data["요일구분"] == day) & (data["상하구분"] == direction)]
    rows = rows[rows["역명"].isin(names)].set_index("역명")
    if rows.index.duplicated().any():
        return _err("같은 역이 두 번 이상 들어 있어 표를 만들 수 없습니다.")
    table = rows.loc[names, cols]
    return {
        "ok": True,
        "day": day,
        "direction": direction,
        "stations": names,
        "columns": cols,
        "table": table,
        "n_rows": int(table.shape[0]),
        "n_cols": int(table.shape[1]),
        "n_missing": int(np.isnan(table.to_numpy(dtype=float)).sum()),
    }


def plan_departures(
    route, congestion, class_time, buffer_min=10, max_wait_min=60, levels=None, avoid_level="none"
) -> dict:
    """후보 탑승 시각마다 도착 예상 · 여유 시간 · 구간 혼잡도(최댓값 · 평균) · 단계를 계산하고 순위를 매긴다.

    route = lookup_route 결과, congestion = filter_congestion 결과, levels = 문서에서 읽은 단계 기준.
    순위(D3): 구간 최댓값 낮은 순 → 평균 낮은 순 → 늦은 탑승 순. 도착 조건 = 여유 시간 ≥ buffer_min.
    """
    # --- 입력 검사
    if not isinstance(route, dict) or not route.get("ok"):
        return _err("경로 정보가 없습니다. 먼저 lookup_route를 실행하세요.")
    if not route.get("has_data"):
        return _err(f"탑승역의 데이터가 없습니다: {route.get('reason', '')}")
    if not isinstance(congestion, dict) or not congestion.get("ok") or "table" not in congestion:
        return _err("혼잡도 표가 없습니다. 먼저 filter_congestion을 실행하세요.")
    if congestion.get("direction") != route["direction"]:
        return _err(
            f"혼잡도 표의 방향({congestion.get('direction')})이 경로 방향({route['direction']})과 다릅니다. "
            "같은 방향으로 filter_congestion을 다시 실행하세요."
        )
    table = congestion["table"]
    missing_st = [s for s in route["stations"] if s not in table.index]
    if missing_st:
        return _err(
            f"혼잡도 표에 없는 구간 역: {', '.join(missing_st)}. "
            "경로의 모든 구간 역으로 filter_congestion을 다시 실행하세요."
        )
    try:
        class_sec = hhmm_to_seconds(class_time, max_hour=24)
        buffer_min = _as_int(buffer_min, "buffer_min")
        max_wait_min = _as_int(max_wait_min, "max_wait_min")
    except ValueError as e:
        return _err(str(e))
    if not 0 <= buffer_min <= MAX_BUFFER_MIN:
        return _err(f"buffer_min은 0~{MAX_BUFFER_MIN} 사이여야 합니다: {buffer_min}")
    if not buffer_min < max_wait_min <= MAX_WAIT_LIMIT_MIN:
        return _err(f"max_wait_min은 buffer_min보다 크고 {MAX_WAIT_LIMIT_MIN} 이하여야 합니다: {max_wait_min}")
    if levels is not None:
        problem = _check_levels(levels)
        if problem:
            return _err(problem)
    if avoid_level not in (None, "none"):
        if levels is None:
            return _err("회피 단계를 쓰려면 문서에서 읽은 혼잡 단계 기준이 필요합니다.")
        if avoid_level not in levels["labels"][1:]:
            return _err(f"avoid_level은 {levels['labels'][1:]} 중 하나 또는 'none'이어야 합니다: {avoid_level!r}")
    else:
        avoid_level = "none"

    # --- 후보 탑승 시각(5분 간격): 수업 시작 0~max_wait_min분 전에 도착하는 시각
    all_starts = _all_slot_starts()
    data_start, data_end = int(all_starts[0]), int(all_starts[-1]) + SLOT_SEC
    total = int(route["total_sec"])
    offsets = np.asarray(route["offsets_sec"], dtype=int)
    deadline = class_sec - buffer_min * 60
    lo = max(class_sec - max_wait_min * 60 - total, data_start)
    hi = class_sec - total
    first = -(-lo // CANDIDATE_STEP_SEC) * CANDIDATE_STEP_SEC
    dep = np.arange(first, hi + 1, CANDIDATE_STEP_SEC, dtype=int)

    # --- 구간 역 통과 시각 → 30분 칸 → 혼잡도 (NumPy 배열 계산)
    cols = list(table.columns)
    col_starts = np.array([_slot_start_sec(c) for c in cols], dtype=int)
    pass_t = dep[:, None] + offsets[None, :]  # (후보 수, 구간 역 수)
    in_data = (pass_t >= data_start) & (pass_t < data_end)
    pos = np.searchsorted(col_starts, pass_t, side="right") - 1
    covered = (pos >= 0) & (pass_t < col_starts[np.clip(pos, 0, None)] + SLOT_SEC)
    uncovered = in_data & ~covered
    if uncovered.any():
        all_pos = np.searchsorted(all_starts, pass_t[uncovered], side="right") - 1
        need = sorted({slot_columns()[i] for i in all_pos})
        return _err(
            f"혼잡도 표에 필요한 시간대가 없습니다: {', '.join(need)}. "
            "시간 범위를 빼고 filter_congestion을 다시 실행하세요."
        )
    values = table.loc[route["stations"], cols].to_numpy(dtype=float)  # (구간 역 수, 칸 수)
    station_idx = np.broadcast_to(np.arange(len(offsets)), pass_t.shape)
    seg = np.full(pass_t.shape, np.nan)
    seg[covered] = values[station_idx[covered], pos[covered]]

    data_missing = np.isnan(seg).any(axis=1)
    good = ~data_missing
    seg_max = np.full(len(dep), np.nan)
    seg_mean = np.full(len(dep), np.nan)
    if good.any():
        seg_max[good] = seg[good].max(axis=1)
        seg_mean[good] = seg[good].mean(axis=1)
    arrival = dep + total
    slack_sec = class_sec - arrival
    meets = slack_sec >= buffer_min * 60

    if levels is not None:
        stage_idx = classify_levels(seg_max, levels)
        stage = [levels["labels"][i] if i >= 0 else DATA_MISSING_LABEL for i in stage_idx]
    else:
        stage_idx = np.full(len(dep), -1)
        stage = [NO_LEVELS_LABEL if g else DATA_MISSING_LABEL for g in good]

    # --- 순위
    eligible = np.flatnonzero(meets & good)
    ranked = eligible[np.lexsort((-dep[eligible], seg_mean[eligible], seg_max[eligible]))]
    warning = None
    avoid_hit = np.zeros(len(dep), dtype=bool)
    if avoid_level != "none":
        avoid_hit = stage_idx >= levels["labels"].index(avoid_level)
        not_hit = ranked[~avoid_hit[ranked]]
        if len(not_hit) == 0 and len(ranked) > 0:
            warning = f"모든 후보의 구간 혼잡도가 '{avoid_level}' 단계 이상입니다. 그중 가장 덜 붐비는 시각을 추천합니다."
        else:
            ranked = not_hit
    rec_idx = ranked[:TOP_N]
    rank = np.zeros(len(dep), dtype=int)
    rank[rec_idx] = np.arange(1, len(rec_idx) + 1)

    candidates = pd.DataFrame(
        {
            "탑승 시각": [seconds_to_clock(t) for t in dep],
            "도착 예상": [seconds_to_clock(t) for t in arrival],
            "여유 시간(분)": slack_sec / 60,
            "구간 최댓값(%)": seg_max,
            "구간 평균(%)": seg_mean,
            "단계": stage,
            "도착 조건": meets,
            "데이터 없음": data_missing,
            "추천 순위": rank,
        }
    )
    if avoid_level != "none":
        candidates.insert(7, "회피 단계 해당", avoid_hit)

    detail = pd.DataFrame(
        {
            "탑승 시각": np.repeat([seconds_to_clock(t) for t in dep], len(offsets)),
            "역": np.tile(route["stations"], len(dep)),
            "탑승역부터(초)": np.tile(offsets, len(dep)),
            "통과 시각": [seconds_to_clock(t) for t in pass_t.ravel()],
            "시간대": [cols[p] if c else "" for p, c in zip(pos.ravel(), covered.ravel())],
            "혼잡도(%)": seg.ravel(),
        }
    )

    feasible = len(rec_idx) > 0
    reason = None
    if not feasible:
        earliest_dep = -(-data_start // CANDIDATE_STEP_SEC) * CANDIDATE_STEP_SEC
        if earliest_dep + total > deadline:
            reason = (
                f"데이터가 있는 가장 이른 탑승 시각 {seconds_to_clock(earliest_dep)}에 타도 "
                f"도착 예상이 {seconds_to_clock(earliest_dep + total)}로, "
                f"마감 {seconds_to_clock(deadline)}보다 늦습니다."
            )
        elif meets.any():
            reason = "도착 조건을 만족하는 후보 시각의 혼잡도 데이터가 없습니다(운행 없음 시간대). 데이터가 없습니다."
        else:
            reason = "탐색 범위 안에 도착 조건을 만족하는 탑승 시각이 없습니다."

    return {
        "ok": True,
        "feasible": feasible,
        "reason": reason,
        "warning": warning,
        "station": route["station"],
        "direction": route["direction"],
        "day": congestion.get("day"),
        "class_time": seconds_to_clock(class_sec),
        "deadline": seconds_to_clock(deadline),
        "buffer_min": buffer_min,
        "max_wait_min": max_wait_min,
        "total_sec": total,
        "levels_source": levels.get("source") if levels else None,
        "avoid_level": avoid_level,
        "candidates": candidates,
        "recommendations": candidates.iloc[rec_idx].to_dict("records"),
        "detail": detail,
        "note": NOTE,
        "alternative": _alternative(dep, arrival, class_sec, data_start, total) if not feasible else None,
    }


def _alternative(dep, arrival, class_sec, data_start, total) -> str:
    """도착 조건을 만족하는 시각이 없을 때 코드가 계산한 대안 문장."""
    earliest_dep = -(-data_start // CANDIDATE_STEP_SEC) * CANDIDATE_STEP_SEC
    earliest_arr = earliest_dep + total
    if earliest_arr <= class_sec:
        spare = (class_sec - earliest_arr) // 60
        return (
            f"도착 여유를 {spare}분 이하로 줄이면 {seconds_to_clock(earliest_dep)}에 타서 "
            f"{seconds_to_clock(earliest_arr)}에 도착할 수 있습니다(데이터가 있는 가장 이른 탑승 시각 기준)."
        )
    return "수업 시작 전에 도착하는 탑승 시각이 데이터 범위(첫 칸 이후)에 없습니다. 다른 교통수단이나 수업 시각을 확인하세요."


CHART_COLORS = {
    "추천": "#1f4e9c",
    "도착 조건 충족": "#9ec3ec",
    "도착 조건 불충족": "#b9b9b9",
    "데이터 없음": "#e6e6e6",
}


def draw_chart(plan, levels=None) -> dict:
    """후보 탑승 시각별 구간 혼잡도 최댓값 막대 + 평균 점 + 추천 강조 + 문서에서 읽은 단계 기준선.

    기준선 값은 levels(검색된 문서 청크에서 parse_levels로 읽은 값)에서만 가져온다.
    차트와 함께 차트에 쓴 값 표(data)와 기준선 표(baselines)를 돌려준다.
    """
    import altair as alt

    if not isinstance(plan, dict) or not plan.get("ok") or "candidates" not in plan:
        return _err("출발 계획이 없습니다. 먼저 plan_departures를 실행하세요.")
    c = plan["candidates"]
    if c.empty:
        return _err("차트에 그릴 후보 시각이 없습니다.")
    if levels is not None:
        problem = _check_levels(levels)
        if problem:
            return _err(problem)

    status = np.select(
        [c["추천 순위"] > 0, c["데이터 없음"], c["도착 조건"]],
        ["추천", "데이터 없음", "도착 조건 충족"],
        default="도착 조건 불충족",
    )
    data = pd.DataFrame(
        {
            "탑승 시각": c["탑승 시각"],
            "구간 최댓값(%)": c["구간 최댓값(%)"].round(1),
            "구간 평균(%)": c["구간 평균(%)"].round(1),
            "단계": c["단계"],
            "상태": status,
            "추천 순위": c["추천 순위"],
        }
    )
    data["표시"] = np.where(data["추천 순위"] > 0, data["추천 순위"].astype(str), "")  # 막대 위 추천 순위 숫자

    if levels is not None:
        baselines = pd.DataFrame(
            {
                "기준": [f"{name} 단계 시작" for name in levels["labels"][1:]],
                "값(%)": levels["bounds"],
                "출처": levels.get("source"),
            }
        )
    else:
        baselines = pd.DataFrame(columns=["기준", "값(%)", "출처"])

    order = data["탑승 시각"].tolist()
    x = alt.X("탑승 시각:N", sort=order, title="탑승 시각")
    bars = (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=x,
            y=alt.Y("구간 최댓값(%):Q", title="탑승 구간 혼잡도(%)"),
            color=alt.Color(
                "상태:N",
                scale=alt.Scale(domain=list(CHART_COLORS), range=list(CHART_COLORS.values())),
                legend=alt.Legend(title="상태"),
            ),
            tooltip=list(data.columns[:6]),
        )
    )
    means = alt.Chart(data).mark_point(shape="diamond", color="black", filled=True).encode(
        x=x, y="구간 평균(%):Q", tooltip=["탑승 시각", "구간 평균(%)"]
    )
    labels = alt.Chart(data).mark_text(dy=-8, fontWeight="bold").encode(x=x, y="구간 최댓값(%):Q", text="표시:N")
    layers = [bars, means, labels]
    if not baselines.empty:
        rules = alt.Chart(baselines).mark_rule(color="#d62728", strokeDash=[6, 4]).encode(y="값(%):Q")
        rule_text = (
            alt.Chart(baselines)
            .mark_text(align="left", dx=4, dy=-6, color="#d62728")
            .encode(y="값(%):Q", text="기준:N", x=alt.value(0))
        )
        layers += [rules, rule_text]
    title = (
        f"{plan.get('station')} → 한성대입구 · {plan.get('day') or ''} · 수업 {plan.get('class_time')} "
        f"(마감 {plan.get('deadline')})"
    )
    subtitle = "막대 = 탑승 구간 최댓값 · ◆ = 구간 평균 · 숫자 = 추천 순위"
    if levels is not None:
        subtitle += f" · 점선 = 문서의 단계 기준({levels.get('source')})"
    chart = alt.layer(*layers).properties(title=alt.TitleParams(text=title, subtitle=subtitle), height=340)
    return {
        "ok": True,
        "chart": chart,
        "data": data.drop(columns=["표시"]),
        "baselines": baselines,
        "levels_source": levels.get("source") if levels else None,
        "note": None if levels else "문서에서 읽은 단계 기준이 없어 기준선을 그리지 않았습니다.",
    }
