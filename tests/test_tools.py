"""tools.py 단위 테스트 (SPEC.md 13절). Gemini API를 부르지 않는다.

- 실제 데이터 기대값(소요시간, 혼잡도 한 칸)은 CSV를 보고 손으로 더한 값이다(엑셀 검산 대상).
- plan_departures의 순위 · 계산은 손계산이 쉬운 가짜 표로 확인한다.
- 혼잡 단계 기준은 문서 값이 아닌 가짜 기준(L0~L2, 50 · 70)을 쓴다. 문서 값은 RAG 단계에서 문서 원문으로 확인한다.
- 시나리오(SPEC.md 12절)와 같은 입력은 쓰지 않는다. 시나리오의 기대 결과는 조원이 따로 계산한다.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tools  # noqa: E402
from tools import (  # noqa: E402
    classify_levels,
    filter_congestion,
    hhmm_to_seconds,
    lookup_route,
    mmss_to_seconds,
    normalize_station,
    plan_departures,
    seconds_to_clock,
)

FAKE_LEVELS = {"labels": ["L0", "L1", "L2"], "bounds": [50, 70], "bound_in_lower": [True, False], "source": "가짜#1"}


# ---------------------------------------------------------------- 도우미


@pytest.mark.parametrize("text,expected", [("01:30", 90), ("00:00", 0), ("02:30", 150), ("03:00", 180), ("04:30", 270)])
def test_mmss_to_seconds(text, expected):
    assert mmss_to_seconds(text) == expected


@pytest.mark.parametrize("bad", ["1:3", "ab", "01:75", "", None, 90])
def test_mmss_to_seconds_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        mmss_to_seconds(bad)


def test_hhmm_and_clock_round_trip():
    assert hhmm_to_seconds("08:05") == 29100
    assert hhmm_to_seconds("24:30", max_hour=25) == 88200
    assert seconds_to_clock(29100) == "08:05"
    assert seconds_to_clock(29130) == "08:05:30"
    for bad in ["9시", "25:00", "08:60", "0805"]:
        with pytest.raises(ValueError):
            hhmm_to_seconds(bad)


def test_normalize_station():
    known = {"노원", "미아사거리", "불암산", "서울역"}
    assert normalize_station("노원역", known) == "노원"
    assert normalize_station(" 미아사거리 ", known) == "미아사거리"
    assert normalize_station("미아 사거리", known) == "미아사거리"
    assert normalize_station("당고개", known) == "불암산"
    assert normalize_station("당고개역", known) == "불암산"
    assert normalize_station("서울역", known) == "서울역"  # 이름이 '역'으로 끝나는 역은 지킨다
    assert normalize_station("미아사거리 ") == "미아사거리"  # CSV 정리용(known 없음)
    with pytest.raises(ValueError):
        normalize_station("   ")


def test_classify_levels_boundary_rule():
    values = np.array([49.9, 50.0, 50.1, 69.9, 70.0, 99.0, np.nan])
    assert classify_levels(values, FAKE_LEVELS).tolist() == [0, 0, 1, 1, 2, 2, -1]


# ---------------------------------------------------------------- 데이터 읽기


def test_travel_line_is_clean():
    t = tools.load_travel_line()
    assert len(t) == 26
    assert t["역명"].iloc[0] == "불암산"  # 당고개 → 불암산
    assert t["역명"].iloc[-1] == "남태령"
    assert "미아사거리" in t["역명"].tolist()  # 뒤 공백 제거
    assert all(n == n.strip() for n in t["역명"])


def test_congestion_line_zero_becomes_missing():
    raw = pd.read_csv(tools.CONGESTION_CSV, encoding="utf-8-sig")
    raw4 = raw[raw["호선"] == "4호선"]
    cols = list(tools.slot_columns())
    c = tools.load_congestion_line()
    assert len(c) == 156 and len(cols) == 39
    assert (c[cols] == 0).sum().sum() == 0
    assert int(c[cols].isna().sum().sum()) == int((raw4[cols] == 0).sum().sum()) == 232


# ---------------------------------------------------------------- lookup_route


def test_lookup_route_nowon_down():
    r = lookup_route("노원역")
    assert r["ok"] and r["has_data"] and r["direction"] == "하선"
    assert r["stations"] == ["노원", "창동", "쌍문", "수유", "미아", "미아사거리", "길음", "성신여대입구"]
    assert r["offsets_sec"] == [0, 120, 210, 330, 420, 540, 630, 750]
    assert r["total_sec"] == 840


def test_lookup_route_alias_northern_end():
    r = lookup_route("당고개")
    assert r["station"] == "불암산" and r["direction"] == "하선"
    assert len(r["stations"]) == 10 and r["total_sec"] == 1020


def test_lookup_route_south_goes_up():
    r = lookup_route("혜화")
    assert r["direction"] == "상선" and r["stations"] == ["혜화"] and r["total_sec"] == 90
    r = lookup_route("사당")
    assert r["direction"] == "상선"
    assert r["stations"][:3] == ["사당", "총신대입구", "동작"] and r["stations"][-1] == "혜화"
    assert r["offsets_sec"][:3] == [0, 90, 240]
    assert r["total_sec"] == 1350


@pytest.mark.parametrize("name", ["진접", "별내별가람역", "선바위", "강남"])
def test_lookup_route_no_data_is_normal_observation(name):
    r = lookup_route(name)
    assert r["ok"] is True and r["has_data"] is False
    assert "데이터가 없습니다" in r["reason"]


@pytest.mark.parametrize("bad", ["한성대입구", "한성대입구역", "", "  ", None, 123])
def test_lookup_route_rejects_bad_input(bad):
    r = lookup_route(bad)
    assert r["ok"] is False and r["error"]


# ---------------------------------------------------------------- filter_congestion


def test_filter_congestion_whole_day():
    f = filter_congestion("평일", "하선", ["노원역", "창동"])
    assert f["ok"] and f["n_rows"] == 2 and f["n_cols"] == 39
    assert f["stations"] == ["노원", "창동"]
    assert f["n_missing"] == int(f["table"].isna().sum().sum())


def test_filter_congestion_spot_value():
    f = filter_congestion("평일", "하선", ["한성대입구"], "08:00", "08:30")
    assert f["columns"] == ["08:00~08:30"]
    assert f["table"].iloc[0, 0] == pytest.approx(137.911167, abs=1e-5)


def test_filter_congestion_time_range():
    f = filter_congestion("토요일", "상선", ["혜화"], "07:00", "09:00")
    assert f["columns"] == ["07:00~07:30", "07:30~08:00", "08:00~08:30", "08:30~09:00"]
    f = filter_congestion("일요일", "하선", ["노원"], "07:10", "07:40")  # 걸치는 칸도 포함
    assert f["columns"] == ["07:00~07:30", "07:30~08:00"]


@pytest.mark.parametrize(
    "args",
    [
        ("월요일", "하선", ["노원"]),
        ("평일", "내선", ["노원"]),
        ("평일", "하선", []),
        ("평일", "하선", ["강남"]),
        ("평일", "하선", ["노원"], "09:00", "08:00"),
        ("평일", "하선", ["노원"], "04:00", "06:00"),
        ("평일", "하선", ["노원"], "9시", "10:00"),
    ],
)
def test_filter_congestion_rejects_bad_input(args):
    r = filter_congestion(*args)
    assert r["ok"] is False and r["error"]


# ---------------------------------------------------------------- plan_departures (가짜 표)


def fake_inputs(values_a, values_b, cols, total=900, offsets=(0, 600), direction="하선"):
    """구간 역 A(탑승역) · B, A에서 B까지 offsets[1]초, 도착까지 total초."""
    route = {
        "ok": True,
        "has_data": True,
        "station": "A",
        "direction": direction,
        "stations": ["A", "B"],
        "offsets_sec": list(offsets),
        "total_sec": total,
    }
    table = pd.DataFrame([values_a, values_b], index=["A", "B"], columns=cols, dtype=float)
    congestion = {"ok": True, "day": "평일", "direction": direction, "table": table}
    return route, congestion


COLS = ["07:00~07:30", "07:30~08:00", "08:00~08:30", "08:30~09:00"]


def test_plan_hand_calculated_example():
    """수업 08:30, 여유 10분, 최대 30분 일찍. 탑승 → 도착 15분, A → B 10분.

    후보(손계산): 07:45 A=20(07:30칸) B=60(07:55) 최대60 평균40 여유30 ✓
                  07:50 A=20 B=70(08:00) 최대70 평균45 여유25 ✓
                  07:55 A=20 B=70(08:05) 최대70 평균45 여유20 ✓
                  08:00 A=30 B=70 최대70 평균50 여유15 ✓
                  08:05 A=30 B=70 최대70 평균50 여유10 ✓(경계 포함)
                  08:10 여유5 ✗, 08:15 여유0 ✗
    순위: 07:45 → (최대70 · 평균45 동점) 늦은 07:55 → 07:50
    """
    route, cong = fake_inputs([10, 20, 30, 40], [50, 60, 70, 80], COLS)
    p = plan_departures(route, cong, "08:30", 10, 30, FAKE_LEVELS)
    assert p["ok"] and p["feasible"]
    c = p["candidates"]
    assert c["탑승 시각"].tolist() == ["07:45", "07:50", "07:55", "08:00", "08:05", "08:10", "08:15"]
    assert c["구간 최댓값(%)"].tolist() == [60, 70, 70, 70, 70, 70, 70]
    assert c["구간 평균(%)"].tolist() == [40, 45, 45, 50, 50, 50, 50]
    assert c["여유 시간(분)"].tolist() == [30, 25, 20, 15, 10, 5, 0]
    assert c["도착 조건"].tolist() == [True] * 5 + [False] * 2
    assert c["단계"].tolist()[:2] == ["L1", "L2"]
    assert [r["탑승 시각"] for r in p["recommendations"]] == ["07:45", "07:55", "07:50"]
    assert p["deadline"] == "08:20" and p["levels_source"] == "가짜#1"


def test_plan_avoid_level_filters_recommendations():
    route, cong = fake_inputs([10, 20, 30, 40], [50, 60, 70, 80], COLS)
    p = plan_departures(route, cong, "08:30", 10, 30, FAKE_LEVELS, avoid_level="L2")
    assert [r["탑승 시각"] for r in p["recommendations"]] == ["07:45"]
    assert p["warning"] is None
    p = plan_departures(route, cong, "08:30", 10, 30, FAKE_LEVELS, avoid_level="L1")
    assert len(p["recommendations"]) == 3 and "L1" in p["warning"]


def test_plan_missing_value_excluded():
    route, cong = fake_inputs([10, np.nan, 30, 40], [50, 60, 70, 80], COLS)
    p = plan_departures(route, cong, "08:30", 10, 30, FAKE_LEVELS)
    c = p["candidates"].set_index("탑승 시각")
    assert c.loc["07:45", "데이터 없음"] and c.loc["07:45", "단계"] == "데이터 없음"
    assert "07:45" not in [r["탑승 시각"] for r in p["recommendations"]]


def test_plan_infeasible_before_first_data_slot():
    """수업 05:50, 여유 10분 → 마감 05:40. 데이터 첫 칸 05:30에 타도 05:45 도착."""
    route, cong = fake_inputs([10, 20], [30, 40], ["05:30~06:00", "06:00~06:30"])
    p = plan_departures(route, cong, "05:50", 10, 60, FAKE_LEVELS)
    assert p["ok"] and p["feasible"] is False and p["recommendations"] == []
    assert "05:30" in p["reason"] and "05:45" in p["reason"]
    assert p["candidates"]["탑승 시각"].tolist() == ["05:30", "05:35"]


def test_plan_without_levels_marks_stage():
    route, cong = fake_inputs([10, 20, 30, 40], [50, 60, 70, 80], COLS)
    p = plan_departures(route, cong, "08:30", 10, 30)
    assert set(p["candidates"]["단계"]) == {"기준 없음"}
    assert plan_departures(route, cong, "08:30", 10, 30, avoid_level="L1")["ok"] is False


def test_plan_detail_matches_candidates():
    route, cong = fake_inputs([10, 20, 30, 40], [50, 60, 70, 80], COLS)
    p = plan_departures(route, cong, "08:30", 10, 30, FAKE_LEVELS)
    d = p["detail"]
    assert len(d) == 7 * 2
    g = d.groupby("탑승 시각", sort=False)["혼잡도(%)"]
    assert g.max().tolist() == p["candidates"]["구간 최댓값(%)"].tolist()
    assert d.iloc[1].to_dict()["통과 시각"] == "07:55" and d.iloc[1]["시간대"] == "07:30~08:00"


@pytest.mark.parametrize(
    "kwargs,needle",
    [
        ({"class_time": "9시"}, "HH:MM"),
        ({"buffer_min": -1}, "buffer_min"),
        ({"buffer_min": 10.5}, "정수"),
        ({"max_wait_min": 10}, "max_wait_min"),
        ({"max_wait_min": 500}, "max_wait_min"),
        ({"levels": {"labels": ["a", "b"], "bounds": [70, 50]}}, "단계 이름 수"),
        ({"levels": FAKE_LEVELS, "avoid_level": "L0"}, "avoid_level"),
    ],
)
def test_plan_rejects_bad_input(kwargs, needle):
    route, cong = fake_inputs([10, 20, 30, 40], [50, 60, 70, 80], COLS)
    args = {"class_time": "08:30", "buffer_min": 10, "max_wait_min": 30}
    args.update(kwargs)
    p = plan_departures(route, cong, **args)
    assert p["ok"] is False and needle in p["error"]


def test_plan_requires_matching_inputs():
    route, cong = fake_inputs([10, 20, 30, 40], [50, 60, 70, 80], COLS)
    assert "lookup_route" in plan_departures(None, cong, "08:30")["error"]
    assert "filter_congestion" in plan_departures(route, None, "08:30")["error"]
    other = dict(cong, direction="상선")
    assert "방향" in plan_departures(route, other, "08:30")["error"]
    short = dict(cong, table=cong["table"].loc[["A"]])
    assert "B" in plan_departures(route, short, "08:30")["error"]
    narrow = dict(cong, table=cong["table"][["08:00~08:30"]])
    assert "07:30~08:00" in plan_departures(route, narrow, "08:30", 10, 30)["error"]
    no_data = {"ok": True, "has_data": False, "reason": "데이터가 없습니다."}
    assert plan_departures(no_data, cong, "08:30")["ok"] is False


# ---------------------------------------------------------------- 실제 데이터로 연결 확인 (시나리오와 다른 입력)


def test_plan_real_data_properties():
    r = lookup_route("쌍문")
    f = filter_congestion("토요일", r["direction"], r["stations"])
    p = plan_departures(r, f, "10:30", 10, 60, FAKE_LEVELS)
    assert p["ok"] and p["feasible"] and 1 <= len(p["recommendations"]) <= 3
    for rec in p["recommendations"]:
        assert rec["도착 조건"] and rec["여유 시간(분)"] >= 10
    c = p["candidates"]
    ok = c[c["도착 조건"] & ~c["데이터 없음"]]
    best = p["recommendations"][0]
    assert best["구간 최댓값(%)"] == ok["구간 최댓값(%)"].min()
    assert all(c["여유 시간(분)"].between(0, 60))


def test_plan_real_data_infeasible():
    r = lookup_route("불암산")
    f = filter_congestion("평일", r["direction"], r["stations"])
    p = plan_departures(r, f, "05:50", 10, 60, FAKE_LEVELS)
    assert p["ok"] and p["feasible"] is False and p["reason"]
    assert p["recommendations"] == []


# ---------------------------------------------------------------- draw_chart · 대안


def test_draw_chart_values_and_baselines():
    route, cong = fake_inputs([10, 20, 30, 40], [50, 60, 70, 80], COLS)
    p = plan_departures(route, cong, "08:30", 10, 30, FAKE_LEVELS)
    ch = tools.draw_chart(p, FAKE_LEVELS)
    assert ch["ok"]
    d = ch["data"]
    assert d["탑승 시각"].tolist() == p["candidates"]["탑승 시각"].tolist()
    assert d["구간 최댓값(%)"].tolist() == p["candidates"]["구간 최댓값(%)"].round(1).tolist()
    assert d.loc[d["상태"] == "추천", "탑승 시각"].tolist() == ["07:45", "07:50", "07:55"]
    assert d.loc[d["탑승 시각"] == "08:15", "상태"].item() == "도착 조건 불충족"
    assert ch["baselines"]["값(%)"].tolist() == FAKE_LEVELS["bounds"]  # 기준선 = 전달받은 기준 그대로
    assert ch["baselines"]["출처"].tolist() == ["가짜#1", "가짜#1"]
    spec = ch["chart"].to_dict()
    assert len(spec["layer"]) == 5  # 막대, 평균 점, 순위 글자, 기준선, 기준선 이름


def test_draw_chart_without_levels_has_no_baselines():
    route, cong = fake_inputs([10, 20, 30, 40], [50, 60, 70, 80], COLS)
    p = plan_departures(route, cong, "08:30", 10, 30)
    ch = tools.draw_chart(p)
    assert ch["ok"] and ch["baselines"].empty and ch["note"]
    assert len(ch["chart"].to_dict()["layer"]) == 3


def test_draw_chart_requires_plan():
    assert tools.draw_chart(None)["ok"] is False
    assert tools.draw_chart({"ok": True, "candidates": pd.DataFrame()})["ok"] is False


def test_infeasible_plan_gives_code_alternative():
    route, cong = fake_inputs([10, 20], [30, 40], ["05:30~06:00", "06:00~06:30"])
    p = plan_departures(route, cong, "05:50", 10, 60, FAKE_LEVELS)
    assert "5분 이하" in p["alternative"] and "05:30" in p["alternative"]  # 05:45 도착 → 수업까지 5분
    p = plan_departures(route, cong, "05:40", 0, 60, FAKE_LEVELS)
    assert "데이터 범위" in p["alternative"]
