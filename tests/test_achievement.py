from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from achievement import achievement_rate, main  # noqa: E402


def test_rate_computed_by_code():
    assert achievement_rate(["O", "O", "X", "O", "O"]) == {"total": 5, "filled": 5, "success": 4, "rate": 80.0}
    assert achievement_rate(["o", " O ", "X"])["rate"] == 66.7


def test_blank_means_not_finished():
    r = achievement_rate(["O", "", None])
    assert r["rate"] is None and r["filled"] == 1


def test_rejects_other_marks():
    with pytest.raises(ValueError):
        achievement_rate(["성공", "X"])


def test_blank_results_file_is_not_computed(tmp_path):
    """성공 여부가 빈 파일이면 달성률을 계산하지 않는다(1을 돌려줌)."""
    blank = tmp_path / "blank.csv"
    blank.write_text("번호,유형,입력,성공 여부\n1,정상 입력,문장,\n2,복합 조건,문장,O\n", encoding="utf-8-sig")
    assert main(blank) == 1


def test_results_file_has_seven_scenarios_with_o_or_x():
    """eval/scenario_results.csv: 시나리오 7개, 성공 여부는 O 또는 X만.
    (2026-12-09 조원 요청으로 실제 실행 후 채움 — 이전 「아직 비어 있는가」 테스트를 바꿈, AI_LOG #7)"""
    import pandas as pd

    df = pd.read_csv(Path(__file__).resolve().parents[1] / "eval" / "scenario_results.csv", encoding="utf-8-sig", dtype=str)
    assert len(df) == 7
    assert set(df["성공 여부"].str.strip()) <= {"O", "X"}
