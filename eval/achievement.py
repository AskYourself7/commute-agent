"""목표 달성률 계산 (과제 7번 6단계, P1: 달성률도 코드가 계산).

사용법: 조원이 eval/scenario_results.csv의 「성공 여부」 칸에 O 또는 X를 적은 뒤
    python eval/achievement.py
목표 달성률(%) = 성공한 테스트 수 ÷ 전체 테스트 수 × 100
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

RESULTS_CSV = Path(__file__).parent / "scenario_results.csv"


def achievement_rate(flags) -> dict:
    """flags: 'O' / 'X' / 빈칸 목록. 빈칸이 있으면 rate는 None(아직 다 채우지 않음)."""
    arr = np.array([str(f).strip().upper() if f is not None and str(f) != "nan" else "" for f in flags])
    valid = np.isin(arr, ["O", "X", ""])
    if not valid.all():
        raise ValueError(f"성공 여부에는 O 또는 X만 적습니다: {sorted(set(arr[~valid]))}")
    filled = arr != ""
    success = arr == "O"
    total = int(arr.size)
    return {
        "total": total,
        "filled": int(filled.sum()),
        "success": int(success.sum()),
        "rate": round(float(success.sum() / total * 100), 1) if total and filled.all() else None,
    }


def main(path: Path = RESULTS_CSV) -> int:
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    r = achievement_rate(df["성공 여부"].tolist())
    if r["rate"] is None:
        print(f"성공 여부가 비어 있는 테스트가 {r['total'] - r['filled']}개 있습니다. 모두 채운 뒤 다시 실행하세요.")
        return 1
    print(f"목표 달성률 = {r['success']} ÷ {r['total']} × 100 = {r['rate']}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
