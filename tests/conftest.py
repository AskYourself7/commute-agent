"""모든 테스트에 자동 적용되는 안전장치 (AGENTS.md 규칙 3: 테스트는 Gemini API를 부르지 않는다).

1) 내 컴퓨터의 실제 키 파일(프로젝트 또는 사용자 폴더의 .streamlit/secrets.toml)을 읽지 않도록
   st.secrets를 빈 저장소로 바꾼다. 키가 필요한 테스트는 at.secrets에 가짜 값을 직접 넣는다.
2) 실수로 진짜 Gemini 호출 함수가 쓰이면 바로 실패하게 한다. 가짜 LLM이 필요한 테스트는
   monkeypatch로 agent.make_gemini_llm을 다시 바꿔 끼운다.
"""
from pathlib import Path
import sys

import pytest
import streamlit as st
from streamlit.runtime.secrets import Secrets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent  # noqa: E402


@pytest.fixture(autouse=True)
def no_real_key_or_gemini(monkeypatch):
    empty = Secrets()
    empty._secrets = {}
    monkeypatch.setattr(st, "secrets", empty)

    def real_gemini_forbidden(*args, **kwargs):
        raise AssertionError("테스트에서 실제 Gemini를 부르면 안 됩니다. 가짜 LLM을 쓰세요.")

    monkeypatch.setattr(agent, "make_gemini_llm", real_gemini_forbidden)
