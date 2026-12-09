# 4호선 통학 출발 시각 추천 에이전트

**4호선으로 한성대입구역에 통학하는 학생에게, 수업에 늦지 않으면서 덜 붐비는 탑승 시각을 근거와 함께 추천하는 AI 에이전트입니다.**

- 앱 주소: https://commute-agent-line4.streamlit.app
- 조 번호: ( )조
- 과목: 인공지능개론 기말 조별 프로젝트

> AI가 생성한 답이며 틀릴 수 있습니다. 혼잡도는 과거 30분 단위 평균 경향이며 실제와 다를 수 있습니다.

## 사용 방법

앱의 입력 칸에 조건을 문장으로 적고 실행합니다. 예시:

1. `평일 9시 수업인데 노원역에서 타. 최대한 덜 붐비게 가고 싶어`
2. `평일 9시 수업이고 당고개역에서 타. 수업 15분 전에는 도착해야 하고, '주의' 단계 구간은 피하고 싶어`
3. `평일 아침 7시부터 9시까지 노원역 하선은 얼마나 붐벼?`

결과로 추천 탑승 시각 2~3개, 도착 예상 시각과 여유 시간, 탑승 구간 혼잡도(최댓값 · 평균)와 단계, 혼잡도 차트, 근거 문서 이름과 문단 번호, 에이전트의 단계 기록이 표시됩니다.

지원 범위: 4호선 불암산(당고개) ~ 남태령 구간의 역에서 한성대입구역까지. 환승 · 실시간 정보는 다루지 않습니다.

## 내 컴퓨터에서 실행 (Windows PowerShell, 프로젝트 폴더에서)

1. 가상환경을 만들고 패키지를 설치합니다(처음 한 번).

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

2. 키 파일을 만듭니다. 키 파일은 **프로젝트 폴더 밖**(사용자 폴더의 `.streamlit\secrets.toml`)에 두는 것을 권장합니다. 이렇게 하면 GitHub 웹사이트에 폴더째 끌어다 놓아 올려도 키가 섞일 수 없습니다(웹 업로드는 `.gitignore`를 적용하지 않음). Streamlit은 이 위치의 키 파일도 읽습니다.

```powershell
New-Item -ItemType Directory -Force $env:USERPROFILE\.streamlit
```

```powershell
Copy-Item .streamlit\secrets.toml.example $env:USERPROFILE\.streamlit\secrets.toml
```

```powershell
notepad $env:USERPROFILE\.streamlit\secrets.toml
```

`<여기에 키>` 자리에 Gemini API 키를 넣고 저장합니다. 키는 채팅 · 코드 · 문서에 붙여 넣지 않습니다.

3. 앱을 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

배포 앱은 Streamlit Community Cloud의 앱 설정 → Secrets 칸에 `GEMINI_API_KEY = "<여기에 키>"` 형식으로 넣습니다.

## 테스트

Gemini API를 부르지 않는 가짜 LLM으로 도구 · RAG · 에이전트 반복 · 하네스 · 화면을 검사합니다(키 필요 없음).

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

시나리오 테스트(SPEC.md 12절)의 성공 여부를 `eval/scenario_results.csv`에 O/X로 적은 뒤 목표 달성률을 계산합니다.

```powershell
.\.venv\Scripts\python.exe eval\achievement.py
```

## 파일 구성

| 파일 | 하는 일 |
|---|---|
| `app.py` | Streamlit 화면 |
| `agent.py` | 생각 → 행동(JSON) → 관찰 반복, Gemini 호출 |
| `harness.py` | 권한 표, 입력 검사, 오류 → 관찰, 숨은 지시 차단, 최종 답 검증 |
| `tools.py` | 데이터 도구(경로 · 혼잡도 필터링 · 출발 계획 · 차트) |
| `rag.py` | 문서 청크 · 검색, 혼잡 단계 기준 읽기 |
| `eval/achievement.py` | 목표 달성률 계산 |
| `tests/` | pytest 테스트, `tests/fixtures/`는 안전성 시험용 가상 문서 |

## 데이터 · 문서 출처

| 파일 | 출처 | 이용조건 |
|---|---|---|
| `data/subway_congestion_2026Q3.csv` | 서울교통공사_지하철혼잡도정보(2026.09.30. 기준), 서울 열린데이터광장 https://data.seoul.go.kr/dataList/OA-12928/S/1/datasetView.do — 평일 · 토요일 · 일요일 시트를 합치고 `요일구분` 열을 추가함 | 공공누리 제1유형(출처표시) |
| `data/station_travel_time.csv` | 서울교통공사 역간거리 및 소요시간(2024.08.10.), 서울 열린데이터광장 https://data.seoul.go.kr/dataList/OA-12034/S/1/datasetView.do — 인코딩만 UTF-8로 변경 | 공공누리 제1유형(출처표시) |
| `docs/01_지하철_혼잡도별_관리기준_서울시.txt` | 서울시 「내 손안에 서울」, "마스크 필수" 혼잡도별 대중교통 특별대책 시행(2020.05.11.) https://mediahub.seoul.go.kr/archives/1280193 — 지하철 관련 부분 발췌 | 공공누리 제4유형(출처표시 · 상업적 이용금지 · 변경금지) |
| `docs/02_지하철_혼잡도_4단계_안내_서울시.txt` | 서울특별시 교통분야 누리집, 휴가철 서울 대중교통 이용 편리하게…탑승 전 혼잡도 확인하세요(2024-08-08) https://news.seoul.go.kr/traffic/archives/512733 | 공공누리 제4유형(출처표시 · 상업적 이용금지 · 변경금지) |
| `docs/03_데이터_설명서_서울열린데이터광장.txt` | 서울 열린데이터광장 데이터셋 설명(OA-12928, OA-12034, DT201004I040014) | 공공누리 제1유형(출처표시) |

저작권자: 서울교통공사(데이터), 서울특별시(문서). 이 저장소는 비상업적 수업 과제입니다.
