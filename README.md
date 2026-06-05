# NGL Freight Intelligence

**미국 화물 통계(FAF5) 기반 트럭 운송 수요 예측 및 물류 허브 입지 최적화**

> 2026-1 데이터사이언스 IC-PBL 프로젝트 | Hanyang University

---

## 프로젝트 배경

글로벌 공급망 불안정과 유가 상승으로 트럭 운송 비용이 급증하는 상황에서, 미국 물류 기업 **NGL USA**는 향후 5년 내 수요가 가장 크게 증가할 지역 간 구간을 선제적으로 파악해 신규 물류 허브와 차량을 배치하고자 한다.

본 프로젝트는 두 모듈로 구성된 데이터 파이프라인을 통해 이 문제를 해결한다.

```
[데이터 수집]  FAF5 + BEA GDP + Census 인구 + FRED IPI + e-commerce + OSRM 거리
      ↓
[Module 1]  ML 수요 예측 — 2-tier Residual Boosting (2017~2024 학습)
      ↓  predictions_v5.parquet + 저장 모델
[Module 2]  미래 수요 외삽 (2025~2030) + P-median 허브 입지 최적화
      ↓
[결과]  신규 허브 위치 추천 + Folium 인터랙티브 지도
```

---

## 핵심 결과

### Module 1 — 수요 예측 성능 (v5)

| 구분 | WMAPE | log-RMSE |
|---|---|---|
| Validation (2022~2023) | **10.58%** | 0.1064 |
| Test (2024) | **10.78%** | 0.1053 |

### Module 2 — 최적 신규 허브 (p=3, 3개 시나리오 공통)

| 순위 | Zone | 지역 | 강건성 |
|---|---|---|---|
| ★ 필수 | 101 | Philadelphia-Camden, PA-NJ-DE | 3/3 시나리오 |
| ○ 추천 | 11 | Birmingham-Hoover, AL | 2/3 시나리오 |
| ○ 추천 | 181 | Chicago-Naperville, IL/IN | 2/3 시나리오 |

> 기존 Phoenix + Gardena 거점만 운영 시 대비 수요 가중 총 이동거리 **73.7% 절감**

---

## 데이터

| 데이터 | 출처 | 역할 |
|---|---|---|
| FAF5 v5.7.1 | FHWA/ORNL | OD별 연간 화물 톤수 (정답 레이블) |
| BEA 주별 실질 GDP | BEA API (SAGDP9) | 경제 규모 변수 |
| Census 주별 인구 | Census Bureau | 인구·인구증가율 변수 |
| FRED 산업생산지수 | Federal Reserve | 제조업 경기 변수 |
| Census E-Commerce | Census Bureau | 온라인 소비 트렌드 변수 |
| OSRM 도로 거리 | OpenStreetMap | OD 간 실도로 거리(km) |

**NGL 품목 필터** — 전체 43개 SCTG 품목 중 Apple·Amazon·Costco 관련 8개만 사용  
`sctg2 ∈ {30, 34, 35, 36, 37, 38, 39, 43}`

---

## 모델 아키텍처

### Module 1 — 2-tier Residual Boosting

물동량 편차가 최대 20,000배인 OD 쌍을 두 그룹으로 분리해 각각에 최적화된 손실함수 적용.

```
[Active tier — 상위 10% OD, 톤수의 90%]
  Stage 1: 중력 모델 (log-linear OLS)
           log(tons) ~ log(GDP_o) + log(GDP_d) + log(dist) + sctg + region
  Stage 2: 잔차 학습
           residual = 0.5 × XGBoost(CUDA) + 0.5 × LightGBM
  최종: tons = expm1(gravity_pred + residual_pred)

[Sparse tier — 하위 90% OD, 톤수의 10%]
  Tweedie 직접 회귀 (compound Poisson-Gamma)
  tons = 0.5 × XGB_Tweedie + 0.5 × LGB_Tweedie
```

**주요 피처** — `tons_lag1` (SHAP 1위, 0.464), `dist_km`, `sctg2`, `roll3_mean`, `od_mean`  
**시계열 피처** — 모두 `shift(1)` 기반으로 leakage 차단

### Module 2 — P-median MIP

```
min  Σⱼ  demand_j × d(j, nearest_hub(j))

s.t.  기존 허브(Phoenix·Gardena) 고정
      신규 허브 p개 추가 (p = 1, 2, 3, 4)
      각 수요 노드는 허브 1개에 배정

솔버: PuLP CBC  |  수요 노드: FAF5 132개 존 (도착지 합산)
```

**미래 수요 (2025~2030)** — 저장된 v5 모델로 연도별 rolling inference  
**시나리오 3종** — baseline / growth (선벨트 +20%) / conservative (관세 품목 −20%)

---

## 실행 방법

### 사전 준비

```bash
# uv 설치 (패키지 매니저)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# API 키 설정 (무료 발급)
cp .env.example .env
# .env 파일에 BEA_API_KEY, FRED_API_KEY 입력
```

### 파이프라인 실행

```bash
# 1. 데이터 수집 (FAF5 ~730MB + BEA/FRED/Census)
uv run scripts/download_data.py

# 2. FAF5 → OD long format 변환
uv run scripts/build_od_matrix.py

# 3. 132×132 도로 거리 행렬 생성 (OSRM API)
uv run scripts/build_distance_matrix.py

# 4. GDP·인구·IPI·ecom 피처 조인
uv run scripts/build_features.py

# 5. Module 1 모델 학습 + 저장 (GPU 권장, ~40분)
uv run scripts/train_module1_v5.py

# 6. 2025~2030 수요 예측 (rolling inference)
uv run scripts/forecast_2030.py

# 7. P-median 허브 최적화
uv run scripts/module2_hub_optimization.py
```

### 환경

- Python 3.12 (uv 자동 설치)
- GPU: XGBoost CUDA 사용 (`device="cuda"`) — CPU도 동작하나 학습 시간 증가
- 주요 라이브러리: `xgboost`, `lightgbm`, `optuna`, `statsmodels`, `pulp`, `folium`, `geopandas`

---

## 출력 파일

| 파일 | 내용 |
|---|---|
| `data/processed/predictions_v5.parquet` | 2017~2024 OD×sctg 예측값 (906,717행) |
| `data/models/` | 학습된 모델 6개 (active/sparse × XGB/LGB + gravity) |
| `data/processed/forecast_2025_2030.parquet` | 2025~2030 rolling 예측 (690,636행) |
| `data/processed/demand_2030.parquet` | 도착지 합산 2030 수요 (시나리오 3종) |
| `data/processed/hub_results.parquet` | P-median 최적화 결과 (12개 조합) |
| `archive/hub_map_{scenario}_p{k}.html` | Folium 인터랙티브 지도 (6개) |

---

## 문서

- [MODULE1_SUMMARY.md](MODULE1_SUMMARY.md) — Module 1 모델 설계·피처·성능 상세
- [MODULE2_SUMMARY.md](MODULE2_SUMMARY.md) — Module 2 최적화 설계·결과 상세
- [NGL_Project_Plan.md](NGL_Project_Plan.md) — 전체 프로젝트 계획서

---

## 프로젝트 구조

```
DS-module1/
├── scripts/
│   ├── download_data.py          # 데이터 수집
│   ├── build_od_matrix.py        # FAF5 OD 변환
│   ├── build_distance_matrix.py  # OSRM 거리 행렬
│   ├── build_features.py         # 피처 조인
│   ├── train_module1_v5.py       # Module 1 학습
│   ├── forecast_2030.py          # Module 2-1: 수요 외삽
│   └── module2_hub_optimization.py # Module 2-2: P-median
├── archive/                      # Folium 지도 HTML
├── MODULE1_SUMMARY.md
├── MODULE2_SUMMARY.md
├── NGL_Project_Plan.md
├── pyproject.toml
└── .env.example
```
