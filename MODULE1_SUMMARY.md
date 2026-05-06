# NGL Freight Intelligence — Module 1 모델 요약

> 작성일: 2026년 5월 | NGL Freight Intelligence 프로젝트팀

---

## 1. 한 줄 요약

**미국 FAF5 데이터를 기반으로 132개 물류 존 간 트럭 화물 수요(톤)를 OD 쌍·품목별로 예측하는 앙상블 모델.**

---

## 2. 모델이 하는 일

NGL Transportation USA는 어느 구간(Origin → Destination)의 트럭 화물이 2030년까지 급증할지를 알아야 신규 허브 위치를 결정할 수 있다. 이 모델은 2017~2024년 실제 물동량 데이터로 학습해 **연도별 OD-품목 수준의 화물량(천 톤)** 을 예측한다. 예측값은 Module 2(P-median 허브 최적화)의 입력으로 직접 연결된다.

---

## 3. 입력 데이터

| 데이터 | 출처 | 역할 |
|---|---|---|
| FAF5 v5.7.1 물동량 | FHWA/ORNL | OD별 연간 화물 톤수 (정답 레이블) |
| BEA 주별 실질 GDP | BEA API | 경제 규모 변수 |
| Census 주별 인구 | Census Bureau | 인구·인구증가율 변수 |
| FRED 산업생산지수 (IPI) | Federal Reserve | 제조업 경기 변수 |
| Census E-Commerce 비중 | Census Bureau | 온라인 소비 트렌드 변수 |
| OSRM 도로 거리 | OpenStreetMap | OD 간 실도로 거리(km) |

**NGL 필터:** 전체 43개 SCTG 품목 중 NGL 핵심 고객(Apple·Amazon·Costco) 관련 8개 품목만 사용

| SCTG | 품목 |
|---|---|
| 30 | 의류·섬유 |
| 34 | 기계 |
| 35 | 산업용 전자 |
| 36 | 소비자 가전 |
| 37 | 차량·부품 |
| 38 | 정밀기기 |
| 39 | 가구·잡화 |
| 43 | 혼합화물 |

---

## 4. 피처 목록

```
중력 모델:   gdp_orig, gdp_dest, dist_km
             C(sctg2), C(division_orig), C(division_dest)  ← 고정효과

잔차 모델:   gdp_orig, gdp_dest, dist_km
             pop_orig, pop_dest, pop_growth_dest
             ipi_annual, ipi_growth
             ecom_share_pct, ecom_sctg_score
             division_orig, division_dest
             sctg2, year
             od_mean, od_std, od_max, od_trend  ← OD 히스토리 피처 (핵심)
```

**OD 히스토리 피처 설명:** 훈련 기간(2017~2021) 내 동일 OD-품목 조합의 통계값. 리키지 없이 훈련 데이터에서만 계산 후 val/test에 조인.

| 피처 | 의미 |
|---|---|
| `od_mean` | 훈련 기간 평균 물동량 |
| `od_std` | 물동량 표준편차 (변동성) |
| `od_max` | 최대 물동량 |
| `od_trend` | 연도 회귀 기울기 (증가/감소 추세) |

---

## 5. 모델 아키텍처 — Residual Boosting

단일 블랙박스 대신 **구조 모델 + 잔차 보정** 2단계 구조를 채택했다.

```
┌──────────────────────────────────────────────────────┐
│  Stage 1: 중력 모델 (log-linear OLS)                  │
│                                                       │
│  log(tons_gravity) = β₀                              │
│                    + β₁·log(GDP_orig)                 │
│                    + β₂·log(GDP_dest)                 │
│                    + β₃·log(dist_km)                  │
│                    + 품목 고정효과                      │
│                    + 지역 고정효과                      │
├──────────────────────────────────────────────────────┤
│  Stage 2: 잔차 학습 (Optuna 튜닝 앙상블)               │
│                                                       │
│  residual = log1p(실제 tons) − log1p(gravity 예측)    │
│                                                       │
│  잔차 예측 = 0.5 × XGBoost(CUDA) + 0.5 × LightGBM    │
│             (각각 Optuna 40 trials, n_estimators=8000, │
│              early stopping rounds=50)                │
├──────────────────────────────────────────────────────┤
│  최종 예측                                             │
│                                                       │
│  tons_pred = expm1(gravity_pred + residual_pred)      │
└──────────────────────────────────────────────────────┘
```

### 그룹 분리 전략 (Flow-tier Split)

단일 모델로는 성능 한계 존재 — OD 쌍 간 물동량 편차가 최대 20,000배에 달함. 훈련 데이터 90th percentile 기준으로 두 그룹을 분리해 각각 독립 학습.

| Tier | 기준 | 행 비중 | 톤수 비중 |
|---|---|---|---|
| **Active** | OD 평균 톤수 ≥ 90th percentile | 10% | **90%** |
| **Sparse** | OD 평균 톤수 < 90th percentile | 90% | 10% |

---

## 6. 훈련/검증/테스트 분리

```
Train      : 2017 ~ 2021  (566,058행)   하이퍼파라미터 학습
Validation : 2022 ~ 2023  (227,130행)   하이퍼파라미터 선택 기준
Test       : 2024         (113,529행)   최종 성능 측정 (학습 중 미사용)
```

시간 기반 순서 분리로 미래 데이터 누설 없음.

---

## 7. 평가 지표

### WMAPE (Weighted Mean Absolute Percentage Error)

$$\text{WMAPE} = \frac{\sum |y_i - \hat{y}_i|}{\sum y_i} \times 100$$

일반 MAPE 대신 WMAPE를 사용하는 이유: 소규모 OD(톤수 거의 0)에서 MAPE가 수만%로 폭발하는 문제 방지. 물동량이 많은 중요 구간에 자연스럽게 가중치가 부여됨.

### log-RMSE

$$\text{log-RMSE} = \sqrt{\frac{1}{n} \sum \left(\log(1+y_i) - \log(1+\hat{y}_i)\right)^2}$$

로그 스케일 오차 — 크기가 다른 OD 쌍을 균등하게 평가.

---

## 8. 최종 성능

| 구분 | 연도 | WMAPE | log-RMSE | 행 수 |
|---|---|---|---|---|
| Train | 2017~2021 | **4.09%** | 0.0498 | 566,058 |
| Validation | 2022~2023 | **10.36%** | 0.1268 | 227,130 |
| Test | 2024 | **12.24%** | 0.1452 | 113,529 |

### Flow-tier별 Validation 성능

| Tier | WMAPE | 톤수 비중 | 행 수 |
|---|---|---|---|
| Active (상위 10% OD) | **9.42%** | 90.0% | 22,932 |
| Sparse (하위 90% OD) | **18.79%** | 10.0% | 204,198 |

> 전체 물동량의 90%를 차지하는 Active tier에서 9.4% 오차 달성 — 실무적으로 의미있는 수준.

### 연도별 성능

| 연도 | Split | WMAPE |
|---|---|---|
| 2022 | Validation | 10.12% |
| 2023 | Validation | 10.61% |
| 2024 | Test | 12.24% |

### v1 대비 개선

| 버전 | 구조 | val WMAPE |
|---|---|---|
| v1 | 단일 OLS 중력 모델 + XGBoost | 84.90% |
| v2 | Flow-tier + OD 히스토리 + Optuna + XGB/LGB 앙상블 | **10.36%** |
| 개선 | | **▼ 74.5%p** |

---

## 9. SHAP Feature Importance

Active tier XGBoost 기준, Validation 데이터 SHAP mean |value|.

| 순위 | 피처 | 평균 SHAP | 해석 |
|---|---|---|---|
| 1 | `od_mean` | 0.466 | 과거 평균 물동량 — 경로 고착 효과 |
| 2 | `dist_km` | 0.212 | 도로 거리 — 운송 비용 |
| 3 | `od_max` | 0.192 | 최대 물동량 경험치 |
| 4 | `sctg2` | 0.109 | 품목군 특성 |

> OD 히스토리 피처(od_mean, od_max)가 전체 예측력의 약 65%를 설명. "과거에 많이 오간 구간이 계속 많이 오간다"는 경로 고착 효과가 핵심.

---

## 10. 출력

```
data/processed/predictions_v2.parquet

컬럼:  dms_orig   - 출발 FAF5 존 코드
       dms_dest   - 도착 FAF5 존 코드
       sctg2      - SCTG 품목 코드 (8종)
       year       - 연도 (2017~2024)
       split      - train / val / test
       tons       - 실제 물동량 (천 톤)
       pred_tons  - 예측 물동량 (천 톤)
       flow_tier  - active / sparse

총 906,717행 | OD 쌍 16,471개 | 8개 품목 | 2017~2024년
```

이 파일이 **Module 2(P-median 허브 최적화)** 의 직접 입력이 된다.

---

## 11. 파이프라인 실행 순서

```bash
# 1. 원시 데이터 수집 (BEA·FRED API 키 필요)
uv run scripts/download_data.py

# 2. FAF5 → OD long format 변환
uv run scripts/build_od_matrix.py

# 3. OSRM API로 132×132 도로 거리 행렬 생성
uv run scripts/build_distance_matrix.py

# 4. GDP·인구·IPI·ecom 피처 조인
uv run scripts/build_features.py

# 5. 최종 모델 학습 + 예측 저장 (GPU 권장, 약 30~60분)
uv run scripts/train_module1_v2.py
```

---

## 12. 주요 설계 결정 및 이유

| 결정 | 이유 |
|---|---|
| 중력 모델을 Stage 1으로 고정 | 경제 규모·거리라는 구조적 관계를 prior로 인코딩 → 부스터가 비선형 패턴만 학습 |
| 시차 피처(lag) 미사용 | 2030·2035 미래 예측 시 실제 lag값을 알 수 없음 |
| WMAPE 선택 | 소규모 OD에서 MAPE 폭발 방지, 톤수 기준 중요도 자동 반영 |
| Flow-tier 분리 | 단일 모델이 20,000배 편차를 커버하지 못함 — 분리 후 74%p 개선 |
| OD 히스토리 피처 | 경로 고착 효과가 가장 강한 예측 인자 (SHAP 1위) |
| LGB CPU 사용 | RTX 5090 + CUDA 13.1 환경에서 LGB GPU 빌드 미지원 (OpenCL 없음) |
| n_estimators=8000 고정 | Early stopping(patience=50)이 실제 최적 라운드 결정 — 수렴 보장 |
