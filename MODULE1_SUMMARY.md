# NGL Freight Intelligence — Module 1 모델 요약

> 작성일: 2026년 5월 (v5 업데이트) | NGL Freight Intelligence 프로젝트팀

---

## 1. 한 줄 요약

**미국 FAF5 데이터를 기반으로 132개 물류 존 간 트럭 화물 수요(톤)를 OD 쌍·품목별로 예측하는 2-tier 앙상블 모델.** Active tier는 잔차 부스팅, Sparse tier는 Tweedie 직접 회귀로 분리 학습.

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
매크로/지리:     gdp_orig, gdp_dest, dist_km
                 pop_orig, pop_dest, pop_growth_dest
                 ipi_annual, ipi_growth
                 ecom_share_pct, ecom_sctg_score
                 division_orig, division_dest, sctg2, year

OD 히스토리:     od_mean, od_std, od_max, od_trend          ← expanding (shift)
                 tons_lag1, tons_lag2, tons_lag3             ← lag
                 roll3_mean, roll3_std                       ← rolling
                 yoy_change                                  ← lag1/lag2 비율

중력 모델(Stage 1, active only):
                 log(GDP_o) + log(GDP_d) + log(dist) + C(sctg2) + C(division_o/d)
```

### Time-aware 시계열 피처 (leakage 차단)

모든 시계열 피처는 **shift(1) 기반**으로, 각 행은 자기 자신을 포함하지 않은 *과거값만* 으로 계산된다.

| 피처 | 정의 |
|---|---|
| `od_mean` | shift().expanding().mean() — 과거 expanding 평균 |
| `od_std` | shift().expanding().std() |
| `od_max` | shift().expanding().max() |
| `od_trend` | 과거값들에 대한 시간 회귀 기울기 |
| `tons_lag1/2/3` | shift(1)/(2)/(3) — k년 전 톤수 |
| `roll3_mean` | shift().rolling(3).mean() — 직전 3년 평균 |
| `roll3_std` | shift().rolling(3).std() |
| `yoy_change` | lag1 / lag2 − 1 — 직전 YoY 변화율 |

NaN(예: train 2017행은 모든 시계열 피처가 NaN)은 0으로 fill.

---

## 5. 모델 아키텍처

### Flow-tier Split

OD 쌍 간 물동량 편차가 최대 20,000배. 훈련 데이터 90th percentile 기준으로 두 그룹을 분리해 **각 그룹에 적합한 손실함수를 적용**.

| Tier | 기준 | 행 비중 | 톤수 비중 | 모델 구조 |
|---|---|---|---|---|
| **Active** | OD 평균 톤수 ≥ 90th percentile | 10% | **90%** | 중력 + 잔차 부스팅 (log+MSE) |
| **Sparse** | OD 평균 톤수 < 90th percentile | 90% | 10% | **Tweedie 직접 회귀** |

### Active tier: Residual Boosting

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
│             (각각 Optuna 40 trials, n_est=8000, ES=50)│
├──────────────────────────────────────────────────────┤
│  최종 예측                                             │
│  tons_pred = expm1(gravity_pred + residual_pred)      │
└──────────────────────────────────────────────────────┘
```

### Sparse tier: Tweedie 직접 회귀

Sparse 분포는 *0 근방에 큰 mass + 우측 long tail* (CV 2.82, 행 27%가 tons<0.01). log+MSE에 부적합 → **Tweedie compound Poisson-Gamma**로 직접 회귀.

```
┌──────────────────────────────────────────────────────┐
│  중력 모델 미사용 (Stage 1 제거)                       │
│                                                       │
│  tons ~ Tweedie(μ, φ, p), 1<p<2                      │
│  Var(Y) = φ · μ^p                                    │
│                                                       │
│  tons_pred = 0.5 × XGB_Tweedie + 0.5 × LGB_Tweedie   │
│  - objective: reg:tweedie / tweedie                   │
│  - tweedie_variance_power: Optuna 1.1~1.9 탐색       │
│  - 최적값 XGB: 1.641, LGB: 1.578 (Gamma 쪽)          │
└──────────────────────────────────────────────────────┘
```

---

## 6. 훈련/검증/테스트 분리

```
Train      : 2017 ~ 2021  (566,058행)
Validation : 2022 ~ 2023  (227,130행)
Test       : 2024         (113,529행)
```

시간 기반 순서 분리로 미래 데이터 누설 없음. 시계열 피처는 모두 shift 기반이라 split 경계에서도 leakage 차단됨.

---

## 7. 평가 지표

### WMAPE (Weighted Mean Absolute Percentage Error)

$$\text{WMAPE} = \frac{\sum |y_i - \hat{y}_i|}{\sum y_i} \times 100$$

일반 MAPE 대신 WMAPE를 사용하는 이유: 소규모 OD(톤수 거의 0)에서 MAPE가 수만%로 폭발하는 문제 방지. 물동량이 많은 중요 구간에 자연스럽게 가중치가 부여됨.

### log-RMSE

$$\text{log-RMSE} = \sqrt{\frac{1}{n} \sum \left(\log(1+y_i) - \log(1+\hat{y}_i)\right)^2}$$

로그 스케일 오차 — 크기가 다른 OD 쌍을 균등하게 평가.

---

## 8. 최종 성능 (v5)

| 구분 | 연도 | WMAPE | log-RMSE | 행 수 |
|---|---|---|---|---|
| Train | 2017~2021 | 20.47% | 0.2229 | 566,058 |
| Validation | 2022~2023 | **10.59%** | 0.1064 | 227,130 |
| Test | 2024 | **10.86%** | 0.1052 | 113,529 |

> Train > Val·Test 인 이유: train 5년 평균 안에 분포 변동이 더 크고, 시계열 피처(lag/expanding)가 train 초기 연도에 가용하지 않아 학습 시 정보가 부족함. Val/Test는 그 시점에서 train 과거 5~7년 누적 정보를 사용하므로 더 안정적. **Val↔Test gap이 0.27%p로 거의 사라진 점이 핵심** — 일반화 강건성 확인.

### Flow-tier별 Validation 성능

| Tier | WMAPE | log-RMSE | 톤수 비중 | 행 수 |
|---|---|---|---|---|
| Active (상위 10% OD) | **10.22%** | 0.1962 | 90.0% | 22,932 |
| Sparse (하위 90% OD) | **13.86%** | 0.0909 | 10.0% | 204,198 |

### 버전 진화 — WMAPE 추이

| 버전 | 구조 | Val | Test | Active | Sparse |
|---|---|---|---|---|---|
| v1 | 단일 OLS 중력 + XGB | 84.90% | — | — | — |
| v2 | + Flow-tier + OD 평균(leakage有) | 10.36% | 12.24% | 9.42% | 18.79% |
| v3 | **+ time-aware expanding (leakage 제거)** | 11.64% | 13.39% | 11.02% | 17.22% |
| v4 | + sparse Tweedie | 11.45% | 12.87% | 11.02% | 15.35% |
| **v5** | **+ lag/rolling/yoy 피처** | **10.59%** | **10.86%** | **10.22%** | **13.86%** |

**v2 → v3**: train 4.09%는 OD 평균 통계의 leakage였음(자기 자신을 포함한 5년 평균). expanding+shift로 교체 후 honest baseline 확립.

**v3 → v4**: sparse 분포(우측 skew + 0 근방 mass)에 log+MSE가 부적합. Tweedie compound Poisson-Gamma로 교체. sparse −1.87%p.

**v4 → v5**: SHAP에서 `od_trend` 0.026, `od_std` 0.014 — 모델이 시계열 동역학을 expanding 통계로만 받아 못 활용. lag1 단독 baseline이 6.26%로 모델(11.02%)보다 정확했던 진단을 반영해 명시적 lag/rolling 추가. **Test 2.01%p 개선**, Val↔Test gap 소멸.

---

## 9. SHAP Feature Importance (v5, active 그룹, XGBoost 기준)

| 순위 | 피처 | 평균 SHAP | 해석 |
|---|---|---|---|
| 1 | **`tons_lag1`** | **0.4874** | 직전 연도 톤수 — 가장 강력한 anchor |
| 2 | `dist_km` | 0.2002 | 도로 거리 — 운송 비용 |
| 3 | `sctg2` | 0.1512 | 품목군 특성 |
| 4 | `roll3_mean` | 0.0862 | 직전 3년 평균 — 단기 추세 |
| 5 | `od_mean` | 0.0835 | 전체 기간 expanding 평균 |
| 6 | `ecom_sctg_score` | 0.0491 | 온라인 소비 트렌드 |
| 7 | `gdp_orig` | 0.0478 | 출발지 경제 규모 |
| 8 | `division_dest` | 0.0396 | 도착지 광역지역 |
| 9 | `pop_orig` | 0.0394 | 출발지 인구 |
| 10 | `od_max` | 0.0362 | 과거 최대 물동량 |

> **v4 → v5에서 SHAP 1위가 `od_mean`(0.590) → `tons_lag1`(0.487) 으로 완전 교체.** 평균(전체 기간 누적)보다 직전 1년 값이 OD 시계열의 자기상관(persistence)을 더 정확히 포착함. `roll3_mean`이 5위로 진입하면서 *최근 추세 신호*가 모델 의사결정의 핵심으로 부상.

---

## 10. 출력

```
data/processed/predictions_v5.parquet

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

# 5. 최종 모델 학습 + 예측 저장 (GPU 권장, 약 40~70분)
uv run scripts/train_module1_v5.py
```

---

## 12. 주요 설계 결정 및 이유

| 결정 | 이유 |
|---|---|
| 중력 모델을 Stage 1으로 고정 (active) | 경제 규모·거리라는 구조적 관계를 prior로 인코딩 → 부스터가 비선형 패턴만 학습 |
| Sparse는 Tweedie 직접 회귀 | 0 근방 mass + 우측 skew 분포에 log+MSE 부적합. Tweedie(1<p<2)가 자연스럽게 적합 |
| 시계열 피처 모두 shift 기반 | leakage 방지 — 각 행은 자기 자신을 포함하지 않은 과거값만 사용 |
| `tons_lag1` 등 raw lag 명시적 공급 | expanding 통계만으로는 boost가 자기상관 신호를 충분히 추출 못 함. lag1 단독 baseline이 모델 성능 상회하던 진단 반영 |
| WMAPE 선택 | 소규모 OD에서 MAPE 폭발 방지, 톤수 기준 중요도 자동 반영 |
| Flow-tier 분리 | 단일 모델이 20,000배 편차를 커버하지 못함 — tier별 손실함수 분리 |
| Tweedie variance_power Optuna 탐색 | 1.1~1.9 범위에서 분포에 최적 적합. 최종 XGB 1.641, LGB 1.578 (Gamma 쪽) |
| LGB CPU 사용 | RTX 5090 + CUDA 13.1 환경에서 LGB GPU 빌드 미지원 |
| n_estimators=8000 고정 | Early stopping(patience=50)이 실제 최적 라운드 결정 — 수렴 보장 |
