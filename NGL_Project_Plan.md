# NGL Freight Intelligence — 프로젝트 계획서

> **미국 화물 수요 예측 + 허브 입지 최적화**
> NGL Transportation USA | CS 학부생 4인 | 2~3개월

---

## 1. 프로젝트 개요

### 배경
글로벌 공급망 불안정과 유가 상승으로 트럭 운송 비용이 급증하는 상황에서, NGL USA는 향후 5년 내 수요가 크게 늘어날 지역 간 구간을 선제적으로 파악해 물류 허브와 차량을 배치하고자 한다.

NGL은 LA/롱비치 항만 기반 포트 드레이지 사업자로, Apple·Amazon·Costco 등 글로벌 수입 고객을 보유하고 있다. 현재 거점은 Phoenix(본사)와 Gardena CA이며, 트랙터 146대·샤시 900+를 운영 중이다.

### 핵심 질문
- **어느 OD 구간**의 트럭 수요가 2030년까지 가장 크게 증가하는가?
- **어디에 신규 야드·허브**를 배치해야 증가하는 수요를 가장 효율적으로 커버하는가?

### 목표 인사이트
1. 수요 급증 OD 구간 Top 20 순위 + 성장 원인 설명 (SHAP feature importance)
2. 시나리오별 최적 신규 허브 위치 3~5개 추천
3. 기존 Phoenix·Gardena 거점 대비 커버리지 개선율 정량화

---

## 2. 프로젝트 구조

```
[입력 데이터]
    FAF5 + BEA GDP + Census 인구 + Fed IPI + Census e-com + OSM/HPMS
        │
        ▼
[모듈 1 — ML 수요 예측: Residual Boosting]
    ① 중력 모델 (log-linear OLS) → 구조적 예측값
    ② 잔차 = log(실제) − log(중력 예측)
    ③ XGBoost / LightGBM → 잔차 학습
    최종 예측 = 중력 모델 + 잔차 모델 → OD별 2030·2035 예측 수요량
        │
        │  OD 수요 행렬 (132×132)
        ▼
[모듈 2 — P-median 최적화]
    수요 가중 총 이동거리 최소화 → 신규 허브 입지 도출
        │
        ▼
[결과물]
    수요 예측 리포트 + 허브 추천 지도 + 인터랙티브 대시보드
```

모듈 1의 출력(OD별 예측 수요량)이 모듈 2의 수요 파라미터로 직접 입력된다. 두 모듈은 순차 실행 구조다.

---

## 3. 데이터

### 필수 데이터 (5종)

| 데이터 | 출처 | 활용 | 접근 |
|---|---|---|---|
| FAF5 v5.7.1 | FHWA/BTS | OD 물동량 베이스라인 + 2050 예측치 | 무료 CSV |
| BEA 주별 GDP | BEA | 중력 모델 변수 (경제 규모) | 무료 API |
| Census 인구이동 | Census Bureau | 선벨트 인구 증가 트렌드 | 무료 |
| Fed IPI | Federal Reserve (FRED) | 제조업 생산 선행지표 | 무료 API |
| Census e-commerce | Census Bureau | e-com 침투율 → last-mile 수요 | 무료 |

### 보조 데이터 (2종)

| 데이터 | 출처 | 활용 |
|---|---|---|
| OSM 도로 네트워크 | OpenStreetMap (osmnx) | FAF 존 간 거리 행렬 생성 |
| FHWA HPMS | FHWA | 혼잡도 기반 비용 보정 |

### FAF5 NGL 품목 필터

전체 43개 SCTG 품목 중 NGL 핵심 고객(Apple·Amazon·Costco·Conair)과 직결되는 8개만 선택한다.

```python
NGL_SCTG = [30, 34, 35, 36, 37, 38, 39, 43]
# 30: 의류·섬유  34: 기계  35: 산업용 전자
# 36: 소비자 전자·가전  37: 차량·부품
# 38: 정밀기기  39: 가구·잡화  43: 혼합화물

df_ngl = df[
    (df['dms_mode'] == 1) &          # 트럭만
    (df['sctg2'].isin(NGL_SCTG))     # NGL 품목만
]
```

> **주의:** FAF5 톤 기준 1위(자갈·쇄석)는 NGL과 무관하다. 분석 시 반드시 `value_YYYY` 컬럼도 병행해서 확인해야 한다. 전자·혼합화물은 톤 기준으론 하위권이지만 가치 기준으로는 최상위다.

---

## 4. ML 모델 설계 (모듈 1)

### Feature 구성

OD 쌍 단위로 행 하나를 구성한다. (출발 FAF존, 도착 FAF존, 연도, 품목군이 인덱스)

| Feature | 설명 | 출처 |
|---|---|---|
| `tons_t-1`, `tons_t-2` | 자기 시차 물동량 | FAF5 |
| `GDP_orig × GDP_dest` | 중력 변수 (경제 규모 곱) | BEA |
| `pop_growth_dest` | 도착지 인구 증가율 | Census |
| `ecom_share × sctg_weight` | e-com 비중 × 품목 가중치 | Census |
| `distance_km` | OD 간 도로 거리 | OSM |
| `congestion_score` | 혼잡도 지수 | HPMS |
| `IPI_lag1~3` | 산업생산지수 1~3개월 시차 | FRED |

**타겟:** `tons_2030`, `tons_2035` (FAF5 자체 예측치를 ground truth로 사용)

### 모델 구성: Residual Boosting 파이프라인

중력 모델을 구조적 prior로 고정하고, 부스터가 그 잔차만 학습하는 2단계 구조.

```
log(tons_pred) = log(gravity_pred) + f_boost(X_extra)
```

| 단계 | 모델 | 역할 | 입력 feature |
|---|---|---|---|
| 1 | 중력 모델 (log-linear OLS) | 구조적 베이스라인 | GDP_orig, GDP_dest, dist_km |
| 2 | XGBoost (메인) | 잔차 학습 — 비선형·구조변화 포착 | 전체 feature (시차·IPI·ecom 등) |
| 2 | LightGBM (비교) | 잔차 학습 대안 | 동일 |

**잔차 정의 (로그 공간):**
```python
residual = np.log1p(tons_actual) - np.log1p(tons_gravity)
```

**최종 예측:**
```python
log_pred = gravity_model.predict(X) + xgb_resid.predict(X_extra)
tons_pred = np.expm1(log_pred)
```

> **로그 공간 잔차를 쓰는 이유:** 중력 모델은 본질적으로 log-linear이므로 잔차도 로그 공간에서 정의해야 덧셈 분해가 성립한다.

> **LSTM 배제 이유:** 시계열 길이가 짧고(2017~2024, 8년), 학부 프로젝트 범위에서 검증이 어렵다.

### 검증 전략

```
Train      : 2017 ~ 2021
Validation : 2022 ~ 2023
Test       : 2024

평가 지표: MAPE (구간별 예측 오차 %), RMSE
비교: 중력 모델 vs XGBoost vs FAF5 자체 예측치 3자 비교
```

### SHAP 해석

Residual Boosting 구조 덕분에 해석이 2계층으로 분리된다.

| 계층 | 설명 도구 | 의미 |
|---|---|---|
| 중력 모델 계수 | OLS 계수 (β) | "구조적 이유" — 경제 규모·거리로 설명되는 부분 |
| 잔차 모델 SHAP | XGBoost SHAP | "초과 성장 이유" — 중력 모델을 넘어선 변화 원인 |

예시 출력:
> "CA→AZ 구간: 중력 모델 기준 예측 대비 +34% 초과 성장  
> 초과분의 원인: Phoenix 인구 유입 (42%), e-commerce 침투율 (28%), GDP 성장 (18%)"

> **검증 추가:** 잔차에 공간 자기상관이 남아 있으면 (Moran's I 검진) Zone 클러스터 feature를 추가한다.

---

## 5. 최적화 모델 설계 (모듈 2)

### P-median 문제 정의

```
목적함수:
  min Σᵢ Σⱼ dᵢⱼ · xᵢⱼ · demandⱼ
  (수요 가중 총 이동거리 최소화)

제약조건:
  · 신규 허브 수 = p개 (p = 2, 3, 4, 5 시나리오)
  · Phoenix + Gardena 기존 거점 고정
  · 각 수요 노드는 허브 1개에만 배정
  · 허브 후보 = FAF5 132개 존 중심점

라이브러리: PuLP 또는 OR-Tools
```

### 시나리오 설계

| 시나리오 | 수요 가정 | 설명 |
|---|---|---|
| 기준 | FAF5 중간 예측 | 현재 트렌드 유지 |
| 성장 | e-com 가속 + 선벨트 인구 급증 | 낙관적 시나리오 |
| 보수 | 관세 충격 + 경기 둔화 | 비관적 시나리오 |

각 시나리오마다 최적 허브 위치를 도출하고, 3개 시나리오에서 공통으로 등장하는 입지를 최종 추천한다.

---

## 6. 팀 분업

| 역할 | 담당 | 핵심 책임 |
|---|---|---|
| **A — 데이터 엔지니어** | 1인 | FAF5 필터링, 보조 데이터 수집 자동화, OD 행렬·거리 행렬 납품 |
| **B — ML 모델** | 1인 | 중력 모델 베이스라인, XGBoost/LightGBM, SHAP 분석 |
| **C — 최적화·시나리오** | 1인 | P-median MIP 구현, 시나리오 3종 실행, sensitivity 분석 |
| **D — 시각화·발표** | 1인 | folium 지도, plotly 대시보드, 최종 발표 자료 |

> **핵심 인터페이스 규칙:** A가 OD 행렬을 1~2주차에 납품해야 B·C가 병렬로 시작할 수 있다. A의 납품이 전체 일정의 병목이다.

---

## 7. 타임라인

| 기간 | 페이즈 | 마일스톤 | 담당 |
|---|---|---|---|
| 1~2주 | 데이터 구축 | FAF5 NGL 필터 적용, 보조 데이터 수집, OD 행렬·거리 행렬 완성 | A 주도 |
| 3~4주 | EDA | 품목별·구간별 수요 트렌드 파악, 이상치 처리, feature 후보 확정 | A·B, D 시각화 |
| 5~6주 | 베이스라인 | 중력 모델 완성, MAPE 1차 측정, feature importance 확인 | B 주도, C 검토 |
| 7~8주 | ML 고도화 | XGBoost 튜닝, 베이스라인 대비 개선율 확정, SHAP 분석 | B 주도, A 지원 |
| 9~10주 | 최적화 | P-median 시나리오 3종 실행, 공통 허브 후보 확정 | C 주도, B 납품 |
| 11~12주 | 통합·발표 | 대시보드 완성, 스토리 정리, NGL 전달 자료 제작 | D 주도, 전원 검증 |

---

## 8. 기술 스택

```
데이터·전처리    pandas, numpy, requests, osmnx, geopandas
ML·모델링       xgboost, lightgbm, scikit-learn, statsmodels, shap
최적화          PuLP (or OR-Tools)
시각화          folium, plotly, matplotlib
대시보드        streamlit
버전 관리       Git / GitHub
```

---

## 9. 최종 결과물

### 결과물 1 — OD 수요 예측 리포트
- 2030년까지 수요 급증 상위 20개 구간 순위
- 구간별 SHAP 기반 성장 원인 설명
- 중력 모델 단독 vs Residual Boosting 성능 비교표 (MAPE, RMSE)

### 결과물 2 — 신규 허브 추천 지도
- 시나리오별 최적 입지 3~5개 (folium 인터랙티브 지도)
- 기존 Phoenix·Gardena 대비 커버리지 개선율 (%)
- 3개 시나리오 공통 추천 입지 강조 표시

### 결과물 3 — 인터랙티브 대시보드 (Streamlit)
- 시나리오 슬라이더 → 허브 위치 실시간 변화
- 구간별 수요 히트맵 (연도 슬라이더)
- NGL 핵심 고객(Apple·Amazon·Costco) 관련 구간 필터

---

## 10. 리스크 및 대응

| 리스크 | 가능성 | 대응 |
|---|---|---|
| A 데이터 납품 지연 | 높음 | 1주차부터 FAF5만 우선 작업, 보조 데이터는 병렬 수집 |
| FAF5 예측치와 실제 수요 괴리 | 중간 | FAF5 자체 예측치를 ground truth로 쓰되, 시나리오로 불확실성 커버 |
| P-median 계산 시간 초과 | 중간 | 후보지를 인구 상위 50개 존으로 제한 후 점진 확장 |
| 수입 컨테이너 의존 구조 리스크 | 높음 | 관세 충격 시나리오(보수안)에 반영, 민감도 분석 포함 |

---

*작성일: 2026년 5월 | NGL Freight Intelligence 프로젝트팀*
