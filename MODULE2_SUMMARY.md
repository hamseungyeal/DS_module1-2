# NGL Freight Intelligence — Module 2 요약

> 작성일: 2026년 6월 | NGL Freight Intelligence 프로젝트팀

---

## 1. 한 줄 요약

**Module 1의 2030년 수요 예측(rolling inference)을 입력으로, P-median MIP 최적화를 통해 기존 Phoenix·Gardena 거점 대비 수요 가중 총 이동거리를 최대 77% 줄이는 신규 허브 입지 3~4개를 도출.**

---

## 2. Module 2가 하는 일

Module 1(수요 예측)의 출력 — OD별 2030 예측 수요량 — 을 수요 가중치로 사용해 **어디에 신규 물류 허브를 배치할 때 전체 운송 거리가 가장 최소화되는지**를 수학적으로 결정한다.

```
[Module 1 출력]
  predictions_v5.parquet (2017~2024 역사 예측)
        ↓
[forecast_2030.py]
  Rolling inference → 2025~2030 수요 외삽
  시나리오 조정 (기준/성장/보수)
        ↓  demand_2030.parquet
[module2_hub_optimization.py]
  P-median MIP → 최적 허브 입지
        ↓
  hub_results.parquet + folium 지도 6개
```

---

## 3. 입력 데이터

| 데이터 | 파일 | 역할 |
|---|---|---|
| 2017~2024 OD 예측값 | `predictions_v5.parquet` | Rolling lag 기준점 |
| 매크로 피처 (GDP·인구·IPI·ecom) | `features.parquet` | 미래 연도 외삽 기반 |
| 132×132 도로 거리 행렬 | `distance_matrix.parquet` | P-median 비용 계수 |
| FAF5 존 좌표 | `2017_CFS_Metro_Areas_with_FAF.shp` | folium 지도 시각화 |

---

## 4. 미래 수요 예측 (forecast_2030.py)

### Rolling Inference 방식

Module 1 v5 모델을 저장(`data/models/`)한 뒤, 매년 순차적으로 예측한다.
각 연도의 `tons_lag1` = 직전 연도 예측값으로 rolling 갱신 — 미래로 갈수록 불확실성이 누적된다.

```
2024 실측/예측  →  lag 피처
        ↓
2025 예측  →  pred_lookup[(orig, dest, sctg, 2025)]
        ↓
2026 예측  →  lag1 = 2025 예측값 ...
        ↓  (반복)
2030 예측
```

### 매크로 피처 외삽 방법

| 피처 | 외삽 방식 | 범위 제한 |
|---|---|---|
| GDP (주별) | 2021~2024 CAGR per state | −5% ~ +10% |
| 인구 (주별) | 2020~2024 선형 추세 | 최솟값 1,000명 |
| IPI | 2021~2024 CAGR | −2% ~ +3% |
| E-commerce | 2024값 고정 (forward fill) | — |

### 연도별 예측 총 수요 (baseline, 천톤)

| 연도 | 총 수요 | 연평균 수요/OD |
|---|---|---|
| 2025 | 1,428,095 | 12.4 |
| 2026 | 1,755,171 | 15.2 |
| 2027 | 1,872,017 | 16.3 |
| 2028 | 1,863,947 | 16.2 |
| 2029 | 1,857,115 | 16.1 |
| **2030** | **1,822,238** | **15.8** |

> 2027 이후 완만한 수렴은 GDP·인구 성장률이 안정되고 lag 피처가 이전 예측값에 수렴하는 rolling 효과.

### 시나리오 조정 (2030 총 수요, 천톤)

| 시나리오 | 가정 | 총 수요 |
|---|---|---|
| **baseline** | 추세 외삽 그대로 | 1,822,238 |
| **growth** | 선벨트 도착지 ×1.20, e-com 품목(sctg 36·43) ×1.15 | 2,050,048 |
| **conservative** | 관세 충격 품목(sctg 35·36·38) ×0.80 | 1,702,163 |

### 2030 수요 Top 5 도착지 (baseline)

| 순위 | Zone | 지역명 | 수요 (천톤) |
|---|---|---|---|
| 1 | 171 | Chicago-Naperville, IL | 26,289 |
| 2 | 261 | Detroit-Warren-Ann Arbor, MI | 26,232 |
| 3 | 484 | Dallas-Fort Worth, TX | 23,256 |
| 4 | 489 | Remainder of Texas | 23,093 |
| 5 | 363 | New York-Newark, NY | 23,046 |

---

## 5. P-median 최적화 (module2_hub_optimization.py)

### 문제 정의

```
min  Σⱼ  demand_j × d(j, nearest_hub(j))
         (수요 가중 총 이동거리, 단위: 천톤·km)

s.t.
  · 기존 허브 고정: Phoenix AZ(41), Gardena CA(61)
  · 신규 허브 p개 추가 (p = 1, 2, 3, 4)
  · 각 수요 노드는 반드시 허브 1개에 배정
  · 허브 후보: FAF5 132개 존 전체
```

### 최적화 방법

- **라이브러리**: PuLP (CBC 오픈소스 MIP 솔버)
- **변수**: `y_k` ∈ {0,1} (허브 개설 여부), `x_jk` ∈ {0,1} (수요 노드 → 허브 배정)
- **시간 제한**: 시나리오×p당 120초 (전 경우 최적해 도달)
- **실행 조합**: 3 시나리오 × 4 p값 = 12회

---

## 6. 최적화 결과

### 비용 개선율 (기존 Phoenix·Gardena 대비)

| p | baseline | growth | conservative |
|---|---|---|---|
| 1 | 62.9% | 62.6% | 62.9% |
| 2 | 69.8% | 69.3% | 69.8% |
| **3** | **73.7%** | **73.6%** | **73.7%** |
| 4 | 77.0% | 77.0% | 77.0% |

> p=3 → p=4 한 개 추가 시 개선율 증가폭(3.3%p)이 p=2 → p=3(3.9%p)보다 작아짐 — **p=3이 비용 대비 효율의 변곡점**.

### 시나리오별 최적 신규 허브 (p=3)

| 시나리오 | 신규 허브 1 | 신규 허브 2 | 신규 허브 3 |
|---|---|---|---|
| baseline | 11 (Birmingham AL) | **101 (Philadelphia PA)** | 181 (Chicago IN) |
| growth | **101 (Philadelphia PA)** | 402 (Tulsa OK) | 473 (Knoxville TN) |
| conservative | 11 (Birmingham AL) | **101 (Philadelphia PA)** | 181 (Chicago IN) |

### 시나리오 강건성 분석 (p=3)

| 허브 | Zone | 지역명 | 등장 횟수 |
|---|---|---|---|
| ★ **필수** | 101 | Philadelphia-Camden, PA-NJ-DE | **3/3** |
| ○ 강력 추천 | 11 | Birmingham-Hoover, AL | 2/3 |
| ○ 강력 추천 | 181 | Chicago-Naperville, IL/IN | 2/3 |

**Zone 101 (Philadelphia)** 은 3개 시나리오 모두에서 반드시 선택된다 — 동부 해안 고수요 집중(New York·Detroit·Philadelphia 벨트)을 커버하는 유일한 입지.

### p=4 추가 결과 (참고)

| 시나리오 | 4번째 추가 허브 |
|---|---|
| baseline / conservative | 101 (Philadelphia) + **131 (Atlanta GA)** + **182 (Indianapolis IN)** + **402 (Tulsa OK)** |
| growth | **182 (Indianapolis IN)** + **402 (Tulsa OK)** + **423 (New York NY)** + **452 (Greenville SC)** |

---

## 7. 비즈니스 인사이트

### 최종 추천 (NGL USA 의사결정용)

> **신규 허브 3개를 추가할 경우 (예산 제약 가정):**
>
> 1. **Zone 101 — Philadelphia PA** (필수, 전 시나리오 공통)
>    - 동부 해안 수요 허브 (NY·NJ·DE·MD 집중)
>    - 현재 Phoenix·Gardena만으로는 대륙 횡단 거리가 과도
>
> 2. **Zone 11 — Birmingham AL** (강력 추천, 2/3)
>    - 남동부 내륙 집산지 (Atlanta·Nashville·Memphis 연계)
>    - 선벨트 성장 시나리오에서 Knoxville TN으로 대체
>
> 3. **Zone 181 — Chicago IN/IL** (강력 추천, 2/3)
>    - 중서부 최대 물류 거점 (Chicago 권역, 디트로이트 연계)
>    - 전체 수요 1위·2위 존(171·261)을 커버

### 기존 거점 대비 커버리지 개선

| 구성 | 수요 가중 총 거리 | 개선율 |
|---|---|---|
| Phoenix + Gardena only | 4,732,364,402 천톤·km | — |
| + Philadelphia | 1,757,358,767 천톤·km | **−62.9%** |
| + Philadelphia + Washington DC | 1,428,454,597 천톤·km | −69.8% |
| + Philadelphia + Birmingham + Chicago | **1,243,646,202 천톤·km** | **−73.7%** |

---

## 8. 출력 파일

| 파일 | 내용 |
|---|---|
| `data/processed/forecast_2025_2030.parquet` | OD×sctg×year 수요 예측 (690,636행) |
| `data/processed/forecast_scenarios.parquet` | 시나리오 3종 포함 (2,071,908행) |
| `data/processed/demand_2030.parquet` | 도착지 합산 2030 수요 (시나리오별) |
| `data/processed/hub_results.parquet` | P-median 최적화 결과 (12행) |
| `archive/hub_map_{scenario}_p{k}.html` | Folium 인터랙티브 지도 (6개) |

---

## 9. 파이프라인 실행 순서

```bash
# 1~5단계: Module 1 완료 후 (predictions_v5.parquet + data/models/ 필요)

# 6. 2025~2030 수요 예측 (rolling inference, ~3분)
uv run scripts/forecast_2030.py

# 7. P-median 허브 최적화 (~5분)
uv run scripts/module2_hub_optimization.py
```

---

## 10. 주요 설계 결정 및 이유

| 결정 | 이유 |
|---|---|
| Rolling inference (FAF5 자체 예측치 미사용) | 학습한 ML 모델의 예측력을 직접 활용 — 프로젝트 목적에 맞는 end-to-end 파이프라인 |
| 도착지 기준 수요 합산 | P-median에서 허브는 수신 화물의 집산점 — 출발지가 아닌 도착지 수요가 허브 부하를 결정 |
| PuLP MIP (CBC) | 132개 존 × p≤4 규모에서 120초 내 최적해 보장 — greedy/k-medoids 근사 불필요 |
| 기존 허브 고정 | Phoenix(본사)·Gardena 폐쇄 비용이 신규 개설보다 크다는 비즈니스 전제 반영 |
| p=1~4 시나리오 스윕 | 예산 제약을 외생 변수로 분리 — 의사결정자가 비용-개선율 곡선에서 직접 선택 |
| 3개 시나리오 공통 허브 필터링 | 불확실한 미래 수요에 강건한 입지만 최종 추천 — 단일 시나리오 최적해의 과적합 방지 |
