#!/usr/bin/env python3
"""
미래 수요 예측 (2025~2030) — rolling inference
  저장된 v5 모델 (data/models/) 로드 후 연도별 순차 예측.
  매크로 피처 (GDP·인구·IPI·ecom)는 2017~2024 추세에서 외삽.
  시나리오 3종: baseline / growth / conservative

출력:
  data/processed/forecast_2025_2030.parquet  — OD×sctg×year 예측값
  data/processed/forecast_scenarios.parquet  — 시나리오 포함
  data/processed/demand_2030.parquet         — 도착지 합산 수요 (P-median 입력)

실행:
  uv run scripts/forecast_2030.py
"""

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROC   = Path("data/processed")
MODELS = Path("data/models")

FORECAST_YEARS  = list(range(2025, 2031))
SCTG_ECOM_WEIGHT = {30:0.5, 34:0.3, 35:0.6, 36:0.9, 37:0.2, 38:0.7, 39:0.4, 43:0.8}
SUNBELT_STATES   = {"AZ","TX","FL","NV","NC","SC","GA","TN"}
TARIFF_SCTG      = {35, 36, 38}
KEYS = ["dms_orig","dms_dest","sctg2"]

XGB_FEATS = [
    "gdp_orig","gdp_dest","dist_km",
    "pop_orig","pop_dest","pop_growth_dest",
    "ipi_annual","ipi_growth",
    "ecom_share_pct","ecom_sctg_score",
    "division_orig","division_dest",
    "sctg2","year",
    "od_mean","od_std","od_max","od_trend",
    "tons_lag1","tons_lag2","tons_lag3",
    "roll3_mean","roll3_std","yoy_change",
]


# ---------------------------------------------------------------------------
# 1. 모델 & 기준 데이터 로드
# ---------------------------------------------------------------------------
print("모델 로드 중 ...")
active_xgb  = joblib.load(MODELS / "active_xgb.joblib")
active_lgb  = joblib.load(MODELS / "active_lgb.joblib")
active_grav = joblib.load(MODELS / "active_gravity.joblib")
sparse_xgb  = joblib.load(MODELS / "sparse_xgb.joblib")
sparse_lgb  = joblib.load(MODELS / "sparse_lgb.joblib")
tier_keys   = pd.read_parquet(MODELS / "flow_tier_keys.parquet")

print("기준 데이터 로드 중 ...")
feat  = pd.read_parquet(PROC / "features.parquet")
preds = pd.read_parquet(PROC / "predictions_v5.parquet")

# OD 고정 피처 (2024 기준)
static = (
    feat[feat["year"] == 2024][
        ["dms_orig","dms_dest","sctg2",
         "dist_km","division_orig","division_dest",
         "state_orig","state_dest"]
    ]
    .drop_duplicates()
    .reset_index(drop=True)
)

# Active OD 집합
active_set = set(zip(tier_keys["dms_orig"], tier_keys["dms_dest"], tier_keys["sctg2"]))

# 예측 lookup table: (orig, dest, sctg, year) → pred_tons  (O(1) 조회)
pred_lookup = {
    (r.dms_orig, r.dms_dest, r.sctg2, r.year): r.pred_tons
    for r in preds.itertuples(index=False)
}


# ---------------------------------------------------------------------------
# 2. 매크로 피처 외삽 (2025~2030)
# ---------------------------------------------------------------------------
print("매크로 피처 외삽 중 ...")

# GDP: state별 2021~2024 CAGR
gdp_long = pd.concat([
    feat[feat["year"].between(2021,2024)][["state_orig","year","gdp_orig"]]
      .rename(columns={"state_orig":"state","gdp_orig":"gdp"}),
    feat[feat["year"].between(2021,2024)][["state_dest","year","gdp_dest"]]
      .rename(columns={"state_dest":"state","gdp_dest":"gdp"}),
]).drop_duplicates(["state","year"]).dropna()

gdp_state = {}
for state, grp in gdp_long.groupby("state"):
    g21 = grp[grp["year"]==2021]["gdp"].values
    g24 = grp[grp["year"]==2024]["gdp"].values
    if len(g21) > 0 and len(g24) > 0 and g21[0] > 0:
        cagr = np.clip((g24[0]/g21[0])**(1/3) - 1, -0.05, 0.10)
        gdp_state[state] = {"base": g24[0], "cagr": cagr}

def gdp_for(state, yr):
    p = gdp_state.get(state)
    if p:
        return p["base"] * (1 + p["cagr"]) ** (yr - 2024)
    return np.nan

# 인구: state별 2020~2024 선형 추세
pop_long = pd.concat([
    feat[feat["year"].between(2020,2024)][["state_orig","year","pop_orig"]]
      .rename(columns={"state_orig":"state","pop_orig":"pop"}),
    feat[feat["year"].between(2020,2024)][["state_dest","year","pop_dest"]]
      .rename(columns={"state_dest":"state","pop_dest":"pop"}),
]).drop_duplicates(["state","year"]).dropna()

pop_state = {}
for state, grp in pop_long.groupby("state"):
    grp = grp.sort_values("year")
    if len(grp) >= 2:
        slope = np.polyfit(grp["year"], grp["pop"], 1)[0]
        base  = grp[grp["year"]==grp["year"].max()]["pop"].values[0]
        base_yr = grp["year"].max()
        pop_state[state] = {"base": base, "base_yr": base_yr, "slope": slope}

def pop_for(state, yr):
    p = pop_state.get(state)
    if p:
        return max(p["base"] + p["slope"] * (yr - p["base_yr"]), 1e3)
    return np.nan

def pop_growth_for(state, yr):
    pc = pop_for(state, yr)
    pp = pop_for(state, yr - 1)
    if pc and pp and pp > 0:
        return pc / pp - 1
    return 0.0

# IPI: 2021~2024 CAGR
ipi_hist = (feat[feat["year"].between(2021,2024)][["year","ipi_annual"]]
            .dropna().drop_duplicates().sort_values("year"))
ipi_21 = ipi_hist[ipi_hist["year"]==2021]["ipi_annual"].values
ipi_24 = ipi_hist[ipi_hist["year"]==2024]["ipi_annual"].values
ipi_base  = float(ipi_24[0]) if len(ipi_24) > 0 else 100.0
ipi_cagr  = float(np.clip((ipi_24[0]/ipi_21[0])**(1/3)-1, -0.02, 0.03)) if (
            len(ipi_21)>0 and len(ipi_24)>0 and ipi_21[0]>0) else 0.01

ipi_future   = {yr: ipi_base * (1+ipi_cagr)**(yr-2024) for yr in FORECAST_YEARS}
igrowth_fut  = {yr: ipi_cagr for yr in FORECAST_YEARS}

# E-commerce: 2024값 고정
ecom_2024 = float(feat[feat["year"]==2024]["ecom_share_pct"].dropna().iloc[0])
ecom_future = {yr: ecom_2024 for yr in FORECAST_YEARS}


# ---------------------------------------------------------------------------
# 3. 연도별 Rolling Inference
# ---------------------------------------------------------------------------
print("\n연도별 rolling inference ...")

all_forecast = []

for yr in FORECAST_YEARS:
    print(f"  {yr} ...", end=" ", flush=True)

    # 매크로 스칼라
    ipi   = ipi_future[yr]
    ipi_g = igrowth_fut[yr]
    ecom  = ecom_future[yr]

    rows = []
    for row in static.itertuples(index=False):
        orig = row.dms_orig
        dest = row.dms_dest
        sctg = row.sctg2
        so   = row.state_orig
        sd   = row.state_dest

        # 과거 시계열 — pred_lookup에서 yr 이전 값만 추출
        past = np.array([
            pred_lookup[(orig, dest, sctg, y)]
            for y in range(2017, yr)
            if (orig, dest, sctg, y) in pred_lookup
        ])
        past = past[past > 0] if len(past) > 0 else np.array([0.0])

        lag1 = float(past[-1]) if len(past)>=1 else 0.0
        lag2 = float(past[-2]) if len(past)>=2 else 0.0
        lag3 = float(past[-3]) if len(past)>=3 else 0.0
        r3   = past[-3:] if len(past)>=3 else past

        od_mean  = float(past.mean())
        od_std   = float(past.std())  if len(past)>1 else 0.0
        od_max   = float(past.max())
        if len(past) >= 3:
            od_trend = float(np.polyfit(np.arange(len(past),dtype=float), past, 1)[0])
        else:
            od_trend = 0.0

        roll3_mean = float(r3.mean()) if len(r3)>0 else 0.0
        roll3_std  = float(r3.std())  if len(r3)>1 else 0.0
        yoy_change = (lag1/lag2 - 1) if lag2 > 0 else 0.0

        rows.append({
            "dms_orig": orig, "dms_dest": dest, "sctg2": sctg, "year": yr,
            "state_orig": so, "state_dest": sd,
            "dist_km":        row.dist_km,
            "division_orig":  float(row.division_orig),
            "division_dest":  float(row.division_dest),
            "gdp_orig":        gdp_for(so, yr) or 0.0,
            "gdp_dest":        gdp_for(sd, yr) or 0.0,
            "pop_orig":        pop_for(so, yr)  or 0.0,
            "pop_dest":        pop_for(sd, yr)  or 0.0,
            "pop_growth_dest": pop_growth_for(sd, yr),
            "ipi_annual":      ipi,  "ipi_growth":      ipi_g,
            "ecom_share_pct":  ecom,
            "ecom_sctg_score": SCTG_ECOM_WEIGHT.get(sctg, 0.5) * ecom,
            "od_mean": od_mean, "od_std": od_std,
            "od_max":  od_max,  "od_trend": od_trend,
            "tons_lag1": lag1,  "tons_lag2": lag2, "tons_lag3": lag3,
            "roll3_mean": roll3_mean, "roll3_std": roll3_std,
            "yoy_change": yoy_change,
        })

    df_yr = pd.DataFrame(rows).fillna(0)

    # flow_tier
    od_tuples = list(zip(df_yr["dms_orig"], df_yr["dms_dest"], df_yr["sctg2"]))
    df_yr["flow_tier"] = ["active" if t in active_set else "sparse" for t in od_tuples]

    # Active tier: gravity + residual
    act = df_yr[df_yr["flow_tier"] == "active"].copy()
    if len(act) > 0:
        grav_pred  = active_grav.predict(act)
        resid_pred = (0.5 * active_xgb.predict(act[XGB_FEATS].values)
                    + 0.5 * active_lgb.predict(act[XGB_FEATS].values))
        act["pred_tons"] = np.expm1(grav_pred + resid_pred).clip(0)

    # Sparse tier: Tweedie direct
    spr = df_yr[df_yr["flow_tier"] == "sparse"].copy()
    if len(spr) > 0:
        spr["pred_tons"] = np.clip(
            0.5 * sparse_xgb.predict(spr[XGB_FEATS].values)
          + 0.5 * sparse_lgb.predict(spr[XGB_FEATS].values),
            0, None
        )

    df_yr = pd.concat([act, spr]).sort_values(KEYS + ["year"])

    # pred_lookup 업데이트 (다음 연도 lag 피처에 사용)
    for row in df_yr.itertuples(index=False):
        pred_lookup[(row.dms_orig, row.dms_dest, row.sctg2, yr)] = row.pred_tons

    all_forecast.append(df_yr[KEYS + ["year","pred_tons","flow_tier"]])
    print(f"완료  n={len(df_yr):,}  mean={df_yr['pred_tons'].mean():.1f}천톤")

forecast_df = pd.concat(all_forecast, ignore_index=True)
forecast_df.to_parquet(PROC / "forecast_2025_2030.parquet", index=False)
print(f"\n저장: {PROC / 'forecast_2025_2030.parquet'}  ({len(forecast_df):,}행)")


# ---------------------------------------------------------------------------
# 4. 시나리오 조정
# ---------------------------------------------------------------------------
print("\n시나리오 조정 중 ...")

zone_state = (
    feat[["dms_dest","state_dest"]].drop_duplicates()
    .set_index("dms_dest")["state_dest"].to_dict()
)
sunbelt_zones = {z for z, s in zone_state.items() if s in SUNBELT_STATES}

scenario_frames = {}
for sc in ["baseline", "growth", "conservative"]:
    df_s = forecast_df.copy()
    if sc == "growth":
        df_s.loc[df_s["dms_dest"].isin(sunbelt_zones), "pred_tons"] *= 1.20
        df_s.loc[df_s["sctg2"].isin([36, 43]),         "pred_tons"] *= 1.15
    elif sc == "conservative":
        df_s.loc[df_s["sctg2"].isin(TARIFF_SCTG), "pred_tons"] *= 0.80
    df_s["scenario"] = sc
    scenario_frames[sc] = df_s

all_scenarios = pd.concat(scenario_frames.values(), ignore_index=True)
all_scenarios.to_parquet(PROC / "forecast_scenarios.parquet", index=False)
print(f"저장: {PROC / 'forecast_scenarios.parquet'}  ({len(all_scenarios):,}행)")


# ---------------------------------------------------------------------------
# 5. P-median 입력용 도착지 합산 수요 (2030, 시나리오별)
# ---------------------------------------------------------------------------
print("\nP-median 입력 데이터 생성 (2030, 도착지 합산) ...")

demand_rows = []
for sc, df_s in scenario_frames.items():
    d = (
        df_s[df_s["year"] == 2030]
        .groupby("dms_dest", as_index=False)["pred_tons"]
        .sum()
        .rename(columns={"pred_tons":"demand_tons"})
    )
    d["scenario"] = sc
    demand_rows.append(d)

demand = pd.concat(demand_rows, ignore_index=True)
demand.to_parquet(PROC / "demand_2030.parquet", index=False)
print(f"저장: {PROC / 'demand_2030.parquet'}")

print("\n시나리오별 2030 총 수요 (도착지 합산, 천톤):")
for sc in ["baseline","growth","conservative"]:
    sub = demand[demand["scenario"] == sc]
    print(f"  {sc:15s}: {sub['demand_tons'].sum():>12,.0f}  "
          f"max_zone={sub['demand_tons'].idxmax()} ({sub['demand_tons'].max():,.0f})")


# ---------------------------------------------------------------------------
# 6. Top 20 수요 급증 OD 구간 (baseline, 2024→2030)
# ---------------------------------------------------------------------------
print("\n=== Top 20 수요 급증 OD 구간 (baseline, 2024→2030) ===")

base_2024 = (
    preds[preds["year"]==2024]
    .groupby(["dms_orig","dms_dest"], as_index=False)["pred_tons"]
    .sum().rename(columns={"pred_tons":"tons_2024"})
)
base_2030 = (
    scenario_frames["baseline"][scenario_frames["baseline"]["year"]==2030]
    .groupby(["dms_orig","dms_dest"], as_index=False)["pred_tons"]
    .sum().rename(columns={"pred_tons":"tons_2030"})
)
growth_od = base_2024.merge(base_2030, on=["dms_orig","dms_dest"])
growth_od["abs_growth"] = growth_od["tons_2030"] - growth_od["tons_2024"]
growth_od["pct_growth"] = growth_od["abs_growth"] / growth_od["tons_2024"].clip(0.1) * 100

top20 = growth_od.nlargest(20, "abs_growth")
print(top20[["dms_orig","dms_dest","tons_2024","tons_2030","abs_growth","pct_growth"]]
      .round(1).to_string(index=False))

print("\n완료.")
