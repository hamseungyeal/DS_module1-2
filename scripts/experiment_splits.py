#!/usr/bin/env python3
"""
분리 전략 비교 실험
  A. 베이스라인: 분리 없음 (단일 모델)
  B. Flow-tier:  active (상위 10%) / sparse (하위 90%) 분리
  C. Distance:   short-haul (< 800 km) / long-haul (≥ 800 km) 분리

모두 동일 하이퍼파라미터 사용 (공정 비교)
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
PROC = Path("data/processed")

XGB_PARAMS = dict(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=10,
    reg_alpha=0.1,
    reg_lambda=1.0,
    tree_method="hist",
    device="cuda",
    early_stopping_rounds=30,
    random_state=42,
    verbosity=0,
)

XGB_FEATS = [
    "gdp_orig", "gdp_dest", "dist_km",
    "pop_orig", "pop_dest", "pop_growth_dest",
    "ipi_annual", "ipi_growth",
    "ecom_share_pct", "ecom_sctg_score",
    "division_orig", "division_dest",
    "sctg2", "year",
]

GRAVITY_FORMULA = (
    "np.log1p(tons) ~ "
    "np.log1p(gdp_orig) + np.log1p(gdp_dest) + np.log1p(dist_km) + "
    "C(sctg2) + C(division_orig) + C(division_dest)"
)


# ---------------------------------------------------------------------------
def wmape(true, pred):
    return np.sum(np.abs(true - pred)) / np.sum(true) * 100

def log_rmse(true, pred):
    return np.sqrt(mean_squared_error(np.log1p(true),
                                      np.log1p(np.clip(pred, 0, None))))

def train_one_group(tr, va, te, label=""):
    """단일 그룹에 대해 중력 모델 + XGBoost 잔차 학습 후 예측 반환"""
    if len(tr) < 100:
        # 데이터 너무 적으면 gravity만
        grav = smf.ols("np.log1p(tons) ~ np.log1p(gdp_orig) + "
                       "np.log1p(gdp_dest) + np.log1p(dist_km)", data=tr).fit()
        for df in [tr, va, te]:
            df["pred"] = np.expm1(grav.predict(df))
        return

    grav = smf.ols(GRAVITY_FORMULA, data=tr).fit()
    for df in [tr, va, te]:
        df["grav_pred"] = grav.predict(df)
        df["residual"]  = np.log1p(df["tons"]) - df["grav_pred"]

    xgb = XGBRegressor(**XGB_PARAMS)
    xgb.fit(
        tr[XGB_FEATS], tr["residual"],
        eval_set=[(va[XGB_FEATS], va["residual"])],
        verbose=False,
    )
    for df in [tr, va, te]:
        df["pred"] = np.expm1(df["grav_pred"] + xgb.predict(df[XGB_FEATS]))


def run_experiment(name, train, val, test, split_col):
    """split_col 기준으로 그룹 분리 후 각각 학습, 전체 성능 집계"""
    print(f"\n{'='*55}")
    print(f"  실험: {name}")
    print(f"{'='*55}")

    groups = sorted(train[split_col].unique())
    all_va, all_te = [], []

    for g in groups:
        tr_g = train[train[split_col] == g].copy()
        va_g = val[val[split_col]     == g].copy()
        te_g = test[test[split_col]   == g].copy()

        n_tr = len(tr_g)
        train_one_group(tr_g, va_g, te_g, label=f"{name}|{g}")

        val_wmape = wmape(va_g["tons"], va_g["pred"])
        val_lrmse = log_rmse(va_g["tons"], va_g["pred"])
        tons_share = va_g["tons"].sum() / val["tons"].sum() * 100
        print(f"  [{g}]  n_train={n_tr:>7,}  val WMAPE={val_wmape:6.2f}%  "
              f"log-RMSE={val_lrmse:.4f}  tons_share={tons_share:.1f}%")

        all_va.append(va_g)
        all_te.append(te_g)

    va_all = pd.concat(all_va)
    te_all = pd.concat(all_te)
    print(f"  {'[전체]':30s}  val WMAPE={wmape(va_all['tons'], va_all['pred']):6.2f}%  "
          f"log-RMSE={log_rmse(va_all['tons'], va_all['pred']):.4f}")
    return wmape(va_all["tons"], va_all["pred"])


# ---------------------------------------------------------------------------
# 데이터 로드
# ---------------------------------------------------------------------------
print("데이터 로드 중 ...")
feat = pd.read_parquet(PROC / "features.parquet")
feat["pop_growth_dest"] = feat["pop_growth_dest"].fillna(0)
feat["ipi_growth"]      = feat["ipi_growth"].fillna(0)
feat["division_orig"]   = feat["division_orig"].astype(float)
feat["division_dest"]   = feat["division_dest"].astype(float)
feat = feat[feat["tons"] > 0].copy()

train = feat[feat["split"] == "train"].copy()
val   = feat[feat["split"] == "val"].copy()
test  = feat[feat["split"] == "test"].copy()
print(f"  train {len(train):,} | val {len(val):,} | test {len(test):,}")


# ---------------------------------------------------------------------------
# A. 베이스라인: 분리 없음
# ---------------------------------------------------------------------------
train["group"] = "all"
val["group"]   = "all"
test["group"]  = "all"
score_A = run_experiment("A. 베이스라인 (분리 없음)", train, val, test, "group")


# ---------------------------------------------------------------------------
# B. Flow-tier split
#    기준: 훈련 데이터 내 OD-sctg2 쌍의 평균 tons 90th percentile
# ---------------------------------------------------------------------------
od_avg = (train.groupby(["dms_orig","dms_dest","sctg2"])["tons"]
          .mean().reset_index().rename(columns={"tons":"avg_tons"}))
threshold = od_avg["avg_tons"].quantile(0.90)
print(f"\nFlow-tier 기준 (훈련 90th pct): {threshold:.2f} 천톤")

active_pairs = od_avg[od_avg["avg_tons"] >= threshold][["dms_orig","dms_dest","sctg2"]]
active_pairs["flow_tier"] = "active"

for df in [train, val, test]:
    df.drop(columns=["flow_tier"], errors="ignore", inplace=True)
    df = df.merge(active_pairs, on=["dms_orig","dms_dest","sctg2"], how="left")
    df["flow_tier"] = df["flow_tier"].fillna("sparse")

# merge 결과 다시 적용 (inplace merge 안 되므로)
def add_flow_tier(df):
    df = df.drop(columns=["flow_tier"], errors="ignore")
    df = df.merge(active_pairs, on=["dms_orig","dms_dest","sctg2"], how="left")
    df["flow_tier"] = df["flow_tier"].fillna("sparse")
    return df

train = add_flow_tier(train)
val   = add_flow_tier(val)
test  = add_flow_tier(test)

print("Flow-tier 분포 (train):")
print(train.groupby("flow_tier").agg(
    rows=("tons","count"), total_tons=("tons","sum")
).assign(tons_share=lambda x: x["total_tons"]/x["total_tons"].sum()*100).round(1))

score_B = run_experiment("B. Flow-tier (active/sparse)", train, val, test, "flow_tier")


# ---------------------------------------------------------------------------
# C. Distance split
#    short-haul < 800 km / long-haul >= 800 km
# ---------------------------------------------------------------------------
DIST_THRESHOLD = 800
for df in [train, val, test]:
    df["dist_tier"] = np.where(df["dist_km"] < DIST_THRESHOLD, "short", "long")

print(f"\nDistance-tier 기준: {DIST_THRESHOLD} km")
print("Distance-tier 분포 (train):")
print(train.groupby("dist_tier").agg(
    rows=("tons","count"), total_tons=("tons","sum")
).assign(tons_share=lambda x: x["total_tons"]/x["total_tons"].sum()*100).round(1))

score_C = run_experiment("C. Distance-tier (short/long)", train, val, test, "dist_tier")


# ---------------------------------------------------------------------------
# D. Flow-tier × Distance 조합 (4개 그룹)
# ---------------------------------------------------------------------------
for df in [train, val, test]:
    df["combined_tier"] = df["flow_tier"] + "_" + df["dist_tier"]

print("\nCombined-tier 분포 (train):")
print(train.groupby("combined_tier").agg(
    rows=("tons","count"), total_tons=("tons","sum")
).assign(tons_share=lambda x: x["total_tons"]/x["total_tons"].sum()*100).round(1))

score_D = run_experiment("D. Flow×Distance (4그룹)", train, val, test, "combined_tier")


# ---------------------------------------------------------------------------
# E. Flow-tier + OD 히스토리 피처
#    훈련 기간(2017-2021) OD-sctg2 평균·표준편차·추세를 피처로 추가
# ---------------------------------------------------------------------------
print("\nOD 히스토리 피처 생성 중 ...")

# 훈련 데이터에서 OD-sctg2 통계 계산 (leakage 없음)
od_stats = (train.groupby(["dms_orig","dms_dest","sctg2"])["tons"]
            .agg(od_mean="mean", od_std="std", od_max="max")
            .reset_index())

# 추세: OLS slope per OD-sctg2 (year에 대한 tons 회귀계수)
def compute_trend(g):
    if len(g) < 3:
        return 0.0
    x = g["year"] - g["year"].mean()
    y = g["tons"]
    return float(np.polyfit(x, y, 1)[0]) if x.std() > 0 else 0.0

od_trend = (train.groupby(["dms_orig","dms_dest","sctg2"])
            .apply(compute_trend, include_groups=False)
            .reset_index().rename(columns={0: "od_trend"}))

od_hist = od_stats.merge(od_trend, on=["dms_orig","dms_dest","sctg2"])
od_hist["od_std"] = od_hist["od_std"].fillna(0)

for df in [train, val, test]:
    df.drop(columns=["od_mean","od_std","od_max","od_trend"], errors="ignore", inplace=True)
df_list = []
for df in [train, val, test]:
    df = df.merge(od_hist, on=["dms_orig","dms_dest","sctg2"], how="left")
    df[["od_mean","od_std","od_max","od_trend"]] = \
        df[["od_mean","od_std","od_max","od_trend"]].fillna(0)
    df_list.append(df)
train, val, test = df_list

XGB_FEATS_EXT = XGB_FEATS + ["od_mean","od_std","od_max","od_trend"]

# run_experiment_ext: OD 히스토리 피처 포함 버전
def run_experiment_ext(name, train, val, test, split_col, extra_feats):
    print(f"\n{'='*55}")
    print(f"  실험: {name}")
    print(f"{'='*55}")
    groups   = sorted(train[split_col].unique())
    all_va   = []

    for g in groups:
        tr_g = train[train[split_col] == g].copy()
        va_g = val[val[split_col]     == g].copy()
        te_g = test[test[split_col]   == g].copy()

        if len(tr_g) < 100:
            grav = smf.ols("np.log1p(tons) ~ np.log1p(gdp_orig) + "
                           "np.log1p(gdp_dest) + np.log1p(dist_km)", data=tr_g).fit()
            for df in [va_g]:
                df["pred"] = np.expm1(grav.predict(df))
        else:
            grav = smf.ols(GRAVITY_FORMULA, data=tr_g).fit()
            for df in [tr_g, va_g, te_g]:
                df["grav_pred"] = grav.predict(df)
                df["residual"]  = np.log1p(df["tons"]) - df["grav_pred"]

            xgb = XGBRegressor(**XGB_PARAMS)
            xgb.fit(tr_g[extra_feats], tr_g["residual"],
                    eval_set=[(va_g[extra_feats], va_g["residual"])],
                    verbose=False)
            for df in [va_g]:
                df["pred"] = np.expm1(df["grav_pred"] + xgb.predict(df[extra_feats]))

        v = wmape(va_g["tons"], va_g["pred"])
        r = log_rmse(va_g["tons"], va_g["pred"])
        s = va_g["tons"].sum() / val["tons"].sum() * 100
        print(f"  [{g}]  n_train={len(tr_g):>7,}  val WMAPE={v:6.2f}%  "
              f"log-RMSE={r:.4f}  tons_share={s:.1f}%")
        all_va.append(va_g)

    va_all = pd.concat(all_va)
    total_w = wmape(va_all["tons"], va_all["pred"])
    total_r = log_rmse(va_all["tons"], va_all["pred"])
    print(f"  {'[전체]':30s}  val WMAPE={total_w:6.2f}%  log-RMSE={total_r:.4f}")
    return total_w

score_E = run_experiment_ext(
    "E. Flow-tier + OD 히스토리 피처",
    train, val, test, "flow_tier", XGB_FEATS_EXT
)


# ---------------------------------------------------------------------------
# F. Flow×Distance (4그룹) + OD 히스토리 피처
# ---------------------------------------------------------------------------
score_F = run_experiment_ext(
    "F. Flow×Distance + OD 히스토리 (4그룹)",
    train, val, test, "combined_tier", XGB_FEATS_EXT
)


# ---------------------------------------------------------------------------
# 결과 요약
# ---------------------------------------------------------------------------
print(f"\n{'='*55}")
print("  최종 비교 (val WMAPE)")
print(f"{'='*55}")
scores = [
    ("A. 베이스라인",                  score_A),
    ("B. Flow-tier",                   score_B),
    ("C. Distance-tier",               score_C),
    ("D. Flow×Distance (4그룹)",       score_D),
    ("E. Flow-tier + OD 히스토리",     score_E),
    ("F. Flow×Dist + OD 히스토리",     score_F),
]
for label, s in scores:
    delta = score_A - s
    bar   = "▓" * int(abs(delta) / 2)
    print(f"  {label:30s}  {s:6.2f}%  ({delta:+.2f}%p) {bar}")
best = min(scores, key=lambda x: x[1])
print(f"\n  → 최적: {best[0]}  ({best[1]:.2f}%)")
