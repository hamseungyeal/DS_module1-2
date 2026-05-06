#!/usr/bin/env python3
"""
모듈 1 v2 — 최종
  구조: Flow-tier 분리 + OD 히스토리 피처 + Optuna + XGB(CUDA)/LGB(CPU) 앙상블
  수렴: n_estimators=3000 고정, early_stopping이 최적 라운드 자동 결정

실행:
  uv run scripts/train_module1_v2.py
"""

import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import shap
import statsmodels.formula.api as smf
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

PROC       = Path("data/processed")
FLOW_PCTILE = 0.90          # active 기준: 훈련 tons 상위 10%
DIST_THRESH = 800           # km (사용 안 함 — 실험 F와 동일 성능이므로 단순하게)
N_TRIALS    = 40            # Optuna 시도 수 / (그룹 × 모델)
N_EST       = 8000          # 충분히 크게 — early stopping이 실제 라운드 결정
ES_ROUNDS   = 50            # early stopping patience

GRAVITY_FORMULA = (
    "np.log1p(tons) ~ "
    "np.log1p(gdp_orig) + np.log1p(gdp_dest) + np.log1p(dist_km) + "
    "C(sctg2) + C(division_orig) + C(division_dest)"
)
XGB_FEATS = [
    "gdp_orig", "gdp_dest", "dist_km",
    "pop_orig", "pop_dest", "pop_growth_dest",
    "ipi_annual", "ipi_growth",
    "ecom_share_pct", "ecom_sctg_score",
    "division_orig", "division_dest",
    "sctg2", "year",
    "od_mean", "od_std", "od_max", "od_trend",   # OD 히스토리
]


def wmape(t, p):
    return np.sum(np.abs(t - p)) / np.sum(t) * 100

def log_rmse(t, p):
    return np.sqrt(mean_squared_error(
        np.log1p(t), np.log1p(np.clip(p, 0, None))
    ))


# ---------------------------------------------------------------------------
# 1. 데이터 로드 & 전처리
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
# 2. OD 히스토리 피처 (훈련 데이터만 사용 — 리키지 없음)
# ---------------------------------------------------------------------------
print("\nOD 히스토리 피처 생성 중 ...")

od_stats = (
    train.groupby(["dms_orig", "dms_dest", "sctg2"])["tons"]
    .agg(od_mean="mean", od_std="std", od_max="max")
    .reset_index()
)
od_stats["od_std"] = od_stats["od_std"].fillna(0)

def compute_trend(g):
    if len(g) < 3:
        return 0.0
    x = g["year"] - g["year"].mean()
    return float(np.polyfit(x, g["tons"], 1)[0]) if x.std() > 0 else 0.0

od_trend = (
    train.groupby(["dms_orig", "dms_dest", "sctg2"])
    .apply(compute_trend, include_groups=False)
    .reset_index().rename(columns={0: "od_trend"})
)
od_hist = od_stats.merge(od_trend, on=["dms_orig", "dms_dest", "sctg2"])

new_dfs = []
for df in [train, val, test]:
    df = df.merge(od_hist, on=["dms_orig", "dms_dest", "sctg2"], how="left")
    df[["od_mean", "od_std", "od_max", "od_trend"]] = \
        df[["od_mean", "od_std", "od_max", "od_trend"]].fillna(0)
    new_dfs.append(df)
train, val, test = new_dfs


# ---------------------------------------------------------------------------
# 3. Flow-tier 분리
# ---------------------------------------------------------------------------
od_avg = (
    train.groupby(["dms_orig", "dms_dest", "sctg2"])["tons"]
    .mean().reset_index().rename(columns={"tons": "avg_tons"})
)
threshold = od_avg["avg_tons"].quantile(FLOW_PCTILE)
active_keys = (
    od_avg[od_avg["avg_tons"] >= threshold][["dms_orig", "dms_dest", "sctg2"]]
    .assign(flow_tier="active")
)
print(f"  Flow-tier 기준 (훈련 {FLOW_PCTILE*100:.0f}th pct): {threshold:.2f} 천톤")

new_dfs = []
for df in [train, val, test]:
    df = df.drop(columns=["flow_tier"], errors="ignore")
    df = df.merge(active_keys, on=["dms_orig", "dms_dest", "sctg2"], how="left")
    df["flow_tier"] = df["flow_tier"].fillna("sparse")
    new_dfs.append(df)
train, val, test = new_dfs

for tier, grp in train.groupby("flow_tier"):
    share = grp["tons"].sum() / train["tons"].sum() * 100
    print(f"    {tier:8s}  {len(grp):>7,} rows  tons_share={share:.1f}%")


# ---------------------------------------------------------------------------
# 4. Optuna 목적 함수
#    n_estimators=3000 고정 → early stopping이 실제 라운드를 결정
# ---------------------------------------------------------------------------
def xgb_objective(trial, X_tr, y_tr, X_va, y_va):
    params = dict(
        max_depth        = trial.suggest_int("max_depth", 4, 9),
        learning_rate    = trial.suggest_float("lr", 0.005, 0.1, log=True),
        subsample        = trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree = trial.suggest_float("colsample_bytree", 0.5, 1.0),
        min_child_weight = trial.suggest_int("min_child_weight", 5, 50),
        reg_alpha        = trial.suggest_float("reg_alpha", 0.0, 1.0),
        reg_lambda       = trial.suggest_float("reg_lambda", 0.5, 3.0),
        gamma            = trial.suggest_float("gamma", 0.0, 0.5),
    )
    m = XGBRegressor(
        n_estimators=N_EST, **params,
        tree_method="hist", device="cuda",
        early_stopping_rounds=ES_ROUNDS,
        eval_metric="rmse", random_state=42, verbosity=0,
    )
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return m.best_score   # best val RMSE (early stopping 기준)


def lgb_objective(trial, X_tr, y_tr, X_va, y_va):
    params = dict(
        max_depth        = trial.suggest_int("max_depth", 4, 9),
        learning_rate    = trial.suggest_float("lr", 0.005, 0.1, log=True),
        subsample        = trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree = trial.suggest_float("colsample_bytree", 0.5, 1.0),
        min_child_samples= trial.suggest_int("min_child_samples", 10, 50),
        reg_alpha        = trial.suggest_float("reg_alpha", 0.0, 1.0),
        reg_lambda       = trial.suggest_float("reg_lambda", 0.5, 3.0),
        num_leaves       = trial.suggest_int("num_leaves", 31, 255),
    )
    m = lgb.LGBMRegressor(
        n_estimators=N_EST, **params,
        device="cpu", n_jobs=-1, random_state=42, verbosity=-1,
    )
    m.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False),
                   lgb.log_evaluation(-1)],
    )
    val_pred = m.predict(X_va)
    return float(np.sqrt(mean_squared_error(y_va, val_pred)))


# ---------------------------------------------------------------------------
# 5. 그룹별 학습
# ---------------------------------------------------------------------------
print("\n[Stage 1+2] 그룹별 중력 모델 + Optuna 앙상블 학습 ...")

for df in [train, val, test]:
    df["pred_tons"] = np.nan

shap_records = []

for tier in ["active", "sparse"]:
    tr = train[train["flow_tier"] == tier].copy()
    va = val[val["flow_tier"]     == tier].copy()
    te = test[test["flow_tier"]   == tier].copy()
    print(f"\n  [{tier}]  train={len(tr):,}  val={len(va):,}")

    # Stage 1: 중력 모델
    grav = smf.ols(GRAVITY_FORMULA, data=tr).fit()
    for df in [tr, va, te]:
        df["grav_pred"] = grav.predict(df)
        df["residual"]  = np.log1p(df["tons"]) - df["grav_pred"]

    grav_wmape = wmape(va["tons"], np.expm1(va["grav_pred"]))
    print(f"    중력 모델 val WMAPE: {grav_wmape:.2f}%")

    X_tr = tr[XGB_FEATS].values
    X_va = va[XGB_FEATS].values
    X_te = te[XGB_FEATS].values
    y_tr = tr["residual"].values
    y_va = va["residual"].values

    # Stage 2a: XGBoost Optuna
    print(f"    XGB Optuna ({N_TRIALS} trials) ...", end=" ", flush=True)
    study_xgb = optuna.create_study(direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=42))
    study_xgb.optimize(
        lambda t: xgb_objective(t, X_tr, y_tr, X_va, y_va),
        n_trials=N_TRIALS, show_progress_bar=False,
    )
    best_xgb_p = {k: v for k, v in study_xgb.best_params.items() if k != "lr"}
    best_xgb_p["learning_rate"] = study_xgb.best_params["lr"]
    xgb_final = XGBRegressor(
        n_estimators=N_EST, **best_xgb_p,
        tree_method="hist", device="cuda",
        early_stopping_rounds=ES_ROUNDS,
        eval_metric="rmse", random_state=42, verbosity=0,
    )
    xgb_final.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    print(f"best_iter={xgb_final.best_iteration}  val_rmse={study_xgb.best_value:.4f}")

    # Stage 2b: LightGBM Optuna
    print(f"    LGB Optuna ({N_TRIALS} trials) ...", end=" ", flush=True)
    study_lgb = optuna.create_study(direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=42))
    study_lgb.optimize(
        lambda t: lgb_objective(t, X_tr, y_tr, X_va, y_va),
        n_trials=N_TRIALS, show_progress_bar=False,
    )
    best_lgb_p = {k: v for k, v in study_lgb.best_params.items() if k != "lr"}
    best_lgb_p["learning_rate"] = study_lgb.best_params["lr"]
    lgb_final = lgb.LGBMRegressor(
        n_estimators=N_EST, **best_lgb_p,
        device="cpu", n_jobs=-1, random_state=42, verbosity=-1,
    )
    lgb_final.fit(
        X_tr, y_tr, eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False),
                   lgb.log_evaluation(-1)],
    )
    print(f"best_iter={lgb_final.best_iteration_}  val_rmse={study_lgb.best_value:.4f}")

    # 앙상블 예측
    for df, X in [(tr, X_tr), (va, X_va), (te, X_te)]:
        resid_pred = 0.5 * xgb_final.predict(X) + 0.5 * lgb_final.predict(X)
        df["pred_tons"] = np.expm1(df["grav_pred"] + resid_pred)

    tier_wmape = wmape(va["tons"], va["pred_tons"])
    tier_lrmse = log_rmse(va["tons"], va["pred_tons"])
    tons_share  = va["tons"].sum() / val["tons"].sum() * 100
    print(f"    앙상블 val  WMAPE={tier_wmape:.2f}%  log-RMSE={tier_lrmse:.4f}  "
          f"tons_share={tons_share:.1f}%")

    # 결과 반영
    for src, tgt in [(tr, train), (va, val), (te, test)]:
        tgt.loc[src.index, "pred_tons"] = src["pred_tons"].values

    # SHAP (active 그룹만)
    if tier == "active":
        print("    SHAP 계산 중 ...")
        explainer = shap.TreeExplainer(xgb_final)
        sv = explainer.shap_values(X_va)
        shap_mean = np.abs(sv).mean(axis=0)
        shap_records.append({"tier": tier, **dict(zip(XGB_FEATS, shap_mean))})


# ---------------------------------------------------------------------------
# 6. 최종 성능
# ---------------------------------------------------------------------------
print("\n=== 최종 성능 ===")
print(f"{'':25s}  {'WMAPE':>8s}  {'log-RMSE':>10s}")
for df, label in [(train,"train"), (val,"val"), (test,"test")]:
    mask = df["pred_tons"].notna()
    w = wmape(df.loc[mask,"tons"], df.loc[mask,"pred_tons"])
    r = log_rmse(df.loc[mask,"tons"], df.loc[mask,"pred_tons"])
    print(f"  {label:25s}  {w:8.2f}%  {r:10.4f}")

print("\n전 버전 대비:")
print(f"  v1 (OLS+단일XGB)    → val WMAPE  84.90%")
print(f"  v2 (최종)           → val WMAPE  {wmape(val.loc[val['pred_tons'].notna(),'tons'], val.loc[val['pred_tons'].notna(),'pred_tons']):.2f}%")

print("\nSHAP Feature Importance (active 그룹, XGB 기준):")
if shap_records:
    shap_df = pd.DataFrame(shap_records).drop(columns="tier")
    print(shap_df.iloc[0].sort_values(ascending=False).round(4).to_string())


# ---------------------------------------------------------------------------
# 7. 저장
# ---------------------------------------------------------------------------
keep = ["dms_orig","dms_dest","sctg2","year","split",
        "tons","pred_tons","flow_tier"]
preds = pd.concat([train[keep], val[keep], test[keep]])
preds.to_parquet(PROC / "predictions_v2.parquet", index=False)
print(f"\n저장: {PROC / 'predictions_v2.parquet'}")
print("완료.")
