#!/usr/bin/env python3
"""
모듈 1 — Residual Boosting 수요 예측
  Stage 1: 중력 모델 (log-linear OLS)
  Stage 2: XGBoost → 잔차 학습
  출력   : data/processed/predictions.parquet
           data/processed/shap_values.parquet

실행:
  uv run scripts/train_module1.py
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import statsmodels.formula.api as smf
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

PROC = Path("data/processed")

GRAVITY_FEATS = ["gdp_orig", "gdp_dest", "dist_km"]
XGB_FEATS = [
    "gdp_orig", "gdp_dest", "dist_km",
    "pop_orig", "pop_dest", "pop_growth_dest",
    "ipi_annual", "ipi_growth",
    "ecom_share_pct", "ecom_sctg_score",
    "division_orig", "division_dest",
    "sctg2",
]

# ---------------------------------------------------------------------------
# 1. 데이터 로드 & 전처리
# ---------------------------------------------------------------------------
print("데이터 로드 중 ...")
feat = pd.read_parquet(PROC / "features.parquet")

# pop_growth_dest: 2017(기준연도) NaN → 0
feat["pop_growth_dest"] = feat["pop_growth_dest"].fillna(0)
feat["ipi_growth"]      = feat["ipi_growth"].fillna(0)

# division을 정수로
feat["division_orig"] = feat["division_orig"].astype(float)
feat["division_dest"] = feat["division_dest"].astype(float)

# tons==0 제외 (log 변환 불가)
feat = feat[feat["tons"] > 0].copy()

train = feat[feat["split"] == "train"].copy()
val   = feat[feat["split"] == "val"].copy()
test  = feat[feat["split"] == "test"].copy()

print(f"  train {len(train):,} | val {len(val):,} | test {len(test):,}")

# ---------------------------------------------------------------------------
# 2. Stage 1 — 중력 모델 (log-linear OLS)
# ---------------------------------------------------------------------------
print("\n[Stage 1] 중력 모델 학습 ...")

formula = (
    "np.log1p(tons) ~ "
    "np.log1p(gdp_orig) + np.log1p(gdp_dest) + np.log1p(dist_km)"
)
gravity = smf.ols(formula, data=train).fit()
print(gravity.summary().tables[1])

def gravity_predict(df):
    return gravity.predict(df)

train["grav_pred"]    = gravity_predict(train)
val["grav_pred"]      = gravity_predict(val)
test["grav_pred"]     = gravity_predict(test)

# 잔차 (log space)
train["residual"] = np.log1p(train["tons"]) - train["grav_pred"]
val["residual"]   = np.log1p(val["tons"])   - val["grav_pred"]
test["residual"]  = np.log1p(test["tons"])  - test["grav_pred"]

# 중력 모델 단독 성능
def eval_metrics(true_tons, log_pred, label):
    pred_tons = np.expm1(log_pred)
    # WMAPE: 톤 가중 평균 절대 오차율 (극소값 아웃라이어 영향 제거)
    wmape = np.sum(np.abs(true_tons - pred_tons)) / np.sum(true_tons) * 100
    rmse  = np.sqrt(mean_squared_error(np.log1p(true_tons), log_pred))  # log-RMSE
    print(f"  {label:20s}  WMAPE={wmape:6.2f}%  log-RMSE={rmse:.4f}")
    return wmape, rmse

print("\n중력 모델 성능:")
eval_metrics(train["tons"], train["grav_pred"], "train")
eval_metrics(val["tons"],   val["grav_pred"],   "val  (gravity only)")
eval_metrics(test["tons"],  test["grav_pred"],  "test (gravity only)")

# ---------------------------------------------------------------------------
# 3. Stage 2 — XGBoost 잔차 학습
# ---------------------------------------------------------------------------
print("\n[Stage 2] XGBoost 잔차 모델 학습 ...")

X_train = train[XGB_FEATS]
X_val   = val[XGB_FEATS]
X_test  = test[XGB_FEATS]

xgb = XGBRegressor(
    n_estimators=800,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=10,
    reg_alpha=0.1,
    reg_lambda=1.0,
    tree_method="hist",
    device="cuda",          # GPU 가속 (CUDA 13.1)
    random_state=42,
    eval_metric="rmse",
    early_stopping_rounds=30,
    verbosity=0,
)

xgb.fit(
    X_train, train["residual"],
    eval_set=[(X_val, val["residual"])],
    verbose=50,
)

train["resid_pred"] = xgb.predict(X_train)
val["resid_pred"]   = xgb.predict(X_val)
test["resid_pred"]  = xgb.predict(X_test)

# ---------------------------------------------------------------------------
# 4. 최종 예측: 중력 + 잔차
# ---------------------------------------------------------------------------
for df in [train, val, test]:
    df["final_log_pred"] = df["grav_pred"] + df["resid_pred"]
    df["pred_tons"]      = np.expm1(df["final_log_pred"])

print("\nResidual Boosting 최종 성능:")
eval_metrics(train["tons"], train["final_log_pred"], "train")
grav_val,  _ = eval_metrics(val["tons"],  val["grav_pred"],        "val  (gravity only)")
boost_val, _ = eval_metrics(val["tons"],  val["final_log_pred"],   "val  (boosted)")
eval_metrics(test["tons"],  test["final_log_pred"],  "test (boosted)")
print(f"\n  → val WMAPE 개선: {grav_val:.2f}% → {boost_val:.2f}% "
      f"({grav_val - boost_val:+.2f}%p)")

# ---------------------------------------------------------------------------
# 5. SHAP 분석 (잔차 모델)
# ---------------------------------------------------------------------------
print("\nSHAP 분석 중 ...")
explainer  = shap.TreeExplainer(xgb)
shap_vals  = explainer.shap_values(X_val)
shap_df    = pd.DataFrame(shap_vals, columns=XGB_FEATS)

shap_importance = shap_df.abs().mean().sort_values(ascending=False)
print("\n잔차 모델 Feature Importance (SHAP mean |value|):")
print(shap_importance.round(4).to_string())

# SHAP 저장
shap_df.columns = [f"shap_{c}" for c in shap_df.columns]
shap_out = pd.concat([
    val[["dms_orig","dms_dest","sctg2","year"]].reset_index(drop=True),
    shap_df.reset_index(drop=True)
], axis=1)
shap_out.to_parquet(PROC / "shap_values.parquet", index=False)
print(f"\n저장: {PROC / 'shap_values.parquet'}")

# ---------------------------------------------------------------------------
# 6. 예측값 저장
# ---------------------------------------------------------------------------
keep_cols = [
    "dms_orig","dms_dest","sctg2","year","split",
    "tons","pred_tons","grav_pred","resid_pred","final_log_pred",
]
preds = pd.concat([train[keep_cols], val[keep_cols], test[keep_cols]])
preds.to_parquet(PROC / "predictions.parquet", index=False)
print(f"저장: {PROC / 'predictions.parquet'}")
print("\n완료.")
