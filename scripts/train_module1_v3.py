#!/usr/bin/env python3
"""
모듈 1 v3 — time-aware OD 히스토리 적용
  v2 대비 변경점:
    OD 히스토리(od_mean/std/max/trend)를 train 5년 전체 통계가 아니라
    각 행의 year 미만 데이터로만 계산 (expanding, shift). leakage 제거.

실행:
  uv run scripts/train_module1_v3.py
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
FLOW_PCTILE = 0.90
N_TRIALS    = 40
N_EST       = 8000
ES_ROUNDS   = 50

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
    "od_mean", "od_std", "od_max", "od_trend",
]
HIST_COLS = ["od_mean", "od_std", "od_max", "od_trend"]
KEYS = ["dms_orig", "dms_dest", "sctg2"]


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

# train/val/test만 사용 (forecast는 별도)
feat = feat[feat["split"].isin(["train", "val", "test"])].copy()


# ---------------------------------------------------------------------------
# 2. OD 히스토리 — time-aware (각 행은 year 미만 과거만 본다)
# ---------------------------------------------------------------------------
print("\nOD 히스토리(time-aware expanding) 생성 중 ...")

feat = feat.sort_values(KEYS + ["year"]).reset_index(drop=True)

# shift + expanding: i번째 행은 자기 자신을 제외한 과거값들의 통계
def shifted_expanding(s, fn):
    return getattr(s.shift().expanding(), fn)()

feat["od_mean"] = feat.groupby(KEYS, sort=False)["tons"].transform(
    lambda s: s.shift().expanding().mean()
)
feat["od_std"] = feat.groupby(KEYS, sort=False)["tons"].transform(
    lambda s: s.shift().expanding().std()
)
feat["od_max"] = feat.groupby(KEYS, sort=False)["tons"].transform(
    lambda s: s.shift().expanding().max()
)

# trend: 각 행에서 직전까지의 tons에 대한 회귀 기울기
def expanding_slope(s: pd.Series) -> pd.Series:
    vals = s.values
    n = len(vals)
    out = np.full(n, np.nan)
    for i in range(3, n + 1):
        past = vals[: i - 1]                 # 자기 자신 제외
        if len(past) < 3:
            continue
        x = np.arange(len(past), dtype=float)
        if x.std() > 0:
            out[i - 1] = np.polyfit(x, past, 1)[0]
    return pd.Series(out, index=s.index)

feat["od_trend"] = feat.groupby(KEYS, sort=False)["tons"].transform(expanding_slope)

# 첫 해(과거 없음)는 0 — v2와 동일한 처리
feat[HIST_COLS] = feat[HIST_COLS].fillna(0)

# split별 진단 — 히스토리 가용성
print("  split별 od_mean 분포 (0 = 과거 없음):")
for split in ["train", "val", "test"]:
    sub = feat[feat["split"] == split]
    pct_zero = (sub["od_mean"] == 0).mean() * 100
    print(f"    {split:5s}  rows={len(sub):>7,}  od_mean==0: {pct_zero:5.1f}%")

train = feat[feat["split"] == "train"].copy()
val   = feat[feat["split"] == "val"].copy()
test  = feat[feat["split"] == "test"].copy()


# ---------------------------------------------------------------------------
# 3. Flow-tier 분리 — train 평균 톤수 90th percentile 기준 (v2와 동일)
# ---------------------------------------------------------------------------
od_avg = (
    train.groupby(KEYS)["tons"]
    .mean().reset_index().rename(columns={"tons": "avg_tons"})
)
threshold = od_avg["avg_tons"].quantile(FLOW_PCTILE)
active_keys = (
    od_avg[od_avg["avg_tons"] >= threshold][KEYS]
    .assign(flow_tier="active")
)
print(f"\n  Flow-tier 기준 (훈련 {FLOW_PCTILE*100:.0f}th pct): {threshold:.2f} 천톤")

new_dfs = []
for df in [train, val, test]:
    df = df.drop(columns=["flow_tier"], errors="ignore")
    df = df.merge(active_keys, on=KEYS, how="left")
    df["flow_tier"] = df["flow_tier"].fillna("sparse")
    new_dfs.append(df)
train, val, test = new_dfs

for tier, grp in train.groupby("flow_tier"):
    share = grp["tons"].sum() / train["tons"].sum() * 100
    print(f"    {tier:8s}  {len(grp):>7,} rows  tons_share={share:.1f}%")


# ---------------------------------------------------------------------------
# 4. Optuna 목적 함수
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
    return m.best_score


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

    for src, tgt in [(tr, train), (va, val), (te, test)]:
        tgt.loc[src.index, "pred_tons"] = src["pred_tons"].values

    if tier == "active":
        print("    SHAP 계산 중 ...")
        explainer = shap.TreeExplainer(xgb_final)
        sv = explainer.shap_values(X_va)
        shap_mean = np.abs(sv).mean(axis=0)
        shap_records.append({"tier": tier, **dict(zip(XGB_FEATS, shap_mean))})


# ---------------------------------------------------------------------------
# 6. 최종 성능
# ---------------------------------------------------------------------------
print("\n=== 최종 성능 (v3: time-aware OD history) ===")
print(f"{'':25s}  {'WMAPE':>8s}  {'log-RMSE':>10s}")
for df, label in [(train,"train"), (val,"val"), (test,"test")]:
    mask = df["pred_tons"].notna()
    w = wmape(df.loc[mask,"tons"], df.loc[mask,"pred_tons"])
    r = log_rmse(df.loc[mask,"tons"], df.loc[mask,"pred_tons"])
    print(f"  {label:25s}  {w:8.2f}%  {r:10.4f}")

# Flow-tier별 val
print("\n=== Flow-tier별 val 성능 ===")
for tier in ["active", "sparse"]:
    sub = val[val["flow_tier"] == tier]
    w = wmape(sub["tons"], sub["pred_tons"])
    r = log_rmse(sub["tons"], sub["pred_tons"])
    share = sub["tons"].sum() / val["tons"].sum() * 100
    print(f"  {tier:8s}  WMAPE={w:6.2f}%  log-RMSE={r:.4f}  tons_share={share:.1f}%")

print("\n버전 비교 (val WMAPE):")
val_w = wmape(val.loc[val['pred_tons'].notna(),'tons'],
              val.loc[val['pred_tons'].notna(),'pred_tons'])
print(f"  v1 (OLS+단일XGB)             → 84.90%")
print(f"  v2 (OD history leakage有)    → 10.36%")
print(f"  v3 (time-aware expanding)    → {val_w:.2f}%")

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
preds.to_parquet(PROC / "predictions_v3.parquet", index=False)
print(f"\n저장: {PROC / 'predictions_v3.parquet'}")
print("완료.")
