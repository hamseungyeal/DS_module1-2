#!/usr/bin/env python3
"""
모듈 1 v5 — lag/rolling 피처 추가
  v4 대비 변경점:
    OD-품목 시계열에서 직접 lag1/lag2/lag3, rolling3 mean/std,
    yoy_change를 피처로 추가 (모두 shift 기반 → leakage 없음).
    Active의 Stage 1 중력 모델 + 잔차 boosting 유지, Sparse Tweedie 유지.

진단 결과:
    v4 active val에서 tons_lag1 단독 WMAPE 6.26% < 모델 11.02%
    → 모델이 lag1 신호를 못 받아서 발생한 정보 손실. 명시적 피처로 공급.

실행:
  uv run scripts/train_module1_v5.py
"""

import joblib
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
    # 매크로/지리
    "gdp_orig", "gdp_dest", "dist_km",
    "pop_orig", "pop_dest", "pop_growth_dest",
    "ipi_annual", "ipi_growth",
    "ecom_share_pct", "ecom_sctg_score",
    "division_orig", "division_dest",
    "sctg2", "year",
    # OD 히스토리 (expanding)
    "od_mean", "od_std", "od_max", "od_trend",
    # OD lag/rolling (NEW)
    "tons_lag1", "tons_lag2", "tons_lag3",
    "roll3_mean", "roll3_std",
    "yoy_change",
]
HIST_COLS = ["od_mean", "od_std", "od_max", "od_trend"]
LAG_COLS  = ["tons_lag1", "tons_lag2", "tons_lag3",
             "roll3_mean", "roll3_std", "yoy_change"]
KEYS = ["dms_orig", "dms_dest", "sctg2"]


def wmape(t, p):
    return np.sum(np.abs(t - p)) / np.sum(t) * 100

def log_rmse(t, p):
    return np.sqrt(mean_squared_error(
        np.log1p(t), np.log1p(np.clip(p, 0, None))
    ))


# ---------------------------------------------------------------------------
# 1. 데이터 로드
# ---------------------------------------------------------------------------
print("데이터 로드 중 ...")
feat = pd.read_parquet(PROC / "features.parquet")
feat["pop_growth_dest"] = feat["pop_growth_dest"].fillna(0)
feat["ipi_growth"]      = feat["ipi_growth"].fillna(0)
feat["division_orig"]   = feat["division_orig"].astype(float)
feat["division_dest"]   = feat["division_dest"].astype(float)
feat = feat[feat["tons"] > 0].copy()
feat = feat[feat["split"].isin(["train", "val", "test"])].copy()


# ---------------------------------------------------------------------------
# 2. OD 히스토리 + lag/rolling 피처 (모두 shift 기반)
# ---------------------------------------------------------------------------
print("\nOD 피처 생성 중 (expanding + lag + rolling) ...")

feat = feat.sort_values(KEYS + ["year"]).reset_index(drop=True)
g_tons = feat.groupby(KEYS, sort=False)["tons"]

# (a) Expanding stats — v3/v4와 동일
feat["od_mean"] = g_tons.transform(lambda s: s.shift().expanding().mean())
feat["od_std"]  = g_tons.transform(lambda s: s.shift().expanding().std())
feat["od_max"]  = g_tons.transform(lambda s: s.shift().expanding().max())

def expanding_slope(s: pd.Series) -> pd.Series:
    vals = s.values
    n = len(vals)
    out = np.full(n, np.nan)
    for i in range(3, n + 1):
        past = vals[: i - 1]
        if len(past) < 3:
            continue
        x = np.arange(len(past), dtype=float)
        if x.std() > 0:
            out[i - 1] = np.polyfit(x, past, 1)[0]
    return pd.Series(out, index=s.index)

feat["od_trend"] = g_tons.transform(expanding_slope)

# (b) Lag (NEW)
feat["tons_lag1"] = g_tons.shift(1)
feat["tons_lag2"] = g_tons.shift(2)
feat["tons_lag3"] = g_tons.shift(3)

# (c) Rolling (NEW) — 직전 3년 (자기 자신 제외)
feat["roll3_mean"] = g_tons.transform(
    lambda s: s.shift().rolling(3, min_periods=1).mean()
)
feat["roll3_std"]  = g_tons.transform(
    lambda s: s.shift().rolling(3, min_periods=2).std()
)

# (d) YoY 변화율 (NEW) — lag1/lag2 둘 다 있는 행만 정의
feat["yoy_change"] = feat["tons_lag1"] / feat["tons_lag2"] - 1
feat.loc[(feat["tons_lag2"] == 0) | (feat["tons_lag2"].isna()), "yoy_change"] = np.nan

# 결측치 처리: 모두 0으로 (boost는 0/None 패턴 학습 가능)
feat[HIST_COLS] = feat[HIST_COLS].fillna(0)
feat[LAG_COLS]  = feat[LAG_COLS].fillna(0)

# 진단
print("  split별 lag 가용성:")
for split in ["train", "val", "test"]:
    sub = feat[feat["split"] == split]
    lag1_zero = (sub["tons_lag1"] == 0).mean() * 100
    lag2_zero = (sub["tons_lag2"] == 0).mean() * 100
    lag3_zero = (sub["tons_lag3"] == 0).mean() * 100
    print(f"    {split:5s}  n={len(sub):>7,}  "
          f"lag1==0: {lag1_zero:5.1f}%  lag2==0: {lag2_zero:5.1f}%  "
          f"lag3==0: {lag3_zero:5.1f}%")

train = feat[feat["split"] == "train"].copy()
val   = feat[feat["split"] == "val"].copy()
test  = feat[feat["split"] == "test"].copy()


# ---------------------------------------------------------------------------
# 3. Flow-tier 분리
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


# ---------------------------------------------------------------------------
# 4. Optuna 목적 함수 (v4와 동일)
# ---------------------------------------------------------------------------
def xgb_objective_mse(trial, X_tr, y_tr, X_va, y_va):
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

def lgb_objective_mse(trial, X_tr, y_tr, X_va, y_va):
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
        X_tr, y_tr, eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False),
                   lgb.log_evaluation(-1)],
    )
    val_pred = m.predict(X_va)
    return float(np.sqrt(mean_squared_error(y_va, val_pred)))

def xgb_objective_tweedie(trial, X_tr, y_tr_raw, X_va, y_va_raw):
    tw_p = trial.suggest_float("tweedie_p", 1.1, 1.9)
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
        objective="reg:tweedie", tweedie_variance_power=tw_p,
        tree_method="hist", device="cuda",
        early_stopping_rounds=ES_ROUNDS,
        eval_metric=f"tweedie-nloglik@{tw_p:.3f}",
        random_state=42, verbosity=0,
    )
    m.fit(X_tr, y_tr_raw, eval_set=[(X_va, y_va_raw)], verbose=False)
    val_pred = np.clip(m.predict(X_va), 0, None)
    return wmape(y_va_raw, val_pred)

def lgb_objective_tweedie(trial, X_tr, y_tr_raw, X_va, y_va_raw):
    tw_p = trial.suggest_float("tweedie_p", 1.1, 1.9)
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
        objective="tweedie", tweedie_variance_power=tw_p,
        device="cpu", n_jobs=-1, random_state=42, verbosity=-1,
    )
    m.fit(
        X_tr, y_tr_raw, eval_set=[(X_va, y_va_raw)],
        callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False),
                   lgb.log_evaluation(-1)],
    )
    val_pred = np.clip(m.predict(X_va), 0, None)
    return wmape(y_va_raw, val_pred)


# ---------------------------------------------------------------------------
# 5. 그룹별 학습
# ---------------------------------------------------------------------------
print("\n[Stage 1+2] 그룹별 학습 ...")

for df in [train, val, test]:
    df["pred_tons"] = np.nan

shap_records = []

# ---------- ACTIVE: 중력 + 잔차 MSE 앙상블 ----------
tier = "active"
tr = train[train["flow_tier"] == tier].copy()
va = val[val["flow_tier"]     == tier].copy()
te = test[test["flow_tier"]   == tier].copy()
print(f"\n  [{tier}]  train={len(tr):,}  val={len(va):,}")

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

print(f"    XGB Optuna ({N_TRIALS} trials, MSE) ...", end=" ", flush=True)
study_xgb = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
study_xgb.optimize(lambda t: xgb_objective_mse(t, X_tr, y_tr, X_va, y_va),
                   n_trials=N_TRIALS, show_progress_bar=False)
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

print(f"    LGB Optuna ({N_TRIALS} trials, MSE) ...", end=" ", flush=True)
study_lgb = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
study_lgb.optimize(lambda t: lgb_objective_mse(t, X_tr, y_tr, X_va, y_va),
                   n_trials=N_TRIALS, show_progress_bar=False)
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

# active 모델 저장
MODELS = Path("data/models")
MODELS.mkdir(parents=True, exist_ok=True)
joblib.dump(xgb_final,  MODELS / "active_xgb.joblib")
joblib.dump(lgb_final,  MODELS / "active_lgb.joblib")
joblib.dump(grav,       MODELS / "active_gravity.joblib")
od_avg.to_parquet(MODELS / "flow_tier_keys.parquet", index=False)
print(f"    모델 저장: active_xgb / active_lgb / active_gravity")

print("    SHAP 계산 중 ...")
explainer = shap.TreeExplainer(xgb_final)
sv = explainer.shap_values(X_va)
shap_records.append({"tier": tier, **dict(zip(XGB_FEATS, np.abs(sv).mean(axis=0)))})


# ---------- SPARSE: Tweedie 직접 회귀 ----------
tier = "sparse"
tr = train[train["flow_tier"] == tier].copy()
va = val[val["flow_tier"]     == tier].copy()
te = test[test["flow_tier"]   == tier].copy()
print(f"\n  [{tier}]  train={len(tr):,}  val={len(va):,}")

X_tr = tr[XGB_FEATS].values
X_va = va[XGB_FEATS].values
X_te = te[XGB_FEATS].values
y_tr_raw = tr["tons"].values
y_va_raw = va["tons"].values

print(f"    XGB Optuna ({N_TRIALS} trials, Tweedie) ...", end=" ", flush=True)
study_xgb = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
study_xgb.optimize(
    lambda t: xgb_objective_tweedie(t, X_tr, y_tr_raw, X_va, y_va_raw),
    n_trials=N_TRIALS, show_progress_bar=False,
)
best_tw_p_xgb = study_xgb.best_params["tweedie_p"]
best_xgb_p = {k: v for k, v in study_xgb.best_params.items()
              if k not in ("lr", "tweedie_p")}
best_xgb_p["learning_rate"] = study_xgb.best_params["lr"]
xgb_final = XGBRegressor(
    n_estimators=N_EST, **best_xgb_p,
    objective="reg:tweedie", tweedie_variance_power=best_tw_p_xgb,
    tree_method="hist", device="cuda",
    early_stopping_rounds=ES_ROUNDS,
    eval_metric=f"tweedie-nloglik@{best_tw_p_xgb:.3f}",
    random_state=42, verbosity=0,
)
xgb_final.fit(X_tr, y_tr_raw, eval_set=[(X_va, y_va_raw)], verbose=False)
print(f"best_iter={xgb_final.best_iteration}  tw_p={best_tw_p_xgb:.3f}  "
      f"val_wmape={study_xgb.best_value:.2f}%")

print(f"    LGB Optuna ({N_TRIALS} trials, Tweedie) ...", end=" ", flush=True)
study_lgb = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
study_lgb.optimize(
    lambda t: lgb_objective_tweedie(t, X_tr, y_tr_raw, X_va, y_va_raw),
    n_trials=N_TRIALS, show_progress_bar=False,
)
best_tw_p_lgb = study_lgb.best_params["tweedie_p"]
best_lgb_p = {k: v for k, v in study_lgb.best_params.items()
              if k not in ("lr", "tweedie_p")}
best_lgb_p["learning_rate"] = study_lgb.best_params["lr"]
lgb_final = lgb.LGBMRegressor(
    n_estimators=N_EST, **best_lgb_p,
    objective="tweedie", tweedie_variance_power=best_tw_p_lgb,
    device="cpu", n_jobs=-1, random_state=42, verbosity=-1,
)
lgb_final.fit(
    X_tr, y_tr_raw, eval_set=[(X_va, y_va_raw)],
    callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False),
               lgb.log_evaluation(-1)],
)
print(f"best_iter={lgb_final.best_iteration_}  tw_p={best_tw_p_lgb:.3f}  "
      f"val_wmape={study_lgb.best_value:.2f}%")

for df, X in [(tr, X_tr), (va, X_va), (te, X_te)]:
    df["pred_tons"] = np.clip(
        0.5 * xgb_final.predict(X) + 0.5 * lgb_final.predict(X),
        0, None,
    )

tier_wmape = wmape(va["tons"], va["pred_tons"])
tier_lrmse = log_rmse(va["tons"], va["pred_tons"])
tons_share  = va["tons"].sum() / val["tons"].sum() * 100
print(f"    앙상블 val  WMAPE={tier_wmape:.2f}%  log-RMSE={tier_lrmse:.4f}  "
      f"tons_share={tons_share:.1f}%")

for src, tgt in [(tr, train), (va, val), (te, test)]:
    tgt.loc[src.index, "pred_tons"] = src["pred_tons"].values

# sparse 모델 저장
joblib.dump(xgb_final, MODELS / "sparse_xgb.joblib")
joblib.dump(lgb_final, MODELS / "sparse_lgb.joblib")
print(f"    모델 저장: sparse_xgb / sparse_lgb")


# ---------------------------------------------------------------------------
# 6. 최종 성능
# ---------------------------------------------------------------------------
print("\n=== 최종 성능 (v5: + lag/rolling) ===")
print(f"{'':25s}  {'WMAPE':>8s}  {'log-RMSE':>10s}")
for df, label in [(train,"train"), (val,"val"), (test,"test")]:
    mask = df["pred_tons"].notna()
    w = wmape(df.loc[mask,"tons"], df.loc[mask,"pred_tons"])
    r = log_rmse(df.loc[mask,"tons"], df.loc[mask,"pred_tons"])
    print(f"  {label:25s}  {w:8.2f}%  {r:10.4f}")

print("\n=== Flow-tier별 val 성능 ===")
for tier in ["active", "sparse"]:
    sub = val[val["flow_tier"] == tier]
    w = wmape(sub["tons"], sub["pred_tons"])
    r = log_rmse(sub["tons"], sub["pred_tons"])
    share = sub["tons"].sum() / val["tons"].sum() * 100
    print(f"  {tier:8s}  WMAPE={w:6.2f}%  log-RMSE={r:.4f}  tons_share={share:.1f}%")

val_w = wmape(val.loc[val['pred_tons'].notna(),'tons'],
              val.loc[val['pred_tons'].notna(),'pred_tons'])
test_w = wmape(test.loc[test['pred_tons'].notna(),'tons'],
               test.loc[test['pred_tons'].notna(),'pred_tons'])
print("\n버전 비교:")
print(f"                                val      test")
print(f"  v2 (leakage)               10.36%   12.24%")
print(f"  v3 (time-aware)            11.64%   13.39%")
print(f"  v4 (+ sparse Tweedie)      11.45%   12.87%")
print(f"  v5 (+ lag/rolling)         {val_w:5.2f}%   {test_w:5.2f}%")

print("\nSHAP Feature Importance (active 그룹, XGB 기준, top 15):")
if shap_records:
    shap_df = pd.DataFrame(shap_records).drop(columns="tier")
    print(shap_df.iloc[0].sort_values(ascending=False).head(15).round(4).to_string())


# ---------------------------------------------------------------------------
# 7. 저장
# ---------------------------------------------------------------------------
keep = ["dms_orig","dms_dest","sctg2","year","split",
        "tons","pred_tons","flow_tier"]
preds = pd.concat([train[keep], val[keep], test[keep]])
preds.to_parquet(PROC / "predictions_v5.parquet", index=False)
print(f"\n저장: {PROC / 'predictions_v5.parquet'}")

print(f"\n모델 저장 완료: {MODELS}")
print("완료.")
