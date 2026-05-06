#!/usr/bin/env python3
"""
NGL OD 행렬 구성
  입력 : data/raw/faf5/FAF5.7.1.csv
  출력 : data/processed/od_long.parquet    — (orig, dest, sctg2, year) 단위 long format
         data/processed/od_matrix.parquet  — 모듈 2용 총합 OD 행렬 (orig × dest, year별)

실행:
  uv run scripts/build_od_matrix.py
"""

import pandas as pd
from pathlib import Path

RAW = Path("data/raw/faf5/FAF5.7.1.csv")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

NGL_SCTG = [30, 34, 35, 36, 37, 38, 39, 43]

ACTUAL_YEARS   = list(range(2017, 2025))        # 2017-2024 실측
FORECAST_YEARS = [2030, 2035]                   # ground truth (ML 타겟)
ALL_YEARS      = ACTUAL_YEARS + FORECAST_YEARS


# ---------------------------------------------------------------------------
# 1. 로드 & 필터
# ---------------------------------------------------------------------------
print("FAF5 로딩 중 (1.1 GB) ...")
df = pd.read_csv(
    RAW,
    usecols=[
        "dms_orig", "dms_dest", "dms_mode", "sctg2",
        *[f"tons_{y}"  for y in ALL_YEARS],
        *[f"value_{y}" for y in ALL_YEARS],
    ],
    dtype={"dms_orig": "int16", "dms_dest": "int16",
           "dms_mode": "int8",  "sctg2": "int8"},
)
print(f"  로드 완료: {len(df):,} 행")

df = df[(df["dms_mode"] == 1) & (df["sctg2"].isin(NGL_SCTG))].copy()
df.drop(columns=["dms_mode"], inplace=True)
print(f"  NGL 트럭 필터 후: {len(df):,} 행")


# ---------------------------------------------------------------------------
# 2. (orig, dest, sctg2) 단위로 집계
#    동일 OD-sctg2에 dist_band·trade_type이 여러 행 → 합산
# ---------------------------------------------------------------------------
agg_cols = {f"tons_{y}":  "sum" for y in ALL_YEARS}
agg_cols.update({f"value_{y}": "sum" for y in ALL_YEARS})

df = df.groupby(["dms_orig", "dms_dest", "sctg2"], as_index=False).agg(agg_cols)
print(f"  집계 후: {len(df):,} OD-sctg2 쌍")


# ---------------------------------------------------------------------------
# 3. Wide → Long (year 컬럼 생성)
# ---------------------------------------------------------------------------
tons_cols  = [f"tons_{y}"  for y in ALL_YEARS]
value_cols = [f"value_{y}" for y in ALL_YEARS]

tons_long = df.melt(
    id_vars=["dms_orig", "dms_dest", "sctg2"],
    value_vars=tons_cols,
    var_name="year", value_name="tons",
)
tons_long["year"] = tons_long["year"].str.replace("tons_", "").astype("int16")

value_long = df.melt(
    id_vars=["dms_orig", "dms_dest", "sctg2"],
    value_vars=value_cols,
    var_name="year", value_name="value_musd",
)
value_long["year"] = value_long["year"].str.replace("value_", "").astype("int16")

od_long = pd.merge(tons_long, value_long, on=["dms_orig", "dms_dest", "sctg2", "year"])
od_long = od_long.sort_values(["dms_orig", "dms_dest", "sctg2", "year"]).reset_index(drop=True)

# 실측/예측 구분 플래그
od_long["is_forecast"] = od_long["year"].isin(FORECAST_YEARS)

print(f"  Long format: {len(od_long):,} 행 × {od_long.shape[1]} 컬럼")

od_long.to_parquet(OUT / "od_long.parquet", index=False)
print(f"  저장: {OUT / 'od_long.parquet'}")


# ---------------------------------------------------------------------------
# 4. 모듈 2용 OD 행렬 — sctg2 합산, 연도별 tons 컬럼
# ---------------------------------------------------------------------------
od_matrix = (
    od_long
    .groupby(["dms_orig", "dms_dest", "year"], as_index=False)["tons"]
    .sum()
    .pivot_table(index=["dms_orig", "dms_dest"], columns="year", values="tons")
    .reset_index()
)
od_matrix.columns.name = None
od_matrix.columns = [
    str(c) if isinstance(c, int) else c for c in od_matrix.columns
]

od_matrix.to_parquet(OUT / "od_matrix.parquet", index=False)
print(f"  저장: {OUT / 'od_matrix.parquet'}")


# ---------------------------------------------------------------------------
# 5. 요약 출력
# ---------------------------------------------------------------------------
print("\n=== 요약 ===")
print(f"존 수       : {od_long['dms_orig'].nunique()} (orig) × {od_long['dms_dest'].nunique()} (dest)")
print(f"품목 수     : {od_long['sctg2'].nunique()}  {sorted(od_long['sctg2'].unique().tolist())}")
print(f"연도        : {sorted(od_long['year'].unique().tolist())}")
print(f"\nOD-sctg2 쌍 수 : {od_long[od_long['year']==2017][['dms_orig','dms_dest','sctg2']].drop_duplicates().shape[0]:,}")
print(f"\n[tons_2017 기준 상위 10 OD-sctg2 구간]")
top = (
    od_long[od_long["year"] == 2017]
    .nlargest(10, "tons")[["dms_orig", "dms_dest", "sctg2", "tons", "value_musd"]]
)
print(top.to_string(index=False))
