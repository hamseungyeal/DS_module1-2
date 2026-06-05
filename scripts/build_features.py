#!/usr/bin/env python3
"""
NGL 피처 조인
  입력 : data/processed/od_long.parquet
         data/raw/{bea_gdp, census_pop, fred_ipi, census_ecom}/
         data/raw/faf5/FAF5_metadata.xlsx
  출력 : data/processed/features.parquet  — ML 학습용 완성 데이터셋

실행:
  uv run scripts/build_features.py
"""

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

RAW  = Path("data/raw")
PROC = Path("data/processed")
PROC.mkdir(parents=True, exist_ok=True)

ACTUAL_YEARS   = list(range(2017, 2025))
FORECAST_YEARS = [2030, 2035]
TRAIN_YEARS    = list(range(2017, 2022))   # 2017-2021
VAL_YEARS      = [2022, 2023]
TEST_YEARS     = [2024]


# ---------------------------------------------------------------------------
# 1. OD Long 로드 — inter-zone만 (NGL은 구간 간 이동에 관심)
# ---------------------------------------------------------------------------
print("OD 행렬 로드 중 ...")
od = pd.read_parquet(PROC / "od_long.parquet")
od = od[od["dms_orig"] != od["dms_dest"]].copy()   # intra-zone 제외
print(f"  inter-zone OD: {len(od):,} 행")


# ---------------------------------------------------------------------------
# 2. FAF5 존 → 주(state) 매핑
# ---------------------------------------------------------------------------
print("FAF5 존 → 주 매핑 ...")

zones = pd.read_excel(RAW / "faf5/FAF5_metadata.xlsx", sheet_name="FAF Zone (Domestic)")
zones.columns = ["zone_id", "short_desc", "long_desc"]

def extract_state(row):
    desc = str(row["short_desc"])
    # "Rest of XX" 또는 마지막 단어가 2글자 대문자 → state abbreviation
    m = re.search(r'\b([A-Z]{2})\b', desc)
    if m:
        return m.group(1)
    # 단일 이름 주 (Alaska, Arkansas 등) → 첫 단어로 역매핑
    name_map = {
        "Alaska": "AK", "Arkansas": "AR", "Hawaii": "HI",
        "Idaho": "ID", "Iowa": "IA", "Kansas": "KS",
        "Kentucky": "KY", "Maine": "ME", "Minnesota": "MN",
        "Mississippi": "MS", "Missouri": "MO", "Montana": "MT",
        "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH",
        "New Mexico": "NM", "North Dakota": "ND", "Oklahoma": "OK",
        "Oregon": "OR", "Rhode Island": "RI", "South Dakota": "SD",
        "Utah": "UT", "Vermont": "VT", "West Virginia": "WV",
        "Wisconsin": "WI", "Wyoming": "WY",
    }
    for name, abbr in name_map.items():
        if name in desc:
            return abbr
    return None

zones["state"] = zones.apply(extract_state, axis=1)
zone_state = zones.set_index("zone_id")["state"].to_dict()

od["state_orig"] = od["dms_orig"].map(zone_state)
od["state_dest"] = od["dms_dest"].map(zone_state)
print(f"  매핑 성공률: orig {od['state_orig'].notna().mean():.1%}, dest {od['state_dest'].notna().mean():.1%}")


# ---------------------------------------------------------------------------
# 3. BEA 실질 GDP (주별, 연도별)
# ---------------------------------------------------------------------------
print("BEA GDP 조인 ...")

bea_raw = json.load(open(RAW / "bea_gdp/sagdp9_state_realgdp.json"))
bea = pd.DataFrame(bea_raw["BEAAPI"]["Results"]["Data"])
bea = bea[bea["GeoFips"].str.len() == 5]          # 주 단위만 (00000=전국 제외)

# GeoFips → state abbreviation 매핑 (Census FIPS → abbr)
fips_to_abbr = {
    "01000":"AL","02000":"AK","04000":"AZ","05000":"AR","06000":"CA","08000":"CO",
    "09000":"CT","10000":"DE","11000":"DC","12000":"FL","13000":"GA","15000":"HI",
    "16000":"ID","17000":"IL","18000":"IN","19000":"IA","20000":"KS","21000":"KY",
    "22000":"LA","23000":"ME","24000":"MD","25000":"MA","26000":"MI","27000":"MN",
    "28000":"MS","29000":"MO","30000":"MT","31000":"NE","32000":"NV","33000":"NH",
    "34000":"NJ","35000":"NM","36000":"NY","37000":"NC","38000":"ND","39000":"OH",
    "40000":"OK","41000":"OR","42000":"PA","44000":"RI","45000":"SC","46000":"SD",
    "47000":"TN","48000":"TX","49000":"UT","50000":"VT","51000":"VA","53000":"WA",
    "54000":"WV","55000":"WI","56000":"WY",
}
bea["state"] = bea["GeoFips"].map(fips_to_abbr)
bea["year"]  = bea["TimePeriod"].astype(int)
bea["gdp"]   = pd.to_numeric(bea["DataValue"].str.replace(",",""), errors="coerce")
bea_gdp = bea[["state","year","gdp"]].dropna()

od = od.merge(bea_gdp.rename(columns={"state":"state_orig","gdp":"gdp_orig"}),
              on=["state_orig","year"], how="left")
od = od.merge(bea_gdp.rename(columns={"state":"state_dest","gdp":"gdp_dest"}),
              on=["state_dest","year"], how="left")

od["gdp_product"] = od["gdp_orig"] * od["gdp_dest"]   # 중력 모델 핵심 변수
print(f"  gdp_product 커버율: {od['gdp_product'].notna().mean():.1%}")


# ---------------------------------------------------------------------------
# 4. Census 인구 (주별, 연도별)
# ---------------------------------------------------------------------------
print("Census 인구 조인 ...")

pop_cols_17_20 = ["NAME"] + [f"POPESTIMATE{y}" for y in range(2017, 2021)]
pop_cols_20_24 = ["NAME"] + [f"POPESTIMATE{y}" for y in range(2020, 2025)]

pop1 = pd.read_csv(RAW/"census_pop/nst-est2020-alldata.csv", encoding="latin1",
                   usecols=["SUMLEV","NAME"]+[f"POPESTIMATE{y}" for y in range(2017,2021)])
pop1 = pop1[pop1["SUMLEV"] == 40].drop(columns="SUMLEV")

pop2 = pd.read_csv(RAW/"census_pop/NST-EST2024-ALLDATA.csv", encoding="latin1",
                   usecols=["SUMLEV","NAME"]+[f"POPESTIMATE{y}" for y in range(2021,2025)])
pop2 = pop2[pop2["SUMLEV"] == 40].drop(columns="SUMLEV")

pop_wide = pd.merge(pop1, pop2, on="NAME")

# 주 이름 → 약자
name_to_abbr = {
    "Alabama":"AL","Alaska":"AK","Arizona":"AZ","Arkansas":"AR","California":"CA",
    "Colorado":"CO","Connecticut":"CT","Delaware":"DE","District of Columbia":"DC",
    "Florida":"FL","Georgia":"GA","Hawaii":"HI","Idaho":"ID","Illinois":"IL",
    "Indiana":"IN","Iowa":"IA","Kansas":"KS","Kentucky":"KY","Louisiana":"LA",
    "Maine":"ME","Maryland":"MD","Massachusetts":"MA","Michigan":"MI","Minnesota":"MN",
    "Mississippi":"MS","Missouri":"MO","Montana":"MT","Nebraska":"NE","Nevada":"NV",
    "New Hampshire":"NH","New Jersey":"NJ","New Mexico":"NM","New York":"NY",
    "North Carolina":"NC","North Dakota":"ND","Ohio":"OH","Oklahoma":"OK","Oregon":"OR",
    "Pennsylvania":"PA","Rhode Island":"RI","South Carolina":"SC","South Dakota":"SD",
    "Tennessee":"TN","Texas":"TX","Utah":"UT","Vermont":"VT","Virginia":"VA",
    "Washington":"WA","West Virginia":"WV","Wisconsin":"WI","Wyoming":"WY",
}
pop_wide["state"] = pop_wide["NAME"].map(name_to_abbr)
pop_wide = pop_wide.dropna(subset=["state"])

pop_long = pop_wide.melt(id_vars=["NAME","state"],
                         var_name="year", value_name="population")
pop_long["year"] = pop_long["year"].str.replace("POPESTIMATE","").astype(int)

od = od.merge(pop_long[["state","year","population"]].rename(
                  columns={"state":"state_orig","population":"pop_orig"}),
              on=["state_orig","year"], how="left")
od = od.merge(pop_long[["state","year","population"]].rename(
                  columns={"state":"state_dest","population":"pop_dest"}),
              on=["state_dest","year"], how="left")
print(f"  pop 커버율: {od['pop_dest'].notna().mean():.1%}")


# ---------------------------------------------------------------------------
# 5. FRED IPI — 연간 평균 (national-level)
# ---------------------------------------------------------------------------
print("FRED IPI 조인 ...")

ipi_raw = json.load(open(RAW / "fred_ipi/INDPRO_monthly.json"))
ipi = pd.DataFrame(ipi_raw["observations"])
ipi["date"]  = pd.to_datetime(ipi["date"])
ipi["year"]  = ipi["date"].dt.year
ipi["value"] = pd.to_numeric(ipi["value"], errors="coerce")
ipi_annual   = ipi.groupby("year")["value"].mean().reset_index()
ipi_annual.columns = ["year", "ipi_annual"]

od = od.merge(ipi_annual, on="year", how="left")
print(f"  IPI 커버율: {od['ipi_annual'].notna().mean():.1%}")


# ---------------------------------------------------------------------------
# 6. Census E-Commerce — 분기별 → 연간 평균 share (national-level)
# ---------------------------------------------------------------------------
print("E-Commerce 조인 ...")

ec_raw = pd.read_excel(RAW / "census_ecom/mrts_ts_adjusted.xlsx", header=None)
# 데이터 행은 row 8부터, col1=분기명, col4=e-com 비중(%)
ec_data = ec_raw.iloc[8:, [1, 4]].copy()
ec_data.columns = ["quarter_label", "ecom_pct"]
ec_data = ec_data.dropna()
ec_data["ecom_pct"] = pd.to_numeric(ec_data["ecom_pct"], errors="coerce")

def parse_year(label):
    m = re.search(r'\d{4}', str(label))
    return int(m.group()) if m else None

ec_data["year"] = ec_data["quarter_label"].apply(parse_year)
ec_annual = ec_data.dropna(subset=["year","ecom_pct"]).groupby("year")["ecom_pct"].mean().reset_index()
ec_annual.columns = ["year", "ecom_share_pct"]

od = od.merge(ec_annual, on="year", how="left")

# 2030/2035 예측 연도 — 마지막 관측값으로 forward fill
for yr in FORECAST_YEARS:
    if yr not in ec_annual["year"].values:
        last_val = ec_annual["ecom_share_pct"].iloc[-1]
        od.loc[od["year"] == yr, "ecom_share_pct"] = last_val

print(f"  ecom_share 커버율: {od['ecom_share_pct'].notna().mean():.1%}")


# ---------------------------------------------------------------------------
# 7. 도로 거리 조인
# ---------------------------------------------------------------------------
print("거리 행렬 조인 ...")
dist = pd.read_parquet(PROC / "distance_matrix.parquet")
od = od.merge(dist, on=["dms_orig", "dms_dest"], how="left")
od["dist_km"] = od["dist_km"].fillna(od["dist_km"].median())
print(f"  dist_km 커버율: {od['dist_km'].notna().mean():.1%}")


# ---------------------------------------------------------------------------
# 8. 파생 피처
# ---------------------------------------------------------------------------
print("파생 피처 계산 ...")

# 인구 증가율 (dest 기준, 전년 대비)
pop_growth = (pop_long.sort_values(["state","year"])
              .assign(pop_growth=lambda x: x.groupby("state")["population"].pct_change()))
od = od.merge(pop_growth[["state","year","pop_growth"]].rename(
                  columns={"state":"state_dest","pop_growth":"pop_growth_dest"}),
              on=["state_dest","year"], how="left")

# IPI 전년 대비 변화율
ipi_annual["ipi_growth"] = ipi_annual["ipi_annual"].pct_change()
od = od.merge(ipi_annual[["year","ipi_growth"]], on="year", how="left")

# SCTG 가중치 (가치 기준 e-com 민감도 — 전자·혼합화물이 높음)
sctg_ecom_weight = {30:0.5, 34:0.3, 35:0.6, 36:0.9, 37:0.2, 38:0.7, 39:0.4, 43:0.8}
od["ecom_sctg_score"] = od["sctg2"].map(sctg_ecom_weight) * od["ecom_share_pct"]

# Census Division (공간 자기상관 흡수용 카테고리 피처)
state_to_division = {
    "ME":"1","NH":"1","VT":"1","MA":"1","RI":"1","CT":"1",
    "NY":"2","NJ":"2","PA":"2",
    "OH":"3","IN":"3","IL":"3","MI":"3","WI":"3",
    "MN":"4","IA":"4","MO":"4","ND":"4","SD":"4","NE":"4","KS":"4",
    "DE":"5","MD":"5","DC":"5","VA":"5","WV":"5","NC":"5","SC":"5","GA":"5","FL":"5",
    "KY":"6","TN":"6","AL":"6","MS":"6",
    "AR":"7","LA":"7","OK":"7","TX":"7",
    "MT":"8","ID":"8","WY":"8","CO":"8","NM":"8","AZ":"8","UT":"8","NV":"8",
    "WA":"9","OR":"9","CA":"9","AK":"9","HI":"9",
}
od["division_orig"] = od["state_orig"].map(state_to_division)
od["division_dest"] = od["state_dest"].map(state_to_division)


# ---------------------------------------------------------------------------
# 9. 데이터셋 분리 플래그 & 저장
# ---------------------------------------------------------------------------
def split_label(year):
    if year in TRAIN_YEARS:    return "train"
    if year in VAL_YEARS:      return "val"
    if year in TEST_YEARS:     return "test"
    return "forecast"

od["split"] = od["year"].apply(split_label)

feature_cols = [
    "dms_orig","dms_dest","sctg2","year",
    "tons","value_musd","is_forecast","split",
    "state_orig","state_dest","division_orig","division_dest",
    "gdp_orig","gdp_dest","gdp_product",
    "pop_orig","pop_dest","pop_growth_dest",
    "ipi_annual","ipi_growth",
    "ecom_share_pct","ecom_sctg_score",
    "dist_km",
]
od_feat = od[feature_cols].copy()
od_feat.to_parquet(PROC / "features.parquet", index=False)

# ---------------------------------------------------------------------------
# 10. 요약
# ---------------------------------------------------------------------------
print(f"\n=== 완성 데이터셋 ===")
print(f"행 수       : {len(od_feat):,}")
print(f"피처 수     : {len(feature_cols)}")
print(f"split 분포  :\n{od_feat['split'].value_counts().to_string()}")
print(f"\n결측치 현황:")
miss = od_feat.isnull().mean().sort_values(ascending=False)
print(miss[miss > 0].apply(lambda x: f"{x:.1%}").to_string())
print(f"\n저장: {PROC / 'features.parquet'}")
