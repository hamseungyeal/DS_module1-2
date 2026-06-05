#!/usr/bin/env python3
"""
Module 2 — P-median 허브 입지 최적화
  입력: data/processed/demand_2030.parquet     (도착지별 수요, 시나리오 3종)
        data/processed/distance_matrix.parquet (132×132 OD 도로 거리)
        data/raw/faf5/faf5_zones/2017_CFS_Metro_Areas_with_FAF.shp (존 좌표)

  문제 정의:
    min Σ_j  demand_j × d(j, nearest_hub(j))
    s.t.
      · 기존 허브 고정: Phoenix(AZ=41), Gardena(CA=61)
      · 신규 허브 p개 추가 (p = 1, 2, 3, 4)
      · 각 수요 노드는 가장 가까운 허브에 배정

  최적화 방법: PuLP MIP (CBC 솔버)
  시나리오: baseline / growth / conservative  × p = 1,2,3,4

출력:
  data/processed/hub_results.parquet — 시나리오×p별 최적 허브 집합 + 커버리지 지표
  archive/hub_map_{scenario}_p{k}.html — folium 인터랙티브 지도

실행:
  uv run scripts/module2_hub_optimization.py
"""

import warnings
from itertools import product
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pulp

warnings.filterwarnings("ignore")

PROC    = Path("data/processed")
ARCHIVE = Path("archive")
ARCHIVE.mkdir(exist_ok=True)

# 기존 허브 FAF5 존 코드
FIXED_HUBS = {
    41: "Phoenix AZ",
    61: "Gardena CA (LA Basin)",
}

P_VALUES = [1, 2, 3, 4]   # 추가할 신규 허브 수
SCENARIOS = ["baseline", "growth", "conservative"]


# ---------------------------------------------------------------------------
# 1. 데이터 로드
# ---------------------------------------------------------------------------
print("데이터 로드 중 ...")

demand_df = pd.read_parquet(PROC / "demand_2030.parquet")
dist_df   = pd.read_parquet(PROC / "distance_matrix.parquet")

# 존 좌표 (folium 시각화용)
shp = gpd.read_file("data/raw/faf5/faf5_zones/2017_CFS_Metro_Areas_with_FAF.shp")
zone_coord = (
    shp[["FAF_Zone","INTPTLAT","INTPTLON","CFS17_NAME"]]
    .rename(columns={"FAF_Zone":"zone","INTPTLAT":"lat","INTPTLON":"lon","CFS17_NAME":"name"})
    .assign(lat=lambda x: x["lat"].astype(float),
            lon=lambda x: x["lon"].astype(float),
            zone=lambda x: x["zone"].astype(int))
    .set_index("zone")
)

# 거리 행렬 → dict (zone_j, zone_k) → dist_km
dist_pivot = dist_df.pivot(index="dms_dest", columns="dms_orig", values="dist_km").fillna(9999)
all_zones  = sorted(dist_pivot.index.tolist())
dist_dict  = {
    (j, k): float(dist_pivot.at[j, k]) if (j in dist_pivot.index and k in dist_pivot.columns) else 9999.0
    for j in all_zones for k in all_zones
}
print(f"  존 수: {len(all_zones)}, 거리 쌍: {len(dist_dict):,}")


# ---------------------------------------------------------------------------
# 2. P-median 최적화 (PuLP MIP)
# ---------------------------------------------------------------------------
def solve_pmedian(demand: dict, zone_list: list, fixed_hubs: list,
                  n_new: int, candidate_hubs: list = None) -> dict:
    """
    demand       : {zone_j: demand_tons}
    zone_list    : 수요 노드 목록 (demand 있는 존만)
    fixed_hubs   : 항상 열려있는 허브 존 코드
    n_new        : 추가로 열 허브 수
    candidate_hubs: 신규 허브 후보 (None이면 zone_list 전체)
    반환: {"hubs": [...], "assignment": {j: hub}, "total_cost": float}
    """
    if candidate_hubs is None:
        candidate_hubs = [z for z in zone_list if z not in fixed_hubs]

    # 모든 허브 후보 = fixed + candidates
    all_hubs = fixed_hubs + candidate_hubs

    prob = pulp.LpProblem("pmedian", pulp.LpMinimize)

    # y_k = 1 if hub k is open
    y = {k: pulp.LpVariable(f"y_{k}", cat="Binary") for k in candidate_hubs}

    # x_jk = 1 if demand node j assigned to hub k
    x = {
        (j, k): pulp.LpVariable(f"x_{j}_{k}", cat="Binary")
        for j in zone_list
        for k in all_hubs
    }

    # 목적함수: 수요 가중 총 거리
    prob += pulp.lpSum(
        demand.get(j, 0) * dist_dict.get((j, k), 9999) * x[(j, k)]
        for j in zone_list for k in all_hubs
    )

    # 제약: 각 수요 노드는 정확히 1개 허브에 배정
    for j in zone_list:
        prob += pulp.lpSum(x[(j, k)] for k in all_hubs) == 1

    # 제약: 열린 허브에만 배정 가능
    for j in zone_list:
        for k in candidate_hubs:
            prob += x[(j, k)] <= y[k]
        for k in fixed_hubs:
            pass  # fixed는 항상 open

    # 제약: 정확히 n_new개 신규 허브 개설
    prob += pulp.lpSum(y[k] for k in candidate_hubs) == n_new

    solver = pulp.PULP_CBC_CMD(msg=0, timeLimit=120)
    prob.solve(solver)

    if pulp.LpStatus[prob.status] not in ("Optimal", "Not Solved"):
        return None

    chosen_new = [k for k in candidate_hubs if pulp.value(y[k]) > 0.5]
    open_hubs  = fixed_hubs + chosen_new

    assignment = {}
    for j in zone_list:
        for k in open_hubs:
            if pulp.value(x[(j, k)]) > 0.5:
                assignment[j] = k
                break

    total_cost = sum(
        demand.get(j, 0) * dist_dict.get((j, assignment[j]), 9999)
        for j in assignment
    )

    return {
        "hubs":       open_hubs,
        "new_hubs":   chosen_new,
        "assignment": assignment,
        "total_cost": total_cost,
    }


# ---------------------------------------------------------------------------
# 3. 베이스라인: 기존 허브만 있을 때 비용 계산
# ---------------------------------------------------------------------------
def baseline_cost(demand: dict, zone_list: list, fixed_hubs: list) -> float:
    total = 0.0
    for j in zone_list:
        best = min(dist_dict.get((j, k), 9999) for k in fixed_hubs)
        total += demand.get(j, 0) * best
    return total


# ---------------------------------------------------------------------------
# 4. 전체 시나리오 × p 실행
# ---------------------------------------------------------------------------
results = []

for scenario in SCENARIOS:
    sc_demand = demand_df[demand_df["scenario"] == scenario]
    demand_dict = dict(zip(sc_demand["dms_dest"], sc_demand["demand_tons"]))
    zone_list   = sorted(demand_dict.keys())

    # 기존 허브만 있을 때 비용
    bc = baseline_cost(demand_dict, zone_list, list(FIXED_HUBS.keys()))
    print(f"\n[{scenario}] 기존 허브 비용: {bc:,.0f} (천톤·km)")

    for p in P_VALUES:
        print(f"  p={p} 신규 허브 최적화 ...", end=" ", flush=True)
        res = solve_pmedian(
            demand      = demand_dict,
            zone_list   = zone_list,
            fixed_hubs  = list(FIXED_HUBS.keys()),
            n_new       = p,
        )
        if res is None:
            print("실패")
            continue

        improvement = (bc - res["total_cost"]) / bc * 100
        print(f"비용={res['total_cost']:,.0f}  개선율={improvement:.1f}%  "
              f"신규허브={res['new_hubs']}")

        results.append({
            "scenario":    scenario,
            "p":           p,
            "fixed_hubs":  list(FIXED_HUBS.keys()),
            "new_hubs":    res["new_hubs"],
            "all_hubs":    res["hubs"],
            "total_cost":  res["total_cost"],
            "baseline_cost": bc,
            "improvement_pct": improvement,
        })


# ---------------------------------------------------------------------------
# 5. 결과 저장 및 요약
# ---------------------------------------------------------------------------
results_df = pd.DataFrame(results)
results_df.to_parquet(PROC / "hub_results.parquet", index=False)
print(f"\n저장: {PROC / 'hub_results.parquet'}")

print("\n=== 시나리오별 최적 신규 허브 (p=3 기준) ===")
p3 = results_df[results_df["p"] == 3]
for _, row in p3.iterrows():
    hub_names = []
    for z in row["new_hubs"]:
        name = zone_coord.at[z, "name"] if z in zone_coord.index else str(z)
        hub_names.append(f"{z}({name})")
    print(f"  {row['scenario']:15s}: {hub_names}  개선율={row['improvement_pct']:.1f}%")

# 3개 시나리오 공통 등장 허브 (p=3)
if len(p3) == 3:
    hub_counts = {}
    for _, row in p3.iterrows():
        for z in row["new_hubs"]:
            hub_counts[z] = hub_counts.get(z, 0) + 1
    common = [z for z, cnt in hub_counts.items() if cnt == 3]
    robust = [z for z, cnt in hub_counts.items() if cnt >= 2]
    print(f"\n  3개 시나리오 공통 허브: {common}")
    print(f"  2개 이상 시나리오 허브: {robust}")


# ---------------------------------------------------------------------------
# 6. Folium 지도 시각화
# ---------------------------------------------------------------------------
try:
    import folium

    for scenario in SCENARIOS:
        for p in [2, 3]:
            row = results_df[(results_df["scenario"]==scenario) & (results_df["p"]==p)]
            if len(row) == 0:
                continue
            row = row.iloc[0]

            m = folium.Map(location=[38, -96], zoom_start=4, tiles="CartoDB positron")

            sc_demand = demand_df[demand_df["scenario"]==scenario]
            max_d = sc_demand["demand_tons"].max()

            # 수요 노드 (원 크기 = 수요량)
            for _, dr in sc_demand.iterrows():
                z = dr["dms_dest"]
                if z not in zone_coord.index:
                    continue
                lat = zone_coord.at[z, "lat"]
                lon = zone_coord.at[z, "lon"]
                r   = max(3, min(20, dr["demand_tons"] / max_d * 20))
                folium.CircleMarker(
                    [lat, lon], radius=r,
                    color="steelblue", fill=True, fill_opacity=0.4,
                    tooltip=f"Zone {z}: {dr['demand_tons']:,.0f} 천톤",
                ).add_to(m)

            # 기존 허브
            for z, label in FIXED_HUBS.items():
                if z in zone_coord.index:
                    folium.Marker(
                        [zone_coord.at[z,"lat"], zone_coord.at[z,"lon"]],
                        icon=folium.Icon(color="gray", icon="home"),
                        tooltip=f"기존 허브: {label}",
                    ).add_to(m)

            # 신규 허브
            for z in row["new_hubs"]:
                if z in zone_coord.index:
                    name = zone_coord.at[z,"name"]
                    folium.Marker(
                        [zone_coord.at[z,"lat"], zone_coord.at[z,"lon"]],
                        icon=folium.Icon(color="red", icon="star"),
                        tooltip=f"신규 허브 추천: Zone {z} ({name})",
                        popup=folium.Popup(
                            f"<b>Zone {z}</b><br>{name}<br>"
                            f"시나리오: {scenario}<br>p={p}",
                            max_width=200
                        ),
                    ).add_to(m)

            out = ARCHIVE / f"hub_map_{scenario}_p{p}.html"
            m.save(str(out))
            print(f"지도 저장: {out}")

except ImportError:
    print("folium 미설치 — 지도 생성 생략 (pip install folium)")


print("\n완료.")
