#!/usr/bin/env python3
"""
FAF5 132×132 도로 거리 행렬 생성 (OSRM table API)
  입력 : data/raw/faf5/faf5_zones/2017_CFS_Metro_Areas_with_FAF.shp
  출력 : data/processed/distance_matrix.parquet  — (orig, dest, dist_km) long format
         data/processed/distance_matrix.csv       — 백업용

실행:
  uv run scripts/build_distance_matrix.py
"""

import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

PROC = Path("data/processed")
PROC.mkdir(parents=True, exist_ok=True)

OSRM_BASE = "http://router.project-osrm.org/table/v1/driving"
BATCH_SIZE = 50          # 한 번에 보낼 최대 좌표 수 (공개 서버 제한 고려)
PAUSE_SEC  = 1.0         # 요청 간 대기 (서버 부하 방지)


# ---------------------------------------------------------------------------
# 1. 존 중심점 로드
# ---------------------------------------------------------------------------
print("FAF5 존 중심점 로드 ...")
shp = gpd.read_file(
    "data/raw/faf5/faf5_zones/2017_CFS_Metro_Areas_with_FAF.shp"
)
shp["lat"] = shp["INTPTLAT"].astype(float)
shp["lon"] = shp["INTPTLON"].astype(float)
shp["zone"] = shp["FAF_Zone"].astype(int)
zones = shp[["zone", "lat", "lon"]].sort_values("zone").reset_index(drop=True)
print(f"  존 수: {len(zones)}")
print(zones.head(5).to_string(index=False))


# ---------------------------------------------------------------------------
# 2. OSRM table API 호출 — 배치 분할
#    전략: source 배치 × 전체 dest → 결과를 조각조각 합치기
# ---------------------------------------------------------------------------
def osrm_table(src_coords: list, dst_coords: list) -> np.ndarray:
    """
    src_coords: [(lon, lat), ...]  n개
    dst_coords: [(lon, lat), ...]  m개
    반환: n×m 거리 행렬 (단위: km), 도달 불가 → np.nan
    """
    all_coords = src_coords + dst_coords
    coord_str  = ";".join(f"{lon},{lat}" for lon, lat in all_coords)
    src_idx    = ";".join(str(i) for i in range(len(src_coords)))
    dst_idx    = ";".join(str(i) for i in range(len(src_coords), len(all_coords)))

    url = (
        f"{OSRM_BASE}/{coord_str}"
        f"?sources={src_idx}&destinations={dst_idx}&annotations=distance"
    )
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    data = r.json()

    if data.get("code") != "Ok":
        raise RuntimeError(f"OSRM error: {data.get('message', data.get('code'))}")

    dist_m = np.array(data["distances"], dtype=float)   # m 단위
    dist_m[dist_m == 0] = np.nan                        # 0은 self-distance → nan
    return dist_m / 1000.0                              # km 변환


# ---------------------------------------------------------------------------
# 3. 전체 132×132 행렬 계산
# ---------------------------------------------------------------------------
n = len(zones)
all_coords  = list(zip(zones["lon"], zones["lat"]))
dist_matrix = np.full((n, n), np.nan)

total_batches = (n + BATCH_SIZE - 1) // BATCH_SIZE
print(f"\nOSRM 요청 시작 — {n}개 존, {total_batches}개 배치 (batch_size={BATCH_SIZE}) ...")

for i, start in enumerate(range(0, n, BATCH_SIZE)):
    src_idx_range = list(range(start, min(start + BATCH_SIZE, n)))
    src_coords    = [all_coords[j] for j in src_idx_range]

    try:
        batch_dist = osrm_table(src_coords, all_coords)   # batch×n
        for k, row_idx in enumerate(src_idx_range):
            dist_matrix[row_idx, :] = batch_dist[k, :]
        print(f"  배치 {i+1}/{total_batches} 완료 "
              f"(존 {zones['zone'].iloc[start]}~{zones['zone'].iloc[src_idx_range[-1]]})")
    except Exception as e:
        print(f"  배치 {i+1} 실패: {e}")

    if i < total_batches - 1:
        time.sleep(PAUSE_SEC)

# self-distance = 0
np.fill_diagonal(dist_matrix, 0.0)

# ---------------------------------------------------------------------------
# 4. Long format 변환 & 저장
# ---------------------------------------------------------------------------
print("\nLong format 변환 중 ...")
zone_ids = zones["zone"].values
rows = []
for i in range(n):
    for j in range(n):
        if i != j:
            rows.append((zone_ids[i], zone_ids[j], dist_matrix[i, j]))

dist_long = pd.DataFrame(rows, columns=["dms_orig", "dms_dest", "dist_km"])
dist_long["dms_orig"] = dist_long["dms_orig"].astype("int16")
dist_long["dms_dest"] = dist_long["dms_dest"].astype("int16")

dist_long.to_parquet(PROC / "distance_matrix.parquet", index=False)
dist_long.to_csv(PROC / "distance_matrix.csv", index=False)

print(f"저장 완료: {len(dist_long):,} OD 쌍")
print(f"\n거리 분포 (km):")
print(dist_long["dist_km"].describe().round(1).to_string())

nan_pct = dist_long["dist_km"].isna().mean()
if nan_pct > 0:
    print(f"\n⚠ 도달 불가(NaN): {nan_pct:.1%} — 섬/고립 지역 가능성")
