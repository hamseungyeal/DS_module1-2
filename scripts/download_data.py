#!/usr/bin/env python3
"""
NGL Freight Intelligence — 데이터 일괄 다운로드

API 키 (무료 발급):
  export BEA_API_KEY=your_key   # https://apps.bea.gov/api/signup/
  export FRED_API_KEY=your_key  # https://fred.stlouisfed.org/docs/api/api_key.html

실행:
  uv run scripts/download_data.py
"""

import json
import os
import subprocess
import zipfile
from pathlib import Path

import requests
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

RAW = Path("data/raw")
BEA_API_KEY  = os.environ.get("BEA_API_KEY")
FRED_API_KEY = os.environ.get("FRED_API_KEY")
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


# ---------------------------------------------------------------------------
# 공통 유틸
# ---------------------------------------------------------------------------

def _download(url: str, dest: Path, *, chunk_mb: int = 4) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        mb = dest.stat().st_size / 1e6
        print(f"  skip  {dest.name}  ({mb:.1f} MB, 이미 존재)")
        return dest
    print(f"  GET   {url}")
    r = requests.get(url, stream=True, timeout=300, headers=HEADERS)
    r.raise_for_status()
    total = int(r.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, unit_divisor=1024,
        desc=dest.name, leave=False,
    ) as bar:
        for chunk in r.iter_content(chunk_size=chunk_mb * 1024 * 1024):
            f.write(chunk)
            bar.update(len(chunk))
    mb = dest.stat().st_size / 1e6
    print(f"  done  {dest.name}  ({mb:.1f} MB)")
    return dest


def _unzip(zip_path: Path, out_dir: Path) -> None:
    print(f"  unzip {zip_path.name} ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    print(f"        → {out_dir}")


# ---------------------------------------------------------------------------
# curl 유틸 (ORNL 서버가 Python TLS를 거부 → curl로 우회)
# ---------------------------------------------------------------------------

def _curl_download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        mb = dest.stat().st_size / 1e6
        print(f"  skip  {dest.name}  ({mb:.1f} MB, 이미 존재)")
        return dest
    print(f"  GET   {url}")
    subprocess.run(
        [
            "curl", "-L", "--progress-bar",
            "-A", HEADERS["User-Agent"],
            "-o", str(dest),
            url,
        ],
        check=True,
    )
    mb = dest.stat().st_size / 1e6
    print(f"  done  {dest.name}  ({mb:.1f} MB)")
    return dest


# ---------------------------------------------------------------------------
# 1. FAF5 v5.7.1
# ---------------------------------------------------------------------------

def get_faf5():
    """
    FAF5.7.1 완전판: 2017(기준) + 2018-2024(실측) + 2030-2050(예측) 포함
    HiLo 예측: 시나리오 분석용 (성장/보수 시나리오)
    """
    out = RAW / "faf5"
    files = [
        # 완전판 — 훈련 데이터(2017-2024) + ground truth(2030-2050) 한 파일에 포함
        (
            "https://faf.ornl.gov/faf5/Data/Download_Files/FAF5.7.1.zip",
            "FAF5.7.1.zip",
        ),
        # Hi/Lo 예측 — 모듈 2 시나리오(성장·보수) 분석용
        (
            "https://faf.ornl.gov/faf5/Data/Download_Files/FAF5.7.1_HiLoForecasts.zip",
            "FAF5.7.1_HiLoForecasts.zip",
        ),
    ]
    for url, fname in files:
        dest = _curl_download(url, out / fname)
        _unzip(dest, out)


# ---------------------------------------------------------------------------
# 2. BEA 주별 실질 GDP (SAGDP2N)
# ---------------------------------------------------------------------------

def get_bea_gdp():
    """주별 실질 GDP — 중력 모델의 경제 규모 변수"""
    api_key = BEA_API_KEY
    if not api_key:
        print("  [SKIP] BEA_API_KEY 미설정")
        print("         무료 발급: https://apps.bea.gov/api/signup/")
        return

    out = RAW / "bea_gdp"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "sagdp9_state_realgdp.json"
    if dest.exists():
        print(f"  skip  {dest.name}")
        return

    print("  GET   BEA SAGDP9 (주별 실질 GDP, All industries)")
    r = requests.get(
        "https://apps.bea.gov/api/data",
        params={
            "UserID": api_key,
            "method": "GetData",
            "datasetname": "Regional",
            "TableName": "SAGDP9",
            "LineCode": "1",
            "GeoFips": "STATE",
            "Year": "ALL",
            "ResultFormat": "json",
        },
        timeout=60,
        headers=HEADERS,
    )
    r.raise_for_status()
    dest.write_text(json.dumps(r.json(), indent=2))
    print(f"  done  {dest.name}")


# ---------------------------------------------------------------------------
# 3. FRED 산업생산지수 INDPRO (월별)
# ---------------------------------------------------------------------------

def get_fred_ipi():
    """INDPRO — XGBoost 잔차 모델의 경기 선행 feature"""
    api_key = FRED_API_KEY
    if not api_key:
        print("  [SKIP] FRED_API_KEY 미설정")
        print("         무료 발급: https://fred.stlouisfed.org/docs/api/api_key.html")
        return

    out = RAW / "fred_ipi"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "INDPRO_monthly.json"
    if dest.exists():
        print(f"  skip  {dest.name}")
        return

    print("  GET   FRED INDPRO (산업생산지수, 2015~)")
    r = requests.get(
        "https://api.stlouisfed.org/fred/series/observations",
        params={
            "series_id": "INDPRO",
            "observation_start": "2015-01-01",
            "file_type": "json",
            "api_key": api_key,
        },
        timeout=30,
        headers=HEADERS,
    )
    r.raise_for_status()
    dest.write_text(r.text)
    print(f"  done  {dest.name}")


# ---------------------------------------------------------------------------
# 4. Census 주별 인구추계
# ---------------------------------------------------------------------------

def get_census_pop():
    """주별 연간 인구추계 — 선벨트 인구 증가 feature"""
    out = RAW / "census_pop"
    files = [
        (
            "https://www2.census.gov/programs-surveys/popest/datasets/"
            "2010-2020/state/totals/nst-est2020-alldata.csv",
            "nst-est2020-alldata.csv",
        ),
        (
            "https://www2.census.gov/programs-surveys/popest/datasets/"
            "2020-2024/state/totals/NST-EST2024-ALLDATA.csv",
            "NST-EST2024-ALLDATA.csv",
        ),
    ]
    for url, fname in files:
        _download(url, out / fname)


# ---------------------------------------------------------------------------
# 5. Census e-commerce (MRTS)
# ---------------------------------------------------------------------------

def get_census_ecom():
    """MRTS 분기별 e-commerce 시계열 — XGBoost 잔차 모델 feature"""
    out = RAW / "census_ecom"
    files = [
        # 계절 조정 소매 판매 전체 시계열 (e-commerce 포함)
        (
            "https://www.census.gov/retail/mrts/www/data/excel/tsadjustedsales.xlsx",
            "mrts_ts_adjusted.xlsx",
        ),
        # 최신 분기 Table 2: e-commerce 비중 (%)
        (
            "https://www.census.gov/retail/mrts/www/data/excel/25q4table2.xlsx",
            "mrts_25q4_ecom_share.xlsx",
        ),
    ]
    for url, fname in files:
        _download(url, out / fname)


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\n[1/5] FAF5 v5.7.1  (완전판 305 MB + HiLo 426 MB — 시간 소요)")
    get_faf5()

    print("\n[2/5] BEA 주별 GDP")
    get_bea_gdp()

    print("\n[3/5] FRED 산업생산지수")
    get_fred_ipi()

    print("\n[4/5] Census 인구추계")
    get_census_pop()

    print("\n[5/5] Census E-Commerce (MRTS)")
    get_census_ecom()

    print("\n완료. data/raw/ 파일 목록:")
    for p in sorted(RAW.rglob("*")):
        if p.is_file():
            print(f"  {str(p.relative_to(RAW)):<55} {p.stat().st_size / 1e6:>8.1f} MB")
