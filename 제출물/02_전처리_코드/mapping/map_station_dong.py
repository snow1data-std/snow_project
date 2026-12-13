"""
관측소 → 행정동 매핑 (AWS, 월별)

방법:
  - 행정동마다 경계 안에 들어가는 대표점(representative_point)을 만든다.
  - 매월(2024-01 ~ 2025-12) 그 달에 유효한 관측소(station_versions.csv의 valid_from~valid_to)만 사용한다.
  - 대표점에서 가까운 관측소 1~3순위를 EPSG:5179(m) 거리로 저장한다.
  - Gold에서는 1순위 값을 쓰고, 그 시각 값이 결측이면 2·3순위를 쓴다.

입력:
  data/bronze/reference/sgis_boundary_2025q2/bnd_dong_*.shp      (SGIS 2025년 2분기, EPSG:5179)
  data/bronze/reference/stations/station_versions.csv             (compare_stations.py 결과)

출력 (data/silver/mapping/):
  dong_station_map.csv   행정동 × 월 × 순위별 관측소, 거리, 고도, 추정 여부
  station_dong.csv       관측소 버전별 소재 행정동
  dong_rep_points.csv    행정동 대표점 좌표 (EPSG:5179, 나중에 고도(DEM) 붙일 때 사용)

실행 (.venv 켜고 snow_project 폴더에서):
  python src/mapping/map_station_dong.py                       # AWS (기본)
  python src/mapping/map_station_dong.py --tag snow            # 적설깊이 tot (snow_station_versions.csv 사용)
  python src/mapping/map_station_dong.py --tag snow_day        # 관측소 구성이 tot와 다를 때만 (snow_3hr, snow_24h도 같음)
"""
import argparse
import glob
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

BOUNDARY_GLOB = "data/bronze/reference/sgis_boundary_2025q2/bnd_dong_*.shp"
STATIONS = {
    "aws": "data/bronze/reference/stations/station_versions.csv",
    "snow": "data/bronze/reference/snow_stations/snow_station_versions.csv",        # 적설깊이(tot)
    "snow_day": "data/bronze/reference/snow_stations/snow_station_versions_day.csv",  # 일신적설
    "snow_3hr": "data/bronze/reference/snow_stations/snow_station_versions_3hr.csv",  # 3시간 신적설
    "snow_24h": "data/bronze/reference/snow_stations/snow_station_versions_24h.csv",  # 24시간 신적설
}
OUT_DIR = Path("data/silver/mapping")

BOUNDARY_VERSION = "SGIS_2025_2Q"   # 5조와 같은 표기
METHOD = "nearest_rep_point"
PROCESSING_VERSION = "map_v1"
TOP_K = 3
MEDIUM_KM = 10.0   # 동 밖 관측소라도 이 거리 이내면 confidence=medium, 넘으면 low
ALL_MONTHS = [f"{y}{m:02d}" for y in (2024, 2025) for m in range(1, 13)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", choices=list(STATIONS), default="aws")
    args = ap.parse_args()
    STATIONS_CSV = STATIONS[args.tag]
    sfx = "" if args.tag == "aws" else f"_{args.tag}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 행정동 경계와 대표점
    path = glob.glob(BOUNDARY_GLOB)[0]
    dong = gpd.read_file(path)
    if dong.crs is None or dong.crs.to_epsg() != 5179:
        dong = dong.to_crs(5179)
    dong["ADM_CD"] = dong["ADM_CD"].astype(str).str.zfill(8)
    rep = dong[["ADM_CD", "ADM_NM"]].copy()
    pts = dong.geometry.representative_point()
    rep["rep_x"], rep["rep_y"] = pts.x.values, pts.y.values
    print(f"행정동 {len(rep)}개 ({path})")

    # 2. 관측소 (WGS84 → EPSG:5179), 관측소가 들어가는 행정동
    st = pd.read_csv(STATIONS_CSV, encoding="utf-8-sig", dtype={"stn_id": str, "valid_from": str, "valid_to": str})
    st_gdf = gpd.GeoDataFrame(st, geometry=gpd.points_from_xy(st["lon"], st["lat"]), crs=4326).to_crs(5179)
    st["x"], st["y"] = st_gdf.geometry.x.values, st_gdf.geometry.y.values
    joined = gpd.sjoin(st_gdf, dong[["ADM_CD", "geometry"]], how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]
    st["station_admin_dong_code"] = joined["ADM_CD"].reindex(st_gdf.index).values
    st.drop(columns="geometry", errors="ignore").to_csv(OUT_DIR / f"station_dong{sfx}.csv", index=False, encoding="utf-8-sig")
    outside = st["station_admin_dong_code"].isna().sum()
    print(f"관측소 버전 {len(st)}개, 행정동 경계 밖(바다·섬 등) {outside}개")

    # 3. 월별 최근접 관측소 1~3순위 (관측소가 있는 달만)
    MONTHS = [m for m in ALL_MONTHS if ((st["valid_from"] <= m) & (st["valid_to"] >= m)).any()]
    print(f"매핑할 달: {MONTHS[0]}~{MONTHS[-1]} ({len(MONTHS)}개월)")
    dx = rep["rep_x"].to_numpy()[:, None]
    dy = rep["rep_y"].to_numpy()[:, None]
    codes = rep["ADM_CD"].to_numpy()
    frames = []
    for month in MONTHS:
        act = st[(st["valid_from"] <= month) & (st["valid_to"] >= month)].reset_index(drop=True)
        dist = np.hypot(dx - act["x"].to_numpy()[None, :], dy - act["y"].to_numpy()[None, :]) / 1000.0
        order = np.argsort(dist, axis=1)[:, :TOP_K]
        inside_count = (
            act["station_admin_dong_code"].value_counts().reindex(codes, fill_value=0).to_numpy()
        )
        for r in range(TOP_K):
            idx = order[:, r]
            s = act.iloc[idx]
            frames.append(pd.DataFrame({
                "admin_dong_code": codes,
                "admin_dong_name": rep["ADM_NM"].to_numpy(),
                "admin_boundary_version": BOUNDARY_VERSION,
                "month": month,
                "rank": r + 1,
                "stn_id": s["stn_id"].to_numpy(),
                "station_name": s["name"].to_numpy(),
                "station_distance_km": dist[np.arange(len(codes)), idx].round(3),
                "station_ht_m": s["ht_m"].to_numpy(),
                "station_admin_dong_code": s["station_admin_dong_code"].to_numpy(),
                "station_count": inside_count,
            }))
    m = pd.concat(frames, ignore_index=True)
    same = m["station_admin_dong_code"] == m["admin_dong_code"]
    m["is_estimated"] = ~same
    m["mapping_confidence"] = np.where(same, "high", np.where(m["station_distance_km"] <= MEDIUM_KM, "medium", "low"))
    m["spatial_mapping_method"] = METHOD
    m["processing_version"] = PROCESSING_VERSION
    m = m.sort_values(["admin_dong_code", "month", "rank"])
    m.to_csv(OUT_DIR / f"dong_station_map{sfx}.csv", index=False, encoding="utf-8-sig")

    rep.rename(columns={"ADM_CD": "admin_dong_code", "ADM_NM": "admin_dong_name"}).to_csv(
        OUT_DIR / "dong_rep_points.csv", index=False, encoding="utf-8-sig")

    # 4. 요약
    r1 = m[m["rank"] == 1]
    d = r1["station_distance_km"]
    print(f"\n1순위 관측소 거리(km): 중앙값 {d.median():.1f}, 90% {d.quantile(0.9):.1f}, 최대 {d.max():.1f}")
    print("1순위 confidence:", r1["mapping_confidence"].value_counts().to_dict())
    print("동 안에 관측소가 있는 행정동 비율(월 평균): {:.1%}".format((r1["station_count"] > 0).mean()))
    far = r1[r1["station_distance_km"] > MEDIUM_KM].drop_duplicates("admin_dong_code")
    print(f"1순위가 {MEDIUM_KM:g}km 넘는 행정동 {len(far)}개 (예: {', '.join(far['admin_dong_name'].head(5))})")
    changed = r1.groupby("admin_dong_code")["stn_id"].nunique()
    print(f"2년 중 1순위 관측소가 바뀐 행정동 {int((changed > 1).sum())}개")
    print(f"\n저장: {OUT_DIR}/dong_station_map{sfx}.csv ({len(m):,}행), station_dong{sfx}.csv, dong_rep_points.csv")


if __name__ == "__main__":
    main()
