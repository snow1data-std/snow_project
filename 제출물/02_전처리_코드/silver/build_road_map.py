"""
노면(도로기상) 관측소 ↔ 행정동 거리표 (달마다 1~3순위)

기상·적설 매핑 표(src/mapping/map_station_dong.py)와 같은 방법, 같은 칸:
    - 행정동 대표점(SGIS 2025년 2분기 경계 안의 점, EPSG:5179 m)에서 가까운 관측소 1~3순위와 거리(km)
    - 그 달 원천 레코드 표에 한 번이라도 나온 도로기상 관측소 중 노면온도 값이 한 번이라도 있는 관측소만
      (목표(안개) 관측소는 노면 센서가 없어 제외, 관측소 수는 station_dong_road.csv 에 달마다)
    - 관측소 좌표는 원천 레코드 표의 LAT, LON (WGS84 → EPSG:5179)

입력: data/bronze/road/road_obs/_records/road_obs_YYYYMM.parquet
      data/bronze/reference/sgis_boundary_2025q2/bnd_dong_*.shp
출력: data/silver/mapping/dong_station_map_road.csv   (dong_station_map.csv 와 같은 칸 + station_road_name)
      data/silver/mapping/station_dong_road.csv        (관측소 × 달, 좌표, 소재 행정동)

필요: geopandas (map_station_dong.py 와 같은 환경)
사용법: python src/silver/build_road_map.py
"""
import glob
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

import common as C

BOUNDARY_GLOB = "data/bronze/reference/sgis_boundary_2025q2/bnd_dong_*.shp"
RECORDS = Path("data/bronze/road/road_obs/_records")
OUT_DIR = Path("data/silver/mapping")
TOP_K = 3
MEDIUM_KM = 10.0


def main():
    dong = gpd.read_file(glob.glob(BOUNDARY_GLOB)[0])
    if dong.crs is None or dong.crs.to_epsg() != 5179:
        dong = dong.to_crs(5179)
    dong["ADM_CD"] = dong["ADM_CD"].astype(str).str.zfill(8)
    pts = dong.geometry.representative_point()
    codes, names = dong["ADM_CD"].to_numpy(), dong["ADM_NM"].to_numpy()
    dx, dy = pts.x.to_numpy()[:, None], pts.y.to_numpy()[:, None]

    st_rows, frames = [], []
    for ym in C.month_list("202401-202512"):
        rec = C.read_table(RECORDS / f"road_obs_{ym}")
        if rec is None:
            print(f"{ym}: 원천 레코드 표 없음, 건너뜀")
            continue
        s = rec[["STN_ID", "STN_KO", "ROAD_NM", "STN_SP", "LAT", "LON", "HT", "TR1"]].copy()
        for c in ("LAT", "LON", "HT", "TR1"):
            s[c] = pd.to_numeric(s[c], errors="coerce")
        # 노면 센서가 있는 관측소만 (목표(안개) 관측소는 노면온도·노면상태가 늘 -999)
        has_road = s.assign(ok=s["TR1"] > -99).groupby("STN_ID")["ok"].any()
        s = s[s["STN_ID"].isin(has_road[has_road].index)].drop(columns="TR1")
        s = s.dropna(subset=["LAT", "LON"])
        s = s[(s["LAT"].between(33, 39)) & (s["LON"].between(124, 132))]          # 좌표 오류 제외
        s = s.groupby("STN_ID", as_index=False).first()
        g = gpd.GeoDataFrame(s, geometry=gpd.points_from_xy(s["LON"], s["LAT"]), crs=4326).to_crs(5179)
        j = gpd.sjoin(g, dong[["ADM_CD", "geometry"]], how="left", predicate="within")
        j = j[~j.index.duplicated(keep="first")]
        s["x"], s["y"] = g.geometry.x.to_numpy(), g.geometry.y.to_numpy()
        s["station_admin_dong_code"] = j["ADM_CD"].reindex(g.index).to_numpy()
        s["month"] = ym
        st_rows.append(s)

        dist = np.hypot(dx - s["x"].to_numpy()[None, :], dy - s["y"].to_numpy()[None, :]) / 1000.0
        order = np.argsort(dist, axis=1)[:, :TOP_K]
        inside = s["station_admin_dong_code"].value_counts().reindex(codes, fill_value=0).to_numpy()
        for r in range(TOP_K):
            idx = order[:, r]
            a = s.iloc[idx]
            frames.append(pd.DataFrame({
                "admin_dong_code": codes, "admin_dong_name": names, "admin_boundary_version": "SGIS_2025_2Q",
                "month": ym, "rank": r + 1, "stn_id": a["STN_ID"].to_numpy(), "station_name": a["STN_KO"].to_numpy(),
                "station_road_name": a["ROAD_NM"].to_numpy(), "station_type": a["STN_SP"].to_numpy(),
                "station_distance_km": dist[np.arange(len(codes)), idx].round(3), "station_ht_m": a["HT"].to_numpy(),
                "station_admin_dong_code": a["station_admin_dong_code"].to_numpy(), "station_count": inside}))
        print(f"{ym}: 노면 센서가 있는 도로기상 관측소 {len(s)}곳")

    m = pd.concat(frames, ignore_index=True)
    same = m["station_admin_dong_code"] == m["admin_dong_code"]
    m["is_estimated"] = ~same
    m["mapping_confidence"] = np.where(same, "high", np.where(m["station_distance_km"] <= MEDIUM_KM, "medium", "low"))
    m["spatial_mapping_method"] = "nearest_rep_point"
    m["processing_version"] = "map_road_v2"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m.sort_values(["admin_dong_code", "month", "rank"]).to_csv(OUT_DIR / "dong_station_map_road.csv", index=False,
                                                                 encoding="utf-8-sig")
    pd.concat(st_rows, ignore_index=True).to_csv(OUT_DIR / "station_dong_road.csv", index=False, encoding="utf-8-sig")
    r1 = m[m["rank"] == 1]
    print(f"\n1순위 거리(km) 중앙값: 2024-01 {r1[r1['month'] == '202401']['station_distance_km'].median():.1f}, "
          f"2025-12 {r1[r1['month'] == '202512']['station_distance_km'].median():.1f}")
    print(f"저장: {OUT_DIR}/dong_station_map_road.csv ({len(m):,}행), station_dong_road.csv")


if __name__ == "__main__":
    main()
