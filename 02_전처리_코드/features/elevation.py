"""
고도 변수 만들기 (Copernicus DEM GLO-90)

1. 타일을 한국 모자이크 1장으로 합침
2. 행정동별 고도: 평균·중앙·최고·최저·표준편차 + 대표점 고도
3. 관측소 고도: AWS·적설 관측소 좌표의 DEM 고도
   - 지점정보 고도(ht_m)가 있으면 그대로 쓰고, 없으면(적설 전용 관측소) DEM 고도로 채움
4. 매핑(행정동 × 월 × 1~3순위)마다 고도 차이 = 행정동 평균 고도 - 관측소 고도

참고: Copernicus DEM은 건물·나무 높이가 포함된 표면 고도(DSM)라
      도심·숲은 실제 지면보다 수 m~수십 m 높게 나올 수 있음

실행 (.venv 켜고 snow_project 폴더에서, 처음 한 번 pip install rasterio 필요):
    python src/features/elevation.py
출력 (data/silver/features/):
    dong_elevation.csv           행정동별 고도 (3,559행)
    station_elevation_aws.csv    AWS 관측소 버전별 고도
    station_elevation_snow.csv   적설 관측소 버전별 고도
    dong_station_elev.csv        AWS 매핑 × 고도 차이
    dong_station_elev_snow.csv   적설 매핑 × 고도 차이
"""
import glob
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
from rasterio.merge import merge
from shapely.geometry import mapping

DEM_DIR = Path("data/bronze/reference/dem/copernicus_glo90")
MOSAIC = DEM_DIR.parent / "korea_copernicus_glo90.tif"
BOUNDARY_GLOB = "data/bronze/reference/sgis_boundary_2025q2/bnd_dong_*.shp"
REP_POINTS = "data/silver/mapping/dong_rep_points.csv"
STATIONS = {
    "aws": "data/bronze/reference/stations/station_versions.csv",
    "snow": "data/bronze/reference/snow_stations/snow_station_versions.csv",
}
MAPS = {"aws": "data/silver/mapping/dong_station_map.csv",
        "snow": "data/silver/mapping/dong_station_map_snow.csv"}
OUT = Path("data/silver/features")
NODATA = -32767.0
ALL_MONTHS = [f"{y}{m:02d}" for y in (2024, 2025) for m in range(1, 13)]


def build_mosaic():
    if MOSAIC.exists():
        print(f"모자이크 있음: {MOSAIC}")
        return
    tiles = sorted(DEM_DIR.glob("*.tif"))
    if not tiles:
        raise SystemExit(f"{DEM_DIR} 에 타일이 없습니다. 먼저 python src/collect/fetch_dem.py 실행")
    srcs = [rasterio.open(p) for p in tiles]
    arr, transform = merge(srcs, nodata=NODATA)
    profile = {"driver": "GTiff", "dtype": arr.dtype, "count": 1, "crs": srcs[0].crs,
               "transform": transform, "height": arr.shape[1], "width": arr.shape[2],
               "nodata": NODATA, "compress": "deflate", "tiled": True,
               "blockxsize": 512, "blockysize": 512}
    with rasterio.open(MOSAIC, "w", **profile) as dst:
        dst.write(arr)
    for s in srcs:
        s.close()
    print(f"모자이크 저장: {MOSAIC} (타일 {len(tiles)}개, {arr.shape[2]}×{arr.shape[1]})")


def sample(src, lons, lats):
    vals = np.array([v[0] for v in src.sample(list(zip(lons, lats)))], dtype="float64")
    vals[vals == NODATA] = np.nan
    return vals


def dong_elevation(src):
    path = glob.glob(BOUNDARY_GLOB)[0]
    dong = gpd.read_file(path)
    dong["ADM_CD"] = dong["ADM_CD"].astype(str).str.zfill(8)
    geo = dong.to_crs(src.crs)
    rows = []
    for i, (code, name, geom) in enumerate(zip(geo["ADM_CD"], geo["ADM_NM"], geo.geometry)):
        stats = {"admin_dong_code": code, "admin_dong_name": name}
        v = np.array([])
        for touched in (False, True):   # 아주 작은 동은 격자 중심이 안 들어가서 all_touched로 다시
            try:
                data, _ = mask(src, [mapping(geom)], crop=True, filled=False, all_touched=touched)
                v = data[0].compressed().astype("float64")
                v = v[v != NODATA]
            except ValueError:
                v = np.array([])
            if v.size:
                break
        stats.update(dong_elev_mean_m=round(v.mean(), 1) if v.size else np.nan,
                     dong_elev_median_m=round(float(np.median(v)), 1) if v.size else np.nan,
                     dong_elev_max_m=round(v.max(), 1) if v.size else np.nan,
                     dong_elev_min_m=round(v.min(), 1) if v.size else np.nan,
                     dong_elev_std_m=round(v.std(), 1) if v.size else np.nan,
                     n_pixels=int(v.size))
        rows.append(stats)
        if (i + 1) % 500 == 0:
            print(f"  행정동 {i + 1}/{len(geo)}")
    out = pd.DataFrame(rows)

    rep = pd.read_csv(REP_POINTS, encoding="utf-8-sig", dtype={"admin_dong_code": str})
    pts = gpd.GeoSeries(gpd.points_from_xy(rep["rep_x"], rep["rep_y"]), crs=5179).to_crs(src.crs)
    rep["dong_rep_elev_m"] = np.round(sample(src, pts.x, pts.y), 1)
    out = out.merge(rep[["admin_dong_code", "dong_rep_elev_m"]], on="admin_dong_code", how="left")
    out.insert(2, "admin_boundary_version", "SGIS_2025_2Q")
    out["dem_source"] = "Copernicus DEM GLO-90"
    out.to_csv(OUT / "dong_elevation.csv", index=False, encoding="utf-8-sig")
    print(f"행정동 고도 {len(out)}개 (값 없음 {out['dong_elev_mean_m'].isna().sum()}개) → dong_elevation.csv")
    return out


def station_elevation(src, tag):
    st = pd.read_csv(STATIONS[tag], encoding="utf-8-sig",
                     dtype={"stn_id": str, "valid_from": str, "valid_to": str})
    st["dem_ht_m"] = np.round(sample(src, st["lon"], st["lat"]), 1)
    st["station_ht_final_m"] = st["ht_m"].where(st["ht_m"].notna(), st["dem_ht_m"])
    st["station_ht_source"] = np.where(st["ht_m"].notna(), "station_info", "dem")
    st["ht_minus_dem_m"] = (st["ht_m"] - st["dem_ht_m"]).round(1)
    st.to_csv(OUT / f"station_elevation_{tag}.csv", index=False, encoding="utf-8-sig")
    filled = (st["station_ht_source"] == "dem").sum()
    print(f"{tag} 관측소 버전 {len(st)}개, DEM으로 고도 채움 {filled}개 → station_elevation_{tag}.csv")
    d = st["ht_minus_dem_m"].dropna()
    if len(d):
        print(f"   지점정보 고도 - DEM 고도: 중앙값 {d.median():.1f}m, 절댓값 50m 넘는 곳 {(d.abs() > 50).sum()}개")
    return st


def mapping_elev_diff(st, dong, tag):
    rows = []
    for r in st.itertuples():
        for m in ALL_MONTHS:
            if r.valid_from <= m <= r.valid_to:
                rows.append((r.stn_id, m, r.station_ht_final_m, r.station_ht_source))
    ht = pd.DataFrame(rows, columns=["stn_id", "month", "station_ht_final_m", "station_ht_source"])
    m = pd.read_csv(MAPS[tag], encoding="utf-8-sig",
                    dtype={"admin_dong_code": str, "stn_id": str, "month": str})
    m = m[["admin_dong_code", "admin_dong_name", "admin_boundary_version", "month", "rank",
           "stn_id", "station_name", "station_distance_km"]]
    m = m.merge(ht, on=["stn_id", "month"], how="left")
    m = m.merge(dong[["admin_dong_code", "dong_elev_mean_m", "dong_elev_max_m", "dong_rep_elev_m"]],
                on="admin_dong_code", how="left")
    m["elev_diff_m"] = (m["dong_elev_mean_m"] - m["station_ht_final_m"]).round(1)
    sfx = "" if tag == "aws" else f"_{tag}"
    m.to_csv(OUT / f"dong_station_elev{sfx}.csv", index=False, encoding="utf-8-sig")
    r1 = m[m["rank"] == 1]["elev_diff_m"]
    print(f"{tag} 매핑 × 고도 차이 {len(m):,}행 → dong_station_elev{sfx}.csv")
    print(f"   1순위 고도 차이(행정동 - 관측소): 중앙값 {r1.median():.1f}m, "
          f"200m 넘게 높은 행정동-월 {(r1 > 200).sum()}개, 값 없음 {r1.isna().sum()}개")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    build_mosaic()
    with rasterio.open(MOSAIC) as src:
        dong = dong_elevation(src)
        for tag in ("aws", "snow"):
            st = station_elevation(src, tag)
            mapping_elev_diff(st, dong, tag)
    print(f"\n완료: {OUT}")


if __name__ == "__main__":
    main()
