"""
Gold 준비: 행정동 고정 자료 표 (시간에 따라 안 바뀌는 값, 행정동 3,559행)

    python src/gold/build_static_features.py

입력: data/silver/features/dong_elevation.csv   (고도, Copernicus DEM)
      data/silver/features/dong_vulnerable.csv  (결빙·대설 취약 구간 수)
      data/silver/mapping/dong_rep_points.csv   (행정동 대표점, EPSG:5179 미터 좌표)
      data/silver/features/dong_exposure.csv    (노출 자료: 농가 수 등, 11/27 추가, 파일이 있으면 붙임)
출력: data/gold/static/dong_static.csv, validation.csv

- 대표점 미터 좌표 → 위도·경도 (WGS84/GRS80, EPSG:5179 역변환, Snyder 횡메르카토르 공식)
  검증: 관측소 표(station_dong.csv)의 미터 좌표를 같은 식으로 바꿔 원래 위경도와 비교
- Feature 표에서는 행정동 코드로 붙여 모든 시각에 같은 값
- 경계 기준: admin_code_reference_date·admin_boundary_valid_from = 2025-06-30, valid_to = 빈 값 (11/28 추가)
  분석 기간(2024~2025)의 모든 시점에 이 한 판을 씀 (그 사이 행정동 개편은 연계표로 처리, 노션 3-3)
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

S, G = Path("data/silver"), Path("data/gold")
A, F = 6378137.0, 1 / 298.257222101            # GRS80
K0, LAT0, LON0, FE, FN = 0.9996, math.radians(38), math.radians(127.5), 1_000_000.0, 2_000_000.0


def _m(phi, e2):
    e4, e6 = e2 * e2, e2 ** 3
    return A * ((1 - e2 / 4 - 3 * e4 / 64 - 5 * e6 / 256) * phi - (3 * e2 / 8 + 3 * e4 / 32 + 45 * e6 / 1024) * np.sin(2 * phi)
                + (15 * e4 / 256 + 45 * e6 / 1024) * np.sin(4 * phi) - (35 * e6 / 3072) * np.sin(6 * phi))


def tm_to_lonlat(x, y):
    e2 = 2 * F - F * F
    ep2 = e2 / (1 - e2)
    m = _m(LAT0, e2) + (np.asarray(y) - FN) / K0
    mu = m / (A * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    p1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * np.sin(2 * mu) + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * np.sin(4 * mu)
          + (151 * e1 ** 3 / 96) * np.sin(6 * mu) + (1097 * e1 ** 4 / 512) * np.sin(8 * mu))
    c1, t1 = ep2 * np.cos(p1) ** 2, np.tan(p1) ** 2
    n1 = A / np.sqrt(1 - e2 * np.sin(p1) ** 2)
    r1 = A * (1 - e2) / (1 - e2 * np.sin(p1) ** 2) ** 1.5
    d = (np.asarray(x) - FE) / (n1 * K0)
    lat = p1 - (n1 * np.tan(p1) / r1) * (d ** 2 / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1 ** 2 - 9 * ep2) * d ** 4 / 24
                                         + (61 + 90 * t1 + 298 * c1 + 45 * t1 ** 2 - 252 * ep2 - 3 * c1 ** 2) * d ** 6 / 720)
    lon = LON0 + (d - (1 + 2 * t1 + c1) * d ** 3 / 6 + (5 - 2 * c1 + 28 * t1 - 3 * c1 ** 2 + 8 * ep2 + 24 * t1 ** 2) * d ** 5 / 120) / np.cos(p1)
    return np.degrees(lon), np.degrees(lat)


def main():
    rd = dict(dtype={"admin_dong_code": str}, encoding="utf-8-sig")
    rep = pd.read_csv(S / "mapping/dong_rep_points.csv", **rd)
    elev = pd.read_csv(S / "features/dong_elevation.csv", **rd)
    vul = pd.read_csv(S / "features/dong_vulnerable.csv", **rd)

    # 좌표 변환 검증: 관측소 미터 좌표 → 위경도 vs 원래 위경도
    st = pd.read_csv(S / "mapping/station_dong.csv", encoding="utf-8-sig")
    lo, la = tm_to_lonlat(st["x"], st["y"])
    err_m = np.hypot((lo - st["lon"]) * 111320 * np.cos(np.radians(st["lat"])), (la - st["lat"]) * 110540)

    rep["admin_centroid_longitude"], rep["admin_centroid_latitude"] = tm_to_lonlat(rep["rep_x"], rep["rep_y"])
    rep[["admin_centroid_longitude", "admin_centroid_latitude"]] = rep[["admin_centroid_longitude", "admin_centroid_latitude"]].round(6)
    out = (rep[["admin_dong_code", "admin_dong_name", "admin_centroid_latitude", "admin_centroid_longitude", "rep_x", "rep_y"]]
           .merge(elev.drop(columns=["admin_dong_name", "admin_boundary_version"], errors="ignore"), on="admin_dong_code", how="left")
           .merge(vul[["admin_dong_code", "icing_vulnerable_count", "snow_vulnerable_count", "snow_vulnerable_flag"]],
                  on="admin_dong_code", how="left"))
    exp_path = S / "features/dong_exposure.csv"
    if exp_path.exists():
        exp = pd.read_csv(exp_path, **rd)
        keep = [c for c in exp.columns if c.startswith(("farm_", "livestock_")) and c not in
                ("farm_source", "farm_source_record_id", "livestock_source", "livestock_period")]  # 설명 글자 칸은 정의서에만
        out = out.merge(exp[["admin_dong_code"] + keep], on="admin_dong_code", how="left")
    fm_path = S / "features/dong_farmmap.csv"          # 팜맵 농경지·시설 면적 (11/28, build_farmmap.py)
    if fm_path.exists():
        fm = pd.read_csv(fm_path, **rd)
        keep = [c for c in fm.columns if c.startswith("farmmap_") and c != "farmmap_source"]
        out = out.merge(fm[["admin_dong_code"] + keep], on="admin_dong_code", how="left")
    out = out.rename(columns={"dong_elev_mean_m": "elevation_mean_m", "dong_elev_median_m": "elevation_median_m",
                              "dong_elev_max_m": "elevation_max_m", "dong_elev_min_m": "elevation_min_m",
                              "dong_elev_std_m": "elevation_std_m", "dong_rep_elev_m": "elevation_rep_point_m",
                              "n_pixels": "elevation_n_pixels"})
    out.insert(2, "admin_boundary_version", "SGIS_2025_2Q")
    # 가이드라인 3장: 행정동 코드표·경계의 기준일과 유효 기간 (SGIS 2025년 2분기 = 2025-06-30 기준, 다음 판이 나오기 전까지 유효)
    out.insert(3, "admin_code_reference_date", "2025-06-30")
    out.insert(4, "admin_boundary_valid_from", "2025-06-30")
    out.insert(5, "admin_boundary_valid_to", "")
    out["processing_version"] = "gold_v1"
    (G / "static").mkdir(parents=True, exist_ok=True)
    out.to_csv(G / "static/dong_static.csv", index=False, encoding="utf-8-sig")

    v = {"dongs": len(out), "dong_code_unique": bool(out["admin_dong_code"].is_unique),
         "missing_elevation": int(out["elevation_mean_m"].isna().sum()),
         "missing_vulnerable": int(out["icing_vulnerable_count"].isna().sum()),
         "lat_range": f"{out['admin_centroid_latitude'].min():.3f}~{out['admin_centroid_latitude'].max():.3f}",
         "lon_range": f"{out['admin_centroid_longitude'].min():.3f}~{out['admin_centroid_longitude'].max():.3f}",
         "coord_check_station_max_err_m": round(float(err_m.max()), 2), "coord_check_station_median_err_m": round(float(np.median(err_m)), 3),
         "icing_total": int(out["icing_vulnerable_count"].sum()), "snow_vulnerable_dongs": int(out["snow_vulnerable_flag"].sum()),
         "farm_household_missing": int(out["farm_household_count"].isna().sum()) if "farm_household_count" in out else "no file"}
    pd.DataFrame([v]).to_csv(G / "static/validation.csv", index=False, encoding="utf-8-sig")
    print(pd.Series(v).to_string())
    print(out.head(3).T.to_string())


if __name__ == "__main__":
    main()
