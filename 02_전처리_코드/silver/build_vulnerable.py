"""
Silver: 결빙 취약 구간·대설 취약 구간 → 행정동 (시간에 따라 안 바뀌는 고정 자료)

    python src/silver/build_vulnerable.py          # geopandas 필요 (build_labels.py ex_accident 와 같은 환경)

입력: data/bronze/reference/icing_vulnerable/공공데이터포털_행정안전부_결빙취약구간(상습결빙구간)_20260811.csv
      data/bronze/reference/snow_vulnerable/snow_vulnerable_sections.csv      (한국도로공사, 노선·이정만 있음)
      data/bronze/labels/ex_accident_weather/*.csv                          (노선·이정·좌표 → 이정 위치 추정용)
      data/bronze/reference/sgis_boundary_2025q2/bnd_dong_*.shp
출력: data/silver/features/dong_vulnerable.csv            행정동 3,559행 (구간 수)
      data/silver/features/icing_vulnerable_mapped.csv     구간마다 연결한 행정동·제외 이유
      data/silver/features/snow_vulnerable_mapped.csv      구간마다 추정 좌표·행정동·제외 이유
      data/silver/features/vulnerable_validation.csv

=== 결빙 취약 구간 (행정안전부) ===
    - 삭제여부 = Y 는 제외 (현재 지정이 풀린 구간)
    - 최초등록일자가 2026년 이후면 제외 (분석 기간 2024~2025년 뒤에 지정)
    - 시점·종점 좌표가 국내 범위(경도 124~132, 위도 33~39) 밖이면 제외 (예: 1.0 같은 잘못 입력)
    - 구간 중간점(시점·종점 평균, 종점이 없으면 시점)이 들어가는 행정동에 1개로 셈
    - 총길이는 단위가 적혀 있지 않아 쓰지 않음
=== 대설 취약 구간 (한국도로공사) ===
    - 좌표가 없어 고속도로 사고 자료(2023~2025, 노선·이정·좌표)로 이정 위치를 추정
      같은 노선에서 앞뒤 사고 이정이 모두 5km 안에 있으면 그 사이를 직선 보간,
      아니면 2km 안의 가장 가까운 사고 이정 좌표, 그것도 없으면 연결 실패
    - 시점·종점·중간 이정의 추정 위치가 지나는 행정동마다 1개로 셈
      (시점 > 종점이거나 길이가 20km 넘으면 오입력으로 보고 시점만 사용)
    - 고속도로가 지나지 않는 행정동은 0 (취약 구간 없음)
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

B, S = Path("data/bronze"), Path("data/silver")
OUT = S / "features"
LON, LAT = (124, 132), (33, 39)
# 대설 취약 구간과 사고 자료의 노선 이름이 다른 경우 (같은 노선)
ROUTE_ALIAS = {"새만금포항선(대구~포항)": "대구포항선"}


def in_korea(lon, lat):
    return lon.between(*LON) & lat.between(*LAT)


def icing():
    f = glob.glob(str(B / "reference/icing_vulnerable/*결빙취약구간*.csv"))[0]
    d = pd.read_csv(f, encoding="utf-8-sig", dtype=str)
    num = lambda c: pd.to_numeric(d[c], errors="coerce")
    slon, slat, elon, elat = num("시점 경도"), num("시점 위도"), num("종점 경도"), num("종점 위도")
    s_ok, e_ok = in_korea(slon, slat), in_korea(elon, elat)
    d["lon"] = np.where(s_ok & e_ok, (slon + elon) / 2, np.where(s_ok, slon, elon))
    d["lat"] = np.where(s_ok & e_ok, (slat + elat) / 2, np.where(s_ok, slat, elat))
    d["exclude_reason"] = np.select(
        [d["삭제여부"].eq("Y"), d["최초등록일자"].str[:4] >= "2026", ~(s_ok | e_ok)],
        ["deleted", "registered_after_2025", "bad_coordinates"], "")
    for c in ["admin_dong_code", "admin_dong_name", "distance_to_dong_km"]:
        d[c] = pd.Series(np.nan, index=d.index, dtype=object)
    return d


def km_points(acc):
    """노선별 (이정 km, 위도, 경도) 표. 사고 자료는 X좌표 = 위도, Y좌표 = 경도 (이름과 반대)"""
    a = pd.DataFrame({"route": acc["사고노선"].str.strip(), "km": pd.to_numeric(acc["사고발생이정"], errors="coerce"),
                      "lat": pd.to_numeric(acc["X좌표"], errors="coerce"), "lon": pd.to_numeric(acc["Y좌표"], errors="coerce")})
    a = a.dropna()
    a = a[in_korea(a["lon"], a["lat"])]
    return {r: g.groupby("km")[["lat", "lon"]].mean().sort_index() for r, g in a.groupby("route")}


def locate(pts, route, km):
    """이정 km 의 위치 추정 → (lat, lon, method, gap_km)"""
    g = pts.get(route)
    if g is None or pd.isna(km):
        return np.nan, np.nan, "no_route", np.nan
    k = g.index.values
    lo, hi = k[k <= km], k[k >= km]
    if len(lo) and len(hi) and km - lo[-1] <= 5 and hi[0] - km <= 5:
        a, b = lo[-1], hi[0]
        w = 0 if b == a else (km - a) / (b - a)
        p = g.loc[a] * (1 - w) + g.loc[b] * w
        return p["lat"], p["lon"], "interpolated", round(max(km - a, b - km), 3)
    near = k[np.abs(k - km).argmin()]
    if abs(near - km) <= 2:
        return g.loc[near, "lat"], g.loc[near, "lon"], "nearest_post", round(abs(near - km), 3)
    return np.nan, np.nan, "too_far", round(abs(near - km), 3)


def snow_vulnerable():
    s = pd.read_csv(B / "reference/snow_vulnerable/snow_vulnerable_sections.csv", dtype=str)
    acc = pd.concat([pd.read_csv(f, encoding="cp949", dtype=str) for f in glob.glob(str(B / "labels/ex_accident_weather/*.csv"))])
    pts = km_points(acc)
    rows = []
    for i, r in s.iterrows():
        a, b = pd.to_numeric(r["stpn"], errors="coerce"), pd.to_numeric(r["enpt"], errors="coerce")
        bad = pd.isna(b) or b < a or b - a > 20
        kms = [a] if bad else sorted({a, round((a + b) / 2, 3), b})
        for kpos in kms:
            route = str(r["routeNm"]).strip()
            lat, lon, how, gap = locate(pts, ROUTE_ALIAS.get(route, route), kpos)
            rows.append({"section_no": i + 1, "route": r["routeNm"], "branch": r["brof"], "start_km": r["stpn"],
                         "end_km": r["enpt"], "point_km": kpos, "km_input_suspect": bad, "lat": lat, "lon": lon,
                         "locate_method": how, "nearest_post_gap_km": gap, "reason": r["slcnReason"]})
    return pd.DataFrame(rows)


def to_dong(df, dong):
    import geopandas as gpd
    ok = df["lat"].notna()
    pts = gpd.GeoDataFrame(df[ok], geometry=gpd.points_from_xy(df.loc[ok, "lon"], df.loc[ok, "lat"]), crs=4326).to_crs(5179)
    j = gpd.sjoin_nearest(pts, dong[["ADM_CD", "ADM_NM", "geometry"]], how="left", distance_col="_d")
    j = j[~j.index.duplicated(keep="first")]
    df.loc[ok, "admin_dong_code"] = j["ADM_CD"]
    df.loc[ok, "admin_dong_name"] = j["ADM_NM"]
    df.loc[ok, "distance_to_dong_km"] = (j["_d"] / 1000).round(3)
    return df


def main():
    import geopandas as gpd
    dong = gpd.read_file(glob.glob(str(B / "reference/sgis_boundary_2025q2/bnd_dong_*.shp"))[0])
    if dong.crs is None or dong.crs.to_epsg() != 5179:
        dong = dong.to_crs(5179)
    dong["ADM_CD"] = dong["ADM_CD"].astype(str).str.zfill(8)
    OUT.mkdir(parents=True, exist_ok=True)

    ic = icing()
    use = ic["exclude_reason"] == ""
    m = to_dong(ic.loc[use].copy(), dong)
    ic.loc[use, ["admin_dong_code", "admin_dong_name", "distance_to_dong_km"]] = m[["admin_dong_code", "admin_dong_name", "distance_to_dong_km"]]
    keep_cols = ["일련번호", "관리청명", "도로(노선)명", "도로분류명", "취약유형명", "구간명", "시점 경도", "시점 위도",
                 "종점 경도", "종점 위도", "삭제여부", "최초등록일자", "lon", "lat", "exclude_reason",
                 "admin_dong_code", "admin_dong_name", "distance_to_dong_km"]
    ic[keep_cols].to_csv(OUT / "icing_vulnerable_mapped.csv", index=False, encoding="utf-8-sig")

    sv = to_dong(snow_vulnerable(), dong)
    sv.to_csv(OUT / "snow_vulnerable_mapped.csv", index=False, encoding="utf-8-sig")

    base = pd.DataFrame({"admin_dong_code": dong["ADM_CD"], "admin_dong_name": dong["ADM_NM"]})
    icn = ic[use].groupby("admin_dong_code").size().rename("icing_vulnerable_count")
    svn = sv.dropna(subset=["admin_dong_code"]).drop_duplicates(["section_no", "admin_dong_code"]) \
            .groupby("admin_dong_code").size().rename("snow_vulnerable_count")
    out = base.join(icn, on="admin_dong_code").join(svn, on="admin_dong_code")
    for c in ["icing_vulnerable_count", "snow_vulnerable_count"]:
        out[c] = out[c].fillna(0).astype(int)
    out["snow_vulnerable_flag"] = (out["snow_vulnerable_count"] > 0).astype(int)
    out["admin_boundary_version"] = "SGIS_2025_2Q"
    out["source_note"] = "결빙: 행안부 결빙취약구간 2026-08-11 기준(2026년 등록·삭제 제외), 대설: 도로공사 대설취약구간(이정 → 사고 좌표로 위치 추정)"
    out.to_csv(OUT / "dong_vulnerable.csv", index=False, encoding="utf-8-sig")

    sec = sv.groupby("section_no").agg(mapped=("admin_dong_code", lambda v: v.notna().any()))
    v = pd.DataFrame([{
        "icing_rows": len(ic), "icing_used": int(use.sum()),
        **{f"icing_excluded_{k}": int((ic["exclude_reason"] == k).sum()) for k in ["deleted", "registered_after_2025", "bad_coordinates"]},
        "icing_dongs": int((out["icing_vulnerable_count"] > 0).sum()),
        "snow_sections": int(sv["section_no"].nunique()), "snow_sections_mapped": int(sec["mapped"].sum()),
        "snow_points": len(sv), **{f"snow_points_{k}": int((sv["locate_method"] == k).sum())
                                   for k in ["interpolated", "nearest_post", "too_far", "no_route"]},
        "snow_dongs": int(out["snow_vulnerable_flag"].sum()), "dongs": len(out)}])
    v.to_csv(OUT / "vulnerable_validation.csv", index=False, encoding="utf-8-sig")
    print(v.T.to_string(header=False))


if __name__ == "__main__":
    main()
