"""
Silver 2단계: 행정동 × 시각 표 (1~3순위 관측소 거리 가중 평균, 11/18 결정: 모든 행정동)

입력: data/silver/<source>/<item>/station/<item>_<YYYYMM>.parquet   (build_station.py 결과)
      관측소 좌표·운영 기간  기상: data/silver/mapping/station_dong.csv
                             적설: data/silver/mapping/station_dong_snow.csv
                             노면: data/silver/mapping/station_dong_road.csv (build_road_map.py)
      행정동 대표점          data/silver/mapping/dong_rep_points.csv (SGIS 2025년 2분기, EPSG:5179)
      → 달마다, 변수마다 "그 달 그 변수 값이 한 번이라도 있는 관측소" 중 대표점에서 가까운 1~3순위
        (예: 기압 센서가 없는 관측소는 기압 1~3순위에서 빠짐)
출력: data/silver/<source>/<item>/dong/<item>_<YYYYMM>.parquet
      data/silver/<source>/<item>/dong/validation.csv

계산 (변수마다, 시각마다):
    - 그 달 1~3순위 관측소 중 그 시각 값이 있는 관측소만 사용
    - 가중치 = 1 ÷ 거리, 값 = Σ(가중치 × 값) ÷ Σ가중치
      예: 관측소 2(거리 2km, 값 a), 관측소 3(거리 3km, 값 b) → 3/5 a + 2/5 b
    - 거리 0km 관측소에 값이 있으면 그 값 그대로
    - 풍향(WD)은 평균 내지 않고 값이 있는 가장 가까운 관측소 값
    - 세 관측소 모두 값이 없으면 빈 값 (0 으로 채우지 않음)
    - 1단계에서 센서 이상으로 표시된 값(qc_reason: 적설 급변·센서 0 구간(dropout_zero)·여름 적설, 노면상태 코드 0)은 평균에서 뺌

변수 이름: 가이드라인 6장 표준 이름으로 바꿈 (예: 적설 tot SD → snow_depth_cm, RN_HR1 → precipitation_1h_mm)
    기온·습도·풍속(정시값 / 60분 평균)은 교수님 답을 받을 때까지 원본 이름 그대로 (TA, TA_AVG, HM, HM_AVG, WS, WS1_AVG)

함께 남기는 칸 (변수마다): <변수>_station_count (쓴 관측소 수), <변수>_station_distance_km (쓴 관측소 중 가장 가까운 거리),
    <변수>_is_estimated (행정동 안 관측소 값만 쓴 경우 False)
행 공통: admin_dong_code, admin_dong_name, admin_boundary_version, observed_at, available_at, source_dataset,
    spatial_mapping_method, mapping_source, station_admin_dong_code (1순위 관측소 소재 행정동),
    mapping_confidence (1순위 관측소 기준), processing_version

사용법 (.venv 켜고 snow_project 폴더에서, build_station.py 를 먼저 실행):
    python src/silver/build_dong.py weather TA --months 202401-202401
    python src/silver/build_dong.py weather TA HM PS
    python src/silver/build_dong.py snow tot day 3hr 24h
    python src/silver/build_dong.py road road_obs        # 노면: build_road_map.py 먼저, 가장 가까운 관측소 값
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

DONG_VARS = {
    ("weather", "TA"): ["TA", "TA_AVG", "TA_MAX", "TA_MIN"],
    ("weather", "HM"): ["HM", "HM_AVG"],
    ("weather", "PS"): ["PA", "PS"],
    ("weather", "WD"): ["WD", "WS", "WS1_AVG", "WS_INS_MAX"],
    ("weather", "RN"): ["RN_HR1", "RN_DAY"],
    ("snow", "tot"): ["SD"],
    ("snow", "day"): ["SD"],
    ("snow", "3hr"): ["SD"],
    ("snow", "24h"): ["SD"],
    ("road", "road_obs"): ["TR1", "SFS"],
}
# 가이드라인 6장 표준 이름 ("아래 표의 표준명은 과제에서 구축할 Silver/Gold 스키마")
# 정해진 것만 바꾸고, 교수님 답을 기다리는 것(정시값 / 60분 평균)은 원본 이름 그대로 둠
STANDARD_NAME = {
    ("snow", "tot", "SD"): "snow_depth_cm",
    ("snow", "day", "SD"): "new_snow_day_cm",
    ("snow", "3hr", "SD"): "new_snow_3h_cm",
    ("snow", "24h", "SD"): "new_snow_24h_cm",
    ("weather", "RN", "RN_HR1"): "precipitation_1h_mm",
    ("weather", "WD", "WD"): "wind_direction_deg",
    ("weather", "WD", "WS_INS_MAX"): "wind_gust_max_ms",
    ("weather", "PS", "PA"): "station_pressure_hpa",
    ("weather", "PS", "PS"): "sea_level_pressure_hpa",
    ("road", "road_obs", "TR1"): "road_surface_temperature_c",
    ("road", "road_obs", "SFS"): "road_surface_state",
}
NEAREST_SOURCES = {"road"}     # 노면: 고속도로 관측소라 가장 가까운 관측소 값 + 거리 (교수님 답 전까지)
NEAREST_ONLY = {"WD"}          # 각도라 평균 내지 않음
# 관측소 좌표 (EPSG:5179 m) 와 운영 기간: 달마다, 변수마다 "그 달 그 변수 값이 있는 관측소" 중 1~3순위를 고름
COORD_FILE = {"weather": "station_dong.csv", "snow": "station_dong_snow.csv",
              "road": "station_dong_road.csv"}           # 노면 표는 build_road_map.py 로 만듦
MEDIUM_KM = 10.0
VALIDATION_COLS = ["month", "dongs", "hours", "output_rows", "stations_by_var", "stations_without_coords",
                   "no_station_value_by_var", "excluded_suspect_by_var", "processing_version", "built_at"]


def load_coords(silver, source):
    c = pd.read_csv(Path(silver) / "mapping" / COORD_FILE[source], dtype=str, encoding="utf-8-sig")
    c = c.rename(columns={"stn_id": "station_id", "STN_ID": "station_id"})
    c["x"], c["y"] = pd.to_numeric(c["x"]), pd.to_numeric(c["y"])
    return c


def month_coords(coords, ym):
    if "month" in coords.columns:                                   # 노면: 달마다 따로
        c = coords[coords["month"] == ym]
    else:                                                           # 기상·적설: 운영 기간
        c = coords[(coords["valid_from"] <= ym) & (coords["valid_to"] >= ym)]
    return c.drop_duplicates("station_id", keep="last").reset_index(drop=True)


def top3(rep, cand):
    """행정동 대표점마다 cand 관측소 중 가까운 1~3순위 (거리 km)."""
    dist = np.hypot(rep["rep_x"].to_numpy()[:, None] - cand["x"].to_numpy()[None, :],
                    rep["rep_y"].to_numpy()[:, None] - cand["y"].to_numpy()[None, :]) / 1000.0
    k = min(3, len(cand))
    order = np.argsort(dist, axis=1)[:, :k]
    rows = []
    for r in range(k):
        idx = order[:, r]
        rows.append(pd.DataFrame({
            "admin_dong_code": rep["admin_dong_code"].to_numpy(), "rank": r + 1,
            "station_id": cand["station_id"].to_numpy()[idx],
            "station_distance_km": dist[np.arange(len(rep)), idx].round(3),
            "station_admin_dong_code": cand["station_admin_dong_code"].fillna("").to_numpy()[idx]}))
    m = pd.concat(rows, ignore_index=True)
    m["in_dong"] = m["station_admin_dong_code"] == m["admin_dong_code"]
    return m


def nearest_any(rep, cand, st, var, hours, chunk=200):
    """노면용: 시각마다 '그 시각 값이 있는 관측소 중 가장 가까운 곳' 의 값 (1~3순위에 묶이지 않음).
    관측소가 달 중간에 새로 생기거나 멈춰도, 그 시각에 값이 있는 다음 관측소로 채움."""
    sids = cand["station_id"].to_numpy()
    dist = np.hypot(rep["rep_x"].to_numpy()[:, None] - cand["x"].to_numpy()[None, :],
                    rep["rep_y"].to_numpy()[:, None] - cand["y"].to_numpy()[None, :]) / 1000.0
    order = np.argsort(dist, axis=1)                                         # 행정동 × 관측소 (가까운 순)
    piv = (st[["station_id", "observed_at", var]].assign(observed_at=st["observed_at"].astype(str))
           .pivot_table(index="station_id", columns="observed_at", values=var, aggfunc="first")
           .reindex(index=sids, columns=hours))
    vals = piv.to_numpy(dtype=float)                                         # 관측소 × 시각
    avail = ~np.isnan(vals)
    D, H = len(rep), len(hours)
    out_v = np.full((D, H), np.nan); out_d = np.full((D, H), np.nan); out_s = np.full((D, H), -1)
    for a in range(0, D, chunk):
        o = order[a:a + chunk]                                               # c × S
        av = avail[o]                                                        # c × S × H
        has = av.any(axis=1)                                                 # c × H
        first = av.argmax(axis=1)                                            # c × H (o 안의 위치)
        sidx = np.take_along_axis(o, first, axis=1)                          # c × H (관측소 번호)
        v = vals[sidx, np.arange(H)[None, :]]
        dd = dist[np.arange(a, a + len(o))[:, None], sidx]
        out_v[a:a + len(o)] = np.where(has, v, np.nan)
        out_d[a:a + len(o)] = np.where(has, dd, np.nan)
        out_s[a:a + len(o)] = np.where(has, sidx, -1)
    sdong = cand["station_admin_dong_code"].fillna("").to_numpy()
    codes = rep["admin_dong_code"].to_numpy()
    in_dong = np.where(out_s >= 0, sdong[np.clip(out_s, 0, None)] == codes[:, None], False)
    idx = pd.MultiIndex.from_product([codes, hours], names=["admin_dong_code", "observed_at"])
    return pd.DataFrame({var: out_v.ravel(), f"{var}_station_count": (out_s >= 0).astype(int).ravel(),
                         f"{var}_station_distance_km": np.round(out_d, 3).ravel(),
                         f"{var}_is_estimated": ~in_dong.ravel()}, index=idx)


def interpolate(long, var, nearest=False):
    """long: 행정동 × 시각 × 관측소(1~3순위) 행. var 값이 있는 관측소만으로 계산."""
    d = long[["admin_dong_code", "observed_at", "rank", "station_distance_km", "in_dong", var]]
    d = d[d[var].notna()]
    keys = ["admin_dong_code", "observed_at"]
    if nearest or var in NEAREST_ONLY:
        first = d.sort_values("rank").groupby(keys, sort=False).head(1).set_index(keys)
        n = d.groupby(keys).size()
        out = pd.DataFrame({var: first[var], f"{var}_station_count": 1,
                            f"{var}_station_distance_km": first["station_distance_km"],
                            f"{var}_is_estimated": ~first["in_dong"]})
        out[f"{var}_station_count"] = n.reindex(out.index).clip(upper=1)
        return out
    zero = d["station_distance_km"] <= 0
    w = np.where(zero, 0.0, 1.0 / d["station_distance_km"].where(~zero, 1.0))
    tmp = pd.DataFrame({k: d[k].values for k in keys})
    tmp["wv"], tmp["w"] = w * d[var].values, w
    tmp["zv"], tmp["z"] = np.where(zero, d[var].values, 0.0), zero.astype(int).values
    tmp["dist"], tmp["in_dong"] = d["station_distance_km"].values, d["in_dong"].values
    g = tmp.groupby(keys, sort=False).agg(wv=("wv", "sum"), w=("w", "sum"), zv=("zv", "sum"), z=("z", "sum"),
                                          n=("w", "size"), dist=("dist", "min"), all_in=("in_dong", "min"))
    val = np.where(g["z"] > 0, g["zv"] / g["z"].where(g["z"] > 0, 1), g["wv"] / g["w"].where(g["w"] > 0, np.nan))
    used = np.where(g["z"] > 0, g["z"], g["n"])
    return pd.DataFrame({var: val, f"{var}_station_count": used, f"{var}_station_distance_km": g["dist"],
                         f"{var}_is_estimated": ~g["all_in"].astype(bool)}, index=g.index)


def build_month(source, item, ym, rep, coords, args):
    st = C.read_table(Path(args.silver) / source / item / "station" / f"{item}_{ym}")
    if st is None:
        print(f"{ym}: 관측소 Silver 없음 (build_station.py 먼저), 건너뜀")
        return
    vars_ = [v for v in DONG_VARS[(source, item)] if v in st.columns]
    for v in vars_:
        st[v] = pd.to_numeric(st[v], errors="coerce")
    excluded = {}
    if "qc_reason" in st.columns:                     # 센서 이상으로 표시된 값은 평균에서 뺌 (관측소 표에는 그대로)
        rs = st["qc_reason"].fillna("").astype(str)
        for reason, var in C.EXCLUDE_FROM_DONG.items():
            if var in vars_:
                m = (rs == reason) & st[var].notna()
                excluded[var] = excluded.get(var, 0) + int(m.sum())
                st.loc[m, var] = np.nan
    st["station_id"] = st["station_id"].astype(str)
    mc = month_coords(coords, ym)
    no_coord = sorted(set(st["station_id"]) - set(mc["station_id"]))
    hours = sorted(st["observed_at"].astype(str).unique())
    grid = pd.MultiIndex.from_product([rep["admin_dong_code"].tolist(), hours], names=["admin_dong_code", "observed_at"])
    out = pd.DataFrame(index=grid)
    no_value, n_st, first = {}, {}, None
    for v in vars_:
        has = set(st.loc[st[v].notna(), "station_id"])          # 그 달 이 변수 값이 한 번이라도 있는 관측소
        cand = mc[mc["station_id"].isin(has)]
        n_st[v] = len(cand)
        if cand.empty:
            r = pd.DataFrame(index=grid, columns=[v, f"{v}_station_count", f"{v}_station_distance_km", f"{v}_is_estimated"])
        else:
            mp = top3(rep, cand)
            if first is None:
                first = mp[mp["rank"] == 1].set_index("admin_dong_code")
            if source in NEAREST_SOURCES:                    # 노면: 시각마다 값 있는 가장 가까운 관측소
                r = nearest_any(rep, cand, st, v, hours).reindex(grid)
            else:
                long = mp.merge(st[["station_id", "observed_at", v]], on="station_id", how="inner")
                r = interpolate(long, v).reindex(grid)
        r[f"{v}_station_count"] = pd.to_numeric(r[f"{v}_station_count"]).fillna(0).astype(int)
        no_value[v] = int((r[f"{v}_station_count"] == 0).sum())
        out = out.join(r)
    out = out.reset_index()
    out.insert(1, "admin_dong_name", out["admin_dong_code"].map(rep.set_index("admin_dong_code")["admin_dong_name"]))
    out.insert(2, "admin_boundary_version", "SGIS_2025_2Q")
    out.insert(4, "available_at", out["observed_at"])          # 11/18 결정: 관측 시각과 같음
    out.insert(5, "source_dataset", f"{source}/{item}")
    out.insert(6, "spatial_mapping_method", "nearest" if source in NEAREST_SOURCES else "idw_top3")
    out.insert(7, "mapping_source", f"data/silver/mapping/{COORD_FILE[source]} + dong_rep_points.csv " +
               ("(시각마다 값 있는 가장 가까운 관측소)" if source in NEAREST_SOURCES else "(변수마다 값 있는 관측소 1~3순위)"))
    if first is not None:                                       # 첫 변수 1순위 관측소 기준
        conf = np.where(first["in_dong"], "high", np.where(first["station_distance_km"] <= MEDIUM_KM, "medium", "low"))
        out.insert(8, "station_admin_dong_code", out["admin_dong_code"].map(first["station_admin_dong_code"]))
        out.insert(9, "mapping_confidence", out["admin_dong_code"].map(pd.Series(conf, index=first.index)))
    out["processing_version"] = C.PROCESSING_VERSION
    # 변수 이름 → 가이드라인 표준 이름 (딸린 칸 _station_count 등도 같이)
    ren = {}
    for v in vars_:
        std = STANDARD_NAME.get((source, item, v))
        if std:
            ren.update({v: std, f"{v}_station_count": f"{std}_station_count",
                        f"{v}_station_distance_km": f"{std}_station_distance_km", f"{v}_is_estimated": f"{std}_is_estimated"})
    out = out.rename(columns=ren)

    base = Path(args.silver) / source / item / "dong"
    C.write_table(out, base / f"{item}_{ym}", args.format)
    row = {"month": ym, "dongs": out["admin_dong_code"].nunique(), "hours": len(hours), "output_rows": len(out),
           "stations_by_var": " ".join(f"{k}={v}" for k, v in n_st.items()),
           "stations_without_coords": " ".join(no_coord),
           "no_station_value_by_var": " ".join(f"{k}={v}" for k, v in no_value.items()),
           "excluded_suspect_by_var": " ".join(f"{k}={v}" for k, v in excluded.items()),
           "processing_version": C.PROCESSING_VERSION, "built_at": C.now()}
    C.save_validation(base / "validation.csv", row, VALIDATION_COLS)
    print(f"{ym}: 행정동 {row['dongs']:,} × 시각 {len(hours)} = {len(out):,}행 / 쓸 수 있는 관측소 {row['stations_by_var']}"
          f" / 관측소 값이 하나도 없는 칸: {row['no_station_value_by_var']}"
          + (f" / 좌표 없는 관측소 {len(no_coord)}곳" if no_coord else ""))


def main():
    ap = argparse.ArgumentParser(description="Silver 2단계: 행정동 × 시각 표 (거리 가중 평균)")
    ap.add_argument("source", help="weather / snow")
    ap.add_argument("items", nargs="+")
    ap.add_argument("--months", default="202401-202512")
    ap.add_argument("--format", default="parquet")
    ap.add_argument("--silver", default="data/silver")
    args = ap.parse_args()
    C.check_format(args.format)
    if args.source not in COORD_FILE:
        raise SystemExit("weather / snow / road 만")
    rep = pd.read_csv(Path(args.silver) / "mapping/dong_rep_points.csv", dtype={"admin_dong_code": str}, encoding="utf-8-sig")
    coords = load_coords(args.silver, args.source)
    for item in args.items:
        print(f"\n===== {args.source}/{item} → {args.silver}/{args.source}/{item}/dong =====")
        for ym in C.month_list(args.months):
            build_month(args.source, item, ym, rep, coords, args)
    print("\n기록: <폴더>/dong/validation.csv")


if __name__ == "__main__":
    main()
