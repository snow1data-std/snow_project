"""
Gold: 사건 × 행정동 기상 요약 (학습 표 입력)

    python src/gold/build_event_weather_summary.py      (build_event_list.py 다음에)

입력: data/gold/reference/event_list.csv
      data/silver/{weather,snow,road/road_obs,warning}/.../dong/*_YYYYMM.parquet  (행정동 × 1시간)
출력: data/gold/features/event_weather_summary.parquet (+ .csv)   사건 × 행정동 3,559 = 1행
      data/gold/features/event_weather_summary_validation.csv     사건별 행 수·빈 칸 비율

규칙
  - 요약 기간: 사건 시작 ~ 사건 끝 (정각 기준, 시작이 정각이 아니면 다음 정각부터)
      앞뒤로 늘리는 시간은 event_window.py의 PRE_HOURS, POST_HOURS (기본 0)
  - 공간 범위는 여기서 고르지 않음: 모든 행정동을 요약하고 학습 표에서 고름
  - 빈 값(관측 없음)은 0으로 채우지 않고 계산에서 뺌. 쓸 수 있는 시간 수는 *_valid_hours 칸에 남김
  - 새 눈 누적(new_snow_total_cm): 날짜마다 일 신적설 최대값을 구해 더함
      (첫날이 중간 시각에 시작하면 그날 시작 전 눈도 들어갈 수 있음)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from event_window import POST_HOURS, PRE_HOURS, event_hours  # noqa: E402

S = Path("data/silver")
G = Path("data/gold")
KEY = ["event_id", "admin_dong_code"]

# (파일 위치, 파일 이름 앞부분, 쓸 칸)
SOURCES = [
    (S / "snow/tot/dong", "tot", ["snow_depth_cm", "snow_depth_cm_station_distance_km"]),
    (S / "snow/day/dong", "day", ["new_snow_day_cm"]),
    (S / "snow/3hr/dong", "3hr", ["new_snow_3h_cm"]),
    (S / "snow/24h/dong", "24h", ["new_snow_24h_cm"]),
    (S / "weather/RN/dong", "RN", ["precipitation_1h_mm"]),
    (S / "weather/TA/dong", "TA", ["TA_AVG", "TA_MAX", "TA_MIN"]),
    (S / "weather/HM/dong", "HM", ["HM_AVG"]),
    (S / "weather/WD/dong", "WD", ["WS1_AVG", "wind_gust_max_ms"]),
    (S / "weather/PS/dong", "PS", ["sea_level_pressure_hpa"]),
    (S / "road/road_obs/dong", "road_obs", ["road_surface_temperature_c"]),
    (S / "warning/dong", "warning", ["warning_active", "warning_alert"]),
]


def load(folder, prefix, cols, hour2ev, months):
    parts = []
    for ym in months:
        f = folder / f"{prefix}_{ym}.parquet"
        if not f.exists():
            print("  파일 없음:", f)
            continue
        d = pd.read_parquet(f, columns=["admin_dong_code", "observed_at"] + cols)
        d["admin_dong_code"] = d["admin_dong_code"].astype(str)
        d["observed_at"] = d["observed_at"].astype(str)
        d["event_id"] = d["observed_at"].map(hour2ev)
        parts.append(d[d["event_id"].notna()])
    return pd.concat(parts, ignore_index=True)


def agg(d, spec):
    """spec: {새 칸 이름: (원래 칸, 방법)}"""
    g = d.groupby(KEY)
    out = {}
    for new, (col, how) in spec.items():
        x = g[col]
        if how == "valid":
            out[new] = x.count()
        elif how == "pos_hours":
            out[new] = (d[col] > 0).groupby([d[k] for k in KEY]).sum()
        else:
            out[new] = getattr(x, how)()
    return pd.DataFrame(out)


def main():
    ev = pd.read_csv(G / "reference/event_list.csv", encoding="utf-8-sig")
    hour2ev = event_hours(ev)
    months = sorted({k[:6] for k in hour2ev})
    dongs = pd.read_csv(S / "mapping/dong_rep_points.csv", dtype={"admin_dong_code": str}, encoding="utf-8-sig")
    base = pd.MultiIndex.from_product([ev["event_id"], dongs["admin_dong_code"]], names=KEY).to_frame(index=False)
    n_hours = pd.Series(hour2ev).value_counts().rename("event_summary_hours").to_frame()
    print(f"사건 {len(ev)}개, 요약 시각 {len(hour2ev)}개, 읽을 달 {len(months)}개")

    res = []
    for folder, prefix, cols in SOURCES:
        print("읽는 중:", prefix)
        d = load(folder, prefix, cols, hour2ev, months)
        if prefix == "tot":
            first = d.sort_values("observed_at").dropna(subset=["snow_depth_cm"]).groupby(KEY)["snow_depth_cm"].first()
            a = agg(d, {"snow_depth_max_cm": ("snow_depth_cm", "max"),
                        "snow_depth_mean_cm": ("snow_depth_cm", "mean"),
                        "snow_depth_valid_hours": ("snow_depth_cm", "valid"),
                        "snow_station_distance_km": ("snow_depth_cm_station_distance_km", "mean")})
            a["snow_depth_start_cm"] = first
            a["snow_depth_gain_cm"] = a["snow_depth_max_cm"] - a["snow_depth_start_cm"]
        elif prefix == "day":
            d["date"] = d["observed_at"].str[:8]
            daily = d.groupby(KEY + ["date"])["new_snow_day_cm"].max()
            a = pd.DataFrame({"new_snow_total_cm": daily.groupby(level=KEY).sum(min_count=1),
                              "new_snow_day_max_cm": daily.groupby(level=KEY).max()})
        elif prefix == "3hr":
            a = agg(d, {"new_snow_3h_max_cm": ("new_snow_3h_cm", "max")})
        elif prefix == "24h":
            a = agg(d, {"new_snow_24h_max_cm": ("new_snow_24h_cm", "max")})
        elif prefix == "RN":
            a = agg(d, {"precip_total_mm": ("precipitation_1h_mm", "sum"),
                        "precip_max_1h_mm": ("precipitation_1h_mm", "max"),
                        "precip_hours": ("precipitation_1h_mm", "pos_hours"),
                        "precip_valid_hours": ("precipitation_1h_mm", "valid")})
            a.loc[a["precip_valid_hours"] == 0, "precip_total_mm"] = float("nan")
        elif prefix == "TA":
            a = agg(d, {"temp_mean_c": ("TA_AVG", "mean"), "temp_max_c": ("TA_MAX", "max"),
                        "temp_min_c": ("TA_MIN", "min"), "temp_valid_hours": ("TA_AVG", "valid")})
            a["temp_below0_hours"] = d.assign(b=d["TA_AVG"] < 0).groupby(KEY)["b"].sum()
        elif prefix == "HM":
            a = agg(d, {"humidity_mean_pct": ("HM_AVG", "mean")})
        elif prefix == "WD":
            a = agg(d, {"wind_mean_ms": ("WS1_AVG", "mean"), "wind_gust_max_ms": ("wind_gust_max_ms", "max")})
        elif prefix == "PS":
            a = agg(d, {"sea_level_pressure_min_hpa": ("sea_level_pressure_hpa", "min")})
        elif prefix == "road_obs":
            a = agg(d, {"road_temp_min_c": ("road_surface_temperature_c", "min"),
                        "road_temp_mean_c": ("road_surface_temperature_c", "mean")})
            a["road_temp_below0_hours"] = d.assign(b=d["road_surface_temperature_c"] < 0).groupby(KEY)["b"].sum()
        elif prefix == "warning":
            a = agg(d, {"warning_hours": ("warning_active", "sum"), "warning_alert_hours": ("warning_alert", "sum")})
            a["warning_any"] = (a["warning_hours"] > 0).astype(int)
        res.append(a)

    out = base.merge(n_hours, left_on="event_id", right_index=True, how="left")
    for a in res:
        out = out.merge(a.reset_index(), on=KEY, how="left")
    out["summary_pre_hours"] = PRE_HOURS
    out["summary_post_hours"] = POST_HOURS
    out["processing_version"] = "gold_event_weather_v1"

    num = out.select_dtypes("number").columns
    out[num] = out[num].astype("float32")
    (G / "features").mkdir(parents=True, exist_ok=True)
    out.to_parquet(G / "features/event_weather_summary.parquet", index=False)
    out.to_csv(G / "features/event_weather_summary.csv", index=False, encoding="utf-8-sig")

    v = out.groupby("event_id").agg(rows=("admin_dong_code", "size"), hours=("event_summary_hours", "first"))
    for c in ["snow_depth_max_cm", "new_snow_total_cm", "precip_total_mm", "temp_mean_c", "road_temp_min_c",
              "warning_hours"]:
        v[c + "_null_pct"] = out[c].isna().groupby(out["event_id"]).mean().mul(100).round(2)
    v["snow_depth_max_cm_mean"] = out.groupby("event_id")["snow_depth_max_cm"].mean().round(2)
    v["warning_any_dongs"] = out.groupby("event_id")["warning_any"].sum()
    v.to_csv(G / "features/event_weather_summary_validation.csv", encoding="utf-8-sig")

    print(f"\n행 수 {len(out):,} (= 사건 {len(ev)} × 행정동 {len(dongs)}: {len(out) == len(ev) * len(dongs)})")
    print("키 중복", int(out.duplicated(KEY).sum()))
    print(v.to_string())


if __name__ == "__main__":
    main()
