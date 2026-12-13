"""
Gold: 사건 × 행정동 위성 요약 (5조 결합 표 → 학습 표 입력)

    python src/gold/build_event_satellite_summary.py      (build_event_list.py 다음에)

입력: data/gold/reference/event_list.csv
      _incoming/5jo/join_hourly/viirs_kr_join_hourly_YYYYMM.parquet  (5조 결합 표, 행정동 × 1시간)
출력: data/gold/features/event_satellite_summary.parquet (+ .csv)   사건 × 행정동 3,559 = 1행
      data/gold/features/event_satellite_summary_validation.csv

규칙 (요약 칸은 5조 제안 11/25 그대로)
  - 요약 기간: 기상 요약과 같음 (event_window.py)
  - 5조 결합 표의 각 시각에는 그 시각까지 공개된 가장 최근 관측이 붙어 있음 → 그대로 요약
  - sat_snow_fraction_max / _mean: 눈 비율 최대, 평균 (값이 있는 시각만)
  - sat_snow_fraction_end: 요약 기간 마지막 시각에 붙은 눈 비율
  - sat_valid_fraction_mean, sat_cloud_fraction_mean, sat_image_age_mean_h: 평균
  - sat_no_image_share: 요약 기간 중 no_image_7d(7일 안에 쓸 관측 없음)인 시각의 비율
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from event_window import POST_HOURS, PRE_HOURS, event_hours  # noqa: E402

SRC = Path("_incoming/5jo/join_hourly")
G = Path("data/gold")
KEY = ["event_id", "admin_dong_code"]
COLS = ["admin_dong_code", "forecast_reference_time", "snow_fraction", "valid_fraction", "cloud_fraction",
        "image_age_hours", "image_match_status"]


def main():
    ev = pd.read_csv(G / "reference/event_list.csv", encoding="utf-8-sig")
    hour2ev = event_hours(ev)
    months = sorted({k[:6] for k in hour2ev})
    last_hour = {}
    for k, e in hour2ev.items():
        last_hour[e] = max(last_hour.get(e, k), k)

    parts = []
    for ym in months:
        d = pd.read_parquet(SRC / f"viirs_kr_join_hourly_{ym}.parquet", columns=COLS)
        d["admin_dong_code"] = d["admin_dong_code"].astype(str)
        d["t"] = d["forecast_reference_time"].astype(str).str.replace(r"[-: ]", "", regex=True)
        d["event_id"] = d["t"].map(hour2ev)
        parts.append(d[d["event_id"].notna()].drop(columns="forecast_reference_time"))
    d = pd.concat(parts, ignore_index=True)
    d["no_image"] = (d["image_match_status"].astype(str) == "no_image_7d").astype(float)
    d["is_end"] = d["t"] == d["event_id"].map(last_hour)

    g = d.groupby(KEY)
    out = pd.DataFrame({
        "sat_summary_hours": g.size(),
        "sat_filled_hours": g["snow_fraction"].count(),
        "sat_snow_fraction_max": g["snow_fraction"].max(),
        "sat_snow_fraction_mean": g["snow_fraction"].mean(),
        "sat_valid_fraction_mean": g["valid_fraction"].mean(),
        "sat_cloud_fraction_mean": g["cloud_fraction"].mean(),
        "sat_image_age_mean_h": g["image_age_hours"].mean(),
        "sat_no_image_share": g["no_image"].mean(),
    })
    out["sat_snow_fraction_end"] = d[d["is_end"]].set_index(KEY)["snow_fraction"]
    out = out.reset_index()
    out["summary_pre_hours"] = PRE_HOURS
    out["summary_post_hours"] = POST_HOURS
    out["source_dataset"] = "VJ110A1 (5조 결합 표)"
    out["processing_version"] = "gold_event_satellite_v1"
    num = out.select_dtypes("number").columns
    out[num] = out[num].astype("float32")

    (G / "features").mkdir(parents=True, exist_ok=True)
    out.to_parquet(G / "features/event_satellite_summary.parquet", index=False)
    out.to_csv(G / "features/event_satellite_summary.csv", index=False, encoding="utf-8-sig")

    v = out.groupby("event_id").agg(rows=("admin_dong_code", "size"), hours=("sat_summary_hours", "max"),
                                    snow_fraction_null_pct=("sat_snow_fraction_mean", lambda s: round(s.isna().mean() * 100, 2)),
                                    snow_fraction_max_mean=("sat_snow_fraction_max", "mean"),
                                    no_image_share_mean=("sat_no_image_share", "mean"))
    v.to_csv(G / "features/event_satellite_summary_validation.csv", encoding="utf-8-sig")
    print(f"행 수 {len(out):,} (사건 {len(ev)} × 행정동 3,559 = {len(ev) * 3559:,})")
    print("키 중복", int(out.duplicated(KEY).sum()))
    print(v.round(3).to_string())


if __name__ == "__main__":
    main()
