"""
Gold Feature: 사건 × 행정동 관측소 고도 차이 (11/27)

    python src/gold/build_event_station_elev.py      (build_event_list.py 다음에)

입력: data/gold/reference/event_list.csv
      data/silver/features/dong_station_elev.csv, dong_station_elev_snow.csv  (행정동 × 달 × 관측소 순위별 고도 차이)
출력: data/gold/features/event_station_elev.csv (+ .parquet, pyarrow가 있으면)   사건 × 행정동 3,559 = 1행

규칙
  - 사건이 시작한 달의 1순위 관측소 기준 (달마다 관측소 목록이 바뀌어서)
      aws_station_elev_diff_m  = 행정동 평균 고도 − 1순위 AWS 관측소 고도 (+면 행정동이 관측소보다 높음)
      snow_station_elev_diff_m = 행정동 평균 고도 − 1순위 적설 관측소 고도
      aws_station_distance_km  = 1순위 AWS 관측소까지 거리
  - Silver 2단계는 변수·시각마다 값이 있는 관측소를 다시 고르므로, 실제 쓰인 관측소와 다를 수 있음 (근사값)
"""
from pathlib import Path

import pandas as pd

S, G = Path("data/silver"), Path("data/gold")
KEY = ["event_id", "admin_dong_code"]


def main():
    ev = pd.read_csv(G / "reference/event_list.csv", encoding="utf-8-sig")
    ev["month"] = ev["event_start"].str[:7].str.replace("-", "")
    dongs = pd.read_csv(S / "mapping/dong_rep_points.csv", dtype={"admin_dong_code": str}, encoding="utf-8-sig")
    out = ev[["event_id", "month"]].merge(dongs[["admin_dong_code"]], how="cross")
    for fname, pre, extra in [("dong_station_elev", "aws", True), ("dong_station_elev_snow", "snow", False)]:
        e = pd.read_csv(S / "features" / f"{fname}.csv", dtype={"admin_dong_code": str, "month": str},
                        encoding="utf-8-sig")
        e = e[e["rank"] == 1].rename(columns={"elev_diff_m": f"{pre}_station_elev_diff_m",
                                              "station_distance_km": f"{pre}_station_distance_km",
                                              "stn_id": f"{pre}_station_id"})
        cols = ["admin_dong_code", "month", f"{pre}_station_id", f"{pre}_station_elev_diff_m"] + \
               ([f"{pre}_station_distance_km"] if extra else [])
        out = out.merge(e[cols], on=["admin_dong_code", "month"], how="left")
    out = out.rename(columns={"month": "station_month"})
    out["processing_version"] = "gold_event_station_elev_v1"
    (G / "features").mkdir(parents=True, exist_ok=True)
    out.to_csv(G / "features/event_station_elev.csv", index=False, encoding="utf-8-sig")
    try:
        out.to_parquet(G / "features/event_station_elev.parquet", index=False)
    except ImportError:
        print("pyarrow 없음 → CSV만 저장")
    print(f"행 수 {len(out):,} (사건 {ev.event_id.nunique()} × 행정동 {len(dongs)}), 키 중복 {int(out.duplicated(KEY).sum())}")
    print("빈 값:", out[["aws_station_elev_diff_m", "snow_station_elev_diff_m", "aws_station_distance_km"]].isna().sum().to_dict())
    print(out[["aws_station_elev_diff_m", "snow_station_elev_diff_m", "aws_station_distance_km"]].describe().round(1).to_string())


if __name__ == "__main__":
    main()
