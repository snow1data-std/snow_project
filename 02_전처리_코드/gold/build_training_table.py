"""
Gold: 학습 표 (사건 × 행정동 1행)

    python src/gold/build_training_table.py
    (build_event_weather_summary.py, build_event_satellite_summary.py, build_event_station_elev.py,
     build_static_features.py 다음에)

입력: data/gold/features/event_weather_summary.csv     기상 요약 (사건 × 행정동)
      data/gold/features/event_satellite_summary.csv   위성 요약 (사건 × 행정동)
      data/gold/static/dong_static.csv                 고정 자료 (행정동)
      data/gold/labels/label_private_facility.csv      피해 Label (행정동 × 피해일자 × 재난번호)
      data/gold/reference/event_list.csv, event_disaster_map.csv
      data/gold/features/event_station_elev.csv        관측소 고도 차이 (사건 × 행정동)
출력: data/gold/training/training_event_dong.csv (+ .parquet, pyarrow가 있으면)
      data/gold/training/validation.csv

규칙
  - 키: event_id + admin_dong_code, 3,559개 행정동 모두 넣고 공간 범위는 표시 칸으로 남김
      scope_warning: 사건 기간에 대설 특보가 한 번이라도 발효된 행정동
      scope_snow   : 사건 기간 쌓인 눈 최대 1 cm 이상 또는 새 눈 누적 1 cm 이상
      scope_any    : 둘 중 하나 (공간 범위는 조교님 답변 후 확정, 피해와 상관없이 정함)
  - 정답: 사건에 묶인 재난번호들의 피해를 피해일자와 상관없이 행정동마다 더함
      damage_amount_krw (원), damage_occurred (금액 > 0), damage_amount_log1p
      피해 기록이 없는 행정동 = 0원 (신고된 피해 없음, 11/18 팀 결정)
  - label_status = missing (행정동 연결 실패) 피해는 붙일 수 없어 뺌
  - cv_group = event_id (평가: 사건 하나씩 빼고 학습)
  - 관측소 고도 차이 3칸은 build_event_station_elev.py 결과를 붙임 (규칙은 그 파일 설명)
  - 가이드라인 6장 키·Target 칸 (11/27 추가)
      키: disaster_type + admin_dong_code + admin_boundary_version + forecast_reference_time + event_id
      forecast_reference_time = 요약 기간 끝 정각 (event_window.py 기준, 입력은 이 시각까지의 값만)
      target_name / target_value / target_unit = damage_amount_krw / 피해 금액 / KRW
      prediction_horizon_h = 빈 값 (사건 단위 최종 피해 추정이라 시간 단위 예측 거리가 없음, target_type 칸으로 설명)
      label_id = 이 행에 더한 피해 Label 표 행들의 label_id (; 로 이음, 피해 없으면 빈 값)
  - data_split (임시, 조교님 확인 전): 사건 시작 시각 순서로 나눔, 같은 사건은 같은 split
      train = 2024년 사건, validation = 2025년 1월 사건, test = 2025년 2월 이후 사건
      cv_group(event_id)은 "사건 하나씩 빼고 평가"를 추가로 할 때 씀
"""
from pathlib import Path

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from event_window import POST_HOURS  # noqa: E402

G = Path("data/gold")
KEY = ["event_id", "admin_dong_code"]
DT = {"admin_dong_code": str}


def main():
    w = pd.read_csv(G / "features/event_weather_summary.csv", dtype=DT, encoding="utf-8-sig")
    s = pd.read_csv(G / "features/event_satellite_summary.csv", dtype=DT, encoding="utf-8-sig")
    st = pd.read_csv(G / "static/dong_static.csv", dtype=DT, encoding="utf-8-sig")
    ev = pd.read_csv(G / "reference/event_list.csv", encoding="utf-8-sig")
    m = pd.read_csv(G / "reference/event_disaster_map.csv", dtype=str, encoding="utf-8-sig").dropna(subset=["event_id"])
    lab = pd.read_csv(G / "labels/label_private_facility.csv", dtype={"admin_dong_code": str, "disaster_id": str},
                      encoding="utf-8-sig")

    # 정답: 사건 × 행정동 피해 합
    lab = lab[lab["label_status"] == "observed"].merge(m[["disaster_id", "event_id"]], on="disaster_id", how="inner")
    num = ["damage_amount_krw", "damage_record_count", "damaged_facilities_count", "damaged_buildings_count",
           "deaths_count", "injured_count"]
    for c in num:
        lab[c] = pd.to_numeric(lab[c], errors="coerce").fillna(0)
    y = lab.groupby(KEY)[num].sum().reset_index()
    y["label_disaster_ids"] = lab.groupby(KEY)["disaster_id"].apply(lambda x: ";".join(sorted(set(x)))).values
    y["label_id"] = lab.groupby(KEY)["label_id"].apply(lambda x: ";".join(sorted(x))).values

    drop = ["summary_pre_hours", "summary_post_hours", "processing_version", "source_dataset"]
    t = (w.drop(columns=[c for c in drop if c in w])
          .merge(s.drop(columns=[c for c in drop if c in s]), on=KEY, how="left")
          .merge(st.drop(columns=["rep_x", "rep_y", "processing_version", "admin_boundary_version", "admin_code_reference_date",
                                  "admin_boundary_valid_from", "admin_boundary_valid_to"], errors="ignore"),
                 on="admin_dong_code", how="left")
          .merge(ev[["event_id", "event_start", "event_end", "disaster_ids"]], on="event_id", how="left")
          .merge(y, on=KEY, how="left"))
    # 관측소 고도 차이 (Gold Feature, build_event_station_elev.py)
    el = pd.read_csv(G / "features/event_station_elev.csv", dtype=DT, encoding="utf-8-sig")
    t = t.merge(el[KEY + ["aws_station_elev_diff_m", "snow_station_elev_diff_m", "aws_station_distance_km"]],
                on=KEY, how="left")
    for c in num:
        t[c] = t[c].fillna(0)
    t["label_disaster_ids"] = t["label_disaster_ids"].fillna("")
    t["label_id"] = t["label_id"].fillna("")
    t["damage_occurred"] = (t["damage_amount_krw"] > 0).astype(int)
    t["damage_amount_log1p"] = np.log1p(t["damage_amount_krw"])

    t["scope_warning"] = (t["warning_any"] == 1).astype(int)
    t["scope_snow"] = ((t["snow_depth_max_cm"] >= 1) | (t["new_snow_total_cm"] >= 1)).astype(int)
    t["scope_any"] = ((t["scope_warning"] == 1) | (t["scope_snow"] == 1)).astype(int)
    t["cv_group"] = t["event_id"]
    t["admin_boundary_version"] = "SGIS_2025_2Q"
    t["forecast_reference_time"] = ((pd.to_datetime(t["event_end"]).dt.floor("h") + pd.Timedelta(hours=POST_HOURS))
                                    .dt.strftime("%Y-%m-%d %H:%M"))
    t["target_name"] = "damage_amount_krw"
    t["target_value"] = t["damage_amount_krw"]
    t["target_unit"] = "KRW"
    t["target_type"] = "event_final_damage"
    t["prediction_horizon_h"] = np.nan
    st_ = pd.to_datetime(t["event_start"])
    t["data_split"] = np.where(st_ < "2025-01-01", "train", np.where(st_ < "2025-02-01", "validation", "test"))
    t["disaster_type"] = "HEAVY_SNOW"
    t["label_source"] = "private_facility (재난안전데이터공유플랫폼 사유시설 피해)"
    t["processing_version"] = "gold_training_v1"

    front = ["disaster_type", "admin_dong_code", "admin_boundary_version", "forecast_reference_time", "event_id",
             "admin_dong_name", "event_start", "event_end", "disaster_ids", "data_split", "cv_group",
             "scope_warning", "scope_snow", "scope_any",
             "target_name", "target_value", "target_unit", "target_type", "prediction_horizon_h", "label_id",
             "damage_amount_krw", "damage_amount_log1p", "damage_occurred"]
    t = t[front + [c for c in t.columns if c not in front]]

    out = G / "training"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "training_event_dong.csv", index=False, encoding="utf-8-sig")
    try:
        t.to_parquet(out / "training_event_dong.parquet", index=False)
    except ImportError:
        print("pyarrow 없음 → CSV만 저장")

    # 칸 역할 표: 모델 입력(feature)과 정답·사후 기록(label), 키·설명(key/metadata)을 나눔
    #   가이드라인: 최종 피해액·사망자 수 등은 Target 또는 사후 기록이며 Feature에 넣지 않음
    KEYS = ["disaster_type", "admin_dong_code", "admin_boundary_version", "forecast_reference_time", "event_id"]
    LABELS = ["target_value", "damage_amount_krw", "damage_amount_log1p", "damage_occurred", "damage_record_count",
              "damaged_facilities_count", "damaged_buildings_count", "deaths_count", "injured_count"]
    META = ["admin_dong_name", "event_start", "event_end", "disaster_ids", "data_split", "cv_group", "scope_warning",
            "scope_snow", "scope_any", "target_name", "target_unit", "target_type", "prediction_horizon_h", "label_id",
            "label_disaster_ids", "label_source", "processing_version", "event_summary_hours", "snow_depth_valid_hours",
            "precip_valid_hours", "temp_valid_hours", "sat_summary_hours", "sat_filled_hours", "dem_source",
            "elevation_n_pixels", "farm_value_masked", "farm_stats_matched", "farm_stats_year",
            # 대설 특보: 11/18 회의·교수님 답 "입력 변수로 쓰지 않음" (사건 기간 정의·비교용 더미) → 모델 입력에서 뺌 (11/28)
            "warning_hours", "warning_alert_hours", "warning_any",
            "farmmap_base_year", "farmmap_covered"]           # 팜맵 기준 연도·자료 유무 (설명 칸)
    role = pd.DataFrame({"column_name": t.columns})
    role["role"] = np.select([role.column_name.isin(KEYS), role.column_name.isin(LABELS), role.column_name.isin(META)],
                             ["key", "label", "metadata"], "feature")
    role.to_csv(out / "columns_role.csv", index=False, encoding="utf-8-sig")
    print("칸 역할:", role["role"].value_counts().to_dict(), "→ 모델 입력은 role = feature 칸만")

    # 검증: 공간 범위 후보마다 행 수, 피해 행, 피해 금액이 얼마나 들어가는지
    total = lab["damage_amount_krw"].sum()
    rows = []
    for sc in ["all", "scope_warning", "scope_snow", "scope_any"]:
        d = t if sc == "all" else t[t[sc] == 1]
        rows.append({"scope": sc, "rows": len(d), "damage_rows": int(d["damage_occurred"].sum()),
                     "damage_row_pct": round(d["damage_occurred"].mean() * 100, 2),
                     "damage_eok": round(d["damage_amount_krw"].sum() / 1e8, 1),
                     "damage_cover_pct": round(d["damage_amount_krw"].sum() / total * 100, 2),
                     "damage_rows_cover_pct": round(d["damage_occurred"].sum() / t["damage_occurred"].sum() * 100, 1)})
    v = pd.DataFrame(rows)
    sp = t.groupby("data_split").agg(events=("event_id", "nunique"), rows=("event_id", "size"),
                                     damage_rows=("damage_occurred", "sum"),
                                     damage_eok=("damage_amount_krw", lambda a: round(a.sum() / 1e8, 1)))
    v.to_csv(out / "validation.csv", index=False, encoding="utf-8-sig")

    print(f"행 수 {len(t):,} (사건 {t.event_id.nunique()} × 행정동 {t.admin_dong_code.nunique()}), 칸 {t.shape[1]}개")
    print("키 중복", int(t.duplicated(KEY).sum()), "| 고정 자료 못 붙은 행", int(t["elevation_mean_m"].isna().sum()),
          "| 위성 못 붙은 행", int(t["sat_summary_hours"].isna().sum()),
          "| 고도 차이 못 붙은 행", int(t["aws_station_elev_diff_m"].isna().sum()), int(t["snow_station_elev_diff_m"].isna().sum()))
    print(f"피해 금액 합 {t.damage_amount_krw.sum() / 1e8:.1f}억 = Label {total / 1e8:.1f}억:",
          bool(np.isclose(t.damage_amount_krw.sum(), total)))
    print(v.to_string(index=False))
    print("\ndata_split (임시):")
    print(sp.to_string())
    sp.to_csv(out / "validation_split.csv", encoding="utf-8-sig")
    assert t.duplicated(["disaster_type", "admin_dong_code", "admin_boundary_version", "forecast_reference_time",
                         "event_id"]).sum() == 0, "가이드라인 키 중복"


if __name__ == "__main__":
    main()
