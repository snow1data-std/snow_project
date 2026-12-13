"""
Gold: 피해 Label 표 (Feature 표와 따로 두는 독립 표)

    python src/gold/build_label_table.py

입력: data/silver/labels/private_facility/private_facility_snow_2024_2025.parquet  (피해 1건 = 1행)
      data/silver/labels/ex_accident/ex_accident_2024_2025.parquet               (사고 1건 = 1행)
출력: data/gold/labels/label_private_facility.parquet (+ .csv, 엑셀 확인용)
      data/gold/labels/label_ex_accident.parquet     (+ .csv)
      data/gold/labels/validation.csv

=== 사유시설 피해 (주 Label) ===
    - 한 행 = 행정동 × 피해일자 × 재난번호
      (같은 동·같은 날에 재난번호가 두 개면 따로 둠 → 학습 표에서 재난번호별로 합칠 수 있게)
    - label_id = PF_<admin_dong_code>_<YYYYMMDD>_<재난번호>   예) PF_31011510_20241127_2024-22
      행정동 연결 실패(옛 코드)는 PF_M<행안부 10자리>_<YYYYMMDD>_<재난번호>, label_status = missing (지우지 않음)
    - 금액·사람 수는 따로 합산 (서로 더하지 않음)
    - label_available_at = 묶인 피해 중 가장 이른 최초 등록일시
    - label_source_record_id = 묶인 Silver 피해 기록 번호를 ';' 로 이음 (원천까지 거슬러 갈 수 있게)
    - damaged_buildings_count = 주택 피해 물량 합 (물량이 0/1 이라 1건 = 1동), damaged_facilities_count = 주택 외 재산 피해 기록 수
    - facility_type = 업무구분코드:건수 (예: 02050000:12;05010000:2), 시설 유형을 따로 보존 (가이드라인 6장)
    - 피해 기록이 없는 동·날짜는 이 표에 만들지 않음 (0 은 학습 표에서 정함)

=== 고속도로 사고 (보조 Label) ===
    - 한 행 = 사고 1건 (모든 날씨, 눈은 is_snow_weather)
    - label_id = EX_<사고시각 YYYYMMDDHHMI>_<같은 분 안 순번 2자리>   예) EX_202502070815_01
    - accident_hour = 사고시각을 정시로 내림 (Feature 표 행정동 × 1시간과 맞출 때 씀)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "silver"))
import common as C  # noqa: E402

VERSION = "gold_v1"
ADMIN_CODE_REFERENCE_DATE = "2025-06-30"     # SGIS 2025년 2분기 행정동 경계·코드 (분기 말 기준)


def private_facility(silver, out):
    s = pd.read_parquet(Path(silver) / "labels/private_facility/private_facility_snow_2024_2025.parquet")
    s["_dong"] = s["admin_dong_code"].where(s["admin_dong_code"].notna(), "M" + s["mois_dong_code"].astype(str))
    s["_amt"] = pd.to_numeric(s["damage_amount_krw"], errors="coerce")
    s["_prop"] = s["damage_category"] == "property"
    s["_house"] = s["_prop"] & (s["task_se_cd"] == "05010000")
    # 주택 피해 물량(CFMTN_DMG_QOM)은 0 또는 1 (2024~2025 대설 확정 1,691건 확인) → 1건 = 1동으로 보고 합산
    s["_bldg"] = pd.to_numeric(s["damage_quantity"], errors="coerce").where(s["_house"])
    s["_fac"] = s["_prop"] & ~s["_house"]
    for k, v in {"_death": "death", "_miss": "missing", "_inj": "injury"}.items():
        s[k] = (s["casualty_type"] == v).astype(int)
    keys = ["_dong", "damage_date", "disaster_id"]
    g = s.groupby(keys, dropna=False)
    t = g.agg(admin_dong_code=("admin_dong_code", "first"), admin_dong_name=("admin_dong_name", "first"),
              mois_dong_code=("mois_dong_code", lambda v: " ".join(sorted(set(v.dropna().astype(str))))),
              mapping_confidence=("mapping_confidence", "first"),
              label_available_at=("label_available_at", "min"),
              damage_amount_krw=("_amt", lambda v: v.sum(min_count=1)),
              deaths_count=("_death", "sum"), missing_persons_count=("_miss", "sum"), injured_count=("_inj", "sum"),
              evacuees_count=("evacuees_count", lambda v: pd.to_numeric(v, errors="coerce").sum(min_count=1)),
              affected_households_count=("affected_households_count", lambda v: pd.to_numeric(v, errors="coerce").sum(min_count=1)),
              damaged_buildings_count=("_bldg", "sum"),                  # 주택 기록이 없으면 0
              damaged_facilities_count=("_fac", "sum"),
              facility_type=("task_se_cd", lambda v: ";".join(f"{k}:{n}" for k, n in v.value_counts().sort_index().items())),
              damage_record_count=("label_source_record_id", "size"),
              label_source_record_id=("label_source_record_id", lambda v: ";".join(v.astype(str))),
              label_status=("label_status", "first")).reset_index()
    t["label_id"] = "PF_" + t["_dong"] + "_" + t["damage_date"] + "_" + t["disaster_id"]
    t = t.assign(label_source="safety_private_facility", disaster_type="HEAVY_SNOW",
                 admin_boundary_version="SGIS_2025_2Q", admin_code_reference_date=ADMIN_CODE_REFERENCE_DATE,
                 label_spatial_unit="admin_dong", label_spatial_id=t["admin_dong_code"],
                 label_period_start=t["damage_date"] + "0000", label_period_end=t["damage_date"] + "2359",
                 label_temporal_resolution="day",
                 label_unit_original="확정 피해금액 천원 (× 1,000 → 원), 사람 수는 명",
                 label_definition=("행정안전부 사유시설 피해(대설, 확정, 소상공인 제외)를 행정동·피해일자·재난번호로 합산. "
                                   "확정 피해금액 = 재산피해액이라 property_damage_amount_krw 는 따로 두지 않음 (중복 합산 방지). "
                                   "facility_type = 업무구분코드(TASK_SE_CD):건수"),
                 silver_file="data/silver/labels/private_facility/private_facility_snow_2024_2025.parquet",
                 processing_version=VERSION)
    cols = ["label_id", "label_source", "disaster_type", "disaster_id", "admin_dong_code", "admin_dong_name",
            "admin_boundary_version", "admin_code_reference_date", "mois_dong_code", "mapping_confidence", "label_spatial_unit", "label_spatial_id",
            "damage_date", "label_period_start", "label_period_end", "label_temporal_resolution", "label_available_at",
            "damage_amount_krw", "deaths_count", "missing_persons_count", "injured_count", "evacuees_count",
            "affected_households_count", "damaged_buildings_count", "damaged_facilities_count", "facility_type",
            "damage_record_count", "label_source_record_id", "label_status", "label_unit_original", "label_definition", "silver_file", "processing_version"]
    t = t[cols].sort_values(["disaster_id", "damage_date", "label_id"]).reset_index(drop=True)
    write(t, out / "label_private_facility")

    # 확인
    same_day_multi = int(t[t["label_status"] == "observed"].groupby(["admin_dong_code", "damage_date"])["disaster_id"]
                         .nunique().gt(1).sum())
    chk = {"item": "private_facility", "silver_rows": len(s), "label_rows": len(t),
           "label_id_unique": bool(t["label_id"].is_unique),
           "records_in_labels": int(t["damage_record_count"].sum()),
           "amount_silver_eok": round(s["_amt"].sum() / 1e8, 2), "amount_label_eok": round(t["damage_amount_krw"].sum() / 1e8, 2),
           "deaths_silver": int(s["_death"].sum()), "deaths_label": int(t["deaths_count"].sum()),
           "source_ids_in_labels": int(t["label_source_record_id"].str.count(";").add(1).sum()),
           "buildings": int(t["damaged_buildings_count"].sum()), "facility_records": int(t["damaged_facilities_count"].sum()),
           "missing_rows": int((t["label_status"] == "missing").sum()),
           "dongs": int(t["admin_dong_code"].nunique()), "disasters": int(t["disaster_id"].nunique()),
           "dong_days_with_2plus_disasters": same_day_multi}
    chk["ok"] = (chk["label_id_unique"] and chk["records_in_labels"] == chk["silver_rows"]
                 and chk["amount_silver_eok"] == chk["amount_label_eok"] and chk["deaths_silver"] == chk["deaths_label"]
                 and chk["source_ids_in_labels"] == chk["silver_rows"])
    return chk


def ex_accident(silver, out):
    s = pd.read_parquet(Path(silver) / "labels/ex_accident/ex_accident_2024_2025.parquet")
    s = s.sort_values(["accident_at", "label_source_record_id"]).reset_index(drop=True)
    seq = s.groupby("accident_at").cumcount() + 1
    s.insert(0, "label_id", "EX_" + s["accident_at"].astype(str) + "_" + seq.astype(str).str.zfill(2))
    s["accident_hour"] = s["accident_at"].astype(str).str[:10] + "00"
    s["casualty_count"] = pd.to_numeric(s["deaths_count"], errors="coerce").fillna(0) + \
        pd.to_numeric(s["injured_count"], errors="coerce").fillna(0)
    s["label_temporal_resolution"] = "minute"                      # 사고일자 + 사고시간(분)
    s = s.assign(admin_code_reference_date=ADMIN_CODE_REFERENCE_DATE, disaster_type=np.where(s["is_snow_weather"].astype(bool), "HEAVY_SNOW", "OTHER_WEATHER"),
                 label_spatial_unit="admin_dong", label_spatial_id=s["admin_dong_code"],
                 label_unit_original="건, 명",
                 label_definition="한국도로공사 고속도로 사고 1건 (좌표 → 행정동, 날씨 원본 보존)",
                 silver_file="data/silver/labels/ex_accident/ex_accident_2024_2025.parquet",
                 processing_version=VERSION)
    front = ["label_id", "label_source", "disaster_type", "accident_at", "accident_hour", "admin_dong_code",
             "admin_dong_name", "admin_boundary_version", "admin_code_reference_date", "label_spatial_unit", "label_spatial_id",
             "latitude", "longitude", "location_role", "spatial_mapping_method", "distance_to_dong_km",
             "label_period_start", "label_period_end", "label_temporal_resolution", "label_available_at",
             "accident_count", "deaths_count", "injured_count", "casualty_count", "is_snow_weather", "weather",
             "cause", "route", "direction", "km_post", "label_status", "label_source_record_id",
             "label_unit_original", "label_definition", "silver_file", "processing_version"]
    s = s[front]
    write(s, out / "label_ex_accident")
    chk = {"item": "ex_accident", "silver_rows": len(s), "label_rows": len(s),
           "label_id_unique": bool(s["label_id"].is_unique),
           "snow_rows": int(s["is_snow_weather"].astype(bool).sum()),
           "deaths_label": int(pd.to_numeric(s["deaths_count"], errors="coerce").sum()),
           "injured_label": int(pd.to_numeric(s["injured_count"], errors="coerce").sum()),
           "missing_rows": int((s["label_status"] == "missing").sum())}
    chk["ok"] = chk["label_id_unique"]
    return chk


def write(df, path_wo_ext):
    path_wo_ext.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(f"{path_wo_ext}.parquet", index=False)
    df.to_csv(f"{path_wo_ext}.csv", index=False, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser(description="Gold: 피해 Label 표")
    ap.add_argument("--silver", default="data/silver")
    ap.add_argument("--gold", default="data/gold")
    args = ap.parse_args()
    out = Path(args.gold) / "labels"
    rows = [private_facility(args.silver, out), ex_accident(args.silver, out)]
    for r in rows:
        r.update(processing_version=VERSION, built_at=C.now())
        print(r)
    v = pd.DataFrame(rows)
    v.to_csv(out / "validation.csv", index=False, encoding="utf-8-sig")
    print("모두 확인 통과" if v["ok"].all() else "확인 실패 있음 → validation.csv 의 ok 칸 확인")


if __name__ == "__main__":
    main()
