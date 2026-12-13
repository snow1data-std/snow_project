"""
일자 단위 피해 라벨 (행정동 × 일자)  - 12/1 조교님 메일 기준

    python src/daily/build_label_daily.py

입력: data/gold/labels/label_private_facility.csv   (행정동 × 피해일자 × 재난번호, 행정안전부 사유시설 확정 피해)
      data/gold/labels/label_ex_accident.csv         (고속도로 사고 1건 = 1행)
      data/gold/static/dong_static.csv               (행정동 3,559곳 목록)
출력: data/daily/labels/label_daily.csv              (3,559 × 731일 = 2,601,629행)
      data/daily/labels/label_check.csv              (damage_flag = 1 인 행만 + 직접 확인해 설명 쓸 칸)
      data/daily/labels/validation.csv

규칙 (12/1 조교님 메일: 일자별 피해량 + 재난번호 → 피해 Flag → 피해 여부)
  1. 사유시설 피해 기록 중 행정동이 정해진 것(label_status = observed)만, 여름 재난(2025-16, 대설 재난인데 사건 중심 6~9월)은 뺌
  2. 피해 Flag (damage_flag, 원본 라벨): 피해가 기록된 모든 날 = 1
       FLAG_RULE = "official"           : 사유시설 공식 피해 기록이 있는 날 모두 (금액 0원 기록 포함, 기본)
       FLAG_RULE = "amount_or_casualty" : 피해 금액 > 0 또는 사상자(사망·실종·부상) > 0 인 기록이 있는 날만
     + 고속도로 눈 날씨 사고 중 사상자(사망 + 부상)가 있는 사고가 난 날 (11/30 팀 결정)
  3. 피해 여부 (damage_occurrence, 분류 Target): 같은 재난번호 × 행정동에서 Flag가 처음 1인 날만 1, 그 뒤 같은 재난의 기록은 0
       (1, 1, 1, 0, 0, 1, 1 → 1, 0, 0, 0, 0, 0, 0)
     고속도로 사고는 재난번호가 없고 사고 시각이 정확해, 사고가 난 날을 각각 피해 여부 1로 봄
  4. 피해 기록일을 기상에 맞춰 옮기지 않음 (조교님 메일 4번)
  5. 인적 피해(casualties) = 사유시설 사망·실종·부상 + 고속도로 눈 날씨 사고 사망·부상, 물적 피해(damage_amount) = 사유시설 확정 피해 금액 (원)
  6. 기록이 없는 행정동 × 일자는 0 (피해 칸에 결측 없음)
"""
from pathlib import Path

import pandas as pd

G = Path("data/gold")
OUT = Path("data/daily/labels")
START, END = "2024-01-01", "2025-12-31"
SUMMER = ["2025-16"]
FLAG_RULE = "official"   # 12/1 조교님 메일: 0원이어도 공식 피해 기록이면 1
KEY = ["dong_code", "date"]


def load():
    lab = pd.read_csv(G / "labels/label_private_facility.csv",
                      dtype={"admin_dong_code": str, "damage_date": str, "disaster_id": str})
    lab = lab[(lab["label_status"] == "observed") & (~lab["disaster_id"].isin(SUMMER))].copy()
    lab["dong_code"] = lab["admin_dong_code"]
    lab["date"] = pd.to_datetime(lab["damage_date"], format="%Y%m%d")
    for c in ["damage_amount_krw", "deaths_count", "missing_persons_count", "injured_count"]:
        lab[c] = lab[c].fillna(0)
    lab["cas"] = lab["deaths_count"] + lab["missing_persons_count"] + lab["injured_count"]
    lab["hit"] = True if FLAG_RULE == "official" else (lab["damage_amount_krw"] > 0) | (lab["cas"] > 0)

    ex = pd.read_csv(G / "labels/label_ex_accident.csv", dtype={"admin_dong_code": str, "accident_at": str})
    ex = ex[(ex["label_status"] == "observed") & (ex["is_snow_weather"].astype(str) == "True")
            & (ex["casualty_count"] > 0)].copy()
    ex["dong_code"] = ex["admin_dong_code"]
    ex["date"] = pd.to_datetime(ex["accident_at"].str[:8], format="%Y%m%d")

    dongs = pd.read_csv(G / "static/dong_static.csv", dtype={"admin_dong_code": str},
                        usecols=["admin_dong_code", "admin_dong_name"]).rename(
        columns={"admin_dong_code": "dong_code", "admin_dong_name": "dong_name"})
    return lab, ex, dongs


def main():
    lab, ex, dongs = load()
    lab = lab[(lab["date"] >= START) & (lab["date"] <= END)]
    ex = ex[(ex["date"] >= START) & (ex["date"] <= END)]

    # 사유시설: 일자별 피해량 + 재난번호
    pv = lab.groupby(KEY).agg(
        private_casualties=("cas", "sum"), damage_amount=("damage_amount_krw", "sum"),
        private_record_count=("damage_record_count", "sum"), private_flag=("hit", "max"),
        disaster_id=("disaster_id", lambda s: ";".join(sorted(set(s))))).reset_index()
    # 피해 여부: 같은 재난번호 × 행정동에서 Flag가 처음 1인 날
    hit = lab[lab["hit"]]
    first = hit.groupby(["dong_code", "disaster_id"])["date"].min().reset_index()
    first_day = first[KEY].drop_duplicates().assign(private_first=1)
    first_info = first.groupby(KEY)["disaster_id"].agg(lambda s: ";".join(sorted(s))).rename("first_of_disaster")

    # 고속도로: 눈 날씨 사상자 사고
    hw = ex.groupby(KEY).agg(highway_casualties=("casualty_count", "sum"),
                             highway_accident_count=("accident_count", "sum")).reset_index()
    hw["highway_flag"] = 1

    grid = dongs.merge(pd.DataFrame({"date": pd.date_range(START, END, freq="D")}), how="cross")
    t = (grid.merge(pv, on=KEY, how="left").merge(first_day, on=KEY, how="left")
         .merge(first_info, on=KEY, how="left").merge(hw, on=KEY, how="left"))
    for c in ["private_casualties", "damage_amount", "private_record_count", "private_flag", "private_first",
              "highway_casualties", "highway_accident_count", "highway_flag"]:
        t[c] = t[c].fillna(0).astype("int64")
    t["disaster_id"] = t["disaster_id"].fillna("")
    t["first_of_disaster"] = t["first_of_disaster"].fillna("")
    t["casualties"] = t["private_casualties"] + t["highway_casualties"]
    t["damage_flag"] = ((t["private_flag"] == 1) | (t["highway_flag"] == 1)).astype(int)
    t["damage_occurrence"] = ((t["private_first"] == 1) | (t["highway_flag"] == 1)).astype(int)
    src = t["private_flag"].map({1: "private", 0: ""}) + "+" + t["highway_flag"].map({1: "highway", 0: ""})
    t["damage_source"] = src.str.strip("+").replace({"private+highway": "both"})
    t["date"] = t["date"].dt.strftime("%Y-%m-%d")

    cols = ["date", "dong_name", "dong_code", "casualties", "damage_amount", "damage_flag", "damage_occurrence",
            "disaster_id", "damage_source", "private_casualties", "highway_casualties",
            "private_record_count", "highway_accident_count", "first_of_disaster"]
    OUT.mkdir(parents=True, exist_ok=True)
    t[cols].to_csv(OUT / "label_daily.csv", index=False, encoding="utf-8-sig")

    chk = t[(t["damage_flag"] == 1) | (t["private_record_count"] > 0)].copy()
    chk["check_note"] = ""
    chk[cols + ["check_note"]].to_csv(OUT / "label_check.csv", index=False, encoding="utf-8-sig")

    v = {"flag_rule": FLAG_RULE, "rows": len(t), "dongs": t["dong_code"].nunique(), "days": t["date"].nunique(),
         "key_dup": int(t.duplicated(KEY).sum()),
         "private_records": len(lab), "private_records_flag": int(lab["hit"].sum()),
         "private_dong_days": int((t["private_record_count"] > 0).sum()),
         "highway_accidents_used": int(ex["accident_count"].sum()),
         "damage_flag_1": int(t["damage_flag"].sum()),
         "flag_private_only": int((t["damage_source"] == "private").sum()),
         "flag_highway_only": int((t["damage_source"] == "highway").sum()),
         "flag_both": int((t["damage_source"] == "both").sum()),
         "damage_occurrence_1": int(t["damage_occurrence"].sum()),
         "damage_occurrence_1_dongs": int(t.loc[t["damage_occurrence"] == 1, "dong_code"].nunique()),
         "flag_1_occurrence_0": int(((t["damage_flag"] == 1) & (t["damage_occurrence"] == 0)).sum()),
         "casualties_total": int(t["casualties"].sum()),
         "damage_amount_total_eok": round(t["damage_amount"].sum() / 1e8, 2),
         "dropped_summer": ";".join(SUMMER)}
    pd.DataFrame([v]).to_csv(OUT / "validation.csv", index=False, encoding="utf-8-sig")
    for k_, x in v.items():
        print(f"{k_:28s} {x}")
    print(f"\n→ {OUT}/label_daily.csv, label_check.csv")


if __name__ == "__main__":
    main()
