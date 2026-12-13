"""
Silver: 피해 자료 (Label 원천) — 사유시설 피해, 고속도로 사고

    python src/silver/build_labels.py private_facility
    python src/silver/build_labels.py ex_accident          # geopandas 필요 (map_station_dong.py 와 같은 환경)
    python src/silver/build_labels.py private_facility ex_accident

=== 사유시설 피해 (주 Label: 물적 피해 금액) ===
입력: data/bronze/labels/private_facility/_records/private_facility_part_*.parquet
      data/silver/mapping/mois_sgis_crosswalk.csv (행안부 10자리 → SGIS 8자리)
출력: data/silver/labels/private_facility/private_facility_snow_2024_2025.parquet   (남긴 피해, 한 행 = 피해 1건)
      data/silver/labels/private_facility/_excluded.csv                            (뺀 행과 이유)
      data/silver/labels/private_facility/validation.csv
규칙 (docs/Silver_공통규칙_초안.md 9-1, 11/18 확인):
    1. 대설(MSTN_TYPE_CD 1002), 피해일자(DMG_YMD) 2024~2025년
    2. 같은 피해(키 6칸)의 수정 이력 중 이력번호(DAM_HSTRY_SN)가 가장 큰 행만       → 나머지 superseded_history
    3. 그 행이 삭제(VLD_DTIN_SPTR = D)                                              → deleted
    4. 진행상태(PRGRS_STTS)가 확정(S)이 아님                                         → not_confirmed
    5. 소상공인(업무구분 45xxxxxx)                                                   → small_business
    6. 재난번호 2024-21, 2025-22, 2025-24 (재해연보·행안부 발표와 안 맞음)            → unverified_disaster
    7. 재난번호 2025-9 중 2024-22와 행정동·시설·물량·금액이 같은 건                  → duplicate_of_2024_22
    - 금액 원천 단위 천원 → damage_amount_krw = 확정 피해금액 × 1,000
    - label_available_at = 같은 피해 모든 이력 중 가장 이른 최초 등록일시
    - 피해시각(DAM_HM)은 신고·조사 시각으로 보여 reported_damage_time 으로만 보존

=== 고속도로 사고 (교통 인적 피해) ===
입력: data/bronze/labels/ex_accident_weather/_records/ex_accident_weather_records.parquet
      data/bronze/reference/sgis_boundary_2025q2/bnd_dong_*.shp
출력: data/silver/labels/ex_accident/ex_accident_2024_2025.parquet, validation.csv
규칙:
    - 사고일자 2024~2025년만 (2023년은 범위 밖으로 기록)
    - 원본 X좌표 = 위도, Y좌표 = 경도 (이름과 반대) → latitude, longitude
    - 좌표가 행정동 경계 안이면 그 동, 밖(터널·교량 등 경계 사이)이면 가장 가까운 동 + 거리 기록
    - 사고일자 + 사고시간 → accident_at (YYYYMMDDHHMI, KST), 날씨 원본 보존 + is_snow_weather (날씨 = 눈)
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

K6 = ["MSTN_YR", "MSTN_TYPE_CD", "MSTN_SN", "RGN_CD", "VCTM_SN", "DAM_SN"]
EXCLUDED_DISASTERS = {("2024", "21"), ("2025", "22"), ("2025", "24")}
PF_COLS = K6 + ["DAM_HSTRY_SN", "VLD_DTIN_SPTR", "PRGRS_STTS", "DMG_YMD", "DAM_HM", "FRST_REG_DT", "LAST_MDFCN_DT",
                "DAM_RGN_DONG_CD", "TASK_SE_CD", "FCLT_SE_CD", "CFMTN_DMG_AMT", "CFMTN_DMG_QOM", "DSSTR_CNT",
                "DSSTR_HH_CNT", "source_record_id", "bronze_file"]
CASUALTY = {"35010100": "death", "35010200": "missing", "35010300": "injury"}


def to_ts(s):
    """'2024/11/29 13:43:06.000000000' → '202411291343'"""
    s = s.astype("string").str.replace(r"[^0-9]", "", regex=True)
    return s.str[:12]


def private_facility(args):
    parts = sorted(glob.glob(str(Path(args.bronze) / "labels/private_facility/_records/private_facility_part_*.*")))
    if not parts:
        raise SystemExit("원천 레코드 표가 없음: python src/records/build_records_other.py private_facility")
    frames, total = [], 0
    for p in parts:
        d = pd.read_parquet(p, columns=PF_COLS) if p.endswith(".parquet") else \
            pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig", usecols=PF_COLS)
        total += len(d)
        d = d[(d["MSTN_TYPE_CD"].astype(str).str.strip() == "1002") & d["DMG_YMD"].astype(str).str[:4].isin(["2024", "2025"])]
        frames.append(d)
    df = pd.concat(frames, ignore_index=True).astype("string")
    for c in df.columns:
        df[c] = df[c].str.strip()
    n_in = len(df)
    print(f"원천 {total:,}행 중 대설·2024~2025년 {n_in:,}행")

    df["_key"] = df[K6].fillna("").agg("-".join, axis=1)
    df["_h"] = pd.to_numeric(df["DAM_HSTRY_SN"], errors="coerce").fillna(0)
    df["label_source_record_id"] = df["_key"] + "-" + df["DAM_HSTRY_SN"].fillna("")
    first_reg = to_ts(df["FRST_REG_DT"]).groupby(df["_key"]).min()

    reason = pd.Series("", index=df.index, dtype="object")
    latest = df.sort_values("_h").groupby("_key").tail(1).index
    reason[~df.index.isin(latest)] = "superseded_history"
    ok = reason == ""
    reason[ok & (df["VLD_DTIN_SPTR"] == "D")] = "deleted"
    ok = reason == ""
    reason[ok & (df["PRGRS_STTS"] != "S")] = "not_confirmed"
    ok = reason == ""
    reason[ok & df["TASK_SE_CD"].str.startswith("45")] = "small_business"
    ok = reason == ""
    dis = list(zip(df["MSTN_YR"], df["MSTN_SN"]))
    reason[ok & pd.Series([x in EXCLUDED_DISASTERS for x in dis], index=df.index)] = "unverified_disaster"
    ok = reason == ""
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    sig = df["DAM_RGN_DONG_CD"] + "|" + df["FCLT_SE_CD"] + "|" + num("CFMTN_DMG_QOM").astype(str) + "|" + num("CFMTN_DMG_AMT").astype(str)
    base = set(sig[ok & (df["MSTN_YR"] == "2024") & (df["MSTN_SN"] == "22")])
    reason[ok & (df["MSTN_YR"] == "2025") & (df["MSTN_SN"] == "9") & sig.isin(base)] = "duplicate_of_2024_22"
    keep = reason == ""

    out_dir = Path(args.silver) / "labels/private_facility"
    out_dir.mkdir(parents=True, exist_ok=True)
    ex = df.loc[~keep, ["label_source_record_id", "source_record_id", "MSTN_YR", "MSTN_SN", "VLD_DTIN_SPTR",
                        "PRGRS_STTS", "TASK_SE_CD"]].assign(reason=reason[~keep])
    ex.to_csv(out_dir / "_excluded.csv", index=False, encoding="utf-8-sig")

    k = df[keep].copy()
    cw = pd.read_csv(Path(args.silver) / "mapping/mois_sgis_crosswalk.csv", dtype=str, encoding="utf-8-sig")
    cw["overlap_ratio"] = pd.to_numeric(cw["overlap_ratio"], errors="coerce")
    cw = cw.sort_values("overlap_ratio", ascending=False).drop_duplicates("mois_code")
    cw = cw.set_index("mois_code")
    task = k["TASK_SE_CD"]
    category = np.select([task == "35010000", task == "35030000", task.str.startswith("35")],
                         ["human_casualty", "livelihood_support", "other_human"], "property")
    hh = pd.to_numeric(k["DSSTR_HH_CNT"], errors="coerce").where(task == "05010000")      # 주택 줄만
    out = pd.DataFrame({
        "label_source": "safety_private_facility",
        "label_source_record_id": k["label_source_record_id"],
        "source_record_id": k["source_record_id"],
        "bronze_file": k["bronze_file"],
        "disaster_id": k["MSTN_YR"] + "-" + k["MSTN_SN"],
        "damage_date": k["DMG_YMD"].str[:8],
        "label_period_start": k["DMG_YMD"].str[:8] + "0000",
        "label_period_end": k["DMG_YMD"].str[:8] + "2359",
        "label_temporal_resolution": "day",
        "reported_damage_time": k["DAM_HM"],
        "label_available_at": k["_key"].map(first_reg),
        "last_modified_at": to_ts(k["LAST_MDFCN_DT"]),
        "mois_dong_code": k["DAM_RGN_DONG_CD"],
        "admin_dong_code": k["DAM_RGN_DONG_CD"].map(cw["admin_dong_code"]),
        "admin_dong_name": k["DAM_RGN_DONG_CD"].map(cw["admin_dong_name"]),
        "admin_boundary_version": "SGIS_2025_2Q",
        "mapping_confidence": k["DAM_RGN_DONG_CD"].map(cw["mapping_confidence"]),
        "label_spatial_unit": "admin_dong",
        "task_se_cd": task, "fclt_se_cd": k["FCLT_SE_CD"],
        "damage_category": category,
        "casualty_type": k["FCLT_SE_CD"].map(CASUALTY),
        "damage_amount_krw": pd.to_numeric(k["CFMTN_DMG_AMT"], errors="coerce") * 1000,
        "damage_quantity": pd.to_numeric(k["CFMTN_DMG_QOM"], errors="coerce"),
        "evacuees_count": pd.to_numeric(k["DSSTR_CNT"], errors="coerce"),
        "affected_households_count": hh,
    })
    out["label_status"] = np.where(out["admin_dong_code"].notna(), "observed", "missing")
    out["processing_version"] = C.PROCESSING_VERSION
    C.write_table(out.reset_index(drop=True), out_dir / "private_facility_snow_2024_2025", args.format)

    cnt = reason[~keep].value_counts().to_dict()
    row = {"month": "2024-2025", "input_rows": n_in, "output_rows": len(out), "excluded_rows": int((~keep).sum()),
           **{f"excluded_{r}": cnt.get(r, 0) for r in ["superseded_history", "deleted", "not_confirmed", "small_business",
                                                       "unverified_disaster", "duplicate_of_2024_22"]},
           "mapping_failed": int(out["admin_dong_code"].isna().sum()),
           "damage_amount_2024_eok": round(out.loc[out["damage_date"].str[:4] == "2024", "damage_amount_krw"].sum() / 1e8, 1),
           "damage_amount_2025_eok": round(out.loc[out["damage_date"].str[:4] == "2025", "damage_amount_krw"].sum() / 1e8, 1),
           "deaths": int((out["casualty_type"] == "death").sum()),
           "processing_version": C.PROCESSING_VERSION, "built_at": C.now()}
    C.save_validation(out_dir / "validation.csv", row, list(row))
    print(f"남긴 피해 {len(out):,}건 / 뺀 행 {row['excluded_rows']:,} {cnt} / 행정동 연결 실패 {row['mapping_failed']}")
    print(f"확정 피해금액 2024년 {row['damage_amount_2024_eok']:,}억원, 2025년 {row['damage_amount_2025_eok']:,}억원, "
          f"사망 {row['deaths']}명 / 입력 = 남김 + 뺌: {n_in == len(out) + row['excluded_rows']}")


def ex_accident(args):
    import geopandas as gpd
    rec = C.read_table(Path(args.bronze) / "labels/ex_accident_weather/_records/ex_accident_weather_records")
    if rec is None:
        raise SystemExit("원천 레코드 표가 없음: python src/records/build_records_other.py ex_accident")
    n_in = len(rec)
    rec = rec[rec["사고일자"].str[:4].isin(["2024", "2025"])].copy()
    lat, lon = pd.to_numeric(rec["X좌표"], errors="coerce"), pd.to_numeric(rec["Y좌표"], errors="coerce")  # 이름과 반대
    dong = gpd.read_file(glob.glob(str(Path(args.bronze) / "reference/sgis_boundary_2025q2/bnd_dong_*.shp"))[0])
    if dong.crs is None or dong.crs.to_epsg() != 5179:
        dong = dong.to_crs(5179)
    dong["ADM_CD"] = dong["ADM_CD"].astype(str).str.zfill(8)
    pts = gpd.GeoDataFrame(index=rec.index, geometry=gpd.points_from_xy(lon, lat), crs=4326).to_crs(5179)
    near = gpd.sjoin_nearest(pts, dong[["ADM_CD", "ADM_NM", "geometry"]], how="left", distance_col="_dist_m")
    near = near[~near.index.duplicated(keep="first")]
    out = pd.DataFrame({
        "label_source": "ex_accident_weather",
        "label_source_record_id": rec["source_record_id"],
        "source_record_id": rec["source_record_id"], "bronze_file": rec["bronze_file"],
        "accident_at": rec["사고일자"].str.replace("-", "") + rec["사고시간"].str.replace(":", ""),
        "latitude": lat, "longitude": lon, "location_role": "accident",
        "admin_dong_code": near["ADM_CD"], "admin_dong_name": near["ADM_NM"],
        "admin_boundary_version": "SGIS_2025_2Q",
        "spatial_mapping_method": np.where(near["_dist_m"] <= 0, "within", "nearest"),
        "distance_to_dong_km": (near["_dist_m"] / 1000).round(3),
        "route": rec["사고노선"], "direction": rec["방향"], "km_post": rec["사고발생이정"],
        "accident_count": pd.to_numeric(rec["건수"], errors="coerce"),
        "deaths_count": pd.to_numeric(rec["사망"], errors="coerce"),
        "injured_count": pd.to_numeric(rec["부상"], errors="coerce"),
        "cause": rec["사고원인"], "weather": rec["날씨"], "is_snow_weather": rec["날씨"] == "눈",
    })
    out["label_period_start"] = out["accident_at"]
    out["label_period_end"] = out["accident_at"]
    out["label_temporal_resolution"] = "event"
    out["label_available_at"] = None           # 공개 시점 정보 없음 (가이드라인: 모르면 비워 두고 정의서에 기록)
    out["label_status"] = np.where(out["admin_dong_code"].notna(), "observed", "missing")
    out["processing_version"] = C.PROCESSING_VERSION
    out_dir = Path(args.silver) / "labels/ex_accident"
    C.write_table(out.reset_index(drop=True), out_dir / "ex_accident_2024_2025", args.format)
    row = {"month": "2024-2025", "source_rows_all_years": n_in, "output_rows": len(out),
           "out_of_period_rows": n_in - len(out), "snow_weather_rows": int(out["is_snow_weather"].sum()),
           "nearest_mapped_rows": int((out["spatial_mapping_method"] == "nearest").sum()),
           "deaths": int(out["deaths_count"].sum()), "injured": int(out["injured_count"].sum()),
           "processing_version": C.PROCESSING_VERSION, "built_at": C.now()}
    C.save_validation(out_dir / "validation.csv", row, list(row))
    print(f"2024~2025년 사고 {len(out):,}건 (눈 {row['snow_weather_rows']}건), 사망 {row['deaths']}명, 부상 {row['injured']}명, "
          f"경계 밖이라 가장 가까운 동으로 연결 {row['nearest_mapped_rows']}건")


def main():
    ap = argparse.ArgumentParser(description="Silver: 피해 자료")
    ap.add_argument("items", nargs="+", help="private_facility / ex_accident")
    ap.add_argument("--format", default="parquet")
    ap.add_argument("--bronze", default="data/bronze")
    ap.add_argument("--silver", default="data/silver")
    args = ap.parse_args()
    C.check_format(args.format)
    for it in args.items:
        print(f"\n===== {it} =====")
        {"private_facility": private_facility, "ex_accident": ex_accident}[it](args)


if __name__ == "__main__":
    main()
