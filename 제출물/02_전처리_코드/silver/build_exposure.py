"""
Silver: 노출 자료 → 행정동 (피해를 입을 수 있는 대상이 얼마나 있는지, 시간에 따라 안 바뀌는 고정 자료)

    python src/silver/build_exposure.py          (build_records_other.py sgis_farmhousehold 다음에)

입력: data/bronze/reference/sgis_farmhousehold/2020/_records/sgis_farmhousehold_2020_records.parquet (없으면 .csv)
      data/silver/mapping/dong_rep_points.csv   (행정동 3,559개, SGIS 2025년 2분기)
출력: data/silver/features/dong_exposure.csv     행정동 3,559행
      data/silver/features/exposure_validation.csv

=== 농가 수 (SGIS 농가통계 = 2020 농림어업총조사, 11/27) ===
    - 읍면동(level = emd) 행만 사용, 행정동 코드(8자리)가 같으면 그대로 연결
    - farm_cnt "N/A" (농가가 아주 적어 비밀보호로 가린 값) → 빈 값 + farm_value_masked = 1
      (0으로 채우지 않음: 공개된 최솟값이 5가구라 0~4가구로 보임)
    - 2020년 뒤에 새로 생기거나 나뉜 행정동(코드가 없음) → 빈 값 + farm_stats_matched = 0
    - SGIS 2025년 자료는 아직 없음 (year=2025 요청 시 "년도 정보를 확인" 오류) → 2020년 기준임을 한계로 기록
=== 축산 농장 수 (가축사육업 인허가, 11/28) ===
    입력: data/bronze/reference/livestock_farms/_records/*_part_*.parquet          (1,998페이지)
          data/bronze/reference/livestock_farms/refetch_1128/_records/*_part_*.parquet (페이지 밀림 보충분 3페이지)
          data/bronze/reference/sgis_boundary_2025q2/bnd_dong_*.shp                (EPSG:5179)
    - 중복 정리: 같은 농장(MNG_NO)이 두 번 나오면 최종수정시점(LAST_MDFCN_PNT)이 늦은 것, 같으면 보충분을 남김
      (861·862페이지 경계 중복 6개, 결과는 199,805곳 = API 전체 건수)
    - 분석 기간에 운영한 농장만: 인허가일(LCPMT_YMD) ≤ 2025-12-31 이고,
      폐업일(CLSBIZ_YMD, 없으면 인허가취소일 LCPMT_RTRCN_YMD)이 없거나 2024-01-01 이후
    - 좌표(CRD_INFO_X/Y, EPSG:5174) → EPSG:5179 → 행정동 경계 안이면 그 동,
      경계 밖(해안 등)이면 1km 안의 가장 가까운 동, 그래도 없으면 연결 못 함 (검증표에 개수)
    - 좌표가 없는 농장(표본 약 9%)은 행정동에 넣지 않음 → 농장 수가 조금 작게 잡힘 (한계로 기록)
    - 축종(PRMN_LSFBIZ_SPECS) 묶음: 소(한우·육우·젖소) / 돼지 / 가금(육계·산란계·오리·메추리 등) / 기타(염소·사슴 등)
    - 인허가 전수 자료라 농장이 없는 행정동은 0 (빈 값 아님)
    - 좌표 확인: 연결된 행정동의 시도와 지번주소(LOTNO_ADDR)의 시도가 다른 비율 (CRS가 맞는지)
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

B, S = Path("data/bronze"), Path("data/silver")
OUT = S / "features"


def read_records(stem):
    p = Path(stem + ".parquet")
    try:
        return pd.read_parquet(p).astype("string")
    except (ImportError, FileNotFoundError, OSError):
        return pd.read_csv(Path(stem + ".csv"), dtype=str, encoding="utf-8-sig", keep_default_na=False)  # "N/A" 글자 유지


def num(s):
    return pd.to_numeric(s.where(~s.isin(["N/A", ""])), errors="coerce")  # N/A(비밀보호)·빈 값 → 빈 값


LS_DIR = B / "reference/livestock_farms"
LS_START, LS_END = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-12-31")
LS_GROUP = {"한우": "cattle", "육우": "cattle", "젖소": "cattle", "돼지": "pig",
            "육계": "poultry", "종계/산란계": "poultry", "산란육성계": "poultry", "오리": "poultry", "육용오리": "poultry",
            "메추리": "poultry", "거위": "poultry", "칠면조": "poultry", "꿩": "poultry", "기러기": "poultry",
            "타조": "poultry", "부화용알생산": "poultry"}
SIDO = {"11": ["서울"], "21": ["부산"], "22": ["대구"], "23": ["인천"], "24": ["광주"], "25": ["대전"], "26": ["울산"],
        "29": ["세종"], "31": ["경기"], "32": ["강원"], "33": ["충청북", "충북"], "34": ["충청남", "충남"],
        "35": ["전라북", "전북"], "36": ["전라남", "전남"], "37": ["경상북", "경북"], "38": ["경상남", "경남"], "39": ["제주"]}


def read_parts(folder):
    fs = sorted(glob.glob(str(folder / "_records" / "*_part_*.parquet")))
    if fs:
        try:
            return pd.concat([pd.read_parquet(f).astype("string") for f in fs], ignore_index=True)
        except ImportError:
            pass
    fs = sorted(glob.glob(str(folder / "_records" / "*_part_*.csv")))
    if not fs:
        raise FileNotFoundError(f"{folder}/_records 없음 → build_records_other.py 먼저")
    return pd.concat([pd.read_csv(f, dtype=str, encoding="utf-8-sig", keep_default_na=False) for f in fs],
                     ignore_index=True)


def ymd(s):
    s = s.fillna("").astype(str).str.strip()
    try:
        return pd.to_datetime(s.where(s != ""), errors="coerce", format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(s.where(s != ""), errors="coerce")


def livestock(codes):
    """행정동별 축산 농장 수 (분석 기간 운영 농장). 반환: (행정동 표, 검증 dict)"""
    import geopandas as gpd

    main_ = read_parts(LS_DIR).assign(_refetch=0)
    re_dir = LS_DIR / "refetch_1128"
    re_ = read_parts(re_dir).assign(_refetch=1) if (re_dir / "_records").exists() else main_.iloc[0:0]
    allr = pd.concat([main_, re_], ignore_index=True)
    v = {"livestock_rows_main": len(main_), "livestock_rows_refetch": len(re_)}
    allr = (allr.sort_values(["LAST_MDFCN_PNT", "_refetch"], ascending=[False, False])
                .drop_duplicates("MNG_NO", keep="first"))
    v["livestock_unique_farms"] = len(allr)
    v["livestock_duplicates_removed"] = len(main_) + len(re_) - len(allr)

    lic = ymd(allr["LCPMT_YMD"])
    end = ymd(allr["CLSBIZ_YMD"]).fillna(ymd(allr["LCPMT_RTRCN_YMD"]))
    act = allr[(lic.isna() | (lic <= LS_END)) & (end.isna() | (end >= LS_START))].copy()
    v["livestock_active_farms"] = len(act)
    v["livestock_active_no_license_date"] = int(lic.loc[act.index].isna().sum())

    x, y = pd.to_numeric(act["CRD_INFO_X"], errors="coerce"), pd.to_numeric(act["CRD_INFO_Y"], errors="coerce")
    has = x.notna() & y.notna() & (x > 0) & (y > 0)
    v["livestock_active_no_coord"] = int((~has).sum())
    pts = gpd.GeoDataFrame(act[has], geometry=gpd.points_from_xy(x[has], y[has]), crs=5174).to_crs(5179)

    dong = gpd.read_file(glob.glob(str(B / "reference/sgis_boundary_2025q2/bnd_dong_*.shp"))[0])
    if dong.crs is None or dong.crs.to_epsg() != 5179:
        dong = dong.to_crs(5179)
    dong["ADM_CD"] = dong["ADM_CD"].astype(str).str.zfill(8)
    j = gpd.sjoin(pts, dong[["ADM_CD", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    code = j["ADM_CD"]
    miss = code.isna()
    v["livestock_outside_boundary"] = int(miss.sum())
    if miss.any():
        nn = gpd.sjoin_nearest(pts.loc[miss[miss].index], dong[["ADM_CD", "geometry"]], how="left", max_distance=1000)
        nn = nn[~nn.index.duplicated(keep="first")]
        code = code.fillna(nn["ADM_CD"])
    pts["admin_dong_code"] = code.reindex(pts.index)
    v["livestock_outside_nearest_1km"] = int(miss.sum() - pts["admin_dong_code"].isna().sum())
    v["livestock_unassigned"] = int(pts["admin_dong_code"].isna().sum())
    pts = pts[pts["admin_dong_code"].notna()]
    v["livestock_assigned_farms"] = len(pts)

    # 좌표 확인: 연결된 시도 vs 지번주소 시도
    addr = pts["LOTNO_ADDR"].fillna("").astype(str)
    sido_ok = [any(addr_.startswith(nm) for nm in SIDO.get(c[:2], [])) for c, addr_ in zip(pts["admin_dong_code"], addr)]
    has_addr = addr.str.len() > 0
    v["livestock_sido_mismatch_pct"] = round(100 * (1 - pd.Series(sido_ok, index=pts.index)[has_addr].mean()), 2)

    pts["group"] = pts["PRMN_LSFBIZ_SPECS"].map(LS_GROUP).fillna("other")
    cnt = pd.crosstab(pts["admin_dong_code"], pts["group"]).reindex(columns=["cattle", "pig", "poultry", "other"], fill_value=0)
    t = pd.DataFrame({"admin_dong_code": codes}).set_index("admin_dong_code")
    t = t.join(cnt).fillna(0).astype(int)
    t.columns = [f"livestock_{c}_farm_count" for c in t.columns]
    t.insert(0, "livestock_farm_count", t.sum(axis=1))
    t["livestock_period"] = "2024-01-01~2025-12-31 운영"
    t["livestock_source"] = "가축사육업 인허가 (행정안전부, data.go.kr, 2026-11-28 수집)"
    v.update({"livestock_dongs_with_farm": int((t["livestock_farm_count"] > 0).sum()),
              **{f"livestock_{g}_total": int(pts["group"].eq(g).sum()) for g in ["cattle", "pig", "poultry", "other"]}})
    return t.reset_index(), v


def main():
    dongs = pd.read_csv(S / "mapping/dong_rep_points.csv", dtype={"admin_dong_code": str}, encoding="utf-8-sig")
    out = dongs[["admin_dong_code", "admin_dong_name"]].copy()
    v = {"dongs": len(out)}

    # 농가 수
    r = read_records(str(B / "reference/sgis_farmhousehold/2020/_records/sgis_farmhousehold_2020_records"))
    emd = r[r["level"] == "emd"].copy()
    assert emd["adm_cd"].is_unique, "읍면동 코드 중복"
    f = pd.DataFrame({
        "admin_dong_code": emd["adm_cd"].astype(str),
        "farm_household_count": num(emd["farm_cnt"]),
        "farm_population": num(emd["population"]),
        "farm_household_size_avg": num(emd["avg_population"]),
        "farm_value_masked": emd["farm_cnt"].isin(["N/A", ""]).astype(int).values,
        "farm_source_record_id": emd["source_record_id"].values,
    })
    out = out.merge(f, on="admin_dong_code", how="left")
    out["farm_stats_matched"] = out["farm_source_record_id"].notna().astype(int)
    out["farm_value_masked"] = out["farm_value_masked"].fillna(0).astype(int)
    out["farm_stats_year"] = 2020
    out["farm_source"] = "SGIS 농가통계 (2020 농림어업총조사)"

    # 검증: 시군구 행 합계 vs 그 아래 읍면동 합계 (가린 값 때문에 조금 작을 수 있음)
    sgg = r[r["level"] == "sgg"].assign(n=lambda x: num(x["farm_cnt"]))[["adm_cd", "n"]]
    emd_sum = f.assign(sgg=f["admin_dong_code"].str[:5]).groupby("sgg")["farm_household_count"].sum()
    cmp_ = sgg.set_index("adm_cd")["n"].to_frame("sgg_total").join(emd_sum.rename("emd_sum"), how="left")
    cmp_["diff"] = cmp_["sgg_total"] - cmp_["emd_sum"]
    v.update({
        "farm_source_emd_rows": len(emd),
        "farm_matched_dongs": int(out["farm_stats_matched"].sum()),
        "farm_unmatched_dongs": int((out["farm_stats_matched"] == 0).sum()),
        "farm_unmatched_list": ";".join(out.loc[out["farm_stats_matched"] == 0, "admin_dong_code"] + ":" +
                                        out.loc[out["farm_stats_matched"] == 0, "admin_dong_name"]),
        "farm_masked_dongs": int(out["farm_value_masked"].sum()),
        "farm_household_total": int(out["farm_household_count"].sum()),
        "sgg_total_minus_emd_sum_max": float(cmp_["diff"].max()),
        "sgg_total_minus_emd_sum_total": float(cmp_["diff"].sum()),
        "dongs_with_farms_ge_100": int((out["farm_household_count"] >= 100).sum()),
    })

    # 축산 농장 수 (11/28)
    if (LS_DIR / "_records").exists():
        ls, lv = livestock(out["admin_dong_code"].tolist())
        out = out.merge(ls, on="admin_dong_code", how="left")
        v.update(lv)
    else:
        print("축산 원천 레코드 표가 없어 농장 수는 건너뜀 (build_records_other.py livestock_farms livestock_farms_refetch)")

    out["processing_version"] = "silver_v1"
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "dong_exposure.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([v]).T.rename(columns={0: "value"}).to_csv(OUT / "exposure_validation.csv", encoding="utf-8-sig")
    print(pd.Series(v).to_string())
    print(out["farm_household_count"].describe().round(1).to_string())


if __name__ == "__main__":
    main()
