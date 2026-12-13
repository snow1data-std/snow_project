"""
행정안전부 행정동코드(10자리) → SGIS 행정동코드(8자리, 2025년 2분기 경계) 연계표 만들기

왜 필요한가:
    재난 피해 데이터(safetydata 피해_공공시설·사유시설·농어업)는 행안부 10자리 코드(DAM_RGN_DONG_CD),
    우리 Gold 키는 SGIS 8자리(admin_dong_code, SGIS_2025_2Q) → 둘을 잇는 표가 필요

입력:
    data/bronze/reference/admdongkor/HangJeongDong_ver*.geojson   (vuski/admdongkor, adm_cd2=행안부 10자리, adm_cd=통계청 8자리)
    data/bronze/reference/sgis_boundary_2025q2/bnd_dong_*.shp      (SGIS 2025년 2분기 경계)

연결 방법 (판마다, 행정동마다 위에서부터 적용):
    1) code    : adm_cd(통계청 8자리)가 SGIS 코드에 그대로 있음                → high
    2) overlap : 코드가 없으면(통폐합·분리·코드 변경) 그 판의 경계와 가장 많이 겹치는 SGIS 행정동
                 겹친 비율 = (겹친 면적 / 원래 행정동 면적)  ≥0.9 high, ≥0.5 medium, 그 미만 low
                 같은 시군구 안 이름이 같은지(name_same)도 같이 기록

출력 (data/silver/mapping/):
    mois_sgis_crosswalk.csv    행안부 코드 1개 = 1행 (여러 판에 나오면 판 목록을 합쳐 기록)
    mois_sgis_crosswalk_overlap_detail.csv   overlap 으로 연결된 행정동의 겹친 SGIS 행정동 상위 3개 (검토용)

실행 (.venv 켜고 snow_project 폴더에서):
    python src/mapping/build_code_crosswalk.py
"""
import glob
import re
from pathlib import Path

import geopandas as gpd
import pandas as pd

VUSKI_GLOB = "data/bronze/reference/admdongkor/HangJeongDong_ver*.geojson"
SGIS_GLOB = "data/bronze/reference/sgis_boundary_2025q2/bnd_dong_*.shp"
OUT_DIR = Path("data/silver/mapping")
BOUNDARY_VERSION = "SGIS_2025_2Q"
PROCESSING_VERSION = "crosswalk_v1"


def norm(name):
    """'상일제1동' ↔ '상일1동', '두류1,2동' ↔ '두류1·2동' 같은 표기 차이 정리"""
    name = str(name).split()[-1]
    name = re.sub(r"제(\d)", r"\1", name)
    return name.replace(",", "·").replace(" ", "")


def confidence(ratio):
    return "high" if ratio >= 0.9 else "medium" if ratio >= 0.5 else "low"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sgis = gpd.read_file(glob.glob(SGIS_GLOB)[0])
    if sgis.crs is None or sgis.crs.to_epsg() != 5179:
        sgis = sgis.to_crs(5179)
    sgis["ADM_CD"] = sgis["ADM_CD"].astype(str).str.zfill(8)
    sgis_name = dict(zip(sgis["ADM_CD"], sgis["ADM_NM"]))
    print(f"SGIS 행정동 {len(sgis)}개")

    rows, detail = [], []
    for path in sorted(glob.glob(VUSKI_GLOB)):
        ver = re.search(r"ver(\d{8})", path).group(1)
        v = gpd.read_file(path).to_crs(5179)
        v["adm_cd"] = v["adm_cd"].astype(str).str.zfill(8)
        v["adm_cd2"] = v["adm_cd2"].astype(str).str.zfill(10)

        hit = v["adm_cd"].isin(sgis_name)
        for _, r in v[hit].iterrows():
            rows.append({"mois_code": r["adm_cd2"], "mois_name": r["adm_nm"], "kostat_code": r["adm_cd"],
                         "source_version": ver, "admin_dong_code": r["adm_cd"],
                         "admin_dong_name": sgis_name[r["adm_cd"]], "match_method": "code",
                         "overlap_ratio": 1.0, "name_same": True, "mapping_confidence": "high", "is_estimated": False})

        rest = v[~hit].copy()
        if len(rest):
            rest["src_area"] = rest.geometry.area
            inter = gpd.overlay(rest[["adm_cd2", "adm_nm", "adm_cd", "src_area", "geometry"]],
                                sgis[["ADM_CD", "geometry"]], how="intersection", keep_geom_type=True)
            inter["ratio"] = inter.geometry.area / inter["src_area"]
            inter = inter.sort_values(["adm_cd2", "ratio"], ascending=[True, False])
            for code2, g in inter.groupby("adm_cd2", sort=False):
                best = g.iloc[0]
                same = norm(best["adm_nm"]) == norm(sgis_name[best["ADM_CD"]])
                rows.append({"mois_code": code2, "mois_name": best["adm_nm"], "kostat_code": best["adm_cd"],
                             "source_version": ver, "admin_dong_code": best["ADM_CD"],
                             "admin_dong_name": sgis_name[best["ADM_CD"]], "match_method": "overlap",
                             "overlap_ratio": round(float(best["ratio"]), 3), "name_same": bool(same),
                             "mapping_confidence": confidence(best["ratio"]), "is_estimated": True})
                for k, (_, x) in enumerate(g.head(3).iterrows(), 1):
                    detail.append({"source_version": ver, "mois_code": code2, "mois_name": x["adm_nm"],
                                   "rank": k, "admin_dong_code": x["ADM_CD"], "admin_dong_name": sgis_name[x["ADM_CD"]],
                                   "overlap_ratio": round(float(x["ratio"]), 3)})
            missing = set(rest["adm_cd2"]) - set(inter["adm_cd2"])
            for code2 in missing:
                r = rest[rest["adm_cd2"] == code2].iloc[0]
                rows.append({"mois_code": code2, "mois_name": r["adm_nm"], "kostat_code": r["adm_cd"],
                             "source_version": ver, "admin_dong_code": None, "admin_dong_name": None,
                             "match_method": "none", "overlap_ratio": 0.0, "name_same": False,
                             "mapping_confidence": "none", "is_estimated": True})
        print(f"ver{ver}: 행정동 {len(v)}개 → 코드 일치 {int(hit.sum())}, 경계 겹침으로 연결 {len(rest)}")

    df = pd.DataFrame(rows)
    # 같은 행안부 코드가 여러 판에 나오면 하나로 합침 (연결 대상이 판마다 다르면 경고)
    conflict = df.groupby("mois_code")["admin_dong_code"].nunique()
    conflict = conflict[conflict > 1]
    df["source_versions"] = df.groupby("mois_code")["source_version"].transform(lambda s: " ".join(sorted(set(s))))
    order = {"code": 0, "overlap": 1, "none": 2}
    df = (df.assign(_o=df["match_method"].map(order))
            .sort_values(["mois_code", "_o", "source_version"], ascending=[True, True, False])
            .drop_duplicates("mois_code").drop(columns=["_o", "source_version"]))
    df["admin_boundary_version"] = BOUNDARY_VERSION
    df["processing_version"] = PROCESSING_VERSION
    cols = ["mois_code", "mois_name", "kostat_code", "admin_dong_code", "admin_dong_name", "admin_boundary_version",
            "match_method", "overlap_ratio", "name_same", "mapping_confidence", "is_estimated",
            "source_versions", "processing_version"]
    df[cols].to_csv(OUT_DIR / "mois_sgis_crosswalk.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(detail).to_csv(OUT_DIR / "mois_sgis_crosswalk_overlap_detail.csv", index=False, encoding="utf-8-sig")

    print(f"\n행안부 코드 {len(df):,}개 → SGIS 연결")
    print("  방법별:", df["match_method"].value_counts().to_dict())
    print("  신뢰도별:", df["mapping_confidence"].value_counts().to_dict())
    est = df[df["match_method"] != "code"]
    if len(est):
        print("\n경계 겹침으로 연결된 행정동 (검토용):")
        for _, r in est.iterrows():
            print(f"  {r['mois_code']} {r['mois_name']} → {r['admin_dong_code']} {r['admin_dong_name']} "
                  f"(겹침 {r['overlap_ratio']:.0%}, {r['mapping_confidence']}, 판 {r['source_versions']})")
    if len(conflict):
        print(f"\n※ 판마다 연결 대상이 다른 행안부 코드 {len(conflict)}개: {', '.join(conflict.index[:10])}")
    unused = sorted(set(sgis_name) - set(df["admin_dong_code"].dropna()))
    print(f"\n연결된 행안부 코드가 없는 SGIS 행정동 {len(unused)}개: "
          + ", ".join(f"{c} {sgis_name[c]}" for c in unused[:15]))
    print(f"\n저장: {OUT_DIR}/mois_sgis_crosswalk.csv, mois_sgis_crosswalk_overlap_detail.csv")


if __name__ == "__main__":
    main()
