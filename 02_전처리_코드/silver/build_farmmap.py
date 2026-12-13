"""
Silver: 팜맵(농경지 전자지도) → 행정동별 농경지·시설 면적 (11/28, 노출 자료: 비닐하우스·온실 등 시설 규모)

    python src/silver/build_farmmap.py          (register_farmmap.py 다음에)

입력: data/bronze/reference/farmmap/농림수산식품교육문화정보원_팜맵공간정보_<시도>_20251231.zip
        (zip 안에 시군구마다 <연도>_<시도>_<시군구>.shp/.dbf, 좌표계 KGD2002 통합좌표계 = EPSG:5179, 글자 EUC-KR)
      data/bronze/reference/sgis_boundary_2025q2/bnd_dong_*.shp (SGIS 2025년 2분기 행정동 경계, EPSG:5179)
출력: data/silver/features/dong_farmmap.csv          행정동 3,559행
      data/silver/features/farmmap_validation.csv
      data/silver/features/farmmap_reconcile.csv    시군구 파일마다 .dbf 행 수 = .shp 도형 수 (지도 자료라 원천 레코드 표 대신)

방법
    - 필지마다 분류(CLSF_CD: 01 논, 02 밭, 03 과수, 04 시설, 그 밖), 면적(AREA, m²)을 읽음
    - 필지 위치 = 필지 테두리 상자(bbox)의 가운데 → 그 점이 들어가는 행정동에 더함
      (필지가 작아 행정동 경계에 걸친 필지만 옆 동으로 갈 수 있음, 경계 밖 필지 수는 검증표에)
    - "비경지"(농경지가 아닌 것으로 판독된 필지)는 농경지 면적에서 뺌
    - 시도 파일이 있는 행정동: 필지가 없으면 0 / 시도 파일이 없는 행정동: 빈 값 (모름)
    - 기준 연도: 시군구 파일 이름의 연도 (대부분 2025, 일부 2023), 행정동별로 가장 많은 필지의 연도
칸: farmmap_facility_area_m2 (시설), farmmap_facility_parcels, farmmap_paddy_area_m2 (논), farmmap_field_area_m2 (밭),
    farmmap_orchard_area_m2 (과수), farmmap_farmland_area_m2 (비경지 뺀 전체), farmmap_facility_share (시설 ÷ 전체),
    farmmap_base_year, farmmap_covered (시도 파일이 있으면 1)
"""
import glob
import struct
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
B, S = ROOT / "data" / "bronze", ROOT / "data" / "silver"
FM_DIR = B / "reference" / "farmmap"
SIDO = {"서울_세종_6대광역시": ["11", "21", "22", "23", "24", "25", "26", "29"], "경기도": ["31"], "강원특별자치도": ["32"],
        "충청북도": ["33"], "충청남도": ["34"], "전북특별자치도": ["35"], "전라남도": ["36"], "경상북도": ["37"],
        "경상남도": ["38"], "제주특별자치도": ["39"]}
CLS = {"01": "paddy", "02": "field", "03": "orchard", "04": "facility"}


def read_dbf(b, want, enc="cp949"):
    n = struct.unpack("<I", b[4:8])[0]
    hl, rl = struct.unpack("<HH", b[8:12])
    fields, off = [], 32
    while b[off] != 0x0D:
        f = b[off:off + 32]
        fields.append((f[:11].split(b"\0")[0].decode(), f[16]))
        off += 32
    arr = np.frombuffer(b[hl:hl + n * rl], dtype=np.uint8).reshape(n, rl)
    out, p = {}, 1
    for nm, ln in fields:
        if nm in want:
            out[nm] = [bytes(x).decode(enc, "replace").strip() for x in arr[:, p:p + ln]]
        p += ln
    return pd.DataFrame(out)


def shp_bbox_centers(b):
    off, xs, ys = 100, [], []
    while off < len(b):
        _, clen = struct.unpack(">ii", b[off:off + 8])
        c = b[off + 8:off + 8 + clen * 2]
        off += 8 + clen * 2
        if struct.unpack("<i", c[:4])[0] == 0:
            xs.append(np.nan); ys.append(np.nan)
            continue
        x0, y0, x1, y1 = struct.unpack("<4d", c[4:36])
        xs.append((x0 + x1) / 2); ys.append((y0 + y1) / 2)
    return np.array(xs), np.array(ys)


def names_in(z):
    m = {}
    for i in z.infolist():
        try:
            m[i.filename.encode("cp437").decode("cp949")] = i
        except (UnicodeEncodeError, UnicodeDecodeError):
            m[i.filename] = i
    return m


class DongLocator:
    """점 → 행정동 코드. geopandas가 있으면 공간 결합, 없으면 matplotlib Path (같은 결과)."""
    def __init__(self):
        shp = glob.glob(str(B / "reference/sgis_boundary_2025q2/bnd_dong_*.shp"))[0]
        try:
            import geopandas as gpd
            self.gpd = gpd
            d = gpd.read_file(shp)
            if d.crs is None or d.crs.to_epsg() != 5179:
                d = d.set_crs(5179, allow_override=True) if d.crs is None else d.to_crs(5179)
            d["ADM_CD"] = d["ADM_CD"].astype(str).str.zfill(8)
            self.dong = d[["ADM_CD", "geometry"]]
            self.codes = d["ADM_CD"].tolist()
        except ImportError:
            self.gpd = None
            self._load_paths(shp)

    def _load_paths(self, shp):
        from matplotlib.path import Path as MPath
        dbf = read_dbf(open(shp[:-4] + ".dbf", "rb").read(), {"ADM_CD"})
        b = open(shp, "rb").read()
        off, self.paths = 100, []
        for code in dbf["ADM_CD"]:
            _, clen = struct.unpack(">ii", b[off:off + 8])
            c = b[off + 8:off + 8 + clen * 2]
            off += 8 + clen * 2
            x0, y0, x1, y1 = struct.unpack("<4d", c[4:36])
            npart, npt = struct.unpack("<ii", c[36:44])
            parts = struct.unpack(f"<{npart}i", c[44:44 + 4 * npart])
            pts = np.frombuffer(c[44 + 4 * npart:44 + 4 * npart + 16 * npt], dtype="<f8").reshape(npt, 2)
            kinds = np.full(npt, MPath.LINETO)
            kinds[list(parts)] = MPath.MOVETO
            self.paths.append((code.zfill(8), x0, y0, x1, y1, MPath(pts, kinds)))
        self.codes = [p[0] for p in self.paths]

    def locate(self, x, y, prefixes):
        ok = ~(np.isnan(x) | np.isnan(y))
        out = np.full(len(x), None, dtype=object)
        if self.gpd is not None:
            dong = self.dong[self.dong["ADM_CD"].str[:2].isin(prefixes)]
            pts = self.gpd.GeoDataFrame({"i": np.where(ok)[0]}, geometry=self.gpd.points_from_xy(x[ok], y[ok]), crs=5179)
            j = self.gpd.sjoin(pts, dong, how="left", predicate="within").drop_duplicates("i")
            out[j["i"].to_numpy()] = j["ADM_CD"].to_numpy()
            return out
        xy = np.column_stack([x, y])
        for code, x0, y0, x1, y1, pth in self.paths:
            if code[:2] not in prefixes:
                continue
            m = ok & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (out == None)  # noqa: E711
            if m.any():
                idx = np.where(m)[0]
                out[idx[pth.contains_points(xy[idx])]] = code
        return out


def main():
    loc = DongLocator()
    zips = sorted(FM_DIR.glob("*.zip"))
    if not zips:
        raise SystemExit(f"{FM_DIR} 에 zip 없음 → register_farmmap.py 먼저")
    sums, v, covered, recon = [], {"zip_files": len(zips)}, set(), []
    for zp in zips:
        region = zp.stem.split("팜맵공간정보_")[1].rsplit("_", 1)[0]
        pref = SIDO[region]
        covered |= set(pref)
        z = zipfile.ZipFile(zp)
        nm = names_in(z)
        n_all = n_out = 0
        for dbfn in sorted(k for k in nm if k.endswith(".dbf")):
            d = read_dbf(z.read(nm[dbfn]), {"CLSF_CD", "CLSF_NM", "AREA"})
            x, y = shp_bbox_centers(z.read(nm[dbfn[:-4] + ".shp"]))
            # 행 수 대조 (원천 레코드 표 대신): 속성 표(.dbf) 행 수 = 도형(.shp) 수 = 읽은 필지 수
            recon.append({"zip": zp.name, "sigungu_file": dbfn.split("/")[-1], "dbf_rows": len(d), "shp_records": len(x),
                          "match": len(d) == len(x)})
            d["admin_dong_code"] = loc.locate(x, y, pref)
            d["AREA"] = pd.to_numeric(d["AREA"], errors="coerce").fillna(0)
            d["year"] = dbfn.split("/")[-1].split("_")[0]
            n_all += len(d)
            n_out += int(d["admin_dong_code"].isna().sum())
            sums.append(d.dropna(subset=["admin_dong_code"]))
        v[f"parcels_{region}"] = n_all
        v[f"parcels_outside_boundary_{region}"] = n_out
        print(f"{region}: 필지 {n_all:,}, 행정동 경계 밖 {n_out:,}")
    a = pd.concat(sums, ignore_index=True)
    v["class_counts"] = ";".join(f"{k}:{c}" for k, c in Counter(a["CLSF_CD"] + " " + a["CLSF_NM"]).most_common())
    a["cls"] = a["CLSF_CD"].map(CLS).fillna("other")
    farm = a[a["CLSF_NM"] != "비경지"]
    piv = farm.pivot_table(index="admin_dong_code", columns="cls", values="AREA", aggfunc="sum", fill_value=0)
    out = pd.DataFrame(index=pd.Index(loc.codes, name="admin_dong_code"))
    for k in ["facility", "paddy", "field", "orchard"]:
        out[f"farmmap_{k}_area_m2"] = piv[k] if k in piv else 0
    out["farmmap_farmland_area_m2"] = piv.sum(axis=1)
    out["farmmap_facility_parcels"] = farm[farm["cls"] == "facility"].groupby("admin_dong_code").size()
    out = out.fillna(0)
    out["farmmap_facility_share"] = out["farmmap_facility_area_m2"] / out["farmmap_farmland_area_m2"].replace(0, np.nan)
    out["farmmap_base_year"] = a.groupby("admin_dong_code")["year"].agg(lambda s: s.mode().iat[0]).reindex(out.index)
    out["farmmap_covered"] = out.index.str[:2].isin(covered).astype(int)
    num = [c for c in out.columns if c not in ("farmmap_covered", "farmmap_base_year")]
    out.loc[out["farmmap_covered"] == 0, num + ["farmmap_base_year"]] = np.nan   # 시도 파일 없음 → 모름
    out["farmmap_source"] = "팜맵공간정보 (농림수산식품교육문화정보원, 기준 20251231)"
    out["processing_version"] = "silver_v1"
    v.update({"dongs": len(out), "dongs_covered": int(out["farmmap_covered"].sum()),
              "dongs_with_facility": int((out["farmmap_facility_area_m2"] > 0).sum()),
              "facility_area_km2_total": round(out["farmmap_facility_area_m2"].sum() / 1e6, 1),
              "farmland_area_km2_total": round(out["farmmap_farmland_area_m2"].sum() / 1e6, 1),
              "base_year_counts": ";".join(f"{k}:{c}" for k, c in out["farmmap_base_year"].value_counts().items())})
    rc = pd.DataFrame(recon)
    v["sigungu_files"] = len(rc)
    v["reconcile_all_match"] = bool(rc["match"].all())
    (S / "features").mkdir(parents=True, exist_ok=True)
    rc.to_csv(S / "features/farmmap_reconcile.csv", index=False, encoding="utf-8-sig")
    out.reset_index().to_csv(S / "features/dong_farmmap.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([v]).T.rename(columns={0: "value"}).to_csv(S / "features/farmmap_validation.csv", encoding="utf-8-sig")
    print(pd.Series(v).to_string())


if __name__ == "__main__":
    main()
