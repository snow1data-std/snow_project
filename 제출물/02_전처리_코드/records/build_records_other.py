"""
원천 레코드 표 만들기 2 (팀장 담당 자료: 대설 특보, 사유시설 피해, 고속도로 사고)

build_records.py 는 시각마다 파일이 하나인 자료(기상·적설·노면)용이고,
이 코드는 파일 모양이 다른 자료를 같은 규칙으로 표로 펼친다.

규칙 (build_records.py 와 같음):
    - 한 행 = 원천 기록 1건, 값은 원본 글자 그대로 문자열
    - 추가 칸: source_dataset, bronze_file, source_record_id, processing_version
    - 원본 기록 수와 표 행 수를 대조해 _records/reconcile.csv 에 기록

자료별:
    warning          data/bronze/warning/kma_warning/S_YYYYMM.txt (달마다 1개, 기상청 텍스트)
                     → 컬럼 이름은 원본 머리줄(# TM_FC, TM_EF, ...) 그대로, 줄 끝 '=' 는 값이 아니라 제외
                     → source_record_id = S_YYYYMM:줄번호
    private_facility data/bronze/labels/private_facility/page_NNNNN.json.gz (1,000건씩)
                     → JSON 키 이름 = 컬럼 이름, 200페이지씩 나눠 저장
                     → source_record_id = page_NNNNN:순번
                     → 개인정보 칸은 표에 넣지 않음 (원본에는 그대로 있음): 비고(RMRK, 사람 이름),
                       상세 주소, 사진 번호, 사업자번호. 뺀 칸 이름은 reconcile.csv 에 기록
                     → 대조: 페이지 안 기록 수 = 표 행 수, manifest 의 record_count 와도 비교
    ex_accident      data/bronze/labels/ex_accident_weather/*.csv (고속도로 사고, cp949)
                     → 컬럼 이름은 원본 첫 줄 그대로, source_record_id = 파일이름:줄번호(머리줄 제외 1부터)
    livestock_farms  data/bronze/reference/livestock_farms/page_NNNNN.json (가축사육업 인허가, 100건씩, 11/27 추가)
                     → private_facility 와 같은 방식 (JSON 키 = 컬럼 이름, source_record_id = page_NNNNN:순번)
                     → 개인정보 칸은 표에 넣지 않음: 전화번호(TELNO), 사업장명(BPLC_NM, 개인 이름일 수 있음),
                       농가고유번호(FRMHS_UNQ_NO). 주소는 원천에서 이미 상세 번지가 가려져 있음
    sgis_farmhousehold data/bronze/reference/sgis_farmhousehold/<연도>/*.json (SGIS 농가통계, 11/27 추가)
                     → result 목록의 키 = 컬럼 이름, source_record_id = 파일이름:순번
                     → 시도(sido.json)·시군구(sgg_*.json)·읍면동(emd_*.json) 응답을 모두 넣고 level 칸으로 구분

사용법 (.venv 켜고 snow_project 폴더에서):
    python src/records/build_records_other.py warning
    python src/records/build_records_other.py private_facility        # 4,717페이지, 수 분~수십 분
    python src/records/build_records_other.py ex_accident
    python src/records/build_records_other.py warning private_facility ex_accident   # 한 번에
    python src/records/build_records_other.py private_facility --pages 1-5          # 일부만 시험
    python src/records/build_records_other.py public_facility agri_facility public_recovery   # 공공시설·농업시설·복구계획
    python src/records/build_records_other.py warning --format csv                  # pyarrow 없을 때
    python src/records/build_records_other.py livestock_farms sgis_farmhousehold     # 노출 자료 2종 (11/27)

저장:
    data/bronze/warning/kma_warning/_records/kma_warning_records.parquet
    data/bronze/labels/private_facility/_records/private_facility_part_001.parquet ... (200페이지씩)
    data/bronze/labels/ex_accident_weather/_records/ex_accident_weather_records.parquet
    각 폴더 _records/reconcile.csv

필요: pandas, pyarrow (Parquet 저장 시)
"""
import argparse
import csv
import gzip
import io
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

PROCESSING_VERSION = "records_v1"
PERSONAL_COLS = ["RMRK", "DAM_RGN_DADDR", "DAM_RGN_RONA_DADDR", "DAM_RGN_MNLNO", "DAM_RGN_SUBLOTNO", "BRNO",
                 "DAM_PHOTO_ID_1", "DAM_PHOTO_ID_2", "DAM_PHOTO_ID_3", "DAM_PHOTO_ID_4",
                 "EXMNR_NM", "FRST_RGTR_ID", "LAST_MDFR_ID",          # 조사자 이름, 입력자 ID
                 "TELNO", "BPLC_NM", "FRMHS_UNQ_NO"]                   # 가축사육업: 전화번호, 사업장명, 농가고유번호
# safetydata 페이지 자료: 이름 → (폴더, source_dataset)
PAGE_SETS = {
    "private_facility": "labels/private_facility",                       # 사유시설 피해
    "public_facility": "labels/safety_public_facility",                  # 공공시설 피해
    "agri_facility": "labels/safety_agri_facility",                      # 농업시설 피해
    "public_recovery": "labels/safety_recovery_public_facility",         # 공공시설 복구계획
    "livestock_farms": "reference/livestock_farms",                      # 가축사육업 인허가 (data.go.kr)
    "livestock_farms_refetch": "reference/livestock_farms/refetch_1128",  # 페이지 밀림 보충분 (11/28), 중복은 Silver에서 MNG_NO로 정리
}
PART_PAGES = 200


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def decode(raw):
    for enc in ("utf-8-sig", "cp949"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            pass
    return raw.decode("cp949", errors="replace"), "cp949(replace)"


def save(df, path, fmt):
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.astype("string")
    if fmt == "parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False, encoding="utf-8-sig")


def write_reconcile(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})


def add_meta(df, dataset, bronze_file, ids):
    df.insert(0, "source_dataset", dataset)
    df.insert(1, "bronze_file", bronze_file)
    df.insert(2, "source_record_id", ids)
    df.insert(3, "processing_version", PROCESSING_VERSION)
    return df


# ---------------------------------------------------------------- 대설 특보
def build_warning(root, fmt):
    folder = root / "warning" / "kma_warning"
    files = sorted(folder.glob("S_*.txt"))
    frames, recon = [], []
    for f in files:
        text, enc = decode(f.read_bytes())
        lines = text.splitlines()
        header = next((l for l in lines if l.startswith("#") and "TM_FC" in l and "," in l), None)
        if header is None:
            raise SystemExit(f"{f}: 컬럼 이름 줄(# TM_FC, ...)을 찾지 못함")
        names = [c.strip() for c in header.lstrip("#").split(",")]
        if names and names[-1] == "=":
            names = names[:-1]
        data = [(i + 1, l) for i, l in enumerate(lines) if l.strip() and not l.lstrip().startswith("#")]
        rows, bad = [], 0
        for _, l in data:
            parts = [p.strip() for p in l.split(",")]
            if parts and parts[-1] == "=":
                parts = parts[:-1]
            if len(parts) != len(names):
                bad += 1
                parts = (parts + [""] * len(names))[:len(names)]
            rows.append(parts)
        df = pd.DataFrame(rows, columns=names, dtype="string")
        add_meta(df, "warning/kma_warning", f.as_posix(), [f"{f.stem}:{ln}" for ln, _ in data])
        frames.append(df)
        recon.append({"file": f.name, "encoding": enc, "source_rows": len(data), "table_rows": len(df),
                      "field_count_mismatch_rows": bad, "match": len(data) == len(df)})
    table = pd.concat(frames, ignore_index=True)
    out = folder / "_records" / f"kma_warning_records.{fmt}"
    save(table, out, fmt)
    for r in recon:
        r.update(output=out.as_posix(), built_at=now())
    write_reconcile(folder / "_records" / "reconcile.csv", recon,
                    ["file", "encoding", "source_rows", "table_rows", "field_count_mismatch_rows", "match",
                     "output", "built_at"])
    ok = all(r["match"] for r in recon)
    print(f"warning: 파일 {len(files)}개, 원본 {sum(r['source_rows'] for r in recon):,}행 → 표 {len(table):,}행 "
          f"({'일치' if ok else '불일치 ← 확인 필요'})"
          + (f" / 칸 수 다른 행 {sum(r['field_count_mismatch_rows'] for r in recon)}"
             if any(r["field_count_mismatch_rows"] for r in recon) else ""))


# ---------------------------------------------------------------- 사유시설 피해 (safetydata 페이지)
def find_rows(o):
    if isinstance(o, list) and (not o or isinstance(o[0], dict)):
        return o
    if isinstance(o, dict):
        if "body" in o:
            return find_rows(o["body"])
        for v in o.values():
            r = find_rows(v)
            if r is not None:
                return r
    return None


def page_range(spec, n):
    if not spec:
        return 1, n
    a, b = spec.split("-")
    return int(a), int(b)


def build_pages(root, fmt, rel, dataset, pages_spec=None):
    folder = root / rel
    files = sorted(folder.glob("page_*.json.gz")) or sorted(folder.glob("page_*.json"))
    manifest = {}
    mf = folder / "manifest.jsonl"
    if mf.exists():
        for line in mf.read_text(encoding="utf-8").splitlines():
            if line.strip():
                m = json.loads(line)
                fname = m.get("bronze_file") or m.get("file") or ""
                if "overlap" in fname or "refetch_" in fname or m.get("probe"):
                    continue                                   # 겹침 확인용·보충용으로 다시 받은 파일은 제외 (보충분은 따로 한 세트)
                cnt = m.get("record_count", m.get("n_rows"))
                res = str(m.get("result", "00"))
                if cnt is not None and (res.startswith("00") or res == "0"):   # 가축사육업 API는 정상 = "0"
                    manifest[Path(fname).name] = cnt
    lo, hi = page_range(pages_spec, 10 ** 9)
    files = [f for f in files if lo <= int(re.search(r"page_(\d+)", f.name).group(1)) <= hi]
    out_dir = folder / "_records"
    recon, frames, part, part_first, cols_seen, total = [], [], 0, None, [], 0
    dropped = set()

    def flush():
        nonlocal frames, part, part_first
        if not frames:
            return
        part += 1
        table = pd.concat(frames, ignore_index=True)
        out = out_dir / f"{folder.name}_part_{part:03d}.{fmt}"
        save(table, out, fmt)
        for r in recon:
            if r.get("output") == "":
                r["output"] = out.as_posix()
        frames = []
        print(f"  {out.name}: {len(table):,}행 저장")

    for i, f in enumerate(files, 1):
        raw = f.read_bytes()
        if f.suffix == ".gz":
            raw = gzip.decompress(raw)
        text, _ = decode(raw)
        rows = find_rows(json.loads(text)) or []
        names = []
        for rec in rows:
            for k in rec:
                if k not in names:
                    names.append(k)
        for k in names:
            if k not in cols_seen:
                cols_seen.append(k)
        keep = [k for k in names if k not in PERSONAL_COLS]
        dropped |= set(names) - set(keep)
        df = pd.DataFrame([["" if rec.get(k) is None else str(rec.get(k)) for k in keep] for rec in rows],
                          columns=keep, dtype="string")
        stem = f.name.split(".")[0]
        add_meta(df, dataset, f.as_posix(), [f"{stem}:{j + 1}" for j in range(len(df))])
        frames.append(df)
        total += len(df)
        mcount = manifest.get(f.name)
        recon.append({"page": stem, "manifest_record_count": "" if mcount is None else mcount,
                      "source_rows": len(rows), "table_rows": len(df),
                      "match": len(rows) == len(df) and (mcount is None or int(mcount) == len(rows)),
                      "output": ""})
        if i % PART_PAGES == 0:
            flush()
        if i % 500 == 0:
            print(f"  {i:,}/{len(files):,}페이지, 지금까지 {total:,}행")
    flush()
    for r in recon:
        r.update(columns_excluded=" ".join(sorted(dropped)), built_at=now())
    write_reconcile(out_dir / "reconcile.csv", recon,
                    ["page", "manifest_record_count", "source_rows", "table_rows", "match", "output",
                     "columns_excluded", "built_at"])
    bad = [r["page"] for r in recon if not r["match"]]
    src = sum(r["source_rows"] for r in recon)
    print(f"{dataset}: 페이지 {len(files):,}개, 원본 {src:,}건 → 표 {total:,}행 "
          f"({'일치' if not bad else f'불일치 {len(bad)}페이지 ← 확인 필요: ' + ', '.join(bad[:5])})")
    if dropped:
        print(f"  표에 넣지 않은 개인정보 칸: {', '.join(sorted(dropped))}")


# ---------------------------------------------------------------- 고속도로 사고
def build_ex_accident(root, fmt):
    folder = root / "labels" / "ex_accident_weather"
    files = sorted(folder.glob("*.csv"))
    frames, recon = [], []
    for f in files:
        text, enc = decode(f.read_bytes())
        rows = list(csv.reader(io.StringIO(text)))
        names, data = [c.strip() for c in rows[0]], [r for r in rows[1:] if any(c.strip() for c in r)]
        bad = sum(1 for r in data if len(r) != len(names))
        data = [(r + [""] * len(names))[:len(names)] for r in data]
        df = pd.DataFrame(data, columns=names, dtype="string")
        add_meta(df, "labels/ex_accident_weather", f.as_posix(), [f"{f.stem}:{i + 1}" for i in range(len(df))])
        frames.append(df)
        recon.append({"file": f.name, "encoding": enc, "source_rows": len(data), "table_rows": len(df),
                      "field_count_mismatch_rows": bad, "match": len(data) == len(df)})
    table = pd.concat(frames, ignore_index=True)
    out = folder / "_records" / f"ex_accident_weather_records.{fmt}"
    save(table, out, fmt)
    for r in recon:
        r.update(output=out.as_posix(), built_at=now())
    write_reconcile(folder / "_records" / "reconcile.csv", recon,
                    ["file", "encoding", "source_rows", "table_rows", "field_count_mismatch_rows", "match",
                     "output", "built_at"])
    ok = all(r["match"] for r in recon)
    print(f"ex_accident: 파일 {len(files)}개, 원본 {sum(r['source_rows'] for r in recon):,}행 → 표 {len(table):,}행 "
          f"({'일치' if ok else '불일치 ← 확인 필요'})")


# ---------------------------------------------------------------- SGIS 농가통계
def build_sgis_farm(root, fmt):
    base = root / "reference" / "sgis_farmhousehold"
    for ydir in sorted(p for p in base.iterdir() if p.is_dir()):
        files = sorted(ydir.glob("*.json"))
        if not files:
            print(f"  {ydir.name}: 응답 파일 없음 (manifest만 있음) → 건너뜀")
            continue
        frames, recon = [], []
        for f in files:
            body = json.loads(decode(f.read_bytes())[0])
            rows = body.get("result") or []
            names = list(dict.fromkeys(k for r in rows for k in r))
            df = pd.DataFrame([["" if r.get(k) is None else str(r.get(k)) for k in names] for r in rows],
                              columns=names, dtype="string")
            level = "sido" if f.stem == "sido" else ("sgg" if f.stem.startswith("sgg_") else "emd")
            df.insert(0, "level", level)
            df.insert(1, "year", ydir.name)
            add_meta(df, "reference/sgis_farmhousehold", f.as_posix(), [f"{f.stem}:{j + 1}" for j in range(len(df))])
            frames.append(df)
            recon.append({"file": f.name, "level": level, "errCd": body.get("errCd"), "source_rows": len(rows),
                          "table_rows": len(df), "match": len(rows) == len(df)})
        table = pd.concat(frames, ignore_index=True)
        out = ydir / "_records" / f"sgis_farmhousehold_{ydir.name}_records.{fmt}"
        save(table, out, fmt)
        for r in recon:
            r.update(output=out.as_posix(), built_at=now())
        write_reconcile(ydir / "_records" / "reconcile.csv", recon,
                        ["file", "level", "errCd", "source_rows", "table_rows", "match", "output", "built_at"])
        n_emd = int((table["level"] == "emd").sum())
        ok = all(r["match"] for r in recon)
        print(f"sgis_farmhousehold {ydir.name}: 파일 {len(files)}개, 원본 {sum(r['source_rows'] for r in recon):,}행 "
              f"→ 표 {len(table):,}행 (읍면동 {n_emd:,}행, {'일치' if ok else '불일치 ← 확인 필요'})")


def main():
    ap = argparse.ArgumentParser(description="원천 레코드 표 만들기 2 (특보·사유시설·고속도로 사고·노출 자료)")
    ap.add_argument("items", nargs="+", help="warning / ex_accident / private_facility / public_facility / agri_facility / public_recovery")
    ap.add_argument("--format", default="parquet", help="parquet (기본) / csv")
    ap.add_argument("--root", default="data/bronze")
    ap.add_argument("--pages", default=None, help="private_facility 일부만 (예: 1-5)")
    args = ap.parse_args()
    if args.format not in ("parquet", "csv"):
        raise SystemExit("--format 은 parquet 또는 csv")
    if args.format == "parquet":
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            raise SystemExit("pyarrow 가 없습니다: python -m pip install pyarrow  (또는 --format csv)")
    root = Path(args.root)
    for item in args.items:
        print(f"\n===== {item} =====")
        if item == "warning":
            build_warning(root, args.format)
        elif item in PAGE_SETS:
            build_pages(root, args.format, PAGE_SETS[item], PAGE_SETS[item], args.pages)
        elif item == "ex_accident":
            build_ex_accident(root, args.format)
        elif item == "sgis_farmhousehold":
            build_sgis_farm(root, args.format)
        else:
            raise SystemExit(f"모르는 자료: {item} (warning / ex_accident / sgis_farmhousehold / {' / '.join(PAGE_SETS)})")
    print("\n대조 기록: 각 자료 폴더의 _records/reconcile.csv")


if __name__ == "__main__":
    main()
