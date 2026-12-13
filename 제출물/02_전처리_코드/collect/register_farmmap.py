"""
팜맵공간정보(SHP) 시도 파일 정리 (11/28): 직접 내려받은 zip → Bronze 폴더 + 수집 기록

    python src/collect/register_farmmap.py

- 공공데이터포털 파일데이터 (농림수산식품교육문화정보원, 이용허락 제한 없음, 기준 20251231)
- _incoming/농림수산식품교육문화정보원_팜맵공간정보_*.zip 을 data/bronze/reference/farmmap/ 으로 옮김 (내용은 그대로)
- data/bronze/reference/farmmap/manifest.jsonl 에 파일마다 한 줄: 출처 페이지, 파일 이름, 크기, sha256,
  받은 시각(파일 수정 시각), zip 안 시군구 수와 기준 연도 (요청 기록이 없는 직접 내려받기라 새로 작성)
- 이미 기록된 파일은 건너뜀
"""
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC, DST = ROOT / "_incoming", ROOT / "data" / "bronze" / "reference" / "farmmap"
PAGES = {"서울_세종_6대광역시": "15104481", "경기도": "15104483", "충청북도": "15104484", "충청남도": "15104485",
         "전북특별자치도": "15104486", "전라남도": "15104487", "경상북도": "15104488", "경상남도": "15104489",
         "강원특별자치도": "15104490", "제주특별자치도": "15104491"}
KST = timezone(timedelta(hours=9))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def inner_names(z):
    out = []
    for i in z.infolist():
        try:
            out.append(i.filename.encode("cp437").decode("cp949"))
        except (UnicodeEncodeError, UnicodeDecodeError):
            out.append(i.filename)
    return out


def main():
    DST.mkdir(parents=True, exist_ok=True)
    for p in sorted(SRC.glob("농림수산식품교육문화정보원_팜맵공간정보_*.zip")):
        target = DST / p.name
        if target.exists():
            print("이미 있음, 건너뜀:", p.name)
            continue
        shutil.move(str(p), str(target))
        print("옮김:", p.name)
    man = DST / "manifest.jsonl"
    done = set()
    if man.exists():
        done = {json.loads(l)["file"] for l in man.read_text(encoding="utf-8").splitlines() if l.strip()}
    with man.open("a", encoding="utf-8") as f:
        for p in sorted(DST.glob("*.zip")):
            if p.name in done:
                continue
            region = p.stem.split("팜맵공간정보_")[1].rsplit("_", 1)[0]
            names = inner_names(zipfile.ZipFile(p))
            shp = [n for n in names if n.endswith(".shp")]
            years = Counter(n.split("/")[-1].split("_")[0] for n in shp)
            rec = {"file": p.name, "region": region, "provider": "농림수산식품교육문화정보원 (공공데이터포털 파일데이터)",
                   "source_page": f"https://www.data.go.kr/data/{PAGES.get(region, '')}/fileData.do",
                   "license": "이용허락범위 제한 없음", "data_reference_date": p.stem.rsplit("_", 1)[1],
                   "how": "브라우저 직접 내려받기 (API 아님)", "bytes": p.stat().st_size, "sha256": sha256(p),
                   "downloaded_at": datetime.fromtimestamp(p.stat().st_mtime, KST).isoformat(timespec="seconds"),
                   "sigungu_files": len(shp), "sigungu_years": dict(years),
                   "recorded_at": datetime.now(KST).isoformat(timespec="seconds")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"기록: {region} 시군구 {len(shp)}개 {dict(years)} {rec['bytes'] / 1e6:,.0f}MB")
    # 표준 수집 기록 표 (다른 Bronze의 manifest_standard.csv와 같은 칸)
    import csv
    cols = ["dataset_id", "file", "provider", "dataset_name", "endpoint", "request_params_redacted", "http_status",
            "result_code", "status", "n_rows", "total_count", "attempts", "bytes", "sha256", "collected_at",
            "license_url", "license_note"]
    rows = []
    for l in man.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        rows.append({"dataset_id": "farmmap", "file": r["file"], "provider": r["provider"],
                     "dataset_name": f"팜맵공간정보 {r['region']} (기준 {r['data_reference_date']}, 시군구 {r['sigungu_files']}개)",
                     "endpoint": r["source_page"], "request_params_redacted": "{}", "http_status": "", "result_code": "",
                     "status": "ok", "n_rows": "", "total_count": "", "attempts": 1, "bytes": r["bytes"], "sha256": r["sha256"],
                     "collected_at": r["downloaded_at"], "license_url": r["source_page"], "license_note": r["license"]})
    with open(DST / "manifest_standard.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    missing = [r for r in PAGES if not any(r in q.name for q in DST.glob("*.zip"))]
    print("없는 시도 파일:", missing or "없음 (전국 10개 모두 있음)")


if __name__ == "__main__":
    main()
