"""
Copernicus DEM GLO-90 (ESA, 약 90m) 한국 범위 타일 다운로드

- 가입 없이 공개 저장소(AWS Open Data)에서 1°×1° 타일을 받음
- 범위: 북위 33~38°, 동경 124~131° (제주·백령도·울릉도·독도 포함)
- 바다만 있는 칸은 타일이 없어서 건너뜀 (정상)
- 이미 받은 타일은 건너뜀 (다시 실행해도 안전)

실행 (.venv 켜고 snow_project 폴더에서):
    python src/collect/fetch_dem.py
저장:
    data/bronze/reference/dem/copernicus_glo90/*.tif + manifest.jsonl
다음 단계:
    python src/features/elevation.py
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

BASE = "https://copernicus-dem-90m.s3.amazonaws.com"
OUT = Path("data/bronze/reference/dem/copernicus_glo90")
LATS = range(33, 39)    # N33 ~ N38
LONS = range(124, 132)  # E124 ~ E131


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    got, skipped, sea = 0, 0, 0
    with requests.Session() as s, (OUT / "manifest.jsonl").open("a", encoding="utf-8") as mf:
        for lat in LATS:
            for lon in LONS:
                name = f"Copernicus_DSM_COG_30_N{lat:02d}_00_E{lon:03d}_00_DEM"
                dest = OUT / f"{name}.tif"
                if dest.exists() and dest.stat().st_size > 0:
                    skipped += 1
                    continue
                url = f"{BASE}/{name}/{name}.tif"
                r = s.get(url, timeout=(10, 180))
                rec = {"tile": name, "url": url, "http_status": r.status_code,
                       "collected_at": datetime.now(timezone.utc).isoformat()}
                if r.status_code in (403, 404):
                    rec["status"] = "no_tile_sea"
                    sea += 1
                    print(f"N{lat} E{lon}: 타일 없음 (바다)")
                elif r.status_code == 200 and r.content:
                    dest.write_bytes(r.content)
                    rec.update(status="downloaded", size_bytes=len(r.content),
                               sha256=hashlib.sha256(r.content).hexdigest(), file=dest.name)
                    got += 1
                    print(f"N{lat} E{lon}: {len(r.content) / 1e6:.1f} MB")
                else:
                    rec["status"] = "failed"
                    mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    raise SystemExit(f"N{lat} E{lon}: HTTP {r.status_code} 실패 → 다시 실행하면 이어서 받아요")
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    total = len(list(OUT.glob("*.tif")))
    print(f"\n새로 받음 {got}개, 이미 있음 {skipped}개, 바다 {sea}개 → 타일 총 {total}개 ({OUT})")
    print("다음: python src/features/elevation.py")


if __name__ == "__main__":
    main()
