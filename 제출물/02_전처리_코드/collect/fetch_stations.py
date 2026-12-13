"""
AWS 지점정보를 2024-01 ~ 2025-12 매월 1일 기준으로 받아 파일별로 저장

사용법 (작업 폴더에서):
    python src/collect/fetch_stations.py

저장 위치:
    data/bronze/reference/stations/aws_stn_inf_202401.txt ... aws_stn_inf_202512.txt
    data/bronze/reference/stations/manifest.jsonl  (요청 조건·수집 시각·checksum, 키 제외)
"""
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

ENDPOINT = "https://apihub.kma.go.kr/api/typ01/url/stn_inf.php"
OUT_DIR = Path("data/bronze/reference/stations")

load_dotenv()
key = os.getenv("KMA_API_KEY")
if not key:
    raise SystemExit(".env 에 KMA_API_KEY 가 없습니다.")

OUT_DIR.mkdir(parents=True, exist_ok=True)

for year in (2024, 2025):
    for month in range(1, 13):
        tm = f"{year}{month:02d}010000"
        params = {"inf": "AWS", "stn": "", "tm": tm, "help": "1"}
        out = OUT_DIR / f"aws_stn_inf_{year}{month:02d}.txt"

        res = requests.get(ENDPOINT, params={**params, "authKey": key}, timeout=60)
        out.write_bytes(res.content)

        with (OUT_DIR / "manifest.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "file": out.name,
                "endpoint": ENDPOINT,
                "params": params,
                "http_status": res.status_code,
                "collected_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "bytes": len(res.content),
                "sha256": hashlib.sha256(res.content).hexdigest(),
            }, ensure_ascii=False) + "\n")

        print(f"{tm}  HTTP {res.status_code}  {len(res.content):,} bytes  -> {out}")
