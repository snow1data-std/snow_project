"""
고속도로 공공데이터 포털 '설해취약구간' OpenAPI 전체 수집
    https://data.ex.co.kr/openapi/basicinfo/openApiInfoM?apiId=0167
    호출 주소: https://data.ex.co.kr/openapi/ctsrRiskMap/snowLeakSect
    컬럼: mnof 본부, brof 지사, routeNm 노선, stpn 시점(km), enpt 종점(km), lnctCrvn 종단선형, planeCrvn 평면선형, slcnReason 선정사유

사용법 (.venv 켜고 snow_project 폴더에서):
    python src/collect/fetch_snow_vulnerable.py

인증키: .env 의 EX_API_KEY
저장: data/bronze/reference/snow_vulnerable/page_0001.json ... , snow_vulnerable_sections.csv, manifest.jsonl (키는 저장 안 함)
"""
import csv
import hashlib
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import requests

try:   # 일부 공공 사이트 인증서 문제 대비 (윈도우 인증서 저장소 사용)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

URL = "https://data.ex.co.kr/openapi/ctsrRiskMap/snowLeakSect"
OUT_DIR = Path("data/bronze/reference/snow_vulnerable")
ROWS = 100


def load_key():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        if Path(".env").exists():
            for line in Path(".env").read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    key = os.getenv("EX_API_KEY")
    if not key:
        raise SystemExit(".env 에 EX_API_KEY 가 없습니다.")
    return key


def find_rows(body):
    """응답 JSON 안에서 dict 목록(실제 데이터)을 찾음"""
    if isinstance(body, dict):
        for k, v in body.items():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return v
        for v in body.values():
            r = find_rows(v)
            if r:
                return r
    return []


def main():
    key = load_key()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    page, rows_all, total = 1, [], None
    while True:
        params = {"type": "json", "numOfRows": str(ROWS), "pageNo": str(page)}
        res = requests.get(URL, params={"key": key, **params}, timeout=120)
        raw = res.content
        rec = {"file": f"page_{page:04d}.json", "endpoint": URL, "params": params, "http_status": res.status_code,
               "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
               "collected_at": datetime.now().astimezone().isoformat(timespec="seconds")}
        try:
            body = res.json()
        except ValueError:
            print(f"HTTP {res.status_code}, JSON 아님. 응답 앞부분:\n{raw[:400].decode('utf-8', 'replace')}")
            return
        rows = find_rows(body)
        rec.update(code=body.get("code"), message=body.get("message"), n_rows=len(rows))
        with (OUT_DIR / "manifest.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if not rows:
            print(f"HTTP {res.status_code}, 데이터 없음. code={body.get('code')} message={body.get('message')}")
            print(json.dumps(body, ensure_ascii=False)[:500])
            return
        (OUT_DIR / rec["file"]).write_bytes(raw)
        total = total or int(body.get("count") or 0) or None
        rows_all += rows
        print(f"page {page}: {len(rows)}행 (전체 {total or '?'}건)")
        pages = int(body.get("pageSize") or 0) or (math.ceil(total / ROWS) if total else page)
        if page >= pages or (total and len(rows_all) >= total):
            break
        page += 1
        time.sleep(0.5)

    cols = [c for c in rows_all[0] if c not in ("pageNo", "numOfRows", "pageSize", "message", "code")]
    with (OUT_DIR / "snow_vulnerable_sections.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows_all)
    print(f"\n받은 구간 {len(rows_all):,}개, 컬럼: {', '.join(cols)}")
    for r in rows_all[:3]:
        print("  ", {c: r.get(c) for c in cols})
    by_route = {}
    for r in rows_all:
        by_route[r.get("routeNm")] = by_route.get(r.get("routeNm"), 0) + 1
    print("노선별 구간 수 (상위 10):", dict(sorted(by_route.items(), key=lambda x: -x[1])[:10]))
    print(f"\n저장: {OUT_DIR}/snow_vulnerable_sections.csv")


if __name__ == "__main__":
    main()
