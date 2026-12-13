"""
ITS 국가교통정보센터 돌발상황정보 수집

※ 돌발상황 Open API(eventInfo)는 '지금 진행 중인' 돌발만 돌려주고 날짜 조회가 안 됨
  → 2024~2025 과거 이력은 사이트의 날짜별 Data File(zip)로 받음 (키 필요 없음)
  → ITS_API_KEY 는 --api-test 로 키가 되는지 확인할 때만 사용

사용법 (.venv 켜고 snow_project 폴더에서):
    python src/collect/fetch_its_events.py --dry-run                       # 받을 날짜 수만 확인
    python src/collect/fetch_its_events.py --start 20241127 --end 20241127 # 하루만 시험
    python src/collect/fetch_its_events.py                                 # 2024-01-01 ~ 2025-12-31 전체
    python src/collect/fetch_its_events.py --api-test                      # 실시간 API 키 확인

저장:
    data/bronze/road/its_event/<YYYYMM>/<YYYYMMDD>.zip   원본 zip (안에 [EVENT]YYYY-MM-DD.csv)
    data/bronze/road/its_event/manifest.jsonl            날짜별 요청 URL·상태·크기·sha256·행 수·눈 관련 행 수
    data/bronze/road/its_event/api_test/eventInfo_<시각>.json  (--api-test, 키는 저장 안 함)

CSV 컬럼: 돌발일시, 관리기관, 도로타입, 도로번호, 도로명, 방향, 돌발구분, 돌발상세구분, 돌발내용, X, Y, 링크아이디, 돌발종료일시

동작:
    - 이미 받은 날짜(정상 zip)는 건너뜀 → 끊겨도 같은 명령으로 다시 실행하면 이어 받음
    - 실패한 날짜는 manifest 에 기록하고 마지막에 목록 출력
"""
import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv

# its.go.kr 서버는 중간 인증서를 보내지 않아 파이썬 기본 인증서 목록으로는 검증 실패(CERTIFICATE_VERIFY_FAILED)
# → 윈도우 인증서 저장소(브라우저와 같은 방식)로 검증하도록 truststore 사용 (pip install truststore)
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    print("※ truststore 가 없습니다. 인증서 오류가 나면: pip install truststore")

FILE_URL = "https://www.its.go.kr/opendata/fileDownload/event/{y}/{ymd}.zip"
API_URL = "https://openapi.its.go.kr:9443/eventInfo"
OUT_DIR = Path("data/bronze/road/its_event")
SNOW = re.compile(r"적설|강설|대설|결빙|제설|눈길|폭설")
SLEEP_SEC = 0.5
RETRY = 3


def days(start, end):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def read_csv_lines(content):
    """zip 안 CSV를 읽어 (파일명, 데이터 행 목록) 반환"""
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        name = z.namelist()[0]
        raw = z.read(name)
    for enc in ("utf-8-sig", "cp949"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", errors="replace")
    lines = [l for l in text.splitlines() if l.strip()]
    return name, lines[1:]


def is_valid_zip(path):
    try:
        with zipfile.ZipFile(path) as z:
            return len(z.namelist()) > 0
    except (zipfile.BadZipFile, OSError):
        return False


def fetch_files(start, end, dry_run):
    targets = [d for d in days(start, end)]
    todo = [d for d in targets
            if not is_valid_zip(OUT_DIR / d.strftime("%Y%m") / f"{d:%Y%m%d}.zip")]
    print(f"기간 {start} ~ {end}: 전체 {len(targets)}일, 받을 날짜 {len(todo)}일 (이미 받음 {len(targets) - len(todo)}일)")
    if dry_run or not todo:
        return

    session = requests.Session()
    failed = []
    manifest = OUT_DIR / "manifest.jsonl"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for i, d in enumerate(todo, 1):
        ymd = f"{d:%Y%m%d}"
        url = FILE_URL.format(y=d.year, ymd=ymd)
        out = OUT_DIR / d.strftime("%Y%m") / f"{ymd}.zip"
        rec = {"date": ymd, "url": url}
        res, err = None, None
        for attempt in range(1, RETRY + 1):
            try:
                res = session.get(url, timeout=60)
                break
            except requests.RequestException as e:
                err = str(e)
                time.sleep(2 * attempt)

        if res is None:
            rec.update(status="request_error", error=err)
        else:
            content = res.content
            rec.update(http_status=res.status_code, bytes=len(content),
                       sha256=hashlib.sha256(content).hexdigest())
            if res.status_code == 200 and content[:2] == b"PK":
                try:
                    name, rows = read_csv_lines(content)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(content)
                    rec.update(status="ok", file=str(out.relative_to(OUT_DIR)), inner_file=name,
                               n_rows=len(rows), n_snow_rows=sum(bool(SNOW.search(r)) for r in rows))
                except (zipfile.BadZipFile, IndexError) as e:
                    rec.update(status="bad_zip", error=str(e))
            else:
                rec.update(status="not_zip")
        rec["collected_at"] = datetime.now().astimezone().isoformat(timespec="seconds")

        with manifest.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if rec["status"] == "ok":
            print(f"[{i}/{len(todo)}] {ymd}  {rec['bytes']:,} bytes  행 {rec['n_rows']:,}  눈 관련 {rec['n_snow_rows']:,}")
        else:
            failed.append(ymd)
            print(f"[{i}/{len(todo)}] {ymd}  실패 ({rec['status']}, HTTP {rec.get('http_status')})")
        time.sleep(SLEEP_SEC)

    print(f"\n완료: 성공 {len(todo) - len(failed)}일, 실패 {len(failed)}일")
    if failed:
        print("실패 날짜 (같은 명령으로 다시 실행하면 이어 받음):", ", ".join(failed))


def api_test():
    load_dotenv()
    key = os.getenv("ITS_API_KEY")
    if not key:
        raise SystemExit(".env 에 ITS_API_KEY 가 없습니다.")
    params = {"type": "all", "eventType": "all", "getType": "json"}
    res = requests.get(API_URL, params={**params, "apiKey": key}, timeout=60)
    out_dir = OUT_DIR / "api_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"eventInfo_{datetime.now():%Y%m%d%H%M}.json"
    out.write_bytes(res.content)
    print(f"HTTP {res.status_code}, {len(res.content):,} bytes -> {out}  (키는 파일에 저장 안 함)")
    try:
        body = res.json()
        header = body.get("header", body)
        print("결과:", header.get("resultCode"), header.get("resultMsg"))
        items = (body.get("body") or {}).get("items") or body.get("data") or []
        if isinstance(items, dict):
            items = items.get("item", [])
        if isinstance(items, dict):
            items = [items]
        print(f"현재 진행 중인 돌발 {len(items)}건")
        for it in items[:3]:
            print(" ", it.get("startDate"), it.get("eventType"), it.get("eventDetailType"), it.get("message"))
    except ValueError:
        print(res.text[:300])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20240101", help="YYYYMMDD")
    ap.add_argument("--end", default="20251231", help="YYYYMMDD")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--api-test", action="store_true", help="실시간 API로 ITS_API_KEY 확인")
    args = ap.parse_args()

    if args.api_test:
        api_test()
        return
    start = datetime.strptime(args.start, "%Y%m%d").date()
    end = datetime.strptime(args.end, "%Y%m%d").date()
    if start > end:
        sys.exit("--start 가 --end 보다 늦습니다.")
    fetch_files(start, end, args.dry_run)


if __name__ == "__main__":
    main()
