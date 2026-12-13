"""
공공데이터포털 '행정안전부_통계연보_자연재난 월별-시설별 피해' 전체 수집 (검증용 합계 자료)
    https://www.data.go.kr/data/15107570/openapi.do
    호출 주소: https://apis.data.go.kr/1741000/NaturalDisasterMonthlyFacility/getNaturalDisasterMonthlyFacility
    컬럼: wrttimeid(통계연보 연도), seq, dt(월), 사망·실종, 이재민, 피해액(합계·건물·선박·농경지·공공시설·사유시설)

사용법 (.venv 켜고 snow_project 폴더에서):
    python src/collect/fetch_monthly_damage.py

인증키: .env 의 DATA_MONTH_API_KEY
    공공데이터포털의 '일반 인증키(Decoding)'를 넣는 게 기본. Encoding 키(%가 들어간 것)를 넣어도 자동으로 풀어서 사용
    ※ 신청 직후에는 키가 활성화되기까지 1~2시간 걸릴 수 있음 (SERVICE_KEY_IS_NOT_REGISTERED_ERROR)

저장: data/bronze/labels/mois_monthly_damage/page_0001.xml ... + manifest.jsonl (키는 저장 안 함)
"""
import hashlib
import json
import math
import os
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote

import requests

URL = "https://apis.data.go.kr/1741000/NaturalDisasterMonthlyFacility/getNaturalDisasterMonthlyFacility"
OUT_DIR = Path("data/bronze/labels/mois_monthly_damage")
ROWS = int(os.getenv("ROWS", "10"))   # 행안부 API는 한 번에 받는 행 수가 크면 HTTP_ERROR(04)가 나는 경우가 있어 100으로 시작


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
    key = os.getenv("DATA_MONTH_API_KEY")
    if not key:
        raise SystemExit(".env 에 DATA_MONTH_API_KEY 가 없습니다.")
    return unquote(key) if "%" in key else key


def local(tag):
    return tag.split("}")[-1]


def parse(raw):
    """(전체 건수, 행 목록[dict], 결과 메시지)"""
    root = ET.fromstring(raw)
    total, msg = None, []
    for el in root.iter():
        name = local(el.tag).lower()
        if name in ("totalcount", "total_count") and (el.text or "").strip().isdigit():
            total = int(el.text.strip())
        if name in ("resultmsg", "result_msg", "returnauthmsg", "errmsg", "returnreasoncode") and el.text:
            msg.append(el.text.strip())
    rows = [{local(c.tag): (c.text or "").strip() for c in r} for r in root.iter() if local(r.tag).lower() == "row"]
    return total, rows, " / ".join(msg)


import sys
EXTRA = {"type": "xml", **dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)}   # type=xml 이 있어야 HTTP_ERROR(04) 없이 응답함


def main():
    key = load_key()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    page, total, all_rows = 1, None, []
    while True:
        params = {"pageNo": str(page), "numOfRows": str(ROWS), **EXTRA}
        res = requests.get(URL, params={"serviceKey": key, **params}, timeout=120)
        raw = res.content
        out = OUT_DIR / f"page_{page:04d}.xml"
        rec = {"file": out.name, "endpoint": URL, "params": params, "http_status": res.status_code,
               "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
               "collected_at": datetime.now().astimezone().isoformat(timespec="seconds")}
        try:
            t, rows, msg = parse(raw)
        except ET.ParseError:
            print(f"HTTP {res.status_code}, XML 아님. 응답 앞부분:\n{raw[:400].decode('utf-8', 'replace')}")
            (OUT_DIR / "error_response.txt").write_bytes(raw[:5000])
            return
        rec.update(n_rows=len(rows), result_msg=msg)
        with (OUT_DIR / "manifest.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if not rows:
            print(f"HTTP {res.status_code}, 데이터 없음. 메시지: {msg or '(없음)'}")
            print(raw[:600].decode("utf-8", "replace"))
            return
        out.write_bytes(raw)
        total = total or t
        all_rows += rows
        print(f"page {page}: {len(rows)}행 (전체 {total if total is not None else '?'}건)")
        if total is None or page >= math.ceil(total / ROWS):
            break
        page += 1
        time.sleep(0.5)

    cols = list(all_rows[0])
    print(f"\n받은 행 {len(all_rows):,}개, 컬럼 {len(cols)}개: {', '.join(cols)}")
    for r in all_rows[:3]:
        print("  ", r)
    for c in cols:   # 연도·월로 보이는 컬럼의 범위
        if any(k in c.lower() for k in ("yr", "year", "yy", "mm", "month", "ym", "년", "월")):
            vals = sorted({r[c] for r in all_rows if r.get(c)})
            print(f"  {c}: {vals[0]} ~ {vals[-1]} ({len(vals)}종)")
    print(f"\n저장: {OUT_DIR}/")


if __name__ == "__main__":
    main()
