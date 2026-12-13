"""
행정안전부_동물_가축사육업 조회서비스 (지방행정 인허가 정보) 전체 수집 → 행정동별 축사 수(노출 자료)용

    End Point: https://apis.data.go.kr/1741000/livestock_farming_v2   키: .env 의 ANM_API_KEY

사용법 (.venv 켜고 snow_project 폴더에서):
    python src/collect/fetch_livestock_farms.py --probe    # 호출 형식 찾기: 몇 가지 주소·조건으로 1번씩 호출해 응답 모양을 보여 줌
    python src/collect/fetch_livestock_farms.py --probe --path <요청주소>   # 포털 '상세기능'의 요청주소 하나만 시험
    python src/collect/fetch_livestock_farms.py            # 전체 수집 (probe에서 찾은 형식으로, 받은 페이지는 건너뛰고 이어 받음)

    python src/collect/fetch_livestock_farms.py --count    # 조건별 건수만 확인 (호출 4번)
    python src/collect/fetch_livestock_farms.py --query active          # 조건별로 나눠 받기 (아래 QUERIES)
    python src/collect/fetch_livestock_farms.py --query closed_since2024
    python src/collect/fetch_livestock_farms.py --query suspended

저장 (키는 저장·출력 안 함):
    조건 없이: data/bronze/reference/livestock_farms/page_00001.json ... + manifest.jsonl + state.json
    --query  : data/bronze/reference/livestock_farms/<query>/page_00001.json ... (조건은 state.json 에 기록)
    ※ 조건 없이 받기는 504가 잦아 매우 느려서(1,998페이지) 11/27 중간에 멈추고 조건별 받기로 바꿈
"""
import argparse
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import requests
from urllib.parse import unquote

ROOT = "https://apis.data.go.kr/1741000/"
BASE = ROOT + "livestock_farming_v2"
# 포털 상세기능(swagger) 기준: GET /info_v2 (데이터 조회), /history_v2 (이력조회)
#   요청: serviceKey, pageNo, numOfRows(최대 100), returnType=json, cond[...] (인허가일자·영업상태 등 선택 조건)
#   응답: response.body.items.item[] — MNG_NO(관리번호), BPLC_NM, SALS_STTS_CD/NM(영업상태), LCPMT_YMD(인허가일자),
#         CLSBIZ_YMD(폐업일자), PRMN_LSFBIZ_SPECS(주사육업종), LCTN_AREA(소재지면적), CRD_INFO_X/Y(EPSG:5174) 등
OPS = ["/info_v2", "/info", ""]
ALT_BASES = []
TYPE_PARAMS = [{"returnType": "json"}, {}]
OUT = Path("data/bronze/reference/livestock_farms")
ROWS = 100          # 포털 명세 최대값
SLEEP = 0.2
RETRIES = 40        # 실패한 페이지 다시 시도 횟수 (5·10·20·40초, 그다음 2분씩 → 밤새 두어도 거의 안 멈춤)
# 2024~2025년에 영업한 곳만 받기 위한 조건 (영업상태코드 01 영업/정상, 02 휴업, 03 폐업)
QUERIES = {
    "active": {"cond[SALS_STTS_CD::EQ]": "01"},
    "suspended": {"cond[SALS_STTS_CD::EQ]": "02"},
    "closed_since2024": {"cond[SALS_STTS_CD::EQ]": "03", "cond[DAT_UPDT_PNT::GTE]": "20240101000000"},
}         # 실패한 페이지를 다시 시도하는 횟수 (5·10·20·40·60초 쉬고)


def load_env():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        if Path(".env").exists():
            for line in Path(".env").read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def find_rows(obj):
    """응답 안에서 가장 긴 '딕셔너리 리스트'를 찾음 (items/item/row 등 이름이 달라도)"""
    best = []
    if isinstance(obj, list):
        if obj and all(isinstance(x, dict) for x in obj):
            best = obj
        for x in obj:
            r = find_rows(x)
            if len(r) > len(best):
                best = r
    elif isinstance(obj, dict):
        for v in obj.values():
            r = find_rows(v)
            if len(r) > len(best):
                best = r
    return best


def find_key(obj, names):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in names and not isinstance(v, (dict, list)):
                return v
            r = find_key(v, names)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for x in obj:
            r = find_key(x, names)
            if r is not None:
                return r
    return None


def call(key, op, tp, page, rows, base=None):
    params = {"pageNo": str(page), "numOfRows": str(rows), **tp}
    res = requests.get((base or BASE) + op, params={"serviceKey": key, **params}, timeout=120)
    try:
        body = res.json()
    except ValueError:
        body = None
    return res, params, body


def log(rec):
    with (OUT / "manifest.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def probe(key, path=None):
    """path를 주면 그 주소 하나만 시험 (공공데이터포털 '상세기능'의 요청주소)"""
    combos = [(path, "", tp) for tp in TYPE_PARAMS] if path else \
             [(b, op, tp) for b in [BASE] + ALT_BASES for op in OPS for tp in TYPE_PARAMS]
    found, last = None, None
    for base, op, tp in combos:
        try:
            res, params, body = call(key, op, tp, 1, 5, base)
        except requests.RequestException as e:
            print(f"  {base.replace(ROOT, '')}{op} {tp}: 연결 오류 {type(e).__name__}")
            continue
        rows = find_rows(body) if body is not None else []
        total = find_key(body, {"totalCount", "total_count", "totalcount"}) if body is not None else None
        code = find_key(body, {"resultCode", "result_code"}) if body is not None else None
        msg = find_key(body, {"resultMsg", "result_msg"}) if body is not None else None
        err = ""
        if "<errMsg>" in res.text:
            err = res.text.split("<errMsg>")[1].split("</errMsg>")[0]
        print(f"  {base.replace(ROOT, '') + op:32s} {str(tp):24s} HTTP {res.status_code} | 결과 {code} {msg} {err} "
              f"| 전체 {total} | 행 {len(rows)}")
        if body is not None and not rows and res.status_code == 200 and last != (base, op):
            last = (base, op)
            print("     응답 앞부분:", json.dumps(body, ensure_ascii=False)[:300])
        if rows and not found:
            found = (base, op, tp)
            print("     첫 행 칸:", list(rows[0].keys()))
            print("     첫 행 값:", {k: rows[0][k] for k in list(rows[0])[:25]})
            break
        time.sleep(SLEEP)
    if found:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "probe.json").write_text(json.dumps({"base": found[0], "op": found[1], "type_param": found[2]},
                                                   ensure_ascii=False), encoding="utf-8")
        print(f"\n찾은 형식: {found[0]}{found[1]}  {found[2]}  → probe.json 에 저장. 이제 --probe 없이 실행하면 전체 수집")
    else:
        print("\n행을 받는 형식을 못 찾음. 공공데이터포털 '상세기능'의 요청주소를 --path 로 넣어 다시 시험해 주세요.")


def run(key, qname=None):
    global OUT
    root = OUT
    extra = QUERIES[qname] if qname else {}
    pj = root / "probe.json"
    if not pj.exists():
        print("먼저 --probe 로 호출 형식을 찾아 주세요.")
        return
    fmt = json.loads(pj.read_text(encoding="utf-8"))
    base, op, tp = fmt.get("base", BASE), fmt["op"], {**fmt["type_param"], **extra}
    if qname:
        OUT = root / qname
        OUT.mkdir(parents=True, exist_ok=True)
    sp = OUT / "state.json"
    state = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    page, calls = 1, 0
    while True:
        f = OUT / f"page_{page:05d}.json"
        if f.exists():
            page += 1
            if state and page > state["pages"]:
                break
            continue
        ok = False
        for attempt in range(RETRIES):          # 504(서버 시간 초과) 등은 잠깐 쉬고 다시 시도
            try:
                res, params, body = call(key, op, tp, page, ROWS, base)
            except requests.RequestException as e:
                res, params, body = None, {"pageNo": str(page), "numOfRows": str(ROWS), **tp}, None
                err = type(e).__name__
            calls += 1
            rows = find_rows(body) if body is not None else []
            total = find_key(body, {"totalCount", "total_count", "totalcount"}) if body is not None else None
            code = find_key(body, {"resultCode", "result_code"}) if body is not None else None
            status = res.status_code if res is not None else err
            log({"file": f.name, "endpoint": base + op, "params": params, "http_status": status,
                 "bytes": len(res.content) if res is not None else 0, "result": code, "total_count": total,
                 "n_rows": len(rows), "attempt": attempt + 1,
                 "collected_at": datetime.now().astimezone().isoformat(timespec="seconds")})
            if res is not None and res.status_code == 200 and body is not None:
                ok = True
                break
            wait = min(120, 5 * 2 ** attempt)
            print(f"  page {page}: {status} → {wait}초 뒤 다시 시도 ({attempt + 1}/{RETRIES})")
            time.sleep(wait)
        if not ok:
            print(f"page {page}: {RETRIES}번 모두 실패 → 잠시 뒤 다시 실행하면 이어 받음")
            break
        if not state:
            state = {"rows_per_page": ROWS, "total_count": int(total or 0), "query": qname or "all", "cond": extra,
                     "pages": math.ceil(int(total or 0) / ROWS), "op": op, "type_param": tp,
                     "started_at": datetime.now().astimezone().isoformat(timespec="seconds")}
            sp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"전체 {state['total_count']:,}행, {state['pages']}페이지")
        if not rows:
            break
        f.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        if page % 10 == 0:
            print(f"  {page}/{state['pages']} 페이지")
        if page >= state["pages"]:
            break
        page += 1
        time.sleep(SLEEP)
    got = sum(len(find_rows(json.loads(p.read_text(encoding="utf-8")))) for p in OUT.glob("page_*.json"))
    print(f"이번 호출 {calls}번, 받은 행 {got:,} / 전체 {state.get('total_count', 0):,}")


def count(key):
    fmt = json.loads((OUT / "probe.json").read_text(encoding="utf-8"))
    base, op, tp = fmt.get("base", BASE), fmt["op"], fmt["type_param"]
    for name, cond in [("all", {})] + list(QUERIES.items()):
        for attempt in range(RETRIES):
            try:
                res, params, body = call(key, op, {**tp, **cond}, 1, 1, base)
                if res.status_code == 200 and body is not None:
                    print(f"  {name:18s} {cond}  전체 {find_key(body, {'totalCount'})}")
                    break
            except requests.RequestException:
                pass
            time.sleep(min(60, 5 * 2 ** attempt))
        time.sleep(SLEEP)


def refetch(key, pages, folder="refetch_1128"):
    """수집 중 전체 건수가 늘어 페이지가 밀린 것을 메우려고 몇 페이지만 다시 받음 (11/28 추가)
    - 원본 page_NNNNN.json 은 그대로 두고 <folder>/page_NNNNN.json 에 따로 저장
    - 수집 기록은 같은 manifest.jsonl 에 file = <folder>/page_NNNNN.json, purpose = refetch_shifted_pages 로 남김
    - 받은 뒤 python src/check/check_livestock_keys.py 로 빠진 농장을 찾았는지 확인"""
    fmt = json.loads((OUT / "probe.json").read_text(encoding="utf-8"))
    base, op, tp = fmt.get("base", BASE), fmt["op"], fmt["type_param"]
    sub = OUT / folder
    sub.mkdir(exist_ok=True)
    for page in pages:
        for attempt in range(RETRIES):
            try:
                res, params, body = call(key, op, tp, page, ROWS, base)
                status = res.status_code
            except requests.RequestException as e:
                res, params, body, status = None, {"pageNo": str(page), "numOfRows": str(ROWS), **tp}, None, type(e).__name__
            rows = find_rows(body) if body is not None else []
            log({"file": f"{folder}/page_{page:05d}.json", "endpoint": base + op, "params": params, "http_status": status,
                 "bytes": len(res.content) if res is not None else 0,
                 "result": find_key(body, {"resultCode", "result_code"}) if body is not None else None,
                 "total_count": find_key(body, {"totalCount", "total_count", "totalcount"}) if body is not None else None,
                 "n_rows": len(rows), "attempt": attempt + 1, "purpose": "refetch_shifted_pages",
                 "collected_at": datetime.now().astimezone().isoformat(timespec="seconds")})
            if res is not None and res.status_code == 200 and body is not None:
                (sub / f"page_{page:05d}.json").write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
                print(f"page {page}: {len(rows)}행 → {folder}/page_{page:05d}.json")
                break
            wait = min(120, 5 * 2 ** attempt)
            print(f"  page {page}: {status} → {wait}초 뒤 다시 시도 ({attempt + 1}/{RETRIES})")
            time.sleep(wait)
        time.sleep(SLEEP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--query", choices=list(QUERIES))
    ap.add_argument("--path", help="시험할 요청주소 전체 (예: https://apis.data.go.kr/1741000/livestock_farming_v2/info)")
    ap.add_argument("--refetch", help="다시 받을 페이지 (예: 1,2,1999) → refetch_1128/ 에 따로 저장")
    a = ap.parse_args()
    load_env()
    key = os.getenv("ANM_API_KEY")
    if not key:
        print(".env 에 ANM_API_KEY 가 없습니다.")
        return
    key = unquote(key)   # 포털의 '인코딩 키'(%xx 포함)를 넣었어도 '디코딩 키'로 바꿔 씀 (requests가 다시 인코딩함)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.probe:
        probe(key, a.path)
    elif a.count:
        count(key)
    elif a.refetch:
        refetch(key, [int(x) for x in a.refetch.split(",") if x.strip()])
    else:
        run(key, a.query)


if __name__ == "__main__":
    main()
