"""
재난안전데이터공유플랫폼 피해 자료 2종 전체 수집 (하루 호출 제한 100회 → 여러 날에 나눠 이어 받기)

    pf : 행정안전부_피해_공공시설  /V2/api/DSSP-IF-00063  키 PF_API_KEY
    af : 농어업피해시설            /V2/api/DSSP-IF-10149  키 AF_API_KEY
    rc : 복구계획공공시설            /V2/api/DSSP-IF-10297  키 RC_API_KEY
         피해일자·피해시분·피해지역 행정동코드·확정피해금액이 있음 (2026-11-15 샘플 확인)
    rcc: 복구계획공공시설재해대장피해산출 /V2/api/DSSP-IF-10331  키 RCC_API_KEY
    ※ 두 API 모두 날짜 조건이 없어서 처음부터 끝까지 페이지를 넘기며 전체를 받음

사용법 (.venv 켜고 snow_project 폴더에서):
    python src/collect/fetch_safety_damage.py --probe          # 1번씩만 호출: 전체 건수, 한 번에 받는 행 수, 필요한 날 수
    python src/collect/fetch_safety_damage.py                  # pf, af 둘 다 오늘 몫(각 95번까지) 수집
    python src/collect/fetch_safety_damage.py pf               # 하나만
    python src/collect/fetch_safety_damage.py --max-calls 50   # 오늘 쓸 호출 수 조절
    python src/collect/fetch_safety_damage.py rc --probe --param startDt=20240101   # 요청 조건 추가 (API가 지원할 때만)
    → 다음 날 같은 명령을 다시 실행하면 받은 페이지는 건너뛰고 이어서 받음

저장 (키는 저장 안 함):
    data/bronze/labels/safety_public_facility/page_00001.json ...  + manifest.jsonl + state.json
    data/bronze/labels/safety_agri_facility/page_00001.json ...    + manifest.jsonl + state.json
    state.json = 첫 호출 때 정한 한 페이지 행 수(numOfRows)와 전체 건수. 페이지 번호가 이 값에 묶이므로 끝까지 같은 값으로 받음
"""
import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import requests

BASE = "https://www.safetydata.go.kr/V2/api/"
DATASETS = {
    "pf": {"name": "피해_공공시설", "api": "DSSP-IF-00063", "key": "PF_API_KEY",
           "dir": "safety_public_facility", "type_col": "MSTN_TYPE_CD"},
    "af": {"name": "농어업피해시설", "api": "DSSP-IF-10149", "key": "AF_API_KEY",
           "dir": "safety_agri_facility", "type_col": "NDMS_MSTN_TYPE_CD"},
    "rc": {"name": "복구계획공공시설", "api": "DSSP-IF-10297", "key": "RC_API_KEY",
           "dir": "safety_recovery_public_facility", "type_col": "NDMS_MSTN_TYPE_CD",
           "key_cols": ["MSTN_YR", "NDMS_MSTN_TYPE_CD", "MSTN_SN", "RGN_CD_1", "PBLC_FCLT_SN"], "overlap": 3},
    "rcc": {"name": "복구계획공공시설재해대장피해산출", "api": "DSSP-IF-10331", "key": "RCC_API_KEY",
            "dir": "safety_recovery_public_damage_calc", "type_col": "NDMS_MSTN_TYPE_CD"},
}
OUT_ROOT = Path("data/bronze/labels")
SLEEP_SEC = 1.0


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


def rows_of(body):
    rows = body.get("body") if isinstance(body, dict) else None
    if isinstance(rows, dict):
        rows = rows.get("items") or rows.get("item") or []
    return rows or []


def call(key, api, page, rows, extra=None):
    params = {"pageNo": str(page), "numOfRows": str(rows), "returnType": "json", **(extra or {})}
    res = requests.get(BASE + api, params={"serviceKey": key, **params}, timeout=120)
    try:
        body = res.json()
    except ValueError:
        body = None
    return res, params, body


def page_ok(path):
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
        return body.get("header", {}).get("resultCode") == "00" and len(rows_of(body)) > 0
    except (OSError, ValueError):
        return False


def log(out_dir, rec):
    with (out_dir / "manifest.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def summarize(ds, out_dir):
    """받아 둔 페이지들의 피해일자 연도·재난유형코드 분포 (대설 행이 얼마나 있는지 감 잡기용)"""
    years, types, n = Counter(), Counter(), 0
    recent = Counter()   # 2024~2025년 피해일자의 재난유형코드 (1002 = 대설인지 확인용)
    for p in sorted(out_dir.glob("page_*.json")):
        for r in rows_of(json.loads(p.read_text(encoding="utf-8"))):
            n += 1
            y = str(r.get("DMG_YMD") or r.get("MSTN_YR") or "")[:4]   # 피해일자가 없으면 재난연도
            t = str(r.get(ds["type_col"]) or "")
            years[y] += 1
            types[t] += 1
            if y in ("2024", "2025"):
                recent[(y, t)] += 1
    if n:
        print(f"  받은 행 {n:,}개")
        print(f"  피해일자 연도별: {dict(sorted(years.items()))}")
        print(f"  재난유형코드({ds['type_col']}) 상위: {dict(types.most_common(10))}")
        print(f"  2024~2025년 피해일자 × 재난유형코드: {dict(sorted(recent.items()))}")


def row_key(ds, r):
    cols = ds.get("key_cols")
    if cols:
        return "|".join(str(r.get(c)).strip() for c in cols)
    return json.dumps({k: v for k, v in r.items() if k != "LAST_MDFCN_DT"}, ensure_ascii=False, sort_keys=True)


def refetch_overlap(code, ds, key, out_dir, state, ref, n):
    """이어 받기 전에 이미 받은 마지막 n페이지를 다시 받아 overlap/ 에 따로 저장하고, 행이 밀렸는지 확인.
    최종수정일 순서 API는 기록이 수정되면 맨 뒤로 가고 나머지가 당겨져, 날을 나눠 받으면 경계에서 행을 건너뛸 수 있음.
    다시 받은 n페이지 안에서 이전 마지막 행을 찾으면 그 사이 당겨진 행까지 모두 받은 것 (원본 페이지는 덮어쓰지 않음)."""
    odir = out_dir / "overlap"
    odir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d%H%M")
    got, calls = [], 0
    for p in range(max(1, ref - n + 1), ref + 1):
        res, params, body = call(key, ds["api"], p, state["requested_rows"], state.get("extra_params"))
        calls += 1
        header = (body or {}).get("header", {})
        rows = rows_of(body or {})
        fname = f"page_{p:05d}_{stamp}.json"
        log(out_dir, {"file": f"overlap/{fname}", "purpose": "overlap", "endpoint": BASE + ds["api"], "params": params,
                      "http_status": res.status_code, "bytes": len(res.content),
                      "result": f"{header.get('resultCode')} {header.get('resultMsg')}",
                      "total_count": (body or {}).get("totalCount"), "n_rows": len(rows),
                      "collected_at": datetime.now().astimezone().isoformat(timespec="seconds")})
        if header.get("resultCode") != "00":
            print(f"  겹침 다시 받기 page {p}: 실패 ({header.get('resultCode')} {header.get('resultMsg')})")
            return calls, False
        (odir / fname).write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        got += rows
        time.sleep(SLEEP_SEC)
    last_rows = rows_of(json.loads((out_dir / f"page_{ref:05d}.json").read_text(encoding="utf-8")))
    target = row_key(ds, last_rows[-1])
    keys = [row_key(ds, r) for r in got]
    if target in keys:
        shift = (n * state["rows_per_page"] - 1) - keys.index(target) if len(got) == n * state["rows_per_page"] else None
        print(f"  [{code}] 겹침 확인: 이전 마지막 행(page {ref})을 다시 받은 {n}페이지 안에서 찾음"
              + (f", 그 사이 앞으로 당겨진 행 약 {shift}개" if shift is not None else "") + " → 빠진 행 없이 이어짐")
        return calls, True
    print(f"  [{code}] ※ 이전 마지막 행을 다시 받은 {n}페이지 안에서 못 찾음 → 당겨진 행이 더 많을 수 있음."
          f" --overlap 을 늘려 다시 실행하세요 (이번 실행은 이어 받지 않고 멈춤)")
    return calls, False


def run(code, ds, max_calls, req_rows, probe, extra=None, overlap=None):
    if not ds.get("api"):
        ds = {**ds, "api": os.getenv(ds.get("api_env", ""), "").strip()}
        if not ds["api"]:
            print(f"[{code}] .env 에 {ds.get('api_env')} (예: DSSP-IF-00000) 가 없습니다. 건너뜀")
            return
    key = os.getenv(ds["key"])
    if not key:
        print(f"[{code}] .env 에 {ds['key']} 가 없습니다. 건너뜀")
        return
    out_dir = OUT_ROOT / ds["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    print(f"\n[{code}] {ds['name']} ({ds['api']})")
    if probe and not state_path.exists():
        print("  ※ 이 자료도 최종수정일 순서로 줄 가능성이 있음 → 여러 날에 나눠 받으면 페이지 경계 겹침 주의 (가능하면 하루에 끝내기)")

    if state and extra and state.get("extra_params", {}) != extra:
        print(f"  ※ 이미 {state.get('extra_params') or '조건 없이'} 로 받기 시작한 폴더입니다. 다른 조건으로 받으려면 폴더 이름을 바꾸고 다시 실행하세요.")
        return
    calls = 0
    if not state:   # 첫 호출: 한 페이지 행 수와 전체 건수 확정
        res, params, body = call(key, ds["api"], 1, req_rows, extra)
        calls += 1
        header = (body or {}).get("header", {})
        rows = rows_of(body or {})
        log(out_dir, {"file": "page_00001.json", "endpoint": BASE + ds["api"], "params": params,
                      "http_status": res.status_code, "bytes": len(res.content),
                      "result": f"{header.get('resultCode')} {header.get('resultMsg')}",
                      "total_count": (body or {}).get("totalCount"), "n_rows": len(rows),
                      "collected_at": datetime.now().astimezone().isoformat(timespec="seconds")})
        if header.get("resultCode") != "00" or not rows:
            print(f"  실패: HTTP {res.status_code}, {header.get('resultCode')} {header.get('resultMsg')} "
                  f"{header.get('errorMsg') or ''}".rstrip())
            if body is None:
                print("  응답 앞부분:", res.text[:300])
            return
        state = {"rows_per_page": len(rows), "requested_rows": req_rows, "extra_params": extra or {},
                 "total_count": int(body.get("totalCount") or 0),
                 "started_at": datetime.now().astimezone().isoformat(timespec="seconds")}
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        (out_dir / "page_00001.json").write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")

    size, total = state["rows_per_page"], state["total_count"]
    pages = max(1, math.ceil(total / size))
    todo = [p for p in range(1, pages + 1) if not page_ok(out_dir / f"page_{p:05d}.json")]
    per_day = 95 if probe else max(max_calls, 1)
    print(f"  전체 {total:,}건, 한 페이지 {size:,}행 → {pages:,}페이지, 남은 {len(todo):,}페이지 "
          f"(하루 {per_day}번이면 약 {math.ceil(len(todo) / per_day)}일)")
    if probe:
        summarize(ds, out_dir)
        return

    n_over = ds.get("overlap", 0) if overlap is None else overlap
    done_before = [p for p in range(1, pages + 1) if p not in set(todo)]
    if n_over and todo and done_before and calls == 0:
        ref = todo[0] - 1
        used, ok = refetch_overlap(code, ds, key, out_dir, state, ref, min(n_over, ref))
        calls += used
        if not ok:
            return

    for p in todo:
        if calls >= max_calls:
            break
        res, params, body = call(key, ds["api"], p, state["requested_rows"], state.get("extra_params"))
        calls += 1
        header = (body or {}).get("header", {})
        rows = rows_of(body or {})
        now_total = int((body or {}).get("totalCount") or 0)
        log(out_dir, {"file": f"page_{p:05d}.json", "endpoint": BASE + ds["api"], "params": params,
                      "http_status": res.status_code, "bytes": len(res.content),
                      "result": f"{header.get('resultCode')} {header.get('resultMsg')}",
                      "total_count": now_total, "n_rows": len(rows),
                      "collected_at": datetime.now().astimezone().isoformat(timespec="seconds")})
        if header.get("resultCode") != "00" or (not rows and p < pages):
            print(f"  page {p}: 멈춤 ({header.get('resultCode')} {header.get('resultMsg')} "
                  f"{header.get('errorMsg') or ''}) → 호출 제한이면 내일 같은 명령으로 이어 받기".rstrip())
            break
        (out_dir / f"page_{p:05d}.json").write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        if now_total and now_total != total:
            print(f"  ※ 전체 건수가 {total:,} → {now_total:,}로 바뀜 (원천 갱신). 끝난 뒤 중복·누락 점검 필요")
        print(f"  page {p}/{pages}: {len(rows):,}행")
        time.sleep(SLEEP_SEC)

    left = len([p for p in range(1, pages + 1) if not page_ok(out_dir / f"page_{p:05d}.json")])
    print(f"  오늘 호출 {calls}번, 남은 페이지 {left:,}개" + ("  → 완료" if left == 0 else "  → 내일 같은 명령으로 이어 받기"))
    summarize(ds, out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", help="pf / af / rc / rcc (생략하면 pf, af)")
    ap.add_argument("--max-calls", type=int, default=95, help="자료마다 이번 실행에서 쓸 최대 호출 수 (하루 제한 100)")
    ap.add_argument("--rows", type=int, default=1000, help="첫 호출에서 요청할 한 페이지 행 수")
    ap.add_argument("--probe", action="store_true", help="1번씩만 호출해서 규모만 확인")
    ap.add_argument("--overlap", type=int, default=None,
                    help="이어 받을 때 이미 받은 마지막 몇 페이지를 다시 받아 밀림을 확인할지 (rc 기본 3, 나머지 0)")
    ap.add_argument("--param", nargs="*", default=[], metavar="이름=값",
                    help="추가 요청 조건 (예: --param startDt=20240101). 첫 호출 때 state.json 에 저장되어 이어 받기에도 같은 조건 사용")
    args = ap.parse_args()
    which = args.which or ["pf", "af"]
    bad = [w for w in which if w not in DATASETS]
    if bad:
        sys.exit(f"알 수 없는 항목: {bad} (pf / af / rc / rcc 중 선택)")
    extra = {}
    for kv in args.param:
        if "=" not in kv:
            sys.exit(f"--param 형식 오류: {kv} (이름=값)")
        k, v = kv.split("=", 1)
        extra[k.strip()] = v.strip()
    load_env()
    for code in which:
        run(code, DATASETS[code], 1 if args.probe else args.max_calls, args.rows, args.probe, extra, args.overlap)


if __name__ == "__main__":
    main()
