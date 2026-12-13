"""
SGIS 오픈API 농가통계 (농림어업총조사) 읍면동별 수집 → 행정동별 농가 수(노출 자료)용

    요청주소: <SGIS>/OpenAPI3/stats/farmhousehold.json  (accessToken, year, adm_cd, low_search)
    응답: adm_cd, adm_nm, farm_cnt(농가 수, 가구), population(농가인구, 명), avg_population
    키: .env 의 SGIS_CONSUMER_KEY(서비스 ID), SGIS_CONSUMER_SECRET(보안 Key) → 인증 API로 accessToken 받아 씀

사용법 (.venv 켜고 snow_project 폴더에서):
    python src/collect/fetch_sgis_farmhousehold.py              # 기준연도 2020 (문서상 최신)
    python src/collect/fetch_sgis_farmhousehold.py --year 2025  # 2025가 열려 있으면 시험

방법: 전국 → 시도(low_search=1) → 시군구마다 하위 읍면동(low_search=1) 순서로 호출 (약 270번)
저장 (키·토큰은 저장 안 함):
    data/bronze/reference/sgis_farmhousehold/<연도>/sido.json, sgg_<시도>.json, emd_<시군구>.json
    + manifest.jsonl, emd_all.csv (읍면동 행만 모은 표, 값은 글자 그대로)
"""
import argparse
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path

import requests

HOSTS = ["https://sgisapi.kostat.go.kr", "https://sgisapi.mods.go.kr"]
OUT = Path("data/bronze/reference/sgis_farmhousehold")
SLEEP = 0.2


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


def auth():
    k, s = os.getenv("SGIS_CONSUMER_KEY"), os.getenv("SGIS_CONSUMER_SECRET")
    if not k or not s:
        raise SystemExit(".env 에 SGIS_CONSUMER_KEY, SGIS_CONSUMER_SECRET 가 필요합니다.")
    for host in HOSTS:
        try:
            r = requests.get(host + "/OpenAPI3/auth/authentication.json",
                             params={"consumer_key": k, "consumer_secret": s}, timeout=30)
            b = r.json()
        except (requests.RequestException, ValueError) as e:
            print(f"  인증 {host}: {type(e).__name__}")
            continue
        tok = (b.get("result") or {}).get("accessToken")
        print(f"  인증 {host}: errCd {b.get('errCd')} {b.get('errMsg')}")
        if tok:
            return host, tok
    raise SystemExit("인증 실패: 서비스 ID / 보안 Key 를 확인해 주세요.")


def get(host, tok, year, adm_cd, low, out_dir, fname):
    params = {"year": str(year), "low_search": str(low)}
    if adm_cd:
        params["adm_cd"] = adm_cd
    for attempt in range(4):
        try:
            r = requests.get(host + "/OpenAPI3/stats/farmhousehold.json", params={"accessToken": tok, **params},
                             timeout=60)
            b = r.json()
        except (requests.RequestException, ValueError) as e:
            b, r = {"errCd": type(e).__name__}, None
        rec = {"file": fname, "endpoint": host + "/OpenAPI3/stats/farmhousehold.json", "params": params,
               "http_status": r.status_code if r is not None else None, "errCd": b.get("errCd"),
               "errMsg": b.get("errMsg"), "n_rows": len(b.get("result") or []), "attempt": attempt + 1,
               "collected_at": datetime.now().astimezone().isoformat(timespec="seconds")}
        with (out_dir / "manifest.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if b.get("errCd") == 0:
            (out_dir / fname).write_text(json.dumps(b, ensure_ascii=False), encoding="utf-8")
            time.sleep(SLEEP)
            return b.get("result") or []
        if b.get("errCd") == -100:          # 결과 없음 (해당 지역에 자료 없음)
            (out_dir / fname).write_text(json.dumps(b, ensure_ascii=False), encoding="utf-8")
            return []
        print(f"  {fname}: errCd {b.get('errCd')} {b.get('errMsg')} → 다시 시도")
        time.sleep(3 * (attempt + 1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2020)
    a = ap.parse_args()
    load_env()
    host, tok = auth()
    out_dir = OUT / str(a.year)
    out_dir.mkdir(parents=True, exist_ok=True)

    sido = get(host, tok, a.year, None, 0, out_dir, "sido.json")
    if not sido:
        print(f"{a.year}년 시도 목록을 받지 못함 (이 연도가 열려 있지 않을 수 있음)")
        return
    print(f"{a.year}년 시도 {len(sido)}개")
    emd_rows, fails = [], []
    for sd in sido:
        sgg = get(host, tok, a.year, sd["adm_cd"], 1, out_dir, f"sgg_{sd['adm_cd']}.json") or []
        for sg in sgg:
            f = out_dir / f"emd_{sg['adm_cd']}.json"
            if f.exists():
                emd = json.loads(f.read_text(encoding="utf-8")).get("result") or []
            else:
                emd = get(host, tok, a.year, sg["adm_cd"], 1, out_dir, f.name)
            if emd is None:
                fails.append(sg["adm_cd"])
                continue
            for e in emd:
                emd_rows.append({"year": a.year, "sido_cd": sd["adm_cd"], "sgg_cd": sg["adm_cd"], **e})
        print(f"  {sd['adm_nm']}: 시군구 {len(sgg)}개, 누적 읍면동 {len(emd_rows)}개")

    if emd_rows:
        cols = list(dict.fromkeys(k for r in emd_rows for k in r))
        with (out_dir / "emd_all.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(emd_rows)
    lens = sorted({len(str(r.get("adm_cd"))) for r in emd_rows})
    print(f"\n읍면동 {len(emd_rows):,}행 (코드 자리수 {lens}), 실패한 시군구 {len(fails)}개 {fails[:10]}")
    print("저장:", (out_dir / "emd_all.csv").resolve())


if __name__ == "__main__":
    main()
