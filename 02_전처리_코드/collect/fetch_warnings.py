"""
기상청 API허브 대설 특보 2년치 + 특보구역 연결 자료 수집

받는 것 (3종, 총 50번 호출):
    1) 특보자료 wrn_met_data.php (wrn=S, 대설)  월별 25번  2023-12 ~ 2025-12
       ※ 2023-12는 2024-01-01 0시에 이미 발효 중이던 특보를 알기 위해 같이 받음
    2) 특보구역 wrn_reg.php (tmfc=0)            1번      특보구역 코드·이름·유효기간
    3) AWS가 속한 특보구역 wrn_reg_aws2.php     월별 24번 2024-01 ~ 2025-12 (매월 1일 0시 기준)
       → 행정동 → AWS 관측소(이미 매핑 완료) → 특보구역 으로 연결할 때 사용

사용법 (.venv 켜고 snow_project 폴더에서):
    python src/collect/fetch_warnings.py --dry-run    # 받을 개수만 확인
    python src/collect/fetch_warnings.py              # 전부
    python src/collect/fetch_warnings.py warn         # 특보자료만 (warn / reg / aws2 중 골라서)

저장:
    data/bronze/warning/kma_warning/S_YYYYMM.txt + manifest.jsonl
    data/bronze/reference/warning_zones/wrn_reg.txt, wrn_reg_aws2_YYYYMM.txt + manifest.jsonl
    (키는 저장 안 함, 이미 받은 파일은 건너뜀 → 끊겨도 다시 실행하면 이어 받음)
"""
import argparse
import calendar
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

import requests

BASE = "https://apihub.kma.go.kr/api/typ01/url/"
WARN_DIR = Path("data/bronze/warning/kma_warning")
ZONE_DIR = Path("data/bronze/reference/warning_zones")
WARN_MONTHS = ["202312"] + [f"{y}{m:02d}" for y in (2024, 2025) for m in range(1, 13)]
AWS_MONTHS = [f"{y}{m:02d}" for y in (2024, 2025) for m in range(1, 13)]
SLEEP_SEC = 1.0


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
    key = os.getenv("KMA_API_KEY")
    if not key:
        raise SystemExit(".env 에 KMA_API_KEY 가 없습니다.")
    return key


def decode(raw):
    for enc in ("utf-8", "cp949"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="replace")


def is_done(path):
    """정상 응답이 저장돼 있으면 완료로 봄"""
    return path.exists() and looks_ok(decode(path.read_bytes()))


def looks_ok(text):
    """특보자료·특보구역은 #START7777 ~ #7777END 형식, AWS-특보구역(wrn_reg_aws2)은 # 주석 + 데이터 행 형식"""
    if "#START7777" in text:
        return "#7777END" in text
    return text.lstrip().startswith("#") and len(data_rows(text)) > 0


def data_rows(text):
    return [l for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]


def jobs(parts):
    out = []
    if "warn" in parts:
        for ym in WARN_MONTHS:
            y, m = int(ym[:4]), int(ym[4:])
            last = calendar.monthrange(y, m)[1]
            out.append(("wrn_met_data.php",
                        {"reg": "0", "wrn": "S", "tmfc1": f"{ym}010000", "tmfc2": f"{ym}{last:02d}2359",
                         "disp": "1", "help": "1"},
                        WARN_DIR / f"S_{ym}.txt"))
    if "reg" in parts:
        out.append(("wrn_reg.php", {"tmfc": "0", "help": "1"}, ZONE_DIR / "wrn_reg.txt"))
    if "aws2" in parts:
        for ym in AWS_MONTHS:
            out.append(("wrn_reg_aws2.php", {"tm": f"{ym}010000", "disp": "0", "help": "1"},
                        ZONE_DIR / f"wrn_reg_aws2_{ym}.txt"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*", help="warn / reg / aws2 중 선택, 생략하면 전부")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    args.parts = args.parts or ["warn", "reg", "aws2"]
    bad = [p for p in args.parts if p not in ("warn", "reg", "aws2")]
    if bad:
        ap.error(f"알 수 없는 항목: {bad} (warn / reg / aws2 중 선택)")

    all_jobs = jobs(args.parts)
    todo = [j for j in all_jobs if not is_done(j[2])]
    print(f"전체 {len(all_jobs)}개, 받을 것 {len(todo)}개 (이미 받음 {len(all_jobs) - len(todo)}개)")
    if args.dry_run or not todo:
        return

    key = load_key()
    failed = []
    for i, (endpoint, params, out) in enumerate(todo, 1):
        out.parent.mkdir(parents=True, exist_ok=True)
        rec = {"file": out.name, "endpoint": BASE + endpoint, "params": params}
        try:
            res = requests.get(BASE + endpoint, params={**params, "authKey": key}, timeout=120)
            raw = res.content
            text = decode(raw)
            ok = res.status_code == 200 and looks_ok(text)
            rows = data_rows(text) if ok else []
            rec.update(http_status=res.status_code, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                       n_rows=len(rows), status="ok" if ok else "bad_response")
            if ok:
                out.write_bytes(raw)
                (out.parent / (out.stem + ".error.txt")).unlink(missing_ok=True)
            else:
                (out.parent / (out.stem + ".error.txt")).write_bytes(raw[:5000])
        except requests.RequestException as e:
            rec.update(status="request_error", error=str(e))
        rec["collected_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        with (out.parent / "manifest.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if rec["status"] == "ok":
            print(f"[{i}/{len(todo)}] {out.name}  {rec['bytes']:,} bytes  행 {rec['n_rows']:,}")
        else:
            failed.append(out.name)
            print(f"[{i}/{len(todo)}] {out.name}  실패 ({rec['status']}, HTTP {rec.get('http_status')})")
        time.sleep(SLEEP_SEC)

    print(f"\n완료: 성공 {len(todo) - len(failed)}개, 실패 {len(failed)}개")
    if failed:
        print("실패 (같은 명령으로 다시 실행하면 이어 받음):", ", ".join(failed))

    # 대설 특보 월별 요약 (발표 기준: CMD=1)
    if "warn" in args.parts:
        print("\n월별 대설 특보 발표·변경 건수 (예비특보 / 주의보 / 경보)  ※ 경보는 주로 주의보→경보 '변경'(CMD=6)으로 나옴")
        for ym in WARN_MONTHS:
            p = WARN_DIR / f"S_{ym}.txt"
            if not p.exists():
                continue
            cnt = {"1": 0, "2": 0, "3": 0}
            for line in data_rows(decode(p.read_bytes())):
                f = [x.strip() for x in line.split(",")]
                if len(f) > 7 and f[7] in ("1", "2", "6") and f[6] in cnt:
                    cnt[f[6]] += 1
            if any(cnt.values()):
                print(f"  {ym}: {cnt['1']:>4} / {cnt['2']:>4} / {cnt['3']:>4}")


if __name__ == "__main__":
    main()
