"""
Bronze 수집 점검 스크립트 (2조)

사용법 (snow_project 폴더에서):
    python src/check/check_bronze.py --name 본인이름
    python src/check/check_bronze.py --name 본인이름 --sample 20   # 달마다 파일 20개만 열어 내용 점검 (빠름)
    python src/check/check_bronze.py --name 본인이름 --sample 20 --only road   # 노면만

결과:
    - 화면에 월별 요약 출력
    - bronze_report_<이름>.csv 생성  ← 이 파일만 팀장에게 공유

점검 대상 폴더 구조:
    data/bronze/weather/<변수>/<YYYYMM>/<YYYYMMDDHHMI+0900>.txt + manifest.jsonl
    data/bronze/snow/<sd>/<YYYYMM>/...
    data/bronze/road/road_obs/<YYYYMM>/...   (도로기상관측, road 안의 다른 폴더는 점검하지 않음)

두 형식 모두 읽음:
    파일 이름  YYYYMMDDHHMI+0900.txt  또는  YYYYMMDDHHMI.txt (적설, +0900 없음)
    수집 기록  manifest.jsonl (한 줄에 하나)  또는  manifest.json (JSON 목록, 적설)
    파일 내용  기상청 텍스트(#START7777 ...) 또는 JSON 목록(disp=1) → 행 수 = 관측소 수
    ※ 원본 파일 이름은 바꾸지 않고 점검 코드가 맞춰 읽음
    ※ 파일 수·누락·수집 기록은 항상 전체 점검, --sample 은 파일 내용(행 수·HTML)만 일부 확인
    (_ 로 시작하는 폴더, labels 는 점검하지 않음)
"""
import argparse
import calendar
import csv
import json
import random
import re
import statistics
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

PERIOD = [(y, m) for y in (2024, 2025) for m in range(1, 13)]
SOURCES = {"weather": None, "snow": None, "road": ["road_obs"]}   # road 는 시간별 수집한 road_obs 만 점검
FNAME = re.compile(r"^(\d{12})(?:\+0900)?\.txt$")
STATUS_KEYS = ("http_status", "status_code", "status")


def expected_stamps(year, month):
    days = calendar.monthrange(year, month)[1]
    start = datetime(year, month, 1)
    return {(start + timedelta(hours=h)).strftime("%Y%m%d%H%M") for h in range(days * 24)}


def inspect_file(path):
    """(데이터 행 수, HTML/오류 페이지 여부) 반환. '#'으로 시작하는 줄은 설명 줄로 보고 제외."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return -1, False
    head = text[:2000].lower()
    is_html = "<html" in head or "<!doctype" in head
    if text.lstrip().startswith("["):   # disp=1 로 받은 JSON 형식 (팀원 3 TA/HM/PS) → 기록 개수 = 관측소 수
        try:
            data = json.loads(text)
            return (len(data) if isinstance(data, list) else 0), is_html
        except json.JSONDecodeError:
            return 0, is_html
    rows = sum(1 for line in text.splitlines()
               if line.strip() and not line.lstrip().startswith("#"))
    return rows, is_html


def read_manifest(folder):
    """manifest.jsonl(한 줄에 기록 하나) 또는 manifest.json(기록 목록) → 기록 목록. 읽을 수 없는 줄은 None"""
    path = folder / "manifest.jsonl"
    if path.exists():
        recs = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    recs.append(None)
        return recs
    path = folder / "manifest.json"
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except json.JSONDecodeError:
            return [None]
        return data if isinstance(data, list) else [data]
    return None


def inspect_manifest(folder):
    recs = read_manifest(folder)
    if recs is None:
        return 0, Counter(), False
    lines, statuses = 0, Counter()
    for rec in recs:
        lines += 1
        if not isinstance(rec, dict):
            statuses["읽기실패"] += 1
            continue
        for key in STATUS_KEYS:
            if key in rec:
                statuses[str(rec[key])] += 1
                break
    return lines, statuses, True


def check_month(folder, year, month, sample=0):
    expected = expected_stamps(year, month)
    found, extra = {}, []
    for f in folder.glob("*.txt"):
        m = FNAME.match(f.name)
        if m and m.group(1) in expected and m.group(1) not in found:
            found[m.group(1)] = f
        else:
            extra.append(f.name)
    missing = sorted(expected - found.keys())

    targets = list(found.values())
    if sample and len(targets) > sample:
        targets = random.Random(str(folder)).sample(targets, sample)

    rows, html, zero = [], 0, 0
    for f in targets:
        n, is_html = inspect_file(f)
        html += is_html
        if n <= 0:
            zero += 1
        else:
            rows.append(n)

    m_lines, statuses, has_manifest = inspect_manifest(folder)
    non200 = sum(c for s, c in statuses.items() if s != "200")

    problems = []
    if missing:
        problems.append(f"누락 {len(missing)}시간")
    if extra:
        problems.append(f"기간 밖/이름 다른 파일 {len(extra)}개")
    if zero:
        problems.append(f"데이터 없는 파일 {zero}개")
    if html:
        problems.append(f"HTML/오류 응답 {html}개")
    if not has_manifest:
        problems.append("manifest 없음")
    elif m_lines < len(expected):
        problems.append(f"manifest 줄 수 부족({m_lines})")
    if non200:
        problems.append(f"200 아닌 응답 {non200}건")

    return {
        "expected_files": len(expected),
        "files": len(found),
        "missing": len(missing),
        "missing_examples": " ".join(missing[:5]),
        "extra_files": len(extra),
        "content_checked": len(targets),
        "zero_row_files": zero,
        "html_files": html,
        "manifest_lines": m_lines,
        "status_counts": " ".join(f"{s}:{c}" for s, c in sorted(statuses.items())),
        "rows_min": min(rows) if rows else 0,
        "rows_median": int(statistics.median(rows)) if rows else 0,
        "rows_max": max(rows) if rows else 0,
        "result": "OK" if not problems else "확인 필요",
        "problems": "; ".join(problems),
    }


def main():
    ap = argparse.ArgumentParser(description="Bronze 수집 점검")
    ap.add_argument("--name", required=True, help="본인 이름 (리포트 파일 이름에 사용)")
    ap.add_argument("--root", default="data/bronze", help="bronze 폴더 경로")
    ap.add_argument("--sample", type=int, default=0, help="달마다 내용을 열어 볼 파일 수 (0 = 전부)")
    ap.add_argument("--only", nargs="*", help="점검할 자료만 (예: --only road / --only snow weather)")
    args = ap.parse_args()

    root = Path(args.root)
    report, summary = [], Counter()

    for source in SOURCES:
        if args.only and source not in args.only:
            continue
        src_dir = root / source
        if not src_dir.is_dir():
            continue
        only = SOURCES[source]
        for var_dir in sorted(p for p in src_dir.iterdir()
                              if p.is_dir() and not p.name.startswith("_") and (only is None or p.name in only)):
            for year, month in PERIOD:
                ym = f"{year}{month:02d}"
                folder = var_dir / ym
                base = {"collector": args.name, "source": source, "item": var_dir.name, "month": ym}
                if not folder.is_dir():
                    report.append({**base, "result": "미수집"})
                    summary["미수집"] += 1
                    continue
                row = {**base, **check_month(folder, year, month, args.sample)}
                report.append(row)
                summary[row["result"]] += 1

    if not report:
        print(f"점검할 폴더가 없습니다: {root}/weather/<변수>/<YYYYMM>/ 구조인지 확인하세요.")
        return

    print(f"{'source':8} {'item':6} {'month':7} {'files':>10} {'rows(min/med/max)':>20}  result")
    for r in report:
        if r["result"] == "미수집":
            continue
        files = f"{r['files']}/{r['expected_files']}"
        rows = f"{r['rows_min']}/{r['rows_median']}/{r['rows_max']}"
        line = f"{r['source']:8} {r['item']:6} {r['month']:7} {files:>10} {rows:>20}  {r['result']}"
        if r["problems"]:
            line += f"  ({r['problems']})"
        print(line)

    print("\n요약:", ", ".join(f"{k} {v}개월" for k, v in summary.items()))

    fields = ["collector", "source", "item", "month", "result", "problems", "expected_files", "files",
              "missing", "missing_examples", "extra_files", "content_checked", "zero_row_files", "html_files",
              "manifest_lines", "status_counts", "rows_min", "rows_median", "rows_max"]
    out = Path(f"bronze_report_{args.name}.csv")
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in report:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"리포트 저장: {out}  ← 이 파일만 공유해 주세요")


if __name__ == "__main__":
    main()
