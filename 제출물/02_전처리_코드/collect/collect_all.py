"""
여러 변수 × 2년치를 월별 폴더로 한 번에 수집 (끊겨도 다시 실행하면 빠진 시각부터 이어 받음)

사용법 (.venv 켜고 snow_project 폴더에서):
    python src/collect/collect_all.py weather TA HM PS          # 기온·습도·기압
    python src/collect/collect_all.py snow tot day 3hr 24h      # 적설
    python src/collect/collect_all.py weather TA --months 202401-202406   # 기간 지정
    python src/collect/collect_all.py weather TA --dry-run      # 받을 범위만 확인 (요청 안 함)
    python src/collect/collect_all.py road road_obs             # 도로기상(노면) 전체 관측소, 매시 정각

동작:
    - config/weather.json 의 var, config/snow.json 의 sd 만 바꿔서 first_request.py 의 run()으로 요청
    - road(도로기상관측 road_stn_obs.php, config/road.json): 바꿀 변수 없음, 항목 이름은 폴더 이름(road_obs)으로만 사용
        · mode=1(매분 자료), var=0(전체 관측소), tm1=매시 정각 → 정각 1분 값 스냅숏 (관측소 약 55곳)
    - 저장: data/bronze/<weather|snow|road>/<변수>/<YYYYMM>/YYYYMMDDHHMI+0900.txt + manifest.jsonl
    - 이미 받은 시각은 건너뛰고, 빠진 시각 구간만 요청
    - 요청 실패 시 그 변수는 멈추고 다음 변수로 넘어감 → 나중에 같은 명령으로 다시 실행
"""
import argparse
import calendar
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from first_request import run

KST = timezone(timedelta(hours=9))
SOURCES = {"weather": ("config/weather.json", "var"), "snow": ("config/snow.json", "sd"),
           "road": ("config/road.json", None)}   # road: 요청 파라미터를 바꾸지 않음
FNAME = re.compile(r"^(\d{12})\+0900\.txt$")


def month_list(spec):
    a, b = spec.split("-")
    out, y, m = [], int(a[:4]), int(a[4:])
    while (y, m) <= (int(b[:4]), int(b[4:])):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def missing_ranges(folder, y, m):
    have = {FNAME.match(p.name).group(1) for p in folder.glob("*.txt") if FNAME.match(p.name)} if folder.exists() else set()
    start = datetime(y, m, 1, tzinfo=KST)
    hours = [start + timedelta(hours=h) for h in range(calendar.monthrange(y, m)[1] * 24)]
    miss = [h for h in hours if h.strftime("%Y%m%d%H%M") not in have]
    ranges = []
    for h in miss:
        if ranges and h - ranges[-1][1] == timedelta(hours=1):
            ranges[-1][1] = h
        else:
            ranges.append([h, h])
    return ranges, len(hours) - len(miss), len(hours)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=list(SOURCES))
    ap.add_argument("items", nargs="+", help="weather: TA WD RN HM PS / snow: tot day 3hr 24h / road: road_obs")
    ap.add_argument("--months", default="202401-202512")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg_path, param = SOURCES[args.source]
    base = json.loads(Path(cfg_path).read_text(encoding="utf-8"))

    for item in args.items:
        cfg = json.loads(json.dumps(base))
        if param:
            cfg["params"][param] = item
        print(f"\n===== {args.source} {param or 'item'}={item} =====")
        try:
            for y, m in month_list(args.months):
                folder = Path("data/bronze") / args.source / item / f"{y}{m:02d}"
                ranges, have, total = missing_ranges(folder, y, m)
                if not ranges:
                    print(f"{y}{m:02d}: 완료 ({total}/{total}) 건너뜀")
                    continue
                print(f"{y}{m:02d}: {have}/{total} 있음, 빠진 구간 {len(ranges)}개 → 요청 {total - have}회")
                for a, b in ranges:
                    if args.dry_run:
                        print(f"   (dry-run) {a:%Y-%m-%d %H시} ~ {b:%Y-%m-%d %H시}")
                        continue
                    run(cfg, str(folder), a.isoformat(), b.isoformat())
        except Exception as e:
            print(f"!! {item} 수집 중단: {e}\n   같은 명령을 다시 실행하면 빠진 시각부터 이어서 받아요.")
    print(f"\n끝. 점검: python src/check/check_bronze.py --name 본인이름 --sample 20 --only {args.source}")


if __name__ == "__main__":
    main()
