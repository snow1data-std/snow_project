"""
적설 관측소 목록용 샘플 수집 (적설 종류별 · 월 4시각 × 24개월)
- 적설 API(kma_snow1.php)는 행마다 관측소 위경도를 같이 주므로,
  매월 몇 시각만 받아도 그 달의 적설 관측소 목록을 만들 수 있음
- 샘플 시각: 1일 00시·09시, 15일 12시·21시 (3시간·24시간 신적설이 특정 시각에만 나올 수 있어 여러 시각 사용)
- 이미 받은 시각은 건너뜀 (다시 실행해도 안전)

실행 (.venv 켜고 snow_project 폴더에서):
    python src/collect/fetch_snow_stations.py                       # tot day 3hr 24h 모두 (기본)
    python src/collect/fetch_snow_stations.py --sd day              # 하나만
저장:
    data/bronze/reference/snow_stations/samples/<sd>/YYYYMM/YYYYMMDDHHMI+0900.txt + manifest.jsonl
다음 단계:
    python src/stations/snow_stations.py --sd tot   (day, 3hr, 24h도 각각)
    python src/stations/compare_snow_sd.py
"""
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from first_request import run

KST = timezone(timedelta(hours=9))
OUT = Path("data/bronze/reference/snow_stations/samples")
SAMPLES = [(1, 0), (1, 9), (15, 12), (15, 21)]   # (일, 시)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sd", nargs="+", default=["tot", "day", "3hr", "24h"])
    args = ap.parse_args()
    base = json.loads(Path("config/snow.json").read_text(encoding="utf-8"))

    for sd in args.sd:
        cfg = json.loads(json.dumps(base))
        cfg["params"]["sd"] = sd
        n_new = 0
        for y in (2024, 2025):
            for m in range(1, 13):
                folder = OUT / sd / f"{y}{m:02d}"
                for day, hour in SAMPLES:
                    t = datetime(y, m, day, hour, tzinfo=KST)
                    if (folder / f"{t:%Y%m%d%H%M}+0900.txt").exists():
                        continue
                    run(cfg, str(folder), t.isoformat(), t.isoformat())
                    n_new += 1
        print(f"\n[{sd}] 새로 받은 시각 {n_new}개 → {OUT / sd}")
    print("\n다음: python src/stations/snow_stations.py --sd tot  (day, 3hr, 24h도 각각)")


if __name__ == "__main__":
    main()
