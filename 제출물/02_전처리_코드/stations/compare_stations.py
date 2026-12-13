"""
월별 AWS 지점정보(aws_stn_inf_YYYYMM.txt)를 비교해 관측소별 운영 기간과 위치·고도 변경 시점을 정리

사용법 (작업 폴더에서):
    python src/stations/compare_stations.py

입력:  data/bronze/reference/stations/aws_stn_inf_YYYYMM.txt (월별 24개)
출력:  data/bronze/reference/stations/station_history.csv   관측소별 요약 (처음/마지막 등장 월, 상태, 변경 내역)
       data/bronze/reference/stations/station_versions.csv  관측소별 위치·고도 버전 (valid_from ~ valid_to) → 매핑에 사용
"""
import csv
import math
import re
from pathlib import Path

DIR = Path("data/bronze/reference/stations")
FNAME = re.compile(r"aws_stn_inf_(\d{6})\.txt$")
MOVE_KM = 0.1    # 이 거리 이상이면 '위치 변경'으로 기록
HT_M = 1.0       # 이 차이 이상이면 '고도 변경'으로 기록


def read_text(path):
    raw = path.read_bytes()
    for enc in ("utf-8", "cp949"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="replace")


def parse(path):
    stations = {}
    for line in read_text(path).splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        f = line.split()
        if len(f) < 9 or not f[0].isdigit():
            continue
        stations[f[0]] = {"lon": float(f[1]), "lat": float(f[2]), "ht": float(f[4]), "name": f[8]}
    return stations


def km(a, b):
    p1, p2 = math.radians(a["lat"]), math.radians(b["lat"])
    dp, dl = p2 - p1, math.radians(b["lon"] - a["lon"])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def main():
    files = sorted((FNAME.search(p.name).group(1), p) for p in DIR.glob("aws_stn_inf_*.txt") if FNAME.search(p.name))
    if not files:
        raise SystemExit(f"{DIR} 에 aws_stn_inf_YYYYMM.txt 파일이 없습니다.")
    months = [m for m, _ in files]
    snap = {m: parse(p) for m, p in files}
    print("월별 관측소 수:", " ".join(f"{m}:{len(snap[m])}" for m in months))
    empty = [m for m in months if not snap[m]]
    if empty:
        print("※ 관측소가 하나도 없는 파일(오류 응답 의심):", ", ".join(empty))

    all_ids = sorted({s for m in months for s in snap[m]}, key=int)
    history, versions = [], []
    for sid in all_ids:
        present = [m for m in months if sid in snap[m]]
        name = snap[present[-1]][sid]["name"]

        gaps = [m for m in months[months.index(present[0]):months.index(present[-1]) + 1] if m not in present]
        if present[0] == months[0] and present[-1] == months[-1]:
            status = "전체 기간"
        elif present[0] != months[0] and present[-1] != months[-1]:
            status = "기간 중 신설·폐지"
        elif present[0] != months[0]:
            status = "기간 중 신설"
        else:
            status = "기간 중 폐지"
        if gaps:
            status += " (중간 공백)"

        changes = []
        cur, start, prev = snap[present[0]][sid], present[0], present[0]
        for m in present[1:]:
            s = snap[m][sid]
            d, dh = km(cur, s), s["ht"] - cur["ht"]
            if d >= MOVE_KM or abs(dh) >= HT_M:
                versions.append({"stn_id": sid, "name": name, "valid_from": start, "valid_to": prev,
                                 "lon": cur["lon"], "lat": cur["lat"], "ht_m": cur["ht"]})
                changes.append(f"{m}: {d:.1f}km 이동, 고도 {cur['ht']:g}→{s['ht']:g}m")
                cur, start = s, m
            prev = m
        last = present[-1]
        versions.append({"stn_id": sid, "name": name, "valid_from": start, "valid_to": last,
                         "lon": cur["lon"], "lat": cur["lat"], "ht_m": cur["ht"]})

        history.append({"stn_id": sid, "name": name, "first_month": present[0], "last_month": present[-1],
                        "n_months": len(present), "status": status, "gap_months": " ".join(gaps),
                        "n_changes": len(changes), "changes": " / ".join(changes)})

    with (DIR / "station_history.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    with (DIR / "station_versions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(versions[0]))
        w.writeheader()
        w.writerows(versions)

    count = {}
    for h in history:
        key = h["status"]
        count[key] = count.get(key, 0) + 1
    print("\n관측소 상태:", ", ".join(f"{k} {v}개" for k, v in count.items()))
    moved = [h for h in history if h["n_changes"]]
    print(f"위치·고도 변경 있음: {len(moved)}개")
    for h in moved:
        print(f"  {h['stn_id']:>4} {h['name']}: {h['changes']}")
    print(f"\n저장: {DIR / 'station_history.csv'}, {DIR / 'station_versions.csv'}")


if __name__ == "__main__":
    main()
