"""
적설 종류(tot, day, 3hr, 24h)별 관측소 구성이 같은지 비교
- snow_stations.py로 만든 snow_station_versions*.csv를 읽어 월별 관측소 목록을 비교
- 같으면 tot 매핑(dong_station_map_snow.csv) 하나로 네 종류 모두 사용
- 다르면 다른 종류만 map_station_dong.py --tag snow_<sd> 로 따로 매핑

실행 (snow_project 폴더에서):  python src/stations/compare_snow_sd.py
출력: data/bronze/reference/snow_stations/snow_sd_compare.csv  (월 × 종류별 관측소 수, tot와 차이)
"""
from pathlib import Path

import numpy as np
import pandas as pd

REF = Path("data/bronze/reference/snow_stations")
FILES = {"tot": "snow_station_versions.csv", "day": "snow_station_versions_day.csv",
         "3hr": "snow_station_versions_3hr.csv", "24h": "snow_station_versions_24h.csv"}
MONTHS = [f"{y}{m:02d}" for y in (2024, 2025) for m in range(1, 13)]


def label(ids, k=10):
    return ", ".join(str(i) + " " + str(names.get(i, "")) for i in ids[:k])


def month_sets(df):
    return {m: set(df.loc[(df["valid_from"] <= m) & (df["valid_to"] >= m), "stn_id"]) for m in MONTHS}


vers = {}
for sd, f in FILES.items():
    p = REF / f
    if p.exists():
        vers[sd] = pd.read_csv(p, encoding="utf-8-sig", dtype={"stn_id": str, "valid_from": str, "valid_to": str})
    else:
        print(f"[{sd}] {f} 없음 → python src/stations/snow_stations.py --sd {sd} 먼저 실행")
if "tot" not in vers:
    raise SystemExit("tot 결과가 없어서 비교할 수 없습니다.")

sets = {sd: month_sets(v) for sd, v in vers.items()}
names = pd.concat(vers.values()).drop_duplicates("stn_id", keep="last").set_index("stn_id")["name"]
rows = []
for m in MONTHS:
    row = {"month": m}
    for sd in sets:
        row[f"n_{sd}"] = len(sets[sd][m])
        if sd != "tot":
            only_sd = sets[sd][m] - sets["tot"][m]
            only_tot = sets["tot"][m] - sets[sd][m]
            row[f"{sd}_only"] = " ".join(sorted(only_sd, key=int))
            row[f"tot_only_vs_{sd}"] = " ".join(sorted(only_tot, key=int))
    rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(REF / "snow_sd_compare.csv", index=False, encoding="utf-8-sig")

print("월별 관측소 수:")
print(out[["month"] + [f"n_{sd}" for sd in sets]].to_string(index=False))
print()
for sd in sets:
    if sd == "tot":
        continue
    diff_months = [r["month"] for r in rows if r[f"{sd}_only"] or r[f"tot_only_vs_{sd}"]]
    # 월별 좌표 비교: 같은 관측소가 같은 달에 100m 이상 다른 곳에 있으면 '좌표 다름'
    far = []
    for m in MONTHS:
        a_ = vers[sd][(vers[sd]["valid_from"] <= m) & (vers[sd]["valid_to"] >= m)].set_index("stn_id")
        b_ = vers["tot"][(vers["tot"]["valid_from"] <= m) & (vers["tot"]["valid_to"] >= m)].set_index("stn_id")
        j = a_[["lat", "lon"]].join(b_[["lat", "lon"]], rsuffix="_tot", how="inner")
        km = np.hypot((j["lat"] - j["lat_tot"]) * 111.0, (j["lon"] - j["lon_tot"]) * 88.0)
        far += [(m, i, round(k, 1)) for i, k in km[km >= 0.1].items()]
    if not diff_months and not far:
        print(f"[{sd}] tot와 관측소 구성·좌표 같음 → tot 매핑 그대로 사용")
    elif not diff_months:
        stations = sorted({i for _, i, _ in far}, key=int)
        print(f"[{sd}] 관측소 구성은 tot와 같음. 위치를 옮긴 관측소 {len(stations)}곳의 이동 반영 시점만 달라"
              f" 총 {len(far)}개 (관측소×월) 차이: {label(stations)}")
        print("   → 샘플 시각 차이로 이동이 한 달 늦거나 빠르게 잡힌 것. tot 매핑 그대로 사용 가능")
    else:
        only = sorted({s for r in rows for s in r[f"{sd}_only"].split()}, key=int)
        miss = sorted({s for r in rows for s in r[f"tot_only_vs_{sd}"].split()}, key=int)
        print(f"[{sd}] tot와 다름 ({len(diff_months)}개월) → python src/mapping/map_station_dong.py --tag snow_{sd}")
        print(f"   {sd}에만 있는 관측소 {len(only)}곳: {label(only)}")
        print(f"   tot에만 있는 관측소 {len(miss)}곳: {label(miss)}")
print(f"\n저장: {REF / 'snow_sd_compare.csv'}")
