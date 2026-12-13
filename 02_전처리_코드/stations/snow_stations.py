"""
수집한 적설 Bronze 파일에서 적설 관측소 목록(좌표)을 월별로 뽑아 매핑용 버전 표를 만듦
- 적설 파일에는 행마다 관측소 위경도가 있어서 따로 지점정보를 받지 않아도 됨
- 월마다 가장 많이 나온 좌표를 그 달의 좌표로 사용, 좌표가 바뀌면 새 버전
- 한국 범위를 벗어난 좌표(예: 경도 27.97)는 같은 번호의 AWS 좌표로 교체, 없으면 제외
- 고도는 적설 파일에 없어서 같은 번호의 AWS 관측소 고도를 붙임 (없으면 빈칸)

실행 (snow_project 폴더에서):
    python src/stations/snow_stations.py --sd tot      # 월별 샘플(fetch_snow_stations.py)로 만들기 (day, 3hr, 24h도 같은 방식)
    python src/stations/snow_stations.py --sd tot --src data/bronze/snow/tot   # 수집한 전체 Bronze로 만들기
출력 (data/bronze/reference/snow_stations/):
    tot  → snow_station_versions.csv, snow_station_history.csv
    그 외 → snow_station_versions_<sd>.csv, snow_station_history_<sd>.csv
    (versions는 map_station_dong.py 입력 형식과 같음)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

_ap = argparse.ArgumentParser()
_ap.add_argument("--sd", default="tot", choices=["tot", "day", "3hr", "24h"])
_ap.add_argument("--src", help="YYYYMM 하위 폴더를 가진 적설 파일 폴더 (기본: 월별 샘플 폴더)")
_args = _ap.parse_args()
REF = Path("data/bronze/reference/snow_stations")
SRC = Path(_args.src) if _args.src else REF / "samples" / _args.sd
SFX = "" if _args.sd == "tot" else f"_{_args.sd}"
AWS = Path("data/bronze/reference/stations/station_versions.csv")
OUT = REF / f"snow_station_versions{SFX}.csv"
LON_RANGE, LAT_RANGE = (124.0, 132.0), (33.0, 39.0)
MOVE_KM = 0.1


def read_rows(path):
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp949", errors="replace")
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        f = [x.strip() for x in line.split(",")]
        if len(f) < 7 or not f[1].isdigit():
            continue
        yield f[0], f[1], f[2], float(f[3]), float(f[4]), float(f[6])


rows = []
for month_dir in sorted(p for p in SRC.iterdir() if p.is_dir() and p.name.isdigit() and len(p.name) == 6):
    for f in sorted(month_dir.glob("*.txt")):
        for tm, stn, name, lon, lat, sd in read_rows(f):
            rows.append((month_dir.name, tm, stn, name, lon, lat, sd))
df = pd.DataFrame(rows, columns=["month", "tm", "stn_id", "name", "lon", "lat", "sd_cm"])
if df.empty:
    raise SystemExit(f"{SRC}/YYYYMM/*.txt 에서 읽은 행이 없습니다.")
print(f"{SRC}: {df['month'].nunique()}개월, 시간 파일 {df['tm'].nunique()}개, 관측소 {df['stn_id'].nunique()}개")
print("월별 수집 시간 수:", df.groupby("month")["tm"].nunique().to_dict())

# 품질 확인용
neg = df[df["sd_cm"] < 0]
print(f"음수 적설값(결측 표시로 보임) {len(neg)}건, 관측소 {neg['stn_id'].nunique()}개: "
      f"{neg.groupby(['stn_id', 'name'])['sd_cm'].agg(['count', 'min']).reset_index().head(10).values.tolist()}")

# 월별 대표 좌표(가장 많이 나온 좌표). 시각마다 소수점 자릿수가 달라서 소수 4자리(약 10m)로 맞춘 뒤 비교
df["lon"], df["lat"] = df["lon"].round(4), df["lat"].round(4)
names = df.sort_values("tm").groupby(["month", "stn_id"])["name"].last().reset_index()
per = (df.groupby(["month", "stn_id", "lon", "lat"]).size().reset_index(name="n_hours")
         .sort_values("n_hours", ascending=False).drop_duplicates(["month", "stn_id"])
         .merge(names, on=["month", "stn_id"]))
hours = df.groupby(["month", "stn_id"])["tm"].nunique().rename("hours_present").reset_index()
per = per.drop(columns="n_hours").merge(hours, on=["month", "stn_id"])

# 좌표 범위 점검 → AWS 좌표로 교체
aws = pd.read_csv(AWS, encoding="utf-8-sig", dtype={"stn_id": str, "valid_from": str, "valid_to": str})
bad = ~per["lon"].between(*LON_RANGE) | ~per["lat"].between(*LAT_RANGE)
per["coord_fixed"] = False
for i in per.index[bad]:
    r = per.loc[i]
    a = aws[(aws["stn_id"] == r["stn_id"]) & (aws["valid_from"] <= r["month"]) & (aws["valid_to"] >= r["month"])]
    if len(a):
        print(f"좌표 교체: {r['stn_id']} {r['name']} {r['month']} ({r['lon']}, {r['lat']}) → AWS ({a.iloc[0]['lon']}, {a.iloc[0]['lat']})")
        per.loc[i, ["lon", "lat"]] = a.iloc[0][["lon", "lat"]].values
        per.loc[i, "coord_fixed"] = True
    else:
        print(f"좌표 오류로 제외: {r['stn_id']} {r['name']} {r['month']} ({r['lon']}, {r['lat']})")
        per = per.drop(index=i)

# 고도: 같은 번호·같은 달의 AWS 고도
def aws_ht(r):
    a = aws[(aws["stn_id"] == r["stn_id"]) & (aws["valid_from"] <= r["month"]) & (aws["valid_to"] >= r["month"])]
    return a.iloc[0]["ht_m"] if len(a) else float("nan")
per["ht_m"] = per.apply(aws_ht, axis=1)

# 좌표가 같은 연속 월을 하나의 버전으로
per = per.sort_values(["stn_id", "month"]).reset_index(drop=True)
months = sorted(per["month"].unique())
prev = per.groupby("stn_id")[["lon", "lat"]].shift()
prev_month = per.groupby("stn_id")["month"].shift()
is_next = prev_month.map(lambda m: months.index(m) + 1 if isinstance(m, str) else -1) == per["month"].map(months.index)
# 직전 달과 100m 이상 떨어지면 위치 변경으로 보고 새 버전 (AWS 매핑과 같은 기준)
dlat = np.radians(per["lat"] - prev["lat"]); dlon = np.radians(per["lon"] - prev["lon"])
h = np.sin(dlat / 2) ** 2 + np.cos(np.radians(prev["lat"])) * np.cos(np.radians(per["lat"])) * np.sin(dlon / 2) ** 2
moved_km = 2 * 6371 * np.arcsin(np.sqrt(h))
new = ~(is_next & (moved_km < MOVE_KM))
per["ver"] = new.groupby(per["stn_id"]).cumsum()
out = (per.groupby(["stn_id", "ver"])
          .agg(name=("name", "last"), valid_from=("month", "min"), valid_to=("month", "max"),
               lon=("lon", "first"), lat=("lat", "first"), ht_m=("ht_m", "first"),
               coord_fixed=("coord_fixed", "max"), min_hours_present=("hours_present", "min"))
          .reset_index().drop(columns="ver"))
out = out.sort_values("stn_id", key=lambda s: s.astype(int))
out.to_csv(OUT, index=False, encoding="utf-8-sig")

# 사람이 보는 관측소별 요약 (AWS의 station_history.csv와 같은 형식)
all_months = sorted(per["month"].unique())
hist = []
for sid, g in out.groupby("stn_id", sort=False):
    g = g.sort_values("valid_from")
    present = sorted(per.loc[per["stn_id"] == sid, "month"])
    first, last = present[0], present[-1]
    gaps = [m for m in all_months[all_months.index(first):all_months.index(last) + 1] if m not in present]
    a, b = first == all_months[0], last == all_months[-1]
    status = "전체 기간" if a and b else ("기간 중 신설·폐지" if not a and not b else ("기간 중 신설" if not a else "기간 중 폐지"))
    if gaps:
        status += " (중간 공백)"
    rows = g.to_dict("records")
    changes = []
    for prv, cur in zip(rows, rows[1:]):
        dlat, dlon = np.radians(cur["lat"] - prv["lat"]), np.radians(cur["lon"] - prv["lon"])
        hh = np.sin(dlat / 2) ** 2 + np.cos(np.radians(prv["lat"])) * np.cos(np.radians(cur["lat"])) * np.sin(dlon / 2) ** 2
        km = 2 * 6371 * np.arcsin(np.sqrt(hh))
        if km >= MOVE_KM:
            changes.append(f"{cur['valid_from']}: {km:.1f}km 이동")
    hist.append({"stn_id": sid, "name": rows[-1]["name"], "first_month": first, "last_month": last,
                 "n_months": len(present), "status": status, "gap_months": " ".join(gaps),
                 "n_changes": len(changes), "changes": " / ".join(changes),
                 "coord_fixed": bool(g["coord_fixed"].any()), "ht_from_aws": bool(g["ht_m"].notna().any())})
HIST = OUT.with_name(f"snow_station_history{SFX}.csv")
pd.DataFrame(hist).to_csv(HIST, index=False, encoding="utf-8-sig")
print(f"\n적설 관측소 버전 {len(out)}개 (AWS 고도 없음 {out['ht_m'].isna().sum()}개) → {OUT}")
print(f"관측소별 요약 → {HIST}")
