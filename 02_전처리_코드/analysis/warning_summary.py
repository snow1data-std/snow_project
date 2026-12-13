"""
대설 특보 현황 정리 (11/18 회의 '분석 대상: 대설 사건 기준' 자료)

입력:
    data/bronze/warning/kma_warning/S_YYYYMM.txt         대설 특보 이력 (2023-12 ~ 2025-12)
    data/bronze/reference/warning_zones/wrn_reg.txt      특보구역 이름
    data/bronze/reference/warning_zones/wrn_reg_aws2_YYYYMM.txt   AWS 관측소 → 특보구역 (월별)
    data/silver/mapping/dong_station_map.csv             행정동 → 1순위 AWS 관측소 (월별)

방법:
    - 특보구역마다 발효시각(TM_EF) 순서로 주의보·경보 발효 구간을 만듦
        · 주의보/경보 발표(CMD 1)·변경(CMD 6) → 구간 시작(이미 발효 중이면 수준만 갱신)
        · 해제(CMD 3) → 구간 끝
    - 예비특보(LVL 1)는 구간에 넣지 않고, 이후 48시간 안에 같은 구역에 주의보가 났는지 따로 셈
    - 전국에서 시간이 겹치거나 12시간 이내로 이어지는 구간들을 하나의 '대설 사건'으로 묶음
    - 행정동은 1순위 AWS 관측소가 속한 특보구역으로 연결 (매핑 표는 월별)
    - 행 수 추정: 특보구역 발효 구간의 매시 정각 × 그 구역 행정동 수 (앞뒤 여유 0 / 6 / 24시간)

출력 (docs/analysis/):
    warning_intervals.csv   특보구역별 발효 구간 (구역, 시작, 끝, 최고 수준, 시간, 행정동 수)
    warning_episodes.csv    전국 대설 사건 (시작, 끝, 구역 수, 경보 구역 수, 행정동 수)
    warning_summary.txt     요약 숫자

실행 (snow_project 폴더에서):  python src/analysis/warning_summary.py
"""
import glob
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

OUT = Path("docs/analysis")
END_CAP = datetime(2026, 1, 1)
LVL_NAME = {"1": "예비", "2": "주의보", "3": "경보"}


def read_kma(path):
    lines = open(path, "rb").read().decode("cp949", "replace").splitlines()
    return [[v.strip() for v in l.split(",")] for l in lines if l.strip() and not l.startswith("#")]


def t(s):
    return datetime.strptime(s, "%Y%m%d%H%M")


def hours_between(a, b):
    """a 이후 첫 정각부터 b 이전 마지막 정각까지 매시 정각 목록"""
    h = a.replace(minute=0) + (timedelta(hours=1) if a.minute else timedelta())
    out = []
    while h <= b:
        out.append(h)
        h += timedelta(hours=1)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recs = []
    for f in sorted(glob.glob("data/bronze/warning/kma_warning/S_*.txt")):
        for x in read_kma(f):
            recs.append({"TM_FC": x[0], "TM_EF": x[1], "TM_IN": x[2], "REG": x[4], "LVL": x[6], "CMD": x[7]})
    reg_name = {}
    for l in open("data/bronze/reference/warning_zones/wrn_reg.txt", "rb").read().decode("cp949", "replace").splitlines():
        if l.strip() and not l.startswith("#"):
            p = l.split()
            reg_name[p[0]] = p[-1]

    # 특보구역별 주의보·경보 발효 구간
    by_reg = defaultdict(list)
    for r in recs:
        by_reg[r["REG"]].append(r)
    intervals, open_left = [], 0
    for reg, rs in by_reg.items():
        rs.sort(key=lambda r: (r["TM_EF"], r["TM_IN"]))
        cur = None
        for r in rs:
            if r["LVL"] not in ("2", "3"):
                continue
            if r["CMD"] in ("1", "2", "5", "6"):
                if cur is None:
                    cur = {"reg": reg, "start": t(r["TM_EF"]), "max_lvl": r["LVL"]}
                else:
                    cur["max_lvl"] = max(cur["max_lvl"], r["LVL"])
            elif r["CMD"] in ("3", "7") and cur is not None:
                cur["end"] = t(r["TM_EF"])
                intervals.append(cur)
                cur = None
        if cur is not None:
            cur["end"] = END_CAP
            intervals.append(cur)
            open_left += 1
    iv = pd.DataFrame(intervals)
    iv = iv[(iv["end"] > datetime(2024, 1, 1)) & (iv["start"] < END_CAP)].copy()
    iv["start_c"] = iv["start"].clip(lower=datetime(2024, 1, 1))
    iv["hours"] = (iv["end"] - iv["start_c"]).dt.total_seconds() / 3600
    iv["month"] = iv["start_c"].dt.strftime("%Y%m")
    iv["reg_name"] = iv["reg"].map(reg_name)

    # 예비특보 → 48시간 안에 주의보로 이어졌는지
    pre = [r for r in recs if r["LVL"] == "1" and r["CMD"] == "1" and r["TM_FC"] >= "202401010000"]
    starts = defaultdict(list)
    for _, x in iv.iterrows():
        starts[x["reg"]].append(x["start"])
    followed = sum(1 for r in pre if any(t(r["TM_FC"]) <= s <= t(r["TM_FC"]) + timedelta(hours=48) for s in starts[r["REG"]]))

    # 행정동 ↔ 특보구역 (1순위 AWS 관측소의 특보구역, 월별)
    m = pd.read_csv("data/silver/mapping/dong_station_map.csv", dtype=str)
    m = m[m["rank"] == "1"][["admin_dong_code", "month", "stn_id"]]
    zone_rows = []
    for f in sorted(glob.glob("data/bronze/reference/warning_zones/wrn_reg_aws2_*.txt")):
        ym = re.search(r"(\d{6})", f).group(1)
        for x in read_kma(f):
            zone_rows.append({"month": ym, "stn_id": x[0], "reg": x[7]})
    z = pd.DataFrame(zone_rows)
    dz = m.merge(z, on=["month", "stn_id"], how="left")
    unmatched = dz["reg"].isna().mean()
    dongs = dz.dropna().groupby(["month", "reg"])["admin_dong_code"].apply(set).to_dict()
    iv["dongs"] = [len(dongs.get((mo, rg), set())) for mo, rg in zip(iv["month"], iv["reg"])]

    # 전국 대설 사건 (겹치거나 12시간 이내로 이어진 구간 묶기)
    s = iv.sort_values("start_c").reset_index(drop=True)
    eid, cur_end, ids = 0, None, []
    for _, x in s.iterrows():
        if cur_end is None or x["start_c"] > cur_end + timedelta(hours=12):
            eid += 1
            cur_end = x["end"]
        else:
            cur_end = max(cur_end, x["end"])
        ids.append(eid)
    s["episode"] = ids
    ep = s.groupby("episode").agg(start=("start_c", "min"), end=("end", "max"), zones=("reg", "nunique"),
                                  warning_zones=("max_lvl", lambda v: int((v == "3").sum())),
                                  ).reset_index()
    ep["dongs"] = [len(set().union(*[dongs.get((x["month"], x["reg"]), set()) for _, x in g.iterrows()]))
                   for _, g in s.groupby("episode")]   # 사건에 걸린 행정동 수 (중복 제외)
    ep["hours"] = ((ep["end"] - ep["start"]).dt.total_seconds() / 3600).round(1)
    ep["season"] = ep["start"].apply(lambda d: f"{d.year - (d.month < 7)}-{d.year - (d.month < 7) + 1} 겨울")

    # 행 수 추정 (행정동 × 정각), 구역별로 여유를 넣은 구간을 합쳐 중복 제거
    est = {}
    for pad in (0, 6, 24):
        total = 0
        for reg, g in iv.groupby("reg"):
            hrs = set()
            for _, x in g.iterrows():
                a = max(x["start_c"] - timedelta(hours=pad), datetime(2024, 1, 1))
                b = min(x["end"] + timedelta(hours=pad), datetime(2025, 12, 31, 23))
                for h in hours_between(a, b):
                    hrs.add(h)
            for h in hrs:
                total += len(dongs.get((h.strftime("%Y%m"), reg), set()))
        est[pad] = total
    all_dongs = m["admin_dong_code"].nunique()

    iv_out = iv[["reg", "reg_name", "start_c", "end", "max_lvl", "hours", "dongs"]].rename(columns={"start_c": "start"})
    iv_out["max_lvl"] = iv_out["max_lvl"].map(LVL_NAME)
    iv_out.sort_values(["start", "reg"]).to_csv(OUT / "warning_intervals.csv", index=False, encoding="utf-8-sig")
    ep.to_csv(OUT / "warning_episodes.csv", index=False, encoding="utf-8-sig")

    lines = []
    p = lines.append
    p(f"특보 기록 {len(recs):,}건 (2023-12~2025-12), 수준×명령: {dict(Counter((LVL_NAME[r['LVL']], r['CMD']) for r in recs))}")
    p(f"주의보·경보 발효 구간 (2024~2025): {len(iv):,}개, 특보구역 {iv['reg'].nunique()}곳, 경보까지 간 구간 {int((iv['max_lvl'] == '3').sum())}개")
    p(f"  구간 길이(시간): 중앙값 {iv['hours'].median():.1f}, 평균 {iv['hours'].mean():.1f}, 최대 {iv['hours'].max():.1f}; 2025-12-31 기준 해제 안 된 구간 {open_left}개")
    p(f"  월별 구간 수: { {k: int(v) for k, v in iv['month'].value_counts().sort_index().items()} }")
    p(f"예비특보 발표 {len(pre):,}건 중 48시간 안에 같은 구역 주의보로 이어진 것 {followed:,}건 ({followed / max(len(pre), 1):.0%})")
    p(f"전국 대설 사건(12시간 이내 연결): {len(ep)}개, 겨울별 { {k: int(v) for k, v in ep['season'].value_counts().sort_index().items()} }")
    p(f"  사건 길이(시간): 중앙값 {ep['hours'].median():.1f}, 최대 {ep['hours'].max():.1f}")
    p("  구역 수 상위 사건:")
    for _, x in ep.sort_values("zones", ascending=False).head(8).iterrows():
        p(f"    {x['start']:%Y-%m-%d %H시} ~ {x['end']:%m-%d %H시}  구역 {x['zones']}곳 (경보 {x['warning_zones']}곳), {x['hours']}시간")
    p(f"행정동 연결: 1순위 AWS 관측소의 특보구역을 찾지 못한 행정동×월 비율 {unmatched:.1%}")
    p(f"Gold 행 수 추정 (행정동 × 정각, 전체 2년이면 {all_dongs:,}동 × 17,544시간 = {all_dongs * 17544:,}행)")
    for pad, n in est.items():
        p(f"  특보 발효 구간 ±{pad}시간: {n:,}행 ({n / (all_dongs * 17544):.1%})")
    text = "\n".join(lines)
    (OUT / "warning_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\n저장: {OUT}/warning_intervals.csv, warning_episodes.csv, warning_summary.txt")


if __name__ == "__main__":
    main()
