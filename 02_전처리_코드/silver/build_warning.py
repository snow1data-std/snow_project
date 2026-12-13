"""
Silver: 대설 특보 (발효 구간 표 + 행정동 × 시각 더미 표)

교수님 의견 (11/18): 특보는 모델 입력 변수가 아니라 더미 칸으로만. 2년 전체 행에 붙여 비교·사건 나누기에 사용.

입력: data/bronze/warning/kma_warning/_records/kma_warning_records.parquet (원천 레코드 표, 대설 S)
      data/bronze/reference/warning_zones/wrn_reg.txt              (특보구역 이름)
      data/bronze/reference/warning_zones/wrn_reg_aws2_YYYYMM.txt   (AWS 관측소 → 특보구역, 달마다)
      data/silver/mapping/dong_station_map.csv                      (행정동 → 1~3순위 AWS 관측소, 달마다)
출력: data/silver/warning/warning_intervals.csv       특보구역별 주의보·경보 발효 구간 (+ 사건 번호)
      data/silver/warning/warning_preliminary.csv     예비특보 구간 (발표 ~ 예상 발효시각)
      data/silver/warning/warning_episodes.csv        전국 대설 사건 (구간이 겹치거나 12시간 안에 이어지면 한 사건)
      data/silver/warning/dong/warning_YYYYMM.parquet 행정동 × 매시 정각 더미 표
      data/silver/warning/dong/validation.csv

규칙:
    - 주의보(LVL 2)·경보(LVL 3): 발표(CMD 1)·대치(2)·연장(5)·변경(6) → 구간 시작(이미 발효 중이면 최고 수준만 갱신)
                                 해제(3)·변경해제(7) → 구간 끝. 시각은 발효시각 TM_EF
    - 예비특보(LVL 1, 발표 CMD 1): 발표시각 TM_FC ~ 예상 발효시각 TM_EF
    - 정각 t 에 발효 중 = 시작 ≤ t < 끝 → warning_active 1
    - 행정동 → 특보구역: 그 달 1순위 AWS 관측소가 속한 특보구역
      (1순위가 특보구역 표에 없으면 2·3순위 관측소의 구역, region_station_rank 칸에 몇 순위인지 기록)
      (1~3순위 모두 없으면 특보 칸은 빈 값. 0 = 특보 없음과 구분)
    - available_at: 정각 t (특보는 발표 뒤 발효되므로 t 시점에 알 수 있는 정보)

칸 (행정동 표): admin_dong_code, observed_at(정각 t, YYYYMMDDHHMI), available_at, warning_region_id,
    region_station_rank, warning_active, warning_advisory(주의보), warning_alert(경보), warning_preliminary(예비특보),
    warning_level(none / preliminary / advisory / alert), warning_episode_id, processing_version

사용법: python src/silver/build_warning.py   (--format csv 가능)
"""
import argparse
import glob
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

START, END = datetime(2024, 1, 1), datetime(2026, 1, 1)       # 2024-01-01 00시 ~ 2025-12-31 23시


def read_kma(path):
    lines = open(path, "rb").read().decode("cp949", "replace").splitlines()
    return [[v.strip() for v in l.split(",")] for l in lines if l.strip() and not l.startswith("#")]


def ts(s):
    return datetime.strptime(str(s)[:12], "%Y%m%d%H%M")


def main():
    ap = argparse.ArgumentParser(description="Silver: 대설 특보")
    ap.add_argument("--format", default="parquet")
    ap.add_argument("--months", default="202401-202512", help="행정동 더미 표를 만들 달 (구간 표는 항상 전체)")
    ap.add_argument("--bronze", default="data/bronze")
    ap.add_argument("--silver", default="data/silver")
    args = ap.parse_args()
    C.check_format(args.format)
    out = Path(args.silver) / "warning"

    rec = C.read_table(Path(args.bronze) / "warning" / "kma_warning" / "_records" / "kma_warning_records")
    if rec is None:
        raise SystemExit("원천 레코드 표가 없음: python src/records/build_records_other.py warning")
    rec = rec[rec["WRN"].astype(str).str.strip() == "S"].copy()          # 대설
    for c in ("TM_FC", "TM_EF", "TM_IN", "REG_ID", "LVL", "CMD"):
        rec[c] = rec[c].astype(str).str.strip()
    print(f"대설 특보 기록 {len(rec):,}건")

    # ---- 주의보·경보 발효 구간
    rows, still_open = [], 0
    for reg, g in rec.sort_values(["TM_EF", "TM_IN"]).groupby("REG_ID"):
        cur = None
        for _, r in g.iterrows():
            if r["LVL"] not in ("2", "3"):
                continue
            if r["CMD"] in ("1", "2", "5", "6"):
                if cur is None:
                    cur = {"warning_region_id": reg, "start": ts(r["TM_EF"]), "max_level": r["LVL"],
                           "source_record_id_start": r["source_record_id"], "segs": [(ts(r["TM_EF"]), r["LVL"])]}
                else:
                    cur["max_level"] = max(cur["max_level"], r["LVL"])
                    if r["LVL"] != cur["segs"][-1][1]:                   # 대치 등으로 단계가 바뀐 시각부터 새 단계
                        cur["segs"].append((ts(r["TM_EF"]), r["LVL"]))
            elif r["CMD"] in ("3", "7") and cur is not None:
                cur["end"] = ts(r["TM_EF"])
                cur["source_record_id_end"] = r["source_record_id"]
                rows.append(cur)
                cur = None
        if cur is not None:                                              # 자료 끝까지 해제가 없음
            cur["end"], cur["source_record_id_end"] = END, ""
            rows.append(cur)
            still_open += 1
    iv = pd.DataFrame(rows)
    iv = iv[(iv["end"] > START) & (iv["start"] < END)].sort_values("start").reset_index(drop=True)
    # 단계 구간: 구간 안에서 주의보 ↔ 경보가 바뀐 시각으로 나눔 (경보는 경보로 바뀐 발효시각부터)
    iv["alert_start"] = iv["segs"].map(lambda sg: next((t for t, l in sg if l == "3"), pd.NaT))
    iv["level_changes"] = iv["segs"].map(lambda sg: len(sg) - 1)
    iv["level_history"] = iv["segs"].map(lambda sg: " > ".join(f"{t:%Y%m%d%H%M}:{'alert' if l == '3' else 'advisory'}" for t, l in sg))

    # 전국 사건 번호 (겹치거나 12시간 안에 이어지면 한 사건)
    eid, cur_end, ids = 0, None, []
    for _, x in iv.iterrows():
        if cur_end is None or x["start"] > cur_end + timedelta(hours=12):
            eid += 1
            cur_end = x["end"]
        else:
            cur_end = max(cur_end, x["end"])
        ids.append(eid)
    iv["warning_episode_id"] = ids
    ep = iv.groupby("warning_episode_id").agg(start=("start", "min"), end=("end", "max"),
                                              regions=("warning_region_id", "nunique"),
                                              alert_intervals=("max_level", lambda v: int((v == "3").sum()))).reset_index()

    # 예비특보 구간
    pre = rec[(rec["LVL"] == "1") & (rec["CMD"] == "1")].copy()
    pre = pd.DataFrame({"warning_region_id": pre["REG_ID"], "start": pre["TM_FC"].map(ts),
                        "end": pre["TM_EF"].map(ts), "source_record_id": pre["source_record_id"]})
    pre = pre[(pre["end"] > START) & (pre["start"] < END) & (pre["end"] > pre["start"])]

    names = {}
    for l in open(Path(args.bronze) / "reference/warning_zones/wrn_reg.txt", "rb").read().decode("cp949", "replace").splitlines():
        if l.strip() and not l.startswith("#"):
            p = l.split()
            names[p[0]] = p[-1]
    out.mkdir(parents=True, exist_ok=True)
    lvl = {"2": "advisory", "3": "alert"}
    iv_out = iv.drop(columns=["segs"]).assign(warning_region_name=iv["warning_region_id"].map(names), max_level=iv["max_level"].map(lvl),
                       hours=((iv["end"] - iv["start"]).dt.total_seconds() / 3600).round(2),
                       processing_version=C.PROCESSING_VERSION)
    iv_out.to_csv(out / "warning_intervals.csv", index=False, encoding="utf-8-sig")
    pre.assign(processing_version=C.PROCESSING_VERSION).to_csv(out / "warning_preliminary.csv", index=False, encoding="utf-8-sig")
    ep.to_csv(out / "warning_episodes.csv", index=False, encoding="utf-8-sig")
    print(f"주의보·경보 구간 {len(iv):,}개 (자료 끝까지 해제 없음 {still_open}), 사건 {len(ep)}개, 예비특보 {len(pre):,}개")

    # ---- 행정동 → 특보구역 (달마다 1순위 AWS 관측소의 구역)
    #      1순위 관측소가 특보구역 표(wrn_reg_aws2)에 없으면 2·3순위 관측소의 구역을 씀
    #      1~3순위 모두 없으면 구역 없음 → 특보 칸은 0 이 아니라 빈 값 (특보 없음과 구분)
    m = pd.read_csv(Path(args.silver) / "mapping/dong_station_map.csv", dtype=str, encoding="utf-8-sig")
    m = m[m["rank"].isin(["1", "2", "3"])][["admin_dong_code", "month", "rank", "stn_id"]]
    zr = []
    for f in sorted(glob.glob(str(Path(args.bronze) / "reference/warning_zones/wrn_reg_aws2_*.txt"))):
        ym = re.search(r"(\d{6})", f).group(1)
        zr += [{"month": ym, "stn_id": x[0], "warning_region_id": x[7]} for x in read_kma(f)]
    mz = m.merge(pd.DataFrame(zr).drop_duplicates(["month", "stn_id"]), on=["month", "stn_id"], how="left")
    found = (mz.dropna(subset=["warning_region_id"]).sort_values("rank")
               .drop_duplicates(["admin_dong_code", "month"])[["admin_dong_code", "month", "rank", "warning_region_id"]]
               .rename(columns={"rank": "region_station_rank"}))
    dz = (m[m["rank"] == "1"][["admin_dong_code", "month"]]
          .merge(found, on=["admin_dong_code", "month"], how="left"))

    vcols = ["month", "dongs", "dongs_region_from_rank2_3", "dongs_without_region", "output_rows", "active_rows",
             "advisory_rows", "alert_rows", "preliminary_rows", "processing_version", "built_at"]
    for ym in C.month_list(args.months):
        y, mo = int(ym[:4]), int(ym[4:])
        t0 = datetime(y, mo, 1)
        t1 = datetime(y + (mo == 12), 1 if mo == 12 else mo + 1, 1)
        hours = pd.date_range(t0, t1 - timedelta(hours=1), freq="h")
        d = dz[dz["month"] == ym]
        regs = sorted(d["warning_region_id"].dropna().unique())
        # 구역 × 시각 상태표
        H = len(hours)
        hv = hours.values
        state = {}
        for reg in regs:
            adv = np.zeros(H, bool); alr = np.zeros(H, bool); prl = np.zeros(H, bool); epi = np.zeros(H, int)
            for _, x in iv[iv["warning_region_id"] == reg].iterrows():
                on = (hv >= np.datetime64(x["start"])) & (hv < np.datetime64(x["end"]))
                epi[on] = x["warning_episode_id"]
                sg = x["segs"]
                for k, (s0, lv) in enumerate(sg):
                    s1 = sg[k + 1][0] if k + 1 < len(sg) else x["end"]
                    part = (hv >= np.datetime64(s0)) & (hv < np.datetime64(s1))
                    (alr if lv == "3" else adv)[part] = True
            for _, x in pre[pre["warning_region_id"] == reg].iterrows():
                prl |= (hv >= np.datetime64(x["start"])) & (hv < np.datetime64(x["end"]))
            state[reg] = (adv, alr, prl, epi)
        frames = []
        for reg, g in d.groupby(d["warning_region_id"].fillna("")):
            n = len(g)
            if reg in state:
                adv, alr, prl, epi = (a.astype(float) for a in state[reg])
            elif reg:                                          # 구역은 있는데 그 달 특보 기록이 없음 → 0
                adv = alr = prl = np.zeros(H); epi = np.zeros(H)
            else:                                              # 구역을 못 찾음 → 빈 값 (0 아님)
                adv = alr = prl = np.full(H, np.nan); epi = np.full(H, np.nan)
            frames.append(pd.DataFrame({
                "admin_dong_code": np.repeat(g["admin_dong_code"].values, H),
                "observed_at": np.tile(hours.strftime("%Y%m%d%H%M"), n),
                "warning_region_id": reg or None,
                "region_station_rank": np.repeat(g["region_station_rank"].values, H),
                "warning_advisory": np.tile(adv, n),
                "warning_alert": np.tile(alr, n),
                "warning_preliminary": np.tile(prl, n),
                "warning_episode_id": np.tile(epi, n),
            }))
        t = pd.concat(frames, ignore_index=True)
        unknown = t["warning_region_id"].isna()
        t["warning_active"] = ((t["warning_advisory"] + t["warning_alert"]) > 0).astype(float).mask(unknown)
        t["warning_level"] = np.select([t["warning_alert"] == 1, t["warning_advisory"] == 1, t["warning_preliminary"] == 1],
                                       ["alert", "advisory", "preliminary"], "none")
        t["warning_level"] = t["warning_level"].mask(unknown)
        for c in ["warning_active", "warning_advisory", "warning_alert", "warning_preliminary"]:
            t[c] = t[c].astype("Int64")
        t["warning_episode_id"] = t["warning_episode_id"].astype("Int64").mask(t["warning_episode_id"] == 0)
        t.insert(2, "available_at", t["observed_at"])
        t["processing_version"] = C.PROCESSING_VERSION
        t = t[["admin_dong_code", "observed_at", "available_at", "warning_region_id", "region_station_rank",
               "warning_active", "warning_advisory",
               "warning_alert", "warning_preliminary", "warning_level", "warning_episode_id", "processing_version"]]
        t = t.sort_values(["admin_dong_code", "observed_at"]).reset_index(drop=True)
        C.write_table(t, out / "dong" / f"warning_{ym}", args.format)
        row = {"month": ym, "dongs": d["admin_dong_code"].nunique(),
               "dongs_region_from_rank2_3": int(d["region_station_rank"].isin(["2", "3"]).sum()),
               "dongs_without_region": int(d["warning_region_id"].isna().sum()), "output_rows": len(t),
               "active_rows": int(t["warning_active"].sum()), "advisory_rows": int(t["warning_advisory"].sum()),
               "alert_rows": int(t["warning_alert"].sum()), "preliminary_rows": int(t["warning_preliminary"].sum()),
               "processing_version": C.PROCESSING_VERSION, "built_at": C.now()}
        C.save_validation(out / "dong" / "validation.csv", row, vcols)
        print(f"{ym}: 행정동 {row['dongs']:,} × 시각 {H} = {len(t):,}행 / 발효 중 {row['active_rows']:,}행 "
              f"(경보 {row['alert_rows']:,}) / 예비 {row['preliminary_rows']:,} / "
              f"2·3순위 관측소로 구역 찾은 동 {row['dongs_region_from_rank2_3']} / 구역 못 찾은 동 {row['dongs_without_region']}")


if __name__ == "__main__":
    main()
