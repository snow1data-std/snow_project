"""
Gold 준비: 재난번호 ↔ 대설 특보 사건 연결표

    python src/gold/link_disaster_warning.py

입력: data/gold/labels/label_private_facility.csv        (행정동 × 피해일자 × 재난번호)
      data/silver/warning/warning_episodes.csv, warning_intervals.csv
      data/silver/mapping/dong_station_map.csv, data/bronze/reference/warning_zones/wrn_reg_aws2_*.txt
출력: data/gold/reference/disaster_warning_candidates.csv  (재난번호 × 후보 특보 사건, 점수)
      data/gold/reference/disaster_warning_link.csv        (재난번호마다 고른 사건)

방법
  1. 재난번호마다 피해가 가장 많이 몰린 날(금액, 금액이 없으면 건수 기준) = 중심일
  2. 시간 후보: 중심일 3일 전 00시 ~ 중심일 23:59와 겹치는 특보 사건
  3. 공간 점수: 그 재난 피해(금액, 없으면 건수) 중 "그 사건에서 특보가 발효된 구역"에 속한 행정동의 비율
     (행정동 → 특보구역은 Silver 특보와 같은 방식: 그 달 1순위 AWS 관측소의 구역, 없으면 2·3순위)
  4. 공간 점수가 가장 높은 사건을 고름 (같으면 중심일에 더 가까운 사건)
     공간 점수 0.5 이상 = matched, 0 초과 0.5 미만 = weak, 후보 없음·0 = no_match
  5. 3일 안에서 matched가 없으면 중심일 30일 전 00시 ~ 중심일 23:59로 넓혀 다시 찾음 (11/26 추가)
     공간 점수 0.5 이상인 사건이 있으면 matched_30d
     (피해일자에 등록일이 섞여 중심일이 실제 눈보다 늦게 잡히는 경우가 있음 → 고정 기간에 눈이 없던 문제)
  - 피해 정보는 연결에만 쓰고, 사건 기간 자체는 특보 자료로만 정함 (학습 입력에 정답이 섞이지 않게)
"""
import glob
import re
from datetime import timedelta
from pathlib import Path

import pandas as pd

S, B, G = Path("data/silver"), Path("data/bronze"), Path("data/gold")


def read_kma(path):
    lines = open(path, "rb").read().decode("cp949", "replace").splitlines()
    return [[v.strip() for v in l.split(",")] for l in lines if l.strip() and not l.startswith("#")]


def dong_region():
    m = pd.read_csv(S / "mapping/dong_station_map.csv", dtype=str, encoding="utf-8-sig")
    m = m[m["rank"].isin(["1", "2", "3"])][["admin_dong_code", "month", "rank", "stn_id"]]
    zr = []
    for f in sorted(glob.glob(str(B / "reference/warning_zones/wrn_reg_aws2_*.txt"))):
        ym = re.search(r"(\d{6})", f).group(1)
        zr += [{"month": ym, "stn_id": x[0], "warning_region_id": x[7]} for x in read_kma(f)]
    mz = m.merge(pd.DataFrame(zr).drop_duplicates(["month", "stn_id"]), on=["month", "stn_id"], how="inner")
    return mz.sort_values("rank").drop_duplicates(["admin_dong_code", "month"])[["admin_dong_code", "month", "warning_region_id"]]


def main():
    lab = pd.read_csv(G / "labels/label_private_facility.csv", dtype={"admin_dong_code": str, "damage_date": str})
    lab = lab[lab["label_status"] == "observed"].copy()
    lab["date"] = pd.to_datetime(lab["damage_date"], format="%Y%m%d")
    lab["w"] = lab["damage_amount_krw"].fillna(0)
    ep = pd.read_csv(S / "warning/warning_episodes.csv", parse_dates=["start", "end"], encoding="utf-8-sig")
    iv = pd.read_csv(S / "warning/warning_intervals.csv", parse_dates=["start", "end"], encoding="utf-8-sig")
    dr = dong_region()

    def score(g, info, center, lo, hi, search):
        cand = ep[(ep["start"] <= hi) & (ep["end"] >= lo)]
        if cand.empty:
            return [{**info, "search": search, "warning_episode_id": None, "spatial_share": 0.0}]
        gm = g.assign(month=g["date"].dt.strftime("%Y%m")).merge(dr, on=["admin_dong_code", "month"], how="left")
        out = []
        for _, e in cand.iterrows():
            regs = set(iv.loc[iv["warning_episode_id"] == e["warning_episode_id"], "warning_region_id"])
            share = gm.loc[gm["warning_region_id"].isin(regs), "w"].sum() / gm["w"].sum()
            gap = 0 if e["start"] <= hi and e["end"] >= center else min(abs((e["end"] - center).total_seconds()),
                                                                         abs((e["start"] - center).total_seconds())) / 3600
            out.append({**info, "search": search, "warning_episode_id": int(e["warning_episode_id"]),
                        "episode_start": e["start"], "episode_end": e["end"], "episode_regions": int(e["regions"]),
                        "spatial_share": round(share, 3), "hours_from_center": round(gap, 1)})
        return out

    rows = []
    for did, g in lab.groupby("disaster_id"):
        use_amt = g["w"].sum() > 0
        g = g.assign(w=g["w"] if use_amt else g["damage_record_count"])
        center = g.groupby("date")["w"].sum().idxmax()
        hi = center + timedelta(hours=23, minutes=59)
        info = {"disaster_id": did, "weight_basis": "amount" if use_amt else "record_count",
                "first_damage_date": g["date"].min().date(), "center_damage_date": center.date(),
                "last_damage_date": g["date"].max().date(), "damage_amount_eok": round(g["damage_amount_krw"].sum() / 1e8, 2),
                "damage_dongs": g["admin_dong_code"].nunique()}
        r3 = score(g, info, center, center - timedelta(days=3), hi, "3d")
        rows += r3
        if max(x["spatial_share"] for x in r3) < 0.5:
            rows += score(g, info, center, center - timedelta(days=30), hi, "30d")
    cands = pd.DataFrame(rows)
    out = G / "reference"
    out.mkdir(parents=True, exist_ok=True)

    cands["is_match"] = cands["spatial_share"] >= 0.5
    cands["search_rank"] = cands["search"].map({"3d": 0, "30d": 1})
    # 3일 안 matched → 30일 안 matched → 3일 안 최고 점수(weak/no_match) 순서로 고름
    cands["pick"] = (~cands["is_match"]).astype(int) * 10 + cands["search_rank"].where(cands["is_match"], 0)
    best = (cands[(cands["search"] == "3d") | cands["is_match"]]
            .sort_values(["disaster_id", "pick", "spatial_share", "hours_from_center"], ascending=[True, True, False, True])
            .drop_duplicates("disaster_id"))
    best["n_candidates"] = best["disaster_id"].map(cands.dropna(subset=["warning_episode_id"]).groupby("disaster_id").size()).fillna(0).astype(int)
    sh = best["spatial_share"]
    st = pd.Series("weak", index=best.index).where(sh > 0, "no_match").where(sh < 0.5, "matched")
    st = st.where(~((st == "matched") & (best["search"] == "30d")), "matched_30d")
    best["link_status"] = st
    best = best.drop(columns=["is_match", "search_rank", "pick"])
    cands = cands.drop(columns=["is_match", "search_rank", "pick"])
    cands.to_csv(out / "disaster_warning_candidates.csv", index=False, encoding="utf-8-sig")
    best = best.sort_values("first_damage_date")
    best.to_csv(out / "disaster_warning_link.csv", index=False, encoding="utf-8-sig")
    print(best[["disaster_id", "center_damage_date", "damage_amount_eok", "search", "warning_episode_id", "episode_start",
                "episode_end", "spatial_share", "n_candidates", "link_status"]].to_string(index=False))
    print(best["link_status"].value_counts().to_dict(),
          "| 금액 기준 연결 비율", round(best.loc[best.link_status.str.startswith("matched"), "damage_amount_eok"].sum() / best["damage_amount_eok"].sum(), 4))


if __name__ == "__main__":
    main()
