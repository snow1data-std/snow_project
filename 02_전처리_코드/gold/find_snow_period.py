"""
Gold 준비 (확인용): 특보를 못 찾은 재난번호의 사건 기간을 적설로 찾기

    python src/gold/find_snow_period.py      (build_event_period.py 다음에)

입력: data/gold/reference/disaster_event_period.csv   (period_method = excluded_no_warning 인 재난번호)
      data/gold/labels/label_private_facility.csv     (재난번호의 피해 행정동·금액)
      data/silver/snow/3hr/dong/3hr_YYYYMM.parquet     (3시간 신적설, 행정동 × 1시간)
      data/silver/snow/tot/dong/tot_YYYYMM.parquet     (쌓인 눈, 확인용)
출력: data/gold/reference/_candidate_1129/snow_period_candidates.csv  (재난번호마다 고른 적설 기간과 판정)
      data/gold/reference/_candidate_1129/snow_period_blocks.csv      (찾은 적설 덩어리 전부)

결과 (11/29): 8개 모두 snow_matched 없음 (no_snow 3, snow_weak 5, 맞는 정도 최대 0.185) → 제외 유지

지금 Gold(사건 18개)는 바꾸지 않음. 조교님 확인 뒤 반영할지 정함 (11/29)

규칙 (특보 연결과 같은 틀)
  1. 찾는 범위: 피해 최대일(center_damage_date) 7일 전 00시 ~ 피해 최대일 23시
     (특보는 3일 → 30일. 적설은 피해 등록이 피해일보다 평균 6일쯤 늦어 7일)
  2. 눈 온 시각: 피해 행정동 중 한 곳이라도 3시간 신적설(new_snow_3h_cm) 1 cm 이상
  3. 눈 온 시각이 12시간 안에 이어지면 한 덩어리 (특보 사건 묶을 때와 같은 12시간)
  4. 덩어리마다 맞는 정도(spatial_share) = 피해 금액 중 그 덩어리에서 신적설 1 cm 이상이 있었던 행정동의 비율
     (금액이 0이면 피해 건수로)
  5. 맞는 정도가 가장 큰 덩어리를 고름 (같으면 신적설 합이 큰 것)
     0.5 이상 = snow_matched, 0 초과 0.5 미만 = snow_weak, 덩어리 없음 = no_snow
  6. 기간: 덩어리 첫 시각 3시간 전 ~ 마지막 시각 (3시간 신적설은 그 시각까지 3시간 동안 쌓인 눈)
  - 피해 정보는 연결에만 쓰고, 기간 자체는 적설 관측으로만 정함 (특보 연결과 같음)
  - 확인용으로 기간 안 피해 행정동의 쌓인 눈 최대값도 남김 (예전 고정 기간처럼 0 cm가 아닌지)
"""
from datetime import timedelta
from pathlib import Path

import pandas as pd

S, G = Path("data/silver"), Path("data/gold")
OUT = G / "reference/_candidate_1129"
SEARCH_DAYS = 7      # 피해 최대일 며칠 전까지 볼지
SNOW_CM = 1.0        # 눈 온 시각으로 볼 3시간 신적설 (cm)
GAP_HOURS = 12       # 이 시간 안에 이어지면 한 덩어리
MATCH = 0.5          # 맞는 정도 기준 (특보 연결과 같음)


def months(lo, hi):
    return sorted({d.strftime("%Y%m") for d in pd.date_range(lo.normalize(), hi, freq="D")})


def read_snow(var, col, ms, dongs):
    parts = []
    for m in ms:
        f = S / f"snow/{var}/dong/{var}_{m}.parquet"
        if not f.exists():
            print(f"  (파일 없음: {f})")
            continue
        d = pd.read_parquet(f, columns=["admin_dong_code", "observed_at", col])
        d["admin_dong_code"] = d["admin_dong_code"].astype(str)
        parts.append(d[d["admin_dong_code"].isin(dongs)])
    if not parts:
        return pd.DataFrame(columns=["admin_dong_code", "observed_at", col])
    d = pd.concat(parts, ignore_index=True)
    d["observed_at"] = pd.to_datetime(d["observed_at"])
    return d


def blocks_of(hours):
    """정렬된 시각 목록을 GAP_HOURS 안에 이어지는 덩어리로 나눔"""
    out, cur = [], []
    for t in hours:
        if cur and (t - cur[-1]) > timedelta(hours=GAP_HOURS):
            out.append(cur)
            cur = []
        cur.append(t)
    if cur:
        out.append(cur)
    return out


def main():
    per = pd.read_csv(G / "reference/disaster_event_period.csv", parse_dates=["center_damage_date"], encoding="utf-8-sig")
    target = per[per["period_method"] == "excluded_no_warning"]
    lab = pd.read_csv(G / "labels/label_private_facility.csv", dtype={"admin_dong_code": str, "damage_date": str})
    lab = lab[lab["label_status"] == "observed"].copy()
    lab["w"] = lab["damage_amount_krw"].fillna(0)

    cand_rows, block_rows = [], []
    for _, p in target.iterrows():
        did, center = p["disaster_id"], p["center_damage_date"]
        g = lab[lab["disaster_id"] == did]
        use_amt = g["w"].sum() > 0
        w = (g.groupby("admin_dong_code")["w"].sum() if use_amt
             else g.groupby("admin_dong_code")["damage_record_count"].sum())
        dongs = set(w.index)
        lo = center.normalize() - timedelta(days=SEARCH_DAYS)
        hi = center.normalize() + timedelta(hours=23)
        ms = months(lo, hi)
        sn = read_snow("3hr", "new_snow_3h_cm", ms, dongs)
        sn = sn[(sn["observed_at"] >= lo) & (sn["observed_at"] <= hi)]
        wet = sn[sn["new_snow_3h_cm"] >= SNOW_CM]
        hours = sorted(wet["observed_at"].unique())
        best = None
        for i, bl in enumerate(blocks_of([pd.Timestamp(h) for h in hours]), 1):
            b0, b1 = bl[0], bl[-1]
            inb = wet[(wet["observed_at"] >= b0) & (wet["observed_at"] <= b1)]
            hit = set(inb["admin_dong_code"])
            share = float(w[w.index.isin(hit)].sum() / w.sum()) if w.sum() > 0 else 0.0
            row = {"disaster_id": did, "block": i, "block_first_hour": b0, "block_last_hour": b1,
                   "snow_hours": len(bl), "snow_dongs": len(hit), "spatial_share": round(share, 3),
                   "new_snow_3h_sum_cm": round(float(inb["new_snow_3h_cm"].sum()), 1),
                   "new_snow_3h_max_cm": round(float(inb["new_snow_3h_cm"].max()), 1),
                   "hours_before_center_end": round((hi - b1).total_seconds() / 3600, 1)}
            block_rows.append(row)
            if best is None or (row["spatial_share"], row["new_snow_3h_sum_cm"]) > (best["spatial_share"], best["new_snow_3h_sum_cm"]):
                best = row
        info = {"disaster_id": did, "center_damage_date": center.date(), "search_start": lo, "search_end": hi,
                "damage_amount_eok": p["damage_amount_eok"], "damage_dongs": len(dongs), "weight": "금액" if use_amt else "건수",
                "blocks_found": sum(r["disaster_id"] == did for r in block_rows)}
        if best is None:
            cand_rows.append({**info, "snow_status": "no_snow"})
            continue
        start = best["block_first_hour"] - timedelta(hours=3)
        end = best["block_last_hour"]
        tot = read_snow("tot", "snow_depth_cm", months(start, end), dongs)
        tot = tot[(tot["observed_at"] >= start) & (tot["observed_at"] <= end)]
        dmax = tot.groupby("admin_dong_code")["snow_depth_cm"].max()
        status = "snow_matched" if best["spatial_share"] >= MATCH else ("snow_weak" if best["spatial_share"] > 0 else "no_snow")
        cand_rows.append({**info, "snow_status": status, "period_start": start, "period_end": end,
                          "period_hours": round((end - start).total_seconds() / 3600, 1),
                          "spatial_share": best["spatial_share"], "snow_dongs": best["snow_dongs"],
                          "new_snow_3h_max_cm": best["new_snow_3h_max_cm"],
                          "damage_dongs_snow_depth_max_cm": round(float(dmax.max()), 1) if len(dmax) else None,
                          "damage_dongs_snow_depth_median_of_max_cm": round(float(dmax.median()), 1) if len(dmax) else None,
                          "damage_dongs_zero_snow": int((dmax <= 0).sum()) if len(dmax) else None})

    cand = pd.DataFrame(cand_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(block_rows).to_csv(OUT / "snow_period_blocks.csv", index=False, encoding="utf-8-sig")
    cand.to_csv(OUT / "snow_period_candidates.csv", index=False, encoding="utf-8-sig")
    show = [c for c in ["disaster_id", "center_damage_date", "damage_amount_eok", "damage_dongs", "snow_status", "period_start",
                        "period_end", "period_hours", "spatial_share", "new_snow_3h_max_cm",
                        "damage_dongs_snow_depth_median_of_max_cm", "damage_dongs_zero_snow"] if c in cand.columns]
    pd.set_option("display.width", 250)
    print(cand[show].to_string(index=False))
    s = cand.groupby("snow_status").agg(재난=("disaster_id", "size"), 금액_억=("damage_amount_eok", "sum"))
    print()
    print(s.round(2).to_string())
    print(f"\n기준: {SEARCH_DAYS}일 전까지, 3시간 신적설 {SNOW_CM} cm 이상, {GAP_HOURS}시간 안에 이어지면 한 덩어리, 맞는 정도 {MATCH} 이상")
    print("→ data/gold/reference/_candidate_1129/ (지금 Gold는 바꾸지 않음)")


if __name__ == "__main__":
    main()
