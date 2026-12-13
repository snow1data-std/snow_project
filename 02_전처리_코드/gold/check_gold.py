"""
Gold 점검 (11/28): 학습 표를 모델에 넘기기 전에 가이드라인 기준으로 확인

    python src/gold/check_gold.py          (build_training_table.py 다음에)

입력: data/gold/training/training_event_dong.parquet (없으면 .csv), columns_role.csv, reference/event_list.csv,
      labels/label_private_facility
출력: data/gold/training/gold_check.csv  (점검마다 한 줄: 결과 PASS / WARN / FAIL, 숫자, 설명)

점검 항목 (가이드라인 6·7장, 모델 검증)
  A. 키:   가이드라인 키 5칸 중복 없음, 행 수 = 사건 × 행정동
  B. 나누기: 한 사건은 한 묶음에만 (train/validation/test), cv_group = event_id,
            묶음끼리 시간이 겹치지 않음 (train 사건이 모두 끝난 뒤 validation, 그 뒤 test)
  C. 미래 정보: 기준 시각(forecast_reference_time) = 사건 끝, 요약에 쓴 시간이 사건 기간을 넘지 않음,
            위성 사진은 모두 기준 시각 전에 공개된 것 (경과 시간 ≥ 0),
            모델 입력(feature)에 정답·사후 기록 칸이 없음, 정답과 거의 같은 feature 없음 (순위 상관 0.9 넘으면 의심)
  D. 정답:  피해 금액 합 = Label 표 합, 범위 밖 피해 금액 비율
  E. 값 범위: 물리적으로 불가능한 값 (음수 시간 수, 0~1 밖 비율, 적설·기온 범위 밖)
  F. 빈 값: feature 칸별 빈 값 비율 (scope_any 행 기준), 50% 넘으면 경고
"""
from pathlib import Path

import numpy as np
import pandas as pd

G = Path("data/gold")
KEYS = ["disaster_type", "admin_dong_code", "admin_boundary_version", "forecast_reference_time", "event_id"]
SPLIT_ORDER = ["train", "validation", "test"]
RANGES = {"snow_depth_max_cm": (0, 300), "snow_depth_mean_cm": (0, 300), "snow_depth_start_cm": (0, 300),
          "new_snow_total_cm": (0, None), "new_snow_day_max_cm": (0, 160), "new_snow_3h_max_cm": (0, 160),
          "new_snow_24h_max_cm": (0, 160), "precip_total_mm": (0, None), "precip_max_1h_mm": (0, 200),
          "temp_mean_c": (-40, 45), "temp_max_c": (-40, 45), "temp_min_c": (-40, 45), "humidity_mean_pct": (0, 100),
          "wind_mean_ms": (0, 75), "wind_gust_max_ms": (0, 75), "sea_level_pressure_min_hpa": (850, 1080),
          "road_temp_min_c": (-30, 70), "road_temp_mean_c": (-30, 70)}


def read(stem):
    try:
        return pd.read_parquet(f"{stem}.parquet")
    except (ImportError, FileNotFoundError, OSError):
        return pd.read_csv(f"{stem}.csv", dtype={"admin_dong_code": str}, encoding="utf-8-sig", low_memory=False)


def main():
    t = read(G / "training/training_event_dong")
    role = pd.read_csv(G / "training/columns_role.csv", encoding="utf-8-sig")
    ev = pd.read_csv(G / "reference/event_list.csv", encoding="utf-8-sig")
    feats = role.loc[role["role"] == "feature", "column_name"].tolist()
    res = []

    def chk(area, name, ok, value, note="", warn=False):
        res.append({"area": area, "check": name, "result": "PASS" if ok else ("WARN" if warn else "FAIL"),
                    "value": value, "note": note})

    # A. 키
    chk("A 키", "키 5칸 중복 행", not t.duplicated(KEYS).any(), int(t.duplicated(KEYS).sum()))
    n_ev, n_dong = t["event_id"].nunique(), t["admin_dong_code"].nunique()
    chk("A 키", "행 수 = 사건 × 행정동", len(t) == n_ev * n_dong, f"{len(t):,} = {n_ev} × {n_dong}")

    # B. 나누기
    per = t.groupby("event_id")["data_split"].nunique()
    chk("B 나누기", "두 묶음에 걸친 사건", (per == 1).all(), int((per > 1).sum()))
    chk("B 나누기", "cv_group = event_id", (t["cv_group"] == t["event_id"]).all(), int((t["cv_group"] != t["event_id"]).sum()))
    span = (t.drop_duplicates("event_id")
             .assign(s=lambda x: pd.to_datetime(x["event_start"]), e=lambda x: pd.to_datetime(x["event_end"]))
             .groupby("data_split").agg(start=("s", "min"), end=("e", "max"), events=("event_id", "count")))
    order_ok = all(span.loc[a, "end"] < span.loc[b, "start"]
                   for a, b in zip(SPLIT_ORDER, SPLIT_ORDER[1:]) if a in span.index and b in span.index)
    chk("B 나누기", "시간 순서 (train 끝 < validation 시작 < test 시작)", order_ok,
        "; ".join(f"{k} {r.start:%Y-%m-%d}~{r.end:%Y-%m-%d} ({r.events}개)" for k, r in span.reindex(SPLIT_ORDER).dropna().iterrows()))

    # C. 미래 정보
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from event_window import POST_HOURS                     # 요약 기간과 같은 설정을 씀
    expect = pd.to_datetime(t["event_end"]).dt.floor("h") + pd.Timedelta(hours=POST_HOURS)
    diff = pd.to_datetime(t["forecast_reference_time"]) != expect
    chk("C 미래 정보", "기준 시각 = 사건 끝 정각(내림) + POST_HOURS", not diff.any(), int(diff.sum()),
        f"POST_HOURS = {POST_HOURS}. 관측은 매시 정각이라 06:30에 끝난 사건은 06:00 관측까지 씀. "
        "추정 문제(조교님 11/26 메일): 사건이 끝난 시점까지의 관측으로 피해 추정")
    hours = ev.set_index("event_id")["event_hours"]
    over = t["event_summary_hours"] - t["event_id"].map(hours).apply(np.ceil) - 1
    chk("C 미래 정보", "요약 시간 수가 사건 기간(+정각 1시간)을 넘는 행", (over <= 0).all(), int((over > 0).sum()),
        "event_window.py PRE_HOURS·POST_HOURS = 0 이면 0이어야 함")
    if "sat_image_age_mean_h" in t:
        neg = (t["sat_image_age_mean_h"] < 0).sum()
        chk("C 미래 정보", "위성 사진 경과 시간 < 0 (기준 시각 뒤 공개)", neg == 0, int(neg),
            f"경과 시간 {t['sat_image_age_mean_h'].min():.1f}~{t['sat_image_age_mean_h'].max():.1f}시간")
    bad = [c for c in feats if any(k in c for k in ("damage", "label", "target", "deaths", "injured"))]
    chk("C 미래 정보", "feature에 정답·사후 기록 이름이 들어간 칸", not bad, ", ".join(bad) or 0)
    wrn = [c for c in feats if c.startswith("warning_")]
    chk("C 미래 정보", "feature에 대설 특보 칸 (입력 변수 아님, 11/18 결정)", not wrn, ", ".join(wrn) or 0)
    sc = t[t["scope_any"] == 1]
    num = [c for c in feats if pd.api.types.is_numeric_dtype(sc[c])]
    rho = sc[num].rank().corrwith(sc["damage_amount_krw"].rank()).abs().sort_values(ascending=False)
    chk("C 미래 정보", "정답과 순위 상관 0.9 넘는 feature", (rho < 0.9).all(),
        f"가장 높은 {rho.index[0]} {rho.iloc[0]:.3f}", "너무 높으면 정답이 섞였는지 의심")
    nonnum = [c for c in feats if c not in num]
    chk("C 미래 정보", "숫자가 아닌 feature 칸", not nonnum, ", ".join(nonnum) or 0, "모델 입력은 숫자여야 함", warn=True)

    # D. 정답
    lab = read(G / "labels/label_private_facility")
    lab_sum = pd.to_numeric(lab["damage_amount_krw"], errors="coerce").sum()
    tr_sum = t["damage_amount_krw"].sum()
    chk("D 정답", "학습 표 피해 금액 = 사건에 연결된 재난번호의 Label 금액", abs(tr_sum - ev["damage_amount_eok"].sum() * 1e8) < 1e8,
        f"{tr_sum / 1e8:,.1f}억 / 사건 목록 {ev['damage_amount_eok'].sum():,.1f}억 / Label 표 전체 {lab_sum / 1e8:,.1f}억",
        "Label 표 전체와의 차이 = 특보 없음·여름으로 뺀 재난번호")
    out_amt = t.loc[t["scope_any"] == 0, "damage_amount_krw"].sum() / tr_sum
    chk("D 정답", "scope_any 밖 피해 금액 비율", out_amt < 0.05, f"{out_amt:.2%}", "발표에 미확보 범위로 적기", warn=True)
    chk("D 정답", "정답 빈 값", t["damage_amount_krw"].notna().all(), int(t["damage_amount_krw"].isna().sum()))

    # E. 값 범위
    for c, (lo, hi) in RANGES.items():
        if c in t:
            v = t[c].dropna()
            n = int((v < lo).sum() if lo is not None else 0) + int((v > hi).sum() if hi is not None else 0)
            chk("E 값 범위", f"{c} 범위 밖 ({lo}~{hi})", n == 0, n, f"실제 {v.min():.1f}~{v.max():.1f}" if len(v) else "값 없음")
    hrs = [c for c in feats if c.endswith("_hours")]
    neg = {c: int((t[c] < 0).sum()) for c in hrs if (t[c] < 0).any()}
    chk("E 값 범위", "시간 수 칸 음수", not neg, str(neg) if neg else 0)
    fr = [c for c in feats if "fraction" in c or c.endswith("_share")]
    bad_fr = {c: int(((t[c] < 0) | (t[c] > 1)).sum()) for c in fr if ((t[c] < 0) | (t[c] > 1)).any()}
    chk("E 값 범위", "비율 칸 0~1 밖", not bad_fr, str(bad_fr) if bad_fr else 0)
    cnt = [c for c in feats if c.endswith("_count")]
    neg_c = {c: int((t[c] < 0).sum()) for c in cnt if (t[c] < 0).any()}
    chk("E 값 범위", "개수 칸 음수", not neg_c, str(neg_c) if neg_c else 0)

    # F. 빈 값 (scope_any 행)
    miss = sc[feats].isna().mean().sort_values(ascending=False)
    hi_miss = miss[miss > 0.5]
    chk("F 빈 값", "scope_any에서 빈 값 50% 넘는 feature", hi_miss.empty,
        ", ".join(f"{c} {p:.0%}" for c, p in hi_miss.items()) or 0, "XGBoost는 빈 값을 처리하지만 해석 때 주의", warn=True)
    chk("F 빈 값", "빈 값 많은 feature 상위 5개 (참고)", True, ", ".join(f"{c} {p:.1%}" for c, p in miss.head(5).items()))

    out = pd.DataFrame(res)
    out.to_csv(G / "training/gold_check.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 90)
    print(out[["area", "check", "result", "value"]].to_string(index=False))
    print("\n결과:", out["result"].value_counts().to_dict(), "→ data/gold/training/gold_check.csv")


if __name__ == "__main__":
    main()
