# 5조 결합 표(join_hourly) 확인: 행 수, 키, 시각, 미래 정보, 값 범위
# 실행: python src/gold/check_5jo_join.py
import glob, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "_incoming", "5jo", "join_hourly")
OUT = os.path.join(ROOT, "data", "gold", "reference", "5jo_join_check.csv")
DONGS = set(pd.read_csv(os.path.join(ROOT, "_share", "to_5jo", "admin_dong_list.csv"),
                        dtype=str, encoding="utf-8-sig")["admin_dong_code"])


def _dt(x, **kw):
    try:
        return pd.to_datetime(x, errors="coerce", format="mixed", **kw)
    except (TypeError, ValueError):
        return pd.to_datetime(x, errors="coerce", **kw)


def to_kst(s):
    """문자열 시각 -> KST 시각(시간대 없음). 같은 값이 많아 고유값만 변환."""
    s = s.astype("string")
    u = pd.Series(s.dropna().unique())
    if len(u) == 0:
        return pd.Series(pd.NaT, index=s.index)
    has_tz = u.str.contains(r"(?:Z|[+-]\d\d:?\d\d)$", regex=True)
    p = pd.Series(pd.NaT, index=u.index, dtype="datetime64[ns]")
    if (~has_tz).any():
        p[~has_tz] = _dt(u[~has_tz])
    if has_tz.any():
        p[has_tz] = _dt(u[has_tz], utc=True).dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
    return s.map(dict(zip(u, p)))


rows = []
for f in sorted(glob.glob(os.path.join(SRC, "*.parquet"))):
    ym = os.path.basename(f)[-14:-8]
    d = pd.read_parquet(f)
    start = pd.Timestamp(f"{ym[:4]}-{ym[4:]}-01")
    hours = pd.date_range(start, start + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23), freq="h")
    t = to_kst(d["forecast_reference_time"])
    pa = to_kst(d["product_available_at"])
    obs = to_kst(d["satellite_observation_time"])
    ca = to_kst(d["color_available_at"])
    st = d["image_match_status"].astype(str)
    has = d["snow_fraction"].notna()
    age_calc = (t - obs).dt.total_seconds() / 3600
    r = {
        "month": ym,
        "rows": len(d),
        "rows_expected": len(DONGS) * len(hours),
        "dup_keys": int(d.duplicated(["admin_dong_code", "forecast_reference_time"]).sum()),
        "dong_missing": len(DONGS - set(d["admin_dong_code"])),
        "dong_extra": len(set(d["admin_dong_code"]) - DONGS),
        "time_bad": int(t.isna().sum()),
        "time_missing": len(set(hours) - set(t.dropna())),
        "time_not_on_hour": int((t.dropna().dt.minute != 0).sum()),
        "available_after_t": int((pa > t).sum()),
        "color_available_after_t": int((ca > t).sum()),
        "obs_after_available": int((obs > pa).sum()),
        "status_counts": "; ".join(f"{k}:{v}" for k, v in st.value_counts().items()),
        "snow_fraction_filled": int(has.sum()),
        "snow_fraction_null": int((~has).sum()),
        "filled_but_no_available_at": int((has & pa.isna()).sum()),
        "fraction_out_of_0_1": int(sum(((d[c] < 0) | (d[c] > 1)).sum()
                                       for c in ["snow_fraction", "valid_fraction", "cloud_fraction"])),
        "valid_fraction_lt_0_5_filled": int((has & (d["valid_fraction"] < 0.5)).sum()),
        "image_age_min": d["image_age_hours"].min(),
        "image_age_max": d["image_age_hours"].max(),
        "image_age_gt_168": int((d["image_age_hours"] > 168).sum()),
        "image_age_vs_calc_maxdiff": (d["image_age_hours"] - age_calc).abs().max(),
    }
    rows.append(r)
    print(ym, r["rows"], r["rows_expected"], "dup", r["dup_keys"],
          "future", r["available_after_t"], "filled", r["snow_fraction_filled"])

res = pd.DataFrame(rows)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
res.to_csv(OUT, index=False, encoding="utf-8-sig")

print("\n=== 합계 ===")
print("행 수", res["rows"].sum(), "/ 기대", res["rows_expected"].sum())
for c in ["dup_keys", "dong_missing", "dong_extra", "time_bad", "time_missing", "time_not_on_hour",
          "available_after_t", "color_available_after_t", "obs_after_available",
          "filled_but_no_available_at", "fraction_out_of_0_1", "valid_fraction_lt_0_5_filled",
          "image_age_gt_168"]:
    print(c, int(res[c].sum()))
print("값 있는 칸 비율", round(res["snow_fraction_filled"].sum() / res["rows"].sum() * 100, 1), "%")
print("image_age 최소/최대", res["image_age_min"].min(), res["image_age_max"].max())
print("image_age와 (t - 촬영시각) 차이 최대", res["image_age_vs_calc_maxdiff"].max())

print("\n=== 2024-11 값 있는 줄 예시 ===")
d = pd.read_parquet(os.path.join(SRC, "viirs_kr_join_hourly_202411.parquet"))
print(d[d["snow_fraction"].notna()].head(3).T)
print("\n저장:", OUT)
