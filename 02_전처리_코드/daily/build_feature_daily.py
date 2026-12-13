"""
일자 단위 기상 입력 + 피해 라벨 결합 (행정동 × 일자)  - 12/1 조교님 메일 기준

    python src/daily/build_feature_daily.py      (build_label_daily.py 다음에, parquet 읽으므로 .venv에서)

입력: data/silver/weather/{TA,HM,PS,WD,RN}/dong/<변수>_YYYYMM.parquet   (행정동 × 1시간)
      data/silver/snow/{tot,day,3hr,24h}/dong/<변수>_YYYYMM.parquet
      data/silver/road/road_obs/dong/road_obs_YYYYMM.parquet              (노면, 가장 가까운 도로기상관측소)
      data/daily/labels/label_daily.csv
출력: data/daily/features_daily.parquet   (기상 입력 + 점검용 관측 시간 수)
      data/daily/snow_dataset_daily.parquet    (전달용, 3,559 × 731일 = 2,601,629행)
      data/daily/snow_dataset_daily_sample.csv (피해 있는 행 포함 확인용)
      data/daily/validation.csv           (행 수·중복·변수별 결측 비율·범위)

결합 기준 (조교님 메일 1번, 2-1)
  - 전체 기상 자료(일자 × 행정동 전부)를 기준으로 피해 라벨을 붙임 → 피해가 없는 날도 모두 행이 있음
  - 날짜 YYYY-MM-DD, 일자 × 행정동 한 행 (중복 0)
  - 관측이 없는 값은 0으로 채우지 않고 결측(NA), 실제 0은 0
  - 시간 단위 원본은 Silver에 그대로 보존

집계 기준 (조교님 메일 2-5)
  - 기온·기압·습도: 일평균 (0시 ~ 23시)
  - 강우량: 일 누적 (1시간 강수 합, 관측 정의대로 01시 ~ 24시)
  - 적설심(쌓인 눈): 일 최대 (0시 ~ 23시)
  - 신적설: 일 누적, 관측 정의대로
      일신적설(day)   : 그날 0시부터 쌓아 가는 값 → 01시 ~ 24시 중 최대 = 그날 신적설
      3시간 신적설(3hr): 3·6·9·12·15·18·21·24시 값의 합 (겹치지 않는 3시간 8개)
      24시간 신적설(24h): 24시 값 (그날 0시 ~ 24시 하루 동안 쌓인 눈)
  - 풍속: 일평균, 순간 최대풍속: 일 최대
  - 노면 온도: 일평균, 노면 눈·얼음(코드 3 Snow, 4 Ice, 15 Snow/ice): 그 상태였던 시간 수
  - 24시 값 = 다음 날 0시 관측. 2025-12-31의 24시 값은 자료 밖이라 그날 누적 값은 23시까지
  - 하루 내내 관측이 없으면 결측 (합계도 결측)
"""
from pathlib import Path

import pandas as pd

S = Path("data/silver")
D = Path("data/daily")
START, END = "2024-01-01", "2025-12-31"
KEY = ["dong_code", "date"]
SNOW_ICE_CODES = [3, 4, 15]
WRITE_CSV = False   # True면 snow_dataset_daily.csv 전체도 씀 (수백 MB)

# (파일 위치, 파일 이름 앞부분, Silver 칸, 새 칸, 방법, 하루 기준)
#   하루 기준 "00-23": 그날 0시 ~ 23시 관측 / "01-24": 그날 1시 ~ 다음 날 0시 관측 (누적량 관측 정의)
SOURCES = [
    (S / "weather/TA/dong", "TA", "TA_AVG", "temperature", "mean", "00-23"),
    (S / "weather/PS/dong", "PS", "sea_level_pressure_hpa", "pressure", "mean", "00-23"),
    (S / "weather/HM/dong", "HM", "HM_AVG", "humidity", "mean", "00-23"),
    (S / "weather/RN/dong", "RN", "precipitation_1h_mm", "precipitation", "sum", "01-24"),
    (S / "snow/tot/dong", "tot", "snow_depth_cm", "snow_depth_max", "max", "00-23"),
    (S / "snow/day/dong", "day", "new_snow_day_cm", "new_snow_day", "max", "01-24"),
    (S / "snow/3hr/dong", "3hr", "new_snow_3h_cm", "new_snow_3h_sum", "sum_every3h", "01-24"),
    (S / "snow/24h/dong", "24h", "new_snow_24h_cm", "new_snow_24h", "at24", "01-24"),
    (S / "weather/WD/dong", "WD", "WS1_AVG", "wind_speed", "mean", "00-23"),
    (S / "weather/WD/dong", "WD", "wind_gust_max_ms", "wind_gust_max", "max", "00-23"),
    (S / "road/road_obs/dong", "road_obs", "road_surface_temperature_c", "road_temperature", "mean", "00-23"),
    (S / "road/road_obs/dong", "road_obs", "road_surface_state", "road_snow_ice_hours", "snow_ice_hours", "00-23"),
]
DELIVER = ["date", "dong_name", "dong_code", "temperature", "pressure", "humidity",
           "precipitation", "snow_depth_max", "new_snow_day", "new_snow_3h_sum", "new_snow_24h",
           "wind_speed", "wind_gust_max", "road_temperature", "road_snow_ice_hours",
           "casualties", "damage_amount", "damage_flag", "damage_occurrence", "disaster_id", "damage_source"]


def to_time(s):
    s = s.astype(str)
    if s.str.fullmatch(r"\d{12}").all():
        return pd.to_datetime(s, format="%Y%m%d%H%M")
    return pd.to_datetime(s)


def months_for(day_rule):
    ms = list(pd.period_range(START, END, freq="M").strftime("%Y%m"))
    return ms + (["202601"] if day_rule == "01-24" else [])   # 2025-12-31 24시 = 2026-01-01 0시 (파일 없으면 건너뜀)


def daily(folder, prefix, col, new, how, day_rule):
    parts, missing = [], []
    for ym in months_for(day_rule):
        f = folder / f"{prefix}_{ym}.parquet"
        if not f.exists():
            missing.append(f.name)
            continue
        d = pd.read_parquet(f, columns=["admin_dong_code", "observed_at", col])
        d = d.rename(columns={"admin_dong_code": "dong_code"})
        d["dong_code"] = d["dong_code"].astype(str)
        t = to_time(d["observed_at"])
        d["date"] = (t - pd.Timedelta(hours=1)).dt.normalize() if day_rule == "01-24" else t.dt.normalize()
        d["hour"] = t.dt.hour
        if how == "sum_every3h":
            d = d[d["hour"] % 3 == 0]
        elif how == "at24":
            d = d[d["hour"] == 0]
        g = d.groupby(KEY)[col]
        n = g.count()
        if how == "mean":
            v = g.mean()
        elif how == "max":
            v = g.max()
        elif how in ("sum", "sum_every3h"):
            v = g.sum(min_count=1)
        elif how == "at24":
            v = g.first()
        elif how == "snow_ice_hours":
            v = d[col].isin(SNOW_ICE_CODES).groupby([d[k] for k in KEY]).sum().where(n > 0)
        parts.append(pd.DataFrame({new: v, new + "_obs_hours": n}).reset_index())
    if missing:
        print(f"  {prefix} 파일 없음: {missing}")
    x = pd.concat(parts, ignore_index=True)
    # 달 경계(01-24)로 같은 날이 두 파일에 나뉜 경우 다시 합침
    if day_rule == "01-24" and x.duplicated(KEY).any():
        agg = {"sum": "sum", "sum_every3h": "sum", "max": "max", "at24": "first"}[how]
        x = x.groupby(KEY).agg({new: agg if agg != "sum" else (lambda s: s.sum(min_count=1)),
                                new + "_obs_hours": "sum"}).reset_index()
    x = x[(x["date"] >= START) & (x["date"] <= END)]
    return x


def main():
    feat = None
    for folder, prefix, col, new, how, rule in SOURCES:
        print("읽는 중:", prefix, col, "→", new)
        x = daily(folder, prefix, col, new, how, rule)
        feat = x if feat is None else feat.merge(x, on=KEY, how="outer")
    D.mkdir(parents=True, exist_ok=True)

    lab = pd.read_csv(D / "labels/label_daily.csv", encoding="utf-8-sig",
                      dtype={"dong_code": str, "disaster_id": str, "damage_source": str, "first_of_disaster": str})
    lab["date"] = pd.to_datetime(lab["date"])
    t = lab.merge(feat, on=KEY, how="left")      # 일자 × 행정동 전체(기상 기준)에 붙임
    t["date"] = t["date"].dt.strftime("%Y-%m-%d")
    t["disaster_id"] = t["disaster_id"].fillna("")
    t["damage_source"] = t["damage_source"].fillna("")

    f2 = t[KEY + [c for c in feat.columns if c not in KEY]]
    f2.to_parquet(D / "features_daily.parquet", index=False)
    d = t[DELIVER]
    d.to_parquet(D / "snow_dataset_daily.parquet", index=False)
    pd.concat([d.head(200), d[d["damage_flag"] == 1].head(300)]).to_csv(
        D / "snow_dataset_daily_sample.csv", index=False, encoding="utf-8-sig")
    if WRITE_CSV:
        d.to_csv(D / "snow_dataset_daily.csv", index=False, encoding="utf-8-sig")

    rows = [{"item": "rows", "value": len(d)}, {"item": "key_dup", "value": int(d.duplicated(KEY).sum())},
            {"item": "dates", "value": d["date"].nunique()}, {"item": "dongs", "value": d["dong_code"].nunique()},
            {"item": "damage_flag_1", "value": int(d["damage_flag"].sum())},
            {"item": "damage_occurrence_1", "value": int(d["damage_occurrence"].sum())}]
    for _, _, _, new, _, _ in SOURCES:
        s = d[new]
        rows.append({"item": f"{new} 결측 %", "value": round(s.isna().mean() * 100, 3)})
        rows.append({"item": f"{new} 범위", "value": f"{s.min():.2f} ~ {s.max():.2f}"})
    v = pd.DataFrame(rows)
    v.to_csv(D / "validation.csv", index=False, encoding="utf-8-sig")
    print(v.to_string(index=False))
    print(f"\n→ {D}/snow_dataset_daily.parquet")


if __name__ == "__main__":
    main()
