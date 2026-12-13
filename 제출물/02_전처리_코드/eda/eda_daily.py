"""
EDA: 일자 × 행정동 자료 (snow_dataset_daily.parquet) 한 번에 훑어보기

    python src/eda/eda_daily.py

입력: data/daily/2조_ 폭설 피해 정답표/snow_dataset_daily.parquet  (없으면 data/daily/snow_dataset_daily.parquet)
출력: eda/daily/ 아래 표(csv)와 그림(png), 요약.txt

  01_결측_범위.csv        칸마다 결측 비율, 최솟값·중앙값·99%·최댓값
  02_월별_라벨.csv/png    월마다 피해 Flag 날 수, 피해 여부 1 개수, 피해 금액
  03_시도별_라벨.csv      시도마다 피해 여부 1 개수, 행정동 수, 피해 금액
  04_피해날_눈.csv        피해 여부 1인 날 / Flag만 1인 날(같은 재난 뒤 기록) / 겨울 전체 날에
                          그날·지난 3일·지난 7일 눈이 있었는지 → 피해 기록일이 눈 온 날보다 늦는지 확인
  05_구간별_피해율.csv/png 변수 값 구간마다 피해 여부 1 비율 (겨울 11~3월)
  06_입력_상관.csv        입력 변수끼리 순위 상관 (겨울 11~3월)
  07_피해_출처.csv        사유시설 / 고속도로 / 둘 다
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SRC = [Path("data/daily/2조_ 폭설 피해 정답표/snow_dataset_daily.parquet"), Path("data/daily/snow_dataset_daily.parquet")]
OUT = Path("eda/daily")
INPUTS = ["temperature", "pressure", "humidity", "precipitation", "snow_depth_max", "new_snow_day",
          "new_snow_3h_sum", "new_snow_24h", "wind_speed", "wind_gust_max", "road_temperature", "road_snow_ice_hours"]
SNOW = ["snow_depth_max", "new_snow_day", "new_snow_3h_sum", "new_snow_24h"]
SNOW_BINS = [-0.001, 0, 1, 5, 10, 20, np.inf]
SNOW_LABELS = ["0", "0~1", "1~5", "5~10", "10~20", "20 이상"]
WINTER = [11, 12, 1, 2, 3]
# 0이 대부분인 변수는 5등분하면 0이 여러 구간에 나뉘어 들어가서 구간을 직접 정함
FIXED_BINS = {"precipitation": ([-0.001, 0, 1, 5, 10, 30, np.inf], ["0", "0~1", "1~5", "5~10", "10~30", "30 이상"]),
              "road_snow_ice_hours": ([-0.001, 0, 3, 8, 16, 24], ["0", "1~3", "4~8", "9~16", "17~24"])}
SIDO = {"11": "서울", "21": "부산", "22": "대구", "23": "인천", "24": "광주", "25": "대전", "26": "울산", "29": "세종",
        "31": "경기", "32": "강원", "33": "충북", "34": "충남", "35": "전북", "36": "전남", "37": "경북", "38": "경남", "39": "제주"}


def set_font():
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for f in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Serif CJK SC"]:
        if f in have:
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False


def load():
    for p in SRC:
        if p.exists():
            print("읽는 중:", p)
            t = pd.read_parquet(p)
            t["date"] = pd.to_datetime(t["date"])
            t["dong_code"] = t["dong_code"].astype(str)
            return t
    raise FileNotFoundError(SRC)


def main():
    set_font()
    OUT.mkdir(parents=True, exist_ok=True)
    t = load()
    t["ym"] = t["date"].dt.strftime("%Y-%m")
    t["month"] = t["date"].dt.month
    t["sido"] = t["dong_code"].str[:2].map(SIDO).fillna(t["dong_code"].str[:2])
    lines = []

    # 01 결측·범위
    rows = []
    for c in INPUTS + ["casualties", "damage_amount", "damage_flag", "damage_occurrence"]:
        s = t[c]
        rows.append({"칸": c, "결측%": round(s.isna().mean() * 100, 3), "0인 비율%": round((s == 0).mean() * 100, 1),
                     "최솟값": s.min(), "중앙값": s.median(), "99%": s.quantile(0.99), "최댓값": s.max()})
    pd.DataFrame(rows).round(2).to_csv(OUT / "01_결측_범위.csv", index=False, encoding="utf-8-sig")
    lines += [f"행 {len(t):,}, 행정동 {t['dong_code'].nunique():,}, 날짜 {t['date'].nunique()}, "
              f"일자×행정동 중복 {int(t.duplicated(['dong_code', 'date']).sum())}",
              f"피해 Flag 1: {int(t['damage_flag'].sum()):,}, 피해 여부 1: {int(t['damage_occurrence'].sum()):,} "
              f"({t['damage_occurrence'].mean() * 100:.3f}%)"]

    # 02 월별
    m = t.groupby("ym").agg(피해flag=("damage_flag", "sum"), 피해여부=("damage_occurrence", "sum"),
                            피해금액_억=("damage_amount", lambda s: s.sum() / 1e8),
                            사상자=("casualties", "sum")).round(2)
    m.to_csv(OUT / "02_월별_라벨.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(m.index, m["피해flag"], color="#c9d3e3", label="피해 Flag 1 (기록된 모든 날)")
    ax.bar(m.index, m["피해여부"], color="#2f5d9c", label="피해 여부 1 (재난별 첫 기록일)")
    ax.set_title("월별 피해 라벨 수 (행정동 × 일)")
    ax.tick_params(axis="x", rotation=60)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "02_월별_라벨.png", dpi=150)
    plt.close(fig)
    win = t["month"].isin(WINTER)
    lines.append(f"피해 여부 1 중 겨울(11~3월): {t.loc[win, 'damage_occurrence'].sum() / t['damage_occurrence'].sum() * 100:.1f}%")

    # 03 시도별
    s = t.groupby("sido").agg(행정동=("dong_code", "nunique"), 피해여부=("damage_occurrence", "sum"),
                              피해flag=("damage_flag", "sum"),
                              피해금액_억=("damage_amount", lambda x: x.sum() / 1e8)).round(2)
    s.sort_values("피해여부", ascending=False).to_csv(OUT / "03_시도별_라벨.csv", encoding="utf-8-sig")

    # 04 피해날과 눈: 그날·지난 3일·지난 7일(그날 포함) 신적설이 있었는지
    t = t.sort_values(["dong_code", "date"])
    g = t.groupby("dong_code")["new_snow_day"]
    snow_prev = {0: t["new_snow_day"]}
    for k in range(1, 8):
        snow_prev[k] = g.shift(k)
    t["snow_today"] = t["new_snow_day"] > 0
    t["snow_3d"] = pd.concat([snow_prev[k] for k in range(0, 3)], axis=1).max(axis=1) > 0
    t["snow_7d"] = pd.concat([snow_prev[k] for k in range(0, 7)], axis=1).max(axis=1) > 0
    t["depth_today"] = t["snow_depth_max"] > 0
    groups = {"피해 여부 1 (재난별 첫 기록일)": t["damage_occurrence"] == 1,
              "Flag만 1 (같은 재난 뒤 기록)": (t["damage_flag"] == 1) & (t["damage_occurrence"] == 0),
              "겨울(11~3월) 전체 날": win}
    rows = []
    for name, mask in groups.items():
        x = t[mask]
        rows.append({"구분": name, "행 수": len(x),
                     "그날 쌓인 눈 있음%": round(x["depth_today"].mean() * 100, 1),
                     "그날 신적설 있음%": round(x["snow_today"].mean() * 100, 1),
                     "지난 3일 신적설 있음%": round(x["snow_3d"].mean() * 100, 1),
                     "지난 7일 신적설 있음%": round(x["snow_7d"].mean() * 100, 1)})
    d4 = pd.DataFrame(rows)
    d4.to_csv(OUT / "04_피해날_눈.csv", index=False, encoding="utf-8-sig")
    lines.append("피해날과 눈 (그날 / 지난 3일 / 지난 7일 신적설 있음 %):")
    for r in rows:
        lines.append(f"  {r['구분']}: {r['그날 신적설 있음%']} / {r['지난 3일 신적설 있음%']} / {r['지난 7일 신적설 있음%']}")

    # 05 구간별 피해율 (겨울)
    w = t[win]
    rows = []
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for ax, c in zip(axes.ravel(), INPUTS):
        x = w[[c, "damage_occurrence"]].dropna()
        if c in SNOW:
            b = pd.cut(x[c], SNOW_BINS, labels=SNOW_LABELS)
        elif c in FIXED_BINS:
            b = pd.cut(x[c], FIXED_BINS[c][0], labels=FIXED_BINS[c][1])
        else:
            b = pd.qcut(x[c].rank(method="first"), 5, labels=["하위 20%", "2", "3", "4", "상위 20%"])
        r = x.groupby(b, observed=False)["damage_occurrence"].agg(["size", "sum", "mean"])
        r["mean"] = r["mean"] * 100
        for lab, rr in r.iterrows():
            lo = x.loc[b == lab, c]
            rows.append({"변수": c, "구간": lab, "값 범위": f"{lo.min():.1f} ~ {lo.max():.1f}" if len(lo) else "",
                         "행 수": int(rr["size"]), "피해 여부 1": int(rr["sum"]), "피해율%": round(rr["mean"], 3)})
        ax.bar(r.index.astype(str), r["mean"], color="#2f5d9c")
        ax.set_title(c)
        ax.set_ylabel("피해율 (%)")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    fig.suptitle("겨울(11~3월) 변수 구간별 피해 여부 1 비율")
    fig.tight_layout()
    fig.savefig(OUT / "05_구간별_피해율.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / "05_구간별_피해율.csv", index=False, encoding="utf-8-sig")

    # 06 입력 상관 (순위 상관, 겨울)
    w[INPUTS].rank().corr().round(2).to_csv(OUT / "06_입력_상관.csv", encoding="utf-8-sig")

    # 07 피해 출처
    t.loc[t["damage_flag"] == 1].groupby("damage_source").agg(
        피해flag=("damage_flag", "sum"), 피해여부=("damage_occurrence", "sum"), 사상자=("casualties", "sum")
    ).to_csv(OUT / "07_피해_출처.csv", encoding="utf-8-sig")

    (OUT / "요약.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    print("\n".join(lines))
    print(f"\n→ {OUT}/")


if __name__ == "__main__":
    main()
