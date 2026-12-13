"""
EDA 시작 코드: 학습 표에서 변수 하나를 골라 피해와의 관계를 그림 4장 + 표 1개로 봄

    python src/eda/eda_start.py --var snow_depth_max_cm --name 정하은
    python src/eda/eda_start.py --var temp_min_c --name 오인우 --scope scope_any

  --var   : 볼 변수 이름 (학습 표 칸 이름, 아래 VARS 참고)
  --name  : 그림을 저장할 폴더 이름 (본인 이름)
  --scope : 공간 범위 (all, scope_warning, scope_snow, scope_any). 기본 scope_any

입력: data/gold/training/training_event_dong.parquet (없으면 .csv)
출력: eda/<이름>/<변수>_1_분포.png, _2_구간별피해비율.png, _3_피해금액산점도.png, _4_피해유무상자그림.png
      eda/<이름>/<변수>_요약.csv

그림 뜻
  1 분포          : 변수 값이 어떻게 퍼져 있는지 (피해 O / X 따로)
  2 구간별 피해 비율: 변수 값을 5구간으로 나눴을 때, 구간마다 피해가 난 행정동 비율
                     → 오른쪽으로 갈수록 막대가 높아지면 "값이 클수록 피해가 잘 남"
  3 산점도         : 피해가 난 행정동만, 변수 값 vs 피해 금액(로그)
  4 상자그림        : 사건마다 피해 O / X 행정동의 변수 값 비교
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

VARS = {
    "적설": ["snow_depth_max_cm", "snow_depth_mean_cm", "snow_depth_gain_cm", "new_snow_total_cm",
             "new_snow_day_max_cm", "new_snow_3h_max_cm", "new_snow_24h_max_cm"],
    "강수": ["precip_total_mm", "precip_max_1h_mm", "precip_hours"],
    "기온·습도": ["temp_mean_c", "temp_max_c", "temp_min_c", "temp_below0_hours", "humidity_mean_pct"],
    "바람·기압": ["wind_mean_ms", "wind_gust_max_ms", "sea_level_pressure_min_hpa"],
    "노면·특보": ["road_temp_min_c", "road_temp_mean_c", "road_temp_below0_hours", "warning_hours", "warning_alert_hours"],
    "위성": ["sat_snow_fraction_max", "sat_snow_fraction_mean", "sat_snow_fraction_end", "sat_cloud_fraction_mean",
             "sat_no_image_share"],
    "고정 자료": ["elevation_mean_m", "elevation_max_m", "elevation_std_m", "icing_vulnerable_count",
               "snow_vulnerable_count", "admin_centroid_latitude", "admin_centroid_longitude",
               "aws_station_elev_diff_m", "snow_station_elev_diff_m", "aws_station_distance_km"],
    "노출 (농가·축사)": ["farm_household_count", "farm_population"],
}


def set_font():
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for f in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Serif CJK SC"]:
        if f in have:
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False


def load(scope):
    p = Path("data/gold/training/training_event_dong.parquet")
    try:
        t = pd.read_parquet(p)
    except (ImportError, FileNotFoundError):  # pyarrow가 없거나 parquet 파일이 없으면 CSV
        t = pd.read_csv(p.with_suffix(".csv"), dtype={"admin_dong_code": str}, encoding="utf-8-sig")
    return t if scope == "all" else t[t[scope] == 1].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--var", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--scope", default="scope_any")
    a = ap.parse_args()
    set_font()

    t = load(a.scope)
    if a.var not in t.columns:
        print("없는 칸입니다. 쓸 수 있는 칸:")
        for k, v in VARS.items():
            print(f"  {k}: {', '.join(v)}")
        return
    out = Path("eda") / a.name
    out.mkdir(parents=True, exist_ok=True)
    x, occ = t[a.var], t["damage_occurred"] == 1
    tag = f"{a.var} ({a.scope}, {len(t):,}행)"

    # 1 분포
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.histogram_bin_edges(x.dropna(), bins=40)
    ax.hist(x[~occ].dropna(), bins=bins, alpha=0.6, density=True, label=f"피해 X ({(~occ).sum():,})")
    ax.hist(x[occ].dropna(), bins=bins, alpha=0.6, density=True, label=f"피해 O ({occ.sum():,})")
    ax.set(title=f"1. 분포: {tag}", xlabel=a.var, ylabel="비율 (밀도)")
    ax.legend()
    fig.tight_layout(); fig.savefig(out / f"{a.var}_1_분포.png", dpi=130); plt.close(fig)

    # 2 구간별 피해 비율
    q = pd.qcut(x, 5, duplicates="drop")
    r = t.groupby(q, observed=True)["damage_occurred"].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(r)), r["mean"] * 100)
    ax.set_xticks(range(len(r)), [f"{iv.left:.1f}~{iv.right:.1f}\n({n:,}행)" for iv, n in zip(r.index, r["size"])],
                  fontsize=8)
    ax.set(title=f"2. 구간별 피해 발생 비율: {a.var}", ylabel="피해 난 행정동 비율 (%)")
    fig.tight_layout(); fig.savefig(out / f"{a.var}_2_구간별피해비율.png", dpi=130); plt.close(fig)

    # 3 산점도 (피해 O만)
    d = t[occ]
    fig, ax = plt.subplots(figsize=(7, 4))
    big = d["event_id"] == "SNOW_20241126"
    ax.scatter(d.loc[~big, a.var], d.loc[~big, "damage_amount_log1p"], s=10, alpha=0.6, label="다른 사건")
    ax.scatter(d.loc[big, a.var], d.loc[big, "damage_amount_log1p"], s=10, alpha=0.6, label="2024-11 대설")
    rho = d[[a.var, "damage_amount_krw"]].corr(method="spearman").iloc[0, 1]
    ax.set(title=f"3. 피해 난 행정동: {a.var} vs 피해 금액 (순위 상관 {rho:.2f})", xlabel=a.var,
           ylabel="log(1 + 피해 금액 원)")
    ax.legend()
    fig.tight_layout(); fig.savefig(out / f"{a.var}_3_피해금액산점도.png", dpi=130); plt.close(fig)

    # 4 사건별 피해 O / X 상자그림 (피해 행정동이 5곳 이상인 사건)
    evs = [e for e, n in t.groupby("event_id")["damage_occurred"].sum().items() if n >= 5]
    fig, ax = plt.subplots(figsize=(max(7, len(evs) * 0.9), 4))
    data, pos, labels = [], [], []
    for i, e in enumerate(evs):
        g = t[t["event_id"] == e]
        data += [g.loc[g["damage_occurred"] == 0, a.var].dropna(), g.loc[g["damage_occurred"] == 1, a.var].dropna()]
        pos += [i * 3, i * 3 + 1]
        labels.append(e.replace("SNOW_", ""))
    bp = ax.boxplot(data, positions=pos, widths=0.8, showfliers=False, patch_artist=True)
    for j, b in enumerate(bp["boxes"]):
        b.set_facecolor("#9ecae1" if j % 2 == 0 else "#fdae6b")
    ax.set_xticks([i * 3 + 0.5 for i in range(len(evs))], labels, rotation=45, fontsize=8)
    ax.set(title=f"4. 사건별 {a.var}: 파랑 = 피해 X, 주황 = 피해 O", ylabel=a.var)
    fig.tight_layout(); fig.savefig(out / f"{a.var}_4_피해유무상자그림.png", dpi=130); plt.close(fig)

    # 요약 표
    s = pd.DataFrame({
        "항목": ["행 수", "빈 값 비율 %", "피해 X 중앙값", "피해 O 중앙값", "피해 O 행정동 순위 상관 (금액)",
               "가장 낮은 구간 피해 비율 %", "가장 높은 구간 피해 비율 %"],
        "값": [len(t), round(x.isna().mean() * 100, 2), round(x[~occ].median(), 3), round(x[occ].median(), 3),
              round(rho, 3), round(r["mean"].iloc[0] * 100, 2), round(r["mean"].iloc[-1] * 100, 2)],
    })
    s.to_csv(out / f"{a.var}_요약.csv", index=False, encoding="utf-8-sig")
    print(s.to_string(index=False))
    print("\n저장:", out.resolve())


if __name__ == "__main__":
    main()
