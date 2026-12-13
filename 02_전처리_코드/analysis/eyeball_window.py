"""
육안 확인용: 07_육안확인_대상.csv의 각 행(놓친 피해)마다 그 동의 7일 전 ~ 그날 기상과 CNN 확률을 펼쳐 보여 줌

    python src/analysis/eyeball_window.py      (parquet를 읽으므로 pyarrow가 있는 환경에서)

입력: analysis/error/07_육안확인_대상.csv
      data/daily/2조_ 폭설 피해 정답표/snow_dataset_daily.parquet         (하루 기상)
      modeling/exp_protocols/outputs/snow_all_pooled_01/tabular/predictions.parquet  (CNN pooled 확률, 있으면)
출력: analysis/error/
  09_육안확인_7일기상.csv   한 행 = 놓친 피해 1건 × 하루 (d-7 ~ d, 8줄씩), 칸마다 그날 값
  10_육안확인_7일기상_요약.csv  한 행 = 놓친 피해 1건, 칸마다 "d-7 → … → d" 값 줄
  10_육안확인_그림/<번호>_<자동분류>_<날짜>_<동>.png  사례마다 적설심·신적설 막대 + 기온 선, 아래에 CNN 확률 (59건 전부)

모델은 전날(d-1)까지만 봄 (horizon 1): 그림에서 d(그날)는 회색 배경으로 표시
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ERR = Path("analysis/error")
DATA = Path("data/daily/2조_ 폭설 피해 정답표/snow_dataset_daily.parquet")
PRED = Path("modeling/exp_protocols/outputs/snow_all_pooled_01/tabular/predictions.parquet")
VARS = ["temperature", "humidity", "pressure", "snow_depth_max", "new_snow_day", "road_snow_ice_hours"]
NAMES = {"temperature": "기온", "humidity": "습도", "pressure": "해면기압", "snow_depth_max": "적설심",
         "new_snow_day": "일신적설", "road_snow_ice_hours": "노면눈얼음시간", "cnn_prob": "CNN확률"}
N_FIG = None  # None: 전부


def set_font():
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for f in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
        if f in have:
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False


def main():
    cases = pd.read_csv(ERR / "07_육안확인_대상.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    cases["case"] = range(1, len(cases) + 1)
    cases["d"] = pd.to_datetime(cases["date"])
    want = set(cases["dong_code"])

    day = pd.read_parquet(DATA, columns=["date", "dong_code"] + VARS)
    day["dong_code"] = day["dong_code"].astype(str)
    day = day[day["dong_code"].isin(want)].copy()
    day["date"] = pd.to_datetime(day["date"])

    try:
        pred = pd.read_parquet(PRED, columns=["date", "dong_code", "model_name", "y_probability"])
        pred = pred[(pred["model_name"] == "cnn")].copy()
        pred["dong_code"] = pred["dong_code"].astype(str)
        pred = pred[pred["dong_code"].isin(want)]
        pred["date"] = pd.to_datetime(pred["date"].astype(str).str[:10])
        day = day.merge(pred[["date", "dong_code", "y_probability"]].rename(columns={"y_probability": "cnn_prob"}),
                        on=["date", "dong_code"], how="left")
    except Exception as e:  # 예측 파일이 없거나 칸 이름이 다르면 확률 없이 진행
        print("CNN 확률은 넣지 못함:", type(e).__name__, e)
        day["cnn_prob"] = float("nan")

    rows = []
    for _, c in cases.iterrows():
        for k in range(-7, 1):
            rows.append({"case": c["case"], "offset": k, "date": c["d"] + pd.Timedelta(days=k), "dong_code": c["dong_code"]})
    win = pd.DataFrame(rows).merge(day, on=["date", "dong_code"], how="left")
    win["day"] = win["offset"].map(lambda k: "d" if k == 0 else f"d{k}")
    info = cases[["case", "자동_분류", "date", "sido", "dong_name", "disaster_id", "cnn_확률"]].rename(
        columns={"date": "damage_date"})
    long = info.merge(win, on="case")
    long["date"] = long["date"].dt.strftime("%Y-%m-%d")
    cols = ["case", "자동_분류", "damage_date", "sido", "dong_name", "disaster_id", "day", "date"] + VARS + ["cnn_prob"]
    long[cols].rename(columns=NAMES).round(3).to_csv(ERR / "09_육안확인_7일기상.csv", index=False, encoding="utf-8-sig")

    summ = info.copy()
    for v in VARS + ["cnn_prob"]:
        piv = win.pivot(index="case", columns="offset", values=v).sort_index(axis=1)
        fmt = (lambda x: "" if pd.isna(x) else f"{x:.2f}") if v == "cnn_prob" else (lambda x: "" if pd.isna(x) else f"{x:g}")
        summ[NAMES[v] + " (d-7 → d)"] = summ["case"].map(piv.apply(lambda r: " → ".join(fmt(x) for x in r), axis=1))
    summ.to_csv(ERR / "10_육안확인_7일기상_요약.csv", index=False, encoding="utf-8-sig")

    set_font()
    fig_dir = ERR / "10_육안확인_그림"
    fig_dir.mkdir(exist_ok=True)
    for _, c in (info if N_FIG is None else info.head(N_FIG)).iterrows():
        w = win[win["case"] == c["case"]].sort_values("offset")
        labels = [("d" if k == 0 else f"d{k}") for k in w["offset"]]
        fig, (ax, axp) = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        x = range(len(w))
        ax.bar([i - 0.2 for i in x], w["snow_depth_max"], width=0.4, label="적설심 (cm)", color="#8FB1E3")
        ax.bar([i + 0.2 for i in x], w["new_snow_day"], width=0.4, label="일신적설 (cm)", color="#2457B5")
        ax.axvspan(len(w) - 1.5, len(w) - 0.5, color="#D5DEE9", alpha=0.6, label="그날 (모델 입력 아님)")
        ax.set_xticks(list(x), labels)
        ax.set_ylabel("cm")
        ax2 = ax.twinx()
        ax2.plot(list(x), w["temperature"], color="#E07A1F", marker="o", label="기온 (℃)")
        ax2.set_ylabel("℃")
        title = f"{c['case']}. {c['damage_date']} {c['sido']} {c['dong_name']} ({c['disaster_id']}) CNN {float(c['cnn_확률']):.3f}"
        ax.set_title(title, fontsize=10)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
        axp.plot(list(x), w["cnn_prob"], color="#14213D", marker="o")
        axp.axhline(0.5, color="#B4500A", linestyle="--", linewidth=1)
        axp.axvspan(len(w) - 1.5, len(w) - 0.5, color="#D5DEE9", alpha=0.6)
        axp.set_ylim(0, 1)
        axp.set_ylabel("CNN 확률")
        axp.set_xticks(list(x), labels)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{c['case']:02d}_{c['자동_분류']}_{c['damage_date']}_{c['dong_name']}.png", dpi=110)
        plt.close(fig)
    print(f"완료: 사례 {len(cases)}건, 그림 {len(cases) if N_FIG is None else min(N_FIG, len(cases))}장 → {ERR}")


if __name__ == "__main__":
    main()
