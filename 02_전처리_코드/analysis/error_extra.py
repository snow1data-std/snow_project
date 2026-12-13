"""
오답 분석 추가: (1) 잘못 울린 경우(오탐) (2) 다른 모델이 놓친 "설명 안 됨" 피해를 CNN과 같은 규칙으로 판정

    python src/analysis/error_extra.py      (parquet를 읽으므로 pyarrow가 있는 환경에서, eyeball_judge.py 다음에)

입력: modeling/exp_protocols/outputs/snow_all_pooled_01/tabular/predictions.parquet  (입력 4개 pooled, 모델 4개 확률)
      data/daily/2조_ 폭설 피해 정답표/snow_dataset_daily.parquet                     (하루 기상)
      data/daily/label_check/정답확인_결합.csv                                        (팀 판정)
      analysis/error/07_육안확인_대상.csv                                              (CNN 육안 판단, 팀장 확인 포함)
출력: analysis/error/
  14_오탐_모델별.csv      모델마다 1로 예측한 수, 오탐 수, 정밀도, 오탐을 눈 조건으로 나눈 수
                          Flag만 1: 같은 재난의 뒤 기록 (피해는 있었지만 첫 기록일이 아니라 정답 0)
                          눈 있음: 전날까지 7일 최대 신적설 1cm 이상 또는 전날 적설심 1cm 이상 (모델이 볼 수 있는 눈)
                          눈 없음: 그 밖 (모델 입력에 눈이 없는데 1로 예측)
  15_오탐_월별.csv        모델 × 월: 행 수, 1로 예측한 비율, 오탐 수, 오탐 중 눈 없음 비율, 눈 없던 날 확률 중앙값
  16_다른모델_설명안됨_판정.csv  로지스틱·랜덤포레스트·XGBoost가 놓친 "설명 안 됨" 피해 한 행씩 규칙 판정
                                 (eyeball_judge.py와 같은 규칙, 확률은 그 모델 것). CNN은 07의 육안 판단을 그대로 씀
  17_다른모델_설명안됨_집계.csv  모델 × 판단 유형 개수
  오탐_요약.txt
0.5 기준 (조교님 설정 그대로), 평가 구간 2025년
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eyeball_judge import _judge  # noqa: E402  같은 판정 규칙

ERR = Path("analysis/error")
PRED = Path("modeling/exp_protocols/outputs/snow_all_pooled_01/tabular/predictions.parquet")
DATA = Path("data/daily/2조_ 폭설 피해 정답표/snow_dataset_daily.parquet")
CHECK = Path("data/daily/label_check/정답확인_결합.csv")
MODELS = ["cnn", "logistic", "forest", "xgboost"]
NAME = {"cnn": "CNN", "logistic": "로지스틱", "forest": "랜덤포레스트", "xgboost": "XGBoost"}
TH = 0.5
lines = []


def say(s=""):
    print(s)
    lines.append(str(s))


def day10(s):
    return pd.to_datetime(s.astype(str).str[:10])


def load():
    pred = pd.read_parquet(PRED, columns=["date", "dong_code", "model_name", "y_probability", "y_true", "damage_flag"])
    pred = pred[pred["model_name"].isin(MODELS)].copy()
    pred["dong_code"] = pred["dong_code"].astype(str)
    pred["date"] = day10(pred["date"])
    day = pd.read_parquet(DATA, columns=["date", "dong_code", "temperature", "snow_depth_max", "new_snow_day"])
    day["dong_code"] = day["dong_code"].astype(str)
    day["date"] = day10(day["date"])
    day = day[day["date"] >= pred["date"].min() - pd.Timedelta(days=10)]
    day = day.sort_values(["dong_code", "date"]).reset_index(drop=True)
    g = day.groupby("dong_code")
    # 모델이 볼 수 있는 눈: 전날 적설심, 전날까지 7일 최대 신적설 (빈 값은 0으로 봄)
    day["depth_d1"] = g["snow_depth_max"].shift(1)
    day["snow_win"] = g["new_snow_day"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).max())
    day[["depth_d1", "snow_win"]] = day[["depth_d1", "snow_win"]].fillna(0)
    return pred, day


def false_positives(pred, day):
    p = pred.merge(day[["date", "dong_code", "depth_d1", "snow_win"]], on=["date", "dong_code"], how="left")
    p[["depth_d1", "snow_win"]] = p[["depth_d1", "snow_win"]].fillna(0)
    p["yhat"] = p["y_probability"] >= TH
    p["snowy"] = (p["snow_win"] >= 1) | (p["depth_d1"] >= 1)
    p["flag_only"] = (p["damage_flag"] == 1) & (p["y_true"] == 0)
    p["month"] = p["date"].dt.month
    fp = p[p["yhat"] & (p["y_true"] == 0)]
    rows = []
    for m in MODELS:
        a, f = p[p["model_name"] == m], fp[fp["model_name"] == m]
        n1, tp = int(a["yhat"].sum()), int((a["yhat"] & (a["y_true"] == 1)).sum())
        rows.append({"모델": NAME[m], "평가 행": len(a), "1로 예측": n1, "1로 예측 비율%": round(n1 / len(a) * 100, 1),
                     "맞힌 피해": tp, "오탐": len(f), "정밀도%": round(tp / n1 * 100, 3) if n1 else None,
                     "오탐 중 Flag만 1": int(f["flag_only"].sum()),
                     "오탐 중 눈 있음": int((~f["flag_only"] & f["snowy"]).sum()),
                     "오탐 중 눈 없음": int((~f["flag_only"] & ~f["snowy"]).sum()),
                     "눈 없음 비율%": round((~f["flag_only"] & ~f["snowy"]).mean() * 100, 1)})
    t = pd.DataFrame(rows)
    t.to_csv(ERR / "14_오탐_모델별.csv", index=False, encoding="utf-8-sig")
    say("[오탐 (피해 없는데 1로 예측), 0.5 기준, pooled 입력 4개]")
    say(t.to_string(index=False))
    say()
    mrows = []
    for (m, mo), a in p.groupby(["model_name", "month"]):
        f = a[a["yhat"] & (a["y_true"] == 0)]
        dry = a[~a["snowy"]]
        mrows.append({"모델": NAME[m], "월": mo, "평가 행": len(a), "1로 예측 비율%": round(a["yhat"].mean() * 100, 1),
                      "피해 여부 1": int(a["y_true"].sum()), "오탐": len(f),
                      "오탐 중 눈 없음%": round((~f["snowy"]).mean() * 100, 1) if len(f) else None,
                      "눈 없던 날 확률 중앙값": round(dry["y_probability"].median(), 3) if len(dry) else None})
    mt = pd.DataFrame(mrows)
    mt.to_csv(ERR / "15_오탐_월별.csv", index=False, encoding="utf-8-sig")
    say("[월별 1로 예측한 비율 %]")
    say(mt.pivot(index="월", columns="모델", values="1로 예측 비율%")[[NAME[m] for m in MODELS]].to_string())
    say("[월별 눈 없던 날 확률 중앙값]")
    say(mt.pivot(index="월", columns="모델", values="눈 없던 날 확률 중앙값")[[NAME[m] for m in MODELS]].to_string())
    say("[월별 오탐 중 눈 없음 %]")
    say(mt.pivot(index="월", columns="모델", values="오탐 중 눈 없음%")[[NAME[m] for m in MODELS]].to_string())
    say()


def other_models(pred, day):
    chk = pd.read_csv(CHECK, encoding="utf-8-sig", skiprows=1, dtype=str, keep_default_na=False)
    pos = chk[(chk["damage_occurrence"] == "1") & chk["date"].str.startswith("2025")].copy()
    pos = pos[pos["check_result"].isin(["확인됨", "확인됨-늦은 등록"])]
    pos = pos[pd.to_numeric(pos["snow_prev7_cm"], errors="coerce").fillna(0) >= 1]  # 06의 B 유형 = 설명 안 됨
    pos["d"] = pd.to_datetime(pos["date"])
    w = day.set_index(["dong_code", "date"])
    out = []
    for m in ["logistic", "forest", "xgboost"]:
        pm = pred[pred["model_name"] == m].set_index(["dong_code", "date"])["y_probability"]
        for _, r in pos.iterrows():
            k = (r["dong_code"], r["d"])
            if k not in pm.index or pm[k] >= TH:
                continue  # 그 모델이 맞힘
            dates = pd.date_range(r["d"] - pd.Timedelta(days=7), r["d"])
            win = w.reindex([(r["dong_code"], x) for x in dates])
            prob = pm.reindex([(r["dong_code"], x) for x in dates]).to_numpy()
            before = win.iloc[:-1].assign(p=prob[:-1])
            dry = before[(before["snow_depth_max"].fillna(0) < 1) & (before["new_snow_day"].fillna(0) < 0.3)]["p"].dropna()
            base = dry.median() if len(dry) else before["p"].min()
            x = pd.Series({"check_result": r["check_result"], "reg_gap_days": r["reg_gap_days"],
                           "warn_position": r["warn_position"],
                           "snow_win": before["new_snow_day"].max(), "depth_d1": win.iloc[-2]["snow_depth_max"],
                           "snow_d": win.iloc[-1]["new_snow_day"], "temp_d1": win.iloc[-2]["temperature"],
                           "p_d": prob[-1], "p_base": base})
            x[["snow_win", "depth_d1", "snow_d"]] = x[["snow_win", "depth_d1", "snow_d"]].astype(float).fillna(0)
            x["resp"] = x["p_d"] - x["p_base"]
            j, memo, kind = _judge(x)
            out.append({"모델": NAME[m], "판단": j, "판단_유형": kind, "메모": memo, "date": r["date"], "sido": r["sido"],
                        "dong_name": r["dong_name"], "disaster_id": r["disaster_id"], "확률": round(prob[-1], 4)})
    o = pd.DataFrame(out)
    e = pd.read_csv(ERR / "07_육안확인_대상.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    cnn = e.assign(모델="CNN", 판단=e["육안_판단"], 메모=e["육안_메모"])[
        ["모델", "판단", "판단_유형", "메모", "date", "sido", "dong_name", "disaster_id"]]
    o = pd.concat([cnn, o], ignore_index=True)
    o.to_csv(ERR / "16_다른모델_설명안됨_판정.csv", index=False, encoding="utf-8-sig")
    agg = pd.crosstab(o["판단_유형"], o["모델"]).reindex(columns=[NAME[m] for m in MODELS], fill_value=0)
    agg.loc["합계"] = agg.sum()
    agg.to_csv(ERR / "17_다른모델_설명안됨_집계.csv", encoding="utf-8-sig")
    say("[설명 안 됨(전날까지 눈 있었는데 놓침) 판정, 모델별. CNN은 육안 판단, 나머지는 같은 규칙]")
    say(agg.to_string())


def main():
    pred, day = load()
    false_positives(pred, day)
    other_models(pred, day)
    (ERR / "오탐_요약.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
