"""
발표 보강용 평가 3가지 (모델·설정은 그대로, 조교님 코드 결과 predictions.parquet만 읽음)

    python src/analysis/extra_eval.py      (parquet를 읽으므로 pyarrow가 있는 환경에서)

입력: modeling/exp_protocols/outputs/snow_all_pooled_01/tabular/predictions.parquet          (입력 4개 pooled)
      modeling/exp_protocols_ext/outputs/allweather_pooled_02/tabular/predictions.parquet    (입력 12개 pooled)
      data/daily/2조_ 폭설 피해 정답표/snow_dataset_daily.parquet  (2024년 피해 여부: 기준선 점수용)
출력: analysis/error/
  18_계절지역_기준선.csv   날씨를 쓰지 않는 점수 3개의 AUROC·AUPRC (2024년 피해 기록만으로 2025년 순위 매김)
                           달: 2024년 같은 달의 피해 비율
                           계절: 2024년 같은 날짜 ±15일의 피해 비율
                           계절 × 지역: 계절 점수 × (그 동의 2024년 피해 여부 1 개수 + 0.5)
  19_상위경보_재현율.csv   확률 상위 k%만 경보로 볼 때 맞힌 피해 비율(재현율)·정밀도, 0.5 기준과 비교 (기준선도 함께)
  20_모델차이_불확실성.csv 재난 단위로 다시 뽑기(cluster bootstrap 2,000번) 한 AUROC 95% 구간, 모델이 1등인 비율,
                           2025-6호를 뺀 AUROC
  추가평가_요약.txt
평가 구간: 2025년 1,299,035행, 피해 여부 1 = 509개 (pooled 12개 달 평가를 이어 붙인 것)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ERR = Path("analysis/error")
RUNS = {"입력4": Path("modeling/exp_protocols/outputs/snow_all_pooled_01/tabular/predictions.parquet"),
        "입력12": Path("modeling/exp_protocols_ext/outputs/allweather_pooled_02/tabular/predictions.parquet")}
DATA = Path("data/daily/2조_ 폭설 피해 정답표/snow_dataset_daily.parquet")
MODELS = ["cnn", "logistic", "forest", "xgboost"]
NAME = {"cnn": "CNN", "logistic": "로지스틱", "forest": "랜덤포레스트", "xgboost": "XGBoost"}
TOPK = [0.5, 1, 2, 5, 10]   # 상위 k%
B = 2000
lines = []


def say(s=""):
    print(s)
    lines.append(str(s))


def day10(s):
    return pd.to_datetime(s.astype(str).str[:10])


def load_pred(path):
    p = pd.read_parquet(path, columns=["date", "dong_code", "model_name", "y_probability", "y_true", "event_id"])
    p = p[p["model_name"].isin(MODELS)].copy()
    p["dong_code"] = p["dong_code"].astype(str)
    p["date"] = day10(p["date"])
    e = p["event_id"].astype(object).where(p["event_id"].notna(), "")
    p["event_id"] = [("" if str(x) in ("nan", "None", "<NA>") else str(x).strip()) for x in e]
    return p


def baseline_scores(ev):
    """ev: 평가 행 (date, dong_code, y_true). 2024년 피해 여부로만 점수를 만듦 (날씨 안 씀)"""
    d = pd.read_parquet(DATA, columns=["date", "dong_code", "damage_occurrence"])
    d["dong_code"] = d["dong_code"].astype(str)
    d["date"] = day10(d["date"])
    tr = d[d["date"].dt.year == 2024]
    month = tr.groupby(tr["date"].dt.month)["damage_occurrence"].mean()
    doy = tr.groupby(tr["date"].dt.dayofyear)["damage_occurrence"].mean().reindex(range(1, 367), fill_value=0)
    ring = pd.concat([doy, doy, doy]).reset_index(drop=True).rolling(31, center=True, min_periods=1).mean()
    season = pd.Series(ring.iloc[366:732].to_numpy(), index=range(1, 367))   # 날짜 ±15일 평균 (연말·연초 이어 붙임)
    dong = tr.groupby("dong_code")["damage_occurrence"].sum()
    s = ev[["date", "dong_code", "y_true"]].copy()
    s["달"] = s["date"].dt.month.map(month).fillna(0)
    s["계절"] = s["date"].dt.dayofyear.map(season).fillna(0)
    s["계절 × 지역"] = s["계절"] * (s["dong_code"].map(dong).fillna(0) + 0.5)
    return s


def topk(y, score):
    order = np.argsort(-score, kind="stable")
    y_sorted = y[order]
    out = {}
    for k in TOPK:
        n = int(np.ceil(len(y) * k / 100))
        tp = int(y_sorted[:n].sum())
        out[k] = (n, tp, tp / y.sum(), tp / n)
    return out


def per_positive_u(y, score):
    """양성 하나마다 음성보다 높게 본 비율 (같으면 0.5). 평균 = AUROC"""
    neg = np.sort(score[y == 0])
    pos = score[y == 1]
    lo = np.searchsorted(neg, pos, side="left")
    hi = np.searchsorted(neg, pos, side="right")
    return (lo + 0.5 * (hi - lo)) / len(neg)


def main():
    preds = {k: load_pred(p) for k, p in RUNS.items()}
    base = preds["입력4"]
    ev = base[base["model_name"] == "cnn"].sort_values(["date", "dong_code"]).reset_index(drop=True)
    y = ev["y_true"].to_numpy().astype(int)
    say(f"평가 행 {len(ev):,}, 피해 여부 1 = {y.sum()}")

    # 1. 날씨 없는 기준선
    bs = baseline_scores(ev)
    rows = []
    for c in ["달", "계절", "계절 × 지역"]:
        rows.append({"점수": f"기준선: {c}", "AUROC": round(roc_auc_score(y, bs[c]), 3),
                     "AUPRC": round(average_precision_score(y, bs[c]), 5)})
    for run, p in preds.items():
        for m in MODELS:
            a = p[p["model_name"] == m]
            rows.append({"점수": f"{NAME[m]} ({run})", "AUROC": round(roc_auc_score(a["y_true"], a["y_probability"]), 3),
                         "AUPRC": round(average_precision_score(a["y_true"], a["y_probability"]), 5)})
    rows.append({"점수": "무작위", "AUROC": 0.5, "AUPRC": round(y.mean(), 5)})
    t1 = pd.DataFrame(rows)
    t1.to_csv(ERR / "18_계절지역_기준선.csv", index=False, encoding="utf-8-sig")
    say("\n[날씨 없는 기준선 vs 모델 (pooled 2025년)]")
    say(t1.to_string(index=False))

    # 2. 상위 k% 경보
    rows = []
    for run, p in preds.items():
        for m in MODELS:
            a = p[p["model_name"] == m]
            ya, sa = a["y_true"].to_numpy().astype(int), a["y_probability"].to_numpy()
            flag = sa >= 0.5
            rows.append({"점수": f"{NAME[m]} ({run})", "기준": "확률 0.5 이상", "경보 비율%": round(flag.mean() * 100, 1),
                         "경보 행": int(flag.sum()), "맞힌 피해": int(ya[flag].sum()),
                         "재현율%": round(ya[flag].sum() / ya.sum() * 100, 1),
                         "정밀도%": round(ya[flag].mean() * 100, 3) if flag.any() else None})
            for k, (n, tp, rec, prec) in topk(ya, sa).items():
                rows.append({"점수": f"{NAME[m]} ({run})", "기준": f"상위 {k}%", "경보 비율%": k, "경보 행": n,
                             "맞힌 피해": tp, "재현율%": round(rec * 100, 1), "정밀도%": round(prec * 100, 3)})
    for k, (n, tp, rec, prec) in topk(y, bs["계절 × 지역"].to_numpy()).items():
        rows.append({"점수": "기준선: 계절 × 지역", "기준": f"상위 {k}%", "경보 비율%": k, "경보 행": n,
                     "맞힌 피해": tp, "재현율%": round(rec * 100, 1), "정밀도%": round(prec * 100, 3)})
    t2 = pd.DataFrame(rows)
    t2.to_csv(ERR / "19_상위경보_재현율.csv", index=False, encoding="utf-8-sig")
    say("\n[상위 k%만 경보로 볼 때 재현율 %]")
    say(t2.pivot_table(index="점수", columns="기준", values="재현율%", sort=False).to_string())

    # 3. 재난 단위 bootstrap (입력 4개, 음성은 고정하고 양성을 재난 묶음으로 다시 뽑음)
    us, ev_ids = {}, None
    for m in MODELS:
        a = base[base["model_name"] == m].sort_values(["date", "dong_code"])
        ya, sa = a["y_true"].to_numpy().astype(int), a["y_probability"].to_numpy()
        us[m] = per_positive_u(ya, sa)
        ids = a.loc[a["y_true"] == 1, "event_id"].to_numpy()
        if ev_ids is None:
            ev_ids = np.array([e if isinstance(e, str) and e else f"_single_{i}" for i, e in enumerate(ids)])
    groups = pd.Series(range(len(ev_ids))).groupby(ev_ids).apply(list)
    keys = groups.index.to_numpy()
    rng = np.random.default_rng(42)
    boot = {m: [] for m in MODELS}
    best = {m: 0 for m in MODELS}
    for _ in range(B):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([groups.iloc[j] for j in pick])
        vals = {m: us[m][idx].mean() for m in MODELS}
        for m in MODELS:
            boot[m].append(vals[m])
        best[max(vals, key=vals.get)] += 1
    big = ev_ids == "2025-6"
    rows = []
    for m in MODELS:
        b = np.array(boot[m])
        rows.append({"모델": NAME[m], "AUROC": round(us[m].mean(), 3),
                     "95% 구간 아래": round(np.percentile(b, 2.5), 3), "95% 구간 위": round(np.percentile(b, 97.5), 3),
                     "1등인 비율%": round(best[m] / B * 100, 1),
                     "2025-6호 뺀 AUROC": round(us[m][~big].mean(), 3)})
    t3 = pd.DataFrame(rows)
    t3.to_csv(ERR / "20_모델차이_불확실성.csv", index=False, encoding="utf-8-sig")
    say(f"\n[재난 단위 bootstrap {B}번, 입력 4개 pooled] 재난(묶음) {len(keys)}개, 2025-6호 피해 {int(big.sum())}개")
    say(t3.to_string(index=False))
    (ERR / "추가평가_요약.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
