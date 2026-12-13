"""
입력 12개(신적설 등 추가)로 다시 돌린 모델이, 입력 4개 CNN(pooled)이 놓친 피해를 잡았는지 확인

    python src/analysis/input_vs_errors.py      (eyeball_judge.py 다음에, parquet 없이 csv만 읽음)

입력: analysis/error/06_놓친피해_설명분류_CNN_pooled.csv, 07_육안확인_대상.csv (육안 판단)
      modeling/exp_protocols/outputs/snow_all_pooled_01/tabular/false_negatives.csv          (입력 4개, 0.5 기준 놓친 피해)
      modeling/exp_protocols_ext/outputs/allweather_pooled_02/tabular/false_negatives.csv    (입력 12개)
출력: analysis/error/12_입력추가_놓친피해_변화.csv  유형 × 모델: 입력 4개 CNN이 놓친 수 중 각 모델이 입력 4개·12개로 잡은 수
      analysis/error/13_입력추가_사례별.csv       CNN이 놓친 195행마다 유형, 모델별 입력 4개·12개 놓침 여부와 확률
잡음 = 그 모델의 입력 12개 false_negatives.csv에 없음 (확률 0.5 이상)
"""
from pathlib import Path

import pandas as pd

ERR = Path("analysis/error")
RUNS = {"입력4": Path("modeling/exp_protocols/outputs/snow_all_pooled_01/tabular/false_negatives.csv"),
        "입력12": Path("modeling/exp_protocols_ext/outputs/allweather_pooled_02/tabular/false_negatives.csv")}
MODELS = ["cnn", "logistic", "forest", "xgboost"]
NAME = {"cnn": "CNN", "logistic": "로지스틱", "forest": "랜덤포레스트", "xgboost": "XGBoost"}
ORDER = ["그날 처음 내린 눈", "관측 눈이 거의 없음", "정답 문제", "그날 눈이 결정적", "반응했지만 기준 아래", "진짜 한계"]


def group(r, eye):
    if r["분류"] == "설명 안 됨":
        t = eye.get((r["date"], r["dong_code"]), "")
        return {"눈을 보고도 반응 없음": "진짜 한계", "기준에 매우 근접": "반응했지만 기준 아래",
                "정답 문제": "정답 문제"}.get(t, t)
    if r["check_result"] in ("확인 불가", "오류 의심"):
        return "정답 문제"
    return "그날 처음 내린 눈" if r["snow_type"].startswith("A") else "관측 눈이 거의 없음"


def main():
    s = pd.read_csv(ERR / "06_놓친피해_설명분류_CNN_pooled.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    e = pd.read_csv(ERR / "07_육안확인_대상.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    eye = dict(zip(zip(e["date"], e["dong_code"]), e["판단_유형"]))
    s["유형"] = s.apply(group, axis=1, eye=eye)
    for run, path in RUNS.items():
        f = pd.read_csv(path, dtype={"dong_code": str})
        f["date"] = f["date"].astype(str).str[:10]
        for m in MODELS:
            p = f[f["model_name"] == m].set_index(["date", "dong_code"])["y_probability"]
            idx = list(zip(s["date"], s["dong_code"]))
            s[f"{m}_{run}_확률"] = [p.get(k) for k in idx]
            s[f"{m}_{run}_놓침"] = s[f"{m}_{run}_확률"].notna()
    rows = []
    for t in ORDER + ["전체"]:
        g = s if t == "전체" else s[s["유형"] == t]
        row = {"유형": t, "CNN(입력 4개)이 놓친 수": len(g)}
        for m in MODELS:
            row[f"{NAME[m]} 입력 4개가 잡은 수"] = int((~g[f"{m}_입력4_놓침"]).sum())
            row[f"{NAME[m]} 입력 12개가 잡은 수"] = int((~g[f"{m}_입력12_놓침"]).sum())
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(ERR / "12_입력추가_놓친피해_변화.csv", index=False, encoding="utf-8-sig")
    keep = ["유형", "date", "sido", "dong_name", "disaster_id", "snow_today_cm", "snow_prev7_cm", "snow_depth_cm"]
    s[keep + [c for c in s.columns if c.endswith("_확률")]].to_csv(ERR / "13_입력추가_사례별.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
