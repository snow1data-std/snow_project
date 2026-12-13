"""
오답 분석: 모델이 놓친 피해(FN)를 정답 확인 결과와 붙여 "정답 문제 / 모델 문제"로 나누고 사례 후보를 뽑음

    python src/analysis/error_analysis.py

입력: modeling/exp_protocols/outputs/snow_all_split11_01, snow_all_pooled_01 의 tabular/false_negatives.csv (0.5 기준 놓친 피해)
      data/daily/label_check/정답확인_결합.csv (팀 판정·근거, 그날·7일 신적설, 적설심, 특보 위치)
출력: analysis/error/
  01_판정별_놓친비율.csv   방식 × 모델 × 판정마다 피해 수, 놓친 수, 놓친 비율
  02_놓친피해_분류.csv     방식 × 모델마다 놓친 피해를 정답 문제(확인 불가·오류 의심) / 모델 문제(확인됨·늦은 등록)로 나눈 수
  03_정답문제_사례후보.csv 정답 문제 중 모델 4개가 모두 놓친 피해 (pooled)
  04_모델문제_사례후보.csv 눈 근거가 있는데 모델 4개가 모두 놓친 피해 (pooled), CNN 확률 낮은 순
  05_모델문제_유형별.csv   눈 근거가 있는 피해를 눈이 온 때로 나눠 모델마다 놓친 비율
                           (조교님 설정 horizon 1: 전날까지 7일 값으로 그날을 맞힘 → 그날 내린 눈은 모델이 못 봄)
  06_놓친피해_설명분류_CNN_pooled.csv  CNN(pooled)이 놓친 피해 한 행씩: 설명됨 / 설명 안 됨 / 판단 불가 + 근거
  07_육안확인_대상.csv     그중 "설명 안 됨" (전날까지 눈이 있었는데 놓침), 육안 판단·메모 칸을 비워 둠
                           자동_분류·자동_메모: 규칙으로 쓴 초안 (육안 확인이 아님, 사람이 보고 육안 칸을 채움)
  08_설명분류_집계.csv     방식 × 모델마다 설명 분류 개수
  요약.txt
"""
from pathlib import Path

import pandas as pd

RUNS = {"split11": Path("modeling/exp_protocols/outputs/snow_all_split11_01/tabular/false_negatives.csv"),
        "pooled": Path("modeling/exp_protocols/outputs/snow_all_pooled_01/tabular/false_negatives.csv")}
CHECK = Path("data/daily/label_check/정답확인_결합.csv")
OUT = Path("analysis/error")
MODELS = ["cnn", "logistic", "forest", "xgboost"]
JUDGES = ["확인됨", "확인됨-늦은 등록", "확인 불가", "오류 의심"]
GROUP = {"확인됨": "모델 문제 (눈 근거 있음)", "확인됨-늦은 등록": "모델 문제 (눈 근거 있음)",
         "확인 불가": "정답 문제 (눈 근거 없음)", "오류 의심": "정답 문제 (눈 근거 없음)"}
SHOW = ["date", "sido", "dong_name", "dong_code", "disaster_id", "check_result", "snow_today_cm", "snow_prev7_cm",
        "snow_depth_cm", "warn_position", "reg_gap_days", "days_from_first", "damage_amount", "check_note", "checker"]
lines = []

# 놓친 피해 한 행을 설명 분류로: 정답 확인 판정과 눈이 온 때(snow_type)로 정함
EXPLAIN = {
    "오류 의심": ("설명됨", "정답 문제: 기록일과 등록일이 수백 일 어긋남 (날짜 입력 오류로 보임)"),
    "확인 불가": ("판단 불가", "정답 문제: 그 동에서 눈 근거를 찾지 못함 (실제 피해일을 알 수 없음)"),
    "A": ("설명됨", "그날 처음 내린 눈: 전날까지 7일 눈 없음 → horizon 1이라 모델 입력에 그 눈이 없음"),
    "C": ("설명됨", "관측 눈이 거의 없음: 특보·늦은 등록이 근거 → 모델이 볼 눈 신호가 없음"),
    "B": ("설명 안 됨", "전날까지 7일 안에 눈이 있었는데 놓침 → 육안 확인 대상"),
}


def auto_note(r):
    """설명 안 됨 행의 자동 초안: (자동_분류, 자동_메모). 앞 규칙이 먼저, 메모에는 해당하는 사실을 모두 적음"""
    p, today, prev, depth = r["y_probability"], r["snow_today_cm_num"], r["snow_prev7_cm_num"], r["snow_depth_cm_num"]
    facts, cat = [], None
    if p >= 0.3:
        cat = cat or "아깝게 놓침"
        facts.append(f"확률 {p:.2f}: 기준 0.5에 아깝게 못 미침")
    elif p >= 0.1:
        cat = cat or "위험은 봤지만 기준 아래"
        facts.append(f"확률 {p:.2f}: 위험은 봤지만 기준 0.5 아래")
    if prev < 2 and today >= max(3, 2 * prev):
        cat = cat or "전날 눈이 적음"
        facts.append(f"전날까지 눈 {prev:g}cm로 적고 큰 눈은 그날 {today:g}cm")
    elif today >= 3:
        cat = cat or "그날 눈이 더 옴"
        facts.append(f"전날까지 {prev:g}cm + 그날 {today:g}cm 더 옴 (그날 눈은 모델이 못 봄)")
    if cat is None:
        cat = "설명 안 됨 후보"
        facts.append(f"전날까지 눈 {prev:g}cm·그날 적설심 {depth:g}cm인데 확률 {p:.4f} → 진짜 모델 한계 후보")
    return cat, " / ".join(facts)


def explain(r):
    if r["check_result"] in EXPLAIN:
        return EXPLAIN[r["check_result"]]
    return EXPLAIN[r["snow_type"][0]]


def snow_type(r):
    """눈 근거가 있는 피해를 모델이 눈을 볼 수 있었는지로 나눔 (신적설 1cm 기준)"""
    if r["snow_prev7_cm_num"] >= 1:
        return "B 전날까지 7일 안 눈 있음 (모델이 볼 수 있음)"
    if r["snow_today_cm_num"] >= 1:
        return "A 그날 처음 눈 (전날까지 눈 없음, 모델이 못 봄)"
    return "C 눈 거의 없음 (특보·늦은 등록 근거)"


def say(s=""):
    print(s)
    lines.append(s)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    chk = pd.read_csv(CHECK, encoding="utf-8-sig", skiprows=1, dtype=str, keep_default_na=False)
    pos = chk[(chk["damage_occurrence"] == "1") & chk["date"].str.startswith("2025")].copy()
    pos["group"] = pos["check_result"].map(GROUP)
    for c in ["snow_today_cm", "snow_prev7_cm", "snow_depth_cm"]:
        pos[c + "_num"] = pd.to_numeric(pos[c], errors="coerce").fillna(0)
    snowy = pos["check_result"].isin(["확인됨", "확인됨-늦은 등록"])
    pos["snow_type"] = ""
    pos.loc[snowy, "snow_type"] = pos[snowy].apply(snow_type, axis=1)
    say(f"2025년 평가 구간 피해 여부 1: {len(pos)}개")
    say(pos["check_result"].value_counts().reindex(JUDGES).to_string())
    say()

    rate_rows, group_rows, type_rows, missed = [], [], [], {}
    for split, path in RUNS.items():
        fn = pd.read_csv(path, dtype={"dong_code": str})
        fn["date"] = fn["date"].astype(str).str[:10]
        for model in MODELS:
            f = fn[fn["model_name"] == model][["date", "dong_code", "y_probability"]]
            p = pos.merge(f, on=["date", "dong_code"], how="left")
            p["missed"] = p["y_probability"].notna()
            missed[(split, model)] = p.set_index(["date", "dong_code"])["y_probability"]
            for j in JUDGES:
                s = p[p["check_result"] == j]
                rate_rows.append({"방식": split, "모델": model, "판정": j, "피해 수": len(s),
                                  "놓친 수": int(s["missed"].sum()),
                                  "놓친 비율%": round(s["missed"].mean() * 100, 1) if len(s) else None})
            for t, s in p[p["snow_type"] != ""].groupby("snow_type"):
                type_rows.append({"방식": split, "모델": model, "유형": t, "피해 수": len(s),
                                  "놓친 수": int(s["missed"].sum()), "놓친 비율%": round(s["missed"].mean() * 100, 1)})
            m = p[p["missed"]]
            group_rows.append({"방식": split, "모델": model, "놓친 피해": len(m),
                               "정답 문제": int((m["group"] == GROUP["확인 불가"]).sum()),
                               "모델 문제": int((m["group"] == GROUP["확인됨"]).sum())})
    rates = pd.DataFrame(rate_rows)
    groups = pd.DataFrame(group_rows)
    rates.to_csv(OUT / "01_판정별_놓친비율.csv", index=False, encoding="utf-8-sig")
    groups.to_csv(OUT / "02_놓친피해_분류.csv", index=False, encoding="utf-8-sig")
    say("[판정별 놓친 비율 %]")
    say(rates.pivot_table(index=["방식", "판정"], columns="모델", values="놓친 비율%", sort=False)[MODELS].to_string())
    say()
    types = pd.DataFrame(type_rows)
    types.to_csv(OUT / "05_모델문제_유형별.csv", index=False, encoding="utf-8-sig")
    say("[눈 근거가 있는 피해, 유형별 놓친 비율 %]")
    say(types.pivot_table(index=["방식", "유형"], columns="모델", values="놓친 비율%")[MODELS].to_string())
    say(types[(types["방식"] == "pooled") & (types["모델"] == "cnn")][["유형", "피해 수"]].to_string(index=False))
    say()
    say("[놓친 피해 = 정답 문제 + 모델 문제]")
    say(groups.to_string(index=False))
    say()

    # pooled에서 모델 4개가 모두 놓친 피해
    key = pos.set_index(["date", "dong_code"])
    all_miss = pd.concat({m: missed[("pooled", m)] for m in MODELS}, axis=1)
    all_miss_count = all_miss.notna().sum(axis=1)
    all_miss = all_miss[all_miss.notna().all(axis=1)].rename(columns=lambda m: f"{m}_확률")
    cases = key.loc[all_miss.index, [c for c in SHOW if c not in ("date", "dong_code")] + ["snow_type"]].join(all_miss).reset_index()
    cases = cases[SHOW + ["snow_type"] + [f"{m}_확률" for m in MODELS]]
    ans = cases[cases["check_result"].isin(["확인 불가", "오류 의심"])].sort_values(["disaster_id", "date"])
    mod = cases[cases["check_result"].isin(["확인됨", "확인됨-늦은 등록"])].sort_values(["snow_type", "cnn_확률"])
    ans = ans.drop(columns="snow_type")
    ans.to_csv(OUT / "03_정답문제_사례후보.csv", index=False, encoding="utf-8-sig")
    mod.to_csv(OUT / "04_모델문제_사례후보.csv", index=False, encoding="utf-8-sig")
    say(f"[pooled에서 모델 4개가 모두 놓친 피해] {len(cases)}개 = 정답 문제 {len(ans)} + 모델 문제 {len(mod)}")
    say(mod["snow_type"].value_counts().to_string())
    say("모델 문제 재난번호: " + ", ".join(f"{k or '(고속도로)'} {v}" for k, v in mod["disaster_id"].value_counts().head(5).items()))
    # 놓친 피해마다 설명 분류 (모든 방식 × 모델 집계, CNN pooled는 한 행씩 파일로)
    exp_rows = []
    for (split, model), prob in missed.items():
        m = pos.set_index(["date", "dong_code"]).join(prob.rename("y_probability"))
        m = m[m["y_probability"].notna()].reset_index()
        m[["분류", "근거"]] = m.apply(lambda r: pd.Series(explain(r)), axis=1)
        for (c, reason), g in m.groupby(["분류", "근거"]):
            exp_rows.append({"방식": split, "모델": model, "분류": c, "근거": reason, "놓친 수": len(g)})
        if (split, model) == ("pooled", "cnn"):
            n_models = all_miss_count.reindex(pd.MultiIndex.from_frame(m[["date", "dong_code"]])).fillna(0).astype(int).values
            m["놓친 모델 수 (4개 중)"] = n_models
            cols = ["분류", "근거"] + SHOW + ["snow_type", "y_probability", "놓친 모델 수 (4개 중)"]
            order = {"설명 안 됨": 0, "판단 불가": 1, "설명됨": 2}
            m = m.sort_values(["분류", "근거", "y_probability"], key=lambda c: c.map(order) if c.name == "분류" else c)
            m[cols].rename(columns={"y_probability": "cnn_확률"}).to_csv(
                OUT / "06_놓친피해_설명분류_CNN_pooled.csv", index=False, encoding="utf-8-sig")
            eye_src = m[m["분류"] == "설명 안 됨"]
            eye = eye_src[cols].rename(columns={"y_probability": "cnn_확률"})
            drafts = eye_src.apply(lambda r: pd.Series(auto_note(r), index=["자동_분류", "자동_메모"]), axis=1)
            eye.insert(0, "자동_메모", drafts["자동_메모"].values)
            eye.insert(0, "자동_분류", drafts["자동_분류"].values)
            order2 = ["아깝게 놓침", "위험은 봤지만 기준 아래", "전날 눈이 적음", "그날 눈이 더 옴", "설명 안 됨 후보"]
            eye = eye.sort_values(["자동_분류", "cnn_확률"], key=lambda c: c.map(order2.index) if c.name == "자동_분류" else c)
            eye.insert(0, "육안_메모", "")
            eye.insert(0, "육안_판단", "")
            eye.to_csv(OUT / "07_육안확인_대상.csv", index=False, encoding="utf-8-sig")
            auto_counts = eye["자동_분류"].value_counts().reindex(order2).fillna(0).astype(int)
    exp = pd.DataFrame(exp_rows)
    exp.to_csv(OUT / "08_설명분류_집계.csv", index=False, encoding="utf-8-sig")
    say()
    say("[놓친 피해 설명 분류 (pooled CNN)]")
    say(exp[(exp["방식"] == "pooled") & (exp["모델"] == "cnn")][["분류", "근거", "놓친 수"]].to_string(index=False))
    say()
    say("[설명 안 됨 59행 자동 초안 분류 (CNN pooled, 규칙 기준, 육안 확인 전)]")
    say(auto_counts.to_string())
    say()
    say("[설명 분류 개수, 모델별]")
    say(exp.pivot_table(index=["방식", "분류"], columns="모델", values="놓친 수", aggfunc="sum")[MODELS].to_string())
    (OUT / "요약.txt").write_text("\n".join(lines), encoding="utf-8-sig")


if __name__ == "__main__":
    main()
