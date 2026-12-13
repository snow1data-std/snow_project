"""
육안 확인 1차 판단: 07_육안확인_대상.csv의 59행(설명 안 됨)을 7일치 기상·CNN 확률로 판단해 육안_판단·육안_메모를 채움

    python src/analysis/eyeball_judge.py      (eyeball_window.py 다음에)

입력: analysis/error/07_육안확인_대상.csv, analysis/error/09_육안확인_7일기상.csv
출력: analysis/error/07_육안확인_대상.csv (육안_판단·육안_메모·판단자·사람확인필요 칸을 채워 덮어씀)
      analysis/error/11_육안판단_집계.csv

판단 순서 (앞 규칙이 먼저). 평소 확률 = d-7 ~ d-1 중 눈 없던 날(적설심 1cm 미만, 신적설 0.3cm 미만)의 CNN 확률 중앙값
  1. 판단 불가: 늦은 등록이고 기록일 = 등록일, 또는 특보 끝 30일 넘게 뒤 → 실제 피해일을 알 수 없음
  2. 설명됨 (그날 눈): 그날 신적설 5cm 이상이고 전날까지 7일 최대 신적설의 1.5배 이상 → 결정적인 눈이 모델이 못 보는 그날
  3. 설명됨 (반응): 그날 확률이 평소보다 0.1 넘게 오름 → 눈에 반응했지만 0.5 기준 아래
  4. 설명됨 (근접): 그날 확률 0.45 이상 → 0.5 기준에 매우 근접
  5. 설명 안 됨: 전날 적설심 5cm 이상 또는 7일 최대 신적설 5cm 이상인데 확률이 평소보다 0.05 미만 변화 → 눈을 보고도 반응 없음
  6. 사람 확인 필요: 위에 해당하지 않음 (눈이 약하거나 반응이 애매)
메모 덧붙임: 평소 확률 0.4 이상인데 그날 내려간 경우 → 눈 반응이 아니라 겨울 평소 확률이 높았던 것
"""
from pathlib import Path

import pandas as pd

ERR = Path("analysis/error")
# 팀장 확인 (12/9): 규칙 결과를 덮어씀. (date, dong_name): (판단, 유형, 메모 끝에 붙일 말)
HUMAN = {
    **{k: ("설명 안 됨", "눈을 보고도 반응 없음", "팀장 확인: 설명 안 됨 (눈이 있었는데 확률이 오르지 않음)")
       for k in [("2025-01-07", "흥천면"), ("2025-01-07", "금사면"), ("2025-03-05", "부남면"),
                 ("2025-03-05", "청송읍"), ("2025-03-19", "연풍면")]},
    **{k: ("설명됨", "기준에 매우 근접", "팀장 확인: 아깝게 놓침으로 둠")
       for k in [("2025-02-12", "백전면"), ("2025-01-31", "금산읍")]},
}
OFF = {"d": 0, **{f"d-{k}": -k for k in range(1, 8)}}


def judge(r):
    j, memo, kind = _judge(r)
    if r.p_base >= 0.4 and r.resp < 0 and j != "판단 불가":
        memo += " / 주의: 눈 없던 날 확률이 이미 높고 그날 오히려 내려감 (눈 반응이 아니라 겨울 평소 확률)"
    return j, memo, kind


def _judge(r):
    snow = f"전날까지 7일 최대 신적설 {r.snow_win:.1f}cm·전날 적설심 {r.depth_d1:.1f}cm, 그날 신적설 {r.snow_d:.1f}cm"
    prob = f"CNN 확률 평소 {r.p_base:.2f} → 그날 {r.p_d:.2f}"
    temp = f", 전날 기온 {r.temp_d1:.1f}℃" if pd.notna(r.temp_d1) else ""
    late = r.check_result == "확인됨-늦은 등록" and str(r.reg_gap_days) in ("0", "0.0")
    far = str(r.warn_position).startswith("특보 끝") and int(str(r.warn_position).split()[2].rstrip("일")) > 30
    if late or far:
        why = "기록일 = 등록일인 늦은 등록" if late else f"{r.warn_position} 기록"
        return "판단 불가", f"{why}, {snow} → 실제 피해일을 알 수 없음", "정답 문제"
    if r.snow_d >= 5 and r.snow_d >= 1.5 * r.snow_win:
        return "설명됨", f"{snow}, {prob} → 결정적인 눈은 그날 옴 (모델 입력 아님)", "그날 눈이 결정적"
    if r.resp >= 0.1:
        return "설명됨", f"{snow}, {prob} (+{r.resp:.2f}) → 눈에 반응했지만 0.5 기준 아래", "반응했지만 기준 아래"
    if r.p_d >= 0.45:
        return "설명됨", f"{snow}, {prob} → 0.5 기준에 매우 근접", "기준에 매우 근접"
    if (r.depth_d1 >= 5 or r.snow_win >= 5) and r.resp < 0.05:
        return "설명 안 됨", f"{snow}{temp}, {prob} → 큰 눈을 보고도 확률이 오르지 않음 (모델 한계)", "눈을 보고도 반응 없음"
    return "사람 확인 필요", f"{snow}{temp}, {prob} → 눈이 약하거나 반응이 애매해 규칙으로 판단 못 함", "애매"


def main():
    e = pd.read_csv(ERR / "07_육안확인_대상.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    e["case"] = range(1, len(e) + 1)
    w = pd.read_csv(ERR / "09_육안확인_7일기상.csv", encoding="utf-8-sig")
    w["k"] = w["day"].map(OFF)
    feats = []
    for c, g in w.groupby("case"):
        g = g.sort_values("k")
        before, d, d1 = g[g["k"] < 0], g[g["k"] == 0].iloc[0], g[g["k"] == -1].iloc[0]
        dry = before[(before["적설심"] < 1) & (before["일신적설"] < 0.3)]
        base = dry["CNN확률"].median() if len(dry) else before["CNN확률"].min()
        feats.append({"case": c, "snow_win": before["일신적설"].max(), "depth_d1": d1["적설심"], "snow_d": d["일신적설"],
                      "temp_d1": d1["기온"], "p_d": d["CNN확률"], "p_base": base})
    f = pd.DataFrame(feats)
    f["resp"] = f["p_d"] - f["p_base"]
    m = e.merge(f, on="case", how="left")
    res = m.apply(lambda r: pd.Series(judge(r), index=["육안_판단", "육안_메모", "판단_유형"]), axis=1)
    e["육안_판단"], e["육안_메모"] = res["육안_판단"], res["육안_메모"]
    e["판단_유형"] = res["판단_유형"]
    e["판단자"] = "규칙 1차 (7일 기상·확률)"
    for i, r in e.iterrows():
        h = HUMAN.get((r["date"], r["dong_name"]))
        if h:
            memo = r["육안_메모"].replace(" → 눈이 약하거나 반응이 애매해 규칙으로 판단 못 함", "")
            e.loc[i, ["육안_판단", "판단_유형", "육안_메모", "판단자"]] = [h[0], h[1], f"{memo} / {h[2]}", "규칙 1차 + 팀장 확인"]
            res.loc[i, "육안_판단"] = h[0]
    e["사람확인필요"] = (res["육안_판단"] == "사람 확인 필요").map({True: "예", False: ""})
    front = ["육안_판단", "판단_유형", "육안_메모", "사람확인필요", "판단자"]
    e = e[front + [c for c in e.columns if c not in front + ["case"]]]
    e.to_csv(ERR / "07_육안확인_대상.csv", index=False, encoding="utf-8-sig")
    agg = e.groupby(["육안_판단", "판단_유형"]).size().rename("행 수").reset_index()
    agg.to_csv(ERR / "11_육안판단_집계.csv", index=False, encoding="utf-8-sig")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
