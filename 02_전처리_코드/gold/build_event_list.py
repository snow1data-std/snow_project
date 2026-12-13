"""
Gold: 공통 사건 목록 (5조와 맞추는 사건 단위)

    python src/gold/build_event_list.py      (build_event_period.py 다음에)

입력: data/gold/reference/disaster_event_period.csv, data/gold/labels/label_private_facility.csv
출력: data/gold/reference/event_list.csv          사건 1개 = 1행
      data/gold/reference/event_disaster_map.csv  사건 ↔ 재난번호

규칙
  - 재난번호마다 정한 기간(특보 사건 또는 고정 기간)이 겹치면 같은 눈으로 보고 한 사건으로 묶음
  - 사건 기간 = 묶인 기간 중 가장 이른 시작 ~ 가장 늦은 끝
  - 제외 재난번호(6~9월, 30일 안에 맞는 특보 사건 없음)는 사건에 넣지 않음
  - 피해 금액 = 묶인 재난번호 피해 금액 합 (피해일자와 상관없이)
  - event_id = SNOW_<사건 시작 날짜 YYYYMMDD>
"""
from pathlib import Path

import pandas as pd

G = Path("data/gold/reference")
L = Path("data/gold/labels")
SIDO = {"11": "서울", "21": "부산", "22": "대구", "23": "인천", "24": "광주", "25": "대전", "26": "울산", "29": "세종",
        "31": "경기", "32": "강원", "33": "충북", "34": "충남", "35": "전북", "36": "전남", "37": "경북", "38": "경남",
        "39": "제주"}
NOTE = {"2023-27": "2023-27: 2023년 재난번호, 피해일자가 2024년 1~4월에 흩어져 있음 → 실제 눈이 자료 기간(2024~) 전인지 확인 필요",
        "2024-24": "2024-24: 피해 금액이 모두 0원 (시설 수만 있음)"}


def main():
    p = pd.read_csv(G / "disaster_event_period.csv", dtype={"disaster_id": str, "warning_episode_id": str},
                    parse_dates=["period_start", "period_end"], encoding="utf-8-sig")
    lab = pd.read_csv(L / "label_private_facility.csv", dtype={"disaster_id": str, "admin_dong_code": str},
                      encoding="utf-8-sig")
    use = p[p["period_method"] == "warning_episode"].sort_values(["period_start", "period_end"]).reset_index(drop=True)

    # 기간이 겹치면 같은 사건
    gid, cur_end, g = [], None, -1
    for s, e in zip(use["period_start"], use["period_end"]):
        if cur_end is None or s > cur_end:
            g += 1
            cur_end = e
        else:
            cur_end = max(cur_end, e)
        gid.append(g)
    use["g"] = gid
    starts = use.groupby("g")["period_start"].min()
    use["event_id"] = use["g"].map(lambda x: "SNOW_" + starts[x].strftime("%Y%m%d"))
    assert use.groupby("event_id")["g"].nunique().max() == 1, "event_id 중복"

    lab = lab[lab["label_status"] != "missing"].merge(use[["disaster_id", "event_id"]], on="disaster_id", how="inner")
    lab["damage_amount_krw"] = pd.to_numeric(lab["damage_amount_krw"], errors="coerce").fillna(0)

    rows = []
    for ev, d in use.groupby("event_id", sort=False):
        lb = lab[lab["event_id"] == ev]
        pos = lb[lb["damage_amount_krw"] > 0]
        linked_30d = d.loc[d["link_status"] == "matched_30d", "disaster_id"].tolist()
        sido = pd.Series(pos["admin_dong_code"].unique()).str[:2].map(SIDO).value_counts()  # 시도별 피해 행정동 수
        rows.append({
            "event_id": ev,
            "event_start": d["period_start"].min(),
            "event_end": d["period_end"].max(),
            "event_hours": round((d["period_end"].max() - d["period_start"].min()).total_seconds() / 3600, 1),
            "linked_30d_disasters": ";".join(linked_30d),
            "warning_episode_ids": ";".join(sorted({str(int(float(x))) for x in d.loc[d["period_method"] == "warning_episode", "warning_episode_id"].dropna()})),
            "disaster_ids": ";".join(d["disaster_id"]),
            "n_disasters": len(d),
            "damage_amount_eok": round(lb["damage_amount_krw"].sum() / 1e8, 2),
            "damage_dongs": pos["admin_dong_code"].nunique(),
            "damage_sido": ";".join(f"{k}:{v}" for k, v in sido.items()),
            "note": " / ".join(NOTE[x] for x in d["disaster_id"] if x in NOTE),
        })
    ev = pd.DataFrame(rows)
    for c in ["event_start", "event_end"]:
        ev[c] = ev[c].dt.strftime("%Y-%m-%d %H:%M")
    ev.to_csv(G / "event_list.csv", index=False, encoding="utf-8-sig")

    m = p[["disaster_id", "period_method", "link_status", "period_start", "period_end", "damage_amount_eok", "note"]].merge(
        use[["disaster_id", "event_id"]], on="disaster_id", how="left")
    m = m[["event_id"] + [c for c in m.columns if c != "event_id"]]
    for c in ["period_start", "period_end"]:
        m[c] = m[c].dt.strftime("%Y-%m-%d %H:%M")
    m.to_csv(G / "event_disaster_map.csv", index=False, encoding="utf-8-sig")

    total = round(lab["damage_amount_krw"].sum() / 1e8, 1)
    print(f"재난번호 {len(use)}개 → 사건 {len(ev)}개, 피해 금액 {total}억")
    ex = p[p["period_method"] != "warning_episode"]
    print(f"제외 재난번호 {len(ex)}개, {ex['damage_amount_eok'].sum():.1f}억:", ";".join(ex["disaster_id"]))
    print(ev[["event_id", "event_start", "event_end", "event_hours", "disaster_ids", "damage_amount_eok",
              "damage_dongs"]].to_string(index=False))


if __name__ == "__main__":
    main()
