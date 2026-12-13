"""
Gold 준비: 재난번호별 사건 기간 표 (학습 표에서 기상·위성을 요약할 기간)

    python src/gold/build_event_period.py      (link_disaster_warning.py 다음에)

입력: data/gold/reference/disaster_warning_link.csv
출력: data/gold/reference/disaster_event_period.csv

규칙 (11/26 수정, 조교님 피드백 전 임시안)
  - matched, matched_30d (특보 사건과 연결됨) → 그 특보 사건의 시작 ~ 끝
  - weak, no_match (30일 안에 맞는 특보 사건 없음) → 제외
      (11/26 이전에는 고정 기간 "피해 최대일 3일 전 ~ 그날"을 썼으나, 피해일자에 등록일이 섞여
       12개 중 다수가 눈이 없는 기간이었음 → 30일 안 특보 사건 연결로 바꾸고 못 찾으면 제외)
  - 6~9월에 중심일이 있는 재난   → 대설로 볼 수 없어 제외 (원본 입력 오류로 보임)
  - 모든 행정동에 같은 기간을 씀. 예측 시각 = 기간 끝 (그때까지 공개된 값만 요약)
  - 비교용으로 모든 재난의 고정 기간(fixed_start, fixed_end)도 같이 남김 (사건 기간에는 쓰지 않음)
"""
from datetime import timedelta
from pathlib import Path

import pandas as pd

G = Path("data/gold/reference")


def main():
    k = pd.read_csv(G / "disaster_warning_link.csv", parse_dates=["center_damage_date", "episode_start", "episode_end"],
                    encoding="utf-8-sig")
    k["fixed_start"] = k["center_damage_date"] - timedelta(days=3)
    k["fixed_end"] = k["center_damage_date"] + timedelta(hours=23)
    summer = k["center_damage_date"].dt.month.between(6, 9)
    matched = k["link_status"].isin(["matched", "matched_30d"])
    k["period_method"] = ["excluded_summer" if s else ("warning_episode" if m else "excluded_no_warning")
                          for s, m in zip(summer, matched)]
    use = matched & ~summer
    k["period_start"] = k["episode_start"].where(use)
    k["period_end"] = k["episode_end"].where(use)
    k["period_hours"] = ((k["period_end"] - k["period_start"]).dt.total_seconds() / 3600).round(1)
    k["note"] = ""
    k.loc[k["link_status"] == "matched_30d", "note"] = "피해 최대일 3일 안에 맞는 특보 사건이 없어 30일 안에서 연결"
    k.loc[k["period_method"] == "excluded_no_warning", "note"] = "피해일 30일 안에 피해 지역과 맞는 특보 사건 없음 → 제외"
    k.loc[summer, "note"] = "중심일이 6~9월이라 대설로 볼 수 없음 (원본 입력 오류로 보임)"
    cols = ["disaster_id", "period_method", "period_start", "period_end", "period_hours", "warning_episode_id", "link_status",
            "spatial_share", "search", "center_damage_date", "first_damage_date", "last_damage_date", "damage_amount_eok",
            "damage_dongs", "fixed_start", "fixed_end", "note"]
    out = k[cols].sort_values("center_damage_date")
    out.to_csv(G / "disaster_event_period.csv", index=False, encoding="utf-8-sig")
    print(out[["disaster_id", "period_method", "period_start", "period_end", "period_hours", "damage_amount_eok"]].to_string(index=False))
    s = out.groupby("period_method").agg(재난=("disaster_id", "size"), 금액_억=("damage_amount_eok", "sum"))
    print(s.round(1).to_string())


if __name__ == "__main__":
    main()
