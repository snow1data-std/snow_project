"""
정답 직접 확인용 파일 만들기 (조교님 안내: 처음 1로 찍힌 피해 Flag는 직접 확인하고 설명을 써 둠)

    python src/daily/make_label_check.py      (build_feature_daily.py 다음에, parquet 읽으므로 .venv에서)

입력: data/daily/labels/label_daily.csv
      data/daily/features_daily.parquet        (적설심·일신적설)
      data/gold/labels/label_private_facility.csv   (피해 최초 등록일)
      data/gold/reference/disaster_event_period.csv (재난번호마다 연결된 대설 특보 기간)
출력: data/daily/label_check/정답확인_전체.csv  (damage_flag = 1 인 날 전부)
      data/daily/label_check/정답확인_1.csv ~ _4.csv  (같은 재난번호·시군구는 한 파일에 오도록 4개로 나눔)
      data/daily/label_check/나눈_범위.csv      (파일마다 재난번호·시군구·행 수)
      정답확인 파일은 첫 줄에 칸마다 한국어 설명, 둘째 줄에 칸 이름 (다시 읽을 때 skiprows=1)

칸
  first_record_date : 같은 재난번호 × 행정동에서 처음 피해가 기록된 날
  days_from_first   : 그 첫 기록일에서 며칠 뒤인지 (피해 여부 1인 날은 0)
  snow_today_cm     : 그날 일신적설, snow_depth_cm: 그날 최대 적설심
  snow_prev3_cm     : 전날까지 3일(그날 빼고) 일신적설 최대, snow_prev7_cm: 전날까지 7일
  reg_date          : 그날 그 동 피해 기록의 최초 등록일, reg_gap_days: 등록일 - 피해 기록일 (0이면 같은 날)
  warn_start/end    : 그 재난번호에 연결된 대설 특보 기간, warn_position: 피해 기록일이 특보 기간의 어디인지
  nation_first_date : 같은 재난번호의 전국 첫 피해 기록일
  auto_category     : 위 값으로 자동으로 붙인 분류 (A~H)
  auto_check, auto_reason : 자동 판정 제안 (확인됨 / 확인됨-늦은 등록 / 확인 불가 / 오류 의심)와 근거.
                      사람이 근거 칸을 보고 맞으면 check_note에 옮기고, 다르면 고쳐 씀
"""
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("data/daily")
OUT = D / "label_check"
N_PARTS = 4
SNOW_MIN = 0.3   # 신적설 0.1~0.2cm는 눈이 거의 안 온 것과 비슷해서 눈 근거로 쓰지 않음 (12/2 팀 결정)
ERR_DAYS = 30    # 등록일이 피해 기록일보다 30일 넘게 앞설 때만 오류 의심 (1~30일은 날짜 수정 정도의 작은 차이)
# 칸 이름 바로 위 줄에 넣는 한국어 설명 (엑셀로 볼 때 보기 쉽게). 다시 읽을 때는 pd.read_csv(..., skiprows=1)
KOR = {"date": "날짜", "sido": "시도", "dong_name": "행정동", "dong_code": "동코드", "disaster_id": "재난번호",
       "damage_source": "출처", "damage_flag": "피해Flag", "damage_occurrence": "피해여부",
       "first_record_date": "첫기록일", "days_from_first": "첫기록후일수", "snow_today_cm": "당일신적설",
       "snow_prev3_cm": "3일신적설", "snow_prev7_cm": "7일신적설", "snow_depth_cm": "적설심",
       "reg_date": "등록일", "reg_gap_days": "등록차이일", "warn_start": "특보시작", "warn_end": "특보끝",
       "warn_position": "특보위치", "nation_first_date": "전국첫기록일", "damage_amount": "피해금액",
       "casualties": "사상자", "private_record_count": "사유시설건수", "highway_accident_count": "고속도로사고수",
       "auto_category": "자동분류", "auto_check": "자동판정", "auto_reason": "판정근거", "check_note": "확인메모"}


def write_with_korean(df, path):
    """첫 줄 한국어 설명, 둘째 줄 칸 이름, 그 아래 값"""
    kor = pd.DataFrame([[KOR.get(c, c) for c in df.columns]], columns=df.columns)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        kor.to_csv(f, index=False, header=False)
        df.to_csv(f, index=False)
SIDO = {"11": "서울", "21": "부산", "22": "대구", "23": "인천", "24": "광주", "25": "대전", "26": "울산", "29": "세종",
        "31": "경기", "32": "강원", "33": "충북", "34": "충남", "35": "전북", "36": "전남", "37": "경북", "38": "경남", "39": "제주"}


def check(r):
    """자동 판정 제안: (판정, 근거)"""
    pos = str(r["warn_position"])
    after = int(pos.split()[2].replace("일", "")) if pos.startswith("특보 끝") else None
    gap = r["reg_gap_days"]
    small = f", 등록일이 {int(-gap)}일 앞섬(작은 차이)" if pd.notna(gap) and -ERR_DAYS <= gap < 0 else ""
    if r["damage_source"] == "highway":
        return "확인됨", f"고속도로 눈길 사고, 사상자 {int(r['casualties'])}명"
    if pd.notna(gap) and gap < -ERR_DAYS:
        return "오류 의심", f"등록일({r['reg_date']})이 피해 기록일보다 {int(-gap)}일 앞섬"
    if r["snow_today_cm"] >= SNOW_MIN:
        return "확인됨", f"그날 신적설 {r['snow_today_cm']}cm" + small
    if r["snow_depth_cm"] >= 1:
        return "확인됨", f"그날 쌓인 눈 {r['snow_depth_cm']}cm" + small
    if pos == "특보 기간 안":
        return "확인됨", "관측 눈은 적지만 대설 특보 기간 안" + small
    if r["snow_prev7_cm"] >= SNOW_MIN:
        return "확인됨-늦은 등록", f"전날까지 7일 안 신적설 최대 {r['snow_prev7_cm']}cm, 눈 온 뒤 기록" + small
    if after is not None and after <= 3:
        return "확인됨-늦은 등록", f"관측 눈은 없지만 {pos}" + small
    if gap == 0 and after is not None and after <= 30:
        return "확인됨-늦은 등록", f"피해 기록일 = 등록일, {pos} (등록일이 피해일로 들어간 것으로 보임)"
    why = ["7일 안 눈 없음", pos if pos else "특보 정보 없음"]
    if gap == 0:
        why.append("피해 기록일 = 등록일")
    return "확인 불가", ", ".join(why) + small


def add_auto(c):
    """눈·특보·등록일 칸으로 auto_category, auto_check, auto_reason을 붙임"""
    filled = c.fillna({"snow_today_cm": 0, "snow_prev3_cm": 0, "snow_prev7_cm": 0, "snow_depth_cm": 0})
    c["auto_category"] = filled.apply(category, axis=1)
    ck = filled.apply(check, axis=1)
    c["auto_check"] = ck.str[0]
    c["auto_reason"] = ck.str[1]
    return c


def show_disaster(s):
    """엑셀이 2024-11 같은 재난번호를 날짜(Nov-24)로 바꾸지 않게 '2024-11호'로 표시 (확인 파일에서만)"""
    return s.fillna("").map(lambda v: ";".join(f"{d}호" for d in v.split(";")) if v else "")


def category(r):
    if r["damage_source"] == "highway":
        return "H 고속도로 눈길 사고"
    snow_now = r["snow_today_cm"] >= SNOW_MIN
    p3 = r["snow_prev3_cm"] >= SNOW_MIN
    p7 = r["snow_prev7_cm"] >= SNOW_MIN
    if r["damage_occurrence"] == 1:
        if snow_now:
            return "A 피해 시작일, 그날 눈 옴"
        if p3:
            return "B 피해 시작일, 1~3일 전 눈 (늦게 기록됐을 수 있음)"
        if p7:
            return "C 피해 시작일, 4~7일 전 눈 (늦게 기록됐을 수 있음)"
        return "D 피해 시작일, 7일 안 눈 없음 (확인 필요)"
    if r["days_from_first"] > 30:
        return "G 같은 재난 첫 기록보다 30일 넘게 뒤 (늦은 등록, 확인 필요)"
    if snow_now or p7:
        return "E 같은 재난 뒤 기록, 7일 안 눈 있음"
    return "F 같은 재난 뒤 기록, 7일 안 눈 없음 (늦은 등록으로 보임)"


def main():
    lab = pd.read_csv(D / "labels/label_daily.csv", encoding="utf-8-sig",
                      dtype={"dong_code": str, "disaster_id": str, "damage_source": str, "first_of_disaster": str})
    lab["date"] = pd.to_datetime(lab["date"])
    f = pd.read_parquet(D / "features_daily.parquet", columns=["dong_code", "date", "new_snow_day", "snow_depth_max"])
    f["dong_code"] = f["dong_code"].astype(str)
    f["date"] = pd.to_datetime(f["date"])
    t = lab[["dong_code", "date"]].merge(f, on=["dong_code", "date"], how="left").sort_values(["dong_code", "date"])
    g = t.groupby("dong_code")["new_snow_day"]
    prev = pd.concat({k: g.shift(k) for k in range(1, 8)}, axis=1)
    t["snow_prev3_cm"] = prev[[1, 2, 3]].max(axis=1)
    t["snow_prev7_cm"] = prev.max(axis=1)
    t = t.rename(columns={"new_snow_day": "snow_today_cm", "snow_depth_max": "snow_depth_cm"})

    c = lab[lab["damage_flag"] == 1].merge(t, on=["dong_code", "date"], how="left")
    c["disaster_id"] = c["disaster_id"].fillna("")
    c["damage_source"] = c["damage_source"].fillna("")
    # 같은 재난번호 × 행정동의 첫 기록일
    ex = c[c["disaster_id"] != ""].assign(did=lambda x: x["disaster_id"].str.split(";")).explode("did")
    first = ex.groupby(["dong_code", "did"])["date"].min().rename("first").reset_index()
    ex = ex.merge(first, on=["dong_code", "did"])
    fr = ex.groupby(["dong_code", "date"])["first"].min()
    c = c.merge(fr.rename("first_record_date").reset_index(), on=["dong_code", "date"], how="left")
    c["first_record_date"] = c["first_record_date"].fillna(c["date"])
    c["days_from_first"] = (c["date"] - c["first_record_date"]).dt.days
    for k in ["snow_today_cm", "snow_depth_cm", "snow_prev3_cm", "snow_prev7_cm"]:
        c[k] = c[k].round(1)
    # 최초 등록일 (그날 그 동 기록 중 가장 이른 등록일)
    pf = pd.read_csv(Path("data/gold/labels/label_private_facility.csv"),
                     dtype={"admin_dong_code": str, "damage_date": str, "label_available_at": str})
    pf = pf[pf["label_status"] == "observed"]
    pf["date"] = pd.to_datetime(pf["damage_date"], format="%Y%m%d")
    pf["reg"] = pd.to_datetime(pf["label_available_at"].str[:8], format="%Y%m%d", errors="coerce")
    reg = pf.groupby(["admin_dong_code", "date"])["reg"].min().rename("reg").reset_index().rename(
        columns={"admin_dong_code": "dong_code"})
    c = c.merge(reg, on=["dong_code", "date"], how="left")
    c["reg_gap_days"] = (c["reg"] - c["date"]).dt.days
    c["reg_date"] = c["reg"].dt.strftime("%Y-%m-%d").fillna("")
    # 재난번호의 대설 특보 기간, 전국 첫 기록일 (여러 재난번호면 가장 이른 시작 ~ 가장 늦은 끝)
    per = pd.read_csv(Path("data/gold/reference/disaster_event_period.csv"), parse_dates=["period_start", "period_end"])
    per = per[per["period_start"].notna()][["disaster_id", "period_start", "period_end"]]
    nat = ex.groupby("did")["date"].min().rename("nf")
    ex2 = ex[["dong_code", "date", "did"]].merge(per, left_on="did", right_on="disaster_id", how="left")
    ex2 = ex2.merge(nat, left_on="did", right_index=True, how="left")
    w = ex2.groupby(["dong_code", "date"]).agg(ws=("period_start", "min"), we=("period_end", "max"), nf=("nf", "min")).reset_index()
    c = c.merge(w, on=["dong_code", "date"], how="left")
    ws, we = c["ws"].dt.normalize(), c["we"].dt.normalize()
    pos = pd.Series("", index=c.index)
    pos[c["ws"].isna()] = "특보 없음"
    pos[c["ws"].notna() & (c["date"] < ws)] = "특보 시작 " + (ws - c["date"]).dt.days.astype("Int64").astype(str) + "일 전"
    pos[c["ws"].notna() & (c["date"] >= ws) & (c["date"] <= we)] = "특보 기간 안"
    after = c["ws"].notna() & (c["date"] > we)
    pos[after] = "특보 끝 " + (c["date"] - we).dt.days.astype("Int64").astype(str) + "일 뒤"
    pos[c["damage_source"] == "highway"] = ""
    c["warn_position"] = pos
    c["warn_start"] = c["ws"].dt.strftime("%Y-%m-%d %H:%M").fillna("")
    c["warn_end"] = c["we"].dt.strftime("%Y-%m-%d %H:%M").fillna("")
    c["nation_first_date"] = c["nf"].dt.strftime("%Y-%m-%d").fillna("")

    c = add_auto(c)
    c["sido"] = c["dong_code"].str[:2].map(SIDO)
    c["check_note"] = ""
    for k in ["date", "first_record_date"]:
        c[k] = c[k].dt.strftime("%Y-%m-%d")
    cols = ["date", "sido", "dong_name", "dong_code", "disaster_id", "damage_source",
            "damage_flag", "damage_occurrence", "first_record_date", "days_from_first",
            "snow_today_cm", "snow_prev3_cm", "snow_prev7_cm", "snow_depth_cm",
            "reg_date", "reg_gap_days", "warn_start", "warn_end", "warn_position", "nation_first_date",
            "damage_amount", "casualties", "private_record_count", "highway_accident_count",
            "auto_category", "auto_check", "auto_reason", "check_note"]
    c = c[cols].sort_values(["disaster_id", "sido", "dong_code", "date"])

    # 같은 재난번호(첫 번호)·시군구 묶음을 행 수가 비슷하도록 4개로 나눔
    c["grp"] = (c["disaster_id"].str.split(";").str[0].replace("", "고속도로") + " / " + c["sido"]
                + " " + c["dong_code"].str[:5])
    sizes = c.groupby("grp").size().sort_values(ascending=False)
    load, part = np.zeros(N_PARTS, int), {}
    for grp, n in sizes.items():
        i = int(load.argmin())
        part[grp], load[i] = i + 1, load[i] + n
    c["part"] = c["grp"].map(part)

    OUT.mkdir(parents=True, exist_ok=True)
    c["disaster_id"] = show_disaster(c["disaster_id"])
    write_with_korean(c[cols], OUT / "정답확인_전체.csv")
    for i in range(1, N_PARTS + 1):
        write_with_korean(c.loc[c["part"] == i, cols], OUT / f"정답확인_{i}.csv")
    rng = c.groupby(["part", "grp"]).size().rename("행 수").reset_index()
    rng.to_csv(OUT / "나눈_범위.csv", index=False, encoding="utf-8-sig")

    print(f"확인할 행 (피해 Flag 1): {len(c):,}")
    print(c["auto_category"].value_counts().sort_index().to_string())
    print()
    print(pd.crosstab(c["auto_category"].str[0], c["auto_check"]).to_string())
    print()
    print(c.groupby("part").agg(행수=("date", "size"), 묶음=("grp", "nunique")).to_string())
    print(f"\n→ {OUT}/정답확인_1~{N_PARTS}.csv (check_note 칸에 설명을 씀)")


if __name__ == "__main__":
    main()
