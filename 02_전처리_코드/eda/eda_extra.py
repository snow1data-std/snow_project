"""
EDA 추가: 고정 자료·팜맵, 피해 시설 종류, 고속도로 눈길 사고, 특보 없던 재난 8개

    python src/eda/eda_extra.py

입력
  data/daily/labels/label_daily.csv              일자 × 행정동 정답 (피해 Flag, 피해 여부)
  data/gold/static/dong_static.csv               행정동 고정 자료 (고도, 농가, 축산, 팜맵, 취약 시설)
  data/gold/labels/label_private_facility.csv    사유시설 피해 (시설 종류 코드)
  data/gold/labels/label_ex_accident.csv         고속도로 사고 전체 (날씨 포함)
  data/gold/reference/disaster_event_period.csv  재난번호별 특보 연결 결과
  data/daily/label_check/정답확인_결합.csv       팀 정답 확인 결과 (피해 기록일의 눈 칸 포함)
  _incoming/자연재난-사유시설피해정보코드.xlsx    시설 종류 코드표
  (있으면) data/daily/2조_ 폭설 피해 정답표/snow_dataset_daily.parquet → 08b, 11b

출력: eda/daily/ 아래
  08_고정자료_피해.csv/png   고정 자료 구간마다 피해 동 비율 (2년 동안 피해 여부 1이 한 번이라도 있는 동)
  08b_고정자료_눈온날.csv    눈 온 날(겨울, 일신적설 1cm 이상)만 놓고 고정 자료 구간마다 피해율 (parquet 필요)
  09_피해시설_종류.csv       사유시설 피해 기록의 시설 종류
  10_고속도로_사고.csv       눈길 사고 vs 다른 날씨 사고, 정답으로 들어간 눈길 사고의 그날 눈
  11_특보없는_재난.csv       특보가 연결되지 않은 재난 8개의 날짜·규모·눈·팀 판정
  11b_특보없는_재난_눈.csv   그 재난 기록일에서 가장 가까운 눈(신적설 1cm 이상)이 며칠 전인지 (parquet 필요)
  요약_추가.txt
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path("eda/daily")
PARQUET = Path("data/daily/2조_ 폭설 피해 정답표/snow_dataset_daily.parquet")
WINTER = [11, 12, 1, 2, 3]
SNOW_MIN = 0.3  # 정답확인과 같은 기준: 신적설 0.3cm 이상이면 눈 있음
# 고정 자료: (칸, 한국어 이름, 구간 방식)  "q" = 5등분, 리스트 = 직접 정한 구간
STATIC = [
    ("farm_household_count", "농가 수(가구)", "q"),
    ("farmmap_facility_area_m2", "팜맵 시설 면적(㎡, 비닐하우스 등)", [-1, 0, 10_000, 100_000, 500_000, np.inf]),
    ("farmmap_facility_share", "팜맵 시설 비율(농지 중 시설)", "q"),
    ("farmmap_farmland_area_m2", "팜맵 농지 면적(㎡)", "q"),
    ("livestock_farm_count", "축산 농가 수", [-1, 0, 10, 50, 100, np.inf]),
    ("elevation_mean_m", "평균 고도(m)", "q"),
    ("snow_vulnerable_count", "대설 취약 시설 수", [-1, 0, 1, np.inf]),
    ("icing_vulnerable_count", "결빙 취약 구간 수", [-1, 0, 1, 3, np.inf]),
]
SIDO = {"11": "서울", "21": "부산", "22": "대구", "23": "인천", "24": "광주", "25": "대전", "26": "울산", "29": "세종",
        "31": "경기", "32": "강원", "33": "충북", "34": "충남", "35": "전북", "36": "전남", "37": "경북", "38": "경남", "39": "제주"}
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def set_font():
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for f in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
        if f in have:
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False


def bins(s, how):
    """값을 구간으로 나눔. 'q'는 5등분(같은 값이 많으면 구간 수가 줄어듦)"""
    if how == "q":
        return pd.qcut(s, 5, duplicates="drop")
    return pd.cut(s, how)


COUNT = {"livestock_farm_count", "snow_vulnerable_count", "icing_vulnerable_count"}  # 정수 개수 (구간을 1 ~ 10 식으로 표시)


def label_of(iv, how, col=""):
    if pd.isna(iv):
        return "결측"
    lo, hi = iv.left, iv.right
    if how != "q" and lo < 0 and hi == 0:
        return "0"
    if col in COUNT and how != "q":
        a = int(lo) + 1
        if np.isinf(hi):
            return f"{a} 이상"
        return f"{a}" if a == int(hi) else f"{a} ~ {int(hi)}"
    if np.isinf(hi):
        return f"{lo:,.0f} 초과" if lo >= 1 else f"{lo:g} 초과"
    fmt = (lambda v: f"{v:,.0f}") if hi >= 10 else (lambda v: f"{v:.3g}")
    return f"{fmt(max(lo, 0))} ~ {fmt(hi)}"


# ---------------------------------------------------------------- 08 고정 자료
def static_by_dong(lab, st):
    say("[08] 고정 자료와 피해 (행정동 단위, 2년 동안 피해 여부 1이 한 번이라도 있으면 피해 동)")
    per = lab.groupby("dong_code").agg(onset=("damage_occurrence", "sum"), amount=("damage_amount", "sum"))
    d = st.merge(per, left_on="dong_code", right_index=True, how="left").fillna({"onset": 0, "amount": 0})
    d["hit"] = (d["onset"] > 0).astype(int)
    say(f"  행정동 {len(d):,}곳 중 피해 동 {d['hit'].sum():,}곳 ({d['hit'].mean():.1%})")
    rows = []
    for col, name, how in STATIC:
        b = bins(d[col], how)
        g = d.groupby(b, observed=False, dropna=False).agg(n=("hit", "size"), hit=("hit", "sum"),
                                                            onset=("onset", "sum"), amount=("amount", "sum"))
        for iv, r in g.iterrows():
            if r["n"] == 0:
                continue
            rows.append({"변수": col, "이름": name, "구간": label_of(iv, how, col), "행정동 수": int(r["n"]),
                         "피해 동 수": int(r["hit"]), "피해 동 비율%": round(r["hit"] / r["n"] * 100, 1),
                         "동당 피해 여부 1": round(r["onset"] / r["n"], 2),
                         "피해 금액 합(억)": round(r["amount"] / 1e8, 1)})
        rho = d[[col, "onset"]].dropna().corr(method="spearman").iloc[0, 1]
        sub = [x for x in rows if x["변수"] == col and x["구간"] != "결측"]
        say(f"  {name}: 피해 동 비율 {sub[0]['피해 동 비율%']}% → {sub[-1]['피해 동 비율%']}%"
            f" (낮은 구간 → 높은 구간), 동당 피해 수와 순위 상관 {rho:.2f}")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "08_고정자료_피해.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, (col, name, _) in zip(axes.flat, STATIC):
        s = t[(t["변수"] == col) & (t["구간"] != "결측")]
        ax.bar(range(len(s)), s["피해 동 비율%"], color="#4C72B0")
        ax.set_xticks(range(len(s)), s["구간"], rotation=30, ha="right", fontsize=8)
        ax.set_title(name, fontsize=10)
        ax.set_ylabel("피해 동 비율 (%)")
    fig.suptitle("고정 자료 구간별 피해 동 비율 (2024~2025, 피해 여부 1이 한 번이라도 있는 동)")
    fig.tight_layout()
    fig.savefig(OUT / "08_고정자료_피해.png", dpi=120)
    plt.close(fig)
    say()


def static_on_snow_days(day, st):
    """눈 노출을 맞추기 위해 겨울 중 그 동에 일신적설 1cm 이상 온 날만 놓고 봄"""
    say("[08b] 눈 온 날만 놓고 본 고정 자료 (겨울, 그날 일신적설 1cm 이상인 일자 × 행정동)")
    w = day[day["date"].dt.month.isin(WINTER) & (day["new_snow_day"] >= 1)]
    w = w.merge(st, on="dong_code", how="left")
    say(f"  눈 온 날 {len(w):,}행, 피해 여부 1 {int(w['damage_occurrence'].sum()):,}개 ({w['damage_occurrence'].mean():.2%})")
    rows = []
    for col, name, how in STATIC:
        b = bins(w[col], how)
        g = w.groupby(b, observed=False, dropna=False)["damage_occurrence"].agg(["size", "sum"])
        for iv, r in g.iterrows():
            if r["size"] == 0:
                continue
            rows.append({"변수": col, "이름": name, "구간": label_of(iv, how, col), "눈 온 날 행 수": int(r["size"]),
                         "피해 여부 1": int(r["sum"]), "피해율%": round(r["sum"] / r["size"] * 100, 2)})
        sub = [x for x in rows if x["변수"] == col and x["구간"] != "결측"]
        say(f"  {name}: 피해율 {sub[0]['피해율%']}% → {sub[-1]['피해율%']}%")
    pd.DataFrame(rows).to_csv(OUT / "08b_고정자료_눈온날.csv", index=False, encoding="utf-8-sig")
    say()


# ---------------------------------------------------------------- 09 시설 종류
def facility_types(pf):
    say("[09] 사유시설 피해 기록의 시설 종류 (업무구분 코드, 피해 건수 기준)")
    code = pd.read_excel("_incoming/자연재난-사유시설피해정보코드.xlsx", sheet_name=1)
    code.columns = [str(c).split("\n")[0] for c in code.columns]
    name = code.drop_duplicates("TASK_SE_CD").set_index("TASK_SE_CD")["TASK_SE_NM"]
    mao = code.drop_duplicates("TASK_SE_CD").set_index("TASK_SE_CD")["MAO_NM"]
    x = pf[["facility_type", "damage_amount_krw"]].copy()
    x = x.assign(ft=x["facility_type"].fillna("").str.split(";")).explode("ft")
    x = x[x["ft"] != ""]
    x["code"] = x["ft"].str.split(":").str[0].astype(int)
    x["n"] = x["ft"].str.split(":").str[1].astype(int)
    g = x.groupby("code")["n"].sum().sort_values(ascending=False).rename("피해 건수").to_frame()
    g["시설 종류"] = g.index.map(name).fillna("(코드표에 없음)")
    g["부처"] = g.index.map(mao).fillna("")
    g["비율%"] = (g["피해 건수"] / g["피해 건수"].sum() * 100).round(1)
    g = g.reset_index()[["code", "부처", "시설 종류", "피해 건수", "비율%"]]
    g.to_csv(OUT / "09_피해시설_종류.csv", index=False, encoding="utf-8-sig")
    say(f"  전체 {int(g['피해 건수'].sum()):,}건")
    for _, r in g.head(8).iterrows():
        say(f"  {r['시설 종류']} ({r['부처']}): {r['피해 건수']:,}건 ({r['비율%']}%)")
    say()


# ---------------------------------------------------------------- 10 고속도로
def highway(ex, chk):
    say("[10] 고속도로 사고 (한국도로공사, 2024~2025)")
    ex = ex.copy()
    for c in ["casualty_count", "deaths_count", "injured_count", "accident_count"]:
        ex[c] = pd.to_numeric(ex[c], errors="coerce").fillna(0)
    ex["snow"] = ex["is_snow_weather"].astype(str).str.lower() == "true"
    ex["month"] = ex["accident_at"].astype(str).str[4:6].astype(int)
    rows = []
    for k, g in [("눈길(날씨 = 눈)", ex[ex["snow"]]), ("다른 날씨", ex[~ex["snow"]])]:
        rows.append({"구분": k, "사고 수": len(g), "사상자": int(g["casualty_count"].sum()),
                     "사고당 사상자": round(g["casualty_count"].mean(), 2),
                     "사상자 있는 사고": int((g["casualty_count"] > 0).sum()),
                     "사망자": int(g["deaths_count"].sum()),
                     "겨울(11~3월) 사고 비율%": round(g["month"].isin(WINTER).mean() * 100, 1)})
    t = pd.DataFrame(rows)
    snow = ex[ex["snow"]]
    say(f"  전체 {len(ex):,}건 중 눈길 사고 {len(snow)}건 ({len(snow) / len(ex):.1%}), "
        f"그중 사상자 있는 사고 {int((snow['casualty_count'] > 0).sum())}건 → 정답에 들어감")
    for _, r in t.iterrows():
        say(f"  {r['구분']}: {r['사고 수']:,}건, 사고당 사상자 {r['사고당 사상자']}, 사망 {r['사망자']}, "
            f"겨울 비율 {r['겨울(11~3월) 사고 비율%']}%")
    say("  눈길 사고 원인 상위: " + ", ".join(f"{k} {v}" for k, v in snow["cause"].value_counts().head(4).items()))
    say("  눈길 사고 노선 상위: " + ", ".join(f"{k} {v}" for k, v in snow["route"].value_counts().head(4).items()))

    # 정답으로 들어간 고속도로 피해 날(일자 × 행정동)의 그 동 눈
    h = chk[chk["damage_source"].isin(["highway", "both"])].copy()
    for c in ["snow_today_cm", "snow_prev7_cm", "snow_depth_cm"]:
        h[c] = pd.to_numeric(h[c], errors="coerce").fillna(0)
    n = len(h)
    s_today = (h["snow_today_cm"] >= SNOW_MIN).mean() * 100
    s_7 = ((h["snow_today_cm"] >= SNOW_MIN) | (h["snow_prev7_cm"] >= SNOW_MIN)).mean() * 100
    s_dep = (h["snow_depth_cm"] >= 1).mean() * 100
    none = ((h["snow_today_cm"] < SNOW_MIN) & (h["snow_prev7_cm"] < SNOW_MIN) & (h["snow_depth_cm"] < 1)).sum()
    say(f"  정답에 들어간 고속도로 피해 날 {n}개 (사유시설과 같은 날·같은 동 {int((h['damage_source'] == 'both').sum())}개)")
    say(f"    그날 신적설 있음 {s_today:.1f}%, 그날~7일 안 신적설 {s_7:.1f}%, 그날 쌓인 눈 1cm 이상 {s_dep:.1f}%, "
        f"눈 근거 전혀 없음 {none}개")
    t2 = pd.DataFrame([{"구분": "정답에 들어간 고속도로 피해 날", "사고 수": n,
                        "그날 신적설 있음%": round(s_today, 1), "7일 안 신적설 있음%": round(s_7, 1),
                        "쌓인 눈 1cm 이상%": round(s_dep, 1), "눈 근거 없음": int(none)}])
    month = snow.groupby(snow["accident_at"].astype(str).str[:6]).size().rename("눈길 사고 수").reset_index()
    month.columns = ["연월", "눈길 사고 수"]
    with open(OUT / "10_고속도로_사고.csv", "w", encoding="utf-8-sig", newline="") as f:
        f.write("[눈길 사고 vs 다른 날씨 사고]\n")
        t.to_csv(f, index=False)
        f.write("\n[정답에 들어간 고속도로 피해 날의 그 동 눈]\n")
        t2.to_csv(f, index=False)
        f.write("\n[눈길 사고 월별]\n")
        month.to_csv(f, index=False)
    say()


# ---------------------------------------------------------------- 11 특보 없는 재난
def no_warning(per, chk):
    say("[11] 특보가 연결되지 않은 재난 8개 (피해일 30일 안에 피해 지역과 맞는 대설 특보 없음)")
    p = per[per["period_method"] == "excluded_no_warning"].copy()
    ids = p["disaster_id"].tolist()
    c = chk.copy()
    c["did"] = c["disaster_id"].str.replace("호", "", regex=False).str.split(";")
    c = c.explode("did")
    c = c[c["did"].isin(ids)]
    for col in ["snow_today_cm", "snow_prev7_cm", "snow_depth_cm"]:
        c[col] = pd.to_numeric(c[col], errors="coerce").fillna(0)
    c["snow_any7"] = (c["snow_today_cm"] >= SNOW_MIN) | (c["snow_prev7_cm"] >= SNOW_MIN) | (c["snow_depth_cm"] >= 1)
    g = c.groupby("did").agg(rows=("date", "size"), onset=("damage_occurrence", lambda s: (s == "1").sum()),
                             snow_today=("snow_today_cm", lambda s: round((s >= SNOW_MIN).mean() * 100, 1)),
                             snow_7=("snow_any7", lambda s: round(s.mean() * 100, 1)),
                             sido=("sido", lambda s: ", ".join(s.value_counts().index[:3])),
                             ok=("check_result", lambda s: int(s.isin(["확인됨", "확인됨-늦은 등록"]).sum())),
                             unk=("check_result", lambda s: int((s == "확인 불가").sum())),
                             err=("check_result", lambda s: int((s == "오류 의심").sum())))
    t = p.merge(g, left_on="disaster_id", right_index=True, how="left")
    t = t[["disaster_id", "first_damage_date", "center_damage_date", "last_damage_date", "damage_amount_eok",
           "damage_dongs", "link_status", "sido", "rows", "onset", "snow_today", "snow_7", "ok", "unk", "err"]]
    t.columns = ["재난번호", "첫 피해일", "피해 최대일", "마지막 피해일", "피해 금액(억)", "피해 동 수", "특보 연결",
                 "주요 시도", "피해 Flag 1 행", "피해 여부 1 행", "그날 신적설 있음%", "7일 안 눈 있음%",
                 "확인됨·늦은 등록", "확인 불가", "오류 의심"]
    t.to_csv(OUT / "11_특보없는_재난.csv", index=False, encoding="utf-8-sig")
    tot = t["피해 Flag 1 행"].sum()
    say(f"  8개 재난: 피해 Flag 1 {tot}행 (전체 3,516행의 {tot / 3516:.1%}), 피해 여부 1 {t['피해 여부 1 행'].sum()}행, "
        f"피해 금액 {t['피해 금액(억)'].astype(float).sum():.1f}억")
    for _, r in t.iterrows():
        say(f"  {r['재난번호']}: {r['첫 피해일']} ~ {r['마지막 피해일']}, {r['피해 금액(억)']}억, {r['주요 시도']}, "
            f"{r['피해 Flag 1 행']}행, 그날 눈 {r['그날 신적설 있음%']}%, 7일 안 눈 {r['7일 안 눈 있음%']}%, "
            f"확인 불가 {r['확인 불가']}행")
    say()
    return ids


def no_warning_snow(day, chk, ids):
    """특보 없는 재난 기록일에서 그 동에 가장 가까운 눈(신적설 1cm 이상)이 며칠 전인지 (60일까지)"""
    say("[11b] 특보 없는 재난 기록일 → 그 동에 가장 가까운 눈(신적설 1cm 이상)은 며칠 전")
    c = chk.copy()
    c["did"] = c["disaster_id"].str.replace("호", "", regex=False).str.split(";")
    c = c.explode("did")
    c = c[c["did"].isin(ids)][["did", "date", "dong_code"]].drop_duplicates()
    c["date"] = pd.to_datetime(c["date"])
    snow = day.loc[day["new_snow_day"] >= 1, ["dong_code", "date"]]
    m = c.merge(snow.rename(columns={"date": "sdate"}), on="dong_code", how="left")
    m["gap"] = (m["date"] - m["sdate"]).dt.days
    m = m[(m["gap"] >= 0) & (m["gap"] <= 60)]
    near = m.groupby(["did", "date", "dong_code"])["gap"].min()
    c = c.merge(near.rename("days_since_snow").reset_index(), on=["did", "date", "dong_code"], how="left")
    b = pd.cut(c["days_since_snow"], [-1, 0, 3, 7, 30, 60], labels=["그날", "1~3일 전", "4~7일 전", "8~30일 전", "31~60일 전"])
    c["구간"] = b.cat.add_categories("60일 안 없음").fillna("60일 안 없음")
    t = pd.crosstab(c["did"], c["구간"]).reindex(columns=["그날", "1~3일 전", "4~7일 전", "8~30일 전", "31~60일 전", "60일 안 없음"], fill_value=0)
    t.to_csv(OUT / "11b_특보없는_재난_눈.csv", encoding="utf-8-sig")
    say(t.to_string())
    say()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    set_font()
    lab = pd.read_csv("data/daily/labels/label_daily.csv", encoding="utf-8-sig", dtype={"dong_code": str},
                      usecols=["date", "dong_code", "damage_occurrence", "damage_amount"])
    st = pd.read_csv("data/gold/static/dong_static.csv", encoding="utf-8-sig", dtype={"admin_dong_code": str})
    st = st.rename(columns={"admin_dong_code": "dong_code"})[["dong_code"] + [c for c, _, _ in STATIC]]
    pf = pd.read_csv("data/gold/labels/label_private_facility.csv", encoding="utf-8-sig", dtype=str)
    pf["damage_amount_krw"] = pd.to_numeric(pf["damage_amount_krw"], errors="coerce")
    ex = pd.read_csv("data/gold/labels/label_ex_accident.csv", encoding="utf-8-sig", dtype=str)
    per = pd.read_csv("data/gold/reference/disaster_event_period.csv", encoding="utf-8-sig", dtype=str)
    chk = pd.read_csv("data/daily/label_check/정답확인_결합.csv", encoding="utf-8-sig", skiprows=1, dtype=str,
                      keep_default_na=False)

    static_by_dong(lab, st)
    facility_types(pf)
    highway(ex, chk)
    ids = no_warning(per, chk)

    try:
        day = pd.read_parquet(PARQUET, columns=["date", "dong_code", "new_snow_day", "damage_occurrence"])
    except Exception as e:  # pyarrow가 없는 환경
        say(f"[08b, 11b] parquet를 읽지 못해 건너뜀 ({type(e).__name__}) → pyarrow가 있는 환경에서 다시 실행")
        day = None
    if day is not None:
        day["date"] = pd.to_datetime(day["date"])
        day["dong_code"] = day["dong_code"].astype(str)
        static_on_snow_days(day, st)
        no_warning_snow(day, chk, ids)

    (OUT / "요약_추가.txt").write_text("\n".join(lines), encoding="utf-8-sig")


if __name__ == "__main__":
    main()
