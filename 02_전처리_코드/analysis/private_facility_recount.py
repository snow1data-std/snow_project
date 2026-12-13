"""
사유시설 피해 다시 세기 (수정 이력 정리 규칙 적용, 11/18)

규칙:
    - 대설(MSTN_TYPE_CD = 1002), 피해일자(DMG_YMD) 2024~2025년
    - 같은 피해의 수정 이력이 이력번호(DAM_HSTRY_SN)별로 따로 들어 있음
      → 키 6칸(MSTN_YR, MSTN_TYPE_CD, MSTN_SN, RGN_CD, VCTM_SN, DAM_SN)마다 이력번호가 가장 큰 줄 하나만
      → 그 줄의 유효구분(VLD_DTIN_SPTR)이 D(삭제)면 제외
    - 비교용으로 전 규칙(키 7칸, D만 제외) 결과도 함께 셈
    - 금액 단위 천원, label_available_at 은 같은 피해 첫 이력의 FRST_REG_DT

사용법 (.venv 켜고 snow_project 폴더에서):
    python src/analysis/private_facility_recount.py

저장:
    docs/analysis/private_facility_recount.txt
"""
import collections
import csv
import glob
import gzip
import json
import statistics
from datetime import datetime, timedelta
from pathlib import Path

SRC = Path("data/bronze/labels/private_facility")
CROSSWALK = Path("data/silver/mapping/mois_sgis_crosswalk.csv")
EPISODES = Path("docs/analysis/warning_episodes.csv")
OUT = Path("docs/analysis/private_facility_recount.txt")
K6 = ["MSTN_YR", "MSTN_TYPE_CD", "MSTN_SN", "RGN_CD", "VCTM_SN", "DAM_SN"]


def find_rows(o):
    if isinstance(o, list) and o and isinstance(o[0], dict):
        return o
    if isinstance(o, dict):
        for v in o.values():
            r = find_rows(v)
            if r is not None:
                return r
    return None


def ymd(r):
    return str(r.get("DMG_YMD") or "").replace("-", "").replace("/", "")[:8]


def key6(r):
    return tuple(str(r[k]) for k in K6)


def hstry(r):
    return int(r.get("DAM_HSTRY_SN") or 0)


def num(v):
    return float(v or 0)


def main():
    lines = []
    p = lambda *a: (print(*a), lines.append(" ".join(str(x) for x in a)))

    total, rows = 0, []
    for f in sorted(glob.glob(str(SRC / "page_*.json.gz"))):
        page = find_rows(json.load(gzip.open(f))) or []
        total += len(page)
        rows += [r for r in page if str(r.get("MSTN_TYPE_CD")) == "1002" and ymd(r)[:4] in ("2024", "2025")]
    p(f"전체 원본 행 {total:,} / 2024~2025 대설 행 {len(rows):,}")
    p("유효구분 (원본 행):", dict(collections.Counter(r["VLD_DTIN_SPTR"] for r in rows)))

    # 전 규칙: 키 7칸 마다 최종수정일 최신, D 제외
    old = {}
    for r in rows:
        k = key6(r) + (str(r["DAM_HSTRY_SN"]),)
        if k not in old or str(r["LAST_MDFCN_DT"]) > str(old[k]["LAST_MDFCN_DT"]):
            old[k] = r
    old = [r for r in old.values() if r["VLD_DTIN_SPTR"] != "D"]

    # 새 규칙: 키 6칸 마다 이력번호 최대, D 제외 / 첫 등록일시는 모든 이력 중 가장 이른 것
    latest, first_reg = {}, {}
    for r in rows:
        k = key6(r)
        if k not in latest or hstry(r) > hstry(latest[k]):
            latest[k] = r
        fr = str(r["FRST_REG_DT"])
        if k not in first_reg or fr < first_reg[k]:
            first_reg[k] = fr
    new = [r for r in latest.values() if r["VLD_DTIN_SPTR"] != "D"]
    p(f"피해 건(키 6칸) {len(latest):,} / 최신 이력이 D {len(latest) - len(new):,} / 남은 피해 {len(new):,}")
    p("이력 수 분포:", collections.Counter(collections.Counter(key6(r) for r in rows).values()).most_common(8))

    cw = {}
    with CROSSWALK.open(encoding="utf-8-sig") as fp:
        for c in csv.DictReader(fp):
            o = num(c["overlap_ratio"])
            if c["mois_code"] not in cw or o > cw[c["mois_code"]][1]:
                cw[c["mois_code"]] = (c["admin_dong_code"], o)

    def summary(X, name, first=None):
        dong = [cw.get(str(r["DAM_RGN_DONG_CD"]), (None,))[0] for r in X]
        dd = {(d, ymd(r)) for d, r in zip(dong, X) if d}
        fc = lambda code: [r for r in X if str(r["FCLT_SE_CD"]).strip() == code]
        persons = lambda code: len({(r["MSTN_YR"], r["MSTN_SN"], r["RGN_CD"], r["VCTM_SN"]) for r in fc(code)})
        p(f"\n[{name}]")
        p(f"  피해 {len(X):,} / 행정동 연결 실패 {sum(d is None for d in dong):,} / 행정동×일 {len(dd):,} / "
          f"행정동 {len({d for d, _ in dd}):,} / 재난번호 {len({(r['MSTN_YR'], r['MSTN_SN']) for r in X})}")
        p(f"  인명: 사망 {persons('35010100')} / 실종 {persons('35010200')} / 부상 {persons('35010300')}")
        dead_by_year = collections.Counter(ymd(r)[:4] for r in fc("35010100"))
        p(f"  사망 연도별: {dict(dead_by_year)}")
        p(f"  생계지원 {sum(str(r['TASK_SE_CD']) == '35030000' for r in X):,}건 / 이재민 있는 건 "
          f"{sum(num(r['DSSTR_CNT']) > 0 for r in X):,} (합 {sum(num(r['DSSTR_CNT']) for r in X):,.0f}명)")
        by_year = collections.defaultdict(float)
        for r in X:
            by_year[ymd(r)[:4]] += num(r["CFMTN_DMG_AMT"])
        p("  확정 피해금액(억원, 원천 천원):", {y: round(v / 1e5, 1) for y, v in sorted(by_year.items())})
        if first:
            lag = sorted((datetime.strptime(first[key6(r)][:10], "%Y/%m/%d") - datetime.strptime(ymd(r), "%Y%m%d")).days
                         for r in X)
            p(f"  첫 등록까지 걸린 날: 중앙값 {statistics.median(lag)}일, 90% {lag[int(len(lag) * .9)]}일")
        return dd

    summary(old, "전 규칙 (키 7칸, D 제외)")
    dd = summary(new, "새 규칙 (키 6칸 최신 이력, D 제외)", first_reg)

    if EPISODES.exists():
        with EPISODES.open(encoding="utf-8-sig") as fp:
            ep = [(datetime.fromisoformat(e["start"]).date(), datetime.fromisoformat(e["end"]).date())
                  for e in csv.DictReader(fp)]
        days = [datetime.strptime(d, "%Y%m%d").date() for _, d in dd]
        in1 = sum(any(s - timedelta(days=1) <= d <= e + timedelta(days=1) for s, e in ep) for d in days)
        in7 = sum(any(s - timedelta(days=1) <= d <= e + timedelta(days=7) for s, e in ep) for d in days)
        p(f"\n행정동×일 중 특보 사건 ±1일 {in1 / len(days):.1%}, 사건 뒤 7일까지 {in7 / len(days):.1%} (전국 사건 기간 기준)")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n저장: {OUT}")


if __name__ == "__main__":
    main()
