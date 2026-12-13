"""
사유시설 피해금액 검증 (물적 피해 금액을 주 Label로 쓰기 위한 확인, 11/18)

하는 일:
    - private_facility_recount.py 와 같은 규칙으로 피해를 정리 (키 6칸 최신 이력, D 제외)
    - 금액 = 확정 피해금액 CFMTN_DMG_AMT (원천 단위 천원)
    - 소상공인(업무구분 45xxxxxx) 포함/제외 금액 비교 (재해연보 피해액에는 소상공인 금액이 없음)
    - 재난번호별 금액, 피해일자 분포, 시도별 금액
    - 재난 2024-22(11.26~28 대설)를 2024 재해연보 사유시설 피해액(시도별)과 대조
    - 다른 재난번호와 같은 피해(행정동, 시설, 물량, 금액이 같음)가 다시 들어간 건 찾기
    - 행정동 × 재난 단위 금액 분포
    - 최종 규칙(확정 S만, 소상공인·중복·확인 안 되는 재난번호 제외) 적용 합계

사용법 (.venv 켜고 snow_project 폴더에서):
    python src/analysis/private_facility_amount_check.py

저장:
    docs/analysis/private_facility_amount_check.txt

주의: 원본의 비고(RMRK) 칸에는 개인 이름이 있어 읽지도 저장하지도 않음
"""
import collections
import glob
import gzip
import json
from pathlib import Path

SRC = Path("data/bronze/labels/private_facility")
OUT = Path("docs/analysis/private_facility_amount_check.txt")
K6 = ["MSTN_YR", "MSTN_TYPE_CD", "MSTN_SN", "RGN_CD", "VCTM_SN", "DAM_SN"]
KEEP = K6 + ["DAM_HSTRY_SN", "VLD_DTIN_SPTR", "PRGRS_STTS", "DMG_YMD", "DAM_RGN_DONG_CD", "TASK_SE_CD", "FCLT_SE_CD",
             "CFMTN_DMG_AMT", "CFMTN_DMG_QOM", "FRST_REG_DT"]
SIDO = {"11": "서울", "26": "부산", "27": "대구", "28": "인천", "29": "광주", "30": "대전", "31": "울산", "36": "세종",
        "41": "경기", "42": "강원", "51": "강원", "43": "충북", "44": "충남", "45": "전북", "52": "전북", "46": "전남",
        "47": "경북", "48": "경남", "50": "제주"}
# 2024 재해연보 11.26~28 대설 사유시설 피해액 (백만원 → 억원), 2024.12.16 NDMS 입력 기준
YEARBOOK_2024_22 = {"합계": 4449.09, "경기": 3859.72, "충북": 275.16, "충남": 165.35, "강원": 73.23, "전북": 61.76,
                    "인천": 7.72, "서울": 1.95, "경남": 4.20}


def find_rows(o):
    if isinstance(o, list) and o and isinstance(o[0], dict):
        return o
    if isinstance(o, dict):
        for v in o.values():
            r = find_rows(v)
            if r is not None:
                return r
    return None


def main():
    lines = []
    p = lambda *a: (print(*a), lines.append(" ".join(str(x) for x in a)))
    num = lambda v: float(v or 0)
    ymd = lambda r: str(r.get("DMG_YMD") or "")[:8]
    eok = lambda v: round(v / 1e5, 1)          # 천원 → 억원
    is_45 = lambda r: str(r["TASK_SE_CD"]).startswith("45")

    rows = []
    for f in sorted(glob.glob(str(SRC / "page_*.json.gz"))):
        for r in find_rows(json.load(gzip.open(f))) or []:
            if str(r.get("MSTN_TYPE_CD")) == "1002" and ymd(r)[:4] in ("2024", "2025"):
                rows.append({k: r.get(k) for k in KEEP})
    latest = {}
    for r in rows:
        k = tuple(str(r[c]) for c in K6)
        if k not in latest or int(r["DAM_HSTRY_SN"] or 0) > int(latest[k]["DAM_HSTRY_SN"] or 0):
            latest[k] = r
    new = [r for r in latest.values() if r["VLD_DTIN_SPTR"] != "D"]
    no45 = [r for r in new if not is_45(r)]
    p(f"정리 후 피해 {len(new):,}건 (소상공인 {len(new) - len(no45):,}건 포함)")

    by_year = collections.defaultdict(lambda: [0.0, 0.0])
    for r in new:
        by_year[ymd(r)[:4]][0 if is_45(r) else 1] += num(r["CFMTN_DMG_AMT"])
    for y, (a45, a) in sorted(by_year.items()):
        p(f"{y}: 소상공인 제외 {eok(a)}억원 / 소상공인 {eok(a45)}억원")

    p("\n[재난번호별, 소상공인 제외]")
    dis = collections.defaultdict(list)
    for r in no45:
        dis[(r["MSTN_YR"], r["MSTN_SN"])].append(r)
    for dn, X in sorted(dis.items(), key=lambda x: -sum(num(r["CFMTN_DMG_AMT"]) for r in x[1]))[:10]:
        dates = collections.Counter(ymd(r) for r in X).most_common(3)
        sido = collections.defaultdict(float)
        for r in X:
            sido[SIDO.get(str(r["DAM_RGN_DONG_CD"])[:2], "?")] += num(r["CFMTN_DMG_AMT"])
        top = {k: eok(v) for k, v in sorted(sido.items(), key=lambda x: -x[1])[:4]}
        p(f"  {dn[0]}-{dn[1]}: {len(X):,}건 {eok(sum(num(r['CFMTN_DMG_AMT']) for r in X))}억원, "
          f"피해일자 {min(ymd(r) for r in X)}~{max(ymd(r) for r in X)} 상위 {dates}, 시도 {top}")

    p("\n[2024-22 vs 2024 재해연보 사유시설 피해액 (억원)]")
    sido = collections.defaultdict(float)
    for r in dis.get(("2024", 22), []):
        sido[SIDO.get(str(r["DAM_RGN_DONG_CD"])[:2], "?")] += num(r["CFMTN_DMG_AMT"])
    sido["합계"] = sum(sido.values())
    for k, yb in YEARBOOK_2024_22.items():
        p(f"  {k}: 우리 {eok(sido.get(k, 0))} / 재해연보 {yb} / 비율 {sido.get(k, 0) / 1e5 / yb:.0%}")

    p("\n[다른 재난번호와 같은 피해 (행정동, 시설, 물량, 금액이 같음)]")
    sig = lambda r: (str(r["DAM_RGN_DONG_CD"]), str(r["FCLT_SE_CD"]).strip(), r["CFMTN_DMG_QOM"], r["CFMTN_DMG_AMT"])
    base = {sig(r) for r in dis.get(("2024", 22), [])}
    for dn, X in sorted(dis.items()):
        if dn == ("2024", 22):
            continue
        dup = [r for r in X if sig(r) in base]
        if len(dup) > 10:
            p(f"  {dn[0]}-{dn[1]}: {len(dup):,}/{len(X):,}건이 2024-22와 같음, "
              f"{eok(sum(num(r['CFMTN_DMG_AMT']) for r in dup))}억원")

    p("\n[최종 규칙: 확정(S)만, 소상공인 제외, 2025-9 중 2024-22와 같은 건 제외, 2024-21·2025-22·2025-24 제외]")
    excl = {("2024", 21), ("2025", 22), ("2025", 24)}
    final = [r for r in no45 if str(r.get("PRGRS_STTS") or "").strip() == "S"
             and (r["MSTN_YR"], r["MSTN_SN"]) not in excl
             and not ((r["MSTN_YR"], r["MSTN_SN"]) == ("2025", 9) and sig(r) in base)]
    fy = collections.defaultdict(float)
    for r in final:
        fy[ymd(r)[:4]] += num(r["CFMTN_DMG_AMT"])
    s22 = sum(num(r["CFMTN_DMG_AMT"]) for r in final if (r["MSTN_YR"], r["MSTN_SN"]) == ("2024", 22))
    p(f"  {len(final):,}건, 연도별(억원) { {y: eok(v) for y, v in sorted(fy.items())} }, 2024-22 {eok(s22)}억원 (재해연보 4,449.1억원)")

    p("\n[행정동(행안부 10자리) × 재난 단위 금액, 소상공인 제외]")
    dd = collections.defaultdict(float)
    for r in no45:
        dd[(str(r["DAM_RGN_DONG_CD"]), r["MSTN_YR"], r["MSTN_SN"])] += num(r["CFMTN_DMG_AMT"])
    v = sorted(dd.values())
    n = len(v)
    p(f"  {n:,}개, 0원 {sum(x == 0 for x in v):,}개, 분위(만원) "
      f"{ {q: round(v[int(n * q)] / 10) for q in (.1, .25, .5, .75, .9, .99)} }, 최대 {eok(v[-1])}억원")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n저장: {OUT}")


if __name__ == "__main__":
    main()
