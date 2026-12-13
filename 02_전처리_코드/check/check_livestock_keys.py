"""
축산업 인허가 수집분 점검 (11/28): 농장 관리번호(MNG_NO) 기준 중복·누락

왜: 수집 중(11/27 23시 ~ 11/28 11시) 전체 건수가 199,799 → 199,805 로 늘어,
    중간에 끼어든 행 때문에 페이지가 밀렸을 수 있음 (사유시설 피해와 같은 종류의 문제)
    - 밀리면: 같은 농장이 두 페이지에 나옴(중복) + 어떤 농장은 아예 안 받아짐(누락)

출력: data/bronze/reference/livestock_farms/_check/key_check.txt  (요약)
      data/bronze/reference/livestock_farms/_check/duplicates.csv (중복 농장과 나온 페이지)

실행: python src/check/check_livestock_keys.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data" / "bronze" / "reference" / "livestock_farms"
OUT = D / "_check"


def main():
    pages = sorted(D.glob("page_*.json"))
    where = defaultdict(list)          # MNG_NO -> [(page, 줄 번호, 최종수정시점)]
    rows, last_total = 0, None
    for p in pages:
        body = json.loads(p.read_text(encoding="utf-8"))["response"]["body"]
        items = body["items"]["item"]
        items = items if isinstance(items, list) else [items]
        last_total = body.get("totalCount", last_total)
        for i, it in enumerate(items):
            where[it.get("MNG_NO")].append((int(p.stem.split("_")[1]), i, it.get("LAST_MDFCN_PNT", "")))
        rows += len(items)
    dup = {k: v for k, v in where.items() if len(v) > 1}
    uniq = len(where)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "duplicates.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["MNG_NO", "times", "pages", "last_modified"])
        for k, v in sorted(dup.items(), key=lambda kv: kv[1][0][0]):
            w.writerow([k, len(v), ";".join(str(x[0]) for x in v), ";".join(x[2] for x in v)])
    dpages = sorted({x[0] for v in dup.values() for x in v})
    lines = [
        f"페이지 {len(pages)}개, 받은 행 {rows:,}",
        f"서로 다른 농장(MNG_NO) {uniq:,} / 중복으로 나온 농장 {len(dup):,} (빈 MNG_NO {len(where.get(None, [])) + len(where.get('', []))})",
        f"마지막 페이지의 전체 건수 {int(last_total):,}",
        f"못 받은 농장 수(추정) = 전체 건수 - 서로 다른 농장 = {int(last_total) - uniq:,}",
        f"중복이 나온 페이지: {dpages[:20]}{' ...' if len(dpages) > 20 else ''}",
    ]
    re_dir = D / "refetch_1128"                     # 11/28 다시 받은 페이지 (있으면 합쳐서 셈)
    if re_dir.exists():
        new_keys, re_total = set(), None
        for p in sorted(re_dir.glob("page_*.json")):
            body = json.loads(p.read_text(encoding="utf-8"))["response"]["body"]
            items = body["items"]["item"]
            items = items if isinstance(items, list) else [items]
            re_total = body.get("totalCount", re_total)
            new_keys |= {it.get("MNG_NO") for it in items if it.get("MNG_NO") not in where}
        allk = uniq + len(new_keys)
        lines += [f"[보충분 refetch_1128] 다시 받은 페이지 {len(list(re_dir.glob('page_*.json')))}개, 새로 찾은 농장 {len(new_keys)}",
                  f"합친 서로 다른 농장 {allk:,} / 보충분 받을 때 전체 건수 {int(re_total or 0):,} → "
                  + ("일치 (빠진 농장 없음)" if allk == int(re_total or 0) else f"차이 {int(re_total or 0) - allk:,} → 더 받아야 함")]
        with open(OUT / "refetch_new_keys.csv", "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows([["MNG_NO"]] + [[k] for k in sorted(new_keys)])
    (OUT / "key_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
