"""
원천 레코드 표 만들기 (가이드라인 Bronze 완료 기준)

가이드라인 요구:
    - "원본을 읽어 원천 컬럼 문자열과 레코드 구조를 보존한 표로 저장"
    - 한 행 = 원천 기록 1건 (관측소 × 시각 1건)
    - bronze_file, source_record_id, processing_version 으로 원천과 연결
    - 완료 기준: Bronze 파일과 표의 행이 대응하고 추출 건수가 일치

이 코드가 하는 일:
    - 값은 원본 글자 그대로 문자열로 저장 (-99, -999, 000----- 등 바꾸지 않음)
    - 고정폭 정렬용 앞뒤 공백만 제거, 기상청 텍스트 줄 끝 표시 '=' 는 값이 아니므로 제외
    - 쉼표로 나뉘는 텍스트에서 지점 이름 안의 쉼표(예: 진부1,2터널)는 이름 칸으로 다시 합침
    - 그래도 칸 수가 다른 행은 field_count_mismatch_rows 로 세어 대조 기록에 남김
    - 컬럼 이름은 원본 설명(help) 줄의 이름 그대로, 이름 안 공백만 _ 로 바꿈 (STN ID → STN_ID)
    - 원본 두 형식 모두 읽음
        · JSON 목록 (disp=1, 예: 기온·습도·기압) → 키 이름 = 컬럼 이름
        · 기상청 텍스트 (#START7777 ... #7777END, 쉼표 또는 공백 구분) → 설명 줄에서 컬럼 이름
    - 달마다 원본 행 수와 표 행 수를 대조해 _records/reconcile.csv 에 기록

사용법 (.venv 켜고 snow_project 폴더에서):
    python src/records/build_records.py weather TA --months 202401-202401   # 한 달만 (견본)
    python src/records/build_records.py weather TA                          # 2년 전체
    python src/records/build_records.py snow tot day 3hr 24h
    python src/records/build_records.py road road_obs
    python src/records/build_records.py weather TA --format csv             # CSV로 (pyarrow 없을 때)

저장:
    data/bronze/<source>/<item>/_records/<item>_<YYYYMM>.parquet   (원천 레코드 표, 모든 칸 문자열)
    data/bronze/<source>/<item>/_records/reconcile.csv             (월별 대조 기록, 다시 만들면 그 달 줄을 바꿈)

필요: pandas, pyarrow (Parquet 저장 시)  →  python -m pip install pyarrow
"""
import argparse
import calendar
import csv
import json
import re
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

PROCESSING_VERSION = "records_v1"
FNAME = re.compile(r"^(\d{12})(?:\+0900)?\.txt$")
HELP_LINE = re.compile(r"^#\s+(?:\d+\.\s+)?([A-Za-z][A-Za-z0-9_ ]*?)\s*:")
META_COLS = ["source_dataset", "bronze_file", "source_record_id", "processing_version"]
RECONCILE_COLS = ["month", "expected_hours", "files", "missing_hours", "empty_files", "source_rows",
                  "table_rows", "field_count_mismatch_rows", "column_names_from", "match", "output", "built_at"]


def month_list(spec):
    a, b = spec.split("-")
    out, y, m = [], int(a[:4]), int(a[4:])
    while (y, m) <= (int(b[:4]), int(b[4:])):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def decode(raw):
    for enc in ("utf-8", "cp949"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("cp949", errors="replace")


def clean_name(name):
    return re.sub(r"\s+", "_", name.strip())


def parse_json(raw):
    """JSON 목록 → (컬럼 이름, 값 목록들, 원본 행 수). 값은 문자열 그대로."""
    data = json.loads(decode(raw))
    if not isinstance(data, list):
        data = [data]
    names = []
    for rec in data:
        for k in rec:
            if k not in names:
                names.append(k)
    rows = [["" if rec.get(k) is None else str(rec.get(k)) for k in names] for rec in data]
    return names, rows, len(data), 0, "json_keys"


def parse_text(raw):
    """기상청 텍스트 → (컬럼 이름, 값 목록들, 원본 행 수, 칸 수가 다른 행 수, 이름 출처)."""
    lines = decode(raw).splitlines()
    help_names = [clean_name(m.group(1)) for l in lines if l.startswith("#") for m in [HELP_LINE.match(l)] if m]
    data_lines = [l for l in lines if l.strip() and not l.lstrip().startswith("#")]
    rows = []
    for l in data_lines:
        parts = [p.strip() for p in (l.split(",") if "," in l else l.split())]
        if parts and parts[-1] == "=":      # 기상청 텍스트 줄 끝 표시 (값 아님)
            parts = parts[:-1]
        rows.append(parts)
    if not rows:
        return [], [], 0, 0, "none"
    n = Counter(len(r) for r in rows).most_common(1)[0][0]   # 대부분의 행이 가진 칸 수
    if len(help_names) == n:
        names, src = help_names, "help"
    elif len(help_names) + 2 == n:          # AWS 시간자료 텍스트: 설명 줄에 TM, STN 이 없음
        names, src = ["TM", "STN"] + help_names, "help+TM,STN"
    else:
        names, src = [f"col_{i + 1}" for i in range(n)], "unnamed"
    # 지점 이름 안에 쉼표가 있는 경우 (예: '진부1,2터널(도)') → 이름 칸으로 다시 합침
    name_idx = next((i for i, c in enumerate(names) if c.endswith("KO")), None)
    fixed = []
    for r in rows:
        if len(r) > n and name_idx is not None:
            k = len(r) - n
            r = r[:name_idx] + [",".join(r[name_idx:name_idx + k + 1])] + r[name_idx + k + 1:]
        fixed.append(r)
    bad = sum(1 for r in fixed if len(r) != n)
    rows = [r + [""] * (n - len(r)) if len(r) < n else r[:n] if len(r) > n else r for r in fixed]
    return names, rows, len(data_lines), bad, src


def build_month(folder, out_dir, source, item, y, m, fmt):
    expected = {(datetime(y, m, 1) + timedelta(hours=h)).strftime("%Y%m%d%H%M")
                for h in range(calendar.monthrange(y, m)[1] * 24)}
    files = sorted(p for p in folder.glob("*.txt") if FNAME.match(p.name))
    frames, src_rows, empty, bad, name_src = [], 0, 0, 0, set()
    for f in files:
        raw = f.read_bytes()
        parser = parse_json if raw.lstrip().startswith(b"[") else parse_text
        names, rows, n_src, n_bad, src = parser(raw)
        src_rows += n_src
        bad += n_bad
        if not rows:
            empty += 1
            continue
        name_src.add(src)
        df = pd.DataFrame(rows, columns=names, dtype="string")
        stem = FNAME.match(f.name).group(1)
        df.insert(0, "source_dataset", f"{source}/{item}")
        df.insert(1, "bronze_file", f.as_posix())
        df.insert(2, "source_record_id", [f"{stem}:{i + 1}" for i in range(len(df))])
        df.insert(3, "processing_version", PROCESSING_VERSION)
        frames.append(df)

    table = pd.concat(frames, ignore_index=True).astype("string") if frames else pd.DataFrame(columns=META_COLS)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{item}_{y}{m:02d}.{fmt}"
    if fmt == "parquet":
        table.to_parquet(out, index=False)
    else:
        table.to_csv(out, index=False, encoding="utf-8-sig")
    have = {FNAME.match(p.name).group(1) for p in files}
    return {
        "month": f"{y}{m:02d}", "expected_hours": len(expected), "files": len(files),
        "missing_hours": len(expected - have), "empty_files": empty, "source_rows": src_rows,
        "table_rows": len(table), "field_count_mismatch_rows": bad,
        "column_names_from": "/".join(sorted(name_src)), "match": src_rows == len(table),
        "output": out.as_posix(), "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def save_reconcile(path, row):
    rows = []
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as fp:
            rows = [r for r in csv.DictReader(fp) if r["month"] != row["month"]]
    rows.append({k: str(v) for k, v in row.items()})
    rows.sort(key=lambda r: r["month"])
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=RECONCILE_COLS)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="원천 레코드 표 만들기")
    ap.add_argument("source", help="weather / snow / road")
    ap.add_argument("items", nargs="+", help="weather: TA HM PS WD RN / snow: tot day 3hr 24h / road: road_obs")
    ap.add_argument("--months", default="202401-202512")
    ap.add_argument("--format", default="parquet", help="parquet (기본) / csv")
    ap.add_argument("--root", default="data/bronze")
    args = ap.parse_args()
    if args.format not in ("parquet", "csv"):
        raise SystemExit("--format 은 parquet 또는 csv")
    if args.format == "parquet":
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            raise SystemExit("pyarrow 가 없습니다: python -m pip install pyarrow  (또는 --format csv)")

    for item in args.items:
        base = Path(args.root) / args.source / item
        out_dir = base / "_records"
        print(f"\n===== {args.source}/{item} → {out_dir} =====")
        for y, m in month_list(args.months):
            folder = base / f"{y}{m:02d}"
            if not folder.is_dir():
                print(f"{y}{m:02d}: 폴더 없음, 건너뜀")
                continue
            row = build_month(folder, out_dir, args.source, item, y, m, args.format)
            save_reconcile(out_dir / "reconcile.csv", row)
            flag = "일치" if row["match"] else "불일치 ← 확인 필요"
            extra = []
            if row["missing_hours"]:
                extra.append(f"빠진 시각 {row['missing_hours']}")
            if row["empty_files"]:
                extra.append(f"빈 파일 {row['empty_files']}")
            if row["field_count_mismatch_rows"]:
                extra.append(f"칸 수 다른 행 {row['field_count_mismatch_rows']}")
            print(f"{y}{m:02d}: 파일 {row['files']}개, 원본 {row['source_rows']:,}행 → 표 {row['table_rows']:,}행 "
                  f"({flag}){' / ' + ', '.join(extra) if extra else ''}")
    print("\n대조 기록: data/bronze/<source>/<item>/_records/reconcile.csv")


if __name__ == "__main__":
    main()
