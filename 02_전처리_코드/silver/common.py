"""
Silver 공통 함수 (docs/Silver_공통규칙_초안.md 기준, 11/18 회의 결정 반영)

    - 결측 표시(-99, -99.0, -99.2, -999 등, 값 <= -99) → 빈 값(NaN), qc_status = missing
    - 물리 범위 밖 → 빈 값(NaN), qc_status = out_of_range
    - 적설만 급변 등 표시 (값은 그대로), qc_status = suspect   ← 기상은 물리 범위만 (11/18 결정)
    - available_at = observed_at (11/18 결정, 안 1)
    - 바꾸거나 표시한 값은 _qc_log/ 에, 달마다 결과 숫자는 validation.csv 에 기록

build_station.py, build_dong.py 가 이 파일을 불러서 씀 (직접 실행하지 않음)
"""
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSING_VERSION = "silver_v1"
MISSING_AT_OR_BELOW = -99          # 기상청 결측 표시: -99, -99.0, -99.2, -99.9, -999 ... (실제 관측값은 이보다 작을 수 없음)

# 관측소 번호 칸 이름 (자료 형식마다 다름)
ID_COLS = ["AWS_ID", "STN", "STN_ID"]
# 숫자로 바꾸지 않고 그대로 두는 칸
TEXT_COLS = {"STN_KO", "STN_SP", "ROAD_NM"}
# 관측소 속성 (숫자로 바꾸지만 결측·범위 검사 안 함)
ATTR_COLS = {"LON", "LAT", "HT"}

# 주 변수: 결측·범위를 칸별로 _qc_log 에 남기고 qc_status 를 정하는 칸
MAIN_VARS = {
    ("weather", "TA"): ["TA", "TA_AVG", "TA_MAX", "TA_MIN"],
    ("weather", "HM"): ["HM", "HM_AVG", "HM_MAX", "HM_MIN"],
    ("weather", "PS"): ["PA", "PA_AVG", "PS", "PS_AVG"],
    ("weather", "WD"): ["WD", "WS", "WS1_AVG", "WS_INS_MAX"],
    ("weather", "RN"): ["RN_HR1", "RN_DAY"],
    ("snow", "tot"): ["SD"],
    ("snow", "day"): ["SD"],
    ("snow", "3hr"): ["SD"],
    ("snow", "24h"): ["SD"],
    ("road", "road_obs"): ["TR1", "SFS", "TA", "HM", "SD", "RN_DAY", "WS1", "WS_INS", "VS"],
}


def physical_range(source, item, col):
    """물리적으로 가능한 범위 (Silver 규칙 5-1). 없으면 None (범위 검사 안 함)."""
    if col.endswith(("_MI", "_HMI", "_QCM")) or col in ("RE_SUM", "RE_QCM"):
        return None                              # 시각 차이(분), 자료 수 → 결측만 처리
    if source == "snow":
        return (0, 300) if item == "tot" else (0, 160)   # 최심적설 293.6cm(1962), 일최심신적설 150.9cm(1955, 울릉도)
    if col.startswith("TA"):
        return (-40, 45)                         # 국내 최고 41.0℃, 최저 -32.6℃
    if col.startswith("HM"):
        return (0, 100)
    if col.startswith("PA"):
        return (500, 1080)                       # 현지기압: 높은 산 관측소는 850 hPa 아래도 정상
    if col.startswith("PS"):
        return (850, 1080)                       # 해면기압
    if col.startswith("WD"):
        return (0, 360)
    if col.startswith("WS"):
        return (0, 75)                           # 국내 최대순간풍속 60.0m/s (2003 매미)
    if col == "RN_HR1" or col.startswith("RN_60M"):
        return (0, 200)                          # 국내 1시간 최다 약 146mm
    if col.startswith("RN_15M"):
        return (0, 100)
    if col.startswith("RN_DAY"):
        return (0, 900)                          # 국내 일 최다 870.5mm (2002 강릉)
    if col == "TR1":
        return (-30, 70)
    if col == "SD":
        return (0, 300)
    if col == "VS":
        return (0, 100000)
    return None


def month_list(spec):
    a, b = spec.split("-")
    out, y, m = [], int(a[:4]), int(a[4:])
    while (y, m) <= (int(b[:4]), int(b[4:])):
        out.append(f"{y}{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def prev_month(ym):
    y, m = int(ym[:4]), int(ym[4:])
    return f"{y - 1}12" if m == 1 else f"{y}{m - 1:02d}"


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_table(path_wo_ext):
    """확장자 없이 받은 경로에서 .parquet 이 있으면 그것을, 없으면 .csv 를 읽음 (모든 칸 문자열)."""
    pq, cs = Path(f"{path_wo_ext}.parquet"), Path(f"{path_wo_ext}.csv")
    if pq.exists():
        return pd.read_parquet(pq)
    if cs.exists():
        return pd.read_csv(cs, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    return None


def write_table(df, path_wo_ext, fmt):
    path = Path(f"{path_wo_ext}.{fmt}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def check_format(fmt):
    if fmt not in ("parquet", "csv"):
        raise SystemExit("--format 은 parquet 또는 csv")
    if fmt == "parquet":
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            raise SystemExit("pyarrow 가 없습니다: python -m pip install pyarrow  (또는 --format csv)")


def save_validation(path, row, cols):
    """validation.csv: 달마다 한 줄, 같은 달을 다시 만들면 그 줄을 바꿈."""
    path = Path(path)
    rows = []
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as fp:
            rows = [r for r in csv.DictReader(fp) if r.get("month") != row["month"]]
    rows.append({k: str(v) for k, v in row.items()})
    rows.sort(key=lambda r: r["month"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def to_number(series):
    s = series.astype("string").str.strip()
    s = s.mask(s.isin(["", "=", "nan", "NaN", "None"]))
    # 일반 float(numpy)로 맞춤: pandas 의 빈 값(<NA>)이 섞인 True/False 비교가 엉뚱하게 처리되는 것을 막음
    return pd.to_numeric(s, errors="coerce").astype("float64")


def qc_rows(mask, df, var, original, action, reason):
    """_qc_log 에 넣을 행 (mask 가 True 인 곳)."""
    if not mask.any():
        return None
    sub = df.loc[mask, ["station_id", "observed_at", "source_record_id"]].copy()
    sub["variable"] = var
    sub["original_value"] = original[mask].astype("string").values
    sub["action"] = action
    sub["reason"] = reason
    return sub


# 2단계(행정동 평균)에서 빼는 표시 이유 → 그 이유가 붙는 변수
# new_gt_tot(새 눈 > 쌓인 눈)은 녹은 눈일 수 있어 평균에 그대로 넣음
EXCLUDE_FROM_DONG = {"jump_30cm": "SD", "dropout_zero": "SD", "dropout_zero_after_drop": "SD", "summer_snow": "SD", "sfs_code_not_in_table": "SFS"}

FLAG_ORDER = {"ok": 0, "suspect": 1, "missing": 2, "out_of_range": 3}


def worst_flag(flags):
    """여러 변수의 qc_status 중 가장 심한 것 (행 단위 qc_status)."""
    order = np.vectorize(FLAG_ORDER.get)
    arr = np.stack([order(f.values) for f in flags], axis=1)
    inv = {v: k for k, v in FLAG_ORDER.items()}
    return pd.Series([inv[x] for x in arr.max(axis=1)], index=flags[0].index)
