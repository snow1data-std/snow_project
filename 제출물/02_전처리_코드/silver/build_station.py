"""
Silver 1단계: 관측소 × 시각 정제 표

입력: 원천 레코드 표  data/bronze/<source>/<item>/_records/<item>_<YYYYMM>.parquet (또는 .csv)
출력: data/silver/<source>/<item>/station/<item>_<YYYYMM>.parquet
      data/silver/<source>/<item>/station/_qc_log/<item>_<YYYYMM>_qc.csv   (바꾸거나 표시한 값)
      data/silver/<source>/<item>/station/validation.csv                  (달마다 한 줄)

하는 일 (docs/Silver_공통규칙_초안.md):
    1. 관측소 번호 → station_id, 관측 시각 TM → observed_at (YYYYMMDDHHMI, KST), available_at = observed_at
    2. 값 칸을 숫자로 바꿈 (변수 이름은 원본 그대로)
    3. 결측 표시(값 <= -99) → 빈 값, 물리 범위 밖 → 빈 값
    4. 적설만: 값은 두고 표시 (suspect)
         - 6~9월에 적설 > 0
         - 쌓인 눈(tot)이 1시간에 30cm 넘게 변함 (5cm 이상 → 0 → 72시간 안에 다시 5cm 이상이면 0 구간 전체: dropout_zero)
         - 새 눈(day/3hr/24h) > 같은 시각 쌓인 눈(tot)   ← tot 을 먼저 만들어야 검사됨
       노면만: 노면상태(SFS) 0 은 코드표에 없음 → suspect
       표시 이유는 qc_reason 칸에 (2단계 행정동 평균에서 센서 이상으로 보이는 값은 뺌)
    5. 같은 관측소·같은 시각이 두 번 나오면 첫 번째만 (중복 수 기록)
    6. 결측은 0 으로 채우지 않음

사용법 (.venv 켜고 snow_project 폴더에서):
    python src/silver/build_station.py weather TA --months 202401-202401     # 한 달 시험
    python src/silver/build_station.py weather TA HM PS                       # 2년 전체
    python src/silver/build_station.py snow tot day 3hr 24h                   # tot 을 맨 앞에
    python src/silver/build_station.py road road_obs
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

VALIDATION_COLS = ["month", "input_rows", "output_rows", "duplicate_rows", "stations",
                   "missing_values", "out_of_range_values", "suspect_values", "missing_by_var",
                   "out_of_range_by_var", "suspect_by_var", "other_cols_missing_values",
                   "processing_version", "built_at"]


JUMP_CM = 30          # 1시간에 이만큼 넘게 변하면 급변
ZERO_CM = 0.5         # 이 값 이하면 "0으로 떨어짐"
LEVEL_CM = 5          # 0 구간 앞뒤가 모두 이 값 이상이면 센서 0 구간
ZERO_HOURS = 72       # 0 구간이 이 시간 안에 끝나야 함


def find_jumps(cur):
    """쌓인 눈(tot) 센서 이상 찾기. cur: 값 있는 행만, 관측소·시각 순, 칸 station_id, SD, _t, _idx, _prev
    1. 센서 0 구간 (dropout_zero): 쌓인 눈이 5cm 이상 → 0 으로 떨어짐 → 72시간 안에 다시 5cm 이상
       (눈이 몇 시간 만에 다 녹았다가 다시 쌓일 수 없음) → 0 구간 전체 표시, 앞뒤 값은 정상
       예: 23.7 → 0 → 0 → 0 → 37.3 이면 가운데 0 세 개
    2. 급변 (jump_30cm): 1 을 뺀 나머지에서 1시간 사이 30cm 넘게 변한 시각
    3. 돌아오지 않는 0 (dropout_zero_after_drop): 1시간 만에 30cm 넘게 떨어져 0 이 되면 (녹을 수 없는 속도)
       그 시각부터 이어지는 0 을 72시간까지 표시 (예: 897 관측소 39.3 → 0 → 0 → … 이 3일 넘게)
    결과: (원래 행 번호, 이유) 목록, 지난달 마지막 값(_prev) 행은 제외"""
    out = []
    one, lim = np.timedelta64(1, "h"), np.timedelta64(ZERO_HOURS, "h")
    for _, g in cur.groupby("station_id", sort=False):
        v, t = g["SD"].to_numpy(float), g["_t"].to_numpy()
        ix, pv = g["_idx"].to_numpy(), g["_prev"].to_numpy(bool)
        n = len(v)
        bad = np.zeros(n, bool)
        i = 0
        while i < n:                                     # 1. 센서 0 구간
            if v[i] <= ZERO_CM:
                j = i
                while j + 1 < n and v[j + 1] <= ZERO_CM:
                    j += 1
                if i > 0 and j + 1 < n and v[i - 1] >= LEVEL_CM and v[j + 1] >= LEVEL_CM and t[j + 1] - t[i - 1] <= lim:
                    bad[i:j + 1] = True
                    out += [(ix[k], "dropout_zero") for k in range(i, j + 1) if not pv[k]]
                i = j + 1
            else:
                i += 1
        keep = np.where(~bad)[0]                          # 2·3. 나머지에서 급변
        k = 0
        while k < len(keep) - 1:
            a, b = keep[k], keep[k + 1]
            if abs(v[b] - v[a]) > JUMP_CM and t[b] - t[a] <= one:
                if v[b] <= ZERO_CM and v[a] - v[b] > JUMP_CM:
                    # 3. 1시간 만에 30cm 넘게 떨어져 0 → 녹을 수 없는 속도, 이어지는 0 도 72시간까지 센서 이상
                    e = k + 1
                    while e < len(keep) and v[keep[e]] <= ZERO_CM and t[keep[e]] - t[b] <= lim:
                        if not pv[keep[e]]:
                            out.append((ix[keep[e]], "dropout_zero_after_drop"))
                        e += 1
                    k = e
                    continue
                if not pv[b]:
                    out.append((ix[b], "jump_30cm"))
            k += 1
    return out


def build_month(source, item, ym, args):
    rec = C.read_table(Path(args.bronze) / source / item / "_records" / f"{item}_{ym}")
    if rec is None:
        print(f"{ym}: 원천 레코드 표 없음, 건너뜀")
        return
    n_in = len(rec)
    id_col = next((c for c in C.ID_COLS if c in rec.columns), None)
    if id_col is None or "TM" not in rec.columns:
        raise SystemExit(f"{ym}: 관측소 번호 칸({C.ID_COLS}) 또는 TM 칸이 없음. 컬럼: {list(rec.columns)}")

    meta = ["source_dataset", "bronze_file", "source_record_id", "processing_version"]
    df = pd.DataFrame({
        "source_dataset": rec["source_dataset"].astype("string"),
        "station_id": rec[id_col].astype("string").str.strip(),
        "observed_at": rec["TM"].astype("string").str.strip().str[:12],
        "bronze_file": rec["bronze_file"].astype("string"),
        "source_record_id": rec["source_record_id"].astype("string"),
    })
    df["available_at"] = df["observed_at"]                      # 11/18 결정: 안 1
    df["processing_version"] = C.PROCESSING_VERSION

    # 중복 (같은 관측소·같은 시각)
    dup = df.duplicated(["station_id", "observed_at"], keep="first")
    value_cols = [c for c in rec.columns if c not in meta + [id_col, "TM"]]

    main = [v for v in C.MAIN_VARS.get((source, item), []) if v in value_cols]
    flags, logs = {}, []
    other_missing = 0
    for c in value_cols:
        if c in C.TEXT_COLS:
            df[c] = rec[c].astype("string").str.strip()
            continue
        raw = rec[c].astype("string").str.strip()
        num = C.to_number(raw)
        if c in C.ATTR_COLS:
            df[c] = num
            continue
        miss = num <= C.MISSING_AT_OR_BELOW
        rng = C.physical_range(source, item, c)
        oor = pd.Series(False, index=num.index)
        if rng is not None:
            oor = num.notna() & ~miss & ((num < rng[0]) | (num > rng[1]))
        num = num.mask(miss | oor)
        df[c] = num
        if c in main:
            f = pd.Series("ok", index=num.index)
            f[num.isna()] = "missing"                             # 원래 비어 있던 값도 결측
            f[oor] = "out_of_range"
            flags[c] = f
            logs += [C.qc_rows(miss & ~dup, df, c, raw, "set_nan", "missing_code"),
                     C.qc_rows(oor & ~dup, df, c, raw, "set_nan", "out_of_range")]
        else:
            other_missing += int((miss & ~dup).sum())

    # ---- 표시만 (suspect): 적설·노면
    if source == "snow" and "SD" in df.columns:
        sd = df["SD"]
        month = int(ym[4:])
        sus = pd.Series(False, index=df.index)
        reason = pd.Series("", index=df.index, dtype="object")
        if 6 <= month <= 9:
            m = sd > 0
            sus |= m
            reason[m] = "summer_snow"
        if item == "tot":
            prev = C.read_table(Path(args.silver) / source / item / "station" / f"{item}_{C.prev_month(ym)}")
            cur = df.loc[~dup, ["station_id", "observed_at", "SD"]].assign(_idx=lambda x: x.index, _prev=False)
            if prev is not None:                                   # 지난달 마지막 시각과도 비교
                last = prev[["station_id", "observed_at", "SD"]].copy()
                last["SD"] = pd.to_numeric(last["SD"], errors="coerce")
                last = last.dropna(subset=["SD"]).sort_values("observed_at").groupby("station_id").tail(1)
                cur = pd.concat([last.assign(_idx=-1, _prev=True), cur], ignore_index=True)
            cur = cur.dropna(subset=["SD"]).sort_values(["station_id", "observed_at"]).reset_index(drop=True)
            cur["_t"] = pd.to_datetime(cur["observed_at"], format="%Y%m%d%H%M")
            for idx, r in find_jumps(cur):
                sus.loc[idx] = True
                reason.loc[idx] = r
        else:
            tot = C.read_table(Path(args.silver) / source / "tot" / "station" / f"tot_{ym}")
            if tot is not None:
                tt = tot[["station_id", "observed_at", "SD"]].rename(columns={"SD": "_tot"})
                tt["_tot"] = pd.to_numeric(tt["_tot"], errors="coerce")
                tt = tt.drop_duplicates(["station_id", "observed_at"])
                j = df[["station_id", "observed_at"]].merge(tt, how="left", on=["station_id", "observed_at"])
                m = pd.Series((sd.values > j["_tot"].values) & j["_tot"].notna().values, index=df.index)
                sus |= m
                reason[m & (reason == "")] = "new_gt_tot"
            else:
                print(f"  {ym}: tot Silver 가 없어 '새 눈 > 쌓인 눈' 검사는 건너뜀 (tot 을 먼저 실행)")
        sus &= sd.notna()
        if sus.any():
            flags["SD"] = flags["SD"].mask(sus & (flags["SD"] == "ok"), "suspect")
            for r in reason[sus].unique():
                logs.append(C.qc_rows(sus & (reason == r) & ~dup, df, "SD", df["SD"], "flag_only", r))
    qc_reason = pd.Series("", index=df.index, dtype="object")
    if source == "snow" and "SD" in df.columns and sus.any():
        qc_reason[sus] = reason[sus]
    if source == "road" and "SFS" in df.columns:
        m = df["SFS"] == 0
        if m.any():
            flags["SFS"] = flags["SFS"].mask(m, "suspect")
            qc_reason[m] = "sfs_code_not_in_table"
            logs.append(C.qc_rows(m & ~dup, df, "SFS", df["SFS"], "flag_only", "sfs_code_not_in_table"))

    df["qc_status"] = C.worst_flag([flags[c] for c in main]) if main else "ok"
    df["qc_reason"] = qc_reason                      # 표시(suspect) 이유, 2단계에서 평균에 넣을지 판단에 씀
    out_df = df.loc[~dup].reset_index(drop=True)
    cols = ["source_dataset", "station_id", "observed_at", "available_at", "bronze_file", "source_record_id",
            "processing_version"] + [c for c in value_cols if c in out_df.columns] + ["qc_status", "qc_reason"]
    out_df = out_df[cols]

    base = Path(args.silver) / source / item / "station"
    out = C.write_table(out_df, base / f"{item}_{ym}", args.format)
    logs = [x for x in logs if x is not None]
    qc = pd.concat(logs, ignore_index=True) if logs else pd.DataFrame(
        columns=["station_id", "observed_at", "source_record_id", "variable", "original_value", "action", "reason"])
    if dup.any():
        d = df.loc[dup, ["station_id", "observed_at", "source_record_id"]].assign(
            variable="(행 전체)", original_value="", action="drop_row", reason="duplicate_station_time")
        qc = pd.concat([qc, d], ignore_index=True)
    (base / "_qc_log").mkdir(parents=True, exist_ok=True)
    qc.to_csv(base / "_qc_log" / f"{item}_{ym}_qc.csv", index=False, encoding="utf-8-sig")

    nd = ~dup
    count = lambda kind: {c: int((flags[c][nd] == kind).sum()) for c in main}
    miss_by, oor_by = count("missing"), count("out_of_range")
    sus_by = count("suspect")
    row = {"month": ym, "input_rows": n_in, "output_rows": len(out_df), "duplicate_rows": int(dup.sum()),
           "stations": out_df["station_id"].nunique(),
           "missing_values": sum(miss_by.values()), "out_of_range_values": sum(oor_by.values()),
           "suspect_values": sum(sus_by.values()),
           "missing_by_var": " ".join(f"{k}={v}" for k, v in miss_by.items()),
           "out_of_range_by_var": " ".join(f"{k}={v}" for k, v in oor_by.items()),
           "suspect_by_var": " ".join(f"{k}={v}" for k, v in sus_by.items() if v),
           "other_cols_missing_values": other_missing,
           "processing_version": C.PROCESSING_VERSION, "built_at": C.now()}
    C.save_validation(base / "validation.csv", row, VALIDATION_COLS)
    ok = n_in == len(out_df) + int(dup.sum())
    print(f"{ym}: 입력 {n_in:,}행 → 출력 {len(out_df):,}행 (중복 {int(dup.sum())}) "
          f"{'일치' if ok else '불일치 ← 확인 필요'} / 결측 {row['missing_values']:,} / 범위 밖 "
          f"{row['out_of_range_values']:,} / 표시 {row['suspect_values']:,}")


def main():
    ap = argparse.ArgumentParser(description="Silver 1단계: 관측소 × 시각 정제 표")
    ap.add_argument("source", help="weather / snow / road")
    ap.add_argument("items", nargs="+", help="weather: TA HM PS WD RN / snow: tot day 3hr 24h / road: road_obs")
    ap.add_argument("--months", default="202401-202512")
    ap.add_argument("--format", default="parquet", help="parquet (기본) / csv")
    ap.add_argument("--bronze", default="data/bronze")
    ap.add_argument("--silver", default="data/silver")
    args = ap.parse_args()
    C.check_format(args.format)
    if args.source == "snow" and "tot" in args.items:
        args.items = ["tot"] + [i for i in args.items if i != "tot"]   # tot 먼저
    for item in args.items:
        print(f"\n===== {args.source}/{item} → {args.silver}/{args.source}/{item}/station =====")
        for ym in C.month_list(args.months):
            build_month(args.source, item, ym, args)
    print("\n기록: <폴더>/station/_qc_log/, <폴더>/station/validation.csv")


if __name__ == "__main__":
    main()
