import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

KST = "Asia/Seoul"


def times(values, source_tz):
    """Parse timestamps; naive values are read in source_tz, everything is returned in KST."""
    def convert(value):
        stamp = pd.Timestamp(value)
        if pd.isna(stamp):
            return pd.NaT
        return (stamp.tz_localize(source_tz) if stamp.tzinfo is None else stamp).tz_convert(KST)
    return pd.to_datetime(values.map(convert), utc=True).dt.tz_convert(KST)

KEYS = ["dong_code", "date"]
REQUIRED = {"dong_code", "date", "damage_flag", "damage_occurrence", "casualties", "property_damage_krw"}
FORBIDDEN = re.compile(r"damage|target|label|casual|fatal|injur|death|burned.area|loss|event|dong|date|timestamp|피해|사상|사망|부상|재난번호|행정동", re.I)


def config(path):
    path = Path(path).resolve()
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = settings.pop("base", None)
    if base:
        defaults = yaml.safe_load((path.parent / base).read_text(encoding="utf-8"))
        settings = {**defaults, **settings}
    return path.parent, settings


def resolve(path):
    """Find the file even if its Korean name is stored in the other Unicode form (macOS NFD vs NFC)."""
    path = Path(path)
    if path.exists():
        return path
    for form in ("NFC", "NFD"):
        alt = Path(unicodedata.normalize(form, str(path)))
        if alt.exists():
            return alt
    if path.parent.exists():
        key = unicodedata.normalize("NFC", path.name)
        for item in path.parent.iterdir():
            if unicodedata.normalize("NFC", item.name) == key:
                return item
    return path


def read(path, mapping, sheet=0):
    path = resolve(path)
    identity = {name: "string" for name in ("dong_code", "event_id", *[
        key for key, val in mapping.items() if val in {"dong_code", "event_id"}])}
    if path.suffix.lower() == ".csv":
        source = pd.read_csv(path, dtype=identity)
    elif path.suffix.lower() == ".parquet":
        source = pd.read_parquet(path)
    elif path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        source = pd.read_excel(path, sheet_name=sheet, dtype=identity)
    else:
        raise ValueError(f"Unsupported file: {path}")
    missing = sorted(set(mapping) - set(source))
    if missing:
        raise ValueError(f"Mapped source columns missing: {missing}")
    source = source.rename(columns=mapping)
    if "event_id" in source:
        # empty strings mean "no official event number" (e.g. team2 highway rows)
        source["event_id"] = source.event_id.astype("string").str.strip().replace("", pd.NA)
    if not source.columns.is_unique:
        raise ValueError("Mapping creates duplicate destination columns")
    return source


def validate(base, cfg, output):
    issues = []
    def add(level, code, count=1, detail=""):
        if count:
            issues.append(dict(level=level, check=code, count=int(count), detail=str(detail)))
    features = cfg["features"]
    frame = pd.DataFrame()
    feature_stats, missing_stats, label_stats = [], [], []
    try:
        path = base / cfg["path"]
        frame = read(path, cfg.get("mapping", {}), cfg.get("sheet", 0))
        missing = (REQUIRED | set(features) | set(cfg.get("required_weather", []))) - set(frame)
        add("error", "required_columns", len(missing), sorted(missing))
        if not features or any(FORBIDDEN.search(col) for col in features):
            raise ValueError("Configure a reviewed, weather-only feature allowlist")
        if not missing:
            if frame.empty:
                raise ValueError("Submission has no rows")
            parsed = pd.to_datetime(frame.date, format="mixed", errors="coerce")
            add("error", "invalid_date", parsed.isna().sum())
            frame["date"] = times(parsed, cfg["timezone"]).dt.normalize()
            ids = frame.dong_code
            valid_ids = ids.map(lambda x: isinstance(x, str) and bool(x.strip()) and x == x.strip())
            add("error", "invalid_dong", (~valid_ids).sum())
            add("error", "duplicate_dong_day", frame.duplicated(KEYS, keep=False).sum())
            spans = frame.dropna(subset=KEYS).groupby("dong_code").date.agg(["min", "max", "nunique"])
            gaps = (spans["max"] - spans["min"]).dt.days + 1 - spans["nunique"]
            add("warning", "missing_calendar_days", gaps.sum(), f"{gaps.gt(0).sum()} dongs")
            for col in [*features, "casualties", "property_damage_krw", "damage_flag", "damage_occurrence"]:
                raw = frame[col]
                val = pd.to_numeric(raw, errors="coerce")
                invalid = raw.notna() & ~np.isfinite(val)
                add("error", "invalid_numeric", invalid.sum(), col)
                frame[col] = val.where(np.isfinite(val))
                if col in {"damage_flag", "damage_occurrence"}:
                    add("error", "invalid_binary", (val.notna() & ~val.isin([0, 1])).sum(), col)
                    label_stats.append(dict(column=col, positive=int(val.eq(1).sum()), negative=int(val.eq(0).sum()),
                                            unknown=int(val.isna().sum()), positive_ratio=float(val.mean())))
                elif col in features:
                    add("warning", "constant_or_all_missing", int(val.nunique() <= 1), col)
                    feature_stats.append(dict(feature=col, dtype=str(raw.dtype), mean=val.mean(), min=val.min(),
                                              max=val.max(), unique=val.nunique()))
                else:
                    add("error", "negative_damage", val.lt(0).sum(), col)
            flag, target = frame.damage_flag, frame.damage_occurrence
            add("error", "target_without_flag", (target.eq(1) & flag.eq(0)).sum())
            add("warning", "positive_unverified_flag", (target.eq(1) & flag.isna()).sum())
            add("warning", "single_class_or_no_labels", int(target.nunique() != 2))
            add("warning", "missing_target", target.isna().sum())
            if "event_id" in frame:
                event = frame.dropna(subset=["event_id", "date"]).sort_values("date")
                positives = event.loc[event.damage_occurrence.eq(1)].groupby(["dong_code", "event_id"]).date
                repeated = positives.size().gt(1)
                add("error", "repeated_onset_same_event", repeated.sum())
                first = event.loc[event.damage_flag.eq(1)].groupby(["dong_code", "event_id"]).date.min()
                given = positives.min()
                add("warning", "onset_after_first_record_in_submission", given.gt(first.reindex(given.index)).sum())
                add("warning", "positive_without_event_id", (flag.eq(1) & frame.event_id.isna()).sum())
            else:
                add("warning", "event_id_unavailable")
            missing_stats = [dict(column=c, missing=int(v), ratio=float(v / len(frame)))
                             for c, v in frame.isna().sum().items()]
    except (ValueError, OSError, TypeError, ImportError) as error:
        add("error", "input", detail=error)
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(issues, columns=["level", "check", "count", "detail"]).to_csv(output / "validation_results.csv", index=False)
    for name, data in [("feature_statistics", feature_stats), ("missing_value_statistics", missing_stats),
                       ("label_statistics", label_stats)]:
        pd.DataFrame(data).to_csv(output / f"{name}.csv", index=False)
    severe = any(issue["level"] == "error" for issue in issues)
    lines = ["# 제출 데이터 검증", "", f"상태 {'FAIL' if severe else 'PASS'} · {len(frame)}행", "",
             "기본 타깃은 제출된 damage_occurrence다. 최초 피해 기록일은 실제 발생일의 대리변수다.", ""]
    lines += [f"- {i['level']} {i['check']} ({i['count']}) {i['detail']}" for i in issues]
    (output / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return frame, severe

